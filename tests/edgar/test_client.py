from __future__ import annotations

import json
from datetime import date

import httpx
import pytest

from canaryai.edgar.cache import ONE_DAY, FileCache
from canaryai.edgar.client import EdgarClient, UnknownTickerError, submissions_url
from canaryai.edgar.http import EdgarHttp
from canaryai.edgar.models import (
    CompanySubmissions,
    Filing,
    filings_from_columns,
    merge_filings,
    normalize_ticker,
)
from tests.conftest import FIXTURES, FakeClock

EDGAR_FIXTURES = FIXTURES / "edgar"
APPLE, WEWORK = 320193, 1813756


class Now:
    def __init__(self) -> None:
        self.t = 1_700_000_000.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def served():
    """Serves recorded fixtures by URL; counts requests per URL."""
    fixture_store = FileCache(EDGAR_FIXTURES)
    hits: dict[str, int] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        hits[url] = hits.get(url, 0) + 1
        path = fixture_store.path_for(url)
        if not path.exists():
            return httpx.Response(404)
        return httpx.Response(200, content=path.read_bytes())

    return handler, hits


@pytest.fixture
def now() -> Now:
    return Now()


@pytest.fixture
def client(served, tmp_path, now) -> EdgarClient:
    handler, _ = served
    http = EdgarHttp(
        "analyst@example.com", clock=FakeClock(), transport=httpx.MockTransport(handler)
    )
    return EdgarClient(http, FileCache(tmp_path / "cache", now=now))


# --- Ticker map -------------------------------------------------------------


def test_ticker_to_cik(client):
    assert client.ticker_to_cik("aapl") == APPLE


def test_ticker_with_share_class_dot_is_normalized(client):
    assert normalize_ticker("brk.b") == "BRK-B"
    assert client.ticker_to_cik("BRK.B") == client.ticker_to_cik("BRK-B")


def test_unknown_ticker(client):
    with pytest.raises(UnknownTickerError):
        client.ticker_to_cik("NOPE")


# --- Submissions ------------------------------------------------------------


def test_submissions_merge_older_pages_oldest_first(client):
    subs = client.get_submissions(APPLE)
    main = json.loads((EDGAR_FIXTURES / "data.sec.gov/submissions/CIK0000320193.json").read_text())
    n_recent = len(main["filings"]["recent"]["accessionNumber"])

    assert subs.cik == APPLE
    assert subs.name.startswith("Apple")
    assert len(subs.filings) == n_recent + 5  # 5 rows kept in the page fixture
    dates = [f.filing_date for f in subs.filings]
    assert dates == sorted(dates)
    assert subs.filings[0].filing_date < date(2016, 1, 1)  # from the older page


def test_submissions_without_older_pages(client, served):
    _, hits = served
    subs = client.get_submissions(APPLE, include_older=False)
    assert not any("submissions-001" in url for url in hits)
    assert all(f.filing_date >= date(2015, 1, 1) for f in subs.filings)


def test_distress_8k_items_are_parsed(client):
    subs = client.get_submissions(WEWORK)
    bankruptcy = [f for f in subs.filings if f.form == "8-K" and "1.03" in f.items]
    assert bankruptcy, "WeWork fixture should contain an Item 1.03 8-K"
    chapter11 = next(f for f in bankruptcy if f.filing_date == date(2023, 11, 7))
    assert {"1.03", "2.04"} <= set(chapter11.items)
    assert chapter11.primary_document_url.startswith(
        "https://www.sec.gov/Archives/edgar/data/1813756/000119312523271902/"
    )


def test_filing_parses_blank_optional_fields():
    f = Filing(
        cik=1,
        accession_number="0000000001-24-000001",
        form="10-Q",
        filing_date="2024-05-01",
        report_date="",
        acceptance_datetime="",
        items="",
    )
    assert f.report_date is None
    assert f.acceptance_datetime is None
    assert f.items == ()


def test_merge_drops_duplicate_accessions():
    cols = {
        "accessionNumber": ["A", "B"],
        "form": ["8-K", "10-Q"],
        "filingDate": ["2024-02-01", "2024-01-01"],
    }
    block = filings_from_columns(1, cols)
    merged = merge_filings([block, block[:1]])
    assert [f.accession_number for f in merged] == ["B", "A"]


def test_older_page_names():
    main = {"filings": {"files": [{"name": "CIK1-submissions-001.json"}]}}
    assert CompanySubmissions.older_page_names(main) == ["CIK1-submissions-001.json"]


# --- Caching ----------------------------------------------------------------


def test_second_call_is_served_from_cache(client, served):
    _, hits = served
    client.get_submissions(APPLE)
    client.get_submissions(APPLE)
    assert hits[submissions_url(APPLE)] == 1


def test_submissions_refetched_after_ttl(client, served, now):
    _, hits = served
    client.get_submissions(APPLE)
    now.t += ONE_DAY + 1
    client.get_submissions(APPLE)
    assert hits[submissions_url(APPLE)] == 2
    # Older page files never expire.
    page_hits = [n for url, n in hits.items() if "submissions-001" in url]
    assert page_hits == [1]


def test_filing_documents_are_cached_forever(client, served, now):
    _, hits = served
    filing = Filing(
        cik=APPLE,
        accession_number="0000320193-24-000123",
        form="8-K",
        filing_date="2024-05-01",
        primary_document="doc.htm",
    )
    client.cache.put(filing.primary_document_url, b"<html>8-K</html>")
    now.t += 365 * ONE_DAY
    assert client.get_filing_document(filing) == b"<html>8-K</html>"
    assert hits == {}


def test_missing_document_raises(client):
    filing = Filing(cik=1, accession_number="x", form="8-K", filing_date="2024-01-01")
    with pytest.raises(ValueError, match="no primary document"):
        client.get_filing_document(filing)


# --- Company facts ----------------------------------------------------------


def test_company_facts_parse_with_filed_dates(client):
    facts = client.get_company_facts(APPLE)
    rows = list(facts.facts(["LongTermDebtNoncurrent"]))
    assert rows
    assert all(r.concept == "LongTermDebtNoncurrent" and r.unit == "USD" for r in rows)
    # `filed` is what makes as-of features possible: a value can't be known before it.
    assert all(r.filed >= r.end for r in rows)
    assert all(isinstance(r.value, float) for r in rows)
