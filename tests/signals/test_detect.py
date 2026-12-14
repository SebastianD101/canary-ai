from __future__ import annotations

import json
from datetime import date

import pytest

from canaryai.edgar.models import CompanySubmissions
from canaryai.signals.detect import detect_signals, signals_for_filing
from canaryai.signals.items import DISTRESS_ITEMS, FORMS, ITEMS, Severity, base_form
from tests.conftest import FIXTURES

SUBMISSIONS = FIXTURES / "edgar" / "data.sec.gov" / "submissions"


def load(name: str) -> CompanySubmissions:
    return CompanySubmissions.from_json(json.loads((SUBMISSIONS / name).read_text()))


@pytest.fixture(scope="module")
def wework() -> CompanySubmissions:
    return load("CIK0001813756.json")


def company_with(*rows: tuple[str, str, str]) -> CompanySubmissions:
    """A company whose filings are (form, filing_date, items) rows."""
    cols = {
        "accessionNumber": [f"0000000000-24-{i:06d}" for i in range(len(rows))],
        "form": [r[0] for r in rows],
        "filingDate": [r[1] for r in rows],
        "items": [r[2] for r in rows],
        "primaryDocument": ["doc.htm"] * len(rows),
    }
    return CompanySubmissions.from_json({"cik": 1, "name": "Test Co", "filings": {"recent": cols}})


# -- catalog -------------------------------------------------------------------


def test_distress_items_are_critical_or_high():
    for item in DISTRESS_ITEMS:
        assert ITEMS[item].severity >= Severity.HIGH


def test_catalog_codes_match_keys():
    for table in (ITEMS, FORMS):
        for code, spec in table.items():
            assert spec.code == code


def test_base_form_strips_amendment():
    assert base_form("NT 10-K/A") == "NT 10-K"
    assert base_form("8-K") == "8-K"


def test_severity_orders_and_prints():
    assert Severity.CRITICAL > Severity.HIGH > Severity.MEDIUM > Severity.LOW
    assert str(Severity.HIGH) == "high"


# -- detection -----------------------------------------------------------------


def test_wework_bankruptcy_8k_yields_its_catalogued_items(wework):
    signals = [s for s in detect_signals(wework) if s.accession_number == "0001193125-23-271902"]
    # Items 1.01,1.03,2.04,7.01,8.01,9.01: 7.01/8.01/9.01 are not credit-relevant.
    assert [s.code for s in signals] == ["1.01", "1.03", "2.04"]
    bk = signals[1]
    assert bk.severity is Severity.CRITICAL
    assert bk.category == "bankruptcy"
    assert bk.company == "WeWork Inc."
    assert bk.filing_date == date(2023, 11, 7)
    assert bk.kind == "item"
    assert not bk.is_amendment
    assert bk.source_url == (
        "https://www.sec.gov/Archives/edgar/data/1813756/000119312523271902/d522028d8k.htm"
    )
    assert bk.key == "0001193125-23-271902:1.03"


def test_signals_are_chronological_and_skip_ownership_forms(wework):
    signals = detect_signals(wework)
    dates = [s.filing_date for s in signals]
    assert dates == sorted(dates)
    assert {s.form for s in signals} == {"8-K"}


def test_date_bounds_are_inclusive(wework):
    signals = detect_signals(wework, since=date(2023, 11, 7), until=date(2023, 11, 9))
    assert {s.filing_date for s in signals} == {date(2023, 11, 7), date(2023, 11, 9)}


def test_filter_by_codes_and_severity(wework):
    distress = detect_signals(wework, codes=DISTRESS_ITEMS)
    assert {s.code for s in distress} == {"1.03", "2.04", "3.01"}
    critical = detect_signals(wework, min_severity=Severity.CRITICAL)
    assert {s.code for s in critical} == {"1.03", "2.04"}


def test_form_signals_and_amendments():
    co = company_with(
        ("NT 10-K", "2024-03-01", ""),
        ("NT 10-Q/A", "2024-05-20", ""),
        ("8-K/A", "2024-06-01", "4.02"),
        ("10-K", "2024-06-15", ""),
        ("15-12B", "2024-07-01", ""),
    )
    signals = detect_signals(co)
    assert [(s.code, s.kind, s.is_amendment) for s in signals] == [
        ("NT 10-K", "form", False),
        ("NT 10-Q", "form", True),
        ("4.02", "item", True),
        ("15-12B", "form", False),
    ]


def test_duplicate_items_are_reported_once():
    co = company_with(("8-K", "2024-01-02", "2.04,2.04,9.01"))
    assert [s.code for s in signals_for_filing(co, co.filings[0])] == ["2.04"]


def test_8k_without_item_metadata_yields_nothing():
    co = company_with(("8-K", "2003-01-02", ""))
    assert detect_signals(co) == []
