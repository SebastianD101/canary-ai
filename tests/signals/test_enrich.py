from __future__ import annotations

from canaryai.edgar.models import CompanySubmissions
from canaryai.signals.detect import detect_signals
from canaryai.signals.enrich import BY_REFERENCE, SECTION_MISSING, enrich_signals

DOC = b"""<html><body>
<p>Item 1.03 Bankruptcy or Receivership.</p>
<p>On May 1, 2026, the Company filed voluntary petitions under chapter 11 of title 11.</p>
<p>Item 2.04 Triggering Events.</p>
<p>The information set forth in Item 1.03 is incorporated herein by reference.</p>
<p>Item 9.01 Financial Statements and Exhibits.</p><p>99.1 Press release</p>
<p>SIGNATURES</p></body></html>"""


def company(items: str, forms: tuple[str, ...] = ("8-K",)) -> CompanySubmissions:
    n = len(forms)
    cols = {
        "accessionNumber": [f"0000000001-26-{i:06d}" for i in range(n)],
        "form": list(forms),
        "filingDate": ["2026-05-01"] * n,
        "items": [items] * n,
        "primaryDocument": ["doc.htm"] * n,
    }
    return CompanySubmissions.from_json({"cik": 1, "name": "Test Co", "filings": {"recent": cols}})


class Fetcher:
    def __init__(self, doc: bytes = DOC) -> None:
        self.doc = doc
        self.urls: list[str] = []

    def __call__(self, url: str) -> bytes:
        self.urls.append(url)
        return self.doc


def test_enrich_attaches_excerpt_span_and_tags():
    fetch = Fetcher()
    signals = enrich_signals(detect_signals(company("1.03,2.04,9.01")), fetch)
    bk, acc = signals
    assert bk.code == "1.03"
    assert bk.tags == ("chapter_11",)
    assert bk.excerpt is not None
    assert bk.excerpt.startswith("On May 1, 2026, the Company filed")
    assert bk.span is not None
    assert bk.span[0] < bk.span[1]
    # 2.04 only points at 1.03, so it is tagged with 1.03's text.
    assert acc.tags == ("bankruptcy_triggered", BY_REFERENCE)
    # One fetch per filing, however many signals it has.
    assert len(fetch.urls) == 1


def test_item_missing_from_document_is_flagged():
    signals = enrich_signals(detect_signals(company("3.01")), Fetcher())
    assert signals[0].tags == (SECTION_MISSING,)
    assert signals[0].excerpt is None
    assert signals[0].span is None


def test_untagged_codes_and_form_signals_are_not_fetched():
    fetch = Fetcher()
    signals = detect_signals(company("5.02", forms=("8-K", "NT 10-K")))
    assert enrich_signals(signals, fetch) == signals
    assert fetch.urls == []


def test_codes_parameter_widens_enrichment():
    fetch = Fetcher(b"<p>Item 5.02 Officers</p><p>The CFO resigned.</p>")
    (signal,) = enrich_signals(detect_signals(company("5.02")), fetch, codes={"5.02"})
    assert signal.excerpt == "The CFO resigned."
    assert signal.tags == ()
