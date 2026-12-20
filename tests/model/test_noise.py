from __future__ import annotations

from datetime import date

import polars as pl

from canaryai.model.noise import build_items, draw, first_events
from tests.conftest import FIXTURES

WEWORK_8K = (
    FIXTURES / "edgar/www.sec.gov/Archives/edgar/data/1813756/000119312523271902/d522028d8k.htm"
)


def events(n: int) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "cik": [i // 2 for i in range(n)],  # two events per company
            "accession_number": [f"acc{i}" for i in range(n)],
            "filing_date": [date(2009 + i % 15, 1 + i % 12, 1) for i in range(n)],
            "items": ["3.01"] * n,
        }
    )


def test_first_events_one_per_company_since_2010():
    ev = pl.DataFrame(
        {
            "cik": [1, 1, 2, 2],
            "accession_number": ["a", "b", "c", "d"],
            "filing_date": [
                date(2015, 1, 1),
                date(2012, 1, 1),
                date(2009, 6, 1),
                date(2011, 1, 1),
            ],
            "items": ["3.01"] * 4,
        }
    )
    # Company 2's first event predates 2010: it's not in the window, and its
    # later events are not "first" events either.
    assert first_events(ev)["accession_number"].to_list() == ["b"]


def test_draw_is_reproducible_and_sized():
    ev = events(400)
    a, b = draw(ev), draw(ev)
    assert a.height == 50
    assert a.equals(b)
    assert a["cik"].is_unique().all()
    assert draw(ev, n=500).height == first_events(ev).height


def test_build_items_uses_store_and_fetches_103_text():
    sample = pl.DataFrame(
        {
            "cik": [1813756],
            "accession_number": ["0001193125-23-271902"],
            "filing_date": [date(2023, 11, 7)],
            "items": ["1.03+2.04"],
        }
    )
    filtered = pl.DataFrame(
        {
            "accession_number": ["0001193125-23-271902"] * 2,
            "item": ["1.03", "2.04"],
            "url": ["https://example/d.htm"] * 2,
            "drop_reason": pl.Series([None, None], dtype=pl.String),
        }
    )
    companies = pl.DataFrame({"cik": [1813756], "name": ["WeWork Inc."]})
    excerpts = {("0001193125-23-271902", "2.04"): (["bankruptcy_triggered"], "STORED 2.04 TEXT")}
    fetched = []

    def fetch(url):
        fetched.append(url)
        return WEWORK_8K.read_bytes()

    [item] = build_items(sample, filtered, companies, excerpts, fetch)
    assert fetched == ["https://example/d.htm"]
    assert item.id == "0001193125-23-271902"
    assert "WeWork Inc." in item.header
    assert "STORED 2.04 TEXT" in item.text
    assert "tags: bankruptcy_triggered" in item.text
    assert "chapter 11" in item.text.lower()  # the fetched 1.03 section
