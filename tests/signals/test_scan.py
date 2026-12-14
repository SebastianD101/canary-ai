from __future__ import annotations

import json
import zipfile
from datetime import date
from pathlib import Path

import pytest

from canaryai.signals.items import DISTRESS_ITEMS
from canaryai.signals.scan import hits_in_submissions, scan_submissions_zip


def filer(cik: int, rows: list[tuple[str, str, str]], exchanges=("Nasdaq",)) -> dict:
    """Submissions JSON with (form, filing_date, items) rows, newest first like EDGAR."""
    return {
        "cik": str(cik),
        "name": f"Filer {cik}",
        "tickers": [f"T{cik}"] if exchanges else [],
        "exchanges": list(exchanges),
        "filings": {
            "recent": {
                "accessionNumber": [f"{cik:010d}-26-{i:06d}" for i in range(len(rows))],
                "form": [r[0] for r in rows],
                "filingDate": [r[1] for r in rows],
                "items": [r[2] for r in rows],
                "primaryDocument": ["d8k.htm"] * len(rows),
            }
        },
    }


@pytest.fixture
def zip_path(tmp_path: Path) -> Path:
    members = {
        "CIK0000000001.json": filer(
            1,
            [
                ("8-K", "2026-11-02", "3.01,9.01"),
                ("10-Q", "2026-11-01", ""),
                ("8-K/A", "2026-10-15", "2.04"),
                ("8-K", "2026-01-05", "1.03"),  # before the window
            ],
        ),
        "CIK0000000002.json": filer(2, [("8-K", "2026-11-03", "5.02,9.01")]),
        "CIK0000000003.json": filer(3, [("8-K", "2026-11-04", "1.03")], exchanges=()),
        "CIK0000000004.json": filer(4, [("10-K", "2026-11-04", "")]),
        "CIK0000000001-submissions-001.json": {"form": ["8-K"]},  # page file: ignored
    }
    path = tmp_path / "submissions.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(name, json.dumps(data))
        zf.writestr("CIK0000000009.json", b'{"broken 8-K')
    return path


def test_scan_finds_recent_distress_items(zip_path):
    hits = list(scan_submissions_zip(zip_path, DISTRESS_ITEMS, since=date(2026, 10, 1)))
    assert [(h.cik, h.form, h.matched) for h in hits] == [
        (1, "8-K", ("3.01",)),
        (1, "8-K/A", ("2.04",)),
        (3, "8-K", ("1.03",)),
    ]
    first = hits[0]
    assert first.items == ("3.01", "9.01")
    assert first.tickers == ("T1",)
    assert first.is_listed
    assert first.filing_date == date(2026, 11, 2)
    assert first.source_url == (
        "https://www.sec.gov/Archives/edgar/data/1/000000000126000000/d8k.htm"
    )
    assert not hits[2].is_listed


def test_since_is_inclusive():
    main = filer(1, [("8-K", "2026-10-01", "1.03"), ("8-K", "2026-09-30", "1.03")])
    hits = list(hits_in_submissions(main, frozenset({"1.03"}), since=date(2026, 10, 1)))
    assert [h.filing_date for h in hits] == [date(2026, 10, 1)]
