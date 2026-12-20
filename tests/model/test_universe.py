from __future__ import annotations

import json
import zipfile
from datetime import date

from canaryai.model.universe import Universe, build_universe, company_rows


def cols(rows: list[tuple]) -> dict[str, list]:
    keys = ["accessionNumber", "form", "filingDate", "reportDate", "items", "primaryDocument"]
    return {k: [r[i] for r in rows] for i, k in enumerate(keys)}


def main_json(cik: int, recent: list[tuple], *, sic: str = "3571", files=()) -> dict:
    return {
        "cik": str(cik),
        "name": f"Co {cik}",
        "sic": sic,
        "tickers": ["CO"],
        "exchanges": ["Nasdaq"],
        "filings": {"recent": cols(recent), "files": [{"name": f} for f in files]},
    }


RECENT = [
    ("a-1", "10-K", "2012-03-01", "2011-12-31", "", "k.htm"),
    ("a-2", "10-K/A", "2012-04-01", "2011-12-31", "", "ka.htm"),  # amendment: not a row
    ("a-3", "10-Q", "2009-05-01", "2009-03-31", "", "q.htm"),  # before START
    ("a-4", "8-K", "2009-06-01", "", "2.04,9.01", "8k.htm"),
    ("a-5", "8-K", "2008-06-01", "", "1.03", "old.htm"),  # before EIGHTK_START
    ("a-6", "8-K/A", "2012-06-01", "", "1.03", "a.htm"),  # amendment: not an event
]


def test_company_rows_keeps_originals_in_window():
    company, periodic, eightk, latest = company_rows(main_json(7, RECENT))
    assert company is not None
    assert company["tickers"] == "CO"
    assert [r["accession_number"] for r in periodic] == ["a-1"]
    assert periodic[0]["report_date"] == date(2011, 12, 31)
    assert [(r["accession_number"], r["items"]) for r in eightk] == [("a-4", "2.04,9.01")]
    assert latest == "2012-06-01"


def test_company_rows_merges_pages_and_dedupes():
    page = cols([("a-0", "10-Q", "2010-05-01", "2010-03-31", "", "q0.htm"), RECENT[0]])
    _, periodic, _, _ = company_rows(main_json(7, RECENT), [page])
    assert sorted(r["accession_number"] for r in periodic) == ["a-0", "a-1"]


def test_blank_checks_and_non_filers_are_dropped():
    assert company_rows(main_json(7, RECENT, sic="6770"))[0] is None
    assert company_rows(main_json(7, [RECENT[3]]))[0] is None  # 8-K only, no 10-K/Q


def test_build_universe_roundtrip(tmp_path):
    zpath = tmp_path / "submissions.zip"
    page = cols([("b-0", "10-Q", "2015-05-01", "2015-03-31", "", "q.htm")])
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("CIK0000000007.json", json.dumps(main_json(7, RECENT)))
        zf.writestr(
            "CIK0000000008.json",
            json.dumps(main_json(8, [RECENT[0]], files=["CIK0000000008-submissions-001.json"])),
        )
        zf.writestr("CIK0000000008-submissions-001.json", json.dumps(page))
        zf.writestr("CIK0000000009.json", json.dumps(main_json(9, [RECENT[3]])))  # no 10-K
        zf.writestr("CIK0000000010.json", "{broken")
    u = build_universe(zpath)
    assert sorted(u.companies["cik"]) == [7, 8]
    assert sorted(u.periodic["accession_number"]) == ["a-1", "a-1", "b-0"]
    assert u.data_end == date(2015, 5, 1)  # from the page file
    u.write(tmp_path / "out")
    back = Universe.read(tmp_path / "out")
    assert back.data_end == u.data_end
    assert back.periodic.equals(u.periodic)
