"""Extract the training universe from the bulk submissions.zip.

One pass over ~1M filer files produces three tables (parquet under
data/model/):

- companies: one row per filer with a 10-K or 10-Q since START, including
  filers that stopped filing long ago (no survivorship bias).
- periodic: one row per original 10-K / 10-Q filed since START: the rows the
  model scores. Amendments are not separate rows.
- eightk: every 8-K those filers filed since EIGHTK_START, with its items: the
  source of labels and of the signal-history feature.

Blank-check shells (SIC 6770) are dropped: their listing notices are about
deal deadlines, not credit stress.
"""

from __future__ import annotations

import json
import logging
import zipfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

logger = logging.getLogger(__name__)

START = date(2010, 1, 1)
EIGHTK_START = date(2009, 1, 1)  # one extra year for 12-month look-back features
PERIODIC_FORMS = frozenset({"10-K", "10-Q"})
BLANK_CHECK_SIC = "6770"
_LOG_EVERY = 100_000

COMPANY_SCHEMA = {
    "cik": pl.Int64,
    "name": pl.String,
    "sic": pl.String,
    "tickers": pl.String,
    "exchanges": pl.String,
}
PERIODIC_SCHEMA = {
    "cik": pl.Int64,
    "accession_number": pl.String,
    "form": pl.String,
    "filing_date": pl.Date,
    "report_date": pl.Date,
}
EIGHTK_SCHEMA = {
    "cik": pl.Int64,
    "accession_number": pl.String,
    "filing_date": pl.Date,
    "items": pl.String,  # comma-separated, as EDGAR stores it
    "primary_document": pl.String,
}


@dataclass
class Universe:
    companies: pl.DataFrame
    periodic: pl.DataFrame
    eightk: pl.DataFrame
    data_end: date  # latest filing date seen: labels are censored relative to it

    def write(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        self.companies.write_parquet(out_dir / "companies.parquet")
        self.periodic.write_parquet(out_dir / "periodic.parquet")
        self.eightk.write_parquet(out_dir / "eightk.parquet")
        (out_dir / "universe.json").write_text(
            json.dumps({"data_end": self.data_end.isoformat()}), encoding="utf-8"
        )

    @classmethod
    def read(cls, out_dir: Path) -> Universe:
        meta = json.loads((out_dir / "universe.json").read_text(encoding="utf-8"))
        return cls(
            companies=pl.read_parquet(out_dir / "companies.parquet"),
            periodic=pl.read_parquet(out_dir / "periodic.parquet"),
            eightk=pl.read_parquet(out_dir / "eightk.parquet"),
            data_end=date.fromisoformat(meta["data_end"]),
        )


@dataclass
class _Rows:
    companies: list[dict[str, Any]] = field(default_factory=list)
    periodic: list[dict[str, Any]] = field(default_factory=list)
    eightk: list[dict[str, Any]] = field(default_factory=list)
    data_end: str = ""


def _blocks(main: Mapping[str, Any], pages: Sequence[Mapping[str, Any]]) -> Iterator[Mapping]:
    yield main.get("filings", {}).get("recent", {})
    yield from pages


def company_rows(
    main: Mapping[str, Any], pages: Sequence[Mapping[str, Any]] = ()
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], list[dict[str, Any]], str]:
    """Rows for one filer: (company or None, periodic, eightk, latest filing date).

    Works on the raw column-oriented JSON: building full models for ~1M
    filers would take far longer than the scan itself.
    """
    cik = int(main["cik"])
    start, eightk_start = START.isoformat(), EIGHTK_START.isoformat()
    periodic: list[dict[str, Any]] = []
    eightk: list[dict[str, Any]] = []
    seen: set[str] = set()
    latest = ""
    for block in _blocks(main, pages):
        n = len(block.get("accessionNumber", ()))
        for i in range(n):
            accession, form, filed = (
                block["accessionNumber"][i],
                block["form"][i],
                block["filingDate"][i],
            )
            latest = max(latest, filed)
            if accession in seen:
                continue
            seen.add(accession)
            if form in PERIODIC_FORMS and filed >= start:
                report = block.get("reportDate", [""] * n)[i] or None
                periodic.append(
                    {
                        "cik": cik,
                        "accession_number": accession,
                        "form": form,
                        "filing_date": date.fromisoformat(filed),
                        "report_date": date.fromisoformat(report) if report else None,
                    }
                )
            elif form == "8-K" and filed >= eightk_start:
                eightk.append(
                    {
                        "cik": cik,
                        "accession_number": accession,
                        "filing_date": date.fromisoformat(filed),
                        "items": block.get("items", [""] * n)[i] or "",
                        "primary_document": block.get("primaryDocument", [""] * n)[i] or "",
                    }
                )
    sic = main.get("sic") or None
    if not periodic or sic == BLANK_CHECK_SIC:
        return None, [], [], latest
    company = {
        "cik": cik,
        "name": main.get("name", ""),
        "sic": sic,
        "tickers": " ".join(main.get("tickers") or ()),
        "exchanges": " ".join(e or "" for e in main.get("exchanges") or ()),
    }
    return company, periodic, eightk, latest


def _frame(rows: list[dict[str, Any]], schema: Mapping[str, Any]) -> pl.DataFrame:
    return (
        pl.DataFrame(rows, schema=dict(schema), orient="row")
        if rows
        else pl.DataFrame(schema=dict(schema))
    )


def build_universe(zip_path: Path) -> Universe:
    acc = _Rows()
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        members = sorted(n for n in names if n.endswith(".json") and "-submissions-" not in n)
        for n, member in enumerate(members, 1):
            if n % _LOG_EVERY == 0:
                logger.info("scanned %d/%d filers", n, len(members))
            raw = zf.read(member)
            if b'"10-K"' not in raw and b'"10-Q"' not in raw:
                continue  # cheap skip: most filers never file a periodic report
            try:
                main = json.loads(raw)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                logger.warning("Skipping unreadable %s: %s", member, exc)
                continue
            if "cik" not in main:
                continue
            pages = [
                json.loads(zf.read(f["name"]))
                for f in main.get("filings", {}).get("files", [])
                if f["name"] in names
            ]
            company, periodic, eightk, latest = company_rows(main, pages)
            acc.data_end = max(acc.data_end, latest)
            if company is not None:
                acc.companies.append(company)
                acc.periodic.extend(periodic)
                acc.eightk.extend(eightk)
    return Universe(
        companies=_frame(acc.companies, COMPANY_SCHEMA),
        periodic=_frame(acc.periodic, PERIODIC_SCHEMA).sort("cik", "filing_date"),
        eightk=_frame(acc.eightk, EIGHTK_SCHEMA).sort("cik", "filing_date"),
        data_end=date.fromisoformat(acc.data_end),
    )
