"""Compute as-of XBRL features for every 10-K / 10-Q row from companyfacts.zip.

Parsing ~20k company-facts JSON files dominates the run time, so companies
are spread over worker processes; each worker opens the zip once.
"""

from __future__ import annotations

import json
import logging
import zipfile
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from canaryai.edgar.models import CompanyFacts
from canaryai.features.xbrl import ASSETS, FEATURES, FactIndex, row_features

logger = logging.getLogger(__name__)

Row = tuple[str, str, date, date | None]  # accession, form, filing_date, report_date

_zip: zipfile.ZipFile | None = None


def company_features(cf: CompanyFacts, rows: Iterable[Row]) -> list[dict[str, Any]]:
    """Feature rows keyed by (cik, accession): co-registrants share accession numbers."""
    idx = FactIndex.from_company_facts(cf)
    out = []
    for accession, form, filing_date, report_date in rows:
        end = report_date or idx.latest_instant_end(ASSETS, filing_date)
        if end is None or end > filing_date:
            continue
        feats = row_features(idx, form=form, filing_date=filing_date, report_date=end)
        if feats is not None:
            out.append({"cik": cf.cik, "accession_number": accession, **feats})
    return out


def _init(zip_path: str) -> None:
    global _zip
    _zip = zipfile.ZipFile(zip_path)


def _work(task: tuple[int, list[Row]]) -> list[dict[str, Any]]:
    cik, rows = task
    assert _zip is not None
    try:
        data = json.loads(_zip.read(f"CIK{cik:010d}.json"))
        cf = CompanyFacts.from_json(data)
    except (KeyError, ValueError) as exc:
        logger.warning("no usable facts for CIK %d: %s", cik, exc)
        return []
    return company_features(cf, rows)


def build_features(zip_path: Path, periodic: pl.DataFrame, *, workers: int = 4) -> pl.DataFrame:
    with zipfile.ZipFile(zip_path) as zf:
        have = set(zf.namelist())
    tasks = [
        (cik, list(g.select("accession_number", "form", "filing_date", "report_date").iter_rows()))
        for (cik,), g in periodic.group_by("cik")
        if f"CIK{cik:010d}.json" in have
    ]
    logger.info("computing features for %d companies", len(tasks))
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(str(zip_path),)) as pool:
        for i, part in enumerate(pool.map(_work, tasks, chunksize=16), 1):
            rows.extend(part)
            if i % 1000 == 0:
                logger.info("%d/%d companies", i, len(tasks))
    schema = {"cik": pl.Int64, "accession_number": pl.String, **{f: pl.Float64 for f in FEATURES}}
    return pl.DataFrame(rows, schema=schema, orient="row") if rows else pl.DataFrame(schema=schema)
