"""Scan the bulk submissions.zip for recent 8-K items across all filers.

Used to find visibly stressed companies for the watchlist, with zero API
calls. Reads only the "recent" block of each filer's main file (the ~1000
latest filings), which always covers the last few months, and parses its
columns directly instead of building full models: the zip holds ~1M filers.
"""

from __future__ import annotations

import json
import logging
import zipfile
from collections.abc import Iterable, Iterator
from datetime import date
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from canaryai.edgar.models import ARCHIVES
from canaryai.signals.items import EIGHT_K_FORMS

logger = logging.getLogger(__name__)
_LOG_EVERY = 100_000


class ItemHit(BaseModel):
    """One 8-K that reported at least one of the wanted items."""

    model_config = ConfigDict(frozen=True)

    cik: int
    company: str
    tickers: tuple[str, ...]
    exchanges: tuple[str | None, ...]
    form: str
    filing_date: date
    accession_number: str
    items: tuple[str, ...]  # all items on the filing
    matched: tuple[str, ...]  # the wanted ones
    primary_document: str

    @property
    def is_listed(self) -> bool:
        return any(self.exchanges)

    @property
    def source_url(self) -> str:
        folder = f"{ARCHIVES}/{self.cik}/{self.accession_number.replace('-', '')}"
        return f"{folder}/{self.primary_document}"


def hits_in_submissions(main: dict, items: frozenset[str], since: date) -> Iterator[ItemHit]:
    """Matching 8-Ks in one filer's main submissions JSON."""
    recent = main.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    since_iso = since.isoformat()  # ISO dates compare correctly as strings
    for i, form in enumerate(forms):
        if form not in EIGHT_K_FORMS or recent["filingDate"][i] < since_iso:
            continue
        filed_items = tuple(x.strip() for x in recent["items"][i].split(",") if x.strip())
        matched = tuple(x for x in filed_items if x in items)
        if not matched:
            continue
        yield ItemHit(
            cik=int(main["cik"]),
            company=main.get("name", ""),
            tickers=tuple(main.get("tickers") or ()),
            exchanges=tuple(main.get("exchanges") or ()),
            form=form,
            filing_date=date.fromisoformat(recent["filingDate"][i]),
            accession_number=recent["accessionNumber"][i],
            items=filed_items,
            matched=matched,
            primary_document=recent["primaryDocument"][i],
        )


def scan_submissions_zip(zip_path: Path, items: Iterable[str], since: date) -> Iterator[ItemHit]:
    """All 8-Ks filed on or after `since` reporting any of `items`, filer by filer."""
    wanted = frozenset(items)
    with zipfile.ZipFile(zip_path) as zf:
        members = [n for n in zf.namelist() if n.endswith(".json") and "-submissions-" not in n]
        for n, member in enumerate(members, 1):
            if n % _LOG_EVERY == 0:
                logger.info("scanned %d/%d filers", n, len(members))
            raw = zf.read(member)
            if b"8-K" not in raw:  # cheap skip: most filers never file an 8-K
                continue
            try:
                main = json.loads(raw)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                logger.warning("Skipping unreadable %s: %s", member, exc)
                continue
            if "cik" in main:
                yield from hits_in_submissions(main, wanted, since)
