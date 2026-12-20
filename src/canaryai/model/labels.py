"""Distress labels from 8-K items, with rule-based filters for non-distress cases.

A raw event is an 8-K reporting Item 1.03, 2.04 or 3.01. Raw labels are never
used directly: each 2.04 / 3.01 section is fetched once (cached), tagged with
the deterministic rules in `signals.tags`, and `filter_reason` drops the
obvious non-distress cases. An 8-K is a distress event if at least one of its
distress items survives.

The target for a 10-K / 10-Q row is "a distress event within HORIZON_DAYS
after the filing date".
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterable
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from canaryai.edgar.models import ARCHIVES
from canaryai.signals.enrich import section_tags
from canaryai.signals.items import DISTRESS_ITEMS
from canaryai.signals.sections import document_text, split_items

logger = logging.getLogger(__name__)

HORIZON_DAYS = 365
# Items whose text is checked before they count. A 1.03 (bankruptcy or
# receivership) always counts.
FILTERED_ITEMS = frozenset({"2.04", "3.01"})
FETCH_ERROR = "fetch_error"
EXCERPT_CHARS = 3000

# 3.01: a deficiency that says the company is in trouble.
DISTRESS_301 = frozenset({"bid_price", "market_value", "equity_deficit"})
# 3.01: benign causes. Merger, exchange transfer and late filing are the rules
# in the project brief; the rest are equally clear non-distress notices.
BENIGN_301 = frozenset(
    {"merger", "exchange_transfer", "late_filing", "voluntary_delisting", "spac_deadline"}
)
# 2.04: an actual default.
DEFAULT_204 = frozenset(
    {"bankruptcy_triggered", "payment_default", "default_notice", "covenant_breach", "forbearance"}
)
BENIGN_204 = frozenset({"change_of_control", "redemption"})


def filter_reason(item: str, tags: Iterable[str]) -> str | None:
    """Why this distress item is *not* a distress event, or None to keep it.

    Benign tags only win when no distress tag is present: a late-filing
    notice that also cites the $1 bid price rule is still distress.
    """
    t = set(tags)
    if item == "3.01":
        if "regained_compliance" in t:
            return "regained_compliance"
        if t & DISTRESS_301:
            return None
        if benign := sorted(t & BENIGN_301):
            return benign[0]
        if "governance" in t and not t - {"governance", "by_reference", "public_holders"}:
            return "governance"
        return None
    if item == "2.04":
        if t & DEFAULT_204:
            return None
        if benign := sorted(t & BENIGN_204):
            return benign[0]
        return None
    return None


def raw_events(eightk: pl.DataFrame) -> pl.DataFrame:
    """One row per (8-K, distress item) with the document URL."""
    return (
        eightk.with_columns(item=pl.col("items").str.split(","))
        .explode("item")
        .with_columns(pl.col("item").str.strip_chars())
        .filter(pl.col("item").is_in(sorted(DISTRESS_ITEMS)))
        .with_columns(
            url=pl.format(
                "{}/{}/{}/{}",
                pl.lit(ARCHIVES),
                pl.col("cik"),
                pl.col("accession_number").str.replace_all("-", ""),
                pl.col("primary_document"),
            )
        )
        .select("cik", "accession_number", "filing_date", "item", "url")
        .unique(["cik", "accession_number", "item"], keep="first", maintain_order=True)
    )


def tag_document(raw: bytes, items: Iterable[str]) -> dict[str, tuple[list[str], str]]:
    """Tags and a text excerpt for each item of one 8-K document."""
    sections = split_items(document_text(raw))
    out = {}
    for item in items:
        section, tags = section_tags(item, sections)
        out[item] = (tags, section.text[:EXCERPT_CHARS] if section else "")
    return out


def tag_events(events: pl.DataFrame, fetch: Callable[[str], bytes], store: Path) -> pl.DataFrame:
    """Tag the 2.04 / 3.01 rows of `events`, resuming from `store` (JSON lines).

    Returns `events` with `tags` and `excerpt` columns (null for 1.03 rows).
    Each document is fetched once (and cached by `fetch`); results are
    appended to `store` as they come, so an interrupted run loses nothing.
    """
    done: dict[tuple[str, str], dict] = {}
    if store.exists():
        for line in store.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            done[(rec["accession_number"], rec["item"])] = rec
    done_keys = pl.DataFrame(
        list(done) or None,
        schema={"accession_number": pl.String, "item": pl.String},
        orient="row",
    )
    todo = events.filter(pl.col("item").is_in(FILTERED_ITEMS)).join(
        done_keys, on=["accession_number", "item"], how="anti"
    )
    # Co-registrants file one document under several CIKs: fetch it once.
    by_doc = todo.group_by("accession_number", maintain_order=True).agg(
        pl.col("url").first(), pl.col("item").unique(maintain_order=True)
    )
    store.parent.mkdir(parents=True, exist_ok=True)
    with store.open("a", encoding="utf-8") as fh:
        for i, (accession, url, items) in enumerate(by_doc.iter_rows(), 1):
            if i % 100 == 0:
                logger.info("tagged %d/%d documents", i, by_doc.height)
            try:
                results = tag_document(fetch(url), items)
            except Exception as exc:  # a missing or unparseable document is a data fact
                logger.warning("could not tag %s: %s", url, exc)
                results = {item: ([FETCH_ERROR], "") for item in items}
            for item, (tags, excerpt) in results.items():
                rec = {
                    "accession_number": accession,
                    "item": item,
                    "tags": tags,
                    "excerpt": excerpt,
                }
                done[(accession, item)] = rec
                fh.write(json.dumps(rec) + "\n")
    tags = pl.DataFrame(
        [
            {"accession_number": a, "item": i, "tags": r["tags"], "excerpt": r["excerpt"]}
            for (a, i), r in done.items()
        ],
        schema={
            "accession_number": pl.String,
            "item": pl.String,
            "tags": pl.List(pl.String),
            "excerpt": pl.String,
        },
    )
    return events.join(tags, on=["accession_number", "item"], how="left")


def apply_filters(tagged: pl.DataFrame) -> pl.DataFrame:
    """Add `drop_reason` (null = kept) to tagged (8-K, item) rows.

    Untagged rows (`tags` null) must be 1.03s; anything else is a bug upstream.
    """
    missing = tagged.filter(pl.col("tags").is_null() & pl.col("item").is_in(FILTERED_ITEMS))
    if missing.height:
        raise ValueError(f"{missing.height} filtered items have no tags; run tagging first")
    reasons = [
        filter_reason(item, tags or ()) for item, tags in tagged.select("item", "tags").iter_rows()
    ]
    return tagged.with_columns(drop_reason=pl.Series(reasons, dtype=pl.String))


def distress_events(filtered: pl.DataFrame) -> pl.DataFrame:
    """One row per 8-K with at least one kept distress item."""
    return (
        filtered.filter(pl.col("drop_reason").is_null())
        .group_by("cik", "accession_number", "filing_date")
        .agg(pl.col("item").sort().str.join("+").alias("items"))
        .sort("cik", "filing_date")
    )


def label_rows(
    periodic: pl.DataFrame,
    events: pl.DataFrame,
    *,
    data_end: date,
    horizon_days: int = HORIZON_DAYS,
) -> pl.DataFrame:
    """Attach the target to 10-K / 10-Q rows and drop rows that can't be labeled.

    - target = 1 if a distress event falls in (filing_date, filing_date + horizon].
    - Rows on or after a company's first distress event are dropped: the
      company is already in distress, so there is nothing to predict.
    - Rows whose horizon ends after `data_end` are dropped: their outcome is
      not known yet (right-censoring).
    """
    first = events.group_by("cik").agg(first_event=pl.col("filing_date").min())
    horizon = timedelta(days=horizon_days)
    rows = (
        periodic.join(first, on="cik", how="left")
        .filter(pl.col("first_event").is_null() | (pl.col("filing_date") < pl.col("first_event")))
        .filter(pl.col("filing_date") + horizon <= data_end)
    )
    # Every row is before the first event, so "an event in the window" is
    # exactly "the first event is in the window".
    return rows.with_columns(
        target=(
            pl.col("first_event").is_not_null()
            & (pl.col("first_event") <= pl.col("filing_date") + horizon)
        ).cast(pl.Int8),
        days_to_event=(pl.col("first_event") - pl.col("filing_date")).dt.total_days(),
    )
