"""Label-noise check: a random sample of filtered distress labels, judged by hand.

The sample is drawn from each company's *first* filtered distress event since
2010, because first events are what define the targets. Item text comes from
the tagging store; 1.03 sections (never tagged) are fetched here, cached.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from pathlib import Path

import polars as pl

from canaryai.labeling import LabelItem
from canaryai.model.labels import EXCERPT_CHARS
from canaryai.model.universe import START
from canaryai.signals.sections import document_text, find_section, split_items

SAMPLE_SIZE = 50
SEED = 20261219
QUESTION = (
    "Is this a genuine credit-distress event: bankruptcy or receivership, a debt "
    "default or acceleration, or a listing deficiency caused by financial weakness "
    "(price, market value, equity)?"
)


def first_events(events: pl.DataFrame) -> pl.DataFrame:
    return (
        events.sort("filing_date")
        .group_by("cik", maintain_order=True)
        .first()
        .filter(pl.col("filing_date") >= START)
        .unique("accession_number", keep="first")  # co-registrants: one document, one item
        .sort("cik", "filing_date")
    )


def draw(events: pl.DataFrame, n: int = SAMPLE_SIZE, seed: int = SEED) -> pl.DataFrame:
    """A reproducible random sample of first events."""
    pool = first_events(events)
    idx = sorted(random.Random(seed).sample(range(pool.height), min(n, pool.height)))
    return pool[idx]


def read_excerpts(store: Path) -> dict[tuple[str, str], tuple[list[str], str]]:
    out = {}
    for line in store.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        out[(rec["accession_number"], rec["item"])] = (rec["tags"], rec["excerpt"])
    return out


def build_items(
    sample: pl.DataFrame,
    filtered: pl.DataFrame,
    companies: pl.DataFrame,
    excerpts: dict[tuple[str, str], tuple[list[str], str]],
    fetch: Callable[[str], bytes],
) -> list[LabelItem]:
    names = dict(companies.select("cik", "name").iter_rows())
    kept = filtered.filter(pl.col("drop_reason").is_null())
    items = []
    for cik, accession, filing_date, item_codes in sample.select(
        "cik", "accession_number", "filing_date", "items"
    ).iter_rows():
        rows = kept.filter(pl.col("accession_number") == accession)
        url = rows["url"][0]
        parts = []
        sections = None
        for code in item_codes.split("+"):
            tags, text = excerpts.get((accession, code), ([], ""))
            if not text:
                if sections is None:
                    sections = split_items(document_text(fetch(url)))
                section = find_section(sections, code)
                text = section.text[:EXCERPT_CHARS] if section else "(section not found)"
            tag_str = f"  tags: {' '.join(tags)}" if tags else ""
            parts.append(f"Item {code}{tag_str}\n{text}")
        items.append(
            LabelItem(
                id=accession,
                question=QUESTION,
                header=f"{names.get(cik, cik)} (CIK {cik})  8-K filed {filing_date}  "
                f"items {item_codes}\n{url}",
                text="\n\n".join(parts),
            )
        )
    return items
