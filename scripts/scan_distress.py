"""List recent distress 8-Ks (Items 1.03, 2.04, 3.01) across all EDGAR filers.

Reads the local bulk submissions.zip (run `make bulk-download` first), so it
makes no API calls unless --tag is given. Use it to pick visibly stressed
companies for config/watchlist.yaml from real filings, not from memory.

    uv run python scripts/scan_distress.py --days 180 --csv data/distress_scan.csv
    uv run python scripts/scan_distress.py --days 180 --tag    # fetch + tag each 8-K
"""

from __future__ import annotations

import argparse
import csv
import logging
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

from canaryai.config import Settings
from canaryai.signals.items import DISTRESS_ITEMS
from canaryai.signals.scan import ItemHit, scan_submissions_zip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=int, default=180, help="look-back window (default 180)")
    parser.add_argument("--items", nargs="+", default=sorted(DISTRESS_ITEMS))
    parser.add_argument("--all", action="store_true", help="include filers with no exchange")
    parser.add_argument("--csv", type=Path, help="also write one row per 8-K to this file")
    parser.add_argument("--tag", action="store_true", help="fetch each 8-K and add context tags")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = Settings()
    since = date.today() - timedelta(days=args.days)
    zip_path = settings.data_dir / "bulk" / "submissions.zip"

    hits = [h for h in scan_submissions_zip(zip_path, args.items, since) if args.all or h.is_listed]
    tags: dict[str, tuple[str, ...]] = {}
    if args.tag:
        tags = tag_hits(hits)

    by_company: dict[int, list[ItemHit]] = defaultdict(list)
    for h in hits:
        by_company[h.cik].append(h)
    print(f"\n{len(hits)} 8-Ks from {len(by_company)} companies since {since}\n")
    rows = sorted(by_company.values(), key=lambda hs: max(h.filing_date for h in hs), reverse=True)
    for hs in rows:
        first = hs[0]
        ticker = ",".join(first.tickers) or "-"
        exch = ",".join(e or "-" for e in first.exchanges) or "-"
        print(f"{ticker:<12} {exch:<10} {first.company[:45]:<45}")
        for h in sorted(hs, key=lambda h: h.filing_date):
            tag_str = " ".join(tags.get(h.accession_number, ()))
            print(f"    {h.filing_date}  {'+'.join(h.matched):<16} {tag_str}")

    if args.csv:
        write_csv(args.csv, hits, tags)
        print(f"\nWrote {args.csv}")


def tag_hits(hits: list[ItemHit]) -> dict[str, tuple[str, ...]]:
    """Fetch each 8-K (cached) and tag its distress item sections."""
    from canaryai.edgar.client import EdgarClient
    from canaryai.signals.enrich import section_tags
    from canaryai.signals.sections import document_text, split_items

    out: dict[str, tuple[str, ...]] = {}
    with EdgarClient.from_settings() as client:
        for i, h in enumerate(hits, 1):
            if i % 50 == 0:
                logging.info("tagged %d/%d", i, len(hits))
            sections = split_items(document_text(client.fetch_bytes(h.source_url, max_age=None)))
            found: list[str] = []
            for item in h.matched:
                found += section_tags(item, sections)[1]
            out[h.accession_number] = tuple(dict.fromkeys(found))
    return out


def write_csv(path: Path, hits: list[ItemHit], tags: dict[str, tuple[str, ...]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["cik", "tickers", "exchanges", "company", "filing_date", "form",
                    "matched", "items", "tags", "accession_number", "url"])  # fmt: skip
        for h in sorted(hits, key=lambda h: (h.filing_date, h.cik)):
            w.writerow([
                h.cik, " ".join(h.tickers), " ".join(e or "" for e in h.exchanges), h.company,
                h.filing_date, h.form, " ".join(h.matched), " ".join(h.items),
                " ".join(tags.get(h.accession_number, ())), h.accession_number, h.source_url,
            ])  # fmt: skip


if __name__ == "__main__":
    main()
