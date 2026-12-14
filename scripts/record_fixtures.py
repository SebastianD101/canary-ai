"""Record small, trimmed EDGAR responses as offline test fixtures.

Run once (needs SEC_CONTACT_EMAIL in .env), then commit tests/fixtures/edgar/:

    uv run python scripts/record_fixtures.py
    uv run python scripts/record_fixtures.py --documents-only   # just the 8-Ks

Fixtures are stored in the same URL-mirrored layout as the cache, so tests
can serve them with `FileCache(FIXTURES).path_for(url)`.

Companies:
- Apple (320193): healthy large-cap; has an older submissions page file.
- WeWork (1813756): 8-Ks with Item 1.03 (bankruptcy), 2.04 and 3.01.

8-K documents (stored whole, untrimmed): real examples for section splitting
and context tags, picked from scripts/scan_distress.py output. See DOCUMENTS.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from canaryai.edgar.cache import FileCache
from canaryai.edgar.client import (
    TICKERS_URL,
    EdgarClient,
    company_facts_url,
    submissions_page_url,
    submissions_url,
)
from canaryai.edgar.models import ARCHIVES

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "edgar"
DISTRESS_ITEMS = {"1.03", "2.04", "3.01"}
APPLE, WEWORK = 320193, 1813756
KEEP_TICKERS = {"AAPL", "BRK-B", "MSFT", "NVDA"}
KEEP_CONCEPTS = {"Assets", "LongTermDebtNoncurrent", "Liabilities"}

# (cik, accession, primary document, why it is a fixture)
DOCUMENTS = [
    (WEWORK, "0001193125-23-271902", "d522028d8k.htm", "1.03 chapter 11 + 2.04 acceleration"),
    (WEWORK, "0001193125-24-159419", "d803133d8k.htm", "1.03 plan effective; 12 items"),
    (WEWORK, "0001813756-23-000031", "we-20230412.htm", "3.01 NYSE bid price, iXBRL"),
    (1673481, "0001493152-26-047798", "form8-k.htm", "3.01 late 10-Q, 'not regained'"),
    (2002473, "0001628280-26-076185", "bow-20261130.htm", "3.01 after merger closed"),
    (1488039, "0001193125-26-054797", "atos-20260217.htm", "3.01 regained compliance"),
    (1637147, "0001104659-26-107972", "tm2625490d1_8k.htm", "3.01 voluntary, after delisting"),
    (1180262, "0001213900-26-051010", "ea0288353-8k_herbalife.htm", "2.04 note redemption"),
    (1503802, "0001193125-26-388621", "d94769d8k.htm", "2.04 missed payment, forbearance"),
    (861459, "0000861459-26-000006", "gva-20260218.htm", "metadata says 1.03; no such item"),
]

# Submissions fields we keep (drops filmNumber, size, etc. to keep fixtures small).
SUBMISSION_TOP_KEYS = ["cik", "name", "tickers", "exchanges", "sic", "sicDescription"]


def take_rows(columns: dict[str, list[Any]], keep: list[int]) -> dict[str, list[Any]]:
    return {key: [values[i] for i in keep] for key, values in columns.items()}


def pick_rows(columns: dict[str, list[Any]], n_plain: int) -> list[int]:
    """Keep every distress 8-K plus the first `n_plain` other filings."""
    forms, items = columns["form"], columns["items"]
    distress = [i for i, it in enumerate(items) if DISTRESS_ITEMS & set(it.split(","))]
    plain = [i for i in range(len(forms)) if i not in set(distress)][:n_plain]
    return sorted(set(distress) | set(plain))


def trim_submissions(main: dict[str, Any], n_plain: int) -> dict[str, Any]:
    recent = main["filings"]["recent"]
    out = {k: main.get(k) for k in SUBMISSION_TOP_KEYS}
    out["filings"] = {
        "recent": take_rows(recent, pick_rows(recent, n_plain)),
        "files": main["filings"]["files"],
    }
    return out


def trim_facts(facts: dict[str, Any], rows_per_unit: int) -> dict[str, Any]:
    gaap = facts["facts"]["us-gaap"]
    kept = {}
    for concept in KEEP_CONCEPTS & gaap.keys():
        body = gaap[concept]
        kept[concept] = {
            "label": body.get("label"),
            "units": {u: rows[-rows_per_unit:] for u, rows in body["units"].items()},
        }
    return {"cik": facts["cik"], "entityName": facts["entityName"], "facts": {"us-gaap": kept}}


def save(store: FileCache, url: str, payload: Any) -> None:
    path = store.put(url, json.dumps(payload, indent=1).encode())
    print(f"  {path.relative_to(FIXTURES)}  ({path.stat().st_size / 1024:.1f} KiB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Record trimmed EDGAR fixtures.")
    parser.add_argument(
        "--documents-only",
        action="store_true",
        help="record only the 8-K documents (leaves recorded JSON untouched)",
    )
    args = parser.parse_args()
    store = FileCache(FIXTURES)
    with EdgarClient.from_settings() as client:
        print("Recording fixtures into", FIXTURES)
        if not args.documents_only:
            record_json(client, store)
        for cik, accession, name, _why in DOCUMENTS:
            url = document_url(cik, accession, name)
            path = store.put(url, client.fetch_bytes(url, max_age=None))
            print(f"  {path.relative_to(FIXTURES)}  ({path.stat().st_size / 1024:.1f} KiB)")


def record_json(client: EdgarClient, store: FileCache) -> None:
    tickers = client.fetch_json(TICKERS_URL, max_age=client.ttl)
    save(store, TICKERS_URL, {k: v for k, v in tickers.items() if v["ticker"] in KEEP_TICKERS})

    apple = client.fetch_json(submissions_url(APPLE), max_age=client.ttl)
    save(store, submissions_url(APPLE), trim_submissions(apple, n_plain=12))
    for page in apple["filings"]["files"]:
        url = submissions_page_url(page["name"])
        columns = client.fetch_json(url, max_age=None)
        save(store, url, take_rows(columns, list(range(5))))

    wework = client.fetch_json(submissions_url(WEWORK), max_age=client.ttl)
    save(store, submissions_url(WEWORK), trim_submissions(wework, n_plain=10))

    facts = client.fetch_json(company_facts_url(APPLE), max_age=client.ttl)
    save(store, company_facts_url(APPLE), trim_facts(facts, rows_per_unit=6))


def document_url(cik: int, accession: str, name: str) -> str:
    return f"{ARCHIVES}/{cik}/{accession.replace('-', '')}/{name}"


if __name__ == "__main__":
    main()
