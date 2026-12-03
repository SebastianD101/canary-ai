"""EDGAR bulk files: one download instead of one API call per company.

`submissions.zip` and `companyfacts.zip` each hold one JSON file per filer
(several GB in total). They are refreshed nightly by the SEC. We use them to
build the training universe, which must include companies that stopped
filing, without making hundreds of thousands of requests.

Usage:
    uv run python -m canaryai.edgar.bulk download [submissions|companyfacts|all]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import zipfile
from collections.abc import Iterator
from email.utils import formatdate
from pathlib import Path
from typing import Any, Literal

from canaryai.config import Settings
from canaryai.edgar.http import EdgarHttp
from canaryai.edgar.models import CompanyFacts, CompanySubmissions

logger = logging.getLogger(__name__)

BulkName = Literal["submissions", "companyfacts"]
BULK_NAMES: tuple[BulkName, ...] = ("submissions", "companyfacts")
# The two zips live in different folders (the bulkdata/ path 403s for companyfacts).
_BULK_URLS: dict[BulkName, str] = {
    "submissions": "https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip",
    "companyfacts": "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip",
}
_CHUNK = 1 << 20  # 1 MiB
_LOG_EVERY = 256 << 20  # log progress every 256 MiB


def bulk_url(name: BulkName) -> str:
    return _BULK_URLS[name]


def download_bulk(http: EdgarHttp, name: BulkName, dest_dir: Path) -> tuple[Path, bool]:
    """Download `<name>.zip` into `dest_dir`; returns (path, downloaded).

    If a copy exists, sends If-Modified-Since with its mtime and skips the
    download on 304. Streams to a `.part` file and renames on success, so an
    interrupted download never leaves a corrupt zip behind.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{name}.zip"
    headers = {}
    if dest.exists():
        headers["If-Modified-Since"] = formatdate(dest.stat().st_mtime, usegmt=True)

    part = dest.with_suffix(".zip.part")
    with http.stream(bulk_url(name), headers=headers) as response:
        if response.status_code == 304:
            logger.info("%s.zip is up to date", name)
            return dest, False
        written = 0
        with part.open("wb") as fh:
            for chunk in response.iter_bytes(_CHUNK):
                fh.write(chunk)
                written += len(chunk)
                if written % _LOG_EVERY < len(chunk):
                    logger.info("%s.zip: %d MiB", name, written >> 20)
    if not zipfile.is_zipfile(part):
        part.unlink()
        raise ValueError(f"Downloaded {name}.zip is not a valid zip file")
    os.replace(part, dest)
    logger.info("Downloaded %s.zip (%d MiB)", name, written >> 20)
    return dest, True


def _load(zf: zipfile.ZipFile, member: str) -> Any | None:
    try:
        return json.loads(zf.read(member))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        logger.warning("Skipping unreadable %s: %s", member, exc)
        return None


def iter_submissions(zip_path: Path) -> Iterator[CompanySubmissions]:
    """Yield one CompanySubmissions per filer, with older pages merged in.

    Reads one member at a time, so memory stays flat regardless of zip size.
    """
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        for member in sorted(names):
            if "-submissions-" in member or not member.endswith(".json"):
                continue  # page files are merged into their main file below
            main = _load(zf, member)
            if not main or "cik" not in main:
                continue
            pages = []
            for page_name in CompanySubmissions.older_page_names(main):
                if page_name in names and (page := _load(zf, page_name)) is not None:
                    pages.append(page)
            yield CompanySubmissions.from_json(main, pages)


def iter_company_facts(zip_path: Path) -> Iterator[CompanyFacts]:
    with zipfile.ZipFile(zip_path) as zf:
        for member in sorted(zf.namelist()):
            data = _load(zf, member) if member.endswith(".json") else None
            if not data or "facts" not in data or "cik" not in data:
                continue
            yield CompanyFacts.from_json(data)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    dl = sub.add_parser("download", help="download bulk zips into <data_dir>/bulk")
    dl.add_argument("which", choices=[*BULK_NAMES, "all"], nargs="?", default="all")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = Settings()
    names = BULK_NAMES if args.which == "all" else (args.which,)
    with EdgarHttp(settings.require_sec_contact_email(), timeout=300) as http:
        for name in names:
            download_bulk(http, name, settings.data_dir / "bulk")


if __name__ == "__main__":
    main()
