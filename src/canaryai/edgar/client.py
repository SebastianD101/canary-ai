"""High-level EDGAR client: typed, cached access to the endpoints we use."""

from __future__ import annotations

import json
from typing import Any

from canaryai.config import Settings
from canaryai.edgar.cache import ONE_DAY, FileCache
from canaryai.edgar.http import EdgarHttp
from canaryai.edgar.models import (
    CompanyFacts,
    CompanySubmissions,
    Filing,
    TickerEntry,
    normalize_ticker,
    parse_ticker_map,
)

DATA = "https://data.sec.gov"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"


def submissions_url(cik: int) -> str:
    return f"{DATA}/submissions/CIK{cik:010d}.json"


def submissions_page_url(name: str) -> str:
    return f"{DATA}/submissions/{name}"


def company_facts_url(cik: int) -> str:
    return f"{DATA}/api/xbrl/companyfacts/CIK{cik:010d}.json"


class UnknownTickerError(LookupError):
    pass


class EdgarClient:
    """Every call goes through the cache first, then the rate-limited HTTP layer.

    Freshness: submissions, company facts and the ticker map change daily, so
    they expire after `ttl` seconds. Filing documents never change once filed,
    so they are cached forever.
    """

    def __init__(self, http: EdgarHttp, cache: FileCache, *, ttl: float = ONE_DAY) -> None:
        self.http = http
        self.cache = cache
        self.ttl = ttl
        self._tickers: dict[str, TickerEntry] | None = None

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> EdgarClient:
        settings = settings or Settings()
        http = EdgarHttp(settings.require_sec_contact_email())
        return cls(http, FileCache(settings.cache_dir / "edgar"))

    def close(self) -> None:
        self.http.close()

    def __enter__(self) -> EdgarClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- raw access ------------------------------------------------------

    def fetch_bytes(self, url: str, *, max_age: float | None) -> bytes:
        cached = self.cache.get(url, max_age=max_age)
        if cached is not None:
            return cached
        data = self.http.get(url).content
        self.cache.put(url, data)
        return data

    def fetch_json(self, url: str, *, max_age: float | None) -> Any:
        return json.loads(self.fetch_bytes(url, max_age=max_age))

    # -- typed endpoints -------------------------------------------------

    def ticker_map(self) -> dict[str, TickerEntry]:
        if self._tickers is None:
            self._tickers = parse_ticker_map(self.fetch_json(TICKERS_URL, max_age=self.ttl))
        return self._tickers

    def ticker_to_cik(self, ticker: str) -> int:
        entry = self.ticker_map().get(normalize_ticker(ticker))
        if entry is None:
            raise UnknownTickerError(f"Ticker not in SEC ticker map: {ticker!r}")
        return entry.cik

    def get_submissions(self, cik: int, *, include_older: bool = True) -> CompanySubmissions:
        """All filings for a company, oldest first.

        EDGAR keeps the ~1000 most recent filings in the main file and splits
        older ones into page files; `include_older` fetches and merges those.
        """
        main = self.fetch_json(submissions_url(cik), max_age=self.ttl)
        pages = []
        if include_older:
            # Page files only ever cover past filings, so they never go stale.
            pages = [
                self.fetch_json(submissions_page_url(name), max_age=None)
                for name in CompanySubmissions.older_page_names(main)
            ]
        return CompanySubmissions.from_json(main, pages)

    def get_company_facts(self, cik: int) -> CompanyFacts:
        return CompanyFacts.from_json(self.fetch_json(company_facts_url(cik), max_age=self.ttl))

    def get_filing_document(self, filing: Filing) -> bytes:
        url = filing.primary_document_url
        if url is None:
            raise ValueError(f"Filing {filing.accession_number} has no primary document")
        return self.fetch_bytes(url, max_age=None)
