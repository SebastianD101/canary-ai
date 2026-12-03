"""Typed views of EDGAR JSON (submissions, company facts, ticker map)."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from datetime import date, datetime
from typing import Any, NamedTuple

from pydantic import BaseModel, ConfigDict, field_validator

ARCHIVES = "https://www.sec.gov/Archives/edgar/data"


class Filing(BaseModel):
    model_config = ConfigDict(frozen=True)

    cik: int
    accession_number: str  # e.g. "0001193125-23-271902"
    form: str  # e.g. "8-K", "10-Q", "8-K/A"
    filing_date: date
    report_date: date | None = None
    acceptance_datetime: datetime | None = None
    primary_document: str = ""
    items: tuple[str, ...] = ()  # 8-K items, e.g. ("1.03", "2.04")

    @field_validator("report_date", "acceptance_datetime", mode="before")
    @classmethod
    def _blank_is_none(cls, v: Any) -> Any:
        return v or None

    @field_validator("items", mode="before")
    @classmethod
    def _split_items(cls, v: Any) -> Any:
        if isinstance(v, str):
            return tuple(x.strip() for x in v.split(",") if x.strip())
        return v or ()

    @property
    def accession_no_dashes(self) -> str:
        return self.accession_number.replace("-", "")

    @property
    def folder_url(self) -> str:
        return f"{ARCHIVES}/{self.cik}/{self.accession_no_dashes}"

    @property
    def primary_document_url(self) -> str | None:
        if not self.primary_document:
            return None
        return f"{self.folder_url}/{self.primary_document}"


# Submissions JSON stores filings column-wise; map its keys to Filing fields.
_COLUMNS = {
    "accessionNumber": "accession_number",
    "form": "form",
    "filingDate": "filing_date",
    "reportDate": "report_date",
    "acceptanceDateTime": "acceptance_datetime",
    "primaryDocument": "primary_document",
    "items": "items",
}


def filings_from_columns(cik: int, columns: Mapping[str, Sequence[Any]]) -> list[Filing]:
    """Parse one column-oriented block ("recent" or an older page file)."""
    n = len(columns.get("accessionNumber", ()))
    out = []
    for i in range(n):
        row = {field: columns[key][i] for key, field in _COLUMNS.items() if key in columns}
        out.append(Filing(cik=cik, **row))
    return out


def merge_filings(blocks: Iterable[Iterable[Filing]]) -> tuple[Filing, ...]:
    """Merge blocks, drop duplicate accessions, sort chronologically (oldest first)."""
    by_accession: dict[str, Filing] = {}
    for block in blocks:
        for f in block:
            by_accession.setdefault(f.accession_number, f)
    return tuple(sorted(by_accession.values(), key=lambda f: (f.filing_date, f.accession_number)))


class CompanySubmissions(BaseModel):
    model_config = ConfigDict(frozen=True)

    cik: int
    name: str
    tickers: tuple[str, ...] = ()
    exchanges: tuple[str | None, ...] = ()
    sic: str | None = None
    sic_description: str | None = None
    filings: tuple[Filing, ...] = ()

    @field_validator("sic", mode="before")
    @classmethod
    def _blank_sic(cls, v: Any) -> Any:
        return v or None

    @classmethod
    def from_json(
        cls, main: Mapping[str, Any], older_pages: Iterable[Mapping[str, Any]] = ()
    ) -> CompanySubmissions:
        """Build from the main submissions JSON plus its older page files."""
        cik = int(main["cik"])
        recent = main.get("filings", {}).get("recent", {})
        blocks = [filings_from_columns(cik, recent)]
        blocks += [filings_from_columns(cik, page) for page in older_pages]
        return cls(
            cik=cik,
            name=main.get("name", ""),
            tickers=main.get("tickers") or (),
            exchanges=main.get("exchanges") or (),
            sic=main.get("sic"),
            sic_description=main.get("sicDescription"),
            filings=merge_filings(blocks),
        )

    @staticmethod
    def older_page_names(main: Mapping[str, Any]) -> list[str]:
        return [f["name"] for f in main.get("filings", {}).get("files", [])]


class Fact(NamedTuple):
    """One reported XBRL value. A NamedTuple, not a model: there are millions."""

    taxonomy: str
    concept: str
    unit: str
    start: date | None
    end: date
    value: float
    accession_number: str
    fiscal_year: int | None
    fiscal_period: str | None
    form: str
    filed: date  # when this value became public: the key to as-of (leak-free) features
    frame: str | None


class CompanyFacts(BaseModel):
    """Company facts JSON, kept raw; iterate with `facts()`."""

    model_config = ConfigDict(frozen=True)

    cik: int
    entity_name: str
    raw: dict[str, Any]

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> CompanyFacts:
        return cls(
            cik=int(data["cik"]), entity_name=data.get("entityName", ""), raw=dict(data["facts"])
        )

    def facts(
        self, concepts: Iterable[str] | None = None, *, taxonomy: str = "us-gaap"
    ) -> Iterator[Fact]:
        wanted = set(concepts) if concepts is not None else None
        for concept, body in self.raw.get(taxonomy, {}).items():
            if wanted is not None and concept not in wanted:
                continue
            for unit, rows in body.get("units", {}).items():
                for r in rows:
                    yield Fact(
                        taxonomy=taxonomy,
                        concept=concept,
                        unit=unit,
                        start=date.fromisoformat(r["start"]) if r.get("start") else None,
                        end=date.fromisoformat(r["end"]),
                        value=float(r["val"]),
                        accession_number=r["accn"],
                        fiscal_year=r.get("fy"),
                        fiscal_period=r.get("fp"),
                        form=r.get("form", ""),
                        filed=date.fromisoformat(r["filed"]),
                        frame=r.get("frame"),
                    )


class TickerEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    cik: int
    ticker: str
    title: str


def normalize_ticker(ticker: str) -> str:
    """SEC writes share classes with a dash: BRK.B -> BRK-B."""
    return ticker.strip().upper().replace(".", "-")


def parse_ticker_map(data: Mapping[str, Mapping[str, Any]]) -> dict[str, TickerEntry]:
    out: dict[str, TickerEntry] = {}
    for row in data.values():
        entry = TickerEntry(cik=row["cik_str"], ticker=row["ticker"], title=row["title"])
        out.setdefault(normalize_ticker(entry.ticker), entry)
    return out
