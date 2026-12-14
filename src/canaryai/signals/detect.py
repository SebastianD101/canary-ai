"""Detect signals from submissions metadata: no document fetch, no LLM."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date
from typing import Literal

from canaryai.edgar.models import CompanySubmissions, Filing
from canaryai.signals.items import EIGHT_K_FORMS, FORMS, ITEMS, Severity, SignalSpec, base_form
from canaryai.signals.models import Signal


def _make(
    company: CompanySubmissions, filing: Filing, spec: SignalSpec, kind: Literal["item", "form"]
) -> Signal:
    return Signal(
        cik=company.cik,
        company=company.name,
        accession_number=filing.accession_number,
        form=filing.form,
        filing_date=filing.filing_date,
        kind=kind,
        code=spec.code,
        title=spec.title,
        category=spec.category,
        severity=spec.severity,
        is_amendment=filing.form.endswith("/A"),
        source_url=filing.primary_document_url,
    )


def signals_for_filing(company: CompanySubmissions, filing: Filing) -> list[Signal]:
    if filing.form in EIGHT_K_FORMS:
        # dict.fromkeys dedupes while keeping EDGAR's item order.
        return [
            _make(company, filing, ITEMS[item], "item")
            for item in dict.fromkeys(filing.items)
            if item in ITEMS
        ]
    spec = FORMS.get(base_form(filing.form))
    return [_make(company, filing, spec, "form")] if spec else []


def detect_signals(
    company: CompanySubmissions,
    *,
    since: date | None = None,
    until: date | None = None,
    min_severity: Severity = Severity.LOW,
    codes: Iterable[str] | None = None,
) -> list[Signal]:
    """All signals in a company's filings, oldest first.

    `since`/`until` are inclusive filing-date bounds. `codes` restricts to
    specific items or forms (e.g. the distress items).
    """
    wanted = set(codes) if codes is not None else None
    out = []
    for filing in company.filings:
        if since and filing.filing_date < since:
            continue
        if until and filing.filing_date > until:
            continue
        for signal in signals_for_filing(company, filing):
            if signal.severity < min_severity:
                continue
            if wanted is not None and signal.code not in wanted:
                continue
            out.append(signal)
    return out
