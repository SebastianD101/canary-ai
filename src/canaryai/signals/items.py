"""Catalog of credit-relevant 8-K items and filing forms.

8-K item numbers are the post-August-2004 scheme (e.g. "2.04"). Older 8-Ks use
a different numbering (Items 1-12) and EDGAR has no `items` metadata for them,
so they are out of scope here.

Severity is a prior for "how worried should a credit analyst be on seeing this
item alone", before reading the text. Context tags (see `tags.py`) refine it.
"""

from __future__ import annotations

from enum import IntEnum

from pydantic import BaseModel, ConfigDict


class Severity(IntEnum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4

    def __str__(self) -> str:
        return self.name.lower()


class SignalSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    code: str  # 8-K item number ("2.04") or form type ("NT 10-K")
    title: str
    category: str
    severity: Severity


def _spec(code: str, title: str, category: str, severity: Severity) -> tuple[str, SignalSpec]:
    return code, SignalSpec(code=code, title=title, category=category, severity=severity)


ITEMS: dict[str, SignalSpec] = dict(
    [
        _spec("1.01", "Entry into a Material Definitive Agreement", "agreement", Severity.LOW),
        _spec(
            "1.02", "Termination of a Material Definitive Agreement", "agreement", Severity.MEDIUM
        ),
        _spec("1.03", "Bankruptcy or Receivership", "bankruptcy", Severity.CRITICAL),
        _spec("1.05", "Material Cybersecurity Incidents", "operational", Severity.LOW),
        _spec(
            "2.03",
            "Creation of a Direct Financial Obligation or an Off-Balance Sheet Arrangement",
            "debt",
            Severity.LOW,
        ),
        _spec(
            "2.04",
            "Triggering Events That Accelerate or Increase a Direct Financial Obligation",
            "debt_acceleration",
            Severity.CRITICAL,
        ),
        _spec(
            "2.05",
            "Costs Associated with Exit or Disposal Activities",
            "restructuring",
            Severity.MEDIUM,
        ),
        _spec("2.06", "Material Impairments", "impairment", Severity.MEDIUM),
        _spec(
            "3.01",
            "Notice of Delisting or Failure to Satisfy a Continued Listing Rule",
            "delisting",
            Severity.HIGH,
        ),
        _spec(
            "3.03",
            "Material Modification to Rights of Security Holders",
            "capital_structure",
            Severity.LOW,
        ),
        _spec(
            "4.01", "Changes in Registrant's Certifying Accountant", "accounting", Severity.MEDIUM
        ),
        _spec(
            "4.02",
            "Non-Reliance on Previously Issued Financial Statements",
            "accounting",
            Severity.HIGH,
        ),
        _spec("5.01", "Changes in Control of Registrant", "control", Severity.LOW),
        _spec(
            "5.02", "Departure or Appointment of Directors or Officers", "governance", Severity.LOW
        ),
    ]
)

# Forms whose mere existence is a signal; no document text needed.
FORMS: dict[str, SignalSpec] = dict(
    [
        _spec(
            "NT 10-K", "Notification of Late Filing (annual report)", "late_filing", Severity.HIGH
        ),
        _spec(
            "NT 10-Q",
            "Notification of Late Filing (quarterly report)",
            "late_filing",
            Severity.HIGH,
        ),
        _spec(
            "25-NSE",
            "Exchange notice of removal from listing",
            "delisting",
            Severity.MEDIUM,
        ),
        _spec(
            "15-12B",
            "Termination of registration (exchange-listed)",
            "deregistration",
            Severity.MEDIUM,
        ),
        _spec("15-12G", "Termination of registration", "deregistration", Severity.MEDIUM),
        _spec("15-15D", "Suspension of reporting duty", "deregistration", Severity.MEDIUM),
    ]
)

# The items that define a distress event for labels (see CLAUDE.md).
DISTRESS_ITEMS = frozenset({"1.03", "2.04", "3.01"})

EIGHT_K_FORMS = frozenset({"8-K", "8-K/A"})


def base_form(form: str) -> str:
    """'NT 10-K/A' -> 'NT 10-K'; amendments share the spec of the original form."""
    return form.removesuffix("/A")
