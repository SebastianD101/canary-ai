"""The Signal: one credit-relevant fact about one filing."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict

from canaryai.signals.items import Severity


class Signal(BaseModel):
    """A credit-relevant 8-K item or filing form.

    Built from submissions metadata alone; `tags`, `excerpt` and `span` are
    filled in later from the filing text when it has been fetched.
    """

    model_config = ConfigDict(frozen=True)

    cik: int
    company: str
    accession_number: str
    form: str
    filing_date: date
    kind: Literal["item", "form"]
    code: str  # "2.04" for an 8-K item, the form type for a form signal
    title: str
    category: str
    severity: Severity
    is_amendment: bool
    source_url: str | None
    tags: tuple[str, ...] = ()
    excerpt: str | None = None  # the item's section text, when found
    span: tuple[int, int] | None = None  # excerpt offsets in the normalized document text

    @property
    def key(self) -> str:
        """Stable id: one signal per (filing, code)."""
        return f"{self.accession_number}:{self.code}"
