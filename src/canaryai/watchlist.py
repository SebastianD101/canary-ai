"""The watchlist: the 25 companies the daily run monitors (config/watchlist.yaml).

Kept separate from the training universe. Each entry stores its CIK so the
daily run needs no ticker lookup, and `group` records why it is there:
`stressed` names were picked from recent distress 8-Ks (see
scripts/scan_distress.py) so the demo produces alerts; `false_alarm` names
have a scary-looking 8-K that the label rules do not count as distress (such as
a late-filing 3.01); `control` names are healthy companies that should stay
quiet.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from canaryai.edgar.models import normalize_ticker

DEFAULT_PATH = Path("config/watchlist.yaml")
MAX_SIZE = 25


class WatchlistEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    ticker: str
    cik: int = Field(gt=0)
    name: str
    group: Literal["stressed", "false_alarm", "control"]
    reason: str = ""  # for stressed/false_alarm names: the filing behind it

    @field_validator("ticker")
    @classmethod
    def _normalize(cls, v: str) -> str:
        return normalize_ticker(v)


class Watchlist(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    as_of: date  # when the list was built, for the README
    companies: tuple[WatchlistEntry, ...]

    @model_validator(mode="after")
    def _check(self) -> Watchlist:
        if len(self.companies) > MAX_SIZE:
            raise ValueError(f"watchlist has {len(self.companies)} companies; max {MAX_SIZE}")
        for attr in ("ticker", "cik"):
            values = [getattr(c, attr) for c in self.companies]
            dupes = {v for v in values if values.count(v) > 1}
            if dupes:
                raise ValueError(f"duplicate {attr}: {sorted(dupes)}")
        return self

    def group(self, name: str) -> list[WatchlistEntry]:
        return [c for c in self.companies if c.group == name]


def load_watchlist(path: Path = DEFAULT_PATH) -> Watchlist:
    return Watchlist.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
