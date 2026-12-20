from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from canaryai.watchlist import DEFAULT_PATH, MAX_SIZE, Watchlist, load_watchlist

REPO = Path(__file__).resolve().parents[1]


def entry(i: int, group: str = "control") -> dict:
    return {"ticker": f"t{i}", "cik": i + 1, "name": f"Co {i}", "group": group}


def test_committed_watchlist_is_valid():
    wl = load_watchlist(REPO / DEFAULT_PATH)
    assert len(wl.companies) == MAX_SIZE
    stressed = wl.group("stressed")
    assert len(stressed) >= 3, "the demo needs some stressed names to produce alerts"
    flagged = stressed + wl.group("false_alarm")
    assert all(c.reason for c in flagged), "stressed/false_alarm names must cite the filing"
    assert len(wl.group("false_alarm")) >= 1
    assert len(wl.group("control")) >= 10


def test_tickers_are_normalized():
    wl = Watchlist.model_validate({"as_of": "2026-12-14", "companies": [
        {"ticker": "brk.b", "cik": 1067983, "name": "Berkshire", "group": "control"}
    ]})  # fmt: skip
    assert wl.companies[0].ticker == "BRK-B"


def test_rejects_more_than_max():
    companies = [entry(i) for i in range(MAX_SIZE + 1)]
    with pytest.raises(ValidationError, match="max 25"):
        Watchlist.model_validate({"as_of": "2026-12-14", "companies": companies})


@pytest.mark.parametrize(
    "dupe",
    [
        {"ticker": "t0", "cik": 99, "name": "x", "group": "control"},
        {"ticker": "zz", "cik": 1, "name": "x", "group": "control"},
    ],
)
def test_rejects_duplicates(dupe):
    with pytest.raises(ValidationError, match="duplicate"):
        Watchlist.model_validate({"as_of": "2026-12-14", "companies": [entry(0), dupe]})


def test_rejects_unknown_group_and_fields():
    with pytest.raises(ValidationError):
        Watchlist.model_validate({"as_of": "2026-12-14", "companies": [entry(0, "maybe")]})
    with pytest.raises(ValidationError):
        Watchlist.model_validate(
            {"as_of": "2026-12-14", "companies": [{**entry(0), "sector": "x"}]}
        )
