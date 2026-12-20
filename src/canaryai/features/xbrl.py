"""As-of XBRL features: only values public on the filing date being scored.

Every XBRL fact carries `filed`, the date it became public. The same value
(concept + period) is often reported again later, sometimes restated. For a
row filed on day D, a lookup only sees facts with `filed <= D`, and among
those takes the most recently filed version. A restatement filed after D can
therefore never leak into the features of a filing made on D.

Balance-sheet items are read at the filing's period end. Flow items (revenue,
income, cash flow, interest) use the latest ~12-month period ending on or
before the period end that was public by D: the last fiscal year for most
10-Qs, the current one for 10-Ks. Simple, leak-free, and slightly stale for
10-Qs, which is an accepted trade-off.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, timedelta

from canaryai.edgar.models import CompanyFacts, Fact

ANNUAL_DAYS = (350, 380)  # a "12-month" duration, allowing 52/53-week years
YEAR_AGO = (335, 395)  # how far apart two "consecutive years" may be
# Clip bounds: shells with near-zero assets and tagging errors produce ratios in
# the millions. Trees don't care, but the logistic baseline would.
LEVERAGE_MAX = 10.0
LAG_MAX = 730

# First concept present wins.
ASSETS = ("Assets",)
LIABILITIES = ("Liabilities",)
LIABILITIES_AND_EQUITY = ("LiabilitiesAndStockholdersEquity",)
EQUITY = (
    "StockholdersEquity",
    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
)
ASSETS_CURRENT = ("AssetsCurrent",)
LIABILITIES_CURRENT = ("LiabilitiesCurrent",)
CASH = (
    "CashAndCashEquivalentsAtCarryingValue",
    "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
    "Cash",
)
DEBT = ("LongTermDebt", "DebtInstrumentCarryingAmount", "LongTermDebtNoncurrent")
REVENUE = (
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "SalesRevenueNet",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
)
OPERATING_INCOME = ("OperatingIncomeLoss",)
NET_INCOME = ("NetIncomeLoss", "ProfitLoss")
INTEREST = ("InterestExpense", "InterestExpenseDebt", "InterestExpenseNonoperating")
CFO = (
    "NetCashProvidedByUsedInOperatingActivities",
    "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
)

CONCEPTS = frozenset(
    ASSETS
    + LIABILITIES
    + LIABILITIES_AND_EQUITY
    + EQUITY
    + ASSETS_CURRENT
    + LIABILITIES_CURRENT
    + CASH
    + DEBT
    + REVENUE
    + OPERATING_INCOME
    + NET_INCOME
    + INTEREST
    + CFO
)

FEATURES = (
    "log_assets",
    "liab_to_assets",
    "debt_to_assets",
    "current_ratio",
    "cash_to_assets",
    "neg_equity",
    "roa",
    "interest_coverage",
    "cfo_to_liab",
    "revenue_growth",
    "leverage_change",
    "filing_lag_days",
    "is_10k",
)


@dataclass(frozen=True)
class Versions:
    """All reported versions of one value, sorted by filed date."""

    filed: tuple[date, ...]
    values: tuple[float, ...]

    def as_of(self, d: date) -> float | None:
        i = bisect_right(self.filed, d)
        return self.values[i - 1] if i else None


class FactIndex:
    """One company's USD facts, indexed by concept and period for as-of lookups."""

    def __init__(self, facts: Iterable[Fact]) -> None:
        raw: dict[str, dict[tuple[date | None, date], list[tuple[date, float]]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for f in facts:
            if f.unit == "USD":
                raw[f.concept][(f.start, f.end)].append((f.filed, f.value))
        # concept -> sorted instant ends, and parallel Versions
        self._instants: dict[str, tuple[list[date], list[Versions]]] = {}
        # concept -> annual periods sorted by end: (ends, starts, Versions)
        self._annual: dict[str, tuple[list[date], list[Versions]]] = {}
        lo, hi = ANNUAL_DAYS
        for concept, periods in raw.items():
            inst, ann = [], []
            for (start, end), versions in periods.items():
                versions.sort()
                v = Versions(tuple(x[0] for x in versions), tuple(x[1] for x in versions))
                if start is None:
                    inst.append((end, v))
                elif lo <= (end - start).days <= hi:
                    ann.append((end, v))
            inst.sort(key=lambda x: x[0])
            ann.sort(key=lambda x: x[0])
            self._instants[concept] = ([e for e, _ in inst], [v for _, v in inst])
            self._annual[concept] = ([e for e, _ in ann], [v for _, v in ann])

    @classmethod
    def from_company_facts(cls, cf: CompanyFacts) -> FactIndex:
        return cls(cf.facts(CONCEPTS))

    def instant(self, concepts: Sequence[str], end: date, asof: date) -> float | None:
        """Balance at exactly `end`, as known on `asof`."""
        for c in concepts:
            ends, versions = self._instants.get(c, ([], []))
            i = bisect_left(ends, end)
            if i < len(ends) and ends[i] == end and (v := versions[i].as_of(asof)) is not None:
                return v
        return None

    def instant_near(
        self, concepts: Sequence[str], target: date, asof: date, tolerance: int = 30
    ) -> float | None:
        """Balance at the period end closest to `target` (within `tolerance` days)."""
        for c in concepts:
            ends, versions = self._instants.get(c, ([], []))
            lo = bisect_left(ends, target - timedelta(days=tolerance))
            hi = bisect_right(ends, target + timedelta(days=tolerance))
            best = None
            for i in range(lo, hi):
                v = versions[i].as_of(asof)
                if v is not None:
                    gap = abs((ends[i] - target).days)
                    if best is None or gap < best[0]:
                        best = (gap, v)
            if best is not None:
                return best[1]
        return None

    def latest_instant_end(self, concepts: Sequence[str], asof: date) -> date | None:
        """The most recent balance-sheet date public on `asof` (fallback period end)."""
        for c in concepts:
            ends, versions = self._instants.get(c, ([], []))
            for i in range(bisect_right(ends, asof) - 1, -1, -1):
                if versions[i].as_of(asof) is not None:
                    return ends[i]
        return None

    def annual(
        self, concepts: Sequence[str], end_max: date, asof: date
    ) -> tuple[date, float] | None:
        """Latest ~12-month value ending on or before `end_max`, as known on `asof`."""
        for c in concepts:
            ends, versions = self._annual.get(c, ([], []))
            for i in range(bisect_right(ends, end_max) - 1, -1, -1):
                v = versions[i].as_of(asof)
                if v is not None:
                    return ends[i], v
        return None


def _ratio(num: float | None, den: float | None) -> float:
    if num is None or den is None or den <= 0:
        return math.nan
    return num / den


def _clip(x: float, lo: float, hi: float) -> float:
    return x if math.isnan(x) else min(max(x, lo), hi)


def row_features(
    idx: FactIndex, *, form: str, filing_date: date, report_date: date
) -> dict[str, float] | None:
    """Features for one 10-K / 10-Q, or None if total assets is unknown."""
    asof, end = filing_date, report_date
    assets = idx.instant(ASSETS, end, asof)
    if assets is None or assets <= 0:
        return None
    equity = idx.instant(EQUITY, end, asof)
    liabilities = idx.instant(LIABILITIES, end, asof)
    if liabilities is None and equity is not None:
        total = idx.instant(LIABILITIES_AND_EQUITY, end, asof)
        liabilities = total - equity if total is not None else None
    leverage = _clip(_ratio(liabilities, assets), 0.0, LEVERAGE_MAX)

    prior_assets = idx.instant_near(ASSETS, end - timedelta(days=365), asof)
    prior_liab = idx.instant_near(LIABILITIES, end - timedelta(days=365), asof)
    prior_leverage = _clip(_ratio(prior_liab, prior_assets), 0.0, LEVERAGE_MAX)

    def annual_value(concepts: Sequence[str]) -> float | None:
        hit = idx.annual(concepts, end, asof)
        return hit[1] if hit else None

    revenue_growth = math.nan
    rev = idx.annual(REVENUE, end, asof)
    if rev is not None:
        lo, hi = YEAR_AGO
        prev = idx.annual(REVENUE, rev[0] - timedelta(days=lo), asof)
        if prev is not None and lo <= (rev[0] - prev[0]).days <= hi and prev[1] > 0:
            revenue_growth = _clip(rev[1] / prev[1] - 1, -1.0, 10.0)

    interest = annual_value(INTEREST)
    op_income = annual_value(OPERATING_INCOME)
    coverage = math.nan
    if interest is not None and interest > 0 and op_income is not None:
        coverage = _clip(op_income / interest, -50.0, 50.0)

    return {
        "log_assets": math.log10(assets),
        "liab_to_assets": leverage,
        "debt_to_assets": _clip(_ratio(idx.instant(DEBT, end, asof), assets), 0.0, LEVERAGE_MAX),
        "current_ratio": _clip(
            _ratio(
                idx.instant(ASSETS_CURRENT, end, asof), idx.instant(LIABILITIES_CURRENT, end, asof)
            ),
            0.0,
            50.0,
        ),
        "cash_to_assets": _clip(_ratio(idx.instant(CASH, end, asof), assets), 0.0, 1.0),
        "neg_equity": math.nan if equity is None else float(equity < 0),
        "roa": _clip(_ratio(annual_value(NET_INCOME), assets), -5.0, 5.0),
        "interest_coverage": coverage,
        "cfo_to_liab": _clip(_ratio(annual_value(CFO), liabilities), -10.0, 10.0),
        "revenue_growth": revenue_growth,
        "leverage_change": leverage - prior_leverage,
        "filing_lag_days": float(min((filing_date - report_date).days, LAG_MAX)),
        "is_10k": float(form == "10-K"),
    }
