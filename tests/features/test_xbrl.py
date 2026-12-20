from __future__ import annotations

import math
from datetime import date

import pytest

from canaryai.edgar.models import Fact
from canaryai.features.build import company_features
from canaryai.features.xbrl import FEATURES, FactIndex, row_features

FY_END = date(2022, 12, 31)
FILED = date(2023, 3, 1)  # the 10-K for FY2022


def fact(concept, value, end, filed, start=None, unit="USD", accn="a") -> Fact:
    return Fact(
        "us-gaap", concept, unit, start, end, float(value), accn, None, None, "10-K", filed, None
    )


def year(concept, value, end, filed) -> Fact:
    return fact(concept, value, end, filed, start=date(end.year, 1, 1))


def base_facts() -> list[Fact]:
    prior_end = date(2021, 12, 31)
    return [
        fact("Assets", 1000, FY_END, FILED),
        fact("Liabilities", 600, FY_END, FILED),
        fact("StockholdersEquity", 400, FY_END, FILED),
        fact("AssetsCurrent", 300, FY_END, FILED),
        fact("LiabilitiesCurrent", 150, FY_END, FILED),
        fact("CashAndCashEquivalentsAtCarryingValue", 100, FY_END, FILED),
        fact("LongTermDebt", 250, FY_END, FILED),
        fact("Assets", 900, prior_end, date(2022, 3, 1)),
        fact("Liabilities", 450, prior_end, date(2022, 3, 1)),
        year("Revenues", 1200, FY_END, FILED),
        year("Revenues", 1000, prior_end, date(2022, 3, 1)),
        year("OperatingIncomeLoss", 90, FY_END, FILED),
        year("InterestExpense", 30, FY_END, FILED),
        year("NetIncomeLoss", 50, FY_END, FILED),
        year("NetCashProvidedByUsedInOperatingActivities", 120, FY_END, FILED),
    ]


def features(facts, filing_date=FILED, report_date=FY_END, form="10-K"):
    return row_features(
        FactIndex(facts), form=form, filing_date=filing_date, report_date=report_date
    )


def test_features_from_one_filing():
    f = features(base_facts())
    assert f is not None
    assert set(f) == set(FEATURES)
    assert f["log_assets"] == pytest.approx(3.0)
    assert f["liab_to_assets"] == pytest.approx(0.6)
    assert f["debt_to_assets"] == pytest.approx(0.25)
    assert f["current_ratio"] == pytest.approx(2.0)
    assert f["cash_to_assets"] == pytest.approx(0.1)
    assert f["neg_equity"] == 0.0
    assert f["roa"] == pytest.approx(0.05)
    assert f["interest_coverage"] == pytest.approx(3.0)
    assert f["cfo_to_liab"] == pytest.approx(0.2)
    assert f["revenue_growth"] == pytest.approx(0.2)
    assert f["leverage_change"] == pytest.approx(0.6 - 0.5)
    assert f["filing_lag_days"] == (FILED - FY_END).days
    assert f["is_10k"] == 1.0


def test_later_restatement_does_not_leak():
    """A value restated after the filing date must not change that filing's features."""
    before = features(base_facts())
    restated = [
        *base_facts(),
        fact("Liabilities", 950, FY_END, date(2023, 8, 1)),  # restated 5 months later
        year("NetIncomeLoss", -400, FY_END, date(2023, 8, 1)),
        fact("Assets", 500, FY_END, date(2023, 8, 1)),
    ]
    assert features(restated) == before
    # ...but a row scored after the restatement does see it.
    after = features(restated, filing_date=date(2023, 9, 1))
    assert after["liab_to_assets"] == pytest.approx(950 / 500)


def test_value_first_filed_later_is_invisible():
    """A fact first reported after the filing date (e.g. late-tagged debt) is unknown."""
    facts = [*base_facts()]
    facts = [f for f in facts if f.concept != "LongTermDebt"]
    facts.append(fact("LongTermDebt", 250, FY_END, date(2023, 5, 1)))
    assert math.isnan(features(facts)["debt_to_assets"])


def test_restatement_known_by_filing_date_is_used():
    facts = [*base_facts(), fact("Liabilities", 700, FY_END, date(2023, 2, 28))]
    # Two versions both public by FILED: the later-filed one (FILED) wins.
    assert features(facts)["liab_to_assets"] == pytest.approx(0.6)
    facts = [*base_facts(), fact("Liabilities", 700, FY_END, FILED.replace(day=2))]
    assert features(facts, filing_date=date(2023, 3, 2))["liab_to_assets"] == pytest.approx(0.7)


def test_ten_q_uses_last_public_fiscal_year_for_flows():
    q_end, q_filed = date(2023, 6, 30), date(2023, 8, 5)
    facts = [
        *base_facts(),
        fact("Assets", 1100, q_end, q_filed),
        fact("Liabilities", 770, q_end, q_filed),
        # FY2023 annual income is reported only in 2024: invisible to this 10-Q.
        year("NetIncomeLoss", -999, date(2023, 12, 31), date(2024, 3, 1)),
    ]
    f = features(facts, filing_date=q_filed, report_date=q_end, form="10-Q")
    assert f["liab_to_assets"] == pytest.approx(0.7)
    assert f["roa"] == pytest.approx(50 / 1100)  # FY2022 income over current assets
    assert f["is_10k"] == 0.0
    assert math.isnan(f["leverage_change"])  # no balance sheet near 2022-06-30


def test_fallbacks_and_missing_values():
    facts = [
        fact("Assets", 1000, FY_END, FILED),
        fact("LiabilitiesAndStockholdersEquity", 1000, FY_END, FILED),
        fact("StockholdersEquity", -100, FY_END, FILED),
        fact("Assets", 5, FY_END, FILED, unit="shares"),  # non-USD units ignored
    ]
    f = features(facts)
    assert f["liab_to_assets"] == pytest.approx(1.1)
    assert f["neg_equity"] == 1.0
    for name in ("current_ratio", "roa", "interest_coverage", "revenue_growth"):
        assert math.isnan(f[name]), name


def test_no_assets_means_no_row():
    assert features([fact("Liabilities", 1, FY_END, FILED)]) is None


class FakeCompanyFacts:
    cik = 42

    def __init__(self, facts):
        self._facts = facts

    def facts(self, concepts=None):
        return iter(self._facts)


def test_company_features_falls_back_to_latest_balance_sheet():
    rows = [
        ("acc-1", "10-K", FILED, None),  # no reportDate: use the latest public period end
        ("acc-2", "10-Q", date(2022, 5, 1), date(2022, 3, 31)),  # no assets then: dropped
    ]
    out = company_features(FakeCompanyFacts(base_facts()), rows)
    assert [(r["cik"], r["accession_number"]) for r in out] == [(42, "acc-1")]
    assert out[0]["liab_to_assets"] == pytest.approx(0.6)


def test_extreme_ratios_are_clipped():
    facts = [
        fact("Assets", 1, FY_END, FILED),
        fact("Liabilities", 5_000_000, FY_END, FILED),
        fact("CashAndCashEquivalentsAtCarryingValue", 3, FY_END, FILED),
    ]
    f = features(facts, filing_date=date(2027, 1, 1))  # four years late
    assert f["liab_to_assets"] == 10.0
    assert f["cash_to_assets"] == 1.0
    assert f["filing_lag_days"] == 730
