from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from canaryai.model.dataset import FEATURES
from canaryai.model.explain import RiskModel
from canaryai.model.train import GAP_DAYS, fit_lgbm, make_folds, metrics, split, walk_forward


def synthetic(n: int = 6000, seed: int = 0) -> pl.DataFrame:
    """Rows spread over 2010-2021 where high leverage drives distress."""
    rng = np.random.default_rng(seed)
    days = rng.integers(0, (date(2021, 12, 31) - date(2010, 1, 1)).days, n)
    data = {f: rng.normal(size=n) for f in FEATURES}
    data["liab_to_assets"] = rng.uniform(0, 2, n)
    p = 1 / (1 + np.exp(-(4 * data["liab_to_assets"] - 7)))
    return pl.DataFrame(
        {
            "cik": np.arange(n),
            "accession_number": [f"a{i}" for i in range(n)],
            "filing_date": [date(2010, 1, 1) + timedelta(days=int(d)) for d in days],
            "target": (rng.uniform(size=n) < p).astype(np.int8),
            **data,
        }
    )


def test_every_fold_leaves_a_12_month_gap():
    ds = synthetic()
    folds = make_folds(range(2013, 2022))
    for fold in folds:
        train, test = split(ds, fold)
        assert train.height > 0
        assert test.height > 0
        gap = (test["filing_date"].min() - train["filing_date"].max()).days
        assert gap >= GAP_DAYS, f"fold {fold.test_year}: only {gap} days between train and test"
        assert fold.gap_days >= GAP_DAYS
        assert test["filing_date"].min() >= fold.test_start
        assert test["filing_date"].max() < fold.test_end


def test_gap_excludes_the_year_before_the_test_year():
    ds = synthetic()
    [fold] = make_folds([2018])
    train, _ = split(ds, fold)
    assert train["filing_date"].max() <= date(2017, 1, 1)


def test_metrics_on_known_ranking():
    y = np.array([0] * 18 + [1, 1])
    p = np.linspace(0, 1, 20)  # positives ranked highest
    m = metrics(y, p)
    assert m["base_rate"] == pytest.approx(0.1)
    assert m["roc_auc"] == pytest.approx(1.0)
    assert m["top_decile_precision"] == pytest.approx(1.0)
    assert m["top_decile_recall"] == pytest.approx(1.0)
    assert np.isnan(metrics(np.zeros(5), np.ones(5))["roc_auc"])  # no positives


def test_walk_forward_beats_chance_on_a_learnable_signal():
    result = walk_forward(synthetic(), make_folds(range(2015, 2022)))
    assert len(result["folds"]) == 7
    assert result["pooled"]["lgbm"]["roc_auc"] > 0.75
    assert result["pooled"]["logistic"]["roc_auc"] > 0.75
    oof = result["oof"]
    assert oof["filing_date"].min() >= date(2015, 1, 1)
    assert oof["accession_number"].is_unique().all()


def test_risk_model_explains_with_shap(tmp_path):
    ds = synthetic()
    model = fit_lgbm(ds)
    path = tmp_path / "m.txt"
    model.booster_.save_model(str(path))
    rm = RiskModel.load(path)
    x = ds.select(FEATURES).to_numpy()
    high = x[ds["liab_to_assets"].arg_max()]
    low = x[ds["liab_to_assets"].arg_min()]
    s_high, s_low = rm.score(np.vstack([high, low]))
    assert s_high.probability > s_low.probability
    assert s_high.drivers[0].feature == "liab_to_assets"
    assert s_high.drivers[0].shap > 0
    assert s_low.drivers[0].shap < 0
    assert len(s_high.drivers) == 3
    # SHAP values add up to the model's log-odds.
    base = rm.explainer.expected_value
    base = float(base[1] if np.ndim(base) else base)
    logit = np.log(s_high.probability / (1 - s_high.probability))
    assert base + rm.shap_values(high[None, :]).sum() == pytest.approx(logit, abs=1e-6)
    assert next(iter(rm.global_importance(x))) == "liab_to_assets"
