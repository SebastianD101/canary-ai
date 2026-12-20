"""Walk-forward evaluation and the final distress model.

Each fold tests on one calendar year of filings and trains only on filings
dated more than GAP_DAYS before that year starts. The gap matters because a
training row's label looks 12 months ahead: without it, the last training
rows' labels would be resolved by events inside the test year.

Hyperparameters are fixed and boring on purpose (no tuning on test folds).
A logistic regression on the same features is the baseline to beat.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from canaryai.model.dataset import FEATURES

GAP_DAYS = 365
SEED = 7
LGBM_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "learning_rate": 0.05,
    "n_estimators": 300,
    "num_leaves": 15,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "random_state": SEED,
    "verbose": -1,
}


@dataclass(frozen=True)
class Fold:
    test_year: int
    train_end: date  # last allowed training filing date (inclusive)
    test_start: date
    test_end: date  # exclusive

    @property
    def gap_days(self) -> int:
        return (self.test_start - self.train_end).days


def make_folds(test_years: range | list[int], gap_days: int = GAP_DAYS) -> list[Fold]:
    folds = []
    for y in test_years:
        start = date(y, 1, 1)
        folds.append(Fold(y, start - timedelta(days=gap_days), start, date(y + 1, 1, 1)))
    return folds


def split(ds: pl.DataFrame, fold: Fold) -> tuple[pl.DataFrame, pl.DataFrame]:
    d = pl.col("filing_date")
    train = ds.filter(d <= fold.train_end)
    test = ds.filter((d >= fold.test_start) & (d < fold.test_end))
    return train, test


def matrix(df: pl.DataFrame) -> np.ndarray:
    return df.select(FEATURES).to_numpy().astype(np.float64)


def fit_lgbm(train: pl.DataFrame) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(**LGBM_PARAMS)
    model.fit(matrix(train), train["target"].to_numpy(), feature_name=list(FEATURES))
    return model


def fit_logistic(train: pl.DataFrame):
    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(max_iter=2000),
    )
    model.fit(matrix(train), train["target"].to_numpy())
    return model


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Ranking metrics plus the base rate they should be read against."""
    n, pos = len(y), int(y.sum())
    out: dict[str, float] = {"n": n, "positives": pos, "base_rate": pos / n if n else math.nan}
    if pos == 0 or pos == n:
        return out | {
            "roc_auc": math.nan,
            "pr_auc": math.nan,
            "top_decile_precision": math.nan,
            "top_decile_recall": math.nan,
        }
    k = max(1, n // 10)
    top = np.argsort(-p, kind="stable")[:k]
    hits = int(y[top].sum())
    return out | {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "top_decile_precision": hits / k,
        "top_decile_recall": hits / pos,
    }


def walk_forward(ds: pl.DataFrame, folds: list[Fold]) -> dict[str, Any]:
    """Out-of-fold metrics for LightGBM and the logistic baseline."""
    per_fold, oof = [], []
    for fold in folds:
        train, test = split(ds, fold)
        if test.height == 0 or train["target"].sum() == 0:
            continue
        y = test["target"].to_numpy()
        p_lgbm = fit_lgbm(train).booster_.predict(matrix(test))
        p_logit = fit_logistic(train).predict_proba(matrix(test))[:, 1]
        per_fold.append(
            {
                **asdict(fold),
                "train_rows": train.height,
                "train_positives": int(train["target"].sum()),
                "lgbm": metrics(y, p_lgbm),
                "logistic": metrics(y, p_logit),
            }
        )
        oof.append(
            test.select("cik", "accession_number", "filing_date", "target").with_columns(
                p_lgbm=p_lgbm, p_logistic=p_logit
            )
        )
    pooled = pl.concat(oof)
    y = pooled["target"].to_numpy()
    return {
        "folds": per_fold,
        "pooled": {
            "lgbm": metrics(y, pooled["p_lgbm"].to_numpy()),
            "logistic": metrics(y, pooled["p_logistic"].to_numpy()),
        },
        "oof": pooled,
    }


def save_model(model: lgb.LGBMClassifier, path: Path, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(str(path))
    path.with_suffix(".json").write_text(
        json.dumps({"features": list(FEATURES), **meta}, indent=2, default=str),
        encoding="utf-8",
    )
