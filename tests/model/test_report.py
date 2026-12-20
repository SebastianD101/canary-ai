from __future__ import annotations

import json
import math
from datetime import date

import polars as pl

from canaryai.model.report import label_stats, markdown, write_report


def m(auc: float) -> dict:
    return {
        "n": 100,
        "positives": 5,
        "base_rate": 0.05,
        "roc_auc": auc,
        "pr_auc": 0.2,
        "top_decile_precision": 0.3,
        "top_decile_recall": 0.6,
    }


def report() -> dict:
    filtered = pl.DataFrame(
        {"cik": [1, 2, 3], "item": ["3.01", "3.01", "1.03"], "drop_reason": ["merger", None, None]}
    )
    events = pl.DataFrame({"cik": [2, 3], "accession_number": ["a", "b"]})
    return {
        "data_end": date(2026, 12, 11),
        "horizon_days": 365,
        "gap_days": 365,
        "params": {},
        "folds": [{"test_year": 2020, "train_rows": 900, "lgbm": m(0.8), "logistic": m(math.nan)}],
        "pooled": {"lgbm": m(0.8), "logistic": m(0.7)},
        "labels": label_stats(filtered, events),
        "shap_importance": {"log_assets": 0.4, "roa": 0.2},
    }


def test_markdown_states_base_rate_and_label_drops():
    md = markdown(report())
    assert "(5.0% pooled)" in md
    assert "| lgbm | 100 | 5 | 5.0% | 0.800 | 0.200 | 30.0% | 60.0% |" in md
    assert "| 3.01 | merger | 1 |" in md
    assert "Distress events (8-Ks with a kept item): 2 at 2 companies." in md
    assert "| 2020 | 900 | 100 | 5 | 5.0% | 0.800 | 0.200 | 60.0% | - | 0.200 |" in md


def test_write_report(tmp_path):
    write_report(report(), tmp_path)
    assert json.loads((tmp_path / "model_metrics.json").read_text())["gap_days"] == 365
    assert (tmp_path / "model_metrics.md").read_text(encoding="utf-8").startswith("# Distress")
