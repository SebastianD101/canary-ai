"""Write the model report: metrics against the base rate, label stats, SHAP importance."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import polars as pl


def label_stats(filtered: pl.DataFrame, events: pl.DataFrame) -> dict[str, Any]:
    """How many raw (8-K, item) rows each filter removed, and what was left."""
    by_reason = (
        filtered.filter(pl.col("drop_reason").is_not_null())
        .group_by("item", "drop_reason")
        .len()
        .sort("item", "len", descending=[False, True])
    )
    return {
        "raw_items": filtered.group_by("item").len().sort("item").rows(),
        "dropped": by_reason.rows(),
        "kept_items": filtered.filter(pl.col("drop_reason").is_null())
        .group_by("item")
        .len()
        .sort("item")
        .rows(),
        "events": events.height,
        "companies_with_event": events["cik"].n_unique(),
    }


def _f(x: float, pct: bool = False) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return f"{x:.1%}" if pct else f"{x:.3f}"


def markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Distress model: walk-forward results",
        "",
        f"Generated from data as of {report['data_end']}. Target: a filtered distress 8-K "
        f"(Item 1.03 / 2.04 / 3.01) within {report['horizon_days']} days of a 10-K or 10-Q. "
        f"Each fold tests one calendar year and trains only on filings at least "
        f"{report['gap_days']} days before it. Hyperparameters are fixed (no tuning).",
        "",
        "Read PR AUC and top-decile precision against the base rate "
        f"({_f(report['pooled']['lgbm']['base_rate'], True)} pooled): a random ranking "
        "scores a PR AUC and a top-10% precision equal to the base rate.",
        "",
        "## Pooled out-of-fold",
        "",
        "| model | rows | positives | base rate | ROC AUC | PR AUC | top-10% precision "
        "| top-10% recall |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name in ("lgbm", "logistic"):
        m = report["pooled"][name]
        lines.append(
            f"| {name} | {m['n']} | {m['positives']} | {_f(m['base_rate'], True)} "
            f"| {_f(m['roc_auc'])} | {_f(m['pr_auc'])} | {_f(m['top_decile_precision'], True)} "
            f"| {_f(m['top_decile_recall'], True)} |"
        )
    lines += [
        "",
        "## Per fold",
        "",
        "| test year | train rows | test rows | positives | base rate | LGBM ROC AUC "
        "| LGBM PR AUC | LGBM top-10% recall | logistic ROC AUC | logistic PR AUC |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for f in report["folds"]:
        g, lo = f["lgbm"], f["logistic"]
        lines.append(
            f"| {f['test_year']} | {f['train_rows']} | {g['n']} | {g['positives']} "
            f"| {_f(g['base_rate'], True)} | {_f(g['roc_auc'])} | {_f(g['pr_auc'])} "
            f"| {_f(g['top_decile_recall'], True)} | {_f(lo['roc_auc'])} | {_f(lo['pr_auc'])} |"
        )
    ls = report["labels"]
    lines += [
        "",
        "## Labels",
        "",
        "Raw (8-K, item) rows per item: "
        + ", ".join(f"{i}: {n}" for i, n in ls["raw_items"])
        + ". Kept after filters: "
        + ", ".join(f"{i}: {n}" for i, n in ls["kept_items"])
        + f". Distress events (8-Ks with a kept item): {ls['events']} "
        f"at {ls['companies_with_event']} companies.",
        "",
        "| item | dropped because | rows |",
        "|---|---|---|",
        *[f"| {i} | {r} | {n} |" for i, r, n in ls["dropped"]],
        "",
        "## What drives the score (mean |SHAP|, final model)",
        "",
        "| feature | mean abs SHAP |",
        "|---|---|",
        *[f"| {k} | {v:.3f} |" for k, v in report["shap_importance"].items()],
        "",
    ]
    return "\n".join(lines)


def write_report(report: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model_metrics.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8", newline="\n"
    )
    (out_dir / "model_metrics.md").write_text(markdown(report), encoding="utf-8", newline="\n")
