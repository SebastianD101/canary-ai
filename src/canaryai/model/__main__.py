"""Model pipeline CLI. Each stage reads the previous stage's parquet in data/model/.

uv run python -m canaryai.model universe      # submissions.zip -> companies/periodic/eightk
uv run python -m canaryai.model tag           # fetch + tag 2.04/3.01 8-Ks (cached, resumable)
uv run python -m canaryai.model features      # companyfacts.zip -> as-of XBRL features
uv run python -m canaryai.model dataset       # labels + features -> dataset.parquet
uv run python -m canaryai.model train         # walk-forward metrics, final model, SHAP
uv run python -m canaryai.model noise-sample  # draw 50 filtered labels for the noise check
uv run python -m canaryai.model label-noise   # label them y/n (interactive, resumable)
"""

from __future__ import annotations

import argparse
import logging
import zipfile
from pathlib import Path

import polars as pl

from canaryai.config import Settings


def model_dir(settings: Settings) -> Path:
    return settings.data_dir / "model"


def facts_ciks(zip_path: Path) -> set[int]:
    """CIKs with a companyfacts file: the only filers that can have feature rows."""
    with zipfile.ZipFile(zip_path) as zf:
        return {
            int(n.removeprefix("CIK").removesuffix(".json"))
            for n in zf.namelist()
            if n.startswith("CIK") and n.endswith(".json")
        }


def cmd_universe(settings: Settings) -> None:
    from canaryai.model.universe import build_universe

    u = build_universe(settings.data_dir / "bulk" / "submissions.zip")
    u.write(model_dir(settings))
    print(
        f"{u.companies.height} companies, {u.periodic.height} 10-K/10-Q rows, "
        f"{u.eightk.height} 8-Ks; data_end {u.data_end}"
    )


def cmd_tag(settings: Settings) -> None:
    from canaryai.edgar.client import EdgarClient
    from canaryai.model.labels import FILTERED_ITEMS, raw_events, tag_events

    out = model_dir(settings)
    ciks = facts_ciks(settings.data_dir / "bulk" / "companyfacts.zip")
    events = raw_events(pl.read_parquet(out / "eightk.parquet")).filter(
        pl.col("cik").is_in(sorted(ciks))
    )
    n_docs = events.filter(pl.col("item").is_in(FILTERED_ITEMS))["accession_number"].n_unique()
    logging.info("%d raw events; %d 2.04/3.01 documents to tag", events.height, n_docs)
    with EdgarClient.from_settings(settings) as client:
        tagged = tag_events(
            events, lambda url: client.fetch_bytes(url, max_age=None), out / "event_tags.jsonl"
        )
    tagged.drop("excerpt").write_parquet(out / "events_tagged.parquet")
    print(f"tagged {tagged.height} (8-K, item) rows")


def cmd_features(settings: Settings) -> None:
    import os

    from canaryai.features.build import build_features

    out = model_dir(settings)
    periodic = pl.read_parquet(out / "periodic.parquet")
    workers = max(1, (os.cpu_count() or 2) - 2)
    feats = build_features(
        settings.data_dir / "bulk" / "companyfacts.zip", periodic, workers=workers
    )
    feats.write_parquet(out / "features.parquet")
    print(f"features for {feats.height} of {periodic.height} rows")


def cmd_dataset(settings: Settings) -> None:
    from canaryai.model.dataset import build_dataset
    from canaryai.model.universe import Universe

    out = model_dir(settings)
    u = Universe.read(out)
    ds = build_dataset(
        u,
        tagged=pl.read_parquet(out / "events_tagged.parquet"),
        features=pl.read_parquet(out / "features.parquet"),
    )
    ds.write_parquet(out / "dataset.parquet")
    pos = int(ds["target"].sum())
    print(f"{ds.height} rows, {pos} positives (base rate {pos / ds.height:.2%})")


REPORTS = Path("reports")
TEST_YEARS = range(2016, 2026)


def cmd_train(settings: Settings) -> None:
    from canaryai.model.explain import RiskModel
    from canaryai.model.labels import HORIZON_DAYS, apply_filters, distress_events
    from canaryai.model.report import label_stats, write_report
    from canaryai.model.train import (
        GAP_DAYS,
        LGBM_PARAMS,
        fit_lgbm,
        make_folds,
        matrix,
        save_model,
        walk_forward,
    )
    from canaryai.model.universe import Universe

    out = model_dir(settings)
    ds = pl.read_parquet(out / "dataset.parquet")
    data_end = Universe.read(out).data_end
    result = walk_forward(ds, make_folds(TEST_YEARS))
    result.pop("oof").write_parquet(out / "oof_predictions.parquet")

    model = fit_lgbm(ds)
    model_path = out / "distress_lgbm.txt"
    save_model(
        model,
        model_path,
        {"rows": ds.height, "train_end": ds["filing_date"].max(), "params": LGBM_PARAMS},
    )
    recent = ds.filter(pl.col("filing_date").dt.year() == ds["filing_date"].max().year)
    importance = RiskModel.load(model_path).global_importance(matrix(recent))

    filtered = apply_filters(pl.read_parquet(out / "events_tagged.parquet"))
    report = {
        "data_end": data_end,
        "horizon_days": HORIZON_DAYS,
        "gap_days": GAP_DAYS,
        "params": LGBM_PARAMS,
        **result,
        "labels": label_stats(filtered, distress_events(filtered)),
        "shap_importance": importance,
    }
    write_report(report, REPORTS)
    p = result["pooled"]
    print(
        f"pooled ROC AUC: lgbm {p['lgbm']['roc_auc']:.3f}, "
        f"logistic {p['logistic']['roc_auc']:.3f}; base rate {p['lgbm']['base_rate']:.2%}"
    )
    print(f"wrote {REPORTS / 'model_metrics.md'} and {model_path}")


NOISE_DIR = REPORTS / "label_noise"


def cmd_noise_sample(settings: Settings) -> None:
    from canaryai.edgar.client import EdgarClient
    from canaryai.labeling import save_items
    from canaryai.model.labels import apply_filters, distress_events
    from canaryai.model.noise import build_items, draw, read_excerpts

    out = model_dir(settings)
    filtered = apply_filters(pl.read_parquet(out / "events_tagged.parquet"))
    sample = draw(distress_events(filtered))
    with EdgarClient.from_settings(settings) as client:
        items = build_items(
            sample,
            filtered,
            pl.read_parquet(out / "companies.parquet"),
            read_excerpts(out / "event_tags.jsonl"),
            lambda url: client.fetch_bytes(url, max_age=None),
        )
    save_items(items, NOISE_DIR / "sample.jsonl")
    print(f"wrote {len(items)} items to {NOISE_DIR / 'sample.jsonl'}")


def cmd_label_noise(settings: Settings) -> None:
    import sys

    from canaryai.labeling import load_items, run

    # A cp1252 console can't show every character in a filing; don't crash on one.
    sys.stdout.reconfigure(errors="replace")  # type: ignore[union-attr]
    summary = run(load_items(NOISE_DIR / "sample.jsonl"), NOISE_DIR / "labels.csv")
    judged = summary["yes"] + summary["no"]
    if judged:
        print(f"label noise: {summary['no']}/{judged} = {summary['no_rate']:.1%} not distress")


COMMANDS = {
    "noise-sample": cmd_noise_sample,
    "label-noise": cmd_label_noise,
    "universe": cmd_universe,
    "tag": cmd_tag,
    "features": cmd_features,
    "dataset": cmd_dataset,
    "train": cmd_train,
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=sorted(COMMANDS))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    COMMANDS[args.command](Settings())


if __name__ == "__main__":
    main()
