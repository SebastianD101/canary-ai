"""Join labels, XBRL features and signal history into the training table."""

from __future__ import annotations

from datetime import timedelta

import polars as pl

from canaryai.features.xbrl import FEATURES as XBRL_FEATURES
from canaryai.model.labels import apply_filters, distress_events, label_rows
from canaryai.model.universe import Universe
from canaryai.signals.items import ITEMS, Severity

SIGNAL_FEATURES = ("severe_8k_12m",)
FEATURES = (*XBRL_FEATURES, *SIGNAL_FEATURES)
SEVERE_ITEMS = sorted(code for code, spec in ITEMS.items() if spec.severity >= Severity.HIGH)
LOOKBACK = timedelta(days=365)

KEY_COLUMNS = ("cik", "accession_number", "form", "filing_date", "report_date")
# Co-registrants (e.g. a utility and its subsidiaries) file under one accession
# number, so a row is identified by both.
ROW_KEY = ["cik", "accession_number"]


def severe_8k_counts(rows: pl.DataFrame, eightk: pl.DataFrame) -> pl.DataFrame:
    """Per row: 8-Ks with a high-severity item in the 12 months *before* the filing date.

    Strictly before: an 8-K filed the same day may come out after the 10-Q.
    """
    severe = (
        eightk.with_columns(item=pl.col("items").str.split(","))
        .explode("item")
        .filter(pl.col("item").str.strip_chars().is_in(SEVERE_ITEMS))
        .select("cik", pl.col("filing_date").alias("signal_date"))
        .unique(maintain_order=True)  # several severe items on one day count once
    )
    counts = (
        rows.select("accession_number", "cik", "filing_date")
        .join(severe, on="cik", how="inner")
        .filter(
            (pl.col("signal_date") < pl.col("filing_date"))
            & (pl.col("signal_date") >= pl.col("filing_date") - LOOKBACK)
        )
        .group_by(ROW_KEY)
        .agg(severe_8k_12m=pl.len().cast(pl.Float64))
    )
    return (
        rows.select(ROW_KEY)
        .join(counts, on=ROW_KEY, how="left")
        .with_columns(pl.col("severe_8k_12m").fill_null(0.0))
    )


def build_dataset(u: Universe, *, tagged: pl.DataFrame, features: pl.DataFrame) -> pl.DataFrame:
    events = distress_events(apply_filters(tagged))
    rows = label_rows(u.periodic, events, data_end=u.data_end)
    rows = rows.join(features, on=ROW_KEY, how="inner")
    rows = rows.join(severe_8k_counts(rows, u.eightk), on=ROW_KEY, how="left")
    return rows.select(*KEY_COLUMNS, "target", "days_to_event", *FEATURES).sort(
        "filing_date", "cik"
    )
