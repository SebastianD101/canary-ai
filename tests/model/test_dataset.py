from __future__ import annotations

from datetime import date

import polars as pl

from canaryai.features.xbrl import FEATURES as XBRL_FEATURES
from canaryai.model.dataset import FEATURES, build_dataset, severe_8k_counts
from canaryai.model.universe import EIGHTK_SCHEMA, PERIODIC_SCHEMA, Universe


def eightk(rows):
    return pl.DataFrame(rows, schema=EIGHTK_SCHEMA, orient="row")


def test_severe_counts_window_is_prior_12_months_only():
    rows = pl.DataFrame({"accession_number": ["r"], "cik": [1], "filing_date": [date(2021, 6, 1)]})
    ek = eightk(
        [
            (1, "e1", date(2020, 5, 31), "3.01", "x"),  # too old
            (1, "e2", date(2020, 6, 1), "4.02", "x"),  # exactly 365 days before: in
            (1, "e3", date(2021, 1, 1), "3.01,4.02", "x"),  # in, counts once
            (1, "e3b", date(2021, 1, 1), "4.02", "x"),  # same day again: counts once
            (1, "e4", date(2021, 3, 1), "5.02", "x"),  # low severity
            (1, "e5", date(2021, 6, 1), "2.04", "x"),  # same day as the filing: excluded
            (2, "e6", date(2021, 3, 1), "3.01", "x"),  # other company
        ]
    )
    assert severe_8k_counts(rows, ek)["severe_8k_12m"].to_list() == [2.0]


def test_build_dataset_end_to_end():
    periodic = pl.DataFrame(
        [
            (1, "p1", "10-K", date(2019, 3, 1), date(2018, 12, 31)),
            (1, "p2", "10-Q", date(2019, 8, 1), date(2019, 6, 30)),
            (2, "p3", "10-K", date(2019, 3, 1), date(2018, 12, 31)),
            (2, "p4", "10-K", date(2020, 3, 1), date(2019, 12, 31)),  # no features: dropped
        ],
        schema=PERIODIC_SCHEMA,
        orient="row",
    )
    ek = eightk(
        [
            (1, "k1", date(2019, 1, 15), "3.01", "a.htm"),  # benign (merger): not an event
            (1, "k2", date(2020, 4, 1), "1.03", "b.htm"),  # bankruptcy
            (2, "k3", date(2019, 5, 1), "2.04", "c.htm"),  # change of control: not an event
        ]
    )
    u = Universe(
        companies=pl.DataFrame({"cik": [1, 2]}),
        periodic=periodic,
        eightk=ek,
        data_end=date(2022, 1, 1),
    )
    tagged = pl.DataFrame(
        {
            "cik": [1, 1, 2],
            "accession_number": ["k1", "k2", "k3"],
            "filing_date": [date(2019, 1, 15), date(2020, 4, 1), date(2019, 5, 1)],
            "item": ["3.01", "1.03", "2.04"],
            "tags": [["merger"], None, ["change_of_control"]],
        }
    )
    features = pl.DataFrame(
        {
            "cik": [1, 1, 2],
            "accession_number": ["p1", "p2", "p3"],
            **{f: [0.5, 0.6, 0.1] for f in XBRL_FEATURES},
        }
    )
    ds = build_dataset(u, tagged=tagged, features=features)
    got = {r["accession_number"]: r for r in ds.iter_rows(named=True)}
    assert set(got) == {"p1", "p2", "p3"}
    assert got["p1"]["target"] == 0  # bankruptcy is 397 days later
    assert got["p2"]["target"] == 1
    assert got["p3"]["target"] == 0  # the 2.04 was filtered out
    assert got["p1"]["severe_8k_12m"] == 1.0  # the benign 3.01 still counts as a signal
    assert list(ds.columns[-len(FEATURES) :]) == list(FEATURES)


def test_co_registrants_sharing_an_accession_are_not_multiplied():
    """A parent and its subsidiary file one 10-K under one accession number."""
    periodic = pl.DataFrame(
        [
            (1, "shared", "10-K", date(2019, 3, 1), date(2018, 12, 31)),
            (2, "shared", "10-K", date(2019, 3, 1), date(2018, 12, 31)),
        ],
        schema=PERIODIC_SCHEMA,
        orient="row",
    )
    ek = eightk(
        [
            (1, "k", date(2019, 1, 1), "4.02", "a.htm"),
            (2, "k", date(2019, 1, 1), "4.02", "a.htm"),
        ]
    )
    u = Universe(pl.DataFrame({"cik": [1, 2]}), periodic, ek, date(2022, 1, 1))
    tagged = pl.DataFrame(
        schema={
            "cik": pl.Int64,
            "accession_number": pl.String,
            "filing_date": pl.Date,
            "item": pl.String,
            "tags": pl.List(pl.String),
        }
    )
    features = pl.DataFrame(
        {
            "cik": [1, 2],
            "accession_number": ["shared", "shared"],
            **{f: [0.1, 0.9] for f in XBRL_FEATURES},
        }
    )
    ds = build_dataset(u, tagged=tagged, features=features)
    assert ds.height == 2
    assert dict(ds.select("cik", "liab_to_assets").iter_rows()) == {1: 0.1, 2: 0.9}
    assert ds["severe_8k_12m"].to_list() == [1.0, 1.0]
