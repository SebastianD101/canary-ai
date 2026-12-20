from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from canaryai.model.labels import (
    FETCH_ERROR,
    apply_filters,
    distress_events,
    filter_reason,
    label_rows,
    raw_events,
    tag_events,
)
from tests.conftest import FIXTURES

WEWORK_8K = (
    FIXTURES / "edgar/www.sec.gov/Archives/edgar/data/1813756/000119312523271902/d522028d8k.htm"
)


@pytest.mark.parametrize(
    ("item", "tags", "reason"),
    [
        # 3.01: the three rules in the brief...
        ("3.01", ["merger"], "merger"),
        ("3.01", ["exchange_transfer"], "exchange_transfer"),
        ("3.01", ["late_filing"], "late_filing"),
        # ...but a distress tag always wins over a benign one.
        ("3.01", ["late_filing", "bid_price"], None),
        ("3.01", ["merger", "equity_deficit"], None),
        ("3.01", ["bid_price", "tier_downgrade"], None),
        ("3.01", ["market_value", "delist_determination"], None),
        ("3.01", ["regained_compliance", "bid_price"], "regained_compliance"),
        ("3.01", ["governance"], "governance"),
        ("3.01", ["governance", "bid_price"], None),
        ("3.01", ["spac_deadline"], "spac_deadline"),
        ("3.01", [], None),  # unknown cause: keep, the noise check measures this
        ("3.01", ["section_missing"], None),
        # 2.04
        ("2.04", ["change_of_control"], "change_of_control"),
        ("2.04", ["change_of_control", "payment_default"], None),
        ("2.04", ["redemption"], "redemption"),
        ("2.04", ["bankruptcy_triggered", "by_reference"], None),
        ("2.04", [], None),
        # 1.03 always counts
        ("1.03", ["plan_effective"], None),
        ("1.03", [], None),
    ],
)
def test_filter_reason(item, tags, reason):
    assert filter_reason(item, tags) == reason


def eightk(rows: list[tuple]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={
            "cik": pl.Int64,
            "accession_number": pl.String,
            "filing_date": pl.Date,
            "items": pl.String,
            "primary_document": pl.String,
        },
        orient="row",
    )


def test_raw_events_explodes_distress_items_only():
    df = raw_events(
        eightk(
            [
                (1, "0001-23-000001", date(2023, 1, 5), "1.03,2.04,9.01", "a.htm"),
                (1, "0001-23-000002", date(2023, 2, 5), "5.02", "b.htm"),
                (2, "0002-23-000003", date(2023, 3, 5), " 3.01", "c.htm"),
            ]
        )
    )
    assert df.select("accession_number", "item").rows() == [
        ("0001-23-000001", "1.03"),
        ("0001-23-000001", "2.04"),
        ("0002-23-000003", "3.01"),
    ]
    assert df["url"][0] == "https://www.sec.gov/Archives/edgar/data/1/000123000001/a.htm"


def test_tag_events_real_filing_fetches_once_and_resumes(tmp_path):
    events = raw_events(
        eightk([(1813756, "0001193125-23-271902", date(2023, 11, 7), "1.03,2.04", "d.htm")])
    )
    calls = []

    def fetch(url: str) -> bytes:
        calls.append(url)
        return WEWORK_8K.read_bytes()

    store = tmp_path / "tags.jsonl"
    tagged = tag_events(events, fetch, store)
    assert len(calls) == 1
    by_item = {r["item"]: r for r in tagged.iter_rows(named=True)}
    assert by_item["1.03"]["tags"] is None  # 1.03 is never tagged
    assert "bankruptcy_triggered" in by_item["2.04"]["tags"]
    assert by_item["2.04"]["excerpt"]
    again = tag_events(events, fetch, store)  # resumes from the store
    assert len(calls) == 1
    assert again.equals(tagged)


def test_tag_events_records_fetch_errors(tmp_path):
    events = raw_events(eightk([(5, "0005-20-000001", date(2020, 1, 1), "3.01", "x.htm")]))

    def fetch(url: str) -> bytes:
        raise RuntimeError("404")

    tagged = tag_events(events, fetch, tmp_path / "t.jsonl")
    assert tagged["tags"][0].to_list() == [FETCH_ERROR]


def test_apply_filters_and_events():
    tagged = pl.DataFrame(
        {
            "cik": [1, 1, 2, 3],
            "accession_number": ["a", "a", "b", "c"],
            "filing_date": [date(2020, 1, 1)] * 3 + [date(2021, 1, 1)],
            "item": ["2.04", "3.01", "3.01", "1.03"],
            "tags": [["change_of_control"], ["bid_price"], ["merger"], None],
        }
    )
    filtered = apply_filters(tagged)
    assert filtered["drop_reason"].to_list() == ["change_of_control", None, "merger", None]
    events = distress_events(filtered)
    assert events.select("accession_number", "items").rows() == [("a", "3.01"), ("c", "1.03")]


def test_apply_filters_refuses_untagged_filtered_items():
    tagged = pl.DataFrame(
        {
            "cik": [1],
            "accession_number": ["a"],
            "filing_date": [date(2020, 1, 1)],
            "item": ["3.01"],
            "tags": pl.Series([None], dtype=pl.List(pl.String)),
        }
    )
    with pytest.raises(ValueError, match="no tags"):
        apply_filters(tagged)


def periodic(rows: list[tuple]) -> pl.DataFrame:
    return pl.DataFrame(
        rows, schema={"cik": pl.Int64, "filing_date": pl.Date}, orient="row"
    ).with_columns(accession_number=pl.format("{}-{}", "cik", "filing_date"))


def events_df(rows: list[tuple]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema={"cik": pl.Int64, "filing_date": pl.Date}, orient="row")


def test_label_rows_target_window_and_drops():
    rows = periodic(
        [
            (1, date(2019, 1, 1)),  # event 2020-06-01 is 517 days later: 0
            (1, date(2019, 8, 1)),  # 305 days before the event: 1
            (1, date(2020, 6, 1)),  # the event day itself: dropped (already in distress)
            (1, date(2020, 9, 1)),  # after the first event: dropped
            (2, date(2019, 1, 1)),  # never an event: 0
            (2, date(2022, 6, 1)),  # horizon ends after data_end: dropped (censored)
        ]
    )
    events = events_df([(1, date(2020, 6, 1)), (1, date(2021, 1, 1))])
    out = label_rows(rows, events, data_end=date(2023, 1, 1))
    got = {(r["cik"], r["filing_date"]): r["target"] for r in out.iter_rows(named=True)}
    assert got == {
        (1, date(2019, 1, 1)): 0,
        (1, date(2019, 8, 1)): 1,
        (2, date(2019, 1, 1)): 0,
    }


def test_label_rows_horizon_is_inclusive():
    rows = periodic([(1, date(2020, 1, 1))])
    events = events_df([(1, date(2020, 12, 31))])  # exactly 365 days later (leap year)
    out = label_rows(rows, events, data_end=date(2022, 1, 1))
    assert out["target"].to_list() == [1]
    out = label_rows(rows, events_df([(1, date(2021, 1, 1))]), data_end=date(2022, 1, 1))
    assert out["target"].to_list() == [0]


def test_co_registrant_8k_is_an_event_for_both_and_fetched_once(tmp_path):
    events = raw_events(
        eightk(
            [
                (1, "0001-23-000009", date(2023, 1, 5), "2.04", "a.htm"),
                (2, "0001-23-000009", date(2023, 1, 5), "2.04", "a.htm"),
            ]
        )
    )
    assert events["cik"].to_list() == [1, 2]
    calls = []

    def fetch(url):
        calls.append(url)
        return WEWORK_8K.read_bytes()

    tagged = tag_events(events, fetch, tmp_path / "t.jsonl")
    assert len(calls) == 1
    assert tagged.height == 2
    assert all("bankruptcy_triggered" in t for t in tagged["tags"].to_list())
