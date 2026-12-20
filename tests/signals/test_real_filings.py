"""Section splitting and tags on real, recorded 8-K documents.

The documents are listed (with the reason each was picked) in
scripts/record_fixtures.py, DOCUMENTS.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from canaryai.edgar.cache import FileCache
from canaryai.edgar.models import CompanySubmissions
from canaryai.signals.detect import detect_signals
from canaryai.signals.enrich import SECTION_MISSING, enrich_signals, section_tags
from canaryai.signals.sections import ItemSection, document_text, find_section, split_items
from tests.conftest import FIXTURES

STORE = FileCache(FIXTURES / "edgar")
ARCHIVES = "https://www.sec.gov/Archives/edgar/data"


def url(cik: int, accession: str, name: str) -> str:
    return f"{ARCHIVES}/{cik}/{accession.replace('-', '')}/{name}"


def raw(cik: int, accession: str, name: str) -> bytes:
    path: Path = STORE.path_for(url(cik, accession, name))
    return path.read_bytes()


def sections(cik: int, accession: str, name: str) -> list[ItemSection]:
    return split_items(document_text(raw(cik, accession, name)))


WEWORK_BK = (1813756, "0001193125-23-271902", "d522028d8k.htm")
WEWORK_EMERGE = (1813756, "0001193125-24-159419", "d803133d8k.htm")
WEWORK_BID = (1813756, "0001813756-23-000031", "we-20230412.htm")
SEGG_LATE = (1673481, "0001493152-26-047798", "form8-k.htm")
BOW_MERGER = (2002473, "0001628280-26-076185", "bow-20261130.htm")
ATOS_REGAINED = (1488039, "0001193125-26-054797", "atos-20260217.htm")
ZSPC_VOLUNTARY = (1637147, "0001104659-26-107972", "tm2625490d1_8k.htm")
HLF_REDEMPTION = (1180262, "0001213900-26-051010", "ea0288353-8k_herbalife.htm")
KPTI_MISSED = (1503802, "0001193125-26-388621", "d94769d8k.htm")
GVA_MISCODED = (861459, "0000861459-26-000006", "gva-20260218.htm")


@pytest.mark.parametrize(
    ("doc", "items"),
    [
        (WEWORK_BK, ["1.01", "1.03", "2.04", "7.01", "8.01", "9.01"]),
        (
            WEWORK_EMERGE,
            [
                "1.01",
                "1.02",
                "1.03",
                "2.03",
                "3.02",
                "3.03",
                "5.01",
                "5.02",
                "5.03",
                "7.01",
                "8.01",
                "9.01",
            ],
        ),
        (WEWORK_BID, ["3.01", "7.01", "9.01"]),
        (BOW_MERGER, ["1.02", "2.01", "3.01", "3.03", "5.01", "5.02", "5.03", "9.01"]),
        (GVA_MISCODED, ["1.01", "1.02", "3.02", "9.01"]),
    ],
)
def test_items_found_in_document_order(doc, items):
    assert [s.item for s in sections(*doc)] == items


@pytest.mark.parametrize(
    ("doc", "item", "tags"),
    [
        (WEWORK_BK, "1.03", ["chapter_11", "prepackaged"]),
        (WEWORK_BK, "2.04", ["bankruptcy_triggered"]),
        (WEWORK_EMERGE, "1.03", ["plan_effective"]),
        (WEWORK_BID, "3.01", ["bid_price"]),
        (SEGG_LATE, "3.01", ["late_filing", "delist_determination"]),  # "has not regained"
        (BOW_MERGER, "3.01", ["merger"]),
        (ATOS_REGAINED, "3.01", ["bid_price", "regained_compliance"]),
        # "Voluntary" withdrawal after a lost appeal of a Nasdaq delisting determination:
        # benign-looking tags can co-occur with real distress, so filters must check both.
        (ZSPC_VOLUNTARY, "3.01", ["delist_determination", "voluntary_delisting"]),
        (HLF_REDEMPTION, "2.04", ["redemption"]),
        (KPTI_MISSED, "2.04", ["payment_default", "forbearance"]),
        (GVA_MISCODED, "1.03", [SECTION_MISSING]),
    ],
)
def test_tags_on_real_filings(doc, item, tags):
    assert section_tags(item, sections(*doc))[1] == tags


def test_titles_are_split_from_bodies():
    bk = sections(*WEWORK_BK)
    # Heading and title are on separate lines in this document.
    acc = find_section(bk, "2.04")
    assert acc is not None
    assert acc.title.startswith("Triggering Events That Accelerate")
    assert acc.text.startswith("The filing of the Chapter 11 Cases constitutes an event of default")
    # 3.01's title mentions "Transfer of Listing"; it must not leak into the body.
    bid = find_section(sections(*WEWORK_BID), "3.01")
    assert bid is not None
    assert "Transfer of Listing" in bid.title
    assert "Transfer of Listing" not in bid.text


def test_hidden_ixbrl_facts_are_not_in_text():
    raw_doc = raw(*WEWORK_BID)
    assert b"ix:header" in raw_doc
    text = document_text(raw_doc)
    assert "ix:header" not in text
    assert "dei:" not in text


def test_last_item_stops_before_signatures():
    last = sections(*WEWORK_BK)[-1]
    assert last.item == "9.01"
    assert "Pursuant to the requirements of the Securities Exchange Act" not in last.text


def test_enrich_wework_from_recorded_submissions():
    submissions = CompanySubmissions.from_json(
        json.loads(
            STORE.path_for("https://data.sec.gov/submissions/CIK0001813756.json").read_text()
        )
    )
    signals = [s for s in detect_signals(submissions) if s.accession_number == WEWORK_BK[1]]

    def fetch(u: str) -> bytes:
        return STORE.path_for(u).read_bytes()

    enriched = {s.code: s for s in enrich_signals(signals, fetch)}
    assert enriched["1.03"].tags == ("chapter_11", "prepackaged")
    assert enriched["2.04"].tags == ("bankruptcy_triggered",)
    assert enriched["1.01"].tags == ()  # not a tagged item: passed through
    assert enriched["1.01"].excerpt is None
    text = document_text(fetch(enriched["1.03"].source_url or ""))
    start, end = enriched["1.03"].span or (0, 0)
    assert text[start:end].startswith("Item 1.03")
