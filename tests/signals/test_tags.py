"""Tag rules, checked against sentences quoted from real 2025-2026 8-Ks."""

from __future__ import annotations

import pytest

from canaryai.signals.sections import split_items
from canaryai.signals.tags import RULES, TAGGED_ITEMS, is_by_reference, tag_section

CASES_301 = [
    (
        "late_filing",
        "because it has not filed its Quarterly Report on Form 10-Q for the quarter ended "
        "June 30, 2026, it has not regained compliance with Nasdaq Listing Rule 5250(c)(1), "
        "which requires listed companies to timely file all required periodic reports",
    ),
    ("late_filing", "is not in compliance with Section 802.01E of the NYSE Listed Company Manual"),
    (
        "bid_price",
        "the Company is not in compliance with the minimum bid price requirement for continued "
        "listing on The Nasdaq Capital Market as set forth in Nasdaq Listing Rule 5550(a)(2)",
    ),
    (
        "bid_price",
        "the Company's common stock is no longer suitable for listing based on abnormally low "
        "selling price levels, pursuant to Section 802.01D of the NYSE Listed Company Manual",
    ),
    (
        "market_value",
        "the continued listing requirement to maintain a minimum Market Value of Publicly Held "
        "Shares (\u201cMVPHS\u201d) of $15,000,000, as set forth in Nasdaq Listing Rule "
        "5450(b)(2)(C)",
    ),
    (
        "equity_deficit",
        "the Company is not in compliance with the stockholders\u2019 equity continued listing "
        "standard in Section 1003(a)(ii) of the NYSE American Company Guide",
    ),
    (
        "public_holders",
        "Listing Rule 5550(a)(3) (the \u201cMinimum Public Holders Rule\u201d), which requires "
        "the Company to maintain a minimum of 300 public holders",
    ),
    (
        "governance",
        "Nasdaq Listing Rule 5605(c)(2)(A), which requires an audit committee to consist of at "
        "least three members",
    ),
    (
        "delist_determination",
        "notifying the Company that the Staff had determined to delist the Company's common stock",
    ),
    (
        "delist_determination",
        "NYSE Regulation has suspended trading of the Company's common stock and determined to "
        "commence proceedings to delist",
    ),
    (
        "regained_compliance",
        "informing the Company that it had regained compliance with the minimum closing bid "
        "price requirements",
    ),
    (
        "merger",
        "in connection with the consummation of the Merger, the Company notified the New York "
        "Stock Exchange that the Merger had been consummated",
    ),
    (
        "exchange_transfer",
        "the Company announced its intention to transfer the listing of its common stock to the "
        "Nasdaq Global Select Market from the New York Stock Exchange",
    ),
    (
        "exchange_transfer",
        "the Company intends to delist its Equity Securities from Nasdaq and transfer the listing "
        "to the Texas Stock Exchange LLC",
    ),
    (
        "tier_downgrade",
        "the Company submitted to Nasdaq an application to transfer the listing of its Listed "
        "Securities from the Nasdaq Global Market to the Nasdaq Capital Market",
    ),
    (
        "delist_determination",
        "the Company received an Additional Staff Determination letter from the Listing "
        "Qualifications Department",
    ),
    (
        "delist_determination",
        "received a letter (the \u201cStaff Determination\u201d) from the Listing "
        "Qualifications Department",
    ),
    (
        "market_value",
        "the Company's MVPHS having been below $15,000,000 for the prior 30 consecutive business "
        "days",
    ),
    (
        "governance",
        "requires the Company to hold an annual meeting of shareholders within twelve months",
    ),
    (
        "voluntary_delisting",
        "the Company provided written notice to Nasdaq, in accordance with Nasdaq Listing Rule "
        "5840(j), of the Company's intention to voluntarily withdraw its common stock",
    ),
    (
        "spac_deadline",
        "IM-5101-2 requires that a special purpose acquisition company complete one or more "
        "business combinations within 36 months",
    ),
]

CASES_204 = [
    (
        "bankruptcy_triggered",
        "The filing of the Chapter 11 Cases constitutes an event of default under the Loan and "
        "Security Agreement",
    ),
    (
        "payment_default",
        "On September 10, 2026, the Company did not pay the approximately $15.8 million "
        "installment of principal due under the Credit Agreement",
    ),
    ("payment_default", "the Company received a notice of maturity default on its mortgage"),
    (
        "default_notice",
        "the Company received a written notice of default from the holder of the Note",
    ),
    (
        "covenant_breach",
        "constitutes a breach of the minimum liquidity covenant under the Credit Agreement",
    ),
    ("forbearance", "the Lenders agreed to a Forbearance Agreement through March 31"),
    (
        "price_trigger",
        "the volume weighted average price (\u201cVWAP\u201d) of the common stock fell below the "
        "Floor Price",
    ),
    (
        "change_of_control",
        "the consummation of the Merger constitutes a Fundamental Change under the Indenture",
    ),
    (
        "redemption",
        "the Issuers issued a conditional notice of full optional redemption to redeem all of the "
        "2029 Secured Notes",
    ),
    (
        "redemption",
        "The closing of the Transaction triggered the obligation to provide partial mandatory "
        "repayment under the Term Loan Credit Agreement",
    ),
]

CASES_103 = [
    (
        "chapter_11",
        "filed voluntary petitions for relief under chapter 11 of title 11 of the United States "
        "Code",
    ),
    ("chapter_7", "filed a voluntary petition under Chapter 7 of the Bankruptcy Code"),
    ("receivership", "the court appointed Robert Stevens as Receiver for the Company"),
    (
        "assignment_for_creditors",
        "the Company entered into a General Assignment for the Benefit of Creditors",
    ),
    (
        "foreign_insolvency",
        "filed a notice of appointment of administrators in the High Court of Justice",
    ),
    ("prepackaged", "to implement the Plan in accordance with the Restructuring Support Agreement"),
    ("plan_effective", "On the Effective Date, the Plan became effective pursuant to its terms"),
]


@pytest.mark.parametrize(("tag", "text"), CASES_301)
def test_301_rules(tag, text):
    assert tag in tag_section("3.01", text)


@pytest.mark.parametrize(("tag", "text"), CASES_204)
def test_204_rules(tag, text):
    assert tag in tag_section("2.04", text)


@pytest.mark.parametrize(("tag", "text"), CASES_103)
def test_103_rules(tag, text):
    assert tag in tag_section("1.03", text)


def test_every_rule_has_a_positive_case():
    covered = {
        "3.01": {t for t, _ in CASES_301},
        "2.04": {t for t, _ in CASES_204},
        "1.03": {t for t, _ in CASES_103},
    }
    for item, rules in RULES.items():
        assert {r.tag for r in rules} == covered[item], item


@pytest.mark.parametrize(
    "text",
    [
        "the Company has not regained compliance with Nasdaq Listing Rule 5250(c)(1)",
        "the Company hasn\u2019t regained compliance",
        "the Company has not yet regained compliance",
    ],
)
def test_negated_regained_compliance(text):
    assert "regained_compliance" not in tag_section("3.01", text)


def test_negation_applies_per_match():
    text = "It has not regained compliance with Rule A. It regained compliance with Rule B."
    assert "regained_compliance" in tag_section("3.01", text)


@pytest.mark.parametrize(
    ("tag", "text"),
    [
        # Hypotheticals in first-notice boilerplate are not determinations.
        (
            "delist_determination",
            "If the Company does not regain compliance, Nasdaq will provide written notification "
            "that its securities are subject to delisting. At that time, the Company may appeal "
            "the delisting determination to a hearings panel.",
        ),
        # Bid-price notices name market value only as a condition for more time.
        (
            "market_value",
            "To qualify, the Company will be required to meet the continued listing requirement "
            "for market value of publicly held shares and all other initial listing standards.",
        ),
        # Moving down a tier buys time: it must not read as a benign exchange transfer.
        (
            "exchange_transfer",
            "the Company may be eligible for an additional 180 calendar day compliance period "
            "if it applies to transfer the listing of its common stock from the Nasdaq Global "
            "Select Market to the Nasdaq Capital Market",
        ),
        (
            "exchange_transfer",
            "the Company applied to transfer its listing from the NYSE to NYSE American",
        ),
    ],
)
def test_boilerplate_does_not_tag(tag, text):
    assert tag not in tag_section("3.01", text)


def test_a_plain_bid_price_notice_is_not_benign():
    text = CASES_301[2][1]
    tags = tag_section("3.01", text)
    assert tags == ["bid_price"]


def test_rule_order_is_stable():
    text = (
        "Staff determined to delist the Company because the bid price was below $1.00 and it "
        "did not timely file its Form 10-Q, as required by Rule 5250(c)(1)."
    )
    assert tag_section("3.01", text) == ["late_filing", "bid_price", "delist_determination"]


def test_untagged_item_returns_empty():
    assert tag_section("5.02", "The CFO resigned in connection with the merger.") == []
    assert "5.02" not in TAGGED_ITEMS


def test_item_title_is_not_tagged():
    # The 3.01 title mentions "Transfer of Listing"; the splitter removes it.
    text = (
        "Item 3.01 Notice of Delisting or Failure to Satisfy a Continued Listing Rule or "
        "Standard; Transfer of Listing.\nOn May 1, Nasdaq notified the Company of a bid price "
        "deficiency."
    )
    (section,) = split_items(text)
    assert tag_section("3.01", section.text) == ["bid_price"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The information set forth in Item 1.03 is incorporated herein by reference.", True),
        ("See Item 8.01.", False),
        (
            "The information set forth in Item 1.01 is incorporated by reference. " + "x" * 500,
            False,
        ),
    ],
)
def test_is_by_reference(text, expected):
    assert is_by_reference(text) is expected


@pytest.mark.parametrize(
    "text",
    [
        "then Nasdaq will notify the Company of its determination to delist the common stock",
        "The Company would have the right to appeal a determination to delist the Common Stock",
    ],
)
def test_hypothetical_determination_is_not_tagged(text):
    assert "delist_determination" not in tag_section("3.01", text)


def test_negated_redemption():
    text = "This Current Report does not constitute a notice of redemption of the Notes."
    assert "redemption" not in tag_section("2.04", text)
