"""Deterministic context tags for distress item sections.

A tag says *why* an item was filed, e.g. a 3.01 because of a late 10-Q
(`late_filing`) versus because a merger closed (`merger`). The label builder
uses them to filter out non-distress events, and the agent uses them to avoid
alarms on benign filings, so "non-distress" is defined in exactly one place.

Rules are regexes written against real filings (exchange rule numbers are the
most reliable cue: Nasdaq 5550(a)(2) is always the $1 bid price rule). They
favour recall: a section can carry several tags, and the consumer decides
which combinations matter. Tags never change severity on their own.
"""

from __future__ import annotations

import re
from typing import NamedTuple

_FLAGS = re.IGNORECASE
_APOS = "['\u2019]"  # straight or curly apostrophe
# Looked for just before a negatable match: "has not regained compliance".
_NEGATION = re.compile(r"\b(?:not|never|yet|no longer)\b|n" + _APOS + r"t\b", _FLAGS)
_NEGATION_WINDOW = 25
# A section that only points elsewhere: "The information set forth in Item
# 1.03 is incorporated herein by reference."
_BY_REFERENCE = re.compile(r"incorporated\b[^.]{0,60}\bby reference", _FLAGS)
_BY_REFERENCE_MAX = 400


class Rule(NamedTuple):
    tag: str
    pattern: re.Pattern[str]
    negatable: bool = False


def _rule(tag: str, *alternatives: str, negatable: bool = False) -> Rule:
    return Rule(tag, re.compile("|".join(f"(?:{a})" for a in alternatives), _FLAGS), negatable)


_QUOTE = '["\u201c]'  # straight or curly double quote
_EQUITY = rf"(?:stock|share)holders{_APOS}?\s+(?:equity|deficit)"
# "transfer the listing of its common stock from X to the ..." (destination follows).
_TRANSFER = r"\btransfer\w*\b[^.]{0,160}?\bto (?:the )?"

RULES: dict[str, tuple[Rule, ...]] = {
    "3.01": (
        # Reasons for a listing deficiency.
        _rule(
            "late_filing",
            r"5250\(c\)\(1\)",
            r"802\.01E",
            r"Section 1007\b",
            r"timely file",
            r"(?:not|failure to|failed to|did not)\s+(?:timely\s+)?file[^.]{0,80}?"
            r"(?:form 10-[kq]|annual report|quarterly report|periodic report)",
            r"delinquen\w*[^.]{0,40}(?:filing|periodic report|form 10-[kq])",
        ),
        _rule(
            "bid_price",
            r"bid price",
            r"5550\(a\)\(2\)",
            r"5450\(a\)\(1\)",
            r"802\.01[CD]",
            r"low selling price",
        ),
        _rule(
            # Not the bare phrase "market value of publicly held shares": bid-price
            # notices name it as a condition for a second compliance period.
            "market_value",
            r"\bMVLS\b",
            r"\bMVPHS\b",
            r"5550\(b\)\(2\)",
            r"5450\(b\)\(2\)\(C\)",
            r"5450\(b\)\(3\)\(C\)",
            r"802\.01B",
            r"(?:below|less than|fail\w* to (?:comply|meet|maintain)|not in compliance|deficien\w*)"
            r"[^.]{0,80}market (?:value|capitali[sz]ation)",
            r"market (?:value|capitali[sz]ation)[^.]{0,80}(?:below|less than)",
        ),
        _rule("equity_deficit", _EQUITY, r"5550\(b\)\(1\)", r"5450\(b\)\(1\)", r"1003\(a\)"),
        _rule(
            "public_holders",
            r"(?:public|round lot) holders",
            r"5550\(a\)\([34]\)",
            r"5450\(a\)\(2\)",
        ),
        _rule(
            "governance",
            r"\b5605\b",
            r"\b5620\b",
            r"\b5635\b",
            r"303A",
            r"audit committee",
            r"annual meeting",
            r"corporate governance",
        ),
        _rule(
            "spac_deadline",
            r"IM-5101-2",
            r"complete (?:a|an|its|one or more)[^.]{0,30}"
            r"business combination[^.]{0,40}within",
        ),
        # Where the process stands.
        _rule(
            # A determination actually made, not the boilerplate "the Company may
            # appeal the delisting determination" found in most first notices.
            "delist_determination",
            r"determined to delist",
            r"commence proceedings to delist",
            r"scheduled for delisting",
            r"(?:received|issued|receipt of|delivered)\s+(?:a|an|the)\s+(?:additional\s+)?"
            r"(?:staff\s+)?(?:delisting\s+)?determination",
            r"\(the\s+"
            + _QUOTE
            + r"?(?:additional\s+)?(?:staff\s+)?(?:delisting\s+)?determination",
        ),
        _rule(
            "regained_compliance",
            r"regained compliance",
            r"matter (?:is|was) (?:now )?closed",
            negatable=True,
        ),
        # Benign causes: these are what the label filters remove.
        _rule(
            "merger",
            r"(?:consummation|completion|closing|effectiveness) of the "
            r"(?:merger|acquisition|transaction|business combination|arrangement|offer)",
            r"as a result of the merger",
            r"effective time of the merger",
            r"\bmerger sub\b",
        ),
        _rule(
            # A move to another exchange. Moving down a tier is not benign: see below.
            "exchange_transfer",
            _TRANSFER + r"(?:new york stock exchange|nyse(?! american)|nasdaq global"
            r"|texas stock exchange|txse|cboe)",
        ),
        _rule(
            # Nasdaq Global -> Capital Market, or NYSE -> NYSE American: done to buy a
            # second compliance period, so it is a distress signal, not a benign move.
            "tier_downgrade",
            _TRANSFER + r"(?:nasdaq capital market|nyse american)",
        ),
        _rule(
            "voluntary_delisting",
            r"voluntar\w+\s+(?:withdraw|delist)",
            r"intention to (?:voluntarily )?(?:withdraw|delist)",
            r"5840\(j\)",
        ),
    ),
    "2.04": (
        _rule("bankruptcy_triggered", r"chapter\s+(?:11|7)\b", r"bankruptcy", r"insolvency"),
        _rule(
            "payment_default",
            r"(?:did not|failed to|failure to|elected not to|will not|unable to)\s+"
            r"(?:make|pay|remit|repay)",
            r"non-?payment",
            r"(?:maturity|payment) default",
            r"missed",
        ),
        _rule(
            "default_notice",
            r"notice of (?:default|acceleration|event of default)",
            r"default notice",
            r"reservation of rights",
            r"demanding (?:immediate )?payment",
        ),
        _rule(
            "covenant_breach",
            r"(?:breach|violation|non-?compliance)\s+(?:of|with)[^.]{0,40}covenant",
            r"covenant (?:breach|violation|default)",
        ),
        _rule("forbearance", r"forbearance"),
        _rule("price_trigger", r"floor price", r"\bVWAP\b", r"volume weighted average price"),
        # Benign causes.
        _rule("change_of_control", r"change (?:of|in) control", r"fundamental change"),
        _rule(
            "redemption",
            r"(?:optional|full|conditional) redemption",
            r"notice of redemption",
            r"(?:repaid|prepaid|redeemed) in full",
            r"repayment in full",
            r"(?:mandatory|partial) (?:prepayment|repayment)",
            r"repayment of the (?:prior|existing)",
            negatable=True,  # "does not constitute a notice of redemption"
        ),
    ),
    "1.03": (
        _rule("chapter_11", r"chapter\s+11\b"),
        _rule("chapter_7", r"chapter\s+7\b"),
        _rule("receivership", r"\breceiver(?:ship)?\b"),
        _rule("assignment_for_creditors", r"assignment for the benefit of creditors"),
        _rule(
            "foreign_insolvency",
            r"\bCCAA\b",
            r"Companies" + _APOS + r"? Creditors Arrangement Act",
            r"\badministrators?\b",
            r"\bliquidators?\b",
            r"winding[- ]up",
        ),
        _rule("prepackaged", r"pre-?packaged", r"restructuring support agreement"),
        _rule(
            "plan_effective",
            r"plan (?:became|becomes|has become) effective",
            r"emerge[ds]? from (?:chapter 11|bankruptcy)",
            r"confirmation order",
            r"order confirming",
            r"confirmed the plan",
        ),
    ),
}

TAGGED_ITEMS = frozenset(RULES)


def _matches(rule: Rule, text: str) -> bool:
    if not rule.negatable:
        return rule.pattern.search(text) is not None
    for m in rule.pattern.finditer(text):
        before = text[max(0, m.start() - _NEGATION_WINDOW) : m.start()]
        if not _NEGATION.search(before):
            return True
    return False


def is_by_reference(text: str) -> bool:
    """True when a section is only a pointer to another item's text."""
    return len(text) <= _BY_REFERENCE_MAX and _BY_REFERENCE.search(text) is not None


def tag_section(item: str, text: str) -> list[str]:
    """Tags for one item's section text, in rule order. Untagged items get []."""
    return [rule.tag for rule in RULES.get(item, ()) if _matches(rule, text)]
