from __future__ import annotations

import pytest

from canaryai.signals.sections import (
    decode,
    document_text,
    find_section,
    html_to_text,
    looks_like_html,
    normalize_text,
    split_items,
)

IXBRL = b"""<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:ix="http://www.xbrl.org/2013/inlineXBRL">
<head><title>8-K</title><style>p {margin:0}</style></head>
<body>
<div style="display:none"><ix:header><ix:hidden>
  <ix:nonNumeric name="dei:EntityRegistrantName">HIDDEN FACT Corp</ix:nonNumeric>
</ix:hidden></ix:header></div>
<p><b>Item&#160;2.04</b></p>
<p><font>Triggering Events That Accelerate or Increase a Direct Financial Obligation.</font></p>
<p>The filing of the <i>Chapter&nbsp;11 Cases</i> constitutes an event of default
   that accelerated the Company&#8217;s obligations.</p>
<table><tr><td>Item 9.01</td><td>Financial Statements and Exhibits.</td></tr>
<tr><td>99.1</td><td>Press release</td></tr></table>
<p style="text-align:center">SIGNATURES</p>
<p>Pursuant to the requirements of the Securities Exchange Act of 1934...</p>
</body></html>"""


# -- text extraction -------------------------------------------------------------


def test_hidden_ixbrl_head_and_styles_are_dropped():
    text = html_to_text(IXBRL)
    assert "HIDDEN FACT" not in text
    assert "margin" not in text
    assert "8-K" not in text  # <title>


def test_inline_markup_joins_and_blocks_break():
    text = html_to_text(IXBRL)
    lines = text.split("\n")
    assert "Item 2.04" in lines  # nbsp -> space, <b> inline
    assert (
        "The filing of the Chapter 11 Cases constitutes an event of default "
        "that accelerated the Company\u2019s obligations."
    ) in lines
    # Table cells share a line, rows break.
    assert "Item 9.01 Financial Statements and Exhibits." in lines
    assert "99.1 Press release" in lines


def test_hidden_check_tolerates_spacing_and_case():
    html = '<body><p>keep</p><div STYLE="color:red; Display : None">drop</div></body>'
    assert html_to_text(html) == "keep"


def test_malformed_html_still_parses():
    html = "<body><p>Item 1.03<p>Bankruptcy or Receivership<div><font>Chapter 11 filed</body>"
    assert html_to_text(html).split("\n\n") == [
        "Item 1.03",
        "Bankruptcy or Receivership",
        "Chapter 11 filed",
    ]


def test_deep_nesting_does_not_overflow_recursion():
    html = "<body>" + "<div>" * 5000 + "deep" + "</div>" * 5000 + "</body>"
    assert html_to_text(html) == "deep"


def test_empty_document():
    assert html_to_text("") == ""


def test_normalize_text_collapses_layout_whitespace():
    raw = "  a\u00a0\u00a0 b \r\n\r\n\r\n\r\nc\t\u2009d  \n"
    assert normalize_text(raw) == "a b\n\nc d"


def test_decode_falls_back_to_cp1252():
    assert decode("\u201cquoted\u201d".encode()) == "\u201cquoted\u201d"
    assert decode(b"\x93quoted\x94") == "\u201cquoted\u201d"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (b"<HTML><BODY>x</BODY></HTML>", True),
        (b'<?xml version="1.0"?><html>', True),
        (b"<DIV>x</DIV>", True),
        (b"ITEM 2.04 Triggering Events <not a tag>", False),
    ],
)
def test_looks_like_html(raw, expected):
    assert looks_like_html(raw) is expected


def test_plain_text_documents_skip_the_parser():
    raw = b"Item 1.03\r\nBankruptcy or Receivership\r\n\r\nOn May 1 we filed <Chapter 11>."
    assert document_text(raw) == (
        "Item 1.03\nBankruptcy or Receivership\n\nOn May 1 we filed <Chapter 11>."
    )


# -- item sections -----------------------------------------------------------------


def test_split_items_on_ixbrl_document():
    sections = split_items(document_text(IXBRL))
    assert [s.item for s in sections] == ["2.04", "9.01"]
    acc = sections[0]
    assert acc.heading == "Item 2.04"
    # Title on its own line is separated from the body.
    assert (
        acc.title == "Triggering Events That Accelerate or Increase a Direct Financial Obligation"
    )
    assert acc.text.startswith("The filing of the Chapter 11 Cases")
    # The last section stops at the signature block.
    assert sections[1].text == "99.1 Press release"


def test_span_points_into_document_text():
    text = document_text(IXBRL)
    section = split_items(text)[0]
    start, end = section.span
    assert text[start:end].startswith("Item 2.04")
    assert section.text in text[start:end]


@pytest.mark.parametrize(
    ("heading", "items", "title"),
    [
        ("ITEM 3.01. NOTICE OF DELISTING", ["3.01"], "NOTICE OF DELISTING"),
        ("Item 1.03 - Bankruptcy or Receivership", ["1.03"], "Bankruptcy or Receivership"),
        ("Item2.04: Triggering Events", ["2.04"], "Triggering Events"),
        ("Item 2. 04 Triggering Events", ["2.04"], "Triggering Events"),
        ("Items 2.03 and 2.04 Debt", ["2.03", "2.04"], "Debt"),
        ("Items 1.01, 2.03 & 2.04.", ["1.01", "2.03", "2.04"], ""),
        ("   Item 5.02 \u2014 Officers", ["5.02"], "Officers"),
    ],
)
def test_heading_variants(heading, items, title):
    sections = split_items(f"{heading}\nOn May 1, the company filed something.")
    assert [s.item for s in sections] == items
    assert {s.title for s in sections} == {title}
    assert {s.text for s in sections} == {"On May 1, the company filed something."}


@pytest.mark.parametrize(
    "line",
    [
        "Item 2.03 of this Current Report on Form 8-K is incorporated by reference.",
        "Item 1.01 above is incorporated herein.",
        "Item 2.04 is incorporated herein by reference.",
        "The information set forth in Item 1.03 is incorporated by reference.",
    ],
)
def test_cross_references_are_not_headings(line):
    text = f"Item 2.04 Triggering Events\nBody.\n{line}\nMore."
    sections = split_items(text)
    assert [s.item for s in sections] == ["2.04"]
    assert line in sections[0].text


def test_sentence_after_bare_heading_is_not_a_title():
    sections = split_items("Item 3.01\nOn April 12, 2023, the Company received a notice.")
    assert sections[0].title == ""
    assert sections[0].text == "On April 12, 2023, the Company received a notice."


def test_no_headings():
    assert split_items("Just a press release.") == []


def test_find_section_prefers_non_empty_and_handles_missing():
    text = "Item 2.04\n\nItem 2.04 Triggering Events\nThe default.\nItem 9.01 Exhibits\n99.1"
    sections = split_items(text)
    found = find_section(sections, "2.04")
    assert found is not None
    assert found.text == "The default."
    assert find_section(sections, "1.03") is None


def test_pre_wrapped_text_keeps_its_lines():
    html = (
        b"<html><body><pre>\nITEM 1.03  BANKRUPTCY OR RECEIVERSHIP\n\n"
        b"On May 1 the Company filed under Chapter 11.\n\nITEM 9.01  EXHIBITS\n</pre></body></html>"
    )
    sections = split_items(document_text(html))
    assert [s.item for s in sections] == ["1.03", "9.01"]
    assert sections[0].text == "On May 1 the Company filed under Chapter 11."
