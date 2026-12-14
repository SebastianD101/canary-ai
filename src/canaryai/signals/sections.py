"""Turn a filing document into plain text and split it into 8-K item sections.

HTML is parsed with selectolax (a real HTML5 parser), so malformed markup
still yields a correct tree and hidden inline-XBRL blocks can be dropped as
whole subtrees. Plain-text documents (common before ~2010) skip the parser.

Offsets in `ItemSection` index into the normalized text returned by
`document_text`, so a memo can cite an exact span.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict
from selectolax.lexbor import LexborHTMLParser, LexborNode

# Subtrees that never hold readable filing text.
_SKIP_TAGS = frozenset({"head", "script", "style", "title", "ix:header", "noscript", "template"})
# Elements that start a new line; cells get a space so table rows stay one line.
_BLOCK_TAGS = frozenset(
    {
        "address", "article", "aside", "blockquote", "br", "center", "dd", "div", "dl", "dt",
        "fieldset", "figcaption", "figure", "footer", "form", "h1", "h2", "h3", "h4", "h5",
        "h6", "header", "hr", "li", "main", "nav", "ol", "p", "section", "table",
        "tbody", "thead", "tfoot", "tr", "ul",
    }
)  # fmt: skip
_CELL_TAGS = frozenset({"td", "th"})
_HIDDEN_STYLE = re.compile(r"display\s*:\s*none", re.IGNORECASE)
_HTML_SNIFF = re.compile(rb"<\s*(html|body|div|p|table|font|xml)\b", re.IGNORECASE)

# Unicode spaces EDGAR documents use for layout (nbsp, en/em/thin spaces, ...).
_SPACES = re.compile(r"[ \t\f\v\u00a0\u2000-\u200b\u202f\u205f\u3000]+")
_BLANK_RUN = re.compile(r"\n{3,}")
# HTML whitespace (not nbsp): collapses to one space inside text, as in a browser.
_HTML_WS = re.compile(r"[ \t\n\r\f]+")


def decode(raw: bytes) -> str:
    """EDGAR documents are UTF-8 or, mostly in older filings, Windows-1252."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def looks_like_html(raw: bytes) -> bool:
    return _HTML_SNIFF.search(raw[:4096]) is not None


def _is_hidden(node: LexborNode) -> bool:
    style = node.attributes.get("style") if node.attributes else None
    return bool(style and _HIDDEN_STYLE.search(style))


def html_to_text(html: str | bytes) -> str:
    """Readable text: block elements become line breaks, hidden content is dropped."""
    if isinstance(html, bytes):
        html = decode(html)
    tree = LexborHTMLParser(html)
    root = tree.body or tree.root
    if root is None:
        return ""
    parts: list[str] = []
    # Iterative walk (deeply nested filings would overflow recursion). A None
    # entry on the stack marks "this block element has closed".
    stack: list[LexborNode | str | None] = [root]
    while stack:
        item = stack.pop()
        if item is None:
            parts.append("\n")
            continue
        if isinstance(item, str):
            parts.append(item)
            continue
        tag = item.tag
        if tag == "-text":
            parts.append(_HTML_WS.sub(" ", item.text_content or ""))
            continue
        if tag is None or tag.startswith(("_", "!", "-")) or tag in _SKIP_TAGS or _is_hidden(item):
            continue  # comments, doctype, hidden subtrees
        if tag == "pre":
            # Older filings wrap a whole plain-text document in <pre>: keep its lines.
            parts.extend(["\n", item.text(deep=True), "\n"])
            continue
        if tag in _BLOCK_TAGS:
            parts.append("\n")
            stack.append(None)
        elif tag in _CELL_TAGS:
            stack.append(" ")
        stack.extend(reversed(list(item.iter(include_text=True))))
    return normalize_text("".join(parts))


def normalize_text(text: str) -> str:
    """Collapse layout whitespace; keep single blank lines between paragraphs."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_SPACES.sub(" ", line).strip() for line in text.split("\n")]
    return _BLANK_RUN.sub("\n\n", "\n".join(lines)).strip()


def document_text(raw: bytes) -> str:
    """Normalized plain text of a filing's primary document (HTML or text)."""
    return html_to_text(raw) if looks_like_html(raw) else normalize_text(decode(raw))


# -- item sections ------------------------------------------------------------

_ITEM_NO = r"\d{1,2}\s?\.\s?\d{2}"
# A heading starts a line: "Item 2.04", "ITEM 2.04.", "Items 2.03 and 2.04 -", "Item2.04".
_HEADING = re.compile(
    rf"^[ \t]*items?[ \t]*(?P<nums>{_ITEM_NO}(?:[ \t]*(?:,|and|&)[ \t]*{_ITEM_NO})*)"
    # ...but "Item 2.03 of this Current Report is incorporated..." is a reference.
    r"(?![ \t]*(?:of|above|below|is|are|herein|hereof|in|to)\b)"
    r"(?P<rest>[^\n]*)$",
    re.IGNORECASE | re.MULTILINE,
)
_NUM = re.compile(_ITEM_NO)
# The signature block ends the last item; its text is never item content.
_SIGNATURES = re.compile(r"^[ \t]*signatures?[ \t]*$", re.IGNORECASE | re.MULTILINE)
_TITLE_TRIM = " \t.:-\u2013\u2014|"
_WORD = re.compile(r"[A-Za-z][A-Za-z'\u2019-]*")
_MAX_TITLE = 200
# Words left lowercase in Title Case ("Entry into a Material Definitive Agreement").
_MINOR_WORDS = frozenset(
    {"a", "an", "and", "as", "at", "by", "for", "from", "in", "into", "of", "off", "on", "or",
     "that", "the", "to", "under", "upon", "with"}
)  # fmt: skip


class ItemSection(BaseModel):
    model_config = ConfigDict(frozen=True)

    item: str  # "2.04"
    heading: str  # the heading line as written
    title: str  # the item title as written ("Bankruptcy or Receivership"), may be ""
    start: int  # offset of the heading in the document text
    end: int  # exclusive end of the section
    text: str  # section body, heading and title excluded

    @property
    def span(self) -> tuple[int, int]:
        return self.start, self.end


def _item_no(raw: str) -> str:
    major, minor = re.sub(r"\s", "", raw).split(".")
    return f"{int(major)}.{minor}"


def _looks_like_title(line: str) -> bool:
    """Item titles are short and Title Case (minor words aside); body sentences are not."""
    words = [w for w in _WORD.findall(line) if w.lower() not in _MINOR_WORDS]
    return 0 < len(line) <= _MAX_TITLE and bool(words) and all(w[0].isupper() for w in words)


def _split_title(rest: str, body: str) -> tuple[str, str]:
    """Separate the item title from the body.

    The title is either on the heading line ("Item 1.03 Bankruptcy...") or,
    when the heading is just "Item 1.03", on the first line of the body.
    """
    title = rest.strip(_TITLE_TRIM)
    if title:
        return title, body
    first, _, remainder = body.partition("\n")
    if _looks_like_title(first.strip()):
        return first.strip(_TITLE_TRIM), remainder.strip()
    return "", body


def split_items(text: str) -> list[ItemSection]:
    """Split document text into item sections, in document order.

    A combined heading ("Items 2.03 and 2.04") yields one section per item
    with the same text. The last section stops at the signature block.
    """
    headings = list(_HEADING.finditer(text))
    sig = _SIGNATURES.search(text, headings[-1].end()) if headings else None
    doc_end = sig.start() if sig else len(text)
    out = []
    for i, m in enumerate(headings):
        end = headings[i + 1].start() if i + 1 < len(headings) else doc_end
        title, body = _split_title(m.group("rest"), text[m.end() : end].strip())
        heading = m.group(0).strip()
        for num in dict.fromkeys(_item_no(n) for n in _NUM.findall(m.group("nums"))):
            out.append(
                ItemSection(
                    item=num, heading=heading, title=title, start=m.start(), end=end, text=body
                )
            )
    return out


def find_section(sections: list[ItemSection], item: str) -> ItemSection | None:
    """The first non-empty section for `item` (headings can repeat, e.g. in page headers)."""
    matches = [s for s in sections if s.item == item]
    return next((s for s in matches if s.text), matches[0] if matches else None)
