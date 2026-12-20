"""Attach filing text to metadata signals: excerpt, span and context tags."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable

from canaryai.signals.models import Signal
from canaryai.signals.sections import ItemSection, document_text, find_section, split_items
from canaryai.signals.tags import TAGGED_ITEMS, is_by_reference, tag_section

# Metadata lists the item, but the document has no such section: usually a
# filer's item-coding mistake, which matters for label quality.
SECTION_MISSING = "section_missing"
BY_REFERENCE = "by_reference"
_REFERENCED_ITEM = re.compile(r"\bItems?\s+(\d{1,2}\.\d{2})\b", re.IGNORECASE)


def section_tags(item: str, sections: list[ItemSection]) -> tuple[ItemSection | None, list[str]]:
    """The item's section and its tags.

    A section that only says "see Item 1.03" is tagged with the text of the
    items it points to, so a 2.04 that defers to the bankruptcy item still
    reads as bankruptcy-triggered.
    """
    section = find_section(sections, item)
    if section is None:
        return None, [SECTION_MISSING]
    text, extra = section.text, []
    if is_by_reference(text):
        extra = [BY_REFERENCE]
        for ref in dict.fromkeys(_REFERENCED_ITEM.findall(text)):
            target = find_section(sections, ref) if ref != item else None
            if target is not None:
                text += "\n" + target.text
    return section, tag_section(item, text) + extra


def enrich_signal(signal: Signal, sections: list[ItemSection]) -> Signal:
    if signal.kind != "item":
        return signal
    section, tags = section_tags(signal.code, sections)
    return signal.model_copy(
        update={
            "tags": tuple(tags),
            "excerpt": section.text if section else None,
            "span": section.span if section else None,
        }
    )


def enrich_signals(
    signals: Iterable[Signal],
    fetch: Callable[[str], bytes],
    *,
    codes: Iterable[str] = TAGGED_ITEMS,
) -> list[Signal]:
    """Enrich item signals whose code is in `codes`; others pass through.

    `fetch` maps a document URL to its bytes (e.g. `EdgarClient.fetch_bytes`
    with a cache); each filing is fetched and parsed once.
    """
    wanted = set(codes)
    parsed: dict[str, list[ItemSection]] = {}
    out = []
    for signal in signals:
        if signal.kind != "item" or signal.code not in wanted or not signal.source_url:
            out.append(signal)
            continue
        url = signal.source_url
        if url not in parsed:
            parsed[url] = split_items(document_text(fetch(url)))
        out.append(enrich_signal(signal, parsed[url]))
    return out
