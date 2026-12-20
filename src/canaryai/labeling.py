"""A fast y/n labeling loop: one item, its source text, one keypress.

Used for the label-noise check (is this filtered label really distress?) and,
later, for grader agreement (is this memo claim supported by the source?).
Answers are appended to a CSV as you go, so you can stop at any time and pick
up where you left off.
"""

from __future__ import annotations

import csv
import json
import textwrap
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

ANSWERS = {"y": "yes", "n": "no", "s": "skip"}
FIELDS = ["id", "answer", "note", "labeled_at"]


@dataclass(frozen=True)
class LabelItem:
    id: str
    question: str
    header: str  # e.g. company, date, item
    text: str  # the source text to judge against


def load_items(path: Path) -> list[LabelItem]:
    return [
        LabelItem(**json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def save_items(items: Iterable[LabelItem], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for item in items:
            fh.write(json.dumps(item.__dict__, ensure_ascii=False) + "\n")


def read_answers(path: Path) -> dict[str, dict[str, str]]:
    """Latest answer per item id (re-labeling an item overrides the old answer)."""
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as fh:
        return {row["id"]: row for row in csv.DictReader(fh)}


def summarize(answers: dict[str, dict[str, str]]) -> dict[str, float]:
    yes = sum(a["answer"] == "yes" for a in answers.values())
    no = sum(a["answer"] == "no" for a in answers.values())
    judged = yes + no
    return {
        "yes": yes,
        "no": no,
        "skipped": len(answers) - judged,
        "no_rate": no / judged if judged else float("nan"),
    }


def _show(item: LabelItem, i: int, n: int, out: Callable[[str], None], width: int) -> None:
    out("\n" + "=" * width)
    out(f"[{i}/{n}] {item.header}")
    out("-" * width)
    for para in item.text.strip().splitlines():
        out(textwrap.fill(para, width) if para.strip() else "")
    out("-" * width)
    out(item.question)


def run(
    items: list[LabelItem],
    answers_path: Path,
    *,
    ask: Callable[[str], str] = input,
    out: Callable[[str], None] = print,
    width: int = 100,
) -> dict[str, float]:
    """Label every item that has no answer yet. Returns the summary."""
    done = read_answers(answers_path)
    todo = [it for it in items if it.id not in done]
    out(f"{len(items) - len(todo)} of {len(items)} already labeled; {len(todo)} to go.")
    answers_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not answers_path.exists()
    with answers_path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for i, item in enumerate(todo, len(items) - len(todo) + 1):
            _show(item, i, len(items), out, width)
            while (key := ask("[y]es / [n]o / [s]kip / [q]uit > ").strip().lower()[:1]) not in (
                *ANSWERS,
                "q",
            ):
                out("Please type y, n, s or q.")
            if key == "q":
                break
            note = ask("note (optional) > ").strip() if key == "n" else ""
            row = {
                "id": item.id,
                "answer": ANSWERS[key],
                "note": note,
                "labeled_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
            writer.writerow(row)
            fh.flush()
            done[item.id] = row
    summary = summarize({k: v for k, v in done.items() if k in {it.id for it in items}})
    out(f"\nyes {summary['yes']}, no {summary['no']}, skipped {summary['skipped']}")
    return summary
