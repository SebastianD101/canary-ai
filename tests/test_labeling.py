from __future__ import annotations

import math

from canaryai.labeling import LabelItem, load_items, read_answers, run, save_items


def items(n: int = 3) -> list[LabelItem]:
    return [LabelItem(f"id{i}", "Real?", f"Co {i}", f"text {i}\n\nmore") for i in range(n)]


def scripted(*keys: str):
    it = iter(keys)
    return lambda prompt: next(it)


def test_records_answers_and_notes(tmp_path):
    path = tmp_path / "a.csv"
    lines: list[str] = []
    summary = run(
        items(), path, ask=scripted("y", "n", "merger, not distress", "s"), out=lines.append
    )
    answers = read_answers(path)
    assert [answers[f"id{i}"]["answer"] for i in range(3)] == ["yes", "no", "skip"]
    assert answers["id1"]["note"] == "merger, not distress"
    assert summary == {"yes": 1, "no": 1, "skipped": 1, "no_rate": 0.5}
    assert any("text 0" in line for line in lines)


def test_quit_and_resume(tmp_path):
    path = tmp_path / "a.csv"
    run(items(), path, ask=scripted("y", "q"), out=lambda s: None)
    assert list(read_answers(path)) == ["id0"]
    shown: list[str] = []
    summary = run(items(), path, ask=scripted("n", "", "y"), out=shown.append)
    assert "1 of 3 already labeled; 2 to go." in shown
    assert not any("text 0" in s for s in shown)  # not asked again
    assert summary["yes"] == 2
    assert summary["no"] == 1


def test_rejects_other_keys(tmp_path):
    shown: list[str] = []
    run(items(1), tmp_path / "a.csv", ask=scripted("maybe", "", "Y"), out=shown.append)
    assert shown.count("Please type y, n, s or q.") == 2
    assert read_answers(tmp_path / "a.csv")["id0"]["answer"] == "yes"


def test_empty_summary_and_item_roundtrip(tmp_path):
    summary = run([], tmp_path / "a.csv", ask=scripted(), out=lambda s: None)
    assert math.isnan(summary["no_rate"])
    save_items(items(), tmp_path / "items.jsonl")
    assert load_items(tmp_path / "items.jsonl") == items()
