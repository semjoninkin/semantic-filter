# SPDX-License-Identifier: CC0-1.0
"""Tests for gold-corpus structure and evaluator arithmetic."""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

FILTER_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = FILTER_DIR.parent
GOLD = FILTER_DIR / "fixtures" / "gold" / "gold.yaml"
sys.path.insert(0, str(FILTER_DIR))

from lexer.evaluation import LABELS, metrics, outcome, summarize  # noqa: E402
from lexer.matching import load_words  # noqa: E402


def test_metric_arithmetic() -> None:
    assert metrics(2, 1, 1, 3) == {
        "tp": 2,
        "fp": 1,
        "fn": 1,
        "tn": 3,
        "precision": 2 / 3,
        "recall": 2 / 3,
        "f1": 2 / 3,
    }
    empty = metrics(0, 0, 0, 0)
    assert empty["precision"] is None
    assert empty["recall"] is None
    assert empty["f1"] is None
    assert outcome("problematic", True) == "tp"
    assert outcome("problematic", False) == "fn"
    assert outcome("technical", True) == "fp"
    assert outcome("absent", False) == "tn"
    assert outcome("unclear", True) is None


def test_summary_arithmetic_on_synthetic_items() -> None:
    results = [
        {
            "id": "a",
            "term": "tool",
            "label": "problematic",
            "hits": [{"match_type": "exact", "status": "flagged"}],
        },
        {
            "id": "b",
            "term": "tool",
            "label": "problematic",
            "hits": [],
        },
        {
            "id": "c",
            "term": "tool",
            "label": "technical",
            "hits": [{"match_type": "stem", "status": "needs_review"}],
        },
        {
            "id": "d",
            "term": "use",
            "label": "absent",
            "hits": [],
        },
        {
            "id": "e",
            "term": "use",
            "label": "unclear",
            "hits": [{"match_type": "exact", "status": "flagged"}],
        },
    ]
    all_hits = summarize(results, "all_hits")
    assert all_hits["overall"]["tp"] == 1
    assert all_hits["overall"]["fn"] == 1
    assert all_hits["overall"]["fp"] == 1
    assert all_hits["overall"]["tn"] == 1
    assert all_hits["unclear_excluded"] == 1
    assert all_hits["overall"]["precision"] == 0.5
    assert all_hits["overall"]["recall"] == 0.5

    flagged = summarize(results, "flagged_only")
    assert flagged["overall"]["tp"] == 1
    assert flagged["overall"]["fn"] == 1
    assert flagged["overall"]["fp"] == 0
    assert flagged["overall"]["tn"] == 2
    assert flagged["unclear_excluded"] == 1


def test_gold_corpus_is_well_formed() -> None:
    text = GOLD.read_text(encoding="utf-8")
    assert text.startswith("# DRAFT labels written by the assistant; pending human review.")
    items = yaml.safe_load(text)
    assert isinstance(items, list)
    words = load_words(REPO_ROOT / "words.yaml")
    known = {entry.word for entry in words}
    active = {entry.word for entry in words if entry.status != "cleared"}
    ids = [item["id"] for item in items]
    assert len(ids) == len(set(ids))
    covered = set()
    for item in items:
        assert set(item) <= {"id", "text", "term", "label", "reviewed", "note"}
        assert isinstance(item["id"], str) and item["id"]
        assert isinstance(item["text"], str) and item["text"].strip()
        assert item["term"] in known
        assert item["label"] in LABELS
        assert isinstance(item["reviewed"], bool)
        if "note" in item:
            assert isinstance(item["note"], str) and item["note"].strip()
        if item["label"] == "problematic":
            covered.add(item["term"])
    assert active <= covered
    assert 120 <= len(items) <= 180
