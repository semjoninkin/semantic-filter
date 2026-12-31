# SPDX-License-Identifier: CC0-1.0
"""Additional stage 1 tests for coverage and text handling."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

FILTER_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = FILTER_DIR.parent
FIXTURES = FILTER_DIR / "fixtures"
sys.path.insert(0, str(FILTER_DIR))

import lexicon_filter  # noqa: E402


def entries() -> list[lexicon_filter.WordEntry]:
    """Load the repository word list."""
    return lexicon_filter.load_words(REPO_ROOT / "words.yaml")


def assert_exact_fixture(category: str) -> list[dict[str, object]]:
    """Compare a fixture category with the recorded expected hits."""
    expected = json.loads((FIXTURES / "expected.json").read_text(encoding="utf-8"))
    report = lexicon_filter.build_words_report(FIXTURES / category, entries())
    assert list(report["files"]) == sorted(expected[category])
    actual = [
        {**hit, "file": f"{category}/{hit['file']}"} for hit in report["hits"]
    ]
    wanted = [
        hit
        for name in sorted(expected[category])
        for hit in expected[category][name]
    ]
    assert actual == wanted
    assert report["hit_count"] == len(wanted)
    return actual


def test_every_word_entry_is_exercised(capsys: pytest.CaptureFixture[str]) -> None:
    """Every active entry hits a positive fixture; cleared entries produce no hit."""
    word_entries = entries()
    positive = lexicon_filter.build_words_report(FIXTURES / "positive", word_entries)
    positive_terms = {hit["term"] for hit in positive["hits"]}
    all_fixtures = lexicon_filter.build_words_report(FIXTURES, word_entries)
    all_terms = {hit["term"] for hit in all_fixtures["hits"]}
    documents = {
        path: lexicon_filter.normalize_apostrophes(path.read_text(encoding="utf-8"))
        for path in lexicon_filter.find_markdown_files(FIXTURES)
    }

    missing: list[str] = []
    covered: list[str] = []
    cleared = [entry for entry in word_entries if entry.status == "cleared"]
    for entry in word_entries:
        if entry.status == "cleared":
            present = any(
                pattern.search(document)
                for pattern in entry.patterns
                for document in documents.values()
            )
            assert entry.word not in all_terms, (
                f"Cleared entry {entry.word!r} produced a hit"
            )
        else:
            present = entry.word in positive_terms
        if present:
            covered.append(entry.word)
        else:
            missing.append(entry.word)

    assert len(word_entries) == 53
    assert not missing, f"Unexercised word entries: {missing}"
    with capsys.disabled():
        print(
            f"Word entry coverage: {len(covered)}/{len(word_entries)} "
            f"({len(word_entries) - len(cleared)} active, {len(cleared)} cleared)"
        )


def test_markdown_contexts() -> None:
    """Code, links, headings, and plain text are scanned and given contexts."""
    hits = assert_exact_fixture("markdown")
    assert {hit["context"] for hit in hits} == {
        "text",
        "code_block",
        "inline_code",
        "link",
        "heading",
    }


def test_soft_line_breaks() -> None:
    """Pattern matches cross soft wraps, but not paragraph or heading boundaries."""
    hits = assert_exact_fixture("line_breaks")
    assert any("\n" in str(hit["matched"]) for hit in hits)


def test_typographic_apostrophes() -> None:
    """Typographic apostrophes match like straight ones and retain original text."""
    hits = assert_exact_fixture("apostrophes")
    assert any("\u2019" in str(hit["matched"]) for hit in hits)
    assert any("\u2018" in str(hit["matched"]) for hit in hits)
    for apostrophe in ("'", "\u2019", "\u2018"):
        assert lexicon_filter.tokenize(f"LET{apostrophe}S compare") == [
            "let's",
            "compare",
        ]


def test_only_listed_word_forms(capsys: pytest.CaptureFixture[str]) -> None:
    """Listed forms match, while an unlisted plural produces no hit."""
    hits = assert_exact_fixture("word_forms")
    source = (REPO_ROOT / "words.yaml").read_text(encoding="utf-8")
    unlisted = "resources"
    assert not re.search(rf"\b{unlisted}\b", source, re.IGNORECASE)
    assert not any(hit["line"] == 3 for hit in hits)
    assert any(hit["line"] == 1 and hit["term"] == "resource" for hit in hits)
    assert any(hit["matched"] == "objects" and hit["term"] == "object" for hit in hits)

    report = lexicon_filter.build_words_report(
        FIXTURES / "word_forms", entries()
    )
    assert lexicon_filter.WORD_FORMS_NOTE in report["notes"]
    assert "Only forms listed in words.yaml" in lexicon_filter.WORD_FORMS_NOTE
