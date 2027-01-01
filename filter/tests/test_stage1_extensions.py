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
        {**hit, "file": f"{category}/{hit['file']}"}
        for hit in report["hits"]
        if hit["context"] != "path"
    ]
    wanted = [
        hit
        for name in sorted(expected[category])
        for hit in expected[category][name]
    ]
    assert actual == wanted
    assert report["hit_count"] == len(wanted) + report["counts_by_context"]["path"]
    assert sum(1 for hit in report["hits"] if hit["context"] == "path") == report["counts_by_context"]["path"]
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


def test_word_forms_match_through_lemmas(capsys: pytest.CaptureFixture[str]) -> None:
    """Unlisted inflections match through spaCy lemmas."""
    hits = assert_exact_fixture("word_forms")
    source = (REPO_ROOT / "words.yaml").read_text(encoding="utf-8")
    for unlisted in ("resources", "owning"):
        assert not re.search(rf"\b{unlisted}\b", source, re.IGNORECASE)
    assert any(
        hit["matched"] == "resources"
        and hit["term"] == "resource"
        and hit["match_type"] == "lemma"
        and hit["status"] == "needs_review"
        for hit in hits
    )
    assert any(
        hit["matched"] == "owned"
        and hit["term"] == "own"
        and hit["match_type"] == "lemma"
        for hit in hits
    )
    assert any(
        hit["matched"] == "Owning"
        and hit["term"] == "own"
        and hit["match_type"] == "lemma"
        for hit in hits
    )
    assert any(hit["line"] == 1 and hit["term"] == "resource" for hit in hits)
    assert any(hit["matched"] == "objects" and hit["term"] == "object" for hit in hits)

    report = lexicon_filter.build_words_report(FIXTURES / "word_forms", entries())
    assert lexicon_filter.WORD_FORMS_NOTE in report["notes"]
    with capsys.disabled():
        for hit in hits:
            if hit["match_type"] == "lemma":
                print(
                    f"lemma hit: {hit['file']}:{hit['line']} "
                    f"{hit['matched']!r} -> {hit['term']} ({hit['status']})"
                )


def test_stem_only_matches_need_review(capsys: pytest.CaptureFixture[str]) -> None:
    """Matches found only through a stem are needs_review."""
    hits = assert_exact_fixture("stem")
    assert hits
    assert all(hit["match_type"] == "stem" for hit in hits)
    assert all(hit["status"] == "needs_review" for hit in hits)
    with capsys.disabled():
        for hit in hits:
            print(
                f"stem hit: {hit['file']}:{hit['line']} "
                f"{hit['matched']!r} -> {hit['term']} ({hit['status']})"
            )


def test_match_type_precedence() -> None:
    """Exact matches win over lemma matches, and lemma matches win over stems."""
    hits = assert_exact_fixture("precedence")
    by_match = {(hit["matched"], hit["term"]): hit["match_type"] for hit in hits}
    assert by_match[("resource", "resource")] == "exact"
    assert by_match[("resources", "resource")] == "lemma"
    assert by_match[("useful", "use")] == "stem"
    assert by_match[("object", "object")] == "exact"
    assert by_match[("objects", "object")] == "exact"
    assert not any(
        hit["matched"] == "resources" and hit["match_type"] == "stem" for hit in hits
    )


def test_reviews_baseline_is_applied() -> None:
    """A recorded decision turns a needs_review hit into reviewed."""
    reviews = lexicon_filter.load_reviews(FIXTURES / "reviews" / "reviews.yaml")
    assert len(reviews) == 1
    expected = json.loads((FIXTURES / "expected.json").read_text(encoding="utf-8"))
    report = lexicon_filter.build_words_report(
        FIXTURES / "reviews", entries(), reviews
    )
    assert [hit for hit in report["hits"] if hit["context"] != "path"] == expected["reviews"]["reviews.md"]
    assert report["counts_by_status"]["reviewed"] == 1
    reviewed = [hit for hit in report["hits"] if hit["status"] == "reviewed"]
    assert reviewed[0]["decision"] == "keep"
    assert reviewed[0]["term"] == "dominant"

    baseline = lexicon_filter.load_reviews(FILTER_DIR / "reviews.yaml")
    assert baseline == []
    plain = lexicon_filter.build_words_report(FIXTURES / "reviews", entries())
    assert all(hit["status"] != "reviewed" for hit in plain["hits"])
    assert any(
        hit["term"] == "dominant" and hit["status"] == "needs_review"
        for hit in plain["hits"]
    )
