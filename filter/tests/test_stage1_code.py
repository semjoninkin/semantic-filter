# SPDX-License-Identifier: CC0-1.0
"""Stage 1 tests for opt-in scanning of Python source."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

FILTER_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = FILTER_DIR.parent
FIXTURES = FILTER_DIR / "fixtures"
CODE = FIXTURES / "code"
sys.path.insert(0, str(FILTER_DIR))

import lexicon_filter  # noqa: E402


def entries() -> list[lexicon_filter.WordEntry]:
    """Load the repository word list."""
    return lexicon_filter.load_words(REPO_ROOT / "words.yaml")


def code_report() -> dict[str, object]:
    """Match the code fixtures with Python scanning enabled."""
    return lexicon_filter.build_words_report(CODE, entries(), include_code=True)


def test_code_fixtures_match_expected(capsys: pytest.CaptureFixture[str]) -> None:
    """Python fixtures produce exactly the recorded hits."""
    expected = json.loads((CODE / "expected.json").read_text(encoding="utf-8"))
    report = code_report()
    assert report["include_code"] is True
    assert report["python_files"] == 2
    assert report["markdown_files"] == 1
    assert list(report["files"]) == sorted(expected)
    assert [hit for hit in report["hits"] if hit["context"] != "path"] == [hit for name in sorted(expected) for hit in expected[name]]
    assert report["hits"]
    sample = [hit for hit in report["hits"] if hit["file"] == "sample_identifiers.py" and hit["context"] != "path"]
    assert sample == expected["sample_identifiers.py"]
    assert all(hit["context"] == "code_file" for hit in sample)
    assert all(hit["match_type"] in {"exact", "lemma", "stem"} for hit in report["hits"])
    with capsys.disabled():
        for hit in report["hits"]:
            print(
                f"code hit: {hit['file']}:{hit['line']} {hit['matched']!r} -> "
                f"{hit['term']} {hit['match_type']} {hit['status']} {hit['context']}"
            )


def test_identifiers_are_not_split() -> None:
    """camelCase and snake_case identifiers produce no hits."""
    report = code_report()
    hits = [hit for hit in report["hits"] if hit["file"] == "sample_identifiers.py" and hit["context"] != "path"]
    identifier_lines = {4, 5, 6, 7, 8, 9}
    source = (CODE / "sample_identifiers.py").read_text(encoding="utf-8").splitlines()
    assert source[3] == 'userName = "account"'
    assert source[6] == 'user_name = "account"'
    assert not any(hit["line"] in identifier_lines for hit in hits)
    matched = {hit["matched"] for hit in hits}
    assert matched.isdisjoint(
        {"userName", "toolId", "ownerRecord", "user_name", "tool_id", "owner_record"}
    )


def test_stem_pairs_are_needs_review(capsys: pytest.CaptureFixture[str]) -> None:
    """Stem-only matches in Python source are needs_review, and stems are recorded."""
    report = code_report()
    stem_hits = [hit for hit in report["hits"] if hit["match_type"] == "stem"]
    assert stem_hits
    assert all(hit["status"] == "needs_review" for hit in stem_hits)

    pairs = [
        ("utilize", "utility"),
        ("general", "generate"),
        ("universe", "university"),
        ("organ", "organization"),
        ("news", "new"),
        ("policy", "police"),
    ]
    conflated: list[str] = []
    with capsys.disabled():
        for left, right in pairs:
            left_stem = lexicon_filter.stem_word(left)
            right_stem = lexicon_filter.stem_word(right)
            same = left_stem == right_stem
            if same:
                conflated.append(f"{left}/{right}")
            print(
                f"stem pair: {left} -> {left_stem}; {right} -> {right_stem}; "
                f"conflated: {same}"
            )
        print("conflated pairs: " + (", ".join(conflated) if conflated else "none"))
    assert "utilize/utility" in conflated


def test_default_scan_ignores_python() -> None:
    """Without --include-code, Python files are not scanned."""
    default_fixtures = lexicon_filter.find_markdown_files(FIXTURES)
    assert all(path.suffix == ".md" for path in default_fixtures)
    assert len(default_fixtures) == 12
    assert lexicon_filter.find_scan_files(FIXTURES, include_code=False) == default_fixtures

    included = lexicon_filter.find_scan_files(CODE, include_code=True)
    assert [path.name for path in included] == [
        "sample_identifiers.py",
        "stoplist_imports.py",
        "stoplist_prose.md",
    ]

    default_code = lexicon_filter.build_words_report(CODE, entries())
    expected = json.loads((CODE / "expected.json").read_text(encoding="utf-8"))
    assert default_code["include_code"] is False
    assert default_code["python_files"] == 0
    assert list(default_code["files"]) == ["stoplist_prose.md"]
    assert [hit for hit in default_code["hits"] if hit["context"] != "path"] == expected["stoplist_prose.md"]

    repository = lexicon_filter.build_words_report(REPO_ROOT, entries())
    assert repository["python_files"] == 0
    assert not any(name.endswith(".py") for name in repository["files"])
