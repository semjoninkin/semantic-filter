# SPDX-License-Identifier: CC0-1.0
"""Tests for the temporary manual-review routing rule.

Every hit is routed to needs_review, Markdown text included, as are Python
code, configuration files, file and directory names, and soft-mode files.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

FILTER_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = FILTER_DIR.parent
sys.path.insert(0, str(FILTER_DIR))

import lexicon_filter  # noqa: E402
from lexer.report import STATUSES, route_all_to_review  # noqa: E402


def entries() -> list[lexicon_filter.WordEntry]:
    return lexicon_filter.load_words(REPO_ROOT / "words.yaml")


def content_hits(report: dict, name: str) -> list[dict]:
    return [
        hit
        for hit in report["hits"]
        if hit["file"] == name and hit["context"] != "path"
    ]


def test_markdown_text_is_needs_review(tmp_path: Path) -> None:
    (tmp_path / "notes.md").write_text("tool" + chr(10), encoding="utf-8")
    report = lexicon_filter.build_words_report(tmp_path, entries())
    hits = content_hits(report, "notes.md")
    assert hits
    assert all(hit["file_type"] == "markdown" for hit in hits)
    assert all(hit["status"] == "needs_review" for hit in hits)
    assert report["counts_by_status"]["flagged"] == 0


def test_python_hits_are_never_flagged(tmp_path: Path) -> None:
    (tmp_path / "script.py").write_text(
        "import resource" + chr(10) + "tool = 1" + chr(10), encoding="utf-8"
    )
    report = lexicon_filter.build_words_report(tmp_path, entries(), include_code=True)
    hits = content_hits(report, "script.py")
    assert hits
    assert all(hit["file_type"] == "python" for hit in hits)
    assert all(hit["status"] == "needs_review" for hit in hits)


@pytest.mark.parametrize(
    ("name", "file_type"),
    [
        ("settings.yaml", "yaml"),
        ("settings.yml", "yaml"),
        ("run.sh", "shell"),
        ("run.bash", "shell"),
        ("Dockerfile", "dockerfile"),
    ],
)
def test_config_hits_are_never_flagged(
    tmp_path: Path, name: str, file_type: str
) -> None:
    (tmp_path / name).write_text("tool" + chr(10), encoding="utf-8")
    report = lexicon_filter.build_words_report(
        tmp_path, entries(), include_config=True
    )
    hits = content_hits(report, name)
    assert hits
    assert all(hit["file_type"] == file_type for hit in hits)
    assert all(hit["status"] == "needs_review" for hit in hits)


def test_path_hits_are_never_flagged(tmp_path: Path) -> None:
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "resource-notes.md").write_text("plain" + chr(10), encoding="utf-8")
    report = lexicon_filter.build_words_report(tmp_path, entries())
    paths = [hit for hit in report["hits"] if hit["context"] == "path"]
    assert {hit["path_type"] for hit in paths} == {"file", "directory"}
    assert all(hit["status"] == "needs_review" for hit in paths)


def test_soft_hits_are_never_flagged_and_keep_soft_fields(tmp_path: Path) -> None:
    (tmp_path / "plain.txt").write_text("tool" + chr(10), encoding="utf-8")
    report = lexicon_filter.build_words_report(tmp_path, entries(), include_soft=True)
    hits = content_hits(report, "plain.txt")
    assert hits
    assert all(hit["status"] == "needs_review" for hit in hits)
    assert all(hit["mode"] == "soft" and hit["warning"] for hit in hits)


def test_routing_keeps_existing_status_rules() -> None:
    hits = [
        {"file_type": "markdown", "context": "text", "status": "flagged"},
        {"file_type": "markdown", "context": "path", "status": "flagged"},
        {"file_type": "python", "context": "code_file", "status": "flagged"},
        {"file_type": "python", "context": "code_file", "status": "needs_review"},
        {"file_type": "other", "context": "text", "status": "flagged"},
    ]
    route_all_to_review(hits)
    assert [hit["status"] for hit in hits] == ["needs_review"] * 5
    assert "flagged" in STATUSES


def test_recorded_review_still_marks_routed_hit_reviewed(tmp_path: Path) -> None:
    (tmp_path / "script.py").write_text("tool = 1" + chr(10), encoding="utf-8")
    review = lexicon_filter.Review("tool", "script.py", "tool", "keep", None)
    report = lexicon_filter.build_words_report(
        tmp_path, entries(), reviews=[review], include_code=True
    )
    hits = content_hits(report, "script.py")
    assert [hit["status"] for hit in hits] == ["reviewed"]


def test_recorded_review_marks_markdown_hit_reviewed(tmp_path: Path) -> None:
    (tmp_path / "notes.md").write_text("tool" + chr(10), encoding="utf-8")
    review = lexicon_filter.Review("tool", "notes.md", "tool", "keep", None)
    report = lexicon_filter.build_words_report(tmp_path, entries(), reviews=[review])
    hits = content_hits(report, "notes.md")
    assert [hit["status"] for hit in hits] == ["reviewed"]
