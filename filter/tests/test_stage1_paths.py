# SPDX-License-Identifier: CC0-1.0
"""Stage 1 tests for matching directory and file names."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

FILTER_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = FILTER_DIR.parent
PATHS = FILTER_DIR / "fixtures" / "paths"
sys.path.insert(0, str(FILTER_DIR))

import lexicon_filter  # noqa: E402
from content_report import content_only  # noqa: E402
from lexer.paths import find_path_components, split_path_name  # noqa: E402


def entries() -> list[lexicon_filter.WordEntry]:
    return lexicon_filter.load_words(REPO_ROOT / "words.yaml")


def path_hits(report: dict) -> list[dict]:
    return [hit for hit in report["hits"] if hit["context"] == "path"]


def test_split_path_names() -> None:
    name = "tools/owner-resources_2notes.tool"
    assert [text for text, _, _ in split_path_name(name)] == [
        "tools", "owner", "resources", "notes", "tool"
    ]
    for text, start, end in split_path_name(name):
        assert name[start:end] == text
    assert [text for text, _, _ in split_path_name("userName.txt")] == [
        "userName", "txt"
    ]


def test_path_fixtures_match_expected(capsys: pytest.CaptureFixture[str]) -> None:
    expected = json.loads((PATHS / "expected.json").read_text(encoding="utf-8"))
    report = lexicon_filter.build_words_report(PATHS, entries())
    assert report["hits"] == expected["hits"]
    assert all(hit["context"] == "path" for hit in report["hits"])
    assert report["counts_by_context"]["path"] == len(expected["hits"])
    assert report["hit_count"] == len(expected["hits"])
    assert not any(
        hit["file"] in {"neutral.txt", "tools/userName.txt", "utilities_report/plain-data.txt"}
        for hit in report["hits"]
    )
    with capsys.disabled():
        for hit in report["hits"]:
            print(
                f"path hit: {hit['file']} {hit['matched']!r} -> {hit['term']} "
                f"{hit['match_type']} {hit['status']} {hit['path_type']}"
            )


@pytest.mark.parametrize("use_git", [False, True])
def test_path_exclusions_and_separate_content(tmp_path: Path, use_git: bool) -> None:
    if use_git:
        subprocess.run(
            ["git", "init", "-q", str(tmp_path)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    (tmp_path / ".gitignore").write_text("ignored-tool/" + chr(10) + "*.ignored" + chr(10))
    names = [
        "tools/one.txt",
        "tools/two.txt",
        ".git/tool.txt",
        ".cache/tool.txt",
        "__pycache__/tool.pyc",
        ".pytest_cache/tool.txt",
        "ignored-tool/tool.txt",
        "resource.ignored",
        "resource.bin",
    ]
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
    (tmp_path / "resource.bin").write_bytes(bytes([255, 254]))
    (tmp_path / "asset.md").write_text("resource" + chr(10), encoding="utf-8")

    report = lexicon_filter.build_words_report(tmp_path, entries())
    paths = [(hit["file"], hit["matched"], hit["path_type"]) for hit in path_hits(report)]
    assert paths == [
        ("asset.md", "asset", "file"),
        ("resource.bin", "resource", "file"),
        ("tools", "tools", "directory"),
    ]
    content = [hit for hit in report["hits"] if hit["context"] != "path"]
    assert [(hit["file"], hit["line"], hit["matched"]) for hit in content] == [
        ("asset.md", 1, "resource")
    ]
    projected = content_only(report)
    assert all("file_type" in hit for hit in content)
    assert all("file_type" not in hit for hit in projected["hits"])
    assert projected["hits"] == [
        {key: value for key, value in hit.items() if key != "file_type"}
        for hit in content
    ]
    assert projected["hit_count"] == 1
    assert "path" not in projected["counts_by_context"]


def test_repository_path_discovery_excludes_filter() -> None:
    components = find_path_components(REPO_ROOT, (FILTER_DIR,))
    assert components
    assert not any(Path(component.path).parts[0] in {"filter", ".git"} for component in components)

    report = lexicon_filter.build_words_report(REPO_ROOT, entries())
    for hit in path_hits(report):
        assert Path(hit["file"]).parts[0] not in {"filter", ".git"}
