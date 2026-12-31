#!/usr/bin/env python3
# SPDX-License-Identifier: CC0-1.0
"""Lexicon filter (stage 1).

Stage 1 discovers Markdown files, counts word tokens, and matches text against
the repository's words.yaml. External lexicon loading and model analysis are
planned for later stages. Requires Python 3.11 or later; word matching requires
PyYAML.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_ROBERTA_MODEL = "j-hartmann/emotion-english-distilroberta-base"
CACHE_DIR = Path("filter/.cache")
DEFAULT_WORDS_PATH = Path(__file__).resolve().parent.parent / "words.yaml"
REVIEW_NOTE = (
    "README.md describes technical senses in the keep field and assigns the "
    "distinction between technical and other senses to review, but it defines "
    "no automatic rule for that distinction. Matches for entries with a keep "
    "field are therefore marked needs_review."
)
WORD_PATTERN = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)*")


def find_markdown_files(root: Path) -> list[Path]:
    """Return sorted Markdown files under root, excluding .git and this tool.

    The directory containing this script is excluded, including its fixtures.
    When the fixtures directory itself is the root, its Markdown files are
    discovered.
    """
    root = Path(root)
    excluded = Path(__file__).resolve().parent
    found: list[Path] = []
    for current, directories, files in os.walk(root):
        directory = Path(current)
        directories[:] = [
            name
            for name in directories
            if name != ".git" and (directory / name).resolve() != excluded
        ]
        for name in files:
            path = directory / name
            if name.endswith(".md") and path.is_file():
                found.append(path)
    return sorted(found)


def tokenize(text: str) -> list[str]:
    """Extract lowercase word tokens, preserving apostrophes within words."""
    normalized = text.lower().replace("\u2019", "'")
    return WORD_PATTERN.findall(normalized)


@dataclass(frozen=True)
class WordEntry:
    """A compiled entry from words.yaml."""

    word: str
    category: str
    status: str
    keep: str | None
    patterns: tuple[re.Pattern[str], ...]


def load_words(path: Path) -> list[WordEntry]:
    """Load and compile word and pattern entries from a words.yaml file."""
    import yaml

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a list of word entries")

    entries: list[WordEntry] = []
    for index, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"{path}: entry {index} is not a mapping")
        word = item.get("word")
        category = item.get("category")
        status = item.get("status", "candidate")
        mode = item.get("mode", "word")
        keep = item.get("keep")
        if not isinstance(word, str) or not word.strip():
            raise ValueError(f"{path}: entry {index} has no valid word")
        if not isinstance(category, str) or not category:
            raise ValueError(f"{path}: entry {word!r} has no valid category")
        if status not in ("candidate", "cleared"):
            raise ValueError(f"{path}: entry {word!r} has invalid status {status!r}")
        if keep is not None and not isinstance(keep, str):
            raise ValueError(f"{path}: entry {word!r} has a non-text keep field")

        if mode == "word":
            literal = r"\s+".join(re.escape(part) for part in word.split())
            expressions = [r"(?<!\w)" + literal + r"(?!\w)"]
        elif mode == "pattern":
            expressions = item.get("patterns")
            if (
                not isinstance(expressions, list)
                or not expressions
                or not all(isinstance(p, str) and p for p in expressions)
            ):
                raise ValueError(f"{path}: entry {word!r} has no valid patterns")
        else:
            raise ValueError(f"{path}: entry {word!r} has invalid mode {mode!r}")

        entries.append(
            WordEntry(
                word=word,
                category=category,
                status=status,
                keep=keep,
                patterns=tuple(
                    re.compile(expression, re.IGNORECASE)
                    for expression in expressions
                ),
            )
        )
    return entries


def match_text(
    text: str, entries: list[WordEntry], file: str
) -> list[dict[str, Any]]:
    """Match text line by line against candidate word entries.

    Overlapping matches of the same entry are merged into one span. Different
    entries that overlap are reported separately. Cleared entries are omitted.
    Inline case-sensitive groups in the configured patterns remain effective.
    """
    hits: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        line_hits: list[tuple[int, int, dict[str, Any]]] = []
        for entry_index, entry in enumerate(entries):
            if entry.status == "cleared":
                continue
            spans: list[tuple[int, int]] = []
            for pattern in entry.patterns:
                for match in pattern.finditer(line):
                    if match.start() == match.end():
                        raise ValueError(
                            f"Entry {entry.word!r} produced an empty match"
                        )
                    spans.append(match.span())
            spans.sort(key=lambda span: (span[0], -span[1]))
            merged: list[tuple[int, int]] = []
            for start, end in spans:
                if merged and start < merged[-1][1]:
                    previous_start, previous_end = merged[-1]
                    merged[-1] = (previous_start, max(previous_end, end))
                else:
                    merged.append((start, end))
            for start, end in merged:
                hit = {
                    "file": file,
                    "line": line_number,
                    "term": entry.word,
                    "category": entry.category,
                    "matched": line[start:end],
                    "status": "needs_review" if entry.keep else "flagged",
                    "keep": entry.keep,
                }
                line_hits.append((start, entry_index, hit))
        line_hits.sort(key=lambda item: (item[0], item[1]))
        hits.extend(hit for _, _, hit in line_hits)
    return hits


def build_words_report(root: Path, entries: list[WordEntry]) -> dict[str, Any]:
    """Match all discovered Markdown files and return a stage 1 report."""
    root = Path(root)
    files = find_markdown_files(root)
    hits: list[dict[str, Any]] = []
    file_counts: dict[str, int] = {}
    for path in files:
        relative = path.relative_to(root).as_posix()
        file_hits = match_text(path.read_text(encoding="utf-8"), entries, relative)
        file_counts[relative] = len(file_hits)
        hits.extend(file_hits)
    return {
        "stage": 1,
        "mode": "words",
        "markdown_files": len(files),
        "files": file_counts,
        "hit_count": len(hits),
        "counts_by_status": {
            status: sum(1 for hit in hits if hit["status"] == status)
            for status in ("flagged", "needs_review")
        },
        "notes": [REVIEW_NOTE],
        "hits": hits,
    }


def load_general_inquirer(cache_dir: Path) -> dict[str, Any]:
    """Load the Harvard General Inquirer lexicon (stage 2).

    The lexicon will be downloaded at run time into the cache directory and is
    never committed to the repository. Lexicons are not redistributed; in
    particular, the NRC VAD license forbids redistribution.
    """
    raise NotImplementedError("stage 2")


def load_nrc_vad(cache_dir: Path) -> dict[str, Any]:
    """Load the NRC VAD lexicon (stage 2).

    The lexicon will be downloaded at run time into the cache directory and is
    never committed to the repository. The NRC VAD license forbids
    redistribution.
    """
    raise NotImplementedError("stage 2")


def load_moral_foundations(cache_dir: Path) -> dict[str, Any]:
    """Load the Moral Foundations lexicon (stage 2).

    The lexicon will be downloaded at run time into the cache directory and is
    never committed to the repository. Lexicons are not redistributed; in
    particular, the NRC VAD license forbids redistribution.
    """
    raise NotImplementedError("stage 2")


def score_with_lexicons(
    tokens: list[str], lexicons: dict[str, Any]
) -> dict[str, Any]:
    """Match and score tokens against the loaded lexicons (stage 3)."""
    raise NotImplementedError("stage 3")


def score_with_roberta(text: str, model_name: str) -> dict[str, Any]:
    """Analyze text with a RoBERTa model (stage 3).

    The model is configurable through the --roberta-model option.
    """
    raise NotImplementedError("stage 3")


def build_report(
    files: list[Path],
    lexicons: dict[str, Any],
    model_name: str,
) -> dict[str, Any]:
    """Build the full analysis report for the given files (stage 3)."""
    raise NotImplementedError("stage 3")


def write_report(report: dict[str, Any], out: Path) -> None:
    """Write the full analysis report as JSON (stage 3)."""
    raise NotImplementedError("stage 3")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Scan Markdown files for lexicon and RoBERTa analysis (stage 1)."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path("."),
        help="Repository root containing the Markdown files (default: .).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("lexicon_report.json"),
        help="Output JSON report path (default: lexicon_report.json).",
    )
    parser.add_argument(
        "--roberta-model",
        default=DEFAULT_ROBERTA_MODEL,
        help=f"RoBERTa model identifier (default: {DEFAULT_ROBERTA_MODEL}).",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--dry-run",
        action="store_true",
        help="List Markdown files and count tokens without running analysis.",
    )
    modes.add_argument(
        "--match-words",
        action="store_true",
        help="Match Markdown files against the local word list.",
    )
    parser.add_argument(
        "--words",
        type=Path,
        default=DEFAULT_WORDS_PATH,
        help="Word list for --match-words (default: words.yaml of this repository).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run a stage 1 dry run, or report that later stages are unavailable."""
    args = parse_args(argv)
    if not args.dry_run and not args.match_words:
        print(
            "Stages 2-3 (lexicon loading, analysis, and reporting) are not implemented. "
            "Use --dry-run to list Markdown files and count tokens, or --match-words "
            "to match the local word list.",
            file=sys.stderr,
        )
        return 2

    root: Path = args.repo_root
    if not root.is_dir():
        print(f"Repository root is not a directory: {root}", file=sys.stderr)
        return 1

    if args.match_words:
        words_report = build_words_report(root, load_words(args.words))
        args.out.write_text(
            json.dumps(words_report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        counts = words_report["counts_by_status"]
        print(f"Markdown files: {words_report['markdown_files']}")
        print(
            f"Hits: {words_report['hit_count']} "
            f"(flagged: {counts['flagged']}, needs_review: {counts['needs_review']})"
        )
        print(REVIEW_NOTE)
        return 0

    files = find_markdown_files(root)
    total_tokens = 0
    for path in files:
        print(path.relative_to(root).as_posix())
        total_tokens += len(tokenize(path.read_text(encoding="utf-8")))

    print(f"Markdown files: {len(files)}")
    print(f"Total tokens: {total_tokens}")

    report = {
        "stage": 1,
        "markdown_files": len(files),
        "tokens": total_tokens,
        "roberta_model": args.roberta_model,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
