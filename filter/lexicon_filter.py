#!/usr/bin/env python3
# SPDX-License-Identifier: CC0-1.0
"""Lexicon filter skeleton (stage 1).

Stage 1 discovers Markdown files and counts word tokens. Lexicon loading and
analysis are planned for later stages. Requires Python 3.11 or later and uses
only the standard library.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

DEFAULT_ROBERTA_MODEL = "j-hartmann/emotion-english-distilroberta-base"
CACHE_DIR = Path("filter/.cache")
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
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List Markdown files and count tokens without running analysis.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run a stage 1 dry run, or report that later stages are unavailable."""
    args = parse_args(argv)
    if not args.dry_run:
        print(
            "Stages 2-3 (lexicon loading, analysis, and reporting) are not implemented. "
            "Use --dry-run to list Markdown files and count tokens.",
            file=sys.stderr,
        )
        return 2

    root: Path = args.repo_root
    if not root.is_dir():
        print(f"Repository root is not a directory: {root}", file=sys.stderr)
        return 1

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
