#!/usr/bin/env python3
# SPDX-License-Identifier: CC0-1.0
"""Lexicon filter (stage 1).

Stage 1 discovers Markdown files, counts word tokens, and matches text against
the repository's words.yaml. Word matching runs the pipeline tokenization,
stemming (NLTK Snowball, English), spaCy lemmatization (en_core_web_sm),
matching against words.yaml, and reporting. External lexicon loading and model
analysis are planned for later stages. Requires Python 3.11 or later; the
default model name is read from models.yaml with PyYAML. Word matching
requires PyYAML, NLTK, and spaCy with en_core_web_sm.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# The filter directory is on sys.path when this file runs as a script.
from lexer.file_types import CONFIG_TYPES, detect_file_type
from lexer.lemmatization import DEFAULT_SPACY_MODEL  # noqa: F401
from lexer.models import load_models
from lexer.matching import WordEntry, load_words, match_text  # noqa: F401
from lexer.rules import DEFAULT_RULES_PATH  # noqa: F401
from lexer.report import (  # noqa: F401
    DEFAULT_REVIEWS_PATH,
    MATCH_TYPES,
    PIPELINE,
    REVIEW_NOTE,
    STATUSES,
    WORD_FORMS_NOTE,
    Review,
    apply_reviews,
    build_words_report,
    without_soft_output,
    find_markdown_files,
    find_scan_files,
    load_reviews,
)
from lexer.soft import read_soft_text  # noqa: F401
from lexer.stemming import stem_word  # noqa: F401
from lexer.stoplist import DEFAULT_STOPLIST_PATH, load_stoplist  # noqa: F401
from lexer.tokenization import (  # noqa: F401
    CONTEXTS,
    normalize_apostrophes,
    tokenize,
)

CACHE_DIR = Path("filter/.cache")
DEFAULT_WORDS_PATH = Path(__file__).resolve().parent.parent / "words.yaml"


def default_emotion_model() -> str:
    """Return the selected emotion model declared in models.yaml."""
    matches = [
        entry
        for entry in load_models()
        if entry["id"] == "emotion"
        and entry["pass"] == "emotion"
        and entry["status"] == "selected"
    ]
    if len(matches) != 1:
        raise ValueError("models.yaml requires a selected entry named emotion")
    return str(matches[0]["model"])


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
        default=None,
        help="RoBERTa model identifier (default: the emotion entry of models.yaml).",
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
    parser.add_argument(
        "--include-code",
        action="store_true",
        help="Also scan Python (*.py) files. By default only Markdown is scanned.",
    )
    parser.add_argument(
        "--include-config",
        action="store_true",
        help="Also scan YAML files, shell scripts, and Dockerfiles.",
    )
    parser.add_argument(
        "--include-soft",
        action="store_true",
        help="Also scan text and unknown file types in soft mode; results require manual review.",
    )
    parser.add_argument(
        "--stoplist",
        type=Path,
        default=DEFAULT_STOPLIST_PATH,
        help="Stop list for --match-words (default: stoplist.yaml next to words.yaml).",
    )
    parser.add_argument(
        "--rules",
        type=Path,
        default=DEFAULT_RULES_PATH,
        help="Layer 1 rules for --match-words (default: rules.yaml of this repository).",
    )
    parser.add_argument(
        "--reviews",
        type=Path,
        default=DEFAULT_REVIEWS_PATH,
        help="Review baseline for --match-words (default: filter/reviews.yaml).",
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
        try:
            words_report = build_words_report(
                root,
                load_words(args.words),
                load_reviews(args.reviews),
                include_code=args.include_code,
                include_config=args.include_config,
                include_soft=args.include_soft,
                soft_output=args.out if args.include_soft else None,
                stoplist=load_stoplist(args.stoplist),
                rules_path=args.rules,
            )
        except ValueError as error:
            print(f"Invalid input: {error}", file=sys.stderr)
            return 1
        args.out.write_text(
            json.dumps(words_report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        counts = words_report["counts_by_status"]
        print(f"Markdown files: {words_report['markdown_files']}")
        if args.include_code:
            print(f"Python files: {words_report['python_files']}")
        if args.include_config:
            config_count = sum(
                1
                for name in words_report["files"]
                if detect_file_type(name) in CONFIG_TYPES
            )
            print(f"Configuration files: {config_count}")
        if args.include_soft:
            soft_count = sum(
                1 for name in words_report["files"] if detect_file_type(name) is None
            )
            print(f"Soft-mode files: {soft_count}")
            print(f"Skipped binary files: {words_report['skipped_binary_files']}")
            print(
                "Soft-mode results concern file types that are not formally supported "
                "and require manual review."
            )
        print(
            f"Hits: {words_report['hit_count']} "
            f"(flagged: {counts['flagged']}, needs_review: {counts['needs_review']}, "
            f"reviewed: {counts['reviewed']})"
        )
        types = words_report["counts_by_match_type"]
        print(
            f"Match types: exact: {types['exact']}, lemma: {types['lemma']}, "
            f"stem: {types['stem']}"
        )
        for hit in words_report["hits"]:
            if hit["match_type"] != "exact":
                print(
                    f"{hit['match_type']}: {hit['file']}:{hit['line']} "
                    f"{hit['matched']!r} -> {hit['term']} ({hit['status']})"
            )
        for hit in words_report["hits"]:
            if hit.get("suggestion") == "suggest_rename":
                print(
                    f"suggest_rename: {hit['file']}:{hit['line']} "
                    f"{hit['matched']!r} -> {hit['term']} "
                    f"({hit['match_type']}, {hit['status']})"
            )
        for hit in words_report["hits"]:
            if hit["status"] == "reviewed":
                print(
                    f"reviewed: {hit['file']}:{hit['line']} {hit['matched']!r} "
                    f"-> {hit['term']} decision={hit['decision']}"
        )
        print(REVIEW_NOTE)
        print(WORD_FORMS_NOTE)
        return 0

    model_name: str
    if args.roberta_model is None:
        try:
            model_name = default_emotion_model()
        except (OSError, ValueError) as error:
            print(f"Invalid input: {error}", file=sys.stderr)
            return 1
    else:
        model_name = args.roberta_model

    files = find_scan_files(
        root,
        args.include_code,
        include_config=args.include_config,
        include_soft=args.include_soft,
    )
    if args.include_soft:
        files = without_soft_output(files, args.out)
    total_tokens = 0
    skipped_binary_files = 0
    scanned: list[Path] = []
    for path in files:
        if args.include_soft and detect_file_type(path) is None:
            text = read_soft_text(path)
            if text is None:
                skipped_binary_files += 1
                continue
        else:
            text = None
        print(path.relative_to(root).as_posix())
        if text is None:
            text = path.read_text(encoding="utf-8")
        total_tokens += len(tokenize(text))
        scanned.append(path)
    files = scanned

    markdown_count = sum(1 for path in files if path.suffix == ".md")
    print(f"Markdown files: {markdown_count}")
    if args.include_code:
        python_count = (
            sum(1 for path in files if detect_file_type(path) == "python")
            if args.include_config or args.include_soft
            else len(files) - markdown_count
        )
        print(f"Python files: {python_count}")
    if args.include_config:
        config_count = sum(
            1 for path in files if detect_file_type(path) in CONFIG_TYPES
        )
        print(f"Configuration files: {config_count}")
    if args.include_soft:
        soft_count = sum(1 for path in files if detect_file_type(path) is None)
        print(f"Soft-mode files: {soft_count}")
        print(f"Skipped binary files: {skipped_binary_files}")
    print(f"Total tokens: {total_tokens}")

    report = {
        "stage": 1,
        "markdown_files": markdown_count,
        "tokens": total_tokens,
        "roberta_model": model_name,
    }
    if args.include_soft:
        report["skipped_binary_files"] = skipped_binary_files
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
