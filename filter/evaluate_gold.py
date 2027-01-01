#!/usr/bin/env python3
# SPDX-License-Identifier: CC0-1.0
"""Evaluate the filter against the labeled gold corpus.

The command writes a JSON report and, when GITHUB_STEP_SUMMARY is set,
appends a Markdown summary. It exits with status 0 after a successful
evaluation, regardless of the metric values.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

FILTER_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(FILTER_DIR))

import yaml  # noqa: E402
from lexer.evaluation import evaluate, markdown_summary  # noqa: E402
from lexer.matching import load_words  # noqa: E402

DEFAULT_GOLD = FILTER_DIR / "fixtures" / "gold" / "gold.yaml"
DEFAULT_WORDS = FILTER_DIR.parent / "words.yaml"


def main(argv: list[str]) -> int:
    gold_path = Path(argv[0]) if argv else DEFAULT_GOLD
    out_path = Path(argv[1]) if len(argv) > 1 else Path("gold_eval.json")
    items = yaml.safe_load(gold_path.read_text(encoding="utf-8"))
    if not isinstance(items, list):
        print(f"{gold_path}: expected a list of gold items", file=sys.stderr)
        return 1
    report = evaluate(items, load_words(DEFAULT_WORDS))
    out_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    summary = markdown_summary(report)
    print(summary)
    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        with open(step_summary, "a", encoding="utf-8") as stream:
            stream.write(summary)
            if not summary.endswith("\n"):
                stream.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
