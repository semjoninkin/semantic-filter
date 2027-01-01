#!/usr/bin/env python3
# SPDX-License-Identifier: CC0-1.0
"""Write the content-only part of a word report for comparison with baselines.

Path hits are removed, together with the path counter. The file_type field is
removed from remaining hits, and an unused config_file counter is removed.
Aggregate counters are
recomputed from the remaining content hits. Every other field and the order of
fields are preserved.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def content_only(report: dict) -> dict:
    result = dict(report)
    hits = [
        {key: value for key, value in hit.items() if key != "file_type"}
        for hit in report["hits"]
        if hit["context"] != "path"
    ]
    removed = [hit for hit in report["hits"] if hit["context"] == "path"]
    result["hits"] = hits
    result["hit_count"] = report["hit_count"] - len(removed)
    for field, key in (
        ("counts_by_status", "status"),
        ("counts_by_match_type", "match_type"),
        ("counts_by_context", "context"),
    ):
        result[field] = {
            name: count - sum(1 for hit in removed if hit[key] == name)
            for name, count in report[field].items()
            if not (
                field == "counts_by_context"
                and (name == "path" or (name == "config_file" and count == 0))
            )
        }
    return result


def write(path: Path, data: object) -> None:
    with path.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)
        stream.write(chr(10))


def main(argv: list[str]) -> int:
    if len(argv) not in (2, 3):
        print(
            "usage: content_report.py INPUT OUTPUT [PATH_HITS_OUTPUT]",
            file=sys.stderr,
        )
        return 2
    report = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    write(Path(argv[1]), content_only(report))
    if len(argv) == 3:
        write(
            Path(argv[2]),
            {"hits": [hit for hit in report["hits"] if hit["context"] == "path"]},
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
