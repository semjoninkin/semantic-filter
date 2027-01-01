# SPDX-License-Identifier: CC0-1.0
"""Tests for the double cleanup passes and the verification pass.

The rules and verdicts come from synthetic fixtures. No model is loaded.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

FILTER_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = FILTER_DIR.parent
RULES = FILTER_DIR / "fixtures" / "rules" / "rules.yaml"
VERDICTS = FILTER_DIR / "fixtures" / "verdicts" / "verdicts.yaml"
sys.path.insert(0, str(FILTER_DIR))

import lexicon_filter  # noqa: E402
from lexer.definitions import load_passes  # noqa: E402
from lexer.rules import load_rules  # noqa: E402
from lexer.strategy import PassContext, run_passes  # noqa: E402
from lexer.verdicts import load_verdicts  # noqa: E402

NL = chr(10)


def entries() -> list:
    return lexicon_filter.load_words(REPO_ROOT / "words.yaml")


def terms() -> set[str]:
    return {entry.word for entry in entries()}


def run(root: Path, rules: Path, verdicts: Path | None) -> dict:
    report = lexicon_filter.build_words_report(root, entries(), rules_path=rules)
    loaded_verdicts = [] if verdicts is None else load_verdicts(verdicts, terms())
    context = PassContext(
        rules=load_rules(rules, terms()),
        verdicts=loaded_verdicts,
    )
    run_passes(load_passes(), report["hits"], context)
    lexicon_filter.finish_verification(report, context)
    return report


def test_repository_verdicts_file_is_empty() -> None:
    assert load_verdicts(REPO_ROOT / "verdicts.yaml", terms()) == []


def test_fixture_verdicts_load() -> None:
    verdicts = load_verdicts(VERDICTS, terms())
    assert [(item.term, item.verdict, item.context) for item in verdicts] == [
        ("use", "false_positive", "text"),
        ("tool", "confirmed", None),
    ]


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("  - term: use" + NL + "    verdict: maybe" + NL, "no valid reason"),
        (
            "  - term: missing" + NL
            + "    verdict: confirmed" + NL
            + "    reason: Synthetic." + NL
            + "    source: llm-review" + NL
            + "    date: 2027-01-01" + NL,
            "not in words.yaml",
        ),
        (
            "  - term: use" + NL
            + "    verdict: maybe" + NL
            + "    reason: Synthetic." + NL
            + "    source: llm-review" + NL
            + "    date: 2027-01-01" + NL,
            "invalid verdict",
        ),
        (
            "  - term: use" + NL
            + "    verdict: confirmed" + NL
            + "    reason: Synthetic." + NL
            + "    source: llm-review" + NL
            + "    date: yesterday" + NL,
            "invalid date",
        ),
    ],
)
def test_invalid_verdicts_are_rejected(tmp_path: Path, body: str, message: str) -> None:
    path = tmp_path / "verdicts.yaml"
    path.write_text("verdicts:" + NL + body, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_verdicts(path, terms())


def test_double_cleanup_records_distinct_outcomes(tmp_path: Path) -> None:
    (tmp_path / "script.py").write_text("import use" + NL, encoding="utf-8")
    report = lexicon_filter.build_words_report(
        tmp_path, entries(), include_code=True, rules_path=RULES
    )
    context = PassContext(rules=load_rules(RULES, terms()))
    definitions = [item for item in load_passes() if item.kind != "verification"]
    run_passes(definitions, report["hits"], context)
    hits = [hit for hit in report["hits"] if hit["file"] == "script.py"]
    assert hits
    assert hits[0]["cleanup_before"] == {"decision": "deny", "rules": ["use-deny-import"]}
    assert hits[0]["cleanup_after"] == hits[0]["cleanup_before"]
    assert "cleanup" not in hits[0]


def test_allow_after_cleanup_moves_hit_to_rejected(tmp_path: Path) -> None:
    (tmp_path / "notes.md").write_text("use in prose" + NL, encoding="utf-8")
    report = run(tmp_path, RULES, None)
    assert all(hit["term"] != "use" or hit["context"] != "text" for hit in report["hits"])
    rejected = [
        hit
        for hit in report["rejected"]
        if hit["term"] == "use" and hit["context"] == "text"
    ]
    assert len(rejected) == 1
    assert rejected[0]["rejection"]["by"] == "cleanup_after"
    assert rejected[0]["rejection"]["rules"] == ["use-allow-prose"]
    assert rejected[0]["cleanup_before"]["decision"] == "allow"
    assert rejected[0]["status"] == "needs_review"


def test_deny_is_not_removed(tmp_path: Path) -> None:
    (tmp_path / "script.py").write_text("import use" + NL, encoding="utf-8")
    report = lexicon_filter.build_words_report(
        tmp_path, entries(), include_code=True, rules_path=RULES
    )
    context = PassContext(rules=load_rules(RULES, terms()))
    run_passes(load_passes(), report["hits"], context)
    lexicon_filter.finish_verification(report, context)
    hits = [hit for hit in report["hits"] if hit["file"] == "script.py"]
    assert hits
    assert hits[0]["cleanup_after"]["decision"] == "deny"
    assert "rejected" not in report


def test_false_positive_verdict_moves_hit_and_confirmed_stays(tmp_path: Path) -> None:
    (tmp_path / "notes.md").write_text("use and tool" + NL, encoding="utf-8")
    report = run(tmp_path, tmp_path / "absent-rules.yaml", VERDICTS)
    terms_left = {(hit["term"], hit["context"]) for hit in report["hits"]}
    assert ("use", "text") not in terms_left
    rejected = [hit for hit in report["rejected"] if hit["term"] == "use"]
    assert len(rejected) == 1
    assert rejected[0]["rejection"] == {
        "by": "verdict",
        "reason": "Synthetic false positive for prose.",
        "source": "llm-review",
    }
    tools = [hit for hit in report["hits"] if hit["term"] == "tool"]
    assert tools
    assert all(hit.get("verified") is True for hit in tools)
    assert all(hit["status"] == "needs_review" for hit in tools)


def test_empty_verdicts_and_rules_change_nothing(tmp_path: Path) -> None:
    (tmp_path / "notes.md").write_text("use and tool" + NL, encoding="utf-8")
    plain = lexicon_filter.build_words_report(tmp_path, entries())
    report = run(tmp_path, tmp_path / "absent-rules.yaml", REPO_ROOT / "verdicts.yaml")
    assert "rejected" not in report
    assert report["hits"] == plain["hits"]
    assert report["hit_count"] == plain["hit_count"]


def test_command_line_writes_rejected(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "notes.md").write_text("use in prose" + NL, encoding="utf-8")
    out = tmp_path / "report.json"
    result = lexicon_filter.main(
        [
            "--repo-root", str(root),
            "--out", str(out),
            "--match-words",
            "--rules", str(RULES),
            "--verdicts", str(REPO_ROOT / "verdicts.yaml"),
        ]
    )
    assert result == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert "rejected" in report
    assert any(hit["rejection"]["by"] == "cleanup_after" for hit in report["rejected"])


def test_repository_rule_moves_only_the_verification_sentence(tmp_path: Path) -> None:
    sentence = (
        "- Verification uses `verdicts.yaml`, which holds verdicts produced by an "
        "LLM review (`false_positive` | `confirmed`), never manual word-by-word labelling."
    )
    (tmp_path / "notes.md").write_text(
        sentence + NL
        + "The filter uses `verdicts.yaml` differently." + NL
        + "Verification uses `rules.yaml`." + NL
        + "Before this. " + sentence[2:] + NL
        + "Other text uses a word." + NL,
        encoding="utf-8",
    )
    report = run(
        tmp_path, REPO_ROOT / "rules.yaml", REPO_ROOT / "verdicts.yaml"
    )
    moved = [hit for hit in report["rejected"] if hit["context"] != "path"]
    assert len(moved) == 1
    assert moved[0]["line"] == 1
    assert moved[0]["term"] == "use"
    assert moved[0]["matched"] == "uses"
    assert moved[0]["rejection"] == {
        "by": "cleanup_after",
        "reason": "explicit allow decision of the cleanup_after pass",
        "rules": ["use-allow-verification-verdicts"],
    }
    remaining = [
        hit["line"]
        for hit in report["hits"]
        if hit["context"] != "path" and hit["term"] == "use"
    ]
    assert remaining == [2, 3, 4, 5]
