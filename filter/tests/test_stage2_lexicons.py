# SPDX-License-Identifier: CC0-1.0
"""Tests for stage 2 lexicon parsing and aggregation on synthetic fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

FILTER_DIR = Path(__file__).resolve().parent.parent
FIXTURES = FILTER_DIR / "fixtures" / "lexicons"
sys.path.insert(0, str(FILTER_DIR))

from lexer.lexicons import (  # noqa: E402
    LexiconError,
    LexiconSpec,
    decode_text,
    ensure_download,
    parse_general_inquirer,
    parse_mfd,
    parse_nrc_vad,
    sha256_of,
)
from lexer.matching import WordEntry  # noqa: E402
from lexer.scoring import (  # noqa: E402
    group_by_category,
    score_entries,
    score_hits,
    score_keys,
    summarize_group,
)


def load_synthetic():
    gi = parse_general_inquirer(decode_text((FIXTURES / "synthetic_gi.tsv").read_bytes()))
    vad = parse_nrc_vad(decode_text((FIXTURES / "synthetic_vad.tsv").read_bytes()))
    mfd = parse_mfd(decode_text((FIXTURES / "synthetic_mfd.dic").read_bytes()))
    return {"general-inquirer": gi, "nrc-vad": vad, "mfd": mfd}


def entry(word: str, category: str = "group-a", mode: str = "word", status: str = "candidate") -> WordEntry:
    return WordEntry(word=word, category=category, status=status, keep=None, patterns=(), mode=mode)


def test_general_inquirer_merges_senses() -> None:
    gi = load_synthetic()["general-inquirer"]
    assert gi.categories == ["Positiv", "Negativ", "Power", "Weak"]
    assert gi.lookup("flim") == {"Positiv", "Negativ", "Weak"}
    assert gi.lookup("tool") == {"Power"}
    assert gi.lookup("missing") is None


def test_nrc_vad_parses_dimensions() -> None:
    vad = load_synthetic()["nrc-vad"]
    assert vad.lookup("flim") == {"valence": -0.5, "arousal": 0.25, "dominance": 0.1}
    assert vad.lookup("term") is None


def test_mfd_parses_foundation_and_polarity() -> None:
    mfd = load_synthetic()["mfd"]
    assert mfd.lookup("tool") == [
        {"category": "authority.virtue", "foundation": "authority", "polarity": "virtue"}
    ]
    assert mfd.lookup("flim")[0]["polarity"] == "vice"


def test_checksum_mismatch_is_an_error(tmp_path: Path) -> None:
    source = FIXTURES / "synthetic_vad.tsv"
    spec = LexiconSpec(
        id="nrc-vad",
        name="synthetic",
        version="0",
        url=source.as_uri(),
        sha256="0" * 64,
        format="nrc-vad-tsv",
        member=None,
        status="ok",
        reason=None,
        license="",
        citation="",
        filename="synthetic_vad.tsv",
    )
    try:
        ensure_download(spec, tmp_path)
    except LexiconError as error:
        assert "checksum mismatch" in str(error)
    else:
        raise AssertionError("checksum mismatch was not reported")
    spec.sha256 = sha256_of(source)
    cached = ensure_download(spec, tmp_path)
    assert sha256_of(cached) == spec.sha256


def test_entry_lookup_uses_word_and_marks_patterns() -> None:
    lexicons = load_synthetic()
    scored = score_entries(
        [
            entry("flim"),
            entry("tools"),  # spaCy lemma: tool
            entry("need to"),
            entry("object", mode="pattern"),
            entry("blorp", status="cleared"),
        ],
        lexicons,
    )
    assert scored[0]["scores"]["nrc_vad"]["found"] is True
    # tools is looked up through its lemma tool.
    assert scored[1]["lookup"] == ["tools", "tool"]
    assert scored[1]["scores"]["general_inquirer"]["categories"] == ["Power"]
    assert scored[2]["lookup"] == "not_applicable"
    assert scored[3]["lookup"] == "not_applicable"
    summary = group_by_category(scored, lexicons, active_only=True)
    overall = summary["overall"]
    assert overall["n"] == 4
    assert overall["applicable"] == 2
    assert overall["not_applicable"] == 2
    assert overall["coverage"]["nrc-vad"]["found"] == 2
    assert overall["nrc_vad"]["valence"]["mean"] == -0.15


def test_hit_scores_use_matched_lemma() -> None:
    lexicons = load_synthetic()
    text = "The tools were blorp."
    hits = [
        {"file": "a.md", "line": 1, "term": "tool", "category": "group-a", "matched": "tools", "match_type": "lemma", "status": "flagged"},
        {"file": "a.md", "line": 1, "term": "blorp", "category": "group-b", "matched": "blorp", "match_type": "exact", "status": "flagged"},
        {"file": "a.md", "line": 1, "term": "need to", "category": "group-b", "matched": "need to", "match_type": "exact", "status": "flagged"},
    ]
    scored = score_hits(hits, {"a.md": text}, lexicons)
    assert scored[0]["scores"]["mfd"]["found"] is True
    assert scored[0]["scores"]["nrc_vad"]["dominance"] == 0.8
    assert scored[2]["lookup"] == "not_applicable"
    group = summarize_group(scored, lexicons)
    assert group["applicable"] == 2
    assert group["mfd"]["foundations"] == {"authority": 1, "care": 1}


def test_score_keys_reports_missing() -> None:
    scores = score_keys(["absentword"], load_synthetic())
    assert scores["nrc_vad"] == {"found": False}
    assert scores["mfd"] == {"found": False}
