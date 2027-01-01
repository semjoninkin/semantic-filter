# SPDX-License-Identifier: CC0-1.0
"""Tests for the model registry.

The entries come from the synthetic fixture filter/fixtures/models/models.yaml.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

FILTER_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = FILTER_DIR.parent
FIXTURE = FILTER_DIR / "fixtures" / "models" / "models.yaml"
sys.path.insert(0, str(FILTER_DIR))

from lexer.models import FIELDS, load_models  # noqa: E402


def synthetic() -> list[dict[str, Any]]:
    return yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))["models"]


def save(tmp_path: Path, entries: list[Any]) -> Path:
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump({"models": entries}), encoding="utf-8")
    return path


def test_repository_registry_loads() -> None:
    entries = load_models()
    assert entries == load_models(REPO_ROOT / "models.yaml")
    for entry in entries:
        assert set(entry) == set(FIELDS)


def test_fixture_loads_selected_and_deferred_entries() -> None:
    entries = load_models(FIXTURE)
    assert entries == synthetic()
    assert [entry["id"] for entry in entries] == [
        "synthetic-emotion",
        "synthetic-toxicity",
        "synthetic-cuda",
    ]
    assert entries[1]["training_data"]["license"] is None
    assert entries[2]["model"] is None
    assert entries[2]["status"] == "deferred"


def test_empty_registry(tmp_path: Path) -> None:
    assert load_models(save(tmp_path, [])) == []


@pytest.mark.parametrize("field", FIELDS)
def test_missing_fields_are_rejected(tmp_path: Path, field: str) -> None:
    entries = synthetic()
    del entries[0][field]
    with pytest.raises(ValueError, match="missing fields"):
        load_models(save(tmp_path, entries))


@pytest.mark.parametrize("field", ["model", "license", "params", "size"])
@pytest.mark.parametrize("value", [None, "", "  ", 3])
def test_selected_entries_require_text(
    tmp_path: Path, field: str, value: Any
) -> None:
    entries = synthetic()
    entries[0][field] = value
    with pytest.raises(ValueError, match=f"field {field} requires"):
        load_models(save(tmp_path, entries))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("pass", "sentiment"),
        ("pass", None),
        ("pass", ["emotion"]),
        ("layer", 1),
        ("layer", "2"),
        ("layer", True),
        ("layer", None),
        ("runtime", "remote"),
        ("runtime", None),
        ("status", "unknown"),
        ("status", ["selected"]),
    ],
)
def test_unsupported_values_are_rejected(
    tmp_path: Path, field: str, value: Any
) -> None:
    entries = synthetic()
    entries[0][field] = value
    with pytest.raises(ValueError, match=f"unsupported {field}"):
        load_models(save(tmp_path, entries))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("pass", "sentiment"),
        ("runtime", "remote"),
        ("model", 3),
        ("license", ""),
        ("training_data", "data"),
    ],
)
def test_deferred_entries_reject_unsupported_non_null_values(
    tmp_path: Path, field: str, value: Any
) -> None:
    entries = synthetic()
    entries[2][field] = value
    with pytest.raises(ValueError):
        load_models(save(tmp_path, entries))


def test_deferred_entry_accepts_known_values(tmp_path: Path) -> None:
    entries = synthetic()
    entries[2]["pass"] = "emotion"
    entries[2]["training_data"] = {"name": None, "license": None}
    assert load_models(save(tmp_path, entries))[2] == entries[2]


@pytest.mark.parametrize(
    "data",
    [
        None,
        "data",
        {"name": "Synthetic data"},
        {"name": None, "license": None},
        {"name": "Synthetic data", "license": ""},
        {"name": "Synthetic data", "license": None, "extra": "x"},
    ],
)
def test_selected_entries_check_training_data(tmp_path: Path, data: Any) -> None:
    entries = synthetic()
    entries[0]["training_data"] = data
    with pytest.raises(ValueError, match="training_data"):
        load_models(save(tmp_path, entries))


@pytest.mark.parametrize("key", [None, "", 3])
def test_entry_keys_are_text(tmp_path: Path, key: Any) -> None:
    entries = synthetic()
    entries[0]["id"] = key
    with pytest.raises(ValueError, match="field id requires"):
        load_models(save(tmp_path, entries))


def test_duplicate_keys_and_unknown_fields_are_rejected(tmp_path: Path) -> None:
    entries = synthetic()
    with pytest.raises(ValueError, match="duplicate entry key"):
        load_models(save(tmp_path, entries + [entries[0]]))
    entries[0]["extra"] = "x"
    with pytest.raises(ValueError, match="unknown fields"):
        load_models(save(tmp_path, entries))


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("", "single key models"),
        ("- item", "single key models"),
        ("models: [", "invalid YAML"),
        ("models: null", "models requires a list"),
        ("models: text", "models requires a list"),
        ("models: [text]", "is not a mapping"),
    ],
)
def test_malformed_files_are_rejected(
    tmp_path: Path, content: str, message: str
) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_models(path)


def test_missing_file_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_models(tmp_path / "absent.yaml")


def test_default_model_comes_from_the_emotion_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    import lexicon_filter

    entries = synthetic()
    entries[0]["id"] = "emotion"
    monkeypatch.setattr(lexicon_filter, "load_models", lambda: entries)
    report_path = tmp_path / "report.json"
    common = ["--repo-root", str(tmp_path), "--out", str(report_path), "--dry-run"]
    assert lexicon_filter.main(common) == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["roberta_model"] == "example/synthetic-emotion-model"

    def unexpected_load() -> list[dict[str, Any]]:
        raise AssertionError("an explicit model does not read the registry")

    monkeypatch.setattr(lexicon_filter, "load_models", unexpected_load)
    assert lexicon_filter.main(common + ["--roberta-model", "example/override"]) == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["roberta_model"] == "example/override"


def test_repository_default_model_is_the_registered_emotion_model() -> None:
    import lexicon_filter

    entry = next(item for item in load_models() if item["id"] == "emotion")
    assert lexicon_filter.default_emotion_model() == entry["model"]


def test_missing_emotion_entry_stops_the_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import lexicon_filter

    monkeypatch.setattr(lexicon_filter, "load_models", lambda: synthetic()[1:])
    assert (
        lexicon_filter.main(
            [
                "--repo-root", str(tmp_path),
                "--out", str(tmp_path / "report.json"),
                "--dry-run",
            ]
        )
        == 1
    )
    assert not (tmp_path / "report.json").exists()
