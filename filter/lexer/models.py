# SPDX-License-Identifier: CC0-1.0
"""Registry of the models of the dharma filter and the pass of each model.

Input: the path of models.yaml.
Output: the validated registry entries, in file order.
This module reads metadata only. It downloads and runs no model.
Depends on the standard library and PyYAML.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

DEFAULT_MODELS_PATH = Path(__file__).resolve().parent.parent.parent / "models.yaml"
FIELDS = (
    "id",
    "model",
    "pass",
    "runs_in",
    "runtime",
    "license",
    "training_data",
    "params",
    "size",
    "threshold",
    "ignored_labels",
    "status",
)
PASSES = ("emotion", "toxicity")
RUNTIMES = ("local-cpu", "cuda")
STATUSES = ("selected", "deferred")
TEXT_FIELDS = ("model", "license", "params", "size")


def _is_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _check_fields(where: str, item: dict[Any, Any], fields: tuple[str, ...]) -> None:
    missing = [field for field in fields if field not in item]
    if missing:
        raise ValueError(f"{where}: missing fields {missing}")
    unknown = [str(field) for field in item if field not in fields]
    if unknown:
        raise ValueError(f"{where}: unknown fields {sorted(unknown)}")


def _check_entry(path: Path, index: int, item: object) -> dict[str, Any]:
    where = f"{path}: entry {index}"
    if not isinstance(item, dict):
        raise ValueError(f"{where} is not a mapping")
    _check_fields(where, item, FIELDS)
    key = item["id"]
    if not _is_text(key):
        raise ValueError(f"{where}: field id requires non-empty text")
    where = f"{path}: entry {key!r}"

    if not isinstance(item["runtime"], str) or item["runtime"] not in RUNTIMES:
        raise ValueError(f"{where}: unsupported runtime {item['runtime']!r}")
    if not isinstance(item["status"], str) or item["status"] not in STATUSES:
        raise ValueError(f"{where}: unsupported status {item['status']!r}")
    runs_in = item["runs_in"]
    if not (runs_in is None and item["status"] == "deferred") and (
        not isinstance(runs_in, str) or not runs_in.strip()
    ):
        raise ValueError(f"{where}: field runs_in requires a pass name")

    deferred = item["status"] == "deferred"
    model_pass = item["pass"]
    if not (deferred and model_pass is None):
        if not isinstance(model_pass, str) or model_pass not in PASSES:
            raise ValueError(f"{where}: unsupported pass {model_pass!r}")

    for field in TEXT_FIELDS:
        value = item[field]
        if deferred and value is None:
            continue
        if not _is_text(value):
            raise ValueError(f"{where}: field {field} requires non-empty text")

    data = item["training_data"]
    if not (deferred and data is None):
        if not isinstance(data, dict):
            raise ValueError(f"{where}: training_data requires a mapping")
        _check_fields(f"{where}: training_data", data, ("name", "license"))
        if not (deferred and data["name"] is None) and not _is_text(data["name"]):
            raise ValueError(f"{where}: training_data name requires non-empty text")
        # The license of the training data is null when no license is recorded.
        if data["license"] is not None and not _is_text(data["license"]):
            raise ValueError(
                f"{where}: training_data license requires non-empty text or null"
            )
    threshold = item["threshold"]
    if not (deferred and threshold is None):
        if (
            type(threshold) not in (int, float)
            or not 0 <= threshold <= 1
        ):
            raise ValueError(f"{where}: field threshold requires a number from 0 to 1")
    ignored = item["ignored_labels"]
    if not (deferred and ignored is None):
        if not isinstance(ignored, list) or not all(_is_text(label) for label in ignored):
            raise ValueError(f"{where}: field ignored_labels requires a list of labels")
    return dict(item)


def load_models(path: Path = DEFAULT_MODELS_PATH) -> list[dict[str, Any]]:
    """Load and validate models.yaml.

    The file is a mapping with one key, models, whose value is a list of
    entries. Every entry has all fields, and the short keys are unique.
    A selected entry has a model and a license. A deferred entry may have
    null for the model and for other values that are not known yet.
    """
    import yaml

    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"{path}: invalid YAML: {error}") from error
    if not isinstance(data, dict) or set(data) != {"models"}:
        raise ValueError(f"{path}: expected a mapping with the single key models")
    items = data["models"]
    if not isinstance(items, list):
        raise ValueError(f"{path}: models requires a list")

    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, item in enumerate(items, start=1):
        entry = _check_entry(path, index, item)
        if entry["id"] in seen:
            raise ValueError(f"{path}: duplicate entry key {entry['id']!r}")
        seen.add(entry["id"])
        entries.append(entry)
    return entries
