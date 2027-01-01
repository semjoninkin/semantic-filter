# SPDX-License-Identifier: CC0-1.0
"""Definitions of the passes of the dharma filter, read from passes.yaml.

Input: the path of passes.yaml.
Output: the validated pass definitions, sorted by order number.
This module holds definitions only. The implementations are in strategy.
Depends on the standard library and PyYAML.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DEFAULT_PASSES_PATH = Path(__file__).resolve().parent.parent.parent / "passes.yaml"
KINDS = ("lexical", "dictionary", "model", "cleanup", "verification")
STATUSES = ("implemented", "separate", "placeholder")
FIELDS = ("order", "name", "kind", "status")


@dataclass(frozen=True)
class PassDefinition:
    """One pass declared in passes.yaml."""

    order: int
    name: str
    kind: str
    status: str


def load_passes(path: Path = DEFAULT_PASSES_PATH) -> list[PassDefinition]:
    """Load and validate passes.yaml.

    The file is a mapping with one key, passes, whose value is a list.
    Order numbers and names are unique, and the same kind may appear more than once, and kind and status are known values.
    The result is sorted by order number, so the file order does not matter.
    """
    import yaml

    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"{path}: invalid YAML: {error}") from error
    if not isinstance(data, dict) or set(data) != {"passes"}:
        raise ValueError(f"{path}: expected a mapping with the single key passes")
    items = data["passes"]
    if not isinstance(items, list) or not items:
        raise ValueError(f"{path}: passes requires a non-empty list")

    definitions: list[PassDefinition] = []
    orders: set[int] = set()
    names: set[str] = set()
    for index, item in enumerate(items, start=1):
        where = f"{path}: pass {index}"
        if not isinstance(item, dict):
            raise ValueError(f"{where} is not a mapping")
        missing = [field for field in FIELDS if field not in item]
        if missing:
            raise ValueError(f"{where}: missing fields {missing}")
        unknown = sorted(str(field) for field in item if field not in FIELDS)
        if unknown:
            raise ValueError(f"{where}: unknown fields {unknown}")
        order = item["order"]
        if type(order) is not int or order < 1:
            raise ValueError(f"{where}: order requires a positive integer")
        if order in orders:
            raise ValueError(f"{path}: duplicate order number {order}")
        orders.add(order)
        name = item["name"]
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{where}: name requires non-empty text")
        if name in names:
            raise ValueError(f"{path}: duplicate pass name {name!r}")
        names.add(name)
        kind = item["kind"]
        if not isinstance(kind, str) or kind not in KINDS:
            raise ValueError(f"{where}: unknown kind {kind!r}")
        status = item["status"]
        if not isinstance(status, str) or status not in STATUSES:
            raise ValueError(f"{where}: unknown status {status!r}")
        definitions.append(PassDefinition(order, name, kind, status))
    return sorted(definitions, key=lambda definition: definition.order)
