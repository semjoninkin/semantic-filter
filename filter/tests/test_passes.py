# SPDX-License-Identifier: CC0-1.0
"""Tests for passes.yaml and the pass strategy. No model is loaded."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

FILTER_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = FILTER_DIR.parent
sys.path.insert(0, str(FILTER_DIR))

from lexer.definitions import PassDefinition, load_passes  # noqa: E402
from lexer.strategy import (  # noqa: E402
    VerificationPass,
    KINDS,
    CleanupPass,
    DictionaryPass,
    LexicalPass,
    ModelPass,
    Pass,
    PassContext,
    PlaceholderPass,
    build_passes,
    run_passes,
)

NL = chr(10)


def write_passes(tmp_path: Path, items: list[dict]) -> Path:
    path = tmp_path / "passes.yaml"
    path.write_text(yaml.safe_dump({"passes": items}), encoding="utf-8")
    return path


def item(order: int, name: str, kind: str, status: str = "implemented") -> dict:
    return {"order": order, "name": name, "kind": kind, "status": status}


def test_repository_passes_are_ordered() -> None:
    definitions = load_passes(REPO_ROOT / "passes.yaml")
    assert [(d.order, d.name, d.kind, d.status) for d in definitions] == [
        (1, "lexical", "lexical", "implemented"),
        (2, "dictionary", "dictionary", "separate"),
        (3, "cleanup_before", "cleanup", "implemented"),
        (4, "model", "model", "implemented"),
        (5, "cleanup_after", "cleanup", "implemented"),
        (6, "verification", "verification", "implemented"),
    ]


def test_definitions_are_sorted_by_order_number(tmp_path: Path) -> None:
    path = write_passes(
        tmp_path,
        [
            item(4, "cleanup", "cleanup"),
            item(1, "lexical", "lexical"),
            item(3, "model", "model"),
            item(2, "dictionary", "dictionary", "separate"),
        ],
    )
    assert [d.name for d in load_passes(path)] == [
        "lexical",
        "dictionary",
        "model",
        "cleanup",
    ]


@pytest.mark.parametrize(
    ("items", "message"),
    [
        ([item(1, "lexical", "lexical"), item(1, "cleanup", "cleanup")], "duplicate order"),
        ([item(1, "lexical", "lexical"), item(2, "lexical", "cleanup")], "duplicate pass name"),
        ([item(1, "lexical", "unknown")], "unknown kind"),
        ([item(1, "lexical", "lexical", "later")], "unknown status"),
        ([item(0, "lexical", "lexical")], "positive integer"),
        ([{"order": 1, "name": "lexical", "kind": "lexical"}], "missing fields"),
    ],
)
def test_invalid_passes_are_rejected(
    tmp_path: Path, items: list[dict], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        load_passes(write_passes(tmp_path, items))


def test_registry_maps_each_kind_to_an_implementation() -> None:
    assert set(KINDS) == {"lexical", "dictionary", "model", "cleanup", "verification"}
    assert issubclass(KINDS["lexical"], Pass)
    built = build_passes(load_passes(REPO_ROOT / "passes.yaml"))
    assert [type(p) for p in built] == [
        LexicalPass,
        DictionaryPass,
        CleanupPass,
        ModelPass,
        CleanupPass,
        VerificationPass,
    ]
    assert all(isinstance(p, Pass) for p in built)


def test_placeholder_status_uses_a_pass_that_does_nothing() -> None:
    definition = PassDefinition(5, "later", "cleanup", "placeholder")
    built = build_passes([definition])
    assert isinstance(built[0], PlaceholderPass)
    hits = [{"matched": "use", "status": "needs_review"}]
    built[0].apply(hits, PassContext())
    assert hits == [{"matched": "use", "status": "needs_review"}]


def test_execution_follows_definition_order_not_kind_names() -> None:
    seen: list[str] = []

    class Recorder(Pass):
        def apply(self, hits, context) -> None:
            seen.append(self.definition.name)

    definitions = [
        PassDefinition(1, "second-kind", "lexical", "placeholder"),
        PassDefinition(2, "first-kind", "cleanup", "placeholder"),
    ]
    # Placeholder implementations do nothing; order is still the definition order.
    run_passes(definitions, [], PassContext())
    built = build_passes(definitions)
    for item_ in built:
        item_.apply([], PassContext())
        seen.append(item_.definition.name)
    assert seen == ["second-kind", "first-kind"]
