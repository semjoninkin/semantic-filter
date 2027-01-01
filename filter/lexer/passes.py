# SPDX-License-Identifier: CC0-1.0
"""Layer 2 of the dharma filter: successive model passes in report mode.

Input: the hits of a word report, the entries of models.yaml, and a scorer
factory.
Output: a recorded Layer 2 outcome on each hit that at least one pass flags.
Every selected Layer 2 entry runs as a separate pass, in the order of
models.yaml. The outcome is the union of the passes. The priority counts the
passes that flagged a hit and only orders the review. Hit statuses do not
change.
Depends on matching (for the line around each hit).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from .matching import HIT_SURROUNDINGS

ScorerFactory = Callable[
    [dict[str, Any]], Callable[[Sequence[str]], list[list[dict[str, Any]]]]
]


def layer2_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return every selected Layer 2 entry in registry order."""
    selected = [
        entry
        for entry in entries
        if entry["status"] == "selected" and entry["layer"] == 2
    ]
    for entry in selected:
        if entry["runtime"] != "local-cpu":
            raise ValueError(
                f"models.yaml: Layer 2 entry {entry['id']!r} requires the local-cpu runtime"
            )
    return selected


def hit_context(hit: dict[str, Any]) -> str:
    """Return the line containing the hit, or the matched text when unknown."""
    surroundings = HIT_SURROUNDINGS.get(id(hit))
    if surroundings is None:
        return str(hit["matched"])
    left, right = surroundings
    return left + str(hit["matched"]) + right


def flags_text(entry: dict[str, Any], scores: list[dict[str, Any]]) -> bool:
    """Return whether any counted label reaches the threshold of the entry."""
    ignored = set(entry.get("ignored_labels") or [])
    threshold = entry["threshold"]
    return any(
        item["label"] not in ignored and float(item["score"]) >= threshold
        for item in scores
    )


def record_layer2(
    hits: list[dict[str, Any]],
    entries: list[dict[str, Any]],
    factory: ScorerFactory,
) -> None:
    """Run each selected Layer 2 pass and record the union on the hits."""
    selected = layer2_entries(entries)
    contexts = [hit_context(hit) for hit in hits]
    unique = list(dict.fromkeys(contexts))
    flagged: list[list[str]] = [[] for _ in hits]
    if not unique:
        return
    for entry in selected:
        scorer = factory(entry)
        results = scorer(unique)
        if len(results) != len(unique):
            raise ValueError(
                f"Layer 2 pass {entry['id']!r} returned {len(results)} results "
                f"for {len(unique)} texts"
            )
        decisions = {
            text: flags_text(entry, scores) for text, scores in zip(unique, results)
        }
        for index, text in enumerate(contexts):
            if decisions[text]:
                flagged[index].append(entry["id"])
        del scorer
    for hit, passes in zip(hits, flagged):
        if passes:
            hit["layer2"] = {"passes": passes, "priority": len(passes)}


def review_order(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return hits ordered for review, higher Layer 2 priority first.

    The sort is stable: hits with the same priority keep the report order.
    """
    return sorted(
        hits,
        key=lambda hit: -int(hit.get("layer2", {}).get("priority", 0)),
    )
