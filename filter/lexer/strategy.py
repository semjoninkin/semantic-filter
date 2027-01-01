# SPDX-License-Identifier: CC0-1.0
"""Strategy pattern for the passes of the dharma filter.

Input: the pass definitions of passes.yaml, the hits of a word report, and a
pass context with the rules, the model registry, and a scorer factory.
Output: the hits with the recorded outcomes of the passes that ran.
Pass is the common interface. Each kind has one implementation, and KINDS
maps kinds to implementations. The order of execution comes only from the
order numbers in passes.yaml.
Depends on definitions, rules, and passes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .definitions import PassDefinition
from .passes import model_entries, record_model_passes
from .rules import Rule, record_cleanup


@dataclass
class PassContext:
    """Data shared by the passes of one run."""

    rules: list[Rule] = field(default_factory=list)
    models: list[dict[str, Any]] = field(default_factory=list)
    scorer_factory: Callable[..., Any] | None = None
    run_model_passes: bool = False


class Pass(ABC):
    """Common interface of every pass."""

    def __init__(self, definition: PassDefinition) -> None:
        self.definition = definition

    @abstractmethod
    def apply(self, hits: list[dict[str, Any]], context: PassContext) -> None:
        """Apply this pass to the hits in report mode."""


class LexicalPass(Pass):
    """Pass 1: lexical matching against words.yaml.

    The hits are produced by the word matching in the report builder, so this
    pass records nothing further.
    """

    def apply(self, hits: list[dict[str, Any]], context: PassContext) -> None:
        return None


class DictionaryPass(Pass):
    """Pass 2: dictionary scoring with the external dictionaries.

    The scoring runs as the separate command filter/score_dictionaries.py and
    writes its own files, so this pass does not change the word report.
    """

    def apply(self, hits: list[dict[str, Any]], context: PassContext) -> None:
        return None


class ModelPass(Pass):
    """Pass 3: model passes, one sub-pass per selected model of this pass."""

    def apply(self, hits: list[dict[str, Any]], context: PassContext) -> None:
        if not context.run_model_passes:
            return None
        if context.scorer_factory is None:
            raise ValueError("model passes require a scorer factory")
        entries = model_entries(context.models, self.definition.name)
        record_model_passes(hits, entries, context.scorer_factory)
        return None


class CleanupPass(Pass):
    """Pass 4: cleanup with the deterministic rules of rules.yaml."""

    def apply(self, hits: list[dict[str, Any]], context: PassContext) -> None:
        record_cleanup(hits, context.rules)
        return None


class PlaceholderPass(Pass):
    """A pass declared with status placeholder. It does nothing."""

    def apply(self, hits: list[dict[str, Any]], context: PassContext) -> None:
        return None


KINDS: dict[str, type[Pass]] = {
    "lexical": LexicalPass,
    "dictionary": DictionaryPass,
    "model": ModelPass,
    "cleanup": CleanupPass,
}


def build_passes(definitions: list[PassDefinition]) -> list[Pass]:
    """Create the implementation of each definition, in definition order."""
    result: list[Pass] = []
    for definition in definitions:
        if definition.status == "placeholder":
            result.append(PlaceholderPass(definition))
            continue
        implementation = KINDS.get(definition.kind)
        if implementation is None:
            raise ValueError(f"no implementation for pass kind {definition.kind!r}")
        result.append(implementation(definition))
    return result


def run_passes(
    definitions: list[PassDefinition],
    hits: list[dict[str, Any]],
    context: PassContext,
) -> None:
    """Apply every pass to the hits, in the order of the definitions."""
    for item in build_passes(definitions):
        item.apply(hits, context)
