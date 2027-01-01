# SPDX-License-Identifier: CC0-1.0
"""Real model inference for the model passes on CPU.

Input: a registry entry and a sequence of texts.
Output: all label scores for each text.
torch and transformers are imported only when a scorer is created, and the
scorer downloads or reads the model at that moment.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

Scores = list[list[dict[str, Any]]]
Scorer = Callable[[Sequence[str]], Scores]
ScorerFactory = Callable[[dict[str, Any]], Scorer]


def create_transformers_scorer(entry: dict[str, Any]) -> Scorer:
    """Create a CPU text-classification scorer for one registry entry."""
    from transformers import pipeline

    classifier = pipeline(
        "text-classification",
        model=entry["model"],
        tokenizer=entry["model"],
        device=-1,
        trust_remote_code=False,
    )

    def score(texts: Sequence[str]) -> Scores:
        result: Scores = []
        for text in texts:
            output = classifier(
                [text],
                top_k=None,
                function_to_apply="sigmoid",
                truncation=True,
                max_length=512,
            )
            labels = output[0] if output and isinstance(output[0], list) else output
            result.append(
                [{"label": str(item["label"]), "score": float(item["score"])} for item in labels]
            )
        return result

    return score
