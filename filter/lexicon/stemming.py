# SPDX-License-Identifier: CC0-1.0
"""Stemming with the NLTK Snowball stemmer for English.

Input: a lowercase word.
Output: its Snowball stem. Depends only on NLTK.
"""

from __future__ import annotations

from typing import Any

_STEMMER: Any = None


def get_stemmer() -> Any:
    """Return the cached NLTK Snowball stemmer for English."""
    global _STEMMER
    if _STEMMER is None:
        from nltk.stem import SnowballStemmer

        _STEMMER = SnowballStemmer("english")
    return _STEMMER



def stem_word(word: str) -> str:
    """Return the Snowball stem of a lowercase word."""
    return str(get_stemmer().stem(word))
