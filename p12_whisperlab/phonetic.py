"""Sounds-like codes: Double Metaphone, and how close two codes are.

What it is: Double Metaphone turns a name into a short code of its consonant
sounds. Smith and Smyth both become SM0. It gives a second code when a name
has two likely readings, so Schmidt can also meet Smith.

Why it exists in a voice agent: people and speech models write names the way
they hear them. Comparing sounds ignores most of those spelling choices.
The rules come from the `Metaphone` package; everything after them is ours.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from metaphone import doublemetaphone

from p12_whisperlab.distance import similarity, similarity_to_all


@lru_cache(maxsize=200_000)
def codes(name: str) -> tuple[str, ...]:
    """One or two codes. A name with no consonant sound keeps its letters, so it still compares."""
    found = tuple(dict.fromkeys(c for c in doublemetaphone(name) if c))
    return found or (name.upper(),)


# [S8] two names are as close as their closest pair of codes
def sound_similarity(a: str, b: str) -> float:
    return max(similarity(x, y) for x in codes(a) for y in codes(b))


def sound_similarity_to_all(name: str, others: list[str]) -> np.ndarray:
    pairs = [codes(o) for o in others]
    first, last = [p[0] for p in pairs], [p[-1] for p in pairs]
    return np.max([similarity_to_all(c, side) for c in codes(name) for side in (first, last)], axis=0)
