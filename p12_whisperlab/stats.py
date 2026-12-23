"""Statistics: word error rate, and how sure a small test set lets us be.

Why it exists in a voice agent: two voices saying one name are not two
independent tests. The bootstrap here redraws whole groups (names or speakers),
so the interval is as wide as it should be.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Hashable, Sequence

import numpy as np

DRAWS = 2_000


def interval(values: Sequence[float], groups: Sequence[Hashable], weights: Sequence[float] | None = None,
             seed: int = 0) -> tuple[float, float, float]:
    """Mean of values (or sum(values)/sum(weights)), with a 95% interval from redrawing groups."""
    weights = np.ones(len(values)) if weights is None else np.asarray(weights, dtype=float)
    index = {g: i for i, g in enumerate(dict.fromkeys(groups))}
    top, bottom = np.zeros(len(index)), np.zeros(len(index))
    for value, weight, group in zip(values, weights, groups):
        top[index[group]] += value
        bottom[index[group]] += weight
    picks = np.random.default_rng(seed).integers(0, len(index), (DRAWS, len(index)))
    drawn = top[picks].sum(1) / np.maximum(bottom[picks].sum(1), 1e-9)
    low, high = np.percentile(drawn, [2.5, 97.5])
    return float(top.sum() / bottom.sum()), float(low), float(high)


@lru_cache(maxsize=1)
def _normalizer():
    from whisper.normalizers import EnglishTextNormalizer

    return EnglishTextNormalizer()


def normalize(text: str) -> str:
    """OpenAI's own English normalizer: case, punctuation, numbers, spelling variants."""
    return _normalizer()(text)


def word_errors(reference: str, heard: str) -> tuple[int, int]:
    """(errors, reference words) after normalizing both sides the same way."""
    import jiwer

    reference, heard = normalize(reference), normalize(heard)
    words = len(reference.split())
    if not words:
        return 0, 0
    result = jiwer.process_words(reference, heard)
    return result.substitutions + result.deletions + result.insertions, words
