"""Edit distance from scratch: how many letters must change to turn one name into another.

Why it exists in a voice agent: it is the plain way to forgive a typo, and the
fair rival for phonetic matching. If sounds-like codes can't beat this, they
aren't worth adding.
"""
from __future__ import annotations

import numpy as np


# [S9] fill a grid: each cell is the cheapest way to turn the first i letters into the first j
def edit_grid(a: str, b: str) -> np.ndarray:
    grid = np.zeros((len(a) + 1, len(b) + 1), dtype=int)
    grid[:, 0], grid[0, :] = range(len(a) + 1), range(len(b) + 1)
    for i, x in enumerate(a, 1):
        for j, y in enumerate(b, 1):
            swap = grid[i - 1, j - 1] + (x != y)
            grid[i, j] = min(swap, grid[i - 1, j] + 1, grid[i, j - 1] + 1)
    return grid


def edit_distance(a: str, b: str) -> int:
    return int(edit_grid(a, b)[-1, -1])


def similarity(a: str, b: str) -> float:
    """1 for the same text, 0 when every letter differs."""
    return 1.0 if a == b else 1 - edit_distance(a, b) / max(len(a), len(b))


def similarity_to_all(name: str, others: list[str]) -> np.ndarray:
    """The same grid for thousands of names at once: each cell holds one number per name."""
    if not others:
        return np.zeros(0)
    lengths = np.array([len(o) for o in others])
    width = max(int(lengths.max()), 1)
    letters = np.array([[ord(c) for c in o.ljust(width, "\0")] for o in others]).T
    row = np.tile(np.arange(width + 1)[:, None], (1, len(others)))
    for i, x in enumerate(name, 1):
        above, row = row, np.empty_like(row)
        row[0] = i
        for j in range(1, width + 1):
            swap = above[j - 1] + (letters[j - 1] != ord(x))
            row[j] = np.minimum(np.minimum(swap, above[j] + 1), row[j - 1] + 1)
    distance = row[lengths, np.arange(len(others))]
    return 1 - distance / np.maximum(np.maximum(lengths, len(name)), 1)
