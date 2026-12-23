"""The matcher: ranks roster people for one crew note, and says "no safe match" when it should.

What it is: three scores from 0 to 1 (surname, first name, age), added with
weights. Four methods differ only in how two names are compared:
exact text, edit distance, sounds-like codes, or both together.

Why it exists in a voice agent: the crew wrote the name by ear. The right
patient should still come out on top, and a stranger should never be billed.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from p12_whisperlab.distance import similarity_to_all
from p12_whisperlab.phonetic import sound_similarity_to_all
from p12_whisperlab.roster import Person
from p12_whisperlab.spelling import Note

METHODS = ("exact", "edit", "phonetic", "both")
UNKNOWN_AGE_SCORE = 0.5


@dataclass(frozen=True)
class Weights:
    """Tuned on the dev names, separately for each method. `match-bench --split dev` prints them."""
    first: float = 0.25
    age: float = 0.15
    sound: float = 0.5          # share of sounds-like in the name score, for "both"
    age_spread: float = 10.0    # years: how far off a crew's guess may be
    min_score: float = 0.0


@dataclass(frozen=True)
class Match:
    person: Person
    score: float
    surname: float
    first: float
    age: float


class Roster:
    """People, plus their names as short unique lists so each name is compared only once."""

    def __init__(self, people: list[Person]) -> None:
        self.people = people
        self.last, self.last_at = np.unique([p.last.lower() for p in people], return_inverse=True)
        self.first, self.first_at = np.unique([p.first.lower() for p in people], return_inverse=True)
        self.ages = np.array([p.age for p in people], dtype=float)
        self._seen: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}

    def compare(self, name: str, part: str) -> tuple[np.ndarray, np.ndarray]:
        """(edit, sound) similarity of a name to every person's first or last name."""
        name = name.lower()
        if (name, part) not in self._seen:
            unique, at = (self.last, self.last_at) if part == "last" else (self.first, self.first_at)
            others = [str(u) for u in unique]
            if name:
                scores = similarity_to_all(name, others)[at], sound_similarity_to_all(name, others)[at]
            else:
                scores = np.zeros(len(at)), np.zeros(len(at))
            self._seen[name, part] = scores
        return self._seen[name, part]


def name_score(edit: np.ndarray, sound: np.ndarray, method: str, sound_share: float) -> np.ndarray:
    if method == "exact":
        return (edit == 1).astype(float)
    if method == "edit":
        return edit
    if method == "phonetic":
        return sound
    return sound_share * sound + (1 - sound_share) * edit


# [S10] an age guess that is off by one spread keeps 61% of its points
def age_score(ages: np.ndarray, guess: int | None, spread: float) -> np.ndarray:
    if guess is None:
        return np.full(len(ages), UNKNOWN_AGE_SCORE)
    return np.exp(-0.5 * ((ages - guess) / spread) ** 2)


def parts(note: Note, roster: Roster, method: str, w: Weights) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (name_score(*roster.compare(note.last, "last"), method, w.sound),
            name_score(*roster.compare(note.first, "first"), method, w.sound),
            age_score(roster.ages, note.age, w.age_spread))


def total(scores: tuple[np.ndarray, np.ndarray, np.ndarray], w: Weights) -> np.ndarray:
    return (1 - w.first - w.age) * scores[0] + w.first * scores[1] + w.age * scores[2]


def rank(note: Note, roster: Roster, method: str, w: Weights, top: int = 5) -> list[Match]:
    """Best first. A strict lookup ("exact") only ever returns people with that exact surname."""
    surname, first, age = scores = parts(note, roster, method, w)
    points = total(scores, w)
    if method == "exact":
        points = np.where(surname == 1, points, -1.0)
    order = np.argsort(-points, kind="stable")[:top]
    return [Match(roster.people[i], float(points[i]), float(surname[i]), float(first[i]), float(age[i]))
            for i in order if points[i] >= max(w.min_score, 0.0)]


def with_floor(w: Weights, floor: float) -> Weights:
    return replace(w, min_score=floor)
