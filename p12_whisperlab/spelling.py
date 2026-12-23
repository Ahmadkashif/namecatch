"""Reading a crew note: the name, the letters if it was spelled, and the age. Plus misspelling by ear.

Why it exists in a voice agent: speech-to-text gives a sentence, but the
roster needs a surname, a first name and an age. "K, O, W" can come back as
"K-O-W", "KOW" or "kay oh double you", and all of them must end as KOW.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass

LETTER_WORDS = {"ay": "a", "bee": "b", "be": "b", "see": "c", "sea": "c", "cee": "c", "dee": "d", "ee": "e",
                "eff": "f", "ef": "f", "gee": "g", "aitch": "h", "eye": "i", "jay": "j", "kay": "k", "okay": "ok",
                "el": "l", "ell": "l", "em": "m", "en": "n", "and": "n", "oh": "o", "pea": "p", "pee": "p",
                "cue": "q", "queue": "q", "are": "r", "ar": "r", "ess": "s", "tea": "t", "tee": "t", "you": "u",
                "vee": "v", "ex": "x", "why": "y", "zee": "z", "zed": "z"}
NUMBER_WORDS = {w: n for n, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen".split())} | {w: 10 * n for n, w in enumerate(
        "twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
NAME_START = re.compile(r"\b(?:patient(?:'s name)?(?: is|'s| was)?|name is)\b[\s:,]*", re.I)
LAST_NAME = re.compile(r"[\s,.;]*\blast name(?: is)?(?: spelled| spelt| spell| spells)?\b[\s:,.]*", re.I)
AGE_START = re.compile(r"[\s,.;-]*\b(?:about|approximately|around)\b", re.I)
AGE = re.compile(r"(\d{1,3}|[a-z]+(?:[ -][a-z]+)?)[ -]+years?\b", re.I)


@dataclass(frozen=True)
class Note:
    first: str
    last: str
    age: int | None


def only_letters(text: str) -> str:
    return re.sub(r"[^a-z]", "", text.lower()).title()


# [S6] "K-O-W", "K O W" and "kay oh double you" all become "Kow"
def join_letters(text: str) -> str:
    text = re.sub(r"\bdouble[ -]?(?:u|you)\b", "w", text.lower())
    tokens = re.findall(r"[a-z]+", text)
    return "".join(LETTER_WORDS.get(t, t) for t in tokens).title()


def read_age(text: str) -> int | None:
    found = AGE.search(text)
    if not found:
        return None
    if found[1].isdigit():
        return int(found[1])
    values = [NUMBER_WORDS[w] for w in re.split(r"[ -]", found[1].lower()) if w in NUMBER_WORDS]
    return sum(values) or None


def read_note(text: str) -> Note:
    """'The patient is Maria Kowalczyk, about 70 years old.' -> Maria, Kowalczyk, 70."""
    age = read_age(text)
    start = NAME_START.search(text)
    name = AGE_START.split(text[start.end():] if start else text)[0]
    if LAST_NAME.search(name):
        first, letters = LAST_NAME.split(name, maxsplit=1)
        return Note(only_letters(first), join_letters(letters), age)
    first, _, last = name.strip(" ,.").partition(" ")
    # One word only: treat it as the surname, which is the part the roster is searched by.
    return Note(only_letters(first), only_letters(last), age) if last else Note("", only_letters(first), age)


# Our own by-ear rules, for the second test set. They are labelled as ours wherever they are scored.
BY_EAR = (("ph", "f"), ("ck", "k"), ("c", "k"), ("sch", "sh"), ("gh", ""), ("wr", "r"), ("kn", "n"), ("y", "i"),
          ("ie", "y"), ("ei", "ie"), ("z", "s"), ("w", "v"), ("tz", "ts"), ("ou", "u"), ("au", "o"), ("ea", "e"),
          ("er", "ar"), ("en", "in"), ("e", ""), ("ll", "l"), ("tt", "t"), ("nn", "n"), ("ss", "s"), ("rr", "r"),
          ("l", "ll"), ("t", "tt"), ("n", "nn"), ("o", "a"), ("a", "e"), ("i", "e"))


def misspell(name: str, rng: random.Random, changes: int = 2) -> str:
    """Applies a few by-ear rules, never at the first letter's cost alone."""
    word = name.lower()
    for old, new in rng.sample(BY_EAR, len(BY_EAR)):
        spots = [m.start() for m in re.finditer(old, word)]
        if changes and spots and word != old:
            at = rng.choice(spots)
            word, changes = word[:at] + new + word[at + len(old):], changes - 1
    return word.title() or name
