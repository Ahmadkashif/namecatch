"""The mock roster: ten thousand invented people a patient might be matched against.

Why it exists in a voice agent: insurance discovery compares a patient with a
payer's member file. Real files are private, so this one is made up. Names are
drawn by how common they are in the US Census, so there are many Smiths. Birth
dates and member IDs are random. Any match with a real person is chance.
"""
from __future__ import annotations

import datetime
import random
from dataclasses import dataclass

from p12_whisperlab.names import census

TODAY = datetime.date(2026, 12, 1)      # fixed, so ages never drift
YOUNGEST, OLDEST = 18, 95               # an even spread of ages: our assumption
DAYS_PER_YEAR = 365.25


@dataclass(frozen=True)
class Person:
    first: str
    last: str
    born: datetime.date
    member_id: str

    @property
    def age(self) -> int:
        return int((TODAY - self.born).days / DAYS_PER_YEAR)


def first_name(rng: random.Random) -> str:
    listed = census(rng.choice(("female.first", "male.first")))
    return rng.choices(listed.names, listed.weights)[0]


def birth_date(rng: random.Random, age: int | None = None) -> datetime.date:
    age = rng.randint(YOUNGEST, OLDEST) if age is None else age
    return TODAY - datetime.timedelta(days=int((age + rng.uniform(0.02, 0.98)) * DAYS_PER_YEAR))


def invent(rng: random.Random, last: str, first: str | None = None, age: int | None = None) -> Person:
    return Person(first or first_name(rng), last, birth_date(rng, age), f"NC-{rng.randrange(10**7):07d}")


# [S7] common names come up often, as they do in a real member file
def build(size: int, seed: int) -> list[Person]:
    rng, listed = random.Random(f"roster-{seed}"), census("all.last")
    return [invent(rng, last) for last in rng.choices(listed.names, listed.weights, k=size)]


def run_roster(args) -> None:
    from collections import Counter

    from p12_whisperlab.console import heading, kv, print_table

    people = build(args.size, args.seed)
    heading("Mock roster: every person is invented")
    print_table(["member ID", "first", "last", "born", "age"],
                [(p.member_id, p.first, p.last, p.born.isoformat(), p.age) for p in people[:args.show]])
    counts = Counter(p.last for p in people)
    kv("people", len(people))
    kv("different surnames", len(counts))
    kv("most common surnames", ", ".join(f"{n} {c}" for n, c in counts.most_common(5)))
