"""The headline: how often the right patient comes first, or in the top five, for each matching method.

What it is: each heard name is searched on five rosters. On one of the five its
owner is missing, so one search in five has no right answer. Missing patients
often leave a near-collision behind: a stranger whose name is one or two
letters, or one sound, away.

Why it exists in a voice agent: a match rate without the wrong matches beside
it says nothing. Billing a stranger's insurance is worse than finding no one.
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from itertools import product

import numpy as np

from p12_whisperlab import OUTPUT_DIR, PACKAGE_DIR
from p12_whisperlab.console import heading, kv, print_table
from p12_whisperlab.distance import edit_distance, similarity_to_all
from p12_whisperlab.match import METHODS, Match, Roster, Weights, parts, rank, total, with_floor
from p12_whisperlab.names import BANDS, IRREGULAR, census
from p12_whisperlab.namelab import Patient, hear_all, patients
from p12_whisperlab.phonetic import codes
from p12_whisperlab.roster import Person, build, invent
from p12_whisperlab.spelling import Note, misspell
from p12_whisperlab.stats import interval

WEIGHTS_FILE = PACKAGE_DIR / "weights.json"
WORLDS = 5                              # each patient is missing from exactly one of them
ABSENT_KINDS = ("nobody close", "close surname", "close surname, same first name and age")
WRONG_MATCH_LIMIT = 0.10                # set in PLAN.md, before any run
MAX_LETTERS_APART = 2
AGE_TWIN_YEARS = 5
GRID = {"first": (0.1, 0.2, 0.3, 0.4), "age": (0.05, 0.1, 0.2, 0.3), "age_spread": (6.0, 10.0, 15.0)}
SOUND_SHARES = (0.3, 0.5, 0.7)


@dataclass(frozen=True)
class Query:
    patient: Patient
    note: Note
    world: int
    absent: str             # one of ABSENT_KINDS, or "" when the patient is on the roster


@dataclass(frozen=True)
class Outcome:
    query: Query
    place: int              # the patient's place in the ranking, from 1; 0 if not found
    best: Match | None      # what the matcher would name, once the cutoff is applied


# [S12] a stranger whose name is one or two letters, or one sound, away
@lru_cache(maxsize=None)
def near_surname(last: str) -> str:
    rng = random.Random(f"near-{last}")
    listed = census("all.last").names[:BANDS["rare"][1]]
    closeness = similarity_to_all(last.lower(), [n.lower() for n in listed])
    likely = [listed[i] for i in np.argsort(-closeness)[:400] if listed[i] != last]
    close = [n for n in likely if edit_distance(n.lower(), last.lower()) <= MAX_LETTERS_APART or codes(n) == codes(last)]
    # Long rare names have no real neighbour, so theirs is made with a by-ear change.
    return rng.choice(close) if close else misspell(last, rng, 1)


def planted(patient: Patient, absent: str, rng: random.Random) -> list[Person]:
    if not absent:
        return [invent(rng, patient.last, patient.first, patient.age)]
    if absent == ABSENT_KINDS[0]:
        return []
    if absent == ABSENT_KINDS[1]:
        return [invent(rng, near_surname(patient.last))]
    age = min(max(patient.age + rng.randint(-AGE_TWIN_YEARS, AGE_TWIN_YEARS), 18), 95)
    return [invent(rng, near_surname(patient.last), patient.first, age)]


def absences(split: str, world: int) -> dict[str, str]:
    """{surname: how it is absent, or ""} for one roster."""
    order = [p.last for p in patients(split)]
    random.Random(f"absent-{split}").shuffle(order)
    return {last: ABSENT_KINDS[i // WORLDS % 3] if i % WORLDS == world else "" for i, last in enumerate(order)}


@lru_cache(maxsize=None)
def world_roster(split: str, world: int, size: int) -> Roster:
    rng, absent = random.Random(f"plant-{split}-{world}"), absences(split, world)
    people = build(size, seed=world)
    for patient in patients(split):
        people += planted(patient, absent[patient.last], rng)
    rng.shuffle(people)         # so that ties are broken by chance and not by who was added last
    return Roster(people)


def notes(split: str, source: str, style: str, prompt: str) -> list[tuple[Patient, Note]]:
    if source == "heard":
        return [(h.patient, h.note) for h in hear_all(split, style, prompt)]
    return [(p, Note(p.first, misspell(p.last, random.Random(f"typed-{p.last}-{n}")), p.guess))
            for p in patients(split) for n in range(2)]


def queries(split: str, source: str, style: str, prompt: str) -> list[Query]:
    found = notes(split, source, style, prompt)
    return [Query(p, note, w, absences(split, w)[p.last]) for w in range(WORLDS) for p, note in found]


def is_patient(person: Person, patient: Patient) -> bool:
    return (person.last, person.first, person.age) == (patient.last, patient.first, patient.age)


def search(query: Query, roster: Roster, method: str, w: Weights) -> Outcome:
    open_floor = with_floor(w, 0.0)
    found = rank(query.note, roster, method, open_floor, top=5)
    place = next((i for i, m in enumerate(found, 1) if not query.absent and is_patient(m.person, query.patient)), 0)
    return Outcome(query, place, found[0] if found and found[0].score >= w.min_score else None)


# [S11] every method is tuned the same way, on names the test never uses
def tune(method: str, found: list[Query], size: int) -> Weights:
    shares = SOUND_SHARES if method == "both" else (0.5,)
    best, best_score = Weights(), -1.0
    for first, age, spread, sound in product(*GRID.values(), shares):
        w = Weights(first, age, sound, spread)
        score = float(np.mean([credit(q, method, w, size) for q in found if not q.absent]))
        if score > best_score + 1e-9:
            best, best_score = w, score
    return with_floor(best, cutoff(method, found, best, size))


def credit(query: Query, method: str, w: Weights, size: int) -> float:
    """1 for first place, half for places 2 to 5."""
    place = search(query, world_roster("dev", query.world, size), method, w).place
    return 1.0 if place == 1 else 0.5 if place else 0.0


def cutoff(method: str, found: list[Query], w: Weights, size: int) -> float:
    """The lowest score to accept that keeps wrong matches for missing patients within the limit."""
    tops = [search(q, world_roster("dev", q.world, size), method, w).best for q in found if q.absent]
    scores = sorted((m.score if m else 0.0 for m in tops), reverse=True)
    return round(scores[int(WRONG_MATCH_LIMIT * len(scores))] + 1e-4, 4)


def tune_all(size: int) -> dict[str, Weights]:
    found = queries("dev", "heard", "whole", "none")
    tuned = {m: tune(m, found, size) for m in METHODS}
    WEIGHTS_FILE.write_text(json.dumps({m: asdict(w) for m, w in tuned.items()}, indent=1) + "\n")
    return tuned


def saved_weights(method: str) -> Weights:
    if not WEIGHTS_FILE.exists():
        raise SystemExit("No tuned weights yet. Run: ./vl -m p12_whisperlab match-bench --tune")
    return Weights(**json.loads(WEIGHTS_FILE.read_text())[method])


def outcomes(split: str, method: str, size: int, source="heard", style="whole", prompt="none",
             drop: tuple[str, ...] = (), weights: Weights | None = None) -> list[Outcome]:
    w = weights or saved_weights(method)
    w = replace(w, **{field: 0.0 for field in drop})
    return [search(q, world_roster(split, q.world, size), method, w) for q in queries(split, source, style, prompt)]


def score(found: list[Outcome]) -> dict:
    """Shares from 0 to 1, each with a 95% interval over surnames."""
    here = [o for o in found if not o.query.absent]
    gone = [o for o in found if o.query.absent]
    names, lost = [o.query.patient.last for o in here], [o.query.patient.last for o in gone]
    named_right = [o.place == 1 and o.best is not None for o in here]
    named_wrong = [o.best is not None and o.place != 1 for o in here]
    return {"present": len(here), "absent": len(gone), "top1": interval([o.place == 1 for o in here], names),
            "top5": interval([o.place > 0 for o in here], names), "named_right": interval(named_right, names),
            "named_wrong": interval(named_wrong, names),
            "stranger": interval([o.best is not None for o in gone], lost),
            "stranger_by_kind": {k: float(np.mean([o.best is not None for o in gone if o.query.absent == k] or [np.nan]))
                                 for k in ABSENT_KINDS}}


def gain(better: list[Outcome], worse: list[Outcome], top: int) -> tuple[float, float, float]:
    """Paired difference in top-N rate: the same searches, two methods."""
    pairs = [(a, b) for a, b in zip(better, worse) if not a.query.absent]
    values = [(0 < a.place <= top) - float(0 < b.place <= top) for a, b in pairs]
    return interval(values, [a.query.patient.last for a, _ in pairs])


def percent(value: tuple[float, float, float]) -> str:
    return f"{100 * value[0]:.1f} ({100 * value[1]:.1f} to {100 * value[2]:.1f})"


def by_band(found: list[Outcome]) -> list[tuple]:
    """Common names apart: there the danger is another person with the very same surname."""
    rows = []
    for band in dict.fromkeys(o.query.patient.band for o in found):
        here = [o for o in found if o.query.patient.band == band and not o.query.absent]
        gone = [o for o in found if o.query.patient.band == band and o.query.absent]
        first_wrong = [o for o in here if o.place != 1]
        named = [o.best for o in here + gone if o.best and (o.query.absent or o.place != 1)]
        twins = sum(m.person.last == o.query.patient.last for o in here + gone
                    if (m := o.best) and (o.query.absent or o.place != 1))
        rows.append((band, len(here), 100 * (1 - len(first_wrong) / len(here)),
                     100 * float(np.mean([o.place > 0 for o in here])), len(here) + len(gone), len(named), twins))
    return rows


def run_bench(args) -> None:
    if args.tune:
        heading("Weights tuned on the dev names")
        rows = [(m, w.first, w.age, w.sound if m == "both" else "-", w.age_spread, w.min_score)
                for m, w in tune_all(args.size).items()]
        print_table(["method", "first name", "age", "sounds-like share", "age spread, years", "cutoff"], rows)
        return
    drop = tuple(k for k, off in (("age", args.no_age), ("first", args.no_first)) if off)
    found = {m: outcomes(args.split, m, args.size, args.source, args.style, args.prompt, drop) for m in METHODS}
    table = {m: score(o) for m, o in found.items()}
    one = table["both"]
    heading(f"{args.split} names, {args.source}, said {args.style}, prompt {args.prompt}, roster {args.size:,}")
    kv("searches with the patient on the roster", one["present"])
    kv("searches with the patient missing", one["absent"])
    print_table(["method", "top-1 %", "top-5 %", "named right %", "named wrong %", "missing: named a stranger %"],
                [(m, *(percent(s[k]) for k in ("top1", "top5", "named_right", "named_wrong", "stranger")))
                 for m, s in table.items()])
    print("Top-1 and top-5 ignore the cutoff. 'Named' means the best score passed it.")
    heading("Gain, paired, percentage points")
    gains = {f"both minus {m}, top-{n}": gain(found["both"], found[m], n) for m in ("exact", "edit") for n in (1, 5)}
    gains |= {f"phonetic minus edit, top-{n}": gain(found["phonetic"], found["edit"], n) for n in (1, 5)}
    print_table(["comparison", "points (95% interval)"], [(k, percent(v)) for k, v in gains.items()])
    heading("Missing patients: how often a stranger is named, %")
    print_table(["method", *ABSENT_KINDS], [(m, *(100 * v for v in s["stranger_by_kind"].values())) for m, s in table.items()])
    heading("Method 'both' by how common the surname is")
    print_table(["surname", "searches, present", "top-1 %", "top-5 %", "all searches", "wrong person named",
                 "of those, same surname"], by_band(found["both"]))
    tag = "_".join([args.source, args.style, args.prompt, args.split, str(args.size), *(f"no-{d}" for d in drop)])
    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / f"match_{tag}.json").write_text(json.dumps({"scores": table, "gains": gains}, indent=1) + "\n")


def show(found: list[Match]) -> None:
    print_table(["place", "name", "age", "member ID", "score", "surname", "first", "age fit"],
                [(i, f"{m.person.first} {m.person.last}", m.person.age, m.person.member_id, m.score, m.surname,
                  m.first, m.age) for i, m in enumerate(found, 1)])


def run_match(args) -> None:
    people = build(args.size, args.seed)
    if args.plant:
        first, last, age = args.plant.split(",")
        people.append(invent(random.Random(args.seed), last.strip(), first.strip(), int(age)))
    w = saved_weights(args.method)
    if args.age_spread:
        w = replace(w, age_spread=args.age_spread)
    floor = w.min_score if args.min_score is None else args.min_score
    found = rank(Note(args.first, args.name, args.age), Roster(people), args.method, with_floor(w, 0.0), args.top)
    heading(f"Top {args.top} for '{args.first} {args.name}', about {args.age}, method {args.method}")
    show(found)
    kv("sounds-like codes", "/".join(codes(args.name)))
    kv("cutoff", floor)
    kv("answer", f"{found[0].person.first} {found[0].person.last}" if found and found[0].score >= floor else "no safe match")
