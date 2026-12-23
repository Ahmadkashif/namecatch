"""Names, notes and the matcher: rules that must hold whatever the results say."""
import random

import numpy as np
import pytest
from rapidfuzz.distance import Levenshtein

from p12_whisperlab.distance import edit_distance, similarity, similarity_to_all
from p12_whisperlab.match import METHODS, Roster, Weights, rank
from p12_whisperlab.match_bench import ABSENT_KINDS, WORLDS, absences, is_patient, near_surname, world_roster
from p12_whisperlab.namelab import patients, prompt_names
from p12_whisperlab.names import IRREGULAR, census, surnames
from p12_whisperlab.phonetic import codes, sound_similarity, sound_similarity_to_all
from p12_whisperlab.roster import build, invent
from p12_whisperlab.spelling import Note, join_letters, misspell, read_note


def test_edit_distance_equals_rapidfuzz():
    rng = random.Random(0)
    words = ["".join(rng.choices("abcde", k=rng.randint(1, 9))) for _ in range(300)]
    for a, b in zip(words, words[1:]):
        assert edit_distance(a, b) == Levenshtein.distance(a, b)


def test_fast_distance_equals_the_plain_grid():
    names = [n.lower() for n in census("all.last").names[:300]]
    for name in ("kowalczyk", "smith", "ng"):
        assert np.allclose(similarity_to_all(name, names), [similarity(name, n) for n in names])
        assert np.allclose(sound_similarity_to_all(name, names), [sound_similarity(name, n) for n in names])


@pytest.mark.parametrize("a,b", [("Smith", "Smyth"), ("Catherine", "Kathryn"), ("Schmidt", "Smith"), ("Jon", "John")])
def test_sound_alikes_share_a_code(a, b):
    assert set(codes(a)) & set(codes(b))


@pytest.mark.parametrize("text,first,last,age", [
    ("The patient is Maria Kowalczyk, about 70 years old.", "Maria", "Kowalczyk", 70),
    ("The patient is Maria Koval Chick about seventy-five years old.", "Maria", "Kovalchick", 75),
    ("The patient is Maria, last name spelled K-O-W-A-L, about 70 years old.", "Maria", "Kowal", 70),
    ("The patient is Maria. Last name spelled K, O, W, A, L. About 70 years old.", "Maria", "Kowal", 70),
    ("The patient is Kowalczyk, about 70-years-old.", "", "Kowalczyk", 70),
    ("", "", "", None)])
def test_reading_a_note(text, first, last, age):
    assert read_note(text) == Note(first, last, age)


def test_letters_as_words():
    assert join_letters("kay oh double you") == "Kow"
    assert join_letters("K-O-W A.L.") == "Kowal"


def test_misspelling_is_seeded_and_changes_the_name():
    assert misspell("Kowalczyk", random.Random(1)) == misspell("Kowalczyk", random.Random(1)) != "Kowalczyk"


def test_name_sets_do_not_overlap():
    dev, test, odd = (set(surnames(s)) for s in ("dev", "test", "irregular"))
    assert not dev & test and not (dev | test) & odd
    assert (len(dev), len(test), len(odd)) == (51, 99, 20)


def test_roster_is_seeded_and_common_names_repeat():
    people = build(10_000, 0)
    assert people == build(10_000, 0) != build(10_000, 1)
    assert sum(p.last == "Smith" for p in people) > 50


def test_each_patient_is_missing_exactly_once():
    worlds = [absences("test", w) for w in range(WORLDS)]
    for last in surnames("test"):
        assert sum(bool(w[last]) for w in worlds) == 1
    assert {k for w in worlds for k in w.values()} == {"", *ABSENT_KINDS}


def test_present_patients_are_on_the_roster_and_missing_ones_are_not():
    roster, absent = world_roster("test", 0, 1_000), absences("test", 0)
    for p in patients("test"):
        assert any(is_patient(q, p) for q in roster.people) != bool(absent[p.last])


def test_near_collisions_are_close_but_different():
    for last in [*surnames("test"), *IRREGULAR]:
        near = near_surname(last)
        assert near != last
        assert edit_distance(near.lower(), last.lower()) <= 2 or set(codes(near)) & set(codes(last)), (last, near)


@pytest.mark.parametrize("method", METHODS)
def test_the_right_spelling_comes_first(method):
    people = build(500, 0) + [invent(random.Random(0), "Kowalczyk", "Maria", 70)]
    assert rank(Note("Maria", "Kowalczyk", 70), Roster(people), method, Weights())[0].person == people[-1]


def test_strict_lookup_loses_the_patient_after_one_wrong_letter():
    roster = Roster(build(500, 0) + [invent(random.Random(0), "Kowalczyk", "Maria", 70)])
    assert rank(Note("Maria", "Kowalczik", 70), roster, "exact", Weights()) == []
    assert rank(Note("Maria", "Kowalczik", 70), roster, "both", Weights())[0].person.last == "Kowalczyk"


def test_prompts_hold_the_answer_only_when_they_say_so():
    for p in patients("test")[:20]:
        assert p.last not in prompt_names(p, "other-names")
        assert p.last in prompt_names(p, "list") and len(prompt_names(p, "list")) == 20


def test_equal_stranger_cutoff_never_names_more_strangers_than_allowed():
    import numpy as np

    from p12_whisperlab.curve import cutoff_for, rates

    t = {"name": np.array(list("abcdefgh")), "here": np.array([True] * 4 + [False] * 4), "right": np.array([True] * 4 + [False] * 4),
         "score": np.array([0.9, 0.8, 0.7, 0.6, 0.85, 0.75, 0.75, 0.5])}
    assert rates(t, cutoff_for(t, 0.25)) == (0.5, 0.25)
    assert rates(t, cutoff_for(t, 0.5)) == (0.5, 0.25)       # two strangers tie at 0.75, so neither may pass
    assert rates(t, cutoff_for(t, 0.0)) == (0.25, 0.0)
    assert rates(t, cutoff_for(t, 1.0)) == (1.0, 1.0)
