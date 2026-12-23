"""The acceptance criteria from PLAN.md, checked against the saved runs in outputs/.

A missed threshold is a strict xfail with the measured reason, never a softer threshold.
A test is skipped only while its run has not been saved yet.
"""
from __future__ import annotations

import json
import re

import pytest

from p12_whisperlab import OUTPUT_DIR

SIZE = 10_000


def match_result(split: str, style: str = "whole") -> dict:
    path = OUTPUT_DIR / f"match_heard_{style}_none_{split}_{SIZE}.json"
    if not path.exists():
        pytest.skip(f"{path.name} is not saved yet")
    return json.loads(path.read_text())


def output(name: str) -> str:
    path = OUTPUT_DIR / f"{name}.txt"
    if not path.exists():
        pytest.skip(f"{path.name} is not saved yet")
    return path.read_text()


def row(name: str, starts: str) -> list[str]:
    """The cells of the first printed table row that starts with these words."""
    line = next(line for line in output(name).splitlines() if line.strip().startswith(starts))
    return re.split(r"\s{2,}", line.strip())


def test_the_headline_table_has_all_four_methods():
    scores = match_result("test")["scores"]
    assert set(scores) == {"exact", "edit", "phonetic", "both"}
    assert all(s["present"] == 4 * s["absent"] for s in scores.values())


def test_forgiving_match_beats_exact_lookup_on_top5():
    scores = match_result("test")["scores"]
    assert scores["both"]["top5"][1] > scores["exact"]["top5"][2]


@pytest.mark.xfail(strict=True, reason="Measured 0.8 points, 95% interval 0.0 to 1.8: not above zero. Edit distance alone "
                                       "already puts 97.7% in the top 5. The gain is in first place, tested below.")
def test_phonetics_earns_its_place_beside_edit_distance_on_top5():
    assert match_result("test")["gains"]["both minus edit, top-5"][1] > 0


def test_phonetics_puts_the_right_patient_first_more_often():
    assert match_result("test")["gains"]["both minus edit, top-1"][1] > 0


@pytest.mark.xfail(strict=True, reason="Measured 11.1%, 95% interval 5.5 to 17.7. The cutoff was set for 10% on the tuning names, "
                                       "and is frozen. Strangers with the same first name and age cause most of them.")
def test_missing_patients_get_a_stranger_at_most_one_time_in_ten():
    assert match_result("test")["scores"]["both"]["stranger"][0] <= 0.10


@pytest.mark.xfail(strict=True, reason="Measured 26.8% against 26.2% before tuning. The tuned model loops on 11 of 461 clips. On the "
                                       "clips where no model loops it is 11% better, which would still miss 15%.")
def test_tuning_cuts_accented_wer_by_15_percent():
    base, tuned = (float(row("accents", w)[4]) for w in ("base", "top"))
    assert tuned <= 0.85 * base


def test_tuning_costs_at_most_one_point_on_read_speech():
    base, tuned = (float(row("librispeech", w)[4]) for w in ("base", "top"))
    assert tuned - base <= 1.0


def test_gates_cut_made_up_text_by_half():
    assert float(row("hallucinate", "all")[4]) >= 50


def test_a_long_recording_shows_a_loop_or_drift():
    names = ("longform_sequential", "longform_no_condition", "longform_batched")
    found = [int(row(n, k)[-1]) for n in names for k in ("loops found", "lines written while nobody spoke")]
    assert max(found) >= 1


def last_numbers(name: str, *labels: str) -> list[float]:
    """The first number after each label in a saved run."""
    return [float(re.search(re.escape(label) + r"\s+(\d+\.?\d*)", output(name)).group(1)) for label in labels]


def test_fault_right_name_in_prompt_looks_better():
    plain, told = last_numbers("break_right_name", "right without a prompt", "right with the answer in the prompt")
    assert told > plain


def test_fault_exact_only_loses_patients():
    exact, both = last_numbers("break_exact_only", "patient in the top 5, method exact", "patient in the top 5, method both")
    assert exact < both - 20


def test_fault_no_cutoff_always_names_a_stranger():
    tuned, none = last_numbers("break_no_floor", "missing patients given a stranger, tuned cutoff",
                               "missing patients given a stranger, no cutoff")
    assert none == 100 and tuned < 20


def test_fault_no_vad_writes_words_nobody_said():
    lines = [line for line in output("break_no_vad").splitlines() if line.rstrip().endswith("speech")]
    assert any("(nothing)" not in line and line.rstrip().endswith("no speech") for line in lines)


def test_fault_leaky_speakers_look_better():
    fair, leaky = (float(row("break_speaker_leak", name)[-1]) for name in ("new speakers", "speakers it trained on"))
    assert leaky < fair
