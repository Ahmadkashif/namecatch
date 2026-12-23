"""The name lab: what Whisper writes when it hears a name, whole or spelled, with and without a prompt.

What it is: every test surname gets an invented patient, two voices and a few
prompts. The heard notes feed the matcher, so its misspellings are Whisper's
own and not ones we made up.

Why it exists in a voice agent: a prompt is the usual first fix for names. This
measures how much it helps, and how often it puts the wrong name in.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass

from p12_whisperlab.asr import transcribe
from p12_whisperlab.console import heading, kv, print_table
from p12_whisperlab.names import BANDS, IRREGULAR, census, surnames
from p12_whisperlab.roster import OLDEST, YOUNGEST, first_name
from p12_whisperlab.speak import DEV_VOICES, TEST_VOICES, note_clip
from p12_whisperlab.spelling import Note, read_note
from p12_whisperlab.stats import interval

CREW_AGE_ERROR_YEARS = 6        # our assumption for how far off a crew's guess is
AGE_STEP_YEARS = 5
LIST_SIZE = 20


@dataclass(frozen=True)
class Patient:
    first: str
    last: str
    band: str
    age: int            # the true age
    guess: int          # what the crew says
    voices: tuple[str, str]


@dataclass(frozen=True)
class Heard:
    patient: Patient
    voice: str
    text: str
    note: Note
    prompt_names: tuple[str, ...]


def patients(split: str) -> list[Patient]:
    """One invented patient per surname. Fixed by seed, so they never depend on a result."""
    out = []
    for number, (last, band) in enumerate(surnames(split).items()):
        rng = random.Random(f"patient-{split}-{last}")
        age = rng.randint(YOUNGEST, OLDEST)
        guess = AGE_STEP_YEARS * round(rng.gauss(age, CREW_AGE_ERROR_YEARS) / AGE_STEP_YEARS)
        voices = DEV_VOICES if split == "dev" else (TEST_VOICES[number % 4], TEST_VOICES[(number + 1 + number // 4 % 3) % 4])
        out.append(Patient(first_name(rng), last, band, age, min(max(guess, 20), OLDEST), voices))
    return out


# [S6] the prompt: surnames for style only, or a run sheet that holds the answer
def prompt_names(patient: Patient, prompt: str, size: int = LIST_SIZE) -> tuple[str, ...]:
    if prompt == "none":
        return ()
    if prompt == "right-name":
        return (patient.last,)
    rng = random.Random(f"prompt-{patient.last}")
    tested = {*surnames("dev"), *surnames("test"), *IRREGULAR}
    listed = census("all.last").names[:BANDS["rare"][1]]
    others = [n for n in rng.sample(listed, 2 * size) if n not in tested][:size]
    if prompt == "list":
        others[rng.randrange(size)] = patient.last
    return tuple(others)


def hear(patient: Patient, voice: str, style: str, prompt: str, model: str = "base.en", size: int = LIST_SIZE) -> Heard:
    names = prompt_names(patient, prompt, size)
    options = {"initial_prompt": "Patients: " + ", ".join(names) + "."} if names else {}
    clip = note_clip(patient.first, patient.last, patient.guess, style, voice)
    text = transcribe(clip, model, **options)["text"]
    return Heard(patient, voice, text, read_note(text), names)


def hear_all(split: str, style: str, prompt: str, model: str = "base.en", size: int = LIST_SIZE,
             stop_at: float = float("inf")) -> list[Heard]:
    out = []
    for patient in patients(split):
        for voice in patient.voices:
            if time.monotonic() > stop_at:
                raise TimeoutError
            out.append(hear(patient, voice, style, prompt, model, size))
    return out


def same(a: str, b: str) -> bool:
    return a.lower() == b.lower()


def summary(heard: list[Heard]) -> dict:
    groups = [h.patient.last for h in heard]
    right = [same(h.note.last, h.patient.last) for h in heard]
    pulled = [any(same(h.note.last, n) and not same(n, h.patient.last) for n in h.prompt_names) for h in heard]
    return {"clips": len(heard), "surname": interval(right, groups),
            "first": sum(same(h.note.first, h.patient.first) for h in heard) / len(heard),
            "age": sum(h.note.age == h.patient.guess for h in heard) / len(heard),
            "pulled": sum(pulled) / len(heard)}


def run_namelab(args) -> None:
    stop_at, rows, samples = time.monotonic() + args.max_seconds, [], []
    try:
        for style in args.style:
            for prompt in args.prompt:
                heard = hear_all(args.split, style, prompt, args.model, args.list_size, stop_at)
                s = summary(heard)
                rows.append((style, prompt, s["clips"], *(100 * v for v in s["surname"]), 100 * s["first"],
                             100 * s["age"], 100 * s["pulled"]))
                if prompt == args.prompt[0]:
                    samples += [(style, h.patient.last, h.text) for h in heard[::max(1, len(heard) // 6)]]
    except TimeoutError:
        print("Time limit reached. Run the same command again to carry on.")
        raise SystemExit(3)
    heading(f"What Whisper {args.model} wrote, {args.split} names, synthetic voices")
    print_table(["said", "prompt", "clips", "surname right %", "low", "high", "first name right %", "age right %",
                 "wrong name from prompt %"], rows)
    heading("Examples, first prompt")
    print_table(["said", "real surname", "heard"], samples)
    kv("surname right", "every letter the same; low and high are a 95% interval over surnames")
