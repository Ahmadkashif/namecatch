"""Live demo: a crew note with a name spelled by ear, and the five people it could be.

    ./vl -m p12_whisperlab demo                       pause after each step, play audio
    ./vl -m p12_whisperlab demo --no-pause --no-play  print everything in one go

Why it exists in a voice agent: a match rate is one number. This shows one
patient getting lost to a strict lookup, found again by sound, and one who
isn't there at all. The names come from the tuning set, never from the test.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys

import numpy as np

from p12_whisperlab import OUTPUT_DIR
from p12_whisperlab.console import kv, print_table, short_path
from p12_whisperlab.distance import edit_distance
from p12_whisperlab.match import Roster, rank, with_floor
from p12_whisperlab.match_bench import percent, saved_weights, show
from p12_whisperlab.namelab import Patient, hear, patients
from p12_whisperlab.phonetic import codes
from p12_whisperlab.roster import build, invent
from p12_whisperlab.speak import note_clip
from p12_whisperlab.spelling import Note

TOTAL_STEPS = 7
ROSTER_SIZE = 10_000
QUIET_S = 12


class Stepper:
    """Prints a banner per step, plays files, waits for Enter."""

    def __init__(self, pause: bool, play_audio: bool) -> None:
        self.pause = pause and sys.stdin.isatty()
        self.play_audio = play_audio and shutil.which("aplay") is not None
        self.number = 0

    def start(self, title: str, what: str) -> None:
        self.number += 1
        print("\n" + "=" * 78 + f"\n STEP {self.number} of {TOTAL_STEPS}  {title}\n" + "=" * 78 + f"\n{what}\n")

    def listen(self, label: str, path) -> None:
        print(f"  audio: {label}   ({short_path(path)})")
        if self.play_audio:
            subprocess.run(["aplay", "-q", str(path)], check=False)

    def wait(self) -> None:
        if self.pause:
            input("\n  press Enter for the next step ")


def find(note: Note, roster: Roster, method: str) -> None:
    """Prints the top five and the answer the matcher would give."""
    w = saved_weights(method)
    found = rank(note, roster, method, with_floor(w, 0.0))
    if found:
        show(found)
    sure = bool(found) and found[0].score >= w.min_score
    kv("cutoff", w.min_score)
    kv("answer", f"{found[0].person.first} {found[0].person.last}, {found[0].person.member_id}" if sure else "no safe match")


def step_hear(step: Stepper, patient: Patient) -> Note:
    step.start("The crew note", "A synthetic voice reads the note. Whisper base.en writes it down.")
    clip = note_clip(patient.first, patient.last, patient.guess, "whole", patient.voices[0])
    step.listen("crew note", clip)
    heard = hear(patient, patient.voices[0], "whole", "none")
    kv("what Whisper wrote", heard.text)
    kv("read as", f"first '{heard.note.first}', last '{heard.note.last}', about {heard.note.age}")
    kv("the real patient (invented)", f"{patient.first} {patient.last}, age {patient.age}")
    step.wait()
    return heard.note


def step_match(step: Stepper, patient: Patient, note: Note, roster: Roster) -> None:
    step.start("A strict lookup", f"Search {len(roster.people):,} invented members for that exact surname.")
    find(note, roster, "exact")
    step.wait()
    step.start("Forgive the spelling", "Same note, same roster. Now compare sounds and letters, and use the age.")
    kv(f"codes for {note.last} (heard)", "/".join(codes(note.last)))
    kv(f"codes for {patient.last} (real)", "/".join(codes(patient.last)))
    kv("letters apart", edit_distance(note.last.lower(), patient.last.lower()))
    find(note, roster, "both")
    step.wait()


def step_spelled(step: Stepper, patient: Patient) -> None:
    step.start("Spell it, or give a prompt", "The same patient, said two other ways.")
    step.listen("spelled", note_clip(patient.first, patient.last, patient.guess, "spelled", patient.voices[0]))
    rows = []
    for style, prompt in (("whole", "none"), ("whole", "other-names"), ("whole", "list"), ("spelled", "none")):
        heard = hear(patient, patient.voices[0], style, prompt)
        rows.append((style, prompt, heard.note.last, heard.text[:90]))
    print_table(["said", "prompt", "surname read", "what Whisper wrote"], rows)
    print("  The 'list' prompt holds the right name among 20. 'other-names' holds 20 wrong ones.")
    step.wait()


def step_missing(step: Stepper, note: Note, strangers: Roster) -> None:
    step.start("A patient who isn't there", "The same note, on a roster without that patient. Naming anyone here is a mistake.")
    find(note, strangers, "both")
    step.wait()


def step_silence(step: Stepper) -> None:
    from p12_whisperlab.asr import transcribe
    from p12_whisperlab.hallucinate import RAW, has_speech

    step.start("Nobody is talking", f"Whisper on {QUIET_S} seconds of pure silence, and a voice detector in front of it.")
    silence = np.zeros(QUIET_S * 16_000, dtype=np.float32)
    kv("Whisper without a gate", repr(transcribe(silence, "base.en", **RAW)["text"]))
    kv("Silero VAD hears speech", "yes" if has_speech(silence) else "no, so Whisper is never called")
    step.wait()


def step_table(step: Stepper) -> None:
    step.start("The whole test", "99 test surnames, two voices each, five rosters of 10,000. Saved results.")
    path = OUTPUT_DIR / f"match_heard_whole_none_test_{ROSTER_SIZE}.json"
    if not path.exists():
        print("  No saved results yet. Run: ./vl -m p12_whisperlab match-bench")
        return
    scores = json.loads(path.read_text())["scores"]
    print_table(["method", "top-1 %", "top-5 %", "missing: named a stranger %"],
                [(m, percent(s["top1"]), percent(s["top5"]), percent(s["stranger"])) for m, s in scores.items()])
    print("\n  What this does not prove: the roster is invented, the voices are synthetic and read names by")
    print("  English spelling rules, and nobody has shown that crews dictate names. It is a guess from notes.")


def run_demo(args) -> None:
    step = Stepper(not args.no_pause, not args.no_play)
    patient = next((p for p in patients("dev") if p.last.lower() == args.note.lower()), None)
    if patient is None:
        raise SystemExit("--note takes a tuning surname: " + ", ".join(p.last for p in patients("dev")))
    people = build(ROSTER_SIZE, args.seed)
    here = Roster(people + [invent(seeded(args.seed), patient.last, patient.first, patient.age)])
    note = step_hear(step, patient)
    step_match(step, patient, note, here)
    step_spelled(step, patient)
    step_missing(step, note, Roster(people))
    step_silence(step)
    step_table(step)


def seeded(seed: int):
    import random

    return random.Random(f"demo-{seed}")
