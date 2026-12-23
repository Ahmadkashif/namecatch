"""Break it: five mistakes that make a name matcher or a speech test look better, or worse, than it is.

Why it exists in a voice agent: each of these has a quiet symptom. Seeing it
once on purpose makes it easier to spot in a real system.
"""
from __future__ import annotations

import numpy as np

from p12_whisperlab.console import heading, kv, print_table

ROSTER_SIZE = 10_000
PROMPT_PATIENTS = 12


def right_name_in_prompt() -> None:
    from p12_whisperlab.namelab import hear, patients, same

    rows = []
    for p in [p for p in patients("dev") if p.band == "rare"][:PROMPT_PATIENTS]:
        plain, told = (hear(p, p.voices[0], "whole", prompt).note.last for prompt in ("none", "right-name"))
        rows.append((p.last, plain, told, same(plain, p.last), same(told, p.last)))
    print_table(["real surname", "no prompt", "answer in the prompt"], [r[:3] for r in rows])
    kv("right without a prompt", f"{sum(r[3] for r in rows)} of {len(rows)}")
    kv("right with the answer in the prompt", f"{sum(r[4] for r in rows)} of {len(rows)}")
    print("Guard: never build a test prompt from the answers. If you know the name already, you don't need to hear it.")


def exact_only() -> None:
    from p12_whisperlab.match_bench import outcomes, percent, score

    for method in ("exact", "both"):
        kv(f"patient in the top 5, method {method}", percent(score(outcomes("dev", method, ROSTER_SIZE))["top5"]), "%")
    print("Guard: a strict lookup may only confirm a match. It must never decide that a patient has no insurance.")


def no_floor() -> None:
    from p12_whisperlab.match import with_floor
    from p12_whisperlab.match_bench import outcomes, percent, saved_weights, score

    w = saved_weights("both")
    for label, weights in (("tuned cutoff", w), ("no cutoff", with_floor(w, 0.0))):
        kv(f"missing patients given a stranger, {label}",
           percent(score(outcomes("dev", "both", ROSTER_SIZE, weights=weights))["stranger"]), "%")
    print("Guard: a cutoff set on names with known answers, and a person who checks anything below it.")


def no_vad() -> None:
    from p12_whisperlab.asr import transcribe
    from p12_whisperlab.hallucinate import RAW, has_speech, sounds

    rows = []
    for sound in sounds(0, ("silence", "generated"))[24:36]:
        text = transcribe(sound.audio, "base.en", **RAW)["text"]
        rows.append((sound.name, f"{len(sound.audio) / 16_000:.1f}", text[:60] or "(nothing)", "speech" if has_speech(sound.audio) else "no speech"))
    print_table(["sound", "seconds", "Whisper without a gate", "Silero VAD says"], rows)
    print("Guard: ask a voice detector first, and don't call Whisper when nobody is talking.")


def speaker_leak() -> None:
    from p12_whisperlab.accents import load_set, score, wer
    from p12_whisperlab.finetune import named_model

    train = {c.speaker for c in load_set("train")}
    rows = []
    for label, name in (("new speakers (fair)", "test"), ("speakers it trained on (leaky)", "leak")):
        before, after = (wer(score(name, named_model(w)))[0] for w in ("base", "top"))
        shared = len({c.speaker for c in load_set(name)} & train)
        rows.append((label, shared, before, after, 100 * (after / before - 1)))
    print_table(["test set", "speakers shared with training", "base WER %", "tuned WER %", "change %"], rows)
    print("Guard: split by speaker, never by clip, and print the overlap next to every score.")


FAULTS = {"right-name-in-prompt": right_name_in_prompt, "exact-only": exact_only, "no-floor": no_floor,
          "no-vad": no_vad, "speaker-leak": speaker_leak}


def run_break(args) -> None:
    np.random.seed(args.seed)
    for name in args.inject or FAULTS:
        heading(f"Fault: {name}")
        FAULTS[name]()
