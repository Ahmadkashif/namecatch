"""Rebuilds every saved output: runs each command and keeps exactly what it printed.

Why it exists in a voice agent: a deck is only as honest as the run behind it.
Each file in outputs/ starts with the command that made it.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys

from p12_whisperlab import OUTPUT_DIR, PROJECT_DIR
from p12_whisperlab.console import kv

RUNS = {
    "roster": "roster",
    "match_dev": "match-bench --split dev",
    "match_test": "match-bench",
    "curve": "curve",
    "match_irregular": "match-bench --split irregular",
    "match_irregular_rules": "match-bench --split irregular --style rules",
    "match_spelled": "match-bench --style spelled",
    "match_other_names": "match-bench --prompt other-names",
    "match_list": "match-bench --prompt list",
    "match_typed": "match-bench --source typed",
    "match_no_age": "match-bench --no-age",
    "match_no_first": "match-bench --no-first",
    "match_1000": "match-bench --size 1000",
    "match_50000": "match-bench --size 50000",
    "namelab_test": "namelab --split test",
    "namelab_irregular": "namelab --split irregular --style whole rules --prompt none",
    "sets": "accents --prepare",
    "accents": "accents --weights base top lora small.en",
    "accents_retry": "accents --weights base top lora small.en --retry-loops",
    "librispeech_retry": "accents --weights base top lora --set librispeech --retry-loops",
    "librispeech": "accents --weights base top lora --set librispeech",
    "hallucinate": "hallucinate --speech",
    "longform_sequential": "longform --mode sequential --gap-seconds 45",
    "longform_no_condition": "longform --mode sequential-no-condition --gap-seconds 45",
    "longform_batched": "longform --mode batched --gap-seconds 45",
    "longform_no_gaps": "longform --mode sequential",
    "speed": "speed",
    "stream": "stream --chunk-ms 500 1000 2000",
    "stream_repeat": "stream --chunk-ms 500",
    "stream_tiny": "stream --chunk-ms 500 1000 --model tiny.en",
    "break_right_name": "break --inject right-name-in-prompt",
    "break_exact_only": "break --inject exact-only",
    "break_no_floor": "break --inject no-floor",
    "break_no_vad": "break --inject no-vad",
    "break_speaker_leak": "break --inject speaker-leak",
    "plots": "plots",
    "demo": "demo --no-pause --no-play",
}
TIMED = ("speed", "stream", "stream_repeat", "stream_tiny")      # only worth running on a quiet machine
UNFINISHED = 3                                  # the exit code of a run that hit its time limit


def save(name: str) -> int:
    command = [sys.executable, "-W", "ignore", "-m", "p12_whisperlab", *RUNS[name].split()]
    while True:
        done = subprocess.run(command, cwd=PROJECT_DIR, env=os.environ, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True)
        if done.returncode != UNFINISHED:
            break
    if done.returncode == 0:
        text = f"$ ./vl -m p12_whisperlab {RUNS[name]}\n{done.stdout}"
        (OUTPUT_DIR / f"{name}.txt").write_text(text.replace(f"{PROJECT_DIR}/", ""))
    else:
        print(done.stdout[-1500:])
    kv(name, "saved" if done.returncode == 0 else f"FAILED, code {done.returncode}")
    return done.returncode


def run_all(args) -> None:
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))      # so that stopping this also stops the run it started
    OUTPUT_DIR.mkdir(exist_ok=True)
    names = args.only or [n for n in RUNS if args.timed or n not in TIMED]
    if any([save(name) for name in names]):
        raise SystemExit(1)
