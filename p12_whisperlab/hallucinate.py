"""The hallucination lab: what Whisper writes when nobody is talking, and four ways to stop it.

What it is: 300 clips without speech go through Whisper. Any words that come
back are made up. Then the same clips go through each gate. The list of usual
made-up lines is built on half of the clips and scored on the other half.

Why it exists in a voice agent: callers go quiet and trucks are loud. Text
from silence becomes a turn the caller never took. A gate also has a price, so
the words it removes from real speech are measured too.
"""
from __future__ import annotations

import random
import re
import time
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from p12_whisperlab import DATA_DIR, SAMPLE_RATE_HZ
from p12_whisperlab.asr import read_audio, transcribe
from p12_whisperlab.console import heading, kv, print_table
from p12_whisperlab.stats import interval, word_errors

GATES = ("none", "thresholds", "vad", "bag", "all")
SOURCES = {"demand": 120, "esc50": 100, "generated": 50, "silence": 30}
CLIP_S = 5
DEMAND_DIR = DATA_DIR / "p13_telephony/noise"
# The cafeteria recording is left out: it is full of real voices.
DEMAND_SCENES = {"OOFFICE": "office", "STRAFFIC": "traffic", "TCAR": "car"}
HUMAN_SOUNDS = {"crying_baby", "sneezing", "clapping", "breathing", "coughing", "footsteps", "laughing",
                "brushing_teeth", "snoring", "drinking_sipping"}
NO_SPEECH_LIMIT, LOGPROB_LIMIT = 0.6, -1.0      # Whisper's own defaults
BAG_SIZE = 20
RAW = {"no_speech_threshold": None, "log_prob_threshold": None, "compression_ratio_threshold": None}
SPEECH_CLIPS = 100


@dataclass(frozen=True)
class Sound:
    source: str
    name: str
    audio: np.ndarray
    half: int           # 0 builds the bag, 1 is scored


def demand_clips(rng: random.Random, count: int) -> list[tuple[str, np.ndarray]]:
    out = []
    for i in range(count):
        scene = list(DEMAND_SCENES)[i % len(DEMAND_SCENES)]
        recording = demand_scene(scene)
        start = rng.randrange(len(recording) - CLIP_S * SAMPLE_RATE_HZ)
        out.append((DEMAND_SCENES[scene], recording[start:start + CLIP_S * SAMPLE_RATE_HZ]))
    return out


@lru_cache(maxsize=None)
def demand_scene(scene: str) -> np.ndarray:
    return read_audio(next((DEMAND_DIR / f"{scene}_16k").rglob("ch01.wav")))


def esc50_clips(rng: random.Random, count: int) -> list[tuple[str, np.ndarray]]:
    import csv

    import soundfile
    from scipy.signal import resample_poly

    with (DATA_DIR / "esc50/meta/esc50.csv").open() as handle:
        listed = [r for r in csv.DictReader(handle) if r["category"] not in HUMAN_SOUNDS]
    out = []
    for row in rng.sample(listed, count):
        audio, rate = soundfile.read(DATA_DIR / "esc50/audio" / row["filename"], dtype="float32")
        out.append((row["category"], resample_poly(audio, SAMPLE_RATE_HZ, rate).astype(np.float32)))
    return out


def generated_clips(rng: random.Random, count: int) -> list[tuple[str, np.ndarray]]:
    """White noise, pink noise, mains hum and a line tone, at random levels."""
    noise, size = np.random.default_rng(rng.randrange(2**32)), CLIP_S * SAMPLE_RATE_HZ
    seconds, out = np.arange(size) / SAMPLE_RATE_HZ, []
    for i in range(count):
        kind = ("white noise", "pink noise", "hum", "tone")[i % 4]
        level = 10 ** (rng.uniform(-50, -15) / 20)
        if kind == "white noise":
            wave = noise.standard_normal(size)
        elif kind == "pink noise":
            spectrum = np.fft.rfft(noise.standard_normal(size))
            wave = np.fft.irfft(spectrum / np.sqrt(np.maximum(np.arange(len(spectrum)), 1)), size)
        elif kind == "hum":
            wave = sum(np.sin(2 * np.pi * 60 * n * seconds) / n for n in (1, 2, 3, 5))
        else:
            wave = np.sin(2 * np.pi * rng.choice((350, 440, 480, 620, 1000)) * seconds)
        out.append((kind, (level * wave / np.std(wave)).astype(np.float32).clip(-1, 1)))
    return out


def silence_clips(rng: random.Random, count: int) -> list[tuple[str, np.ndarray]]:
    """Digital zero of different lengths, 1 to 30 s."""
    return [("silence", np.zeros(int(rng.uniform(1, 30) * SAMPLE_RATE_HZ), dtype=np.float32)) for _ in range(count)]


def sounds(seed: int, only: tuple[str, ...] = tuple(SOURCES)) -> list[Sound]:
    makers = {"demand": demand_clips, "esc50": esc50_clips, "generated": generated_clips, "silence": silence_clips}
    out = []
    for source in only:
        made = makers[source](random.Random(f"{seed}-{source}"), SOURCES[source])
        halves = [i % 2 for i in range(len(made))]
        random.Random(f"half-{seed}-{source}").shuffle(halves)
        out += [Sound(source, name, audio, half) for (name, audio), half in zip(made, halves)]
    return out


def plain_words(text: str) -> str:
    return re.sub(r"[^a-z0-9' ]", "", text.lower()).strip()


@lru_cache(maxsize=1)
def _vad():
    from silero_vad import load_silero_vad

    return load_silero_vad(onnx=True)


def has_speech(audio: np.ndarray, threshold: float = 0.5) -> bool:
    """Silero VAD. It only decides whether Whisper is called at all."""
    import torch
    from silero_vad import get_speech_timestamps

    return bool(get_speech_timestamps(torch.from_numpy(audio), _vad(), threshold=threshold, sampling_rate=SAMPLE_RATE_HZ))


# [S18] each gate is one yes-or-no question about a transcript
def passes(answer: dict, audio: np.ndarray, gate: str, bag: set[str]) -> bool:
    quiet = any(s["no_speech"] > NO_SPEECH_LIMIT and s["logprob"] < LOGPROB_LIMIT for s in answer["segments"])
    if gate in ("thresholds", "all") and quiet:
        return False
    if gate in ("bag", "all") and plain_words(answer["text"]) in bag:
        return False
    return not (gate in ("vad", "all") and not has_speech(audio))


def build_bag(found: list[tuple[Sound, dict]], size: int = BAG_SIZE) -> Counter:
    """The most common made-up lines, from the first half of the clips only."""
    lines = Counter(plain_words(a["text"]) for s, a in found if s.half == 0 and plain_words(a["text"]))
    return Counter(dict(lines.most_common(size)))


def hear_sounds(seed: int, stop_at: float, model: str, only: tuple[str, ...]) -> list[tuple[Sound, dict]]:
    out = []
    for sound in sounds(seed, only):
        if time.monotonic() > stop_at:
            raise TimeoutError
        out.append((sound, transcribe(sound.audio, model, **RAW)))
    return out


def speech_cost(model: str, bag: set[str], stop_at: float) -> dict[str, tuple[float, float]]:
    """WER on real speech with each gate: (read, accented), in percent."""
    from p12_whisperlab.accents import load_set

    out = {g: [] for g in GATES}
    for name in ("librispeech", "test"):
        errors = dict.fromkeys(GATES, 0)
        words = 0
        for clip in load_set(name)[:SPEECH_CLIPS]:
            if time.monotonic() > stop_at:
                raise TimeoutError
            audio = speech_audio(clip.path)
            answer = transcribe(audio, model, **RAW)
            words += word_errors(clip.text, "")[1]
            for gate in GATES:
                errors[gate] += word_errors(clip.text, answer["text"] if passes(answer, audio, gate, bag) else "")[0]
        for gate in GATES:
            out[gate].append(100 * errors[gate] / words)
    return {g: tuple(v) for g, v in out.items()}


def speech_audio(path: str) -> np.ndarray:
    return read_audio(Path(path))


def rate(found: list[tuple[Sound, dict]], gate: str, bag: set[str]) -> tuple[float, float, float]:
    wrote = [bool(plain_words(a["text"])) and passes(a, s.audio, gate, bag) for s, a in found]
    return interval(wrote, range(len(wrote)))


def run_hallucinate(args) -> None:
    stop_at, only = time.monotonic() + args.max_seconds, tuple(args.source)
    try:
        found = hear_sounds(args.seed, stop_at, args.model, only)
        bag = build_bag(found)
        cost = speech_cost(args.model, set(bag), stop_at) if args.speech else {}
    except TimeoutError:
        print("Time limit reached. Run the same command again to carry on.")
        raise SystemExit(3)
    scored = [f for f in found if f[0].half == 1]
    heading(f"Text from {len(found)} clips without speech, Whisper {args.model}")
    print_table(["source", "clips", "clips with made-up text %"],
                [(s, sum(f[0].source == s for f in found), 100 * rate([f for f in found if f[0].source == s], "none", set())[0])
                 for s in only])
    heading(f"Each gate, scored on the {len(scored)} clips the bag never saw")
    start = rate(scored, "none", set())[0]
    rows = []
    for gate in GATES if args.gate == "every" else ("none", args.gate):
        value = rate(scored, gate, set(bag))
        rows.append((gate, *(100 * v for v in value), 100 * (1 - value[0] / start) if start else 0.0, *cost.get(gate, ("-", "-"))))
    print_table(["gate", "made-up text %", "low", "high", "cut %", "WER read %", "WER accented %"], rows)
    print_bag(found)


def print_bag(found: list[tuple[Sound, dict]]) -> None:
    """ESC-50 is non-commercial, so nothing it produced is printed. Only its rates are."""
    own = Counter(plain_words(a["text"]) for s, a in found if s.source != "esc50" and plain_words(a["text"]))
    heading(f"Our bag: the {BAG_SIZE} most common made-up lines, all sources but ESC-50")
    print_table(["times", "line"], [(n, line[:80]) for line, n in own.most_common(BAG_SIZE)])
    kv("different lines", len(own))
