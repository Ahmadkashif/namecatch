"""Long audio: half an hour of accented speech through Whisper, window by window or in a batch.

What it is: EdAcc test clips joined into one file. Sequential decoding starts
each 30 s window where the last one ended, and may show the model its own last
words. Batched decoding cuts the audio first and treats every piece alone.

Why it exists in a voice agent: a call is longer than 30 s. One bad window can
feed the next, so an error becomes a loop. This counts the loops, the errors
and how far the timestamps wander.
"""
from __future__ import annotations

import json
import re
import time

import numpy as np

from p12_whisperlab import CACHE_DIR, OUTPUT_DIR, SAMPLE_RATE_HZ
from p12_whisperlab.accents import load_set
from p12_whisperlab.asr import load, model_path, read_audio
from p12_whisperlab.console import heading, kv, print_table
from p12_whisperlab.stats import normalize, word_errors

MODES = ("sequential", "sequential-no-condition", "batched")
PAUSE_S = 0.5               # between clips
NOISE_LEVEL = 0.003         # the gap is faint noise, like an open line
LOOP_REPEATS = 4            # the same 1 to 6 words this many times in a row
BLOCK_S = 300


def joined(minutes: float, gap_s: float, gap_every_s: float) -> tuple[np.ndarray, list[tuple[float, float, str]]]:
    """(audio, [(start, end, text)]). Clips run speaker by speaker. A gap is a stretch where nobody talks."""
    from pathlib import Path

    noise, pieces, truth, at, next_gap = np.random.default_rng(0), [], [], 0.0, gap_every_s
    for clip in sorted(load_set("test"), key=lambda c: (c.speaker, c.path)):
        if at >= 60 * minutes:
            break
        audio = read_audio(Path(clip.path))
        truth.append((at, at + len(audio) / SAMPLE_RATE_HZ, clip.text))
        rest = PAUSE_S
        if gap_s and at > next_gap:
            rest, next_gap = gap_s, next_gap + gap_every_s
        quiet = NOISE_LEVEL * noise.standard_normal(int(rest * SAMPLE_RATE_HZ)).astype(np.float32)
        pieces += [audio, quiet]
        at += (len(audio) + len(quiet)) / SAMPLE_RATE_HZ
    return np.concatenate(pieces), truth


# [S19] the two ways to get past 30 seconds
def decode(audio: np.ndarray, mode: str, model: str) -> list[dict]:
    options = {"language": "en", "beam_size": 5, "temperature": 0.0}
    engine = load(model)
    if mode == "batched":
        from faster_whisper import BatchedInferencePipeline

        found = BatchedInferencePipeline(engine).transcribe(audio, batch_size=4, without_timestamps=False, **options)[0]
    else:
        found = engine.transcribe(audio, condition_on_previous_text=mode == "sequential", **options)[0]
    return [{"start": s.start, "end": s.end, "text": s.text.strip(), "compression": s.compression_ratio} for s in found]


def loops(text: str, spoken: str = "") -> list[str]:
    """Phrases written LOOP_REPEATS times or more in a row, unless the speaker really did repeat them."""
    pattern = r"\b((?:[\w']+ ){0,5}[\w']+)(?: \1){" + str(LOOP_REPEATS - 1) + r",}\b"
    real = {m.group(1) for m in re.finditer(pattern, normalize(spoken))}
    return [m.group(0) for m in re.finditer(pattern, normalize(text)) if m.group(1) not in real]


def timed_words(spans: list[tuple[float, float, str]]) -> list[tuple[str, float]]:
    """Every word with a time, spread evenly over its sentence."""
    out = []
    for start, end, text in spans:
        words = normalize(text).split()
        out += [(w, start + (end - start) * (i + 0.5) / len(words)) for i, w in enumerate(words)]
    return out


def compare(truth: list[tuple[float, float, str]], heard: list[tuple[float, float, str]]) -> dict:
    """WER, and for each 5-minute block its errors and the middle timestamp error."""
    import jiwer

    real, got = timed_words(truth), timed_words(heard)
    result = jiwer.process_words(" ".join(w for w, _ in real), " ".join(w for w, _ in got))
    blocks = [{"errors": 0, "words": 0, "shift": []} for _ in range(int(truth[-1][1] // BLOCK_S) + 1)]
    for _, when in real:
        blocks[int(when // BLOCK_S)]["words"] += 1
    for part in result.alignments[0]:
        anchor = min(part.ref_start_idx, len(real) - 1)
        block = blocks[int(real[anchor][1] // BLOCK_S)]
        if part.type == "equal":
            block["shift"] += [got[part.hyp_start_idx + i][1] - real[part.ref_start_idx + i][1]
                               for i in range(part.ref_end_idx - part.ref_start_idx)]
        else:
            block["errors"] += max(part.ref_end_idx - part.ref_start_idx, part.hyp_end_idx - part.hyp_start_idx)
    return {"wer": 100 * result.wer, "deleted": result.deletions, "inserted": result.insertions,
            "swapped": result.substitutions,
            "blocks": [{"wer": 100 * b["errors"] / max(b["words"], 1),
                        "shift": float(np.median(b["shift"])) if b["shift"] else None} for b in blocks]}


def run_longform(args) -> None:
    audio, truth = joined(args.minutes, args.gap_seconds, args.gap_every)
    minutes = len(audio) / SAMPLE_RATE_HZ / 60
    tag = f"{args.mode}_{args.model}_{args.minutes:g}m_gap{args.gap_seconds:g}"
    saved = CACHE_DIR / "longform" / f"{tag}.json"
    if not saved.exists():
        model_path(args.model)
        began = time.monotonic()
        found = decode(audio, args.mode, args.model)
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_text(json.dumps({"seconds": time.monotonic() - began, "segments": found}))
    segments = json.loads(saved.read_text())["segments"]
    result = compare(truth, [(s["start"], s["end"], s["text"]) for s in segments])
    looped = loops(" ".join(s["text"] for s in segments), " ".join(text for *_, text in truth))
    report(args, minutes, result, looped, truth, segments)
    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / f"longform_{tag}.json").write_text(json.dumps(
        {**result, "minutes": minutes, "loops": len(looped), "invented": len(in_gaps(truth, segments))}, indent=1) + "\n")


def in_gaps(truth: list[tuple[float, float, str]], segments: list[dict]) -> list[dict]:
    """Segments that sit wholly in a long stretch where nobody speaks."""
    holes = [(a[1], b[0]) for a, b in zip(truth, truth[1:]) if b[0] - a[1] > 5]
    return [s for s in segments if any(low < s["start"] and s["end"] < high for low, high in holes)]


def report(args, minutes, result, looped, truth, segments) -> None:
    heading(f"{minutes:.0f} minutes joined, {args.mode}, {args.model}, gaps of {args.gap_seconds:g} s")
    kv("WER", result["wer"], "%")
    kv("words deleted / inserted / swapped", f"{result['deleted']} / {result['inserted']} / {result['swapped']}")
    kv("loops found", len(looped))
    for loop in looped[:5]:
        print("   ", loop[:110])
    kv("lines written while nobody spoke", len(in_gaps(truth, segments)))
    print_table(["minutes", "WER %", "middle timestamp error, s"],
                [(f"{5 * i} to {5 * i + 5}", b["wer"], "-" if b["shift"] is None else b["shift"])
                 for i, b in enumerate(result["blocks"])])
