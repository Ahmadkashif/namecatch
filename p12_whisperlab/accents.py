"""EdAcc: accented conversations, cut into fair training and test sets, and Whisper scored on them.

What it is: EdAcc's validation speakers train the model, less a tenth of them
held out to pick the best step. EdAcc's test speakers only ever test it.

Why it exists in a voice agent: if a speaker is in both sets, the model can
learn the person and not the accent. WER then looks better than it is.
"""
from __future__ import annotations

import io
import json
import random
import re
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from p12_whisperlab import CACHE_DIR, DATA_DIR, SAMPLE_RATE_HZ, STORE_DIR
from p12_whisperlab.console import heading, kv, print_table
from p12_whisperlab.fetch import P13_EDACC

SPLIT_SEED = 12
MIN_S, MAX_S, MIN_WORDS = 1.0, 30.0, 3
HELD_OUT_SHARE = 0.10           # of the training speakers
TEST_CLIPS_PER_SPEAKER = 25
TRAIN_CLIPS, DEV_CLIPS, LIBRI_CLIPS, LEAK_CLIPS = 1_700, 120, 200, 200
TAGGED = re.compile(r"[<>\[\]()]")      # laughter, overlap, foreign words: left out
SET_DIR = CACHE_DIR / "edacc"
# Whisper's own rule against loops: text that zips too well is decoded again, each time with more chance in it.
RETRY = {"temperature": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], "compression_ratio_threshold": 2.4, "log_prob_threshold": None}


@dataclass(frozen=True)
class Clip:
    path: str
    text: str
    speaker: str
    accent: str
    seconds: float


def slices(split: str) -> list[Path]:
    """The parquet slices of one official EdAcc split."""
    if split == "train":
        return sorted((STORE_DIR / "edacc-train").glob("*.parquet"))
    return sorted((STORE_DIR / "edacc-test").glob("*.parquet")) + sorted(P13_EDACC.glob("part-*.parquet"))


def usable(text: str) -> bool:
    return not TAGGED.search(text) and len(text.split()) >= MIN_WORDS


def rows(split: str):
    """(slice name, row number, row) for every plain sentence. Text only, so it is quick."""
    import pyarrow.parquet as parquet

    for path in slices(split):
        for number, row in enumerate(parquet.read_table(path, columns=["speaker", "accent", "text"]).to_pylist()):
            if usable(row["text"]):
                yield path, number, row


# [S14] whole speakers move together, never single clips
def choose(split: str, seed: int = SPLIT_SEED) -> dict[str, list[tuple]]:
    """{'train': [...], 'dev': [...], 'leak': [...]} or {'test': [...]}, picked before any score exists."""
    by_speaker = defaultdict(list)
    for path, number, row in rows("test" if split == "test" else "train"):
        by_speaker[row["speaker"]].append((path, number, row))
    rng, speakers = random.Random(seed), sorted(by_speaker)
    if split == "test":
        return {"test": [c for s in speakers
                         for c in rng.sample(by_speaker[s], min(TEST_CLIPS_PER_SPEAKER, len(by_speaker[s])))]}
    held = set(rng.sample(speakers, max(1, round(HELD_OUT_SHARE * len(speakers)))))
    train = [c for s in speakers if s not in held for c in by_speaker[s]]
    dev = [c for s in speakers if s in held for c in by_speaker[s]]
    rng.shuffle(train)
    # "leak" holds new clips of speakers the model trained on. Only the speaker-leak fault uses it.
    return {"train": train[:TRAIN_CLIPS], "leak": train[TRAIN_CLIPS:TRAIN_CLIPS + LEAK_CLIPS],
            "dev": rng.sample(dev, min(DEV_CLIPS, len(dev)))}


def decode(data: bytes) -> np.ndarray:
    """EdAcc is 32 kHz. Whisper hears 16 kHz."""
    import soundfile
    from scipy.signal import resample_poly

    audio, rate = soundfile.read(io.BytesIO(data), dtype="float32", always_2d=True)
    return resample_poly(audio.mean(1), SAMPLE_RATE_HZ, rate).astype(np.float32)


def prepare(split: str) -> None:
    """Writes 16 kHz clips and a manifest for each set, once."""
    import pyarrow.parquet as parquet
    import soundfile

    for name, chosen in choose(split).items():
        folder, clips = SET_DIR / name, []
        folder.mkdir(parents=True, exist_ok=True)
        by_slice = defaultdict(list)
        for path, number, row in chosen:
            by_slice[path].append((number, row))
        for path, wanted in by_slice.items():
            audio = parquet.read_table(path, columns=["audio"])["audio"]
            for number, row in sorted(wanted, key=lambda w: w[0]):
                samples = decode(audio[number].as_py()["bytes"])
                seconds = len(samples) / SAMPLE_RATE_HZ
                if MIN_S <= seconds <= MAX_S:
                    target = folder / f"{path.stem}-{number:03d}.wav"
                    soundfile.write(target, samples, SAMPLE_RATE_HZ)
                    clips.append(Clip(target.name, row["text"], row["speaker"], row["accent"], seconds))
        random.Random(SPLIT_SEED).shuffle(clips)
        (folder / "manifest.json").write_text(json.dumps([asdict(c) for c in clips]))


def load_set(name: str) -> list[Clip]:
    """train, dev, test, leak or librispeech."""
    if name == "librispeech":
        return librispeech()
    manifest = SET_DIR / name / "manifest.json"
    if not manifest.exists():
        raise SystemExit("EdAcc sets are missing. Run: ./vl -m p12_whisperlab accents --prepare")
    return [Clip(**{**c, "path": str(manifest.parent / c["path"])}) for c in json.loads(manifest.read_text())]


def librispeech(count: int = LIBRI_CLIPS) -> list[Clip]:
    """Read speech the model already does well on: the check for forgetting. Spread over all speakers."""
    import soundfile

    lines = [(t.parent, *line.split(" ", 1)) for t in sorted((DATA_DIR / "LibriSpeech/test-clean").rglob("*.trans.txt"))
             for line in t.read_text().splitlines()]
    out = []
    for folder, name, text in random.Random(SPLIT_SEED).sample(lines, count):
        path = folder / f"{name}.flac"
        out.append(Clip(str(path), text, name.split("-")[0], "read speech", soundfile.info(path).duration))
    return out


def transcripts(name: str, model: str, stop_at: float = float("inf"), retry: bool = False) -> list[str]:
    """Text for each clip. With `retry`, a looping clip is decoded again with some chance added, as Whisper does by itself."""
    from p12_whisperlab.asr import transcribe

    out = []
    for clip in load_set(name):
        if time.monotonic() > stop_at:
            raise TimeoutError
        answer = transcribe(Path(clip.path), model)
        if retry and any(s["compression"] > RETRY["compression_ratio_threshold"] for s in answer["segments"]):
            answer = transcribe(Path(clip.path), model, **RETRY)
        out.append(answer["text"])
    return out


def score(name: str, model: str, stop_at: float = float("inf"), retry: bool = False) -> list[tuple[Clip, int, int]]:
    """(clip, errors, words) for each clip."""
    from p12_whisperlab.stats import word_errors

    return [(c, *word_errors(c.text, heard)) for c, heard in zip(load_set(name), transcripts(name, model, stop_at, retry))]


def wer(scored: list[tuple[Clip, int, int]]) -> tuple[float, float, float]:
    """WER in percent with a 95% interval over speakers."""
    from p12_whisperlab.stats import interval

    value = interval([e for _, e, _ in scored], [c.speaker for c, _, _ in scored], [w for _, _, w in scored])
    return tuple(100 * v for v in value)


def run_accents(args) -> None:
    from p12_whisperlab.finetune import named_model

    if args.prepare:
        for split in ("train", "test"):
            prepare(split)
        describe()
        return
    stop_at, scored = time.monotonic() + args.max_seconds, {}
    try:
        for weights in args.weights:
            scored[weights] = score(args.set, named_model(weights), stop_at, args.retry_loops)
    except TimeoutError:
        print("Time limit reached. Run the same command again to carry on.")
        raise SystemExit(3)
    heading(f"WER on {args.set}, %, same clips and same normalizer" + (", loops decoded again" if args.retry_loops else ""))
    print_table(["model", "clips", "speakers", "words", "WER %", "low", "high"],
                [(w, len(s), len({c.speaker for c, _, _ in s}), sum(n for *_, n in s), *wer(s)) for w, s in scored.items()])
    first = args.weights[0]
    for other in args.weights[1:]:
        kv(f"{other} against {first}, relative change", 100 * (wer(scored[other])[0] / wer(scored[first])[0] - 1), "%")
    show_loops(args, scored)
    if args.set != "librispeech":
        heading("By accent. Few speakers each, so no claim about any one accent")
        accents = sorted({c.accent for c, _, _ in scored[first]})
        print_table(["accent", "speakers", "clips", "words", *(f"{w} WER %" for w in args.weights)],
                    [accent_row(a, scored) for a in accents])


# [S22] average errors hide a few clips where the model got stuck
def show_loops(args, scored: dict) -> None:
    from p12_whisperlab.finetune import named_model
    from p12_whisperlab.longform import loops

    stuck = {w: [bool(loops(text, clip.text)) for text, clip in
                 zip(transcripts(args.set, named_model(w), retry=args.retry_loops), load_set(args.set))] for w in scored}
    calm = [not any(flags) for flags in zip(*stuck.values())]
    heading(f"Loops, and the {sum(calm)} clips where no model looped")
    print_table(["model", "clips with a loop", "errors in them", "all errors", "WER % without loops", "low", "high"],
                [(w, sum(stuck[w]), sum(e for (_, e, _), bad in zip(s, stuck[w]) if bad), sum(e for _, e, _ in s),
                  *wer([x for x, ok in zip(s, calm) if ok])) for w, s in scored.items()])


def accent_row(accent: str, scored: dict) -> tuple:
    mine = {w: [s for s in found if s[0].accent == accent] for w, found in scored.items()}
    one = next(iter(mine.values()))
    return (accent, len({c.speaker for c, _, _ in one}), len(one), sum(n for *_, n in one),
            *(100 * sum(e for _, e, _ in s) / max(sum(n for *_, n in s), 1) for s in mine.values()))


def describe() -> None:
    sets = {n: load_set(n) for n in ("train", "dev", "test")}
    heading("EdAcc sets: plain sentences of three words or more")
    print_table(["set", "clips", "speakers", "accents", "minutes"],
                [(n, len(c), len({x.speaker for x in c}), len({x.accent for x in c}), sum(x.seconds for x in c) / 60)
                 for n, c in sets.items()])
    speakers = {n: {x.speaker for x in c} for n, c in sets.items()}
    kv("speakers in both train and test", len((speakers["train"] | speakers["dev"]) & speakers["test"]))
    kv("speakers in both train and dev", len(speakers["train"] & speakers["dev"]))
