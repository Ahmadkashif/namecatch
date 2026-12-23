"""Pseudo-streaming: Whisper run again and again on growing audio, showing only words it says twice.

What it is: LocalAgreement. Whisper can't stream, so the newest audio is added
to a buffer and the whole buffer is transcribed again. Words that come out the
same in two runs in a row are committed and never change.

Why it exists in a voice agent: the agent needs words while the caller is
still talking. The price is lag: a word waits for the next run, that run's
work, and one more run that agrees. It reads files only, never a microphone.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from p12_whisperlab import SAMPLE_RATE_HZ
from p12_whisperlab.accents import librispeech
from p12_whisperlab.asr import load, read_audio
from p12_whisperlab.console import heading, kv, print_table
from p12_whisperlab.stats import word_errors

MAX_BUFFER_S = 12.0         # past this, audio before the last committed word is dropped
JOIN_PAUSE_S = 0.6
DEFAULT_CLIPS = 6
TIME_SLACK_S = 0.1
LOOP_COMPRESSION = 2.4      # text that shrinks this much when zipped is a loop. Whisper's own default


@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float


@dataclass
class Agreement:
    """Commits the words that the last `needed` runs start with. A committed word never changes."""
    needed: int = 2
    recent: list[list[Word]] = field(default_factory=list)
    committed: list[Word] = field(default_factory=list)

    # [S21] the shared beginning of the last few guesses
    def add(self, words: list[Word]) -> list[Word]:
        done = self.committed[-1].end if self.committed else -1.0
        fresh = [w for w in words if w.end > done + TIME_SLACK_S and w.start > done - TIME_SLACK_S]
        self.recent = (self.recent + [fresh])[-self.needed:]
        if len(self.recent) < self.needed:
            return []
        agreed = []
        for guesses in zip(*self.recent):
            if len({key(g.text) for g in guesses}) > 1:
                break
            agreed.append(guesses[-1])
        self.committed += agreed
        self.recent = [r[len(agreed):] for r in self.recent]
        return agreed

    def finish(self) -> list[Word]:
        """The audio is over, so whatever is left is final."""
        left = self.recent[-1] if self.recent else []
        self.committed += left
        self.recent = []
        return left


def key(text: str) -> str:
    return re.sub(r"[^a-z0-9']", "", text.lower())


def hear(audio: np.ndarray, offset_s: float, model: str, threads: int, prompt: str,
         loop_guard: bool = True) -> tuple[list[Word], int]:
    """(words, pieces of text the guard dropped). A word cut in half can start a loop, and two runs can agree on it."""
    found = list(load(model, "int8", threads).transcribe(
        audio, language="en", beam_size=1, temperature=0.0, word_timestamps=True, condition_on_previous_text=False,
        initial_prompt=prompt or None)[0])
    kept = [s for s in found if not (loop_guard and s.compression_ratio > LOOP_COMPRESSION)]
    return [Word(w.word.strip(), offset_s + w.start, offset_s + w.end) for s in kept for w in s.words], len(found) - len(kept)


@dataclass(frozen=True)
class Commit:
    word: Word
    at: float           # seconds since the audio began, work time included


def stream(audio: np.ndarray, chunk_s: float, model: str, threads: int, needed: int,
           on_commit=lambda commits: None, loop_guard: bool = True) -> tuple[list[Commit], list[float], int]:
    """Plays the file on a pretend clock. If a run takes longer than a chunk, the next run starts late."""
    state, commits, work, start, clock, dropped = Agreement(needed), [], [], 0.0, 0.0, 0
    total = len(audio) / SAMPLE_RATE_HZ
    while clock < total:
        clock = min(max(clock, (len(work) + 1) * chunk_s), total)       # wait for audio, or carry on if behind
        heard_until = clock
        began = time.perf_counter()
        prompt = " ".join(w.text for w in state.committed if w.end < start)[-200:]
        words, cut = hear(audio[int(start * SAMPLE_RATE_HZ):int(heard_until * SAMPLE_RATE_HZ)], start, model, threads, prompt, loop_guard)
        dropped += cut
        work.append(time.perf_counter() - began)
        clock += work[-1]
        fresh = state.add(words)
        if heard_until >= total:
            fresh += state.finish()
            clock = max(clock, total)
        commits += [Commit(w, clock) for w in fresh]
        on_commit(commits[len(commits) - len(fresh):])
        if heard_until >= total:
            break
        if heard_until - start > MAX_BUFFER_S and state.committed:
            start = max(start, state.committed[-1].end)
    return commits, work, dropped


def lags(commits: list[Commit]) -> np.ndarray:
    """From the end of a word to the moment it is committed."""
    return np.array([c.at - c.word.end for c in commits])


def test_audio(args) -> tuple[np.ndarray, str]:
    if args.file:
        return read_audio(Path(args.file)), ""
    clips = librispeech()[:args.clips]
    pause = np.zeros(int(JOIN_PAUSE_S * SAMPLE_RATE_HZ), dtype=np.float32)
    return np.concatenate([p for c in clips for p in (read_audio(Path(c.path)), pause)]), " ".join(c.text for c in clips)


def run_stream(args) -> None:
    audio, truth = test_audio(args)
    rows = []
    for chunk_ms in args.chunk_ms:
        hear(audio[:SAMPLE_RATE_HZ], 0.0, args.model, args.threads, "")         # warm up
        show = (lambda new: print(f"  {new[0].at:6.2f} s  +{' '.join(c.word.text for c in new)}") if new else None) \
            if args.show else (lambda new: None)
        commits, work, dropped = stream(audio, chunk_ms / 1000, args.model, args.threads, args.agree, show, not args.no_loop_guard)
        lag = lags(commits)
        wrong, words = word_errors(truth, " ".join(c.word.text for c in commits)) if truth else (0, 0)
        rows.append((chunk_ms, len(commits), float(np.median(lag)), float(np.percentile(lag, 95)),
                     float(np.median(work)), len(work), dropped,
                     100 * wrong / words if words else "-"))
    heading(f"LocalAgreement-{args.agree}, {args.model} int8, {args.threads} threads, {len(audio) / SAMPLE_RATE_HZ:.0f} s of audio")
    print_table(["new audio per run, ms", "words", "middle lag, s", "slowest 5% lag, s", "work per run, s", "runs", "loops dropped", "WER %"], rows)
    print("Lag runs from the end of a word to its commit. Word ends come from Whisper's own timestamps.")
    kv("measured on", "8 logical CPUs that share physical cores with other work")
