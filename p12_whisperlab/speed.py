"""Speed: how many seconds of work one second of audio costs, for three Whisper engines.

What it is: the same clips through OpenAI's code, Hugging Face and
faster-whisper, at the same thread count. RTF is work time over audio time:
under 1 keeps up with live speech.

Why it exists in a voice agent: Whisper pads every clip to 30 s, so a 3 s turn
costs almost as much as a 20 s one. That sets how fast an agent can answer.
"""
from __future__ import annotations

import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from p12_whisperlab import DATA_DIR, SAMPLE_RATE_HZ
from p12_whisperlab.accents import librispeech
from p12_whisperlab.asr import DEFAULTS, load, read_audio
from p12_whisperlab.console import heading, kv, load_average, print_table
from p12_whisperlab.stats import word_errors

SETUPS = (("openai", "base.en", "float32"), ("huggingface", "base.en", "float32"),
          ("faster-whisper", "base.en", "float32"), ("faster-whisper", "base.en", "int8"),
          ("faster-whisper", "tiny.en", "int8"), ("faster-whisper", "small.en", "int8"))
WARMUPS = 1


@lru_cache(maxsize=1)
def openai_model():
    import whisper

    return whisper.load_model(str(DATA_DIR / "p14_models/whisper/base.en.pt"), device="cpu")


@lru_cache(maxsize=1)
def huggingface_model():
    from transformers import WhisperProcessor

    from p12_whisperlab.finetune import BASE_DIR, load_base

    return load_base().eval(), WhisperProcessor.from_pretrained(BASE_DIR)


def run_one(engine: str, model: str, compute: str, audio: np.ndarray, threads: int, beam: int) -> str:
    """The transcript. Every engine gets the same beam and no retries."""
    if engine == "openai":
        return openai_model().transcribe(audio, language="en", beam_size=beam, temperature=0.0, fp16=False,
                                         condition_on_previous_text=False, without_timestamps=True)["text"]
    if engine == "huggingface":
        import torch

        net, processor = huggingface_model()
        with torch.inference_mode():
            features = processor(audio, sampling_rate=SAMPLE_RATE_HZ, return_tensors="pt").input_features
            return processor.batch_decode(net.generate(features, num_beams=beam), skip_special_tokens=True)[0]
    options = DEFAULTS | {"beam_size": beam}
    return "".join(s.text for s in load(model, compute, threads).transcribe(audio, **options)[0])


# [S20] first call thrown away, then real clips timed one by one
def measure(setup: tuple[str, str, str], clips, threads: int, beam: int) -> tuple:
    engine, model, compute = setup
    audio = [read_audio(Path(c.path)) for c in clips]
    for a in audio[:WARMUPS]:
        run_one(*setup, a, threads, beam)
    times, errors, words = [], 0, 0
    for clip, samples in zip(clips, audio):
        began = time.perf_counter()
        text = run_one(*setup, samples, threads, beam)
        times.append(time.perf_counter() - began)
        wrong, count = word_errors(clip.text, text)
        errors, words = errors + wrong, words + count
    seconds = sum(c.seconds for c in clips)
    return (engine, model, compute, sum(times) / seconds, seconds / sum(times), float(np.median(times)), 100 * errors / words)


def run_speed(args) -> None:
    import torch

    torch.set_num_threads(args.threads)
    clips = librispeech()[:args.clips]
    rows = [measure(s, clips, args.threads, args.beam) for s in SETUPS
            if (not args.engine or s[0] in args.engine) and (not args.model or s[1] in args.model)
            and (not args.compute or s[2] in args.compute)]
    heading(f"{len(clips)} LibriSpeech clips, {sum(c.seconds for c in clips):.0f} s, {args.threads} threads, beam {args.beam}")
    print_table(["engine", "model", "numbers", "RTF", "times real time", "middle clip, s", "WER %"], rows)
    kv("1-minute load average", load_average())
    print("Measured on 8 logical CPUs that share physical cores with other work.")
