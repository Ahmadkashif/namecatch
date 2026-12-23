"""Whisper through faster-whisper, with every transcript kept on disk.

Why it exists in a voice agent: each lab asks the same model about many clips.
Keeping the answers means a stopped run carries on where it left off, and no
number changes between two readings of the same table.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from p12_whisperlab import CACHE_DIR, DATA_DIR, threads

MODELS = {"tiny.en": DATA_DIR / "p16_models/whisper-tiny.en", "base.en": DATA_DIR / "p16_models/whisper-base.en",
          "small.en": DATA_DIR / "p13_telephony/models/small.en"}
# No random retries: temperature fallback would give new text on every run.
DEFAULTS = {"language": "en", "beam_size": 5, "temperature": 0.0, "condition_on_previous_text": False,
            "without_timestamps": True}


def model_path(name: str) -> Path:
    path = Path(MODELS.get(name, name))
    if not path.exists():
        raise SystemExit(f"No Whisper model at {path}")
    return path


@lru_cache(maxsize=2)
def load(name: str, compute: str = "int8", cpu_threads: int = 0):
    from faster_whisper import WhisperModel

    return WhisperModel(str(model_path(name)), device="cpu", compute_type=compute,
                        cpu_threads=cpu_threads or threads(), local_files_only=True)


def read_audio(path: Path) -> np.ndarray:
    import soundfile

    audio, rate = soundfile.read(path, dtype="float32")
    if rate != 16_000 or audio.ndim != 1:
        raise ValueError(f"{path} is not 16 kHz mono")
    return audio


def cache_file(audio: np.ndarray, name: str, options: dict) -> Path:
    key = hashlib.sha256(audio.tobytes())
    key.update(json.dumps([name, options], sort_keys=True).encode())
    return CACHE_DIR / "asr" / f"{key.hexdigest()[:32]}.json"


def transcribe(audio: np.ndarray | Path, name: str = "base.en", **options) -> dict:
    """{'text', 'segments': [{start, end, text, no_speech, logprob, compression}]}"""
    audio = read_audio(audio) if isinstance(audio, Path) else audio
    options = DEFAULTS | options
    path = cache_file(audio, name, options)
    if path.exists():
        return json.loads(path.read_text())
    segments = [{"start": s.start, "end": s.end, "text": s.text, "no_speech": s.no_speech_prob,
                 "logprob": s.avg_logprob, "compression": s.compression_ratio}
                for s in load(name).transcribe(audio, **options)[0]]
    answer = {"text": "".join(s["text"] for s in segments).strip(), "segments": segments}
    path.parent.mkdir(parents=True, exist_ok=True)
    half = path.with_suffix(".part")
    half.write_text(json.dumps(answer))
    half.rename(path)
    return answer
