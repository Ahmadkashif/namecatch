"""Crew notes said aloud by a synthetic voice: names said whole, or spelled letter by letter.

What it is: espeak-ng turns English text into phonemes, and Kokoro-82M turns
phonemes into audio. espeak guesses a name's sound from English spelling, so
for names that break those rules the phonemes come from `names.IRREGULAR`.

Why it exists in a voice agent: it makes a test set with a known right answer.
These are machine voices reading guesses. A real crew hears a real person.
"""
from __future__ import annotations

import ctypes
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from p12_whisperlab import CACHE_DIR, DATA_DIR, SAMPLE_RATE_HZ, threads
from p12_whisperlab.names import IRREGULAR

VOICE_DIR = DATA_DIR / "p13_telephony/voices"
KOKORO_DIR = DATA_DIR / "kokoro_onnx"
STYLE_SIZE = 256
PAD_S = 0.25
DEV_VOICES = ("af_bella", "am_michael")
TEST_VOICES = ("af_heart", "am_fenrir", "bf_emma", "bm_george")
# espeak writes IPA. Kokoro was trained with single letters for these sounds.
ESPEAK_TO_KOKORO = (("aɪ", "I"), ("aʊ", "W"), ("dʒ", "ʤ"), ("eɪ", "A"), ("tʃ", "ʧ"), ("ɔɪ", "Y"), ("oʊ", "O"),
                    ("əʊ", "Q"), ("ɚ", "əɹ"), ("ɝ", "ɜɹ"), ("ɐ", "ə"), ("ː", ""), ("ɾ", "T"), ("r", "ɹ"),
                    ("ʔ", "t"), ("n̩", "ən"), ("l̩", "əl"))


@lru_cache(maxsize=1)
def _espeak():
    import espeakng_loader

    library = ctypes.CDLL(espeakng_loader.get_library_path())
    if library.espeak_Initialize(2, 0, str(espeakng_loader.get_data_path()).encode(), 0) <= 0:
        raise RuntimeError("espeak-ng did not start")
    library.espeak_TextToPhonemes.restype = ctypes.c_char_p
    return library


def english_sounds(text: str, voice: str) -> str:
    """Phonemes by English spelling rules, in the voice's own accent."""
    library = _espeak()
    # In espeak "en" is British. An unknown name such as "en-gb" would crash the next call.
    if library.espeak_SetVoiceByName(b"en" if voice.startswith("b") else b"en-us") != 0:
        raise RuntimeError("espeak-ng does not know this accent")
    pointer, out = ctypes.c_char_p(text.encode()), []
    while pointer.value:
        out.append(library.espeak_TextToPhonemes(ctypes.byref(pointer), 1, 2).decode())
    sounds = " ".join(out)
    for old, new in ESPEAK_TO_KOKORO:
        sounds = sounds.replace(old, new)
    return sounds


# [S6] three ways to say one patient
def note_sounds(first: str, last: str, age: int, style: str, voice: str) -> str:
    """style: whole, spelled, or rules (an irregular name read by English spelling rules)."""
    opening = english_sounds(f"The patient is {first}", voice)
    closing = english_sounds(f"about {age} years old", voice)
    if style == "spelled":
        letters = ", ".join(english_sounds(c.upper(), voice) for c in last if c.isalpha())
        return f"{opening}, {english_sounds('last name spelled', voice)}, {letters}, {closing}."
    by_hand = IRREGULAR.get(last) if style == "whole" else None
    return f"{opening} {by_hand or english_sounds(last, voice)}, {closing}."


@lru_cache(maxsize=1)
def _engine():
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads()
    vocab = json.loads((KOKORO_DIR / "tokenizer.json").read_text())["model"]["vocab"]
    return onnxruntime.InferenceSession(str(KOKORO_DIR / "onnx/model.onnx"), options), vocab


def say(sounds: str, voice: str, speed: float = 1.0) -> np.ndarray:
    """Phonemes to 16 kHz audio, with a short silence on both sides."""
    from scipy.signal import resample_poly

    session, vocab = _engine()
    unknown = sorted({c for c in sounds if c not in vocab})
    if unknown:
        raise ValueError(f"Kokoro has no symbol for {unknown} in {sounds}")
    ids = [0, *(vocab[c] for c in sounds), 0]
    styles = np.fromfile(VOICE_DIR / f"{voice}.bin", dtype=np.float32).reshape(-1, 1, STYLE_SIZE)
    audio = session.run(None, {"input_ids": np.array([ids], dtype=np.int64), "style": styles[len(ids) - 2],
                               "speed": np.array([speed], dtype=np.float32)})[0].ravel()
    audio = resample_poly(audio, 2, 3).astype(np.float32)       # 24 kHz to 16 kHz
    silence = np.zeros(int(PAD_S * SAMPLE_RATE_HZ), dtype=np.float32)
    return np.clip(np.concatenate([silence, audio, silence]), -1, 1)


def note_clip(first: str, last: str, age: int, style: str, voice: str) -> Path:
    """The clip for one note, made once and kept in data/."""
    import soundfile

    path = CACHE_DIR / "notes" / style / f"{last}_{first}_{age}_{voice}.wav"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        half = path.with_suffix(".part.wav")
        soundfile.write(half, say(note_sounds(first, last, age, style, voice), voice), SAMPLE_RATE_HZ)
        half.rename(path)
    return path
