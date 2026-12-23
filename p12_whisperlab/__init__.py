"""P12 Whisper Lab (Namecatch): finds the right patient when the crew spelled the name by ear.

What it is: a matcher that forgives spelling, tested on a mock roster with
names that Whisper really misheard, plus labs for Whisper's other weak spots:
accents, text from silence, long audio, speed and streaming.

Why it exists in a voice agent: when a name is wrong at the source, better
transcription won't fix it. Matching that forgives spelling can.

Run it with `./vl -m p12_whisperlab <subcommand>`; `demo` is the guided tour.
Everyone on the roster is invented.
"""
import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent
DATA_DIR = PROJECT_DIR / "data"            # shared, never committed
STORE_DIR = DATA_DIR / "p12_store"         # what this build downloads
CACHE_DIR = DATA_DIR / "p12_cache"         # audio and transcripts, so stopped runs resume
OUTPUT_DIR = PACKAGE_DIR / "outputs"       # committed logs, tables and plots

SAMPLE_RATE_HZ = 16_000
DEFAULT_SEED = 0

# Keep Hugging Face files inside this project's folder. The user-wide cache belongs to other programs.
os.environ["HF_HOME"] = str(STORE_DIR / "hf_home")


def threads() -> int:
    """Threads for one model. Set NAMECATCH_THREADS to change it; 1 shares the machine politely."""
    return int(os.environ.get("NAMECATCH_THREADS", "1"))
