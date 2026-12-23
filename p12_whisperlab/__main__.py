"""Command line: `./vl -m p12_whisperlab <subcommand> --help` lists every knob."""
from __future__ import annotations

import argparse
import importlib
import os
import time
from pathlib import Path

from p12_whisperlab import DEFAULT_SEED

METHODS = ("exact", "edit", "phonetic", "both")
PROMPTS = ("none", "other-names", "list")


def add(commands, name: str, module: str, function: str, summary: str) -> argparse.ArgumentParser:
    parser = commands.add_parser(name, help=summary, description=summary)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.set_defaults(module=module, function=function)
    return parser


def add_matching(commands) -> None:
    p = add(commands, "roster", "roster", "run_roster", "Print some of the invented roster")
    p.add_argument("--size", type=int, default=10_000)
    p.add_argument("--show", type=int, default=10)
    p = add(commands, "match", "match_bench", "run_match", "Find one name on the roster")
    p.add_argument("--name", required=True, help="surname as the crew wrote it")
    p.add_argument("--first", default="")
    p.add_argument("--age", type=int, help="approximate age in years")
    p.add_argument("--method", choices=METHODS, default="both")
    p.add_argument("--top", type=int, default=5)
    p.add_argument("--min-score", type=float, help="default: the cutoff tuned on dev names")
    p.add_argument("--age-spread", type=float, help="years")
    p.add_argument("--size", type=int, default=10_000)
    p.add_argument("--plant", metavar="FIRST,LAST,AGE", help="put this invented person on the roster")
    p = add(commands, "match-bench", "match_bench", "run_bench", "Top-1 and top-5 for every method")
    p.add_argument("--source", choices=("heard", "typed"), default="heard")
    p.add_argument("--style", choices=("whole", "spelled", "rules"), default="whole")
    p.add_argument("--prompt", choices=PROMPTS, default="none")
    p.add_argument("--split", choices=("dev", "test", "irregular"), default="test")
    p.add_argument("--size", type=int, default=10_000)
    p.add_argument("--no-age", action="store_true")
    p.add_argument("--no-first", action="store_true")
    p.add_argument("--tune", action="store_true", help="tune the weights on dev names and save them")
    p = add(commands, "curve", "curve", "run_curve", "Right patients against strangers named, at every cutoff")
    p.add_argument("--split", choices=("dev", "test", "irregular"), default="test")
    p.add_argument("--size", type=int, default=10_000)


def add_names(commands) -> None:
    p = add(commands, "fetch", "fetch", "run_fetch", "Download data and models")
    p.add_argument("--what", nargs="*", choices=("census", "whisper", "edacc-train", "edacc-test"))
    p.add_argument("--list", action="store_true", help="print sizes and licences only")
    p = add(commands, "namelab", "namelab", "run_namelab", "Say names to Whisper, whole and spelled")
    p.add_argument("--split", choices=("dev", "test", "irregular"), default="test")
    p.add_argument("--style", choices=("whole", "spelled", "rules"), nargs="*", default=["whole", "spelled"])
    p.add_argument("--prompt", choices=PROMPTS, nargs="*", default=list(PROMPTS))
    p.add_argument("--list-size", type=int, default=20)
    p.add_argument("--model", choices=("base.en", "small.en", "tiny.en"), default="base.en")
    p.add_argument("--max-seconds", type=float, default=160, help="stop here; run again to carry on")


def add_training(commands) -> None:
    p = add(commands, "accents", "accents", "run_accents", "WER on accented or read speech")
    p.add_argument("--prepare", action="store_true", help="cut the EdAcc sets first")
    p.add_argument("--weights", nargs="*", default=["base"], help="base, small.en, or a tuned run such as top or lora")
    p.add_argument("--set", choices=("test", "dev", "librispeech", "leak"), default="test")
    p.add_argument("--retry-loops", action="store_true", help="decode a looping clip again, Whisper's own rule")
    p.add_argument("--max-seconds", type=float, default=160)
    p = add(commands, "finetune", "finetune", "run_finetune", "Tune Whisper base.en on accented speech")
    p.add_argument("--method", choices=("top", "lora", "full"), default="top")
    p.add_argument("--name", help="name of the run; default is the method")
    p.add_argument("--steps", type=int, default=450)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--rank", type=int, default=16, help="LoRA rank")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--max-minutes", type=float, default=18, help="stop here; run again to carry on")
    p.add_argument("--max-seconds", type=float, default=160, help="limit for --cache")
    p.add_argument("--cache", action="store_true", help="store the frozen layers' output first")
    p.add_argument("--export", action="store_true", help="write the best step for faster-whisper")


def add_failures(commands) -> None:
    p = add(commands, "hallucinate", "hallucinate", "run_hallucinate", "Text from silence and noise, and gates against it")
    p.add_argument("--gate", choices=("every", "thresholds", "vad", "bag", "all"), default="every")
    p.add_argument("--source", nargs="*", choices=("demand", "esc50", "generated", "silence"),
                   default=["demand", "esc50", "generated", "silence"])
    p.add_argument("--model", default="base.en")
    p.add_argument("--speech", action="store_true", help="also measure what each gate costs on real speech")
    p.add_argument("--max-seconds", type=float, default=160)
    p = add(commands, "longform", "longform", "run_longform", "Half an hour of audio in one go")
    p.add_argument("--mode", choices=("sequential", "sequential-no-condition", "batched"), default="sequential")
    p.add_argument("--model", default="base.en")
    p.add_argument("--minutes", type=float, default=30)
    p.add_argument("--gap-seconds", type=float, default=0, help="add stretches where nobody talks")
    p.add_argument("--gap-every", type=float, default=240, help="seconds between gaps")


def add_timing(commands) -> None:
    p = add(commands, "speed", "speed", "run_speed", "Real-time factor of three engines")
    p.add_argument("--engine", nargs="*", choices=("openai", "huggingface", "faster-whisper"))
    p.add_argument("--model", nargs="*", choices=("tiny.en", "base.en", "small.en"))
    p.add_argument("--compute", nargs="*", choices=("int8", "float32"))
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--beam", type=int, default=5)
    p.add_argument("--clips", type=int, default=10)
    p = add(commands, "stream", "pseudo_stream", "run_stream", "Streaming from a file with LocalAgreement")
    p.add_argument("--file", help="16 kHz mono WAV; default is LibriSpeech clips")
    p.add_argument("--chunk-ms", type=int, nargs="*", default=[1000])
    p.add_argument("--model", choices=("tiny.en", "base.en", "small.en"), default="base.en")
    p.add_argument("--agree", type=int, default=2, help="runs that must agree before a word is final")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--clips", type=int, default=6)
    p.add_argument("--show", action="store_true", help="print each commit as it happens")
    p.add_argument("--no-loop-guard", action="store_true", help="keep text that looks like a loop")


def add_tour(commands) -> None:
    p = add(commands, "demo", "demo", "run_demo", "One lost patient, found by sound")
    p.add_argument("--no-pause", action="store_true")
    p.add_argument("--no-play", action="store_true")
    p.add_argument("--note", default="Riehl", help="a tuning surname to look for")
    p = add(commands, "all", "report", "run_all", "Rebuild the saved outputs")
    p.add_argument("--only", nargs="*", help="names of outputs, such as match_test")
    p.add_argument("--timed", action="store_true", help="also the speed and streaming runs; needs a quiet machine")
    add(commands, "plots", "plots", "run_plots", "Redraw the figures from saved results")
    p = add(commands, "break", "faults", "run_break", "Break it on purpose and see the symptom")
    p.add_argument("--inject", choices=("right-name-in-prompt", "exact-only", "no-floor", "no-vad", "speaker-leak"),
                   nargs="*", help="default: all five")


def busy_ticks() -> dict[int, int]:
    lines = Path("/proc/stat").read_text().splitlines()
    cpus = [line.split() for line in lines if line.startswith("cpu") and line[3].isdigit()]
    return {int(c[0][3:]): sum(map(int, c[1:4])) + sum(map(int, c[6:9])) for c in cpus}


def share_the_machine() -> None:
    """With NAMECATCH_THREADS=1 the whole process stays on the quietest CPU, helper threads included."""
    if os.environ.get("NAMECATCH_THREADS") == "1":
        before = busy_ticks()
        time.sleep(0.5)
        after = busy_ticks()
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0), key=lambda c: after[c] - before[c])})


def main() -> None:
    share_the_machine()
    parser = argparse.ArgumentParser(prog="p12_whisperlab", description="P12 Whisper Lab (Namecatch)")
    commands = parser.add_subparsers(required=True, metavar="subcommand")
    add_matching(commands)
    add_names(commands)
    add_training(commands)
    add_failures(commands)
    add_timing(commands)
    add_tour(commands)
    args = parser.parse_args()
    getattr(importlib.import_module(f"p12_whisperlab.{args.module}"), args.function)(args)


if __name__ == "__main__":
    main()
