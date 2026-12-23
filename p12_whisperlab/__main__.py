"""Command line: `./vl -m p12_whisperlab <subcommand> --help` lists every knob."""
from __future__ import annotations

import argparse
import importlib
import os

from p12_whisperlab import DEFAULT_SEED, threads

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
    p.add_argument("--style", choices=("whole", "spelled"), default="whole")
    p.add_argument("--prompt", choices=PROMPTS, default="none")
    p.add_argument("--split", choices=("dev", "test", "irregular"), default="test")
    p.add_argument("--size", type=int, default=10_000)
    p.add_argument("--no-age", action="store_true")
    p.add_argument("--no-first", action="store_true")
    p.add_argument("--tune", action="store_true", help="tune the weights on dev names and save them")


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


def share_the_machine() -> None:
    """With NAMECATCH_THREADS=1 the whole process stays on one CPU, helper threads included."""
    if threads() == 1:
        os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})


def main() -> None:
    share_the_machine()
    parser = argparse.ArgumentParser(prog="p12_whisperlab", description="P12 Whisper Lab (Namecatch)")
    commands = parser.add_subparsers(required=True, metavar="subcommand")
    add_matching(commands)
    add_names(commands)
    args = parser.parse_args()
    getattr(importlib.import_module(f"p12_whisperlab.{args.module}"), args.function)(args)


if __name__ == "__main__":
    main()
