"""The trade behind the headline: right patients named, against strangers named, at every cutoff.

What it is: the test searches again, scored once and then read at each possible
cutoff. It describes a result that is already in. It never sets a weight or a
cutoff: those were frozen on the tuning names.

Why it exists in a voice agent: a matcher that speaks up more often finds more
patients and more strangers. Two methods are only comparable at the same stranger rate.
"""
from __future__ import annotations

import json

import numpy as np

from p12_whisperlab import OUTPUT_DIR
from p12_whisperlab.console import heading, kv, print_table
from p12_whisperlab.match import METHODS, with_floor
from p12_whisperlab.match_bench import Outcome, outcomes, saved_weights

RESAMPLES = 2_000
NOBODY = -1.0           # the score when a strict lookup returns no one


def table(found: list[Outcome]) -> dict[str, np.ndarray]:
    """One row per search: surname, is the patient there, is the best guess right, its score."""
    return {"name": np.array([o.query.patient.last for o in found]),
            "here": np.array([not o.query.absent for o in found]),
            "right": np.array([o.place == 1 for o in found]),
            "score": np.array([o.best.score if o.best else NOBODY for o in found])}


def rates(t: dict, cutoff: float, weight: np.ndarray | None = None) -> tuple[float, float]:
    """(right patient named among those present, stranger named among those missing)."""
    w = np.ones(len(t["score"])) if weight is None else weight
    named = t["score"] >= cutoff
    return (float((w * (named & t["right"] & t["here"])).sum() / (w * t["here"]).sum()),
            float((w * (named & ~t["here"])).sum() / (w * ~t["here"]).sum()))


# [S13] the lowest cutoff that names no more strangers than the rival does
def cutoff_for(t: dict, stranger_rate: float, weight: np.ndarray | None = None) -> float:
    w = np.ones(len(t["score"])) if weight is None else weight
    gone = ~t["here"]
    order = np.argsort(-t["score"][gone], kind="stable")
    scores, share = t["score"][gone][order], np.cumsum(w[gone][order]) / w[gone].sum()
    over = np.flatnonzero(share > stranger_rate + 1e-9)
    return float(np.nextafter(scores[over[0]], 2.0)) if len(over) else 0.0


def equal_strangers(a: dict, b: dict, b_cutoff: float, seed: int) -> tuple[float, float, float, float]:
    """(a minus b in right patients named, low, high, a's cutoff) with a held to b's stranger rate.

    Whole surnames are resampled, and a's cutoff is picked again in every resample,
    so the interval includes the doubt about that cutoff.
    """
    names, at = np.unique(a["name"], return_inverse=True)
    rng = np.random.default_rng(seed)

    def difference(weight):
        right, strangers = rates(b, b_cutoff, weight)
        return rates(a, cutoff_for(a, strangers, weight), weight)[0] - right

    draws = [difference(np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names))[at].astype(float))
             for _ in range(RESAMPLES)]
    low, high = np.percentile(draws, [2.5, 97.5])
    return difference(None), float(low), float(high), cutoff_for(a, rates(b, b_cutoff)[1])


def sweep(t: dict) -> list[tuple[float, float]]:
    """(stranger rate, right-patient rate) at every score a stranger was given, strictest first."""
    cuts = [2.0, *(np.nextafter(s, 2.0) for s in sorted(set(t["score"][~t["here"]]), reverse=True)), 0.0]
    return [rates(t, c)[::-1] for c in cuts]


def run_curve(args) -> None:
    frozen = {m: saved_weights(m) for m in METHODS}
    found = {m: table(outcomes(args.split, m, args.size, weights=with_floor(w, 0.0))) for m, w in frozen.items()}
    heading(f"{args.split} names, roster {args.size:,}: right patients and strangers named")
    print_table(["method", "frozen cutoff", "right patient named %", "missing: named a stranger %"],
                [(m, f"{frozen[m].min_score:.4f}", *(100 * r for r in rates(t, frozen[m].min_score))) for m, t in found.items()])
    heading("The same stranger rate for both: edit distance at its frozen cutoff sets it")
    limit = rates(found["edit"], frozen["edit"].min_score)[1]
    kv("stranger rate, edit distance", 100 * limit, "%")
    rows, equal = [], {}
    for m in ("phonetic", "both"):
        gain, low, high, cut = equal_strangers(found[m], found["edit"], frozen["edit"].min_score, args.seed)
        right, strangers = rates(found[m], cut)
        equal[m] = {"gain": [gain, low, high], "cutoff": cut, "right": right, "strangers": strangers}
        rows.append((m, f"{cut:.4f}", 100 * right, 100 * strangers, f"{100 * gain:.1f} ({100 * low:.1f} to {100 * high:.1f})"))
    print_table(["method", "cutoff", "right named %", "stranger %", "minus edit, points (95% interval)"], rows)
    print("This describes the test. No weight or cutoff was changed because of it.")
    both = found["both"]
    (OUTPUT_DIR / f"curve_{args.split}.json").write_text(json.dumps({
        "curves": {m: sweep(t) for m, t in found.items()},
        "frozen": {m: rates(t, frozen[m].min_score)[::-1] for m, t in found.items()}, "equal": equal,
        "both": {"cutoff": frozen["both"].min_score, "present": int(both["here"].sum()),
                 "right": np.round(both["score"][both["here"] & both["right"]], 4).tolist(),
                 "wrong": np.round(both["score"][both["here"] & ~both["right"]], 4).tolist(),
                 "absent": np.round(both["score"][~both["here"]], 4).tolist()}}) + "\n")
