"""Figures, drawn only from the saved results in outputs/.

Why it exists in a voice agent: a figure that is redrawn from the saved numbers
can't drift away from them.
"""
from __future__ import annotations

import json

from p12_whisperlab import OUTPUT_DIR
from p12_whisperlab.console import kv, short_path
from p12_whisperlab.finetune import RUN_DIR
from p12_whisperlab.match import METHODS

INK, MUTED, GRID = "#191919", "#666666", "#efefef"
BLUE, ORANGE, AQUA, PURPLE = "#257de0", "#f47230", "#00b894", "#8a4fd0"
COLORS = {"exact": AQUA, "edit": ORANGE, "phonetic": PURPLE, "both": BLUE}
LABELS = {"exact": "Exact text", "edit": "Edit distance", "phonetic": "Sounds-like code", "both": "Letters and sounds"}


def canvas(width: float = 7.2, height: float = 3.4):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(figsize=(width, height), dpi=160)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color(GRID)
    axes.tick_params(colors=MUTED, length=0, labelsize=9)
    axes.set_axisbelow(True)
    return figure, axes


def save(figure, name: str) -> None:
    figure.tight_layout()
    path = OUTPUT_DIR / f"{name}.png"
    figure.savefig(path, facecolor="white")
    kv("figure", short_path(path))


def read(name: str) -> dict | None:
    path = OUTPUT_DIR / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def plot_match() -> None:
    """Top-1 (hollow) and top-5 (filled) per method, with intervals."""
    data = read("match_heard_whole_none_test_10000")
    if not data:
        return
    figure, axes = canvas()
    for row, method in enumerate(reversed(METHODS)):
        scores = data["scores"][method]
        for key, shift, face in (("top5", 0.14, BLUE), ("top1", -0.14, "white")):
            mean, low, high = (100 * v for v in scores[key])
            axes.plot([low, high], [row + shift] * 2, color=BLUE, linewidth=2, solid_capstyle="round")
            axes.plot(mean, row + shift, "o", markersize=8, markerfacecolor=face, markeredgecolor=BLUE, markeredgewidth=2,
                      label={"top5": "in the top 5", "top1": "first"}[key] if row == 0 else None)
            axes.text(high + 1.2, row + shift, f"{mean:.0f}%", va="center", fontsize=8.5, color=INK)
    axes.set_yticks(range(len(METHODS)), [LABELS[m] for m in reversed(METHODS)], color=INK)
    axes.set_xlim(0, 108)
    axes.set_xlabel("searches where the right patient is found, %, with 95% interval", fontsize=9, color=MUTED)
    axes.grid(axis="x", color=GRID, linewidth=0.8)
    axes.legend(frameon=False, fontsize=9, loc="lower left", labelcolor=INK)
    save(figure, "match")


def plot_sizes() -> None:
    """First-place rate as the roster grows."""
    sizes = [n for n in (1_000, 10_000, 50_000) if read(f"match_heard_whole_none_test_{n}")]
    if len(sizes) < 2:
        return
    figure, axes = canvas()
    for method in ("exact", "edit", "both"):
        color = COLORS[method]
        values = [100 * read(f"match_heard_whole_none_test_{n}")["scores"][method]["top1"][0] for n in sizes]
        axes.plot(sizes, values, color=color, linewidth=2, marker="o", markersize=7, label=LABELS[method])
        axes.annotate(f"{values[-1]:.0f}%", (sizes[-1], values[-1]), xytext=(8, -3), textcoords="offset points", fontsize=8.5, color=INK)
    axes.set_xscale("log")
    axes.set_xticks(sizes, [f"{n:,}" for n in sizes])
    axes.minorticks_off()
    axes.set_ylim(0, 100)
    axes.set_xlabel("people on the roster", fontsize=9, color=MUTED)
    axes.set_ylabel("right patient first, %", fontsize=9, color=MUTED)
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    axes.legend(frameon=False, fontsize=9, labelcolor=INK)
    save(figure, "roster_size")


def plot_curve() -> None:
    """Right patients against strangers, sweeping the cutoff. The ring is the frozen cutoff."""
    data = read("curve_test")
    if not data:
        return
    figure, axes = canvas(height=4.2)
    for method in METHODS:
        points = [(100 * x, 100 * y) for x, y in data["curves"][method]]
        axes.step(*zip(*points), where="post", color=COLORS[method], linewidth=2, label=LABELS[method])
        x, y = (100 * v for v in data["frozen"][method])
        axes.plot(x, y, "o", markersize=9, markerfacecolor="white", markeredgecolor=COLORS[method], markeredgewidth=2.2, zorder=5)
    axes.set_xlim(-0.5, 40)
    axes.set_ylim(0, 100)
    axes.set_xlabel("patient missing: a stranger is named, %   (rings: the frozen cutoffs)", fontsize=9, color=MUTED)
    axes.set_ylabel("patient present: named right, %", fontsize=9, color=MUTED)
    axes.grid(color=GRID, linewidth=0.8)
    axes.legend(frameon=False, fontsize=9, loc="lower right", labelcolor=INK)
    save(figure, "curve")


def plot_training() -> None:
    """Loss on the held-out speakers, step by step."""
    figure, axes = canvas()
    for name, color in (("top", BLUE), ("lora", ORANGE)):
        path = RUN_DIR / name / "log.json"
        if path.exists():
            points = [(r["step"], r["dev_loss"]) for r in json.loads(path.read_text()) if "dev_loss" in r]
            axes.plot(*zip(*points), color=color, linewidth=2, marker="o", markersize=6, label={"top": "top layers", "lora": "LoRA"}[name])
    axes.set_xlabel("training steps of 8 clips", fontsize=9, color=MUTED)
    axes.set_ylabel("loss on held-out speakers", fontsize=9, color=MUTED)
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    axes.legend(frameon=False, fontsize=9, labelcolor=INK)
    save(figure, "training")


def run_plots(args) -> None:
    for draw in (plot_match, plot_curve, plot_sizes, plot_training):
        draw()
