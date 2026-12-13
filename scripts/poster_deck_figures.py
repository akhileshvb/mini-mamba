"""Poster figures (tinyml_poster.pptx): PNGs at their printed size, Lato like the poster text.

    python scripts/poster_deck_figures.py [--variant mimo] [--out results/poster]

results_speed.png    decode speedup of each method and combination at 1.5B (results/1.5b/stack.json; 187M
                     from results/stack.json if the 1.5B file is missing)
results_memory.png   memory footprint at the largest size available: weights / working memory (incl. the recurrent state)
analysis_state.png   KL(unquantized || quantized) vs position with the SSM state rewritten at 8 bits every token: RTN / stochastic / error feedback
analysis_spec.png    speculative decoding settings at 1.5B (results/1.5b/v2/spec_decode.csv): rollback x draft, k = 8, synced
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch

LATO = Path("/usr/local/texlive/2026/texmf-dist/fonts/truetype/typoland/lato")
for f in ("Lato-Regular.ttf", "Lato-Bold.ttf", "Lato-Italic.ttf"):
    if (LATO / f).exists():
        font_manager.fontManager.addfont(str(LATO / f))

# Categorical slots validated with the dataviz validator (light surface): all six checks pass.
RED, BLUE, GOLD = "#A82424", "#2F7FB8", "#B88400"
NEUTRAL = "#B9B7B2"                     # "the rest" (working memory): not a series hue
INK, INK2, GRID, SURFACE = "#1A1A1A", "#555555", "#E6E4E0", "#FFFFFF"
DPI = 300

plt.rcParams.update({
    "font.family": "Lato", "font.size": 17, "axes.edgecolor": "#9A9893", "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK, "axes.titlesize": 19, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.titlepad": 34, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "legend.frameon": False, "savefig.facecolor": SURFACE,
})


def frame(ax, axis="x"):
    ax.grid(True, axis=axis, color=GRID, lw=1)
    ax.set_axisbelow(True)
    for s in ("top", "right") + (("left",) if axis == "x" else ()):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)


# (label, stack.json config); None = a gap between groups
ROWS = [
    ("mlx-lm port [12]", "mlx-lm PR #1021"),
    ("Ours, bf16", "bf16"),
    None,
    ("Metal kernels", "bf16 + kernels"),
    ("kernels + W8", "W8 + kernels"),
    ("kernels + W4", "W4 + kernels"),
    ("kernels + spec. dec.", "bf16 + kernels + spec (W4 draft)"),
    None,
    ("kernels + W8 + spec.", "W8 + kernels + spec (W4 draft)"),
    ("kernels + W4 + spec.", "W4 + kernels + spec (W3 RTN draft)"),
]
GROUPS = {0: "Baselines", 3: "One method (on the kernels)", 8: "Combined"}


def load_stack(path: Path, variant: str) -> dict | None:
    if not path.exists():
        return None
    rows = [r for r in json.loads(path.read_text())["rows"] if r["model"].startswith(variant)]
    return {r["config"]: r for r in rows} or None


def ypos():
    """y of each non-gap row, top to bottom, with a half-row gap between groups."""
    ys, y = [], 0.0
    for r in ROWS:
        if r is None:
            y += 0.9
            continue
        ys.append(y)
        y += 1.0
    return ys


def group_labels(ax, ys):
    """Italic group names above each group's first row, right-aligned with the tick labels."""
    idx = 0
    for i, r in enumerate(ROWS):
        if r is None:
            continue
        if i in GROUPS:
            ax.annotate(GROUPS[i], xy=(0, ys[idx] - 0.82), xycoords=("axes fraction", "data"), xytext=(-8, 0),
                        textcoords="offset points", ha="right", va="center", fontsize=14, color=INK2, style="italic")
        idx += 1
    ax.set_ylim(max(ys) + 0.6, -1.25)


def fig_speed(stacks: dict, out: Path, variant: str):
    sizes = ["1.5b"] if stacks.get("1.5b") else ["187m"]          # the poster reports the largest size
    colors = {"187m": BLUE, "1.5b": RED}
    names = {"187m": "187M", "1.5b": "1.5B"}
    rows = [r for r in ROWS if r is not None]
    ys = ypos()
    fig, ax = plt.subplots(figsize=(7.08, 4.0))
    h = 0.38 if len(sizes) == 2 else 0.6
    xmax = 0
    vals = {}
    for j, s in enumerate(sizes):
        st = stacks[s]
        base = st["bf16"]["ms_per_token"]
        for y, (label, cfg) in zip(ys, rows):
            if cfg not in st:
                continue
            v = base / st[cfg]["ms_per_token"]
            yy = y + (j - (len(sizes) - 1) / 2) * (h + 0.03)
            ax.barh(yy, v, height=h, color=colors[s], edgecolor=SURFACE, linewidth=1.5)
            vals.setdefault(y, []).append(v)
            xmax = max(xmax, v)
    for y, vs in vals.items():                       # one label per row, sizes in legend order
        ax.annotate(" / ".join(f"{v:.1f}×" for v in vs), (max(vs), y), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=13.5, color=INK2)
    ax.axvline(1, color="#7A7873", lw=1.2, ls=(0, (3, 3)), zorder=1)
    ax.set_yticks(ys, [r[0] for r in rows], fontsize=15)
    group_labels(ax, ys)
    ax.set_xlim(0, xmax * 1.3)
    ax.set_xlabel(f"Decode speedup vs. our bf16 ({variant.upper()}, batch 1)", fontsize=16)
    ax.set_title(f"Decode speed, {variant.upper()}-{names[sizes[0]]}")
    frame(ax)
    if len(sizes) > 1:
        ax.legend(handles=[Patch(color=colors[s], label=names[s]) for s in sizes], loc="lower right", bbox_to_anchor=(1.0, 1.0),
                  fontsize=14, handlelength=1.0, ncol=len(sizes), borderaxespad=0.2, columnspacing=1.0)
    fig.tight_layout()
    fig.savefig(out / "results_speed.png", dpi=DPI)
    plt.close(fig)


def fig_memory(stacks: dict, out: Path, variant: str):
    s = "1.5b" if stacks.get("1.5b") else "187m"
    st = stacks[s]
    rows = [r for r in ROWS if r is not None]
    ys = ypos()
    fig, ax = plt.subplots(figsize=(7.08, 4.0))
    xmax = 0
    for y, (label, cfg) in zip(ys, rows):
        if cfg not in st:
            continue
        r = st[cfg]
        w, sm = r["weights_mb"] / 1e3, r["state_mb"] / 1e3
        extra = max(r["prefill_extra_mb"], r["decode_extra_mb"]) / 1e3
        rest = extra                                       # holds the recurrent state (10-54 MB: too thin to draw)
        left = 0.0
        for v, c in ((w, RED), (rest, NEUTRAL)):
            ax.barh(y, v, left=left, height=0.62, color=c, edgecolor=SURFACE, linewidth=1.5)
            left += v
        ax.annotate(f"{left:.1f} GB" if left >= 1 else f"{left * 1e3:.0f} MB", (left, y), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=14.5, color=INK2)
        xmax = max(xmax, left)
    ax.set_yticks(ys, [r[0] for r in rows], fontsize=15)
    group_labels(ax, ys)
    ax.set_xlim(0, xmax * 1.2)
    ax.set_xlabel("GB at peak (4096-token prefill, then decoding)", fontsize=16)
    ax.set_title(f"Memory footprint, {variant.upper()}-{s.upper()}")
    frame(ax)
    ax.legend(handles=[Patch(color=c, label=v) for v, c in (("weights (incl. draft)", RED),
                                                             ("working memory + state", NEUTRAL))],
              loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=14, handlelength=1.0, ncol=2, borderaxespad=0.2,
              columnspacing=1.0)
    fig.tight_layout()
    fig.savefig(out / "results_memory.png", dpi=DPI)
    plt.close(fig)


def fig_state(out: Path, variant: str):
    src = Path("results/1.5b/quant_state_rounding_curves.csv")
    size = "1.5B" if src.exists() else "187M"
    src = src if src.exists() else Path("results/quant_state_rounding_curves.csv")
    rows = [r for r in csv.DictReader(open(src)) if r["model"].startswith(variant) and r["config"].startswith("ssm 8b")]
    series = [("round-to-nearest", "rtn", RED), ("stochastic rounding", "stochastic", GOLD),
              ("error feedback", "error feedback", BLUE)]
    fig, ax = plt.subplots(figsize=(5.51, 3.9))
    lo = 1.0
    for label, key, c in series:
        pts = [(float(r["position"]), float(r["kl"])) for r in rows if r["config"].endswith(key)]
        x, y = zip(*sorted(pts))
        ax.plot(x, y, color=c, lw=2.2)
        lo = min(lo, min(y))
        ax.text(x[-1] + 80, y[-1], label, va="center", fontsize=15, color=INK)
    ax.set_yscale("log")
    ax.set_ylim(10 ** (math.floor(math.log10(lo)) - 0.3), 4)
    ax.set_xlim(0, 4096 + 1500)
    ax.set_xticks([0, 1024, 2048, 3072, 4096])
    ax.set_xlabel("token position", fontsize=16)
    ax.set_ylabel("KL vs. unquantized (log)", fontsize=16)
    ax.set_title(f"8-bit recurrent state, {variant.upper()}-{size}")
    frame(ax, "y")
    fig.tight_layout()
    fig.savefig(out / "analysis_state.png", dpi=DPI)
    plt.close(fig)


def fig_spec(out: Path, variant: str):
    rows = [r for r in csv.DictReader(open("results/1.5b/v2/spec_decode.csv"))
            if r["model"].startswith(variant) and r["sync"] == "True" and r["k"] == "8"]
    drafts = [("W4 draft", "W4 blocks", RED), ("W8 draft", "W8 all", BLUE)]
    rbs = [("rebuild from\nsaved inputs", "rebuild"), ("recompute\naccepted", "recompute"), ("save every\nstate", "states")]
    fig, ax = plt.subplots(figsize=(5.51, 3.9))
    w, handles = 0.36, []
    for j, (label, key, c) in enumerate(drafts):
        acc = None
        for i, (_, rb) in enumerate(rbs):
            r = next(r for r in rows if r["draft"].startswith(key) and r["rollback"] == rb)
            v = float(r["speedup"])
            acc = acc or float(r["acceptance"])
            x = i + (j - 0.5) * (w + 0.03)
            ax.bar(x, v, width=w, color=c, edgecolor=SURFACE, linewidth=1.5)
            ax.text(x, v + 0.03, f"{v:.2f}×", ha="center", fontsize=14, color=INK2)
        handles.append(Patch(color=c, label=f"{label} ({acc:.0%} accepted)"))
    ax.axhline(1, color="#7A7873", lw=1.2, ls=(0, (3, 3)))
    ax.set_xticks(range(len(rbs)), [r[0] for r in rbs], fontsize=15)
    ax.set_ylim(0, 2.45)
    ax.set_yticks([0, 0.5, 1.0, 1.5])
    ax.set_ylabel("speedup vs. greedy", fontsize=16)
    ax.set_title(f"Spec. decoding, {variant.upper()}-1.5B, k = 8")
    frame(ax, "y")
    ax.legend(handles=handles, loc="upper right", fontsize=14, handlelength=1.0, ncol=1)
    fig.tight_layout()
    fig.savefig(out / "analysis_spec.png", dpi=DPI)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="mimo", choices=["siso", "mimo"])
    ap.add_argument("--out", type=Path, default=Path("results/poster"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    stacks = {"187m": load_stack(Path("results/stack.json"), args.variant),
              "1.5b": load_stack(Path("results/1.5b/stack.json"), args.variant)}
    fig_speed(stacks, args.out, args.variant)
    fig_memory(stacks, args.out, args.variant)
    fig_state(args.out, args.variant)
    fig_spec(args.out, args.variant)
    print("sizes:", [s for s, v in stacks.items() if v], "->", sorted(p.name for p in args.out.glob("*.png")))


if __name__ == "__main__":
    main()
