"""Angle-state drift: fp32 vs bf16-rounded in_proj outputs, over a long decode.

    python -m eval.angle_drift [--steps 2048] [--out results/]

Uses the torch reference (mamba3/reference_torch.py). Two runs consume the IDENTICAL token
stream:
  * fp32: the plain reference.
  * bf16-in_proj: the same, but in_proj's output (z, x, B, C, dd_dt, dd_A, trap, angles) is
    rounded to bf16, which is where CUDA's dominant angle error comes from (docs/mamba3_math.md §2).
    Nothing else is rounded.
Prompt: the 32-token golden decode prompt. Continuation: sampled from the fp32 run at T=1 with a
fixed seed. Greedy decoding of a 187M model falls into repetition loops where every NLL is ~0 and
differences vanish.

Per step it records, per layer, the RMS circular distance between the two angle states (rad),
plus the next-token NLL under each run and KL(fp32 || bf16). Writes CSV + PNG to --out.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from mamba3 import reference_torch as R

GOLDEN_DECODE = Path("tests/golden/siso-187m/decode_trimmed.npz")


def bf16_round(name, t):
    return t.to(torch.bfloat16).float()


def circ_rms(a: torch.Tensor, b: torch.Tensor) -> float:
    d = torch.remainder(a.double() - b.double() + math.pi, 2 * math.pi) - math.pi
    return d.square().mean().sqrt().item()


def run(steps: int, seed: int):
    cfg, p = R.load_model("weights/siso-187m")
    prompt = torch.from_numpy(np.load(GOLDEN_DECODE)["prompt_ids"])
    _, lg32, st32 = R.forward(cfg, p, prompt)
    _, lgbf, stbf = R.forward(cfg, p, prompt, in_proj_hook=bf16_round)
    l32, lbf = lg32[:, -1], lgbf[:, -1]
    gen = torch.Generator().manual_seed(seed)
    rows = []
    for s in range(steps):
        lp32, lpbf = F.log_softmax(l32[0].double(), -1), F.log_softmax(lbf[0].double(), -1)
        tok = torch.multinomial(lp32.exp(), 1, generator=gen)  # (1,)
        kl = (lp32.exp() * (lp32 - lpbf)).sum().item()
        nll32, nllbf = -lp32[tok].item(), -lpbf[tok].item()
        _, l32 = R.model_step(cfg, p, tok, st32)
        _, lbf = R.model_step(cfg, p, tok, stbf, in_proj_hook=bf16_round)
        rows.append({"step": s, "token": int(tok), "nll_fp32": nll32, "nll_bf16": nllbf,
                     "dnll": nllbf - nll32, "kl_fp32_bf16": kl,
                     **{f"angle_rms_L{i}": circ_rms(st32[i].angle, stbf[i].angle) for i in range(cfg.n_layer)}})
        if s % 256 == 0:
            print(f"step {s:4d}: angle rms L0 {rows[-1]['angle_rms_L0']:.4f} L11 {rows[-1]['angle_rms_L11']:.4f} "
                  f"|dnll| {abs(rows[-1]['dnll']):.4f} kl {kl:.2e}")
    return cfg, rows


def rolling(x: np.ndarray, w: int) -> np.ndarray:
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.full_like(x, np.nan)
    out[w - 1:] = (c[w:] - c[:-w]) / w
    return out


def plot(rows, n_layer: int, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Tokens: reference palette (light). Ordinal blue ramp steps 300/500/700 for highlighted layers.
    SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#c9c8c2", "#e8e7e3"
    HIGHLIGHT = {0: "#6da7ec", 6: "#256abf", 11: "#0d366b"}
    step = np.array([r["step"] for r in rows])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7.2), sharex=True, facecolor=SURFACE,
                                   gridspec_kw={"height_ratios": [3, 2], "hspace": 0.18})
    for ax in (ax1, ax2):
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(MUTED)
        ax.tick_params(colors=INK2, labelsize=9)

    for i in range(n_layer):
        y = np.array([r[f"angle_rms_L{i}"] for r in rows])
        if i in HIGHLIGHT:
            continue
        ax1.plot(step, y, color=MUTED, linewidth=1.0, zorder=1)
    ends = {}
    for i, col in HIGHLIGHT.items():
        y = np.array([r[f"angle_rms_L{i}"] for r in rows])
        ax1.plot(step, y, color=col, linewidth=2.0, zorder=3, label=f"layer {i}")
        ends[i] = y[-1]
    # End labels, pushed apart to >= ~11 pt on the log axis so they never collide.
    placed = []
    for i in sorted(ends, key=lambda j: ends[j]):
        dy = 0.0
        for prev_y, prev_dy in placed:
            gap_pt = 72 * np.log10(ends[i] / prev_y) * 1.6 + dy - prev_dy   # ~pt per decade at this size
            if gap_pt < 11:
                dy = prev_dy + 11 - 72 * np.log10(ends[i] / prev_y) * 1.6
        placed.append((ends[i], dy))
        ax1.annotate(f"L{i}", (step[-1], ends[i]), xytext=(6, dy), textcoords="offset points",
                     va="center", fontsize=9, color=INK)
    ax1.plot([], [], color=MUTED, linewidth=1.0, label="other layers")
    ax1.set_yscale("log")
    ax1.set_ylabel("RMS angle-state divergence (rad)", color=INK2, fontsize=10)
    ax1.set_title("Angle-state divergence, fp32 vs bf16-rounded in_proj output (torch reference)",
                  color=INK, fontsize=11, loc="left")
    ax1.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="lower right")

    d = np.array([r["dnll"] for r in rows])
    ax2.plot(step, d, color=MUTED, linewidth=0.6, zorder=1, label="per-token ΔNLL (bf16 − fp32)")
    ax2.plot(step, rolling(np.abs(d), 64), color="#256abf", linewidth=2.0, zorder=3,
             label="|ΔNLL|, 64-token rolling mean")
    ax2.axhline(0, color=INK2, linewidth=0.8)
    ax2.set_ylabel("ΔNLL (nats)", color=INK2, fontsize=10)
    ax2.set_xlabel("decode step (after 32-token prompt)", color=INK2, fontsize=10)
    ax2.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper left")
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=SURFACE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    cfg, rows = run(args.steps, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    csv_path, png_path = args.out / "angle_drift.csv", args.out / "angle_drift.png"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    plot(rows, cfg.n_layer, png_path)
    d = np.array([r["dnll"] for r in rows])
    for a, b in ((0, 256), (256, 1024), (1024, len(rows))):
        print(f"steps {a}-{b}: mean|dNLL| {np.abs(d[a:b]).mean():.4f}, mean dNLL {d[a:b].mean():+.4f}, "
              f"mean KL {np.mean([r['kl_fp32_bf16'] for r in rows[a:b]]):.2e}, "
              f"angle rms L0/L11 at end {rows[b-1]['angle_rms_L0']:.3f}/{rows[b-1]['angle_rms_L11']:.3f}")
    print(f"mean NLL fp32 {np.mean([r['nll_fp32'] for r in rows]):.4f}, bf16 {np.mean([r['nll_bf16'] for r in rows]):.4f}")
    print(f"wrote {csv_path}, {png_path}")


if __name__ == "__main__":
    main()
