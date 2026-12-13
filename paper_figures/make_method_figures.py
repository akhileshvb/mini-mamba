"""Method figures for the paper: fig_method_compression.{pdf,png} and fig_method_decode.{pdf,png}.

Data panels read the repo's results; diagram panels are schematic.
Usage: python make_method_figures.py <repo root> <out dir>
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 4,
})
INK, INK2, MUTED, GRID = "#191919", "#555555", "#9a9a9a", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
BLUE_L, ORANGE_L, AQUA_L, GRAY_L = "#d6e6fa", "#fde0d1", "#ccf1e9", "#eeeeee"


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def box(ax, x, y, w, h, text="", fc="white", ec=INK2, lw=0.7, fs=6.5, color=INK, r=0.02, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, **kw))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color)


def arrow(ax, p, q, color=INK2, lw=0.8, style="-|>", ms=6, cs="arc3,rad=0", ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 connectionstyle=cs, linestyle=ls, shrinkA=0, shrinkB=0))


def panel_label(fig, ax, s, dx=-0.02, dy=0.0):
    bb = ax.get_position()
    fig.text(bb.x0 + dx, bb.y1 + dy, s, fontsize=8.5, fontweight="bold", ha="right", va="bottom", color=INK)


def canvas(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")


# ------------------------------------------------------------------ figure 1: compression
def fig_compression():
    fig = plt.figure(figsize=(5.5, 4.55))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.95], hspace=0.48, wspace=0.75,
                          left=0.085, right=0.975, top=0.93, bottom=0.03)
    gs2 = gs[1, :].subgridspec(1, 2, wspace=0.12, width_ratios=[1, 1.08])
    ax_a, ax_b, ax_c = (fig.add_subplot(gs[0, i]) for i in range(3))
    ax_d, ax_e = fig.add_subplot(gs2[0]), fig.add_subplot(gs2[1])

    # (a) error amplification: weight of an error rounded s tokens ago is alpha^s
    s = np.arange(0, 41)
    for alpha, col, name in ((0.6, ORANGE, "fast-decay head"), (0.95, BLUE, "slow-decay head")):
        w = alpha ** s
        ax_a.fill_between(s, w ** 2, color=col, alpha=0.16, lw=0)
        ax_a.plot(s, w ** 2, color=col, lw=1.3)
        g = 1 / (1 - alpha ** 2)
        ax_a.text(s[-1], (w ** 2)[-1] + 0.05, "", color=col)
    ax_a.text(3.5, 0.12, r"$\alpha=0.6$" + "\n" + r"$g=1.6$", color=ORANGE, fontsize=6.5)
    ax_a.text(15, 0.36, r"$\alpha=0.95,\ g=10.3$", color=BLUE, fontsize=6.5)
    ax_a.set_xlim(0, 40)
    ax_a.set_ylim(0, 1.05)
    ax_a.set_xlabel("tokens since the rounding error")
    ax_a.set_ylabel(r"error variance kept, $\alpha^{2s}$")
    ax_a.set_title("Errors accumulate by decay")
    ax_a.text(39.5, 0.98, r"$g=\sum_s \alpha^{2s}=\frac{1}{1-\alpha^2}$", ha="right", va="top", fontsize=7, color=INK)
    grid(ax_a)

    # (b) rounding schemes, measured: MIMO-1.5B, 8-bit state
    rows = list(csv.DictReader(open(ROOT / "paper_figures/source_data/quant_state_rounding_curves_1.5b.csv")))
    series = (("rtn", "round-to-nearest", BLUE), ("stochastic", "stochastic", ORANGE), ("error feedback", "error feedback", AQUA))
    for key, label, col in series:
        rr = sorted(((float(r["position"]), float(r["kl"])) for r in rows if r["config"].endswith(key)))
        x, y = np.array(rr).T
        ax_b.plot(x, y, color=col, lw=1.3)
        ax_b.text(4000, y[-1] * 1.9, label, color=INK2, fontsize=6.2, va="bottom", ha="right")
    ax_b.set_yscale("log")
    ax_b.set_xlim(0, 4096)
    ax_b.set_xticks([0, 2048, 4096])
    ax_b.set_xlabel("token position")
    ax_b.set_ylabel("KL vs. fp32 state")
    ax_b.set_title("How the state is rounded")
    ax_b.text(4000, 7e-5, "MIMO-1.5B, 8-bit state", fontsize=6, color=MUTED, va="bottom", ha="right")
    ax_b.set_ylim(5e-5, 1.5)
    grid(ax_b)

    # (c) decay-aware precision: measured per-head gain, 1.5B, sorted
    g = np.sort(np.load(ROOT / "results/state_decay_gain_mimo-1.5b.npy").ravel())
    n = len(g)
    cut = int(round(0.4 * n))
    idx = np.arange(n)
    ax_c.fill_between(idx[:cut + 1], g[:cut + 1], 0.8, color=ORANGE, alpha=0.85, lw=0, step="post")
    ax_c.fill_between(idx[cut:], g[cut:], 0.8, color=BLUE, alpha=0.85, lw=0, step="post")
    ax_c.set_yscale("log")
    ax_c.set_xlim(0, n)
    ax_c.set_ylim(0.8, 3e3)
    ax_c.set_xticks([0, cut, n])
    ax_c.set_xticklabels(["0", "40%", "100%"])
    ax_c.set_xlabel("heads, sorted by gain")
    ax_c.set_ylabel(r"error gain $\bar g_h$", labelpad=1)
    ax_c.set_title("Bits follow decay")
    ax_c.text(cut * 0.5, 1.15, "int4", color="white", fontsize=6.5, ha="center", fontweight="bold")
    ax_c.text(cut + (n - cut) * 0.5, 1.15, "int8", color="white", fontsize=6.5, ha="center", fontweight="bold")
    ax_c.text(40, 1.4e3, r"$b_h=b_0+\frac{1}{2}\log_2 \bar g_h$", fontsize=7, va="top", color=INK)
    ax_c.text(40, 3.0e2, f"MIMO-1.5B, {n:,} heads", fontsize=6, va="top", color=MUTED)
    grid(ax_c)

    # (d) checkpoint codec (schematic)
    canvas(ax_d)
    ax_d.set_title("State checkpoint codec", pad=2)
    box(ax_d, 0.0, 0.34, 0.17, 0.42, "", fc=BLUE_L, ec=BLUE, lw=0.8)
    ax_d.text(0.085, 0.55, "$S$\n64×128", ha="center", va="center", fontsize=6.5, color=INK)
    ax_d.text(0.085, 0.24, "one head", ha="center", fontsize=6, color=MUTED)
    ax_d.text(0.215, 0.55, "=", fontsize=9, ha="center", va="center", color=INK)
    bits = [8, 6, 5, 4, None, None]
    x0 = 0.26
    for j, b in enumerate(bits):
        x = x0 + j * 0.115
        alpha = 1.0 if b else 0.25
        col = BLUE if b else MUTED
        ax_d.add_patch(Rectangle((x, 0.40), 0.022, 0.30, fc=col, ec="none", alpha=alpha * (0.35 + 0.08 * (b or 0))))
        ax_d.add_patch(Rectangle((x + 0.03, 0.66), 0.06, 0.04, fc=col, ec="none", alpha=alpha * (0.35 + 0.08 * (b or 0))))
        ax_d.text(x + 0.045, 0.30, f"{b} b" if b else "drop", ha="center", fontsize=6, color=INK2 if b else MUTED)
        if j < len(bits) - 1:
            ax_d.text(x + 0.102, 0.55, "+", ha="center", va="center", fontsize=7, color=MUTED)
    ax_d.text(0.26, 0.82, r"SVD: $S=\sum_j s_j u_j v_j^\top$, components in order of $s_j$", fontsize=6.2, color=INK2)
    ax_d.text(0.0, 0.07, r"$b_j=\frac{1}{2}\log_2(\bar g_h\,s_j^2\,/\,\theta\sum_i s_i^2)$;"
              "  51.7 MB → 2.1 MB (1.5B)", fontsize=6.3, color=INK)

    # (e) composable context caches (schematic)
    canvas(ax_e)
    ax_e.set_title("Composable context caches", pad=2)
    ax_e.text(0.0, 0.88, "record once", fontsize=6.2, color=MUTED)
    box(ax_e, 0.0, 0.66, 0.25, 0.16, "preamble $G$", fc=GRAY_L, ec=MUTED, fs=6.2)
    box(ax_e, 0.26, 0.66, 0.24, 0.16, "document $B$", fc=BLUE_L, ec=BLUE, fs=6.2)
    arrow(ax_e, (0.515, 0.74), (0.585, 0.74))
    box(ax_e, 0.60, 0.64, 0.40, 0.20, "", fc="white", ec=BLUE, lw=0.8)
    ax_e.text(0.80, 0.765, "segment", ha="center", va="center", fontsize=6.2)
    ax_e.text(0.80, 0.695, r"$\hat W_B,\ D_B,\ \ell_B,\ \Delta\theta_B$", ha="center", va="center", fontsize=6.4)
    ax_e.text(0.0, 0.52, "reuse in any context, without reading $B$", fontsize=6.2, color=MUTED)
    box(ax_e, 0.0, 0.30, 0.25, 0.16, "context $A$", fc=GRAY_L, ec=MUTED, fs=6.2)
    ax_e.text(0.285, 0.38, "+", fontsize=8, ha="center", va="center")
    box(ax_e, 0.32, 0.30, 0.18, 0.16, "segment", fc="white", ec=BLUE, fs=6.2)
    arrow(ax_e, (0.80, 0.635), (0.43, 0.465), cs="arc3,rad=-0.12", color=BLUE, lw=0.7)
    arrow(ax_e, (0.515, 0.38), (0.585, 0.38))
    box(ax_e, 0.60, 0.30, 0.40, 0.16, r"$S(A\cdot B)$", fc=BLUE_L, ec=BLUE, fs=6.5)
    ax_e.text(0.0, 0.14, r"$S(A\cdot B)=D_B\,[S(A)+\ell_B x_A k_A^\top]+\hat W_B R(\theta_A)^\top$", fontsize=6.5, color=INK)
    ax_e.text(0.0, 0.01, "Recording after $G$ gives deep layers realistic decays.", fontsize=6.2, color=INK2)

    for ax, l in ((ax_a, "a"), (ax_b, "b"), (ax_c, "c")):
        panel_label(fig, ax, l, dx=-0.055, dy=0.012)
    for ax, l in ((ax_d, "d"), (ax_e, "e")):
        panel_label(fig, ax, l, dx=-0.005, dy=0.012)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_method_compression.{ext}", dpi=300)
    plt.close(fig)


# ------------------------------------------------------------------ figure 2: decode throughput
def fig_decode():
    fig = plt.figure(figsize=(5.5, 4.35))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], width_ratios=[1, 1], hspace=0.55, wspace=0.42,
                          left=0.055, right=0.985, top=0.93, bottom=0.05)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    gsb = gs[1, :].subgridspec(1, 2, width_ratios=[0.62, 1.38], wspace=0.18)
    ax_c, ax_d = fig.add_subplot(gsb[0]), fig.add_subplot(gsb[1])

    # (a) kernels (schematic)
    canvas(ax_a)
    ax_a.set_title("Fused Metal kernels", pad=2)
    ax_a.text(0.0, 0.90, "op-by-op mixer step", fontsize=6.3, color=MUTED)
    for i in range(8):
        x = 0.0 + i * 0.066
        box(ax_a, x, 0.70, 0.056, 0.12, "", fc=GRAY_L, ec=MUTED, lw=0.6)
        arrow(ax_a, (x + 0.028, 0.695), (x + 0.028, 0.585), color=MUTED, lw=0.5, ms=4)
    ax_a.text(0.265, 0.665, "", fontsize=5.5)
    box(ax_a, 0.0, 0.47, 0.52, 0.11, "memory: ~30 arrays / layer", fc="white", ec=MUTED, fs=6.0, color=INK2)
    ax_a.text(0.62, 0.90, "fused decode step", fontsize=6.3, color=MUTED)
    box(ax_a, 0.62, 0.44, 0.38, 0.38, "", fc=ORANGE_L, ec=ORANGE, lw=0.8)
    ax_a.text(0.81, 0.69, "1 kernel / layer", ha="center", fontsize=6.4, color=INK)
    ax_a.text(0.81, 0.55, "state rows in\nregisters", ha="center", va="center", fontsize=6, color=INK2)
    ax_a.text(0.0, 0.29, "prefill: chunked scan on 8×8 matrix units", fontsize=6.3, color=INK)
    for c in range(4):
        for r_ in range(2):
            for i in range(4):
                for j in range(4):
                    ax_a.add_patch(Rectangle((0.0 + c * 0.13 + i * 0.026, 0.04 + r_ * 0.11 + j * 0.022), 0.023, 0.019,
                                             fc=ORANGE if (i + j + c + r_) % 3 else ORANGE_L, ec="none", alpha=0.75))
    ax_a.text(0.56, 0.14, "q, k built on chip,\nnever written to memory", fontsize=6, color=INK2, va="center")

    # (b) decode time follows bytes read: measured, MIMO-1.5B
    st = {r["config"]: r for r in csv.DictReader(open(ROOT / "paper_figures/source_data/stack_1.5b.csv")) if r["model"] == "mimo-1.5b"}
    pts = [("bf16", "bf16, op-by-op", MUTED, (-6, 0)), ("bf16 + kernels", "bf16, fused", ORANGE, (-6, 0)),
           ("W8 + kernels", "W8, fused", ORANGE, (-6, 0)), ("W4 + kernels", "W4, fused", ORANGE, (-6, 0))]
    for cfg, lab, col, off in pts:
        r = st[cfg]
        x, y = float(r["weights_mb"]) / 1e3, float(r["ms_per_token"])
        ax_b.plot([x], [y], "o", ms=4.2, color=col, mec="white", mew=0.6, zorder=3)
        ax_b.annotate(lab, (x, y), xytext=off, textcoords="offset points", fontsize=6.2, color=INK2, va="center", ha="right")
    xs = np.linspace(0, 3.4, 50)
    ax_b.plot(xs, xs / 0.273, color=INK2, lw=0.8, ls="--")
    ax_b.text(2.05, 2.05 / 0.273 - 1.6, "bandwidth floor\n(bytes ÷ 273 GB/s)", fontsize=6, color=INK2, va="top")
    ax_b.set_xlim(0, 3.4)
    ax_b.set_ylim(0, 17)
    ax_b.set_xlabel("weights read per token (GB)")
    ax_b.set_ylabel("ms per token")
    ax_b.set_title("Decode time follows bytes read")
    ax_b.text(3.35, 0.5, "MIMO-1.5B, M4 Pro, batch 1 (measured)", fontsize=6, color=MUTED, va="bottom", ha="right")
    grid(ax_b, "both")

    # (c) certified head (illustration)
    rng = np.random.default_rng(3)
    z = np.array([4.1, 3.75, 3.3, 2.6, 2.2, 1.8, 1.4, 1.0])
    b = np.array([0.35, 0.45, 0.30, 0.40, 0.30, 0.35, 0.30, 0.30])
    lo_best = np.max(z - b)
    for i, (zi, bi) in enumerate(zip(z, b)):
        keep = zi + bi >= lo_best
        col = ORANGE if keep else MUTED
        y = len(z) - 1 - i
        ax_c.plot([zi - bi, zi + bi], [y, y], color=col, lw=2.2 if keep else 1.4, solid_capstyle="round", alpha=1 if keep else 0.6)
        ax_c.plot([zi], [y], "o", ms=2.6, color="white", mec=col, mew=0.8)
    ax_c.axvline(lo_best, color=INK2, lw=0.8, ls="--")
    ax_c.text(lo_best + 0.05, -0.9, r"$\max_i(\hat z_i-b_i)$", fontsize=6.2, color=INK2)
    ax_c.set_yticks([])
    ax_c.spines["left"].set_visible(False)
    ax_c.set_xlabel(r"logit estimate $\hat z_j \pm b_j$ from the 8-bit head")
    ax_c.set_ylim(-1.3, len(z) - 0.3)
    ax_c.set_xlim(0.4, 4.8)
    ax_c.set_title("Certified output head")
    ax_c.text(3.1, len(z) - 1.5, "candidates:\nrescored in bf16", color=ORANGE, fontsize=6.1, va="center", ha="right")
    ax_c.text(2.35, 1.5, "ruled out", color=MUTED, fontsize=6.1, va="center")
    ax_c.text(0.45, -0.95, "illustration", fontsize=5.8, color=MUTED, style="italic")
    ax_c.set_xticks([])

    # (d) hybrid speculative decoding round (schematic)
    canvas(ax_d)
    ax_d.set_title("Hybrid speculative decoding round", pad=2)
    bw, gap, x0 = 0.085, 0.012, 0.25
    ys = {"ctx": 0.80, "draft": 0.80, "verify": 0.50, "out": 0.17}
    h = 0.14
    ax_d.text(0.0, ys["draft"] + h / 2, "draft", fontsize=6.4, va="center", fontweight="bold")
    ax_d.text(0.0, ys["verify"] + h / 2 + 0.02, "verify", fontsize=6.4, va="center", fontweight="bold")
    ax_d.text(0.0, ys["verify"] + h / 2 - 0.08, "1.5B target", fontsize=5.8, va="center", color=MUTED)
    ax_d.text(0.0, ys["out"] + h / 2, "emit", fontsize=6.4, va="center", fontweight="bold")
    drafts = [("$d_1$", AQUA, AQUA_L), ("$d_2$", AQUA, AQUA_L), ("$d_3$", BLUE, BLUE_L), ("$d_4$", BLUE, BLUE_L)]
    for i, (t, ec, fc) in enumerate(drafts):
        box(ax_d, x0 + i * (bw + gap), ys["draft"], bw, h, t, fc=fc, ec=ec, fs=6.8)
    ax_d.text(x0 + 4 * (bw + gap) + 0.01, ys["draft"] + h * 0.72, "prompt lookup (free)", color=AQUA, fontsize=6, va="center")
    ax_d.text(x0 + 4 * (bw + gap) + 0.01, ys["draft"] + h * 0.22, "187M Mamba-3 (W8)", color=BLUE, fontsize=6, va="center")
    # verify pass
    box(ax_d, x0 - 0.012, ys["verify"] - 0.03, 5 * (bw + gap) + 0.012, h + 0.06, "", fc=ORANGE_L, ec=ORANGE, lw=0.8)
    marks = ["✓", "✓", "✗", "", ""]
    for i in range(5):
        box(ax_d, x0 + i * (bw + gap), ys["verify"], bw, h, f"$g_{i + 1}$", fc="white", ec=ORANGE, fs=6.8)
        if i < 4:
            arrow(ax_d, (x0 + i * (bw + gap) + bw / 2, ys["draft"] - 0.005), (x0 + i * (bw + gap) + bw / 2, ys["verify"] + h + 0.035),
                  color=MUTED, lw=0.5, ms=4)
        if marks[i]:
            ax_d.text(x0 + i * (bw + gap) + bw / 2, ys["verify"] - 0.075, marks[i], ha="center", va="center", fontsize=7,
                      color=AQUA if marks[i] == "✓" else ORANGE, fontweight="bold", family="DejaVu Sans")
    ax_d.text(x0 + 5 * (bw + gap) + 0.01, ys["verify"] + h / 2, "one pass of the\nmulti-token decode\nkernel: bit-exact",
              fontsize=6, color=INK2, va="center")
    # emit
    for i, (t, ec, fc) in enumerate([("$d_1$", AQUA, AQUA_L), ("$d_2$", AQUA, AQUA_L), ("$g_3$", ORANGE, ORANGE_L)]):
        box(ax_d, x0 + i * (bw + gap), ys["out"], bw, h, t, fc=fc, ec=ec, fs=6.8)
    ax_d.text(x0 + 3 * (bw + gap) + 0.01, ys["out"] + h / 2,
              "keep the matching prefix, add the\ntarget's token; rebuild the state\nat $d_2$ from saved scan inputs",
              fontsize=6, color=INK2, va="center")

    for ax, l in ((ax_a, "a"), (ax_c, "c"), (ax_d, "d")):
        panel_label(fig, ax, l, dx=-0.01 if ax is not ax_c else -0.01, dy=0.012)
    panel_label(fig, ax_b, "b", dx=-0.06, dy=0.012)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_method_decode.{ext}", dpi=300)
    plt.close(fig)


fig_compression()
fig_decode()
print("ok")
