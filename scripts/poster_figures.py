"""Poster figures from the result files in results/ (no model runs). Writes results/poster/*.{png,pdf}.

    python scripts/poster_figures.py

Decay-aware state quantization (eval/state_decay.py, mamba3/qstate.py):
  dsq_1_decay_map       per (layer, head) error build-up g = 1 / (1 - α²), 187M and 1.5B
  dsq_2_sensitivity     4-bit KL when only one head's state is quantized, vs that head's g
  dsq_3_pareto          KL vs average state bits: uniform vs decay-aware vs shuffled (control)
  dsq_4_kernel_quality  the real int8 / int8+int4 kernel: ΔNLL vs the fp32 state, fastest vs random heads
  dsq_5_throughput      decode speedup vs batch, and state memory per sequence
  dsq_6_stability       is g a property of the model or the text? calibration vs other corpora
Mamba-3 analysis:
  mamba_spec_decode     self-speculative decoding at 1.5B: speedup vs draft length, rollback strategies
  mamba_kernels         fused Metal kernels vs op-by-op vs the mlx-lm port
  mamba_decode_breakdown where decode time goes: SSM core vs the rest, 187M vs 1.5B
Missing inputs skip their figure.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eval.common import INK, INK2, MUTED, SURFACE, style  # noqa: E402
from eval.common import plt as _pyplot  # noqa: E402

plt = _pyplot()

R = ROOT / "results"
OUT = R / "poster"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
GRAY = "#8d8c86"
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11, "axes.labelcolor": INK,
                     "axes.titlecolor": INK, "legend.frameon": False, "legend.fontsize": 10,
                     "figure.facecolor": SURFACE, "lines.linewidth": 2, "lines.solid_capstyle": "round"})
MODEL_NAME = {"siso-187m": "SISO 187M", "mimo-187m": "MIMO 187M", "siso-1.5b": "SISO 1.5B", "mimo-1.5b": "MIMO 1.5B"}
MODEL_COLOR = {"siso-187m": BLUE, "mimo-187m": ORANGE, "siso-1.5b": AQUA, "mimo-1.5b": YELLOW}


def rows(path: Path) -> list[dict]:
    if path.suffix == ".json":
        d = json.loads(path.read_text())
        return d["rows"] if isinstance(d, dict) else d
    return list(csv.DictReader(path.open()))


def have(*paths: Path) -> bool:
    missing = [p for p in paths if not p.exists()]
    if missing:
        print(f"skip: missing {', '.join(str(p.relative_to(ROOT)) for p in missing)}")
    return not missing


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote results/poster/{name}.png/.pdf")


def note(ax, text, x=0.02, y=0.97, **kw):
    ax.text(x, y, text, transform=ax.transAxes, va="top", ha="left", color=INK2, fontsize=9.5, **kw)


# ---------------------------------------------------------------- decay-aware state quantization

def dsq_decay_map():
    models = [m for m in ("mimo-187m", "mimo-1.5b") if (R / f"state_decay_gain_{m}.npy").exists()]
    if not models:
        return
    from matplotlib.colors import LinearSegmentedColormap
    ramp = ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"]
    cmap = LinearSegmentedColormap.from_list("blue", ramp)
    gs = [np.load(R / f"state_decay_gain_{m}.npy") for m in models]
    fig, axes = plt.subplots(1, len(models), figsize=(5.6 * len(models), 4.0),
                             gridspec_kw={"width_ratios": [g.shape[1] for g in gs]} if len(models) > 1 else None)
    axes = np.atleast_1d(axes)
    for ax, m, g in zip(axes, models, gs):
        im = ax.imshow(np.log10(g), cmap=cmap, vmin=0, vmax=3, aspect="auto", interpolation="nearest")
        ax.set_title(f"{MODEL_NAME[m]} ({g.shape[0]} × {g.shape[1]})", loc="left")
        ax.set_xlabel("head")
        ax.set_ylabel("layer")
        ax.tick_params(colors=INK2, labelsize=9)
        for s in ax.spines.values():
            s.set_visible(False)
        note(ax, f"g from {g.min():.0f} to {g.max():.0f}  ({g.max() / g.min():.0f}×)", y=-0.16)
    cb = fig.colorbar(im, ax=list(axes), fraction=0.025, pad=0.02, ticks=[0, 1, 2, 3])
    cb.ax.set_yticklabels(["1", "10", "100", "1000"])
    cb.set_label("error build-up g = 1 / (1 − α²)", color=INK)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=INK2)
    fig.suptitle("Mamba-3 heads specialize: forgetting rates differ by ~600× across heads", x=0.01, ha="left",
                 color=INK, fontsize=13, y=1.03)
    save(fig, "dsq_1_decay_map")


def dsq_sensitivity():
    series = [(R / "state_decay_sens.csv", "MIMO 187M", BLUE), (R / "1.5b" / "state_decay_sens.csv", "MIMO 1.5B", ORANGE)]
    series = [s for s in series if s[0].exists()]
    if not series:
        return
    from eval.common import spearman
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    style(ax)
    for path, name, color in series:
        rr = rows(path)
        g = np.array([float(r["mean_gain"]) for r in rr])
        kl = np.array([float(r["kl"]) for r in rr])
        ax.scatter(g, kl, s=30, color=color, edgecolor=SURFACE, linewidth=1.0, zorder=3,
                   label=f"{name}: {len(rr)} heads, Spearman ρ = {spearman(g, kl):.2f}")
        slope, icpt = np.polyfit(np.log10(g), np.log10(kl), 1)
        xs = np.logspace(np.log10(g.min()), np.log10(g.max()), 50)
        ax.plot(xs, 10 ** icpt * xs ** slope, color=color, linewidth=1.2, alpha=0.6, zorder=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("head's error build-up g (from its decay rate α)")
    ax.set_ylabel("KL vs fp32 when only this head\nis stored at 4 bits")
    ax.set_title("A head's decay rate predicts its quantization sensitivity", loc="left")
    ax.legend(loc="lower right", fontsize=9)
    save(fig, "dsq_2_sensitivity")


def dsq_pareto():
    if not have(R / "state_decay_alloc_sr.csv"):
        return
    rr = rows(R / "state_decay_alloc_sr.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
    for ax, model in zip(axes, ("mimo-187m", "siso-187m")):
        style(ax)
        mr = [r for r in rr if r["model"] == model]
        for kind, color, label, mk in (("uniform", GRAY, "uniform bits (every head the same)", "o"),
                                       ("decay", BLUE, "decay-aware: b = b₀ + ½·log₂ g", "o")):
            pts = sorted((float(r["avg_bits"]), float(r["kl"])) for r in mr if r["kind"] == kind)
            ax.plot(*zip(*pts), color=color, marker=mk, markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5,
                    label=label, zorder=3)
        sh = [(float(r["avg_bits"]), float(r["kl"])) for r in mr if r["kind"] == "shuffled"]
        ax.scatter(*zip(*sh), marker="X", s=70, color=ORANGE, edgecolor=SURFACE, linewidth=1, zorder=4,
                   label="same bits, shuffled across heads (control)")
        ax.set_yscale("log")
        ax.set_xlabel("average bits per state value")
        ax.set_title(MODEL_NAME[model], loc="left")
        # bits saved at equal quality: interpolate uniform's log KL at the decay points
        u = sorted((float(r["avg_bits"]), float(r["kl"])) for r in mr if r["kind"] == "uniform")
        ub, uk = np.array(u).T
        d = sorted((float(r["avg_bits"]), float(r["kl"])) for r in mr if r["kind"] == "decay")
        saved = [np.interp(-np.log(k), -np.log(uk), ub) - b for b, k in d if uk.min() <= k <= uk.max()]
        note(ax, f"≈{np.median(saved):.1f} bits saved at equal KL", x=0.45, y=0.97)
    axes[0].set_ylabel("KL vs fp32 state (WikiText)")
    axes[0].legend(loc="lower left", fontsize=9)
    fig.suptitle("Spending bits where error accumulates: same quality with ~2 fewer bits", x=0.01, ha="left",
                 color=INK, fontsize=13, y=1.02)
    save(fig, "dsq_3_pareto")


def kernel_rows():
    out = []
    for f in [R / "state_decay_kernel.json"] + sorted(R.glob("state_decay_kernel_1.5b*.json")):
        if f.exists():
            out += [r for r in rows(f) if r["rounding"] == "stochastic"]
    return out


def dsq_kernel_quality():
    rr = kernel_rows()
    if not rr:
        print("skip: no state_decay_kernel*.json")
        return
    models = [m for m in ("siso-187m", "mimo-187m", "siso-1.5b", "mimo-1.5b") if any(r["model"] == m for r in rr)]
    cfgs = [("int8", "int8 everywhere", GRAY), ("int8 + int4 fastest 40%", "int4 for the fastest-decaying 40% of heads", BLUE),
            ("int8 + int4 random 40%", "int4 for a random 40% of heads (control)", ORANGE)]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    style(ax)
    w = 0.26
    for j, (cfg, label, color) in enumerate(cfgs):
        xs, ys = [], []
        for i, m in enumerate(models):
            r = next((r for r in rr if r["model"] == m and r["config"] == cfg), None)
            if r:
                xs.append(i + (j - 1) * w)
                ys.append(max(float(r["dnll"]), 1e-4))
        ax.bar(xs, ys, width=w - 0.03, color=color, label=label, zorder=3)
        for x, y in zip(xs, ys):
            ax.text(x, y * 1.15, f"{y:.3f}", ha="center", va="bottom", fontsize=7.5, color=INK2, rotation=90)
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 30)
    ax.set_xticks(range(len(models)), [MODEL_NAME[m] for m in models])
    ax.set_ylabel("ΔNLL vs fp32 state (nats/token)")
    ax.set_title("Real quantized-state kernel, WikiText", loc="left")
    note(ax, "187M: 4 × 4096 tokens, 1.5B: 2 × 4096", x=0.0, y=-0.12)
    ax.legend(loc="upper left", fontsize=8.5)
    # state memory per sequence
    style(ax2)
    mem = []
    for m in models:
        r8 = next(r for r in rr if r["model"] == m and r["config"] == "int8")
        r4 = next(r for r in rr if r["model"] == m and r["config"] == "int8 + int4 fastest 40%")
        mem.append((float(r8["fp32_state_mb_per_seq"]), float(r8["state_mb_per_seq"]), float(r4["state_mb_per_seq"])))
    mem = np.array(mem)
    for j, (label, color) in enumerate((("fp32 state", GRAY), ("int8", BLUE), ("int8 + int4 fastest 40%", AQUA))):
        ys = np.arange(len(models)) + (j - 1) * w
        ax2.barh(ys, mem[:, j], height=w - 0.03, color=color, label=label, zorder=3)
        for y, v in zip(ys, mem[:, j]):
            ax2.text(v * 1.02 + 0.3, y, f"{v:.1f}", va="center", fontsize=8, color=INK2)
    ax2.set_yticks(range(len(models)), [MODEL_NAME[m] for m in models])
    ax2.invert_yaxis()
    ax2.set_xlabel("recurrent state, MB per sequence")
    ax2.set_title(f"State memory: {mem[:, 0].mean() / mem[:, 2].mean():.1f}× smaller", loc="left")
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.set_xlim(0, mem.max() * 1.18)
    save(fig, "dsq_4_kernel_quality")


def dsq_throughput():
    files = [f for f in [R / "state_decay_throughput.json"] + sorted(R.glob("state_decay_throughput_1.5b*.json")) if f.exists()]
    if not files:
        print("skip: no throughput results")
        return
    rr = [r for f in files for r in rows(f)]
    # results/state_decay_throughput.json was written with older config names
    base = {"fp32 state, fused kernel", "fp32 fused (before)"}
    best = {"int8 + int4 fastest 40%", "int8+int4 40%", "int8 + int4 40%"}
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    style(ax)
    ax.axhline(1, color=MUTED, linewidth=1)
    for m in ("siso-187m", "mimo-187m", "siso-1.5b", "mimo-1.5b"):
        mr = [r for r in rr if r["model"] == m]
        bs = sorted({int(r["batch"]) for r in mr})
        pts = []
        for b in bs:
            f0 = [float(r["ms_per_step"]) for r in mr if int(r["batch"]) == b and r["config"] in base]
            f1 = [float(r["ms_per_step"]) for r in mr if int(r["batch"]) == b and r["config"] in best]
            if f0 and f1:
                pts.append((b, f0[0] / f1[0]))
        if pts:
            ax.plot(*zip(*pts), color=MODEL_COLOR[m], marker="o", markersize=7, markeredgecolor=SURFACE,
                    markeredgewidth=1.5, label=MODEL_NAME[m], zorder=3)
            ax.annotate(f"{pts[-1][1]:.2f}×", pts[-1], xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=9, color=INK2)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 16, 32, 64, 128], ["1", "4", "16", "32", "64", "128"])
    ax.set_xlabel("decode batch size (sequences)")
    ax.set_ylabel("decode speedup vs fp32 state")
    ax.set_title("Smaller state → faster batched decoding", loc="left")
    note(ax, "int8 + int4 (fastest 40%) state kernel,\ncompiled pipelined decode, M4 Pro", y=0.97)
    ax.legend(loc="lower right", fontsize=9)
    save(fig, "dsq_5_throughput")


def dsq_stability():
    files = [f for f in (R / "state_decay_stability.json", R / "state_decay_stability_1.5b.json") if f.exists()]
    if not files:
        print("skip: no stability results")
        return
    data = [json.loads(f.read_text()) for f in files]
    rr = [r for d in data for r in d["rows"]]
    ph = {k: v for d in data for k, v in d["per_head_gain"].items()}
    corpora = ["WikiText test", "Python source code", "shuffled WikiText tokens", "uniform random tokens", "one phrase repeated"]
    models = [m for m in ("siso-187m", "mimo-187m", "siso-1.5b", "mimo-1.5b") if any(r["model"] == m for r in rr)]
    fig, (ax, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw={"width_ratios": [1.2, 1.2, 1]})
    for a, key, xlabel, lim in ((ax, "spearman_vs_cal", "rank correlation of per-head g with calibration", (0.95, 1.0)),
                                (ax2, "int4_overlap", "int4 heads chosen = calibration's (%)", (85, 100))):
        style(a)
        for k, m in enumerate(models):
            for i, c in enumerate(corpora):
                v = [float(r[key]) * (100 if key == "int4_overlap" else 1) for r in rr if r["model"] == m and r["corpus"] == c]
                if v:
                    a.scatter(np.mean(v), i + (k - (len(models) - 1) / 2) * 0.14, s=55, color=MODEL_COLOR[m],
                              edgecolor=SURFACE, linewidth=1.2, zorder=3, label=MODEL_NAME[m] if i == 0 else None)
        a.set_yticks(range(len(corpora)), corpora if a is ax else [""] * len(corpora))
        a.invert_yaxis()
        a.set_xlim(*lim)
        a.set_xlabel(xlabel)
    ax.legend(loc="upper left", fontsize=8.5)
    ax.set_title("Calibrated once on WikiText train; tested on…", loc="left")
    # scatter: calibration g vs random-token g, biggest model available
    m = models[-1]
    style(ax3)
    gc = np.array(ph[f"{m}/calibration"])
    gr = np.array(ph[f"{m}/uniform random tokens/0"])
    fast = np.zeros(gc.size, bool)
    fast[np.argsort(gc)[:int(round(0.4 * gc.size))]] = True
    ax3.scatter(gc[~fast], gr[~fast], s=12, color=BLUE, alpha=0.7, edgecolor="none", label="int8 heads", zorder=3)
    ax3.scatter(gc[fast], gr[fast], s=12, color=ORANGE, alpha=0.7, edgecolor="none", label="int4 heads (fastest 40%)", zorder=3)
    lo, hi = 0.8, max(gc.max(), gr.max()) * 1.3
    ax3.plot([lo, hi], [lo, hi], color=MUTED, linewidth=1, zorder=2)
    ax3.set_xscale("log")
    ax3.set_yscale("log")
    ax3.set_xlim(lo, hi)
    ax3.set_ylim(lo, hi)
    ax3.set_xlabel("g on WikiText (calibration)")
    ax3.set_ylabel("g on uniformly random tokens")
    ax3.set_title(f"{MODEL_NAME[m]}: g is a property of the head", loc="left")
    ax3.legend(loc="upper left", fontsize=8.5, markerscale=1.8)
    save(fig, "dsq_6_stability")


# ---------------------------------------------------------------- Mamba-3 analysis

def mamba_spec_decode():
    f = R / "1.5b" / "spec_decode.csv"
    if not have(f):
        return
    rr = rows(f)
    W8, W4 = "W8 all (tied)", "W4 blocks, emb W4 + lm_head W8 (untied)"
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.1, 1]})
    style(ax)
    ax.axhline(1, color=MUTED, linewidth=1)
    for m, draft, color, label in (("mimo-1.5b", W4, BLUE, "MIMO, W4 draft"), ("siso-1.5b", W4, ORANGE, "SISO, W4 draft"),
                                   ("mimo-1.5b", W8, AQUA, "MIMO, W8 draft"), ("siso-1.5b", W8, YELLOW, "SISO, W8 draft")):
        pts = sorted((int(r["k"]), float(r["speedup"]), float(r["acceptance"])) for r in rr
                     if r["model"] == m and r["draft"] == draft and r["sync"] == "True" and r["rollback"] == "recompute")
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, marker="o", markersize=7, markeredgecolor=SURFACE,
                markeredgewidth=1.5, label=label, zorder=3)
        ax.annotate(f"{pts[-1][1]:.2f}×", (pts[-1][0], pts[-1][1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK2)
    ax.set_xticks([2, 4, 8])
    ax.set_xlim(1.5, 9.3)
    ax.set_ylim(0.95, 1.6)
    ax.set_xlabel("draft length k (tokens proposed per round)")
    ax.set_ylabel("speedup over greedy decoding")
    ax.set_title("Self-speculative decoding, 1.5B, quantized self-draft", loc="left")
    ax.legend(loc="upper left", fontsize=9, ncol=2)
    note(ax, "at 187M: no speedup (best 0.94×): the draft is\nbarely cheaper when decode is overhead-bound",
         y=0.14)
    # rollback strategies
    style(ax2)
    rbs = [("recompute", "recompute accepted tokens"), ("rebuild", "rebuild from scan inputs"),
           ("states", "store every step's state")]
    models = ["siso-1.5b", "mimo-1.5b"]
    w = 0.26
    for j, (rb, label) in enumerate(rbs):
        xs = np.arange(len(models)) + (j - 1) * w
        ys = [next(float(r["speedup"]) for r in rr if r["model"] == m and r["draft"] == W4 and r["sync"] == "True"
                   and r["rollback"] == rb and r["k"] == "4") for m in models]
        ax2.bar(xs, ys, width=w - 0.03, color=(BLUE, ORANGE, GRAY)[j], label=label, zorder=3)
        for x, y in zip(xs, ys):
            ax2.text(x, y + 0.02, f"{y:.2f}×", ha="center", va="bottom", fontsize=8.5, color=INK2)
    ax2.axhline(1, color=INK2, linewidth=1)
    ax2.set_xticks(range(len(models)), [MODEL_NAME[m] for m in models])
    ax2.set_ylim(0, 2.1)
    ax2.set_ylabel("speedup (W4 draft, k = 4)")
    ax2.set_title("Rolling back a recurrent state after a rejection", loc="left")
    ax2.legend(loc="upper left", fontsize=8.5)
    save(fig, "mamba_spec_decode")


def mamba_kernels():
    fs = [R / "kernels_baseline.csv", R / "1.5b" / "kernels_baseline.csv"]
    if not have(*fs):
        return
    rr = [r for f in fs for r in rows(f)]
    impls = [("mlx-lm PR #1021", "mlx-lm port (baseline)", GRAY), ("op-by-op", "ours, op-by-op MLX", BLUE),
             ("kernels", "ours + fused Metal kernels", ORANGE)]
    phases = [("prefill", 1024, 1, "prefill, 1024 tokens"), ("decode pipelined", 128, 1, "decode, batch 1"),
              ("decode pipelined", 128, 16, "decode, batch 16")]
    models = ["siso-187m", "mimo-187m", "siso-1.5b", "mimo-1.5b"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.0))
    for ax, (ph, L, B, title) in zip(axes, phases):
        style(ax)
        w = 0.26
        for j, (impl, label, color) in enumerate(impls):
            xs = np.arange(len(models)) + (j - 1) * w
            ys = [next(float(r["tokens_per_s"]) for r in rr if r["model"] == m and r["impl"] == impl and r["phase"] == ph
                       and int(r["L"]) == L and int(r["batch"]) == B) for m in models]
            ax.bar(xs, ys, width=w - 0.03, color=color, label=label, zorder=3)
            if impl == "kernels":
                base = [next(float(r["tokens_per_s"]) for r in rr if r["model"] == m and r["impl"] == impls[0][0]
                             and r["phase"] == ph and int(r["L"]) == L and int(r["batch"]) == B) for m in models]
                for x, y, b in zip(xs, ys, base):
                    ax.text(x, y * 1.08, f"{y / b:.0f}×" if y / b >= 10 else f"{y / b:.1f}×", ha="center", va="bottom",
                            fontsize=8.5, color=INK)
        ax.set_yscale("log")
        from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
        ax.yaxis.set_major_locator(LogLocator(base=10))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks(range(len(models)), [MODEL_NAME[m] for m in models], fontsize=9)
        ax.set_title(title, loc="left")
        ax.set_ylim(top=ax.get_ylim()[1] * 2.5)
    axes[0].set_ylabel("tokens / s (log scale)")
    for a in axes[1:]:
        a.set_ylim(bottom=40)
    axes[0].legend(loc="upper right", fontsize=8.5)
    fig.suptitle("Throughput on Apple M4 Pro (labels: speedup of ours + kernels over the mlx-lm port)", x=0.01, ha="left",
                 color=INK, fontsize=13, y=1.03)
    save(fig, "mamba_kernels")


def mamba_decode_breakdown():
    fs = [R / "kernels_breakdown.csv", R / "1.5b" / "kernels_breakdown.csv"]
    if not have(*fs):
        return
    rr = [r for f in fs for r in rows(f) if r["part"] == "decode"]
    order = [(m, i) for m in ("mimo-187m", "mimo-1.5b") for i in ("op-by-op", "kernels")]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    style(ax)
    ax.grid(axis="y", visible=False)
    labels = []
    for y, (m, impl) in enumerate(order):
        r = next(r for r in rr if r["model"] == m and r["impl"] == impl)
        core, head = float(r["ssm_core_ms"]), float(r["lm_head_ms"])
        rest = float(r["without_ssm_core_ms"]) - head
        left = 0
        for v, color, lab in ((core, ORANGE, "SSM core (state update + readout)"), (rest, BLUE, "projections, norms, conv"),
                              (head, GRAY, "LM head")):
            ax.barh(y, v, left=left, height=0.6, color=color, edgecolor=SURFACE, linewidth=2, zorder=3,
                    label=lab if y == 0 else None)
            left += v
        ax.text(left + 0.15, y, f"{left:.1f} ms  (SSM core {core / left:.0%})", va="center", fontsize=9, color=INK2)
        labels.append(f"{MODEL_NAME[m]}, {'fused kernels' if impl == 'kernels' else 'op-by-op'}")
    ax.set_yticks(range(len(order)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 22)
    ax.set_xlabel("ms per decode step (batch 1)")
    ax.set_title("Where decode time goes: after fusion, weights dominate at batch 1", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), fontsize=9, ncol=3)
    save(fig, "mamba_decode_breakdown")


if __name__ == "__main__":
    for fn in (dsq_decay_map, dsq_sensitivity, dsq_pareto, dsq_kernel_quality, dsq_throughput, dsq_stability,
               mamba_spec_decode, mamba_kernels, mamba_decode_breakdown):
        fn()
