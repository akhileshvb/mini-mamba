"""MIMO rank pruning without retraining (mamba3-mimo-187m).

    python -m eval.rank_prune [--out results/]

1. Per-head, greedy: remove rank components (layer, head, rank) in increasing order of their
   measured single-component ablation KL (results/rank_contrib.csv, eval/rank_study.py); removal =
   mimo_x[h, r] = mimo_o[h, r] = 0 (the ablation of rank_study). Cumulative KL(full || pruned) and
   ΔNLL at removed fractions 0.05 ... 0.75 of the 12 x 24 x 4 = 1152 components. Quality only: a
   per-head variable rank has no efficient kernel here (every head of a layer shares the chunk
   matmuls, rank folded into time), so masked components still cost compute.
2. Per-layer budgets (what can be timed): per layer, rank r's importance = Σ_heads single-component
   KL. Remove (layer, rank) pairs in increasing importance, keeping ≥ 1 rank per layer, for the same
   fractions (rounded to whole ranks of a layer: 48 pairs). Structural truncation (in_proj B/C rows,
   B/C biases, mimo_x/z/o of the dropped ranks removed; Config.layer_ranks), so compute shrinks.
   Quality as in 1, plus chunked prefill at 1024 / 4096 and compiled decode, native_bf16.
Quality: fp32 + wrap (QUANT_PREC), WikiText-103 test, 2 windows of 2048 (skip 4), vs the full model.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import numpy as np

from eval.bench import bench_decode, bench_prefill, weight_bytes
from eval.common import windows, write_csv, write_json
from eval.wquant import Evaluator
from mamba3 import model as M

FRACTIONS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.625, 0.75)


def component_kl(path: Path, L: int, H: int, R: int) -> np.ndarray:
    kl = np.zeros((L, H, R))
    with open(path) as f:
        for row in csv.DictReader(f):
            kl[int(row["layer"]), int(row["head"]), int(row["rank"])] = float(row["kl"])
    return kl


def mask_components(p, comps) -> dict:
    q = dict(p)
    by_layer = {}
    for i, h, r in comps:
        by_layer.setdefault(i, []).append((h, r))
    for i, hr in by_layer.items():
        for name in ("mimo_x", "mimo_o"):
            k = f"backbone.layers.{i}.mixer.{name}"
            m = np.ones(p[k].shape, np.float32)
            for h, r in hr:
                m[h, r] = 0
            q[k] = p[k] * mx.array(m)
    mx.eval(q)
    return q


def truncate_layers(cfg, p, keep: list[list[int]]):
    """Structural per-layer rank truncation: layer i keeps ranks keep[i]."""
    N, G = cfg.d_state, cfg.ngroups
    b = np.cumsum([0] + cfg.split_sizes)
    q = dict(p)
    for i, kp in enumerate(keep):
        pre = f"backbone.layers.{i}.mixer"
        rows = list(range(int(b[0]), int(b[2])))
        for sl in (2, 3):
            rows += [int(b[sl]) + r * G * N + j for r in kp for j in range(G * N)]
        rows += list(range(int(b[4]), int(b[8])))
        q[f"{pre}.in_proj.weight"] = p[f"{pre}.in_proj.weight"][mx.array(rows)]
        idx = mx.array(kp)
        for name in ("B_bias", "C_bias", "mimo_x", "mimo_z", "mimo_o"):
            q[f"{pre}.{name}"] = p[f"{pre}.{name}"][:, idx]
    mx.eval(q)
    ranks = tuple(len(k) for k in keep)
    return replace(cfg, mimo_rank=max(ranks), layer_ranks=ranks), q


def layer_budget(imp: np.ndarray, n_remove: int) -> list[list[int]]:
    """imp: (L, R) summed importance. Remove the n_remove least important (layer, rank) pairs,
    keeping >= 1 rank per layer. Returns, per layer, the kept ranks (sorted)."""
    L, R = imp.shape
    removed = {i: set() for i in range(L)}
    for flat in np.argsort(imp, axis=None):
        if n_remove == 0:
            break
        i, r = divmod(int(flat), R)
        if len(removed[i]) < R - 1:
            removed[i].add(r)
            n_remove -= 1
    return [sorted(set(range(R)) - removed[i]) for i in range(L)]


def main(args):
    mx.set_cache_limit(2 * 2**30)
    cfg, p = M.load_model("weights/mimo-187m-mlx")
    L, H, R = cfg.n_layer, cfg.nheads, cfg.mimo_rank
    kl1 = component_kl(args.out / "rank_contrib.csv", L, H, R)
    ev = Evaluator(cfg, p, windows(2049, 2, skip=4))
    order = [np.unravel_index(int(k), kl1.shape) for k in np.argsort(kl1, axis=None)]
    rows = []
    for f in FRACTIONS:
        n = int(round(f * kl1.size))
        comps = order[:n]
        r = ev(f"per-head greedy, {n} of {kl1.size} components removed", mask_components(p, comps))
        rows.append({"kind": "per-head (masked)", "fraction_removed": n / kl1.size, "components_removed": n,
                     "sum_single_kl_removed": float(sum(kl1[c] for c in comps)),
                     "mean_kl": r["mean_kl"], "mean_dnll": r["mean_dnll"]})

    bf_cfg, bf_p = M.load_model("weights/mimo-187m-mlx", prec=M.NATIVE_BF16)
    imp = kl1.sum(axis=1)                                     # (L, R)
    full = {"decode_ms": bench_decode(bf_cfg, bf_p, M.NATIVE_BF16, compiled=True)["median_ms"],
            **{f"prefill{n}_ms": bench_prefill(bf_cfg, bf_p, M.NATIVE_BF16, n, reps=3)["median_s"] * 1e3 for n in (1024, 4096)}}
    rows.append({"kind": "per-layer (structural)", "fraction_removed": 0.0, "ranks": "4" * L, **full,
                 "mean_kl": 0.0, "mean_dnll": 0.0, "weight_mb": weight_bytes(bf_p)["total"] / 1e6})
    print("full:", full, flush=True)
    for f in FRACTIONS:
        n = int(round(f * L * R))
        if n > L * (R - 1):
            continue
        keep = layer_budget(imp, n)
        c, q = truncate_layers(cfg, p, keep)
        r = ev(f"per-layer ranks {''.join(str(len(k)) for k in keep)}", q, cfg=c)
        cb, qb = truncate_layers(bf_cfg, bf_p, keep)
        t = {"decode_ms": bench_decode(cb, qb, M.NATIVE_BF16, compiled=True)["median_ms"],
             **{f"prefill{m}_ms": bench_prefill(cb, qb, M.NATIVE_BF16, m, reps=3)["median_s"] * 1e3 for m in (1024, 4096)}}
        rows.append({"kind": "per-layer (structural)", "fraction_removed": n / (L * R), "ranks": "".join(str(len(k)) for k in keep),
                     "kept": " ".join(",".join(map(str, k)) for k in keep), "mean_kl": r["mean_kl"],
                     "mean_dnll": r["mean_dnll"], **t, "weight_mb": weight_bytes(qb)["total"] / 1e6})
        print(f"  timings {t}", flush=True)
        mx.clear_cache()
    write_json(args.out / "rank_prune.json", {"meta": {"model": "mimo-187m", "quality": "fp32+wrap, 2 x 2048 test windows",
                                                        "timing": "native_bf16, compiled decode, chunked prefill"},
                                               "rows": rows})
    write_csv(args.out / "rank_prune.csv", rows)
    plot(rows, args.out / "rank_prune.png")


def plot(rows, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from eval.angle_drift import INK, INK2, SURFACE
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), facecolor=SURFACE)
    for kind, c in (("per-head (masked)", "#2a6fdb"), ("per-layer (structural)", "#e8710a")):
        pts = [r for r in rows if r["kind"] == kind]
        axes[0].plot([r["fraction_removed"] for r in pts], [r["mean_dnll"] for r in pts], "o-", color=c, lw=2, ms=4, label=kind)
    axes[0].set_xlabel("fraction of rank components removed", color=INK2)
    axes[0].set_ylabel("ΔNLL (nats/token)", color=INK2)
    axes[0].legend(frameon=False, fontsize=8)
    pts = [r for r in rows if r["kind"] == "per-layer (structural)"]
    axes[1].plot([r["fraction_removed"] for r in pts], [r["prefill4096_ms"] for r in pts], "o-", color="#e8710a", lw=2, ms=4)
    axes[1].set_xlabel("fraction of (layer, rank) pairs removed", color=INK2)
    axes[1].set_ylabel("prefill 4096 tokens (ms, bf16)", color=INK2)
    for ax in axes:
        ax.set_facecolor(SURFACE)
        ax.tick_params(colors=INK2)
    axes[0].set_title("MIMO rank pruning, no retraining", color=INK, loc="left")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    print(f"wrote {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("results"))
    main(ap.parse_args())
