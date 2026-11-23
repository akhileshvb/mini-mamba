"""MIMO rank (R = 4) studies, mamba3-mimo-187m, WikiText-103, fp32 + wrapped angles.

    python -m eval.rank contrib   # per (layer, head, rank): contribution norm and one-component ablation KL
    python -m eval.rank prune     # pruning without retraining: per-head (masked) and per-layer (structural, timed)

Removing a rank component (layer i, head h, rank r) = mimo_x[h, r] = mimo_o[h, r] = 0. Per-layer
pruning removes (layer, rank) pairs in order of summed single-component KL (results/rank_contrib.csv,
so run contrib first), keeping >= 1 rank per layer, and truncates the weights (Config.layer_ranks).
A per-head variable rank has no efficient kernel here, so masked components still cost compute.
"""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import numpy as np

from eval.bench import bench_decode, bench_prefill, weight_bytes
from eval.common import (INK, INK2, SURFACE, Evaluator, kl_dnll_per_position, plt, save, spearman, windows,
                         write_csv, write_json)
from mamba3 import model as M
from mamba3.quant import QUANT_PREC, forward_hidden

WIN, SKIP = 2080, 2


def contribution_norms(cfg, p, ids) -> tuple[np.ndarray, np.ndarray]:
    """(L, H, R) RMS-over-tokens norm of each rank's term in the mixer output, and the same divided
    by the RMS norm of the full mixer output. One window at a time: a recorded forward keeps every
    layer's full-sequence intermediates alive (~3 GB per 2080-token window for MIMO)."""
    H, P, R = cfg.nheads, cfg.headdim, cfg.mimo_rank
    sq, tot = np.zeros((cfg.n_layer, H, R)), np.zeros(cfg.n_layer)
    for w in range(ids.shape[0]):
        rec = {}
        forward_hidden(cfg, p, ids[w:w + 1], record=rec)
        for i in range(cfg.n_layer):
            pre = f"backbone.layers.{i}.mixer"
            c = rec[f"{pre}.rank_out"]                               # (1, L, R, H, P)
            W = p[f"{pre}.out_proj.weight"]                          # (D, H*P)
            tot[i] += float(mx.mean(mx.sum(mx.square(rec[f"{pre}.out0"]), axis=-1)))
            for h in range(H):
                out = c[:, :, :, h] @ W[:, h * P:(h + 1) * P].T       # (1, L, R, D)
                sq[i, h] += np.array(mx.mean(mx.sum(mx.square(out), axis=-1), axis=(0, 1)))
        del rec
        mx.clear_cache()
    norm = np.sqrt(sq / ids.shape[0])
    return norm, norm / np.sqrt(tot / ids.shape[0])[:, None, None]


def ablate(p, layer: int, rank: int, head: int | None):
    q = dict(p)
    for name in ("mimo_x", "mimo_o"):
        k = f"backbone.layers.{layer}.mixer.{name}"
        mask = np.ones(p[k].shape, np.float32)
        if head is None:
            mask[:, rank] = 0
        else:
            mask[head, rank] = 0
        q[k] = p[k] * mx.array(mask)
    return q


def main_contrib(args):
    cfg, p = M.load_model("weights/mimo-187m-mlx")
    ev_head = windows(WIN, 2, skip=SKIP)
    ev_layer = windows(WIN, 4, skip=SKIP)
    norm, rel = contribution_norms(cfg, p, ev_layer)
    fh_h, fh_l = forward_hidden(cfg, p, ev_head), forward_hidden(cfg, p, ev_layer)

    layer_rows = []
    for i in range(cfg.n_layer):
        for r in range(cfg.mimo_rank):
            kl, d = kl_dnll_per_position(p, fh_l, forward_hidden(cfg, ablate(p, i, r, None), ev_layer), ev_layer)
            layer_rows.append({"layer": i, "rank": r, "kl": float(kl.mean()), "dnll": float(d.mean()),
                               "norm_rel_sum_heads": float(rel[i, :, r].sum())})
        print(f"L{i}: rank KL " + " ".join(f"{row['kl']:.4f}" for row in layer_rows[-cfg.mimo_rank:]))

    rows, kl_h, t0 = [], np.zeros_like(norm), time.time()
    for i in range(cfg.n_layer):
        for h in range(cfg.nheads):
            for r in range(cfg.mimo_rank):
                kl, d = kl_dnll_per_position(p, fh_h, forward_hidden(cfg, ablate(p, i, r, h), ev_head), ev_head)
                kl_h[i, h, r] = kl.mean()
                rows.append({"layer": i, "head": h, "rank": r, "norm": float(norm[i, h, r]),
                             "norm_rel": float(rel[i, h, r]), "kl": float(kl.mean()), "dnll": float(d.mean())})
        print(f"L{i} heads done ({time.time() - t0:.0f}s): max KL {kl_h[i].max():.4f}, "
              f"rank shares of KL {np.round(kl_h[i].sum(0) / kl_h[i].sum(), 3)}")

    rho = spearman(norm.ravel(), kl_h.ravel())
    within = [spearman(norm[i, h], kl_h[i, h]) for i in range(cfg.n_layer) for h in range(cfg.nheads)]
    summary = {
        "model": "mimo-187m", "precision": QUANT_PREC.name,
        "ablation": "rank r of head h removed: mimo_x[h, r] = mimo_o[h, r] = 0",
        "windows": {"per_head": f"2 x {WIN - 1}", "per_layer": f"4 x {WIN - 1}", "norms": f"4 x {WIN - 1}"},
        "spearman_norm_vs_kl_all": rho,
        "spearman_norm_vs_kl_within_head_mean": float(np.nanmean(within)),
        "kl_share_by_rank_index": (kl_h.sum((0, 1)) / kl_h.sum()).tolist(),
        "kl_sorted_rank_share": (np.sort(kl_h, axis=2)[..., ::-1].sum((0, 1)) / kl_h.sum()).tolist(),
        "fraction_of_rank_components_with_kl_below_1e-4": float((kl_h < 1e-4).mean()),
        "fraction_with_kl_below_1e-3": float((kl_h < 1e-3).mean()),
    }
    print(summary)
    write_csv(args.out / "rank_contrib.csv", rows)
    write_csv(args.out / "rank_contrib_layer.csv", layer_rows)
    write_json(args.out / "rank_contrib.json", {"summary": summary, "layer_rows": layer_rows})
    plot_contrib(cfg, norm, rel, kl_h, layer_rows, args.out / "rank_contrib.png")


def plot_contrib(cfg, norm, rel, kl_h, layer_rows, path: Path):
    from matplotlib.colors import LogNorm
    L, H, R = norm.shape
    fig, axes = plt().subplots(3, 1, figsize=(13, 11), facecolor=SURFACE,
                             gridspec_kw={"height_ratios": [1, 1, 0.75]})
    # columns: head-major, rank-minor (h0r0..h0r3, h1r0, ...)
    for ax, data, title, lab in ((axes[0], rel.reshape(L, H * R), "rank contribution norm / mixer output norm", "relative norm"),
                                 (axes[1], np.maximum(kl_h.reshape(L, H * R), 1e-6), "KL(full || rank removed), per head and rank", "KL (nats)")):
        im = ax.imshow(data, aspect="auto", cmap="Blues", norm=LogNorm(vmin=max(data.min(), 1e-6), vmax=data.max()),
                       interpolation="nearest")
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.set_ylabel("layer", color=INK2)
        ax.set_xticks(np.arange(0, H * R, R) + (R - 1) / 2)
        ax.set_xticklabels([str(h) for h in range(H)], fontsize=7, color=INK2)
        ax.set_xlabel("head (4 columns each: rank 0-3)", color=INK2, fontsize=9)
        for x in np.arange(R, H * R, R) - 0.5:
            ax.axvline(x, color=SURFACE, linewidth=0.8)
        fig.colorbar(im, ax=ax, label=lab, pad=0.01)
    lk = np.array([[r["kl"] for r in layer_rows if r["layer"] == i] for i in range(L)])
    im = axes[2].imshow(np.maximum(lk.T, 1e-6), aspect="auto", cmap="Blues", norm=LogNorm(), interpolation="nearest")
    axes[2].set_title("KL(full || rank r removed in every head of the layer)", color=INK, fontsize=11, loc="left")
    axes[2].set_xlabel("layer", color=INK2)
    axes[2].set_ylabel("rank", color=INK2)
    axes[2].set_xticks(range(L))
    for (r, i), v in np.ndenumerate(lk.T):
        axes[2].text(i, r, f"{v:.3f}", ha="center", va="center", fontsize=7, color=INK if v < lk.max() / 3 else SURFACE)
    fig.colorbar(im, ax=axes[2], label="KL (nats)", pad=0.01)
    fig.subplots_adjust(hspace=0.45)
    save(fig, path)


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


def main_prune(args):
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
    plot_prune(rows, args.out / "rank_prune.png")


def plot_prune(rows, path: Path):
    fig, axes = plt().subplots(1, 2, figsize=(11, 3.8), facecolor=SURFACE)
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
    save(fig, path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("study", choices=["contrib", "prune"])
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    mx.set_cache_limit(2 * 2**30)
    {"contrib": main_contrib, "prune": main_prune}[args.study](args)


if __name__ == "__main__":
    main()
