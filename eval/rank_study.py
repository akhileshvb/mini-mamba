"""MIMO rank contributions (prelude to rank pruning), mamba3-mimo-187m, WikiText-103, fp32, wrap on.

    python -m eval.rank_study [--out results/]

1. Contribution norms. The mixer output is out_proj(Σ_r c_r) with c_r = mimo_o[r] ⊙ y_r ⊙ silu(z ⊙
   mimo_z[r]) (docs/mamba3_math.md §9); out_proj is linear, so head h's rank r adds
   out_proj[:, h] c_{r,h} to the mixer output. Reported per (layer, head, rank): RMS over tokens of
   ‖out_proj[:, h] c_{r,h}‖₂, and that divided by the RMS of the layer's whole mixer output.
2. Ablation: remove one rank component, as pruning would: zero mimo_x[h, r] (rank r's input to the
   state and its D skip) and mimo_o[h, r] (its output). Per (layer, head, rank), on 2 windows of
   2079 positions: mean KL(full || ablated) and mean ΔNLL. Per (layer, rank) (all heads of the
   layer at once), on 4 windows.
Outputs: results/rank_contrib.csv (per head), rank_contrib_layer.csv, rank_contrib.json,
rank_contrib.png (heatmaps).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from eval.common import QUANT_PREC, kl_dnll_per_position, windows, write_csv, write_json
from mamba3 import model as M

WIN, SKIP = 2080, 2


def spearman(x, y) -> float:
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def forward(cfg, p, ids, record=None):
    fh, _, _ = M.forward_chunked(cfg, p, mx.array(ids), prec=QUANT_PREC, record=record, logits=False)
    mx.eval(fh)
    return fh


def contribution_norms(cfg, p, ids) -> tuple[np.ndarray, np.ndarray]:
    """(L, H, R) RMS-over-tokens norm of each rank's term in the mixer output, and the same divided
    by the RMS norm of the full mixer output. One window at a time: a recorded forward keeps every
    layer's full-sequence intermediates alive (~3 GB per 2080-token window for MIMO)."""
    H, P, R = cfg.nheads, cfg.headdim, cfg.mimo_rank
    sq, tot = np.zeros((cfg.n_layer, H, R)), np.zeros(cfg.n_layer)
    for w in range(ids.shape[0]):
        rec = {}
        forward(cfg, p, ids[w:w + 1], record=rec)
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


def main(args):
    mx.set_cache_limit(2 * 2**30)   # MLX keeps freed buffers for reuse; bound that pool
    cfg, p = M.load_model("weights/mimo-187m-mlx")
    ev_head = windows(WIN, 2, skip=SKIP)
    ev_layer = windows(WIN, 4, skip=SKIP)
    norm, rel = contribution_norms(cfg, p, ev_layer)
    fh_h, fh_l = forward(cfg, p, ev_head), forward(cfg, p, ev_layer)

    layer_rows = []
    for i in range(cfg.n_layer):
        for r in range(cfg.mimo_rank):
            kl, d = kl_dnll_per_position(p, fh_l, forward(cfg, ablate(p, i, r, None), ev_layer), ev_layer)
            layer_rows.append({"layer": i, "rank": r, "kl": float(kl.mean()), "dnll": float(d.mean()),
                               "norm_rel_sum_heads": float(rel[i, :, r].sum())})
        print(f"L{i}: rank KL " + " ".join(f"{row['kl']:.4f}" for row in layer_rows[-cfg.mimo_rank:]))

    rows, kl_h, t0 = [], np.zeros_like(norm), time.time()
    for i in range(cfg.n_layer):
        for h in range(cfg.nheads):
            for r in range(cfg.mimo_rank):
                kl, d = kl_dnll_per_position(p, fh_h, forward(cfg, ablate(p, i, r, h), ev_head), ev_head)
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
    plot(cfg, norm, rel, kl_h, layer_rows, args.out / "rank_contrib.png")


def plot(cfg, norm, rel, kl_h, layer_rows, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from eval.angle_drift import INK, INK2, SURFACE
    L, H, R = norm.shape
    fig, axes = plt.subplots(3, 1, figsize=(13, 11), facecolor=SURFACE,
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
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    print(f"wrote {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("results"))
    main(ap.parse_args())
