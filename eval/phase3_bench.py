"""Phase-3 quick measurement: decode cost of MIMO at rank 4 / 2 / 1 and of 4-bit-weight drafts.

    python -m eval.phase3_bench [--out results/]

Configs, all native_bf16, compiled decode (M.compile_step), median ms/token over 256 tokens after
a 128-token prefill (eval/bench.py:bench_decode), plus chunked prefill at 1024 / 4096:
  * siso-187m; mimo-187m at R = 4, 2, 1. Rank truncation is structural: B/C in_proj rows, B/C
    biases and mimo_x/z/o of the dropped ranks are removed and cfg.mimo_rank changes, so the
    compute really shrinks. Per layer, the ranks kept are the most important by the layer-level
    one-rank ablation KL of eval/rank_study.py (results/rank_contrib_layer.csv). No retraining.
  * W4 drafts: every 2-D matrix, incl. the tied embedding / lm_head (or with it kept bf16), as real 4-bit weights
    (mx.quantize affine groups of 64, mx.quantized_matmul; M.quantize_params). MLX's quantization
    is per group of input columns, so per-output-channel 4-bit is not available as a real kernel
    (group sizes 32 / 64 / 128); the fake-quant per-channel W4 has bf16 weights and therefore the
    bf16 timings and FLOPs.
Quality vs the full bf16 model of the same family (MIMO R=4 for MIMO configs), on 2 WikiText-103
windows of 2048 (chunked prefill): mean KL(full || config), ΔNLL, and top-1 agreement (a proxy for
a self-speculative draft's acceptance rate).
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
from eval.common import kl_dnll_per_position, windows, write_csv, write_json
from mamba3 import model as M

PREC = M.NATIVE_BF16


def rank_order(path: Path, n_layer: int, R: int) -> list[list[int]]:
    """Per layer, rank indices sorted by layer-level ablation KL, most important first."""
    kl = np.zeros((n_layer, R))
    with open(path) as f:
        for row in csv.DictReader(f):
            kl[int(row["layer"]), int(row["rank"])] = float(row["kl"])
    return [[int(r) for r in np.argsort(-kl[i])] for i in range(n_layer)]


def truncate_rank(cfg, p, keep_per_layer: list[list[int]]):
    """Keep only the listed ranks (per layer, same count): structural, smaller in_proj and states."""
    R, N, G = cfg.mimo_rank, cfg.d_state, cfg.ngroups
    r_new = len(keep_per_layer[0])
    b = np.cumsum([0] + cfg.split_sizes)
    q = dict(p)
    for i, keep in enumerate(keep_per_layer):
        pre = f"backbone.layers.{i}.mixer"
        W = p[f"{pre}.in_proj.weight"]
        rows = list(range(int(b[0]), int(b[2])))                       # z, x
        for sl in (2, 3):                                              # B, C: "(r g n)", rank-major
            rows += [int(b[sl]) + r * G * N + j for r in keep for j in range(G * N)]
        rows += list(range(int(b[4]), int(b[8])))                      # dd_dt, dd_A, trap, angles
        q[f"{pre}.in_proj.weight"] = W[mx.array(rows)]
        idx = mx.array(keep)
        for name in ("B_bias", "C_bias", "mimo_x", "mimo_z", "mimo_o"):
            q[f"{pre}.{name}"] = p[f"{pre}.{name}"][:, idx]
    mx.eval(q)
    return replace(cfg, mimo_rank=r_new), q


def quality(cfg_ref, p_ref, cfg, p, ev) -> dict:
    fh0, _, _ = M.forward_chunked(cfg_ref, p_ref, mx.array(ev), prec=PREC, logits=False)
    fh, _, _ = M.forward_chunked(cfg, p, mx.array(ev), prec=PREC, logits=False)
    kl, d = kl_dnll_per_position(p_ref, fh0, fh, ev, p_pert=p)   # each model with its own lm_head
    agree = []
    for c0 in range(0, ev.shape[1] - 1, 512):
        c1 = min(c0 + 512, ev.shape[1] - 1)
        a = mx.argmax(M._lin(fh0[:, c0:c1], p_ref["lm_head.weight"], M.FP32), axis=-1)
        bb = mx.argmax(M._lin(fh[:, c0:c1], p["lm_head.weight"], M.FP32), axis=-1)
        agree.append(np.array(a == bb))
    return {"kl_vs_full": float(kl.mean()), "dnll_vs_full": float(d.mean()),
            "top1_agreement_vs_full": float(np.concatenate(agree, axis=1).mean())}


def measure(name, cfg, p, ref, ev) -> dict:
    t0 = time.time()
    dec = bench_decode(cfg, p, PREC, compiled=True)
    pre = [bench_prefill(cfg, p, PREC, L, reps=3) for L in (1024, 4096)]
    wb = weight_bytes(p)["total"]
    row = {"config": name, "mimo_rank": cfg.mimo_rank, "weight_mb": wb / 1e6,
           "decode_ms": dec["median_ms"], "decode_tok_s": dec["tokens_per_s"],
           "decode_eff_gb_s": wb / (dec["median_ms"] / 1e3) / 1e9,
           "prefill1024_ms": pre[0]["median_s"] * 1e3, "prefill4096_ms": pre[1]["median_s"] * 1e3,
           "prefill4096_peak_gb": pre[1]["peak_mem_gb"], **(quality(*ref, cfg, p, ev) if ref else {})}
    print(f"{name:34s} decode {row['decode_ms']:.2f} ms/token ({row['decode_eff_gb_s']:.0f} GB/s, {wb / 1e6:.0f} MB) "
          f"prefill 1024 {row['prefill1024_ms']:.0f} ms, 4096 {row['prefill4096_ms']:.0f} ms"
          + (f" | KL {row['kl_vs_full']:.4f} ΔNLL {row['dnll_vs_full']:+.4f} top1 {row['top1_agreement_vs_full']:.3f}"
             if ref else "") + f" ({time.time() - t0:.0f}s)")
    return row


def main(args):
    ev = windows(2049, 2, skip=4)
    rows = []
    cs, ps = M.load_model("weights/siso-187m-mlx", prec=PREC)
    rows.append(measure("siso R1 bf16", cs, ps, None, ev))
    rows.append(measure("siso R1 W4 (mx.quantize g64)", cs, M.quantize_params(ps), (cs, ps), ev))
    rows.append(measure("siso R1 W4 blocks, bf16 emb/lm_head", cs, M.quantize_params(ps, embedding=False), (cs, ps), ev))
    cm, pm = M.load_model("weights/mimo-187m-mlx", prec=PREC)
    order = rank_order(args.out / "rank_contrib_layer.csv", cm.n_layer, cm.mimo_rank)
    ref = (cm, pm)
    rows.append(measure("mimo R4 bf16", cm, pm, None, ev))
    for r in (2, 1):
        c, p = truncate_rank(cm, pm, [o[:r] for o in order])
        rows.append(measure(f"mimo R{r} bf16 (truncated)", c, p, ref, ev))
    rows.append(measure("mimo R4 W4 (mx.quantize g64)", cm, M.quantize_params(pm), ref, ev))
    rows.append(measure("mimo R4 W4 blocks, bf16 emb/lm_head", cm, M.quantize_params(pm, embedding=False), ref, ev))
    rows.append(measure("mimo R4 W8 (mx.quantize g64)", cm, M.quantize_params(pm, bits=8), ref, ev))
    c1, p1 = truncate_rank(cm, pm, [o[:1] for o in order])
    rows.append(measure("mimo R1 W4 (mx.quantize g64)", c1, M.quantize_params(p1), ref, ev))
    write_json(args.out / "phase3_bench.json", {"meta": {"precision": PREC.name, "decode": "compiled",
                                                          "quality_windows": "2 x 2048"}, "rows": rows})
    write_csv(args.out / "phase3_bench.csv", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("results"))
    main(ap.parse_args())
