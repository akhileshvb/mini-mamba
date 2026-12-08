"""W4 GPTQ + online residual Hadamard for the 1.5B models, built within a 24 GB laptop's memory.

    python -m scripts.build_w4 --model siso-1.5b --out weights/siso-1.5b-w4

The method of mamba3/quant.py build() ("W4 GPTQ + residual Hadamard", the best 4-bit row of
results/deploy_table.csv for the 187M models), reorganized for memory: build() keeps an fp32 copy of
the model, a dequantized fp32 copy and float64 Hessians (> 20 GB at 1.5B). Here:
  1. rotate the residual stream online (Q = signed Hadamard; norms folded into in_proj / fc1), and keep
     the rotated weights in bf16, one layer at a time;
  2. one calibration pass over the rotated model collects every Linear's input Gram matrix in fp32 on
     the GPU (24 layers x 4 Linears: 4 GB);
  3. GPTQ (quant.gptq_codes: MLX's g64 grid with bf16 scales, so the kernels run GPTQ's exact weights)
     layer by layer, freeing each Hessian after use.
Calibration text: the 1.5B model's own samples (data/draft_head, scripts/gen_draft_data.py: training
shards only), not WikiText, so WikiText test and eval/prompts.py stay untouched for evaluation.
The embedding (tied lm_head) stays bf16: the gather reads one row per token, and the lm_head is read
through mamba3/certified.py (exact argmax from a quantized copy).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from mamba3 import model as M
from mamba3 import quant as Q

PREC_CAL = M.NATIVE_BF16          # op-by-op (the quant hooks need it), bf16 matmuls


def rotate_bf16(cfg, p: dict, Qn: np.ndarray) -> None:
    """In place: online residual rotation (quant._rotate_blocks + RESIDUAL_ROT), bf16 weights."""
    Qm = mx.array(Qn.astype(np.float32))
    f32 = mx.float32
    for i in range(cfg.n_layer):
        pre = f"backbone.layers.{i}"
        for norm, lin in (("norm", "mixer.in_proj"), ("norm2", "mlp.fc1")):
            k = Q.wkey(i, lin)
            p[k] = ((p[k].astype(f32) * p[f"{pre}.{norm}.weight"].astype(f32)[None]) @ Qm).astype(mx.bfloat16)
            p[f"{pre}.{norm}.weight"] = mx.ones_like(p[f"{pre}.{norm}.weight"])
        for lin in ("mixer.out_proj", "mlp.fc2"):
            k = Q.wkey(i, lin)
            p[k] = (Qm.T @ p[k].astype(f32)).astype(mx.bfloat16)
        mx.eval([p[Q.wkey(i, m)] for m in Q.MODULES])
    p[M.RESIDUAL_ROT] = Qm


def gram_matrices(cfg, p: dict, ids: np.ndarray, batch: int = 4) -> dict:
    H = {}

    def hook(key):
        def fn(u):
            u2 = u.reshape(-1, u.shape[-1]).astype(mx.float32)
            g = u2.T @ u2
            H[key] = g if key not in H else H[key] + g
            return u
        return fn
    quant = M.QuantConfig(rules=[(f"backbone.layers.{i}.{m}.input", hook((i, m)))
                                 for i in range(cfg.n_layer) for m in Q.MODULES])
    for b in range(0, len(ids), batch):
        M.forward_chunked(cfg, p, mx.array(ids[b:b + batch]), prec=PREC_CAL, quant=quant, logits=False)
        mx.eval(list(H.values()))
        if b % (8 * batch) == 0:
            print(f"  calibration {b + batch}/{len(ids)} rows", flush=True)
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="siso-1.5b")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--cal-data", default="data/draft_head/siso-1.5b")
    ap.add_argument("--cal-rows", type=int, default=128)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = Path(args.out or f"weights/{args.model}-w{args.bits}")
    mx.set_cache_limit(1 << 30)

    cfg, p = M.load_model(f"weights/{args.model}-mlx", prec=M.NATIVE_BF16)
    # calibration rows: the self-sampled data without its last shard (held out when the published
    # weights/siso-1.5b-w4 was built; kept so the build reproduces). No WikiText, no eval/prompts.py.
    shards = sorted(Path(args.cal_data).glob("ids_*.npy"), key=lambda f: int(f.stem.split("_")[1]))
    cal = np.concatenate([np.load(f) for f in shards[:-1]])[:args.cal_rows, :-1]
    print(f"calibration: {cal.shape[0]} rows x {cal.shape[1]} tokens", flush=True)

    t0 = time.time()
    rotate_bf16(cfg, p, Q.residual_rotation(cfg.d_model))
    print(f"rotated ({time.time() - t0:.0f}s)", flush=True)
    H = gram_matrices(cfg, p, cal)
    print(f"Gram matrices ({time.time() - t0:.0f}s)", flush=True)

    qparams = {}
    for i in range(cfg.n_layer):
        for m in Q.MODULES:
            k = Q.wkey(i, m)
            W = np.array(p[k].astype(mx.float32), np.float64)
            Hn = np.array(H.pop((i, m)), np.float64)
            codes, S, B, _ = Q.gptq_codes(W, Hn, args.bits)
            qparams[k] = Q.qweight(codes, S, B, args.bits)
            mx.eval(qparams[k].wq, qparams[k].scales, qparams[k].biases)
            del p[k]
        print(f"  GPTQ layer {i + 1}/{cfg.n_layer} ({time.time() - t0:.0f}s)", flush=True)
    for k, v in p.items():
        if k not in qparams and k != "lm_head.weight":
            qparams[k] = v
    Q.save_qparams(out, qparams, {"model": args.model, "bits": args.bits, "method": "gptq + online residual hadamard",
                               "calibration": f"{args.cal_data} {cal.shape[0]}x{cal.shape[1]}"})
    print(f"wrote {out} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
