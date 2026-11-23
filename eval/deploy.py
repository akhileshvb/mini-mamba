"""Weight-only quantization (W4A16 / W3A16, MLX g64) and the deployable real-kernel pipeline.

    python -m eval.deploy table      # weight-only quality table (+ A8 / A4 secondary table)
    python -m eval.deploy pipeline   # real mx.quantized_matmul models: parity, MB, ms/token, prefill, ppl
    python -m eval.deploy zeroshot   # lm-eval zero-shot of the pipeline models

Weight format: MLX affine groups of 64 input columns (the layout mx.quantized_matmul runs), with
scales and biases in bf16. GPTQ (eval/wquant.py:gptq) here runs on every block Linear (in_proj,
out_proj, fc1, fc2), Hessians from the fp32 model's own inputs to each Linear over 64 x 2048
WikiText-103 train tokens (not sequential), and takes each group's scale / bias from mx.quantize
of the current weights rounded to bf16, so GPTQ's own (scale, bias, codes) are exactly what the
kernel stores: codes are packed LSB-first into uint32 words (MLX's layout, checked against
mx.quantize at 3 / 4 / 8 bits), no re-quantization.

Residual Hadamard (online, tied vocab): fold each block's RMSNorm weight into in_proj / fc1, then
W diag(w) Q for in_proj / fc1 and Qᵀ W for out_proj / fc2, Q = diag(±1)(H12 ⊗ H64)/sqrt(768). The
embedding and lm_head stay one tied matrix E: the model rotates E[id] by Q after the gather and
rotates back (x Qᵀ) before norm_f (M.RESIDUAL_ROT; two 768 x 768 fp32 products per token).
Optional per-head x Hadamard (M.x_rotation). Vocab: the tied embedding / lm_head at W8 g64 RTN
(bf16 / W4 as variants). Fake-quant model: the same dequantized weights as dense matrices.

table: fp32 + wrap (QUANT_PREC), fake quant, WikiText-103 test 4 x 4096 (eval/wquant.py), ΔNLL and
  KL vs the fp model; weight-only, and the same weights with A8 / A4 per-token Linear inputs.
pipeline (native_bf16, real kernels): parity on 1 window of 1024: the packed weights dequantize
  exactly to the fake-quant weights (max abs diff), and logits (relRMS, KL, top-1) of the real
  bf16 model vs the fake-quant fp32 model, next to the same weights as dense bf16 vs fp32 (the
  bf16-arithmetic floor); weight MB;
  compiled decode ms/token (median of 256 tokens; 3 separate runs, median and spread reported);
  chunked prefill 1024 / 4096; WikiText-103 perplexity (all 2048 windows, as eval/quality.py ppl).
"""

from __future__ import annotations

import argparse
import math
import statistics
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from eval.bench import bench_decode, bench_prefill, weight_bytes
from eval.common import windows, write_csv, write_json
from eval.wquant import (GROUP, MODULES, Evaluator, act_in, eval_windows, gptq, residual_rotation, train_windows,
                         wkey, x_rotate)
from mamba3 import model as M

MODELS = ("siso-187m", "mimo-187m")
BF16 = mx.bfloat16
EMB = "backbone.embedding.weight"


# ======================================================================================
# Building blocks
# ======================================================================================

def pack_codes(codes: np.ndarray, bits: int) -> mx.array:
    """(rows, cols) ints in [0, 2^bits) -> (rows, cols * bits / 32) uint32, LSB-first bitstream."""
    rows, cols = codes.shape
    bitstream = ((codes[..., None].astype(np.uint64) >> np.arange(bits, dtype=np.uint64)) & 1).reshape(rows, -1)
    words = bitstream.reshape(rows, -1, 32) << np.arange(32, dtype=np.uint64)
    return mx.array(words.sum(-1).astype(np.uint32))


def qweight(codes, scales, biases, bits) -> M.QWeight:
    return M.QWeight(pack_codes(codes, bits), mx.array(scales.astype(np.float32)).astype(BF16),
                     mx.array(biases.astype(np.float32)).astype(BF16), GROUP, bits, tuple(codes.shape))


def _group_params_bf16(Wg: np.ndarray, bits: int):
    _, sc, bi = mx.quantize(mx.array(Wg.astype(np.float32)).astype(BF16), group_size=GROUP, bits=bits)
    return np.array(sc.astype(mx.float32), np.float64)[:, 0], np.array(bi.astype(mx.float32), np.float64)[:, 0]


def gptq_codes(W: np.ndarray, H: np.ndarray | None, bits: int):
    """GPTQ (H given) or RTN (H None) on the bf16-scaled g64 grid. Returns (codes, scales (rows,
    groups), biases, dequantized fp32 weights)."""
    rows, n = W.shape
    levels = 2 ** bits - 1
    S, B = np.empty((rows, n // GROUP)), np.empty((rows, n // GROUP))
    store = {}

    def gp(Wg):
        g = store["g"] = store.get("g", -1) + 1
        S[:, g], B[:, g] = _group_params_bf16(Wg, bits)
        return S[:, g], B[:, g]
    if H is None:
        Q = np.empty_like(W, dtype=np.float64)
        for g in range(n // GROUP):
            s, b = gp(W[:, g * GROUP:(g + 1) * GROUP])
            Q[:, g * GROUP:(g + 1) * GROUP] = np.clip(np.floor((W[:, g * GROUP:(g + 1) * GROUP] - b[:, None]) / s[:, None] + 0.5), 0, levels) * s[:, None] + b[:, None]
    else:
        import eval.wquant as Wq
        orig = Wq._group_params
        Wq._group_params = lambda Wg, bits_arr: gp(Wg)       # same GPTQ, bf16-scaled groups
        try:
            Q = gptq(W, H, np.full(rows, bits))
        finally:
            Wq._group_params = orig
    Srep, Brep = np.repeat(S, GROUP, axis=1), np.repeat(B, GROUP, axis=1)
    codes = np.clip(np.rint((Q - Brep) / Srep), 0, levels).astype(np.int64)
    deq = codes * Srep + Brep
    assert np.abs(deq - Q).max() <= 1e-6 * max(1.0, np.abs(Q).max()), "codes do not reproduce GPTQ's weights"
    return codes, S, B, deq.astype(np.float32)


def all_hessians(cfg, p, ids) -> dict:
    """{(layer, module): Σ u uᵀ} at every block Linear input (float64)."""
    H, acc = {}, {}

    def hook(key):
        def fn(u):
            u2 = u.reshape(-1, u.shape[-1]).astype(mx.float32)
            acc[key] = u2.T @ u2
            return u
        return fn
    rules = [(f"backbone.layers.{i}.{m}.input", hook((i, m))) for i in range(cfg.n_layer) for m in MODULES]
    quant = M.QuantConfig(rules=rules)
    for w in range(ids.shape[0]):
        fh, _, _ = M.forward_chunked(cfg, p, mx.array(ids[w:w + 1]), prec=M.FP32, quant=quant, logits=False)
        mx.eval(fh, list(acc.values()))
        for k, v in acc.items():
            H[k] = H.get(k, 0) + np.array(v, np.float64)
        acc.clear()
    return H


def rotate_residual_online(cfg, p, Q: np.ndarray) -> dict:
    """Fold block norms, rotate the block Linears; embedding / lm_head / norm_f unchanged (tied)."""
    Qm = mx.array(Q.astype(np.float32))
    q = dict(p)
    for i in range(cfg.n_layer):
        pre = f"backbone.layers.{i}"
        for norm, lin in (("norm", "mixer.in_proj"), ("norm2", "mlp.fc1")):
            q[wkey(i, lin)] = (p[wkey(i, lin)] * p[f"{pre}.{norm}.weight"][None]) @ Qm
            q[f"{pre}.{norm}.weight"] = mx.ones_like(p[f"{pre}.{norm}.weight"])
        for lin in ("mixer.out_proj", "mlp.fc2"):
            q[wkey(i, lin)] = Qm.T @ p[wkey(i, lin)]
    q[M.RESIDUAL_ROT] = Qm
    mx.eval(q)
    return q


def build(cfg, p, cal, block_bits: int, method: str, hadamard: bool, xrot: bool, vocab_bits: int | None = 8,
          H_cache: dict | None = None):
    """Returns (fake fp32 params with dense dequantized weights, real params with QWeights (bf16
    elsewhere)). method: "rtn" | "gptq"."""
    base = rotate_residual_online(cfg, p, residual_rotation(cfg.d_model)) if hadamard else dict(p)
    if xrot:
        base = x_rotate(cfg, base)
    H = None
    if method == "gptq":
        key = (hadamard, xrot)
        if H_cache is not None and key in H_cache:
            H = H_cache[key]
        else:
            H = all_hessians(cfg, base, cal)
            if H_cache is not None:
                H_cache[key] = H
    fake, real = dict(base), {}
    for i in range(cfg.n_layer):
        for m in MODULES:
            k = wkey(i, m)
            codes, S, B, deq = gptq_codes(np.array(base[k], np.float64), None if H is None else H[(i, m)], block_bits)
            fake[k] = mx.array(deq)
            real[k] = qweight(codes, S, B, block_bits)
    E = base[EMB]
    if vocab_bits is None:
        fake[EMB] = E
        real[EMB] = E.astype(BF16)
    else:
        codes, S, B, deq = gptq_codes(np.array(E, np.float64), None, vocab_bits)
        fake[EMB] = mx.array(deq)
        real[EMB] = qweight(codes, S, B, vocab_bits)
    fake["lm_head.weight"] = fake[EMB]
    for k, v in base.items():
        if k not in real and k != "lm_head.weight":
            real[k] = v if (v.ndim != 2 or k == M.RESIDUAL_ROT) else v.astype(BF16)
    real["lm_head.weight"] = real[EMB]
    mx.eval(list(fake.values()), [a for v in real.values() for a in ((v.wq, v.scales, v.biases) if isinstance(v, M.QWeight) else (v,))])
    return fake, real


def name_of(bits, method, hadamard, xrot, vocab_bits):
    return (f"W{bits} {method.upper()}" + (" + residual Hadamard" if hadamard else "") + (" + x Hadamard" if xrot else "")
            + f", vocab {'bf16' if vocab_bits is None else f'W{vocab_bits}'}")


# ======================================================================================
# table
# ======================================================================================

TABLE = [  # (bits, method, hadamard, xrot, vocab_bits)
    (4, "rtn", False, False, None), (4, "gptq", False, False, None), (4, "gptq", True, False, None),
    (4, "gptq", True, True, None),
    (4, "gptq", True, False, 8), (4, "gptq", True, False, 4), (4, "rtn", False, False, 8),
    (3, "rtn", False, False, None), (3, "gptq", False, False, None), (3, "gptq", True, False, None),
    (3, "gptq", True, True, None), (3, "gptq", True, False, 8),
]


def main_table(args):
    rows, curves = [], []
    cal = train_windows()
    for model in MODELS:
        print(f"[{model}]", flush=True)
        cfg, p = M.load_model(f"weights/{model}-mlx")
        ev = Evaluator(cfg, p, eval_windows())
        Hc = {}
        for bits, method, had, xr, vb in TABLE:
            t0 = time.time()
            fake, _ = build(cfg, p, cal, bits, method, had, xr, vb, Hc)
            name = name_of(bits, method, had, xr, vb)
            meta_row = dict(model=model, bits=bits, method=method, residual_hadamard=had, x_hadamard=xr,
                            vocab="bf16" if vb is None else f"W{vb}", build_s=round(time.time() - t0, 1))
            rows.append(ev(name + " | weight-only", fake, curves=curves, acts="A16", **meta_row))
            if vb is None and not xr:
                for a in (8, 4):
                    rows.append(ev(name + f" | A{a}in", fake, act_in(a), acts=f"A{a}in", **meta_row))
            mx.clear_cache()
    write_json(args.out / "deploy_table.json", {"meta": {"precision": "fp32 + wrap, fake quant (dequantized g64 weights, bf16 scales)",
                                                         "eval": "WikiText-103 test 4 x 4096", "calibration": "WikiText-103 train 64 x 2048",
                                                         "gptq": "all block Linears, damp 0.01, natural order, non-sequential"},
                                                "rows": rows})
    write_csv(args.out / "deploy_table.csv", rows)
    write_csv(args.out / "deploy_table_curves.csv", curves)


# ======================================================================================
# pipeline
# ======================================================================================

PIPELINE = [(4, "gptq", True, None, 8), (3, "gptq", True, None, 8)]   # xrot filled from the table


def choose_xrot(out: Path, model: str, bits: int) -> bool:
    import json
    rows = [r for r in json.load(open(out / "deploy_table.json"))["rows"]
            if r["model"] == model and r["bits"] == bits and r["method"] == "gptq" and r["residual_hadamard"]
            and r["vocab"] == "bf16" and r["acts"] == "A16"]
    by = {r["x_hadamard"]: r["mean_dnll"] for r in rows}
    return by.get(True, 1e9) < by.get(False, 1e9)


def _cmp(a, b, prefix) -> dict:
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    la, lb = a - mx.logsumexp(a, -1, keepdims=True), b - mx.logsumexp(b, -1, keepdims=True)
    return {f"{prefix}_logit_relrms": float(mx.sqrt(mx.mean((a - b) ** 2) / mx.mean(b ** 2))),
            f"{prefix}_kl": float(mx.mean(mx.sum(mx.exp(lb) * (lb - la), -1))),
            f"{prefix}_top1": float(mx.mean(mx.argmax(a, -1) == mx.argmax(b, -1)))}


def weight_exactness(real: dict, fake: dict) -> float:
    """max |dequantize(packed codes, bf16 scales / biases in fp32) - fake weight| over every
    QWeight: 0 means the kernel's weights are exactly the fake-quant model's."""
    worst = 0.0
    for k, v in real.items():
        if isinstance(v, M.QWeight) and k != "lm_head.weight":
            dq = mx.dequantize(v.wq, v.scales.astype(mx.float32), v.biases.astype(mx.float32), v.group_size, v.bits)
            worst = max(worst, float(mx.max(mx.abs(dq - fake[k]))))
    return worst


def parity(cfg, real, fake, ids) -> dict:
    """Real kernels (native_bf16) vs the fake-quant fp32 model with the same weights, next to the
    bf16-arithmetic noise of the same weights as dense bf16 matrices vs fp32."""
    _, f32, _ = M.forward_chunked(cfg, fake, mx.array(ids), prec=M.FP32)
    _, a, _ = M.forward_chunked(cfg, real, mx.array(ids), prec=M.NATIVE_BF16)
    out = _cmp(a, f32, "real_vs_fake_fp32")
    del a
    _, b, _ = M.forward_chunked(cfg, dense_bf16(fake), mx.array(ids), prec=M.NATIVE_BF16)
    out.update(_cmp(b, f32, "dense_bf16_vs_fake_fp32"))
    out["weights_max_abs_diff"] = weight_exactness(real, fake)
    return out


def dense_bf16(fake: dict) -> dict:
    q = {k: (v.astype(BF16) if (v.ndim == 2 and k != M.RESIDUAL_ROT) else v) for k, v in fake.items()}
    q["lm_head.weight"] = q[EMB]
    mx.eval(list(q.values()))
    return q


def decode3(cfg, p) -> dict:
    ms = [bench_decode(cfg, p, M.NATIVE_BF16, compiled=True)["median_ms"] for _ in range(3)]
    return {"decode_ms": statistics.median(ms), "decode_ms_runs": " ".join(f"{m:.2f}" for m in ms)}


def ppl(cfg, p) -> float:
    from eval.quality import _nll, _windows_all
    n = _nll(cfg, p, M.NATIVE_BF16, _windows_all(2048, 128000), 2)
    return float(math.exp(n.mean()))


PIPE_CACHE = Path("data/deploy")


def pipeline_models(args, model):
    """Build (and cache under data/deploy) the real-kernel models of `model`."""
    cfg, p = M.load_model(f"weights/{model}-mlx")
    cal = train_windows()
    Hc, out = {}, []
    for bits, method, had, _, vb in PIPELINE:
        xr = choose_xrot(args.out, model, bits)
        fake, real = build(cfg, p, cal, bits, method, had, xr, vb, Hc)
        out.append((name_of(bits, method, had, xr, vb), bits, xr, fake, real))
    return cfg, out


def main_pipeline(args):
    rows = []
    ev_ids = windows(1025, 1, skip=8)       # parity: full-vocab logits of 1024 positions (bounded memory)
    for model in MODELS:
        mx.clear_cache()
        cfg_bf, p_bf = M.load_model(f"weights/{model}-mlx", prec=M.NATIVE_BF16)
        base = {"model": model, "config": "bf16", "weight_mb": weight_bytes(p_bf)["total"] / 1e6, **decode3(cfg_bf, p_bf),
                **{f"prefill{n}_ms": bench_prefill(cfg_bf, p_bf, M.NATIVE_BF16, n, reps=3)["median_s"] * 1e3 for n in (1024, 4096)},
                "ppl_ctx2048": ppl(cfg_bf, p_bf)}
        rows.append(base)
        print(base, flush=True)
        cfg, models = pipeline_models(args, model)
        for name, bits, xr, fake, real in models:
            t0 = time.time()
            row = {"model": model, "config": name, "bits": bits, "x_hadamard": xr, **parity(cfg, real, fake, ev_ids),
                   "weight_mb": weight_bytes(real)["total"] / 1e6, **decode3(cfg, real),
                   **{f"prefill{n}_ms": bench_prefill(cfg, real, M.NATIVE_BF16, n, reps=3)["median_s"] * 1e3 for n in (1024, 4096)},
                   "ppl_ctx2048": ppl(cfg, real)}
            rows.append(row)
            print(f"  {name}: {row} ({time.time() - t0:.0f}s)", flush=True)
            mx.clear_cache()
    write_json(args.out / "deploy_pipeline.json", {"meta": {"precision": "native_bf16, real mx.quantized_matmul",
                                                            "decode": "compiled, median of 3 runs of 256 tokens",
                                                            "ppl": "WikiText-103 test, all 2048 windows"}, "rows": rows})
    write_csv(args.out / "deploy_pipeline.csv", rows)


def main_zeroshot(args):
    import lm_eval
    from eval.quality import TASKS, make_lm
    for model in MODELS:
        cfg, models = pipeline_models(args, model)
        for name, bits, xr, fake, real in models:
            del fake
            t0 = time.time()
            lm = make_lm(model, "native_bf16", params=(cfg, real))
            out = lm_eval.simple_evaluate(model=lm, tasks=TASKS, num_fewshot=0, bootstrap_iters=1000, log_samples=False)
            res = {t: {k: v for k, v in out["results"][t].items() if isinstance(v, (int, float))} for t in TASKS}
            write_json(args.out / f"quality_zeroshot_{model}_W{bits}-deploy.json",
                       {"meta": {"model": model, "config": name, "precision": "native_bf16 real kernels",
                                 "lm_eval": lm_eval.__version__, "num_fewshot": 0, "seconds": round(time.time() - t0)},
                        "results": res})
            print(f"[{model}] {name}: " + "; ".join(f"{t} " + ", ".join(f"{k.split(',')[0]} {v:.4f}" for k, v in res[t].items()
                                                                         if "stderr" not in k and k != "sample_len")
                                                  for t in TASKS), flush=True)
            mx.clear_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("study", choices=["table", "pipeline", "zeroshot"])
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    mx.set_cache_limit(2 * 2**30)
    {"table": main_table, "pipeline": main_pipeline, "zeroshot": main_zeroshot}[args.study](args)


if __name__ == "__main__":
    main()
