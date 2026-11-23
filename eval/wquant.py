"""Weight (+ activation) quantization in the deployable format, SISO and MIMO 187M, WikiText-103.

    python -m eval.wquant granularity   # item 3: per-channel vs group-64 W4, A8
    python -m eval.wquant modules       # item 4: W4 on one module type at a time
    python -m eval.wquant method        # items 5-6: slice sensitivity, bit allocation, GPTQ, bias correction
    python -m eval.wquant hadamard      # item 7: residual-stream rotation; per-head x rotation
    python -m eval.wquant method_exact  # check: the exact optimum of the same additive-KL allocation

Numerics: the MLX fp32 model, wrap_angles on (eval/common.py:QUANT_PREC), fake quant.

Weight formats
  g64 (default from here on): MLX's affine group quantization, the format mx.quantize /
      mx.quantized_matmul run (QWeight in mamba3/model.py): per row, groups of 64 input columns,
      one scale and one bias per group. Fake quant = mx.dequantize(mx.quantize(w)) exactly.
  per-channel: symmetric RTN, one absmax scale per output row (eval/quant_study.py:quantize_rows);
      no MLX kernel; reported as the comparison.
  The tied embedding / lm_head stays unquantized here (item 8 is eval/lmhead_bench.py).
Activation formats (per-token symmetric RTN, one scale per token over the channel axis)
  A8in (default from here on): every Linear input: in_proj, out_proj, fc1, fc2 (the operand an
      integer matmul quantizes; points "<...>.input" in M.QuantConfig).
  A8slices: every in_proj output slice (z, x, B, C, dd_dt, dd_A, trap, angles), the activation
      format of the earlier W4A8 runs (results/quant_weights_4096.*), kept for comparison.
Calibration (GPTQ Hessians, bias correction): WikiText-103 *train* (first shard), 64 windows of
  2048, through the fp model. Evaluation: WikiText-103 test, 4 windows of 4096 after the first
  8194 tokens (the windows of results/quant_weights_4096.*). Metrics: mean ΔNLL (nats/token) and
  mean KL(fp || quantized), and both vs position (buckets of 256).

GPTQ (Frantar et al. 2022) on in_proj only: per layer, H = Σ u uᵀ over the calibration in_proj
  inputs u, damping 1% of mean diag, natural column order, 128-column lazy blocks; each group of
  64 columns takes its g64 scale / bias from mx.quantize of the current (error-updated) weights at
  the group's start, so the result is on a grid mx.quantized_matmul can run. Rows are independent
  given H, so every row may have its own bit width (the per-slice allocation is one GPTQ pass).
Bit allocation: per-slice sensitivity KL_s(b) = KL with only slice s's in_proj rows (all layers)
  at b ∈ {2, 3, 4, 8} bits g64 RTN, the rest fp, no activation quant, on 2 x 2048 test windows.
  Greedy KL-per-bit: start every slice at 2 bits; repeatedly take the upgrade (to the next width)
  with the largest (KL_s(b) - KL_s(b')) / ((b' - b) rows_s) that keeps Σ rows_s b_s / Σ rows_s
  within the budget (4.0 / 3.5 / 3.0 average bits over in_proj weights, scales not counted).
  Assumes slice KLs add. Rest of the model: out_proj / fc1 / fc2 W4 g64 RTN, A8in.
  method_exact: the same objective (Σ_s KL_s(b_s) within the budget) solved exactly by enumerating
  all 4^8 allocations; greedy KL-per-bit is myopic here (it buys the small slices up to 8 bits
  first and then cannot afford x at 3 bits).
Bias correction: per in_proj output channel, b = E[W u - Ŵ Q8(u)] over the calibration tokens,
  with u the quantized model's own in_proj inputs (so it also absorbs the input quant's mean
  effect), added to the in_proj output.
Hadamard (QuaRot-style, item 7a): fold every RMSNorm weight into the Linear(s) it feeds, then rotate
  the residual stream by Q = diag(±1) (H12 ⊗ H64) / sqrt(768): embedding E Q, in_proj / fc1
  W diag(w) Q, out_proj / fc2 Qᵀ W, lm_head E diag(w_f) Q (untied from the embedding). RMSNorm is
  rotation invariant, so the fp model is unchanged (checked). Only the residual-stream side is
  rotated: out_proj / fc2 inputs are not (no online Hadamard). Item 7b: per-head x rotation, see
  M.x_rotation.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from eval.common import (QUANT_PREC, bucket, kl_dnll_per_position, per_token_fq, tokenizer, windows,
                         write_csv, write_json)
from eval.quant_study import quantize_rows, slice_rows
from mamba3 import model as M

MODELS = ("siso-187m", "mimo-187m")
MODULES = ("mixer.in_proj", "mixer.out_proj", "mlp.fc1", "mlp.fc2")
SLICES = M.IN_PROJ_SLICES
GROUP = 64
BUCKET = 256
TRAIN = Path("data/wikitext/wikitext-103-raw-v1/train-00000-of-00002.parquet")
TRAIN_CACHE = Path("data/wikitext103_train0_llama31_ids.npy")
N_CAL, CAL_WIN = 64, 2049


# ======================================================================================
# Data and evaluation
# ======================================================================================

def train_windows(n: int = N_CAL, win: int = CAL_WIN, bos: int = 128000) -> np.ndarray:
    """Calibration windows from WikiText-103 train (first shard; the first 12M characters,
    Llama-3.1 tokenized, cached)."""
    if not TRAIN_CACHE.exists():
        import pyarrow.parquet as pq
        text = "".join(pq.read_table(TRAIN).column("text").to_pylist())[:12_000_000]
        np.save(TRAIN_CACHE, np.array(tokenizer()(text, add_special_tokens=False).input_ids, np.int32))
    ids, k = np.load(TRAIN_CACHE), win - 1
    assert n * k <= len(ids)
    return np.array([[bos] + list(ids[j * k:(j + 1) * k]) for j in range(n)], np.int32)


def forward(cfg, p, ids, quant=None):
    fh, _, _ = M.forward_chunked(cfg, p, mx.array(ids), prec=QUANT_PREC, quant=quant, logits=False)
    mx.eval(fh)
    return fh


class Evaluator:
    """fp baseline on fixed evaluation windows; scores perturbed models against it."""

    def __init__(self, cfg, p, ids):
        self.cfg, self.p, self.ids = cfg, p, ids
        self.fh0 = forward(cfg, p, ids)

    def __call__(self, name, p, quant=None, cfg=None, curves=None, **extra) -> dict:
        t0 = time.time()
        fh = forward(cfg or self.cfg, p, self.ids, quant)
        kl, d = kl_dnll_per_position(self.p, self.fh0, fh, self.ids, p_pert=p)
        row = {"config": name, **extra, "positions": int(kl.shape[1]), "mean_dnll": float(d.mean()),
               "mean_kl": float(kl.mean()),
               **{f"mean_kl_{a}_{b}": float(kl[:, a:b].mean()) for a, b in ((0, 512), (512, 2048), (2048, 4096))
                  if b <= kl.shape[1]}}
        if curves is not None:
            xc, kb = bucket(kl, BUCKET)
            _, db = bucket(d, BUCKET)
            curves += [{**{k: v for k, v in extra.items() if k == "model"}, "config": name, "position": float(x),
                        "kl": float(a), "dnll": float(b)} for x, a, b in zip(xc, kb, db)]
        print(f"  {name:58s} ΔNLL {row['mean_dnll']:+.4f}  KL {row['mean_kl']:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        return row


# ======================================================================================
# Quantizers
# ======================================================================================

def g64(w: mx.array, bits: int) -> mx.array:
    """MLX affine group quantization (the deployable format), quantize -> dequantize."""
    return mx.dequantize(*mx.quantize(w, group_size=GROUP, bits=bits), group_size=GROUP, bits=bits)


def per_channel(w: mx.array, bits: int) -> mx.array:
    return quantize_rows(w, slice(0, w.shape[0]), bits)


def wkey(i: int, module: str) -> str:
    return f"backbone.layers.{i}.{module}.weight"


def quantize_modules(cfg, p, modules=MODULES, bits: int = 4, fmt=g64, in_proj: dict | None = None) -> dict:
    """Weight fake quant of `modules` in every layer. in_proj: {layer: weight} overrides in_proj
    (e.g. GPTQ / per-slice results)."""
    q = dict(p)
    for i in range(cfg.n_layer):
        for m in modules:
            q[wkey(i, m)] = fmt(p[wkey(i, m)], bits)
        if in_proj is not None:
            q[wkey(i, "mixer.in_proj")] = in_proj[i]
    mx.eval(q)
    return q


def in_proj_by_slice(cfg, w: mx.array, slice_bits: dict) -> mx.array:
    """g64 RTN with a bit width per in_proj slice (None = unquantized)."""
    parts = []
    for s in SLICES:
        rows = w[slice_rows(cfg, s)]
        parts.append(rows if slice_bits.get(s) is None else g64(rows, slice_bits[s]))
    return mx.concatenate(parts, axis=0)


def row_bits(cfg, slice_bits: dict) -> np.ndarray:
    return np.concatenate([np.full(slice_rows(cfg, s).stop - slice_rows(cfg, s).start, slice_bits[s]) for s in SLICES])


def act_in(bits: int, extra: list | None = None) -> M.QuantConfig:
    """Per-token `bits` at every Linear input (A8in), plus `extra` rules first."""
    return M.QuantConfig(rules=(extra or []) + [("*.input", per_token_fq(bits))])


def act_slices(bits: int) -> M.QuantConfig:
    return M.QuantConfig(rules=[(f"*.mixer.in_proj.{s}", per_token_fq(bits)) for s in SLICES])


# ======================================================================================
# GPTQ
# ======================================================================================

def hessians(cfg, p, ids, quant_extra: list | None = None) -> list[np.ndarray]:
    """Per layer, Σ u uᵀ (float64) of the in_proj inputs u over the windows `ids` (one at a time)."""
    H = [np.zeros((cfg.d_model, cfg.d_model)) for _ in range(cfg.n_layer)]
    acc = {}

    def hook(i):
        def fn(u):
            u2 = u.reshape(-1, u.shape[-1]).astype(mx.float32)
            acc[i] = u2.T @ u2
            return u
        return fn
    quant = M.QuantConfig(rules=[(f"backbone.layers.{i}.mixer.in_proj.input", hook(i)) for i in range(cfg.n_layer)]
                          + (quant_extra or []))
    for w in range(ids.shape[0]):
        forward(cfg, p, ids[w:w + 1], quant)
        for i in range(cfg.n_layer):
            H[i] += np.array(acc[i], np.float64)
        acc.clear()
    return H


def _group_params(Wg: np.ndarray, bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """mx.quantize's g64 scale / bias for each row of Wg (rows, 64), with each row's bit width."""
    s, b = np.empty(Wg.shape[0]), np.empty(Wg.shape[0])
    for nb in np.unique(bits):
        idx = np.nonzero(bits == nb)[0]
        _, sc, bi = mx.quantize(mx.array(Wg[idx].astype(np.float32)), group_size=GROUP, bits=int(nb))
        s[idx], b[idx] = np.array(sc, np.float64)[:, 0], np.array(bi, np.float64)[:, 0]
    return s, b


def _q(w, s, b, levels):
    """mx's affine code: round half up (floor(x + 0.5)), clipped to [0, 2^b - 1]."""
    return np.clip(np.floor((w - b) / s + 0.5), 0, levels) * s + b


def gptq(W: np.ndarray, H: np.ndarray, bits: np.ndarray, damp: float = 0.01, block: int = 128) -> np.ndarray:
    """GPTQ of W (out, in) against Hessian H (in, in) with per-row bit widths, g64 grid."""
    W = W.astype(np.float64).copy()
    n = W.shape[1]
    H = H.copy()
    dead = np.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += damp * np.mean(np.diag(H)) * np.eye(n)
    U = np.linalg.cholesky(np.linalg.inv(H)).T          # Hinv = Uᵀ U, U upper
    levels = (2.0 ** bits - 1)
    Q = np.zeros_like(W)
    for b0 in range(0, n, block):
        b1 = min(b0 + block, n)
        W1, E1 = W[:, b0:b1].copy(), np.zeros((W.shape[0], b1 - b0))
        for i in range(b1 - b0):
            if (b0 + i) % GROUP == 0:
                s, bb = _group_params(W1[:, i:i + GROUP], bits)
            q = _q(W1[:, i], s, bb, levels)
            Q[:, b0 + i] = q
            e = (W1[:, i] - q) / U[b0 + i, b0 + i]
            W1[:, i:] -= np.outer(e, U[b0 + i, b0 + i:b1])
            E1[:, i] = e
        W[:, b1:] -= E1 @ U[b0:b1, b1:]
    return Q


def gptq_in_proj(cfg, p, H, slice_bits: dict) -> dict:
    rb = row_bits(cfg, slice_bits)
    out = {}
    for i in range(cfg.n_layer):
        W = np.array(p[wkey(i, "mixer.in_proj")], np.float64)
        out[i] = mx.array(gptq(W, H[i], rb).astype(np.float32))
    return out


def check_gptq_grid(cfg, w_gptq: mx.array, slice_bits: dict) -> float:
    """Max |w - g64(w)| of a GPTQ result: 0 if every group is on mx.quantize's own grid for those
    values (then mx.quantize would pack it as is). Reported, not required."""
    return float(mx.max(mx.abs(w_gptq - in_proj_by_slice(cfg, w_gptq, slice_bits))))


# ======================================================================================
# Item 3: granularity
# ======================================================================================

def eval_windows():
    return windows(4097, 4, skip=2)


def main_granularity(args):
    rows, curves = [], []
    for model in MODELS:
        print(f"[{model}]", flush=True)
        cfg, p = M.load_model(f"weights/{model}-mlx")
        ev = Evaluator(cfg, p, eval_windows())
        pc, gq = quantize_modules(cfg, p, fmt=per_channel), quantize_modules(cfg, p, fmt=g64)
        for name, pp, quant, w, a in (
                ("W4 per-channel + A8slices (earlier W4A8)", pc, act_slices(8), "per-channel", "A8slices"),
                ("W4 g64 + A8slices", gq, act_slices(8), "g64", "A8slices"),
                ("W4 per-channel + A8in", pc, act_in(8), "per-channel", "A8in"),
                ("W4 g64 + A8in (W4A8 default)", gq, act_in(8), "g64", "A8in"),
                ("W4 per-channel only", pc, None, "per-channel", "none"),
                ("W4 g64 only", gq, None, "g64", "none"),
                ("A8in only", p, act_in(8), "fp", "A8in"),
                ("A8slices only", p, act_slices(8), "fp", "A8slices")):
            rows.append(ev(name, pp, quant, curves=curves, model=model, weights=w, acts=a))
    write_json(args.out / "wquant_granularity.json", {"meta": meta(), "rows": rows})
    write_csv(args.out / "wquant_granularity.csv", rows)
    write_csv(args.out / "wquant_granularity_curves.csv", curves)


def meta(**kw):
    return {"precision": QUANT_PREC.name, "eval": "WikiText-103 test, 4 x 4096 (skip 2 windows)",
            "calibration": f"WikiText-103 train, {N_CAL} x {CAL_WIN - 1}", "weight_format": "g64 = mx.quantize affine, group 64",
            **kw}


# ======================================================================================
# Item 4: one module type at a time
# ======================================================================================

def main_modules(args):
    rows = []
    for model in MODELS:
        print(f"[{model}]", flush=True)
        cfg, p = M.load_model(f"weights/{model}-mlx")
        ev = Evaluator(cfg, p, eval_windows())
        rows.append(ev("A8in only", p, act_in(8), model=model, w4_modules="none"))
        for m in MODULES:
            rows.append(ev(f"W4 g64 {m} + A8in", quantize_modules(cfg, p, (m,)), act_in(8), model=model, w4_modules=m))
            rows.append(ev(f"W4 g64 {m} only", quantize_modules(cfg, p, (m,)), None, model=model, w4_modules=m + " (no A)"))
        rows.append(ev("W4 g64 all + A8in", quantize_modules(cfg, p), act_in(8), model=model, w4_modules="all"))
        n_w = {m: sum(p[wkey(i, m)].size for i in range(cfg.n_layer)) for m in MODULES}
        for r in rows:
            if r["model"] == model and r["w4_modules"].split(" ")[0] in n_w:
                r["weights_share"] = n_w[r["w4_modules"].split(" ")[0]] / sum(n_w.values())
    write_json(args.out / "wquant_modules.json", {"meta": meta(), "rows": rows})
    write_csv(args.out / "wquant_modules.csv", rows)


# ======================================================================================
# Items 5-6: sensitivity, allocation, GPTQ, bias correction
# ======================================================================================

SENS_BITS = (2, 3, 4, 8)


def sensitivity(cfg, p) -> dict:
    ev = Evaluator(cfg, p, windows(2049, 2, skip=4))
    kl = {}
    for s in SLICES:
        for b in SENS_BITS:
            q = dict(p)
            for i in range(cfg.n_layer):
                q[wkey(i, "mixer.in_proj")] = in_proj_by_slice(cfg, p[wkey(i, "mixer.in_proj")], {s: b})
            mx.eval(q)
            kl[(s, b)] = ev(f"in_proj[{s}] {b}b g64", q)["mean_kl"]
    return kl


def allocate(cfg, kl: dict, budget: float) -> dict:
    rows = {s: slice_rows(cfg, s).stop - slice_rows(cfg, s).start for s in SLICES}
    total = sum(rows.values())
    bits = {s: SENS_BITS[0] for s in SLICES}
    while True:
        used = sum(rows[s] * bits[s] for s in SLICES)
        best, best_gain = None, 0.0
        for s in SLICES:
            k = SENS_BITS.index(bits[s])
            if k + 1 == len(SENS_BITS):
                continue
            nb = SENS_BITS[k + 1]
            if used + rows[s] * (nb - bits[s]) > budget * total + 1e-9:
                continue
            gain = (kl[(s, bits[s])] - kl[(s, nb)]) / ((nb - bits[s]) * rows[s])
            if gain > best_gain:
                best, best_gain = (s, nb), gain
        if best is None:
            return bits
        bits[best[0]] = best[1]


def allocate_exact(cfg, kl: dict, budget: float) -> dict:
    import itertools
    rows = np.array([slice_rows(cfg, s).stop - slice_rows(cfg, s).start for s in SLICES], float)
    best, best_kl = None, np.inf
    for combo in itertools.product(SENS_BITS, repeat=len(SLICES)):
        if (rows * combo).sum() > budget * rows.sum() + 1e-9:
            continue
        tot = sum(kl[(s, b)] for s, b in zip(SLICES, combo))
        if tot < best_kl:
            best, best_kl = combo, tot
    return dict(zip(SLICES, best))


def main_method_exact(args):
    import csv
    sens = [r for r in csv.DictReader(open(args.out / "wquant_method_alloc.csv")) if r["kind"] == "sensitivity"]
    rows, alloc_rows = [], []
    cal = train_windows()
    for model in MODELS:
        print(f"[{model}]", flush=True)
        cfg, p = M.load_model(f"weights/{model}-mlx")
        kl = {(r["slice"], int(r["bits"])): float(r["kl"]) for r in sens if r["model"] == model}
        H = hessians(cfg, p, cal)
        ev = Evaluator(cfg, p, eval_windows())
        for budget in (4.0, 3.5, 3.0):
            for how, fn in (("greedy", allocate), ("exact", allocate_exact)):
                bits = fn(cfg, kl, budget)
                pred = sum(kl[(s, bits[s])] for s in SLICES)
                alloc_rows.append({"model": model, "budget": budget, "allocator": how, "avg_bits": avg_bits(cfg, bits),
                                   "predicted_sum_kl": pred, **{f"bits_{s}": bits[s] for s in SLICES}})
                print(f"  {budget} {how}: {bits} avg {avg_bits(cfg, bits):.3f}, Σ isolated KL {pred:.4f}", flush=True)
                if how == "greedy":
                    continue
                for method, use_gptq in (("RTN", False), ("GPTQ", True)):
                    ip = (gptq_in_proj(cfg, p, H, bits) if use_gptq else
                          {i: in_proj_by_slice(cfg, p[wkey(i, "mixer.in_proj")], bits) for i in range(cfg.n_layer)})
                    pq = quantize_modules(cfg, p, ("mixer.out_proj", "mlp.fc1", "mlp.fc2"), in_proj=ip)
                    rows.append(ev(f"exact-allocated {method} @ {budget}", pq, act_in(8), model=model, budget=budget,
                                   method=f"exact-allocated {method}", avg_bits=avg_bits(cfg, bits),
                                   bits=" ".join(f"{s}:{bits[s]}" for s in SLICES)))
        mx.clear_cache()
    write_json(args.out / "wquant_method_exact.json", {"meta": meta(), "rows": rows, "allocation": alloc_rows})
    write_csv(args.out / "wquant_method_exact.csv", rows)
    write_csv(args.out / "wquant_method_exact_alloc.csv", alloc_rows)


def avg_bits(cfg, bits: dict) -> float:
    rb = row_bits(cfg, bits)
    return float(rb.mean())


def bias_correction(cfg, p, pq, ids, a_bits: int = 8) -> M.QuantConfig:
    """Per in_proj output channel b = E[W u - Ŵ Q(u)] on the quantized model's own inputs u; returns
    rules adding b to each in_proj slice output."""
    sums = {i: mx.zeros((sum(cfg.split_sizes),)) for i in range(cfg.n_layer)}
    n_tok = [0]
    aq = per_token_fq(a_bits)

    def hook(i):
        W, Wq = p[wkey(i, "mixer.in_proj")], pq[wkey(i, "mixer.in_proj")]

        def fn(u):
            u2 = u.reshape(-1, u.shape[-1])
            sums[i] = sums[i] + mx.sum(u2 @ W.T - aq(u2) @ Wq.T, axis=0)
            if i == 0:
                n_tok[0] += u2.shape[0]
            return aq(u)          # the quantized model's own A8 input
        return fn
    quant = M.QuantConfig(rules=[(f"backbone.layers.{i}.mixer.in_proj.input", hook(i)) for i in range(cfg.n_layer)]
                          + [("*.input", aq)])
    for w in range(ids.shape[0]):
        forward(cfg, pq, ids[w:w + 1], quant)
        mx.eval(list(sums.values()))
    bounds = np.cumsum([0] + cfg.split_sizes)
    rules = []
    for i in range(cfg.n_layer):
        b = sums[i] / n_tok[0]
        for k, s in enumerate(SLICES):
            rules.append((f"backbone.layers.{i}.mixer.in_proj.{s}", lambda x, v=b[int(bounds[k]):int(bounds[k + 1])]: x + v))
    return M.QuantConfig(rules=rules)


def main_method(args):
    rows, curves, alloc_rows = [], [], []
    cal = train_windows()
    for model in MODELS:
        print(f"[{model}] sensitivity", flush=True)
        cfg, p = M.load_model(f"weights/{model}-mlx")
        kl = sensitivity(cfg, p)
        for (s, b), v in kl.items():
            alloc_rows.append({"model": model, "kind": "sensitivity", "slice": s, "bits": b, "kl": v,
                               "rows_per_layer": slice_rows(cfg, s).stop - slice_rows(cfg, s).start})
        t0 = time.time()
        H = hessians(cfg, p, cal)
        print(f"[{model}] Hessians ({time.time() - t0:.0f}s)", flush=True)
        ev = Evaluator(cfg, p, eval_windows())
        rest = quantize_modules(cfg, p, ("mixer.out_proj", "mlp.fc1", "mlp.fc2"))
        rows.append(ev("ref: in_proj fp, rest W4 g64, A8in", rest, act_in(8), curves=curves, model=model,
                       budget=None, method="fp in_proj", avg_bits=16.0))
        for budget in (4.0, 3.5, 3.0):
            bits = allocate(cfg, kl, budget)
            ab = avg_bits(cfg, bits)
            alloc_rows.append({"model": model, "kind": "allocation", "budget": budget, "avg_bits": ab,
                               **{f"bits_{s}": bits[s] for s in SLICES}})
            print(f"[{model}] budget {budget}: {bits} (avg {ab:.3f})", flush=True)
            configs = []
            if budget == int(budget):
                uni = {s: int(budget) for s in SLICES}
                configs += [("uniform RTN", uni, False), ("uniform GPTQ", uni, True)]
            configs += [("allocated RTN", bits, False), ("allocated GPTQ", bits, True)]
            for method, sb, use_gptq in configs:
                t0 = time.time()
                if use_gptq:
                    ip = gptq_in_proj(cfg, p, H, sb)
                    grid = max(check_gptq_grid(cfg, ip[i], sb) for i in range(cfg.n_layer))
                else:
                    ip = {i: in_proj_by_slice(cfg, p[wkey(i, "mixer.in_proj")], sb) for i in range(cfg.n_layer)}
                    grid = 0.0
                pq = quantize_modules(cfg, p, ("mixer.out_proj", "mlp.fc1", "mlp.fc2"), in_proj=ip)
                extra = dict(model=model, budget=budget, method=method, avg_bits=avg_bits(cfg, sb),
                             bits=" ".join(f"{s}:{sb[s]}" for s in SLICES), regrid_maxabs=grid,
                             quantize_s=round(time.time() - t0, 1))
                rows.append(ev(f"{method} @ {budget}", pq, act_in(8), curves=curves, **extra))
                if method == "allocated GPTQ" or (method == "uniform RTN" and budget == 4.0):
                    bc = bias_correction(cfg, p, pq, cal[:16])
                    bc.rules += [("*.input", per_token_fq(8))]
                    rows.append(ev(f"{method} @ {budget} + bias corr", pq, bc, curves=curves,
                                   **{**extra, "method": method + " + bias corr"}))
        mx.clear_cache()
    write_json(args.out / "wquant_method.json", {"meta": meta(gptq="in_proj, damp 0.01, natural order, Hessian from fp model",
                                                              bias_correction="16 train windows, quantized model's own inputs"),
                                                 "rows": rows, "allocation": alloc_rows})
    write_csv(args.out / "wquant_method.csv", rows)
    write_csv(args.out / "wquant_method_alloc.csv", alloc_rows)
    write_csv(args.out / "wquant_method_curves.csv", curves)
    plot_curves(curves, args.out / "wquant_method.png")


def plot_curves(curves, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from eval.angle_drift import INK, INK2, SURFACE
    keep = ("ref: in_proj fp, rest W4 g64, A8in", "uniform RTN @ 4.0", "allocated GPTQ @ 4.0",
            "allocated GPTQ @ 4.0 + bias corr", "allocated GPTQ @ 3.0", "allocated GPTQ @ 3.0 + bias corr")
    colors = ("#8a8a8a", "#2a6fdb", "#0f9d58", "#0b5d36", "#e8710a", "#a04c00")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), facecolor=SURFACE, sharey=True)
    for ax, model in zip(axes, MODELS):
        for name, c in zip(keep, colors):
            pts = [r for r in curves if r.get("model") == model and r["config"] == name]
            if pts:
                ax.plot([r["position"] for r in pts], [r["dnll"] for r in pts], color=c, lw=2, label=name)
        ax.set_title(model, color=INK, loc="left")
        ax.set_xlabel("token position", color=INK2)
        ax.axhline(0, color=INK2, lw=0.5)
        ax.set_facecolor(SURFACE)
    axes[0].set_ylabel("ΔNLL (nats/token)", color=INK2)
    axes[1].legend(fontsize=7, frameon=False)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    print(f"wrote {path}")


# ======================================================================================
# Item 7: Hadamard
# ======================================================================================

def sylvester(n: int) -> np.ndarray:
    H = np.ones((1, 1))
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    assert H.shape[0] == n
    return H


def paley12() -> np.ndarray:
    """Hadamard matrix of order 12 (Paley construction I, q = 11)."""
    q = 11
    residues = {(x * x) % q for x in range(1, q)}
    chi = lambda a: 0 if a % q == 0 else (1 if a % q in residues else -1)  # noqa: E731
    Qm = np.array([[chi(j - i) for j in range(q)] for i in range(q)], float)
    S = np.zeros((q + 1, q + 1))
    S[0, 1:], S[1:, 0], S[1:, 1:] = 1, -1, Qm
    H = np.eye(q + 1) + S
    assert np.allclose(H @ H.T, (q + 1) * np.eye(q + 1))
    return H


def residual_rotation(d: int, seed: int = 0) -> np.ndarray:
    assert d == 768, "H12 ⊗ H64 is built for d_model = 768"
    H = np.kron(paley12(), sylvester(64)) / np.sqrt(d)
    s = np.random.default_rng(seed).choice([-1.0, 1.0], d)
    Q = s[:, None] * H
    assert np.allclose(Q @ Q.T, np.eye(d), atol=1e-10)
    return Q


def rotate_residual(cfg, p, Q: np.ndarray) -> dict:
    Qm = mx.array(Q.astype(np.float32))
    q = dict(p)
    E = p["backbone.embedding.weight"]
    q["backbone.embedding.weight"] = E @ Qm
    for i in range(cfg.n_layer):
        pre = f"backbone.layers.{i}"
        for norm, lin in (("norm", "mixer.in_proj"), ("norm2", "mlp.fc1")):
            q[wkey(i, lin)] = (p[wkey(i, lin)] * p[f"{pre}.{norm}.weight"][None]) @ Qm
            q[f"{pre}.{norm}.weight"] = mx.ones_like(p[f"{pre}.{norm}.weight"])
        for lin in ("mixer.out_proj", "mlp.fc2"):
            q[wkey(i, lin)] = Qm.T @ p[wkey(i, lin)]
    q["lm_head.weight"] = (E * p["backbone.norm_f.weight"][None]) @ Qm
    q["backbone.norm_f.weight"] = mx.ones_like(p["backbone.norm_f.weight"])
    mx.eval(q)
    return q


def x_rotate(cfg, p) -> dict:
    """Per-head Hadamard Hm (P x P) on x: in_proj x rows W_h -> Hmᵀ W_h, and "<mixer>.x_rot" = Hm."""
    H, P = cfg.nheads, cfg.headdim
    Hm = mx.array((sylvester(P) / np.sqrt(P)).astype(np.float32))
    q = dict(p)
    xs = slice_rows(cfg, "x")
    for i in range(cfg.n_layer):
        W = p[wkey(i, "mixer.in_proj")]
        Wx = W[xs].reshape(H, P, -1)
        Wx = (Hm.T[None] @ Wx).reshape(H * P, -1)
        q[wkey(i, "mixer.in_proj")] = mx.concatenate([W[:xs.start], Wx, W[xs.stop:]], axis=0)
        q[f"backbone.layers.{i}.mixer.x_rot"] = Hm
    mx.eval(q)
    return q


def fp_equivalence(cfg, p, q, ids) -> dict:
    """fp32 equivalence of a rotated model: chunked prefill KL and max |Δ logit|, plus 16 decode
    steps from the prefill state (step path)."""
    fh0, lg0, c0 = M.forward_chunked(cfg, p, mx.array(ids), prec=QUANT_PREC)
    fh1, lg1, c1 = M.forward_chunked(cfg, q, mx.array(ids), prec=QUANT_PREC)
    out = {"prefill_maxabs_logit": float(mx.max(mx.abs(lg0 - lg1))),
           "prefill_max_logit": float(mx.max(mx.abs(lg0)))}
    tok = mx.array(ids[:, -1])
    worst = 0.0
    for _ in range(16):
        _, a, c0 = M.step(cfg, p, tok, c0, QUANT_PREC)
        _, b, c1 = M.step(cfg, q, tok, c1, QUANT_PREC)
        worst = max(worst, float(mx.max(mx.abs(a - b))))
        tok = mx.argmax(a, axis=-1)
    out["decode16_maxabs_logit"] = worst
    return out


def main_hadamard(args):
    rows, eq = [], []
    cal = train_windows()
    for model in MODELS:
        print(f"[{model}]", flush=True)
        cfg, p = M.load_model(f"weights/{model}-mlx")
        ev = Evaluator(cfg, p, eval_windows())
        short = windows(257, 2, skip=40)
        pr = rotate_residual(cfg, p, residual_rotation(cfg.d_model))
        eq.append({"model": model, "rotation": "residual Q (H12 x H64, random signs)", **fp_equivalence(cfg, p, pr, short)})
        px = x_rotate(cfg, p)
        eq.append({"model": model, "rotation": "per-head x (H64)", **fp_equivalence(cfg, p, px, short)})
        print("  fp32 equivalence:", eq[-2:], flush=True)
        rows.append(ev("rotated residual, no quant", pr, model=model, rot="residual", exp="7a"))

        # 7a: residual rotation, W4A8 / W4A4, plain RTN and method 5 (allocated GPTQ @ 4.0)
        kl_rows = [r for r in json_rows(args.out / "wquant_method.json", "allocation")
                   if r["model"] == model and r["kind"] == "allocation" and r["budget"] == 4.0]
        alloc = {s: int(kl_rows[0][f"bits_{s}"]) for s in SLICES}
        for rot_name, base in (("none", p), ("residual", pr)):
            w4 = quantize_modules(cfg, base)
            H = hessians(cfg, base, cal)
            m5 = quantize_modules(cfg, base, ("mixer.out_proj", "mlp.fc1", "mlp.fc2"), in_proj=gptq_in_proj(cfg, base, H, alloc))
            for a in (8, 4):
                rows.append(ev(f"[rot {rot_name}] W4 g64 RTN + A{a}in", w4, act_in(a), model=model, rot=rot_name, exp="7a", acts=f"A{a}in"))
                rows.append(ev(f"[rot {rot_name}] method 5 (alloc GPTQ @4.0) + A{a}in", m5, act_in(a), model=model, rot=rot_name, exp="7a", acts=f"A{a}in"))
            mx.clear_cache()

        # 7b: per-head x rotation; the x slice's activation and in_proj's x rows
        xs = "*.mixer.in_proj.x"
        for rot_name, base in (("none", p), ("x per-head", px)):
            wx = {i: in_proj_by_slice(cfg, base[wkey(i, "mixer.in_proj")], {"x": 4}) for i in range(cfg.n_layer)}
            pw = quantize_modules(cfg, base, (), in_proj=wx)
            for name, pp, quant in (("x act A8", base, M.QuantConfig(rules=[(xs, per_token_fq(8))])),
                                    ("x act A4", base, M.QuantConfig(rules=[(xs, per_token_fq(4))])),
                                    ("x rows W4 g64", pw, None),
                                    ("x rows W4 g64 + x act A4", pw, M.QuantConfig(rules=[(xs, per_token_fq(4))]))):
                rows.append(ev(f"[rot {rot_name}] {name}", pp, quant, model=model, rot=rot_name, exp="7b"))
        mx.clear_cache()
    write_json(args.out / "wquant_hadamard.json", {"meta": meta(), "fp32_equivalence": eq, "rows": rows})
    write_csv(args.out / "wquant_hadamard.csv", rows)
    write_csv(args.out / "wquant_hadamard_equivalence.csv", eq)


def json_rows(path: Path, key: str) -> list:
    import json
    return json.load(open(path))[key]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("study", choices=["granularity", "modules", "method", "hadamard", "method_exact"])
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    mx.set_cache_limit(2 * 2**30)
    {"granularity": main_granularity, "modules": main_modules, "method": main_method,
     "hadamard": main_hadamard, "method_exact": main_method_exact}[args.study](args)


if __name__ == "__main__":
    main()
