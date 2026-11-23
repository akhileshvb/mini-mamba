"""Shared pieces of the eval studies: real-text windows, per-position NLL / KL, fake quantizers.

QUANT_PREC is the numeric policy of every quantization experiment: the MLX fp32 model with
wrap_angles on (Precision.wrap_angles; the stored angle stays in [0, 2π), so fp32 keeps ~1e-7 rad
resolution however long the sequence). Parity tests stay on the unwrapped convention.
"""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import numpy as np

from mamba3 import model as M

WIKITEXT = Path("data/wikitext/wikitext-103-raw-v1/test-00000-of-00001.parquet")
TOKENIZER = Path("data/tokenizer-llama31")
TOKEN_CACHE = Path("data/wikitext103_test_llama31_ids.npy")

QUANT_PREC = replace(M.FP32, name="fp32_wrap", wrap_angles=True)


# --------------------------------------------------------------------------------------
# Text
# --------------------------------------------------------------------------------------

def tokenizer():
    from transformers import AutoTokenizer
    if not (TOKENIZER / "tokenizer.json").exists():
        raise SystemExit("missing tokenizer; see README (hf download unsloth/Meta-Llama-3.1-8B ...)")
    return AutoTokenizer.from_pretrained(str(TOKENIZER))


def wikitext_ids() -> np.ndarray:
    """WikiText-103 test, raw text concatenated, Llama-3.1 tokenized (no special tokens). Cached."""
    if TOKEN_CACHE.exists():
        return np.load(TOKEN_CACHE)
    import pyarrow.parquet as pq
    if not WIKITEXT.exists():
        raise SystemExit("missing data; see README (hf download Salesforce/wikitext ...)")
    ids = tokenizer()("".join(pq.read_table(WIKITEXT).column("text").to_pylist()), add_special_tokens=False).input_ids
    arr = np.array(ids, dtype=np.int32)
    np.save(TOKEN_CACHE, arr)
    return arr


def windows(win: int, n: int, skip: int = 0, bos: int = 128000) -> np.ndarray:
    """(n, win) int32: BOS + (win - 1) text tokens each, non-overlapping, after `skip` windows of the
    same length (so calibration and evaluation windows never overlap when skip >= n_calib)."""
    ids, k = wikitext_ids(), win - 1
    if (skip + n) * k > len(ids):
        raise ValueError(f"WikiText-103 test has {len(ids)} tokens: not enough for {skip + n} x {win}")
    return np.array([[bos] + list(ids[(skip + j) * k:(skip + j + 1) * k]) for j in range(n)], dtype=np.int32)


# --------------------------------------------------------------------------------------
# Per-position NLL and KL from final hidden states (lm_head in position chunks)
# --------------------------------------------------------------------------------------

def _logprobs(p, fh):
    lg = M._lin(fh, p["lm_head.weight"], M.FP32).astype(mx.float32)
    return lg - mx.logsumexp(lg, axis=-1, keepdims=True)


def nll_per_position(p, fh, ids, chunk: int = 512) -> np.ndarray:
    """(B, L-1) next-token NLL."""
    ids = mx.array(ids)
    out = []
    for c0 in range(0, fh.shape[1] - 1, chunk):
        c1 = min(c0 + chunk, fh.shape[1] - 1)
        lp = _logprobs(p, fh[:, c0:c1])
        out.append(-mx.take_along_axis(lp, ids[:, c0 + 1:c1 + 1, None], axis=-1)[..., 0])
        mx.eval(out[-1])
    return np.array(mx.concatenate(out, axis=1), dtype=np.float64)


def kl_dnll_per_position(p, fh_base, fh, ids, chunk: int = 512, p_pert=None) -> tuple[np.ndarray, np.ndarray]:
    """(B, L-1) KL(base || perturbed) and ΔNLL = NLL(perturbed) - NLL(base), per position.

    The base logits use p's lm_head; the perturbed ones use p_pert's (default: p's too, which is
    right only when the perturbation leaves lm_head and the final-hidden basis alone)."""
    ids = mx.array(ids)
    p_pert = p if p_pert is None else p_pert
    kls, ds = [], []
    for c0 in range(0, fh.shape[1] - 1, chunk):
        c1 = min(c0 + chunk, fh.shape[1] - 1)
        lb, lq = _logprobs(p, fh_base[:, c0:c1]), _logprobs(p_pert, fh[:, c0:c1])
        kls.append(mx.sum(mx.exp(lb) * (lb - lq), axis=-1))
        tgt = ids[:, c0 + 1:c1 + 1, None]
        ds.append(mx.take_along_axis(lb, tgt, axis=-1)[..., 0] - mx.take_along_axis(lq, tgt, axis=-1)[..., 0])
        mx.eval(kls[-1], ds[-1])
    return (np.array(mx.concatenate(kls, axis=1), dtype=np.float64),
            np.array(mx.concatenate(ds, axis=1), dtype=np.float64))


def bucket(x: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean over windows, then over position buckets of `size`: (bucket centers, values)."""
    m = x.mean(0) if x.ndim == 2 else x
    n = len(m) // size
    return (np.arange(n) + 0.5) * size, m[: n * size].reshape(n, size).mean(1)


# --------------------------------------------------------------------------------------
# Fake quantizers
# --------------------------------------------------------------------------------------

def _round(mode: str):
    return {"rtn": np.round, "floor": np.floor}[mode]


def uniform_fq(absmax: float, bits: int, mode: str):
    """Symmetric uniform b-bit fake quant on [-absmax, absmax] (one scale). mode 'rtn' (unbiased
    on average) or 'floor' (biased by -Δ/2 on average)."""
    qmax = 2 ** (bits - 1) - 1
    delta = absmax / qmax
    rnd = mx.round if mode == "rtn" else mx.floor
    return lambda x: mx.clip(rnd(x / delta), -qmax, qmax) * delta


def ef_fq(absmax: float, bits: int, mode: str, stats: dict | None = None):
    """Error-feedback fake quant of an activation sequence x: (B, L, C), sequential over L.

        v_t = x_t + r_{t-1},   q_t = Q(v_t),   r_t = v_t - q_t      (r per batch row and channel)

    so the error q_t - x_t = r_{t-1} - r_t telescopes: its mean over T steps is (r_0 - r_T)/T,
    i.e. no bias even for a biased rounding Q (floor), at the price of a larger per-step error.
    Applied over a whole teacher-forced sequence (forward_chunked), it is the same as quantizing
    step by step in decode. If `stats` is a dict, error moments are accumulated into it."""
    qmax = 2 ** (bits - 1) - 1
    delta = absmax / qmax
    rnd = _round(mode)

    def fn(x):
        xn = np.array(x.astype(mx.float32), dtype=np.float64)
        q, r = np.empty_like(xn), np.zeros(xn.shape[::2])
        for t in range(xn.shape[1]):
            v = xn[:, t] + r
            q[:, t] = np.clip(rnd(v / delta), -qmax, qmax) * delta
            r = v - q[:, t]
        if stats is not None:
            accumulate_error(stats, q - xn, delta)
        return mx.array(q.astype(np.float32))
    return fn


def per_token_fq(bits: int):
    """Symmetric b-bit RTN with one dynamic scale per token: absmax over the last (channel) axis."""
    qmax = 2 ** (bits - 1) - 1

    def fn(x):
        delta = mx.maximum(mx.max(mx.abs(x), axis=-1, keepdims=True), 1e-30) / qmax
        return mx.clip(mx.round(x / delta), -qmax, qmax) * delta
    return fn


def ef_per_token_fq(bits: int):
    """Error feedback (as ef_fq) with a per-token scale: v_t = x_t + r_{t-1}, Δ_t = absmax(v_t)/qmax,
    q_t = RTN(v_t; Δ_t), r_t = v_t - q_t."""
    qmax = 2 ** (bits - 1) - 1

    def fn(x):
        xn = np.array(x.astype(mx.float32), dtype=np.float64)
        q, r = np.empty_like(xn), np.zeros(xn.shape[::2])
        for t in range(xn.shape[1]):
            v = xn[:, t] + r
            d = np.maximum(np.abs(v).max(-1, keepdims=True), 1e-30) / qmax
            q[:, t] = np.clip(np.round(v / d), -qmax, qmax) * d
            r = v - q[:, t]
        return mx.array(q.astype(np.float32))
    return fn


def with_stats(fn, delta: float, stats: dict):
    """Wrap a fake quant so the error (q - x) moments per channel are accumulated in `stats`."""
    def wrapped(x):
        q = fn(x)
        accumulate_error(stats, np.array(q, np.float64) - np.array(x.astype(mx.float32), np.float64), delta)
        return q
    return wrapped


def accumulate_error(stats: dict, err: np.ndarray, delta: float) -> None:
    """Per-channel sums of err/Δ and (err/Δ)² over all leading axes (batch, position)."""
    e = (err / delta).reshape(-1, err.shape[-1])
    stats["n"] = stats.get("n", 0) + e.shape[0]
    stats["s1"] = stats.get("s1", 0) + e.sum(0)
    stats["s2"] = stats.get("s2", 0) + (e ** 2).sum(0)


def error_summary(stats_by_layer: dict) -> dict:
    """Per-channel bias (mean error) and std, in units of the quant step Δ, summarized over every
    (layer, channel): mean |bias|, rms bias, mean std."""
    biases, stds = [], []
    for s in stats_by_layer.values():
        mean = s["s1"] / s["n"]
        biases.append(mean)
        stds.append(np.sqrt(np.maximum(s["s2"] / s["n"] - mean ** 2, 0)))
    b, sd = np.concatenate(biases), np.concatenate(stds)
    return {"bias_mean_abs_delta": float(np.abs(b).mean()), "bias_rms_delta": float(np.sqrt((b ** 2).mean())),
            "std_mean_delta": float(sd.mean()), "channels": int(b.size)}


def calib_absmax(cfg, p, calib, slices, prec=QUANT_PREC) -> dict:
    """Per-layer absmax of each in_proj slice over the calibration windows: {(layer, slice): float}."""
    rec = {}
    M.forward_chunked(cfg, p, mx.array(calib), prec=prec, record=rec, logits=False)
    bounds = np.cumsum([0] + cfg.split_sizes)
    idx = {n: i for i, n in enumerate(M.IN_PROJ_SLICES)}
    return {(i, s): float(mx.abs(rec[f"backbone.layers.{i}.mixer.in_proj.out0"][..., int(bounds[idx[s]]):int(bounds[idx[s] + 1])]).max())
            for i in range(cfg.n_layer) for s in slices}


# --------------------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------------------

def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))
    print(f"wrote {path}")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}")
