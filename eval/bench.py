"""Latency / memory benchmark of the MLX model.

    python -m eval.bench [--models siso-187m mimo-187m] [--precisions native_bf16 fp32 native_fp16 cuda_bf16]
    python -m eval.bench --precisions native_bf16 native_bf16_kernels   # + the fused Metal kernels

Per (model, precision): chunked prefill at 128 / 1024 / 4096 (last-position logits only) and the
step loop at 128; decode ms/token (median of 256 after 16 warmup, from a 128-token prefill), eager,
compiled, and compiled + pipelined (async_eval; mean over 256); peak memory; weight bytes; analytic decode FLOPs. cuda_bf16 is fp32 compute plus
emulated rounding, so it measures emulation overhead, not bf16 speed.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import time
from datetime import datetime
from pathlib import Path

import mlx.core as mx
import numpy as np

from mamba3 import model as M

PREFILL_LENS = (128, 1024, 4096)
N_PREFILL_REPS = 5
DECODE_WARMUP, DECODE_TOKENS = 16, 256


def _sh(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def system_info() -> dict:
    return {
        "chip": _sh(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "macos": platform.mac_ver()[0],
        "memory_gb": round(int(_sh(["sysctl", "-n", "hw.memsize"]) or 0) / 2**30, 1),
        "mlx": mx.__version__,
        "device": str(mx.default_device()),
        "git_commit": _sh(["git", "rev-parse", "--short", "HEAD"]),
        "python": platform.python_version(),
    }


def _prefill_last_logits(cfg, p, ids, prec, loop=False):
    fwd = M.forward_loop if loop else M.forward_chunked
    _, logits, cache = fwd(cfg, p, ids, prec=prec, logits="last")
    logits = logits[:, -1]
    mx.eval(logits, [st.arrays() for st in cache])
    return logits, cache


def weight_bytes(p: dict) -> dict:
    """Stored bytes per component. A tied lm_head (same array as the embedding) is counted once; an
    untied one (e.g. quantized separately) is its own component."""
    tied = p["lm_head.weight"] is p["backbone.embedding.weight"]
    emb_name = "embedding (= tied lm_head)" if tied else "embedding"
    groups = {emb_name: 0, **({} if tied else {"lm_head": 0}), "ssm_mixers": 0, "mlps": 0, "norms": 0}
    for k, v in p.items():
        if k == "lm_head.weight" and tied:
            continue
        g = (emb_name if k.startswith("backbone.embedding") else "lm_head" if k == "lm_head.weight" else
             "ssm_mixers" if ".mixer." in k else "mlps" if ".mlp." in k else "norms")
        groups[g] += v.nbytes
    total = sum(groups.values())
    emb = p["backbone.embedding.weight"]
    row = emb.nbytes // emb.shape[0]
    return {**groups, "total": total, "decode_bytes_per_token": total - (0 if tied else groups[emb_name]) + row,
            "note": "Per decode token: all of mixers+mlps+norms, the full lm_head matrix once, plus one "
                    "embedding row for the gather (a tied lm_head is the embedding: counted once)."}


def decode_flops(cfg) -> dict:
    """FLOPs per decode token (2 per multiply-add), from the shapes. The SSM core per layer and head,
    with R ranks (SISO R = 1): two sums of R outer products P x N (current and previous token) and the
    state decay, R readouts S·q_r (P x N each), R-fold x/z/out projections and gates (O(R·P))."""
    H, P, N, R, D = cfg.nheads, cfg.headdim, cfg.d_state, cfg.mimo_rank, cfg.d_model
    d_in_proj = sum(cfg.split_sizes)
    hidden = (cfg.d_intermediate + 127) // 128 * 128          # GatedMLP multiple_of=128 (mlp.py:23)
    lin_per_layer = 2 * D * (d_in_proj + cfg.d_inner + 2 * hidden) + 2 * hidden * D
    linear = cfg.n_layer * lin_per_layer + 2 * D * cfg.vocab_size
    core_per_head = 2 * (2 * R * P * N) + P * N + 2 * R * P * N + 8 * R * P
    core = cfg.n_layer * H * core_per_head
    return {"linear": linear, "ssm_core": core, "total": linear + core}


def bench_prefill(cfg, p, prec, L, loop=False, reps=N_PREFILL_REPS) -> dict:
    ids = mx.array(np.random.default_rng(L).integers(0, cfg.vocab_size, (1, L)))
    _prefill_last_logits(cfg, p, ids, prec, loop)  # warmup
    mx.reset_peak_memory()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        _prefill_last_logits(cfg, p, ids, prec, loop)
        times.append(time.perf_counter() - t0)
    med = statistics.median(times)
    return {"path": "loop" if loop else "chunked", "L": L, "median_s": med, "min_s": min(times),
            "tokens_per_s": L / med, "peak_mem_gb": mx.get_peak_memory() / 1e9, "reps": reps}


def bench_decode(cfg, p, prec, prompt_len=128, compiled=False, pipelined=False, batch=1) -> dict:
    """Greedy decode ms/token. Default: each step is evaluated (mx.eval) before the next is built,
    timed per step (median). pipelined: step t+1 is queued with mx.async_eval before blocking on
    token t (mamba3/generate.py), so steps overlap with Python; timed as total / tokens."""
    ids = mx.array(np.random.default_rng(0).integers(0, cfg.vocab_size, (batch, prompt_len)))
    logits, cache = _prefill_last_logits(cfg, p, ids, prec)
    tok = mx.argmax(logits, axis=-1)
    step = M.compile_step(cfg, p, prec) if compiled else (lambda t, c: M.step(cfg, p, t, c, prec))
    if pipelined:
        return _bench_decode_pipelined(step, tok, cache, compiled, prompt_len, batch)
    mx.reset_peak_memory()
    times = []
    for i in range(DECODE_WARMUP + DECODE_TOKENS):    # warmup also absorbs the compile
        t0 = time.perf_counter()
        _, logits, cache = step(tok, cache)
        tok = mx.argmax(logits, axis=-1)
        mx.eval(tok, [st.arrays() for st in cache])
        if i >= DECODE_WARMUP:
            times.append(time.perf_counter() - t0)
    med = statistics.median(times)
    return {"compiled": compiled, "prompt_len": prompt_len, "tokens": DECODE_TOKENS, "warmup": DECODE_WARMUP,
            "median_ms": med * 1e3, "p10_ms": float(np.percentile(times, 10)) * 1e3,
            "p90_ms": float(np.percentile(times, 90)) * 1e3, "tokens_per_s": 1 / med,
            "peak_mem_gb": mx.get_peak_memory() / 1e9}


def _bench_decode_pipelined(step, tok, cache, compiled, prompt_len, batch) -> dict:
    def nxt(tok, cache):
        _, lg, cache = step(tok, cache)
        tok = mx.argmax(lg, axis=-1)
        mx.async_eval(tok, [st.arrays() for st in cache])
        return tok, cache
    for _ in range(DECODE_WARMUP):
        tok, cache = nxt(tok, cache)
    mx.eval(tok)
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    for _ in range(DECODE_TOKENS):
        new, cache = nxt(tok, cache)
        tok.tolist()                         # the host reads token t while step t + 1 runs
        tok = new
    mx.eval(tok)
    ms = (time.perf_counter() - t0) / DECODE_TOKENS * 1e3
    return {"compiled": compiled, "pipelined": True, "batch": batch, "prompt_len": prompt_len,
            "tokens": DECODE_TOKENS, "warmup": DECODE_WARMUP, "median_ms": ms, "tokens_per_s": batch * 1e3 / ms,
            "peak_mem_gb": mx.get_peak_memory() / 1e9}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["siso-187m", "mimo-187m"])
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--precisions", nargs="+", default=["native_bf16"])
    args = ap.parse_args()

    report = {"system": system_info(), "baseline": args.precisions[0],
              "timestamp": datetime.now().isoformat(timespec="seconds"), "results": {}}
    for model in args.models:
        for name in args.precisions:
            run_one(report, model, name)
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / "bench.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"wrote {out}")


def run_one(report: dict, model: str, prec_name: str) -> None:
    prec = M.PRECISIONS[prec_name]
    name = f"{model}/{prec_name}"
    # Load each (model, policy) on its own so nothing else is resident during its measurements.
    mx.clear_cache()
    cfg, p = M.load_model(f"weights/{model}-mlx", prec=prec)
    mx.clear_cache()
    wb = weight_bytes(p)
    r = {"weight_bytes": wb, "decode_flops": decode_flops(cfg)}
    r["prefill"] = [bench_prefill(cfg, p, prec, L) for L in PREFILL_LENS]
    r["prefill"].append(bench_prefill(cfg, p, prec, 128, loop=True, reps=3))
    r["decode"] = bench_decode(cfg, p, prec)
    r["decode_compiled"] = bench_decode(cfg, p, prec, compiled=True)
    r["decode_async"] = bench_decode(cfg, p, prec, compiled=True, pipelined=True)
    for k in ("decode", "decode_compiled", "decode_async"):
        r[k]["effective_gb_per_s"] = wb["decode_bytes_per_token"] / (r[k]["median_ms"] / 1e3) / 1e9
    report["results"][name] = r
    print(f"[{name}] weights: " + ", ".join(f"{k} {v / 1e6:.1f} MB" for k, v in wb.items() if k != "note"))
    for row in r["prefill"]:
        print(f"[{name}] prefill {row['path']:7s} L={row['L']:5d}: {row['median_s']*1e3:8.1f} ms "
              f"({row['tokens_per_s']:8.0f} tok/s), peak {row['peak_mem_gb']:.2f} GB")
    for k in ("decode", "decode_compiled", "decode_async"):
        d = r[k]
        spread = f" (p10 {d['p10_ms']:.2f}, p90 {d['p90_ms']:.2f})" if "p10_ms" in d else ""
        print(f"[{name}] {k}: {d['median_ms']:.2f} ms/token{spread} "
              f"= {d['tokens_per_s']:.1f} tok/s, ~{d['effective_gb_per_s']:.0f} GB/s weights, peak {d['peak_mem_gb']:.2f} GB")
    fl = r["decode_flops"]
    print(f"[{name}] decode FLOPs/token: linear {fl['linear'] / 1e6:.1f} M, ssm core {fl['ssm_core'] / 1e6:.1f} M")


if __name__ == "__main__":
    main()
