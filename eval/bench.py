"""Baseline latency / memory benchmark for the MLX model. Nothing is optimized yet.

    python -m eval.bench [--weights weights/siso-187m-mlx] [--out results/]

Measures, per precision policy:
  * prefill latency (forward_chunked) at L = 128, 1024, 4096. lm_head is applied to the last
    position only, as a prefill needs; full (L, vocab) fp32 logits at 4096 would be 2.1 GB.
    Median of N_PREFILL_REPS after one warmup run.
  * prefill via the step loop (forward_loop) at L = 128, for reference.
  * decode: per-token latency of `step` (greedy argmax fed back, mx.eval every token), median over
    256 tokens after 16 warmup tokens, from a 128-token prefill.
  * peak memory (mx.get_peak_memory, reset before each measurement).
Note: compute is fp32 under both policies. cuda_bf16 only adds rounding ops, so it measures
emulation overhead, not bf16 speed.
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
    fh, _, cache = fwd(cfg, p, ids, prec=prec, logits=False)
    logits = fh[:, -1] @ p["lm_head.weight"].T
    mx.eval(logits, [st.arrays() for st in cache])
    return logits, cache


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


def bench_decode(cfg, p, prec, prompt_len=128) -> dict:
    ids = mx.array(np.random.default_rng(0).integers(0, cfg.vocab_size, (1, prompt_len)))
    logits, cache = _prefill_last_logits(cfg, p, ids, prec)
    tok = mx.argmax(logits, axis=-1)
    mx.reset_peak_memory()
    times = []
    for i in range(DECODE_WARMUP + DECODE_TOKENS):
        t0 = time.perf_counter()
        _, logits, cache = M.step(cfg, p, tok, cache, prec)
        tok = mx.argmax(logits, axis=-1)
        mx.eval(tok, [st.arrays() for st in cache])
        if i >= DECODE_WARMUP:
            times.append(time.perf_counter() - t0)
    med = statistics.median(times)
    return {"prompt_len": prompt_len, "tokens": DECODE_TOKENS, "warmup": DECODE_WARMUP,
            "median_ms": med * 1e3, "p10_ms": float(np.percentile(times, 10)) * 1e3,
            "p90_ms": float(np.percentile(times, 90)) * 1e3, "tokens_per_s": 1 / med,
            "peak_mem_gb": mx.get_peak_memory() / 1e9}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/siso-187m-mlx")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--precisions", nargs="+", default=["fp32", "cuda_bf16"])
    args = ap.parse_args()

    mx.reset_peak_memory()
    cfg, p = M.load_model(args.weights)
    report = {"system": system_info(), "weights_peak_mem_gb": mx.get_peak_memory() / 1e9,
              "timestamp": datetime.now().isoformat(timespec="seconds"), "results": {}}
    for name in args.precisions:
        prec = M.PRECISIONS[name]
        r = {"prefill": [bench_prefill(cfg, p, prec, L) for L in PREFILL_LENS]}
        r["prefill"].append(bench_prefill(cfg, p, prec, 128, loop=True, reps=3))
        r["decode"] = bench_decode(cfg, p, prec)
        report["results"][name] = r
        for row in r["prefill"]:
            print(f"[{name}] prefill {row['path']:7s} L={row['L']:5d}: {row['median_s']*1e3:8.1f} ms "
                  f"({row['tokens_per_s']:8.0f} tok/s), peak {row['peak_mem_gb']:.2f} GB")
        d = r["decode"]
        print(f"[{name}] decode: median {d['median_ms']:.2f} ms/token (p10 {d['p10_ms']:.2f}, p90 {d['p90_ms']:.2f}) "
              f"= {d['tokens_per_s']:.1f} tok/s, peak {d['peak_mem_gb']:.2f} GB")

    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"bench_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
