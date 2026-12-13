"""A second, out-of-the-box baseline for every speed result: fp32 weights, MLX one operation at a time.

    python -m eval.naive_baseline --models siso-1.5b mimo-1.5b

The speed results in this repo are measured against a strong baseline: native bf16 with the fused
Metal kernels, a compiled and pipelined decode step (mamba3/generate.py greedy_stream) and the
chunked-scan prefill. This script adds the baseline a reader would get by loading the checkpoint
and running it with no project code: fp32 weights, the reference MLX model op by op (no custom
kernels, no mx.compile), greedy decoding one token per forward pass, prompts read with the
op-by-op chunked scan (the demo's naive side, demo/engine.py).

Both baselines are measured in the same run on the same inputs, so their ratio (fp32 / bf16) is a
same-clock number. Every existing speedup S (measured against bf16 in its own run) is then also
reported against fp32 as S x ratio:
  decode   results/1.5b/<spec_fast dir>/spec_fast.json rows   (same prompt sets and 128 new tokens)
  prefill  results/compose/<model>.json latency rows           (append vs prefill, 512 / 2048 / 8192 tokens)
           results/state_checkpoint/<model>.json prefill_ms    (prefill vs decoding a stored checkpoint)
Output: <out>/naive_baseline.{json,csv} (the measurements) and <out>/speedups_both_baselines.csv
(every row with speedup_vs_bf16 and speedup_vs_fp32). Existing result files are only read.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from eval.common import BOS, tokenizer, windows, write_csv, write_json
from eval.prompts import all_prompts
from mamba3 import model as M
from mamba3.generate import greedy_stream

FAST, NAIVE = M.NATIVE_BF16_K, M.FP32
N_NEW = 128
PREFILL_L = (512, 2048, 8192)
PIECE = 2048                       # the fp32 op-by-op prefill reads long inputs in pieces (memory)
SPEC_DIRS = {"siso-1.5b": "results/1.5b/fast_v4", "mimo-1.5b": "results/1.5b/fast_v4_mimo"}


def naive_decode(cfg, p, prompt: np.ndarray, n_new: int) -> float:
    """Decode seconds after the prompt, fp32 op by op, one token per forward pass, synchronous."""
    _, lg, cache = M.forward_chunked(cfg, p, mx.array(prompt)[None], prec=NAIVE, logits="last")
    tok = mx.argmax(lg[:, -1], axis=-1)
    mx.eval(tok, [st.arrays() for st in cache])
    t0 = time.perf_counter()
    for _ in range(n_new - 1):
        _, lg, cache = M.model_step(cfg, p, tok, cache, NAIVE)
        tok = mx.argmax(lg, axis=-1)
        mx.eval(tok, [st.arrays() for st in cache])
        tok.item()
    return time.perf_counter() - t0


def prefill(cfg, p, ids: np.ndarray, prec, piece: int | None) -> None:
    cache = None
    for s in range(0, ids.shape[1], piece or ids.shape[1]):
        _, _, cache = M.forward_chunked(cfg, p, mx.array(ids[:, s:s + (piece or ids.shape[1])]), cache=cache,
                                        prec=prec, logits=False)
        mx.eval([a for st in cache for a in st.arrays()])


def med(fn, n=3) -> float:
    fn()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return 1e3 * float(np.median(ts))


def measure(model: str, sets: dict) -> list[dict]:
    rows = []
    cfg, pn = M.load_model(f"weights/{model}-mlx", prec=NAIVE)
    _, pf = M.load_model(f"weights/{model}-mlx", prec=FAST)
    warm = sets["wikitext"][0][1]
    naive_decode(cfg, pn, warm, 4)
    greedy_stream(cfg, pf, warm, 4, lambda i: None)
    for set_name, prompts in sets.items():
        tn = sum(naive_decode(cfg, pn, pr, N_NEW) for _, pr in prompts)
        mx.clear_cache()
        tf = sum(greedy_stream(cfg, pf, pr, N_NEW, lambda i: None) for _, pr in prompts)
        mx.clear_cache()
        n = N_NEW * len(prompts)
        rows.append({"model": model, "phase": "decode", "set": set_name, "tokens": n,
                     "fp32_ms": 1e3 * tn / n, "bf16_ms": 1e3 * tf / n, "ratio": tn / tf})
        print(f"[{model}] decode {set_name}: fp32 op-by-op {1e3 * tn / n:.2f} ms/token, bf16 fused "
              f"{1e3 * tf / n:.2f} ms/token -> x{tn / tf:.2f}", flush=True)
    for L in PREFILL_L:
        ids = windows(L, 1, skip=4)
        tn = med(lambda: prefill(cfg, pn, ids, NAIVE, PIECE))
        tf = med(lambda: prefill(cfg, pf, ids, FAST, None))
        mx.clear_cache()
        rows.append({"model": model, "phase": "prefill", "set": f"wiki{L}", "tokens": L,
                     "fp32_ms": tn, "bf16_ms": tf, "ratio": tn / tf})
        print(f"[{model}] prefill {L}: fp32 op-by-op {tn:.0f} ms, bf16 fused {tf:.0f} ms -> x{tn / tf:.2f}", flush=True)
    del pn, pf
    mx.clear_cache()
    return rows


def _rows_with(obj, key):
    if isinstance(obj, dict):
        if key in obj:
            yield obj
        for v in obj.values():
            yield from _rows_with(v, key)
    elif isinstance(obj, list):
        for v in obj:
            yield from _rows_with(v, key)


def combine(meas: list[dict]) -> list[dict]:
    """Every existing speedup against both baselines."""
    out = []
    ratio = {(r["model"], r["phase"], r["set"]): r["ratio"] for r in meas}
    for model in dict.fromkeys(r["model"] for r in meas):
        spec = Path(SPEC_DIRS.get(model, "")) / "spec_fast.json"
        if spec.is_file():
            for r in json.load(open(spec))["rows"]:
                k = ratio.get((model, "decode", r["set"]))
                if k:
                    out.append({"model": model, "result": f"decode ({spec.parent.name})", "set": r["set"], "row": r["decoder"],
                                "ms": r["ms_per_token"], "speedup_vs_bf16": r["speedup"], "speedup_vs_fp32": r["speedup"] * k})
        comp = Path(f"results/compose/{model}.json")
        if comp.is_file():
            for r in _rows_with(json.load(open(comp)), "append_ms"):
                k = ratio.get((model, "prefill", f"wiki{r['tokens']}"))
                if k:
                    for name, s in (("append vs prefill", r["speedup"]), ("append from packed vs prefill", r["speedup_from_disk"])):
                        out.append({"model": model, "result": "compose latency", "set": f"{r['docs']} docs", "row": name,
                                    "ms": r["append_ms"], "speedup_vs_bf16": s, "speedup_vs_fp32": s * k})
        ck = Path(f"results/state_checkpoint/{model}.json")
        if ck.is_file():
            seen = set()
            for r in _rows_with(json.load(open(ck)), "prefill_ms"):
                k = ratio.get((model, "prefill", f"wiki{r.get('context')}"))
                if k and r.get("decode_ms") and r["scenario"] not in seen and "ours" in r["method"]:
                    seen.add(r["scenario"])            # one row per context: the first "ours" operating point
                    s = r["prefill_ms"] / r["decode_ms"]
                    out.append({"model": model, "result": "checkpoint restore", "set": r["scenario"], "row": r["method"],
                                "ms": r["decode_ms"], "speedup_vs_bf16": s, "speedup_vs_fp32": s * k})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["siso-1.5b", "mimo-1.5b"])
    ap.add_argument("--out", type=Path, default=Path("results/1.5b/naive_baseline"))
    args = ap.parse_args()
    mx.set_cache_limit(2 * 2**30)
    tok = tokenizer()
    warm, *wiki = windows(129, 17, skip=60)                      # as eval/spec_fast.py
    sets = {"heldout": [(c, np.array([BOS, *tok(t, add_special_tokens=False).input_ids], np.int32)) for c, t in all_prompts()],
            "wikitext": [("wikitext", w) for w in wiki]}
    meas = [r for m in args.models for r in measure(m, sets)]
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "naive_baseline.json", {"args": {k: str(v) for k, v in vars(args).items()},
                                                   "baselines": __doc__.split("Both baselines")[0].strip(), "rows": meas})
    write_csv(args.out / "naive_baseline.csv", meas)
    comb = combine(meas)
    write_csv(args.out / "speedups_both_baselines.csv", comb)
    print(f"\n{'model':10s} {'result':22s} {'set':10s} {'row':36s} {'vs bf16':>8s} {'vs fp32':>8s}")
    for r in comb:
        print(f"{r['model']:10s} {r['result']:22s} {r['set']:10s} {r['row'][:36]:36s} {r['speedup_vs_bf16']:7.2f}x {r['speedup_vs_fp32']:7.2f}x")


if __name__ == "__main__":
    main()
