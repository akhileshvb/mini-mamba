"""Hybrid speculative decoding for the 1.5B models (mamba3/speculative.py HybridSpecDecoder).

    python -m eval.spec_hybrid --models siso-1.5b mimo-1.5b --out results/1.5b/hybrid

Batch 1, greedy, 16 WikiText-103 test prompts x 128 tokens, native bf16 on the fused kernels. Rows,
each adding one thing to the one before:
  greedy                the target's compiled fused-kernel step, pipelined (the baseline)
  187m draft            draft = the 187M model of the same family (W8), own state, k = 3,
                        verify on the chunked prefill path (mamba3/model.py forward_chunked)
  + multistep verify    verify = T decode steps in one fused kernel (mamba3/multistep.py)
  + n-gram lookup       prompt-lookup drafts first (free), the 187M model otherwise (the default)
  + W8 target           the target itself at W8 (near-lossless: KL / ΔNLL / top-1 vs bf16 reported)
Both the baseline and the speculative decoders settle bf16 logit near-ties in fp32
(multistep.refined_argmax), so `identical` (outputs equal to the baseline's) and `prefix` (mean
tokens before the first difference) measure what a reader of the two outputs would see.
mlx-lm's Mamba-3 port (results/1.5b/kernels_baseline.csv, pipelined decode, same machine) is the
external reference for the speedup column `x_mlx_lm`.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import mlx.core as mx
import numpy as np

from eval.common import windows, write_csv, write_json
from eval.spec_decode import quality
import eval.spec_decode as SD
from mamba3 import model as M
from mamba3.generate import greedy_stream
from mamba3.quant import quantize_params
from mamba3.speculative import HybridSpecDecoder

PREC = M.NATIVE_BF16_K
N_PROMPTS, N_NEW = 16, 128


def mlx_lm_ms(model: str) -> float | None:
    path = Path("results/1.5b/kernels_baseline.csv")
    if not path.exists():
        return None
    for r in csv.DictReader(path.open()):
        if r["model"] == model and r["impl"].startswith("mlx-lm") and r["phase"] == "decode pipelined" and r["batch"] == "1":
            return float(r["ms"])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["siso-1.5b", "mimo-1.5b"])
    ap.add_argument("--out", type=Path, default=Path("results/1.5b/hybrid"))
    args = ap.parse_args()
    mx.set_cache_limit(2 * 2**30)
    SD.PREC = M.NATIVE_BF16                    # quality() below scores the W8 target on the op-by-op bf16 path
    warm, *prompts = windows(129, N_PROMPTS + 1, skip=60)
    rows = []
    for model in args.models:
        fam = model.split("-")[0]
        cfg, p = M.load_model(f"weights/{model}-mlx", prec=PREC)
        dcfg, dp = M.load_model(f"weights/{fam}-187m-mlx", prec=PREC)
        dq = quantize_params(dp, bits=8)
        p8 = quantize_params(p, bits=8)
        q8 = quality(cfg, p, cfg, p8, windows(2049, 2, skip=4))
        ref = mlx_lm_ms(model)

        greedy_stream(cfg, p, warm, 4, lambda ids: None)
        base, base_s = [], 0.0
        for pr in prompts:
            out = []
            base_s += greedy_stream(cfg, p, pr, N_NEW, out.extend)
            base.append(np.array(out))
        base_ms = 1e3 * base_s / (N_NEW * len(prompts))

        def row(config, ms, extra):
            r = {"model": model, "config": config, "ms_per_token": ms, "tokens_per_s": 1e3 / ms,
                 "x_kernels_greedy": base_ms / ms, "x_mlx_lm": (ref / ms) if ref else None, **extra}
            rows.append(r)
            print(f"[{model}] {config:34s} {ms:6.2f} ms/token  {1e3 / ms:6.1f} tok/s  x{base_ms / ms:.2f} vs greedy"
                  + (f"  x{ref / ms:.2f} vs mlx-lm" if ref else "")
                  + "".join(f"  {k} {v:.3g}" if isinstance(v, float) else f"  {k} {v}" for k, v in extra.items()), flush=True)

        row("greedy (fused kernels)", base_ms, {})
        variants = [("187m draft (chunked verify)", p, dict(ngram=False, multistep=False)),
                    ("+ multistep verify", p, dict(ngram=False)),
                    ("+ n-gram lookup", p, dict()),
                    ("+ W8 target", p8, dict())]
        for name, tp, kw in variants:
            dec = HybridSpecDecoder(cfg, tp, dcfg, dq, PREC, refine=kw.get("multistep", True), **kw)
            dec.warmup(warm)
            res, st = [], {}
            for pr in prompts:
                res.append(dec.generate(pr, N_NEW))
                for k, v in dec.stats.items():
                    st[k] = st.get(k, 0) + v
            ms = 1e3 * sum(r.seconds for r in res) / (N_NEW * len(prompts))
            prefix = [int(np.argmax(np.append(r.tokens != b, True))) for r, b in zip(res, base)]
            extra = {"tokens_per_forward": float(1 + np.mean([a for r in res for a in r.accepted])),
                     "ngram_rounds": st["ngram_rounds"], "model_rounds": st["model_rounds"],
                     "identical": f"{sum(x == N_NEW for x in prefix)}/{len(prompts)}", "prefix": float(np.mean(prefix))}
            if tp is p8:
                extra.update({f"w8_{k}": v for k, v in q8.items()})
            row(name, ms, extra)
            mx.clear_cache()
        del p, p8, dp, dq
        mx.clear_cache()
    meta = {"precision": PREC.name, "prompts": f"{N_PROMPTS} x 128 WikiText-103 test", "generated": N_NEW,
            "decoding": "greedy, batch 1", "draft": "<family>-187m W8, k = 3; n-gram: match >= 3 tokens, <= 10 drafted",
            "mlx_lm_reference": "results/1.5b/kernels_baseline.csv, mlx-lm PR #1021, decode pipelined, batch 1"}
    write_json(args.out / "spec_hybrid.json", {"meta": meta, "rows": rows})
    write_csv(args.out / "spec_hybrid.csv", rows)


if __name__ == "__main__":
    main()
