"""Fast 1.5B decoding: quantized targets, the certified lm_head argmax, and speculative decoding.

    python -m eval.spec_fast --out results/1.5b/fast

Batch 1, greedy, 128 new tokens per prompt, fused kernels. Prompt sets:
  heldout   eval/prompts.py (26 mixed-domain prompts in 7 categories; never used for tuning)
  wikitext  16 WikiText-103 test windows (as eval/spec_hybrid.py)
Every speedup is against the bf16 greedy baseline re-measured in the same run (mamba3/demo.py
greedy_stream: compiled fused-kernel step, pipelined, fp32 near-tie settling).
Rows:
  greedy {bf16, W4}          plain decoding (W4: + certified head)
  hybrid {bf16, W8, W4}      HybridSpecDecoder: 187M W8 draft (k = 3) + n-gram lookup + multistep verify
  ... + cert                 the verify skips the lm_head; mamba3/certified.py gives the exact argmax
                             of the bf16 lm_head (so a quantized target keeps an exact bf16 vocabulary)
  ... + pearl                PEARL-style post-verify drafting on a second GPU stream
Targets: W8 = RTN g64 (quant.quantize_params), W4 = GPTQ + online residual Hadamard
(scripts/build_w4.py, calibrated on the model's own samples). `identical` = share of prompts whose
output equals the bf16 greedy output; `prefix` = mean tokens before the first difference.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np

from eval.common import BOS, tokenizer, windows, write_csv, write_json
from eval.prompts import all_prompts
from mamba3 import certified as C
from mamba3 import model as M
from mamba3 import quant as Q
from mamba3.demo import greedy_stream
from mamba3.speculative import HybridSpecDecoder

PREC = M.NATIVE_BF16_K
N_NEW = 128


def prefix_len(a, b):
    n = min(len(a), len(b))
    d = np.nonzero(a[:n] != b[:n])[0]
    return int(d[0]) if len(d) else n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="siso-1.5b")
    ap.add_argument("--w4", default=None, help="W4 weights dir (default weights/<model>-w4)")
    ap.add_argument("--sets", nargs="+", default=["heldout", "wikitext"])
    ap.add_argument("--rows", nargs="+", default=None, help="subset of row names")
    ap.add_argument("--draft-head-bits", type=int, default=4, help="draft lm_head bits (4: + exact top-8 rescoring)")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path("results/1.5b/fast"))
    args = ap.parse_args()
    mx.set_cache_limit(2 * 2**30)
    tok = tokenizer()
    sets = {}
    if "heldout" in args.sets:
        sets["heldout"] = [(c, np.array([BOS, *tok(t, add_special_tokens=False).input_ids], np.int32))
                           for c, t in all_prompts()]
    warm, *wiki = windows(129, 17, skip=60)
    if "wikitext" in args.sets:
        sets["wikitext"] = [("wikitext", w) for w in wiki]

    fam = args.model.split("-")[0]
    cfg, p = M.load_model(f"weights/{args.model}-mlx", prec=PREC)
    dcfg, dp = M.load_model(f"weights/{fam}-187m-mlx", prec=PREC)
    # draft: W8 body; its lm_head at W4 with exact top-8 rescoring (args.draft_head_bits = 8: tied W8 head)
    dq = Q.quantize_params(dp, bits=8, lm_head_bits=args.draft_head_bits if args.draft_head_bits != 8 else None)
    drows = dp["backbone.embedding.weight"] if args.draft_head_bits != 8 else None
    head = C.load_or_build(cfg, p["lm_head.weight"], args.model)          # W8 copy, k = 32
    targets = {"bf16": p, "W8": Q.quantize_params(p, bits=8),
               "W4": Q.load_qparams(args.w4 or f"weights/{args.model}-w4", cfg)}

    def hybrid(t, cert, pearl=False):
        return lambda: HybridSpecDecoder(cfg, targets[t], dcfg, dq, PREC, k_max=args.k, refine=True, draft_rows=drows,
                                         cert=head if cert else None, pearl=pearl)
    rows_def = [("greedy W4 + cert", "greedy", "W4", True, False),
                ("hybrid bf16", "hybrid", "bf16", False, False), ("hybrid bf16 + cert", "hybrid", "bf16", True, False),
                ("hybrid bf16 + pearl", "hybrid", "bf16", False, True),
                ("hybrid W8 + cert", "hybrid", "W8", True, False), ("hybrid W4 + cert", "hybrid", "W4", True, False),
                ("hybrid W4 + cert + pearl", "hybrid", "W4", True, True)]
    if args.rows:
        rows_def = [r for r in rows_def if r[0] in args.rows]
    greedy_stream(cfg, p, warm, 4, lambda i: None)
    greedy_stream(cfg, targets["W4"], warm, 4, lambda i: None, cert=head)

    rows = []
    for set_name, prompts in sets.items():
        base = []
        for _, pr in prompts:
            o = []
            s = greedy_stream(cfg, p, pr, N_NEW, o.extend)
            base.append((np.array(o), s))
        cats = list(dict.fromkeys(c for c, _ in prompts))
        tb = sum(b[1] for b in base)
        print(f"[{set_name}] greedy bf16 {1e3 * tb / (N_NEW * len(prompts)):.2f} ms/token", flush=True)
        rows.append({"set": set_name, "decoder": "greedy bf16", "ms_per_token": 1e3 * tb / (N_NEW * len(prompts)),
                     "speedup": 1.0, "identical": 1.0, "prefix": float(N_NEW)})
        for name, kind, t, cert, pearl in rows_def:
            outs, secs, extra = [], [], {}
            if kind == "greedy":
                for _, pr in prompts:
                    o = []
                    secs.append(greedy_stream(cfg, targets[t], pr, N_NEW, o.extend, cert=head if cert else None))
                    outs.append(np.array(o))
            else:
                dec = hybrid(t, cert, pearl)()
                dec.warmup(warm)
                acc = {"ngram_rounds": 0, "model_rounds": 0, "cert_fallback": 0, "pearl_tries": 0, "pearl_hits": 0}
                n_rounds = 0
                for _, pr in prompts:
                    r = dec.generate(pr, N_NEW)
                    outs.append(r.tokens)
                    secs.append(r.seconds)
                    n_rounds += len(r.accepted)
                    for kk in acc:
                        acc[kk] += dec.stats.get(kk, 0)
                extra = {"tokens_per_verify": N_NEW * len(prompts) / n_rounds, **acc}
                del dec
            tf = sum(secs)
            row = {"set": set_name, "decoder": name, "ms_per_token": 1e3 * tf / (N_NEW * len(prompts)), "speedup": tb / tf,
                   "identical": float(np.mean([np.array_equal(o, b[0]) for o, b in zip(outs, base)])),
                   "prefix": float(np.mean([prefix_len(o, b[0]) for o, b in zip(outs, base)])), **extra}
            for c in cats:
                ii = [i for i, (cc, _) in enumerate(prompts) if cc == c]
                row[f"x_{c}"] = sum(base[i][1] for i in ii) / sum(secs[i] for i in ii)
            rows.append(row)
            per = "  ".join(f"{c[:6]} x{row[f'x_{c}']:.2f}" for c in cats) if len(cats) > 1 else ""
            ex = (f"  cert fallbacks {extra['cert_fallback']}" if extra.get('cert_fallback') else "") + \
                 (f"  pearl {extra['pearl_hits']}/{extra['pearl_tries']}" if extra.get('pearl_tries') else "")
            print(f"  {name:24s} x{row['speedup']:.2f} ({row['ms_per_token']:.2f} ms/tok)  identical {row['identical']:.2f} "
                  f"prefix {row['prefix']:.0f}  {per}{ex}", flush=True)
            mx.clear_cache()
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "spec_fast.json", {"args": {k: str(v) for k, v in vars(args).items()}, "rows": rows})
    keys = list(dict.fromkeys(k for r in rows for k in r))
    write_csv(args.out / "spec_fast.csv", [{k: r.get(k, "") for k in keys} for r in rows])


if __name__ == "__main__":
    main()
