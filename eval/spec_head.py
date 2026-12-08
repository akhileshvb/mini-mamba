"""The recurrent draft head (mamba3/draft_head.py) vs the 187M draft, for the 1.5B model.

    python -m eval.spec_head --head weights/draft-head/siso-1.5b.safetensors --out results/1.5b/head

Batch 1, greedy, 128 new tokens per prompt, native bf16 on the fused kernels, both decoders with the
fused multi-token verify and fp32 near-tie settling (as eval/spec_hybrid.py). Two prompt sets:
  heldout   eval/prompts.py: 26 mixed-domain prompts in 7 categories (never used for training or tuning)
  wikitext  16 WikiText-103 test windows (as eval/spec_hybrid.py)
Rows: greedy (baseline), 187M draft, head draft, each without and with n-gram lookup. The head's draft
length k is reported for several values as an ablation; the default was picked before this eval, from
the chain metric on held-out self-sampled rows (scripts/train_draft_head.py).
Speedups are against the greedy baseline re-measured in the same run: per category and overall
(total baseline time / total time).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np

from eval.common import BOS, tokenizer, windows, write_csv, write_json
from eval.prompts import all_prompts
from mamba3 import draft_head as DH
from mamba3 import model as M
from mamba3.demo import greedy_stream
from mamba3.quant import quantize_params
from mamba3.speculative import HybridSpecDecoder

PREC = M.NATIVE_BF16_K
N_NEW = 128


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="siso-1.5b")
    ap.add_argument("--head", default="weights/draft-head/siso-1.5b.safetensors")
    ap.add_argument("--ks", type=int, nargs="+", default=[3, 4, 5])
    ap.add_argument("--k", type=int, default=4, help="the head's default draft length")
    ap.add_argument("--lm-bits", type=int, default=4)
    ap.add_argument("--sets", nargs="+", default=["heldout", "wikitext"])
    ap.add_argument("--out", type=Path, default=Path("results/1.5b/head"))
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
    dq = quantize_params(dp, bits=8)
    hp = DH.load_head(args.head)
    greedy_stream(cfg, p, warm, 4, lambda i: None)

    decoders = [("187m", lambda ng: HybridSpecDecoder(cfg, p, dcfg, dq, PREC, refine=True, ngram=ng))]
    for k in args.ks:
        decoders.append((f"head k={k}" + (" (default)" if k == args.k else ""),
                         lambda ng, k=k: DH.HeadSpecDecoder(cfg, p, hp, PREC, k=k, ngram=ng, lm_bits=args.lm_bits)))
    rows = []
    for set_name, prompts in sets.items():
        base = []
        for _, pr in prompts:
            o = []
            s = greedy_stream(cfg, p, pr, N_NEW, o.extend)
            base.append((np.array(o), s))
        cats = list(dict.fromkeys(c for c, _ in prompts))
        tb = sum(b[1] for b in base)
        print(f"[{set_name}] greedy {1e3 * tb / (N_NEW * len(prompts)):.2f} ms/token", flush=True)
        rows.append({"set": set_name, "decoder": "greedy", "ngram": False, "ms_per_token": 1e3 * tb / (N_NEW * len(prompts)),
                     "speedup": 1.0})
        for ng in (False, True):
            for name, make in decoders:
                dec = make(ng)
                dec.warmup(warm)
                res, acc = [], {"model_accepted": 0, "model_rounds": 0, "drafted": 0}
                for _, pr in prompts:
                    res.append(dec.generate(pr, N_NEW))
                    for kk in acc:
                        acc[kk] += dec.stats[kk]
                tf = sum(r.seconds for r in res)
                row = {"set": set_name, "decoder": name, "ngram": ng, "ms_per_token": 1e3 * tf / (N_NEW * len(prompts)),
                       "speedup": tb / tf,
                       "model_tokens_per_round": acc["model_accepted"] / max(1, acc["model_rounds"]),
                       "tokens_per_verify": N_NEW * len(prompts) / sum(len(r.accepted) + 1 for r in res),
                       "identical": sum(np.array_equal(r.tokens, b[0]) for r, b in zip(res, base)) / len(res)}
                for c in cats:
                    ii = [i for i, (cc, _) in enumerate(prompts) if cc == c]
                    row[f"x_{c}"] = sum(base[i][1] for i in ii) / sum(res[i].seconds for i in ii)
                rows.append(row)
                per = "  ".join(f"{c[:6]} x{row[f'x_{c}']:.2f}" for c in cats) if len(cats) > 1 else ""
                print(f"  {name:18s} ngram={str(ng):5s} x{row['speedup']:.2f} ({row['ms_per_token']:.2f} ms/tok)  "
                      f"model acc/round {row['model_tokens_per_round']:.2f}  identical {row['identical']:.2f}  {per}",
                      flush=True)
                del dec
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "spec_head.json", {"args": {k: str(v) for k, v in vars(args).items()}, "rows": rows})
    keys = list(dict.fromkeys(k for r in rows for k in r))
    write_csv(args.out / "spec_head.csv", [{k: r.get(k, "") for k in keys} for r in rows])


if __name__ == "__main__":
    main()
