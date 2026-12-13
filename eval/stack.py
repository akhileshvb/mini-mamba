"""Each method alone and combined on one model, measured the same way: decode speed, prefill, and
memory (the data of the poster's speed and memory graphs).

    python -m eval.quant_study deploy_save --models mimo-1.5b siso-1.5b --lean --out results/1.5b   # first: W4 deploy weights
    python -m eval.stack --models mimo-1.5b siso-1.5b --out results/1.5b
    python -m eval.quant_study deploy_save && python -m eval.stack                          # 187M

Configurations (batch 1, native bf16; "+ kernels" = the fused Metal kernels, mamba3/kernels.py):
  mlx-lm PR #1021      the community port, unmodified (skipped with --no-pr or if mlx_lm is missing)
  bf16                 this repo, op-by-op
  + kernels
  W8 / W4 + kernels    W8: RTN g64 everything (tied vocab). W4: the deploy model (GPTQ + residual
                       Hadamard, x Hadamard as chosen at 187M, W8 tied vocab; weights/<model>-W4-deploy)
  ... + spec (draft)   greedy self-speculative decoding (mamba3/speculative.py): k = 8, rebuild
                       rollback, draft synced to the target's state every round. Drafts: W4 RTN
                       (W4 blocks and embedding, W8 untied lm_head: the best draft of eval.spec_decode),
                       the W4 deploy model, W3 RTN (same heads as W4 RTN)
Measured per configuration, after 4096-token WikiText-103 test prompts:
  ms/token        128 new tokens after each of N_PROMPTS prompts (PR #1021: 1), median over --rounds
                  rounds; configurations interleaved within a round
  prefill_ms      the 4096-token prefill, median of 3 (PR #1021: 1, in 512-token pieces as mlx-lm)
  weights_mb      stored bytes of the target + draft weights
  state_mb        recurrent state per sequence (fp32)
  prefill / decode extra   peak MLX active memory above what was resident before the phase
                  (weights of every loaded configuration), i.e. what this configuration adds
  footprint_mb    weights_mb + the larger extra: the memory this configuration needs on its own
  ppl             WikiText-103 test perplexity (all 2048-token windows, op-by-op bf16) of the target
                  weights; read from <out>/deploy_save.json or deploy_pipeline.json if there (--no-ppl skips)
Speculative rows also report acceptance, tokens per round, and greedy_match / first_divergence vs
the same target's greedy tokens on the same path (bf16 verify and step logits can differ by a
rounding step, so a near-tie can flip a token; tests/test_speculative.py checks exact equality in fp32).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from eval.bench import system_info, weight_bytes
from eval.common import INK, INK2, MODELS, MUTED, SURFACE, BLUE, all_windows, plt, save, style, windows, write_csv, write_json
from eval.kernels import _pr_prefill, load_pr, state_bytes
from eval.quant_study import deploy_dir
from mamba3 import model as M
from mamba3.quant import load_deploy, quantize_params
from mamba3.speculative import SpecDecoder

REF, KER = M.NATIVE_BF16, M.NATIVE_BF16_K
PROMPT_LEN, N_PROMPTS, N_NEW, K, ROLLBACK = 4096, 4, 128, 8, "rebuild"
PR = "mlx-lm PR #1021"

# (name, target weights, draft weights or None, precision)
CONFIGS = [
    ("bf16", "bf16", None, REF),
    ("bf16 + kernels", "bf16", None, KER),
    ("W8 + kernels", "W8", None, KER),
    ("W4 + kernels", "W4", None, KER),
    ("bf16 + kernels + spec (W4 RTN draft)", "bf16", "W4 RTN", KER),
    ("bf16 + kernels + spec (W4 draft)", "bf16", "W4", KER),
    ("W8 + kernels + spec (W4 draft)", "W8", "W4", KER),
    ("W4 + kernels + spec (W3 RTN draft)", "W4", "W3 RTN", KER),
]


def weight_sets(model: str) -> tuple:
    cfg, p = M.load_model(f"weights/{model}-mlx", prec=REF)
    _, w4 = load_deploy(deploy_dir(model, 4))
    sets = {"bf16": p, "W8": quantize_params(p, bits=8), "W4": w4,
            "W4 RTN": quantize_params(p, embedding_bits=4, lm_head_bits=8),
            "W3 RTN": quantize_params(p, bits=3, embedding_bits=4, lm_head_bits=8)}
    names = {"W4": json.loads((deploy_dir(model, 4) / "deploy.json").read_text())["config"]}
    return cfg, sets, names


def rotated_state(cfg, p) -> bool:
    """True if this model keeps its recurrent state in an x-rotated basis (then a draft without the
    same rotation could not take its state as is)."""
    return any(M.x_rotation(p, f"backbone.layers.{i}.mixer")[1] for i in range(cfg.n_layer))


def own_bytes(*ps) -> int:
    """Stored bytes of several weight dicts, each array counted once."""
    seen, total = set(), 0
    for p in ps:
        for v in p.values():
            arrs = (v.wq, v.scales, v.biases) if isinstance(v, M.QWeight) else (v,)
            for a in arrs:
                if id(a) not in seen:
                    seen.add(id(a))
                    total += a.nbytes
    return total


def time_prefill(dec: SpecDecoder, prompt, reps: int = 3) -> tuple[float, float]:
    """(median ms, peak extra MB) of the target's prefill."""
    ts, extra = [], 0.0
    for _ in range(reps):
        mx.clear_cache()
        base = mx.get_active_memory()
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        cache, tok = dec.prefill(dec.target, prompt)
        ts.append((time.perf_counter() - t0) * 1e3)
        extra = max(extra, (mx.get_peak_memory() - base) / 1e6)
        del cache, tok
    return statistics.median(ts), extra


def run_config(dec: SpecDecoder, prompts, spec: bool) -> dict:
    res, extra = [], 0.0
    for pr in prompts:
        mx.clear_cache()
        base = mx.get_active_memory()
        r = dec.generate(pr, N_NEW, K, measure_peak=True) if spec else dec.greedy(pr, N_NEW, measure_peak=True)
        extra = max(extra, r.decode_peak_gb * 1e3 - base / 1e6)
        res.append(r)
    out = {"ms_per_token": 1e3 * sum(r.seconds for r in res) / sum(len(r.tokens) for r in res),
           "decode_extra_mb": extra, "tokens": [r.tokens for r in res]}
    if spec:
        acc = [a for r in res for a in r.accepted]
        out.update(acceptance=sum(acc) / (K * len(acc)), tokens_per_round=1 + sum(acc) / len(acc))
    return out


def pr_row(model: str, prompt) -> dict | None:
    pm = load_pr(model)
    if pm is None:
        return None
    ids = mx.array(prompt)[None]
    _pr_prefill(pm, ids[:, :128])                       # warm up
    mx.clear_cache()
    base = mx.get_active_memory()
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    lg, cache = _pr_prefill(pm, ids)
    prefill_ms = (time.perf_counter() - t0) * 1e3
    prefill_extra = (mx.get_peak_memory() - base) / 1e6
    tok = mx.argmax(lg, axis=-1)

    def nxt(tok):
        t = mx.argmax(pm(tok[:, None], cache)[:, -1], axis=-1)
        mx.async_eval(t, [c.state for c in cache])
        return t
    for _ in range(8):
        tok = nxt(tok)
    mx.eval(tok)
    base = mx.get_active_memory()
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    for _ in range(N_NEW):                               # pipelined, as the other rows
        new = nxt(tok)
        tok.tolist()
        tok = new
    mx.eval(tok)
    ms = (time.perf_counter() - t0) / N_NEW * 1e3
    decode_extra = (mx.get_peak_memory() - base) / 1e6
    wmb = sum(v.nbytes for _, v in tree_flatten(pm.parameters())) / 1e6
    del pm, cache
    mx.clear_cache()
    return {"config": PR, "target": "bf16", "draft": None, "precision": "bf16 (all parameters)", "ms_per_token": ms,
            "prefill_ms": prefill_ms, "weights_mb": wmb, "prefill_extra_mb": prefill_extra, "decode_extra_mb": decode_extra}


def ppl_of(cfg, p) -> float:
    from eval.quality import window_nll
    return float(math.exp(window_nll(cfg, p, REF, all_windows(2048), 2).mean()))


def known_ppl(out: Path, model: str, config: str) -> float | None:
    for name in ("deploy_save.json", "deploy_pipeline.json"):
        f = out / name
        if f.exists():
            v = next((r["ppl_ctx2048"] for r in json.loads(f.read_text())["rows"]
                      if r["model"] == model and r["config"] == config), None)
            if v is not None:
                return v
    return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--no-pr", action="store_true")
    ap.add_argument("--no-ppl", action="store_true")
    args = ap.parse_args(argv)
    mx.set_cache_limit(2 * 2**30)
    warm, *prompts = windows(PROMPT_LEN, N_PROMPTS + 1, skip=20)
    rows, meta = [], {"system": system_info(), "load_avg_at_start": os.getloadavg(),
                      "prompts": f"{N_PROMPTS} x {PROMPT_LEN} WikiText-103 test tokens", "new_tokens": N_NEW,
                      "spec": {"k": K, "rollback": ROLLBACK, "sync": True}, "rounds": args.rounds,
                      "doc": __doc__.split("Configurations")[1].strip()}
    for model in args.models:
        print(f"[{model}]", flush=True)
        cfg, sets, names = weight_sets(model)
        decs = {}
        for name, tgt, drf, prec in CONFIGS:
            if drf is not None and drf != tgt and rotated_state(cfg, sets[tgt]):
                print(f"  skip {name}: the target keeps an x-rotated state", flush=True)
                continue
            dec = SpecDecoder(cfg, sets[tgt], sets[drf or tgt], prec, ROLLBACK, sync=True)
            if drf is None:
                dec.greedy(warm[:256], 16)
            else:
                dec.warmup(warm[:256], K)
                dec.generate(warm[:256], 32, K)
            decs[name] = (dec, tgt, drf, prec)
        prefill = {}
        for name, (dec, tgt, drf, prec) in decs.items():
            if (tgt, prec.name) not in prefill:
                prefill[(tgt, prec.name)] = time_prefill(dec, prompts[0])
        runs = {name: [] for name in decs}
        for rnd in range(args.rounds):
            for name, (dec, tgt, drf, prec) in decs.items():
                runs[name].append(run_config(dec, prompts, drf is not None))
                print(f"  round {rnd + 1} {name:42s} {runs[name][-1]['ms_per_token']:6.2f} ms/token", flush=True)
        greedy_tokens = {(tgt, prec.name): runs[name][0]["tokens"] for name, (_, tgt, drf, prec) in decs.items() if drf is None}
        ppl = {}
        for name, (dec, tgt, drf, prec) in decs.items():
            rs = runs[name]
            pre_ms, pre_extra = prefill[(tgt, prec.name)]
            w = [sets[tgt]] + ([sets[drf]] if drf else [])
            row = {"model": model, "config": name, "target": names.get(tgt, tgt), "draft": names.get(drf, drf),
                   "precision": prec.name, "ms_per_token": statistics.median(r["ms_per_token"] for r in rs),
                   "ms_per_token_runs": " ".join(f"{r['ms_per_token']:.2f}" for r in rs),
                   "prefill_ms": pre_ms, "weights_mb": own_bytes(*w) / 1e6, "state_mb": state_bytes(cfg)["ours_mb"],
                   "prefill_extra_mb": pre_extra, "decode_extra_mb": max(r["decode_extra_mb"] for r in rs)}
            if drf:
                row.update(acceptance=statistics.mean(r["acceptance"] for r in rs),
                           tokens_per_round=statistics.mean(r["tokens_per_round"] for r in rs))
                ref = greedy_tokens.get((tgt, prec.name))
                if ref is not None:
                    toks = rs[0]["tokens"]
                    row["greedy_match"] = float(np.mean([np.array_equal(a, b) for a, b in zip(toks, ref)]))
                    row["first_divergence"] = float(np.mean([int(np.argmin(np.append(a == b, False))) for a, b in zip(toks, ref)]))
            if not args.no_ppl:
                if tgt not in ppl:
                    ppl[tgt] = known_ppl(args.out, model, "bf16" if tgt == "bf16" else names.get(tgt, tgt))
                    if ppl[tgt] is None:
                        print(f"  perplexity of {tgt} ...", flush=True)
                        ppl[tgt] = ppl_of(cfg, sets[tgt])
                row["ppl"] = ppl[tgt]
            rows.append(row)
        del decs, sets
        mx.clear_cache()
        if not args.no_pr:
            r = pr_row(model, prompts[0])
            if r is not None:
                rows.append({"model": model, **r, "state_mb": state_bytes(cfg)["pr1021_mb"],
                             **({"ppl": next(x["ppl"] for x in rows if x["model"] == model and x["config"] == "bf16")}
                                if not args.no_ppl else {})})
        for r in rows:
            if r["model"] == model:
                r["footprint_mb"] = r["weights_mb"] + max(r["prefill_extra_mb"], r["decode_extra_mb"])
                base = next(x for x in rows if x["model"] == model and x["config"] == "bf16")
                r["speedup_vs_bf16"] = base["ms_per_token"] / r["ms_per_token"]
                print(f"  {r['config']:42s} {r['ms_per_token']:6.2f} ms/token (x{r['speedup_vs_bf16']:.2f})  "
                      f"prefill {r['prefill_ms']:7.0f} ms  weights {r['weights_mb']:6.0f} MB  footprint {r['footprint_mb']:6.0f} MB"
                      + (f"  ppl {r['ppl']:.2f}" if r.get("ppl") else "")
                      + (f"  accept {r['acceptance']:.3f}  greedy match {r.get('greedy_match', float('nan')):.2f}" if r.get("acceptance") else ""),
                      flush=True)
    meta["load_avg_at_end"] = os.getloadavg()
    write_json(args.out / "stack.json", {"meta": meta, "rows": rows})
    write_csv(args.out / "stack.csv", rows)
    plot(rows, args.out / "stack.png")


def plot(rows, path: Path) -> None:
    pyplot = plt()
    models = list(dict.fromkeys(r["model"] for r in rows))
    fig, axes = pyplot.subplots(len(models), 2, figsize=(13, 0.45 * len(CONFIGS) * len(models) + 1.5), squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for (a1, a2), model in zip(axes, models):
        rs = [r for r in rows if r["model"] == model]
        y = np.arange(len(rs))[::-1]
        labels = [r["config"] for r in rs]
        style(a1)
        a1.barh(y, [r["speedup_vs_bf16"] for r in rs], color=BLUE[450])
        a1.axvline(1, color=MUTED, lw=1)
        for yi, r in zip(y, rs):
            a1.text(r["speedup_vs_bf16"], yi, f" {r['speedup_vs_bf16']:.2f}x  ({r['ms_per_token']:.1f} ms)", va="center", fontsize=8, color=INK2)
        a1.set_yticks(y, labels, fontsize=8)
        a1.set_xlabel("decode speedup vs bf16 op-by-op", color=INK2)
        a1.set_title(f"{model}: decode", color=INK, fontsize=10, loc="left")
        style(a2)
        w = np.array([r["weights_mb"] for r in rs]) / 1e3
        s = np.array([r["state_mb"] for r in rs]) / 1e3
        e = np.clip(np.array([max(r["prefill_extra_mb"], r["decode_extra_mb"]) for r in rs]) / 1e3 - s, 0, None)  # the extra includes the state
        a2.barh(y, w, color=BLUE[700], label="weights")
        a2.barh(y, s, left=w, color=BLUE[300], label="recurrent state")
        a2.barh(y, e, left=w + s, color=MUTED, label="peak working memory")
        a2.set_yticks(y, [""] * len(rs))
        a2.set_xlabel("GB (prefill of 4096 tokens or decode, whichever is larger)", color=INK2)
        a2.set_title(f"{model}: memory", color=INK, fontsize=10, loc="left")
        a2.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    fig.tight_layout()
    save(fig, path)


if __name__ == "__main__":
    main()
