"""Quality baselines: WikiText-103 perplexity and lm-eval-harness zero-shot accuracy, MLX model.

    python -m eval.quality ppl       [--models siso-187m mimo-187m] [--precisions native_bf16 fp32]
    python -m eval.quality zeroshot  [--models ...] [--precision native_bf16] [--limit N]

ppl: WikiText-103 test (raw, concatenated, Llama-3.1 tokenizer; 288,936 tokens). Perplexity over
  non-overlapping windows of 2048 (BOS + 2047 tokens, the training context): exp(mean NLL) over
  every predicted token. Perplexity vs position: non-overlapping windows of 4096 (BOS + 4095),
  NLL per position averaged over windows, in 256-token bins (bins past 2048 are beyond the
  training context). Token-level perplexity, so not comparable to word-level WikiText numbers.

zeroshot: lm-eval-harness tasks lambada_openai, hellaswag, piqa, arc_easy, arc_challenge,
  winogrande (0-shot, the harness's default metrics; acc and acc_norm both reported), through
  MLXMamba3LM below. Per request: BOS + context + continuation, tokenized as lm-eval's HF wrapper
  does (trailing context whitespace moved into the continuation; continuation tokens = encode(
  context + continuation)[len(encode(context)):]); left-truncated to 2048 tokens. Requests sharing a
  context are scored together: one chunked prefill of the context, then all its continuations as
  one right-padded batch from that cached state (exact for a causal model).

Outputs: results/quality_ppl.json (+ _bins.csv), results/quality_zeroshot_<model>_<precision>.json.
"""

from __future__ import annotations

import argparse
import math
import time
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import numpy as np

from eval.common import nll_per_position, tokenizer, wikitext_ids, write_csv, write_json
from mamba3 import model as M

MAX_LEN = 2048
TASKS = ["lambada_openai", "hellaswag", "piqa", "arc_easy", "arc_challenge", "winogrande"]


# ======================================================================================
# Perplexity
# ======================================================================================

def _windows_all(win: int, bos: int) -> np.ndarray:
    ids, k = wikitext_ids(), win - 1
    n = len(ids) // k
    return np.array([[bos] + list(ids[j * k:(j + 1) * k]) for j in range(n)], dtype=np.int32)


def _nll(cfg, p, prec, wins, batch: int) -> np.ndarray:
    out = []
    for b0 in range(0, len(wins), batch):
        ids = wins[b0:b0 + batch]
        fh, _, _ = M.forward_chunked(cfg, p, mx.array(ids), prec=prec, logits=False)
        out.append(nll_per_position(p, fh, ids))
    return np.concatenate(out)


def main_ppl(args):
    mx.set_cache_limit(2 * 2**30)
    bos = tokenizer().bos_token_id
    w2048, w4096 = _windows_all(2048, bos), _windows_all(4096, bos)
    results, bins = {}, []
    for model in args.models:
        for pname in args.precisions:
            prec = M.PRECISIONS[pname]
            cfg, p = M.load_model(f"weights/{model}-mlx", prec=prec)
            t0 = time.time()
            n2 = _nll(cfg, p, prec, w2048, 2)     # small batches: MIMO's rank-expanded intermediates
            n4 = _nll(cfg, p, prec, w4096, 1)     # at batch 8 x 2048 swap on a 24 GB machine
            key = f"{model}/{pname}"
            pos = n4.mean(0)                                     # (4095,) position t predicts token t+1
            edges = list(range(0, 4096, 256))
            per_bin = [float(math.exp(pos[a:min(a + 256, len(pos))].mean())) for a in edges]
            results[key] = {
                "model": model, "precision": pname,
                "ppl_ctx2048": float(math.exp(n2.mean())), "tokens_ctx2048": int(n2.size), "windows_ctx2048": len(w2048),
                "ppl_ctx4096_all": float(math.exp(n4.mean())), "ppl_ctx4096_first2048": float(math.exp(n4[:, :2047].mean())),
                "ppl_ctx4096_beyond2048": float(math.exp(n4[:, 2047:].mean())), "windows_ctx4096": len(w4096),
                "ppl_by_position_bin_256": dict(zip((f"{a}-{a + 256}" for a in edges), per_bin)),
            }
            bins += [{"model": model, "precision": pname, "bin_start": a, "bin_end": a + 256, "ppl": v}
                     for a, v in zip(edges, per_bin)]
            r = results[key]
            print(f"[{key}] ppl@2048 {r['ppl_ctx2048']:.3f} | 4096 windows: first 2048 {r['ppl_ctx4096_first2048']:.3f}, "
                  f"beyond {r['ppl_ctx4096_beyond2048']:.3f} ({time.time() - t0:.0f}s)")
    meta = {"data": "WikiText-103 test raw, concatenated; Llama-3.1 tokenizer; token-level perplexity",
            "tokens": int(len(wikitext_ids()))}
    write_json(args.out / "quality_ppl.json", {"meta": meta, "results": results})
    write_csv(args.out / "quality_ppl_bins.csv", bins)
    plot_ppl(bins, args.out / "quality_ppl_position.png")


def plot_ppl(bins, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from eval.angle_drift import INK, INK2, MUTED, SURFACE, _style
    fig, ax = plt.subplots(figsize=(9, 4), facecolor=SURFACE)
    _style(ax)
    colors = {"siso-187m": "#2a78d6", "mimo-187m": "#e07a2b"}
    for (model, prec) in dict.fromkeys((b["model"], b["precision"]) for b in bins):
        pts = [b for b in bins if b["model"] == model and b["precision"] == prec]
        ax.plot([(b["bin_start"] + b["bin_end"]) / 2 for b in pts], [b["ppl"] for b in pts], color=colors.get(model, INK),
                linewidth=2, marker="o", markersize=3, linestyle="-" if prec == "native_bf16" else "--",
                label=f"{model} {prec}")
    ax.axvline(2048, color=MUTED, linewidth=1, linestyle=":")
    ax.set_xlabel("token position in a 4096-token window (dotted: 2048 training context)", color=INK2)
    ax.set_ylabel("perplexity per 256-token bin", color=INK2)
    ax.set_title("WikiText-103 test perplexity vs position", color=INK, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    print(f"wrote {path}")


# ======================================================================================
# lm-eval-harness wrapper
# ======================================================================================

def make_lm(model: str, prec_name: str):
    from lm_eval.api.model import LM

    class MLXMamba3LM(LM):
        """loglikelihood-only lm-eval model over mamba3/model.py (no generation tasks)."""

        def __init__(self):
            super().__init__()
            self.prec = M.PRECISIONS[prec_name]
            self.cfg, self.p = M.load_model(f"weights/{model}-mlx", prec=self.prec)
            self.tok = tokenizer()
            self.bos = self.tok.bos_token_id

        def _enc(self, s: str) -> list[int]:
            return self.tok(s, add_special_tokens=False).input_ids

        def _encode_pair(self, context: str, continuation: str):
            n_spaces = len(context) - len(context.rstrip())
            if n_spaces > 0:
                continuation, context = context[-n_spaces:] + continuation, context[:-n_spaces]
            whole, ctx = self._enc(context + continuation), self._enc(context)
            return [self.bos] + ctx, whole[len(ctx):]

        def _logprobs(self, logits) -> mx.array:
            lg = logits.astype(mx.float32)
            return lg - mx.logsumexp(lg, axis=-1, keepdims=True)

        def _score_group(self, ctx: list[int], conts: list[list[int]]):
            """(sum logprob, is_greedy) per continuation, sharing one prefill of ctx."""
            longest = max(len(c) for c in conts)
            ctx = ctx[-(MAX_LEN - longest):] if len(ctx) + longest > MAX_LEN else ctx
            _, last, cache = M.forward_chunked(self.cfg, self.p, mx.array([ctx]), prec=self.prec, logits="last")
            first = self._logprobs(last[0, -1])                                  # predicts cont[0]
            out = [None] * len(conts)
            multi = [j for j, c in enumerate(conts) if len(c) > 1]
            if multi:
                L = max(len(conts[j]) for j in multi) - 1
                ids = np.zeros((len(multi), L), np.int32)
                for row, j in enumerate(multi):
                    ids[row, :len(conts[j]) - 1] = conts[j][:-1]                  # right padding
                batch_cache = tuple(M.LayerState(*(mx.repeat(a, len(multi), axis=0) for a in st.arrays()))
                                    for st in cache)
                _, lg, _ = M.forward_chunked(self.cfg, self.p, mx.array(ids), cache=batch_cache, prec=self.prec)
                lp = self._logprobs(lg)                                           # (n, L, V)
                mx.eval(lp)
            mx.eval(first)
            fnp = np.array(first)
            for j, c in enumerate(conts):
                total, greedy = float(fnp[c[0]]), bool(fnp.argmax() == c[0])
                if len(c) > 1:
                    row = np.array(lp[multi.index(j), :len(c) - 1])
                    total += float(row[np.arange(len(c) - 1), c[1:]].sum())
                    greedy = greedy and bool((row.argmax(-1) == np.array(c[1:])).all())
                out[j] = (total, greedy)
            return out

        def loglikelihood(self, requests, disable_tqdm: bool = False):
            groups = defaultdict(list)
            for k, req in enumerate(requests):
                ctx, cont = self._encode_pair(*req.args)
                groups[tuple(ctx)].append((k, cont))
            res, t0 = [None] * len(requests), time.time()
            for n, (ctx, items) in enumerate(groups.items()):
                for (k, _), r in zip(items, self._score_group(list(ctx), [c for _, c in items])):
                    res[k] = r
                if n % 2000 == 0:
                    print(f"  [{model}/{prec_name}] {n}/{len(groups)} contexts, {time.time() - t0:.0f}s", flush=True)
            return res

        def loglikelihood_rolling(self, requests, disable_tqdm: bool = False):
            raise NotImplementedError("not needed for these tasks")

        def generate_until(self, requests, disable_tqdm: bool = False):
            raise NotImplementedError("not needed for these tasks")

    return MLXMamba3LM()


def main_zeroshot(args):
    import lm_eval
    mx.set_cache_limit(2 * 2**30)
    for model in args.models:
        t0 = time.time()
        lm = make_lm(model, args.precision)
        out = lm_eval.simple_evaluate(model=lm, tasks=args.tasks, num_fewshot=0, limit=args.limit,
                                      bootstrap_iters=1000, log_samples=False)
        res = {t: {k: v for k, v in out["results"][t].items() if isinstance(v, (int, float))} for t in args.tasks}
        meta = {"model": model, "precision": args.precision, "lm_eval": lm_eval.__version__, "num_fewshot": 0,
                "limit": args.limit, "max_len": MAX_LEN, "seconds": round(time.time() - t0),
                "n_samples": out.get("n-samples")}
        write_json(args.out / f"quality_zeroshot_{model}_{args.precision}.json", {"meta": meta, "results": res})
        for t in args.tasks:
            print(f"[{model}] {t}: " + ", ".join(f"{k} {v:.4f}" for k, v in res[t].items() if "stderr" not in k))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("study", choices=["ppl", "zeroshot"])
    ap.add_argument("--models", nargs="+", default=["siso-187m", "mimo-187m"])
    ap.add_argument("--precisions", nargs="+", default=["native_bf16", "fp32"])
    ap.add_argument("--precision", default="native_bf16")
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    {"ppl": main_ppl, "zeroshot": main_zeroshot}[args.study](args)


if __name__ == "__main__":
    main()
