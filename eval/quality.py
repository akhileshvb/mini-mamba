"""WikiText-103 perplexity and lm-eval-harness zero-shot accuracy for the MLX model.

    python -m eval.quality ppl        # ppl over 2048-token windows; ppl vs position in 4096-token windows
    python -m eval.quality zeroshot   # lambada_openai, hellaswag, piqa, arc_easy/challenge, winogrande
    python -m eval.quality compare    # zeroshot vs the paper's Table 3 (180M rows)

Token-level perplexity (Llama-3.1 tokenizer), not comparable to word-level WikiText numbers.
Zero-shot requests are tokenized as lm-eval's HF wrapper does and each is scored from scratch
(a 1-token chunked call from a cached state hung the GPU, see M.forward_chunked).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import mlx.core as mx
import numpy as np


from eval.common import (INK, INK2, MODELS, MUTED, SURFACE, all_windows, nll_per_position, plt, save, style,
                         tokenizer, wikitext_ids, write_csv, write_json)
from mamba3 import model as M

MAX_LEN = 2048
TOKENS_PER_BATCH = 4096      # bounds memory (MIMO swapped at 16k tokens per batch)
TASKS = ["lambada_openai", "hellaswag", "piqa", "arc_easy", "arc_challenge", "winogrande"]


def window_nll(cfg, p, prec, wins, batch: int) -> np.ndarray:
    out = []
    for b0 in range(0, len(wins), batch):
        ids = wins[b0:b0 + batch]
        fh, _, _ = M.forward_chunked(cfg, p, mx.array(ids), prec=prec, logits=False)
        out.append(nll_per_position(p, fh, ids))
    return np.concatenate(out)


def main_ppl(args):
    mx.set_cache_limit(2 * 2**30)
    bos = tokenizer().bos_token_id
    w2048, w4096 = all_windows(2048, bos), all_windows(4096, bos)
    results, bins = {}, []
    for model in args.models:
        for pname in args.precisions:
            prec = M.PRECISIONS[pname]
            cfg, p = M.load_model(f"weights/{model}-mlx", prec=prec)
            t0 = time.time()
            n2 = window_nll(cfg, p, prec, w2048, 2)     # small batches: MIMO's rank-expanded intermediates
            n4 = window_nll(cfg, p, prec, w4096, 1)     # at batch 8 x 2048 swap on a 24 GB machine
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
    fig, ax = plt().subplots(figsize=(9, 4), facecolor=SURFACE)
    style(ax)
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
    save(fig, path)


def make_lm(model: str, prec_name: str, params: tuple | None = None):
    from lm_eval.api.model import LM

    class MLXMamba3LM(LM):
        """loglikelihood-only lm-eval model over mamba3/model.py (no generation tasks)."""

        def __init__(self):
            super().__init__()
            self.prec = M.PRECISIONS[prec_name]
            self.cfg, self.p = params if params is not None else M.load_model(f"weights/{model}-mlx", prec=self.prec)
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

        def _score_batch(self, seqs: list[list[int]], n_conts: list[int]):
            """seqs: full token sequences (BOS + context + continuation, >= 2 tokens), scored as one
            right-padded batch from scratch (no cached state). Returns (sum logprob, is_greedy) of
            the last n_conts[j] tokens of each. lm_head runs only at the continuation positions."""
            L = max(len(s) for s in seqs)
            ids = np.zeros((len(seqs), L), np.int32)
            for j, s in enumerate(seqs):
                ids[j, :len(s)] = s
            fh, _, _ = M.forward_chunked(self.cfg, self.p, mx.array(ids), prec=self.prec, logits=False)
            rows, b_idx, tgt = [], [], []
            for j, (s, n) in enumerate(zip(seqs, n_conts)):
                pos = list(range(len(s) - n - 1, len(s) - 1))          # position t predicts token t+1
                b_idx += [j] * n
                rows += pos
                tgt += s[len(s) - n:]
            h = fh[mx.array(b_idx), mx.array(rows)]                    # (total cont tokens, D)
            lg = M._lin(h, self.p["lm_head.weight"], self.prec).astype(mx.float32)
            lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
            tl = mx.take_along_axis(lp, mx.array(tgt)[:, None], axis=-1)[:, 0]
            am = mx.argmax(lp, axis=-1)
            mx.eval(tl, am)
            tl, am, tgt = np.array(tl), np.array(am), np.array(tgt)
            out, k = [], 0
            for n in n_conts:
                out.append((float(tl[k:k + n].sum()), bool((am[k:k + n] == tgt[k:k + n]).all())))
                k += n
            return out

        def loglikelihood(self, requests, disable_tqdm: bool = False):
            items = []
            for k, req in enumerate(requests):
                ctx, cont = self._encode_pair(*req.args)
                seq = (ctx + cont)[-MAX_LEN:]
                items.append((k, seq, min(len(cont), len(seq) - 1)))
            items.sort(key=lambda it: len(it[1]))                     # similar lengths per batch
            res, t0, done, b0 = [None] * len(requests), time.time(), 0, 0
            while b0 < len(items):
                L = len(items[min(b0 + 15, len(items) - 1)][1])
                n = max(1, min(16, TOKENS_PER_BATCH // max(L, 1)))
                batch = items[b0:b0 + n]
                for (k, _, _), r in zip(batch, self._score_batch([s for _, s, _ in batch], [c for _, _, c in batch])):
                    res[k] = r
                b0 += n
                if b0 // 4000 > done:
                    done = b0 // 4000
                    print(f"  [{model}/{prec_name}] {b0}/{len(items)} requests, {time.time() - t0:.0f}s", flush=True)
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


# Mamba-3 (arXiv 2603.15569) Table 3, 180M rows, from the PDF text layer (p. 12). The paper used
# lm-eval v0.4.3 (Appendix D); we use 0.4.13.
PAPER_TABLE3_180M = {
    "siso-187m": {"lambada_ppl": 37.7, "lambada_acc": 32.5, "hellaswag_acc_norm": 40.8, "piqa_acc": 66.1,
                  "arc_easy_acc": 61.5, "arc_challenge_acc_norm": 27.9, "winogrande_acc": 52.0},
    "mimo-187m": {"lambada_ppl": 32.1, "lambada_acc": 34.0, "hellaswag_acc_norm": 41.0, "piqa_acc": 66.7,
                  "arc_easy_acc": 60.6, "arc_challenge_acc_norm": 27.7, "winogrande_acc": 52.9},
}
# (our metric name) -> (lm-eval task, metric key, scale to the paper's units)
METRICS = {
    "lambada_ppl": ("lambada_openai", "perplexity", 1.0),
    "lambada_acc": ("lambada_openai", "acc", 100.0),
    "hellaswag_acc_norm": ("hellaswag", "acc_norm", 100.0),
    "piqa_acc": ("piqa", "acc", 100.0),
    "arc_easy_acc": ("arc_easy", "acc", 100.0),
    "arc_challenge_acc_norm": ("arc_challenge", "acc_norm", 100.0),
    "winogrande_acc": ("winogrande", "acc", 100.0),
}


def main_compare(args):
    rows = []
    for model, paper in PAPER_TABLE3_180M.items():
        res = json.load(open(args.out / f"quality_zeroshot_{model}_native_bf16.json"))["results"]
        for name, (task, key, scale) in METRICS.items():
            ours, se = res[task][f"{key},none"] * scale, res[task][f"{key}_stderr,none"] * scale
            rows.append({"model": model, "precision": "native_bf16", "metric": name, "ours": round(ours, 2),
                         "ours_stderr": round(se, 2), "paper": paper[name], "diff": round(ours - paper[name], 2),
                         "diff_in_stderr": round((ours - paper[name]) / se, 2)})
            print(f"{model:10s} {name:24s} ours {ours:6.2f} ± {se:4.2f}  paper {paper[name]:5.1f}  "
                  f"diff {ours - paper[name]:+5.2f} ({(ours - paper[name]) / se:+.1f} se)")
    write_csv(args.out / "quality_zeroshot_vs_paper.csv", rows)
    write_json(args.out / "quality_zeroshot_vs_paper.json", {
        "meta": {"paper": "arXiv 2603.15569 Table 3 (PDF text layer, p. 12), 180M rows, 100B FineWeb-Edu tokens",
                 "paper_protocol": "zero-shot, LM Evaluation Harness v0.4.3 (Appendix D)",
                 "ours": "lm_eval 0.4.13, num_fewshot 0, native_bf16 (eval/quality.py)",
                 "not_compared": ["FW-Edu ppl", "OpenBookQA", "Average"]}, "rows": rows})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("study", choices=["ppl", "zeroshot", "compare"])
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--precisions", nargs="+", default=["native_bf16", "fp32"])
    ap.add_argument("--precision", default="native_bf16")
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    {"ppl": main_ppl, "zeroshot": main_zeroshot, "compare": main_compare}[args.study](args)


if __name__ == "__main__":
    main()
