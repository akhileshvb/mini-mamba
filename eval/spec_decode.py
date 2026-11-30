"""Real low-bit drafts and speculative decoding, native_bf16, SISO and MIMO.

    python -m eval.spec_decode heads   # blocks W4 g64 with embedding / lm_head at bf16 / W4 / W8 (tied or untied)
    python -m eval.spec_decode spec    # mamba3/speculative.py, target = bf16, quantized self-drafts: measured ms/token
    python -m eval.spec_decode context # acceptance vs prompt length, synced vs own-state draft

heads: per config, stored MB, bytes read per decode token, compiled decode ms/token, and KL / ΔNLL /
  top-1 vs bf16 on 2 x 2048 test windows (each model scored with its own lm_head).
spec: greedy speculative decoding of 128 tokens after 8 prompts, per draft x sync x rollback x k:
  acceptance (accepted / drafted), tokens per round, measured ms/token and speedup over the
  target's compiled greedy decoding, and the fraction of prompts whose output equals greedy's (bf16
  verify and step logits differ slightly, so a near-tie can flip the continuation).
context: acceptance (k = 4, rebuild) at 16 fixed text points after 128 / 1024 / 4096 / 8192 tokens of
  history, synced draft vs draft on its own state.
  --models takes any converted checkpoint under weights/ (e.g. siso-1.5b); --prec native_bf16_kernels
  runs the draft and target steps and the verify pass on the fused Metal kernels (mamba3/kernels.py;
  Apple silicon only; the rebuild / states rollbacks get their per-token scan inputs from the kernel
  path's prep);
  --drafts rtn skips the GPTQ drafts (fp32 copy + float64 Hessians: ~15 GB extra at 1.5B).
"""

from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from eval.bench import bench_decode, weight_bytes
from eval.common import (BOS, INK, INK2, MODELS, SURFACE, kl_dnll_per_position, plt, save, style, train_windows,
                         wikitext_ids, windows, write_csv, write_json)
from mamba3 import model as M
from mamba3.quant import build, build_name, quantize_params
from mamba3.speculative import ROLLBACKS, SpecDecoder

PREC = M.NATIVE_BF16


def quality(cfg_ref, p_ref, cfg, p, ev) -> dict:
    fh0, _, _ = M.forward_chunked(cfg_ref, p_ref, mx.array(ev), prec=PREC, logits=False)
    fh, _, _ = M.forward_chunked(cfg, p, mx.array(ev), prec=PREC, logits=False)
    kl, d = kl_dnll_per_position(p_ref, fh0, fh, ev, p_pert=p)   # each model with its own lm_head
    agree = []
    for c0 in range(0, ev.shape[1] - 1, 512):
        c1 = min(c0 + 512, ev.shape[1] - 1)
        a = mx.argmax(M._lin(fh0[:, c0:c1], p_ref["lm_head.weight"], M.FP32), axis=-1)
        bb = mx.argmax(M._lin(fh[:, c0:c1], p["lm_head.weight"], M.FP32), axis=-1)
        agree.append(np.array(a == bb))
    return {"kl_vs_full": float(kl.mean()), "dnll_vs_full": float(d.mean()),
            "top1_agreement_vs_full": float(np.concatenate(agree, axis=1).mean())}


def configs(p) -> list[tuple[str, dict]]:
    return [("bf16", p),
            ("W4 blocks, emb/lm_head bf16 (tied)", quantize_params(p, embedding=False)),
            ("W4 blocks, emb/lm_head W4 (tied)", quantize_params(p)),
            ("W4 blocks, emb/lm_head W8 (tied)", quantize_params(p, embedding_bits=8)),
            ("W4 blocks, emb W4 + lm_head W8 (untied)", quantize_params(p, embedding_bits=4, lm_head_bits=8)),
            ("W8 all (tied)", quantize_params(p, bits=8))]


def main_heads(args):
    rows = []
    ev = windows(2049, 2, skip=4)
    for model in args.models:
        cfg, p = M.load_model(f"weights/{model}-mlx", prec=PREC)
        for name, q in configs(p):
            t0 = time.time()
            wb = weight_bytes(q)
            dec = bench_decode(cfg, q, PREC, compiled=True)
            row = {"model": model, "config": name, "weight_mb": wb["total"] / 1e6,
                   "decode_read_mb_per_token": wb["decode_bytes_per_token"] / 1e6,
                   "decode_ms": dec["median_ms"], **(quality(cfg, p, cfg, q, ev) if q is not p else
                                                     {"kl_vs_full": 0.0, "dnll_vs_full": 0.0, "top1_agreement_vs_full": 1.0})}
            rows.append(row)
            print(f"[{model}] {name:42s} {row['weight_mb']:6.0f} MB  {row['decode_ms']:.2f} ms/token  "
                  f"KL {row['kl_vs_full']:.4f}  ΔNLL {row['dnll_vs_full']:+.4f}  top1 {row['top1_agreement_vs_full']:.3f}  "
                  f"({time.time() - t0:.0f}s)", flush=True)
            mx.clear_cache()
    write_json(args.out / "draft_heads.json", {"meta": {"precision": PREC.name, "decode": "compiled",
                                                        "quality": "2 x 2048 WikiText-103 test, chunked, vs bf16"}, "rows": rows})
    write_csv(args.out / "draft_heads.csv", rows)


K = (2, 4, 8)
N_NEW = 128


DRAFTS = "all"   # "rtn": skip the GPTQ drafts (their fp32 copy + float64 Hessians do not fit in 24 GB at 1.5B)


def spec_drafts(cfg, p, model: str) -> list[tuple[str, dict]]:
    """The target's own weights quantized, run with real kernels: RTN W8, RTN W4 with a W8 lm_head,
    and (DRAFTS == "all") the deploy pipeline's W4 / W3 (GPTQ + residual Hadamard, W8 vocab)."""
    rtn = [("W8 all (tied)", quantize_params(p, bits=8)),
           ("W4 blocks, emb W4 + lm_head W8 (untied)", quantize_params(p, embedding_bits=4, lm_head_bits=8))]
    if DRAFTS == "rtn":
        return rtn
    _, p32 = M.load_model(f"weights/{model}-mlx")
    cal, hessians = train_windows(), {}
    gptq = [(build_name(b, "gptq", True, False, 8), build(cfg, p32, cal, b, "gptq", True, False, 8, hessians)[1]) for b in (4, 3)]
    del p32
    return [*rtn, *gptq]


def _ms_per_token(results) -> float:
    return 1e3 * sum(r.seconds for r in results) / sum(len(r.tokens) for r in results)


def run(dec: SpecDecoder, prompts, n_new: int, k: int) -> tuple[list, dict]:
    res = [dec.generate(pr, n_new, k) for pr in prompts]
    acc = [a for r in res for a in r.accepted]
    return res, {"acceptance": sum(acc) / (k * len(acc)), "tokens_per_round": 1 + sum(acc) / len(acc),
                 "ms_per_token": _ms_per_token(res)}


def spec_row(dec: SpecDecoder, prompts, k: int, base: list) -> dict:
    res, row = run(dec, prompts, N_NEW, k)
    return {**row, "speedup": _ms_per_token(base) / row["ms_per_token"],
            "greedy_match": float(np.mean([np.array_equal(r.tokens, b.tokens) for r, b in zip(res, base)]))}


def main_spec(args):
    rows = []
    warm, *prompts = windows(129, 9, skip=60)
    for model in args.models:
        cfg, p = M.load_model(f"weights/{model}-mlx", prec=PREC)
        target = SpecDecoder(cfg, p, p, PREC)
        target.warmup(warm, 1)
        base = [target.greedy(pr, N_NEW) for pr in prompts]
        print(f"[{model}] greedy {_ms_per_token(base):.2f} ms/token", flush=True)
        for name, q in spec_drafts(cfg, p, model):
            draft_ms = bench_decode(cfg, q, PREC, compiled=True)["median_ms"]
            for sync, rollback, k in itertools.product((True, False), ROLLBACKS, K):
                dec = SpecDecoder(cfg, p, q, PREC, rollback, sync)
                dec.warmup(warm, k)
                r = {"model": model, "draft": name, "draft_ms": draft_ms, "target_ms": _ms_per_token(base),
                     "sync": sync, "rollback": rollback, "k": k, **spec_row(dec, prompts, k, base)}
                rows.append(r)
                print(f"  {name:42s} sync={sync!s:5s} {rollback:9s} k={k}: accept {r['acceptance']:.3f}, "
                      f"{r['tokens_per_round']:.2f} tok/round, {r['ms_per_token']:.2f} ms/token -> x{r['speedup']:.2f} "
                      f"(greedy match {r['greedy_match']:.2f})", flush=True)
            mx.clear_cache()
    meta = {"precision": PREC.name, "prompts": f"{len(prompts)} x 128 WikiText-103 test", "generated": N_NEW,
            "decoding": "greedy, batch 1, compiled draft step and verify"}
    write_json(args.out / "spec_decode.json", {"meta": meta, "rows": rows})
    write_csv(args.out / "spec_decode.csv", rows)


CONTEXTS, K_CONTEXT, N_CONTEXT, N_ANCHORS = (128, 1024, 4096, 8192), 4, 64, 16


def context_prompts(L: int) -> np.ndarray:
    """(N_ANCHORS, L): BOS + the L - 1 tokens before each of N_ANCHORS fixed points of WikiText-103
    test, so every length is followed by the same text and differs only in how much history it has."""
    ids = wikitext_ids()
    ends = np.linspace(max(CONTEXTS), len(ids) - N_CONTEXT, N_ANCHORS).astype(int)
    return np.array([[BOS, *ids[e - L + 1:e]] for e in ends], np.int32)


def main_context(args):
    """Acceptance after prompts of growing length. A draft on its own state carries its quantization
    error through the whole prompt; a synced draft starts every round from the target's state."""
    rows = []
    for model in args.models:
        cfg, p = M.load_model(f"weights/{model}-mlx", prec=PREC)
        for name, q in spec_drafts(cfg, p, model):
            for sync in (True, False):
                dec = SpecDecoder(cfg, p, q, PREC, "rebuild", sync)
                dec.warmup(windows(129, 1)[0], K_CONTEXT)
                for L in CONTEXTS:
                    _, r = run(dec, context_prompts(L), N_CONTEXT, K_CONTEXT)
                    rows.append({"model": model, "draft": name, "sync": sync, "context": L, **r})
                    print(f"[{model}] {name:42s} sync={sync!s:5s} L={L:5d}: accept {r['acceptance']:.3f}, "
                          f"{r['tokens_per_round']:.2f} tok/round, {r['ms_per_token']:.2f} ms/token", flush=True)
                mx.clear_cache()
    meta = {"precision": PREC.name, "prompts": f"{N_ANCHORS} fixed WikiText-103 test points after `context` tokens",
            "generated": N_CONTEXT, "k": K_CONTEXT, "rollback": "rebuild"}
    write_json(args.out / "spec_context.json", {"meta": meta, "rows": rows})
    write_csv(args.out / "spec_context.csv", rows)
    plot_context(rows, args.out / "spec_context.png")


def plot_context(rows, path: Path) -> None:
    models = list(dict.fromkeys(r["model"] for r in rows))
    drafts = list(dict.fromkeys(r["draft"] for r in rows))
    palette = ("#2a78d6", "#e07a2b", "#3a9e5c", "#c2413a")
    fig, axes = plt().subplots(1, len(models), figsize=(6 * len(models), 4), facecolor=SURFACE, squeeze=False)
    for ax, model in zip(axes[0], models):
        style(ax)
        for draft, c in zip(drafts, palette):
            for sync in (True, False):
                pts = [r for r in rows if r["model"] == model and r["draft"] == draft and r["sync"] == sync]
                ax.plot([r["context"] for r in pts], [r["acceptance"] for r in pts], color=c, lw=2, marker="o", ms=4,
                        ls="-" if sync else "--", label=f"{draft}{'' if sync else ' (own state)'}")
        ax.set_xscale("log", base=2)
        ax.set_title(f"{model}: draft acceptance vs prompt length (k = {K_CONTEXT})", color=INK, fontsize=11, loc="left")
        ax.set_xlabel("prompt length (tokens)", color=INK2)
        ax.set_ylabel("accepted / drafted", color=INK2)
    axes[0, -1].legend(frameon=False, fontsize=7, labelcolor=INK2, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    save(fig, path)


def main():
    global PREC, DRAFTS
    ap = argparse.ArgumentParser()
    ap.add_argument("study", choices=["heads", "spec", "context"])
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--prec", default=PREC.name, choices=["native_bf16", "native_bf16_kernels"])
    ap.add_argument("--drafts", default=DRAFTS, choices=["all", "rtn"],
                    help="rtn: only the RTN W8 and W4 drafts (no GPTQ; for models too large for GPTQ in memory)")
    args = ap.parse_args()
    PREC, DRAFTS = M.PRECISIONS[args.prec], args.drafts
    mx.set_cache_limit(2 * 2**30)
    {"heads": main_heads, "spec": main_spec, "context": main_context}[args.study](args)


if __name__ == "__main__":
    main()
