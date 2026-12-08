"""Calibration data written by the 1.5B model itself.

    python -m scripts.gen_draft_data --tokens 1500000 --out data/draft_head/siso-1.5b

Used by scripts/build_w4.py (GPTQ calibration: the token ids) and mamba3/certified.py (the principal
directions of the final hidden states: the features). It was first written as training data for a
recurrent draft head, an experiment that did not beat the 187M draft and was removed (see commit
2c12f33); the output directory keeps its old name.

No dataset is read, so WikiText and eval/prompts.py stay untouched for evaluation. Every row starts
from the start-of-text token alone and is sampled from the 1.5B model, so the text follows whatever
mix the model was pretrained on. Half the rows are sampled the whole way (temperature 0.7 or 1.0);
the other half sample a short random prefix (8-96 tokens) and then decode greedily, because the demo
decodes greedily and greedy text behaves differently (it is more predictable and it loops).

Per row we store the token ids and the 1.5B model's final hidden state (the lm_head input, bf16) at
every position: h[t] is computed after reading ids[t] and its logits predict ids[t + 1].

Output, per shard s (written as it goes, so an interrupted run keeps its finished shards):
  ids_s.npy   int32  (rows, L + 1)     ids[:, 0] is BOS
  feat_s.npy  uint16 (rows, L, D)      bf16 bits of h (numpy has no bf16)
  meta_s.json temperatures and greedy switch points per row
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from eval.common import BOS
from mamba3 import model as M

PREC = M.NATIVE_BF16_K


def gen_shard(cfg, p, step, batch: int, length: int, rng: np.random.Generator, chunk: int = 64):
    """One batch of rows. Returns ids (B, L + 1) int32, feats (B, L, D) uint16, meta dict."""
    greedy_row = np.arange(batch) % 2 == 1
    temp = np.where(rng.random(batch) < 0.5, 0.7, 1.0).astype(np.float32)
    switch = np.where(greedy_row, rng.integers(8, 97, batch), length + 1)   # greedy from this step on
    inv_t = mx.array(1.0 / temp)[:, None]
    switch_mx = mx.array(switch)

    cache = M.init_cache(cfg, batch)
    tok = mx.full((batch,), BOS, mx.int32)
    ids = np.empty((batch, length + 1), np.int32)
    feats = np.empty((batch, length, cfg.d_model), np.uint16)
    ids[:, 0] = BOS
    pend_t, pend_h = [], []

    def flush(upto: int):
        n = len(pend_t)
        t_np = np.array(mx.stack(pend_t, axis=1))
        h_np = np.array(mx.stack(pend_h, axis=1).view(mx.uint16))
        ids[:, upto - n + 1:upto + 1] = t_np
        feats[:, upto - n:upto] = h_np
        pend_t.clear()
        pend_h.clear()

    for t in range(length):
        fh, lg, cache = step(tok, cache)
        lg = lg.astype(mx.float32)
        sampled = mx.random.categorical(lg * inv_t)
        greedy = mx.argmax(lg, axis=-1)
        tok = mx.where(switch_mx <= t, greedy, sampled).astype(mx.int32)
        pend_t.append(tok)
        pend_h.append(fh.astype(mx.bfloat16))
        mx.async_eval(tok, pend_h[-1], [st.arrays() for st in cache])
        if len(pend_t) == chunk:
            flush(t + 1)
    if pend_t:
        flush(length)
    meta = {"temperature": temp.tolist(), "greedy_from": switch.tolist(), "greedy_row": greedy_row.tolist()}
    return ids, feats, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="siso-1.5b")
    ap.add_argument("--tokens", type=int, default=1_500_000, help="total generated tokens")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--length", type=int, default=512, help="tokens per row")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--bench", action="store_true", help="time a few batch sizes and exit")
    args = ap.parse_args()

    cfg, p = M.load_model(f"weights/{args.model}-mlx", PREC)
    step = M.compile_step(cfg, p, PREC)

    if args.bench:
        for b in (32, 64, 128):
            gen_shard(cfg, p, step, b, 16, np.random.default_rng(0))
            t0 = time.perf_counter()
            gen_shard(cfg, p, step, b, 128, np.random.default_rng(0))
            dt = time.perf_counter() - t0
            print(f"batch {b:4d}: {b * 128 / dt:7.0f} tok/s  ({dt / 128 * 1e3:.1f} ms/step)", flush=True)
        return

    out = Path(args.out or f"data/draft_head/{args.model}")
    out.mkdir(parents=True, exist_ok=True)
    n_shards = -(-args.tokens // (args.batch * args.length))
    t_start = time.perf_counter()
    for s in range(n_shards):
        if (out / f"meta_{s}.json").exists():
            print(f"shard {s} exists, skipping", flush=True)
            continue
        mx.random.seed(args.seed * 100003 + s)
        rng = np.random.default_rng(args.seed * 100003 + s)
        t0 = time.perf_counter()
        ids, feats, meta = gen_shard(cfg, p, step, args.batch, args.length, rng)
        np.save(out / f"ids_{s}.npy", ids)
        np.save(out / f"feat_{s}.npy", feats)
        meta.update(model=args.model, seed=args.seed, shard=s, prec=PREC.name)
        (out / f"meta_{s}.json").write_text(json.dumps(meta))     # written last: marks the shard done
        dt = time.perf_counter() - t0
        done = (s + 1) * args.batch * args.length
        print(f"shard {s + 1}/{n_shards}: {args.batch * args.length / dt:.0f} tok/s, "
              f"{done / 1e6:.2f}M tokens, {(time.perf_counter() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
