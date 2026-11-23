"""Real low-bit drafts and a greedy speculative-decoding cost model, native_bf16, SISO and MIMO 187M.

    python -m eval.spec_decode heads   # blocks W4 g64 with embedding / lm_head at bf16 / W4 / W8 (tied or untied)
    python -m eval.spec_decode spec    # draft = W8 / W4 config, target = bf16: simulated ms/token

heads: per config, stored MB, bytes read per decode token, compiled decode ms/token, and KL / ΔNLL /
  top-1 vs bf16 on 2 x 2048 test windows (each model scored with its own lm_head).
spec: one round with k drafted tokens costs (k + [a = k]) t_draft + t_fwd(k + 1) + [a < k] t_fwd(a + 1)
  for a accepted: an SSM state cannot be un-stepped, so on a rejection the target recomputes its
  state over the a + 1 committed tokens from the pre-round cache. t_fwd(n) is the faster of the
  eager and the compiled chunked forward of n tokens from a 128-token cache. Acceptance comes from
  128 greedy target tokens after 8 prompts (the draft, teacher-forced, agrees at t iff its argmax is
  the target's token); rounds are simulated on those sequences, the i.i.d. formula is reported too.
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from eval.bench import bench_decode, weight_bytes
from eval.common import MODELS, kl_dnll_per_position, windows, write_csv, write_json
from mamba3 import model as M
from mamba3.quant import quantize_params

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
    for model in MODELS:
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


def _flat(cache):
    return [a for st in cache for a in st.arrays()]


def _unflat(cfg, arrays):
    nf = len(M.STATE_FIELDS)
    return tuple(M.LayerState(*arrays[nf * i:nf * (i + 1)]) for i in range(cfg.n_layer))


def verify_times(cfg, p, ns=range(2, 10), reps: int = 30) -> dict:
    """{n: (eager_ms, compiled_ms)} for a forward of n tokens from a 128-token cache."""
    rng = np.random.default_rng(0)
    _, _, cache = M.forward_chunked(cfg, p, mx.array(rng.integers(0, cfg.vocab_size, (1, 128))), prec=PREC, logits="last")
    mx.eval(_flat(cache))
    out = {}
    for n in ns:
        ids = mx.array(rng.integers(0, cfg.vocab_size, (1, n)))

        def eager():
            _, lg, c = M.forward_chunked(cfg, p, ids, cache, PREC, logits=True)
            mx.eval(lg, _flat(c))

        def f(i, *arrays):
            _, lg, c = M.forward_chunked(cfg, p, i, _unflat(cfg, arrays), PREC, logits=True, layer_eval=False)
            return (lg, *_flat(c))
        cf = mx.compile(f)

        def compiled():
            mx.eval(cf(ids, *_flat(cache)))
        res = []
        for fn in (eager, compiled):
            for _ in range(3):
                fn()
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter()
                fn()
                ts.append(time.perf_counter() - t0)
            res.append(statistics.median(ts) * 1e3)
        out[n] = tuple(res)
        print(f"    verify n={n}: eager {res[0]:.2f} ms, compiled {res[1]:.2f} ms", flush=True)
    return out


def target_greedy(cfg, p, prompts: np.ndarray, n_new: int) -> np.ndarray:
    _, lg, cache = M.forward_chunked(cfg, p, mx.array(prompts), prec=PREC, logits="last")
    step = M.compile_step(cfg, p, PREC)
    tok = mx.argmax(lg[:, -1], axis=-1)
    out = []
    for _ in range(n_new):
        out.append(tok)
        _, lg, cache = step(tok, cache)
        tok = mx.argmax(lg, axis=-1)
        mx.eval(tok, _flat(cache))
    return np.array(mx.stack(out, axis=1))


def agreement(cfg, q, prompts, gen) -> np.ndarray:
    """(B, n_new) bool: the draft's teacher-forced argmax equals the target's token."""
    seq = np.concatenate([prompts, gen], axis=1)
    _, lg, _ = M.forward_chunked(cfg, q, mx.array(seq[:, :-1]), prec=PREC, logits=True)
    P = prompts.shape[1]
    pred = np.array(mx.argmax(lg[:, P - 1:], axis=-1))
    return pred == gen


def simulate(agree: np.ndarray, k: int, t_d: float, t_fwd: dict) -> dict:
    cost = tokens = rounds = 0.0
    for row in agree:
        pos, T = 0, len(row)
        while pos < T:
            a = 0
            while a < k and pos + a < T and row[pos + a]:
                a += 1
            cost += (k + (a == k)) * t_d + t_fwd[k + 1] + (t_fwd[a + 1] if a < k else 0.0)
            tokens += min(a + 1, T - pos)
            rounds += 1
            pos += a + 1
    return {"ms_per_token": cost / tokens, "tokens_per_round": tokens / rounds}


def iid(alpha: float, k: int, t_d: float, t_fwd: dict) -> dict:
    p_a = [alpha ** a * (1 - alpha) for a in range(k)] + [alpha ** k]
    tok = sum((a + 1) * pa for a, pa in enumerate(p_a))
    cost = sum(pa * ((k + (a == k)) * t_d + t_fwd[k + 1] + (t_fwd[a + 1] if a < k else 0.0)) for a, pa in enumerate(p_a))
    return {"ms_per_token_iid": cost / tok, "tokens_per_round_iid": tok}


def main_spec(args):
    rows, timing = [], []
    prompts = windows(129, 8, skip=60)
    for model in MODELS:
        cfg, p = M.load_model(f"weights/{model}-mlx", prec=PREC)
        t_T = bench_decode(cfg, p, PREC, compiled=True)["median_ms"]
        print(f"[{model}] target compiled decode {t_T:.2f} ms/token", flush=True)
        vt = verify_times(cfg, p)
        t_fwd = {1: t_T, **{n: min(e, c) for n, (e, c) in vt.items()}}
        timing += [{"model": model, "n_tokens": n, "eager_ms": e, "compiled_ms": c} for n, (e, c) in vt.items()]
        gen = target_greedy(cfg, p, prompts, 128)
        for name, q in configs(p):
            if not name.startswith(("W8 all", "W4 blocks, emb/lm_head W4", "W4 blocks, emb W4 + lm_head W8")):
                continue
            t_d = bench_decode(cfg, q, PREC, compiled=True)["median_ms"]
            ag = agreement(cfg, q, prompts, gen)
            alpha = float(ag.mean())
            for k in (2, 4, 8):
                s, i = simulate(ag, k, t_d, t_fwd), iid(alpha, k, t_d, t_fwd)
                rows.append({"model": model, "draft": name, "k": k, "draft_ms": t_d, "target_ms": t_T,
                             "verify_ms": t_fwd[k + 1], "acceptance": alpha, **s, **i,
                             "speedup_vs_target": t_T / s["ms_per_token"]})
                print(f"  {name:42s} k={k}: α {alpha:.3f}, {s['tokens_per_round']:.2f} tok/round, "
                      f"{s['ms_per_token']:.2f} ms/token (iid {i['ms_per_token_iid']:.2f}) vs target {t_T:.2f} "
                      f"-> x{t_T / s['ms_per_token']:.2f}", flush=True)
            mx.clear_cache()
    write_json(args.out / "spec_decode.json", {"meta": {"precision": PREC.name, "prompts": "8 x 128 WikiText-103 test",
                                                        "generated": 128, "decoding": "greedy"},
                                               "rows": rows, "verify_timing": timing})
    write_csv(args.out / "spec_decode.csv", rows)
    write_csv(args.out / "spec_decode_verify_timing.csv", timing)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("study", choices=["heads", "spec"])
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    mx.set_cache_limit(2 * 2**30)
    {"heads": main_heads, "spec": main_spec}[args.study](args)


if __name__ == "__main__":
    main()
