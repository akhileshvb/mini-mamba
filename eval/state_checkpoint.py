"""State checkpoints: how small can a Mamba-3 context be stored? (mamba3/statecodec.py)

    python -m eval.state_checkpoint --models siso-1.5b siso-187m

For each scenario a context is prefilled, its state is compressed and restored, and the model continues
from the restored state, teacher-forced on the true continuation. Reported per method: bytes per
sequence, ratio to the in-memory state, ΔNLL and KL against continuing from the exact state, and how
often the argmax changes.

Scenarios (none is used to set anything: the codec's only data-dependent input is the per-head decay
statistic from WikiText-103 *train*, and theta is swept, not picked):
  wiki512 / wiki2048 / wiki8192   WikiText-103 test, context of that many tokens, 256-token continuation
  copy      a 384-token passage, then the passage again: the continuation is the rest of the repeat, so
            it can only be predicted well from an exact memory of the passage
  code      python source (this repository), 1024-token context

Methods:
  dense intB            every value at B bits, one absmax scale per head
  dense decay bits      B_h = b0 + 0.5 log2 g_h per head (the running-state rule of eval/state_decay.py)
  transform, gamma=0    SVD + water-filling without the decay weight (control)
  transform (ours)      SVD + decay-weighted water-filling, the real codec: bytes are len(blob)

Also: rank of each head's state against its decay statistic, and restore time against re-prefilling.
"""

from __future__ import annotations

import argparse
import glob
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from eval.common import BOS, tokenizer, windows, write_csv, write_json
from eval.state_decay import model_gain, spearman
from mamba3 import model as M
from mamba3 import statecodec as SC

PREC = M.NATIVE_BF16_K
CONT = 256


def scenarios(which: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """name -> (context ids (B, C), continuation inputs (B, T), continuation targets (B, T))."""
    out = {}
    for name, ctx, n, skip in (("wiki512", 512, 8, 8), ("wiki2048", 2048, 4, 2), ("wiki8192", 8192, 2, 0)):
        if name in which:
            w = windows(ctx + 1 + CONT, n, skip=skip)
            out[name] = (w[:, :ctx], w[:, ctx:-1], w[:, ctx + 1:])
    if "copy" in which:
        w = windows(385, 8, skip=40)                     # BOS + a 384-token passage
        a = w[:, 1:]
        ctx = np.concatenate([w, a[:, :128]], 1)         # ... then its first 128 tokens again
        out["copy"] = (ctx[:, :-1], np.concatenate([ctx[:, -1:], a[:, 128:-1]], 1), a[:, 128:])
    if "code" in which:
        src = "\n".join(Path(f).read_text() for f in sorted(glob.glob("mamba3/*.py") + glob.glob("eval/*.py")))
        ids = np.array(tokenizer()(src, add_special_tokens=False).input_ids, np.int32)
        C, B = 1024, 6
        step = (len(ids) - C - CONT) // B
        w = np.stack([np.concatenate([[BOS], ids[i * step:i * step + C + CONT - 1]]) for i in range(B)]).astype(np.int32)
        out["code"] = (w[:, :C], w[:, C:-1], w[:, C + 1:])
    return out


def _qdense(x: np.ndarray, bits: int) -> np.ndarray:
    """(…, P, N) at `bits` bits, symmetric, absmax scale per head."""
    s = np.abs(x).max(axis=(-2, -1), keepdims=True) + 1e-30
    n = 2 ** (bits - 1) - 1
    return np.round(x / s * n) / n * s


def dense_method(cache: M.Cache, bits: np.ndarray) -> tuple[M.Cache, float]:
    """Fake-quantize the ssm state with bits (L, H) per head; the other fields stay exact (and are
    counted at 16 bits). Returns (cache, bytes per sequence)."""
    out, nb = [], 0.0
    for l, st in enumerate(cache):
        s = np.array(st.ssm.astype(mx.float32)).astype(np.float64)
        q = np.empty_like(s)
        for b in np.unique(bits[l]):
            m = bits[l] == b
            q[:, m] = _qdense(s[:, m], int(b))
        out.append(M.LayerState(st.angle, mx.array(q.astype(np.float32)).astype(st.ssm.dtype), st.k, st.v))
        P, N = s.shape[-2:]
        nb += (P * N * bits[l] / 8 + 4).sum() + 2 * sum(a[0].size for a in (st.angle, st.k, st.v))
    return tuple(out), nb


def codec_method(cache: M.Cache, gain: np.ndarray, **kw) -> tuple[M.Cache, float, dict]:
    """Encode and decode every sequence of the batch with the real codec."""
    B = cache[0].ssm.shape[0]
    seqs, nb, t_enc, t_dec, rank = [], 0, 0.0, 0.0, []
    for i in range(B):
        one = tuple(M.LayerState(*(a[i:i + 1] for a in st.arrays())) for st in cache)
        st = {}
        t = time.perf_counter()
        blob = SC.encode(one, gain, stats=st, **kw)
        t_enc += time.perf_counter() - t
        t = time.perf_counter()
        back = SC.decode(blob)
        mx.eval([a for s in back for a in s.arrays()])
        t_dec += time.perf_counter() - t
        seqs.append(back)
        nb += len(blob)
        rank.append(st["rank"])
    out = tuple(M.LayerState(*(mx.concatenate([s[l].arrays()[f] for s in seqs]) for f in range(len(M.STATE_FIELDS))))
                for l in range(len(cache)))
    return out, nb / B, {"encode_ms": 1e3 * t_enc / B, "decode_ms": 1e3 * t_dec / B, "rank": float(np.mean(rank))}


def run_model(model: str, which: list[str], out: Path) -> tuple[list[dict], dict]:
    cfg, p = M.load_model(f"weights/{model}-mlx", prec=PREC)
    gain = model_gain(cfg, p, model, Path("results"))
    E = p["lm_head.weight"].astype(mx.float32)
    rows, extra = [], {}
    for name, (ctx, cin, ctgt) in scenarios(which).items():
        B, T = cin.shape
        t = time.perf_counter()
        _, _, cache = M.forward_chunked(cfg, p, mx.array(ctx), prec=PREC, logits=False)
        mx.eval([a for st in cache for a in st.arrays()])
        prefill_ms = 1e3 * (time.perf_counter() - t) / B
        dense = SC.dense_bytes(cache)

        def cont(c):
            fh, _, _ = M.forward_chunked(cfg, p, mx.array(cin), cache=c, prec=PREC, logits=False)
            mx.eval(fh)
            return fh

        fh0 = cont(cache)

        def score(c):
            fh, nll, nll0, kl, flip = cont(c), 0.0, 0.0, 0.0, 0.0
            for c0 in range(0, T, 64):
                l0 = fh0[:, c0:c0 + 64].astype(mx.float32) @ E.T
                l1 = fh[:, c0:c0 + 64].astype(mx.float32) @ E.T
                p0, p1 = l0 - mx.logsumexp(l0, -1, keepdims=True), l1 - mx.logsumexp(l1, -1, keepdims=True)
                tg = mx.array(ctgt[:, c0:c0 + 64])[..., None]
                nll0 += float(-mx.take_along_axis(p0, tg, -1).sum())
                nll += float(-mx.take_along_axis(p1, tg, -1).sum())
                kl += float((mx.exp(p0) * (p0 - p1)).sum())
                flip += float((mx.argmax(l0, -1) != mx.argmax(l1, -1)).sum())
            n = B * T
            return nll0 / n, (nll - nll0) / n, kl / n, flip / n

        base_nll = score(cache)[0]
        print(f"[{model} / {name}] context {ctx.shape[1]} tokens x {B}; state {dense / 1e6:.1f} MB; NLL {base_nll:.4f}; "
              f"prefill {prefill_ms:.0f} ms/seq", flush=True)

        def add(method, c, nb, info=None):
            _, d, kl, flip = score(c)
            r = {"model": model, "scenario": name, "context": int(ctx.shape[1]), "method": method, "MB": nb / 1e6,
                 "ratio": dense / nb, "dnll": d, "kl": kl, "argmax_changed": flip, "base_nll": base_nll,
                 "prefill_ms": prefill_ms, **(info or {})}
            rows.append(r)
            tail = f"  rank {info['rank']:.1f}  enc {info['encode_ms']:.0f} ms  dec {info['decode_ms']:.0f} ms" if info else ""
            print(f"   {method:40s} {nb / 1e6:7.3f} MB {dense / nb:6.1f}x  ΔNLL {d:+.4f}  KL {kl:.4f}  argmax changed {flip:.3f}{tail}",
                  flush=True)

        L, H = gain.shape
        for b in (8, 4):
            add(f"dense int{b}", *dense_method(cache, np.full((L, H), b)))
        for b0 in (3, 2):
            bh = np.clip(np.round(b0 + 0.5 * np.log2(gain)), 2, 8).astype(int)
            add(f"dense decay bits (avg {bh.mean():.2f})", *dense_method(cache, bh))
        for th in (1e-4, 3e-4, 1e-3):
            add(f"transform, gamma=0, theta={th:g}", *codec_method(cache, gain, theta=th, gamma=0.0))
        for th in (1e-3, 3e-3, 1e-2, 3e-2):
            add(f"transform (ours), theta={th:g}", *codec_method(cache, gain, theta=th))
        for ab in (6, 4):
            add(f"transform (ours), theta=0.003, aux {ab}b", *codec_method(cache, gain, theta=3e-3, aux_bits=ab))

        if name == "wiki512":           # rank of a head's state against its decay statistic
            s = np.stack([np.linalg.svd(np.array(st.ssm.astype(mx.float32)).astype(np.float64), compute_uv=False) for st in cache])
            en = np.cumsum(s ** 2, -1) / np.sum(s ** 2, -1, keepdims=True)            # (L, B, H, P)
            r99, r999 = ((en < th).sum(-1) + 1 for th in (0.99, 0.999))
            qs = np.percentile(gain, [0, 25, 50, 75, 100])
            extra = {"model": model, "rank99_median": float(np.median(r99)), "rank99_mean": float(r99.mean()),
                     "spearman_rank99_gain": spearman(r99.mean(1).reshape(-1), gain.reshape(-1)),
                     "by_decay_quartile": [{"gain_lo": float(a), "gain_hi": float(b),
                                            "rank99": float(r99.mean(1)[(gain >= a) & (gain <= b)].mean()),
                                            "rank999": float(r999.mean(1)[(gain >= a) & (gain <= b)].mean())}
                                           for a, b in zip(qs[:-1], qs[1:])],
                     "rank99_per_head": r99.mean(1).tolist(), "gain": gain.tolist()}
            print(f"   rank for 99% of a head's state energy: median {extra['rank99_median']:.0f} of {s.shape[-1]}; "
                  f"Spearman with the decay statistic {extra['spearman_rank99_gain']:.3f}", flush=True)
    return rows, extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["siso-1.5b"])
    ap.add_argument("--scenarios", nargs="+", default=["wiki512", "wiki2048", "wiki8192", "copy", "code"])
    ap.add_argument("--out", type=Path, default=Path("results/state_checkpoint"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    mx.set_cache_limit(1 << 30)
    for model in args.models:
        rows, extra = run_model(model, args.scenarios, args.out)
        meta = {"model": model, "prec": PREC.name, "continuation": CONT,
                "calibration": "per-head decay statistic from WikiText-103 train (eval.state_decay.model_gain)",
                "bytes": "transform: len(blob) from mamba3.statecodec.encode (all state fields, zlib); dense: ssm at "
                         "the stated bits + a scale per head, other fields at 16 bits"}
        write_json(args.out / f"{model}.json", {"meta": meta, "rows": rows, "rank": extra})
        write_csv(args.out / f"{model}.csv", [{k: v for k, v in r.items()} for r in rows])


if __name__ == "__main__":
    main()
