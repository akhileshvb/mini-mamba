"""Composable context caches: can cached documents be appended to a context without a forward pass?
(mamba3/compose.py)

    python -m eval.compose --models siso-1.5b siso-187m

Three parts.

decay      How a document's decay product depends on what precedes it: sum of log alpha over a 512-token
           document after prefixes of 1 (BOS) .. 4096 tokens, and after a different text of the same
           length. Over the heads that carry state across the document.

quality    The context is [preamble G (1024 tokens), D1, ..., Dn]. The state after it is built by
             true                 running the model over all of it
             warm segment         append() of segments recorded after G itself
             warm, other text     ... recorded after a different preamble text (64 .. 2048 tokens)
             BOS segment          ... recorded after BOS only
             blank segment        ... recorded from a blank state: the published composition
                                  (State Soup A-decay mixing, CASO, HYPIC), plus Mamba-3's rotation
             last document only   S(G, Dn): what LinearKV keeps
             state average        mean of S(G, Di) over the documents (soup); angle, k, v of the last
             preamble only        S(G)
             true, minus ...      the true state with the earlier documents' decayed writes removed
                                  (a check of where the memory is, not a method)
           and scored by
             recall    NLL / top-1 of tokens 96..256 of each document after re-reading its first 96
                       (how much of each document the state still holds); "kept" is the share of the
                       true state's gain over the preamble-only state, on the documents before the
                       last one (the last one is in every method's state)
             unseen    NLL of 256 tokens of new text right after the context, and KL to the true state's
                       predictions there (how much the state is off as a context)
           Documents: WikiText-103 test (n = 2, 4, 8), and python source of this repository (n = 4)
           after a python preamble and after the WikiText preamble. Nothing is fitted to any of it.

latency    One sequence: prefill of the documents against the append chain from segments in memory,
           and the size / unpack time of segments stored with the state codec.
"""

from __future__ import annotations

import argparse
import functools
import glob
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from eval.common import BOS, tokenizer, wikitext_ids, write_csv, write_json
from eval.state_decay import model_gain
from mamba3 import compose as C
from mamba3 import model as M

PREC = M.NATIVE_BF16_K
F32 = mx.float32
LD, PROBE, SCORE, UNSEEN = 512, 96, 160, 256
DOC0, DECAY0, PRE0, OTHER0 = 4096, 200_000, 250_000, 268_000      # token offsets into WikiText-103 test
PREAMBLE = 1024                                                    # tokens before the documents
PREFIXES = (1, 64, 256, 512, 1024, 2048, 4096)                     # decay study: tokens before a document
CODE_DOCS = 100_000                                                # source tokens used for documents


def wiki(start: int, n: int, length: int, bos: bool = False) -> np.ndarray:
    ids = wikitext_ids()
    k = length - 1 if bos else length
    if start + n * k > len(ids):
        raise ValueError("not enough WikiText tokens")
    w = ids[start:start + n * k].reshape(n, k)
    return np.concatenate([np.full((n, 1), BOS, np.int32), w], 1).astype(np.int32) if bos else w.astype(np.int32)


@functools.lru_cache(maxsize=1)
def code_ids() -> np.ndarray:
    src = "\n".join(Path(f).read_text() for f in sorted(glob.glob("mamba3/*.py") + glob.glob("eval/*.py")))
    return np.array(tokenizer()(src, add_special_tokens=False).input_ids, np.int32)


def code(n: int, length: int) -> np.ndarray:
    """n documents spread over the first CODE_DOCS tokens of the source (the rest is preamble text)."""
    ids = code_ids()[:CODE_DOCS]
    step = (len(ids) - length) // n
    if step < length:
        raise ValueError("not enough source tokens")
    return np.stack([ids[i * step:i * step + length] for i in range(n)])


def code_pre(start: int, n: int, length: int) -> np.ndarray:
    ids = code_ids()[CODE_DOCS + start:]
    k = length - 1
    if n * k > len(ids):
        raise ValueError("not enough source tokens")
    return np.concatenate([np.full((n, 1), BOS, np.int32), ids[:n * k].reshape(n, k)], 1).astype(np.int32)


ROW_TOKENS = 16_384          # tokens per forward call: mimo-1.5b's rank-4 intermediates at 8 x 4096 need > 24 GB


def _groups(ids) -> list[tuple[int, int]]:
    """Row ranges of ids (B, L) with at most ROW_TOKENS tokens each (the contexts are independent)."""
    n = max(1, ROW_TOKENS // ids.shape[1])
    return [(a, min(a + n, ids.shape[0])) for a in range(0, ids.shape[0], n)]


def _rows(cache, a: int, b: int):
    return None if cache is None else tuple(M.LayerState(*(x[a:b] for x in st.arrays())) for st in cache)


def _cat(caches) -> M.Cache:
    return tuple(M.LayerState(*(mx.concatenate([c[i].arrays()[j] for c in caches]) for j in range(4)))
                 for i in range(len(caches[0])))


def run(cfg, p, ids, cache=None) -> M.Cache:
    parts = []
    for a, b in _groups(ids):
        _, _, c = M.forward_chunked(cfg, p, mx.array(ids[a:b]), cache=_rows(cache, a, b), prec=PREC, logits=False)
        mx.eval([x for st in c for x in st.arrays()])
        parts.append(c)
    return parts[0] if len(parts) == 1 else _cat(parts)


def segment(cfg, p, ids, base=None) -> tuple[C.Segment, M.Cache]:
    """C.segment over row groups of ids (see _groups)."""
    parts = [C.segment(cfg, p, ids[a:b], _rows(base, a, b), PREC) for a, b in _groups(ids)]
    if len(parts) == 1:
        return parts[0]
    segs, caches = zip(*parts)
    return C.Segment(_cat([s.state for s in segs]), tuple(mx.concatenate(x) for x in zip(*(s.logdec for s in segs))),
                     tuple(mx.concatenate(x) for x in zip(*(s.lead for s in segs))), segs[0].tokens), _cat(caches)


def run_bos(cfg, p, nb: int) -> M.Cache:
    return run(cfg, p, np.full((nb, 1), BOS, np.int32))


def decay_study(cfg, p, nb: int = 6) -> list[dict]:
    docs = wiki(DOC0, nb, LD)
    ld = {}
    for P in PREFIXES:
        for v in (0, 1):
            pre = wiki(DECAY0 + v * nb * PREFIXES[-1], nb, P, bos=True)
            seg, _ = segment(cfg, p, docs, run(cfg, p, pre) if P > 1 else run_bos(cfg, p, nb))
            ld[P, v] = np.stack([np.array(x) for x in seg.logdec], 1)          # (nb, L, H)
    blank = np.stack([np.array(x) for x in segment(cfg, p, docs, None)[0].logdec], 1)
    ref = ld[PREFIXES[-1], 0]
    slow = ref > np.log(0.05)
    rows = []
    print(f"  {slow.mean():.3f} of (document, layer, head) keep > 5% of the earlier state across {LD} tokens (after a {PREFIXES[-1]}-token prefix)")
    print(f"  surviving fraction of the earlier state, relative to that after a {PREFIXES[-1]}-token prefix (median [10%, 90%] over those heads)")
    for tag, x, other in [("blank state", blank, None)] + [(f"{P}-token prefix" if P > 1 else "BOS", ld[P, 0], ld[P, 1]) for P in PREFIXES]:
        r = np.exp(x[slow] - ref[slow])
        row = {"prefix": tag, "survive_ratio_median": float(np.median(r)), "survive_ratio_p10": float(np.quantile(r, .1)),
               "survive_ratio_p90": float(np.quantile(r, .9)), "logdec_ratio_median": float(np.median(x[slow] / ref[slow]))}
        s = f"    {tag:18s} {row['survive_ratio_median']:.3f} [{row['survive_ratio_p10']:.3f}, {row['survive_ratio_p90']:.3f}]"
        if other is not None and tag != "BOS":
            o = np.exp(other[slow] - x[slow])
            row.update(other_text_p10=float(np.quantile(o, .1)), other_text_p90=float(np.quantile(o, .9)))
            s += f"     same length, other text: [{row['other_text_p10']:.3f}, {row['other_text_p90']:.3f}]"
        print(s, flush=True)
        rows.append(row)
    return rows


def chain(cfg, p, base: M.Cache, segs: list[C.Segment]) -> M.Cache:
    c = base
    for s in segs:
        c = C.append(cfg, p, c, s)
    mx.eval([a for st in c for a in st.arrays()])
    return c


def quality(cfg, p, model: str, scen: str, docs: np.ndarray, unseen: np.ndarray, gain: np.ndarray, full: bool,
            G: np.ndarray, other_pre) -> list[dict]:
    """docs: (NB, ND, LD); unseen: (NB, UNSEEN + 1); G: (NB, PREAMBLE) the context's preamble; other_pre(LG): a
    different preamble text of LG tokens."""
    NB, ND, _ = docs.shape
    E = p["lm_head.weight"].astype(F32)
    cG = run(cfg, p, G)
    D = [docs[:, i] for i in range(ND)]
    true = run(cfg, p, np.concatenate(D, 1), cG)

    def logp(cache, ids):
        fh = M.forward_chunked(cfg, p, mx.array(ids), cache=cache, prec=PREC, logits=False)[0]
        out = []
        for c0 in range(0, ids.shape[1], 64):
            lg = fh[:, c0:c0 + 64].astype(F32) @ E.T
            out.append(lg - mx.logsumexp(lg, -1, keepdims=True))
        lp = mx.concatenate(out, 1)
        mx.eval(lp)
        return lp

    def recall(cache, d):
        lp = logp(cache, d[:, :PROBE + SCORE - 1])[:, PROBE - 1:]
        tg = mx.array(d[:, PROBE:PROBE + SCORE])
        return float(-mx.take_along_axis(lp, tg[..., None], -1).mean()), float((mx.argmax(lp, -1) == tg).mean())

    tg_u = mx.array(unseen[:, 1:])
    lp_true = logp(true, unseen[:, :-1])

    rows: list[dict] = []

    def score(method, cache, **extra):
        r = [recall(cache, d) for d in D]
        lp = logp(cache, unseen[:, :-1])
        row = {"model": model, "scenario": scen, "docs": ND, "method": method,
               "recall_nll": float(np.mean([x[0] for x in r])), "recall_top1": float(np.mean([x[1] for x in r])),
               "recall_nll_earlier": float(np.mean([x[0] for x in r[:-1]])), "recall_nll_last": r[-1][0],
               "unseen_nll": float(-mx.take_along_axis(lp, tg_u[..., None], -1).mean()),
               "unseen_kl": float((mx.exp(lp_true) * (lp_true - lp)).sum(-1).mean()),
               "recall_nll_per_doc": [round(x[0], 4) for x in r], **extra}
        rows.append(row)
        return row

    t = score("true (run the model)", true)
    none = score("preamble only", cG)
    last = run(cfg, p, D[-1], cG)
    score("last document only", last)
    each = [run(cfg, p, d, cG) for d in D[:-1]] + [last]
    score("state average (soup)", tuple(M.LayerState(angle=last[i].angle, k=last[i].k, v=last[i].v,
          ssm=(sum(c[i].ssm.astype(F32) for c in each) / ND).astype(last[i].ssm.dtype)) for i in range(cfg.n_layer)))
    del each
    # where the memory is: take out of the true state what the earlier documents wrote, decayed over the last one
    seg_prev, prev = segment(cfg, p, np.concatenate(D[:-1], 1), cG)
    seg_last, _ = segment(cfg, p, D[-1], prev)
    score("true, minus the earlier documents' decayed state", tuple(M.LayerState(angle=st.angle, k=st.k, v=st.v, ssm=(
        st.ssm.astype(F32) - mx.exp(seg_last.logdec[i])[..., None, None] * M.rotate(cfg.layer(i), seg_prev.state[i].ssm, cG[i].angle.astype(F32)[:, :, None, :])
        ).astype(st.ssm.dtype)) for i, st in enumerate(true)))
    del seg_prev, seg_last, prev
    warm = [segment(cfg, p, d, cG)[0] for d in D]
    score("warm segment", chain(cfg, p, cG, warm))
    score("blank segment (published composition)", chain(cfg, p, cG, [segment(cfg, p, d, None)[0] for d in D]))
    score("BOS segment", chain(cfg, p, cG, [segment(cfg, p, d, run_bos(cfg, p, NB))[0] for d in D]))
    for LG in ((64, 256, PREAMBLE, 2048) if full else (PREAMBLE,)):
        other = run(cfg, p, other_pre(LG))
        score(f"warm segment, other preamble text ({LG} tokens)", chain(cfg, p, cG, [segment(cfg, p, d, other)[0] for d in D]))
    if full:                                                  # segments through the codec, one sequence at a time
        one = lambda s, b: C.Segment(tuple(M.LayerState(*(a[b:b + 1] for a in st.arrays())) for st in s.state),  # noqa: E731
                                     tuple(x[b:b + 1] for x in s.logdec), tuple(x[b:b + 1] for x in s.lead), s.tokens)
        for theta in (1e-3, 3e-3):
            caches, nbytes = [], 0
            for b in range(NB):
                blobs = [C.pack(one(s, b), gain, theta=theta) for s in warm]
                nbytes += sum(len(x) for x in blobs)
                caches.append(chain(cfg, p, tuple(M.LayerState(*(a[b:b + 1] for a in st.arrays())) for st in cG), [C.unpack(x) for x in blobs]))
            cat = tuple(M.LayerState(*(mx.concatenate([c[i].arrays()[j] for c in caches]) for j in range(4))) for i in range(cfg.n_layer))
            score(f"warm segment, stored with the codec (theta={theta:g})", cat, mb_per_document=nbytes / NB / ND / 1e6)
    gap = none["recall_nll_earlier"] - t["recall_nll_earlier"]
    print(f"[{model} / {scen}] preamble {PREAMBLE} + {ND} documents x {LD} tokens, {NB} contexts")
    for r in rows:
        r["earlier_kept"] = (none["recall_nll_earlier"] - r["recall_nll_earlier"]) / gap
        mb = f"  {r['mb_per_document']:.2f} MB/doc" if "mb_per_document" in r else ""
        print(f"  {r['method']:52s} recall NLL: earlier documents {r['recall_nll_earlier']:.3f} (kept {r['earlier_kept']:5.2f}), last {r['recall_nll_last']:.3f}, "
              f"all {r['recall_nll']:.3f} top-1 {r['recall_top1']:.3f} | unseen NLL {r['unseen_nll']:.3f}  KL {r['unseen_kl']:.4f}{mb}", flush=True)
    return rows


def latency(cfg, p, model: str, gain: np.ndarray) -> list[dict]:
    rows = []
    G = wiki(PRE0, 1, PREAMBLE, bos=True)
    cG = run(cfg, p, G)

    def med(fn, n=5):
        fn()
        ts = []
        for _ in range(n):
            t = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t)
        return 1e3 * float(np.median(ts))

    docs = wiki(DOC0, 16, LD)
    segs = [segment(cfg, p, docs[i:i + 1], cG)[0] for i in range(16)]
    blob = C.pack(segs[0], gain, theta=3e-3)
    t_unpack = med(lambda: mx.eval(C.unpack(blob).arrays()), 3)
    dense = sum(a.size * 4 for a in segs[0].arrays())
    for n in (1, 4, 16):
        ids = docs[:n].reshape(1, -1)
        t_pre = med(lambda: run(cfg, p, ids, cG), 3)
        t_app = med(lambda: chain(cfg, p, cG, segs[:n]))
        rows.append({"model": model, "docs": n, "tokens": n * LD, "prefill_ms": t_pre, "append_ms": t_app, "speedup": t_pre / t_app,
                     "unpack_ms_per_doc": t_unpack, "speedup_from_disk": t_pre / (t_app + n * t_unpack),
                     "segment_mb_dense": dense / 1e6, "segment_mb_packed": len(blob) / 1e6})
        print(f"[{model} / latency] {n:2d} documents ({n * LD} tokens): prefill {t_pre:.0f} ms, append {t_app:.1f} ms ({t_pre / t_app:.0f}x); "
              f"from packed segments ({len(blob) / 1e6:.2f} MB each, {t_unpack:.0f} ms to unpack) {t_pre / (t_app + n * t_unpack):.1f}x", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["siso-1.5b"])
    ap.add_argument("--parts", nargs="+", default=["decay", "quality", "latency"])
    ap.add_argument("--scenarios", nargs="+", default=["wiki2", "wiki4", "wiki8", "code", "code-after-wiki"])
    ap.add_argument("--contexts", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("results/compose"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    mx.set_cache_limit(1 << 30)
    for model in args.models:
        cfg, p = M.load_model(f"weights/{model}-mlx", prec=PREC)
        gain = model_gain(cfg, p, model, Path("results"))
        res = {"meta": {"model": model, "prec": PREC.name, "document_tokens": LD, "preamble_tokens": PREAMBLE,
                        "recall": f"tokens {PROBE}..{PROBE + SCORE} of a document after re-reading its first {PROBE}",
                        "unseen": f"{UNSEEN} tokens of new text right after the context"}}
        if "decay" in args.parts:
            print(f"[{model} / decay]")
            res["decay"] = decay_study(cfg, p)
        if "quality" in args.parts:
            NB, q = args.contexts, []
            wiki_G, wiki_other = wiki(PRE0, NB, PREAMBLE, bos=True), lambda LG: wiki(OTHER0, NB, LG, bos=True)
            for ND in (2, 4, 8):
                if f"wiki{ND}" in args.scenarios:
                    w = wiki(DOC0, NB * (ND + 1), LD).reshape(NB, ND + 1, LD)
                    q += quality(cfg, p, model, "wiki", w[:, :ND], w[:, ND, :UNSEEN + 1], gain, ND == 4, wiki_G, wiki_other)
            w = code(NB * 5, LD).reshape(NB, 5, LD)
            if "code" in args.scenarios:                      # python documents after a python preamble
                q += quality(cfg, p, model, "code", w[:, :4], w[:, 4, :UNSEEN + 1], gain, False,
                             code_pre(0, NB, PREAMBLE), lambda LG: code_pre(NB * PREAMBLE, NB, LG))
            if "code-after-wiki" in args.scenarios:           # python documents after the WikiText preamble
                q += quality(cfg, p, model, "code after a wiki preamble", w[:, :4], w[:, 4, :UNSEEN + 1], gain, False, wiki_G, wiki_other)
            res["quality"] = q
            write_csv(args.out / f"{model}.csv", [{k: v for k, v in r.items() if k != "recall_nll_per_doc"} for r in q])
        if "latency" in args.parts:
            res["latency"] = latency(cfg, p, model, gain)
        write_json(args.out / f"{model}.json", res)


if __name__ == "__main__":
    main()
