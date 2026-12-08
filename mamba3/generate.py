"""Greedy generation with a pipelined decode loop (`generate`), and the streamed single-sequence
baseline the speculative-decoding evaluations time against (`greedy_stream`).

On Apple silicon the CPU and GPU share memory, so there is no host-device copy to remove: the cache
stays in the same buffers for the whole generation and only the token ids are read on the CPU. What
the CPU still costs is graph construction and dispatch per step. The pipelined loop hides it: it
queues step t+1 (built on the lazy token of step t) with mx.async_eval before blocking on token t,
so the GPU never waits for Python (the pattern of mlx-lm's generate_step). Same ops, same tokens.
"""

from __future__ import annotations

import time

import mlx.core as mx
import numpy as np

from mamba3 import model as M
from mamba3.multistep import refined_argmax


def generate(cfg, p, prompt_ids, n_new: int, prec=M.NATIVE_BF16, pipelined: bool = True,
             compiled: bool = True, timing: bool = False):
    """prompt_ids: (B, L) ints. Returns (B, n_new) greedy tokens (the first is the prompt's argmax);
    with timing=True also {"prefill_ms", "decode_ms_per_token"} (decode: the n_new - 1 steps)."""
    t0 = time.perf_counter()
    _, lg, cache = M.forward_chunked(cfg, p, mx.array(prompt_ids), prec=prec, logits="last")
    step = M.compile_step(cfg, p, prec) if compiled else (lambda t, c: M.step(cfg, p, t, c, prec))
    tok = mx.argmax(lg[:, -1], axis=-1)
    mx.eval(tok, [st.arrays() for st in cache])
    t1 = time.perf_counter()
    out = []
    if pipelined:
        for i in range(n_new):
            if i < n_new - 1:
                _, lg, cache = step(tok, cache)
                nxt = mx.argmax(lg, axis=-1)
                mx.async_eval(nxt, [st.arrays() for st in cache])
            out.append(np.array(tok))     # blocks on token i while step i + 1 is already queued
            if i < n_new - 1:
                tok = nxt
    else:
        for i in range(n_new):
            out.append(np.array(tok))
            if i < n_new - 1:
                _, lg, cache = step(tok, cache)
                tok = mx.argmax(lg, axis=-1)
                mx.eval(tok, [st.arrays() for st in cache])
    t2 = time.perf_counter()
    toks = np.stack(out, axis=1)
    if not timing:
        return toks
    return toks, {"prefill_ms": (t1 - t0) * 1e3, "decode_ms_per_token": (t2 - t1) * 1e3 / max(n_new - 1, 1)}


def greedy_stream(cfg, p, prompt: np.ndarray, n_new: int, on_tokens, cert=None,
                  prec: M.Precision = M.NATIVE_BF16_K) -> float:
    """The baseline: compiled fused-kernel step, pipelined (step t + 1 queued before token t is read).
    on_tokens([token]) is called per token; returns the decode seconds (after the prompt prefill).
    cert: a mamba3.certified.CertifiedHead: the step skips the lm_head and the token is the certified
    exact argmax; when a token's candidate set overflows (`ok` False, read with the token, so no
    extra sync), the step already queued with it is redone from the full lm_head's token."""
    fh, lg, cache = M.forward_chunked(cfg, p, mx.array(prompt)[None], prec=prec, logits="last")
    step = M.compile_step(cfg, p, prec, logits=cert is None)

    def queue(tok, cache):
        """Queue the step after tok; returns (its final hidden, its token, ok, its cache), all lazy."""
        fh, lg, cache = step(tok, cache)
        nxt, ok = (refined_argmax(p, fh, lg), None) if cert is None else cert(fh)[:2]
        mx.async_eval(nxt, ok, [st.arrays() for st in cache])
        return fh, nxt, ok, cache

    tok, ok, fh_tok = refined_argmax(p, fh[:, -1], lg[:, -1]), None, None
    mx.eval(tok, [st.arrays() for st in cache])
    t0 = time.perf_counter()
    for i in range(n_new):
        last = i == n_new - 1
        if not last:
            queued = queue(tok, cache)
        if ok is not None and not ok.item():           # rare: redo with the full lm_head's token
            tok = refined_argmax(p, fh_tok, M._lin(fh_tok, p["lm_head.weight"], prec))
            if not last:
                queued = queue(tok, cache)
        on_tokens([tok.item()])
        if not last:
            fh_tok, tok, ok, cache = queued
    return time.perf_counter() - t0
