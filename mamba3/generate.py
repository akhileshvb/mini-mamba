"""Greedy generation with a pipelined decode loop.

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
