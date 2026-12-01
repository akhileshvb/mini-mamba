"""Greedy self-speculative decoding (batch 1). A cheap draft of the same model (e.g. its quantized
weights) proposes k tokens; the target scores all of them in one chunked forward and keeps the
longest prefix it agrees with plus its own next token, so the output is the target's greedy output.

A recurrent state cannot be un-stepped, so after a rejection the target's state is rolled back to
the last accepted token. `rollback`:
  "rebuild":   the verify pass keeps each layer's per-token scan inputs (M.Scan) and the state at the
               accepted token is rebuilt from them (M.state_at; no Linear layers).
  "states":    the state at every verified token is materialized, then one is picked.
  "recompute": the target reruns the accepted tokens from the pre-round state.
`sync`: hand the target's state to the draft every round (the states have the same shapes);
otherwise the draft keeps its own state and rolls back to its cache after the last accepted token.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import mlx.core as mx
import numpy as np

from mamba3 import model as M

ROLLBACKS = ("rebuild", "states", "recompute")


def _flat(cache: M.Cache) -> list[mx.array]:
    return [a for st in cache for a in st.arrays()]


def _unflat(arrays) -> M.Cache:
    nf = len(M.STATE_FIELDS)
    return tuple(M.LayerState(*arrays[i:i + nf]) for i in range(0, len(arrays), nf))


def compile_forward(cfg, p, prec, scan: bool):
    """Compiled chunked forward of n >= 2 tokens from a cache:
    fn(ids (1, n), cache) -> (logits (1, n, V), cache, [Scan per layer] | None)."""
    prefixes = [f"backbone.layers.{i}.mixer" for i in range(cfg.n_layer)]
    n_cache, n_scan = len(M.STATE_FIELDS) * cfg.n_layer, len(M.Scan._fields)

    def f(ids, *arrays):
        scans = {} if scan else None
        _, lg, cache = M.forward_chunked(cfg, p, ids, _unflat(arrays), prec, logits=True, layer_eval=False, scan=scans)
        scan_out = [a for pre in prefixes for a in scans[pre]] if scan else []
        return (lg, *_flat(cache), *scan_out)
    compiled = mx.compile(f)

    def fn(ids, cache):
        lg, *out = compiled(ids, *_flat(cache))
        scans = [M.Scan(*out[n_cache + n_scan * i:n_cache + n_scan * (i + 1)]) for i in range(cfg.n_layer)] if scan else None
        return lg, _unflat(out[:n_cache]), scans
    return fn


def cache_at(scans: list[M.Scan], j: int, prec) -> M.Cache:
    """The cache after token j of a scanned forward."""
    return tuple(M.write_state(f"backbone.layers.{i}.mixer", M.state_at(sc, j), prec, None) for i, sc in enumerate(scans))


def to_draft_basis(p_draft: dict, cache: M.Cache) -> M.Cache:
    """The target's cache in the draft's basis: a SISO draft with a per-head x Hadamard Hm
    (mamba3/quant.py:x_rotate) keeps x, and so ssm and v, rotated along headdim."""
    out = []
    for i, st in enumerate(cache):
        Hm, rotated = M.x_rotation(p_draft, f"backbone.layers.{i}.mixer")
        out.append(M.LayerState(st.angle, Hm.T @ st.ssm, st.k, st.v @ Hm) if rotated else st)
    return tuple(out)


@dataclass
class Result:
    tokens: np.ndarray
    seconds: float                      # decoding only (after the prompt prefill)
    accepted: list[int] = field(default_factory=list)   # accepted draft tokens per round
    k: int = 0
    decode_peak_gb: float | None = None  # peak MLX memory while decoding (measure_peak=True)

    @property
    def ms_per_token(self) -> float:
        return 1e3 * self.seconds / len(self.tokens)

    @property
    def acceptance(self) -> float:
        return sum(self.accepted) / (self.k * len(self.accepted))

    @property
    def tokens_per_round(self) -> float:
        return 1 + sum(self.accepted) / len(self.accepted)


class SpecDecoder:
    """Target and draft share cfg (the draft is the same model with other weights)."""

    def __init__(self, cfg, target: dict, draft: dict, prec=M.NATIVE_BF16, rollback: str = "rebuild", sync: bool = True):
        assert rollback in ROLLBACKS
        self.cfg, self.target, self.draft, self.prec, self.rollback, self.sync = cfg, target, draft, prec, rollback, sync
        self.target_step = M.compile_step(cfg, target, prec)
        self.draft_step = M.compile_step(cfg, draft, prec)
        self.verify = compile_forward(cfg, target, prec, scan=rollback != "recompute")
        self.forward = compile_forward(cfg, target, prec, scan=False)

    def prefill(self, p: dict, prompt: np.ndarray):
        _, lg, cache = M.forward_chunked(self.cfg, p, mx.array(prompt)[None], prec=self.prec, logits="last")
        tok = mx.argmax(lg[:, -1], axis=-1)
        mx.eval(tok, _flat(cache))
        return cache, tok

    def warmup(self, prompt: np.ndarray, k: int) -> None:
        """Compile every shape a timed run can hit."""
        cache, tok = self.prefill(self.target, prompt)
        for n in range(2, k + 2):
            mx.eval(self.forward(mx.repeat(tok, n)[None], cache)[0])
        mx.eval(self.verify(mx.repeat(tok, k + 1)[None], cache)[0])
        mx.eval(self.target_step(tok, cache)[1], self.draft_step(tok, cache)[1])

    def greedy(self, prompt: np.ndarray, n_new: int, measure_peak: bool = False) -> Result:
        """Target-only greedy decoding with the compiled step, pipelined as mamba3/generate.py (the baseline).
        measure_peak: reset MLX's peak memory after the prefill and report the decode peak."""
        cache, tok = self.prefill(self.target, prompt)
        if measure_peak:
            mx.reset_peak_memory()
        out, t0 = [], time.perf_counter()
        for _ in range(n_new - 1):
            _, lg, cache = self.target_step(tok, cache)
            nxt = mx.argmax(lg, axis=-1)
            mx.async_eval(nxt, _flat(cache))
            out.append(tok.item())          # the host reads token t while step t + 1 runs
            tok = nxt
        out.append(tok.item())
        return Result(np.array(out), time.perf_counter() - t0,
                      decode_peak_gb=mx.get_peak_memory() / 1e9 if measure_peak else None)

    def generate(self, prompt: np.ndarray, n_new: int, k: int, measure_peak: bool = False) -> Result:
        cache, tok = self.prefill(self.target, prompt)
        dcache = to_draft_basis(self.draft, cache) if self.sync else self.prefill(self.draft, prompt)[0]
        if measure_peak:
            mx.reset_peak_memory()
        out, accepted, t0 = [tok.item()], [], time.perf_counter()
        while len(out) < n_new:
            drafts, dcaches, t = [], [], tok
            for _ in range(k):
                _, lg, dcache = self.draft_step(t, dcache)
                t = mx.argmax(lg, axis=-1)
                drafts.append(t)
                dcaches.append(dcache)
            ids = mx.concatenate([tok, *drafts])[None]
            lg, vcache, scans = self.verify(ids, cache)
            g = mx.argmax(lg[0], axis=-1)
            mx.eval(g, ids)
            g, d = np.array(g), np.array(ids[0, 1:])
            a = int(np.argmin(np.append(d == g[:k], False)))      # first disagreement
            out += [*d[:a], g[a]]
            accepted.append(a)
            cache = self._rollback(cache, vcache, scans, ids, a, k)
            if self.sync:
                dcache = to_draft_basis(self.draft, cache)
            else:
                dcache = dcaches[a] if a < k else self.draft_step(drafts[-1], dcaches[-1])[2]
            tok = mx.array(g[a:a + 1])
        mx.eval(_flat(cache))
        return Result(np.array(out[:n_new]), time.perf_counter() - t0, accepted, k,
                      mx.get_peak_memory() / 1e9 if measure_peak else None)

    def _rollback(self, cache, vcache, scans, ids, a: int, k: int):
        """The target's cache after ids[0, :a + 1] (vcache is the cache after all k + 1)."""
        if self.rollback == "states":
            states = [cache_at(scans, j, self.prec) for j in range(k + 1)]
            mx.eval([_flat(s) for s in states])
            return states[a]
        if a == k:
            return vcache
        if self.rollback == "rebuild":
            return cache_at(scans, a, self.prec)
        if a == 0:
            return self.target_step(ids[0, :1], cache)[2]
        return self.forward(ids[:, :a + 1], cache)[1]
