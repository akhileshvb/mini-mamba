"""Greedy self-speculative decoding (batch 1). Cheap draft of the same model (e.g. its quantized weights)
proposes k tokens; target scores them in one chunked forward and keeps the longest agreeing prefix plus
its own next token, so output is the target's greedy output.

Recurrent state can't be un-stepped, so after a rejection the target rolls back to the last accepted
token. `rollback`:
  "rebuild":   verify keeps each layer's per-token scan inputs (M.Scan); state at accepted token rebuilt
               from them (M.state_at; no Linear layers).
  "states":    state at every verified token materialized, then one picked.
  "recompute": target reruns accepted tokens from pre-round state.
`sync`: hand target's state to draft every round (same shapes); else draft keeps its own state and rolls
back to its cache after the last accepted token.

HybridSpecDecoder (the fast one): separate small draft model (187M of same family) plus n-gram lookup
(`ngram_draft`), verified by fused multi-token decode (multistep.py), optionally with certified lm_head
(certified.py). `read` / `Context` continue already-read text; `stop` ends at an end-of-text token.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import mlx.core as mx
import numpy as np

from mamba3 import model as M
from mamba3 import multistep as MS
from mamba3 import quant as Q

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
    """Cache after token j of a scanned forward."""
    return tuple(M.write_state(f"backbone.layers.{i}.mixer", M.state_at(sc, j), prec, None) for i, sc in enumerate(scans))


def to_draft_basis(p_draft: dict, cache: M.Cache) -> M.Cache:
    """Target's cache in draft's basis: SISO draft with per-head x Hadamard Hm (quant.py:x_rotate)
    keeps x, hence ssm and v, rotated along headdim."""
    out = []
    for i, st in enumerate(cache):
        Hm, rotated = M.x_rotation(p_draft, f"backbone.layers.{i}.mixer")
        out.append(M.LayerState(st.angle, Hm.T @ st.ssm, st.k, st.v @ Hm) if rotated else st)
    return tuple(out)


@dataclass
class Context:
    """Text already read by a HybridSpecDecoder: both models' states and tokens (for n-gram lookup)."""
    cache: M.Cache
    draft_cache: M.Cache
    tokens: list[int]


@dataclass
class Result:
    tokens: np.ndarray
    seconds: float                      # decoding only (after prefill)
    accepted: list[int] = field(default_factory=list)   # accepted draft tokens per round
    k: int = 0                          # draft tokens per round (SpecDecoder)
    drafted: list[int] | None = None    # draft tokens per round, when it varies (HybridSpecDecoder)
    decode_peak_gb: float | None = None  # peak MLX memory while decoding (measure_peak=True)

    @property
    def acceptance(self) -> float:
        proposed = sum(self.drafted) if self.drafted is not None else self.k * len(self.accepted)
        return sum(self.accepted) / proposed

    @property
    def tokens_per_round(self) -> float:
        return 1 + sum(self.accepted) / len(self.accepted)


class SpecDecoder:
    """Draft is the target with other weights (draft_cfg None: same cfg, state synced from target's)
    or a smaller model with same vocabulary (draft_cfg given: own state, sync=False)."""

    def __init__(self, cfg, target: dict, draft: dict, prec=M.NATIVE_BF16, rollback: str = "rebuild", sync: bool = True,
                 draft_cfg=None):
        assert rollback in ROLLBACKS
        assert draft_cfg is None or not sync, "a draft of another shape cannot take the target's state"
        self.cfg, self.target, self.draft, self.prec, self.rollback, self.sync = cfg, target, draft, prec, rollback, sync
        self.dcfg = draft_cfg or cfg
        self.target_step = M.compile_step(cfg, target, prec)
        self.draft_step = M.compile_step(self.dcfg, draft, prec)
        self.verify = compile_forward(cfg, target, prec, scan=rollback != "recompute")
        self.forward = compile_forward(cfg, target, prec, scan=False)

    def prefill(self, p: dict, prompt: np.ndarray, cfg=None):
        _, lg, cache = M.forward_chunked(cfg or self.cfg, p, mx.array(prompt)[None], prec=self.prec, logits="last")
        tok = mx.argmax(lg[:, -1], axis=-1)
        mx.eval(tok, _flat(cache))
        return cache, tok

    def warmup(self, prompt: np.ndarray, k: int) -> None:
        """Compile every shape a timed run can hit."""
        cache, tok = self.prefill(self.target, prompt)
        for n in range(2, k + 2):
            mx.eval(self.forward(mx.repeat(tok, n)[None], cache)[0])
        mx.eval(self.verify(mx.repeat(tok, k + 1)[None], cache)[0])
        dcache = self.prefill(self.draft, prompt, self.dcfg)[0]
        mx.eval(self.target_step(tok, cache)[1], self.draft_step(tok, dcache)[1])

    def greedy(self, prompt: np.ndarray, n_new: int, measure_peak: bool = False) -> Result:
        """Baseline: target-only greedy with compiled step, pipelined as in generate.py.
        measure_peak: reset MLX peak memory after prefill and report decode peak."""
        cache, tok = self.prefill(self.target, prompt)
        if measure_peak:
            mx.reset_peak_memory()
        out, t0 = [], time.perf_counter()
        for _ in range(n_new - 1):
            _, lg, cache = self.target_step(tok, cache)
            nxt = mx.argmax(lg, axis=-1)
            mx.async_eval(nxt, _flat(cache))
            out.append(tok.item())          # host reads token t while step t + 1 runs
            tok = nxt
        out.append(tok.item())
        return Result(np.array(out), time.perf_counter() - t0,
                      decode_peak_gb=mx.get_peak_memory() / 1e9 if measure_peak else None)

    def generate(self, prompt: np.ndarray, n_new: int, k: int, measure_peak: bool = False) -> Result:
        cache, tok = self.prefill(self.target, prompt)
        dcache = to_draft_basis(self.draft, cache) if self.sync else self.prefill(self.draft, prompt, self.dcfg)[0]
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
                      decode_peak_gb=mx.get_peak_memory() / 1e9 if measure_peak else None)

    def _rollback(self, cache, vcache, scans, ids, a: int, k: int):
        """Target's cache after ids[0, :a + 1] (vcache: after all k + 1)."""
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


def ngram_draft(ctx: list[int], max_len: int, ngram_max: int = 4, ngram_min: int = 2) -> list[int]:
    """Prompt lookup: tokens after the most recent earlier occurrence of ctx's last n tokens (longest
    n first). Empty if nothing matches."""
    a = np.asarray(ctx)
    for n in range(ngram_max, ngram_min - 1, -1):
        if len(a) <= n:
            continue
        tail = a[-n:]
        win = np.lib.stride_tricks.sliding_window_view(a[:-1], n)          # starts 0 .. len - n - 1
        hits = np.flatnonzero((win == tail).all(axis=1))
        if len(hits):
            s = hits[-1] + n
            return a[s:s + max_len].tolist()
    return []


class LoopGuard:
    """Stops greedy decoding at a loop: fed the growing output, reports first token completing an n-token
    span already earlier in the output."""

    def __init__(self, n: int):
        self.n, self.tokens, self.seen = n, [], set()

    def feed(self, new) -> int | None:
        """Append `new`; returns index in `new` of token completing a repeat (later ones not appended),
        or None."""
        for i, t in enumerate(new):
            self.tokens.append(int(t))
            if len(self.tokens) >= self.n:
                span = tuple(self.tokens[-self.n:])
                if span in self.seen:
                    return i
                self.seen.add(span)
        return None


def prepare_draft(draft: dict) -> tuple[dict, mx.array]:
    """Draft for HybridSpecDecoder: 8-bit weights, 4-bit lm_head (largest matrix, read every draft
    step), bf16 lm_head rows for exact top-8 rescoring. Returns (draft params, draft_rows)."""
    return Q.quantize_params(draft, bits=8, lm_head_bits=4), draft["backbone.embedding.weight"]


class HybridSpecDecoder:
    """Greedy speculative decoding with a separate small draft model (same vocabulary, own state).
    Each round proposes by n-gram lookup if the last few tokens occurred earlier in context or output,
    else k_max draft-model tokens. Target verifies all in one pass (weights read once) and keeps the
    longest agreeing prefix plus its own token: target's greedy output, up to bf16 near-ties between
    verify and step logits. Draft runs behind: tokens it didn't draft are fed in one chunk with its
    next step.
    """

    def __init__(self, cfg, target: dict, draft_cfg, draft: dict, prec=M.NATIVE_BF16_K, k_max: int = 3,
                 ngram: bool = True, k_ngram: int = 10, ngram_min: int = 3, multistep: bool = True,
                 refine: bool = False, cert=None, draft_rows: mx.array | None = None):
        self.cfg, self.dcfg, self.target, self.draft, self.prec = cfg, draft_cfg, target, draft, prec
        self.k_max, self.ngram, self.k_ngram, self.ngram_min = k_max, ngram, k_ngram, ngram_min
        if not multistep and (refine or cert is not None):
            raise ValueError("refine and cert need the multistep verify (they read its final hidden states)")
        self.multistep = multistep      # verify with multistep.py (fused T-token decode) vs chunked
        self.refine = refine            # settle bf16 near-ties in fp32 (multistep.refined_argmax)
        self.cert = cert                # certified.CertifiedHead: verify skips lm_head
        self.max_len = max(k_max, k_ngram) + 1   # longest verify (token + drafts): shapes compiled in warmup
        # draft_rows: draft's bf16 lm_head rows (V, D). With low-bit draft lm_head, draft token is its top-8
        # rescored exactly against these rows, recovering full-precision draft's choices.
        self.draft_rows = draft_rows
        self.target_step = M.compile_step(cfg, target, prec)
        self.draft_step = M.compile_step(draft_cfg, draft, prec)
        if multistep:
            self.verify = MS.compile_verify(cfg, target, prec, logits=self.cert is None)
            self.rollback_fn = MS.compile_rollback(cfg, target, prec)
            self._draft_verify = MS.compile_verify(draft_cfg, draft, prec)
            self.draft_fwd = lambda ids, c: self._draft_verify(ids, c)[:2]
        else:
            self.verify = compile_forward(cfg, target, prec, scan=True)
            self.draft_fwd = compile_forward(draft_cfg, draft, prec, scan=False)

    def _draft_fwd_hidden(self, ids, dcache):
        """Draft over ids (1, T): (logits, cache after ids, final hidden states)."""
        lg, cache, saved = self._draft_verify(ids, dcache)
        return lg, cache, saved[-1]

    def _prefill(self, cfg, p, prompt, cache=None, refine: bool = False):
        fh, lg, cache = M.forward_chunked(cfg, p, mx.array(prompt)[None], cache=cache, prec=self.prec, logits="last")
        tok = MS.refined_argmax(p, fh[:, -1], lg[:, -1]) if refine else mx.argmax(lg[:, -1], axis=-1)
        mx.eval(tok, _flat(cache))
        return cache, tok

    def _read_both(self, ids, context: Context | None):
        """Both models read ids after `context`. Returns (target cache, draft cache, target's next
        token, all tokens read so far)."""
        cache, tok = self._prefill(self.cfg, self.target, ids, context.cache if context else None, self.refine)
        dcache, _ = self._prefill(self.dcfg, self.draft, ids, context.draft_cache if context else None)
        return cache, dcache, tok, (context.tokens if context else []) + list(map(int, ids))

    def warmup(self, prompt: np.ndarray) -> None:
        cache, tok = self._prefill(self.cfg, self.target, prompt)
        dcache, _ = self._prefill(self.dcfg, self.draft, prompt)
        for n in range(2, self.max_len + 1):
            ids = mx.repeat(tok, n)[None]
            lg, c, saved = self.verify(ids, cache)
            mx.eval(lg, _flat(c), [list(s) if isinstance(s, tuple) else s for s in saved])
            mx.eval(self.draft_fwd(ids, dcache)[0])
            if self.multistep:
                mx.eval(_flat(self.rollback_fn(saved, cache, n - 1)))
        mx.eval(self.target_step(tok, cache)[1], self.draft_step(tok, dcache)[1])

    def _catch_up(self, dcache, pend: list[int]):
        """Feed draft the tokens it hasn't seen (all but last, which its next step takes)."""
        if len(pend) == 1:
            return self.draft_step(mx.array(pend), dcache)[2]
        if len(pend) <= self.max_len:                           # shapes compiled in warmup
            return self.draft_fwd(mx.array(pend)[None], dcache)[1]
        return M.forward_chunked(self.dcfg, self.draft, mx.array(pend)[None], dcache, self.prec, logits=False,
                                 layer_eval=False)[2]

    def _dpick(self, fh, lg):
        """Draft's next token from final hidden fh (1, D) and logits lg (1, V). With draft_rows, its
        top 8 under low-bit head are rescored exactly (4-bit error rarely pushes true top token lower)."""
        if self.draft_rows is None:
            return mx.argmax(lg, axis=-1)
        return MS.refined_argmax(self.draft, fh, lg, top=8, weight=self.draft_rows)

    def _model_draft(self, tok, dcache, pend: list[int] | None = None):
        """k_max draft tokens after `tok`. Returns (drafts, dcaches), dcaches[i] having consumed tok,
        d_1 .. d_i. Unseen tokens (pend) go into first step as one multi-token forward (~cost of one
        step, weight-bound) instead of a catch-up step. Each step queued before previous token is read."""
        if pend and self.multistep and len(pend) < self.max_len:
            lg, dcache, fh = self._draft_fwd_hidden(mx.concatenate([mx.array(pend), tok])[None], dcache)
            lg, fh = lg[0, -1:], fh[0, -1:]
        else:
            if pend:
                dcache = self._catch_up(dcache, pend)
            fh, lg, dcache = self.draft_step(tok, dcache)
        nxt = self._dpick(fh, lg)
        mx.async_eval(nxt)
        drafts, dcaches = [], [dcache]
        for i in range(self.k_max):
            drafts.append(nxt)
            if i + 1 < self.k_max:
                fh, lg, dcache = self.draft_step(nxt, dcache)
                nxt = self._dpick(fh, lg)
                mx.async_eval(nxt)
                dcaches.append(dcache)
        return drafts, dcaches

    def read(self, ids: np.ndarray, context: Context | None = None) -> Context:
        """Read tokens into both models' states (on top of `context`), without generating."""
        cache, dcache, _, tokens = self._read_both(ids, context)
        return Context(cache, dcache, tokens)

    def generate(self, prompt: np.ndarray, n_new: int, on_tokens=None, context: Context | None = None,
                 stop: tuple[int, ...] = (), loop_stop: int = 0) -> Result:
        """Greedy-decode n_new tokens after `prompt`.

        on_tokens(tokens, source) streams output; source is "target" (target's own token), "ngram" or
        "draft" (accepted draft tokens). context: states after already-read text (see `read`); prompt
        continues it and n-gram lookup searches it. Ends after n_new tokens, at first token in `stop`
        (kept), or with loop_stop > 0 at first token completing a loop_stop-token span already in output
        (LoopGuard; kept)."""
        cache, dcache, tok, history = self._read_both(prompt, context)
        out, accepted, drafted_per_round, t0 = [tok.item()], [], [], time.perf_counter()
        guard = LoopGuard(loop_stop) if loop_stop else None
        if guard:
            guard.feed(out)
        self.stats = {"ngram_rounds": 0, "model_rounds": 0, "cert_fallback": 0}   # read by the evals
        if on_tokens:
            on_tokens(out[:], "target")
        pend: list[int] = []                     # tokens before `tok` draft hasn't consumed yet
        while len(out) < n_new and out[-1] not in stop:
            # 1. propose: copy from history if last tokens occurred before, else ask draft
            copy = ngram_draft(history + out, min(self.k_ngram, n_new - len(out)), ngram_min=self.ngram_min) \
                if self.ngram else []
            if copy:
                drafts, dcaches, source = [mx.array([x]) for x in copy], None, "ngram"
            else:
                drafts, dcaches = self._model_draft(tok, dcache, pend)
                pend, source = [], "draft"
            self.stats[f"{'ngram' if copy else 'model'}_rounds"] += 1

            # 2. verify: target's greedy token after tok and each draft, in one pass
            ids = mx.concatenate([tok, *drafts])[None]
            vcache, saved, greedy = self._verify(ids, cache)
            drafted = np.array(ids[0, 1:])
            a = int(np.argmin(np.append(drafted == greedy[:len(drafts)], False)))   # drafts accepted
            new = [*drafted[:a].tolist(), int(greedy[a])]
            hit = next((i for i, t in enumerate(new) if t in stop), None)
            if hit is not None:                  # keep the stop token, drop what follows
                new, a = new[:hit + 1], min(a, hit + 1)
            new = new[:n_new - len(out)]         # last round may verify past n_new
            a = min(a, len(new))
            if guard and (loop := guard.feed(new)) is not None:
                hit, new, a = loop, new[:loop + 1], min(a, loop + 1)
            out += new
            accepted.append(a)
            drafted_per_round.append(len(drafts))
            if on_tokens:
                on_tokens(new[:a], source)
                on_tokens(new[a:], "target")
            if hit is not None or len(out) >= n_new:
                break

            # 3. advance both states to just before target's token
            cache = vcache if a == len(drafts) else self._rolled_back(saved, cache, a)
            behind = [int(np.array(tok)[0]), *drafted[:a].tolist()]     # tokens now before greedy[a]
            if dcaches is None:
                pend = pend + behind
            elif a < len(dcaches):
                dcache = dcaches[a]                                     # consumed tok, d_1 .. d_a
            else:
                dcache, pend = dcaches[-1], behind[len(dcaches):]
            tok = mx.array([int(greedy[a])])
        mx.eval(_flat(cache))
        return Result(np.array(out), time.perf_counter() - t0, accepted, self.k_max, drafted_per_round)

    def _verify(self, ids, cache):
        """Target over ids (1, T). Returns (cache after all ids, rollback data, greedy token after each
        position (T,))."""
        lg, vcache, saved = self.verify(ids, cache)
        fh = saved[-1][0] if self.multistep else None      # final hidden states (multistep verify)
        if self.cert is not None:
            greedy, ok, _ = self.cert(fh)
            mx.eval(greedy, ok, ids)
            if not bool(np.all(np.array(ok))):  # rare: candidate set overflowed; use full lm_head
                self.stats["cert_fallback"] += 1
                greedy = MS.refined_argmax(self.target, fh, M._lin(fh, self.target["lm_head.weight"], self.prec))
        elif self.refine:
            greedy = MS.refined_argmax(self.target, fh, lg[0])
        else:
            greedy = mx.argmax(lg[0], axis=-1)
        mx.eval(greedy, ids)
        return vcache, saved, np.array(greedy)

    def _rolled_back(self, saved, cache, a: int):
        """Target's state after tok and first a drafts (verify consumed all)."""
        if self.multistep:
            return self.rollback_fn(saved, cache, a + 1)
        return cache_at(saved, a, self.prec)
