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
    """The draft is the target with other weights (draft_cfg None: same cfg, so its state can be
    synced from the target's) or a smaller model with the same vocabulary (draft_cfg given: it keeps
    its own state, sync=False)."""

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

    def greedy(self, prompt: np.ndarray, n_new: int) -> Result:
        """Target-only greedy decoding with the compiled step, pipelined as mamba3/generate.py (the baseline)."""
        cache, tok = self.prefill(self.target, prompt)
        out, t0 = [], time.perf_counter()
        for _ in range(n_new - 1):
            _, lg, cache = self.target_step(tok, cache)
            nxt = mx.argmax(lg, axis=-1)
            mx.async_eval(nxt, _flat(cache))
            out.append(tok.item())          # the host reads token t while step t + 1 runs
            tok = nxt
        out.append(tok.item())
        return Result(np.array(out), time.perf_counter() - t0)

    def generate(self, prompt: np.ndarray, n_new: int, k: int) -> Result:
        cache, tok = self.prefill(self.target, prompt)
        dcache = to_draft_basis(self.draft, cache) if self.sync else self.prefill(self.draft, prompt, self.dcfg)[0]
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
        return Result(np.array(out[:n_new]), time.perf_counter() - t0, accepted, k)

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


def ngram_draft(ctx: list[int], max_len: int, ngram_max: int = 4, ngram_min: int = 2) -> list[int]:
    """Prompt-lookup drafting: the tokens that followed the most recent earlier occurrence of the
    context's last n tokens (longest n first). Free: no model runs. Empty if nothing matches."""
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


class HybridSpecDecoder:
    """Greedy speculative decoding with a separate small draft model (same vocabulary, its own state)
    and two cheap ways to spend fewer draft steps per accepted token:

      ngram:  prompt lookup first. If the last few tokens occurred earlier in the prompt or output, the
              tokens after that occurrence are the draft, at no model cost (repeats, quotes, code).
      adaptive: otherwise the draft model proposes up to k_max tokens and stops after the first token
              whose draft probability is below `tau` (pipelined: step i + 1 is queued before p_i is read).

    The verify pass costs almost the same for 2 or 13 tokens (it reads the weights once), so long
    drafts are worth it when they are likely right, and drafting is what to save on. The output is
    the target's greedy output (as SpecDecoder; up to bf16 near-ties between verify and step logits).
    The draft runs behind: tokens it did not draft itself are fed to it in one chunk before it drafts.
    """

    def __init__(self, cfg, target: dict, draft_cfg, draft: dict, prec=M.NATIVE_BF16_K, k_max: int = 3,
                 tau: float = 0.4, ngram: bool = True, adaptive: bool = False, k_ngram: int = 10,
                 multistep: bool = True, ngram_min: int = 3, refine: bool = False, cert=None,
                 pearl: bool = False, draft_rows: mx.array | None = None):
        self.cfg, self.dcfg, self.target, self.draft, self.prec = cfg, draft_cfg, target, draft, prec
        self.k_max, self.tau, self.ngram, self.adaptive, self.k_ngram = k_max, tau, ngram, adaptive, k_ngram
        self.ngram_min = ngram_min
        self.refine = refine and multistep    # settle bf16 near-ties in fp32 (multistep.refined_argmax)
        self.multistep = multistep      # verify with mamba3/multistep.py (fused T-token decode) vs chunked
        self.cert = cert if multistep else None   # mamba3.certified.CertifiedHead: verify skips the lm_head
        # PEARL-style post-verify drafting: while the target verifies a model round that follows a fully
        # accepted one, a second GPU stream drafts the next round, assuming every draft is accepted and the
        # target's bonus token equals the draft's next guess; used only if both hold.
        self.pearl = pearl and not adaptive
        # draft_rows: the draft's bf16 lm_head rows (V, D). With a low-bit draft lm_head (cheaper to read),
        # the draft's token is its top-8 under that head rescored exactly against these rows, which gives
        # back the full-precision draft's choices (top-1 agreement with the target unchanged).
        self.draft_rows = draft_rows
        self.side = mx.new_stream(mx.gpu) if self.pearl else None
        self.target_step = M.compile_step(cfg, target, prec)
        self.draft_step = M.compile_step(draft_cfg, draft, prec)
        if multistep:
            from mamba3 import multistep as MS
            self._ms = MS
            self.verify = MS.compile_verify(cfg, target, prec, logits=self.cert is None)
            self.rollback = MS.compile_rollback(cfg, target, prec)
            draft_verify = MS.compile_verify(draft_cfg, draft, prec)
            self.draft_fwd = lambda ids, c: draft_verify(ids, c)[:2]
            self.draft_fwd_h = lambda ids, c: (lambda o: (o[0], o[1], o[2][-1]))(draft_verify(ids, c))
        else:
            self.verify = compile_forward(cfg, target, prec, scan=True)
            self.draft_fwd = compile_forward(draft_cfg, draft, prec, scan=False)

    def _prefill(self, cfg, p, prompt):
        fh, lg, cache = M.forward_chunked(cfg, p, mx.array(prompt)[None], prec=self.prec, logits="last")
        tok = (self._ms.refined_argmax(p, fh[:, -1], lg[:, -1]) if self.refine and p is self.target
               else mx.argmax(lg[:, -1], axis=-1))
        mx.eval(tok, _flat(cache))
        return cache, tok

    def warmup(self, prompt: np.ndarray) -> None:
        cache, tok = self._prefill(self.cfg, self.target, prompt)
        dcache, _ = self._prefill(self.dcfg, self.draft, prompt)
        for n in range(2, max(self.k_max, self.k_ngram) + 2):
            ids = mx.repeat(tok, n)[None]
            lg, c, sc = self.verify(ids, cache)
            mx.eval(lg, _flat(c), [list(s) if isinstance(s, tuple) else s for s in sc])
            mx.eval(self.draft_fwd(ids, dcache)[0])
            if self.multistep:
                mx.eval(_flat(self.rollback(sc, cache, n - 1)))
        mx.eval(self.target_step(tok, cache)[1], self.draft_step(tok, dcache)[1])

    def _catch_up(self, dcache, pend: list[int]):
        """Feed the draft the tokens it has not seen (all but the last, which its next step takes)."""
        if len(pend) == 1:
            return self.draft_step(mx.array(pend), dcache)[2]
        if len(pend) <= max(self.k_max, self.k_ngram) + 1:     # shapes compiled in warmup
            return self.draft_fwd(mx.array(pend)[None], dcache)[1]
        return M.forward_chunked(self.dcfg, self.draft, mx.array(pend)[None], dcache, self.prec, logits=False,
                                 layer_eval=False)[2]

    def _dpick(self, fh, lg):
        """The draft's next token from its final hidden fh (1, D) and logits lg (1, V)."""
        if self.draft_rows is None:
            return mx.argmax(lg, axis=-1)
        cand = mx.argpartition(-lg, 7, axis=-1)[..., :8]                              # (1, 8)
        ex = (self.draft_rows[cand].astype(mx.float32) * fh.astype(mx.float32)[..., None, :]).sum(-1)
        return mx.take_along_axis(cand, mx.argmax(ex, axis=-1)[..., None], axis=-1)[..., 0]

    def _pmax(self, lg):
        return mx.softmax(lg.astype(mx.float32), axis=-1).max(axis=-1) if self.adaptive else None

    def _model_draft(self, tok, dcache, pend: list[int] | None = None):
        """Draft until k_max tokens or a token with draft probability < tau. Returns (drafts, caches
        after each draft's input, i.e. dcaches[i] has consumed tok, d_1 .. d_i). Tokens the draft has
        not seen yet (pend) go into its first step as one multi-token forward, which costs about one step
        (the matmuls are weight-bound), instead of a catch-up step before it."""
        drafts, dcaches = [], []
        t = tok
        if pend and self.multistep and len(pend) + 1 <= max(self.k_max, self.k_ngram) + 1:
            lg, dcache, fh = self.draft_fwd_h(mx.concatenate([mx.array(pend), tok])[None], dcache)
            lg, fh = lg[0, -1:], fh[0, -1:]
        else:
            if pend:
                dcache = self._catch_up(dcache, pend)
            fh, lg, dcache = self.draft_step(t, dcache)
        nxt, pmax = self._dpick(fh, lg), self._pmax(lg)
        mx.async_eval(nxt, *([pmax] if self.adaptive else []))
        dcaches.append(dcache)
        for i in range(self.k_max):
            cur, pcur = nxt, pmax
            if i + 1 < self.k_max:   # queue the next step before reading this one's probability
                fh, lg, dcache2 = self.draft_step(cur, dcache)
                nxt, pmax = self._dpick(fh, lg), self._pmax(lg)
                mx.async_eval(nxt, *([pmax] if self.adaptive else []))
            drafts.append(cur)
            if self.adaptive and pcur.item() < self.tau:
                break
            if i + 1 < self.k_max:
                dcache = dcache2
                dcaches.append(dcache)
        return drafts, dcaches

    def generate(self, prompt: np.ndarray, n_new: int, on_tokens=None) -> Result:
        """on_tokens(tokens, source) streams the output: source "target" (the target's own token),
        "ngram" or "draft" (accepted draft tokens)."""
        cache, tok = self._prefill(self.cfg, self.target, prompt)
        dcache, _ = self._prefill(self.dcfg, self.draft, prompt)
        ctx = list(map(int, prompt))
        out, accepted, t0 = [tok.item()], [], time.perf_counter()
        if on_tokens:
            on_tokens(out[:], "target")
        self.stats = {"ngram_rounds": 0, "model_rounds": 0, "ngram_accepted": 0, "model_accepted": 0, "drafted": 0,
                      "cert_fallback": 0, "pearl_tries": 0, "pearl_hits": 0}
        pend: list[int] = []
        pre, last_full = None, False          # tokens the draft has not consumed, before `tok`
        while len(out) < n_new:
            hist = ctx + out
            d = ngram_draft(hist, min(self.k_ngram, n_new - len(out)), ngram_min=self.ngram_min) if self.ngram else []
            dcaches = None
            if d:
                self.stats["ngram_rounds"] += 1
                drafts = [mx.array([x]) for x in d]
            elif pre is not None:                         # drafted during the last verify (PEARL)
                drafts, dcaches = pre
                self.stats["model_rounds"] += 1
            else:
                drafts, dcaches = self._model_draft(tok, dcache, pend)
                pend = []
                self.stats["model_rounds"] += 1
            pre = None
            k = len(drafts)
            self.stats["drafted"] += k
            ids = mx.concatenate([tok, *drafts])[None]
            lg, vcache, scans = self.verify(ids, cache)
            if self.cert is not None:
                fh = scans[-1][0]
                g, ok, _ = self.cert(fh)
            ext = None
            if self.pearl and dcaches is not None and last_full and len(dcaches) == k:
                mx.async_eval(g if self.cert is not None else lg, ids)   # the verify goes first
                with mx.stream(self.side):
                    dh, dl, c = self.draft_step(drafts[-1], dcaches[-1])
                    c_k = c                                              # consumed tok, d_1..d_k
                    guess = self._dpick(dh, dl)                          # the draft's guess for the bonus
                    t, ext_d, ext_c = guess, [], []
                    for _ in range(self.k_max):
                        dh, dl, c = self.draft_step(t, c)
                        ext_c.append(c)
                        t = self._dpick(dh, dl)
                        ext_d.append(t)
                mx.async_eval(guess, ext_d, [_flat(c) for c in ext_c])
                ext = (guess, ext_d, ext_c, c_k)
            if self.cert is not None:
                mx.eval(g, ok, ids)
                if not bool(np.all(np.array(ok))):       # rare: a candidate set overflowed
                    self.stats["cert_fallback"] += 1
                    g = self._ms.refined_argmax(self.target, fh, M._lin(fh, self.target["lm_head.weight"], self.prec))
                    mx.eval(g)
            else:
                g = self._ms.refined_argmax(self.target, scans[-1][0], lg[0]) if self.refine else mx.argmax(lg[0], axis=-1)
                mx.eval(g, ids)
            g, dd = np.array(g), np.array(ids[0, 1:])
            a = int(np.argmin(np.append(dd == g[:k], False)))
            new = [*dd[:a].tolist(), int(g[a])]
            out += new
            if on_tokens:
                on_tokens(dd[:a].tolist(), "draft" if dcaches is not None else "ngram")
                on_tokens([int(g[a])], "target")
            accepted.append(a)
            self.stats["ngram_accepted" if dcaches is None else "model_accepted"] += a
            if a == k:
                cache = vcache
            elif self.multistep:
                cache = self.rollback(scans, cache, a + 1)
            else:
                cache = cache_at(scans, a, self.prec)
            # draft bookkeeping: what the draft has consumed vs the new position
            seq = [int(np.array(tok)[0]), *dd[:a].tolist()]          # tokens now behind g[a]
            if dcaches is not None and a < len(dcaches):
                dcache = dcaches[a]                                   # consumed tok, d_1..d_a
            elif dcaches is not None:
                dcache, pend = dcaches[-1], seq[len(dcaches):]
            else:
                pend = pend + seq
            tok = mx.array([int(g[a])])
            last_full = dcaches is not None and a == k
            if ext is not None:
                self.stats["pearl_tries"] += 1
                if a == k and int(g[a]) == int(ext[0].item()):
                    self.stats["pearl_hits"] += 1
                    # next round's drafts are ready; if an n-gram round comes first instead, the draft
                    # state is "consumed everything before the bonus" (c_k), as after any round
                    pre, dcache, pend = (ext[1], ext[2]), ext[3], []
        mx.eval(_flat(cache))
        r = Result(np.array(out[:n_new]), time.perf_counter() - t0, accepted, max(self.k_max, 1))
        return r
