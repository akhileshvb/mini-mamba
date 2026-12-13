"""The two systems the demo compares, loaded once and run one at a time.

naive      siso-1.5b as a plain reference implementation: fp32 weights, every operation run one at a
           time in MLX (no custom Metal kernels, no mx.compile, no quantization), the prompt read one
           token at a time, then greedy decoding one token per forward pass.
optimized  the same model with everything this project built: fused Metal kernels, the chunked
           prefill scan, a 4-bit (GPTQ + Hadamard) target, the certified exact-argmax lm_head, and
           hybrid speculative decoding (the 187M Mamba-3 drafts, n-gram lookup copies, one fused
           multi-token verify pass accepts or rejects; mamba3/speculative.py).

Both decode greedily, so differences in the text come only from the optimized model's 4-bit
weights; `reference_nll` scores any text under the naive fp32 model, to put a number on that.

Long documents (Engine.read_document): both sides read the document in chunks, as any Mamba
implementation reads a known text: the optimized side with the fused chunked-scan kernels, the naive
side with the same scan written op by op in fp32. The optimized side then keeps the 1.5B's state as a
compressed checkpoint (mamba3/statecodec.py, ~2 MB instead of 51.7 MB) and every question starts from
that checkpoint; the naive side keeps its fp32 state as is.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from eval.common import BOS, tokenizer
from mamba3 import certified
from mamba3 import model as M
from mamba3 import quant as Q
from mamba3 import statecodec
from mamba3.speculative import Context, HybridSpecDecoder, LoopGuard, prepare_draft

FAST = M.NATIVE_BF16_K
NAIVE = M.FP32
STOP = (128001, 128008, 128009)            # <|end_of_text|>, <|eom_id|>, <|eot_id|>
ROOT = Path(__file__).resolve().parent.parent


class Cancelled(Exception):
    pass


@dataclass
class Document:
    """A long text both systems have read: the optimized side as a checkpoint, the naive side as its state."""
    name: str
    tokens: int
    checkpoint: bytes                      # the 1.5B's state after the document (mamba3/statecodec.py)
    draft_cache: M.Cache                   # the 187M draft's state (9.7 MB, kept as is)
    ids: list[int]
    fast_read_s: float                     # both optimized models reading the document
    checkpoint_s: float                    # encoding the checkpoint
    state_bytes: int                       # the 1.5B's state as held in memory, for comparison
    naive_cache: M.Cache                   # the naive model's fp32 state after the document
    naive_read_s: float


class Engine:
    def __init__(self, log=print):
        root = lambda p: str(ROOT / p)  # noqa: E731
        self.tok = tokenizer()
        log("loading the naive model (siso-1.5b, fp32) ...")
        self.ncfg, self.naive = M.load_model(root("weights/siso-1.5b-mlx"), prec=NAIVE)
        log("loading the optimized model (siso-1.5b W4 + certified head + siso-187m draft) ...")
        cfg = self.ncfg
        target = Q.load_qparams(root("weights/siso-1.5b-w4"))
        head = certified.load_or_build(cfg, target["lm_head.weight"], "siso-1.5b")   # tied: the bf16 embedding
        dcfg, dp = M.load_model(root("weights/siso-187m-mlx"), prec=FAST)
        draft, draft_rows = prepare_draft(dp)
        self.fast = HybridSpecDecoder(cfg, target, dcfg, draft, FAST, k_max=3, refine=True,
                                      draft_rows=draft_rows, cert=head)
        self.gain = np.load(root("results/state_decay_gain_siso-1.5b.npy"))
        pieces = self.tok.convert_ids_to_tokens(list(range(len(self.tok))))
        self.newline_ids = tuple(i for i, t in enumerate(pieces) if t and "\u010a" in t)   # byte-level BPE "\n"
        self.cancel = threading.Event()
        self.lock = threading.Lock()
        self.documents: dict[str, Document] = {}
        log("compiling ...")
        self.warm_ids = self.encode("Warm up the compiled shapes.")
        self.fast.warmup(self.warm_ids)
        self.fast.generate(self.warm_ids, 8)
        self.naive_read(np.full(4, BOS, np.int32))                   # first calls build MLX's graphs
        self.naive_chunked_read(self.warm_ids)
        mx.clear_cache()

    def warm_up(self, system: str) -> None:
        """A short untimed run right before a timed one: after the machine sits idle the GPU clocks
        down and buffers may be paged out, which would make the first timed run look slow."""
        if system == "fast":
            self.fast.generate(self.warm_ids, 8)
        else:
            self.naive_read(self.warm_ids[:4])

    # -- text ------------------------------------------------------------------------------------------

    def encode(self, text: str, bos: bool = True) -> np.ndarray:
        ids = self.tok(text, add_special_tokens=False).input_ids
        return np.array(([BOS] if bos else []) + ids, np.int32)

    def decode(self, ids) -> str:
        return self.tok.decode([int(i) for i in ids if int(i) not in STOP])

    def _check(self):
        if self.cancel.is_set():
            raise Cancelled

    # -- naive -----------------------------------------------------------------------------------------

    def _naive_step(self, tok: mx.array, cache: M.Cache):
        _, lg, cache = M.model_step(self.ncfg, self.naive, tok, cache, NAIVE)
        nxt = mx.argmax(lg, axis=-1)
        mx.eval(nxt, [st.arrays() for st in cache])
        return nxt, cache

    def naive_read(self, ids: np.ndarray, cache: M.Cache | None = None, on_progress=None):
        """Read tokens one at a time. Returns (next token, cache, seconds, tokens read). Stops early on
        cancel (then tokens read < len(ids))."""
        cache = M.init_cache(self.ncfg, 1) if cache is None else cache
        t0, nxt, n = time.perf_counter(), None, 0
        for n, t in enumerate(ids, 1):
            nxt, cache = self._naive_step(mx.array([int(t)]), cache)
            el = time.perf_counter() - t0
            if on_progress and (n % 8 == 0 or n == len(ids)):
                on_progress(n, len(ids), el)
            if self.cancel.is_set():
                break
        return nxt, cache, time.perf_counter() - t0, n

    def naive_generate(self, prompt: np.ndarray, n_new: int, on_tokens, on_progress=None, cache: M.Cache | None = None,
                       stop: tuple[int, ...] = STOP, loop_stop: int = 0):
        """Read the prompt, then greedy decoding. on_tokens(list of ids). Returns stats. loop_stop: as
        in HybridSpecDecoder.generate."""
        t0 = time.perf_counter()
        tok, cache, read_s, n = self.naive_read(prompt, cache, on_progress)
        self._check()
        t1, out = time.perf_counter(), []
        guard = LoopGuard(loop_stop) if loop_stop else None
        while True:
            out.append(int(tok.item()))
            on_tokens(out[-1:])
            if len(out) >= n_new or out[-1] in stop or (guard and guard.feed(out[-1:]) is not None):
                break
            self._check()
            tok, cache = self._naive_step(tok, cache)
        t2 = time.perf_counter()
        return {"tokens": out, "read_s": read_s, "prompt_tokens": int(len(prompt)), "gen_s": t2 - t1, "total_s": t2 - t0}

    # -- optimized -------------------------------------------------------------------------------------

    def fast_generate(self, prompt: np.ndarray, n_new: int, on_tokens, document: Document | None = None,
                      stop: tuple[int, ...] = STOP, loop_stop: int = 0):
        """on_tokens(list of ids, source) with source "target", "draft" or "ngram". With a document,
        the run starts by restoring its checkpoint (counted in read_s). Returns stats."""
        def stream(ids, source):
            self._check()
            on_tokens(list(map(int, ids)), source)
        t0 = time.perf_counter()
        context = self.document_context(document) if document else None
        r = self.fast.generate(prompt, n_new, on_tokens=stream, context=context, stop=stop, loop_stop=loop_stop)
        total = time.perf_counter() - t0
        st = self.fast.stats
        return {"tokens": r.tokens.tolist(), "read_s": total - r.seconds, "prompt_tokens": int(len(prompt)),
                "gen_s": r.seconds, "total_s": total, "tokens_per_pass": r.tokens_per_round if r.accepted else 1.0,
                "ngram_rounds": st["ngram_rounds"], "draft_rounds": st["model_rounds"]}

    # -- long documents --------------------------------------------------------------------------------

    def read_document(self, name: str, text: str) -> Document:
        """Both sides read the document in chunks, each timed after a short untimed warm-up; then the
        optimized side encodes its checkpoint (timed separately)."""
        ids = self.encode(text)
        self.warm_up("fast")
        t0 = time.perf_counter()
        ctx = self.fast.read(ids)
        fast_read_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        blob = statecodec.encode(ctx.cache, self.gain, theta=3e-3)
        checkpoint_s = time.perf_counter() - t0
        draft_cache, tokens, state_bytes = ctx.draft_cache, ctx.tokens, statecodec.dense_bytes(ctx.cache)
        del ctx                                                     # the 1.5B's dense state: only the checkpoint is kept
        mx.clear_cache()
        self.naive_chunked_read(ids[:256])
        t0 = time.perf_counter()
        naive_cache = self.naive_chunked_read(ids)
        naive_read_s = time.perf_counter() - t0
        doc = Document(name, len(ids), blob, draft_cache, tokens, fast_read_s, checkpoint_s, state_bytes,
                       naive_cache, naive_read_s)
        self.documents[name] = doc
        mx.clear_cache()
        return doc

    def document_context(self, doc: Document) -> Context:
        """The optimized side's starting point for a question: the checkpoint, decoded (~60 ms)."""
        return Context(statecodec.decode(doc.checkpoint), doc.draft_cache, doc.ids)

    def naive_chunked_read(self, ids: np.ndarray) -> M.Cache:
        _, _, cache = M.forward_chunked(self.ncfg, self.naive, mx.array(ids)[None], prec=NAIVE, logits=False)
        mx.eval([st.arrays() for st in cache])
        return cache

    # -- quality ---------------------------------------------------------------------------------------

    def reference_nll(self, prefix: np.ndarray, tokens: list[int], cache: M.Cache | None = None) -> float:
        """Mean negative log-likelihood (nats per token) of `tokens` following `prefix` under the naive
        fp32 model; `cache` is its state after anything before the prefix. Read with the op-by-op
        chunked scan (the same function as the token loop, faster)."""
        tokens = [t for t in tokens if t not in STOP]
        if not tokens:
            return float("nan")
        ids = np.concatenate([prefix, np.array(tokens[:-1], np.int32)])
        fh, _, _ = M.forward_chunked(self.ncfg, self.naive, mx.array(ids)[None], cache=cache, prec=NAIVE, logits=False)
        fh, W, nll = fh[0, -len(tokens):], self.naive["lm_head.weight"], 0.0
        for s in range(0, len(tokens), 64):
            lg = fh[s:s + 64] @ W.T
            lp = lg - mx.logsumexp(lg, -1, keepdims=True)
            nll += float(-mx.take_along_axis(lp, mx.array(tokens[s:s + 64])[:, None], -1).sum())
        return nll / len(tokens)
