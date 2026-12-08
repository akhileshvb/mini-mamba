"""A recurrent draft head for speculative decoding: one Mamba-3 block that reads the target's features.

The 1.5B model's final hidden state h_t (the lm_head input after reading token x_t) already says a
lot about the tokens after x_{t+1}. The head turns it into a guess for the next feature:

    u_t     = W_fuse [h_t ; E x_{t+1}]                 (E: the target's tied embedding, frozen)
    ĥ_{t+1} = norm(block(u_t; state))                  one Mamba-3 block with its own recurrent state
    x̂_{t+2} = argmax lm_head(ĥ_{t+1})                  (the target's tied lm_head, frozen)

Because ĥ lives in the same space as h (both are norm_f outputs read by the same lm_head), the head
drafts several tokens by feeding its own guess back: (ĥ_{t+1}, x̂_{t+2}) -> ĥ_{t+2} -> ...
Its recurrent state reads only the target's verified features, so it carries the whole context at a
fixed cost per token. The block is initialized from the target's last block; W_fuse and a copy of
norm_f are new. Trained by self-distillation (scripts/gen_draft_data.py, scripts/train_draft_head.py).

Parameters (hp) use the model's own key names for one layer ("backbone.layers.0.*"), so M.block_step
and the fused kernels run the head unchanged; "head.fuse.weight" (D, 2D), "head.norm.weight" (D,) and
"head.scale" (3,) (fixed input scales) are the head's own.
"""

from __future__ import annotations

from dataclasses import replace
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from mamba3 import model as M

FUSE, NORM, SCALE = "head.fuse.weight", "head.norm.weight", "head.scale"
BLOCK = "backbone.layers.0."


def head_config(cfg: M.Config) -> M.Config:
    return replace(cfg, n_layer=1, layer_ranks=None)


def init_head(cfg: M.Config, p: dict, layer: int = -1, scale_h: float = 1.0, scale_e: float = 1.0,
              scale_u: float = 1.0) -> dict:
    """fp32 head params: block from target layer `layer`, norm from norm_f, and W_fuse = [I, I] at unit
    scale. The fixed scales (head.scale = [1/scale_h, 1/scale_e, scale_u]) bring each input to unit RMS
    and u to the residual-stream RMS outside W_fuse: Adam moves each weight by about the learning rate
    per step, so a W_fuse with entries of order scale_u / scale_e (~650) would barely train."""
    layer = layer % cfg.n_layer
    src = f"backbone.layers.{layer}."
    hp = {BLOCK + k[len(src):]: v.astype(mx.float32) for k, v in p.items() if k.startswith(src)}
    D = cfg.d_model
    eye = mx.eye(D, dtype=mx.float32)
    hp[FUSE] = mx.concatenate([eye, eye], axis=1)
    hp[SCALE] = mx.array([1.0 / scale_h, 1.0 / scale_e, scale_u], mx.float32)
    hp[NORM] = p["backbone.norm_f.weight"].astype(mx.float32)
    return hp


def head_seq(hcfg: M.Config, hp: dict, emb, feats: mx.array, next_ids: mx.array,
             st: M.LayerState | None, prec: M.Precision, mixer=None, phase: str = "prefill"):
    """The head over a sequence. feats (B, L, D) (h_t), next_ids (B, L) (x_{t+1}).
    Returns (ĥ (B, L, D) predicting h_{t+1}, state). mixer: M.mixer_chunked (default) or any
    block_step-compatible mixer; for single steps pass (B, D) / (B,) with M.mixer_step."""
    e = emb.rows(next_ids) if isinstance(emb, M.QWeight) else emb[next_ids]
    sc = mx.stop_gradient(hp[SCALE])
    x = mx.concatenate([feats.astype(mx.float32) * sc[0], e.astype(mx.float32) * sc[1]], axis=-1)
    u = M._lin(x, hp[FUSE], prec).astype(mx.float32) * sc[2]
    if st is None:
        st = M.init_cache(hcfg, feats.shape[0])[0]
    mixer = mixer or M.mixer_chunked
    h, res, st = M.block_step(hcfg, hp, 0, u, None, st, prec, None, phase, None, mixer)
    hhat = M.block_rms_norm(M.norm_input(hcfg, h + res, prec), hp[NORM], hcfg.norm_eps, prec)
    return hhat, st


def save_head(path: str | Path, hp: dict, meta: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(path), hp, metadata={k: str(v) for k, v in (meta or {}).items()})


def load_head(path: str | Path, dtype=mx.float32) -> dict:
    hp = mx.load(str(path))
    return {k: (v.astype(dtype) if v.ndim == 2 else v.astype(mx.float32)) for k, v in hp.items()}


def bf16_feats(a: np.ndarray) -> mx.array:
    """uint16 bf16 bits (as stored by scripts/gen_draft_data.py) -> mx bf16 array."""
    return mx.array(np.ascontiguousarray(a)).view(mx.bfloat16)


def _qw(w: mx.array, bits: int, group_size: int = 64) -> M.QWeight:
    wq, sc, bi = mx.quantize(w, group_size=group_size, bits=bits)
    return M.QWeight(wq, sc, bi, group_size, bits, tuple(w.shape))


def _dense(w) -> mx.array:
    if isinstance(w, M.QWeight):
        return mx.dequantize(w.wq, w.scales, w.biases, w.group_size, w.bits)
    return w


class HeadSpecDecoder:
    """Greedy speculative decoding with the recurrent draft head, plus n-gram prompt lookup.

    Per round: n-gram lookup first (as HybridSpecDecoder); otherwise the head first reads the
    (feature, token) pairs the target verified since its last draft (one multi-token pass: the target's
    features come straight out of the verify pass, no extra target work), which yields its first draft
    token; then k - 1 more steps, each reading its own ĥ. Its state is only ever advanced by verified
    pairs; the draft steps run on a copy. The whole draft is built lazily and evaluated with the verify
    pass, so a round has one host sync. The output is the target's greedy output.

    head_bits: block and W_fuse quantized to this many bits (0 = keep bf16).
    lm_bits:   the head's own quantized copy of the tied lm_head (the target keeps its own): the
               head reads 128256 x 2048 lm_head rows every draft step, the largest cost of a step.
    """

    def __init__(self, cfg, target: dict, hp: dict, prec=M.NATIVE_BF16_K, k: int = 4, ngram: bool = True,
                 k_ngram: int = 10, ngram_min: int = 3, refine: bool = True, head_bits: int = 8,
                 lm_bits: int = 4):
        from mamba3 import multistep as MS
        self.MS, self.cfg, self.target, self.prec = MS, cfg, target, prec
        self.k, self.ngram, self.k_ngram, self.ngram_min, self.refine = k, ngram, k_ngram, ngram_min, refine
        self.hcfg = hcfg = head_config(cfg)
        hp = {n: (v.astype(prec.dtype) if v.ndim == 2 else v.astype(mx.float32)) for n, v in hp.items()}
        if head_bits:
            hp = {n: (_qw(v, head_bits) if v.ndim == 2 else v) for n, v in hp.items()}
        self.hp = hp
        self.emb = emb = target["backbone.embedding.weight"]
        self.lm = lm = _qw(_dense(target["lm_head.weight"]), lm_bits) if lm_bits else target["lm_head.weight"]
        mx.eval([a for v in (*hp.values(), lm) for a in ((v.wq, v.scales, v.biases) if isinstance(v, M.QWeight) else (v,))])
        self.verify = MS.compile_verify(cfg, target, prec)
        nf = len(M.STATE_FIELDS)

        def ms_mixer(lcfg, p_, prefix, u, st, prec_, quant, phase, record):
            zxbc = M._lin(u, p_[f"{prefix}.in_proj.weight"], prec_)
            y, st = MS.mixer_core(lcfg, p_, prefix, zxbc, st, prec_)
            return M._lin(y, p_[f"{prefix}.out_proj.weight"], prec_), st

        def catch(feats, nxt, *st):           # feats (1, T, D), nxt (1, T): T >= 2 verified pairs
            hh, st = head_seq(hcfg, hp, emb, feats, nxt, M.LayerState(*st), prec, ms_mixer, "step")
            last = hh[:, -1]
            return (last, mx.argmax(M._lin(last, lm, prec), axis=-1), *st.arrays())

        def step(f, x, *st):                  # f (1, D), x (1,)
            hh, st = head_seq(hcfg, hp, emb, f, x, M.LayerState(*st), prec, M.mixer_step, "step")
            return (hh, mx.argmax(M._lin(hh, lm, prec), axis=-1), *st.arrays())

        self._catch, self._step = mx.compile(catch), mx.compile(step)
        self._ms_ok = MS.eligible(hcfg, hp, BLOCK + "mixer", prec)
        assert nf == 4

    def _head_read(self, st: M.LayerState, feats: mx.array, nxt: list[int]):
        """Advance the head state over verified pairs. Returns (state, last ĥ (1, D), first draft (1,))."""
        T = len(nxt)
        x = mx.array(nxt, mx.int32)
        if T == 1:
            f, d, *s = self._step(feats[-1:], x, *st.arrays())
        elif T <= self.k_ngram + 1 and self._ms_ok:
            f, d, *s = self._catch(feats[None], x[None], *st.arrays())
        else:                                  # long reads (the prompt): the chunked scan
            hh, s1 = head_seq(self.hcfg, self.hp, self.emb, feats[None], x[None], st, self.prec)
            s1 = M.write_state(BLOCK + "mixer", s1, self.prec, None)
            f = hh[:, -1]
            d = mx.argmax(M._lin(f, self.lm, self.prec), axis=-1)
            s = s1.arrays()
        return M.LayerState(*s), f, d

    def _argmax(self, final_hidden, logits):
        return (self.MS.refined_argmax(self.target, final_hidden, logits) if self.refine
                else mx.argmax(logits, axis=-1))

    def _prefill(self, prompt):
        fh, lg, cache = M.forward_chunked(self.cfg, self.target, mx.array(prompt)[None], prec=self.prec,
                                          logits="last")
        tok = self._argmax(fh[:, -1], lg[:, -1])
        mx.eval(tok, fh, [st.arrays() for st in cache])
        return fh[0], cache, tok

    def warmup(self, prompt: np.ndarray) -> None:
        fh, cache, tok = self._prefill(prompt)
        st = M.init_cache(self.hcfg, 1)[0]
        for n in range(1, max(self.k, self.k_ngram) + 2):
            st2, f, d = self._head_read(st, fh[-n:], [int(tok.item())] * n)
            mx.eval(d, f, st2.arrays())
            if n >= 2:
                lg, c, sv = self.verify(mx.repeat(tok, n)[None], cache)
                mx.eval(lg, [s.arrays() for s in c], sv)
                mx.eval(self.MS.rollback_cache(self.cfg, self.target, sv, cache, 1, self.prec)[0].arrays())

    def generate(self, prompt: np.ndarray, n_new: int, on_tokens=None):
        from mamba3.speculative import Result, ngram_draft
        fh, cache, tok = self._prefill(prompt)
        hst = M.init_cache(self.hcfg, 1)[0]
        pend_f, pend_x = [fh], [*map(int, prompt[1:]), int(tok.item())]    # pairs (h_j, x_{j+1})
        ctx = list(map(int, prompt))
        out, accepted, t0 = [int(tok.item())], [], time.perf_counter()
        if on_tokens:
            on_tokens(out[:], "target")
        self.stats = {"ngram_rounds": 0, "model_rounds": 0, "ngram_accepted": 0, "model_accepted": 0, "drafted": 0}
        while len(out) < n_new:
            d = ngram_draft(ctx + out, min(self.k_ngram, n_new - len(out)), ngram_min=self.ngram_min) if self.ngram else []
            if d:
                src, drafts = "ngram", [mx.array([x]) for x in d]
            else:
                src = "draft"
                feats = pend_f[0] if len(pend_f) == 1 else mx.concatenate(pend_f, axis=0)
                hst, f, x = self._head_read(hst, feats, pend_x)
                pend_f, pend_x = [], []
                drafts, s = [x], hst.arrays()
                for _ in range(min(self.k, n_new - len(out)) - 1):
                    f, x, *s = self._step(f, x, *s)
                    drafts.append(x)
            self.stats[f"{'ngram' if src == 'ngram' else 'model'}_rounds"] += 1
            k = len(drafts)
            self.stats["drafted"] += k
            ids = mx.concatenate([tok, *drafts])[None]
            lg, vcache, saved = self.verify(ids, cache)
            g = self._argmax(saved[-1][0], lg[0])
            mx.eval(g, ids, hst.arrays())
            g, dd = np.array(g), np.array(ids[0, 1:])
            a = int(np.argmin(np.append(dd == g[:k], False)))
            new = [*dd[:a].tolist(), int(g[a])]
            out += new
            if on_tokens:
                on_tokens(dd[:a].tolist(), src)
                on_tokens([int(g[a])], "target")
            accepted.append(a)
            self.stats["ngram_accepted" if src == "ngram" else "model_accepted"] += a
            pend_f.append(saved[-1][0, :a + 1])
            pend_x += new
            cache = vcache if a == k else self.MS.rollback_cache(self.cfg, self.target, saved, cache, a + 1, self.prec)
            tok = mx.array([int(g[a])])
        mx.eval([st.arrays() for st in cache])
        return Result(np.array(out[:n_new]), time.perf_counter() - t0, accepted, max(self.k, 1))
