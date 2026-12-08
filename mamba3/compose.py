"""Composable context caches: append a cached document to any context without running the model.

The Mamba-3 state update is linear in the state. Over a span of tokens B that follows a context A,

    S(A, B) = dec_B * S(A)  +  dec_B * lead_B * pending(A)  +  W_B,

per head, where dec_B is the product of the decays alpha over B, pending(A) is the trapezoid write
A's last token left open (its value v times its key k, closed by B's first token with weight
lead_B = (1 - trap) dt), and W_B is everything B itself wrote. B's keys are rotated by the cumulative
angle, so W_B after A is W_B rotated by A's final angle. A `Segment` holds (W_B, dec_B, lead_B, B's
angle increment, B's last k and v) in the frame where the angle is zero at the start of the span:
the same size as one state. Then

    append(cache, segment)      the state after the cached context followed by the span: a few
                                elementwise operations per layer, no forward pass
    join(a, b)                  the segment of a followed by b (append is associative)

What is exact and what is not. In layer 0 the inputs are token embeddings, so the segment does not
depend on what precedes the span and append is exact for any context. Above layer 0 a span's decays,
angles and writes depend on the earlier context through the layer's input, and append uses the
values from the context the segment was recorded in.

Prior work, and what is different here. The affine rule itself is known for scalar-decay state space
models: State Soup's A-decay mixing (Pioro et al., arXiv 2406.08423), CASO in PICASO (Liu et al.,
ICLR 2025, arXiv 2502.17605) and the (T_C, S_C|0) cache of HYPIC (Liu et al., arXiv 2607.01299, which
also re-rotates a cached state for a fixed positional RoPE). All of them note that it is exact for one
layer only, all record a chunk from a blank state, and none is on Mamba-3. LinearKV (arXiv 2608.11231)
reports that this composition fails on a Mamba-2 hybrid (46.6% of the full-prefill score, worse than
keeping the last chunk's state alone) and attributes it to operators "built from context-mismatched
hidden inputs". Document soups (arXiv 2505.24033) need fine-tuning. This module adds

  * the Mamba-3 form: the rotation is data dependent, so a segment carries its own angle increment
    and is rotated by the context's cumulative angle; the trapezoid rule leaves a write open across
    the seam, closed in closed form from the context's last (k, v) and the span's first (1 - trap) dt;
  * recording after a warm preamble, W_B = S(G, B) - dec_B S(G), which is what makes it work, and the
    two measurements behind it (eval/compose.py):
      - the decay over a span depends on how much context precedes it, much more than on what that
        context says: from a blank state or after BOS the slow heads keep about a third of what
        they keep after >= 1k tokens, where the rate settles (siso-1.5b, 512-token spans). A segment
        recorded from a blank state therefore erases the earlier documents when appended;
      - what a context remembers of an earlier document is the decayed copy of that document's
        state, not something later tokens rewrite: taking the earlier documents' decayed writes
        out of the true state leaves 9%, 4% and -2% of their recall (2, 4, 8 documents). So
        carrying S(A) through with the right decay is enough;
  * no training, and storage through the state codec.

On siso-1.5b, four 512-token WikiText documents appended after a 1024-token preamble keep 98% of the
true state's recall of the earlier documents; blank-state segments keep 35%, the last document's
state alone 13%; appending is 50-70x faster than the prefill it replaces (results/compose). Limits:
a segment is tied to "about 1k tokens or more of this kind came before" (python documents keep 95%
when they follow the python preamble they were recorded after, 83% recorded after other python
text, 70% after WikiText; eight WikiText documents keep 90%), and the documents do not see each
other, as with any separately cached context.

Segments are stored with the state codec (mamba3/statecodec.py): pack / unpack.

    seg, _ = segment(cfg, p, doc_ids, warm, prec)       # once per document; warm = the state after the preamble
                                                         # the documents will follow (the system prompt)
    cache = append(cfg, p, cache, seg)                   # O(1), any number of times, in any order
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from mamba3 import model as M
from mamba3 import statecodec as SC

F32 = mx.float32
MAGIC = b"M3SG1"
HEADER = struct.Struct("<II")              # tokens, length of the state-codec body


@dataclass(frozen=True)
class Segment:
    """What a span of tokens does to the state. Per layer, in the frame where the angle is zero at
    the start of the span:

    state    a Cache whose fields are reused: angle = the angle increment over the span, ssm = the
             span's own writes W, k / v = its last key and value (the write it leaves open)
    logdec   per layer (B, H): sum of log alpha over the span
    lead     per layer (B, H): (1 - trap) dt of the span's first token
    tokens   length of the span
    """
    state: M.Cache
    logdec: tuple[mx.array, ...]
    lead: tuple[mx.array, ...]
    tokens: int

    def arrays(self) -> list[mx.array]:
        return [a for st in self.state for a in st.arrays()] + list(self.logdec) + list(self.lead)


def _pending(p: dict, prefix: str, k: mx.array, v: mx.array) -> mx.array:
    """The open trapezoid write of a state: sum over ranks of (v * mimo_x[r]) k_r^T, (B, H, P, N)
    (outer_prev in M.mixer_step)."""
    v_r = M.up(v.astype(F32), M.mimo_proj(p, prefix, "x"), 1)                 # (B, R, H, P)
    return v_r.transpose(0, 2, 1, 3).swapaxes(-1, -2) @ k.astype(F32).transpose(0, 2, 1, 3)


def _decay_hooks(cfg, seen: list[dict]) -> M.QuantConfig:
    def grab(i, name):
        def fn(x):
            seen[i][name] = x
            return x
        return fn
    return M.QuantConfig(rules=[(f"backbone.layers.{i}.mixer.in_proj.{n}", grab(i, n))
                                for i in range(cfg.n_layer) for n in ("dd_dt", "dd_A", "trap")])


def segment(cfg, p: dict, ids, base: M.Cache | None = None, prec: M.Precision = M.FP32) -> tuple[Segment, M.Cache]:
    """Run `ids` (B, L >= 2) after the state `base` and record the span as a Segment. Also returns
    the state after the span. `base` should be warm (see the module docstring); None is a blank
    state, for which only layer 0 composes well."""
    ids = mx.array(ids)
    if ids.ndim != 2 or ids.shape[1] < 2:
        raise ValueError("segment needs ids of shape (B, L) with L >= 2")
    base = M.init_cache(cfg, ids.shape[0]) if base is None else base
    seen = [{} for _ in range(cfg.n_layer)]
    _, _, cache = M.forward_chunked(cfg, p, ids, cache=base, prec=prec, quant=_decay_hooks(cfg, seen), logits=False)
    layers, logdec, lead = [], [], []
    for i, (s0, s1) in enumerate(zip(base, cache)):
        c, pre = cfg.layer(i), f"backbone.layers.{i}.mixer"
        A = mx.minimum(-M.heavy_tail_activation(seen[i]["dd_A"].astype(F32)), -c.A_floor)      # (B, L, H)
        dt = M.softplus(seen[i]["dd_dt"].astype(F32) + p[f"{pre}.dt_bias"])
        la = (A * dt).sum(1)
        ld = ((1 - mx.sigmoid(seen[i]["trap"].astype(F32))) * dt)[:, 0]
        dec = mx.exp(la)[..., None, None]
        th0 = s0.angle.astype(F32)
        own = s1.ssm.astype(F32) - dec * (s0.ssm.astype(F32) + ld[..., None, None] * _pending(p, pre, s0.k, s0.v))
        layers.append(M.LayerState(angle=s1.angle.astype(F32) - th0, ssm=M.rotate(c, own, -th0[:, :, None, :]),
                                   k=M.rotate(c, s1.k.astype(F32), -th0[:, None]), v=s1.v.astype(F32)))
        logdec.append(la)
        lead.append(ld)
    seg = Segment(tuple(layers), tuple(logdec), tuple(lead), ids.shape[1])
    mx.eval(seg.arrays(), [a for st in cache for a in st.arrays()])
    return seg, cache


def _after(cfg, p: dict, i: int, a: M.LayerState, e: M.LayerState, la: mx.array, ld: mx.array):
    """Fields of (a followed by the span e) for layer i, in a's frame. fp32."""
    c, pre = cfg.layer(i), f"backbone.layers.{i}.mixer"
    th = a.angle.astype(F32)
    dec = mx.exp(la)[..., None, None]
    ssm = (dec * (a.ssm.astype(F32) + ld[..., None, None] * _pending(p, pre, a.k, a.v))
           + M.rotate(c, e.ssm.astype(F32), th[:, :, None, :]))
    return th + e.angle.astype(F32), ssm, M.rotate(c, e.k.astype(F32), th[:, None]), e.v.astype(F32)


def append(cfg, p: dict, cache: M.Cache, seg: Segment) -> M.Cache:
    """The state after the context of `cache` followed by the span of `seg`, without running the
    model. Exact in layer 0; see the module docstring for the rest. Keeps the dtypes of `cache`."""
    out = []
    for i, (st, e, la, ld) in enumerate(zip(cache, seg.state, seg.logdec, seg.lead)):
        angle, ssm, k, v = _after(cfg, p, i, st, e, la, ld)
        out.append(M.LayerState(angle=angle.astype(st.angle.dtype), ssm=ssm.astype(st.ssm.dtype),
                                k=k.astype(st.k.dtype), v=v.astype(st.v.dtype)))
    return tuple(out)


def join(cfg, p: dict, a: Segment, b: Segment) -> Segment:
    """The segment of span a followed by span b: append(append(c, a), b) == append(c, join(a, b))."""
    layers = []
    for i, (sa, sb, la, ld) in enumerate(zip(a.state, b.state, b.logdec, b.lead)):
        layers.append(M.LayerState(*_after(cfg, p, i, sa, sb, la, ld)))
    return Segment(tuple(layers), tuple(x + y for x, y in zip(a.logdec, b.logdec)), a.lead, a.tokens + b.tokens)


def pack(seg: Segment, gain: np.ndarray, **codec) -> bytes:
    """A one-sequence segment as bytes: the state fields through the state codec (the writes of a
    span are a state: low rank, rank following decay), the two per-head scalars as float32."""
    if seg.logdec[0].shape[0] != 1:
        raise ValueError("pack takes one sequence (batch 1)")
    body = SC.encode(seg.state, gain, **codec)
    small = np.stack([np.array(x[0], dtype=np.float32) for x in (*seg.logdec, *seg.lead)]).tobytes()
    return MAGIC + HEADER.pack(seg.tokens, len(body)) + body + small


def unpack(blob: bytes) -> Segment:
    if blob[:len(MAGIC)] != MAGIC:
        raise ValueError("not a segment blob")
    tokens, n = HEADER.unpack_from(blob, len(MAGIC))
    o = len(MAGIC) + HEADER.size
    state = SC.decode(blob[o:o + n])
    L = len(state)
    small = np.frombuffer(blob[o + n:], dtype=np.float32).reshape(2 * L, 1, -1)
    state = tuple(M.LayerState(*(a.astype(F32) for a in st.arrays())) for st in state)
    return Segment(state, tuple(mx.array(small[i]) for i in range(L)), tuple(mx.array(small[L + i]) for i in range(L)), tokens)
