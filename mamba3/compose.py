"""Composable context caches: append a cached document to any context without running the model.

State update is linear in the state. Per head, for span B following context A:

    S(A, B) = dec_B * S(A)  +  dec_B * lead_B * pending(A)  +  W_B,

dec_B: product of decays alpha over B; pending(A): trapezoid write A's last token left open (v k^T),
closed by B's first token with weight lead_B = (1 - trap) dt; W_B: B's own writes. B's keys are rotated
by cumulative angle, so W_B after A is W_B rotated by A's final angle. A `Segment` holds (W_B, dec_B,
lead_B, B's angle increment, B's last k and v) in the frame with zero angle at span start (size of one
state).

    append(cache, segment)      state after cached context followed by span; elementwise, no forward
    join(a, b)                  segment of a followed by b (append is associative)

Exact in layer 0 (inputs are embeddings). Above it, a span's decays, angles and writes depend on earlier
context, and append uses those of the context the segment was recorded in. So record after a warm
preamble G, W_B = S(G, B) - dec_B S(G): span decay depends strongly on how much context precedes it,
and blank-state segments erase earlier documents when appended. Segments are stored with the state
codec (statecodec.py): pack / unpack.

    seg, _ = segment(cfg, p, doc_ids, warm, prec)       # once per document; warm = state after preamble
                                                         # documents will follow (system prompt)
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
    """Effect of a span on the state, per layer, in frame with zero angle at span start.

    state    Cache with fields reused: angle = angle increment over span, ssm = span's own writes W,
             k / v = last key and value (write it leaves open)
    logdec   per layer (B, H): sum of log alpha over span
    lead     per layer (B, H): (1 - trap) dt of span's first token
    tokens   span length
    """
    state: M.Cache
    logdec: tuple[mx.array, ...]
    lead: tuple[mx.array, ...]
    tokens: int

    def arrays(self) -> list[mx.array]:
        return [a for st in self.state for a in st.arrays()] + list(self.logdec) + list(self.lead)


def _pending(p: dict, prefix: str, k: mx.array, v: mx.array) -> mx.array:
    """Open trapezoid write: sum over ranks of (v * mimo_x[r]) k_r^T, (B, H, P, N) (outer_prev in
    M.mixer_step)."""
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
    """Run `ids` (B, L >= 2) after state `base`; returns (span's Segment, state after span). `base`
    should be warm (see module docstring); None = blank state, where only layer 0 composes well."""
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
    """Fields of (a followed by span e) for layer i, in a's frame. fp32."""
    c, pre = cfg.layer(i), f"backbone.layers.{i}.mixer"
    th = a.angle.astype(F32)
    dec = mx.exp(la)[..., None, None]
    ssm = (dec * (a.ssm.astype(F32) + ld[..., None, None] * _pending(p, pre, a.k, a.v))
           + M.rotate(c, e.ssm.astype(F32), th[:, :, None, :]))
    return th + e.angle.astype(F32), ssm, M.rotate(c, e.k.astype(F32), th[:, None]), e.v.astype(F32)


def append(cfg, p: dict, cache: M.Cache, seg: Segment) -> M.Cache:
    """State after context of `cache` followed by span of `seg`, without running the model. Exact
    in layer 0 (see module docstring). Keeps dtypes of `cache`."""
    out = []
    for i, (st, e, la, ld) in enumerate(zip(cache, seg.state, seg.logdec, seg.lead)):
        angle, ssm, k, v = _after(cfg, p, i, st, e, la, ld)
        out.append(M.LayerState(angle=angle.astype(st.angle.dtype), ssm=ssm.astype(st.ssm.dtype),
                                k=k.astype(st.k.dtype), v=v.astype(st.v.dtype)))
    return tuple(out)


def join(cfg, p: dict, a: Segment, b: Segment) -> Segment:
    """Segment of span a then span b: append(append(c, a), b) == append(c, join(a, b))."""
    layers = []
    for i, (sa, sb, la, ld) in enumerate(zip(a.state, b.state, b.logdec, b.lead)):
        layers.append(M.LayerState(*_after(cfg, p, i, sa, sb, la, ld)))
    return Segment(tuple(layers), tuple(x + y for x, y in zip(a.logdec, b.logdec)), a.lead, a.tokens + b.tokens)


def pack(seg: Segment, gain: np.ndarray, **codec) -> bytes:
    """Batch-1 segment as bytes: state fields via state codec (span writes are a state), the two
    per-head scalars as float32."""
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
