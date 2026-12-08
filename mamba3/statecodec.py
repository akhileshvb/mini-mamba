"""Compressed checkpoints of the recurrent state: decay-weighted transform coding.

A Mamba-3 context of any length is one fixed-size state, dominated by the ssm tensor (L, H, P, N):
50.3 MB per sequence in fp32 for siso-1.5b. A head's state is a decayed sum of rank-1 writes,

    h_t = sum_j w_j x_{t-j} k_{t-j}^T,     w_j ~ prod of the decays alpha since token t - j,

so a head that forgets fast holds only a few terms (low rank) and one that forgets slowly holds many
correlated ones. Measured on siso-1.5b after 512 tokens: 99% of a head's state energy sits in 7
singular components at the median (of 64), and that rank follows the head's decay statistic
g = 1 / (1 - alpha^2) with Spearman 0.91 (eval/state_checkpoint.py).

The codec is transform coding per head:

  1. SVD of the P x N state, h = sum_j s_j u_j v_j^T; component j is stored as the two columns
     u_j sqrt(s_j) (P values) and v_j sqrt(s_j) (N values).
  2. Bits per component by reverse water-filling over all components of all heads,

         b_j = round(0.5 * log2(g_h * s_j^2 / sum_i s_i^2 / theta)),   clipped to [lo, hi], below lo: dropped,

     so the rank of a head is whatever survives. theta is the one rate knob. The weight g_h is the
     head's error gain: an error left in the state at the checkpoint decays like the state itself, and
     its squared effect summed over the future tokens is sum_t alpha^(2t) = g_h times the error. It is
     the same statistic the running-state precision uses (mamba3/qstate.py), and it is what makes the
     code safe for exact recall: without it (gamma = 0) a copy task breaks at the same size.
  3. Columns are rounded to b_j-bit signed integers against a per-column scale (a power of 2^(1/8),
     one byte), and bit-packed. Since s_j is sorted, b_j is non-increasing in j, so a head's
     allocation is hi - lo + 1 counts (how many components get each bit width).

The small fields of the state go along: the pending trapezoid write (previous k and x, one rank-1
term per head) as 8-bit integers with a scale per head, and the rotation angle wrapped to [0, 2 pi)
as 16-bit integers (the rotation is 2 pi-periodic).

    blob = encode(cache, gain)            # bytes, one sequence
    cache = decode(blob)                  # a Cache with the original dtypes

`gain` is the (n_layer, nheads) decay statistic from calibration text (eval.state_decay.model_gain; it
is a property of the model, not of the text: rank correlation >= 0.97 across corpora).
"""

from __future__ import annotations

import json
import math
import struct
import zlib

import mlx.core as mx
import numpy as np

from mamba3 import model as M

MAGIC = b"M3SC1"
HEADER = struct.Struct("<BI")              # zlib on/off, length of the JSON header
TWO_PI = 2 * math.pi
_DTYPES = {"float32": mx.float32, "bfloat16": mx.bfloat16, "float16": mx.float16}


def _dtype_name(a: mx.array) -> str:
    return str(a.dtype).split(".")[-1]


def _pack(vals: np.ndarray, bits: int) -> bytes:
    """Unsigned integers < 2^bits, little-endian bit order, `bits` bits each."""
    v = vals.reshape(-1).astype(np.uint32)
    if bits == 8:
        return v.astype(np.uint8).tobytes()
    if bits == 16:
        return v.astype("<u2").tobytes()
    b = ((v[:, None] >> np.arange(bits, dtype=np.uint32)) & 1).astype(np.uint8)
    return np.packbits(b.reshape(-1), bitorder="little").tobytes()


def _unpack(buf: memoryview, n: int, bits: int) -> np.ndarray:
    if bits == 8:
        return np.frombuffer(buf, np.uint8, n).astype(np.int32)
    if bits == 16:
        return np.frombuffer(buf, "<u2", n).astype(np.int32)
    b = np.unpackbits(np.frombuffer(buf, np.uint8, _nbytes(n, bits)), bitorder="little")[:n * bits]
    return (b.reshape(n, bits).astype(np.int32) << np.arange(bits, dtype=np.int32)).sum(-1)


def _nbytes(n: int, bits: int) -> int:
    return -(-n * bits // 8)


def _scale_code(absmax: np.ndarray) -> np.ndarray:
    """The smallest power of 2^(1/8) that is >= absmax, as an int8 exponent (0 stays representable)."""
    return np.clip(np.ceil(8 * np.log2(np.maximum(absmax, 1e-30)) - 1e-9), -128, 127).astype(np.int8)


def allocate(s: np.ndarray, gain: np.ndarray, theta: float, gamma: float = 1.0, lo: int = 2, hi: int = 8) -> np.ndarray:
    """Bits per singular component, (H, P) ints in {0} or [lo, hi], non-increasing along P.
    s: (H, P) singular values, descending; gain: (H,)."""
    e = np.sum(s ** 2, -1, keepdims=True)
    f = s ** 2 / np.where(e > 0, e, 1.0)
    b = np.round(0.5 * np.log2(np.maximum(gain[:, None] ** gamma * f / theta, 1e-30)))
    b = np.where(b < lo, 0, np.minimum(b, hi)).astype(np.int64)
    b[:, 0] = np.where(e[:, 0] > 0, np.maximum(b[:, 0], lo), 0)      # a non-zero head keeps its top component
    return b


def _encode_ssm(h: np.ndarray, gain: np.ndarray, theta: float, gamma: float, lo: int, hi: int) -> tuple[bytes, np.ndarray]:
    """h: (H, P, N). Returns (bytes, bits (H, P))."""
    H, P, N = h.shape
    u, s, vt = np.linalg.svd(h.astype(np.float64), full_matrices=False)
    bits = allocate(s, gain, theta, gamma, lo, hi)
    rs = np.sqrt(s)
    A = u * rs[:, None, :]                                 # (H, P, r): column j = u_j sqrt(s_j)
    B = np.swapaxes(vt, 1, 2) * rs[:, None, :]             # (H, N, r)
    counts = np.stack([(bits == b).sum(-1) for b in range(hi, lo - 1, -1)], -1).astype(np.uint8)   # (H, hi-lo+1)
    parts = [counts.tobytes()]
    for b in range(hi, lo - 1, -1):
        hh, jj = np.nonzero(bits == b)                     # head order, then component order
        if not len(hh):
            continue
        qmax = 2 ** (b - 1) - 1
        for F in (A, B):
            cols = F[hh, :, jj]                            # (n_cols, P or N)
            code = _scale_code(np.abs(cols).max(-1))
            q = np.clip(np.round(cols / 2.0 ** (code[:, None] / 8.0) * qmax), -qmax, qmax).astype(np.int64) + qmax
            parts += [code.tobytes(), _pack(q, b)]
    return b"".join(parts), bits


def _decode_ssm(buf: memoryview, pos: int, H: int, P: int, N: int, lo: int, hi: int) -> tuple[np.ndarray, int]:
    nb = hi - lo + 1
    counts = np.frombuffer(buf, np.uint8, H * nb, pos).reshape(H, nb).astype(np.int64)
    pos += H * nb
    r = int(counts.sum(-1).max()) if H else 0
    A = np.zeros((H, P, max(r, 1)), np.float32)
    B = np.zeros((H, N, max(r, 1)), np.float32)
    start = np.concatenate([np.zeros((H, 1), np.int64), np.cumsum(counts, -1)], -1)    # first component of each bit class
    for i, b in enumerate(range(hi, lo - 1, -1)):
        hh = np.repeat(np.arange(H), counts[:, i])
        if not len(hh):
            continue
        jj = np.concatenate([np.arange(start[h, i], start[h, i + 1]) for h in range(H)])
        qmax = 2 ** (b - 1) - 1
        for F, width in ((A, P), (B, N)):
            code = np.frombuffer(buf, np.int8, len(hh), pos).astype(np.float32)
            pos += len(hh)
            q = _unpack(buf[pos:], len(hh) * width, b).reshape(len(hh), width) - qmax
            pos += _nbytes(len(hh) * width, b)
            F[hh, :, jj] = q.astype(np.float32) / qmax * 2.0 ** (code[:, None] / 8.0)
    return A @ np.swapaxes(B, 1, 2), pos


def _encode_aux(x: np.ndarray, bits: int) -> bytes:
    """x: (rows, cols): `bits`-bit signed integers with an fp32 absmax scale per row."""
    qmax = 2 ** (bits - 1) - 1
    s = np.abs(x).max(-1).astype(np.float32)
    q = np.round(x / np.where(s > 0, s, 1.0)[:, None] * qmax).astype(np.int64) + qmax
    return s.tobytes() + _pack(q, bits)


def _decode_aux(buf: memoryview, pos: int, rows: int, cols: int, bits: int) -> tuple[np.ndarray, int]:
    qmax = 2 ** (bits - 1) - 1
    s = np.frombuffer(buf, np.float32, rows, pos)
    pos += 4 * rows
    q = _unpack(buf[pos:], rows * cols, bits).reshape(rows, cols) - qmax
    return q.astype(np.float32) / qmax * s[:, None], pos + _nbytes(rows * cols, bits)


def encode(cache: M.Cache, gain: np.ndarray, theta: float = 3e-3, gamma: float = 1.0, lo: int = 2, hi: int = 8,
           aux_bits: int = 8, compress: bool = True, stats: dict | None = None) -> bytes:
    """One sequence's state (a batch-1 Cache) as bytes. theta: the rate knob (larger = smaller file).
    gamma = 0 drops the decay weighting (the control). compress: zlib over the packed stream."""
    L = len(cache)
    if cache[0].ssm.shape[0] != 1:
        raise ValueError("encode takes one sequence: a batch-1 cache")
    if gain.shape != (L, cache[0].ssm.shape[1]):
        raise ValueError(f"gain {gain.shape} does not match the state ({L}, {cache[0].ssm.shape[1]})")
    _, H, P, N = cache[0].ssm.shape
    R, S = cache[0].k.shape[1], cache[0].angle.shape[-1]
    head = {"L": L, "H": H, "P": P, "N": N, "R": R, "S": S, "lo": lo, "hi": hi, "aux_bits": aux_bits,
            "dtypes": [_dtype_name(a) for a in cache[0].arrays()]}
    parts, rank, sizes = [], [], {"ssm": 0, "aux": 0}
    for l, st in enumerate(cache):
        ang, ssm, k, v = (np.array(a.astype(mx.float32))[0] for a in st.arrays())
        blob, bits = _encode_ssm(ssm, np.asarray(gain[l], np.float64), theta, gamma, lo, hi)
        ang = np.round(np.mod(ang.astype(np.float64), TWO_PI) / TWO_PI * 65536).astype(np.int64) % 65536
        aux = _pack(ang, 16) + _encode_aux(k.reshape(R * H, N), aux_bits) + _encode_aux(v, aux_bits)
        parts += [blob, aux]
        rank.append((bits > 0).sum(-1))
        sizes["ssm"] += len(blob)
        sizes["aux"] += len(aux)
    body = b"".join(parts)
    if stats is not None:
        stats.update(rank=np.stack(rank), raw_bytes=len(body), **sizes)
    hj = json.dumps(head).encode()
    return MAGIC + HEADER.pack(int(compress), len(hj)) + hj + (zlib.compress(body, 6) if compress else body)


def decode(blob: bytes) -> M.Cache:
    """The Cache (batch 1) a blob from `encode` holds, with the original dtypes."""
    if blob[:len(MAGIC)] != MAGIC:
        raise ValueError("not a state checkpoint")
    compressed, n = HEADER.unpack_from(blob, len(MAGIC))
    o = len(MAGIC) + HEADER.size
    hd = json.loads(blob[o:o + n])
    body = blob[o + n:]
    buf = memoryview(zlib.decompress(body) if compressed else body)
    L, H, P, N, R, S = (hd[k] for k in "LHPNRS")
    dt = [_DTYPES[d] for d in hd["dtypes"]]
    pos, out = 0, []
    for _ in range(L):
        ssm, pos = _decode_ssm(buf, pos, H, P, N, hd["lo"], hd["hi"])
        ang = _unpack(buf[pos:], H * S, 16).reshape(H, S).astype(np.float32) * np.float32(TWO_PI / 65536)
        pos += _nbytes(H * S, 16)
        k, pos = _decode_aux(buf, pos, R * H, N, hd["aux_bits"])
        v, pos = _decode_aux(buf, pos, H, P, hd["aux_bits"])
        arrs = (ang[None], ssm[None], k.reshape(1, R, H, N), v[None])
        out.append(M.LayerState(*(mx.array(a).astype(d) for a, d in zip(arrs, dt))))
    return tuple(out)


def dense_bytes(cache: M.Cache) -> int:
    """The state as it is held in memory (per sequence)."""
    return sum(a.nbytes for st in cache for a in st.arrays()) // cache[0].ssm.shape[0]
