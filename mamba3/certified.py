"""Certified exact greedy argmax from a quantized lm_head.

  a_j = q_j·h  + (Δ_j U)(Uᵀh)          q_j: row at `bits` (fp16 scales), Δ_j = w_j - q_j exactly
  |w_j·h - a_j| <= b_j = r_j ‖h⊥‖ + fp terms,   r_j = ‖Δ_j (I - UUᵀ)‖,  h⊥ = (I - UUᵀ) h

U (D x k, orthonormal): top principal directions of final hidden states, so error along U is exact and
only the small rest h⊥ is bounded (Cauchy-Schwarz). Tokens with a_j + b_j < max_i (a_i - b_i) can't be
the argmax; survivors are rescored exactly (fp32 dots of bf16 rows). Result is the fp32 argmax of the bf16
lm_head; if more than `max_cand` survive, `ok` is False and caller falls back to full lm_head.

fp terms (h rounded to fp16, fp16 matmul output, fp32 accumulation), 2x the standard bounds
(fp16 unit roundoff 2^-11; n·u_fp32 ≈ 1.2e-4 for length-2048 sum, Σ|q_i h_i| <= ‖q‖‖h‖):
  ‖q_j‖ ‖h - fp16(h)‖ + 2^-10 |a_j| + 2e-4 ‖q_j‖ ‖h‖
"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np

F32 = mx.float32


_COMPACT_SRC = """
    // candidates of row t: every j with ub[t, j] >= lo[t], compacted with an atomic counter
    const uint j = thread_position_in_grid.x;
    const uint t = thread_position_in_grid.y;
    const uint V = ub_shape[1];
    if (j < V && ub[t * V + j] >= lo[t]) {
        const int pos = atomic_fetch_add_explicit(&n[t], 1, memory_order_relaxed);
        if (pos < M) atomic_store_explicit(&idx[t * M + pos], (int)j, memory_order_relaxed);
    }
"""
_compact_kernel = None


def _compact():
    global _compact_kernel
    if _compact_kernel is None:
        _compact_kernel = mx.fast.metal_kernel(name="cert_compact", input_names=["ub", "lo"],
                                               output_names=["idx", "n"], source=_COMPACT_SRC,
                                               atomic_outputs=True)
    return _compact_kernel


def principal_directions(h: np.ndarray, k: int) -> np.ndarray:
    """Top-k eigenvectors of the (uncentered) second moment of hidden states h (n, D)."""
    h = np.asarray(h, np.float64)
    evals, evecs = np.linalg.eigh(h.T @ h / len(h))
    return evecs[:, np.argsort(evals)[::-1][:k]].astype(np.float32)


class CertifiedHead:
    def __init__(self, W: mx.array, U: np.ndarray, bits: int = 8, group_size: int = 64, max_cand: int = 128,
                 chunk: int = 8192):
        """W: lm_head (V, D) as stored (truth = fp32 dots of its rows); U: (D, k) orthonormal."""
        self.W, self.bits, self.group_size, self.max_cand = W, bits, group_size, max_cand
        self.U = mx.array(U.astype(np.float32))
        self.wq, self.sc, self.bi = mx.quantize(W.astype(mx.float16), group_size=group_size, bits=bits)
        mx.eval(self.wq, self.sc, self.bi)
        A, r, qn = [], [], []
        for s in range(0, W.shape[0], chunk):          # exact error rows, chunked (fp32)
            sl = slice(s, s + chunk)
            q = mx.dequantize(self.wq[sl], self.sc[sl].astype(F32), self.bi[sl].astype(F32),
                              group_size=group_size, bits=bits)
            d = W[sl].astype(F32) - q
            a = d @ self.U
            res = d - a @ self.U.T
            A.append(a)
            r.append(mx.sqrt(mx.sum(res * res, -1)))
            qn.append(mx.sqrt(mx.sum(q * q, -1)))
            mx.eval(A[-1], r[-1], qn[-1])
        self.A = mx.concatenate(A)                     # (V, k) fp32
        self.r = mx.concatenate(r) * (1 + 1e-5) + 1e-7  # rounded up so bound holds despite fp32 norms
        self.qn = mx.concatenate(qn)
        mx.eval(self.A, self.r, self.qn)

    @classmethod
    def from_features(cls, W, feats: np.ndarray, k: int = 32, **kw) -> "CertifiedHead":
        return cls(W, principal_directions(feats, k), **kw)

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for a in (self.wq, self.sc, self.bi, self.A, self.r, self.qn, self.U))

    def __call__(self, h: mx.array):
        """h: (T, D) final hidden states. Returns (argmax (T,) int32, ok (T,) bool, n_candidates (T,))."""
        h = h.astype(F32)
        h16 = h.astype(mx.float16)
        c = h @ self.U
        a = mx.quantized_matmul(h16, self.wq, self.sc, self.bi, transpose=True, group_size=self.group_size,
                                bits=self.bits).astype(F32) + c @ self.A.T
        hn2 = mx.sum(h * h, -1, keepdims=True)
        # margins (1 + 1e-5, + 1e-6, + 1e-5) round each fp32 term up so bound stays an upper bound
        hperp = mx.sqrt(mx.maximum(hn2 - mx.sum(c * c, -1, keepdims=True), 0.0)) * (1 + 1e-5) + 1e-6
        dh = mx.sqrt(mx.sum(mx.square(h - h16.astype(F32)), -1, keepdims=True))
        b = self.r * hperp + self.qn * (dh + 2e-4 * mx.sqrt(hn2)) + 2.0 ** -10 * mx.abs(a) + 1e-5
        ub = a + b
        lo = mx.max(a - b, -1, keepdims=True)
        m = self.max_cand
        idx, n = _compact()(inputs=[ub, lo[:, 0]], template=[("M", m)], grid=(ub.shape[1], ub.shape[0], 1),
                             threadgroup=(256, 1, 1), output_shapes=[(ub.shape[0], m), (ub.shape[0],)],
                             output_dtypes=[mx.int32, mx.int32], init_value=0)
        valid = mx.arange(m)[None] < n[:, None]
        ex = (self.W[idx].astype(F32) @ h[:, :, None])[..., 0]             # exact rescoring
        ex = mx.where(valid, ex, -mx.inf)
        tok = mx.take_along_axis(idx, mx.argmax(ex, -1)[:, None], -1)[:, 0]
        return tok.astype(mx.int32), n <= m, n


def load_or_build(cfg, W: mx.array, model: str, k: int = 32, bits: int = 8, max_cand: int = 128,
                  data: str = "data/draft_head") -> CertifiedHead:
    """U cached in weights/<model>-mlx/certified_U<k>.npy; if missing, computed from model's own
    sampled final hidden states (scripts/gen_draft_data.py, first shard)."""
    path = Path(f"weights/{model}-mlx/certified_U{k}.npy")
    if path.exists():
        U = np.load(path)
    else:
        f = np.load(Path(data) / model / "feat_0.npy", mmap_mode="r")[:16].reshape(-1, cfg.d_model)
        feats = np.array(mx.array(np.ascontiguousarray(f)).view(mx.bfloat16).astype(F32))
        U = principal_directions(feats, k)
        np.save(path, U)
    return CertifiedHead(W, U, bits=bits, max_cand=max_cand)
