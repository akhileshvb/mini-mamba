"""Certified exact greedy argmax from a quantized lm_head.

Greedy and speculative decoding need only argmax_j w_j·h of the lm_head, not the logits. Reading
the bf16 lm_head (128256 x 2048, 17.6% of the 1.5B model's bytes) costs ~2.3 ms per step. Instead:

  a_j = q_j·h  + (Δ_j U)(Uᵀh)          q_j: the row at `bits` (fp16 scales), Δ_j = w_j - q_j exactly
  |w_j·h - a_j| <= b_j = r_j ‖h⊥‖ + fp terms,   r_j = ‖Δ_j (I - UUᵀ)‖,  h⊥ = (I - UUᵀ) h

U (D x k, orthonormal) spans the top principal directions of the final hidden states h. They are
strongly concentrated (1.5B: 8 directions hold all but ~15% of ‖h‖), so the quantization error is
taken exactly along U and only the small rest h⊥ is bounded (Cauchy-Schwarz). Every token whose upper
bound a_j + b_j is below the best lower bound max_i (a_i - b_i) cannot be the argmax; the few left
(1.5B, W8, k = 32: median 1, at most ~50 on held-out
prompts of every category) are rescored exactly (fp32 dot products of the bf16 rows). The result is
the fp32 argmax of the bf16 lm_head, guaranteed: if more than `max_cand` tokens survive, `ok` is False
and the caller falls back to the full lm_head.

fp terms (input h rounded to fp16, fp16 output of the quantized matmul, fp32 accumulation):
  ‖q_j‖ ‖h - fp16(h)‖ + 2^-10 |a_j| + 2e-4 ‖q_j‖ ‖h‖
i.e. 2x the standard bounds (unit roundoff 2^-11 for the fp16 output; n·u_fp32 ≈ 1.2e-4 for a
length-2048 fp32 accumulation, against Σ|q_i h_i| <= ‖q‖‖h‖). On real data MLX's quantized matmul stays
within 0.37x of the un-doubled envelope.
"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np

from mamba3 import model as M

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
        """W: the lm_head (V, D) as the model stores it (the truth: fp32 dot products of its rows);
        U: (D, k) orthonormal directions."""
        self.W, self.bits, self.group_size, self.max_cand = W, bits, group_size, max_cand
        self.U = mx.array(U.astype(np.float32))
        self.wq, self.sc, self.bi = mx.quantize(W.astype(mx.float16), group_size=group_size, bits=bits)
        mx.eval(self.wq, self.sc, self.bi)
        A, r, qn = [], [], []
        for s in range(0, W.shape[0], chunk):          # exact error rows, a chunk at a time (fp32)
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
        self.r = mx.concatenate(r) * (1 + 1e-5) + 1e-7  # rounded up: the bound must hold despite fp32 norms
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
        # the margins (1 + 1e-5, + 1e-6, + 1e-5) round each fp32 term of the bound up, so it stays an upper bound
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
    """U is cached in weights/<model>-mlx/certified_U<k>.npy; computed from the model's own sampled
    final hidden states (scripts/gen_draft_data.py, first shard) when missing."""
    path = Path(f"weights/{model}-mlx/certified_U{k}.npy")
    if path.exists():
        U = np.load(path)
    else:
        f = np.load(Path(data) / model / "feat_0.npy", mmap_mode="r")[:16].reshape(-1, cfg.d_model)
        feats = np.array(mx.array(np.ascontiguousarray(f)).view(mx.bfloat16).astype(F32))
        U = principal_directions(feats, k)
        np.save(path, U)
    return CertifiedHead(W, U, bits=bits, max_cand=max_cand)
