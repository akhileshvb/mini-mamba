"""A quantized matmul for a few rows (2-8 tokens: the speculative verify) that reads each weight once.

MLX's quantized_matmul keeps its batch-1 cost up to 2 rows at W4 (4 at W8) and then grows about
linearly (W4, 8832 x 2048: 46 us at 1-2 rows, 64 at 4, 94 at 6, 121 at 8), so a verify of 4-8 tokens
loses most of what W4 saves. Here each 32-lane simdgroup owns ROWS output rows; every lane streams
16-byte chunks of the packed weights (one load per row, shared by all M input rows) and accumulates,
per chunk (which lies inside one 64-column group), Σ q·x and Σ x, so the affine dequantization is
s Σ q·x + b Σ x per group. fp32 accumulation, then a simdgroup reduction.

Weights: MLX's affine group quantization (mx.quantize, group 64, LSB-first packing in uint32), the
mamba3.model.QWeight layout.

Status: experimental, not wired into model._lin. It wins on one hot matrix (8832 x 2048, 8 rows: 137 us
against MLX's 275) but loses inside the real W4 verify, where the weights are streamed from memory
(siso-1.5b, 4 rows: 8.2 ms against 6.9; 8 rows: 12.9 against 11.9), and K = 6144 at 8 rows is 3x slower.
"""

from __future__ import annotations

import mlx.core as mx

MAX_ROWS = 8
ROWS = 4            # output rows per simdgroup
SG = 4              # simdgroups per threadgroup

_SRC = r"""
    const uint lane = thread_position_in_threadgroup.x;
    const uint row0 = thread_position_in_grid.y * ROWS;
    const int K = x_shape[1];
    const int N = scales_shape[0];
    constexpr int VPW = 32 / BITS;                 // values per uint32
    constexpr int VPC = 4 * VPW;                   // values per 16-byte chunk
    constexpr uint MASK = (1u << BITS) - 1u;
    const int wpr = K / VPW;                       // words per weight row
    const int n_chunks = wpr / 4;
    const int gpr = K / 64;                        // groups per row

    float acc[MM][ROWS];
    for (int m = 0; m < MM; ++m) for (int r = 0; r < ROWS; ++r) acc[m][r] = 0.0f;

    for (int c = lane; c < n_chunks; c += 32) {
        const int col0 = c * VPC;
        const int g = col0 / 64;
        uint4 w[ROWS];
        float s[ROWS], b[ROWS];
        for (int r = 0; r < ROWS; ++r) {
            const uint row = min(row0 + r, (uint)(N - 1));
            w[r] = ((const device uint4*)(wq + row * wpr))[c];
            s[r] = float(scales[row * gpr + g]);
            b[r] = float(biases[row * gpr + g]);
        }
        for (int t = 0; t < 4; ++t) {
            float qf[ROWS][VPW];                   // this word's values, unpacked once for all M rows
            for (int r = 0; r < ROWS; ++r)
                for (int i = 0; i < VPW; ++i) qf[r][i] = float((w[r][t] >> (BITS * i)) & MASK);
            for (int m = 0; m < MM; ++m) {
                const device T* xr = x + m * K + col0 + t * VPW;
                float xv[VPW];
                float xw = 0.0f;
                for (int i = 0; i < VPW; ++i) { xv[i] = float(xr[i]); xw += xv[i]; }
                for (int r = 0; r < ROWS; ++r) {
                    float d = 0.0f;
                    for (int i = 0; i < VPW; ++i) d = fma(qf[r][i], xv[i], d);
                    acc[m][r] = fma(s[r], d, fma(b[r], xw, acc[m][r]));
                }
            }
        }
    }
    for (int m = 0; m < MM; ++m) {
        for (int r = 0; r < ROWS; ++r) {
            const float v = simd_sum(acc[m][r]);
            if (lane == 0 && row0 + r < (uint)N) out[m * N + row0 + r] = static_cast<T>(v);
        }
    }
"""

_kernel = None


def _get():
    global _kernel
    if _kernel is None:
        _kernel = mx.fast.metal_kernel(name="qmv_multi", input_names=["x", "wq", "scales", "biases"],
                                       output_names=["out"], source=_SRC)
    return _kernel


def eligible(w, rows: int) -> bool:
    return (2 <= rows <= MAX_ROWS and w.group_size == 64 and w.bits in (4, 8)
            and w.shape[1] % (4 * 32 // w.bits * 32) == 0 or False) if rows >= 2 else False


def qmv_multi(x: mx.array, w, rows: int | None = None) -> mx.array:
    """x (..., K) with prod(...) in [2, MAX_ROWS]; w: a QWeight (N, K). Returns (..., N) in x.dtype."""
    lead = x.shape[:-1]
    K = x.shape[-1]
    x2 = x.reshape(-1, K)
    if x2.dtype not in (mx.bfloat16, mx.float16, mx.float32):
        x2 = x2.astype(mx.float32)
    M = x2.shape[0]
    N = w.shape[0]
    R = rows or (ROWS if M <= 4 else 2)
    out = _get()(inputs=[x2, w.wq, w.scales, w.biases],
                 template=[("T", x2.dtype), ("MM", M), ("ROWS", R), ("BITS", w.bits)],
                 grid=(32, -(-N // R), 1), threadgroup=(32, SG, 1),
                 output_shapes=[(M, N)], output_dtypes=[x2.dtype])[0]
    return out.reshape(*lead, N)
