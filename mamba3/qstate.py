"""Quantized recurrent state for the fused decode path (decay-aware precision, eval/state_decay.py).

A layer's ssm state (B, H, P, N) fp32 is stored as one uint32 buffer per sequence, (B, W) words. Head h
gets a block of P rows of N codes at bits[h] in {4, 8, 16} (signed, symmetric), followed by P fp32
row scales (absmax / qmax over the row of N, round-to-nearest-even):

    block(h) = [row 0 codes | row 1 codes | ... | row P-1 codes | P scales],  N * bits / 32 words per row

so every row starts on a 16 B boundary (128 B for int8). `offsets[h]` is the block's first word.

Enabled per layer by `attach(p, cfg, bits)`, which stores the layout in the params under
f"{prefix}.state_layout"; kernels.mixer_step_fused then runs `step_q` instead of its own main kernel.
The step is the split decode path (kernels._DECODE_PREP_SRC for q/k, angle and k) plus a main kernel
that dequantizes a row, does the fused kernel's §5-§6 update and readout, and re-quantizes the new
row. The readout uses the unquantized new row (what is stored is the quantized one), as the fake-quant
hook "<mixer>.state.ssm" does in mamba3/model.py, so `step_q` computes the same function as
eval.state_decay's row-scale RTN fake quant up to summation order.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

_CODEC = """
// codes of the NPT = 4 columns 4 * lane .. 4 * lane + 3 of one row; d = row word pointer
inline void load_row(const device uint* d, int bits, uint lane, thread float* c) {
    if (bits == 8) {
        uint w = d[lane];
        for (int j = 0; j < 4; ++j) c[j] = float(int(w << (24 - 8 * j)) >> 24);
    } else if (bits == 4) {
        uint w = uint(((const device ushort*)d)[lane]);
        for (int j = 0; j < 4; ++j) c[j] = float(int(w << (28 - 4 * j)) >> 28);
    } else {
        uint w0 = d[2 * lane], w1 = d[2 * lane + 1];
        c[0] = float(int(w0 << 16) >> 16); c[1] = float(int(w0) >> 16);
        c[2] = float(int(w1 << 16) >> 16); c[3] = float(int(w1) >> 16);
    }
}
inline void store_row(device uint* d, int bits, uint lane, thread const int* q) {
    if (bits == 8) {
        d[lane] = (uint(q[0]) & 0xFFu) | ((uint(q[1]) & 0xFFu) << 8) | ((uint(q[2]) & 0xFFu) << 16) | ((uint(q[3]) & 0xFFu) << 24);
    } else if (bits == 4) {
        ((device ushort*)d)[lane] = ushort((uint(q[0]) & 0xFu) | ((uint(q[1]) & 0xFu) << 4) | ((uint(q[2]) & 0xFu) << 8) | ((uint(q[3]) & 0xFu) << 12));
    } else {
        d[2 * lane] = (uint(q[0]) & 0xFFFFu) | (uint(q[1]) << 16);
        d[2 * lane + 1] = (uint(q[2]) & 0xFFFFu) | (uint(q[3]) << 16);
    }
}
// quantize 4 values of a row: absmax over the simdgroup's row, symmetric, round to nearest even
inline float quant_row(thread const float* s, int bits, thread int* q) {
    float m = 0.0f;
    for (int j = 0; j < 4; ++j) m = metal::max(m, metal::abs(s[j]));
    m = simd_max(m);
    const float qmax = float((1 << (bits - 1)) - 1);
    const float delta = metal::max(m, 1e-30f) / qmax;
    for (int j = 0; j < 4; ++j) q[j] = int(metal::clamp(metal::rint(s[j] / delta), -qmax, qmax));
    return delta;
}
inline uint k_hash(uint x) {             // lowbias32 (Wellons): a well-mixed 32-bit integer hash
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}
// stochastic rounding: floor(s / delta + u), u ~ U[0, 1) from a hash of (seed, column); unbiased
inline float quant_row_sr(thread const float* s, int bits, thread int* q, uint seed) {
    float m = 0.0f;
    for (int j = 0; j < 4; ++j) m = metal::max(m, metal::abs(s[j]));
    m = simd_max(m);
    const float qmax = float((1 << (bits - 1)) - 1);
    const float delta = metal::max(m, 1e-30f) / qmax;
    for (int j = 0; j < 4; ++j) {
        const float u = float(k_hash(seed + uint(j) * 0x9e3779b9u) >> 8) * (1.0f / 16777216.0f);
        q[j] = int(metal::clamp(metal::floor(s[j] / delta + u), -qmax, qmax));
    }
    return delta;
}
"""

_MAINQ_SRC = """
    // as kernels._DECODE_MAIN_SRC, with lane-contiguous columns and a quantized state row
    const uint lane = thread_index_in_simdgroup;
    const uint pg = thread_position_in_grid.y;
    const uint bh = thread_position_in_grid.z;
    const uint b = bh / H;
    const uint h = bh % H;
    constexpr int NPT = 4;
    const device auto* row = zxbc + b * DIN;

    const float dt = k_softplus(float(row[OFF_DT + h]) + float(dt_bias[h]));
    const float a_raw = float(row[OFF_A + h]);
    const float ht = metal::max(a_raw, 0.0f) + 1.0f / (1.0f - metal::min(a_raw, 0.0f));
    const float A = metal::min(-ht, -consts[0]);
    const float trap = k_sigmoid(float(row[OFF_TRAP + h]));
    const float alpha = metal::precise::exp(A * dt);
    const float beta = (1.0f - trap) * dt * alpha;
    const float gamma = trap * dt;

    int col[NPT];
    for (int j = 0; j < NPT; ++j) col[j] = int(lane) * NPT + j;
    // q_r, k_r and the previous k_r of this (batch, head), shared by the threadgroup's simdgroups (all
    // the same head) in threadgroup memory: in registers (3 R NPT floats per lane) they cap occupancy
    // at R = 4 (MIMO 187M, batch 128: 1.86 -> 1.25 ms per layer, bit-identical)
    threadgroup float ksh[R * N], qsh[R * N], psh[R * N];
    {
        const uint tid = thread_index_in_threadgroup;
        const uint nthr = threads_per_threadgroup.x * threads_per_threadgroup.y;
        for (uint i = tid; i < uint(R * N); i += nthr) {
            const uint r = i / N, n = i % N;
            ksh[i] = kq_in[((b * 2 * R + r) * H + h) * N + n];
            qsh[i] = kq_in[((b * 2 * R + R + r) * H + h) * N + n];
            psh[i] = float(k_in[((b * R + r) * H + h) * N + n]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float Dh = float(Dp[h]);
    const int bits = layout[2 * h];
    const uint words_row = uint(N * bits / 32);
    const uint blk = uint(b) * W + uint(layout[2 * h + 1]);
    const device uint* src = sq_in + blk;
    device uint* dst = sq_out + blk;

    for (int pi = 0; pi < RPS; ++pi) {
        const uint p = pg * RPS + pi;
        const float xp = XSEP ? xin[(b * H + h) * P + p] : float(row[E + h * P + p]);
        const float zp = float(row[h * P + p]);
        const float vp = float(v_in[(b * H + h) * P + p]);
        float xr[R], vr[R];
        for (int r = 0; r < R; ++r) {
            float m = float(mimo_x[(h * R + r) * P + p]);
            xr[r] = xp * m;
            vr[r] = vp * m;
        }
        float c[NPT];
        load_row(src + p * words_row, bits, lane, c);
        const float scale = as_type<float>(src[P * words_row + p]);
        float s[NPT];
        float acc[R];
        for (int r = 0; r < R; ++r) acc[r] = 0.0f;
        for (int j = 0; j < NPT; ++j) {
            float prev = 0.0f, cur = 0.0f;
            for (int r = 0; r < R; ++r) {
                prev += vr[r] * psh[r * N + col[j]];
                cur += xr[r] * ksh[r * N + col[j]];
            }
            s[j] = alpha * (c[j] * scale) + beta * prev + gamma * cur;
            for (int r = 0; r < R; ++r) acc[r] += s[j] * qsh[r * N + col[j]];
        }
        int q[NPT];
        // seed: the row's position and this token's x, dt for the row (fresh noise every step; no stored RNG state)
        const uint seed = k_hash(((uint(b) * H + h) * P + p) * 32u + lane) ^ k_hash(as_type<uint>(xp) ^ (as_type<uint>(dt) * 0x85ebca6bu));
        const float delta = STOCH ? quant_row_sr(s, bits, q, seed) : quant_row(s, bits, q);
        store_row(dst + p * words_row, bits, lane, q);
        if (lane == 0) dst[P * words_row + p] = as_type<uint>(delta);

        float y = 0.0f;
        for (int r = 0; r < R; ++r) {
            float yr = simd_sum(acc[r]) + Dh * xr[r];
            float zr = zp * float(mimo_z[(h * R + r) * P + p]);
            yr = yr * (zr * k_sigmoid(zr));
            y += yr * float(mimo_o[(h * R + r) * P + p]);
        }
        if (lane == 0) {
            y_out[b * (H * P) + h * P + p] = static_cast<YT>(y);
            v_out[(b * H + h) * P + p] = static_cast<KT>(xp);
        }
    }
"""

_PACK_SRC = """
    const uint lane = thread_index_in_simdgroup;
    const uint p = thread_position_in_grid.y;
    const uint bh = thread_position_in_grid.z;
    const uint b = bh / H;
    const uint h = bh % H;
    const int bits = layout[2 * h];
    const uint words_row = uint(N * bits / 32);
    device uint* dst = out + uint(b) * W + uint(layout[2 * h + 1]);
    float s[4];
    for (int j = 0; j < 4; ++j) s[j] = float(x[((b * H + h) * P + p) * N + 4 * lane + j]);
    int q[4];
    const float delta = quant_row(s, bits, q);
    store_row(dst + p * words_row, bits, lane, q);
    if (lane == 0) dst[P * words_row + p] = as_type<uint>(delta);
"""

_UNPACK_SRC = """
    const uint lane = thread_index_in_simdgroup;
    const uint p = thread_position_in_grid.y;
    const uint bh = thread_position_in_grid.z;
    const uint b = bh / H;
    const uint h = bh % H;
    const int bits = layout[2 * h];
    const uint words_row = uint(N * bits / 32);
    const device uint* src = sq + uint(b) * W + uint(layout[2 * h + 1]);
    float c[4];
    load_row(src + p * words_row, bits, lane, c);
    const float scale = as_type<float>(src[P * words_row + p]);
    for (int j = 0; j < 4; ++j) out[((b * H + h) * P + p) * N + 4 * lane + j] = c[j] * scale;
"""

RPS, TGY = 8, 4
STOCHASTIC = True     # stochastic rounding of the decode writes (pack, i.e. the prefill state, rounds to nearest)
_kernels: dict = {}


@dataclass(frozen=True)
class Layout:
    bits: tuple[int, ...]       # per head, each in {4, 8, 16}
    offsets: tuple[int, ...]    # first word of each head's block
    words: int                  # W, words per sequence
    table: mx.array             # (2H,) int32: bits, offset interleaved (kernel input)

    @property
    def bytes_per_seq(self) -> int:
        return 4 * self.words


def make_layout(bits, P: int, N: int) -> Layout:
    bits = tuple(int(b) for b in bits)
    assert all(b in (4, 8, 16) for b in bits) and N == 128, "codes for 4 / 8 / 16 bits, N = 128 (4 columns per lane)"
    offs, w = [], 0
    for b in bits:
        offs.append(w)
        w += P * N * b // 32 + P
    table = mx.array(np.array([v for pair in zip(bits, offs) for v in pair], np.int32))
    return Layout(bits, tuple(offs), w, table)


def attach(p: dict, cfg, bits: np.ndarray) -> dict:
    """Params with a quantized-state layout for every layer; bits: (n_layer, H) in {4, 8, 16}."""
    q = dict(p)
    for i in range(cfg.n_layer):
        q[f"backbone.layers.{i}.mixer.state_layout"] = make_layout(bits[i], cfg.headdim, cfg.d_state)
    return q


def _kernel(name, inputs, outputs, src):
    if name not in _kernels:
        from mamba3.kernels import _HEADER
        _kernels[name] = mx.fast.metal_kernel(name=f"mamba3_qstate_{name}", input_names=inputs, output_names=outputs,
                                              header=_HEADER + _CODEC, source=src)
    return _kernels[name]


def pack(x: mx.array, lay: Layout) -> mx.array:
    """(B, H, P, N) float -> (B, W) uint32."""
    B, H, P, N = x.shape
    k = _kernel("pack", ["x", "layout"], ["out"], _PACK_SRC)
    return k(inputs=[x.astype(mx.float32), lay.table], template=[("H", H), ("P", P), ("N", N), ("W", lay.words)],
             grid=(32, P, B * H), threadgroup=(32, 1, 1), output_shapes=[(B, lay.words)], output_dtypes=[mx.uint32],
             init_value=0)[0]


def unpack(sq: mx.array, lay: Layout, H: int, P: int, N: int) -> mx.array:
    """(B, W) uint32 -> (B, H, P, N) fp32 (dequantized)."""
    B = sq.shape[0]
    k = _kernel("unpack", ["sq", "layout"], ["out"], _UNPACK_SRC)
    return k(inputs=[sq, lay.table], template=[("H", H), ("P", P), ("N", N), ("W", lay.words)],
             grid=(32, P, B * H), threadgroup=(32, 1, 1), output_shapes=[(B, H, P, N)], output_dtypes=[mx.float32])[0]


def pack_cache(cfg, p: dict, cache) -> tuple:
    """A cache with fp32 ssm states -> the same cache with each layer's ssm packed by its layout."""
    from mamba3 import model as M
    return tuple(M.LayerState(angle=st.angle, ssm=pack(st.ssm, p[f"backbone.layers.{i}.mixer.state_layout"]),
                              k=st.k, v=st.v) for i, st in enumerate(cache))


def step_q(main_inputs: dict, lay: Layout, template: list, Bsz: int, H: int, P: int, N: int, st_ssm: mx.array, prec,
           kv_dtype):
    """Main kernel of the quantized-state split decode. Returns y (B, H*P), packed ssm (B, W), v (B, H, P)."""
    assert P % (RPS * TGY) == 0
    k = _kernel("main", ["zxbc", "xin", "kq_in", "sq_in", "k_in", "v_in", "dt_bias", "Dp", "mimo_x", "mimo_z",
                         "mimo_o", "consts", "layout"], ["y_out", "sq_out", "v_out"], _MAINQ_SRC)
    i = main_inputs
    return k(inputs=[i["zxbc"], i["xin"], i["kq"], st_ssm, i["k_in"], i["v_in"], i["dt_bias"], i["D"], i["mimo_x"],
                     i["mimo_z"], i["mimo_o"], i["consts"], lay.table],
             template=[*template, ("W", lay.words), ("RPS", RPS), ("STOCH", STOCHASTIC)],
             grid=(32, P // RPS, Bsz * H), threadgroup=(32, TGY, 1),
             output_shapes=[(Bsz, H * P), (Bsz, lay.words), (Bsz, H, P)],
             output_dtypes=[prec.dtype, mx.uint32, kv_dtype])
