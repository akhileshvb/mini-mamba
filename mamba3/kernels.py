"""Fused Metal kernels for Mamba-3 (SISO and MIMO), opt-in through Precision.kernels (Precision.fused).

decode: `mixer_step_fused` replaces mixer_step §2-§6 (model.py) with one kernel per layer. in_proj
  and out_proj stay MLX matmuls (or quantized_matmul). The kernel reads the unsplit in_proj row and
  the cached state and writes y, the new state and k/v: B/C RMSNorm, biases, dt/A/trap, angle
  accumulation and rotation, the trapezoidal update with the R-rank outer products, the per-rank
  readout, the z gate and the rank down-projection. None of the ~30 intermediates of the op-by-op
  path are materialized.
  Layout (as mlx-lm's Mamba-2 ssm_update kernel): one simdgroup per (batch, head, state row p); lane
  l owns NPT = N/32 state columns. Rotation pairs stay inside a lane: SISO rotates interleaved pairs
  (2i, 2i+1), so a lane owns the contiguous columns l*NPT + j; MIMO rotates halves (i, N/2 + i), so a
  lane owns the strided columns l + 32 j. The TGY rows of a threadgroup are one head: they compute
  the normalized, rotated q_r / k_r once into threadgroup memory.

prefill: mixer_chunked keeps §1-§4 prep in MLX (in_proj, B/C norms on the compact (L, R, N), dt, A,
  trap, angle cumsum) and hands the rest to
  `qk_rotate`        per-head bias + rotation of B/C, written once as (B, L, R, H, N);
  `chunk_scan_mma`   the chunked scan on simdgroup 8x8 MMA (scores, carried-state readout, causal
                     product, state update), same-token term, gate and rank sum; writes only y and
                     the final state (MIMO 4096 tokens: peak memory 2.2 -> 1.1 GB vs op-by-op);
  `chunk_scan_mma_qk` the default: the MMA scan with q/k built inside it from the compact B/C and
                     cos/sin of the angles, so the per-head q/k never reach device memory (MIMO 4096
                     tokens: peak 1.10 -> 0.77 GB vs materialized q/k, ~5% faster);
  `chunk_scan_fused` the scalar version (fallback when 32 % R != 0, e.g. a rank-3 truncated layer).
  PREFILL_SCAN selects one explicitly ("mma_qk" | "mma" | "scalar"); "auto" picks the first that fits.

Numerics are model.py's (fp32 compute, same formulas); only summation order differs (and the scan's
chunk length, 32 // R tokens). Not supported, so the caller falls back to the op-by-op path:
CUDA-rounding emulation flags, quant hooks, an x_rot kept through the SSM (SISO; MIMO's is undone
right after in_proj and supported), the state-dim rotations of mamba3/quant.py, record, ngroups != 1.
Quantized Linears (QWeight, mx.quantized_matmul) and the online residual rotation are outside the
fused part and work unchanged.
"""

from __future__ import annotations

import mlx.core as mx

from mamba3 import model as M

_HEADER = """
inline float k_log1p(float x) {          // Goldberg: accurate for small x without a log1p builtin
    float u = 1.0f + x;
    return (u == 1.0f) ? x : metal::precise::log(u) * (x / (u - 1.0f));
}
inline float k_sigmoid(float x) { return 1.0f / (1.0f + metal::precise::exp(-x)); }
inline float k_softplus(float x) {       // torch softplus, threshold 20
    return x > 20.0f ? x : k_log1p(metal::precise::exp(metal::min(x, 20.0f)));
}
constant constexpr float K_PI = 3.14159265358979323846f;
constant constexpr float K_TWO_PI = 6.28318530717958647692f;
"""

_DECODE_SRC = """
    const uint lane = thread_index_in_simdgroup;
    const uint p = thread_position_in_grid.y;
    const uint bh = thread_position_in_grid.z;
    const uint b = bh / H;
    const uint h = bh % H;
    constexpr int NPT = N / 32;
    constexpr int HALF = N / 2;

    const device auto* row = zxbc + b * DIN;

    // §2 per-head scalars
    const float dt = k_softplus(float(row[OFF_DT + h]) + float(dt_bias[h]));
    const float a_raw = float(row[OFF_A + h]);
    const float ht = metal::max(a_raw, 0.0f) + 1.0f / (1.0f - metal::min(a_raw, 0.0f));
    const float A = metal::min(-ht, -consts[0]);
    const float trap = k_sigmoid(float(row[OFF_TRAP + h]));
    const float alpha = metal::precise::exp(A * dt);
    const float beta = (1.0f - trap) * dt * alpha;
    const float gamma = trap * dt;

    // columns owned by this lane
    int col[NPT];
    for (int j = 0; j < NPT; ++j) col[j] = PAIRWISE ? int(lane) * NPT + j : int(lane) + 32 * j;

    // §4 angles for the rotated columns this lane owns (pair index i < S); unwrapped for the rotation
    float cs[NPT], sn[NPT];
    for (int j = 0; j < NPT; ++j) {
        int i = PAIRWISE ? col[j] / 2 : col[j];
        bool rot = PAIRWISE ? (i < S) : (col[j] < HALF && i < S);
        float ang = 0.0f;
        if (rot) {
            float inc = (K_PI * metal::precise::tanh(float(row[OFF_ANG + i]))) * dt;
            ang = float(angle_in[(b * H + h) * S + i]) + inc;
        }
        cs[j] = rot ? metal::precise::cos(ang) : 1.0f;
        sn[j] = rot ? metal::precise::sin(ang) : 0.0f;
    }

    // §3 B/C RMSNorm (+ weight), bias, §4 rotation. Shared by the TGY rows of this threadgroup
    // (same head): simdgroup sg computes tasks sg, sg + TGY, ... of the 2R (k_r, q_r) vectors.
    threadgroup float kq_sh[2 * R * N];
    const uint sg = thread_position_in_threadgroup.y;
    const bool first_tile = (p - sg) == 0;
    for (uint task = sg; task < uint(2 * R); task += TGY) {
        const bool isq = task >= uint(R);
        const int r = int(task) % R;
        const uint off = (isq ? OFF_C : OFF_B) + r * N;
        float v[NPT];
        float ss = 0.0f;
        for (int j = 0; j < NPT; ++j) {
            v[j] = float(row[off + col[j]]);
            ss += v[j] * v[j];
        }
        ss = simd_sum(ss);
        const float rs = metal::precise::rsqrt(ss / float(N) + consts[1]);
        for (int j = 0; j < NPT; ++j) {
            const float w = isq ? float(cn_w[col[j]]) : float(bn_w[col[j]]);
            const float bias = isq ? float(c_bias[(h * R + r) * N + col[j]]) : float(b_bias[(h * R + r) * N + col[j]]);
            v[j] = v[j] * rs * w + bias;
        }
        // rotate: pair partner is j + 1 (PAIRWISE, contiguous) or j + NPT/2 (halves, strided)
        for (int j = 0; j < NPT; ++j) {
            bool first = PAIRWISE ? (j % 2 == 0) : (j < NPT / 2);
            if (!first) continue;
            int jp = PAIRWISE ? j + 1 : j + NPT / 2;
            float c = cs[j], s = sn[j], a0 = v[j], a1 = v[jp];
            v[j] = a0 * c - a1 * s;
            v[jp] = a0 * s + a1 * c;
        }
        for (int j = 0; j < NPT; ++j) {
            kq_sh[(int(isq) * R + r) * N + col[j]] = v[j];
            if (!isq && first_tile)
                k_out[((b * R + r) * H + h) * N + col[j]] = static_cast<KT>(v[j]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float kk[R][NPT], qq[R][NPT];
    for (int r = 0; r < R; ++r)
        for (int j = 0; j < NPT; ++j) {
            kk[r][j] = kq_sh[r * N + col[j]];
            qq[r][j] = kq_sh[(R + r) * N + col[j]];
        }

    // §5 trapezoidal update: S = alpha S + beta sum_r v_r (x) k_prev,r + gamma sum_r x_r (x) k_r
    const float xp = XSEP ? xin[(b * H + h) * P + p] : float(row[E + h * P + p]);   // XSEP: x after undoing x_rot
    const float zp = float(row[h * P + p]);
    const float vp = float(v_in[(b * H + h) * P + p]);
    float xr[R], vr[R];
    for (int r = 0; r < R; ++r) {
        float m = float(mimo_x[(h * R + r) * P + p]);
        xr[r] = xp * m;
        vr[r] = vp * m;
    }
    const uint sbase = ((b * H + h) * P + p) * N;
    float st[NPT];
    float acc[R];
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    for (int j = 0; j < NPT; ++j) {
        float prev = 0.0f, cur = 0.0f;
        for (int r = 0; r < R; ++r) {
            prev += vr[r] * float(k_in[((b * R + r) * H + h) * N + col[j]]);
            cur += xr[r] * kk[r][j];
        }
        float s = alpha * float(ssm_in[sbase + col[j]]) + beta * prev + gamma * cur;
        st[j] = s;
        ssm_out[sbase + col[j]] = static_cast<ST>(s);
        for (int r = 0; r < R; ++r) acc[r] += s * qq[r][j];
    }

    // §6 readout, D skip, z gate, rank down-projection
    float y = 0.0f;
    const float Dh = float(Dp[h]);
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

    // row p == 0 writes the per-head angle state (k was written above)
    if (p == 0) {
        for (uint i = lane; i < uint(S); i += 32) {
            float inc = (K_PI * metal::precise::tanh(float(row[OFF_ANG + i]))) * dt;
            float ang = float(angle_in[(b * H + h) * S + i]) + inc;
            if (WRAP) ang = ang - K_TWO_PI * metal::floor(ang / K_TWO_PI);
            angle_out[(b * H + h) * S + i] = static_cast<ST>(ang);
        }
    }
"""

_decode_kernel = None
TGY = 8   # state rows per threadgroup (P % TGY == 0); they share one head's normalized, rotated q/k

# Split decode (batch >= SPLIT_MIN_BATCH): the fused kernel's per-head prep (dt, angles, B/C norm,
# bias, rotation) runs once per (batch, head, q/k vector) in a small prep kernel that writes q/k to
# device memory, instead of once per TGY-row threadgroup (P / TGY = 8 times per head). Same
# arithmetic in the same order, so the outputs are bit-identical to the fused kernel. At batch 128
# (MIMO 187M) the repeated prep is about half of the fused kernel's time.
_DECODE_PREP_SRC = """
    const uint lane = thread_index_in_simdgroup;
    const uint task = thread_position_in_grid.y;     // 0..2R-1: k_0..k_{R-1}, q_0..q_{R-1}
    const uint bh = thread_position_in_grid.z;
    const uint b = bh / H;
    const uint h = bh % H;
    constexpr int NPT = N / 32;
    constexpr int HALF = N / 2;
    const device auto* row = zxbc + b * DIN;
    const float dt = k_softplus(float(row[OFF_DT + h]) + float(dt_bias[h]));

    int col[NPT];
    for (int j = 0; j < NPT; ++j) col[j] = PAIRWISE ? int(lane) * NPT + j : int(lane) + 32 * j;
    float cs[NPT], sn[NPT];
    for (int j = 0; j < NPT; ++j) {
        int i = PAIRWISE ? col[j] / 2 : col[j];
        bool rot = PAIRWISE ? (i < S) : (col[j] < HALF && i < S);
        float ang = 0.0f;
        if (rot) {
            float inc = (K_PI * metal::precise::tanh(float(row[OFF_ANG + i]))) * dt;
            ang = float(angle_in[(b * H + h) * S + i]) + inc;
        }
        cs[j] = rot ? metal::precise::cos(ang) : 1.0f;
        sn[j] = rot ? metal::precise::sin(ang) : 0.0f;
    }

    const bool isq = task >= uint(R);
    const int r = int(task) % R;
    const uint off = (isq ? OFF_C : OFF_B) + r * N;
    float v[NPT];
    float ss = 0.0f;
    for (int j = 0; j < NPT; ++j) {
        v[j] = float(row[off + col[j]]);
        ss += v[j] * v[j];
    }
    ss = simd_sum(ss);
    const float rs = metal::precise::rsqrt(ss / float(N) + consts[1]);
    for (int j = 0; j < NPT; ++j) {
        const float w = isq ? float(cn_w[col[j]]) : float(bn_w[col[j]]);
        const float bias = isq ? float(c_bias[(h * R + r) * N + col[j]]) : float(b_bias[(h * R + r) * N + col[j]]);
        v[j] = v[j] * rs * w + bias;
    }
    for (int j = 0; j < NPT; ++j) {
        bool first = PAIRWISE ? (j % 2 == 0) : (j < NPT / 2);
        if (!first) continue;
        int jp = PAIRWISE ? j + 1 : j + NPT / 2;
        float c = cs[j], s = sn[j], a0 = v[j], a1 = v[jp];
        v[j] = a0 * c - a1 * s;
        v[jp] = a0 * s + a1 * c;
    }
    for (int j = 0; j < NPT; ++j) {
        kq_out[((b * 2 * R + task) * H + h) * N + col[j]] = v[j];
        if (!isq)
            k_out[((b * R + r) * H + h) * N + col[j]] = static_cast<KT>(v[j]);
    }

    if (task == 0) {
        for (uint i = lane; i < uint(S); i += 32) {
            float inc = (K_PI * metal::precise::tanh(float(row[OFF_ANG + i]))) * dt;
            float ang = float(angle_in[(b * H + h) * S + i]) + inc;
            if (WRAP) ang = ang - K_TWO_PI * metal::floor(ang / K_TWO_PI);
            angle_out[(b * H + h) * S + i] = static_cast<ST>(ang);
        }
    }
"""


_DECODE_MAIN_SRC = """
    // One simdgroup does RPS state rows of one (batch, head): q_r, k_r and the previous k_r are
    // loaded into registers once and reused across the rows. Per row the arithmetic is the fused
    // kernel's §5-§6 in the same order.
    const uint lane = thread_index_in_simdgroup;
    const uint pg = thread_position_in_grid.y;
    const uint bh = thread_position_in_grid.z;
    const uint b = bh / H;
    const uint h = bh % H;
    constexpr int NPT = N / 32;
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
    for (int j = 0; j < NPT; ++j) col[j] = PAIRWISE ? int(lane) * NPT + j : int(lane) + 32 * j;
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
        const uint sbase = ((b * H + h) * P + p) * N;
        float acc[R];
        for (int r = 0; r < R; ++r) acc[r] = 0.0f;
        for (int j = 0; j < NPT; ++j) {
            float prev = 0.0f, cur = 0.0f;
            for (int r = 0; r < R; ++r) {
                prev += vr[r] * psh[r * N + col[j]];
                cur += xr[r] * ksh[r * N + col[j]];
            }
            float s = alpha * float(ssm_in[sbase + col[j]]) + beta * prev + gamma * cur;
            ssm_out[sbase + col[j]] = static_cast<ST>(s);
            for (int r = 0; r < R; ++r) acc[r] += s * qsh[r * N + col[j]];
        }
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


_decode_split_kernels = None
SPLIT_MIN_BATCH = 8
TGY_SPLIT = 4   # simdgroups per threadgroup in the main kernel
RPS = 8         # state rows per simdgroup (P % (RPS * TGY_SPLIT) == 0)


def _get_decode_split_kernels():
    global _decode_split_kernels
    if _decode_split_kernels is None:
        prep = mx.fast.metal_kernel(
            name="mamba3_mixer_step_prep",
            input_names=["zxbc", "angle_in", "bn_w", "cn_w", "b_bias", "c_bias", "dt_bias", "consts"],
            output_names=["kq_out", "k_out", "angle_out"], header=_HEADER, source=_DECODE_PREP_SRC)
        main = mx.fast.metal_kernel(
            name="mamba3_mixer_step_main",
            input_names=["zxbc", "xin", "kq_in", "ssm_in", "k_in", "v_in", "dt_bias", "Dp", "mimo_x", "mimo_z",
                         "mimo_o", "consts"],
            output_names=["y_out", "ssm_out", "v_out"], header=_HEADER, source=_DECODE_MAIN_SRC)
        _decode_split_kernels = (prep, main)
    return _decode_split_kernels


def _get_decode_kernel():
    global _decode_kernel
    if _decode_kernel is None:
        _decode_kernel = mx.fast.metal_kernel(
            name="mamba3_mixer_step",
            input_names=["zxbc", "xin", "angle_in", "ssm_in", "k_in", "v_in", "bn_w", "cn_w", "b_bias", "c_bias",
                         "dt_bias", "Dp", "mimo_x", "mimo_z", "mimo_o", "consts"],
            output_names=["y_out", "ssm_out", "angle_out", "k_out", "v_out"],
            header=_HEADER, source=_DECODE_SRC)
    return _decode_kernel


def eligible(cfg, p: dict, prefix: str, prec, quant, record) -> bool:
    """Whether the fused path computes the same function as the op-by-op one for this layer. An x_rot
    (mamba3/quant.py x_rotate) is supported where it is undone right after in_proj (MIMO: mimo_x does
    not commute with it), not where x stays rotated through the SSM (SISO)."""
    _, x_rotated = M.x_rotation(p, prefix)
    return (prec.fused and quant is None and record is None and not x_rotated
            and f"{prefix}.B_norm_rot" not in p and f"{prefix}.C_norm_rot" not in p
            and cfg.ngroups == 1 and cfg.d_state % 64 == 0)


_ones_cache: dict = {}


def _mimo(p: dict, prefix: str, name: str, cfg) -> mx.array:
    """mimo_{x,z,o} as stored (H, R, P), fp32; ones for SISO (multiplying by 1.0 is exact)."""
    w = p.get(f"{prefix}.mimo_{name}")
    if w is not None:
        return w.astype(mx.float32)
    key = (cfg.nheads, cfg.headdim)
    if key not in _ones_cache:
        _ones_cache[key] = mx.ones((cfg.nheads, 1, cfg.headdim), mx.float32)
    return _ones_cache[key]


def _consts(cfg) -> mx.array:
    """[A_floor, bc_norm_eps] (metal_kernel templates take ints, bools and dtypes only)."""
    key = ("consts", cfg.A_floor, cfg.bc_norm_eps)
    if key not in _ones_cache:
        _ones_cache[key] = mx.array([cfg.A_floor, cfg.bc_norm_eps], mx.float32)
    return _ones_cache[key]


def _split_offsets(cfg) -> list[int]:
    """Start column of each in_proj slice (z, x, B, C, dd_dt, dd_A, trap, angles) in the unsplit row."""
    off = [0]
    for s in cfg.split_sizes[:-1]:
        off.append(off[-1] + s)
    return off


def mixer_step_fused(cfg, p: dict, prefix: str, u: mx.array, st, prec, phase: str = "step"):
    """Same contract as model.mixer_step (no quant / record). u: (B, d_model)."""
    Bsz = u.shape[0]
    H, P, N, R, S = cfg.nheads, cfg.headdim, cfg.d_state, cfg.mimo_rank, cfg.num_rope_angles
    w = lambda name: p[f"{prefix}.{name}"]  # noqa: E731
    zxbc = M._lin(u, w("in_proj.weight"), prec)
    sizes = cfg.split_sizes
    off = _split_offsets(cfg)
    in_step = phase == "step"
    st_dtype = prec.state_dtype if in_step else mx.float32
    kv_dtype = prec.kv_dtype if in_step else mx.float32
    xrot = p.get(f"{prefix}.x_rot")
    if xrot is not None:      # as mixer_step: x = x' Hm^T per head, before anything reads x
        xin = (zxbc[:, off[1]:off[2]].reshape(Bsz, H, P).astype(mx.float32) @ xrot.T).reshape(Bsz, H * P)
    else:
        xin = _ones_cache.setdefault("dummy", mx.zeros((1,), mx.float32))
    common = [("H", H), ("P", P), ("N", N), ("R", R), ("S", S), ("E", cfg.d_inner), ("DIN", sum(sizes)),
              ("OFF_B", off[2]), ("OFF_C", off[3]), ("OFF_DT", off[4]), ("OFF_A", off[5]),
              ("OFF_TRAP", off[6]), ("OFF_ANG", off[7]), ("PAIRWISE", cfg.rotate_pairwise), ("WRAP", prec.wrap_angles)]
    lay = p.get(f"{prefix}.state_layout")     # mamba3/qstate.py: quantized ssm state
    if lay is not None or Bsz >= SPLIT_MIN_BATCH:
        prep, main = _get_decode_split_kernels()
        f32 = lambda n: w(n).astype(mx.float32)  # noqa: E731
        kq, k, angle = prep(
            inputs=[zxbc, st.angle, f32("B_norm.weight"), f32("C_norm.weight"), f32("B_bias"), f32("C_bias"),
                    f32("dt_bias"), _consts(cfg)],
            template=[("ST", st_dtype), ("KT", kv_dtype), *common],
            grid=(32, 2 * R, Bsz * H), threadgroup=(32, 2 * R, 1),
            output_shapes=[(Bsz, 2 * R, H, N), (Bsz, R, H, N), (Bsz, H, S)],
            output_dtypes=[mx.float32, kv_dtype, st_dtype])
        if lay is not None:
            from mamba3 import qstate
            assert phase == "step", "quantized state: decode only (pack the prefill state with qstate.pack_cache)"
            y, ssm, v = qstate.step_q(
                {"zxbc": zxbc, "xin": xin, "kq": kq, "k_in": st.k, "v_in": st.v, "dt_bias": f32("dt_bias"), "D": f32("D"),
                 "mimo_x": _mimo(p, prefix, "x", cfg), "mimo_z": _mimo(p, prefix, "z", cfg),
                 "mimo_o": _mimo(p, prefix, "o", cfg), "consts": _consts(cfg)},
                lay, [("YT", prec.dtype), ("KT", kv_dtype), *common, ("XSEP", xrot is not None)],
                Bsz, H, P, N, st.ssm, prec, kv_dtype)
            out = M._lin(y, w("out_proj.weight"), prec)
            return out, M.LayerState(angle=angle, ssm=ssm, k=k, v=v)
        y, ssm, v = main(
            inputs=[zxbc, xin, kq, st.ssm, st.k, st.v, f32("dt_bias"), f32("D"), _mimo(p, prefix, "x", cfg),
                    _mimo(p, prefix, "z", cfg), _mimo(p, prefix, "o", cfg), _consts(cfg)],
            template=[("YT", prec.dtype), ("ST", st_dtype), ("KT", kv_dtype), *common, ("RPS", RPS),
                      ("XSEP", xrot is not None)],
            grid=(32, P // RPS, Bsz * H), threadgroup=(32, TGY_SPLIT, 1),
            output_shapes=[(Bsz, H * P), (Bsz, H, P, N), (Bsz, H, P)],
            output_dtypes=[prec.dtype, st_dtype, kv_dtype])
        out = M._lin(y, w("out_proj.weight"), prec)
        return out, M.LayerState(angle=angle, ssm=ssm, k=k, v=v)
    y, ssm, angle, k, v = _get_decode_kernel()(
        inputs=[zxbc, xin, st.angle, st.ssm, st.k, st.v, *(w(n).astype(mx.float32) for n in (
                    "B_norm.weight", "C_norm.weight", "B_bias", "C_bias", "dt_bias", "D")), _mimo(p, prefix, "x", cfg), _mimo(p, prefix, "z", cfg),
                _mimo(p, prefix, "o", cfg), _consts(cfg)],
        template=[("YT", prec.dtype), ("ST", st_dtype), ("KT", kv_dtype),
                  ("H", H), ("P", P), ("N", N), ("R", R), ("S", S), ("E", cfg.d_inner), ("DIN", sum(sizes)),
                  ("OFF_B", off[2]), ("OFF_C", off[3]), ("OFF_DT", off[4]), ("OFF_A", off[5]),
                  ("OFF_TRAP", off[6]), ("OFF_ANG", off[7]), ("PAIRWISE", cfg.rotate_pairwise),
                  ("WRAP", prec.wrap_angles), ("TGY", TGY), ("XSEP", xrot is not None)],
        grid=(32, P, Bsz * H), threadgroup=(32, TGY, 1),
        output_shapes=[(Bsz, H * P), (Bsz, H, P, N), (Bsz, H, S), (Bsz, R, H, N), (Bsz, H, P)],
        output_dtypes=[prec.dtype, st_dtype, st_dtype, kv_dtype, kv_dtype])
    out = M._lin(y, w("out_proj.weight"), prec)
    return out, M.LayerState(angle=angle, ssm=ssm, k=k, v=v)


# ---------------------------------------------------------------------------------------------------
# Chunked scan (prefill): replaces mixer_chunked's chunk loop, same-token term, gate and rank sum.
#
# Threadgroup = (batch, head, tile of PT state rows p); 8 threads per row, thread g of row p owns
# state columns [g*N/8, (g+1)*N/8) in registers. Chunks run in order inside the threadgroup.
# Per chunk of lc tokens (T = lc*R rows, ranks folded into time as row tok*R + r):
#   cs    = cumsum of A*dt over the chunk (threadgroup memory)
#   M     = (q_t . k_s) * [tok_t > tok_s: exp(min(cs_t - cs_s, 0)) * scale_s; tok_t == tok_s: gamma_s; else 0]
#           (T x T, threadgroup memory: the strictly causal scores plus the same-token R x R block)
#   Y     = q_t . S_prev (partial over the thread's columns, reduced over the 8 lanes of the row)
#   y_t,r = exp(cs_t) Y + sum_s M[t, s] x_s,r(s) + D x_t,r;  gate silu(z mimo_z_r); sum_r * mimo_o_r
#   S     = exp(cs_end) S + sum_s x_s,r(s) exp(cs_end - cs_s) scale_s k_s
# Only y (B, L, H*P) and the final state are written to device memory.
# ---------------------------------------------------------------------------------------------------

_SCAN_SRC = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint pl = tid / 8;
    const uint g = tid % 8;
    const uint p = thread_position_in_grid.y * PT + pl;
    const uint bh = thread_position_in_grid.z;
    const uint b = bh / H;
    const uint h = bh % H;
    constexpr int NG = N / 8;
    constexpr int NT = PT * 8;
    const int L = int(dims[0]);

    threadgroup float M_sh[TMAX * TMAX];
    threadgroup float Y_sh[TMAX * PT];
    threadgroup float cs_sh[TMAX];

    float Sreg[NG];
    const uint sbase = ((b * H + h) * P + p) * N + g * NG;
    for (int j = 0; j < NG; ++j) Sreg[j] = S0[sbase + j];

    const float Dh = float(Dp[h]);
    float mxp[R], mzp[R], mop[R];
    for (int r = 0; r < R; ++r) {
        mxp[r] = float(mimo_x[(h * R + r) * P + p]);
        mzp[r] = float(mimo_z[(h * R + r) * P + p]);
        mop[r] = float(mimo_o[(h * R + r) * P + p]);
    }

    for (int c0 = 0; c0 < L; c0 += LC) {
        const int lc = metal::min(LC, L - c0);
        const int T = lc * R;
        if (tid == 0) {
            float acc = 0.0f;
            for (int t = 0; t < lc; ++t) {
                acc += a_l[(b * L + c0 + t) * H + h];
                cs_sh[t] = acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // M: masked, decayed scores incl. the same-token block
        for (int e = int(tid); e < T * T; e += NT) {
            const int t = e / T, s = e % T;
            const int tt = t / R, ts = s / R;
            float m = 0.0f;
            if (ts <= tt) {
                const device float* qv = q + (((b * L + c0 + tt) * R + t % R) * H + h) * N;
                const device float* kv = k + (((b * L + c0 + ts) * R + s % R) * H + h) * N;
                float d = 0.0f;
                for (int n = 0; n < N; ++n) d += qv[n] * kv[n];
                const uint sidx = (b * L + c0 + ts) * H + h;
                const float coef = ts < tt
                    ? metal::precise::exp(metal::min(cs_sh[tt] - cs_sh[ts], 0.0f)) * scale_l[sidx]
                    : gamma_l[sidx];
                m = d * coef;
            }
            M_sh[t * T + s] = m;
        }

        // Y: carried-state readout q_t . S_prev, reduced over the row's 8 lanes (uniform loop)
        for (int t = 0; t < T; ++t) {
            const device float* qv = q + (((b * L + c0 + t / R) * R + t % R) * H + h) * N + g * NG;
            float part = 0.0f;
            for (int j = 0; j < NG; ++j) part += qv[j] * Sreg[j];
            part += simd_shuffle_xor(part, 1);
            part += simd_shuffle_xor(part, 2);
            part += simd_shuffle_xor(part, 4);
            if (g == 0) Y_sh[t * PT + pl] = part;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // outputs of the tokens this lane owns
        for (int tt = int(g); tt < lc; tt += 8) {
            const uint xi = ((b * L + c0 + tt) * H + h) * P + p;
            const float xt = float(x[xi]);
            const float zt = float(z[xi]);
            const float ecs = metal::precise::exp(cs_sh[tt]);
            float y = 0.0f;
            for (int r = 0; r < R; ++r) {
                const int t = tt * R + r;
                float yr = ecs * Y_sh[t * PT + pl];
                for (int s = 0; s < (tt + 1) * R; ++s) {
                    const float xs = float(x[((b * L + c0 + s / R) * H + h) * P + p]) * mxp[s % R];
                    yr += M_sh[t * T + s] * xs;
                }
                yr += Dh * (xt * mxp[r]);
                const float zr = zt * mzp[r];
                yr = yr * (zr * (1.0f / (1.0f + metal::precise::exp(-zr))));
                y += yr * mop[r];
            }
            y_out[((b * L + c0 + tt) * H + h) * P + p] = static_cast<YT>(y);
        }

        // state update (own columns only)
        const float cend = cs_sh[lc - 1];
        const float ec = metal::precise::exp(cend);
        for (int j = 0; j < NG; ++j) Sreg[j] *= ec;
        for (int s = 0; s < T; ++s) {
            const int ts = s / R;
            const uint sidx = (b * L + c0 + ts) * H + h;
            const float coef = float(x[sidx * P + p]) * mxp[s % R]
                               * metal::precise::exp(cend - cs_sh[ts]) * scale_l[sidx];
            const device float* kv = k + (((b * L + c0 + ts) * R + s % R) * H + h) * N + g * NG;
            for (int j = 0; j < NG; ++j) Sreg[j] += coef * kv[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int j = 0; j < NG; ++j) S_out[sbase + j] = Sreg[j];
"""

_scan_kernel = None
SCAN_TMAX = 64   # max rows (chunk_size * R) per chunk: M is TMAX^2 fp32 in threadgroup memory
SCAN_PT = 32     # state rows per threadgroup


def _get_scan_kernel():
    global _scan_kernel
    if _scan_kernel is None:
        _scan_kernel = mx.fast.metal_kernel(
            name="mamba3_chunk_scan",
            input_names=["x", "z", "q", "k", "a_l", "gamma_l", "scale_l", "S0", "Dp", "mimo_x", "mimo_z",
                         "mimo_o", "dims"],
            output_names=["y_out", "S_out"],
            header=_HEADER, source=_SCAN_SRC)
    return _scan_kernel


def scan_eligible(cfg, chunk_size: int) -> bool:
    return chunk_size * cfg.mimo_rank <= SCAN_TMAX and cfg.headdim % SCAN_PT == 0 and cfg.d_state % 8 == 0


def chunk_scan_fused(cfg, p: dict, prefix: str, x, z, q_rot, k_rot, a_l, gamma_l, scale_l, S0, prec,
                     chunk_size: int):
    """x, z: (B, L, H, P); q_rot, k_rot: (B, L, R, H, N); a_l, gamma_l, scale_l: (B, L, H); S0: (B, H, P, N).
    Returns y (B, L, H*P) in prec.dtype (gated, rank-summed: the out_proj input) and the final state."""
    Bsz, L, H, P = x.shape
    N, R = cfg.d_state, cfg.mimo_rank
    f32 = lambda t: t.astype(mx.float32)  # noqa: E731
    y, S = _get_scan_kernel()(
        inputs=[f32(x), f32(z), f32(q_rot), f32(k_rot), f32(a_l), f32(gamma_l), f32(scale_l), f32(S0),
                f32(p[f"{prefix}.D"]), _mimo(p, prefix, "x", cfg), _mimo(p, prefix, "z", cfg),
                _mimo(p, prefix, "o", cfg), mx.array([L], mx.int32)],
        template=[("YT", prec.dtype), ("H", H), ("P", P), ("N", N), ("R", R), ("LC", chunk_size),
                  ("TMAX", SCAN_TMAX), ("PT", SCAN_PT)],
        grid=(SCAN_PT * 8, P // SCAN_PT, Bsz * H), threadgroup=(SCAN_PT * 8, 1, 1),
        output_shapes=[(Bsz, L, H * P), (Bsz, H, P, N)],
        output_dtypes=[prec.dtype, mx.float32])
    return y, S


# ---------------------------------------------------------------------------------------------------
# MMA scan (_SCAN2_SRC): the same scan on simdgroup_matrix 8x8 MMA, plus a fused q/k prep kernel.
#
# qk_rotate: per-head bias + rotation straight from the compact normalized B/C (B, L, R, N) (shared by
#   all heads, G = 1) and the angles (B, L, H, S); writes q, k (B, L, R, H, N) once. Replaces the
#   repeat -> bias -> rotate op chain (several (B, L, R, H, N) fp32 intermediates per layer).
# the scan: chunks of T = 32 rows (LC = 32 // R tokens). Per chunk, with S (PT x N) in threadgroup
#   memory: M = Q K^T (lower block-triangle), Y = Q S^T, then mask/decay M, Y *= exp(cs),
#   Y += M X, gate + rank sum -> y, X <- decayed/scaled X, S = exp(cs_end) S + X^T K.
#   Inputs are zero-padded to whole chunks: a padded token has a = 0 (decay 1) and x = 0, so the
#   state and the real tokens' outputs are unchanged.
# ---------------------------------------------------------------------------------------------------

_QK_SRC = """
    const uint i = thread_position_in_grid.x;
    const uint h = thread_position_in_grid.y;
    const uint blr = thread_position_in_grid.z;
    const uint r = blr % R;
    const uint bl = blr / R;
    const int n0 = PAIRWISE ? 2 * int(i) : int(i);
    const int n1 = PAIRWISE ? 2 * int(i) + 1 : int(i) + N / 2;
    const uint src = blr * N;
    const uint bb = (h * R + r) * N;
    float k0 = Bn[src + n0] + float(b_bias[bb + n0]);
    float k1 = Bn[src + n1] + float(b_bias[bb + n1]);
    float q0 = Cn[src + n0] + float(c_bias[bb + n0]);
    float q1 = Cn[src + n1] + float(c_bias[bb + n1]);
    if (int(i) < S) {
        const float ang = angles[(bl * H + h) * S + i];
        const float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
        float t0 = k0, t1 = k1;
        k0 = t0 * c - t1 * s;  k1 = t0 * s + t1 * c;
        t0 = q0; t1 = q1;
        q0 = t0 * c - t1 * s;  q1 = t0 * s + t1 * c;
    }
    const uint dst = (blr * H + h) * N;
    k_out[dst + n0] = k0;  k_out[dst + n1] = k1;
    q_out[dst + n0] = q0;  q_out[dst + n1] = q1;
"""

_SCAN2_SRC = """
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint p0 = thread_position_in_grid.y * PT;
    const uint bh = thread_position_in_grid.z;
    const uint b = bh / H;
    const uint h = bh % H;
    constexpr int T = LC * R;
    constexpr int NTH = NSG * 32;
    constexpr int TB = T / 8, PB = PT / 8, NB = N / 8;
    const int Lp = int(dims[0]);
    const ulong RS = ulong(H) * N;
    const float Dh = float(Dp[h]);

    threadgroup float S_sh[PT * N];
    threadgroup float M_sh[T * T];
    threadgroup float X_sh[T * PT];
    threadgroup float Y_sh[T * PT];
    threadgroup float cs_sh[LC];

    const uint sbase = ((b * H + h) * P + p0) * N;
    for (int e = int(tid); e < PT * N; e += NTH) S_sh[e] = S0[sbase + e];
    threadgroup_barrier(mem_flags::mem_threadgroup);   // S_sh is read by other simdgroups' MMA tiles

    for (int c0 = 0; c0 < Lp; c0 += LC) {
        const device float* qc = q + ((ulong(b * Lp + c0) * R) * H + h) * N;
        const device float* kc = k + ((ulong(b * Lp + c0) * R) * H + h) * N;
        if (tid == 0) {
            float acc = 0.0f;
            for (int t = 0; t < LC; ++t) {
                acc += a_l[(b * Lp + c0 + t) * H + h];
                cs_sh[t] = acc;
            }
        }
        for (int e = int(tid); e < T * PT; e += NTH) {
            const int s = e / PT, pp = e % PT;
            X_sh[e] = x[((b * Lp + c0 + s / R) * H + h) * P + p0 + pp] * float(mimo_x[(h * R + s % R) * P + p0 + pp]);
        }
        // M = Q K^T (lower block-triangle) and Y = Q S^T
        for (int ti = int(sg); ti < TB * TB; ti += NSG) {
            const int i = ti / TB, j = ti % TB;
            if (j > i) continue;
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int kk = 0; kk < NB; ++kk) {
                simdgroup_float8x8 A, Bm;
                simdgroup_load(A, qc, RS, ulong2(kk * 8, i * 8));
                simdgroup_load(Bm, kc, RS, ulong2(kk * 8, j * 8), true);
                simdgroup_multiply_accumulate(acc, A, Bm, acc);
            }
            simdgroup_store(acc, M_sh, T, ulong2(j * 8, i * 8));
        }
        for (int ti = int(sg); ti < TB * PB; ti += NSG) {
            const int i = ti / PB, j = ti % PB;
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int kk = 0; kk < NB; ++kk) {
                simdgroup_float8x8 A, Bm;
                simdgroup_load(A, qc, RS, ulong2(kk * 8, i * 8));
                simdgroup_load(Bm, S_sh, N, ulong2(kk * 8, j * 8), true);
                simdgroup_multiply_accumulate(acc, A, Bm, acc);
            }
            simdgroup_store(acc, Y_sh, PT, ulong2(j * 8, i * 8));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // mask / decay / scale M (zeros above the token diagonal), Y *= exp(cs)
        for (int e = int(tid); e < T * T; e += NTH) {
            const int t = e / T, s = e % T, tt = t / R, ts = s / R;
            float m = 0.0f;
            if (ts <= tt) {
                const uint si = (b * Lp + c0 + ts) * H + h;
                const float coef = ts < tt
                    ? metal::precise::exp(metal::min(cs_sh[tt] - cs_sh[ts], 0.0f)) * scale_l[si]
                    : gamma_l[si];
                m = M_sh[e] * coef;
            }
            M_sh[e] = m;
        }
        for (int e = int(tid); e < T * PT; e += NTH) Y_sh[e] *= metal::precise::exp(cs_sh[(e / PT) / R]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Y += M X
        for (int ti = int(sg); ti < TB * PB; ti += NSG) {
            const int i = ti / PB, j = ti % PB;
            simdgroup_float8x8 acc;
            simdgroup_load(acc, Y_sh, PT, ulong2(j * 8, i * 8));
            for (int kk = 0; kk <= i; ++kk) {
                simdgroup_float8x8 A, Bm;
                simdgroup_load(A, M_sh, T, ulong2(kk * 8, i * 8));
                simdgroup_load(Bm, X_sh, PT, ulong2(j * 8, kk * 8));
                simdgroup_multiply_accumulate(acc, A, Bm, acc);
            }
            simdgroup_store(acc, Y_sh, PT, ulong2(j * 8, i * 8));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // outputs: D skip, z gate, rank sum
        for (int e = int(tid); e < LC * PT; e += NTH) {
            const int tt = e / PT, pp = e % PT;
            const uint pg = p0 + pp;
            const uint xi = ((b * Lp + c0 + tt) * H + h) * P + pg;
            const float xt = x[xi], zt = z[xi];
            float y = 0.0f;
            for (int r = 0; r < R; ++r) {
                const uint mi = (h * R + r) * P + pg;
                float yr = Y_sh[(tt * R + r) * PT + pp] + Dh * (xt * float(mimo_x[mi]));
                const float zr = zt * float(mimo_z[mi]);
                yr = yr * (zr * (1.0f / (1.0f + metal::precise::exp(-zr))));
                y += yr * float(mimo_o[mi]);
            }
            y_out[xi] = static_cast<YT>(y);
        }
        // X <- x_r exp(cs_end - cs_s) scale_s  (the decayed, scaled values entering the state)
        const float cend = cs_sh[LC - 1];
        for (int e = int(tid); e < T * PT; e += NTH) {
            const int ts = (e / PT) / R;
            X_sh[e] *= metal::precise::exp(cend - cs_sh[ts]) * scale_l[(b * Lp + c0 + ts) * H + h];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S = exp(cs_end) S + X^T K
        const float ec = metal::precise::exp(cend);
        for (int ti = int(sg); ti < PB * NB; ti += NSG) {
            const int i = ti / NB, j = ti % NB;
            simdgroup_float8x8 acc;
            simdgroup_load(acc, S_sh, N, ulong2(j * 8, i * 8));
            acc.thread_elements()[0] *= ec;
            acc.thread_elements()[1] *= ec;
            for (int kk = 0; kk < TB; ++kk) {
                simdgroup_float8x8 A, Bm;
                simdgroup_load(A, X_sh, PT, ulong2(i * 8, kk * 8), true);
                simdgroup_load(Bm, kc, RS, ulong2(j * 8, kk * 8));
                simdgroup_multiply_accumulate(acc, A, Bm, acc);
            }
            simdgroup_store(acc, S_sh, N, ulong2(j * 8, i * 8));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int e = int(tid); e < PT * N; e += NTH) S_out[sbase + e] = S_sh[e];
"""

_qk_kernel = _scan2_kernel = None
SCAN2_ROWS = 32   # T = chunk tokens * R
SCAN2_PT = 16      # state rows per threadgroup (swept: PT 8-32 x 2-16 simdgroups, M4 Pro)
SCAN2_NSG = 16     # simdgroups per threadgroup (16 helps the in-scan q/k build most)


def _get_qk_kernel():
    global _qk_kernel
    if _qk_kernel is None:
        _qk_kernel = mx.fast.metal_kernel(
            name="mamba3_qk_rotate", input_names=["Bn", "Cn", "b_bias", "c_bias", "angles"],
            output_names=["q_out", "k_out"], header=_HEADER, source=_QK_SRC)
    return _qk_kernel


def _get_scan2_kernel():
    global _scan2_kernel
    if _scan2_kernel is None:
        _scan2_kernel = mx.fast.metal_kernel(
            name="mamba3_chunk_scan_mma",
            input_names=["x", "z", "q", "k", "a_l", "gamma_l", "scale_l", "S0", "Dp", "mimo_x", "mimo_z",
                         "mimo_o", "dims"],
            output_names=["y_out", "S_out"], header=_HEADER, source=_SCAN2_SRC)
    return _scan2_kernel


def qk_rotate(cfg, p: dict, prefix: str, Bn: mx.array, Cn: mx.array, angles: mx.array):
    """Bn, Cn: normalized B/C (B, L, R, N) fp32 (G = 1); angles (B, L, H, S). Returns rotated
    q, k (B, L, R, H, N) fp32: rotate(C + C_bias), rotate(B + B_bias) per head."""
    Bsz, L, R, N = Bn.shape
    H = cfg.nheads
    f32 = lambda t: t.astype(mx.float32)  # noqa: E731
    q, k = _get_qk_kernel()(
        inputs=[f32(Bn), f32(Cn), f32(p[f"{prefix}.B_bias"]), f32(p[f"{prefix}.C_bias"]), f32(angles)],
        template=[("H", H), ("N", N), ("R", R), ("S", cfg.num_rope_angles), ("PAIRWISE", cfg.rotate_pairwise)],
        grid=(N // 2, H, Bsz * L * R), threadgroup=(N // 2, 1, 1),
        output_shapes=[(Bsz, L, R, H, N)] * 2, output_dtypes=[mx.float32] * 2)
    return q, k


def scan2_eligible(cfg) -> bool:
    R, T, PT, N = cfg.mimo_rank, SCAN2_ROWS, SCAN2_PT, cfg.d_state
    tg_bytes = 4 * (PT * N + T * T + 2 * T * PT + T // R)     # S_sh, M_sh, X_sh, Y_sh, cs_sh
    return T % R == 0 and cfg.headdim % PT == 0 and N % 8 == 0 and PT % 8 == 0 and tg_bytes <= 32768


def _pad_time(t: mx.array, Lp: int) -> mx.array:
    """Zero-pad axis 1 (time) of t to length Lp."""
    L = t.shape[1]
    return t if Lp == L else mx.pad(t, [(0, 0), (0, Lp - L)] + [(0, 0)] * (t.ndim - 2))


def chunk_scan_mma(cfg, p: dict, prefix: str, x, z, q_rot, k_rot, a_l, gamma_l, scale_l, S0, prec):
    """Same contract as chunk_scan_fused (chunk length fixed at SCAN2_ROWS // R tokens)."""
    Bsz, L, H, P = x.shape
    N, R = cfg.d_state, cfg.mimo_rank
    LC = SCAN2_ROWS // R
    Lp = -(-L // LC) * LC
    f32 = lambda t: t.astype(mx.float32)  # noqa: E731
    pad = lambda t: _pad_time(f32(t), Lp)  # noqa: E731
    y, S = _get_scan2_kernel()(
        inputs=[pad(x), pad(z), pad(q_rot), pad(k_rot), pad(a_l), pad(gamma_l), pad(scale_l), f32(S0),
                f32(p[f"{prefix}.D"]), _mimo(p, prefix, "x", cfg), _mimo(p, prefix, "z", cfg),
                _mimo(p, prefix, "o", cfg), mx.array([Lp], mx.int32)],
        template=[("YT", prec.dtype), ("H", H), ("P", P), ("N", N), ("R", R), ("LC", LC), ("PT", SCAN2_PT),
                  ("NSG", SCAN2_NSG)],
        grid=(SCAN2_NSG * 32, P // SCAN2_PT, Bsz * H), threadgroup=(SCAN2_NSG * 32, 1, 1),
        output_shapes=[(Bsz, Lp, H * P), (Bsz, H, P, N)], output_dtypes=[prec.dtype, mx.float32])
    return (y if Lp == L else y[:, :L]), S


# ---------------------------------------------------------------------------------------------------
# MMA scan with q/k built inside it (_SCAN3_SRC; no (B, L, R, H, N) q/k arrays in device memory).
#
# Per chunk the threadgroup builds its head's rotated q/k rows from the compact normalized B/C
# (B, L, R, N), the per-head biases and cos/sin of the angles, in NPART column slices of N / NPART
# (a full T x N Q and K would not fit in 32 KB of threadgroup memory next to the state). Per slice:
#   M += Q_p K_p^T and Y += Q_p S_p^T (accumulated in simdgroup registers across slices), then
#   S_p = exp(cs_end) S_p + V^T K_p (V = x_r decayed to the chunk end and scaled, built up front).
# The rest is as in _SCAN2_SRC: mask/decay M, Y *= exp(cs), Y += M X, gate + rank sum.
# A MIMO rotation pair (i, N/2 + i) spans two slices: each element reads its partner's raw value
# from device memory (B/C rows are shared by all heads, so they stay in cache).
# ---------------------------------------------------------------------------------------------------

_SCAN3_SRC = """
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint p0 = thread_position_in_grid.y * PT;
    const uint bh = thread_position_in_grid.z;
    const uint b = bh / H;
    const uint h = bh % H;
    constexpr int T = LC * R;
    constexpr int NTH = NSG * 32;
    constexpr int TB = T / 8, PB = PT / 8;
    constexpr int NC = N / NPART, CB = NC / 8;
    constexpr int HALF = N / 2;
    constexpr int MU = (TB * TB + NSG - 1) / NSG;
    constexpr int YU = (TB * PB + NSG - 1) / NSG;
    const int Lp = int(dims[0]);
    const float Dh = float(Dp[h]);

    threadgroup float S_sh[PT * N];
    threadgroup float Q_sh[T * NC];
    threadgroup float K_sh[T * NC];
    threadgroup float M_sh[T * T];
    threadgroup float X_sh[T * PT];
    threadgroup float V_sh[T * PT];
    threadgroup float Y_sh[T * PT];
    threadgroup float cs_sh[LC];

    const uint sbase = ((b * H + h) * P + p0) * N;
    for (int e = int(tid); e < PT * N; e += NTH) S_sh[e] = S0[sbase + e];

    for (int c0 = 0; c0 < Lp; c0 += LC) {
        if (tid == 0) {
            float acc = 0.0f;
            for (int t = 0; t < LC; ++t) {
                acc += a_l[(b * Lp + c0 + t) * H + h];
                cs_sh[t] = acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);   // cs_sh, and S_sh on the first chunk
        const float cend = cs_sh[LC - 1];
        const float ec = metal::precise::exp(cend);
        for (int e = int(tid); e < T * PT; e += NTH) {
            const int s = e / PT, pp = e % PT, ts = s / R;
            const float xr = x[((b * Lp + c0 + ts) * H + h) * P + p0 + pp] * float(mimo_x[(h * R + s % R) * P + p0 + pp]);
            X_sh[e] = xr;
            V_sh[e] = xr * metal::precise::exp(cend - cs_sh[ts]) * scale_l[(b * Lp + c0 + ts) * H + h];
        }

        simdgroup_float8x8 macc[MU], yacc[YU];
        for (int u = 0; u < MU; ++u) macc[u] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int u = 0; u < YU; ++u) yacc[u] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (int part = 0; part < NPART; ++part) {
            const int n0 = part * NC;
            // rotated q / k rows of this head, columns [n0, n0 + NC)
            for (int e = int(tid); e < T * NC; e += NTH) {
                const int t = e / NC, n = n0 + e % NC, tok = c0 + t / R, r = t % R;
                const uint src = ((b * Lp + tok) * R + r) * N;
                const uint bb = (h * R + r) * N;
                float kv = Bn[src + n] + float(b_bias[bb + n]);
                float qv = Cn[src + n] + float(c_bias[bb + n]);
                const int i = PAIRWISE ? n / 2 : n % HALF;
                if (i < S) {
                    const bool first = PAIRWISE ? (n % 2 == 0) : (n < HALF);
                    const int pn = PAIRWISE ? (n ^ 1) : (first ? n + HALF : n - HALF);
                    const uint ai = ((b * Lp + tok) * H + h) * S + i;
                    const float c = cosA[ai], s = sinA[ai];
                    const float kp = Bn[src + pn] + float(b_bias[bb + pn]);
                    const float qp = Cn[src + pn] + float(c_bias[bb + pn]);
                    // pair (t0, t1) -> (t0 c - t1 s, t0 s + t1 c); self is t0 if first, else t1
                    kv = first ? kv * c - kp * s : kp * s + kv * c;
                    qv = first ? qv * c - qp * s : qp * s + qv * c;
                }
                K_sh[t * NC + e % NC] = kv;
                Q_sh[t * NC + e % NC] = qv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int u = 0; u < MU; ++u) {
                const int ti = int(sg) + u * NSG;
                if (ti >= TB * TB) break;
                const int i = ti / TB, j = ti % TB;
                if (j > i) continue;
                for (int kk = 0; kk < CB; ++kk) {
                    simdgroup_float8x8 A, Bm;
                    simdgroup_load(A, Q_sh, NC, ulong2(kk * 8, i * 8));
                    simdgroup_load(Bm, K_sh, NC, ulong2(kk * 8, j * 8), true);
                    simdgroup_multiply_accumulate(macc[u], A, Bm, macc[u]);
                }
            }
            for (int u = 0; u < YU; ++u) {
                const int ti = int(sg) + u * NSG;
                if (ti >= TB * PB) break;
                const int i = ti / PB, j = ti % PB;
                for (int kk = 0; kk < CB; ++kk) {
                    simdgroup_float8x8 A, Bm;
                    simdgroup_load(A, Q_sh, NC, ulong2(kk * 8, i * 8));
                    simdgroup_load(Bm, S_sh, N, ulong2(n0 + kk * 8, j * 8), true);
                    simdgroup_multiply_accumulate(yacc[u], A, Bm, yacc[u]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);   // S_p read by all before it is updated

            for (int ti = int(sg); ti < PB * CB; ti += NSG) {
                const int i = ti / CB, j = ti % CB;
                simdgroup_float8x8 acc;
                simdgroup_load(acc, S_sh, N, ulong2(n0 + j * 8, i * 8));
                acc.thread_elements()[0] *= ec;
                acc.thread_elements()[1] *= ec;
                for (int kk = 0; kk < TB; ++kk) {
                    simdgroup_float8x8 A, Bm;
                    simdgroup_load(A, V_sh, PT, ulong2(i * 8, kk * 8), true);
                    simdgroup_load(Bm, K_sh, NC, ulong2(j * 8, kk * 8));
                    simdgroup_multiply_accumulate(acc, A, Bm, acc);
                }
                simdgroup_store(acc, S_sh, N, ulong2(n0 + j * 8, i * 8));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);   // Q_sh / K_sh reused by the next slice
        }

        for (int u = 0; u < MU; ++u) {
            const int ti = int(sg) + u * NSG;
            if (ti >= TB * TB) break;
            const int i = ti / TB, j = ti % TB;
            if (j <= i) simdgroup_store(macc[u], M_sh, T, ulong2(j * 8, i * 8));
        }
        for (int u = 0; u < YU; ++u) {
            const int ti = int(sg) + u * NSG;
            if (ti >= TB * PB) break;
            simdgroup_store(yacc[u], Y_sh, PT, ulong2((ti % PB) * 8, (ti / PB) * 8));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int e = int(tid); e < T * T; e += NTH) {
            const int t = e / T, s = e % T, tt = t / R, ts = s / R;
            float m = 0.0f;
            if (ts <= tt) {
                const uint si = (b * Lp + c0 + ts) * H + h;
                const float coef = ts < tt
                    ? metal::precise::exp(metal::min(cs_sh[tt] - cs_sh[ts], 0.0f)) * scale_l[si]
                    : gamma_l[si];
                m = M_sh[e] * coef;
            }
            M_sh[e] = m;
        }
        for (int e = int(tid); e < T * PT; e += NTH) Y_sh[e] *= metal::precise::exp(cs_sh[(e / PT) / R]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ti = int(sg); ti < TB * PB; ti += NSG) {
            const int i = ti / PB, j = ti % PB;
            simdgroup_float8x8 acc;
            simdgroup_load(acc, Y_sh, PT, ulong2(j * 8, i * 8));
            for (int kk = 0; kk <= i; ++kk) {
                simdgroup_float8x8 A, Bm;
                simdgroup_load(A, M_sh, T, ulong2(kk * 8, i * 8));
                simdgroup_load(Bm, X_sh, PT, ulong2(j * 8, kk * 8));
                simdgroup_multiply_accumulate(acc, A, Bm, acc);
            }
            simdgroup_store(acc, Y_sh, PT, ulong2(j * 8, i * 8));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int e = int(tid); e < LC * PT; e += NTH) {
            const int tt = e / PT, pp = e % PT;
            const uint pg = p0 + pp;
            const uint xi = ((b * Lp + c0 + tt) * H + h) * P + pg;
            const float xt = x[xi], zt = z[xi];
            float y = 0.0f;
            for (int r = 0; r < R; ++r) {
                const uint mi = (h * R + r) * P + pg;
                float yr = Y_sh[(tt * R + r) * PT + pp] + Dh * (xt * float(mimo_x[mi]));
                const float zr = zt * float(mimo_z[mi]);
                yr = yr * (zr * (1.0f / (1.0f + metal::precise::exp(-zr))));
                y += yr * float(mimo_o[mi]);
            }
            y_out[xi] = static_cast<YT>(y);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);   // before the next chunk rewrites cs/X/V/Y
    }
    for (int e = int(tid); e < PT * N; e += NTH) S_out[sbase + e] = S_sh[e];
"""

_scan3_kernel = None
SCAN3_NPART = 4


def _get_scan3_kernel():
    global _scan3_kernel
    if _scan3_kernel is None:
        _scan3_kernel = mx.fast.metal_kernel(
            name="mamba3_chunk_scan_mma_qk",
            input_names=["x", "z", "Bn", "Cn", "b_bias", "c_bias", "cosA", "sinA", "a_l", "gamma_l", "scale_l",
                         "S0", "Dp", "mimo_x", "mimo_z", "mimo_o", "dims"],
            output_names=["y_out", "S_out"], header=_HEADER, source=_SCAN3_SRC)
    return _scan3_kernel


def scan3_eligible(cfg) -> bool:
    R, T, PT, N, NC = cfg.mimo_rank, SCAN2_ROWS, SCAN2_PT, cfg.d_state, cfg.d_state // SCAN3_NPART
    tg_bytes = 4 * (PT * N + 2 * T * NC + T * T + 3 * T * PT + T // R)
    return (T % R == 0 and cfg.headdim % PT == 0 and N % (8 * SCAN3_NPART) == 0 and PT % 8 == 0
            and (cfg.rotate_pairwise or cfg.num_rope_angles <= N // 2) and tg_bytes <= 32768)


def chunk_scan_mma_qk(cfg, p: dict, prefix: str, x, z, Bn, Cn, angles, a_l, gamma_l, scale_l, S0, prec):
    """Like chunk_scan_mma, but from the compact normalized Bn, Cn (B, L, R, N) and the angles
    (B, L, H, S) instead of per-head rotated q / k."""
    Bsz, L, H, P = x.shape
    N, R = cfg.d_state, cfg.mimo_rank
    LC = SCAN2_ROWS // R
    Lp = -(-L // LC) * LC
    f32 = lambda t: t.astype(mx.float32)  # noqa: E731
    pad = lambda t: _pad_time(f32(t), Lp)  # noqa: E731
    angles = f32(angles)
    y, S = _get_scan3_kernel()(
        inputs=[pad(x), pad(z), pad(Bn), pad(Cn), f32(p[f"{prefix}.B_bias"]), f32(p[f"{prefix}.C_bias"]),
                pad(mx.cos(angles)), pad(mx.sin(angles)), pad(a_l), pad(gamma_l), pad(scale_l), f32(S0),
                f32(p[f"{prefix}.D"]), _mimo(p, prefix, "x", cfg), _mimo(p, prefix, "z", cfg),
                _mimo(p, prefix, "o", cfg), mx.array([Lp], mx.int32)],
        template=[("YT", prec.dtype), ("H", H), ("P", P), ("N", N), ("R", R), ("S", cfg.num_rope_angles),
                  ("LC", LC), ("PT", SCAN2_PT), ("NSG", SCAN2_NSG), ("NPART", SCAN3_NPART),
                  ("PAIRWISE", cfg.rotate_pairwise)],
        grid=(SCAN2_NSG * 32, P // SCAN2_PT, Bsz * H), threadgroup=(SCAN2_NSG * 32, 1, 1),
        output_shapes=[(Bsz, Lp, H * P), (Bsz, H, P, N)], output_dtypes=[prec.dtype, mx.float32])
    return (y if Lp == L else y[:, :L]), S


PREFILL_SCAN = "auto"   # "auto" | "mma_qk" | "mma" | "scalar": which chunk scan the kernel path uses


def prefill_scan(cfg) -> str:
    """auto: q/k built inside the MMA scan if it fits, else the MMA scan on materialized q/k, else scalar."""
    if PREFILL_SCAN != "auto":
        return PREFILL_SCAN
    return "mma_qk" if scan3_eligible(cfg) else "mma" if scan2_eligible(cfg) else "scalar"
