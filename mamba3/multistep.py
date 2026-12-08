"""Multi-token decode: T decode steps of the mixer in one fused Metal kernel (speculative verify).

Speculative decoding verifies k + 1 tokens at once. The chunked prefill path does it, but at k + 1 <= 13
it is dominated by its many small ops (the verify pass of 7 tokens cost ~19 ms on siso-1.5b against
~12 ms of matmuls; a decode step is ~14 ms). Here the Linear layers see all T rows at once (a bf16
matmul costs the same for 1 to 9 rows: it reads the weights once) and the mixer is the decode-step
kernel (mamba3/kernels.py _DECODE_SRC) with a loop over the T tokens inside it: the state stays in
registers, and between tokens it is rounded to its storage dtypes exactly as the step path stores it
in the cache. So token t's output is computed with the same arithmetic as T separate decode steps
(only the Linear layers' summation order can differ between 1-row and T-row matmuls), which keeps
the verify logits on the step path's side of bf16 near-ties.

Rollback after a rejected draft: the state after token j is the same kernel rerun over the first
j + 1 rows of each layer's saved in_proj output, from the pre-round state (no matmuls).
"""

from __future__ import annotations

import mlx.core as mx

from mamba3 import kernels as K
from mamba3 import model as M

_MULTI_SRC = """
    const uint lane = thread_index_in_simdgroup;
    const uint p = thread_position_in_grid.y;
    const uint bh = thread_position_in_grid.z;
    const uint b = bh / H;
    const uint h = bh % H;
    constexpr int NPT = N / 32;
    constexpr int HALF = N / 2;
    const uint sg = thread_position_in_threadgroup.y;
    threadgroup float kq_sh[2 * R * N];

    int col[NPT];
    bool rot[NPT];
    int ai[NPT];
    for (int j = 0; j < NPT; ++j) {
        col[j] = PAIRWISE ? int(lane) * NPT + j : int(lane) + 32 * j;
        ai[j] = PAIRWISE ? col[j] / 2 : col[j];
        rot[j] = PAIRWISE ? (ai[j] < S) : (col[j] < HALF && ai[j] < S);
    }

    // carried state, as the step path stores it between tokens
    const uint sbase = ((b * H + h) * P + p) * N;
    float st[NPT], angr[NPT];
    float kprev[R][NPT];
    for (int j = 0; j < NPT; ++j) {
        st[j] = float(ssm_in[sbase + col[j]]);
        angr[j] = rot[j] ? float(angle_in[(b * H + h) * S + ai[j]]) : 0.0f;
        for (int r = 0; r < R; ++r) kprev[r][j] = float(k_in[((b * R + r) * H + h) * N + col[j]]);
    }
    float vprev = float(v_in[(b * H + h) * P + p]);
    float mxr[R], mzr[R], mor[R];
    for (int r = 0; r < R; ++r) {
        mxr[r] = float(mimo_x[(h * R + r) * P + p]);
        mzr[r] = float(mimo_z[(h * R + r) * P + p]);
        mor[r] = float(mimo_o[(h * R + r) * P + p]);
    }
    const float Dh = float(Dp[h]);

    for (int t = 0; t < T; ++t) {
        const device auto* row = zxbc + (b * T + t) * DIN;
        const float dt = k_softplus(float(row[OFF_DT + h]) + float(dt_bias[h]));
        const float a_raw = float(row[OFF_A + h]);
        const float ht = metal::max(a_raw, 0.0f) + 1.0f / (1.0f - metal::min(a_raw, 0.0f));
        const float A = metal::min(-ht, -consts[0]);
        const float trap = k_sigmoid(float(row[OFF_TRAP + h]));
        const float alpha = metal::precise::exp(A * dt);
        const float beta = (1.0f - trap) * dt * alpha;
        const float gamma = trap * dt;

        float cs[NPT], sn[NPT];
        for (int j = 0; j < NPT; ++j) {
            float ang = 0.0f;
            if (rot[j]) {
                float inc = (K_PI * metal::precise::tanh(float(row[OFF_ANG + ai[j]]))) * dt;
                ang = angr[j] + inc;
                float stored = WRAP ? ang - K_TWO_PI * metal::floor(ang / K_TWO_PI) : ang;
                angr[j] = float(static_cast<ST>(stored));
            }
            cs[j] = rot[j] ? metal::precise::cos(ang) : 1.0f;
            sn[j] = rot[j] ? metal::precise::sin(ang) : 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);     // the previous token's readers are done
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
            for (int j = 0; j < NPT; ++j) {
                bool first = PAIRWISE ? (j % 2 == 0) : (j < NPT / 2);
                if (!first) continue;
                int jp = PAIRWISE ? j + 1 : j + NPT / 2;
                float c = cs[j], s = sn[j], a0 = v[j], a1 = v[jp];
                v[j] = a0 * c - a1 * s;
                v[jp] = a0 * s + a1 * c;
            }
            for (int j = 0; j < NPT; ++j) kq_sh[(int(isq) * R + r) * N + col[j]] = v[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float kk[R][NPT], qq[R][NPT];
        for (int r = 0; r < R; ++r)
            for (int j = 0; j < NPT; ++j) {
                kk[r][j] = kq_sh[r * N + col[j]];
                qq[r][j] = kq_sh[(R + r) * N + col[j]];
            }

        const float xp = XSEP ? xin[((b * T + t) * H + h) * P + p] : float(row[E + h * P + p]);
        const float zp = float(row[h * P + p]);
        float xr[R], vr[R], acc[R];
        for (int r = 0; r < R; ++r) {
            xr[r] = xp * mxr[r];
            vr[r] = vprev * mxr[r];
            acc[r] = 0.0f;
        }
        for (int j = 0; j < NPT; ++j) {
            float prev = 0.0f, cur = 0.0f;
            for (int r = 0; r < R; ++r) {
                prev += vr[r] * kprev[r][j];
                cur += xr[r] * kk[r][j];
            }
            float s = alpha * st[j] + beta * prev + gamma * cur;
            st[j] = float(static_cast<ST>(s));
            for (int r = 0; r < R; ++r) acc[r] += s * qq[r][j];
        }
        float y = 0.0f;
        for (int r = 0; r < R; ++r) {
            float yr = simd_sum(acc[r]) + Dh * xr[r];
            float zr = zp * mzr[r];
            yr = yr * (zr * k_sigmoid(zr));
            y += yr * mor[r];
        }
        if (lane == 0)
            y_out[(b * T + t) * (H * P) + h * P + p] = static_cast<YT>(y);
        for (int r = 0; r < R; ++r)
            for (int j = 0; j < NPT; ++j) kprev[r][j] = float(static_cast<KT>(kk[r][j]));
        vprev = float(static_cast<KT>(xp));
    }

    for (int j = 0; j < NPT; ++j) ssm_out[sbase + col[j]] = static_cast<ST>(st[j]);
    if (lane == 0) v_out[(b * H + h) * P + p] = static_cast<KT>(vprev);
    if (p == 0) {
        for (int r = 0; r < R; ++r)
            for (int j = 0; j < NPT; ++j) k_out[((b * R + r) * H + h) * N + col[j]] = static_cast<KT>(kprev[r][j]);
        for (int j = 0; j < NPT; ++j)
            if (rot[j] && (PAIRWISE ? (j % 2 == 0) : true))
                angle_out[(b * H + h) * S + ai[j]] = static_cast<ST>(angr[j]);
    }
"""

# v2: the same arithmetic as _MULTI_SRC, reorganized. In a Mamba-3 layer only the state recurrence is
# sequential; the per-token coefficients (dt, alpha, beta, gamma), the angle increments, the B/C norm,
# bias and rotation are token-parallel (the cumulative angle is a prefix sum of T additions). So the
# threadgroup's simdgroups first compute them for all T tokens in parallel (token t on simdgroup t % TGY)
# into threadgroup memory, one simdgroup carries the angle sum in the original order, and the serial
# loop then only updates the state and reads out: no trig and no barrier per token. Every value is
# computed by the same expression on the same inputs as in _MULTI_SRC, so the result is bit-identical.
_MULTI_SRC_V2 = """
    const uint lane = thread_index_in_simdgroup;
    const uint p = thread_position_in_grid.y;
    const uint bh = thread_position_in_grid.z;
    const uint b = bh / H;
    const uint h = bh % H;
    constexpr int NPT = N / 32;
    constexpr int HALF = N / 2;
    const uint sg = thread_position_in_threadgroup.y;
    threadgroup float kq_sh[T * 2 * R * N];
    threadgroup float ang_sh[T * N];
    threadgroup float coef_sh[T * 3];

    int col[NPT];
    bool rot[NPT];
    int ai[NPT];
    for (int j = 0; j < NPT; ++j) {
        col[j] = PAIRWISE ? int(lane) * NPT + j : int(lane) + 32 * j;
        ai[j] = PAIRWISE ? col[j] / 2 : col[j];
        rot[j] = PAIRWISE ? (ai[j] < S) : (col[j] < HALF && ai[j] < S);
    }

    // 1. per-token coefficients and angle increments, tokens spread over the simdgroups
    for (int t = int(sg); t < T; t += TGY) {
        const device auto* row = zxbc + (b * T + t) * DIN;
        const float dt = k_softplus(float(row[OFF_DT + h]) + float(dt_bias[h]));
        const float a_raw = float(row[OFF_A + h]);
        const float ht = metal::max(a_raw, 0.0f) + 1.0f / (1.0f - metal::min(a_raw, 0.0f));
        const float A = metal::min(-ht, -consts[0]);
        const float trap = k_sigmoid(float(row[OFF_TRAP + h]));
        const float alpha = metal::precise::exp(A * dt);
        if (lane == 0) {
            coef_sh[t * 3 + 0] = alpha;
            coef_sh[t * 3 + 1] = (1.0f - trap) * dt * alpha;
            coef_sh[t * 3 + 2] = trap * dt;
        }
        for (int j = 0; j < NPT; ++j)
            if (rot[j]) ang_sh[t * N + col[j]] = (K_PI * metal::precise::tanh(float(row[OFF_ANG + ai[j]]))) * dt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // 2. the cumulative angle, in token order (simdgroup 0); ang_sh[t] becomes the angle token t rotates by
    float angr[NPT];
    if (sg == 0) {
        for (int j = 0; j < NPT; ++j) {
            angr[j] = rot[j] ? float(angle_in[(b * H + h) * S + ai[j]]) : 0.0f;
            if (!rot[j]) continue;
            for (int t = 0; t < T; ++t) {
                float ang = angr[j] + ang_sh[t * N + col[j]];
                float stored = WRAP ? ang - K_TWO_PI * metal::floor(ang / K_TWO_PI) : ang;
                angr[j] = float(static_cast<ST>(stored));
                ang_sh[t * N + col[j]] = ang;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // 3. normalized, biased, rotated k (B) and q (C) of every token
    for (uint item = sg; item < uint(T * 2 * R); item += TGY) {
        const int t = int(item) / (2 * R);
        const uint task = item % uint(2 * R);
        const device auto* row = zxbc + (b * T + t) * DIN;
        const bool isq = task >= uint(R);
        const int r = int(task) % R;
        const uint off = (isq ? OFF_C : OFF_B) + r * N;
        float cs[NPT], sn[NPT];
        for (int j = 0; j < NPT; ++j) {
            const float ang = ang_sh[t * N + col[j]];
            cs[j] = rot[j] ? metal::precise::cos(ang) : 1.0f;
            sn[j] = rot[j] ? metal::precise::sin(ang) : 0.0f;
        }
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
        for (int j = 0; j < NPT; ++j) kq_sh[(t * 2 * R + int(isq) * R + r) * N + col[j]] = v[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. the recurrence
    const uint sbase = ((b * H + h) * P + p) * N;
    float st[NPT];
    float kprev[R][NPT];
    for (int j = 0; j < NPT; ++j) {
        st[j] = float(ssm_in[sbase + col[j]]);
        for (int r = 0; r < R; ++r) kprev[r][j] = float(k_in[((b * R + r) * H + h) * N + col[j]]);
    }
    float vprev = float(v_in[(b * H + h) * P + p]);
    float mxr[R], mzr[R], mor[R];
    for (int r = 0; r < R; ++r) {
        mxr[r] = float(mimo_x[(h * R + r) * P + p]);
        mzr[r] = float(mimo_z[(h * R + r) * P + p]);
        mor[r] = float(mimo_o[(h * R + r) * P + p]);
    }
    const float Dh = float(Dp[h]);
    for (int t = 0; t < T; ++t) {
        const device auto* row = zxbc + (b * T + t) * DIN;
        const float alpha = coef_sh[t * 3 + 0], beta = coef_sh[t * 3 + 1], gamma = coef_sh[t * 3 + 2];
        float kk[R][NPT], qq[R][NPT];
        for (int r = 0; r < R; ++r)
            for (int j = 0; j < NPT; ++j) {
                kk[r][j] = kq_sh[(t * 2 * R + r) * N + col[j]];
                qq[r][j] = kq_sh[(t * 2 * R + R + r) * N + col[j]];
            }
        const float xp = XSEP ? xin[((b * T + t) * H + h) * P + p] : float(row[E + h * P + p]);
        const float zp = float(row[h * P + p]);
        float xr[R], vr[R], acc[R];
        for (int r = 0; r < R; ++r) {
            xr[r] = xp * mxr[r];
            vr[r] = vprev * mxr[r];
            acc[r] = 0.0f;
        }
        for (int j = 0; j < NPT; ++j) {
            float prev = 0.0f, cur = 0.0f;
            for (int r = 0; r < R; ++r) {
                prev += vr[r] * kprev[r][j];
                cur += xr[r] * kk[r][j];
            }
            float s = alpha * st[j] + beta * prev + gamma * cur;
            st[j] = float(static_cast<ST>(s));
            for (int r = 0; r < R; ++r) acc[r] += s * qq[r][j];
        }
        float y = 0.0f;
        for (int r = 0; r < R; ++r) {
            float yr = simd_sum(acc[r]) + Dh * xr[r];
            float zr = zp * mzr[r];
            yr = yr * (zr * k_sigmoid(zr));
            y += yr * mor[r];
        }
        if (lane == 0)
            y_out[(b * T + t) * (H * P) + h * P + p] = static_cast<YT>(y);
        for (int r = 0; r < R; ++r)
            for (int j = 0; j < NPT; ++j) kprev[r][j] = float(static_cast<KT>(kk[r][j]));
        vprev = float(static_cast<KT>(xp));
    }

    for (int j = 0; j < NPT; ++j) ssm_out[sbase + col[j]] = static_cast<ST>(st[j]);
    if (lane == 0) v_out[(b * H + h) * P + p] = static_cast<KT>(vprev);
    if (p == 0) {
        for (int r = 0; r < R; ++r)
            for (int j = 0; j < NPT; ++j) k_out[((b * R + r) * H + h) * N + col[j]] = static_cast<KT>(kprev[r][j]);
        for (int j = 0; j < NPT; ++j)
            if (rot[j] && (PAIRWISE ? (j % 2 == 0) : true))
                angle_out[(b * H + h) * S + ai[j]] = static_cast<ST>(angr[j]);
    }
"""

_kernel = None
_kernel_v2 = None
V2 = True             # use _MULTI_SRC_V2 when its threadgroup memory fits


def _get_kernel():
    global _kernel
    if _kernel is None:
        _kernel = mx.fast.metal_kernel(
            name="mamba3_mixer_multistep",
            input_names=["zxbc", "xin", "angle_in", "ssm_in", "k_in", "v_in", "bn_w", "cn_w", "b_bias", "c_bias",
                         "dt_bias", "Dp", "mimo_x", "mimo_z", "mimo_o", "consts"],
            output_names=["y_out", "ssm_out", "angle_out", "k_out", "v_out"],
            header=K._HEADER, source=_MULTI_SRC)
    return _kernel


def _get_kernel_v2():
    global _kernel_v2
    if _kernel_v2 is None:
        _kernel_v2 = mx.fast.metal_kernel(
            name="mamba3_mixer_multistep_v2",
            input_names=["zxbc", "xin", "angle_in", "ssm_in", "k_in", "v_in", "bn_w", "cn_w", "b_bias", "c_bias",
                         "dt_bias", "Dp", "mimo_x", "mimo_z", "mimo_o", "consts"],
            output_names=["y_out", "ssm_out", "angle_out", "k_out", "v_out"],
            header=K._HEADER, source=_MULTI_SRC_V2)
    return _kernel_v2


def eligible(cfg, p: dict, prefix: str, prec) -> bool:
    return K.eligible(cfg, p, prefix, prec, None, None) and f"{prefix}.state_layout" not in p


def mixer_core(cfg, p: dict, prefix: str, zxbc: mx.array, st: M.LayerState, prec):
    """The mixer after in_proj, over T tokens from state st. zxbc: (B, T, DIN).
    Returns (y (B, T, H*P) before out_proj, new state)."""
    Bsz, T, _ = zxbc.shape
    H, P, N, R, S = cfg.nheads, cfg.headdim, cfg.d_state, cfg.mimo_rank, cfg.num_rope_angles
    w = lambda name: p[f"{prefix}.{name}"]  # noqa: E731
    sizes = cfg.split_sizes
    off = [0]
    for s in sizes[:-1]:
        off.append(off[-1] + s)
    xrot = p.get(f"{prefix}.x_rot")
    if xrot is not None:
        xin = zxbc[..., off[1]:off[2]].reshape(Bsz, T, H, P).astype(mx.float32) @ xrot.T
    else:
        xin = K._ones_cache.setdefault("dummy", mx.zeros((1,), mx.float32))
    tg_bytes = 4 * (T * (2 * R + 1) * N + 3 * T)
    kern = _get_kernel_v2() if (V2 and tg_bytes <= 28 * 1024) else _get_kernel()
    y, ssm, angle, k, v = kern(
        inputs=[zxbc, xin, st.angle, st.ssm, st.k, st.v, *(w(n).astype(mx.float32) for n in (
                "B_norm.weight", "C_norm.weight", "B_bias", "C_bias", "dt_bias", "D")),
                K._mimo(p, prefix, "x", cfg), K._mimo(p, prefix, "z", cfg), K._mimo(p, prefix, "o", cfg), K._consts(cfg)],
        template=[("YT", prec.dtype), ("ST", prec.state_dtype), ("KT", prec.kv_dtype), ("T", T),
                  ("H", H), ("P", P), ("N", N), ("R", R), ("S", S), ("E", cfg.d_inner), ("DIN", sum(sizes)),
                  ("OFF_B", off[2]), ("OFF_C", off[3]), ("OFF_DT", off[4]), ("OFF_A", off[5]),
                  ("OFF_TRAP", off[6]), ("OFF_ANG", off[7]), ("PAIRWISE", cfg.rotate_pairwise),
                  ("WRAP", prec.wrap_angles), ("TGY", K.TGY), ("XSEP", xrot is not None)],
        grid=(32, P, Bsz * H), threadgroup=(32, K.TGY, 1),
        output_shapes=[(Bsz, T, H * P), (Bsz, H, P, N), (Bsz, H, S), (Bsz, R, H, N), (Bsz, H, P)],
        output_dtypes=[prec.dtype, prec.state_dtype, prec.state_dtype, prec.kv_dtype, prec.kv_dtype],
        init_value=0)
    return y, M.LayerState(angle=angle, ssm=ssm, k=k, v=v)


def forward_steps(cfg, p: dict, ids: mx.array, cache: M.Cache, prec, saved: list | None = None,
                  logits: bool = True):
    """T decode steps at once: ids (B, T). Returns (logits (B, T, V), cache after the T tokens).
    `saved` (a list) gets each layer's in_proj output, for rollback_cache."""
    def mixer(lcfg, p_, prefix, u, st, prec_, quant, phase, record):
        assert eligible(lcfg, p_, prefix, prec_), prefix
        zxbc = M._lin(u, p_[f"{prefix}.in_proj.weight"], prec_)
        if saved is not None:
            saved.append(zxbc)
        y, st = mixer_core(lcfg, p_, prefix, zxbc, st, prec_)
        return M._lin(y, p_[f"{prefix}.out_proj.weight"], prec_), st

    h = M.embed(p, ids)
    res, new_cache = None, []
    for i in range(cfg.n_layer):
        h, res, st = M.block_step(cfg, p, i, h, res, cache[i], prec, None, "step", None, mixer)
        new_cache.append(st)
    final_hidden, lg = M.lm_head(cfg, p, h, res, prec, None, logits)
    if saved is not None:
        saved.append(final_hidden)        # last entry: for refined_argmax / certified argmax
    return lg, tuple(new_cache)


def rollback_cache(cfg, p: dict, saved: list, cache: M.Cache, n: int, prec) -> M.Cache:
    """The cache after the first n tokens of a forward_steps call that started from `cache`."""
    return tuple(mixer_core(cfg.layer(i), p, f"backbone.layers.{i}.mixer", z[:, :n], cache[i], prec)[1]
                 for i, z in enumerate(saved[:cfg.n_layer]))


def compile_rollback(cfg, p: dict, prec):
    """rollback_cache as one compiled graph per replay length n (24 small eager graphs otherwise)."""
    nf, L = len(M.STATE_FIELDS), cfg.n_layer
    fns = {}

    def fn(saved: list, cache: M.Cache, n: int) -> M.Cache:
        if n not in fns:
            def f(*arrays):
                zs, flat = arrays[:L], arrays[L:]
                c = tuple(M.LayerState(*flat[i:i + nf]) for i in range(0, len(flat), nf))
                return [a for st in rollback_cache(cfg, p, list(zs), c, n, prec) for a in st.arrays()]
            fns[n] = mx.compile(f)
        out = fns[n](*[z[:, :n] for z in saved[:L]], *[a for st in cache for a in st.arrays()])   # shape depends on n only
        return tuple(M.LayerState(*out[i:i + nf]) for i in range(0, len(out), nf))
    return fn


def compile_verify(cfg, p: dict, prec, logits: bool = True):
    """fn(ids (1, T), cache) -> (logits, cache after T, [in_proj output per layer] + [final hidden]),
    mx.compile'd."""
    nf = len(M.STATE_FIELDS)

    def f(ids, *arrays):
        saved = []
        cache = tuple(M.LayerState(*arrays[i:i + nf]) for i in range(0, len(arrays), nf))
        lg, c = forward_steps(cfg, p, ids, cache, prec, saved, logits)
        return (lg if logits else mx.zeros((0,)), *[a for st in c for a in st.arrays()], *saved)
    compiled = mx.compile(f)
    n_cache = nf * cfg.n_layer

    def fn(ids, cache):
        lg, *out = compiled(ids, *[a for st in cache for a in st.arrays()])
        c = tuple(M.LayerState(*out[i:i + nf]) for i in range(0, n_cache, nf))
        return lg, c, out[n_cache:]
    return fn


def refined_argmax(p: dict, final_hidden: mx.array, logits: mx.array, top: int = 4,
                   weight: mx.array | None = None) -> mx.array:
    """Greedy token with near-ties settled in fp32. bf16 logits near 35 are 0.25 apart, so two
    candidates often tie or flip on the last bit, and any change in summation order (a T-row verify
    matmul vs a 1-row decode matmul) can pick a different one. Rescoring the top few bf16 candidates
    as fp32 dot products (top rows of lm_head only) makes both paths pick the same token unless they
    are truly within the hidden state's own rounding. final_hidden (..., D), logits (..., V).
    weight: the rows to rescore against, if not p's lm_head (e.g. bf16 rows behind a 4-bit head)."""
    cand = mx.argpartition(-logits, top - 1, axis=-1)[..., :top]                       # (..., top)
    w = p["lm_head.weight"] if weight is None else weight
    rows = w.rows(cand.reshape(-1)) if isinstance(w, M.QWeight) else w[cand.reshape(-1)]
    rows = rows.astype(mx.float32).reshape(*cand.shape, -1)                             # (..., top, D)
    exact = (rows * final_hidden.astype(mx.float32)[..., None, :]).sum(-1)
    return mx.take_along_axis(cand, mx.argmax(exact, axis=-1)[..., None], axis=-1)[..., 0]
