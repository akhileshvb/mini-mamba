"""The 187M draft as a Core ML program for the Apple Neural Engine (fp16, int8 weights, stateful).

The ANE runs at fp16 with no dynamic indexing (gather / scatter / dynamic slices do not compile for it),
so the port rewrites the Mamba-3 step into static, ANE-friendly ops, exactly up to fp16 rounding:

  * State-dim permutation. SISO rotates interleaved pairs (2i, 2i+1) of B and C. Permuting the state
    dims (columns of B / C in in_proj, their norm weights and biases) to (i, S+i) changes no q.k
    product, and turns the rotation into two contiguous slices.
  * Rotating-frame state (no angle state at all). Mamba-3 rotates k_s by the cumulative angle θ_s and
    q_t by θ_t, and y_t = h_t R(θ_t) q_t with h_t = α h_{t-1} + β v_{t-1} (R(θ_{t-1}) k_{t-1})ᵀ +
    γ x_t (R(θ_t) k_t)ᵀ. Keeping h'_t = h_t R(θ_t) instead gives, exactly (R(a)ᵀ R(b) = R(b - a)),
        h'_t = (α h'_{t-1} + β v_{t-1} k_{t-1}ᵀ) R(δ_t) + γ x_t k_tᵀ,     y_t = h'_t q_t,
    with unrotated q, k and only the increment δ_t = θ_t - θ_{t-1}. The cumulative angle (465 rad over
    160 tokens, hopeless in fp16) never appears, and the state shrinks by the angle.
  * Overflow-safe RMSNorm. The residual stream reaches ~2e3, whose square overflows fp16, so the norm
    reads x/64 (RMSNorm is scale-invariant; eps is scaled to match). Norm weights are folded into the
    next linear (in_proj, fc1, lm_head).

ANE compiler limits found on the way (macOS 26, M4 Pro): a state that is sliced right after read_state,
or a model with more than ~50 states, fails ANECCompile; so each layer keeps three whole states and
the rotation is u ⊙ [c, c, 1] + swap(u) ⊙ [s, -s, 0] with swap a constant permutation matmul.

The token embedding is gathered on the CPU (numpy) and fed as input; the head returns the top-K tokens
per row (that top-k runs on the CPU, the rest on the ANE).

Status: experimental, not used by the decoders. Top-1 agreement with the fp32 MLX draft is 95%; a step
is 3.3 ms at batch 1 (GPU W8 draft: 1.8 ms), and each extra batch row adds ~0.6-0.9 ms (the SSM state
update is elementwise-bound on the ANE), so branch-parallel drafting does not pay. It does run
concurrently with the GPU (verify slows ~8%).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

STATE_NAMES = ("ssm", "kp", "vp")   # rotating-frame h', unrotated previous k, previous x
RES_SCALE = 1.0 / 64


def _f16(a) -> np.ndarray:
    import mlx.core as mx
    return np.array(a.astype(mx.float32)).astype(np.float16)


def _f32(a) -> np.ndarray:
    import mlx.core as mx
    return np.array(a.astype(mx.float32))


def state_perm(S: int, N: int) -> np.ndarray:
    """Interleaved rotation pairs (2i, 2i+1), i < S, to halves (i, S+i); dims >= 2S unchanged."""
    return np.concatenate([np.arange(0, 2 * S, 2), np.arange(1, 2 * S, 2), np.arange(2 * S, N)])


def prep_weights(dcfg, dp: dict) -> dict:
    """Numpy weights for the program: permuted state dims, norm weights folded into the linears."""
    L = dcfg.layer(0)
    H, P, N, S = L.nheads, L.headdim, L.d_state, L.num_rope_angles
    DI = H * P
    perm = state_perm(S, N)
    sizes = L.split_sizes
    off = np.cumsum([0, *sizes])
    w = {"E": _f16(dp["backbone.embedding.weight"]),
         "head": (_f32(dp["lm_head.weight"]) * _f32(dp["backbone.norm_f.weight"])[None]).astype(np.float16)}
    for i in range(dcfg.n_layer):
        pre = f"backbone.layers.{i}"
        Win = _f32(dp[f"{pre}.mixer.in_proj.weight"]) * _f32(dp[f"{pre}.norm.weight"])[None]
        Bsl, Csl = slice(off[2], off[3]), slice(off[3], off[4])
        Win[Bsl] = Win[Bsl][perm]
        Win[Csl] = Win[Csl][perm]
        w[f"{i}.in"] = Win.astype(np.float16)
        w[f"{i}.out"] = _f16(dp[f"{pre}.mixer.out_proj.weight"])
        w[f"{i}.fc1"] = (_f32(dp[f"{pre}.mlp.fc1.weight"]) * _f32(dp[f"{pre}.norm2.weight"])[None]).astype(np.float16)
        w[f"{i}.fc2"] = _f16(dp[f"{pre}.mlp.fc2.weight"])
        w[f"{i}.Bw"] = _f32(dp[f"{pre}.mixer.B_norm.weight"])[perm].astype(np.float16)
        w[f"{i}.Cw"] = _f32(dp[f"{pre}.mixer.C_norm.weight"])[perm].astype(np.float16)
        w[f"{i}.Bb"] = _f32(dp[f"{pre}.mixer.B_bias"])[:, 0, perm].astype(np.float16)   # (H, N)
        w[f"{i}.Cb"] = _f32(dp[f"{pre}.mixer.C_bias"])[:, 0, perm].astype(np.float16)
        w[f"{i}.dtb"] = _f32(dp[f"{pre}.mixer.dt_bias"]).astype(np.float16)
        w[f"{i}.D"] = _f32(dp[f"{pre}.mixer.D"]).astype(np.float16)
    sw = np.zeros((N, N), np.float16)                    # u @ sw = [u_b, u_a, 0]
    sw[S + np.arange(S), np.arange(S)] = 1
    sw[np.arange(S), S + np.arange(S)] = 1
    w["swap"] = sw
    w["dims"] = dict(D=dcfg.d_model, H=H, P=P, N=N, S=S, DI=DI, FF=dcfg.d_intermediate, V=w["head"].shape[0],
                     L=dcfg.n_layer, sizes=list(sizes), eps=dcfg.norm_eps, bc_eps=L.bc_norm_eps, A_floor=L.A_floor)
    return w


def _rms(mb, x, eps, scale=1.0):
    """x / rms(x) over the last axis (no weight), reading x*scale (exact: RMSNorm is scale-invariant)."""
    if scale != 1.0:
        x = mb.mul(x=x, y=np.float16(scale))
        eps = eps * scale * scale
    ms = mb.reduce_mean(x=mb.mul(x=x, y=x), axes=[-1], keep_dims=True)
    return mb.mul(x=x, y=mb.rsqrt(x=mb.add(x=ms, y=np.float16(max(eps, 6e-8)))))


def _sl(mb, x, a, b):
    """Static slice [a, b) of the last axis."""
    shape = list(x.shape)
    begin = [0] * len(shape)
    begin[-1] = a
    size = shape[:-1] + [b - a]
    return mb.slice_by_size(x=x, begin=begin, size=size)


def _mixer(mb, w, d, i, h, st):
    """One Mamba-3 SISO token update for B rows. h: (B, D) normed input. st: dict of (B, ...) states.
    Returns (out (B, D), new states)."""
    H, P, N, S, DI = d["H"], d["P"], d["N"], d["S"], d["DI"]
    Bsz = h.shape[0]
    f16 = np.float16
    zxbc = mb.linear(x=h, weight=w[f"{i}.in"])
    off = np.cumsum([0, *d["sizes"]])
    z = mb.reshape(x=_sl(mb, zxbc, off[0], off[1]), shape=[Bsz, H, P])
    x = mb.reshape(x=_sl(mb, zxbc, off[1], off[2]), shape=[Bsz, H, P])
    Bv = _sl(mb, zxbc, off[2], off[3])
    Cv = _sl(mb, zxbc, off[3], off[4])
    ddt, dA, tr = (_sl(mb, zxbc, off[j], off[j + 1]) for j in (4, 5, 6))       # (B, H)
    ang = _sl(mb, zxbc, off[7], off[8])                                          # (B, S)

    # per-head scalars
    neg = mb.minimum(x=dA, y=f16(0))
    ht = mb.add(x=mb.relu(x=dA), y=mb.real_div(x=f16(1), y=mb.sub(x=f16(1), y=neg)))
    A = mb.minimum(x=mb.mul(x=ht, y=f16(-1)), y=f16(-d["A_floor"]))
    dt = mb.softplus(x=mb.add(x=ddt, y=w[f"{i}.dtb"]))
    trap = mb.sigmoid(x=tr)
    alpha = mb.exp(x=mb.mul(x=A, y=dt))
    gamma = mb.mul(x=trap, y=dt)
    beta = mb.mul(x=mb.sub(x=dt, y=gamma), y=alpha)                              # (1 - trap) dt alpha

    # B / C norm (+ weight), per-head bias -> (B, H, N)
    Bn = mb.mul(x=_rms(mb, Bv, d["bc_eps"]), y=w[f"{i}.Bw"])
    Cn = mb.mul(x=_rms(mb, Cv, d["bc_eps"]), y=w[f"{i}.Cw"])
    k = mb.add(x=mb.expand_dims(x=Bn, axes=[1]), y=w[f"{i}.Bb"])
    q = mb.add(x=mb.expand_dims(x=Cn, axes=[1]), y=w[f"{i}.Cb"])

    # rotating-frame update, h' = (α h' + β v_prev k_prevᵀ) R(δ) + γ x kᵀ, δ = π tanh(ang) dt.
    # A row vector u times R = [[c, -s], [s, c]] on dims (i, S+i) is u ⊙ [c, c, 1] + swap(u) ⊙ [s, -s, 0],
    # swap(u) = [u_b, u_a, 0] a matmul by a constant permutation (state reads cannot be sliced on the
    # ANE). The rank-2 part is one batched matmul [v_prev, x] @ [β (k_prev R); γ k].
    delta = mb.mul(x=mb.expand_dims(x=mb.mul(x=mb.tanh(x=ang), y=f16(math.pi)), axes=[1]),
                   y=mb.expand_dims(x=dt, axes=[2]))                             # (B, H, S)
    c, s = mb.cos(x=delta), mb.sin(x=delta)
    Cv = mb.concat(values=[c, c, np.ones((Bsz, H, N - 2 * S), f16)], axis=-1)   # (B, H, N)
    Sv = mb.concat(values=[s, mb.mul(x=s, y=f16(-1)), np.zeros((Bsz, H, N - 2 * S), f16)], axis=-1)
    swap = lambda t: mb.matmul(x=t, y=w["swap"])                                 # noqa: E731
    kp = st["kp"]
    kpR = mb.add(x=mb.mul(x=kp, y=Cv), y=mb.mul(x=swap(kp), y=Sv))               # k_prev R
    al = mb.expand_dims(x=alpha, axes=[2])                                       # (B, H, 1)
    Ca = mb.expand_dims(x=mb.mul(x=Cv, y=al), axes=[2])                          # α [c, c, 1], (B, H, 1, N)
    Sa = mb.expand_dims(x=mb.mul(x=Sv, y=al), axes=[2])
    U = mb.concat(values=[mb.expand_dims(x=st["vp"], axes=[3]), mb.expand_dims(x=x, axes=[3])], axis=3)  # (B, H, P, 2)
    Wm = mb.concat(values=[mb.expand_dims(x=mb.mul(x=kpR, y=mb.expand_dims(x=beta, axes=[2])), axes=[2]),
                           mb.expand_dims(x=mb.mul(x=k, y=mb.expand_dims(x=gamma, axes=[2])), axes=[2])], axis=2)  # (B, H, 2, N)
    h0 = st["ssm"]
    ssm = mb.add(x=mb.add(x=mb.mul(x=h0, y=Ca), y=mb.mul(x=swap(h0), y=Sa)), y=mb.matmul(x=U, y=Wm))
    y = mb.reshape(x=mb.matmul(x=ssm, y=mb.expand_dims(x=q, axes=[3])), shape=[Bsz, H, P])
    y = mb.add(x=y, y=mb.mul(x=x, y=mb.expand_dims(x=w[f"{i}.D"], axes=[1])))
    y = mb.mul(x=y, y=mb.silu(x=z))
    out = mb.linear(x=mb.reshape(x=y, shape=[Bsz, DI]), weight=w[f"{i}.out"])
    return out, {"ssm": ssm, "kp": k, "vp": x}


def _body(mb, w, d, emb, states):
    """All layers for one token per row. emb: (B, D). Returns (final normed hidden, new states)."""
    res = emb
    new = []
    for i in range(d["L"]):
        h = _rms(mb, res, d["eps"], RES_SCALE)
        out, ns = _mixer(mb, w, d, i, h, states[i])
        res = mb.add(x=res, y=out)
        h = _rms(mb, res, d["eps"], RES_SCALE)
        y = mb.linear(x=h, weight=w[f"{i}.fc1"])
        y = mb.mul(x=_sl(mb, y, 0, d["FF"]), y=mb.silu(x=_sl(mb, y, d["FF"], 2 * d["FF"])))
        res = mb.add(x=res, y=mb.linear(x=y, weight=w[f"{i}.fc2"]))
        new.append(ns)
    return _rms(mb, res, d["eps"], RES_SCALE), new


def state_shapes(d: dict, B: int) -> dict:
    H, P, N, S = d["H"], d["P"], d["N"], d["S"]
    return {"ssm": (B, H, P, N), "kp": (B, H, N), "vp": (B, H, P)}


def build_step(w: dict, B: int, topk: int = 8):
    """Stateful single-step program: x (B, D) embeddings -> top-k (values, indices) per row."""
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types
    d = w["dims"]
    shp = state_shapes(d, B)
    specs = [mb.TensorSpec((B, d["D"]), dtype=types.fp16)]
    names = []
    for i in range(d["L"]):
        for n in STATE_NAMES:
            specs.append(mb.StateTensorSpec(shp[n], dtype=types.fp16))
            names.append(f"s{i}_{n}")

    def inner(x, *sts):
        reads = [mb.read_state(input=s) for s in sts]
        ns_ = len(STATE_NAMES)
        states = [dict(zip(STATE_NAMES, reads[ns_ * i:ns_ * i + ns_])) for i in range(d["L"])]
        hid, new = _body(mb, w, d, x, states)
        for i in range(d["L"]):
            for j, n in enumerate(STATE_NAMES):
                mb.coreml_update_state(state=sts[ns_ * i + j], value=new[i][n])
        lg = mb.linear(x=hid, weight=w["head"])
        vals, idx = mb.topk(x=lg, k=topk, axis=-1)
        return vals, idx

    return _program(mb, ct, specs, ["x", *names], inner), names


def _program(mb, ct, specs, arg_names, inner):
    """mb.program names inputs after the function's parameters, so build one with these names."""
    ns = {"inner": inner}
    exec(f"def prog({', '.join(arg_names)}):\n    return inner({', '.join(arg_names)})", ns)
    return mb.program(input_specs=specs, opset_version=ct.target.macOS15)(ns["prog"])


def convert(prog, path: str | Path, int8: bool = True):
    import coremltools as ct
    m = ct.convert(prog, minimum_deployment_target=ct.target.macOS15, compute_units=ct.ComputeUnit.CPU_AND_NE)
    if int8:
        cfg = ct.optimize.coreml.OptimizationConfig(global_config=ct.optimize.coreml.OpLinearQuantizerConfig(
            mode="linear_symmetric", weight_threshold=4096))
        m = ct.optimize.coreml.linear_quantize_weights(m, cfg)
    m.save(str(path))
    return ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE)


def _rot_rows(t: np.ndarray, ang: np.ndarray, S: int, sign: float) -> np.ndarray:
    """Rows of t (..., N), halves layout, times R(sign·ang): [u0 c + u1 s', u1 c - u0 s'], s' = sign·sin."""
    c, s = np.cos(ang), sign * np.sin(ang)
    u0, u1 = t[..., :S], t[..., S:2 * S]
    return np.concatenate([u0 * c + u1 * s, u1 * c - u0 * s, t[..., 2 * S:]], axis=-1)


def mlx_state_to_ane(dcfg, cache, B: int) -> dict:
    """An MLX draft cache (batch 1) as ANE state arrays (B rows): permuted state dims, the SSM state
    moved to the rotating frame (h' = h R(θ)) and the stored k un-rotated (R(θ)ᵀ k̃ = k̃ R(θ))."""
    L = dcfg.layer(0)
    S = L.num_rope_angles
    perm = state_perm(S, L.d_state)
    out = {}
    for i, st in enumerate(cache):
        ang = _f32(st.angle)[0]                                         # (H, S)
        ssm = _rot_rows(_f32(st.ssm)[0][..., perm], ang[:, None, :], S, 1.0)
        kp = _rot_rows(_f32(st.k)[0, 0][..., perm], ang, S, 1.0)
        vals = {"ssm": ssm, "kp": kp, "vp": _f32(st.v)[0]}
        for n, a in vals.items():
            out[f"s{i}_{n}"] = np.broadcast_to(a.astype(np.float16).astype(np.float32), (B, *a.shape)).copy()   # write_state takes fp32
    return out
