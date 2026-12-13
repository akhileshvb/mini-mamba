"""Quantization for the MLX model: fake quantizers for the M.QuantConfig hook points, MLX g64
weights, GPTQ, Hadamard rotations, and export to real mx.quantized_matmul weights.

Weight format "g64" is MLX's affine group quantization (mx.quantize): per row, groups of 64 input
columns share a scale and a bias. Fake quant = mx.dequantize(mx.quantize(w)).
"""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import numpy as np

from mamba3 import model as M

# Numeric policy of every quantization experiment: fp32 with the angle state wrapped to [0, 2π),
# so fp32 keeps ~1e-7 rad resolution at any length. Parity tests keep the unwrapped convention.
QUANT_PREC = replace(M.FP32, name="fp32_wrap", wrap_angles=True)

GROUP = 64
MODULES = ("mixer.in_proj", "mixer.out_proj", "mlp.fc1", "mlp.fc2")
SLICES = M.IN_PROJ_SLICES
BF16 = mx.bfloat16
EMB = "backbone.embedding.weight"


def wkey(i: int, module: str) -> str:
    return f"backbone.layers.{i}.{module}.weight"


def slice_rows(cfg, s: str) -> slice:
    """Rows of in_proj that produce slice s."""
    b = np.cumsum([0] + cfg.split_sizes)
    i = SLICES.index(s)
    return slice(int(b[i]), int(b[i + 1]))


def forward_hidden(cfg, p, ids, quant=None, record=None, prec=QUANT_PREC):
    """Chunked forward, final hidden states only (B, L, D)."""
    fh, _, _ = M.forward_chunked(cfg, p, mx.array(ids), prec=prec, quant=quant, record=record, logits=False)
    mx.eval(fh)
    return fh


def uniform_fq(absmax: float, bits: int, mode: str):
    """Symmetric b-bit on [-absmax, absmax], one scale. mode "rtn" or "floor" (biased by -Δ/2)."""
    qmax = 2 ** (bits - 1) - 1
    delta = absmax / qmax
    rnd = mx.round if mode == "rtn" else mx.floor
    return lambda x: mx.clip(rnd(x / delta), -qmax, qmax) * delta


def ef_fq(absmax: float, bits: int, mode: str, stats: dict | None = None):
    """Error feedback over a sequence x (B, L, C), sequential in L:
    v_t = x_t + r_{t-1}, q_t = Q(v_t), r_t = v_t - q_t. The error telescopes, so its mean is ~0 even
    for a biased Q (floor). Over a teacher-forced sequence this equals quantizing step by step."""
    qmax = 2 ** (bits - 1) - 1
    delta = absmax / qmax
    rnd = {"rtn": np.round, "floor": np.floor}[mode]

    def fn(x):
        xn = np.array(x.astype(mx.float32), dtype=np.float64)
        q, r = np.empty_like(xn), np.zeros(xn.shape[::2])
        for t in range(xn.shape[1]):
            v = xn[:, t] + r
            q[:, t] = np.clip(rnd(v / delta), -qmax, qmax) * delta
            r = v - q[:, t]
        if stats is not None:
            accumulate_error(stats, q - xn, delta)
        return mx.array(q.astype(np.float32))
    return fn


def per_token_fq(bits: int):
    """Symmetric b-bit RTN, one dynamic scale per token (absmax over the channel axis)."""
    qmax = 2 ** (bits - 1) - 1

    def fn(x):
        delta = mx.maximum(mx.max(mx.abs(x), axis=-1, keepdims=True), 1e-30) / qmax
        return mx.clip(mx.round(x / delta), -qmax, qmax) * delta
    return fn


def ef_per_token_fq(bits: int):
    """Error feedback (as ef_fq) with a per-token scale."""
    qmax = 2 ** (bits - 1) - 1

    def fn(x):
        xn = np.array(x.astype(mx.float32), dtype=np.float64)
        q, r = np.empty_like(xn), np.zeros(xn.shape[::2])
        for t in range(xn.shape[1]):
            v = xn[:, t] + r
            d = np.maximum(np.abs(v).max(-1, keepdims=True), 1e-30) / qmax
            q[:, t] = np.clip(np.round(v / d), -qmax, qmax) * d
            r = v - q[:, t]
        return mx.array(q.astype(np.float32))
    return fn


def ssm_fq(bits: int):
    """ssm state: symmetric b-bit, one scale per (batch, head) (absmax over P x N) at each write."""
    qmax = 2 ** (bits - 1) - 1

    def fn(x):
        delta = mx.maximum(mx.max(mx.abs(x), axis=(-2, -1), keepdims=True), 1e-30) / qmax
        return mx.clip(mx.round(x / delta), -qmax, qmax) * delta
    return fn


def ssm_fq_sr(bits: int, seed: int = 0):
    """ssm_fq with stochastic rounding (fresh uniform noise per element and write)."""
    qmax = 2 ** (bits - 1) - 1
    key = [mx.random.key(seed)]

    def fn(x):
        key[0], sub = mx.random.split(key[0])
        delta = mx.maximum(mx.max(mx.abs(x), axis=(-2, -1), keepdims=True), 1e-30) / qmax
        u = mx.random.uniform(shape=x.shape, key=sub)
        return mx.clip(mx.floor(x / delta + u), -qmax, qmax) * delta
    return fn


def ssm_fq_ef(bits: int, carry: list):
    """Error feedback on one layer's ssm writes (fp32 residual). The residuals are appended to
    `carry` so the caller can mx.eval them with the step."""
    rtn = ssm_fq(bits)
    r = [None]

    def fn(x):
        v = x if r[0] is None else x + r[0]
        q = rtn(v)
        r[0] = v - q
        carry.append(r[0])
        return q
    return fn


def angle_fq(bits: int):
    """Wrapped angle state: uniform b-bit on [0, 2π); the top code wraps to 0."""
    delta = 2 * math.pi / 2 ** bits
    return lambda a: M.wrap_angle(mx.round(a / delta) * delta)


def act_in(bits: int, extra: list | None = None) -> M.QuantConfig:
    """Per-token `bits` at every Linear input (in_proj, out_proj, fc1, fc2), after `extra` rules."""
    return M.QuantConfig(rules=(extra or []) + [("*.input", per_token_fq(bits))])


def act_slices(bits: int) -> M.QuantConfig:
    """Per-token `bits` on every in_proj output slice."""
    return M.QuantConfig(rules=[(f"*.mixer.in_proj.{s}", per_token_fq(bits)) for s in SLICES])


def with_stats(fn, delta: float, stats: dict):
    """Wrap a fake quant to accumulate per-channel error moments into `stats`."""
    def wrapped(x):
        q = fn(x)
        accumulate_error(stats, np.array(q, np.float64) - np.array(x.astype(mx.float32), np.float64), delta)
        return q
    return wrapped


def accumulate_error(stats: dict, err: np.ndarray, delta: float) -> None:
    e = (err / delta).reshape(-1, err.shape[-1])
    stats["n"] = stats.get("n", 0) + e.shape[0]
    stats["s1"] = stats.get("s1", 0) + e.sum(0)
    stats["s2"] = stats.get("s2", 0) + (e ** 2).sum(0)


def error_summary(stats_by_layer: dict) -> dict:
    """Per-channel bias and std of the error, in quant steps Δ, summarized over (layer, channel)."""
    biases, stds = [], []
    for s in stats_by_layer.values():
        mean = s["s1"] / s["n"]
        biases.append(mean)
        stds.append(np.sqrt(np.maximum(s["s2"] / s["n"] - mean ** 2, 0)))
    b, sd = np.concatenate(biases), np.concatenate(stds)
    return {"bias_mean_abs_delta": float(np.abs(b).mean()), "bias_rms_delta": float(np.sqrt((b ** 2).mean())),
            "std_mean_delta": float(sd.mean()), "channels": int(b.size)}


def calib_absmax(cfg, p, calib, slices, prec=QUANT_PREC) -> dict:
    """{(layer, slice): absmax of that in_proj slice over the calibration windows}. Identity hooks keep only a
    running max, one window at a time (recording whole activations does not fit at 1.5B)."""
    amax = {}

    def hook(key):
        def fn(x):
            m = mx.max(mx.abs(x))
            amax[key] = m if key not in amax else mx.maximum(amax[key], m)
            return x
        return fn
    quant = M.QuantConfig(rules=[(f"backbone.layers.{i}.mixer.in_proj.{s}", hook((i, s)))
                                 for i in range(cfg.n_layer) for s in slices])
    for w in range(calib.shape[0]):
        M.forward_chunked(cfg, p, mx.array(calib[w:w + 1]), prec=prec, quant=quant, logits=False)
        mx.eval(list(amax.values()))
    return {k: float(v) for k, v in amax.items()}


def calib_absmax_recorded(cfg, p, calib, slices, prec=QUANT_PREC) -> dict:
    """The original implementation (records in_proj.out0), kept to check calib_absmax against."""
    rec = {}
    M.forward_chunked(cfg, p, mx.array(calib), prec=prec, record=rec, logits=False)
    bounds = np.cumsum([0] + cfg.split_sizes)
    idx = {n: i for i, n in enumerate(SLICES)}
    return {(i, s): float(mx.abs(rec[f"backbone.layers.{i}.mixer.in_proj.out0"][..., int(bounds[idx[s]]):int(bounds[idx[s] + 1])]).max())
            for i in range(cfg.n_layer) for s in slices}


def g64(w: mx.array, bits: int) -> mx.array:
    return mx.dequantize(*mx.quantize(w, group_size=GROUP, bits=bits), group_size=GROUP, bits=bits)


def quantize_rows(w: mx.array, rows: slice, bits: int) -> mx.array:
    """Symmetric per-output-channel RTN of w[rows] (absmax per row); other rows unchanged."""
    qmax = 2 ** (bits - 1) - 1
    sub = w[rows]
    delta = mx.max(mx.abs(sub), axis=1, keepdims=True) / qmax
    q = mx.clip(mx.round(sub / delta), -qmax, qmax) * delta
    return mx.concatenate([w[:rows.start], q, w[rows.stop:]], axis=0)


def per_channel(w: mx.array, bits: int) -> mx.array:
    return quantize_rows(w, slice(0, w.shape[0]), bits)


def quantize_modules(cfg, p, modules=MODULES, bits: int = 4, fmt=g64, in_proj: dict | None = None) -> dict:
    """Fake-quant `modules` in every layer; in_proj: {layer: weight} overrides in_proj."""
    q = dict(p)
    for i in range(cfg.n_layer):
        for m in modules:
            q[wkey(i, m)] = fmt(p[wkey(i, m)], bits)
        if in_proj is not None:
            q[wkey(i, "mixer.in_proj")] = in_proj[i]
    mx.eval(q)
    return q


def in_proj_by_slice(cfg, w: mx.array, slice_bits: dict) -> mx.array:
    """g64 RTN with a bit width per in_proj slice (missing / None = unquantized)."""
    parts = []
    for s in SLICES:
        rows = w[slice_rows(cfg, s)]
        parts.append(rows if slice_bits.get(s) is None else g64(rows, slice_bits[s]))
    return mx.concatenate(parts, axis=0)


def row_bits(cfg, slice_bits: dict) -> np.ndarray:
    return np.concatenate([np.full(slice_rows(cfg, s).stop - slice_rows(cfg, s).start, slice_bits[s]) for s in SLICES])


def avg_bits(cfg, slice_bits: dict) -> float:
    return float(row_bits(cfg, slice_bits).mean())


def bias_correction(cfg, p, pq, ids, a_bits: int = 8) -> M.QuantConfig:
    """Per in_proj output channel b = E[W u - Ŵ Q(u)] on the quantized model's own inputs u.
    Returns rules adding b to each in_proj slice."""
    sums = {i: mx.zeros((sum(cfg.split_sizes),)) for i in range(cfg.n_layer)}
    n_tok = [0]
    aq = per_token_fq(a_bits)

    def hook(i):
        W, Wq = p[wkey(i, "mixer.in_proj")], pq[wkey(i, "mixer.in_proj")]

        def fn(u):
            u2 = u.reshape(-1, u.shape[-1])
            sums[i] = sums[i] + mx.sum(u2 @ W.T - aq(u2) @ Wq.T, axis=0)
            if i == 0:
                n_tok[0] += u2.shape[0]
            return aq(u)
        return fn
    quant = M.QuantConfig(rules=[(f"backbone.layers.{i}.mixer.in_proj.input", hook(i)) for i in range(cfg.n_layer)]
                          + [("*.input", aq)])
    for w in range(ids.shape[0]):
        forward_hidden(cfg, pq, ids[w:w + 1], quant)
        mx.eval(list(sums.values()))
    bounds = np.cumsum([0] + cfg.split_sizes)
    rules = []
    for i in range(cfg.n_layer):
        b = sums[i] / n_tok[0]
        for k, s in enumerate(SLICES):
            rules.append((f"backbone.layers.{i}.mixer.in_proj.{s}", lambda x, v=b[int(bounds[k]):int(bounds[k + 1])]: x + v))
    return M.QuantConfig(rules=rules)


def hessians(cfg, p, ids, modules=("mixer.in_proj",), prec=QUANT_PREC, f64: bool = True) -> dict:
    """{(layer, module): Σ u uᵀ} of each Linear's inputs u, one window at a time: float64 numpy, or
    (f64=False) fp32 MLX arrays summed on the GPU, half the memory (1.5B: ~4 GB instead of ~8)."""
    if not f64:
        return _hessians_f32(cfg, p, ids, modules, prec)
    H, acc = {}, {}

    def hook(key):
        def fn(u):
            u2 = u.reshape(-1, u.shape[-1]).astype(mx.float32)
            acc[key] = u2.T @ u2
            return u
        return fn
    quant = M.QuantConfig(rules=[(f"backbone.layers.{i}.{m}.input", hook((i, m)))
                                 for i in range(cfg.n_layer) for m in modules])
    for w in range(ids.shape[0]):
        forward_hidden(cfg, p, ids[w:w + 1], quant, prec=prec)
        for k, v in acc.items():
            H[k] = H.get(k, 0) + np.array(v, np.float64)
        acc.clear()
    return H


def _hessians_f32(cfg, p, ids, modules, prec) -> dict:
    H = {}

    def hook(key):
        def fn(u):
            u2 = u.reshape(-1, u.shape[-1]).astype(mx.float32)
            H[key] = u2.T @ u2 if key not in H else H[key] + u2.T @ u2
            return u
        return fn
    quant = M.QuantConfig(rules=[(f"backbone.layers.{i}.{m}.input", hook((i, m)))
                                 for i in range(cfg.n_layer) for m in modules])
    for w in range(ids.shape[0]):
        forward_hidden(cfg, p, ids[w:w + 1], quant, prec=prec)
        mx.eval(list(H.values()))
    return H


def group_params(Wg: np.ndarray, bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """mx.quantize's scale / bias for each row of a column group Wg (rows, 64), per-row bits."""
    s, b = np.empty(Wg.shape[0]), np.empty(Wg.shape[0])
    for nb in np.unique(bits):
        idx = np.nonzero(bits == nb)[0]
        _, sc, bi = mx.quantize(mx.array(Wg[idx].astype(np.float32)), group_size=GROUP, bits=int(nb))
        s[idx], b[idx] = np.array(sc, np.float64)[:, 0], np.array(bi, np.float64)[:, 0]
    return s, b


def group_params_bf16(Wg: np.ndarray, bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """As group_params, from the bf16 weights, so scale / bias are what a bf16 QWeight stores."""
    _, sc, bi = mx.quantize(mx.array(Wg.astype(np.float32)).astype(BF16), group_size=GROUP, bits=int(bits[0]))
    return np.array(sc.astype(mx.float32), np.float64)[:, 0], np.array(bi.astype(mx.float32), np.float64)[:, 0]


def _q(w, s, b, levels):
    # mx.quantize rounds half up: floor(x + 0.5), not round-half-even.
    return np.clip(np.floor((w - b) / s + 0.5), 0, levels) * s + b


def gptq(W: np.ndarray, H: np.ndarray, bits: np.ndarray, damp: float = 0.01, block: int = 128,
         params=group_params) -> np.ndarray:
    """GPTQ of W (out, in) against H (in, in), per-row bit widths. Each group of 64 columns takes
    its scale / bias from `params` of the current (error-updated) weights at the group's start."""
    W = W.astype(np.float64).copy()
    n = W.shape[1]
    H = H.copy()
    dead = np.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += damp * np.mean(np.diag(H)) * np.eye(n)
    U = np.linalg.cholesky(np.linalg.inv(H)).T          # Hinv = Uᵀ U, U upper
    levels = (2.0 ** bits - 1)
    Q = np.zeros_like(W)
    for b0 in range(0, n, block):
        b1 = min(b0 + block, n)
        W1, E1 = W[:, b0:b1].copy(), np.zeros((W.shape[0], b1 - b0))
        for i in range(b1 - b0):
            if (b0 + i) % GROUP == 0:
                s, bb = params(W1[:, i:i + GROUP], bits)
            q = _q(W1[:, i], s, bb, levels)
            Q[:, b0 + i] = q
            e = (W1[:, i] - q) / U[b0 + i, b0 + i]
            W1[:, i:] -= np.outer(e, U[b0 + i, b0 + i:b1])
            E1[:, i] = e
        W[:, b1:] -= E1 @ U[b0:b1, b1:]
    return Q


def gptq_in_proj(cfg, p, H: dict, slice_bits: dict) -> dict:
    rb = row_bits(cfg, slice_bits)
    return {i: mx.array(gptq(np.array(p[wkey(i, "mixer.in_proj")], np.float64), H[(i, "mixer.in_proj")], rb).astype(np.float32))
            for i in range(cfg.n_layer)}


def check_gptq_grid(cfg, w_gptq: mx.array, slice_bits: dict) -> float:
    """Max |w - g64(w)|: 0 if mx.quantize would store the GPTQ result as is."""
    return float(mx.max(mx.abs(w_gptq - in_proj_by_slice(cfg, w_gptq, slice_bits))))


def sylvester(n: int) -> np.ndarray:
    H = np.ones((1, 1))
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    assert H.shape[0] == n
    return H


def paley12() -> np.ndarray:
    """Hadamard matrix of order 12 (Paley construction I, q = 11)."""
    q = 11
    residues = {(x * x) % q for x in range(1, q)}
    chi = lambda a: 0 if a % q == 0 else (1 if a % q in residues else -1)  # noqa: E731
    Qm = np.array([[chi(j - i) for j in range(q)] for i in range(q)], float)
    S = np.zeros((q + 1, q + 1))
    S[0, 1:], S[1:, 0], S[1:, 1:] = 1, -1, Qm
    H = np.eye(q + 1) + S
    assert np.allclose(H @ H.T, (q + 1) * np.eye(q + 1))
    return H


def residual_rotation(d: int, seed: int = 0) -> np.ndarray:
    """Q = diag(±1) H / sqrt(d): H = H_d for a power of two (1.5B: 2048), else H12 ⊗ H_{d/12} (187M: 768)."""
    H = sylvester(d) if d & (d - 1) == 0 else np.kron(paley12(), sylvester(d // 12))
    H = H / np.sqrt(d)
    s = np.random.default_rng(seed).choice([-1.0, 1.0], d)
    Q = s[:, None] * H
    assert np.allclose(Q @ Q.T, np.eye(d), atol=1e-10)
    return Q


def _rotate_blocks(cfg, p, Qm) -> dict:
    """Fold each block norm into in_proj / fc1, then W diag(w) Q and Qᵀ W for out_proj / fc2."""
    q = dict(p)
    for i in range(cfg.n_layer):
        pre = f"backbone.layers.{i}"
        for norm, lin in (("norm", "mixer.in_proj"), ("norm2", "mlp.fc1")):
            q[wkey(i, lin)] = (p[wkey(i, lin)] * p[f"{pre}.{norm}.weight"][None]) @ Qm
            q[f"{pre}.{norm}.weight"] = mx.ones_like(p[f"{pre}.{norm}.weight"])
        for lin in ("mixer.out_proj", "mlp.fc2"):
            q[wkey(i, lin)] = Qm.T @ p[wkey(i, lin)]
    return q


def rotate_residual(cfg, p, Q: np.ndarray) -> dict:
    """Offline QuaRot-style residual rotation: embedding E Q, lm_head E diag(w_f) Q (untied)."""
    Qm = mx.array(Q.astype(np.float32))
    q = _rotate_blocks(cfg, p, Qm)
    E = p[EMB]
    q[EMB] = E @ Qm
    q["lm_head.weight"] = (E * p["backbone.norm_f.weight"][None]) @ Qm
    q["backbone.norm_f.weight"] = mx.ones_like(p["backbone.norm_f.weight"])
    mx.eval(q)
    return q


def rotate_residual_online(cfg, p, Q: np.ndarray) -> dict:
    """Residual rotation that keeps the vocab tied: the model rotates E[id] by Q after the gather
    and back before norm_f (M.RESIDUAL_ROT)."""
    q = _rotate_blocks(cfg, p, mx.array(Q.astype(np.float32)))
    q[M.RESIDUAL_ROT] = mx.array(Q.astype(np.float32))
    mx.eval(q)
    return q


def x_rotate(cfg, p) -> dict:
    """Per-head Hadamard Hm (P x P) on x: in_proj x rows W_h -> Hmᵀ W_h, "<mixer>.x_rot" = Hm."""
    H, P = cfg.nheads, cfg.headdim
    Hm = mx.array((sylvester(P) / np.sqrt(P)).astype(np.float32))
    q = dict(p)
    xs = slice_rows(cfg, "x")
    for i in range(cfg.n_layer):
        W = p[wkey(i, "mixer.in_proj")]
        Wx = (Hm.T[None] @ W[xs].reshape(H, P, -1)).reshape(H * P, -1)
        q[wkey(i, "mixer.in_proj")] = mx.concatenate([W[:xs.start], Wx, W[xs.stop:]], axis=0)
        q[f"backbone.layers.{i}.mixer.x_rot"] = Hm
    mx.eval(q)
    return q


def plain_state_dims(cfg) -> list[int]:
    """The state dims of B / C that RoPE does not rotate (SISO: 64..127; MIMO: 32..63, 96..127)."""
    N, S = cfg.d_state, cfg.num_rope_angles
    if cfg.rotate_pairwise:
        return list(range(2 * S, N))
    half = N // 2
    return list(range(S, half)) + list(range(half + S, N))


def state_dim_rotate(cfg, p, dims: list[int]) -> dict:
    """Hadamard on the state dims `dims` of B / C (see M.state_dim_rotation). Exact in fp32 for
    dims = plain_state_dims(cfg); mixing dims across rotary pairs is not."""
    N, G = cfg.d_state, cfg.ngroups
    D = np.array(dims)
    Hd = sylvester(len(D)) / np.sqrt(len(D))
    perm = np.concatenate([D, np.setdiff1d(np.arange(N), D)])
    b = np.cumsum([0] + cfg.split_sizes)
    q = dict(p)
    for i in range(cfg.n_layer):
        pre = f"backbone.layers.{i}.mixer"
        R = p[f"{pre}.B_bias"].shape[1]
        W = np.array(p[f"{pre}.in_proj.weight"], np.float64)
        for sl in (2, 3):                                   # B, C rows: "(r g n)"
            for blk in range(R * G):
                rows = int(b[sl]) + blk * N + D
                W[rows] = Hd.T @ W[rows]
        q[f"{pre}.in_proj.weight"] = mx.array(W.astype(np.float32))
        for which in ("B", "C"):
            bias = np.array(p[f"{pre}.{which}_bias"], np.float64)
            bias[..., D] = bias[..., D] @ Hd
            q[f"{pre}.{which}_bias"] = mx.array(bias.astype(np.float32))
            w = np.array(p[f"{pre}.{which}_norm.weight"], np.float64)
            q[f"{pre}.{which}_norm_rot"] = mx.array((Hd.T @ np.diag(w[D]) @ Hd).astype(np.float32))
            w[D] = 1.0
            q[f"{pre}.{which}_norm.weight"] = mx.array(w.astype(np.float32))
        q[f"{pre}.bc_perm"] = mx.array(perm.astype(np.int32))
        q[f"{pre}.bc_inv"] = mx.array(np.argsort(perm).astype(np.int32))
    mx.eval(q)
    return q


def fp_equivalence(cfg, p, q, ids, decode_steps: int = 16) -> dict:
    """max |Δ logit| between two (rotated) fp32 models: chunked prefill, then greedy decode steps."""
    fh0, lg0, c0 = M.forward_chunked(cfg, p, mx.array(ids), prec=QUANT_PREC)
    fh1, lg1, c1 = M.forward_chunked(cfg, q, mx.array(ids), prec=QUANT_PREC)
    out = {"prefill_maxabs_logit": float(mx.max(mx.abs(lg0 - lg1))),
           "prefill_max_logit": float(mx.max(mx.abs(lg0)))}
    tok = mx.array(ids[:, -1])
    worst = 0.0
    for _ in range(decode_steps):
        _, a, c0 = M.step(cfg, p, tok, c0, QUANT_PREC)
        _, b, c1 = M.step(cfg, q, tok, c1, QUANT_PREC)
        worst = max(worst, float(mx.max(mx.abs(a - b))))
        tok = mx.argmax(a, axis=-1)
    out[f"decode{decode_steps}_maxabs_logit"] = worst
    return out


def quantize_params(params: dict, bits: int = 4, group_size: int = GROUP, embedding: bool = True,
                    embedding_bits: int | None = None, lm_head_bits: int | None = None) -> dict:
    """RTN via mx.quantize: every 2-D block matrix at `bits`; the embedding at embedding_bits
    (default bits) or kept if not `embedding`; lm_head tied unless lm_head_bits (untied copy)."""
    def qw(v, b):
        wq, sc, bi = mx.quantize(v, group_size=group_size, bits=b)
        return M.QWeight(wq, sc, bi, group_size, b, tuple(v.shape))
    out = {}
    for k, v in params.items():
        if k == "lm_head.weight" or isinstance(v, M.QWeight) or v.ndim != 2:
            out[k] = v
        elif k == EMB:
            out[k] = qw(v, embedding_bits or bits) if embedding else v
        else:
            out[k] = qw(v, bits)
    out["lm_head.weight"] = out[EMB] if lm_head_bits is None else qw(params[EMB], lm_head_bits)
    mx.eval(_arrays(out))
    return out


def _arrays(p: dict) -> list:
    return [a for v in p.values() for a in ((v.wq, v.scales, v.biases) if isinstance(v, M.QWeight) else (v,))]


def pack_codes(codes: np.ndarray, bits: int) -> mx.array:
    """(rows, cols) ints in [0, 2^bits) -> (rows, cols * bits / 32) uint32, LSB-first bitstream
    (MLX's packing, checked against mx.quantize at 3 / 4 / 8 bits in tests/test_studies.py)."""
    rows, cols = codes.shape
    out = []
    for r0 in range(0, rows, PACK_ROWS):     # row blocks: the uint64 bitstream is 64 x bits bytes per code
        c = codes[r0:r0 + PACK_ROWS]
        bitstream = ((c[..., None].astype(np.uint64) >> np.arange(bits, dtype=np.uint64)) & 1).reshape(len(c), -1)
        words = bitstream.reshape(len(c), -1, 32) << np.arange(32, dtype=np.uint64)
        out.append(words.sum(-1).astype(np.uint32))
    return mx.array(np.concatenate(out))


PACK_ROWS = 4096


def qweight(codes, scales, biases, bits) -> M.QWeight:
    return M.QWeight(pack_codes(codes, bits), mx.array(scales.astype(np.float32)).astype(BF16),
                     mx.array(biases.astype(np.float32)).astype(BF16), GROUP, bits, tuple(codes.shape))


def gptq_codes(W: np.ndarray, H: np.ndarray | None, bits: int):
    """GPTQ (H given) or RTN (H None) on the bf16-scaled g64 grid. Returns (codes, scales (rows,
    groups), biases, dequantized fp32 weights): GPTQ's own grid, stored without re-quantization."""
    rows, n = W.shape
    levels = 2 ** bits - 1
    S, B = np.empty((rows, n // GROUP)), np.empty((rows, n // GROUP))
    g = [-1]

    def params(Wg, bits_arr):
        g[0] += 1
        S[:, g[0]], B[:, g[0]] = group_params_bf16(Wg, bits_arr)
        return S[:, g[0]], B[:, g[0]]
    if H is None:
        Q = np.empty_like(W, dtype=np.float64)
        for k in range(n // GROUP):
            cols = slice(k * GROUP, (k + 1) * GROUP)
            s, b = params(W[:, cols], np.full(rows, bits))
            Q[:, cols] = _q(W[:, cols], s[:, None], b[:, None], levels)
    else:
        Q = gptq(W, H, np.full(rows, bits), params=params)
    Srep, Brep = np.repeat(S, GROUP, axis=1), np.repeat(B, GROUP, axis=1)
    codes = np.clip(np.rint((Q - Brep) / Srep), 0, levels).astype(np.int64)
    deq = codes * Srep + Brep
    assert np.abs(deq - Q).max() <= 1e-6 * max(1.0, np.abs(Q).max()), "codes do not reproduce GPTQ's weights"
    return codes, S, B, deq.astype(np.float32)


def build(cfg, p, cal, block_bits: int, method: str, hadamard: bool, xrot: bool, vocab_bits: int | None = 8,
          H_cache: dict | None = None, fake: bool = True):
    """Deployable model: block Linears at block_bits (method "rtn" | "gptq", Hessians from the fp32
    model over `cal`), optional online residual / per-head x Hadamard, tied vocab at vocab_bits
    (None = bf16). Returns (fake: fp32 params with the dequantized weights dense,
    real: QWeights with bf16 scales, everything else bf16).

    fake=False (lean, for 1.5B on 24 GB): returns (None, real); Hessians are fp32 sums on the GPU
    (each upcast to float64 for its GPTQ), and each fp32 block weight is dropped once quantized.
    Pass p as a temporary (e.g. build(cfg, M.load_model(...)[1], ...)) so the unrotated copy is
    freed after the rotation."""
    base = rotate_residual_online(cfg, p, residual_rotation(cfg.d_model)) if hadamard else dict(p)
    if xrot:
        base = x_rotate(cfg, base)
    del p
    H = None
    if method == "gptq":
        key = (hadamard, xrot)
        H = H_cache.get(key) if H_cache is not None else None
        if H is None:
            H = hessians(cfg, base, cal, MODULES, prec=M.FP32, f64=fake)
            if H_cache is not None:
                H_cache[key] = H
    out_fake, real = (dict(base) if fake else None), {}
    for i in range(cfg.n_layer):
        for m in MODULES:
            k = wkey(i, m)
            Hk = None if H is None else np.asarray(H[(i, m)], np.float64)
            codes, S, B, deq = gptq_codes(np.array(base[k], np.float64), Hk, block_bits)
            real[k] = qweight(codes, S, B, block_bits)
            mx.eval(_arrays({k: real[k]}))
            if fake:
                out_fake[k] = mx.array(deq)
            else:
                del base[k]
                if H is not None and H_cache is None:
                    del H[(i, m)]
    E = base[EMB]
    if vocab_bits is None:
        real[EMB] = E.astype(BF16)
        if fake:
            out_fake[EMB] = E
    else:
        codes, S, B, deq = rtn_codes_rows(E, vocab_bits, dequantize=fake)
        real[EMB] = qweight(codes, S, B, vocab_bits)
        if fake:
            out_fake[EMB] = mx.array(deq)
    for k, v in base.items():
        if k not in real and k != "lm_head.weight":
            real[k] = v if (v.ndim != 2 or k == M.RESIDUAL_ROT) else v.astype(BF16)
    real["lm_head.weight"] = real[EMB]
    if fake:
        out_fake["lm_head.weight"] = out_fake[EMB]
        mx.eval(list(out_fake.values()))
    mx.eval(_arrays(real))
    return out_fake, real


def rtn_codes_rows(W: mx.array, bits: int, rows: int = 8192, dequantize: bool = True):
    """gptq_codes(W, None, bits) in blocks of rows (RTN is per row, so the result is the same):
    the float64 working copies of a 1.5B vocab matrix (128256 x 2048) would need ~10 GB at once."""
    parts = [gptq_codes(np.array(W[r0:r0 + rows], np.float64), None, bits) for r0 in range(0, W.shape[0], rows)]
    codes = np.concatenate([c.astype(np.uint8) for c, _, _, _ in parts])
    S, B = np.concatenate([s for _, s, _, _ in parts]), np.concatenate([b for _, _, b, _ in parts])
    deq = np.concatenate([d for _, _, _, d in parts]) if dequantize else None
    return codes, S, B, deq


def save_deploy(real: dict, cfg_json: Path, dst: Path, meta: dict) -> None:
    """Write a build() "real" model: model.safetensors (each QWeight as <key>.wq / .scales / .biases),
    deploy.json (meta + each QWeight's group size, bits, shape), and the source config.json."""
    import json
    import shutil
    dst.mkdir(parents=True, exist_ok=True)
    arrays, qmeta = {}, {}
    for k, v in real.items():
        if k == "lm_head.weight":
            continue                                   # tied: = the embedding (checked by load_deploy)
        if isinstance(v, M.QWeight):
            arrays[f"{k}.wq"], arrays[f"{k}.scales"], arrays[f"{k}.biases"] = v.wq, v.scales, v.biases
            qmeta[k] = {"group_size": v.group_size, "bits": v.bits, "shape": list(v.shape)}
        else:
            arrays[k] = v
    assert real["lm_head.weight"] is real[EMB]
    mx.save_safetensors(str(dst / "model.safetensors"), arrays)
    (dst / "deploy.json").write_text(json.dumps({**meta, "qweights": qmeta}, indent=2))
    shutil.copy(cfg_json, dst / "config.json")


def load_deploy(src: Path):
    """(Config, params) of a save_deploy directory, dtypes as saved, lm_head tied to the embedding."""
    import json
    src = Path(src)
    qmeta = json.loads((src / "deploy.json").read_text())["qweights"]
    arrays = mx.load(str(src / "model.safetensors"))
    p = {}
    for k, q in qmeta.items():
        p[k] = M.QWeight(arrays.pop(f"{k}.wq"), arrays.pop(f"{k}.scales"), arrays.pop(f"{k}.biases"),
                         q["group_size"], q["bits"], tuple(q["shape"]))
    p.update(arrays)
    p["lm_head.weight"] = p[EMB]
    mx.eval(_arrays(p))
    return M.Config.from_json(src / "config.json"), p


def build_name(bits, method, hadamard, xrot, vocab_bits) -> str:
    return (f"W{bits} {method.upper()}" + (" + residual Hadamard" if hadamard else "") + (" + x Hadamard" if xrot else "")
            + f", vocab {'bf16' if vocab_bits is None else f'W{vocab_bits}'}")


def dense_bf16(fake: dict) -> dict:
    q = {k: (v.astype(BF16) if (v.ndim == 2 and k != M.RESIDUAL_ROT) else v) for k, v in fake.items()}
    q["lm_head.weight"] = q[EMB]
    mx.eval(list(q.values()))
    return q


def weight_exactness(real: dict, fake: dict) -> float:
    """max |dequantize(real QWeight) - fake weight|: 0 = the kernel runs exactly the fake-quant weights."""
    worst = 0.0
    for k, v in real.items():
        if isinstance(v, M.QWeight) and k != "lm_head.weight":
            dq = mx.dequantize(v.wq, v.scales.astype(mx.float32), v.biases.astype(mx.float32), v.group_size, v.bits)
            worst = max(worst, float(mx.max(mx.abs(dq - fake[k]))))
    return worst


def save_qparams(path, params: dict, meta: dict | None = None) -> None:
    """Save a params dict with QWeights (wq / scales / biases + bits, group size and shape in
    qmeta.json) to a directory: weights.safetensors, qmeta.json, and config.json copied from the
    source model's directory when meta has "model"."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    flat, qmeta = {}, {}
    for k, v in params.items():
        if isinstance(v, M.QWeight):
            flat[k + ".wq"], flat[k + ".scales"], flat[k + ".biases"] = v.wq, v.scales, v.biases
            qmeta[k] = {"bits": v.bits, "group_size": v.group_size, "shape": list(v.shape)}
        else:
            flat[k] = v
    mx.save_safetensors(str(path / "weights.safetensors"), flat)
    (path / "qmeta.json").write_text(json.dumps({"weights": qmeta, "meta": meta or {}}, indent=1))
    if meta and "model" in meta:
        src = Path(f"weights/{meta['model']}-mlx/config.json")
        if src.exists():
            shutil.copy(src, path / "config.json")


def load_qparams(path) -> dict:
    """Inverse of save_qparams; the tied lm_head points at the embedding."""
    path = Path(path)
    flat = mx.load(str(path / "weights.safetensors"))
    qmeta = json.loads((path / "qmeta.json").read_text())["weights"]
    packed = {q + s for q in qmeta for s in (".wq", ".scales", ".biases")}
    p = {k: v for k, v in flat.items() if k not in packed}
    for k, m in qmeta.items():
        p[k] = M.QWeight(flat[k + ".wq"], flat[k + ".scales"], flat[k + ".biases"], m["group_size"], m["bits"], tuple(m["shape"]))
    p["lm_head.weight"] = p[EMB]
    mx.eval(_arrays(p))
    return p
