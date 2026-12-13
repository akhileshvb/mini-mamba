"""Mamba-3 (SISO and MIMO) in MLX. Mirrors reference_torch.py: same function names, checkpoint-keyed
params, same `record` names. §1-§7 label mixer_step's steps (in_proj, per-head scalars, B/C norm,
angles, state update, readout, out_proj); §8 is the block's residual add + norm.

SISO is R = 1 (mimo_x/z/o = ones, as CUDA's step()). Cache is functional (each call returns a new
tuple of LayerState). Prefill: `forward_loop` (step by step) or `forward_chunked` (chunked scan,
= `forward`); decode: `step` / `compile_step`.
"""

from __future__ import annotations

import fnmatch
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, NamedTuple

import mlx.core as mx

from mamba3.config import Config

F32, BF16 = mx.float32, mx.bfloat16
IN_PROJ_SLICES = ("z", "x", "B", "C", "dd_dt", "dd_A", "trap", "angles")
STATE_FIELDS = ("angle", "ssm", "k", "v")


@dataclass(frozen=True)
class Precision:
    """Numeric policy: native storage/compute dtypes, plus optional CUDA-rounding emulation.

    Native dtypes (real low precision, not emulation):
      dtype:       storage dtype of 2-D weights (embedding/lm_head, in_proj, out_proj, fc1, fc2); every
                   Linear and the MLP gate run in it. All else fp32: residual stream, RMSNorms,
                   dt/A/trap, angles, SSM recurrence, readout; small params (norm weights, dt_bias,
                   B/C_bias, D) stay fp32, as in CUDA.
      state_dtype: storage dtype of angle and ssm states.
      kv_dtype:    storage dtype of k and v states.
      wrap_angles: wrap angle state into [0, 2π) on write (no math change; keeps fp32 at ~1e-7 rad
                   as the angle grows). forward_chunked also carries the cumsum wrapped per chunk, as
                   CUDA's angle_dt does.

    Emulation flags: exact bf16 rounding where CUDA rounds; compute stays fp32 (§1-§8):
      act:       outputs CUDA materializes in bf16: every Linear output (in_proj -> all 8 slices,
                 out_proj, fc1, fc2, lm_head), every RMSNorm output (block norms, norm_f,
                 B_norm, C_norm), gated mixer output y, MLP's silu(gate) and product.
                 Residual stream, dt, A, angle and ssm state stay fp32 (as in CUDA).
      kv_state:  k/v decode states stored in bf16 (mamba3.py:469-480).
      step_qk:   decode only. Rotary step kernel writes rotated q/k as bf16
                 (mamba3_mimo_rotary_step.py:198-199); chunked prefill keeps fp32.
      step_trap: decode only. step() computes sigmoid(trap) in bf16 (mamba3.py:285); chunked
                 kernel in fp32 (mamba3_siso_fwd.py:297-302).
      prefill_kernel: forward_chunked, SISO only. bf16 operands inside the chunked Triton kernel
                 (Q_store/K_store are bf16, mamba3_siso_fwd.py:612-613): rotated q (L351);
                 k_rot*scale (L336-337); carried state for readout (L406); intra-chunk
                 scores before @V (L418); decayed V for state update (L441-443).
                 (MIMO's TileLang kernel rounds elsewhere, mamba3_mimo_fwd.py; not emulated.)
      With cfg.fused_add_norm False (MIMO checkpoint), `act` also rounds the input of every
      block norm and norm_f to bf16 (block.py:52-53, mixer_seq_simple.py:205).

    kernels: run mixer through fused Metal kernels (kernels.py) where they compute the same function
      (no emulation flags, quant hooks, rotations or record); else op by op.
    Not emulated: PTX tanh/sin/cos/sigmoid/exp2 approximations, TF32 in fp32 tl.dot, accumulation
    order. forward_loop has no kernel-internal roundings to emulate (CUDA has no such path).
    """
    name: str
    dtype: mx.Dtype = mx.float32
    state_dtype: mx.Dtype = mx.float32
    kv_dtype: mx.Dtype = mx.float32
    wrap_angles: bool = False
    act: bool = False
    kv_state: bool = False
    step_qk: bool = False
    step_trap: bool = False
    prefill_kernel: bool = False
    kernels: bool = False

    @property
    def fused(self) -> bool:
        """kernels on and no CUDA-rounding emulation (fused kernels don't emulate roundings)."""
        return self.kernels and not (self.act or self.kv_state or self.step_qk or self.step_trap
                                     or self.prefill_kernel)


FP32 = Precision("fp32")
NATIVE_BF16 = Precision("native_bf16", dtype=mx.bfloat16)
NATIVE_FP16 = Precision("native_fp16", dtype=mx.float16)
CUDA_BF16 = Precision("cuda_bf16", act=True, kv_state=True, step_qk=True, step_trap=True,
                      prefill_kernel=True)
FP32_K = Precision("fp32_kernels", kernels=True)
NATIVE_BF16_K = Precision("native_bf16_kernels", dtype=mx.bfloat16, kernels=True)
NATIVE_FP16_K = Precision("native_fp16_kernels", dtype=mx.float16, kernels=True)
PRECISIONS = {p.name: p for p in (FP32, NATIVE_BF16, NATIVE_FP16, CUDA_BF16, FP32_K, NATIVE_BF16_K, NATIVE_FP16_K)}


def _bf16(x: mx.array, on: bool) -> mx.array:
    """Round to bf16 and back to fp32 when `on` (round-to-nearest-even, as torch/CUDA)."""
    return x.astype(BF16).astype(F32) if on else x


@dataclass(frozen=True)
class QWeight:
    """Weight in MLX affine group quantization (mx.quantize): per row, `group_size` input columns share
    scale and bias. Used via mx.quantized_matmul."""
    wq: mx.array
    scales: mx.array
    biases: mx.array
    group_size: int
    bits: int
    shape: tuple

    @property
    def dtype(self):
        return self.scales.dtype

    @property
    def ndim(self) -> int:
        return 2

    @property
    def nbytes(self) -> int:
        return self.wq.nbytes + self.scales.nbytes + self.biases.nbytes

    def rows(self, idx: mx.array) -> mx.array:
        """Dequantized rows w[idx] (embedding gather), shape idx.shape + (in,)."""
        flat = idx.reshape(-1)
        out = mx.dequantize(self.wq[flat], self.scales[flat], self.biases[flat], self.group_size, self.bits)
        return out.reshape(*idx.shape, self.shape[1])


RESIDUAL_ROT = "backbone.residual_rot"


def embed(p: dict, ids: mx.array) -> mx.array:
    """Embedding gather. With online residual rotation Q (p[RESIDUAL_ROT], orthogonal; quant.py),
    residual stream is rotated: h = E[id] Q here, lm_head rotates back (x Qᵀ) before norm_f, so
    embedding and lm_head stay tied."""
    w = p["backbone.embedding.weight"]
    h = w.rows(ids) if isinstance(w, QWeight) else w[ids]
    Q = p.get(RESIDUAL_ROT)
    return h if Q is None else h.astype(F32) @ Q


def _lin(x: mx.array, weight, prec: "Precision") -> mx.array:
    """Bias-free Linear in the weight's dtype (QWeight: mx.quantized_matmul); output bf16-rounded
    if `act`."""
    if isinstance(weight, QWeight):
        y = mx.quantized_matmul(x.astype(weight.dtype), weight.wq, weight.scales, weight.biases,
                                transpose=True, group_size=weight.group_size, bits=weight.bits)
        return _bf16(y, prec.act)
    return _bf16(x.astype(weight.dtype) @ weight.T, prec.act)


TWO_PI = 2 * math.pi


def wrap_angle(a: mx.array) -> mx.array:
    """Map to [0, 2π) as CUDA's angle_dt does (angle_dt.py:108)."""
    return a - TWO_PI * mx.floor(a / TWO_PI)


FakeQuant = Callable[[mx.array], mx.array]


@dataclass
class QuantConfig:
    """Fake-quant (quantize -> dequantize) at named points. No rules = identity.

    `rules`: ordered (glob pattern, fn); first match wins. Point names:
      weights:        checkpoint key, e.g. "backbone.layers.3.mixer.in_proj.weight"
                      (via `quantize_weights`; tied lm_head uses the embedding)
      in_proj slices: "<mixer prefix>.in_proj.<slice>", slice in IN_PROJ_SLICES
      Linear inputs:  "<mixer prefix>.in_proj.input", "<mixer prefix>.out_proj.input",
                      "<block prefix>.mlp.fc1.input", "<block prefix>.mlp.fc2.input"
      angle increment: "<mixer prefix>.angle_inc", π·tanh(angles)·dt, (..., H, S), before it is
                      added to the angle state
      state writes:   "<mixer prefix>.state.<field>", field in STATE_FIELDS: value stored in cache
                      (after Precision rounding); current step uses unquantized value, as CUDA does.
    """
    rules: list[tuple[str, FakeQuant]] = field(default_factory=list)
    _memo: dict = field(default_factory=dict, repr=False, compare=False)

    def lookup(self, name: str) -> FakeQuant | None:
        if name not in self._memo:
            self._memo[name] = next((fn for pat, fn in self.rules if fnmatch.fnmatchcase(name, pat)), None)
        return self._memo[name]


def fq(quant: QuantConfig | None, name: str, x: mx.array) -> mx.array:
    """Apply fake-quant registered for point `name`, if any."""
    if quant is None:
        return x
    fn = quant.lookup(name)
    return x if fn is None else fn(x)


def quantize_weights(params: dict, quant: QuantConfig | None) -> dict:
    """Return params with weight fake-quant applied (2-D matrices only), re-tying lm_head."""
    if quant is None:
        return params
    out = {k: (fq(quant, k, v) if v.ndim == 2 and k != "lm_head.weight" else v) for k, v in params.items()}
    out["lm_head.weight"] = out["backbone.embedding.weight"]
    return out


def cast_params(params: dict, prec: Precision) -> dict:
    """Store 2-D weights in prec.dtype, rest fp32. Re-ties lm_head."""
    out = {k: (v.astype(prec.dtype) if v.ndim == 2 and k != "lm_head.weight" else v) for k, v in params.items()}
    out["lm_head.weight"] = out["backbone.embedding.weight"]
    return out


def load_model(weights_dir: str | Path = "weights/siso-187m-mlx", prec: Precision = FP32):
    """Return (Config, {checkpoint_key: mx.array}) from convert.py output. bf16 checkpoint upcast
    exactly to fp32, then 2-D weights stored in prec.dtype; dt_bias, B_bias, C_bias, D stay fp32."""
    weights_dir = Path(weights_dir)
    cfg = Config.from_json(weights_dir / "config.json")
    params = {}
    for k, v in mx.load(str(weights_dir / "model.safetensors")).items():
        v = v.astype(F32)
        if v.ndim == 2:              # as cast_params; one tensor at a time, so no all-fp32 copy at load
            v = v.astype(prec.dtype)
        mx.eval(v)
        params[k] = v
    params["lm_head.weight"] = params["backbone.embedding.weight"]  # tied
    return cfg, params


@dataclass(frozen=True)
class LayerState:
    angle: mx.array  # (B, H, S)      cumulative rotation angle (wrapped only if prec.wrap_angles)
    ssm: mx.array    # (B, H, P, N)
    k: mx.array      # (B, R, H, N)   previous rotated+biased B
    v: mx.array      # (B, H, P)      previous x

    @classmethod
    def zeros(cls, cfg: Config, batch: int) -> "LayerState":
        H, P, N = cfg.nheads, cfg.headdim, cfg.d_state
        return cls(angle=mx.zeros((batch, H, cfg.num_rope_angles), F32),
                   ssm=mx.zeros((batch, H, P, N), F32),
                   k=mx.zeros((batch, cfg.mimo_rank, H, N), F32),
                   v=mx.zeros((batch, H, P), F32))

    def arrays(self) -> tuple[mx.array, ...]:
        return (self.angle, self.ssm, self.k, self.v)


Cache = tuple[LayerState, ...]


def init_cache(cfg: Config, batch: int = 1) -> Cache:
    return tuple(LayerState.zeros(cfg.layer(i), batch) for i in range(cfg.n_layer))


def write_state(prefix: str, st: LayerState, prec: Precision, quant: QuantConfig | None) -> LayerState:
    """Materialize state into cache, in order: emulated bf16 k/v (prec.kv_state), storage dtypes,
    state fake-quant. (Angle wrapping happens where the angle is produced.)"""
    st = LayerState(angle=st.angle.astype(prec.state_dtype),
                    ssm=st.ssm.astype(prec.state_dtype),
                    k=_bf16(st.k, prec.kv_state).astype(prec.kv_dtype),
                    v=_bf16(st.v, prec.kv_state).astype(prec.kv_dtype))
    return LayerState(*(fq(quant, f"{prefix}.state.{f}", a) for f, a in zip(STATE_FIELDS, st.arrays())))


def rms_norm(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    """RMSNorm over last dim, in fp32 like CUDA (layer_norm.py:270-280, layernorm_gated.py:28-30)."""
    x = x.astype(F32)
    return x * mx.rsqrt(mx.mean(mx.square(x), axis=-1, keepdims=True) + eps) * weight


def block_rms_norm(x: mx.array, weight: mx.array, eps: float, prec: "Precision") -> mx.array:
    """rms_norm for block norms and norm_f: fused mx.fast.rms_norm (fp32) under prec.fused."""
    if prec.fused:
        return mx.fast.rms_norm(x.astype(F32), weight.astype(F32), eps)
    return rms_norm(x, weight, eps)


def heavy_tail_activation(x: mx.array) -> mx.array:
    """1 + x for x >= 0, 1 / (1 - x) for x < 0 (mamba3.py:27-41)."""
    return mx.maximum(x, 0) + mx.reciprocal(1 - mx.minimum(x, 0))


def softplus(x: mx.array) -> mx.array:
    """torch.nn.functional.softplus (beta=1, threshold=20)."""
    return mx.where(x > 20, x, mx.log1p(mx.exp(mx.minimum(x, 20))))


def silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


def rotate_pairwise(t: mx.array, angle: mx.array) -> mx.array:
    """Rotate interleaved pairs (2i, 2i+1), i < S, of t (..., N) by angle[..., i]; dims >= 2S pass
    through (mamba3_mimo_rotary_step.py:278-299, SISO)."""
    S = angle.shape[-1]
    rot, rest = t[..., : 2 * S], t[..., 2 * S:]
    pairs = rot.reshape(*rot.shape[:-1], S, 2)
    t0, t1 = pairs[..., 0], pairs[..., 1]
    cos, sin = mx.cos(angle), mx.sin(angle)
    r0 = t0 * cos - t1 * sin
    r1 = t0 * sin + t1 * cos
    rotated = mx.stack([r0, r1], axis=-1).reshape(*rot.shape)
    return mx.concatenate([rotated, rest], axis=-1)


def rotate_halves(t: mx.array, angle: mx.array) -> mx.array:
    """Rotate pairs (i, i + N/2), i < S, of t by angle[..., i]; other dims pass through.
    MIMO convention (mamba3_mimo_rotary_step.py:300-324, mamba3_mimo_fwd.py:265-275)."""
    S, half = angle.shape[-1], t.shape[-1] // 2
    t0, t1 = t[..., :half], t[..., half:]
    cos, sin = mx.cos(angle), mx.sin(angle)
    r0 = t0[..., :S] * cos - t1[..., :S] * sin
    r1 = t0[..., :S] * sin + t1[..., :S] * cos
    return mx.concatenate([r0, t0[..., S:], r1, t1[..., S:]], axis=-1)


def rotate(cfg: Config, t: mx.array, angle: mx.array) -> mx.array:
    """RoPE: interleaved pairs for SISO, halves for MIMO."""
    return rotate_pairwise(t, angle) if cfg.rotate_pairwise else rotate_halves(t, angle)


def mimo_proj(p: dict, prefix: str, name: str) -> mx.array | None:
    """mimo_{x,z,o} as (R, H, P), or None for SISO (= ones)."""
    w = p.get(f"{prefix}.mimo_{name}")
    return None if w is None else w.transpose(1, 0, 2)


def up(t: mx.array, w: mx.array | None, axis: int) -> mx.array:
    """Insert rank axis at `axis` (t[..., H, P] -> [..., R, H, P]), scale rank r by w[r] (R, H, P).
    SISO (w None): just a size-1 axis."""
    t = mx.expand_dims(t, axis)
    return t if w is None else t * w


def norm_input(cfg: Config, res: mx.array, prec: "Precision") -> mx.array:
    """Block norm / norm_f input. Non-fused add+norm casts fp32 residual to weight dtype first
    (block.py:52-53); fused kernel reads fp32."""
    return _bf16(res, prec.act and not cfg.fused_add_norm)


def split_in_proj(cfg: Config, zxbc: mx.array) -> list[mx.array]:
    """Split last dim into [z, x, B, C, dd_dt, dd_A, trap, angles] (mamba3.py:106)."""
    bounds, acc = [], 0
    for s in cfg.split_sizes[:-1]:
        acc += s
        bounds.append(acc)
    return mx.split(zxbc, bounds, axis=-1)


def _rec(record: dict | None, name: str, value: mx.array) -> None:
    if record is not None:
        record.setdefault(name, []).append(value)


def x_rotation(p: dict, prefix: str) -> tuple[mx.array | None, bool]:
    """Optional per-head orthogonal rotation of x along headdim (quant.py:x_rotate).

    "<prefix>.x_rot" = Hm (P x P): in_proj's x rows replaced offline by Hmᵀ W_h, so x slice is
    x' = x Hm (quant point sees x'). Returns (Hm, rotated): rotated = True (SISO) keeps x' through
    the SSM (linear in headdim) and undoes it on y before z gate; MIMO's mimo_x doesn't commute with
    Hm, so x' is undone at once."""
    xrot = p.get(f"{prefix}.x_rot")
    return xrot, xrot is not None and mimo_proj(p, prefix, "x") is None


def state_dim_rotation(p: dict, prefix: str, t: mx.array, which: str) -> mx.array:
    """Optional orthogonal rotation Hd of state dims D of B / C (quant.py:state_dim_rotate).

    Offline: B / C rows for D replaced by Hdᵀ W_D, biases by bias_D Hd, norm weights set to 1 on D.
    rms is Hd-invariant, so norm weight w_D is applied here as dense Hdᵀ diag(w_D) Hd
    ("<prefix>.<which>_norm_rot") on permuted dims ("bc_perm" puts D first, "bc_inv" undoes it).
    If D excludes RoPE dims, every SSM output is unchanged; state is stored rotated along D."""
    Mw = p.get(f"{prefix}.{which}_norm_rot")
    if Mw is None:
        return t
    nd = Mw.shape[0]
    tp = mx.take(t, p[f"{prefix}.bc_perm"], axis=-1)
    tp = mx.concatenate([tp[..., :nd] @ Mw, tp[..., nd:]], axis=-1)
    return mx.take(tp, p[f"{prefix}.bc_inv"], axis=-1)


def mixer_step(cfg: Config, p: dict, prefix: str, u: mx.array, st: LayerState,
               prec: Precision = FP32, quant: QuantConfig | None = None, phase: str = "step",
               record: dict | None = None) -> tuple[mx.array, LayerState]:
    """One token update. u: (B, d_model). Returns (out (B, d_model), new state).

    phase="step":    decode: step-kernel roundings, state written to cache.
    phase="prefill": token inside a prefill: chunked-kernel roundings, raw state (caller writes it
                     once at end, see forward_loop).
    """
    assert phase in ("step", "prefill")
    if prec.kernels:
        from mamba3 import kernels as K
        if K.eligible(cfg, p, prefix, prec, quant, record):
            return K.mixer_step_fused(cfg, p, prefix, u, st, prec, phase)
    in_step = phase == "step"
    Bsz = u.shape[0]
    H, P, N, G, R = cfg.nheads, cfg.headdim, cfg.d_state, cfg.ngroups, cfg.mimo_rank
    w = lambda name: p[f"{prefix}.{name}"]  # noqa: E731

    # §1 in_proj and split (each slice a quant hook point), in prec.dtype
    zxbc = _lin(fq(quant, f"{prefix}.in_proj.input", u), w("in_proj.weight"), prec)
    _rec(record, f"{prefix}.in_proj.out0", zxbc)
    parts = split_in_proj(cfg, zxbc)
    z, x, B, C, dd_dt, dd_A, trap_raw, ang_raw = (
        fq(quant, f"{prefix}.in_proj.{name}", t) for name, t in zip(IN_PROJ_SLICES, parts))
    z = z.reshape(Bsz, H, P).astype(F32)
    x = x.reshape(Bsz, H, P).astype(F32)
    xrot, x_rotated = x_rotation(p, prefix)
    x = x if xrot is None or x_rotated else x @ xrot.T
    B = B.reshape(Bsz, R, G, N)
    C = C.reshape(Bsz, R, G, N)

    # §2 per-head scalars (dt, A fp32 as in CUDA; trap bf16 only on step kernel path)
    A = mx.minimum(-heavy_tail_activation(dd_A.astype(F32)), -cfg.A_floor)        # (B, H)
    dt = softplus(dd_dt.astype(F32) + w("dt_bias"))                                 # (B, H)
    trap = _bf16(mx.sigmoid(trap_raw.astype(F32)), prec.step_trap and in_step)      # (B, H)

    # §3 B/C RMSNorm, broadcast groups -> heads, per-head bias
    _rec(record, f"{prefix}.B_norm.in0", B)
    _rec(record, f"{prefix}.C_norm.in0", C)
    B = _bf16(rms_norm(B, w("B_norm.weight"), cfg.bc_norm_eps), prec.act)
    C = _bf16(rms_norm(C, w("C_norm.weight"), cfg.bc_norm_eps), prec.act)
    _rec(record, f"{prefix}.B_norm.out0", B)
    _rec(record, f"{prefix}.C_norm.out0", C)
    B, C = state_dim_rotation(p, prefix, B, "B"), state_dim_rotation(p, prefix, C, "C")
    B = mx.repeat(B, H // G, axis=2)                 # (B, R, H, N); head h uses group h // (H/G)
    C = mx.repeat(C, H // G, axis=2)
    k = B + w("B_bias").transpose(1, 0, 2)           # B_bias: (H, R, N) -> (R, H, N)
    q = C + w("C_bias").transpose(1, 0, 2)

    # §4 angle accumulation, rotate q, k (increment is a hook point)
    inc = math.pi * mx.tanh(ang_raw.astype(F32))[:, None, :] * dt[:, :, None]   # (B, H, S)
    inc = fq(quant, f"{prefix}.angle_inc", inc)
    angle = st.angle.astype(F32) + inc
    k = _bf16(rotate(cfg, k, angle[:, None]), prec.step_qk and in_step)    # (B, R, H, N)
    q = _bf16(rotate(cfg, q, angle[:, None]), prec.step_qk and in_step)
    if prec.wrap_angles:
        angle = wrap_angle(angle)

    # §5 trapezoidal state update, fp32. Rank r sees x_r = x * mimo_x[r]; R outer products sum into
    # one state (selective_state_update_fused_ref_v2, mamba3_step_fn.py:741-813).
    xp, zp, op = (mimo_proj(p, prefix, n) for n in ("x", "z", "o"))
    alpha = mx.exp(A * dt)
    beta = (1 - trap) * dt * alpha
    gamma = trap * dt
    to_hrn = lambda t: t.transpose(0, 2, 1, 3)                       # (B, R, H, ·) -> (B, H, R, ·)  # noqa: E731
    x_r, v_r = up(x, xp, 1), up(st.v.astype(F32), xp, 1)             # (B, R, H, P)
    outer_prev = to_hrn(v_r).swapaxes(-1, -2) @ to_hrn(st.k.astype(F32))   # (B, H, P, N)
    outer_cur = to_hrn(x_r).swapaxes(-1, -2) @ to_hrn(k)
    ssm = (alpha[..., None, None] * st.ssm.astype(F32)
           + beta[..., None, None] * outer_prev
           + gamma[..., None, None] * outer_cur)

    # §6 per-rank readout with post-update state, D skip, SiLU gate; down-project over ranks
    y_r = (ssm[:, None] @ q[..., None])[..., 0] + w("D")[None, None, :, None] * x_r   # (B, R, H, P)
    if x_rotated:
        y_r = y_r @ xrot.T
    y_r = y_r * silu(up(z, zp, 1))
    y = y_r[:, 0] if op is None else mx.sum(y_r * op, axis=1)       # (B, H, P)
    y = _bf16(y, prec.act)

    # §7 out_proj
    y = y.reshape(Bsz, H * P)
    _rec(record, f"{prefix}.out_proj.in0", y)
    out = _lin(fq(quant, f"{prefix}.out_proj.input", y), w("out_proj.weight"), prec)
    _rec(record, f"{prefix}.out_proj.out0", out)

    new = LayerState(angle=angle, ssm=ssm, k=k, v=x)
    if in_step:
        new = write_state(prefix, new, prec, quant)
    return out, new


def gated_mlp(p: dict, prefix: str, h: mx.array, prec: Precision = FP32,
              record: dict | None = None, quant: QuantConfig | None = None) -> mx.array:
    """fc2(y * silu(gate)) with (y, gate) = fc1(h).chunk(2) (mlp.py:29-34). Shape-agnostic.
    Gate runs in prec.dtype, like torch's bf16 GatedMLP."""
    _rec(record, f"{prefix}.fc1.in0", h)
    y = _lin(fq(quant, f"{prefix}.fc1.input", h), p[f"{prefix}.fc1.weight"], prec)
    _rec(record, f"{prefix}.fc1.out0", y)
    y, gate = mx.split(y, 2, axis=-1)
    y = _bf16(y * _bf16(silu(gate), prec.act), prec.act)
    _rec(record, f"{prefix}.fc2.in0", y)
    out = _lin(fq(quant, f"{prefix}.fc2.input", y), p[f"{prefix}.fc2.weight"], prec)
    _rec(record, f"{prefix}.fc2.out0", out)
    return out


def block_step(cfg: Config, p: dict, i: int, h: mx.array, res: mx.array | None, st: LayerState,
               prec: Precision = FP32, quant: QuantConfig | None = None, phase: str = "step",
               record: dict | None = None, mixer: Callable = mixer_step):
    """add -> norm -> mixer -> add -> norm -> MLP (block.py:44-88). Returns (mlp_out, residual, state).
    (B, D) with mixer_step, (B, L, D) with mixer_chunked."""
    pre = f"backbone.layers.{i}"
    _rec(record, f"{pre}.in0", h)
    res = h.astype(F32) if res is None else h + res     # residual_in_fp32
    h = _bf16(block_rms_norm(norm_input(cfg, res, prec), p[f"{pre}.norm.weight"], cfg.norm_eps, prec), prec.act)
    _rec(record, f"{pre}.mixer.in0", h)
    h, st = mixer(cfg.layer(i), p, f"{pre}.mixer", h, st, prec, quant, phase, record)
    _rec(record, f"{pre}.mixer.out0", h)
    res = h + res
    h = _bf16(block_rms_norm(norm_input(cfg, res, prec), p[f"{pre}.norm2.weight"], cfg.norm_eps, prec), prec.act)
    _rec(record, f"{pre}.mlp.in0", h)
    h = gated_mlp(p, f"{pre}.mlp", h, prec, record, quant)
    _rec(record, f"{pre}.mlp.out0", h)
    _rec(record, f"{pre}.out0", h)
    _rec(record, f"{pre}.out1", res)
    return h, res, st


def lm_head(cfg: Config, p: dict, h: mx.array, res: mx.array, prec: Precision = FP32,
            record: dict | None = None, logits: bool | str = True):
    """Final add+norm_f, then tied lm_head. Returns (final_hidden, logits | None) in prec.dtype.
    logits: True = all positions; "last" = last along axis -2 ((B, 1, V) for (B, L, D)); False = none."""
    x = h + res
    if RESIDUAL_ROT in p:
        x = x @ p[RESIDUAL_ROT].T
    final_hidden = _bf16(block_rms_norm(norm_input(cfg, x, prec), p["backbone.norm_f.weight"], cfg.norm_eps, prec), prec.act)
    _rec(record, "lm_head.in0", final_hidden)
    out = None
    if logits:
        src = final_hidden[..., -1:, :] if logits == "last" else final_hidden
        out = _lin(src, p["lm_head.weight"], prec)
        _rec(record, "lm_head.out0", out)
    return final_hidden, out


def model_step(cfg: Config, p: dict, token: mx.array, cache: Cache, prec: Precision = FP32,
               quant: QuantConfig | None = None, phase: str = "step", record: dict | None = None,
               logits: bool = True):
    """Consume one token per batch row. token: (B,) int. Returns (final_hidden, logits | None, cache)."""
    h = embed(p, token)
    _rec(record, "backbone.embedding.out0", h)
    res, new_cache = None, []
    for i in range(cfg.n_layer):
        h, res, st = block_step(cfg, p, i, h, res, cache[i], prec, quant, phase, record)
        new_cache.append(st)
    final_hidden, out = lm_head(cfg, p, h, res, prec, record, logits)
    return final_hidden, out, tuple(new_cache)


step = model_step


def compile_step(cfg: Config, p: dict, prec: Precision = FP32, quant: QuantConfig | None = None,
                 logits: bool = True):
    """mx.compile'd `step` (phase "step"): fn(token (B,), cache) -> (final_hidden, logits | None, cache).
    Params, precision and quant captured as constants. mx.compile doesn't trace dataclasses, so cache
    crosses flattened (4 arrays per layer). Quant hooks must be mx ops (no host round trips)."""
    nf = len(STATE_FIELDS)

    def flat_step(token, *arrays):
        cache = tuple(LayerState(*arrays[nf * i:nf * (i + 1)]) for i in range(cfg.n_layer))
        fh, lg, new = model_step(cfg, p, token, cache, prec, quant, "step", None, logits)
        return (fh, lg if logits else mx.zeros((0,)), *[a for st in new for a in st.arrays()])

    compiled = mx.compile(flat_step)

    def fn(token: mx.array, cache: Cache):
        fh, lg, *arrays = compiled(token, *[a for st in cache for a in st.arrays()])
        new = tuple(LayerState(*arrays[nf * i:nf * (i + 1)]) for i in range(cfg.n_layer))
        return fh, (lg if logits else None), new
    return fn


def _stack_record(per_tok: dict, record: dict) -> None:
    for name, vals in per_tok.items():
        record[name] = mx.stack(vals, axis=1)


def finish_prefill(cfg: Config, cache: Cache, prec: Precision, quant: QuantConfig | None) -> Cache:
    return tuple(write_state(f"backbone.layers.{i}.mixer", st, prec, quant) for i, st in enumerate(cache))


def forward_loop(cfg: Config, p: dict, input_ids: mx.array, cache: Cache | None = None,
                 prec: Precision = FP32, quant: QuantConfig | None = None,
                 record: dict | None = None, logits: bool | str = True):
    """Prefill with model_step token by token (phase="prefill"). input_ids: (B, L).
    Returns (final_hidden (B, L, D), logits (B, L, V) | (B, 1, V) for "last" | None, cache)."""
    Bsz, L = input_ids.shape
    cache = init_cache(cfg, Bsz) if cache is None else cache
    per_tok = {} if record is not None else None
    hiddens, all_logits = [], []
    for t in range(L):
        want = logits is True or (logits == "last" and t == L - 1)
        fh, lg, cache = model_step(cfg, p, input_ids[:, t], cache, prec, quant, "prefill", per_tok, want)
        hiddens.append(fh)
        if want:
            all_logits.append(lg)
        mx.eval(fh, [st.arrays() for st in cache])   # bound lazy graph
    cache = finish_prefill(cfg, cache, prec, quant)
    if record is not None:
        _stack_record(per_tok, record)
    return mx.stack(hiddens, axis=1), (mx.stack(all_logits, axis=1) if logits else None), cache


def _same_token_qk(q: mx.array, k: mx.array) -> mx.array:
    """Per-token R x R dots q_r·k_r'. q, k: (..., R, N) -> (..., R, R). R > 1: batched matmul
    (broadcast would materialize (..., R, R, N)). R = 1: elementwise sum, no larger than q (matmul
    would accumulate in another order)."""
    if q.shape[-2] == 1:
        return mx.sum(q * k, axis=-1)[..., None]
    return q @ k.swapaxes(-1, -2)


class Scan(NamedTuple):
    """One layer's per-token scan inputs from mixer_chunked, enough to rebuild the state after any
    token (state_at). Heads-first (B, H, L, ...) unless noted."""
    S0: mx.array      # (B, H, P, N)    S'_{-1}: initial state with cached (k, v) folded in
    a: mx.array       # (B, H, L)       log decay A·dt
    gamma: mx.array   # (B, H, L)
    sigma: mx.array   # (B, H, L)       (1 - trap_{t+1}) dt_{t+1}
    x_r: mx.array     # (B, H, L, R, P)
    k_r: mx.array     # (B, H, L, R, N) rotated + biased k
    angle: mx.array   # (B, L, H, S)    angle state after each token
    k: mx.array       # (B, L, R, H, N) k state after each token
    v: mx.array       # (B, L, H, P)    v state after each token


def state_at(sc: Scan, j: int) -> LayerState:
    """Raw state after token j of the scanned call (caller writes it, see write_state):
    S_j = exp(cs_j) S'_{-1} + Σ_{s<=j} exp(cs_j - cs_s) (γ_s + σ_s [s < j]) Σ_r x_{s,r}⊗k_{s,r}."""
    cs = mx.cumsum(sc.a[..., :j + 1], axis=-1)
    scale = sc.gamma[..., :j + 1] + mx.pad(sc.sigma[..., :j], [(0, 0), (0, 0), (0, 1)])
    w = mx.exp(cs[..., -1:] - cs) * scale
    fold = lambda t: t.reshape(*t.shape[:2], -1, t.shape[-1])          # noqa: E731
    ssm = (mx.exp(cs[..., -1])[..., None, None] * sc.S0
           + fold(sc.x_r[:, :, :j + 1] * w[..., None, None]).swapaxes(-1, -2) @ fold(sc.k_r[:, :, :j + 1]))
    return LayerState(angle=sc.angle[:, j], ssm=ssm, k=sc.k[:, j], v=sc.v[:, j])


def mixer_chunked(cfg: Config, p: dict, prefix: str, u: mx.array, st: LayerState,
                  prec: Precision = FP32, quant: QuantConfig | None = None, phase: str = "prefill",
                  record: dict | None = None, chunk_size: int | None = None,
                  scan: dict | None = None) -> tuple[mx.array, LayerState]:
    """Mixer over a whole sequence u: (B, L, d_model) from state `st`.

    Same math as L calls of mixer_step(phase="prefill"), reorganized (§5). Term β_{t+1} Σ_r
    x_{t,r}⊗k_{t,r} that token t+1 adds is α_{t+1}·(1-trap_{t+1})dt_{t+1} times that sum, so fold it
    into step t:

        S'_t = α_t S'_{t-1} + scale_t Σ_r x_{t,r}⊗k_{t,r},   scale_t = γ_t + σ_t,   σ_t = (1-trap_{t+1}) dt_{t+1}
        S_t  = S'_t - σ_t Σ_r x_{t,r}⊗k_{t,r}               (σ_{L-1} = 0: there is no next token yet)
        y_{t,r} = S_t q_{t,r} + D x_{t,r}
                = Σ_{s<t} Σ_r' exp(cs_t-cs_s) scale_s (q_{t,r}·k_{s,r'}) x_{s,r'}     (strictly causal)
                  + exp(cs_t) q_{t,r}·S'_{chunk start}                                (carried state)
                  + γ_t Σ_r' (q_{t,r}·k_{t,r'}) x_{t,r'} + D x_{t,r}                   (same token)

    with x_{t,r} = x_t * mimo_x[r], cs = cumsum(A·dt) within chunk. Ranks folded into chunk time axis
    (row t·R + r), as the TileLang kernel (mamba3_mimo_fwd.py: fused_chunk_size = chunk_size·R). Cached
    (k, v) enter via S'_{-1} = S_{-1} + σ_{-1} Σ_r v_r⊗k_r, σ_{-1} = (1-trap_0) dt_0. For SISO this is
    the CUDA Triton kernel's form (mamba3_siso_fwd.py:275-450), so Precision.prefill_kernel rounds at
    the same places. chunk_size defaults to cfg.chunk_size. `scan`: scan[prefix] gets this layer's Scan.
    """
    assert phase == "prefill"
    Bsz, L, _ = u.shape
    H, P, N, G, R = cfg.nheads, cfg.headdim, cfg.d_state, cfg.ngroups, cfg.mimo_rank
    chunk_size = cfg.chunk_size if chunk_size is None else chunk_size
    w = lambda name: p[f"{prefix}.{name}"]  # noqa: E731
    xp, zp, op = (mimo_proj(p, prefix, n) for n in ("x", "z", "o"))   # (R, H, P) or None

    # §1-§3: per-token math vectorized over L
    zxbc = _lin(fq(quant, f"{prefix}.in_proj.input", u), w("in_proj.weight"), prec)
    _rec(record, f"{prefix}.in_proj.out0", zxbc)
    parts = split_in_proj(cfg, zxbc)
    z, x, B, C, dd_dt, dd_A, trap_raw, ang_raw = (
        fq(quant, f"{prefix}.in_proj.{name}", t) for name, t in zip(IN_PROJ_SLICES, parts))
    z = z.reshape(Bsz, L, H, P).astype(F32)
    x = x.reshape(Bsz, L, H, P).astype(F32)
    xrot, x_rotated = x_rotation(p, prefix)
    x = x if xrot is None or x_rotated else x @ xrot.T
    B = B.reshape(Bsz, L, R, G, N)
    C = C.reshape(Bsz, L, R, G, N)
    A = mx.minimum(-heavy_tail_activation(dd_A.astype(F32)), -cfg.A_floor)        # (B, L, H)
    dt = softplus(dd_dt.astype(F32) + w("dt_bias"))                                 # (B, L, H)
    trap = mx.sigmoid(trap_raw.astype(F32))                  # (B, L, H), fp32 as in chunked kernel
    _rec(record, f"{prefix}.B_norm.in0", B)
    _rec(record, f"{prefix}.C_norm.in0", C)
    B = _bf16(rms_norm(B, w("B_norm.weight"), cfg.bc_norm_eps), prec.act)
    C = _bf16(rms_norm(C, w("C_norm.weight"), cfg.bc_norm_eps), prec.act)
    _rec(record, f"{prefix}.B_norm.out0", B)
    _rec(record, f"{prefix}.C_norm.out0", C)
    B, C = state_dim_rotation(p, prefix, B, "B"), state_dim_rotation(p, prefix, C, "C")
    Bn, Cn = B, C                                                      # (B, L, R, G, N), before head broadcast
    B = mx.repeat(B, H // G, axis=3)                                   # (B, L, R, H, N)
    C = mx.repeat(C, H // G, axis=3)
    k = B + w("B_bias").transpose(1, 0, 2)                             # (B, L, R, H, N)
    q = C + w("C_bias").transpose(1, 0, 2)

    # §4: cumulative angle at every position, rotate (broadcast over R)
    inc = math.pi * mx.tanh(ang_raw.astype(F32))[:, :, None, :] * dt[..., None]   # (B, L, H, S)
    inc = fq(quant, f"{prefix}.angle_inc", inc)
    if prec.wrap_angles:
        # per-chunk cumsum on wrapped carry (angle_dt.py:103-117): angles stay < 2π + one chunk
        carry, pieces = wrap_angle(st.angle.astype(F32)), []
        for c0 in range(0, L, chunk_size):
            cs = carry[:, None] + mx.cumsum(inc[:, c0:c0 + chunk_size], axis=1)
            pieces.append(cs)
            carry = wrap_angle(cs[:, -1])
        angles = mx.concatenate(pieces, axis=1)
        final_angle = carry
    else:
        angles = st.angle.astype(F32)[:, None] + mx.cumsum(inc, axis=1)
        final_angle = angles[:, -1]
    k_rot = rotate(cfg, k, angles[:, :, None])
    q_rot = rotate(cfg, q, angles[:, :, None])

    if prec.kernels:
        from mamba3 import kernels as K
        if K.eligible(cfg, p, prefix, prec, quant, record) and (K.scan2_eligible(cfg) or K.scan_eligible(cfg, chunk_size)):
            # §5-§7 in fused kernels, per-token scalars (B, L, H). Lazy q_rot / k_rot above never
            # evaluated on MMA paths (only last token).
            mode = K.prefill_scan(cfg)
            if mode == "mma":
                q_rot, k_rot = K.qk_rotate(cfg, p, prefix, Bn[:, :, :, 0], Cn[:, :, :, 0], angles)
            gamma_l = trap * dt
            sigma_l = mx.concatenate([((1 - trap) * dt)[:, 1:], mx.zeros((Bsz, 1, H), F32)], axis=1)
            v_prev = up(st.v.astype(F32), xp, 1).transpose(0, 2, 1, 3)              # (B, H, R, P)
            S0 = st.ssm.astype(F32) + ((1 - trap[:, 0]) * dt[:, 0])[..., None, None] * (
                v_prev.swapaxes(-1, -2) @ st.k.astype(F32).transpose(0, 2, 1, 3))
            if scan is not None:
                # scan inputs (spec-decoding rollback, state_at) from prep above, same values as op-by-op
                # branch. Materializes k_rot: for short calls only (verify pass of k + 1 tokens).
                hf = lambda t: t.transpose(0, 3, 1, 2, 4)                  # noqa: E731
                scan[prefix] = Scan(S0=S0, a=(A * dt).transpose(0, 2, 1), gamma=gamma_l.transpose(0, 2, 1),
                                    sigma=sigma_l.transpose(0, 2, 1), x_r=hf(up(x, xp, 2)), k_r=hf(k_rot),
                                    angle=wrap_angle(angles) if prec.wrap_angles else angles, k=k_rot, v=x)
            if mode == "mma_qk":
                y, S = K.chunk_scan_mma_qk(cfg, p, prefix, x, z, Bn[:, :, :, 0], Cn[:, :, :, 0], angles, A * dt,
                                           gamma_l, gamma_l + sigma_l, S0, prec)
                # new k state: last token's rotated B rows, without materializing k_rot
                k_last = rotate(cfg, mx.repeat(Bn[:, -1], H // G, axis=2) + w("B_bias").transpose(1, 0, 2),
                                angles[:, -1][:, None])
            else:
                scan_fn = K.chunk_scan_mma if mode == "mma" else (lambda *a: K.chunk_scan_fused(*a, chunk_size))
                y, S = scan_fn(cfg, p, prefix, x, z, q_rot, k_rot, A * dt, gamma_l, gamma_l + sigma_l, S0, prec)
                k_last = k_rot[:, -1]
            out = _lin(y, w("out_proj.weight"), prec)
            return out, LayerState(angle=mx.contiguous(final_angle), ssm=S, k=mx.contiguous(k_last),
                                   v=mx.contiguous(x[:, -1]))

    # §5: per-token scalars, heads-first (B, H, L)
    a = (A * dt).transpose(0, 2, 1)                                    # log-decay
    dt_h, trap_h = dt.transpose(0, 2, 1), trap.transpose(0, 2, 1)
    gamma = trap_h * dt_h
    sigma = mx.concatenate([((1 - trap_h) * dt_h)[..., 1:], mx.zeros((Bsz, H, 1), F32)], axis=-1)
    scale = gamma + sigma
    heads_first = lambda t: t.transpose(0, 3, 1, 2, 4)                # (B, L, R, H, ·) -> (B, H, L, R, ·)  # noqa: E731
    x_r = heads_first(up(x, xp, 2))                                     # (B, H, L, R, P)
    # same-token term: R x R operator D·I + γ_t q_t k_tᵀ on x_t (q·k rotation-invariant);
    # R = 1 is exactly scalar (D + γ_t q_t·k_t) x_t
    qk_same = _same_token_qk(heads_first(q), heads_first(k))           # (B, H, L, R, R)
    same_op = w("D")[None, :, None, None, None] * mx.eye(R) + gamma[..., None, None] * qk_same
    y_same = same_op @ x_r                                              # (B, H, L, R, P)

    # kernel operands (Q_store, K_store), rank folded into time: (B, H, L·R, ·). bf16 under
    # prec.prefill_kernel (SISO only: Triton kernel's bf16 operands)
    rk = prec.prefill_kernel and not cfg.is_mimo
    fold = lambda t: t.reshape(Bsz, H, -1, t.shape[-1])                # noqa: E731
    qh = _bf16(fold(heads_first(q_rot)), rk)                           # (B, H, L·R, N)
    kh = _bf16(fold(heads_first(k_rot) * scale[..., None, None]), rk)  # scaled, then stored
    xh = fold(x_r)                                                      # (B, H, L·R, P)

    sigma_init = ((1 - trap_h) * dt_h)[..., 0]                          # (B, H)
    v_prev = up(st.v.astype(F32), xp, 1).transpose(0, 2, 1, 3)          # (B, H, R, P)
    S = st.ssm.astype(F32) + sigma_init[..., None, None] * (
        v_prev.swapaxes(-1, -2) @ st.k.astype(F32).transpose(0, 2, 1, 3))
    if scan is not None:
        scan[prefix] = Scan(S0=S, a=a, gamma=gamma, sigma=sigma, x_r=x_r, k_r=heads_first(k_rot),
                            angle=wrap_angle(angles) if prec.wrap_angles else angles, k=k_rot, v=x)

    ys = []
    for c0 in range(0, L, chunk_size):
        Lc = min(chunk_size, L - c0)
        sl = slice(c0 * R, (c0 + Lc) * R)
        qc, kc, xc = qh[:, :, sl], kh[:, :, sl], xh[:, :, sl]
        cs = mx.cumsum(a[:, :, c0:c0 + Lc], axis=-1)                   # (B, H, Lc)
        csr = mx.repeat(cs, R, axis=-1)                                 # (B, H, Lc·R), row t·R + r
        yc = mx.exp(csr)[..., None] * (qc @ _bf16(S, rk).swapaxes(-1, -2))          # carried state
        t_of = mx.arange(Lc * R) // R
        strict = t_of[:, None] > t_of[None, :]                          # strictly earlier token
        decay = mx.exp(mx.minimum(csr[..., :, None] - csr[..., None, :], 0.0))
        scores = mx.where(strict, (qc @ kc.swapaxes(-1, -2)) * decay, 0.0)
        yc = yc + _bf16(scores, rk) @ xc                                            # strictly causal
        ys.append(yc)
        v_dec = _bf16(xc * mx.exp(csr[..., -1:] - csr)[..., None], rk)             # decayed to chunk end
        S = mx.exp(cs[..., -1])[..., None, None] * S + v_dec.swapaxes(-1, -2) @ kc

    # §6-§7: per-rank output, gate with z_r = z * mimo_z[r], down-project over ranks
    y_r = mx.concatenate(ys, axis=2).reshape(Bsz, H, L, R, P) + y_same
    y_r = y_r.transpose(0, 2, 3, 1, 4)                                  # (B, L, R, H, P)
    if x_rotated:
        y_r = y_r @ xrot.T
    y_r = y_r * silu(up(z, zp, 2))
    if record is not None:   # each rank's down-projection term (eval/rank.py contrib)
        _rec(record, f"{prefix}.rank_out", y_r if op is None else y_r * op)
    y = y_r[:, :, 0] if op is None else mx.sum(y_r * op, axis=2)       # (B, L, H, P)
    y = _bf16(y, prec.act).reshape(Bsz, L, H * P)
    _rec(record, f"{prefix}.out_proj.in0", y)
    out = _lin(fq(quant, f"{prefix}.out_proj.input", y), w("out_proj.weight"), prec)
    _rec(record, f"{prefix}.out_proj.out0", out)

    # σ_{L-1} = 0, so S'_{L-1} = S_{L-1}. Raw state; caller writes it (finish_prefill).
    # contiguous(): a slice view keeps its whole (B, L, ...) parent alive in the cache, per layer.
    new = LayerState(angle=mx.contiguous(final_angle), ssm=S, k=mx.contiguous(k_rot[:, -1]),
                     v=mx.contiguous(x[:, -1]))
    return out, new


def forward_chunked(cfg: Config, p: dict, input_ids: mx.array, cache: Cache | None = None,
                    prec: Precision = FP32, quant: QuantConfig | None = None,
                    record: dict | None = None, logits: bool | str = True, chunk_size: int | None = None,
                    layer_eval: bool = True, scan: dict | None = None):
    """Prefill with chunked scan, layer by layer (each evaluated before the next to bound memory;
    layer_eval=False builds one graph, e.g. to mx.compile a short verify). input_ids: (B, L).
    `scan` collects each layer's Scan (L >= 2). Same contract as forward_loop.
    chunk_size None = cfg.chunk_size."""
    Bsz, L = input_ids.shape
    if L == 1:
        # one token: use step path (same math). 1-token chunked call from cached state hung the Metal
        # GPU (MLX 0.32.4); avoid it.
        return forward_loop(cfg, p, input_ids, cache, prec, quant, record, logits)
    cache = init_cache(cfg, Bsz) if cache is None else cache
    per_call = {} if record is not None else None
    mixer = lambda *a: mixer_chunked(*a, chunk_size=chunk_size, scan=scan)  # noqa: E731
    h = embed(p, input_ids)
    _rec(per_call, "backbone.embedding.out0", h)
    res, new_cache = None, []
    for i in range(cfg.n_layer):
        h, res, st = block_step(cfg, p, i, h, res, cache[i], prec, quant, "prefill", per_call, mixer)
        new_cache.append(st)
        # one lazy graph over all layers keeps every layer's full-sequence intermediates alive
        if layer_eval:
            mx.eval(h, res, st.arrays())
    final_hidden, out = lm_head(cfg, p, h, res, prec, per_call, logits)
    if record is not None:
        record.update({name: vals[0] for name, vals in per_call.items()})
    return final_hidden, out, finish_prefill(cfg, tuple(new_cache), prec, quant)


forward = forward_chunked
