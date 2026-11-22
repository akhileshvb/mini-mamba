"""Mamba-3 SISO in MLX.

Mirrors mamba3/reference_torch.py 1:1: same function names, same params dict keyed by the
original checkpoint keys, same `record` names. See docs/mamba3_math.md for the equations; the
section numbers (§) in comments refer to it.

Differences from the torch reference, all deliberate:
  * Functional cache. `LayerState` is a frozen dataclass of four mx.arrays and every function
    returns a NEW state instead of mutating. A snapshot for rollback is just keeping a reference
    to the old cache (a tuple of LayerState).
  * `Precision`: one explicit numeric policy. FP32; NATIVE_BF16 / NATIVE_FP16 (weights and Linears
    natively in low precision, states fp32); CUDA_BF16 (fp32 compute with bf16 rounding emulated
    where the official CUDA code rounds).
  * `QuantConfig`: named fake-quant hook points (weights, in_proj slices, state writes).
  * Two prefill paths: `forward_loop` (step by step, correct by construction) and
    `forward_chunked` (chunked parallel scan).

Entry points: `load_model`, `init_cache`, `step` (= model_step), `forward` (= forward_chunked),
`forward_loop`, `forward_chunked`.
"""

from __future__ import annotations

import fnmatch
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import mlx.core as mx

from mamba3.config import Config

F32, BF16 = mx.float32, mx.bfloat16
IN_PROJ_SLICES = ("z", "x", "B", "C", "dd_dt", "dd_A", "trap", "angles")
STATE_FIELDS = ("angle", "ssm", "k", "v")


# --------------------------------------------------------------------------------------
# Precision policy
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Precision:
    """Numeric policy: native storage/compute dtypes, plus optional CUDA-rounding emulation.

    Native dtypes (real low precision in MLX, not emulation):
      dtype:       storage dtype of the 2-D weight matrices (embedding/lm_head, in_proj, out_proj,
                   fc1, fc2) and the dtype every Linear runs in: its input is cast to `dtype` and its
                   output stays in `dtype`. The MLP's elementwise gate runs in `dtype` too.
                   Everything else is computed in fp32: the residual stream, every RMSNorm, dt/A/trap,
                   angles and rotation, the SSM recurrence (step and chunked scan), and the readout.
                   The small params (norm weights, dt_bias, B/C_bias, D) stay fp32, as in CUDA.
      state_dtype: storage dtype of the angle and ssm states.
      kv_dtype:    storage dtype of the k and v states.
      wrap_angles: wrap the angle state into [0, 2π) when it is written (rotation is 2π-periodic,
                   so this changes no math). It keeps the stored angle small, so fp32 keeps ~1e-7 rad
                   resolution instead of losing it as the unwrapped angle grows. In forward_chunked the
                   angle cumsum is also carried wrapped per chunk, as CUDA's angle_dt kernel does.

    Emulation flags (exact bf16 rounding where the CUDA reference rounds; compute stays fp32).
    They mirror the CUDA reference (docs/mamba3_math.md §1-§8):
      act:       outputs CUDA materializes in bf16: every Linear output (in_proj -> all 8 slices,
                 out_proj, fc1, fc2, lm_head), every RMSNorm output (block norms, norm_f,
                 B_norm, C_norm), the gated mixer output y, and the MLP's silu(gate) and product.
                 Residual stream, dt, A, angle and ssm state stay fp32 (as in CUDA).
      kv_state:  k/v decode states are stored in bf16 (mamba3.py:469-480).
      step_qk:   decode only. The rotary step kernel writes rotated q/k as bf16
                 (mamba3_mimo_rotary_step.py:198-199). The chunked prefill kernel keeps them fp32.
      step_trap: decode only. step() computes sigmoid(trap) in bf16 (mamba3.py:285). The chunked
                 kernel computes it in fp32 (mamba3_siso_fwd.py:297-302).
      prefill_kernel: forward_chunked only. The bf16 operands inside the chunked Triton kernel
                 (Q_store/K_store are bf16, mamba3_siso_fwd.py:612-613): rotated q (L351);
                 k_rot*scale (L336-337); the carried state for the readout (L406); the intra-chunk
                 scores before @V (L418); the decayed V for the state update (L441-443).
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


FP32 = Precision("fp32")
NATIVE_BF16 = Precision("native_bf16", dtype=mx.bfloat16)
NATIVE_FP16 = Precision("native_fp16", dtype=mx.float16)
CUDA_BF16 = Precision("cuda_bf16", act=True, kv_state=True, step_qk=True, step_trap=True,
                      prefill_kernel=True)
PRECISIONS = {p.name: p for p in (FP32, NATIVE_BF16, NATIVE_FP16, CUDA_BF16)}


def _bf16(x: mx.array, on: bool) -> mx.array:
    """Emulation: round to bf16 and back to fp32 when `on` (round-to-nearest-even, as torch/CUDA)."""
    return x.astype(BF16).astype(F32) if on else x


def _lin(x: mx.array, weight: mx.array, prec: "Precision") -> mx.array:
    """A bias-free Linear, run natively in the weight's dtype (output in that dtype).

    The output is then bf16-rounded if the emulation flag `act` is set."""
    return _bf16(x.astype(weight.dtype) @ weight.T, prec.act)


TWO_PI = 2 * math.pi


def wrap_angle(a: mx.array) -> mx.array:
    """Map to [0, 2π) as CUDA's angle_dt does (angle_dt.py:108)."""
    return a - TWO_PI * mx.floor(a / TWO_PI)


# --------------------------------------------------------------------------------------
# Quantization hook points
# --------------------------------------------------------------------------------------

FakeQuant = Callable[[mx.array], mx.array]


@dataclass
class QuantConfig:
    """Fake-quant (quantize -> dequantize) at named points. Default: no rules = identity.

    `rules` is an ordered list of (glob pattern, fn); the first pattern matching a point name
    wins. Point names:
      weights:        the checkpoint key, e.g. "backbone.layers.3.mixer.in_proj.weight"
                      (applied once by `quantize_weights`; the tied lm_head uses the embedding)
      in_proj slices: "<mixer prefix>.in_proj.<slice>", slice in IN_PROJ_SLICES,
                      e.g. "backbone.layers.3.mixer.in_proj.angles"
      angle increment: "<mixer prefix>.angle_inc", the per-head increment π·tanh(angles)·dt,
                      shape (..., H, S), before it is added to the angle state.
      state writes:   "<mixer prefix>.state.<field>", field in STATE_FIELDS. Applied to the value
                      stored in the cache (after Precision rounding). The current step computes
                      with the unquantized value, like CUDA computes before it stores.
    """
    rules: list[tuple[str, FakeQuant]] = field(default_factory=list)
    _memo: dict = field(default_factory=dict, repr=False, compare=False)

    def lookup(self, name: str) -> FakeQuant | None:
        if name not in self._memo:
            self._memo[name] = next((fn for pat, fn in self.rules if fnmatch.fnmatchcase(name, pat)), None)
        return self._memo[name]


def fq(quant: QuantConfig | None, name: str, x: mx.array) -> mx.array:
    """Apply the fake-quant registered for point `name`, if any."""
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


# --------------------------------------------------------------------------------------
# Weights
# --------------------------------------------------------------------------------------

def cast_params(params: dict, prec: Precision) -> dict:
    """Store the 2-D weight matrices in prec.dtype. Everything else stays fp32. Re-ties lm_head."""
    out = {k: (v.astype(prec.dtype) if v.ndim == 2 and k != "lm_head.weight" else v) for k, v in params.items()}
    out["lm_head.weight"] = out["backbone.embedding.weight"]
    return out


def load_model(weights_dir: str | Path = "weights/siso-187m-mlx", quant: QuantConfig | None = None,
               prec: Precision = FP32):
    """Return (Config, {checkpoint_key: mx.array}) from mamba3/convert.py output.

    Every value is first upcast exactly to fp32 (the checkpoint is bf16). Weight fake-quant, if any,
    is applied in fp32. Then the 2-D weight matrices are stored in prec.dtype (cast_params). The
    four params CUDA keeps in fp32 (dt_bias, B_bias, C_bias, D) hold the same bf16-representable values.
    """
    weights_dir = Path(weights_dir)
    cfg = Config.from_json(weights_dir / "config.json")
    params = {k: v.astype(F32) for k, v in mx.load(str(weights_dir / "model.safetensors")).items()}
    params["lm_head.weight"] = params["backbone.embedding.weight"]  # tied
    params = cast_params(quantize_weights(params, quant), prec)
    mx.eval(params)
    return cfg, params


# --------------------------------------------------------------------------------------
# Decode cache
# --------------------------------------------------------------------------------------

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
    return tuple(LayerState.zeros(cfg, batch) for _ in range(cfg.n_layer))


def write_state(prefix: str, st: LayerState, prec: Precision, quant: QuantConfig | None) -> LayerState:
    """Materialize a state into the cache, in this order: emulated bf16 k/v (prec.kv_state), the
    storage dtypes (state_dtype / kv_dtype), then state fake-quant. (Angle wrapping happens where
    the angle is produced, see mixer_step / mixer_chunked.)"""
    st = LayerState(angle=st.angle.astype(prec.state_dtype),
                    ssm=st.ssm.astype(prec.state_dtype),
                    k=_bf16(st.k, prec.kv_state).astype(prec.kv_dtype),
                    v=_bf16(st.v, prec.kv_state).astype(prec.kv_dtype))
    return LayerState(*(fq(quant, f"{prefix}.state.{f}", a) for f, a in zip(STATE_FIELDS, st.arrays())))


# --------------------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------------------

def rms_norm(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    """RMSNorm over the last dim, always computed (and returned) in fp32
    (layer_norm.py:270-280, layernorm_gated.py:28-30: the CUDA kernels also compute in fp32)."""
    x = x.astype(F32)
    return x * mx.rsqrt(mx.mean(mx.square(x), axis=-1, keepdims=True) + eps) * weight


def heavy_tail_activation(x: mx.array) -> mx.array:
    """1 + x for x >= 0, 1 / (1 - x) for x < 0 (mamba3.py:27-41)."""
    return mx.maximum(x, 0) + mx.reciprocal(1 - mx.minimum(x, 0))


def softplus(x: mx.array) -> mx.array:
    """torch.nn.functional.softplus (beta=1, threshold=20)."""
    return mx.where(x > 20, x, mx.log1p(mx.exp(mx.minimum(x, 20))))


def silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


def rotate_pairwise(t: mx.array, angle: mx.array) -> mx.array:
    """Rotate interleaved pairs (2i, 2i+1) of the first 2*S dims of `t` by angle[..., i].

    t: (..., N); angle: (..., S) broadcastable against t[..., :S]. Dims >= 2S pass through.
    (mamba3_mimo_rotary_step.py:278-299, rotate_pairwise=True for SISO)
    """
    S = angle.shape[-1]
    rot, rest = t[..., : 2 * S], t[..., 2 * S:]
    pairs = rot.reshape(*rot.shape[:-1], S, 2)
    t0, t1 = pairs[..., 0], pairs[..., 1]
    cos, sin = mx.cos(angle), mx.sin(angle)
    r0 = t0 * cos - t1 * sin
    r1 = t0 * sin + t1 * cos
    rotated = mx.stack([r0, r1], axis=-1).reshape(*rot.shape)
    return mx.concatenate([rotated, rest], axis=-1)


def split_in_proj(cfg: Config, zxbc: mx.array) -> list[mx.array]:
    """Split the last dim into [z, x, B, C, dd_dt, dd_A, trap, angles] (mamba3.py:106)."""
    bounds, acc = [], 0
    for s in cfg.split_sizes[:-1]:
        acc += s
        bounds.append(acc)
    return mx.split(zxbc, bounds, axis=-1)


def _rec(record: dict | None, name: str, value: mx.array) -> None:
    if record is not None:
        record.setdefault(name, []).append(value)


# --------------------------------------------------------------------------------------
# Mamba-3 mixer: one token
# --------------------------------------------------------------------------------------

def mixer_step(cfg: Config, p: dict, prefix: str, u: mx.array, st: LayerState,
               prec: Precision = FP32, quant: QuantConfig | None = None, phase: str = "step",
               record: dict | None = None) -> tuple[mx.array, LayerState]:
    """One Mamba-3 SISO token update. u: (B, d_model). Returns (out (B, d_model), new state).

    phase="step":    decode. Applies the step-kernel roundings and writes the state to the cache.
    phase="prefill": a token inside a prefill. Uses the chunked-kernel roundings; the returned
                     state is raw and the caller writes it once at the end (see forward_loop).
    """
    assert phase in ("step", "prefill")
    in_step = phase == "step"
    Bsz = u.shape[0]
    H, P, N, G, R = cfg.nheads, cfg.headdim, cfg.d_state, cfg.ngroups, cfg.mimo_rank
    w = lambda name: p[f"{prefix}.{name}"]  # noqa: E731

    # §1 in_proj and split (each slice is a quant hook point). Slices are in prec.dtype.
    zxbc = _lin(u, w("in_proj.weight"), prec)
    _rec(record, f"{prefix}.in_proj.out0", zxbc)
    parts = split_in_proj(cfg, zxbc)
    z, x, B, C, dd_dt, dd_A, trap_raw, ang_raw = (
        fq(quant, f"{prefix}.in_proj.{name}", t) for name, t in zip(IN_PROJ_SLICES, parts))
    z = z.reshape(Bsz, H, P).astype(F32)
    x = x.reshape(Bsz, H, P).astype(F32)
    B = B.reshape(Bsz, R, G, N)
    C = C.reshape(Bsz, R, G, N)

    # §2 per-head scalars (dt, A in fp32 as in CUDA; trap in bf16 only in the step kernel path)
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
    B = mx.repeat(B, H // G, axis=2)                 # (B, R, H, N); head h uses group h // (H/G)
    C = mx.repeat(C, H // G, axis=2)
    k = B + w("B_bias").transpose(1, 0, 2)           # B_bias: (H, R, N) -> (R, H, N)
    q = C + w("C_bias").transpose(1, 0, 2)

    # §4 angle accumulation and rotation of q, k (the increment is a hook point; wrap if asked)
    inc = math.pi * mx.tanh(ang_raw.astype(F32))[:, None, :] * dt[:, :, None]   # (B, H, S)
    inc = fq(quant, f"{prefix}.angle_inc", inc)
    angle = st.angle.astype(F32) + inc
    k = _bf16(rotate_pairwise(k, angle[:, None]), prec.step_qk and in_step)
    q = _bf16(rotate_pairwise(q, angle[:, None]), prec.step_qk and in_step)
    if prec.wrap_angles:
        angle = wrap_angle(angle)

    # §5 trapezoidal state update in fp32 (SISO: R == 1, so take rank 0)
    alpha = mx.exp(A * dt)
    beta = (1 - trap) * dt * alpha
    gamma = trap * dt
    k0, q0, k_prev = k[:, 0], q[:, 0], st.k[:, 0].astype(F32)      # (B, H, N)
    outer_prev = st.v.astype(F32)[..., :, None] * k_prev[..., None, :]   # (B, H, P, N)
    outer_cur = x[..., :, None] * k0[..., None, :]
    ssm = (alpha[..., None, None] * st.ssm.astype(F32)
           + beta[..., None, None] * outer_prev
           + gamma[..., None, None] * outer_cur)

    # §6 readout with post-update state, D skip, SiLU gate
    y = (ssm @ q0[..., None])[..., 0] + w("D")[None, :, None] * x
    y = _bf16(y * silu(z), prec.act)

    # §7 out_proj
    y = y.reshape(Bsz, H * P)
    _rec(record, f"{prefix}.out_proj.in0", y)
    out = _lin(y, w("out_proj.weight"), prec)
    _rec(record, f"{prefix}.out_proj.out0", out)

    new = LayerState(angle=angle, ssm=ssm, k=k, v=x)
    if in_step:
        new = write_state(prefix, new, prec, quant)
    return out, new


# --------------------------------------------------------------------------------------
# Block / model: one token
# --------------------------------------------------------------------------------------

def gated_mlp(p: dict, prefix: str, h: mx.array, prec: Precision = FP32,
              record: dict | None = None) -> mx.array:
    """fc2(y * silu(gate)) with (y, gate) = fc1(h).chunk(2) (mlp.py:29-34). Shape-agnostic.

    The gate runs in fc1's output dtype (prec.dtype), like torch's bf16 GatedMLP."""
    _rec(record, f"{prefix}.fc1.in0", h)
    y = _lin(h, p[f"{prefix}.fc1.weight"], prec)
    _rec(record, f"{prefix}.fc1.out0", y)
    y, gate = mx.split(y, 2, axis=-1)
    y = _bf16(y * _bf16(silu(gate), prec.act), prec.act)
    _rec(record, f"{prefix}.fc2.in0", y)
    out = _lin(y, p[f"{prefix}.fc2.weight"], prec)
    _rec(record, f"{prefix}.fc2.out0", out)
    return out


def block_step(cfg: Config, p: dict, i: int, h: mx.array, res: mx.array | None, st: LayerState,
               prec: Precision = FP32, quant: QuantConfig | None = None, phase: str = "step",
               record: dict | None = None, mixer: Callable = mixer_step):
    """Block with the fused add+norm convention (block.py:57-88). Returns (mlp_out, residual, state).

    Shape-agnostic apart from `mixer`: (B, D) with mixer_step, (B, L, D) with mixer_chunked.
    """
    pre = f"backbone.layers.{i}"
    _rec(record, f"{pre}.in0", h)
    res = h.astype(F32) if res is None else h + res     # residual stream in fp32 (residual_in_fp32)
    h = _bf16(rms_norm(res, p[f"{pre}.norm.weight"], cfg.norm_eps), prec.act)
    _rec(record, f"{pre}.mixer.in0", h)
    h, st = mixer(cfg, p, f"{pre}.mixer", h, st, prec, quant, phase, record)
    _rec(record, f"{pre}.mixer.out0", h)
    res = h + res
    h = _bf16(rms_norm(res, p[f"{pre}.norm2.weight"], cfg.norm_eps), prec.act)
    _rec(record, f"{pre}.mlp.in0", h)
    h = gated_mlp(p, f"{pre}.mlp", h, prec, record)
    _rec(record, f"{pre}.mlp.out0", h)
    _rec(record, f"{pre}.out0", h)
    _rec(record, f"{pre}.out1", res)
    return h, res, st


def lm_head(cfg: Config, p: dict, h: mx.array, res: mx.array, prec: Precision = FP32,
            record: dict | None = None, logits: bool | str = True):
    """Final fused add+norm_f, then tied lm_head. Returns (final_hidden, logits | None).

    logits: True = every position; "last" = only the last position along axis -2 (for (B, L, D)
    input; shape (B, 1, V)); False = none. Logits are in prec.dtype."""
    final_hidden = _bf16(rms_norm(h + res, p["backbone.norm_f.weight"], cfg.norm_eps), prec.act)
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
    h = p["backbone.embedding.weight"][token]
    _rec(record, "backbone.embedding.out0", h)
    res, new_cache = None, []
    for i in range(cfg.n_layer):
        h, res, st = block_step(cfg, p, i, h, res, cache[i], prec, quant, phase, record)
        new_cache.append(st)
    final_hidden, out = lm_head(cfg, p, h, res, prec, record, logits)
    return final_hidden, out, tuple(new_cache)


step = model_step


# --------------------------------------------------------------------------------------
# Prefill, path 1: loop over steps
# --------------------------------------------------------------------------------------

def _stack_record(per_tok: dict, record: dict) -> None:
    for name, vals in per_tok.items():
        record[name] = mx.stack(vals, axis=1)


def finish_prefill(cfg: Config, cache: Cache, prec: Precision, quant: QuantConfig | None) -> Cache:
    return tuple(write_state(f"backbone.layers.{i}.mixer", st, prec, quant) for i, st in enumerate(cache))


def forward_loop(cfg: Config, p: dict, input_ids: mx.array, cache: Cache | None = None,
                 prec: Precision = FP32, quant: QuantConfig | None = None,
                 record: dict | None = None, logits: bool | str = True):
    """Prefill by running model_step token by token (phase="prefill"). input_ids: (B, L).

    Returns (final_hidden (B, L, D), logits (B, L, V) | (B, 1, V) for "last" | None, cache).
    """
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
        mx.eval(fh, [st.arrays() for st in cache])   # keep the lazy graph bounded
    cache = finish_prefill(cfg, cache, prec, quant)
    if record is not None:
        _stack_record(per_tok, record)
    return mx.stack(hiddens, axis=1), (mx.stack(all_logits, axis=1) if logits else None), cache


# --------------------------------------------------------------------------------------
# Prefill, path 2: chunked parallel scan
# --------------------------------------------------------------------------------------

def mixer_chunked(cfg: Config, p: dict, prefix: str, u: mx.array, st: LayerState,
                  prec: Precision = FP32, quant: QuantConfig | None = None, phase: str = "prefill",
                  record: dict | None = None, chunk_size: int = 64) -> tuple[mx.array, LayerState]:
    """The mixer over a whole sequence u: (B, L, d_model), starting from state `st`.

    Same math as L calls of mixer_step(phase="prefill"), reorganized (docs/mamba3_math.md §5).
    The term β_{t+1} x_t⊗k_t that token t+1 adds is α_{t+1}·(1-trap_{t+1})dt_{t+1} x_t⊗k_t, so
    fold it into step t:

        S'_t = α_t S'_{t-1} + scale_t x_t⊗k_t,    scale_t = γ_t + σ_t,   σ_t = (1-trap_{t+1}) dt_{t+1}
        S_t  = S'_t - σ_t x_t⊗k_t                 (σ_{L-1} = 0: there is no next token yet)
        y_t  = S_t q_t + D x_t = Σ_{s<t} exp(cs_t-cs_s) scale_s (q_t·k_s) x_s      (strictly causal)
                               + exp(cs_t) q_t·S'_{chunk start}                     (carried state)
                               + (D + γ_t q_t·k_t) x_t                              (diagonal)

    cs = cumsum(A·dt) within the chunk. The cached (k, v) from before the prefill enter through
    S'_{-1} = S_{-1} + σ_{-1} v⊗k, with σ_{-1} = (1-trap_0) dt_0. This is the form of the CUDA
    kernel (mamba3_siso_fwd.py:275-450), so Precision.prefill_kernel can round its bf16 operands
    at the same places.
    """
    assert phase == "prefill"
    Bsz, L, _ = u.shape
    H, P, N, G, R = cfg.nheads, cfg.headdim, cfg.d_state, cfg.ngroups, cfg.mimo_rank
    assert R == 1, "SISO only"
    w = lambda name: p[f"{prefix}.{name}"]  # noqa: E731

    # §1-§3: identical per-token math, vectorized over L
    zxbc = _lin(u, w("in_proj.weight"), prec)
    _rec(record, f"{prefix}.in_proj.out0", zxbc)
    parts = split_in_proj(cfg, zxbc)
    z, x, B, C, dd_dt, dd_A, trap_raw, ang_raw = (
        fq(quant, f"{prefix}.in_proj.{name}", t) for name, t in zip(IN_PROJ_SLICES, parts))
    z = z.reshape(Bsz, L, H, P).astype(F32)
    x = x.reshape(Bsz, L, H, P).astype(F32)
    B = B.reshape(Bsz, L, R, G, N)
    C = C.reshape(Bsz, L, R, G, N)
    A = mx.minimum(-heavy_tail_activation(dd_A.astype(F32)), -cfg.A_floor)        # (B, L, H)
    dt = softplus(dd_dt.astype(F32) + w("dt_bias"))                                 # (B, L, H)
    trap = mx.sigmoid(trap_raw.astype(F32))                  # (B, L, H), fp32 as in the chunked kernel
    _rec(record, f"{prefix}.B_norm.in0", B)
    _rec(record, f"{prefix}.C_norm.in0", C)
    B = _bf16(rms_norm(B, w("B_norm.weight"), cfg.bc_norm_eps), prec.act)
    C = _bf16(rms_norm(C, w("C_norm.weight"), cfg.bc_norm_eps), prec.act)
    _rec(record, f"{prefix}.B_norm.out0", B)
    _rec(record, f"{prefix}.C_norm.out0", C)
    B = mx.repeat(B, H // G, axis=3)                                   # (B, L, R, H, N)
    C = mx.repeat(C, H // G, axis=3)
    k = (B + w("B_bias").transpose(1, 0, 2))[:, :, 0]                  # (B, L, H, N), rank 0
    q = (C + w("C_bias").transpose(1, 0, 2))[:, :, 0]

    # §4: cumulative angle at every position, rotate
    inc = math.pi * mx.tanh(ang_raw.astype(F32))[:, :, None, :] * dt[..., None]   # (B, L, H, S)
    inc = fq(quant, f"{prefix}.angle_inc", inc)
    if prec.wrap_angles:
        # Per-chunk cumsum on a wrapped carry, as angle_dt.py:103-117, so angles stay < 2π + one chunk.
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
    k_rot = rotate_pairwise(k, angles)
    q_rot = rotate_pairwise(q, angles)

    # §5: per-token scalars, heads-first (B, H, L)
    a = (A * dt).transpose(0, 2, 1)                                    # log-decay
    dt_h, trap_h = dt.transpose(0, 2, 1), trap.transpose(0, 2, 1)
    gamma = trap_h * dt_h
    sigma = mx.concatenate([((1 - trap_h) * dt_h)[..., 1:], mx.zeros((Bsz, H, 1), F32)], axis=-1)
    scale = gamma + sigma
    qk_diag = gamma * mx.sum(q * k, axis=-1).transpose(0, 2, 1)       # γ_t q_t·k_t (rotation-invariant)

    # Kernel operands (Q_store, K_store); bf16 under prec.prefill_kernel
    rk = prec.prefill_kernel
    qh = _bf16(q_rot.transpose(0, 2, 1, 3), rk)                         # (B, H, L, N)
    kh = _bf16(k_rot.transpose(0, 2, 1, 3) * scale[..., None], rk)      # scaled, then stored
    xh = x.transpose(0, 2, 1, 3)                                        # (B, H, L, P)

    sigma_init = ((1 - trap_h) * dt_h)[..., 0]                          # (B, H)
    S = st.ssm.astype(F32) + sigma_init[..., None, None] * (
        st.v.astype(F32)[..., :, None] * st.k[:, 0].astype(F32)[..., None, :])

    ys = []
    for c0 in range(0, L, chunk_size):
        sl = slice(c0, min(c0 + chunk_size, L))
        qc, kc, xc = qh[:, :, sl], kh[:, :, sl], xh[:, :, sl]
        cs = mx.cumsum(a[:, :, sl], axis=-1)                           # (B, H, Lc)
        Lc = cs.shape[-1]
        yc = mx.exp(cs)[..., None] * (qc @ _bf16(S, rk).swapaxes(-1, -2))          # carried state
        strict = mx.tril(mx.ones((Lc, Lc), dtype=mx.bool_), k=-1)
        decay = mx.exp(mx.minimum(cs[..., :, None] - cs[..., None, :], 0.0))
        scores = mx.where(strict, (qc @ kc.swapaxes(-1, -2)) * decay, 0.0)
        yc = yc + _bf16(scores, rk) @ xc                                            # strictly causal
        yc = yc + (w("D")[None, :, None] + qk_diag[:, :, sl])[..., None] * xc      # diagonal + D skip
        ys.append(yc)
        v_dec = _bf16(xc * mx.exp(cs[..., -1:] - cs)[..., None], rk)               # decayed to chunk end
        S = mx.exp(cs[..., -1])[..., None, None] * S + v_dec.swapaxes(-1, -2) @ kc

    # §6-§7
    y = mx.concatenate(ys, axis=2).transpose(0, 2, 1, 3)               # (B, L, H, P)
    y = _bf16(y * silu(z), prec.act).reshape(Bsz, L, H * P)
    _rec(record, f"{prefix}.out_proj.in0", y)
    out = _lin(y, w("out_proj.weight"), prec)
    _rec(record, f"{prefix}.out_proj.out0", out)

    # σ_{L-1} = 0, so S'_{L-1} = S_{L-1}. Raw state; the caller writes it (finish_prefill).
    new = LayerState(angle=final_angle, ssm=S, k=k_rot[:, -1][:, None], v=x[:, -1])
    return out, new


def forward_chunked(cfg: Config, p: dict, input_ids: mx.array, cache: Cache | None = None,
                    prec: Precision = FP32, quant: QuantConfig | None = None,
                    record: dict | None = None, logits: bool | str = True, chunk_size: int = 64):
    """Prefill with the chunked scan, layer by layer over the whole sequence. input_ids: (B, L).

    Returns (final_hidden (B, L, D), logits (B, L, V) | (B, 1, V) for "last" | None, cache).
    Same contract as forward_loop.
    """
    Bsz, L = input_ids.shape
    cache = init_cache(cfg, Bsz) if cache is None else cache
    per_call = {} if record is not None else None
    mixer = lambda *a: mixer_chunked(*a, chunk_size=chunk_size)  # noqa: E731
    h = p["backbone.embedding.weight"][input_ids]
    _rec(per_call, "backbone.embedding.out0", h)
    res, new_cache = None, []
    for i in range(cfg.n_layer):
        h, res, st = block_step(cfg, p, i, h, res, cache[i], prec, quant, "prefill", per_call, mixer)
        new_cache.append(st)
    final_hidden, out = lm_head(cfg, p, h, res, prec, per_call, logits)
    if record is not None:
        record.update({name: vals[0] for name, vals in per_call.items()})
    return final_hidden, out, finish_prefill(cfg, tuple(new_cache), prec, quant)


forward = forward_chunked
