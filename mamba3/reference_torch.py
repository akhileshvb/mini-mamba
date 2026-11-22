"""Slow, explicit, token-by-token PyTorch CPU reference for Mamba-3 (SISO and MIMO).

SISO is the R = 1 case of the same code: it has no mimo_x/z/o parameters, which is the same as
setting them to ones (what CUDA's step() passes for SISO, mamba3.py:377-380).

This is the ground-truth recurrence (the decode-path math), applied one token at a time
for every position, including the prompt. No fused kernels, no chunking, no CUDA.
Everything runs in `dtype` (default fp32). The bf16 checkpoint weights are upcast once
at load time.

See docs/mamba3_math.md for the equations. Section numbers (§) in comments refer to it.

Conventions that differ from the CUDA reference, on purpose:
  * The angle state is never wrapped mod 2π. The CUDA decode kernel does not wrap either;
    the CUDA prefill kernel does. Rotation is invariant to the wrap, so compare angles
    with a circular distance.
  * k/v states are kept in `dtype`. CUDA stores them in bf16.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from mamba3.config import Config  # noqa: F401  (re-exported for callers)


# --------------------------------------------------------------------------------------
# Weights
# --------------------------------------------------------------------------------------

def load_model(weights_dir: str | Path, dtype: torch.dtype = torch.float32):
    """Return (Config, {checkpoint_key: tensor in `dtype`})."""
    weights_dir = Path(weights_dir)
    cfg = Config.from_json(weights_dir / "config.json")
    sd = torch.load(weights_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    params = {k: v.to(dtype) for k, v in sd.items()}
    params["lm_head.weight"] = params["backbone.embedding.weight"]  # tied
    return cfg, params


# --------------------------------------------------------------------------------------
# Decode state
# --------------------------------------------------------------------------------------

@dataclass
class LayerState:
    angle: torch.Tensor  # (B, H, S)      cumulative rotation angle, not wrapped
    ssm: torch.Tensor    # (B, H, P, N)
    k: torch.Tensor      # (B, R, H, N)   previous rotated+biased B
    v: torch.Tensor      # (B, H, P)      previous x

    @classmethod
    def zeros(cls, cfg: Config, batch: int, dtype: torch.dtype) -> "LayerState":
        H, P, N = cfg.nheads, cfg.headdim, cfg.d_state
        return cls(
            angle=torch.zeros(batch, H, cfg.num_rope_angles, dtype=dtype),
            ssm=torch.zeros(batch, H, P, N, dtype=dtype),
            k=torch.zeros(batch, cfg.mimo_rank, H, N, dtype=dtype),
            v=torch.zeros(batch, H, P, dtype=dtype),
        )

    def clone(self) -> "LayerState":
        return LayerState(self.angle.clone(), self.ssm.clone(), self.k.clone(), self.v.clone())


def init_states(cfg: Config, batch: int = 1, dtype: torch.dtype = torch.float32) -> list[LayerState]:
    return [LayerState.zeros(cfg, batch, dtype) for _ in range(cfg.n_layer)]


# --------------------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------------------

def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm over the last dim (layer_norm.py:270-280, layernorm_gated.py:28-30)."""
    rstd = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)
    return x * rstd * weight


def heavy_tail_activation(x: torch.Tensor) -> torch.Tensor:
    """1 + x for x >= 0, 1 / (1 - x) for x < 0 (mamba3.py:27-41)."""
    return x.clamp_min(0) + torch.reciprocal(1 - x.clamp_max(0))


def rotate_pairwise(t: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rotate interleaved pairs (2i, 2i+1) of the first 2*S dims of `t` by angle[..., i].

    t: (..., N); angle: (..., S) broadcastable against t[..., :S]. Dims >= 2S pass through.
    (mamba3_mimo_rotary_step.py:278-299, rotate_pairwise=True for SISO)
    """
    S = angle.shape[-1]
    rot, rest = t[..., : 2 * S], t[..., 2 * S:]
    pairs = rot.unflatten(-1, (S, 2))
    t0, t1 = pairs[..., 0], pairs[..., 1]
    cos, sin = torch.cos(angle), torch.sin(angle)
    r0 = t0 * cos - t1 * sin
    r1 = t0 * sin + t1 * cos
    return torch.cat([torch.stack([r0, r1], dim=-1).flatten(-2), rest], dim=-1)


def rotate_halves(t: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rotate pairs (i, i + N/2), i < S, of `t` by angle[..., i]; all other dims pass through.

    t: (..., N); angle: (..., S). The MIMO convention: the rotary step kernel with
    rotate_pairwise=False (mamba3_mimo_rotary_step.py:300-324) and the TileLang prefill kernel
    (mamba3_mimo_fwd.py:265-275) both pair dim i with dim N/2 + i.
    """
    S, half = angle.shape[-1], t.shape[-1] // 2
    t0, t1 = t[..., :half], t[..., half:]
    cos, sin = torch.cos(angle), torch.sin(angle)
    r0 = t0[..., :S] * cos - t1[..., :S] * sin
    r1 = t0[..., :S] * sin + t1[..., :S] * cos
    return torch.cat([r0, t0[..., S:], r1, t1[..., S:]], dim=-1)


def rotate(cfg: Config, t: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """The model's RoPE convention: interleaved pairs for SISO, halves for MIMO."""
    return rotate_pairwise(t, angle) if cfg.rotate_pairwise else rotate_halves(t, angle)


def mimo_proj(p: dict, prefix: str, name: str) -> torch.Tensor | None:
    """mimo_{x,z,o} as (R, H, P), or None for SISO (= ones)."""
    w = p.get(f"{prefix}.mimo_{name}")
    return None if w is None else w.permute(1, 0, 2)


def up(t: torch.Tensor, w: torch.Tensor | None) -> torch.Tensor:
    """(B, H, P) -> per-rank (B, R, H, P): t * w[r]. SISO: just add the rank axis."""
    return t[:, None] if w is None else t[:, None] * w


def _rec(record: dict | None, name: str, value: torch.Tensor) -> None:
    """Append one token's tensor to record[name] (stacked along a new seq axis later)."""
    if record is not None:
        record.setdefault(name, []).append(value.detach().clone())


# --------------------------------------------------------------------------------------
# Mamba-3 mixer: one token
# --------------------------------------------------------------------------------------

def mixer_step(cfg: Config, p: dict, prefix: str, u: torch.Tensor, st: LayerState,
               record: dict | None = None, in_proj_hook=None) -> torch.Tensor:
    """One Mamba-3 token update. u: (B, d_model). Updates `st` in place, returns (B, d_model).

    in_proj_hook: optional fn(name, tensor) -> tensor applied to the in_proj output (used by
    eval/angle_drift.py to round it to bf16 as CUDA does). None = the plain fp32 reference.
    """
    Bsz = u.shape[0]
    H, P, N, G, R = cfg.nheads, cfg.headdim, cfg.d_state, cfg.ngroups, cfg.mimo_rank
    w = lambda name: p[f"{prefix}.{name}"]  # noqa: E731

    # §1 in_proj and split
    zxbc = u @ w("in_proj.weight").T
    if in_proj_hook is not None:
        zxbc = in_proj_hook(f"{prefix}.in_proj", zxbc)
    _rec(record, f"{prefix}.in_proj.out0", zxbc)
    z, x, B, C, dd_dt, dd_A, trap_raw, ang_raw = torch.split(zxbc, cfg.split_sizes, dim=-1)
    z = z.view(Bsz, H, P)
    x = x.view(Bsz, H, P)
    B = B.view(Bsz, R, G, N)
    C = C.view(Bsz, R, G, N)

    # §2 per-head scalars
    A = torch.clamp(-heavy_tail_activation(dd_A), max=-cfg.A_floor)  # (B, H)
    dt = F.softplus(dd_dt + w("dt_bias"))                            # (B, H)
    trap = torch.sigmoid(trap_raw)                                   # (B, H)

    # §3 B/C RMSNorm, broadcast groups -> heads, per-head per-rank bias
    _rec(record, f"{prefix}.B_norm.in0", B)
    _rec(record, f"{prefix}.C_norm.in0", C)
    B = rms_norm(B, w("B_norm.weight"), cfg.bc_norm_eps)
    C = rms_norm(C, w("C_norm.weight"), cfg.bc_norm_eps)
    _rec(record, f"{prefix}.B_norm.out0", B)
    _rec(record, f"{prefix}.C_norm.out0", C)
    B = B.repeat_interleave(H // G, dim=2)  # (B, R, H, N); head h uses group h // (H/G)
    C = C.repeat_interleave(H // G, dim=2)
    k = B + w("B_bias").permute(1, 0, 2)    # B_bias: (H, R, N) -> (R, H, N)
    q = C + w("C_bias").permute(1, 0, 2)

    # §4 angle accumulation (no wrap) and rotation of q, k
    st.angle = st.angle + math.pi * torch.tanh(ang_raw)[:, None, :] * dt[:, :, None]  # (B, H, S)
    k = rotate(cfg, k, st.angle[:, None])  # angle broadcast over R
    q = rotate(cfg, q, st.angle[:, None])

    # §5 trapezoidal state update. Rank r sees x_r = x * mimo_x[r]; ranks sum into one state
    # (selective_state_update_fused_ref_v2, mamba3_step_fn.py:741-813).
    xp, zp, op = (mimo_proj(p, prefix, n) for n in ("x", "z", "o"))
    alpha = torch.exp(A * dt)
    beta = (1 - trap) * dt * alpha
    gamma = trap * dt
    x_r, v_r = up(x, xp), up(st.v, xp)                              # (B, R, H, P)
    outer_prev = torch.einsum("brhp,brhn->bhpn", v_r, st.k)          # (B, H, P, N)
    outer_cur = torch.einsum("brhp,brhn->bhpn", x_r, k)
    st.ssm = (alpha[..., None, None] * st.ssm
              + beta[..., None, None] * outer_prev
              + gamma[..., None, None] * outer_cur)
    st.k = k
    st.v = x

    # §6 per-rank readout with post-update state, D skip, SiLU gate; down-project over ranks
    y_r = torch.einsum("bhpn,brhn->brhp", st.ssm, q) + w("D")[None, None, :, None] * x_r
    y_r = y_r * F.silu(up(z, zp))
    y = y_r[:, 0] if op is None else (y_r * op).sum(dim=1)          # (B, H, P)

    # §7 out_proj
    y = y.reshape(Bsz, H * P)
    _rec(record, f"{prefix}.out_proj.in0", y)
    out = y @ w("out_proj.weight").T
    _rec(record, f"{prefix}.out_proj.out0", out)
    return out


# --------------------------------------------------------------------------------------
# Block / model: one token
# --------------------------------------------------------------------------------------

def gated_mlp(p: dict, prefix: str, h: torch.Tensor, record: dict | None = None) -> torch.Tensor:
    """fc2(y * silu(gate)) with (y, gate) = fc1(h).chunk(2) (mlp.py:29-34)."""
    _rec(record, f"{prefix}.fc1.in0", h)
    y = h @ p[f"{prefix}.fc1.weight"].T
    _rec(record, f"{prefix}.fc1.out0", y)
    y, gate = y.chunk(2, dim=-1)
    y = y * F.silu(gate)
    _rec(record, f"{prefix}.fc2.in0", y)
    out = y @ p[f"{prefix}.fc2.weight"].T
    _rec(record, f"{prefix}.fc2.out0", out)
    return out


def block_step(cfg: Config, p: dict, i: int, h: torch.Tensor, res: torch.Tensor | None,
               st: LayerState, record: dict | None = None, in_proj_hook=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Block: add -> norm -> mixer -> add -> norm -> MLP (block.py:44-88). Returns (mlp_out, residual).

    fused_add_norm only changes where CUDA rounds to bf16 (§8); in fp32 both are this."""
    pre = f"backbone.layers.{i}"
    _rec(record, f"{pre}.in0", h)
    res = h if res is None else h + res
    h = rms_norm(res, p[f"{pre}.norm.weight"], cfg.norm_eps)
    _rec(record, f"{pre}.mixer.in0", h)
    h = mixer_step(cfg, p, f"{pre}.mixer", h, st, record, in_proj_hook)
    _rec(record, f"{pre}.mixer.out0", h)
    res = h + res
    h = rms_norm(res, p[f"{pre}.norm2.weight"], cfg.norm_eps)
    _rec(record, f"{pre}.mlp.in0", h)
    h = gated_mlp(p, f"{pre}.mlp", h, record)
    _rec(record, f"{pre}.mlp.out0", h)
    _rec(record, f"{pre}.out0", h)
    _rec(record, f"{pre}.out1", res)
    return h, res


def model_step(cfg: Config, p: dict, token: torch.Tensor, states: list[LayerState],
               record: dict | None = None, logits: bool = True, in_proj_hook=None):
    """Consume one token per batch row. token: (B,) int. Returns (final_hidden, logits | None)."""
    h = p["backbone.embedding.weight"][token]
    _rec(record, "backbone.embedding.out0", h)
    res = None
    for i in range(cfg.n_layer):
        h, res = block_step(cfg, p, i, h, res, states[i], record, in_proj_hook)
    final_hidden = rms_norm(h + res, p["backbone.norm_f.weight"], cfg.norm_eps)
    _rec(record, "lm_head.in0", final_hidden)
    out = None
    if logits:
        out = final_hidden @ p["lm_head.weight"].T
        _rec(record, "lm_head.out0", out)
    return final_hidden, out


def forward(cfg: Config, p: dict, input_ids: torch.Tensor, states: list[LayerState] | None = None,
            record: dict | None = None, logits: bool = True, in_proj_hook=None):
    """Run tokens one at a time. input_ids: (B, L).

    Returns (final_hidden (B, L, D), logits (B, L, V) or None, states).
    If `record` is a dict, it is filled with {name: (B, L, ...)} intermediates using the
    golden-file module names (dots, not '__').
    """
    Bsz, L = input_ids.shape
    dtype = p["backbone.embedding.weight"].dtype
    if states is None:
        states = init_states(cfg, Bsz, dtype)
    per_tok = {} if record is not None else None
    hiddens, all_logits = [], []
    for t in range(L):
        fh, lg = model_step(cfg, p, input_ids[:, t], states, per_tok, logits, in_proj_hook)
        hiddens.append(fh)
        if logits:
            all_logits.append(lg)
    if record is not None:
        for name, vals in per_tok.items():
            record[name] = torch.stack(vals, dim=1)
    return (torch.stack(hiddens, dim=1),
            torch.stack(all_logits, dim=1) if logits else None,
            states)
