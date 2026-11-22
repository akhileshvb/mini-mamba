# Mamba-3 SISO (and MIMO): the exact per-token update

Scope: `state-spaces/mamba3-siso-187m` (SISO, `is_outproj_norm=False`, `rope_fraction=0.5`), §0-§8.
§9 gives what changes for `state-spaces/mamba3-mimo-187m` (MIMO rank R = 4); SISO is its R = 1 case.
Citations are `file:line` into the verbatim upstream copies under
[`third_party/mamba_ref/`](../third_party/mamba_ref/) (commit in `COMMIT`). Paths below drop the
`third_party/mamba_ref/mamba_ssm/` prefix.

Notation: `D = d_model = 768`, `E = d_inner = 1536`, `H = nheads = 24`, `P = headdim = 64`,
`N = d_state = 128`, `G = ngroups = 1`, `R = mimo_rank = 1`, `S = num_rope_angles = 32`.

## 0. Sizes and parameters

| quantity | value | source |
|---|---|---|
| `E = expand * D` | 1536 | `modules/mamba3.py:92` |
| `H = E / P` | 24 | `modules/mamba3.py:94` |
| `R` forced to 1 when not MIMO | 1 | `modules/mamba3.py:87-88` |
| `split_tensor_size = int(N * rope_fraction)` | 64 (the first 64 of 128 state dims are rotated) | `modules/mamba3.py:100` |
| `S = split_tensor_size // 2` | **32** | `modules/mamba3.py:103` |
| `d_in_proj = 2E + 2NGR + 3H + S` | 3072+256+72+32 = **3432** | `modules/mamba3.py:107` |

Per-layer mixer parameters. All are stored as bf16 in the checkpoint. The runtime dtype is what the
CUDA module holds under `from_pretrained(dtype=bf16)`:

| param | shape | runtime dtype | source |
|---|---|---|---|
| `in_proj.weight` | (3432, 768), no bias | bf16 | `modules/mamba3.py:108` |
| `dt_bias` | (H,) | **fp32** (built from an fp32 tensor, no `dtype` kwarg) | `modules/mamba3.py:111-117` |
| `B_bias`, `C_bias` | **(H, R, N) = (24, 1, 128): per head**, not per group | **fp32** (explicit `dtype=torch.float32`) | `modules/mamba3.py:121-122` |
| `B_norm.weight`, `C_norm.weight` | (N,), eps 1e-5, no bias | bf16 | `modules/mamba3.py:126-127`, `ops/triton/layernorm_gated.py:415-425` |
| `D` | (H,) | **fp32** (default dtype) | `modules/mamba3.py:140` |
| `out_proj.weight` | (768, 1536), no bias | bf16 | `modules/mamba3.py:157` |

`load_state_dict` copies values into the existing parameters and keeps their dtype. So the four
fp32 parameters hold bf16-representable values in fp32.

There is no `A_log` parameter: A is fully data-dependent. There is also no conv1d.

## 1. in_proj split

`zxBCdtAtrap = in_proj(u)` is split along the last dimension, in this order
(`modules/mamba3.py:106, 177-186`; identical split in `step` at `:339-352`):

| slice | width | reshaped to |
|---|---|---|
| `z` | E | (H, P) (`:187`, `:298`) |
| `x` | E | (H, P) (`:188`, `:297`) |
| `B` | N·G·R = 128 | (R, G, N), layout `(r g n)` (`:189`, `:288`) |
| `C` | N·G·R = 128 | (R, G, N) (`:190`, `:289`) |
| `dd_dt` | H | |
| `dd_A` | H | |
| `trap` | H | |
| `angles` | S = 32 | shared by all heads (expanded over H, `:202`, `:300`) |

## 2. Scalar per-head quantities: dt, A, trap

For each token and head h (`modules/mamba3.py:282-285` in `_preprocess`; `:194-197` in `forward`):

```
A_h     = min( -heavy_tail(dd_A_h), -A_floor )      # A_floor = 1e-4, computed in fp32
          heavy_tail(x) = x + 1        if x >= 0
                        = 1 / (1 - x)  if x <  0     (modules/mamba3.py:27-41)
dt_h    = softplus(dd_dt_h + dt_bias_h)
trap_h  = sigmoid(trap_raw_h)                        # λ in the paper
```

- In `step`, `trap = sigmoid(trap_proj)` is applied in `_preprocess` (`:285`). In `forward`
  the raw value is passed in, and the chunked kernel applies the sigmoid itself
  (`ops/triton/mamba3/mamba3_siso_fwd.py:297-302`). The math is the same in both paths.
- Dtypes in the CUDA reference: `dd_dt` (and `angles`) come out of `in_proj` as **bf16**.
  `dd_dt + dt_bias` promotes to **fp32** because `dt_bias` is an fp32 parameter (§0), so `softplus` and
  `dt` are fp32. A is fp32 (`.to(torch.float32)` at `:282`), and so is `ADT = A * DT` (`:197`).
  In `step`, `sigmoid(trap)` runs in bf16 (`:285`). In the chunked kernel it runs in fp32 (`mamba3_siso_fwd.py:297-298`).
- Verified against the golden data: emulating bf16 rounding of the in_proj output followed by an fp32
  softplus reproduces the CUDA layer-0 angle trajectory with a flat 0.006 rad RMS error over 96 tokens.
  A bf16 softplus emulation drifts to 0.064 rad.
- Consequence for comparisons: the bf16 rounding of `dd_dt`/`angles` is the main source of angle-state
  error versus CUDA. The decode angle state is an undamped integrator (§4), so that error grows about
  linearly with the number of tokens consumed.

## 3. B / C: RMSNorm, then per-head bias

```
B = RMSNorm_N(B) * B_norm.weight        # over the last dim (N=128), eps=1e-5, computed in fp32, output cast to bf16
C = RMSNorm_N(C) * C_norm.weight
B, C: (R, G, N) -> broadcast to (R, H, N)          # G=1, so every head sees the same normed B/C
k = B + B_bias[h]      q = C + C_bias[h]           # bias is per head, applied after the norm
```

Sources: norm at `modules/mamba3.py:205-206` / `:291-292` (formula `ops/triton/layernorm_gated.py:18-39`).
Head expansion at `:294-295`. The bias is added before rotation, in
`ops/triton/mamba3/mamba3_mimo_rotary_step.py:94-99, 125-130` (decode) and
`ops/triton/mamba3/mamba3_siso_fwd.py:312-316` (prefill).

Because the bias is per head, the rotated `k` is per head. That is why the decode state
`k` has shape `(B, R, H, N)` instead of `(B, R, G, N)`.

## 4. Angle accumulation and rotation (data-dependent RoPE)

Per head h and angle index i ∈ [0, S):

```
θ_t[h, i] = θ_{t-1}[h, i] + π · tanh(angles_t[i]) · dt_t[h]          # cumulative, fp32
```

- Decode (`ops/triton/mamba3/mamba3_mimo_rotary_step.py:66-80`, reference `:254-257`):
  **no mod-2π wrap**. The angle state grows without bound. The golden `step*_angle` values reach
  about ±219 rad by step 63.
- Prefill (`ops/triton/mamba3/angle_dt.py:94-117`): the cumsum **is** wrapped,
  `θ - 2π·floor(θ/2π)`, both per position and for the carried and final state. So the golden
  `prefill_angle` lies in [0, 2π).
- The wrap has no effect on the rotation (cos/sin are 2π-periodic). States should be compared with a
  circular distance.

Rotation (`rotate_pairwise = not is_mimo = True` for SISO, `modules/mamba3.py:363`): interleaved
pairs `(2i, 2i+1)` for i < S are rotated by θ[h, i]. Dimensions 64..127 pass through unchanged
(`mamba3_mimo_rotary_step.py:101-107, 132-138`, reference `:278-299`):

```
q'[2i]   = q[2i]·cos θ_i − q[2i+1]·sin θ_i
q'[2i+1] = q[2i]·sin θ_i + q[2i+1]·cos θ_i         (same for k; same θ for q and k)
```

The rotated q and k are written as bf16 (`torch.empty_like(q)`, `:198-199`). The rotated `k` becomes
the next `k_state` (`modules/mamba3.py:371, 437`).

## 5. Trapezoidal state update

Per head h, with state `S_h ∈ R^{P×N}` (fp32), the previous rotated key `k_{t-1}` and the previous
input `x_{t-1}` (`ops/cute/mamba3/mamba3_step_fn.py:388-467`; fp32 reference
`selective_state_update_fused_ref_v2` at `:785-795`):

```
α_t = exp(A_t · dt_t)
β_t = (1 − trap_t) · dt_t · α_t
γ_t = trap_t · dt_t

S_t = α_t · S_{t-1}  +  β_t · x_{t-1} ⊗ k_{t-1}  +  γ_t · x_t ⊗ k_t      # ⊗: (P,) × (N,) -> (P, N)
```

This is the trapezoidal rule. The interval [t−1, t] mixes the previous input (weight 1−λ, decayed
once by α) and the current input (weight λ). Initial `k_state` and `v_state` are zero
(`modules/mamba3.py:469-480`). The same recurrence appears in the upstream reference
`tests/ops/triton/test_mamba3_siso.py:119-127`. The chunked prefill kernel computes the same thing
in closed form: it scales K by `γ_t + dt_{t+1}(1−trap_{t+1})` and subtracts the diagonal excess
(`ops/triton/mamba3/mamba3_siso_fwd.py:292-325`; reference `test_mamba3_siso.py:271-309`).

After the step: `k_state ← k_t` (rotated, with bias) and `v_state ← x_t`
(`modules/mamba3.py:370-371, 437-438`). **Both are bf16** (allocated in model dtype,
`modules/mamba3.py:469-480`). Only `angle` and `ssm` are fp32.

## 6. Readout, D skip, gating

```
y_t[h, p] = Σ_n S_t[h, p, n] · q_t[h, n]   +   D_h · x_t[h, p]           (step_fn.py:499-528, ref :797-799)
y_t       = y_t · silu(z_t)                                                (step_fn.py:540-542, ref :801-805)
```

The readout uses the **post-update** state S_t, with the rotated, biased q. The gate is
`silu(z) = z·sigmoid(z)`. In SISO, `xproj = zproj = outproj = 1` (`modules/mamba3.py:378-380`),
so those factors drop out. No output norm (`is_outproj_norm=False`).

## 7. out_proj

`out = out_proj(rearrange(y, "b h p -> b (h p)").to(bf16))` (`modules/mamba3.py:430-431`; forward `:277`).

## 8. Around the mixer: Block, GatedMLP, final norm

Fused add+RMSNorm (`ops/triton/layer_norm.py:259-282`): `res = x + res` (fp32), `y = res · rstd(res) · w`,
eps 1e-5. The residual is kept in fp32 (`residual_in_fp32=True`, `layer_norm.py:772-776`). `y` is cast to
the input dtype (bf16), `layer_norm.py:333`.

Block (`modules/block.py:57-88`), called as `h, res = block(h, res)`:

```
res = h + res        (first block: res = h, the embedding)     # fp32
h   = norm(res)
h   = mixer(h)
res = h + res
h   = norm2(res)
h   = mlp(h)
return h, res        # out0 = MLP output, out1 = residual *before* the MLP output is added
```

GatedMLP (`modules/mlp.py:29-34`): `y, gate = fc1(h).chunk(2)` gives value = **first** 1536 and
gate = second 1536. Then `fc2(y * silu(gate))`.

Model (`models/mixer_seq_simple.py:196-218, 285-288`): `h = embedding(ids)`, then the 12 blocks,
then `final_hidden = norm_f(h + res)` (fused; `norm_f`'s own `forward` never runs), then
`logits = final_hidden @ embedding.weightᵀ`. Embeddings are tied (`:273-275`). The vocab is
already a multiple of 16, so there is no padding (`:245-246`).

## 9. MIMO (`mamba3-mimo-187m`, R = 4)

Everything in §1-§8 holds with the changes below. Sources: the mixer (`modules/mamba3.py`), the CuTe
step reference `selective_state_update_fused_ref_v2` (`ops/cute/mamba3/mamba3_step_fn.py:741-813`),
and the TileLang prefill kernel (`ops/tilelang/mamba3/mamba3_mimo_fwd.py`, vendored from the same
commit).

**Sizes** (config + checkpoint, both checked):

| quantity | SISO | MIMO | source |
|---|---|---|---|
| `R = mimo_rank` | 1 | **4** | `config.json`; `modules/mamba3.py:87-88` |
| `d_in_proj = 2E + 2NGR + 3H + S` | 3432 | 3072 + 1024 + 72 + 32 = **4200** | `modules/mamba3.py:107` |
| B, C slices | (N) | **(R, G, N) = (4, 1, 128)**, `rearrange "(r g n)"`, rank-major | `modules/mamba3.py:189-190, 288-289` |
| `d_intermediate` → MLP hidden | 1536 → 1536 | 1264 → **1280** (`multiple_of=128`): fc1 768→2560, fc2 1280→768 | `modules/mlp.py:24` |
| prefill `chunk_size` | 64 | **16** (`64 / R`) | `config.json`; `modules/mamba3.py:64` |
| `fused_add_norm` | true | **false** | `config.json`; §8 note below |

Decoding FLOPs: the Linears are the same 373.5 M/token in both (the wider in_proj is offset by the
smaller MLP); the SSM core is 16.7 M (SISO) vs 59.6 M (MIMO) per token (`eval/bench.py:decode_flops`).

**MIMO-only parameters** (the checkpoint has exactly these three extra keys per layer, 15 vs 12):

| param | shape | runtime dtype | init | role |
|---|---|---|---|---|
| `mimo_x` (Ψ) | (H, R, P) = (24, 4, 64) | **fp32** (built without `dtype`, like `dt_bias`) | 1/R | up-projects x per rank: `x_r = x ⊙ mimo_x[:, r]` |
| `mimo_z` (ζ) | (24, 4, 64) | fp32 | 1 | per-rank gate input: `z_r = z ⊙ mimo_z[:, r]` |
| `mimo_o` (Φ) | (24, 4, 64) | fp32 | 1/R | down-projects the R outputs |

(`modules/mamba3.py:129-137`.) `B_bias`, `C_bias` are (H, R, N) = (24, 4, 128): per head and rank.
B_norm / C_norm are shared over ranks (one (N,) weight, normalized over N per rank). There is no
per-rank x/z in_proj: x and z are (H, P) as in SISO, and the rank comes only from Ψ, ζ, Φ and B/C.

**Rotation pairs halves, not neighbors.** For MIMO the rotary step kernel runs with
`rotate_pairwise=False` (`modules/mamba3.py:363`): dim `i` is rotated with dim `N/2 + i` for
`i < S`; dims `S..N/2-1` and `N/2+S..N-1` pass through (`ops/triton/mamba3/mamba3_mimo_rotary_step.py:300-324`).
The TileLang prefill kernel uses the same pairing (`mamba3_mimo_fwd.py:266-295`: `q[n]` with
`q[N/2 + n]`, n < N/rotary_dim_divisor = 32). All R ranks share the per-head angle.

**State update and readout** (per head; `x_r = x ⊙ Ψ_r`, `k_r`, `q_r` rotated + biased per rank):

```
S_t   = α_t S_{t-1} + β_t Σ_r x_{t-1,r} ⊗ k_{t-1,r} + γ_t Σ_r x_{t,r} ⊗ k_{t,r}     (P x N, one state)
y_r   = S_t q_{t,r} + D x_{t,r}                                                     (per rank)
y     = Σ_r Φ_r ⊙ y_r ⊙ silu(z ⊙ ζ_r)
```

(`mamba3_step_fn.py:789-809`; the TileLang forward computes the same: Ψ at `mamba3_mimo_fwd.py:227`,
D·Ψx at `:355`, ζ-gate at `:380-388`, Φ and the rank sum at `:406-412`.) The decode states are
`angle (B,H,S)`, `ssm (B,H,P,N)` fp32, **`k (B,R,H,N)`** (all ranks' rotated+biased B; bf16 in CUDA,
`modules/mamba3.py:462-467`), and `v (B,H,P)` = x (not per rank; Ψ is applied when it is used).
SISO is R = 1 with Ψ = ζ = Φ = 1 (what CUDA's `step()` passes, `modules/mamba3.py:377-380`).

**Prefill roundings (CUDA, for reference; not emulated).** The TileLang kernel holds q, k (after
bias and rotation), Ψx, the same-token q·k block and the per-rank outputs in bf16, and sums the R
per-rank outputs in a bf16 accumulator (`mamba3_mimo_fwd.py:406-412`). The final angle is wrapped
(`ops/tilelang/mamba3/mamba3_mimo.py:83`), FINAL_K is the last token's rotated k in bf16 (`:301`),
and the v state is `V[:, -1]` (`mamba3_mimo.py:127`).

**§8 with `fused_add_norm=false`** (`modules/block.py:51-54, 64-67`; `models/mixer_seq_simple.py:203-205`):
`res = h + res` (fp32), then `h = norm(res.to(bf16))`. Same function in exact arithmetic; under bf16
the norm reads a bf16-rounded residual. `Precision.act` emulates this (`mamba3/model.py:norm_input`).
