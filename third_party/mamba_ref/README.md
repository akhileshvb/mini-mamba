# Vendored upstream reference (read-only)

Verbatim copies of files from https://github.com/state-spaces/mamba, used only as
the source of truth for the math. Not imported by our code (most need CUDA/Triton).

- Upstream commit: `e9594ce1c732d97440f0332fdc43170a2294dbfa`
  (2026-07-23 — Fix silent forward-pass corruption on Blackwell GPUs in mamba3_siso_fwd kernel (#997))
- License: Apache-2.0 (see `LICENSE`).

| File | Why it's here |
|---|---|
| `mamba_ssm/modules/mamba3.py` | Mamba3 mixer: in_proj split, `_preprocess`, `forward` (chunked), `step` (decode) |
| `mamba_ssm/modules/block.py`, `mlp.py` | Block residual convention, GatedMLP |
| `mamba_ssm/models/mixer_seq_simple.py` | MixerModel / LM head, final fused norm, tied embeddings |
| `mamba_ssm/ops/triton/layer_norm.py` | Fused add+RMSNorm (`layer_norm_fn`), residual dtype |
| `mamba_ssm/ops/triton/layernorm_gated.py` | RMSNorm used for B_norm / C_norm |
| `mamba_ssm/ops/triton/mamba3/mamba3_mimo_rotary_step.py` | Decode: bias + rotary + angle-state update (+ PyTorch reference) |
| `mamba_ssm/ops/cute/mamba3/mamba3_step_fn.py` | Decode: CuTe SSM step kernel (+ `selective_state_update_fused_ref_v2`) |
| `mamba_ssm/ops/triton/mamba3/angle_dt.py` | Prefill: angle cumsum (wrapped mod 2π) |
| `mamba_ssm/ops/triton/mamba3/mamba3_siso_{combined,fwd}.py`, `utils.py` | Prefill: chunked SISO kernel |
| `mamba_ssm/utils/hf.py` | Checkpoint loading (note: `load_state_dict_hf` returns before its dtype conversion) |
| `tests/ops/triton/test_mamba3_siso.py` | Upstream pure-PyTorch refs `mamba3_siso_step_ref` / `mamba3_siso_fwd_ref` |
| `mamba_ssm/ops/tilelang/mamba3/mamba3_mimo.py`, `mamba3_mimo_fwd.py` | MIMO prefill: autograd wrapper (final angle/k/v states) and the TileLang forward kernel (rank folding, rotation pairing, bf16 operands) |
| `tests/ops/tilelang/test_mamba3_mimo.py` | Upstream MIMO kernel tests and PyTorch references |
