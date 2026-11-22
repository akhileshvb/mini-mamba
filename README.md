# mini-mamba

Mamba-3 (`state-spaces/mamba3-siso-187m`) ported to MLX on Apple silicon, verified
against the official CUDA implementation.

## Setup

```bash
uv venv .venv --python 3.13          # or: python3 -m venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/hf download state-spaces/mamba3-siso-187m --local-dir weights/siso-187m
.venv/bin/python -m mamba3.convert                # -> weights/siso-187m-mlx
# real text + tokenizer for eval/angle_drift.py (gitignored, under data/)
.venv/bin/hf download Salesforce/wikitext --repo-type dataset --include "wikitext-103-raw-v1/test-*" --local-dir data/wikitext
.venv/bin/hf download unsloth/Meta-Llama-3.1-8B tokenizer.json tokenizer_config.json special_tokens_map.json --local-dir data/tokenizer-llama31
.venv/bin/python scripts/inspect_checkpoint.py   # print keys/shapes, cross-check modules.txt
```

Golden files are stored with Git LFS (`brew install git-lfs && git lfs install`).

## Layout

- `mamba3/reference_torch.py` — slow, explicit, fp32, token-by-token PyTorch CPU reference.
- `mamba3/model.py` — the MLX port: `step` (decode), `forward_loop` / `forward_chunked` (prefill),
  `Precision` (`fp32`; `native_bf16` / `native_fp16` = weights and Linears natively in low
  precision, states fp32; `cuda_bf16` = fp32 with CUDA's bf16 rounding emulated; optional
  `wrap_angles`), `QuantConfig` fake-quant hook points (weights, in_proj slices, `angle_inc`, state writes). Weights via
  `python -m mamba3.convert` → `weights/siso-187m-mlx/`.
- `eval/bench.py` (latency, memory, weight bytes; baseline `native_bf16`) and `eval/angle_drift.py`
  (`drift`: fp32 vs bf16 angle drift; `offset` / `quant` / `timescale`: does only relative angle error
  matter?) → `results/`.
- Tests: `pytest tests/` — `test_reference_torch.py` and `test_mlx.py` share the golden checks in
  `tests/_golden_suite.py`.
- `third_party/mamba_ref/` — verbatim copies of the upstream `mamba_ssm` sources we port from.
- `docs/mamba3_math.md` — the per-token update, with line citations into those copies.
- `tests/golden/siso-187m/` — reference outputs from the official CUDA code.

## Golden reference files

`tests/golden/siso-187m/` was produced on a CUDA GPU by running the official
`mamba_ssm` implementation with bf16 weights and dumping intermediate tensors
(as fp32, except `decode.npz:*_logits` which are fp16).

Pins (fill in):

| | |
|---|---|
| GPU | NVIDIA L4 (from `meta.json`) |
| torch | 2.14.1+cu130 (from `meta.json`) |
| `mamba_ssm` commit | TODO |
| HF model revision | TODO (local download was `6792c27c00f3bb41506db1066dcd1c51bb0f4b02`) |
| dump script | TODO |
| seeds for `forward_len*` | TODO |
| text prompt (`layers_text`) | TODO |

Files:

- `meta.json` — model config, GPU, torch version. `modules.txt` — `named_modules()` names and types.
- `layers_text.npz` — 27-token English prompt. Forward hooks dump module inputs/outputs; keys are
  module paths with `.`→`__`, suffixed `__in0` / `__out0` / `__out1`.
- `forward_len{128,1024,2048,4096}.npz` — seeded random token ids: `input_ids`, `final_hidden`
  (input to `lm_head`), `nll` (per-position next-token NLL), `argmax`, `logits_last32`.
  4096 deliberately exceeds the 2048 training context.
- `decode.npz` — 32-token prompt then 64 greedy single-token steps with the CuTe step kernel
  (`decode_mode="step"`). `step_logits[s]` predicts position 32+s; `parallel_logits` are the same
  positions from one full forward. `prefill__L{i}_{angle,ssm,k,v}` are states after the prompt,
  `step{sss}__L{i}_*` are states after consuming `all_ids[32+s]`. **Not in git** (592 MB; hosted on HF).
- `decode_trimmed.npz` — what the tests use: `decode.npz` with step states kept only at steps
  0, 1, 15, 63 (listed in `kept_steps`); everything else unchanged. 78 MB.
  Regenerate with `python scripts/trim_decode_golden.py`.

## Known upstream issues

Found while reading `mamba_ssm` at the vendored commit (`third_party/mamba_ref/COMMIT`):

- **`Mamba3.forward` → `step()` shape bug.** In decode (`seqlen_offset > 0`), `forward` passes
  `u` of shape `(B, 1, D)` straight to `step()`, which expects `(B, D)`
  (`modules/mamba3.py:171-172` vs the docstring at `:323`), so decoding through
  `MambaLMHeadModel` with `inference_params` breaks unless `step()` is called directly or patched.
- **Dead dtype conversion in `load_state_dict_hf`.** It `return`s the `torch.load` result before
  the `dtype` conversion and device move below it (`utils/hf.py:18-22`). Harmless in practice
  because `load_state_dict` copies into already-typed parameters.

## Source vs. assumptions

What the upstream source says, where it differed from what we first assumed
(details and line citations in [`docs/mamba3_math.md`](docs/mamba3_math.md)):

- **k/v decode states are bf16 in CUDA**, not fp32: allocated in the model dtype
  (`modules/mamba3.py:469-480`). Only `angle` and `ssm` states are fp32. The golden k/v values are
  exactly bf16-representable.
- **`dt_bias`, `B_bias`, `C_bias`, `D` are fp32 at runtime** even under
  `from_pretrained(dtype=bf16)`: they are constructed as fp32 (`modules/mamba3.py:111-122, 140`) and
  `load_state_dict` preserves the parameter dtype. Hence `softplus(dd_dt + dt_bias)` runs in fp32.
- **B/C biases are per head**, shape `(nheads, rank, d_state) = (24, 1, 128)`, not per group, so the
  decode `k` state is per head.
- **Angle wrapping differs by path.** The prefill kernel wraps the cumulative angle mod 2π
  (`ops/triton/mamba3/angle_dt.py:108,117`); the decode rotary kernel never wraps
  (`ops/triton/mamba3/mamba3_mimo_rotary_step.py:76-80`). Golden prefill angles are in [0, 2π); step
  angles reach ~±219 rad by step 63. Compare angles circularly.
- **trap sigmoid placement.** `step()` applies `sigmoid(trap)` in bf16 in `_preprocess`
  (`modules/mamba3.py:285`); `forward()` passes the raw value and the chunked kernel applies the
  sigmoid in fp32 (`ops/triton/mamba3/mamba3_siso_fwd.py:297-302`).
- **Angle drift vs CUDA is expected.** CUDA rounds `in_proj` outputs (incl. `dd_dt`, `angles`) to
  bf16; the decode angle state is an undamped integrator, so fp32-vs-CUDA angle error grows ~linearly
  with tokens (see `eval/angle_drift.py`).
