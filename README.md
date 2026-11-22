# mini-mamba

Mamba-3 (`state-spaces/mamba3-siso-187m`) ported to MLX on Apple silicon, verified
against the official CUDA implementation.

## Setup

```bash
uv venv .venv --python 3.13          # or: python3 -m venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/hf download state-spaces/mamba3-siso-187m --local-dir weights/siso-187m
.venv/bin/python scripts/inspect_checkpoint.py   # print keys/shapes, cross-check modules.txt
```

Golden files are stored with Git LFS (`brew install git-lfs && git lfs install`).

## Layout

- `mamba3/reference_torch.py` — slow, explicit, fp32, token-by-token PyTorch CPU reference.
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
  `step{sss}__L{i}_*` are states after consuming `all_ids[32+s]`.
