# mini-mamba

Mamba-3 (`state-spaces/mamba3-siso-187m` and `state-spaces/mamba3-mimo-187m`) ported to MLX on
Apple silicon, verified against the official CUDA implementation. SISO is the rank-1 case of the
same code.

## Setup

```bash
uv venv .venv --python 3.13          # or: python3 -m venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/hf download state-spaces/mamba3-siso-187m --local-dir weights/siso-187m
.venv/bin/python -m mamba3.convert                # -> weights/siso-187m-mlx
.venv/bin/hf download state-spaces/mamba3-mimo-187m --local-dir weights/mimo-187m
.venv/bin/python -m mamba3.convert --src weights/mimo-187m --dst weights/mimo-187m-mlx
# real text + tokenizer for eval/angle_drift.py (gitignored, under data/)
.venv/bin/hf download Salesforce/wikitext --repo-type dataset --include "wikitext-103-raw-v1/test-*" --local-dir data/wikitext
# calibration text for eval/wquant.py (GPTQ, bias correction)
.venv/bin/hf download Salesforce/wikitext --repo-type dataset --include "wikitext-103-raw-v1/train-00000-*" --local-dir data/wikitext
.venv/bin/hf download unsloth/Meta-Llama-3.1-8B tokenizer.json tokenizer_config.json special_tokens_map.json --local-dir data/tokenizer-llama31
.venv/bin/python scripts/inspect_checkpoint.py   # print keys/shapes, cross-check modules.txt
```

Golden files are stored with Git LFS (`brew install git-lfs && git lfs install`).

## Layout

- `mamba3/reference_torch.py` — slow, explicit, fp32, token-by-token PyTorch CPU reference.
- `mamba3/model.py` — the MLX port: `step` (decode), `forward_loop` / `forward_chunked` (prefill),
  `Precision` (`fp32`; `native_bf16` / `native_fp16` = weights and Linears natively in low
  precision, states fp32; `cuda_bf16` = fp32 with CUDA's bf16 rounding emulated; optional
  `wrap_angles`), `QuantConfig` fake-quant hook points (weights, Linear inputs, in_proj slices, `angle_inc`,
  state writes), `quantize_params` (real mx.quantize weights, optionally untied lm_head), per-layer MIMO
  ranks (`Config.layer_ranks`), optional per-head x rotation (`M.x_rotation`). Weights via
  `python -m mamba3.convert` → `weights/siso-187m-mlx/`.
- `eval/bench.py` (latency, memory, weight bytes, decode FLOPs; `--models siso-187m mimo-187m`; baseline `native_bf16`) and `eval/angle_drift.py`
  (`drift`: fp32 vs bf16 angle drift; `offset` / `quant` / `timescale`: does only relative angle error
  matter?) → `results/`.
- `eval/common.py` — shared by the studies: WikiText-103 windows, per-position NLL/KL, fake quantizers
  (incl. error feedback), and `QUANT_PREC` (fp32 + `wrap_angles`), the policy of every quantization
  experiment. `eval/quant_study.py` (`ef`: activation-slice RTN/floor/error-feedback table;
  `weights`: in_proj angle/dd_dt weight rows; `state`: ssm/angle state on write),
  `eval/rank_study.py` (MIMO rank contributions and one-rank ablations), `eval/quality.py`
  (`ppl`: WikiText-103 perplexity and perplexity vs position; `zeroshot`: lm-eval-harness tasks via
  an MLX wrapper; `eval/paper_compare.py` vs the paper's Table 3), `eval/wquant.py` (deployable g64
  weight quant: granularity, per-module, per-slice allocation + GPTQ + bias correction, Hadamard
  rotations), `eval/draft_bench.py` (real-quantized embedding / lm_head drafts; speculative-decoding
  cost model), `eval/rank_prune.py` (MIMO rank pruning without retraining), `eval/phase3_bench.py`.
  Decode can be compiled: `M.compile_step`.
- Tests: `pytest tests/` — `test_reference_torch.py` and `test_mlx.py` share the golden checks in
  `tests/_golden_suite.py`; `test_reference_torch_mimo.py` / `test_mlx_mimo.py` re-run the same
  tests on MIMO (only the `spec` fixture changes; what MIMO changes and why is in the suite docstring).
- `third_party/mamba_ref/` — verbatim copies of the upstream `mamba_ssm` sources we port from.
- `docs/mamba3_math.md` — the per-token update, with line citations into those copies.
- `tests/golden/{siso,mimo}-187m/` — reference outputs from the official CUDA code.

## Golden reference files

`tests/golden/siso-187m/` was produced on a CUDA GPU by running the official
`mamba_ssm` implementation with bf16 weights and dumping intermediate tensors
(as fp32, except `decode.npz:*_logits` which are fp16).

Pins (fill in the TODOs):

| | SISO (`siso-187m`) | MIMO (`mimo-187m`) |
|---|---|---|
| GPU | NVIDIA L4 (`meta.json`) | NVIDIA L4 (`meta.json`) |
| torch | 2.14.1+cu130 (`meta.json`) | 2.14.1+cu130 (`meta.json`) |
| `mamba_ssm` | TODO commit | from source, TODO commit |
| `apache-tvm-ffi` | 0.1.11 | **0.1.9** (TileLang 0.1.8's JIT for the MIMO kernel fails on ≥ 0.1.10 with `'_NestedLoopCheckVisitor' object has no attribute '_inst'`) |
| `tilelang` | — (no TileLang JIT on the SISO path, so tvm-ffi does not affect SISO math) | 0.1.8 |
| `nvidia-cutlass-dsl` | TODO | 4.8.1 |
| `quack-kernels` | TODO | installed (TODO version) |
| HF model revision (our download; the dump should match) | `6792c27c00f3bb41506db1066dcd1c51bb0f4b02` (TODO: confirm the dump used it) | `8fd6e9eb7b795f2e15d7f6353251d0137980c43e` (TODO: confirm the dump used it) |
| dump script | TODO | same script, TODO commit |
| seeds for `forward_len*` | TODO | TODO |
| text prompt (`layers_text`) | TODO | same prompt (27 tokens) |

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

`tests/golden/mimo-187m/` (same dump script; 120 MB unzipped, 179 MB with `decode_trimmed.npz`;
the tests read 111 MB) differs in `decode.npz` only:

- `decode_mode="prefill_snapshots"`: there is **no CUDA step-kernel run** (see known issues). The
  decode tokens are a fixed sequence, `all_ids` = the first 96 of the seeded `forward_len128` ids
  (checked), not greedy. "Step" states are separate CUDA prefills of lengths 33, 34, 48, 96
  (`step000/001/015/063`, listed in `save_steps`); `prefill__*` is the length-32 prefill.
  `step_logits` is identical to `parallel_logits` by construction (asserted, then dropped).
- `decode_trimmed.npz`: `decode.npz` minus `step_logits`, plus `kept_steps = save_steps`
  (`python scripts/trim_decode_golden.py tests/golden/mimo-187m`). `decode.npz` is not in git.

### Golden data notes (MIMO)

Measured with the fp32 torch reference (`python scripts/mimo_golden_consistency.py`):

- **The length-32 snapshot (`prefill__*` in `decode.npz`) is unreliable; do not anchor to it.**
  Reproduce with `python scripts/mimo_golden_consistency.py`. `step()` from the golden length-32
  state on `all_ids[32]` gives a one-token angle error 3-11x the error of the same step from the
  length-33 state on `all_ids[33]` (layer 9: 3.4e-3 vs 3.0e-4 rad); layers 0-3 agree. The error
  relative to the golden span shrinks ~1/n with span length (layer 9: 3.9e-2, 2.1e-2, 1.3e-3, 7e-4
  for 1, 2, 16, 64 tokens), so it is a fixed offset of that run, not a per-token increment error
  (SISO, whose golden steps come from one run, is flat at ~2e-3). Likely the per-length TileLang
  recompilation. **The CUDA anchor for MIMO decode is the cross step from the length-33 state**
  (one `step()` on `all_ids[33]` vs the length-34 snapshot), asserted in full; the cross step from
  the length-32 state is reported as info only.
- No second CUDA path exists in this set: the 96- and 128-token forwards agree to fp16 storage
  precision (relRMS 9e-5 on the overlapping logits), so the noise floor EPS is borrowed from SISO.

### Tolerance decisions (both models; details in `tests/_golden_suite.py`)

- **Logits on random tokens** use the random-token floor: the max over the SISO random-id golden
  files within the 2048 training context (`forward_len{128,1024,2048}`, `logits_last32`) of
  relRMS(torch fp32 reference, golden) = 3.28e-2 (len128; 2.4e-2 at 1024 and 2048). EPS (2.09e-2)
  was measured on SISO's greedy decode, whose logits are larger and more peaked. Used for MIMO's
  decode logits (fixed random ids). Max-abs on random tokens is reported, not asserted (heavy
  tails: MIMO's decode 0.72 vs EPS_ABS 0.31); instead mean KL(golden || ours) and top-1 agreement
  are asserted against the SISO reference's worst values on the same random-token files
  (KL 6.0e-4, top-1 0.969). MIMO passes top-1 (0.984) and exceeds the KL threshold (9.8e-4),
  which matches MIMO's own reference-vs-golden KL on its random-token files (6.9-9.6e-4): a
  visible non-strict xfail (`test_05e`, MIMO torch) pending a decision.
- **Per-position checks are aggregated.** Each state check over positions (prefill + kept steps,
  or several cross steps) asserts, per layer, sqrt(Σ‖err‖² / Σ‖ref‖²) over its positions against
  its tier; the worst single position is an info row. Same in `tests/test_native_precision.py`.


## Known upstream issues

Found while reading `mamba_ssm` at the vendored commit (`third_party/mamba_ref/COMMIT`):

- **No CUDA step-kernel reference for MIMO.** The CuTe step kernel (`mamba3_step_fn`) needs
  `nvidia-cutlass-dsl` ≥ 4.7, which needs an `apache-tvm-ffi` newer than TileLang 0.1.8 accepts
  (the MIMO prefill kernel's JIT breaks on tvm-ffi ≥ 0.1.10), and cutlass-dsl ≤ 4.6.3 does not
  provide the Mamba-3 step function. So MIMO decode can only be anchored to CUDA through prefill
  snapshots (one `step()` from a golden prefill state vs the next golden prefill state).
- **TileLang JIT-recompiles the MIMO kernel for every sequence length**, and crashed with
  `CUDA_ERROR_ILLEGAL_ADDRESS` after several lengths in one session. Treat MIMO golden snapshots
  from different lengths as separate runs (see the golden data notes).
- **The upstream MIMO PyTorch reference rotates the wrong pairs.** `mamba3_MIMO_step_ref`
  (`tests/ops/tilelang/test_mamba3_mimo.py:368-379`) rotates interleaved pairs `(2i, 2i+1)`; both
  MIMO kernels pair `i` with `N/2 + i` (`modules/mamba3.py:360-368`,
  `ops/tilelang/mamba3/mamba3_mimo_fwd.py:266-295`). The golden data settles it: halves give text
  logits relRMS 9.4e-3 vs golden, interleaved pairs 3.1e-1. Our reference follows the kernels.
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
