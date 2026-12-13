# mini-mamba

Mamba-3 SISO and MIMO 187M (`state-spaces/mamba3-{siso,mimo}-187m`) in MLX, checked against the
official CUDA implementation and a PyTorch reference.

## Setup

```bash
uv venv .venv --python 3.13
uv pip install --python .venv/bin/python -r requirements.txt
for m in siso-187m mimo-187m; do
  .venv/bin/hf download state-spaces/mamba3-$m --local-dir weights/$m
  .venv/bin/python -m mamba3.convert --src weights/$m --dst weights/$m-mlx
done
# eval data (WikiText-103 test + first train shard, Llama-3.1 tokenizer)
.venv/bin/hf download Salesforce/wikitext --repo-type dataset --include "wikitext-103-raw-v1/test-*" --include "wikitext-103-raw-v1/train-00000-*" --local-dir data/wikitext
.venv/bin/hf download unsloth/Meta-Llama-3.1-8B tokenizer.json tokenizer_config.json special_tokens_map.json --local-dir data/tokenizer-llama31
# optional: the mlx-lm community port (ml-explore/mlx-lm#1021) as the eval.kernels baseline
uv pip install --python .venv/bin/python "mlx-lm @ git+https://github.com/ml-explore/mlx-lm.git@refs/pull/1021/head"
```

On Linux with an NVIDIA GPU, install `mlx[cuda13]==0.32.4` instead of `mlx` (the CUDA 12 build fails to compile
against torch's CUDA 13 headers). `mamba3/__init__.py` turns off TF32 so fp32 matmuls stay fp32. Timings in
`results/` are from Apple silicon.

Golden files (CUDA dump, not in git) go in `tests/golden/siso-187m/` and `tests/golden/mimo-187m/`:
`meta.json`, `modules.txt`, `layers_text.npz`, `forward_len{128,1024,2048,4096}.npz`, `decode.npz`.
Then run `python scripts/trim_golden.py tests/golden/<model>` to write `decode_trimmed.npz`, the file
the tests read.

## Tests

```bash
.venv/bin/python -m pytest tests -q      # ~6 min; tests whose weights or golden files are missing are skipped
```

| file | what |
|---|---|
| `tests/test_reference_golden.py` | torch reference vs CUDA golden (suite in `tests/_golden_suite.py`, tolerances derived there) |
| `tests/test_mlx_parity.py` | MLX vs golden (CUDA_BF16), vs torch fp32/fp64, chunked vs loop, quant hooks |
| `tests/test_precision.py` | native bf16/fp16 and wrapped angles vs fp32/fp64 |
| `tests/test_studies.py` | smoke tests: g64 packing, GPTQ, rotations, real kernels, rank budget |
| `tests/test_speculative.py` | speculative decoding: rebuilt states vs forward, draft state basis, output = greedy; multi-token decode kernel = decode kernel looped (bit-exact), hybrid decoder = greedy |
| `tests/test_kernels.py` | fused Metal kernels vs the op-by-op path (decode step, chunk scans, rank-truncated, x Hadamard, W4 deploy weights, fallbacks, pipelined generation) |

## Results

Each file in `results/` comes from one command (`python -m <module> <args>`). A command marked ← needs
the results of the command it points to.

| command | writes |
|---|---|
| `eval.bench` | `bench.json` (add `--precisions native_bf16 native_bf16_kernels` for the kernel path) |
| `eval.quality ppl` | `quality_ppl.json`, `quality_ppl_bins.csv`, `quality_ppl_position.png` |
| `eval.quality zeroshot` | `quality_zeroshot_{siso,mimo}-187m_native_bf16.json` |
| `eval.quality compare` ← zeroshot | `quality_zeroshot_vs_paper.{json,csv}` |
| `eval.angles drift` | `angle_drift.{csv,png}` |
| `eval.angles offset` | `angle_offset.{json,png}` |
| `eval.angles quant` | `angle_quant.{json,png}` |
| `eval.angles timescale` | `angle_timescale.{json,csv,png}` |
| `eval.quant_study ef` | `quant_ef.{json,csv}` |
| `eval.quant_study loo` | `quant_loo.{json,csv}` |
| `eval.quant_study weights` | `quant_weights_4096.{json,csv,png}`, `quant_weights_4096_curves.csv` |
| `eval.quant_study weights --long` | `quant_weights_8192.*` |
| `eval.quant_study state` | `quant_state.{json,csv,png}`, `quant_state_curves.csv` |
| `eval.quant_study state_rounding` | `quant_state_rounding.{json,csv,png}`, `quant_state_rounding_curves.csv` |
| `eval.quant_study granularity` | `wquant_granularity.{json,csv}`, `wquant_granularity_curves.csv` |
| `eval.quant_study modules` | `wquant_modules.{json,csv}` |
| `eval.quant_study method` | `wquant_method.{json,csv,png}`, `wquant_method_{alloc,curves}.csv` |
| `eval.quant_study method_exact` ← method | `wquant_method_exact.{json,csv}`, `wquant_method_exact_alloc.csv` |
| `eval.quant_study hadamard` ← method | `wquant_hadamard.{json,csv}`, `wquant_hadamard_equivalence.csv` |
| `eval.quant_study deploy_table` | `deploy_table.{json,csv}`, `deploy_table_curves.csv` |
| `eval.quant_study deploy_pipeline` ← deploy_table | `deploy_pipeline.{json,csv}` |
| `eval.quant_study deploy_zeroshot` ← deploy_table | `quality_zeroshot_{siso,mimo}-187m_W{4,3}-deploy.json` |
| `eval.quant_study deploy_save --models siso-187m mimo-187m` ← deploy_table | `deploy_save.{json,csv}`; W4 deploy weights in `weights/<model>-W4-deploy/` |
| `eval.quant_study deploy_save --models mimo-1.5b siso-1.5b --lean --out results/1.5b` ← deploy_table | `1.5b/deploy_save.{json,csv}` (lean build: fp32 Hessians, no fake-quant copy; fits 24 GB) |
| `eval.stack` ← deploy_save | `stack.{json,csv,png}`: every method alone and combined, decode / prefill / memory / ppl |
| `eval.stack --models mimo-1.5b siso-1.5b --out results/1.5b` ← deploy_save | `1.5b/stack.{json,csv,png}` |
| `eval.rank contrib` | `rank_contrib.{json,csv,png}`, `rank_contrib_layer.csv` |
| `eval.rank prune` ← contrib | `rank_prune.{json,csv,png}` |
| `eval.spec_decode heads` | `draft_heads.{json,csv}` |
| `eval.spec_decode spec` | `spec_decode.{json,csv}` |
| `eval.spec_decode context` | `spec_context.{json,csv,png}` |
| `eval.kernels baseline` | `kernels_baseline.{json,csv}` (vs mlx-lm PR #1021 if installed; `--no-pr` to skip) |
| `eval.kernels breakdown` | `kernels_breakdown.{json,csv,png}` |
| `eval.kernels deploy` ← deploy_table | `kernels_deploy.{json,csv}` |
| `eval.state_decay sens --models mimo-187m --layers 0 1 2 3 4 --heads-per-layer 24` | `state_decay_sens.csv` (per-head 4-bit KL vs decay, layers 0–4; parsed from the stopped run's `state_decay_partial.log`) |
| `eval.state_decay alloc` (`--rounding stochastic`, `--group row`, `--coefs`, `--int4-frac` variants) | `state_decay_alloc{,_sr}{,_row,_coef,_classes}.{json,csv}`, `state_decay_gain_<model>.npy` |
| `eval.state_decay kernel --windows 4 --len 4096` | `state_decay_kernel.{json,csv}` (real quantized-state kernel, `mamba3/qstate.py`) |
| `eval.state_decay kernel --models siso-1.5b --windows 2 --len 4096 --kernel-prec bf16 --suffix _1.5b_siso` (same for `mimo`) | `state_decay_kernel_1.5b_{siso,mimo}.{json,csv}` (one model per process: memory) |
| `eval.state_decay throughput` | `state_decay_throughput.json` (187M) |
| `eval.state_decay throughput --models siso-1.5b mimo-1.5b --batches 1 16 32 --suffix _1.5b` | `state_decay_throughput_1.5b.{json,csv}` (SISO B ≤ 32, MIMO B ≤ 16: larger batches did not fit next to other apps on a 24 GB laptop) |
| `eval.state_decay stability --windows 2` (1.5B: `--models siso-1.5b mimo-1.5b --windows 1 --load-prec bf16 --suffix _1.5b`) | `state_decay_stability{,_1.5b}.{json,csv}` |
| `scripts/poster_figures.py` ← the above | `poster/*.{png,pdf}` |
| `scripts/poster_deck_figures.py` ← stack | `poster/{results,analysis}_*.png` (poster deck; `scripts/poster_fill.py` fills `tinyml_poster.pptx`) |
| `eval.kernels baseline --models siso-1.5b mimo-1.5b --out results/1.5b` | `1.5b/kernels_baseline.{json,csv}` |
| `eval.kernels breakdown --models siso-1.5b mimo-1.5b --out results/1.5b` | `1.5b/kernels_breakdown.{json,csv,png}` |
| `eval.spec_decode spec --models siso-1.5b mimo-1.5b --prec native_bf16 --drafts rtn --out results/1.5b/native_bf16` | `1.5b/native_bf16/spec_decode.{json,csv}` (op-by-op path) |
| `eval.spec_decode spec --models siso-1.5b mimo-1.5b --prec native_bf16_kernels --drafts rtn --out results/1.5b/v2` | `1.5b/v2/spec_decode.{json,csv}` (fused kernels incl. the verify pass; `1.5b/spec_decode.*` is the same run before the fused verify) |
| `eval.spec_hybrid --models siso-1.5b mimo-1.5b --out results/1.5b/hybrid` ← kernels baseline | `1.5b/hybrid/spec_hybrid.{json,csv}` |
| `eval.spec_fast --out results/1.5b/fast_v4` | `1.5b/fast_v4/spec_fast.{json,csv}` (W4 target, certified head; held-out prompts and WikiText) |
| `eval.state_checkpoint --models siso-1.5b siso-187m` | `state_checkpoint/<model>.{json,csv}` (compressed state checkpoints) |
| `eval.compose --models siso-1.5b siso-187m` | `compose/<model>.{json,csv}` (cached documents appended without a forward pass) |

Model code: `mamba3/model.py` (MLX), `mamba3/reference_torch.py`, `mamba3/quant.py` (quantizers,
GPTQ, Hadamard, real-kernel export), `mamba3/convert.py`, `mamba3/kernels.py` (fused Metal kernels:
decode step, q/k rotation, chunk scan; on with `Precision.kernels`, e.g. `M.NATIVE_BF16_K`),
`mamba3/generate.py` (greedy generation, pipelined decode), `mamba3/speculative.py` (greedy
self-speculative decoding; `HybridSpecDecoder`: 187M draft + n-gram prompt lookup),
`mamba3/multistep.py` (T decode steps in one fused kernel: the speculative verify pass),
`mamba3/certified.py` (exact greedy argmax from a quantized lm_head), `mamba3/statecodec.py`
(compressed checkpoints of the recurrent state), `mamba3/compose.py` (append a cached document to a
context without a forward pass). Live demo: `demo/`. Math with line citations into the
vendored upstream sources (`third_party/mamba_ref/`): `docs/mamba3_math.md`.

## Live demo

```bash
python -m demo          # loads the models (~10 s) and opens http://127.0.0.1:8765
```

The page runs the same prompt through two versions of siso-1.5b and shows both outputs side by side
at their real speeds:

- **Naive baseline:** fp32 weights, every operation run one at a time in MLX (no custom kernels,
  no compilation, no quantization), the prompt read one token at a time, one token per forward pass.
- **Optimized:** fused Metal kernels and the chunked prefill scan, a 4-bit GPTQ + Hadamard target,
  the certified exact-argmax lm_head, and hybrid speculative decoding (187M draft + n-gram lookup +
  one fused multi-token verify pass).

Both decode greedily, so the texts differ only through the 4-bit weights. Each run ends with the
speedup and how the naive fp32 model scores both outputs (perplexity). **Generate** takes any text;
**Long document** reads a sample article, a `.txt` file or pasted text once, keeps the 1.5B's state
as a ~2 MB compressed checkpoint (`mamba3/statecodec.py`; 51.7 MB in memory), and answers each
question from that checkpoint; both sides read documents in chunks (the naive side with the same scan
op by op in fp32). On an M4 Pro: ~30 tok/s naive vs ~180-250 tok/s optimized (6-8x). Against the tuned
bf16 fused-kernel baseline, itself 2.26x faster than the naive side, that is ~3-3.5x; the page shows both.

Needs `weights/siso-1.5b-mlx` (with `certified_U32.npy`), `weights/siso-1.5b-w4` (`scripts/build_w4.py`,
calibrated on `scripts/gen_draft_data.py` output), `weights/siso-187m-mlx`, the tokenizer, and about
10 GB of free memory. The two runs share one GPU, so they run one after the other; the page replays the
optimized run on the naive run's clock. Sample articles in `demo/samples/` are from WikiText-103
(Wikipedia, CC BY-SA).

## Fast 1.5B decoding

Batch-1 greedy decoding of siso-1.5b on an M4 Pro (`results/1.5b/hybrid/spec_hybrid.csv`, 16 WikiText-103
prompts x 128 tokens; mlx-lm = the mlx-lm Mamba-3 port, pipelined, from `results/1.5b/kernels_baseline.csv`):

| decoder | ms/token | tok/s | vs mlx-lm | vs fused greedy | vs fp32 out of the box |
|---|---|---|---|---|---|
| mlx-lm PR #1021 | 16.58 | 60 | 1.00x | | 1.86x |
| fused-kernel greedy | 13.73 | 73 | 1.21x | 1.00x | 2.26x |
| + 187M W8 draft (k = 3, own state) | 6.91 | 145 | 2.40x | 1.99x | 4.50x |
| + n-gram prompt lookup | 4.75 | 211 | 3.49x | 2.89x | 6.53x |
| + W8 target (KL 0.005 vs bf16) | 4.27 | 234 | 3.88x | 3.21x | 7.25x |

mimo-1.5b: 2.05x (bf16) and 2.53x (W8 target) over its fused greedy (4.67x and 5.77x over fp32 out of
the box); its greedy text repeats less, so
n-gram lookup finds fewer drafts. The n-gram gain depends on the text: it copies spans that already
occurred (repetition, quotes, code, lists), so it is large where greedy decoding loops and small on
novel text; the 187M-draft row is the gain on text with no repeats.

How: (1) the 187M model of the same family shares the 1.5B's tokenizer and is 8x cheaper per step (1.7 ms
at W8), so it drafts while keeping its own recurrent state; (2) prompt lookup proposes the continuation of
the most recent earlier occurrence of the last >= 3 tokens at no model cost; (3) the verify pass runs the
k + 1 tokens through `mamba3/multistep.py`: Linear layers on all rows at once (bf16 matmuls cost the same
for 1 to 9 rows) and the mixer as the decode-step kernel with a loop over the tokens inside it, the state
in registers and rounded to its storage dtypes between tokens as the cache stores it. That makes the
verify arithmetic the decode step's (bit-exact on the same in_proj rows), so the verified text equals
greedy decoding's far more often in bf16 (identical outputs 2/16 -> 9/16 siso, 6/16 -> 13/16 mimo vs the
chunked verify). Rollback after a rejection reruns only that kernel over the accepted rows. Both
decoders settle bf16 logit near-ties in fp32 on the top 4 candidates (`multistep.refined_argmax`).
Where outputs still differ, the first difference is a near-tie of the top-2 logits (measured: gap 0 or
one bf16 ulp) from 1-row vs T-row matmul rounding; in fp32 the hybrid decoder's output is exactly
greedy's (`tests/test_speculative.py`).

## Speedups against both baselines

Every speed result is measured against a strong baseline: native bf16 with the fused Metal kernels, a
compiled, pipelined decode step and the chunked-scan prefill. `eval/naive_baseline.py` adds the
baseline you get by loading the checkpoint and running it with no project code: fp32 weights, the
reference MLX model one operation at a time, one token per forward pass (the demo's naive side). Both
are measured in the same run on the same inputs, and each existing speedup is multiplied by their ratio
(`results/1.5b/naive_baseline/`, every row in `speedups_both_baselines.csv`).

Measured ratios, fp32 out of the box vs bf16 fused (M4 Pro, batch 1):

| | decode (128 tokens) | prefill 512 | prefill 2048 | prefill 8192 |
|---|---|---|---|---|
| siso-1.5b | 30.8 vs 13.6 ms/token (2.26x) | 332 vs 219 ms (1.52x) | 1353 vs 841 ms (1.61x) | 5414 vs 3460 ms (1.56x) |
| mimo-1.5b | 31.7 vs 13.9 ms/token (2.28x) | 707 vs 281 ms (2.52x) | 3406 vs 1146 ms (2.97x) | 18004 vs 4644 ms (3.88x) |

Headline speedups, both ways:

| result | siso-1.5b vs bf16 / vs fp32 | mimo-1.5b vs bf16 / vs fp32 |
|---|---|---|
| hybrid W4 + cert decoding, held-out prompts (`results/1.5b/fast_v4`, `fast_v4_mimo`) | 3.54x / 8.02x | 2.76x / 6.33x |
| hybrid W4 + cert decoding, WikiText | 3.78x / 8.53x | 2.86x / 6.53x |
| append 16 cached documents vs reading them (`results/compose`) | 70x / 109x | 87x / 339x |
| same, from packed (codec) segments | 3.6x / 5.6x | 3.8x / 14.9x |
| restore an 8192-token context from its checkpoint vs prefill (`results/state_checkpoint`) | 47x / 73x | 51x / 200x |

Lead with the bf16 column: it is the fair comparison. The fp32 column shows the total gain over an
out-of-the-box implementation. MIMO's fp32 prefill is slow op by op (the rank-4 updates), so its fp32
prefill numbers are large; its 8192-token fp32 prefill (read in 2048-token pieces) ran 30% slower per
token than at 2048, which may include memory pressure.

## CUDA golden dump environment

| | SISO | MIMO |
|---|---|---|
| GPU | NVIDIA L4 | NVIDIA L4 |
| torch | 2.14.1+cu130 | 2.14.1+cu130 |
| `mamba_ssm` | TODO commit | from source, TODO commit |
| `apache-tvm-ffi` | 0.1.11 | 0.1.9 (TileLang 0.1.8's MIMO JIT fails on >= 0.1.10) |
| `tilelang` | not used | 0.1.8 |
| `nvidia-cutlass-dsl` | TODO | 4.8.1 |
| `quack-kernels` | TODO | installed, TODO version |
| HF revision | `6792c27c00f3bb41506db1066dcd1c51bb0f4b02` | `8fd6e9eb7b795f2e15d7f6353251d0137980c43e` |
| dump script | not in this repo (TODO) | same |

MIMO `decode.npz` has no step-kernel run: its "step" states are separate CUDA prefills of
lengths 33, 34, 48 and 96 over fixed random ids (see `tests/_golden_suite.py`).

## Known upstream issues

In `mamba_ssm` at the vendored commit (`third_party/mamba_ref/COMMIT`), plus one in MLX:

- **No CUDA step-kernel reference for MIMO.** The CuTe step kernel needs `nvidia-cutlass-dsl` >= 4.7,
  which needs an `apache-tvm-ffi` newer than TileLang 0.1.8 accepts.
- **TileLang recompiles the MIMO kernel for every sequence length** and crashed with
  `CUDA_ERROR_ILLEGAL_ADDRESS` after several lengths in one session. The golden length-32 MIMO
  snapshot is off by a fixed offset (`scripts/mimo_golden_consistency.py`).
- **The upstream MIMO PyTorch reference rotates the wrong pairs.** `mamba3_MIMO_step_ref`
  (`tests/ops/tilelang/test_mamba3_mimo.py:368-379`) rotates `(2i, 2i+1)`, but both MIMO kernels
  pair `i` with `N/2 + i`. The golden data agrees with the kernels.
- **`Mamba3.forward` → `step()` shape bug.** In decode, `forward` passes `u` of shape `(B, 1, D)` to
  `step()`, which expects `(B, D)` (`modules/mamba3.py:171-172`).
- **Dead dtype conversion in `load_state_dict_hf`.** It returns before the `dtype` conversion
  (`utils/hf.py:18-22`). Harmless, because `load_state_dict` copies into typed parameters.
- **MLX 0.32.4: a 1-token chunked prefill from a cached state hung the Metal GPU** (not reproduced further).
  `M.forward_chunked` routes `L == 1` to the step path.
