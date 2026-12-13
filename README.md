# mini-mamba: compressing Mamba-3 for on-device deployment

Mamba-3 (Lahoti et al., ICLR 2026) ported to [MLX](https://github.com/ml-explore/mlx) and made fast on a
laptop. We take the public SISO and MIMO checkpoints at 187M and 1.5B parameters, check the port against
the official CUDA kernels, and then speed up and shrink decoding on Apple silicon with fused Metal
kernels, low-bit weights, speculative decoding and compressed recurrent states.

A TinyML course project at MIT (Fall 2026) by Tanmay Patel, Akhilesh Balasingam, Aayush Kumar, Minyoung
Hwang and Dishay Mehta.

## Results

All numbers are batch 1 on an M4 Pro (24 GB), from the files in [`results/`](results/). "bf16" is our own
port with its fused kernels, the strong baseline; "fp32" is the checkpoint run with no project code.

|                                                               | siso-1.5b                                                        | mimo-1.5b                                |
| ------------------------------------------------------------- | ---------------------------------------------------------------- | ---------------------------------------- |
| greedy decoding, bf16 kernels                                 | 13.7 ms/token                                                    | 13.9 ms/token                            |
| W4 target + certified head + speculative decoding             | 3.9 ms/token: 3.5x vs bf16, 8.0x vs fp32                         | 5.0 ms/token: 2.8x vs bf16, 6.3x vs fp32 |
| weights, bf16 → W4 GPTQ + Hadamard (WikiText-103 perplexity) | 2990 → 991 MB (11.81 → 12.00)                                  | 3000 → 1000 MB (11.47 → 11.66)         |
| state checkpoint of an 8k-token context                       | 51.7 MB → 2.9 MB, ΔNLL 0.002; restored 47x faster than prefill | 54.0 MB → 4.0 MB, ΔNLL < 0.001; 51x    |
| append 16 cached documents instead of reading them            | 70x faster                                                       | 87x faster                               |

Speculative decoding here is exact: the output is the target model's greedy output (bit-exact in fp32;
in bf16 it can differ only at near-tied logits). Details: [Fast 1.5B decoding](#fast-15b-decoding),
[Speedups against both baselines](#speedups-against-both-baselines).

## Quick start

```bash
git clone https://github.com/akhileshvb/mini-mamba && cd mini-mamba
./reproduce.sh setup     # venv, dependencies, the four checkpoints (~13 GB with the MLX copies), eval data
./reproduce.sh test      # test suite, ~7 min
./reproduce.sh figures   # every figure and the poster, from the committed results
```

Needs Apple silicon and Python 3.13 ([uv](https://docs.astral.sh/uv/) is used if installed). On Linux with an
NVIDIA GPU, MLX runs on CUDA if you install `mlx[cuda13]==0.32.4` instead of `mlx` (the Metal kernels and
timings do not apply there).

## Reproducing the results

```bash
./reproduce.sh experiments            # every experiment, in dependency order (most of a day)
./reproduce.sh experiments fast spec  # only some groups
./reproduce.sh list                   # each group's exact commands
```

Each experiment is one `python -m <module>` command that writes its files into `results/`; the script logs
each group to `logs/<group>.log` and lists failed commands at the end. Groups:

| group              | what it measures                                                                         | writes (in `results/`)                                  |
| ------------------ | ---------------------------------------------------------------------------------------- | --------------------------------------------------------- |
| `quality`        | WikiText-103 perplexity, zero-shot accuracy vs the Mamba-3 paper                         | `quality_*`                                             |
| `angles`         | drift and quantization of the rotary angle state                                         | `angle_*`, `1.5b/angle_*`                             |
| `quant_state`    | quantizing the recurrent state: error feedback, rounding schemes                         | `quant_ef/loo/state*`, `1.5b/quant_state*`            |
| `quant_weights`  | weight quantization: granularity, modules, RTN vs GPTQ, Hadamard                         | `quant_weights_*`, `wquant_*`                         |
| `deploy`         | W4/W3 deploy models on real low-bit kernels; quality and zero-shot                       | `deploy_*`, `1.5b/deploy_save*`                       |
| `rank`           | MIMO rank pruning                                                                        | `rank_*`                                                |
| `kernels`        | fused Metal kernels vs op-by-op vs the mlx-lm port; where decode time goes               | `kernels_*`, `1.5b/kernels_*`                         |
| `stack`          | every method alone and combined: speed, memory, perplexity                               | `stack*`, `1.5b/stack*`                               |
| `spec`           | speculative decoding settings; hybrid 187M-draft + n-gram decoder                        | `draft_heads*`, `1.5b/spec_decode*`, `1.5b/hybrid/` |
| `state_decay`    | decay-aware state precision: per-head sensitivity, allocation, kernel, throughput        | `state_decay_*`, `siso_sens/`                         |
| `checkpoint`     | compressed state checkpoints                                                             | `state_checkpoint/`                                     |
| `compose`        | appending cached documents without a forward pass                                        | `compose/`                                              |
| `fast`           | W4 1.5B targets (calibrated on the model's own samples), certified head, fastest decoder | `1.5b/fast/`, `1.5b/fast_mimo/`                       |
| `naive_baseline` | the fp32 out-of-the-box baseline, and every speedup against both baselines               | `1.5b/naive_baseline/`                                  |

`./reproduce.sh figures` then rebuilds `results/poster/` (`scripts/poster_figures.py`,
`scripts/poster_deck_figures.py`), the filled poster `docs/poster/poster.pptx` (`scripts/poster_fill.py`) and
the paper figures (`python -m paper_figures`, into `paper_figures/figures/`).

Rows that compare against the community mlx-lm Mamba-3 port (ml-explore/mlx-lm#1021) need it installed;
the command is printed at the end of `setup`. Without it those rows are skipped. Timings move with
machine load: close other apps before running speed experiments.

## Repository layout

| path                                                | contents                                                                                  |
| --------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| [`mamba3/`](mamba3/)                               | the model and everything built on it (below)                                              |
| [`eval/`](eval/)                                   | one module per experiment; each writes into `results/`                                  |
| [`scripts/`](scripts/)                             | W4 weight build, calibration data, poster figures, golden-file tools                      |
| [`paper_figures/`](paper_figures/)                 | paper figures from `results/`                                                           |
| [`demo/`](demo/)                                   | live side-by-side demo                                                                    |
| [`tests/`](tests/)                                 | tests against the CUDA golden outputs, PyTorch reference and op-by-op path                |
| [`results/`](results/)                             | every measured number (json/csv) and plot                                                 |
| [`docs/poster/`](docs/poster/)                     | the poster and its template                                                               |
| [`third_party/mamba_ref/`](third_party/mamba_ref/) | verbatim upstream `mamba_ssm` files, read-only, cited by `file:line` in code comments |

`mamba3/`:

| file                   |                                                                                                          |
| ---------------------- | -------------------------------------------------------------------------------------------------------- |
| `model.py`           | MLX model: chunked prefill, decode step, `Precision` policies                                          |
| `reference_torch.py` | PyTorch fp32/fp64 reference                                                                              |
| `convert.py`         | `mamba_ssm` checkpoint → MLX safetensors                                                              |
| `kernels.py`         | fused Metal kernels: decode step, q/k rotation, chunked scan on 8x8 MMA (on with the `*_K` precisions) |
| `generate.py`        | greedy generation with a pipelined decode loop                                                           |
| `quant.py`           | quantizers, GPTQ, Hadamard rotations, export to MLX low-bit kernels                                      |
| `speculative.py`     | self-speculative decoding with state rollback; `HybridSpecDecoder` (187M draft + n-gram lookup)        |
| `multistep.py`       | T decode steps in one kernel: the speculative verify pass                                                |
| `certified.py`       | exact greedy argmax from a quantized lm_head                                                             |
| `qstate.py`          | decode kernel with a per-head quantized recurrent state                                                  |
| `statecodec.py`      | compressed checkpoints of the recurrent state                                                            |
| `compose.py`         | append a cached document to a context without a forward pass                                             |

## Live demo

```bash
./reproduce.sh demo      # loads the models (~10 s) and opens http://127.0.0.1:8765
```

The page runs one prompt through two versions of siso-1.5b and streams both at their real speeds: the
checkpoint as it comes (fp32, MLX one operation at a time, one token per forward pass) and the optimized
decoder (fused kernels, W4 target, certified head, 187M draft + n-gram lookup, one fused verify pass). A
second tab reads a long document once into a ~2 MB state checkpoint and answers questions from it. Needs
the `fast` group's W4 weights (`weights/siso-1.5b-w4`) and about 10 GB of free memory; see
[`demo/README.md`](demo/README.md) for a walkthrough. Here is a video recording of the demo: [https://youtu.be/ynU3OGae12g](https://youtu.be/ynU3OGae12g)

## Fast 1.5B decoding

Batch-1 greedy decoding of siso-1.5b on an M4 Pro (`results/1.5b/hybrid/spec_hybrid.csv`, 16 WikiText-103
prompts x 128 tokens; mlx-lm = the mlx-lm Mamba-3 port, pipelined, from `results/1.5b/kernels_baseline.csv`):

| decoder                            | ms/token | tok/s | vs mlx-lm | vs fused greedy | vs fp32 out of the box |
| ---------------------------------- | -------- | ----- | --------- | --------------- | ---------------------- |
| mlx-lm PR #1021                    | 16.58    | 60    | 1.00x     |                 | 1.86x                  |
| fused-kernel greedy                | 13.73    | 73    | 1.21x     | 1.00x           | 2.26x                  |
| + 187M W8 draft (k = 3, own state) | 6.91     | 145   | 2.40x     | 1.99x           | 4.50x                  |
| + n-gram prompt lookup             | 4.75     | 211   | 3.49x     | 2.89x           | 6.53x                  |
| + W8 target (KL 0.005 vs bf16)     | 4.27     | 234   | 3.88x     | 3.21x           | 7.25x                  |

mimo-1.5b: 2.05x (bf16) and 2.53x (W8 target) over its fused greedy (4.67x and 5.77x over fp32 out of
the box); its greedy text repeats less, so n-gram lookup finds fewer drafts. The n-gram gain depends on the text: it copies spans that already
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

The `fast` group goes one step further (`results/1.5b/fast`): a W4 GPTQ + Hadamard target calibrated on
the 1.5B's own samples (`scripts/build_w4.py`) and an lm_head that returns the exact bf16 argmax from an
8-bit matmul plus a rescoring of the few candidates its error bound cannot rule out (`mamba3/certified.py`).
That brings siso-1.5b to 3.7-3.9 ms/token, the numbers in the table at the top.

## Speedups against both baselines

Every speed result is measured against a strong baseline: native bf16 with the fused Metal kernels, a
compiled, pipelined decode step and the chunked-scan prefill. `eval/naive_baseline.py` adds the
baseline you get by loading the checkpoint and running it with no project code: fp32 weights, the
reference MLX model one operation at a time, one token per forward pass (the demo's naive side). Both
are measured in the same run on the same inputs, and each existing speedup is multiplied by their ratio
(`results/1.5b/naive_baseline/`, every row in `speedups_both_baselines.csv`).

Measured ratios, fp32 out of the box vs bf16 fused (M4 Pro, batch 1):

|           | decode (128 tokens)           | prefill 512           | prefill 2048            | prefill 8192             |
| --------- | ----------------------------- | --------------------- | ----------------------- | ------------------------ |
| siso-1.5b | 30.8 vs 13.6 ms/token (2.26x) | 332 vs 219 ms (1.52x) | 1353 vs 841 ms (1.61x)  | 5414 vs 3460 ms (1.56x)  |
| mimo-1.5b | 31.7 vs 13.9 ms/token (2.28x) | 707 vs 281 ms (2.52x) | 3406 vs 1146 ms (2.97x) | 18004 vs 4644 ms (3.88x) |

Headline speedups, both ways:

| result                                                                                      | siso-1.5b vs bf16 / vs fp32 | mimo-1.5b vs bf16 / vs fp32 |
| ------------------------------------------------------------------------------------------- | --------------------------- | --------------------------- |
| hybrid W4 + cert decoding, held-out prompts (`results/1.5b/fast`, `fast_mimo`)          | 3.54x / 8.02x               | 2.76x / 6.33x               |
| hybrid W4 + cert decoding, WikiText                                                         | 3.78x / 8.53x               | 2.86x / 6.53x               |
| append 16 cached documents vs reading them (`results/compose`)                            | 70x / 109x                  | 87x / 339x                  |
| same, from packed (codec) segments                                                          | 3.6x / 5.6x                 | 3.8x / 14.9x                |
| restore an 8192-token context from its checkpoint vs prefill (`results/state_checkpoint`) | 47x / 73x                   | 51x / 200x                  |

The bf16 column is the fair comparison; the fp32 column is the total gain over running the checkpoint
as it comes. MIMO's fp32 prefill is slow op by op (the rank-4 updates), so its fp32
prefill numbers are large; its 8192-token fp32 prefill (read in 2048-token pieces) ran 30% slower per
token than at 2048, which may include memory pressure.

## Validation against the CUDA implementation

The tests compare the MLX port with outputs dumped from the official `mamba_ssm` CUDA kernels (golden
files), with the PyTorch reference in fp32/fp64, and every fused kernel with the op-by-op path:

| file                                                                                         | checks                                                                                               |
| -------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| `tests/test_reference_golden.py`                                                           | PyTorch reference vs CUDA golden outputs (suite and tolerances in `tests/_golden_suite.py`)        |
| `tests/test_mlx_parity.py`                                                                 | MLX vs golden, vs torch fp32/fp64, chunked vs step-by-step, quantization hooks                       |
| `tests/test_precision.py`                                                                  | native bf16/fp16 and wrapped angles vs fp32/fp64                                                     |
| `tests/test_kernels.py`                                                                    | fused Metal kernels vs the op-by-op path, W4 deploy weights, pipelined generation                    |
| `tests/test_speculative.py`                                                                | speculative decoders reproduce greedy decoding; multi-token kernel = decode kernel looped, bit-exact |
| `tests/test_certified.py`, `test_qstate.py`, `test_statecodec.py`, `test_compose.py` | certified argmax, quantized-state kernel, state codec, document composition                          |
| `tests/test_studies.py`                                                                    | smoke tests for the quantization studies                                                             |

The golden files (~1 GB) are not in git; tests that need them, or weights that are missing, are skipped.
They go in `tests/golden/{siso,mimo}-187m/` (`meta.json`, `modules.txt`, `layers_text.npz`,
`forward_len{128,1024,2048,4096}.npz`, `decode.npz`); `python scripts/trim_golden.py tests/golden/<model>`
then writes the `decode_trimmed.npz` the tests read. They were dumped on an NVIDIA L4 with torch
2.14.1+cu130, from the Hugging Face revisions `6792c27c00f3bb41506db1066dcd1c51bb0f4b02` (SISO) and
`8fd6e9eb7b795f2e15d7f6353251d0137980c43e` (MIMO); MIMO used TileLang 0.1.8, `apache-tvm-ffi` 0.1.9 (TileLang
0.1.8's MIMO JIT fails on >= 0.1.10) and `nvidia-cutlass-dsl` 4.8.1. MIMO's `decode.npz` has no step-kernel
run: its "step" states are separate CUDA prefills of lengths 33, 34, 48 and 96 over fixed random ids (see
`tests/_golden_suite.py`).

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

## License

MIT (see [`LICENSE`](LICENSE)). `third_party/mamba_ref/` is Apache-2.0 (its own `LICENSE`); the Mamba-3
checkpoints are Apache-2.0 from [state-spaces](https://huggingface.co/state-spaces); the Lato fonts in
`paper_figures/fonts/` are SIL OFL 1.1; the sample articles in `demo/samples/` are from WikiText-103
(Wikipedia, CC BY-SA).
