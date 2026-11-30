# MLX optimization of Mamba-3: fused Metal kernels

This document describes the kernel work added on top of this repo's MLX port of Mamba-3 (SISO and
MIMO 187M): what changed, why, how it was validated, and what it buys. Code: `mamba3/kernels.py`,
`mamba3/generate.py`, small hooks in `mamba3/model.py`. Benchmarks: `eval/kernels.py`. Tests:
`tests/test_kernels.py`.

**Headline (M4 Pro, native bf16, batch 1).** Against the op-by-op MLX path, kernels on:

- MIMO prefill of 4096 tokens: 1067 ms → 265 ms (4.0×), with peak memory 2.24 GB → 0.73 GB.
- MIMO decode: 3.77 → 2.10 ms/token, pipelined.
- With the W4 deploy weights: about 1.2–1.3 ms/token.

Against the community MLX port (mlx-lm PR #1021), prefill is about 60× faster and decode about 3×.
Accuracy is unchanged up to bf16 rounding.

All of this is an implementation optimization: same weights, same math, same outputs (up to
floating-point rounding), same quality. Nothing about the model changes.

## How to use it

Kernels are opt-in through the numeric `Precision` the whole codebase already threads through:

```python
from mamba3 import model as M
cfg, p = M.load_model("weights/mimo-187m-mlx", prec=M.NATIVE_BF16)
_, logits, cache = M.forward_chunked(cfg, p, ids, prec=M.NATIVE_BF16_K)   # fused prefill
step = M.compile_step(cfg, p, M.NATIVE_BF16_K)                            # fused decode step
```

Presets: `FP32_K`, `NATIVE_BF16_K`, `NATIVE_FP16_K`. `mamba3/generate.py:generate` runs greedy
generation with the pipelined decode loop. Without a `_K` preset nothing changes.

## Starting point: where the time went

The repo's MLX model (`mamba3/model.py`) is a faithful, validated port. It computes the SSM as a
long chain of small MLX ops. Profiling it showed two problems.

- **Decode was dispatch-bound, not bandwidth-bound.**
  - A decode step reads 376 MB of weights, but ran at about 115 GB/s, against roughly 270 GB/s
    available on the M4 Pro.
  - The SSM core (everything between `in_proj` and `out_proj`) was about 30 small ops per layer
    and took about 2 ms of a 4.4 ms step.
  - The CPU spent much of each step building and launching those ops.
- **MIMO prefill was 3× slower than SISO.** MIMO folds the rank R = 4 into the time axis of the
  chunked scan.
  - The op-by-op scan ran a Python loop over chunks and materialized large fp32 intermediates per
    chunk: scores, decays and per-rank outputs.
  - It also expanded B/C into per-head arrays: 24 copies of tensors that are shared across heads,
    about 200 MB each per layer at 4096 tokens.

The community port, PR #1021, has neither a chunked scan nor kernels. It runs a per-token Python
loop for prefill and decode, so it is slower still. It is numerically correct (fp32 logits match
ours to 7e-5) and serves as the external baseline.

## The changes

### 1. Fused decode step: one kernel per layer

`mixer_step_fused` replaces the whole SSM core of a decode step with one Metal kernel. `in_proj` and
`out_proj` stay as MLX matmuls, or `quantized_matmul` for quantized weights. The kernel reads the
unsplit `in_proj` row and the cached state, and writes the output and the new state. In between it
does all of the following without writing an intermediate to memory:

- the B/C RMSNorm, the biases, and dt / A / trap;
- angle accumulation and the rotary rotation;
- the trapezoidal state update, with its sum over R rank outer products;
- the per-rank readout, the z gate, and the sum over ranks.

Layout follows mlx-lm's Mamba-2 `ssm_update` kernel:
- One 32-lane simdgroup handles one (batch, head, state row). Each lane keeps N/32 state columns in
  registers.
- Lanes own columns so that each rotation pair stays inside one lane:
  - SISO rotates interleaved pairs, so a lane owns contiguous columns.
  - MIMO rotates pairs (i, i + N/2), so a lane owns strided columns.
- The 8 state rows of a threadgroup belong to the same head. They compute that head's normalized,
  rotated q/k once into threadgroup memory instead of 8 times.

**Effect.** The SSM core drops from about 2 ms to about 0.3 ms per step. MIMO's rank-4 work becomes
effectively free in decode: MIMO and SISO now decode equally fast. This matches the design intent of
Mamba-3 MIMO, which adds FLOPs without adding memory traffic.

### 2. Fused prefill: a chunked scan on the GPU's matrix units

The chunked scan (math in `docs/mamba3_math.md` §5) splits the sequence into chunks. Within a chunk
it is an attention-like masked product; across chunks it carries a state. The kernel keeps the
model's prep in MLX: `in_proj`, the B/C norms on the compact (L, R, N) tensors, dt/A/trap, and the
angle cumsum. It hands the rest to one kernel per layer.

It went through three versions; only the last is the default.

1. **Scalar fused scan (v1).** This version moved the whole chunk loop into one kernel with plain
   per-thread loops. It was correct but only about 1.2× faster, because every thread re-read q/k
   rows from device memory. It is kept as the fallback for layer ranks that do not divide the chunk,
   such as rank-3 truncated layers.
2. **MMA scan (v2).** The same algorithm, rewritten on Apple's 8×8 `simdgroup_matrix`
   multiply-accumulate. All four products run on the matrix units:
   - the QKᵀ scores;
   - the readout of the carried state, Q·Sᵀ;
   - the causal product M·X;
   - the state update, Vᵀ·K.

   The state tile lives in threadgroup memory. Only the output and the final state are written to
   device memory. A separate small kernel computed the per-head rotated q/k once.
3. **q/k built inside the scan (v3, the default).** v2 still wrote out per-head q/k as about 400 MB
   per MIMO layer at 4096 tokens. v3 builds each chunk's q/k rows inside the scan, straight from the
   compact B/C (shared by all heads), the per-head biases, and cos/sin of the angles.
   - A full chunk of Q and K does not fit in 32 KB of threadgroup memory next to the state.
   - So the kernel builds them in four column slices. It accumulates QKᵀ and Q·Sᵀ in registers across
     slices and updates each state slice right after its readout.
   - At 8 simdgroups per threadgroup v3 was slower than v2. At 16 it is about 5–10% faster per
     layer, and cuts peak memory by a third.

Design details that matter:

- **Chunks of 32 rows.** That is 8 tokens × 4 ranks for MIMO, or 32 tokens for SISO, which keeps
  every tile inside the 32 KB limit.
- **Zero-padding to whole chunks is exact.** A padded token has decay 1 and x = 0, so it changes
  neither the state nor any real token's output.
- **Tile sizes were swept on the M4 Pro.** The setting is 16 state rows × 16 simdgroups per
  threadgroup. Results were bit-identical across settings.

**Effect.** The MIMO mixer at 4096 tokens goes from 83.5 to 17.8 ms per layer. The MIMO/SISO gap
shrinks from 3.1× to 1.6×. Peak memory for a 4096-token MIMO prefill falls from 2.24 to 0.73 GB,
the lowest of all three implementations.

### 3. Block norms on a fused kernel

On the kernel path the block RMSNorms and the final norm use `mx.fast.rms_norm` (one kernel, same
formula) instead of 5–6 ops each. The gain is small, about 0.1 ms per decode step.

### 4. Pipelined decode (the unified-memory part)

On Apple silicon, CPU and GPU share memory, so there is no host-to-device copy to remove. The state
stays in the same buffers for the whole generation, and only token ids are read on the CPU. What
the CPU still costs is building and dispatching each step.

`generate.py` and `bench_decode(pipelined=True)` queue step t+1 with `mx.async_eval`, built on the
lazy token of step t, before reading token t, as mlx-lm's `generate_step` does. The GPU then never
waits for Python. This saves about 0.5–1 ms per token and composes with the kernels. It produces the
same tokens: a test checks it against the synchronous loop.

### 5. Kernels plus the quantized deploy weights

The repo's deploy pipeline (`eval.quant_study deploy_pipeline`) produces W4 and W3 GPTQ models. They
use real `mx.quantized_matmul`, an online residual Hadamard and a W8 vocabulary, and MIMO W4 also
uses a per-head x Hadamard.

- The residual rotation and the quantized Linears sit outside the fused part and work unchanged.
- MIMO's x Hadamard is undone right after `in_proj`, because `mimo_x` does not commute with it.
  - Prefill already did that undo in its MLX prep.
  - The decode kernel now accepts the un-rotated x as a separate input.
- SISO's variant keeps x rotated through the SSM and stays on the op-by-op path (no SISO deploy
  model uses it).

The key finding is that **quantization only speeds up decode once the kernels are on**. On the
op-by-op path, decode is dispatch-bound, so 2.4× smaller weights barely help: 3.44 → 3.38 ms for
SISO. With the kernels, decode is close enough to bandwidth-bound that the smaller weights show up
directly: 2.04 → 1.21 ms.

### 6. Opt-in design and fallbacks

- **`Precision.kernels` / `Precision.fused`.** The kernels apply only where they compute exactly the
  op-by-op function. Where they don't, the mixer silently runs op by op. That covers:
  - the CUDA-rounding emulation flags;
  - quant hook points;
  - `record` (activation capture);
  - SISO's kept-rotated x;
  - the state-dimension rotations.

  Every existing study therefore runs unchanged, and a test checks the fallbacks are bit-identical.
- **`kernels.PREFILL_SCAN`** selects the scan explicitly: `"mma_qk"` (default), `"mma"` or
  `"scalar"`. `"auto"` picks the first one that fits the configuration.

## Correctness

The kernels reassociate floating-point sums, through simd reductions, 8×8 tiles and a different
chunk length. So they are not bit-exact, and fixed tolerances would be arbitrary. The tests use the
same idea as `tests/test_mlx_parity.py`: compare against the reference path's own reassociation
noise floor.

- **One mixer call in fp32:** relative error ≤ 1e-5. Measured 1e-7 to 1e-6, the same as the
  reference's loop-vs-chunked difference.
- **Whole model:** within 4× of the floor:
  - prefill against the reference with chunk size halved;
  - decode against eager vs compiled reference, teacher-forced over 64 steps.

  In bf16 the floor is set by rounding flips, about 1e-2 relative on logits.
- **Coverage:**
  - SISO and MIMO, batch 2, ragged lengths;
  - continuing from a cached state;
  - rank-truncated layers with ranks 1–4;
  - the x Hadamard, real W4 weights, the fallbacks, and pipelined generation.
- **End-to-end quality on WikiText**, kernels vs op-by-op on the same weights: KL about 8e-4, with
  ΔNLL within ±0.0015 nats and of both signs. The gap between bf16 and fp32 itself is about 5e-4 KL.
  This holds for bf16, W4 and W3 weights.

The tests caught two real bugs during development, both fixed:

1. **A race in the MMA scan.** The initial state was loaded into threadgroup memory without a
   barrier before other simdgroups read it. It caused errors up to 0.24 on some batch rows only, and
   real-text inputs happened to hide it.
2. **The fused norm leaked into emulation mode.** It broke the bit-identical-fallback promise.

## Results

Native bf16, batch 1, M4 Pro. Decode is ms/token from a 128-token prompt, as sync / pipelined.
Files: `results/kernels_baseline.*`, `kernels_breakdown.*`, `kernels_deploy.*`.

| MIMO 187M | PR #1021 | op-by-op | kernels |
|---|---|---|---|
| Prefill, 1024 tokens | 4151 ms | 251 ms | **70 ms** (3.6×) |
| Prefill, 4096 tokens | 16721 ms | 1067 ms | **265 ms** (4.0×) |
| Peak memory, 4096-token prefill | 0.88 GB | 2.24 GB | **0.73 GB** |
| Decode, sync / pipelined | 7.47 / 6.13 | 4.41 / 3.77 | **2.60 / 2.10** |
| Decode state per sequence | 18.9 MB | 10.1 MB | 10.1 MB |

| SISO 187M | PR #1021 | op-by-op | kernels |
|---|---|---|---|
| Prefill, 4096 tokens | 16375 ms | 335 ms | **167 ms** (2.0×) |
| Decode, sync / pipelined | 7.64 / 5.91 | 4.22 / 3.32 | **2.52 / 2.01** |

With the deploy weights (`kernels_deploy`), decode in ms/token, sync / pipelined:

| | bf16 + kernels | W4 + kernels | W3 + kernels | W4 op-by-op |
|---|---|---|---|---|
| SISO | 2.56 / 2.04 | **1.59 / 1.21** | 1.63 / 1.23 | 4.06 / 3.38 |
| MIMO | 2.63 / 2.18 | **1.99 / 1.35** | 1.71 / 1.26 | 4.56 / 3.87 |

MIMO W4 is slower than W3 in sync decode mostly because of the extra x-Hadamard matmul per layer
(see Limits).

For the quality cost of the quantization itself (not the kernels), see
`results/deploy_pipeline.csv`. WikiText perplexity for MIMO is 21.00 in bf16, 21.57 at W4 (+2.7%)
and 24.46 at W3 (+16%). W4 is the sensible deploy point.

**Measurement caveat.** All runs in these files were taken while iCloud Drive was syncing the repo,
at load averages of about 5–17. Prefill (GPU-bound) is barely affected. Decode (CPU-dispatch-bound)
on the op-by-op path was about 35% slower than an idle run from 2026-11-22 (4.4 vs 3.3 ms), which
likely overstates the decode speedups somewhat. Re-run the three studies on an idle machine before
quoting decode numbers.

## Limits and what is left

- **The MIMO prefill scan is still the largest prefill cost:** 11 ms per layer against 3.4 for
  SISO. The 32 KB threadgroup memory forces 8-token chunks. bf16 tiles or a two-pass chunk-parallel
  scan could give another 20–40%; either needs an accuracy check.
- **The x-Hadamard undo for MIMO W4 is still a separate small matmul per layer.** That is about
  0.5 ms in sync decode and mostly hidden when pipelined. Fusing it into the decode kernel is a
  small change.
- **Prefill still makes fp32 copies and padding of x/z.** The scan could read them from the bf16
  `in_proj` output, saving a few ms.
- **Remaining decode time is the Linears and lm_head.** At batch 16 the Linears dominate and the
  kernel gain falls to about 1.6×.
- **Not yet tested with kernels on:**
  - the CUDA golden tests (the dump is not in the checkout);
  - bf16 state storage;
  - `NATIVE_FP16_K`;
  - full-test-set perplexity (only the KL check above was run).

## Files

| File | What |
|---|---|
| `mamba3/kernels.py` | Metal sources and wrappers: fused decode step; scalar, MMA and MMA + in-scan q/k chunk scans; q/k rotation kernel; eligibility rules |
| `mamba3/model.py` | `Precision.kernels` / `.fused` and the `*_K` presets; dispatch in `mixer_step` / `mixer_chunked`; `block_rms_norm` |
| `mamba3/generate.py` | Greedy generation with the pipelined decode loop |
| `eval/bench.py` | `bench_decode(pipelined=, batch=)`; `decode_async` row in `bench.json` |
| `eval/kernels.py` | `baseline` (vs op-by-op and PR #1021), `breakdown` (where time goes), `deploy` (quantized models) |
| `tests/test_kernels.py` | Parity against noise floors, fallbacks, rank-truncated layers, x Hadamard, W4 weights, pipelined generation |
