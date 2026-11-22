"""tests/test_mlx.py for mamba3-mimo-187m: the same golden checks (MLX under CUDA_BF16), MLX fp32
vs torch fp32/fp64 parity (8·eps), chunked vs loop prefill, and quant hooks. Only `spec` changes.

Notes specific to MIMO (see the tests/_golden_suite.py docstring, "MIMO"):
  * CUDA_BF16 emulates the step-path roundings (bf16 activations, k/v states, rotated q/k, trap)
    and the non-fused norm input rounding; it does not emulate the TileLang prefill kernel's
    internal bf16 operands (Precision.prefill_kernel is SISO-only).
  * Chunked prefill uses cfg.chunk_size = 16 by default (CUDA's MIMO value); test_C01 also runs
    64 and 128.
"""

import pytest

from tests.test_mlx import *  # noqa: F401,F403  (fixtures + tests)
from tests._golden_suite import MIMO_SPEC

pytestmark = pytest.mark.skipif(
    not (MIMO_SPEC.available(mlx=True) and MIMO_SPEC.available()),
    reason="needs weights/mimo-187m{,-mlx} (python -m mamba3.convert --src weights/mimo-187m "
           "--dst weights/mimo-187m-mlx) and tests/golden/mimo-187m",
)


@pytest.fixture(scope="module")
def spec():
    return MIMO_SPEC
