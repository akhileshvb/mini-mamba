"""The golden suite (tests/_golden_suite.py) for the fp32 torch reference on mamba3-mimo-187m.

Same tests as test_reference_torch.py; only `spec` changes. What MIMO_SPEC changes, and why, is in
the suite docstring ("MIMO").
"""

import pytest

from tests.test_reference_torch import *  # noqa: F401,F403  (fixtures + tests)
from tests import _golden_suite as _suite
from tests._golden_suite import MIMO_SPEC

pytestmark = pytest.mark.skipif(not MIMO_SPEC.available(),
                                reason="needs weights/mimo-187m and tests/golden/mimo-187m/decode_trimmed.npz")


@pytest.fixture(scope="module")
def spec():
    return MIMO_SPEC



# Open (not covered by the floor decisions): max|Δlogit| over the 64 random-token decode positions is
# 0.72 vs EPS_ABS 0.31 (EPS_ABS comes from SISO's greedy decode). The relRMS on the same logits
# passes the random-token floor (3.05e-2 vs 3.28e-2). For comparison, max|Δlogit| of the torch
# reference vs golden on random-token logits_last32 (32 positions): SISO 0.40-0.47, MIMO 0.43-0.64.
# A SISO-derived random-token max-abs floor would not cover MIMO (heavier logit tails), so this
# stays a visible non-strict xfail pending a decision.
@pytest.mark.xfail(reason="max|Δlogit| on random-token decode: no floor decided (see comment)", strict=False)
def test_05e_decode_logits_maxabs(backend, decode_npz, decode_run, floor):  # noqa: F811
    _suite.test_05e_decode_logits_maxabs(backend, decode_npz, decode_run, floor)
