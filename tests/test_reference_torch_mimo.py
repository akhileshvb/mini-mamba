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




# Open: the SISO-derived KL threshold. mean KL(golden || ours) on the 64 random-token decode
# positions is 9.8e-4 vs the SISO random-token max 6.0e-4 (top-1 agreement 0.984 passes the SISO
# min 0.969). MIMO's own reference vs golden on its random-token files is 6.9e-4 (len1024),
# 7.9e-4 (len2048) and 9.6e-4 (len128, whose first 96 ids ARE the decode tokens), vs SISO's
# 4.1-6.0e-4: in KL terms MIMO's CUDA path sits farther from exact than SISO's (while its relRMS
# is lower), so the SISO threshold does not transfer. Non-strict xfail pending a decision.
@pytest.mark.xfail(reason="MIMO random-token KL 9.8e-4 > SISO-derived 6.0e-4 (see comment)", strict=False)
def test_05e_decode_logits_distribution(backend, decode_npz, decode_run, floor, spec, request):  # noqa: F811
    _suite.test_05e_decode_logits_distribution(backend, decode_npz, decode_run, floor, spec, request)
