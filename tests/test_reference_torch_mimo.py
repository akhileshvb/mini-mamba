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
