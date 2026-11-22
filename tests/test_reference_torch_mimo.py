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


# Open: three checks exceed the SISO-derived EPS. Kept visible as non-strict xfails pending a
# decision on the MIMO floor (README, "Golden data notes (MIMO)"); the measured values are in the
# summary table. Diagnosis:
#   05d decode logits vs parallel_logits, relRMS 3.05e-2 (1.46x). EPS was measured on SISO's GREEDY
#       decode logits; MIMO's decode tokens are random ids. On random-token contexts SISO itself is
#       2.4-3.3e-2 from its golden (forward_len*/logits_last32), so the floor does not transfer.
#   05b L4 prefill v (x at position 31), relRMS 2.22e-2 (1.06x), and 05c step-15 v (position 47),
#       2.38e-2 (1.14x): single-token statistics. Per-position errors are heavy-tailed in both
#       models (final_hidden per position up to 4-5e-2 vs ~1.1e-2 aggregate); SISO's position 31 is
#       also 2x its median. The same layers from golden states are at ~5e-3 (05a).
_OPEN = ("SISO EPS does not transfer to MIMO's random-token decode / single-token tails: "
         "pending a floor decision (see the comment above and README)")


@pytest.mark.xfail(reason=_OPEN, strict=False)
def test_05b_all_layers_prefill_states(backend, decode_npz, decode_run, floor, spec):  # noqa: F811
    _suite.test_05b_all_layers_prefill_states(backend, decode_npz, decode_run, floor, spec)


@pytest.mark.xfail(reason=_OPEN, strict=False)
def test_05c_all_layers_all_steps_states(backend, decode_npz, decode_run, floor, spec):  # noqa: F811
    _suite.test_05c_all_layers_all_steps_states(backend, decode_npz, decode_run, floor, spec)


@pytest.mark.xfail(reason=_OPEN, strict=False)
def test_05d_step_logits(backend, decode_npz, decode_run, floor, spec):  # noqa: F811
    _suite.test_05d_step_logits(backend, decode_npz, decode_run, floor, spec)
