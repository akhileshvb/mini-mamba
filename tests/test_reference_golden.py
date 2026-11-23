"""The golden suite (tests/_golden_suite.py) on the fp32 torch reference, SISO and MIMO."""

import pytest

from tests._golden_suite import *  # noqa: F401,F403  (fixtures + tests)
from tests._golden_suite import TorchBackend, spec_fixture

spec = spec_fixture()


@pytest.fixture(scope="module")
def backend(spec):
    return TorchBackend(spec.torch_weights)
