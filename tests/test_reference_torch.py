"""Golden tests for mamba3/reference_torch.py (fp32) against the official CUDA mamba_ssm outputs.

The checks and the derivation of every tolerance live in tests/_golden_suite.py; this module
binds them to the torch reference.
"""

from pathlib import Path

import pytest
import torch

from mamba3 import reference_torch as R
from tests._golden_suite import *  # noqa: F401,F403  (fixtures + tests)
from tests._golden_suite import SISO_SPEC

pytestmark = pytest.mark.skipif(not SISO_SPEC.available(),
                                reason="needs weights/siso-187m and tests/golden/siso-187m/decode_trimmed.npz")


class TorchBackend:
    def __init__(self, weights: Path = SISO_SPEC.torch_weights):
        self.cfg, self.p = R.load_model(weights)
        self.name = "torch-fp32" if not self.cfg.is_mimo else f"torch-fp32-mimo{self.cfg.mimo_rank}"

    def text_forward(self, ids):
        rec = {}
        final_hidden, logits, _ = R.forward(self.cfg, self.p, torch.from_numpy(ids), record=rec)
        return rec, final_hidden, logits

    def iso_in_proj(self, x):
        return torch.from_numpy(x) @ self.p["backbone.layers.0.mixer.in_proj.weight"].T

    def iso_norm(self, which, x):
        return R.rms_norm(torch.from_numpy(x), self.p[f"backbone.layers.0.mixer.{which}_norm.weight"],
                          self.cfg.bc_norm_eps)

    def prefill(self, ids):
        _, logits, states = R.forward(self.cfg, self.p, torch.from_numpy(ids))
        return logits, states

    def step(self, token, states):
        states = [s.clone() for s in states]  # reference_torch mutates in place
        _, logits = R.model_step(self.cfg, self.p, torch.from_numpy(token), states)
        return logits, states

    def forward(self, ids):
        final_hidden, logits, _ = R.forward(self.cfg, self.p, torch.from_numpy(ids))
        return final_hidden, logits


@pytest.fixture(scope="module")
def backend(spec):
    return TorchBackend(spec.torch_weights)
