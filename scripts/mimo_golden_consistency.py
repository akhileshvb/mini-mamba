"""Are the MIMO golden prefill snapshots consistent with each other? (fp32 torch reference)

Usage: python scripts/mimo_golden_consistency.py

The MIMO golden "decode" states are separate CUDA prefills of lengths 32, 33, 34, 48, 96. Three checks:

1. One step() from a golden state vs the next golden state, from length 32 (on all_ids[32]) and
   from length 33 (on all_ids[33]). Both are one token of the same math, so their errors should be
   alike. Per layer: angle (rms rad, circular), ssm, k, v (relRMS).
2. Angle span test. Step from the golden length-32 state through all 64 tokens and compare
   (ours - golden_32) with (golden_t - golden_32) for spans of 1, 2, 16, 64 tokens. A per-token
   increment error keeps the relative error flat with span length; a fixed offset in the
   length-32 run makes it shrink ~1/n. SISO is printed for comparison (its golden steps come from
   one run of the CUDA step kernel).
3. KL noise floor of the decode file's parallel_logits: the exact fp32 parallel forward of
   all_ids[:95] vs parallel_logits (positions 31..94), mean KL(golden || ours) and top-1. This is
   the CUDA noise at the 64 positions tests/_golden_suite.py:test_05e checks (9.769e-4, the same
   as the step path's 9.769e-4), next to the forward_len{128,1024,2048} last-32 floor (max 9.59e-4).
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mamba3 import reference_torch as R  # noqa: E402
from tests._checks import angle_rms, rel_rms  # noqa: E402
from tests._golden_suite import kl_and_top1  # noqa: E402

F = ("angle", "ssm", "k", "v")


def golden_states(d, tag, cfg):
    return [R.LayerState(*(torch.from_numpy(d[f"{tag}__L{i}_{f}"]).float() for f in F)) for i in range(cfg.n_layer)]


def span_rel(ours, gold, g0):
    io, ig = ours - g0, gold - g0
    ig = ig - 2 * math.pi * np.round((ig - io) / (2 * math.pi))
    return np.linalg.norm(io - ig) / np.linalg.norm(ig)


def cross_steps(cfg, p, d):
    print("1. one step() from a golden state vs the next golden state")
    for src, dst, tok in (("prefill", "step000", 32), ("step000", "step001", 33)):
        st = golden_states(d, src, cfg)
        R.model_step(cfg, p, torch.from_numpy(d["all_ids"][:, tok]), st)
        print(f"  from golden {src} (len {tok}) on all_ids[{tok}] -> golden {dst}")
        for i in range(cfg.n_layer):
            g = {f: d[f"{dst}__L{i}_{f}"] for f in F}
            print(f"    L{i:2d} angle {angle_rms(st[i].angle, g['angle']):.2e}  ssm {rel_rms(st[i].ssm, g['ssm']):.2e}"
                  f"  k {rel_rms(st[i].k, g['k']):.2e}  v {rel_rms(st[i].v, g['v']):.2e}")


def span_test(model, golden_file):
    cfg, p = R.load_model(ROOT / "weights" / model)
    d = np.load(ROOT / "tests" / "golden" / model / golden_file)
    st = golden_states(d, "prefill", cfg)
    ang = {}
    for s in range(64):
        R.model_step(cfg, p, torch.from_numpy(d["all_ids"][:, 32 + s]), st, logits=False)
        if s in (0, 1, 15, 63):
            ang[s] = [x.angle.double().numpy().copy() for x in st]
    print(f"2. [{model}] angle span relRMS vs golden, from the golden length-32 state (spans 1, 2, 16, 64)")
    for i in range(cfg.n_layer):
        g0 = d[f"prefill__L{i}_angle"].astype(np.float64)
        r = [span_rel(ang[s][i], d[f"step{s:03d}__L{i}_angle"].astype(np.float64), g0) for s in (0, 1, 15, 63)]
        print(f"    L{i:2d} " + "  ".join(f"{v:.2e}" for v in r))
    return cfg, p, d


def decode_kl_floor(cfg, p, d):
    fh, _, _ = R.forward(cfg, p, torch.from_numpy(d["all_ids"][:, :95].astype(np.int64)), logits=False)
    kl, top1 = kl_and_top1(fh[0, 31:95] @ p["lm_head.weight"].T, d["parallel_logits"])
    print(f"3. exact fp32 parallel forward vs golden parallel_logits (64 decode positions): KL {kl:.4e}, top-1 {top1:.3f}")


if __name__ == "__main__":
    cfg, p, d = span_test("mimo-187m", "decode_trimmed.npz")
    span_test("siso-187m", "decode_trimmed.npz")
    cross_steps(cfg, p, d)
    decode_kl_floor(cfg, p, d)
