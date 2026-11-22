"""Precision.wrap_angles: storing the angle state mod 2π.

Two separate effects make the fp32 angle state differ from an exact (fp64) computation:
  1. Integrated drift. The angle state sums per-step increments π·tanh(angles)·dt. Those are computed
     from fp32 activations that differ from fp64 by ~1e-6 relative, systematically per head, so the
     absolute angle error grows ~linearly (≈1e-3 rad by step 2048). Wrapping cannot change this. By
     the relative-angle argument (eval/angle_drift.py) it is also harmless to the outputs.
  2. Storage resolution. An unwrapped angle at |θ| ≈ 6500 rad (reached by step 2048) is stored to
     ±ulp/2 ≈ 2.4e-4 rad, so each step's effective rotation increment θ_t - θ_{t-1} carries that
     much noise. Wrapping keeps |θ| < 2π. This is what this flag fixes.

Tests, over 2048 decode steps after the golden 32-token prompt (tokens: the golden 4096-token
sequence, teacher-forced):
  * equivalence: wrap vs no-wrap in fp32, within 8·eps, with eps = torch fp32 vs fp64 for the same
    quantity at the same step (the parity rule from test_mlx.py). Angles compared circularly.
  * precision: the per-step increment error vs fp64 is >= 4x smaller with wrapping at the late
    checkpoints (measured: 13x at step 1023, 22x at step 2047); stored angles lie in [0, 2π).
  * chunked prefill: forward_chunked with the wrapped per-chunk carry matches fp64 within 8·eps over
    1024 tokens (16 chunk boundaries).
Runtime ~1.5 min (2 x 2048 MLX steps, 2 x 2048 torch steps).
"""

import math
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
import torch

from mamba3 import model as M
from mamba3 import reference_torch as R
from tests._checks import check, info
from tests._golden_suite import GOLDEN, HAVE_GOLDEN

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(
    not (ROOT / "weights/siso-187m-mlx/model.safetensors").exists() or not HAVE_GOLDEN,
    reason="needs weights and tests/golden")

N_PROMPT, N_DECODE = 32, 2048
CHECKPOINTS = (0, 63, 255, 1023, 2047)
LATE = (1023, 2047)
FACTOR = 8
WRAP = replace(M.FP32, name="fp32_wrap", wrap_angles=True)


def _rel(a, b) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _circ(a, b):
    return np.remainder(a - b + math.pi, 2 * math.pi) - math.pi


def _snap(states, fields=M.STATE_FIELDS):
    return [{f: np.array(getattr(st, f), dtype=np.float64) for f in fields} for st in states]


@pytest.fixture(scope="module")
def ids():
    return np.load(GOLDEN / "forward_len4096.npz")["input_ids"][:, :N_PROMPT + N_DECODE]


@pytest.fixture(scope="module")
def runs(ids):
    """{run: {step: (logits, [per-layer state dict])}} at checkpoints and the step before each."""
    want = set(CHECKPOINTS) | {c - 1 for c in CHECKPOINTS if c > 0}
    out = {}
    cfg, p = M.load_model()
    for name, prec in (("nowrap", M.FP32), ("wrap", WRAP)):
        _, _, c = M.forward_chunked(cfg, p, mx.array(ids[:, :N_PROMPT]), prec=prec)
        rec = {}
        for s in range(N_DECODE):
            _, lg, c = M.step(cfg, p, mx.array(ids[:, N_PROMPT + s]), c, prec)
            mx.eval(lg, [st.arrays() for st in c])
            if s in want:
                rec[s] = (np.array(lg, dtype=np.float64), _snap(c))
        out[name] = rec
    for name, dtype in (("t32", torch.float32), ("t64", torch.float64)):
        _, tp = R.load_model(ROOT / "weights/siso-187m", dtype)
        _, _, st = R.forward(cfg, tp, torch.from_numpy(ids[:, :N_PROMPT]), logits=False)
        rec = {}
        for s in range(N_DECODE):
            _, lg = R.model_step(cfg, tp, torch.from_numpy(ids[:, N_PROMPT + s]), st)
            if s in want:
                rec[s] = (lg.double().numpy(), [{f: getattr(x, f).double().numpy() for f in M.STATE_FIELDS} for x in st])
        out[name] = rec
    return cfg, out


def test_wrap_is_equivalent_in_fp32(runs):
    cfg, r = runs
    for s in CHECKPOINTS:
        eps = _rel(r["t32"][s][0], r["t64"][s][0])
        check(f"[wrap vs nowrap] step {s} logits", "relRMS", _rel(r["wrap"][s][0], r["nowrap"][s][0]), FACTOR * eps)
        for f in ("ssm", "k", "v"):
            val = max(_rel(r["wrap"][s][1][i][f], r["nowrap"][s][1][i][f]) for i in range(cfg.n_layer))
            eps = max(_rel(r["t32"][s][1][i][f], r["t64"][s][1][i][f]) for i in range(cfg.n_layer))
            check(f"[wrap vs nowrap] step {s} worst-layer {f}", "relRMS", val, FACTOR * eps)
        val = max(np.sqrt(np.mean(_circ(r["wrap"][s][1][i]["angle"], r["nowrap"][s][1][i]["angle"]) ** 2))
                  for i in range(cfg.n_layer))
        eps = max(np.sqrt(np.mean(_circ(r["t32"][s][1][i]["angle"], r["t64"][s][1][i]["angle"]) ** 2))
                  for i in range(cfg.n_layer))
        check(f"[wrap vs nowrap] step {s} worst-layer angle (circular)", "rms rad", float(val), FACTOR * float(eps))


def _inc_err(r, run, s, n_layer):
    """Worst-layer RMS error (rad) of the step-s rotation increment θ_s - θ_{s-1} vs fp64."""
    errs = []
    for i in range(n_layer):
        ours = r[run][s][1][i]["angle"] - r[run][s - 1][1][i]["angle"]
        ref = r["t64"][s][1][i]["angle"] - r["t64"][s - 1][1][i]["angle"]
        errs.append(np.sqrt(np.mean(_circ(ours, ref) ** 2)))
    return float(max(errs))


def test_wrap_removes_large_angle_resolution_loss(runs):
    cfg, r = runs
    for s in CHECKPOINTS:
        mags = max(np.abs(r["nowrap"][s][1][i]["angle"]).max() for i in range(cfg.n_layer))
        info(f"[angles] step {s} max |unwrapped angle|", "rad", float(mags))
        assert all(((x["angle"] >= 0) & (x["angle"] < 2 * math.pi)).all() for x in r["wrap"][s][1])
        if s == 0:
            continue
        nw, w = _inc_err(r, "nowrap", s, cfg.n_layer), _inc_err(r, "wrap", s, cfg.n_layer)
        info(f"[angles] step {s} increment err vs fp64: nowrap", "rms rad", nw)
        info(f"[angles] step {s} increment err vs fp64: wrap", "rms rad", w)
        if s in LATE:
            check(f"[angles] step {s} increment err ratio wrap/nowrap", "ratio", w / nw, 0.25)
        absw = max(np.sqrt(np.mean(_circ(r["wrap"][s][1][i]["angle"], r["t64"][s][1][i]["angle"]) ** 2)) for i in range(cfg.n_layer))
        info(f"[angles] step {s} integrated angle drift vs fp64 (wrap; not fixable by wrapping)", "rms rad", float(absw))
    s = CHECKPOINTS[-1]
    info(f"[angles] step {s} logits err vs fp64: nowrap", "relRMS", _rel(r["nowrap"][s][0], r["t64"][s][0]))
    info(f"[angles] step {s} logits err vs fp64: wrap", "relRMS", _rel(r["wrap"][s][0], r["t64"][s][0]))


def test_chunked_prefill_with_wrapped_carry():
    cfg, p = M.load_model()
    ids = np.load(GOLDEN / "forward_len1024.npz")["input_ids"]
    fw, _, cw = M.forward_chunked(cfg, p, mx.array(ids), prec=WRAP, logits=False)
    fn, _, _ = M.forward_chunked(cfg, p, mx.array(ids), logits=False)
    ref = {}
    for name, dtype in (("t32", torch.float32), ("t64", torch.float64)):
        _, tp = R.load_model(ROOT / "weights/siso-187m", dtype)
        ref[name] = R.forward(cfg, tp, torch.from_numpy(ids), logits=False)
    eps = _rel(ref["t32"][0].double().numpy(), ref["t64"][0].double().numpy())
    a64 = ref["t64"][0].double().numpy()
    check("[chunked wrap] len1024 final_hidden vs fp64", "relRMS", _rel(np.array(fw, np.float64), a64), FACTOR * eps)
    info("[chunked nowrap] len1024 final_hidden vs fp64", "relRMS", _rel(np.array(fn, np.float64), a64))
    for i in range(cfg.n_layer):
        a = np.array(cw[i].angle, np.float64)
        assert ((a >= 0) & (a < 2 * math.pi)).all()
        d = _circ(a, ref["t64"][2][i].angle.double().numpy())
        eps_a = np.sqrt(np.mean(_circ(ref["t32"][2][i].angle.double().numpy(), ref["t64"][2][i].angle.double().numpy()) ** 2))
        check(f"[chunked wrap] len1024 L{i} final angle vs fp64 (circular)", "rms rad",
              float(np.sqrt(np.mean(d ** 2))), FACTOR * float(eps_a))
