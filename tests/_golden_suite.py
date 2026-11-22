"""Golden checks against the official CUDA outputs, shared by every implementation.

A test module binds this suite to an implementation by defining a module-scoped `backend`
fixture returning an object with the interface below, then `from tests._golden_suite import *`.
  - tests/test_reference_torch.py: the fp32 torch reference
  - tests/test_mlx.py:             the MLX model under Precision CUDA_BF16
The `spec` fixture picks the checkpoint and golden set (default SISO_SPEC). The *_mimo.py modules
re-bind the same tests with spec = MIMO_SPEC.

Checks run in pipeline order, so the first failure localizes the bug:
  embedding -> layer-0 in_proj -> B/C norm -> layer-0 decode step 0 -> all layers, all
  64 steps -> per-block out0/out1 -> lm_head input + logits -> forward_len128.

Tolerances
----------
Every tolerance is a multiple of the CUDA reference's own noise floor, measured from
decode_trimmed.npz (decode.npz with step states kept only at steps 0, 1, 15, 63). That file
holds logits for the same 64 positions computed two ways with the same bf16 weights: the CuTe
step kernel (`step_logits`) and one chunked forward (`parallel_logits`). Their disagreement is
the noise in the "golden" numbers themselves:

    EPS_ABS = max |step_logits - parallel_logits|        (logit units, ~0.31)
    EPS_REL = ||step_logits - parallel_logits|| / ||parallel_logits||   (~0.021)

An implementation should be no farther from either CUDA path than the two paths are from
each other. That gives four tiers:

  exact      bf16->fp32 upcast + gather: tol 0.
  single op  one module fed the golden input: relRMS <= EPS_REL / 4. One bf16 rounding of
             the CUDA output gives relRMS of at most 2^-8/sqrt(3) ~ 2.3e-3 (~EPS_REL/9), so
             EPS_REL/4 is ~2x headroom. A formula error (eps, split order, bias) is O(1).
  end-to-end activations and logits from our own forward: relRMS <= EPS_REL,
             max|Δlogit| <= EPS_ABS, |ΔNLL| <= 2*EPS_ABS (NLL = logsumexp(l) - l_y moves by
             at most 2*max|Δl|).
  states     angle: RMS circular error in radians. A rotation error of δ rad perturbs the
             rotated q/k by relative ~δ, so it shares the relRMS scale.
             - one step from golden states: all four states <= EPS_REL (less computation than
               a full forward).
             - our own prefill / 64 free-running steps: the decode angle state is an undamped
               integrator. CUDA rounds in_proj's dd_dt/angles to bf16, and that per-token error
               is correlated across tokens, so the raw angle error grows ~linearly in t (see
               docs/mamba3_math.md §2). A fixed tolerance on the raw angle would only encode the
               file's horizon. So we compare what each step computes:
                 * angle increment θ_t - θ_{t-1}       <= EPS_REL (a current-token activation)
                 * k de-rotated by its own angle state <= EPS_REL (= B_norm(B) + B_bias)
                 * v (= x of the current token)        <= EPS_REL
                 * ssm (decays with α, integrates the above) and prefill angle (fixed 32-token
                   horizon): <= 5 * EPS_REL. The logit-level floor says nothing direct about
                   these, so 5x is the one empirically chosen multiplier.
               Raw angle and raw k drift are reported as info rows. The per-step logits
               (end-to-end tier) are the real gate.

MIMO (MIMO_SPEC): what differs, and why
----------------------------------------
The MIMO golden set (tests/golden/mimo-187m) has decode_mode="prefill_snapshots": there is no CUDA
step kernel run (see README, known upstream issues). The "step" states are separate CUDA prefills
of lengths 33, 34, 48, 96, and step_logits == parallel_logits by construction. Consequences:
  * Floor. With one CUDA path there is no step-vs-parallel pair, so EPS is the SISO one. Why no
    adjustment for R = 4: the floor is set by bf16 rounding of activations, and the backbone
    (Linears, norms, MLP, residual) rounds at the same places; inside the mixer, the R per-rank
    terms are rounded independently and summed, which does not grow the relative error of the sum.
    Check: torch fp32 vs MIMO golden logits is 0.0094 (text) / 0.0098 (one decode step) vs 0.0153
    for SISO decode, so the SISO EPS is not tight for MIMO.
  * Greedy check (05d) does not apply: the decode tokens are a fixed sequence.
  * Raw prefill angle / ssm. MIMO's layer 11 rotates ~2.4 rad per token (rms), so after 32 tokens
    the unwrapped angle is ~77 rad and a 0.4% relative (bf16-level) integration error is 0.34 rad;
    ssm, stored in the rotated frame, inherits it (17% raw). The fixed 5x EPS rad tier assumes
    SISO-sized angles. What a frame drift cannot change is ssm de-rotated by its own angle
    (only relative angles θ_s - θ_t remain; see eval/angle_drift.py `offset`): that is asserted at
    5x EPS for both models ("ssm_unrot"); raw angle / ssm are info rows for MIMO.
  * The length-32 golden snapshot is inconsistent with the 33/34 ones in layers 4-11 (measured,
    see README "Golden data notes"): stepping our step() from it gives a 1-token angle error 3-11x
    the 33->34 error, and the difference does not grow with span length (a fixed offset of the
    run, not our increment). So the angle increment is asserted on 33->34 only, and the
    golden-state cross-step (05a) is asserted in full from the length-33 state; from the
    length-32 state, the angle is reported as info.

Backend interface (all tensors returned as torch tensors; states as reference_torch.LayerState):
  name: str; cfg: Config
  text_forward(ids) -> (record {name: tensor}, final_hidden, logits)     # golden-file names
  iso_in_proj(x) -> layer-0 in_proj output for input x
  iso_norm(which, x) -> layer-0 {B,C}_norm output for input x
  prefill(ids) -> (logits (1, L, V), states)
  step(token (1,), states) -> (logits (1, V), new states)                # must not mutate input
  forward(ids) -> (final_hidden, logits)
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mamba3 import reference_torch as R
from tests._checks import angle_rms, check, info, max_abs, rel_rms, unwrap_like

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "tests" / "golden" / "siso-187m"
HAVE_GOLDEN = (GOLDEN / "decode_trimmed.npz").exists()

STATE_FIELDS = ("angle", "ssm", "k", "v")
N_PROMPT, N_STEPS = 32, 64


@dataclass(frozen=True)
class GoldenSpec:
    """Which checkpoint and golden set a binding runs against, and what that golden set supports."""
    model: str                      # "siso-187m" | "mimo-187m"
    decode_mode: str                # "step" (CUDA step kernel) | "prefill_snapshots" (see docstring)
    assert_raw_prefill_state: bool  # raw angle / ssm at the 5x tier (SISO); else info rows
    angle_inc_steps: tuple          # steps where the angle increment vs golden is asserted
    # one-step cross checks from golden states: (from tag, to tag, token index, assert angle?)
    cross_steps: tuple

    @property
    def dir(self) -> Path:
        return ROOT / "tests" / "golden" / self.model

    @property
    def torch_weights(self) -> Path:
        return ROOT / "weights" / self.model

    @property
    def mlx_weights(self) -> Path:
        return ROOT / "weights" / f"{self.model}-mlx"

    def available(self, mlx: bool = False) -> bool:
        w = (self.mlx_weights / "model.safetensors") if mlx else (self.torch_weights / "pytorch_model.bin")
        return HAVE_GOLDEN and (self.dir / "decode_trimmed.npz").exists() and w.exists()


SISO_SPEC = GoldenSpec("siso-187m", "step", True, (0, 1), (("prefill", "step000", N_PROMPT, True),))
MIMO_SPEC = GoldenSpec("mimo-187m", "prefill_snapshots", False, (1,),
                       (("prefill", "step000", N_PROMPT, False), ("step000", "step001", N_PROMPT + 1, True)))


def key(name: str) -> str:
    return name.replace(".", "__")


# --------------------------------------------------------------------------------------
# Fixtures (module scope: each expensive run happens once per binding module)
# --------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def spec():
    return SISO_SPEC


@pytest.fixture(scope="module")
def decode_npz(spec):
    return np.load(spec.dir / "decode_trimmed.npz")


@pytest.fixture(scope="module")
def floor():
    """EPS from the SISO golden step-vs-parallel pair (the only two-path pair; see MIMO notes)."""
    d = np.load(GOLDEN / "decode_trimmed.npz")
    sl = d["step_logits"].astype(np.float64)
    pl = d["parallel_logits"].astype(np.float64)
    return {"abs": max_abs(sl, pl), "rel": rel_rms(sl, pl)}


@pytest.fixture(scope="module")
def text(backend, spec):
    z = np.load(spec.dir / "layers_text.npz")
    rec, final_hidden, logits = backend.text_forward(z["input_ids"])
    return z, rec, final_hidden, logits


@pytest.fixture(scope="module")
def decode_run(backend, decode_npz):
    """Our prefill on the 32-token prompt, then 64 single-token steps fed the golden ids."""
    ids = decode_npz["all_ids"]
    prefill_logits, states = backend.prefill(ids[:, :N_PROMPT])
    prefill_states = states
    step_states, step_logits = [], []
    for s in range(N_STEPS):
        lg, states = backend.step(ids[:, N_PROMPT + s], states)
        step_states.append(states)
        step_logits.append(lg[0])
    return prefill_logits, prefill_states, step_states, torch.stack(step_logits)


def golden_states(npz, tag: str, cfg) -> list[R.LayerState]:
    return [R.LayerState(*(torch.from_numpy(npz[f"{tag}__L{i}_{f}"]).float() for f in STATE_FIELDS))
            for i in range(cfg.n_layer)]


def check_state(name: str, ours: R.LayerState, npz, tag: str, layer: int, tol: float):
    """Raw comparison of all four states (used when starting from golden states)."""
    for f in STATE_FIELDS:
        gold = npz[f"{tag}__L{layer}_{f}"]
        if f == "angle":
            check(f"{name} {f}", "rms rad", angle_rms(ours.angle, gold), tol)
        else:
            check(f"{name} {f}", "relRMS", rel_rms(getattr(ours, f), gold), tol)


def unrotate_k(cfg, k, angle) -> torch.Tensor:
    """Undo the data-dependent RoPE on k (B, R, H, N) using angle (B, H, S)."""
    return R.rotate(cfg, torch.as_tensor(k).double(), -torch.as_tensor(angle).double()[:, None])


def unrotate_ssm(cfg, ssm, angle) -> torch.Tensor:
    """ssm (B, H, P, N) de-rotated along N by its own angle state (B, H, S). The state is
    Σ_s decay·x_s⊗R(θ_s)k_s, so R(-θ_t)·state depends only on relative angles θ_s - θ_t:
    unchanged by any drift common to all tokens' angles."""
    return R.rotate(cfg, torch.as_tensor(ssm).double(), -torch.as_tensor(angle).double()[:, :, None])


def state_errors(cfg, ours: R.LayerState, ours_prev_angle, npz, tag: str, prev_tag: str | None, layer: int) -> dict:
    """Errors for one layer's state, split into what this step computed vs what was integrated.

    Returns relRMS / rms-rad values keyed by: angle_inc, k_unrot, v, ssm, ssm_unrot, angle_raw, k_raw.
    """
    g = {f: npz[f"{tag}__L{layer}_{f}"] for f in STATE_FIELDS}
    out = {
        "k_unrot": rel_rms(unrotate_k(cfg, ours.k, ours.angle), unrotate_k(cfg, g["k"], g["angle"])),
        "v": rel_rms(ours.v, g["v"]),
        "ssm": rel_rms(ours.ssm, g["ssm"]),
        "ssm_unrot": rel_rms(unrotate_ssm(cfg, ours.ssm, ours.angle), unrotate_ssm(cfg, g["ssm"], g["angle"])),
        "angle_raw": angle_rms(ours.angle, g["angle"]),
        "k_raw": rel_rms(ours.k, g["k"]),
    }
    if prev_tag is not None:
        inc_ours = ours.angle.double() - ours_prev_angle.double()
        inc_gold = unwrap_like(torch.from_numpy(g["angle"]).double()
                               - torch.from_numpy(npz[f"{prev_tag}__L{layer}_angle"]).double(), inc_ours)
        out["angle_inc"] = rel_rms(inc_ours, inc_gold)
    return out


# --------------------------------------------------------------------------------------
# 1. Embedding
# --------------------------------------------------------------------------------------

def test_01_embedding(backend, text):
    z, rec, _, _ = text
    check(f"[{backend.name}] embedding out", "maxabs",
          max_abs(rec["backbone.embedding.out0"], z[key("backbone.embedding.out0")]), 0.0)


# --------------------------------------------------------------------------------------
# 2. Layer-0 in_proj
# --------------------------------------------------------------------------------------

def test_02_layer0_in_proj(backend, text, floor):
    z, rec, _, _ = text
    pre = "backbone.layers.0.mixer"
    n = backend.name
    # Isolated: the golden (bf16) input through our in_proj.
    iso = backend.iso_in_proj(z[key(f"{pre}.in_proj.in0")])
    check(f"[{n}] L0 in_proj (golden input)", "relRMS", rel_rms(iso, z[key(f"{pre}.in_proj.out0")]), floor["rel"] / 4)
    # End-to-end: our own normed input (fused add+norm of the embedding).
    check(f"[{n}] L0 mixer input = norm(emb)", "relRMS", rel_rms(rec[f"{pre}.in0"], z[key(f"{pre}.in0")]), floor["rel"])
    check(f"[{n}] L0 in_proj (own input)", "relRMS", rel_rms(rec[f"{pre}.in_proj.out0"], z[key(f"{pre}.in_proj.out0")]), floor["rel"])


# --------------------------------------------------------------------------------------
# 3. B_norm / C_norm
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("which", ["B", "C"])
def test_03_layer0_bc_norm(backend, text, floor, which):
    z, rec, _, _ = text
    pre = f"backbone.layers.0.mixer.{which}_norm"
    n = backend.name
    iso = backend.iso_norm(which, z[key(f"{pre}.in0")])
    check(f"[{n}] L0 {which}_norm (golden input)", "relRMS", rel_rms(iso, z[key(f"{pre}.out0")]), floor["rel"] / 4)
    check(f"[{n}] L0 {which}_norm in (own)", "relRMS", rel_rms(rec[f"{pre}.in0"], z[key(f"{pre}.in0")]), floor["rel"])
    check(f"[{n}] L0 {which}_norm out (own)", "relRMS", rel_rms(rec[f"{pre}.out0"], z[key(f"{pre}.out0")]), floor["rel"])


# --------------------------------------------------------------------------------------
# 4. Layer-0 decode states after step 0, starting from the golden prefill states
# --------------------------------------------------------------------------------------

def _cross_step(backend, npz, spec, src, dst, tok, assert_angle, floor, layers):
    """One step() from golden states `src` on all_ids[tok], compared with golden `dst`. For MIMO,
    `dst` comes from the CUDA prefill kernel, so this is our step vs CUDA prefill (the only
    CUDA-anchored check of MIMO decode)."""
    _, states = backend.step(npz["all_ids"][:, tok], golden_states(npz, src, backend.cfg))
    for i in layers:
        name = f"[{backend.name}] L{i} {dst} (golden {src} in)"
        for f in STATE_FIELDS:
            gold = npz[f"{dst}__L{i}_{f}"]
            if f == "angle":
                val = angle_rms(states[i].angle, gold)
                if assert_angle:
                    check(f"{name} {f}", "rms rad", val, floor["rel"])
                else:
                    info(f"{name} {f} (golden len-32 offset, see docstring)", "rms rad", val)
            else:
                check(f"{name} {f}", "relRMS", rel_rms(getattr(states[i], f), gold), floor["rel"])


def test_04_layer0_step0_from_golden_prefill(backend, decode_npz, floor, spec):
    """Isolates the step update: golden states in, one token, compare states out.

    Layer 0's input depends only on the token (embedding -> norm), so this does not depend
    on any other layer.
    """
    for src, dst, tok, assert_angle in spec.cross_steps:
        _cross_step(backend, decode_npz, spec, src, dst, tok, assert_angle, floor, [0])


# --------------------------------------------------------------------------------------
# 5. All layers: prefill states, then all 64 free-running steps (states + logits)
# --------------------------------------------------------------------------------------

def test_05a_all_layers_step0_from_golden_prefill(backend, decode_npz, floor, spec):
    for src, dst, tok, assert_angle in spec.cross_steps:
        _cross_step(backend, decode_npz, spec, src, dst, tok, assert_angle, floor, range(backend.cfg.n_layer))


def test_05b_all_layers_prefill_states(backend, decode_npz, decode_run, floor, spec):
    _, prefill_states, _, _ = decode_run
    raw = check if spec.assert_raw_prefill_state else (lambda n, m, v, tol: info(n, m, v))
    for i in range(backend.cfg.n_layer):
        st, name = prefill_states[i], f"[{backend.name}] L{i} prefill (own)"
        e = state_errors(backend.cfg, st, None, decode_npz, "prefill", None, i)
        check(f"{name} k de-rotated", "relRMS", e["k_unrot"], floor["rel"])
        check(f"{name} v", "relRMS", e["v"], floor["rel"])
        check(f"{name} ssm de-rotated", "relRMS", e["ssm_unrot"], 5 * floor["rel"])
        raw(f"{name} angle", "rms rad", e["angle_raw"], 5 * floor["rel"])
        raw(f"{name} ssm", "relRMS", e["ssm"], 5 * floor["rel"])
        info(f"{name} k raw", "relRMS", e["k_raw"])


def test_05c_all_layers_all_steps_states(backend, decode_npz, decode_run, floor, spec):
    """Free-running from our own prefill, all 12 layers x 64 steps, compared at the steps kept in
    the trimmed golden file. The angle increment needs the previous step's golden state too, so it
    is checked only at steps 0 (vs prefill) and 1. Fails at the first (step, layer, quantity) over
    tolerance, then reports the worst case per quantity."""
    _, prefill_states, step_states, _ = decode_run
    kept = [int(s) for s in decode_npz["kept_steps"]]
    tols = {"angle_inc": floor["rel"], "k_unrot": floor["rel"], "v": floor["rel"], "ssm_unrot": 5 * floor["rel"]}
    if spec.assert_raw_prefill_state:
        tols["ssm"] = 5 * floor["rel"]
    worst = {}
    for s in kept:
        has_prev = s == 0 or (s - 1) in kept
        prev_tag = None if not has_prev else ("prefill" if s == 0 else f"step{s - 1:03d}")
        prev_states = prefill_states if s == 0 else step_states[s - 1]
        for i in range(backend.cfg.n_layer):
            e = state_errors(backend.cfg, step_states[s][i], prev_states[i].angle, decode_npz, f"step{s:03d}", prev_tag, i)
            if "angle_inc" in e and s not in spec.angle_inc_steps:
                e["angle_inc (not asserted)"] = e.pop("angle_inc")
            for q, v in e.items():
                if q in tols:
                    assert v <= tols[q], f"first divergence: step {s} layer {i} {q}: {v:.4e} > {tols[q]:.4e}"
                if v > worst.get(q, (-1.0,))[0]:
                    worst[q] = (v, i, s)
    for q, tol in tols.items():
        v, i, s = worst[q]
        check(f"[{backend.name}] steps {kept} worst {q} (L{i}, step {s})", "relRMS", v, tol)
    for q, metric in (("angle_raw", "rms rad"), ("k_raw", "relRMS"), ("ssm", "relRMS"),
                      ("angle_inc (not asserted)", "relRMS")):
        if q in tols or q not in worst:
            continue
        v, i, s = worst[q]
        info(f"[{backend.name}] steps {kept} worst {q} drift (L{i}, step {s})", metric, v)


def test_05d_step_logits(backend, decode_npz, decode_run, floor, spec):
    """step_logits[s] predicts position 32+s. [0] comes from the prefill; [s>=1] from our step s-1.
    MIMO: no step kernel run, so compare with parallel_logits only; tokens are fixed, not greedy."""
    prefill_logits, _, _, our_steps = decode_run
    ours = torch.cat([prefill_logits[0, -1:], our_steps[:-1]])  # (64, V)
    n = backend.name
    par = decode_npz["parallel_logits"].astype(np.float32)
    if spec.decode_mode == "step":
        gold = decode_npz["step_logits"].astype(np.float32)
        check(f"[{n}] decode logits vs step_logits", "maxabs", max_abs(ours, gold), floor["abs"])
        check(f"[{n}] decode logits vs step_logits", "relRMS", rel_rms(ours, gold), floor["rel"])
    else:
        check(f"[{n}] decode logits vs parallel_logits", "relRMS", rel_rms(ours, par), floor["rel"])
    check(f"[{n}] decode logits vs parallel_logits", "maxabs", max_abs(ours, par), floor["abs"])
    if spec.decode_mode == "step":
        greedy = ours.argmax(-1).numpy()
        assert (greedy == decode_npz["all_ids"][0, N_PROMPT:]).all(), "greedy tokens differ from golden"


# --------------------------------------------------------------------------------------
# 6. Per-block out0 / out1 on the text prompt
# --------------------------------------------------------------------------------------

def test_06_block_outputs(backend, text, floor):
    z, rec, _, _ = text
    for i in range(backend.cfg.n_layer):
        for s in ("out0", "out1"):
            n = f"backbone.layers.{i}.{s}"
            check(f"[{backend.name}] L{i} block {s}", "relRMS", rel_rms(rec[n], z[key(n)]), floor["rel"])


def test_06b_layer0_submodules(backend, text, floor):
    """Remaining layer-0 submodule outputs, for localization if test_06 fails at L0."""
    z, rec, _, _ = text
    pre = "backbone.layers.0"
    for n in ("mixer.out_proj.in0", "mixer.out0", "mlp.in0", "mlp.fc1.out0", "mlp.fc2.in0", "mlp.out0"):
        check(f"[{backend.name}] L0 {n}", "relRMS", rel_rms(rec[f"{pre}.{n}"], z[key(f"{pre}.{n}")]), floor["rel"])


# --------------------------------------------------------------------------------------
# 7. lm_head input and logits on the text prompt
# --------------------------------------------------------------------------------------

def test_07_lm_head(backend, text, floor):
    z, _, final_hidden, logits = text
    n = backend.name
    check(f"[{n}] lm_head in (final_hidden)", "relRMS", rel_rms(final_hidden, z["lm_head__in0"]), floor["rel"])
    check(f"[{n}] text logits", "maxabs", max_abs(logits, z["logits"]), floor["abs"])
    check(f"[{n}] text logits", "relRMS", rel_rms(logits, z["logits"]), floor["rel"])


# --------------------------------------------------------------------------------------
# 8. forward_len128: final_hidden and NLL
# --------------------------------------------------------------------------------------

def test_08_forward_len128(backend, floor, spec):
    f = np.load(spec.dir / "forward_len128.npz")
    ids = f["input_ids"]
    final_hidden, logits = backend.forward(ids)
    n = backend.name
    check(f"[{n}] len128 final_hidden", "relRMS", rel_rms(final_hidden, f["final_hidden"]), floor["rel"])
    nll = F.cross_entropy(logits[0, :-1].double(), torch.from_numpy(ids[0, 1:]), reduction="none")
    check(f"[{n}] len128 nll", "maxabs", max_abs(nll, f["nll"]), 2 * floor["abs"])
