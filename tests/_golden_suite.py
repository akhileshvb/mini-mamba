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

Aggregation rule (every per-position check)
-------------------------------------------
EPS is an aggregate over 64 positions x the vocab, so it bounds aggregates, not single positions:
per-position errors are heavy-tailed (single positions of final_hidden reach 4-5e-2 vs ~1.1e-2
aggregate, in both models). Every state check that compares positions (prefill + kept steps, or
several cross steps) asserts, per layer and quantity, the error aggregated over its positions,
sqrt(Σ‖err‖² / Σ‖ref‖²), and reports the worst single position as an info row
(check_aggregated).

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
  logits on random tokens: relRMS <= the random-token floor (fixture random_token_floor): the
             max over the SISO random-id golden files within the 2048 training context
             (forward_len{128,1024,2048}, logits_last32) of relRMS(torch fp32 reference, golden),
             ~3.3e-2. EPS was measured on SISO's greedy decode, whose logits are larger and more
             peaked; on random-token contexts the same CUDA rounding is a larger relative error
             (SISO's own reference is 2.4-3.3e-2 from golden there). Applies wherever logits are
             compared on random tokens (MIMO's decode). Max-abs on random tokens is heavy-tailed and
             reported only; instead top-1 agreement >= the SISO min on the same files, and mean
             KL(golden || our step path) <= 1.05 x KL(golden || torch fp32 parallel) at the
             same positions (MIMO decode: the CUDA noise at those positions is 9.77e-4, above
             the forward-file maxima: SISO 6.0e-4, MIMO 9.6e-4, which are reported).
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
  * Greedy check (05d) does not apply: the decode tokens are a fixed sequence of random ids, so the
    decode logits use the random-token floor.
  * Raw prefill angle / ssm. MIMO's layer 11 rotates ~2.4 rad per token (rms), so after 32 tokens
    the unwrapped angle is ~77 rad and a 0.4% relative (bf16-level) integration error is 0.34 rad;
    ssm, stored in the rotated frame, inherits it (17% raw). The fixed 5x EPS rad tier assumes
    SISO-sized angles. What a frame drift cannot change is ssm de-rotated by its own angle
    (only relative angles θ_s - θ_t remain; see eval/angle_drift.py `offset`): that is asserted at
    5x EPS for both models ("ssm_unrot"); raw angle / ssm are info rows for MIMO.
  * The length-32 golden snapshot is unreliable (README "Golden data notes",
    scripts/mimo_golden_consistency.py): stepping our step() from it gives a 1-token angle error
    3-11x the 33->34 error in layers 4-11, and the excess does not grow with span length (a fixed
    offset of that run, not our increment). So the angle increment is asserted on 33->34 only, the
    cross step from the length-33 state is the CUDA anchor for MIMO decode (asserted in full), and
    the cross step from the length-32 state is info only.

Backend interface (all tensors returned as torch tensors; states as reference_torch.LayerState):
  name: str; cfg: Config
  text_forward(ids) -> (record {name: tensor}, final_hidden, logits)     # golden-file names
  iso_in_proj(x) -> layer-0 in_proj output for input x
  iso_norm(which, x) -> layer-0 {B,C}_norm output for input x
  prefill(ids) -> (logits (1, L, V), states)
  step(token (1,), states) -> (logits (1, V), new states)                # must not mutate input
  forward(ids) -> (final_hidden, logits)
"""

import math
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
    decode_tokens: str              # "greedy" (SISO) | "random" (MIMO: fixed random ids)
    assert_raw_prefill_state: bool  # raw angle / ssm at the 5x tier (SISO); else info rows
    angle_inc_steps: tuple          # steps where the angle increment vs golden is asserted
    # one-step cross checks from golden states: (from tag, to tag, token index, reliable golden source?)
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


SISO_SPEC = GoldenSpec("siso-187m", "step", "greedy", True, (0, 1), (("prefill", "step000", N_PROMPT, True),))
MIMO_SPEC = GoldenSpec("mimo-187m", "prefill_snapshots", "random", False, (1,),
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


RANDOM_FLOOR_LENS = (128, 1024, 2048)


def kl_and_top1(ours, gold) -> tuple[float, float]:
    """Mean over positions of KL(softmax(gold) || softmax(ours)), and the fraction of positions
    whose argmax agrees. ours, gold: (positions, V) logits."""
    a = torch.log_softmax(torch.as_tensor(np.asarray(ours) if not isinstance(ours, torch.Tensor) else ours).double(), -1)
    g = torch.log_softmax(torch.as_tensor(np.asarray(gold)).double().reshape(a.shape), -1)
    kl = (g.exp() * (g - a)).sum(-1).mean().item()
    return kl, (a.argmax(-1) == g.argmax(-1)).double().mean().item()


def _random_floor(spec: "GoldenSpec") -> dict:
    """torch fp32 reference vs `spec`'s random-id golden files inside the 2048 training context
    (forward_len{128,1024,2048}, logits_last32): max relRMS, max mean KL(golden || ours), min top-1
    agreement. ~30 s."""
    cfg, p = R.load_model(spec.torch_weights)
    rel, kl, top1 = {}, {}, {}
    for L in RANDOM_FLOOR_LENS:
        f = np.load(spec.dir / f"forward_len{L}.npz")
        fh, _, _ = R.forward(cfg, p, torch.from_numpy(f["input_ids"]), logits=False)
        ours = fh[0, -32:] @ p["lm_head.weight"].T
        rel[L] = rel_rms(ours, f["logits_last32"][0])
        kl[L], top1[L] = kl_and_top1(ours, f["logits_last32"][0])
        for k, v in (("relRMS", rel[L]), ("KL", kl[L]), ("top1", top1[L])):
            info(f"[floor] {spec.model} torch-fp32 vs golden, random-token logits, len{L} last 32", k, v)
    return {"rel": max(rel.values()), "kl": max(kl.values()), "top1": min(top1.values())}


@pytest.fixture(scope="session")
def random_token_floor():
    """Tolerances for logits on random-token contexts (see "Logits on random tokens"), from the
    SISO random-id golden files."""
    return _random_floor(SISO_SPEC)


@pytest.fixture(scope="session")
def mimo_random_token_floor():
    """The same measurement on MIMO's own random-id golden files: MIMO's CUDA noise floor. Used for
    the MIMO decode KL (see "Logits on random tokens")."""
    return _random_floor(MIMO_SPEC)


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


def unrotate_k(cfg, k, angle) -> torch.Tensor:
    """Undo the data-dependent RoPE on k (B, R, H, N) using angle (B, H, S)."""
    return R.rotate(cfg, torch.as_tensor(k).double(), -torch.as_tensor(angle).double()[:, None])


def unrotate_ssm(cfg, ssm, angle) -> torch.Tensor:
    """ssm (B, H, P, N) de-rotated along N by its own angle state (B, H, S). The state is
    Σ_s decay·x_s⊗R(θ_s)k_s, so R(-θ_t)·state depends only on relative angles θ_s - θ_t:
    unchanged by any drift common to all tokens' angles."""
    return R.rotate(cfg, torch.as_tensor(ssm).double(), -torch.as_tensor(angle).double()[:, :, None])


def _sq(a, b) -> tuple[float, float]:
    """(Σ|a-b|², Σ|b|²): the parts of relRMS, so errors can be aggregated over positions."""
    a, b = torch.as_tensor(np.asarray(a) if not isinstance(a, torch.Tensor) else a).double(), \
        torch.as_tensor(np.asarray(b) if not isinstance(b, torch.Tensor) else b).double()
    b = b.reshape(a.shape)
    return float((a - b).square().sum()), float(b.square().sum())


def _sq_angle(a, b) -> tuple[float, float]:
    """(Σ circular err², count): the parts of an rms-rad error."""
    a, b = torch.as_tensor(a).double(), torch.as_tensor(np.asarray(b)).double().reshape(torch.as_tensor(a).shape)
    d = torch.remainder(a - b + math.pi, 2 * math.pi) - math.pi
    return float(d.square().sum()), float(d.numel())


def state_error_parts(cfg, ours: R.LayerState, ours_prev_angle, npz, tag: str, prev_tag: str | None,
                      layer: int) -> dict:
    """Error parts for one layer's state at one position, keyed by: angle_inc, k_unrot, v, ssm,
    ssm_unrot, k_raw (relRMS parts) and angle_raw (rms-rad parts)."""
    g = {f: npz[f"{tag}__L{layer}_{f}"] for f in STATE_FIELDS}
    out = {
        "k_unrot": _sq(unrotate_k(cfg, ours.k, ours.angle), unrotate_k(cfg, g["k"], g["angle"])),
        "v": _sq(ours.v, g["v"]),
        "ssm": _sq(ours.ssm, g["ssm"]),
        "ssm_unrot": _sq(unrotate_ssm(cfg, ours.ssm, ours.angle), unrotate_ssm(cfg, g["ssm"], g["angle"])),
        "angle_raw": _sq_angle(ours.angle, g["angle"]),
        "k_raw": _sq(ours.k, g["k"]),
    }
    if prev_tag is not None:
        inc_ours = ours.angle.double() - ours_prev_angle.double()
        inc_gold = unwrap_like(torch.from_numpy(g["angle"]).double()
                               - torch.from_numpy(npz[f"{prev_tag}__L{layer}_angle"]).double(), inc_ours)
        out["angle_inc"] = _sq(inc_ours, inc_gold)
    return out


def _value(parts: tuple[float, float]) -> float:
    return math.sqrt(parts[0] / parts[1])


def state_errors(cfg, ours, ours_prev_angle, npz, tag, prev_tag, layer) -> dict:
    """state_error_parts as values: relRMS, or rms rad for angle_raw."""
    return {q: _value(v) for q, v in state_error_parts(cfg, ours, ours_prev_angle, npz, tag, prev_tag, layer).items()}


def check_aggregated(name: str, rows: dict, metric: str, tol: float, assert_it: bool = True) -> None:
    """The aggregation rule for per-position checks. rows: {layer: [(position label, parts)]}.

    Per layer, the error aggregated over its positions (sqrt(Σ err² / Σ ref²)) is asserted against
    tol, layers in order so the first failing layer localizes. The worst layer's aggregate is
    recorded as the check; the worst single (layer, position) is reported as info."""
    agg = {}
    for layer, items in rows.items():
        e, r = sum(p[0] for _, p in items), sum(p[1] for _, p in items)
        agg[layer] = math.sqrt(e / r)
        if assert_it:
            assert agg[layer] <= tol, f"first divergence: L{layer} {name} (aggregate) {agg[layer]:.4e} > {tol:.4e}"
    worst = max(agg, key=agg.get)
    labels = sorted({lab for items in rows.values() for lab, _ in items})
    row = f"{name}, worst layer L{worst}, aggregate over {len(labels)} position(s)"
    (check(row, metric, agg[worst], tol) if assert_it else info(row, metric, agg[worst]))
    v, layer, lab = max((_value(p), layer, lab) for layer, items in rows.items() for lab, p in items)
    info(f"{name}, worst single position (L{layer}, {lab})", metric, v)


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
# 4. Decode states after one step from golden states
# --------------------------------------------------------------------------------------

def _cross_steps(backend, npz, spec, floor, layers):
    """One step() from golden states `src` on all_ids[tok], compared with golden `dst`, for every
    cross step in the spec. For MIMO, `dst` comes from the CUDA prefill kernel, so this is our step
    vs CUDA prefill (the only CUDA-anchored check of MIMO decode). Reliable cross steps are asserted
    (all four states <= EPS, aggregated per layer over the reliable ones); an unreliable golden
    source (MIMO's length-32 snapshot, see README) is reported as info only."""
    rows = {}
    for src, dst, tok, reliable in spec.cross_steps:
        _, states = backend.step(npz["all_ids"][:, tok], golden_states(npz, src, backend.cfg))
        for i in layers:
            for f in STATE_FIELDS:
                gold = npz[f"{dst}__L{i}_{f}"]
                parts = _sq_angle(states[i].angle, gold) if f == "angle" else _sq(getattr(states[i], f), gold)
                if reliable:
                    rows.setdefault(f, {}).setdefault(i, []).append((f"{src}->{dst}", parts))
                else:
                    info(f"[{backend.name}] L{i} {dst} (golden {src} in, unreliable snapshot) {f}",
                         "rms rad" if f == "angle" else "relRMS", _value(parts))
    for f, r in rows.items():
        check_aggregated(f"[{backend.name}] one step from golden state: {f}", r,
                         "rms rad" if f == "angle" else "relRMS", floor["rel"])


def test_04_layer0_step0_from_golden_prefill(backend, decode_npz, floor, spec):
    """Isolates the step update: golden states in, one token, compare states out.

    Layer 0's input depends only on the token (embedding -> norm), so this does not depend
    on any other layer.
    """
    _cross_steps(backend, decode_npz, spec, floor, [0])


# --------------------------------------------------------------------------------------
# 5. All layers: prefill states, then all 64 free-running steps (states + logits)
# --------------------------------------------------------------------------------------

def test_05a_all_layers_step0_from_golden_prefill(backend, decode_npz, floor, spec):
    _cross_steps(backend, decode_npz, spec, floor, range(backend.cfg.n_layer))


def _own_rows(backend, decode_npz, decode_run):
    """{quantity: {layer: [(position label, parts)]}} for our prefill state and our free-running
    states at every step kept in the golden file. The angle increment needs the previous golden
    state, so it exists only at steps 0 (vs prefill) and those whose step - 1 is kept."""
    _, prefill_states, step_states, _ = decode_run
    kept = [int(s) for s in decode_npz["kept_steps"]]
    positions = [("prefill", "prefill", prefill_states, None, None)]
    for s in kept:
        prev_tag = "prefill" if s == 0 else (f"step{s - 1:03d}" if s - 1 in kept else None)
        positions.append((f"step {s}", f"step{s:03d}", step_states[s],
                          prefill_states if s == 0 else step_states[s - 1], prev_tag))
    rows = {}
    for label, tag, states, prev, prev_tag in positions:
        for i in range(backend.cfg.n_layer):
            parts = state_error_parts(backend.cfg, states[i], None if prev is None else prev[i].angle,
                                      decode_npz, tag, prev_tag, i)
            for q, v in parts.items():
                rows.setdefault(q, {}).setdefault(i, []).append((label, v))
    return rows


def test_05b_all_layers_token_local_states(backend, decode_npz, decode_run, floor, spec):
    """What each step computes from the current token, from our own prefill + free-running steps:
    k de-rotated, v, angle increment. <= EPS, aggregated per layer over positions (prefill and the
    kept steps; for the increment, spec.angle_inc_steps)."""
    rows = _own_rows(backend, decode_npz, decode_run)
    n = backend.name
    check_aggregated(f"[{n}] own run: k de-rotated", rows["k_unrot"], "relRMS", floor["rel"])
    check_aggregated(f"[{n}] own run: v", rows["v"], "relRMS", floor["rel"])
    inc = rows["angle_inc"]
    asserted = {i: [(lab, p) for lab, p in items if int(lab.split()[1]) in spec.angle_inc_steps]
                for i, items in inc.items()}
    check_aggregated(f"[{n}] own run: angle increment (steps {list(spec.angle_inc_steps)})", asserted,
                     "relRMS", floor["rel"])
    other = {i: [(lab, p) for lab, p in items if int(lab.split()[1]) not in spec.angle_inc_steps]
             for i, items in inc.items()}
    if any(other.values()):
        check_aggregated(f"[{n}] own run: angle increment (other steps, unreliable golden)", other,
                         "relRMS", floor["rel"], assert_it=False)


def test_05c_all_layers_integrated_states(backend, decode_npz, decode_run, floor, spec):
    """Integrated states from our own prefill + free-running steps. ssm de-rotated <= 5x EPS
    (aggregated per layer over positions). SISO also asserts raw ssm (aggregated) and the raw
    prefill angle (one snapshot, the fixed 32-token horizon); for MIMO those are info rows (frame
    drift, see "MIMO"). Raw angle / k drift over the steps are info rows."""
    rows = _own_rows(backend, decode_npz, decode_run)
    n, raw = backend.name, spec.assert_raw_prefill_state
    check_aggregated(f"[{n}] own run: ssm de-rotated", rows["ssm_unrot"], "relRMS", 5 * floor["rel"])
    check_aggregated(f"[{n}] own run: ssm raw", rows["ssm"], "relRMS", 5 * floor["rel"], assert_it=raw)
    prefill_angle = {i: [(lab, p) for lab, p in items if lab == "prefill"] for i, items in rows["angle_raw"].items()}
    check_aggregated(f"[{n}] own prefill: angle raw", prefill_angle, "rms rad", 5 * floor["rel"], assert_it=raw)
    steps_angle = {i: [(lab, p) for lab, p in items if lab != "prefill"] for i, items in rows["angle_raw"].items()}
    check_aggregated(f"[{n}] own steps: angle raw drift", steps_angle, "rms rad", 5 * floor["rel"], assert_it=False)
    check_aggregated(f"[{n}] own run: k raw drift", rows["k_raw"], "relRMS", floor["rel"], assert_it=False)


def test_05d_step_logits(backend, decode_npz, decode_run, floor, spec, request):
    """step_logits[s] predicts position 32+s. [0] comes from the prefill; [s>=1] from our step s-1.
    MIMO: no step kernel run, so compare with parallel_logits only; its decode tokens are random
    ids, so the relRMS tolerance is the random-token floor (see "Logits on random tokens")."""
    prefill_logits, _, _, our_steps = decode_run
    ours = torch.cat([prefill_logits[0, -1:], our_steps[:-1]])  # (64, V)
    n = backend.name
    par = decode_npz["parallel_logits"].astype(np.float32)
    if spec.decode_mode == "step":
        gold = decode_npz["step_logits"].astype(np.float32)
        check(f"[{n}] decode logits vs step_logits", "maxabs", max_abs(ours, gold), floor["abs"])
        check(f"[{n}] decode logits vs step_logits", "relRMS", rel_rms(ours, gold), floor["rel"])
    else:
        rel_tol = request.getfixturevalue("random_token_floor")["rel"] if spec.decode_tokens == "random" else floor["rel"]
        check(f"[{n}] decode logits vs parallel_logits ({spec.decode_tokens} tokens)", "relRMS",
              rel_rms(ours, par), rel_tol)
    if spec.decode_tokens == "greedy":
        greedy = ours.argmax(-1).numpy()
        assert (greedy == decode_npz["all_ids"][0, N_PROMPT:]).all(), "greedy tokens differ from golden"


@pytest.fixture(scope="module")
def decode_parallel_kl(spec):
    """KL(golden parallel_logits || torch fp32 exact parallel forward) at the 64 decode positions:
    the CUDA noise at exactly the positions test_05e scores (scripts/mimo_golden_consistency.py)."""
    cfg, p = R.load_model(spec.torch_weights)
    d = np.load(spec.dir / "decode_trimmed.npz")
    ids = torch.from_numpy(d["all_ids"][:, :N_PROMPT + N_STEPS - 1].astype(np.int64))
    fh, _, _ = R.forward(cfg, p, ids, logits=False)
    kl, _ = kl_and_top1(fh[0, N_PROMPT - 1:] @ p["lm_head.weight"].T, d["parallel_logits"])
    info(f"[floor] {spec.model} torch-fp32 parallel vs golden, 64 decode positions", "KL", kl)
    return kl


def test_05e_decode_logits_distribution(backend, decode_npz, decode_run, floor, spec, request):
    """The 64 decode positions vs parallel_logits beyond relRMS. Greedy tokens (SISO):
    max|Δlogit| <= EPS_ABS. Random tokens (MIMO): max-abs is reported only (heavy-tailed on random
    contexts). Asserted: (1) mean KL(golden || our step path) <= 1.05 x KL(golden || torch fp32
    exact parallel forward) at the same positions (fixture decode_parallel_kl): the step path may
    not add more than 5% to the CUDA noise there; (2) our own step path vs our own parallel forward
    of the same ids: relRMS <= EPS_REL; (3) top-1 agreement with golden >= the SISO random-token
    min. The KL against the forward-file floors (random_token_floor, mimo_random_token_floor) is
    reported."""
    prefill_logits, _, _, our_steps = decode_run
    ours = torch.cat([prefill_logits[0, -1:], our_steps[:-1]])
    par = decode_npz["parallel_logits"].astype(np.float32)
    n = backend.name
    if spec.decode_tokens == "greedy":
        check(f"[{n}] decode logits vs parallel_logits", "maxabs", max_abs(ours, par), floor["abs"])
        return
    rt = request.getfixturevalue("random_token_floor")
    kl, top1 = kl_and_top1(ours, par)
    info(f"[{n}] decode logits vs parallel_logits (random tokens, not asserted)", "maxabs", max_abs(ours, par))
    for fx in ("random_token_floor", "mimo_random_token_floor"):
        info(f"[{n}] decode KL(golden||ours) / {fx} KL (not asserted)", "ratio", kl / request.getfixturevalue(fx)["kl"])
    check(f"[{n}] decode logits vs parallel_logits (random tokens): 1 - top-1 agreement", "1-top1", 1 - top1, 1 - rt["top1"])
    check(f"[{n}] decode KL(golden||step) vs 1.05 x KL(golden||fp32 parallel), same positions", "KL", kl,
          1.05 * request.getfixturevalue("decode_parallel_kl"))
    ids = decode_npz["all_ids"][:, :N_PROMPT + N_STEPS - 1].astype(np.int64)
    _, own_par = backend.forward(ids)
    own_par = torch.as_tensor(np.asarray(own_par, dtype=np.float32) if not isinstance(own_par, torch.Tensor) else own_par.float())
    check(f"[{n}] own step path vs own parallel forward, 64 decode positions", "relRMS",
          rel_rms(ours, own_par[0, N_PROMPT - 1:]), floor["rel"])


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
