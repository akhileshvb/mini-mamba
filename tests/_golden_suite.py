"""Golden checks vs official CUDA outputs, shared by every implementation.

Binding: module defines module-scoped `backend` fixture (interface below), then
`from tests._golden_suite import *`. test_reference_golden.py binds fp32 torch reference (TorchBackend),
test_mlx_parity.py MLX under CUDA_BF16. Every test runs for SISO_SPEC and MIMO_SPEC (`spec_fixture`).
Tests run in pipeline order (embedding -> L0 in_proj -> B/C norm -> L0 step -> all layers/steps -> block
outputs -> lm_head -> forward_len128), so first failure localizes bug.

Tolerances: multiples of CUDA's own noise floor, SISO decode_trimmed.npz step vs parallel logits:
EPS_ABS = max|step_logits - parallel_logits|, EPS_REL = relRMS of same.
  exact         bf16->fp32 upcast + gather: 0
  single op     module fed golden input: relRMS <= EPS_REL/4 (one bf16 rounding ~EPS_REL/9)
  end-to-end    own activations / logits: relRMS <= EPS_REL, max|Δlogit| <= EPS_ABS, |ΔNLL| <= 2*EPS_ABS
  random tokens logits on random ids (MIMO decode): relRMS <= random_token_floor (max relRMS of torch
                fp32 vs SISO random-id golden files); top-1 >= SISO min there; mean KL(golden || step)
                <= 1.05x KL(golden || torch fp32 parallel) at same positions. Max-abs: info (heavy-tailed).
  states        angle as rms rad (δ rad rotation ~ relative δ on q/k).
                one step from golden states: all four <= EPS_REL.
                own prefill/steps: angle integrates correlated bf16 error, grows ~linearly in t, so
                assert per-step quantities: angle increment, de-rotated k, v <= EPS_REL; ssm and
                prefill angle <= 5*EPS_REL (empirical). Raw angle / k drift: info.
Per-position errors are heavy-tailed: state checks assert per-layer aggregate over positions,
sqrt(Σ‖err‖² / Σ‖ref‖²), worst single position as info row (check_aggregated).

MIMO: golden "step" states are CUDA prefills of lengths 33, 34, 48, 96 (no step kernel run), so
step_logits == parallel_logits and EPS is SISO's. Decode tokens are random ids: random-token tier, no
greedy check. Large per-token rotation makes raw angle / ssm frame drift, so those are info; ssm de-rotated
by own angle (only relative angles remain, eval/angles.py `offset`) asserted at 5*EPS_REL for both models.
Length-32 snapshot unreliable (README, scripts/mimo_golden_consistency.py): angle increment asserted on
33->34 only; cross step from length 33 asserted, from length 32 info only.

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
from tests._checks import _as_f64, check, info, max_abs, rel_rms, unwrap_like

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "tests" / "golden" / "siso-187m"
HAVE_GOLDEN = (GOLDEN / "decode_trimmed.npz").exists()

STATE_FIELDS = ("angle", "ssm", "k", "v")
N_PROMPT, N_STEPS = 32, 64


@dataclass(frozen=True)
class GoldenSpec:
    """Checkpoint and golden set a binding runs against, and what that set supports."""
    model: str                      # "siso-187m" | "mimo-187m"
    decode_mode: str                # "step" (CUDA step kernel) | "prefill_snapshots" (see module docstring)
    decode_tokens: str              # "greedy" (SISO) | "random" (MIMO: fixed random ids)
    assert_raw_prefill_state: bool  # raw angle / ssm at the 5x tier (SISO); else info rows
    angle_inc_steps: tuple          # steps where angle increment vs golden is asserted
    # one-step cross checks from golden states: (src tag, dst tag, token index, golden src reliable?)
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


def key(name: str) -> str:
    return name.replace(".", "__")


def spec_fixture(mlx: bool = False):
    """Module-scoped `spec` fixture over SISO and MIMO; skips model whose files are missing."""
    @pytest.fixture(scope="module", params=[SISO_SPEC, MIMO_SPEC], ids=lambda s: s.model)
    def spec(request):
        s = request.param
        if not (s.available() and (not mlx or s.available(mlx=True))):
            pytest.skip(f"needs weights/{s.model}" + ("{,-mlx}" if mlx else "") + f" and tests/golden/{s.model}")
        return s
    return spec


spec = spec_fixture()


@pytest.fixture(scope="module")
def decode_npz(spec):
    return np.load(spec.dir / "decode_trimmed.npz")


@pytest.fixture(scope="module")
def floor():
    """EPS from SISO golden step-vs-parallel pair (only two-path pair; see MIMO in module docstring)."""
    d = np.load(GOLDEN / "decode_trimmed.npz")
    sl = d["step_logits"].astype(np.float64)
    pl = d["parallel_logits"].astype(np.float64)
    return {"abs": max_abs(sl, pl), "rel": rel_rms(sl, pl)}


RANDOM_FLOOR_LENS = (128, 1024, 2048)


def kl_and_top1(ours, gold) -> tuple[float, float]:
    """Mean KL(softmax(gold) || softmax(ours)) over positions, and top-1 agreement fraction.
    ours, gold: (positions, V) logits."""
    a = torch.log_softmax(_as_f64(ours), -1)
    g = torch.log_softmax(_as_f64(gold).reshape(a.shape), -1)
    kl = (g.exp() * (g - a)).sum(-1).mean().item()
    return kl, (a.argmax(-1) == g.argmax(-1)).double().mean().item()


def _random_floor(spec: "GoldenSpec") -> dict:
    """torch fp32 reference vs `spec`'s random-id golden files within 2048 training context
    (forward_len{128,1024,2048}, logits_last32): max relRMS, max mean KL(golden || ours), min top-1. ~30 s."""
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
    """Tolerances for logits on random-token contexts, from SISO random-id golden files."""
    return _random_floor(SISO_SPEC)


@pytest.fixture(scope="session")
def mimo_random_token_floor():
    """Same on MIMO's own random-id golden files (MIMO's CUDA noise floor); MIMO decode KL reported vs it."""
    return _random_floor(MIMO_SPEC)


@pytest.fixture(scope="module")
def text(backend, spec):
    z = np.load(spec.dir / "layers_text.npz")
    rec, final_hidden, logits = backend.text_forward(z["input_ids"])
    return z, rec, final_hidden, logits


@pytest.fixture(scope="module")
def decode_run(backend, decode_npz):
    """Our prefill on 32-token prompt, then 64 single-token steps fed golden ids."""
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
    """Undo data-dependent RoPE on k (B, R, H, N) using angle (B, H, S)."""
    return R.rotate(cfg, torch.as_tensor(k).double(), -torch.as_tensor(angle).double()[:, None])


def unrotate_ssm(cfg, ssm, angle) -> torch.Tensor:
    """ssm (B, H, P, N) de-rotated along N by own angle state (B, H, S). State is
    Σ_s decay·x_s⊗R(θ_s)k_s, so R(-θ_t)·state depends only on θ_s - θ_t:
    unchanged by drift common to all tokens' angles."""
    return R.rotate(cfg, torch.as_tensor(ssm).double(), -torch.as_tensor(angle).double()[:, :, None])


def _sq(a, b) -> tuple[float, float]:
    """(Σ|a-b|², Σ|b|²): relRMS parts, so errors aggregate over positions."""
    a = _as_f64(a)
    b = _as_f64(b).reshape(a.shape)
    return float((a - b).square().sum()), float(b.square().sum())


def _sq_angle(a, b) -> tuple[float, float]:
    """(Σ circular err², count): rms-rad parts."""
    a, b = torch.as_tensor(a).double(), torch.as_tensor(np.asarray(b)).double().reshape(torch.as_tensor(a).shape)
    d = torch.remainder(a - b + math.pi, 2 * math.pi) - math.pi
    return float(d.square().sum()), float(d.numel())


def state_error_parts(cfg, ours: R.LayerState, ours_prev_angle, npz, tag: str, prev_tag: str | None,
                      layer: int) -> dict:
    """Error parts for one layer's state at one position: angle_inc, k_unrot, v, ssm, ssm_unrot, k_raw
    (relRMS parts), angle_raw (rms-rad parts)."""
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
    """Per-position check. rows: {layer: [(position label, parts)]}. Per-layer aggregate
    sqrt(Σ err² / Σ ref²) asserted against tol, layers in order so first failing layer localizes.
    Worst layer's aggregate recorded as the check; worst single (layer, position) as info."""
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


def test_01_embedding(backend, text):
    z, rec, _, _ = text
    check(f"[{backend.name}] embedding out", "maxabs",
          max_abs(rec["backbone.embedding.out0"], z[key("backbone.embedding.out0")]), 0.0)


def test_02_layer0_in_proj(backend, text, floor):
    z, rec, _, _ = text
    pre = "backbone.layers.0.mixer"
    n = backend.name
    # isolated: golden (bf16) input through our in_proj
    iso = backend.iso_in_proj(z[key(f"{pre}.in_proj.in0")])
    check(f"[{n}] L0 in_proj (golden input)", "relRMS", rel_rms(iso, z[key(f"{pre}.in_proj.out0")]), floor["rel"] / 4)
    # end-to-end: own normed input (fused add+norm of embedding)
    check(f"[{n}] L0 mixer input = norm(emb)", "relRMS", rel_rms(rec[f"{pre}.in0"], z[key(f"{pre}.in0")]), floor["rel"])
    check(f"[{n}] L0 in_proj (own input)", "relRMS", rel_rms(rec[f"{pre}.in_proj.out0"], z[key(f"{pre}.in_proj.out0")]), floor["rel"])


@pytest.mark.parametrize("which", ["B", "C"])
def test_03_layer0_bc_norm(backend, text, floor, which):
    z, rec, _, _ = text
    pre = f"backbone.layers.0.mixer.{which}_norm"
    n = backend.name
    iso = backend.iso_norm(which, z[key(f"{pre}.in0")])
    check(f"[{n}] L0 {which}_norm (golden input)", "relRMS", rel_rms(iso, z[key(f"{pre}.out0")]), floor["rel"] / 4)
    check(f"[{n}] L0 {which}_norm in (own)", "relRMS", rel_rms(rec[f"{pre}.in0"], z[key(f"{pre}.in0")]), floor["rel"])
    check(f"[{n}] L0 {which}_norm out (own)", "relRMS", rel_rms(rec[f"{pre}.out0"], z[key(f"{pre}.out0")]), floor["rel"])


def _cross_steps(backend, npz, spec, floor, layers):
    """One step() from golden states `src` on all_ids[tok] vs golden `dst`, per spec cross step. MIMO
    `dst` is CUDA prefill, so our step vs CUDA prefill (only CUDA anchor of MIMO decode). Reliable ones
    asserted (all four states <= EPS, aggregated per layer); unreliable source (MIMO length-32
    snapshot, off by a fixed offset: scripts/mimo_golden_consistency.py) info only."""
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
    """Isolates step update: golden states in, one token, states out. L0 input depends only on token."""
    _cross_steps(backend, decode_npz, spec, floor, [0])


def test_05a_all_layers_step0_from_golden_prefill(backend, decode_npz, floor, spec):
    _cross_steps(backend, decode_npz, spec, floor, range(backend.cfg.n_layer))


def _own_rows(backend, decode_npz, decode_run):
    """{quantity: {layer: [(position label, parts)]}} for our prefill and free-running states at each
    kept golden step. Angle increment needs previous golden state: only step 0 (vs prefill) and steps
    whose step - 1 is kept."""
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
    """Token-local quantities from own prefill + free-running steps: de-rotated k, v, angle increment
    <= EPS, aggregated per layer over positions (increment: spec.angle_inc_steps only)."""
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
    """Integrated states from own prefill + free-running steps: de-rotated ssm <= 5x EPS (per-layer
    aggregate). Raw ssm and raw prefill angle asserted for SISO, info for MIMO (frame drift). Raw
    angle / k drift over steps: info."""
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
    """step_logits[s] predicts position 32+s: [0] from prefill, [s>=1] from our step s-1. MIMO: no step
    kernel run, so vs parallel_logits only, random-token relRMS floor (decode tokens are random ids)."""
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
    """KL(golden parallel_logits || torch fp32 parallel forward) at 64 decode positions: CUDA noise at
    exactly the positions test_05e scores (scripts/mimo_golden_consistency.py)."""
    cfg, p = R.load_model(spec.torch_weights)
    d = np.load(spec.dir / "decode_trimmed.npz")
    ids = torch.from_numpy(d["all_ids"][:, :N_PROMPT + N_STEPS - 1].astype(np.int64))
    fh, _, _ = R.forward(cfg, p, ids, logits=False)
    kl, _ = kl_and_top1(fh[0, N_PROMPT - 1:] @ p["lm_head.weight"].T, d["parallel_logits"])
    info(f"[floor] {spec.model} torch-fp32 parallel vs golden, 64 decode positions", "KL", kl)
    return kl


def test_05e_decode_logits_distribution(backend, decode_npz, decode_run, floor, spec, request):
    """64 decode positions vs parallel_logits beyond relRMS. Greedy (SISO): max|Δlogit| <= EPS_ABS.
    Random tokens (MIMO): (1) mean KL(golden || step) <= 1.05x decode_parallel_kl (step path adds <= 5%
    to CUDA noise); (2) own step path vs own parallel forward relRMS <= EPS_REL; (3) top-1 >= SISO
    random-token min. Max-abs (heavy-tailed) and KL vs forward-file floors: info."""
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


def test_06_block_outputs(backend, text, floor):
    z, rec, _, _ = text
    for i in range(backend.cfg.n_layer):
        for s in ("out0", "out1"):
            n = f"backbone.layers.{i}.{s}"
            check(f"[{backend.name}] L{i} block {s}", "relRMS", rel_rms(rec[n], z[key(n)]), floor["rel"])


def test_06b_layer0_submodules(backend, text, floor):
    """Remaining L0 submodule outputs, to localize test_06 failure at L0."""
    z, rec, _, _ = text
    pre = "backbone.layers.0"
    for n in ("mixer.out_proj.in0", "mixer.out0", "mlp.in0", "mlp.fc1.out0", "mlp.fc2.in0", "mlp.out0"):
        check(f"[{backend.name}] L0 {n}", "relRMS", rel_rms(rec[f"{pre}.{n}"], z[key(f"{pre}.{n}")]), floor["rel"])


def test_07_lm_head(backend, text, floor):
    z, _, final_hidden, logits = text
    n = backend.name
    check(f"[{n}] lm_head in (final_hidden)", "relRMS", rel_rms(final_hidden, z["lm_head__in0"]), floor["rel"])
    check(f"[{n}] text logits", "maxabs", max_abs(logits, z["logits"]), floor["abs"])
    check(f"[{n}] text logits", "relRMS", rel_rms(logits, z["logits"]), floor["rel"])


def test_08_forward_len128(backend, floor, spec):
    f = np.load(spec.dir / "forward_len128.npz")
    ids = f["input_ids"]
    final_hidden, logits = backend.forward(ids)
    n = backend.name
    check(f"[{n}] len128 final_hidden", "relRMS", rel_rms(final_hidden, f["final_hidden"]), floor["rel"])
    nll = F.cross_entropy(logits[0, :-1].double(), torch.from_numpy(ids[0, 1:]), reduction="none")
    check(f"[{n}] len128 nll", "maxabs", max_abs(nll, f["nll"]), 2 * floor["abs"])
