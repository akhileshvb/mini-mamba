"""Native low-precision modes (Precision.NATIVE_BF16 / NATIVE_FP16) vs the MLX fp32 model.

Tolerances, derived from the golden noise floor like every other golden-level tolerance
---------------------------------------------------------------------------------------
EPS_REL / EPS_ABS = disagreement between the two CUDA bf16 paths (step_logits vs parallel_logits in
decode_trimmed.npz); see tests/_golden_suite.py.

  native_bf16: tol = EPS. EPS is the distance between TWO independent bf16 paths, sqrt(2)·σ_bf16.
               One bf16 path vs the fp32 center is ~σ_bf16 = EPS/sqrt(2), so EPS leaves sqrt(2)
               headroom. (Torch fp32 vs CUDA is 0.0153 on the same decode logits; native bf16 rounds
               a few more places than CUDA, e.g. the MLP gate.)
  native_fp16: tol = EPS/8. Rounding error scales with unit roundoff: fp16 has 2^-11 vs bf16's
               2^-8, a factor of 8 (measured bf16/fp16 error ratio: 6-9x on every quantity).

Within each mode the golden suite's tiers apply: activations, logits, per-step angle increment,
de-rotated k and v at 1x; ssm at the 5x accumulated tier; NLL max-abs at 2x EPS_ABS (NLL moves at
most 2·max|Δlogit|); raw angle and raw k drift reported, not asserted.
"""

import math
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mamba3 import model as M
from tests._checks import check, info, max_abs, rel_rms
from tests._golden_suite import GOLDEN, HAVE_GOLDEN, N_PROMPT, N_STEPS, STATE_FIELDS

ROOT = Path(__file__).resolve().parent.parent
MLX_WEIGHTS = ROOT / "weights" / "siso-187m-mlx"

pytestmark = pytest.mark.skipif(not (MLX_WEIGHTS / "model.safetensors").exists() or not HAVE_GOLDEN,
                                reason="needs weights/siso-187m-mlx and tests/golden")

MODES = {"native_bf16": (M.NATIVE_BF16, 1.0), "native_fp16": (M.NATIVE_FP16, 1 / 8)}


def f64(a) -> np.ndarray:
    return np.array(a.astype(mx.float32), dtype=np.float64)


def rr(a, b) -> float:
    return rel_rms(f64(a), f64(b))


@pytest.fixture(scope="module")
def floor():
    d = np.load(GOLDEN / "decode_trimmed.npz")
    sl, pl = d["step_logits"].astype(np.float64), d["parallel_logits"].astype(np.float64)
    return {"abs": max_abs(sl, pl), "rel": rel_rms(sl, pl)}


@pytest.fixture(scope="module")
def fp32_model():
    return M.load_model(MLX_WEIGHTS)


@pytest.fixture(scope="module", params=list(MODES), ids=list(MODES))
def mode(request, fp32_model):
    cfg, p32 = fp32_model
    prec, scale = MODES[request.param]
    return cfg, p32, M.cast_params(p32, prec), prec, scale


def test_storage_dtypes(mode):
    """2-D weights live in prec.dtype; small params, residual math and states stay fp32."""
    cfg, p32, p, prec, _ = mode
    for k, v in p.items():
        assert v.dtype == (prec.dtype if v.ndim == 2 else mx.float32), k
    ids = mx.array([[1, 2, 3, 4]])
    fh, lg, cache = M.forward_chunked(cfg, p, ids, prec=prec)
    assert lg.dtype == prec.dtype and fh.dtype == mx.float32
    _, lg, cache = M.step(cfg, p, ids[:, 0], cache, prec)
    assert lg.dtype == prec.dtype
    assert all(a.dtype == mx.float32 for st in cache for a in st.arrays())


def test_fp32_cast_is_identity(fp32_model):
    cfg, p32 = fp32_model
    p = M.cast_params(p32, M.FP32)
    assert all(np.array_equal(np.array(p[k]), np.array(p32[k])) for k in p32)


def test_text_forward(mode, floor):
    cfg, p32, p, prec, s = mode
    ids = mx.array(np.load(GOLDEN / "layers_text.npz")["input_ids"])
    r32, rn = {}, {}
    _, l32, _ = M.forward_chunked(cfg, p32, ids, record=r32)
    _, ln, _ = M.forward_chunked(cfg, p, ids, prec=prec, record=rn)
    for i in range(cfg.n_layer):
        for o in ("out0", "out1"):
            n = f"backbone.layers.{i}.{o}"
            check(f"[{prec.name} vs fp32] text L{i} block {o}", "relRMS", rr(rn[n], r32[n]), s * floor["rel"])
    check(f"[{prec.name} vs fp32] text logits", "relRMS", rr(ln, l32), s * floor["rel"])
    check(f"[{prec.name} vs fp32] text logits", "maxabs", max_abs(f64(ln), f64(l32)), s * floor["abs"])


def _unrotate_k(st: M.LayerState) -> mx.array:
    return M.rotate_pairwise(st.k.astype(mx.float32), -st.angle.astype(mx.float32)[:, None])




def test_decode_64_steps(mode, floor):
    """Chunked prefill of the golden 32-token prompt, then 64 steps fed the golden ids.

    State statistics are aggregated over the 64 steps per layer (relRMS of the stacked steps), the
    same kind of statistic as EPS itself (an aggregate over 64 positions). A max over 768 single-step
    statistics, each over only 24x32 values, would probe the extreme tail, which EPS does not
    describe. The worst single step is reported as info. Same rule for ssm, at the 5x accumulated
    tier (the aggregation rule of tests/_golden_suite.py)."""
    cfg, p32, p, prec, s = mode
    ids = mx.array(np.load(GOLDEN / "decode_trimmed.npz")["all_ids"])
    _, _, c32 = M.forward_chunked(cfg, p32, ids[:, :N_PROMPT])
    _, _, cn = M.forward_chunked(cfg, p, ids[:, :N_PROMPT], prec=prec)
    L32, Ln = [], []
    agg = {}                         # (q, layer) -> [sum |err|^2, sum |ref|^2]
    worst_step = {}                  # q -> (value, layer, step)
    for t in range(N_STEPS):
        _, a, n32 = M.step(cfg, p32, ids[:, N_PROMPT + t], c32)
        _, b, nn = M.step(cfg, p, ids[:, N_PROMPT + t], cn, prec)
        L32.append(a)
        Ln.append(b)
        for i in range(cfg.n_layer):
            ia, ib = f64(nn[i].angle) - f64(cn[i].angle), f64(n32[i].angle) - f64(c32[i].angle)
            ia = ia - 2 * math.pi * np.round((ia - ib) / (2 * math.pi))
            pairs = {"angle_inc": (ia, ib),
                     "k_unrot": (f64(_unrotate_k(nn[i])), f64(_unrotate_k(n32[i]))),
                     "v": (f64(nn[i].v), f64(n32[i].v)),
                     "ssm": (f64(nn[i].ssm), f64(n32[i].ssm)),
                     "k_raw": (f64(nn[i].k), f64(n32[i].k))}
            for q, (o, r) in pairs.items():
                e2, r2 = float(np.sum((o - r) ** 2)), float(np.sum(r ** 2))
                acc = agg.setdefault((q, i), [0.0, 0.0])
                acc[0] += e2
                acc[1] += r2
                worst_step[q] = max(worst_step.get(q, (0.0, 0, 0)), (math.sqrt(e2 / r2), i, t))
        c32, cn = n32, nn
    tols = {"angle_inc": s * floor["rel"], "k_unrot": s * floor["rel"], "v": s * floor["rel"],
            "ssm": 5 * s * floor["rel"]}
    for q, tol in tols.items():
        per_layer = [math.sqrt(agg[(q, i)][0] / agg[(q, i)][1]) for i in range(cfg.n_layer)]
        for i, v in enumerate(per_layer):  # first failing layer localizes
            assert v <= tol, f"[{prec.name}] first divergence: L{i} {q} (64-step aggregate) {v:.3e} > {tol:.3e}"
        i = int(np.argmax(per_layer))
        check(f"[{prec.name} vs fp32] decode {q}, worst layer L{i} (64-step aggregate)", "relRMS", per_layer[i], tol)
        v, li, t = worst_step[q]
        info(f"[{prec.name} vs fp32] decode {q} worst single step (L{li}, step {t})", "relRMS", v)
    v, i, t = worst_step["k_raw"]
    info(f"[{prec.name} vs fp32] decode worst k_raw drift (L{i}, step {t})", "relRMS", v)
    L32, Ln = mx.concatenate(L32), mx.concatenate(Ln)
    check(f"[{prec.name} vs fp32] decode logits", "relRMS", rr(Ln, L32), s * floor["rel"])
    check(f"[{prec.name} vs fp32] decode logits", "maxabs", max_abs(f64(Ln), f64(L32)), s * floor["abs"])


def _nll(cfg, p, prec, final_hidden, ids, chunk=256):
    out = []
    for c0 in range(0, final_hidden.shape[1] - 1, chunk):
        c1 = min(c0 + chunk, final_hidden.shape[1] - 1)
        lg = M._lin(final_hidden[:, c0:c1], p["lm_head.weight"], prec).astype(mx.float32)
        lse = mx.logsumexp(lg, axis=-1)
        tgt = mx.take_along_axis(lg, ids[:, c0 + 1:c1 + 1, None], axis=-1)[..., 0]
        out.append(lse - tgt)
    return mx.concatenate(out, axis=1)


@pytest.mark.parametrize("L", [128, 1024])
def test_forward_len(mode, floor, L):
    cfg, p32, p, prec, s = mode
    ids = mx.array(np.load(GOLDEN / f"forward_len{L}.npz")["input_ids"])
    f32, _, _ = M.forward_chunked(cfg, p32, ids, logits=False)
    fn, _, _ = M.forward_chunked(cfg, p, ids, prec=prec, logits=False)
    check(f"[{prec.name} vs fp32] len{L} final_hidden", "relRMS", rr(fn, f32), s * floor["rel"])
    n32, nn = _nll(cfg, p32, M.FP32, f32, ids), _nll(cfg, p, prec, fn, ids)
    check(f"[{prec.name} vs fp32] len{L} nll", "maxabs", max_abs(f64(nn), f64(n32)), 2 * s * floor["abs"])
    info(f"[{prec.name} vs fp32] len{L} mean nll diff", "abs", float(abs(nn.mean() - n32.mean())))


def test_compiled_decode(mode, floor):
    """M.compile_step in the native mode: 64 decode steps (golden ids) vs the eager fp32 model,
    same tolerance as the eager native step (test_decode_64_steps logits). Compiled and eager
    native steps are bit-identical from the same cache; over many steps they drift apart at bf16
    noise level (fused fp32 elementwise kernels differ at ~1e-7, then roundings flip), so the
    check is distance to fp32, not to the eager native run."""
    cfg, p32, p, prec, s = mode
    ids = mx.array(np.load(GOLDEN / "decode_trimmed.npz")["all_ids"])
    _, _, c32 = M.forward_chunked(cfg, p32, ids[:, :N_PROMPT])
    _, _, cn = M.forward_chunked(cfg, p, ids[:, :N_PROMPT], prec=prec)
    cs = M.compile_step(cfg, p, prec)
    L32, Ln = [], []
    for t in range(N_STEPS):
        _, a, c32 = M.step(cfg, p32, ids[:, N_PROMPT + t], c32)
        _, b, cn = cs(ids[:, N_PROMPT + t], cn)
        L32.append(a)
        Ln.append(b)
    L32, Ln = mx.concatenate(L32), mx.concatenate(Ln)
    check(f"[{prec.name} compiled vs fp32] decode logits", "relRMS", rr(Ln, L32), s * floor["rel"])
    check(f"[{prec.name} compiled vs fp32] decode logits", "maxabs", max_abs(f64(Ln), f64(L32)), s * floor["abs"])
