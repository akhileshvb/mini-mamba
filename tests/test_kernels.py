"""Fused Metal kernels (mamba3/kernels.py) vs the op-by-op MLX path, SISO and MIMO.

The kernels reassociate sums (simd reductions, 8x8 MMA tiles, chunk length 32 // R rows instead of
cfg.chunk_size), so they are not bit-exact. Tolerances:
  - one mixer call in fp32: relRMS <= 1e-5 (measured 1e-7 .. 5e-6; fp32 rounding of a 128-term dot
    is ~1e-7 relative, a 1024-token scan accumulates to a few 1e-6);
  - whole-model outputs: within PARITY_FACTOR x the reference's own reassociation noise floor
    (fp32: ref chunked with chunk_size / 2 vs ref; decode: eager vs compiled ref step), the same
    idea as tests/test_mlx_parity.py. In bf16 the floor is set by bf16 rounding flips and is ~1e-2.
Fallbacks (emulation flags, quant hooks, record) must be bit-identical to the op-by-op path.
"""

import os
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mamba3 import generate as G
from mamba3 import kernels as K
from mamba3 import model as M

ROOT = Path(__file__).resolve().parent.parent
# Other sizes: MAMBA3_KERNEL_TEST_MODELS="siso-1.5b mimo-1.5b" pytest tests/test_kernels.py
MODELS = tuple(os.environ.get("MAMBA3_KERNEL_TEST_MODELS", "siso-187m mimo-187m").split())
MIMO = next((m for m in MODELS if m.startswith("mimo")), "mimo-187m")
PARITY_FACTOR = 4
MIXER_TOL = 1e-5

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")


def rel(a, b) -> float:
    a, b = np.array(a.astype(mx.float32), np.float64), np.array(b.astype(mx.float32), np.float64)
    return float(np.sqrt(np.mean((a - b) ** 2)) / (np.sqrt(np.mean(b ** 2)) + 1e-30))


def _load(model, prec):
    path = ROOT / "weights" / f"{model}-mlx"
    if not (path / "model.safetensors").exists():
        pytest.skip(f"needs weights/{model}-mlx")
    return M.load_model(path, prec=prec)


@pytest.fixture(scope="module", params=MODELS)
def fp32(request):
    return _load(request.param, M.FP32)


def _ids(cfg, B, L, seed=0):
    return mx.array(np.random.default_rng(seed).integers(0, cfg.vocab_size, (B, L)).astype(np.int32))


def _prefilled(cfg, p, prec, B=2, L=40):
    _, _, cache = M.forward_chunked(cfg, p, _ids(cfg, B, L), prec=prec, logits=False)
    return cache


def test_decode_mixer_matches_reference(fp32):
    cfg, p = fp32
    cache = _prefilled(cfg, p, M.FP32)
    for i in (0, 5, cfg.n_layer - 1):
        pre = f"backbone.layers.{i}.mixer"
        u = mx.random.normal((2, cfg.d_model), key=mx.random.key(i))
        o0, s0 = M.mixer_step(cfg, p, pre, u, cache[i], M.FP32)
        o1, s1 = M.mixer_step(cfg, p, pre, u, cache[i], M.FP32_K)
        assert rel(o1, o0) < MIXER_TOL
        for f in M.STATE_FIELDS:
            assert rel(getattr(s1, f), getattr(s0, f)) < MIXER_TOL, f


@pytest.mark.parametrize("L", [2, 15, 16, 17, 70, 300])
def test_chunk_scan_matches_reference(fp32, L):
    """The default scan, ragged lengths, from a cached state (the carried k/v/ssm enter through S'_{-1})."""
    cfg, p = fp32
    assert K.prefill_scan(cfg) == "mma_qk"
    cache = _prefilled(cfg, p, M.FP32)
    pre = "backbone.layers.4.mixer"
    u = mx.random.normal((2, L, cfg.d_model), key=mx.random.key(L))
    o0, s0 = M.mixer_chunked(cfg, p, pre, u, cache[4], M.FP32)
    o1, s1 = M.mixer_chunked(cfg, p, pre, u, cache[4], M.FP32_K)
    assert rel(o1, o0) < MIXER_TOL
    for f in M.STATE_FIELDS:
        assert rel(getattr(s1, f), getattr(s0, f)) < MIXER_TOL, f


@pytest.mark.parametrize("mode", ["mma", "scalar"])
def test_other_scans_match_reference(fp32, mode, monkeypatch):
    """The non-default chunk scans: MMA on materialized q/k, and scalar (the fallback when
    32 % R != 0, e.g. a rank-3 layer). The default (q/k inside the MMA scan) is tested above."""
    cfg, p = fp32
    monkeypatch.setattr(K, "PREFILL_SCAN", mode)
    cache = _prefilled(cfg, p, M.FP32)
    u = mx.random.normal((2, 77, cfg.d_model), key=mx.random.key(1))
    pre = "backbone.layers.2.mixer"
    o0, s0 = M.mixer_chunked(cfg, p, pre, u, cache[2], M.FP32)
    o1, s1 = M.mixer_chunked(cfg, p, pre, u, cache[2], M.FP32_K)
    assert rel(o1, o0) < MIXER_TOL
    for f in M.STATE_FIELDS:
        assert rel(getattr(s1, f), getattr(s0, f)) < MIXER_TOL, f


def test_full_forward_within_noise_floor(fp32):
    cfg, p = fp32
    ids = _ids(cfg, 1, 600)
    _, l0, c0 = M.forward_chunked(cfg, p, ids, prec=M.FP32)
    _, l1, c1 = M.forward_chunked(cfg, p, ids, prec=M.FP32_K)
    _, l2, c2 = M.forward_chunked(cfg, p, ids, prec=M.FP32, chunk_size=cfg.chunk_size // 2)
    assert rel(l1, l0) <= PARITY_FACTOR * rel(l2, l0)
    assert rel(c1[-1].ssm, c0[-1].ssm) <= PARITY_FACTOR * rel(c2[-1].ssm, c0[-1].ssm)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("prec,prec_k", [(M.FP32, M.FP32_K), (M.NATIVE_BF16, M.NATIVE_BF16_K)],
                         ids=["fp32", "native_bf16"])
def test_decode_64_steps_within_noise_floor(model, prec, prec_k):
    """Teacher-forced (same tokens into both), compiled, batch 2; vs the eager-vs-compiled floor."""
    cfg, p = _load(model, prec)
    ids = _ids(cfg, 2, 128 + 64, seed=3)
    _, _, cache = M.forward_chunked(cfg, p, ids[:, :128], prec=prec, logits=False)
    ref, ker = M.compile_step(cfg, p, prec), M.compile_step(cfg, p, prec_k)
    ca = cb = cc = cache
    e_k, e_f = [], []
    for t in range(128, 192):
        tok = ids[:, t]
        _, la, ca = ref(tok, ca)
        _, lb, cb = ker(tok, cb)
        _, lc, cc = M.step(cfg, p, tok, cc, prec)
        e_k.append(rel(lb, la))
        e_f.append(rel(lc, la))
    assert np.mean(e_k) <= PARITY_FACTOR * np.mean(e_f)
    assert max(e_k) <= PARITY_FACTOR * max(e_f)


def test_rank_truncated_mimo():
    """Per-layer ranks 1..4 (eval/rank.py truncate_layers): R is a kernel template parameter; a rank-3
    layer takes the scalar scan (32 % 3 != 0), the others the default MMA scan."""
    from eval.rank import truncate_layers
    cfg, p = _load(MIMO, M.FP32)
    keep = [[0, 1, 2, 3], [0], [1, 2], [0, 2, 3]] * (cfg.n_layer // 4)
    c, q = truncate_layers(cfg, p, keep)
    ids = _ids(c, 2, 70)
    _, l0, k0 = M.forward_chunked(c, q, ids, prec=M.FP32)
    _, l1, k1 = M.forward_chunked(c, q, ids, prec=M.FP32_K)
    _, l2, k2 = M.forward_chunked(c, q, ids, prec=M.FP32, chunk_size=c.chunk_size // 2)   # reassociation floor
    assert rel(l1, l0) <= PARITY_FACTOR * rel(l2, l0)
    tok = _ids(c, 2, 1, seed=9)[:, 0]
    _, s0, _ = M.step(c, q, tok, k0, M.FP32)
    _, s1, _ = M.step(c, q, tok, k1, M.FP32_K)
    _, s2, _ = M.step(c, q, tok, k2, M.FP32)                        # prefill reassociation floor
    _, s3, _ = M.compile_step(c, q, M.FP32)(tok, k0)                 # decode reassociation floor
    # kernel prefill + kernel decode stack both reassociations: compare with the sum of the two floors
    assert rel(s1, s0) <= PARITY_FACTOR * (rel(s2, s0) + rel(s3, s0))


def test_fallbacks_are_bit_identical(fp32):
    """Where the kernels do not apply, Precision.kernels changes nothing: the whole model under the
    CUDA emulation flags; the mixer (step and chunked) under quant hooks or record. (The block norms
    stay on mx.fast.rms_norm with quant hooks: those hooks do not touch the norms.)"""
    cfg, p = fp32
    ids = _ids(cfg, 1, 24)
    emu = replace(M.CUDA_BF16, name="cuda_bf16_k", kernels=True)
    _, a, _ = M.forward_chunked(cfg, p, ids, prec=M.CUDA_BF16)
    _, b, _ = M.forward_chunked(cfg, p, ids, prec=emu)
    assert mx.array_equal(a, b)
    cache = _prefilled(cfg, p, M.FP32, B=1, L=8)
    pre = "backbone.layers.3.mixer"
    quant = M.QuantConfig(rules=[("*.in_proj.input", lambda x: x)])
    u1 = mx.random.normal((1, cfg.d_model), key=mx.random.key(0))
    uL = mx.random.normal((1, 20, cfg.d_model), key=mx.random.key(1))
    for kw in ({"quant": quant}, {"record": {}}):
        for fn, u in ((M.mixer_step, u1), (M.mixer_chunked, uL)):
            o0, s0 = fn(cfg, p, pre, u, cache[3], M.FP32, **{k: (v if k == "quant" else {}) for k, v in kw.items()})
            o1, s1 = fn(cfg, p, pre, u, cache[3], M.FP32_K, **{k: (v if k == "quant" else {}) for k, v in kw.items()})
            assert mx.array_equal(o0, o1) and all(mx.array_equal(x, y) for x, y in zip(s0.arrays(), s1.arrays()))


def test_pipelined_generation_matches_sync(fp32):
    cfg, p = fp32
    ids = np.array(_ids(cfg, 2, 32))
    a = G.generate(cfg, p, ids, 24, prec=M.FP32_K, pipelined=False)
    b = G.generate(cfg, p, ids, 24, prec=M.FP32_K, pipelined=True)
    c = G.generate(cfg, p, ids, 24, prec=M.FP32, pipelined=True)
    assert np.array_equal(a, b)
    assert np.array_equal(b, c)       # fp32: kernels and op-by-op give the same greedy tokens here


# ---------------------------------------------------------------- with the deploy pipeline's transforms

def _deploy(model, bits=4):
    """mamba3/quant.py build: RTN block Linears, online residual Hadamard, x Hadamard (as the MIMO
    deploy model uses), W8 tied vocab. Returns (cfg, fake fp32 params, real QWeight params)."""
    from mamba3 import quant as Q
    cfg, p = _load(model, M.FP32)
    fake, real = Q.build(cfg, p, None, bits, "rtn", hadamard=True, xrot=True, vocab_bits=8)
    return cfg, fake, real


@pytest.mark.parametrize("model", MODELS)
def test_x_rotation(model):
    """MIMO undoes x_rot right after in_proj: fused, fp32 parity. SISO keeps x rotated through the SSM:
    falls back, bit-identical."""
    cfg, fake, _ = _deploy(model)
    pre = "backbone.layers.6.mixer"
    cache = _prefilled(cfg, fake, M.FP32)
    assert K.eligible(cfg, fake, pre, M.FP32_K, None, None) == cfg.is_mimo
    u1 = mx.random.normal((2, cfg.d_model), key=mx.random.key(0))
    uL = mx.random.normal((2, 37, cfg.d_model), key=mx.random.key(1))
    for fn, u in ((M.mixer_step, u1), (M.mixer_chunked, uL)):
        o0, s0 = fn(cfg, fake, pre, u, cache[6], M.FP32)
        o1, s1 = fn(cfg, fake, pre, u, cache[6], M.FP32_K)
        if cfg.is_mimo:
            assert rel(o1, o0) < MIXER_TOL
            for f in M.STATE_FIELDS:
                assert rel(getattr(s1, f), getattr(s0, f)) < MIXER_TOL, f
        else:
            assert mx.array_equal(o0, o1)


@pytest.mark.parametrize("model", MODELS)
def test_quantized_deploy_model_within_noise_floor(model):
    """Real W4 QWeights (mx.quantized_matmul) + residual / x Hadamard, native bf16: teacher-forced
    compiled decode and the prefill logits, vs the op-by-op path's own reassociation floors."""
    cfg, _, real = _deploy(model)
    ids = _ids(cfg, 2, 128 + 32, seed=5)
    _, l0, cache = M.forward_chunked(cfg, real, ids[:, :128], prec=M.NATIVE_BF16)
    _, l1, _ = M.forward_chunked(cfg, real, ids[:, :128], prec=M.NATIVE_BF16_K)
    _, l2, _ = M.forward_chunked(cfg, real, ids[:, :128], prec=M.NATIVE_BF16, chunk_size=cfg.chunk_size // 2)
    assert rel(l1, l0) <= PARITY_FACTOR * rel(l2, l0)
    ref, ker = M.compile_step(cfg, real, M.NATIVE_BF16), M.compile_step(cfg, real, M.NATIVE_BF16_K)
    ca = cb = cc = cache
    e_k, e_f = [], []
    for t in range(128, 160):
        tok = ids[:, t]
        _, la, ca = ref(tok, ca)
        _, lb, cb = ker(tok, cb)
        _, lc, cc = M.step(cfg, real, tok, cc, M.NATIVE_BF16)
        e_k.append(rel(lb, la))
        e_f.append(rel(lc, la))
    assert np.mean(e_k) <= PARITY_FACTOR * np.mean(e_f)


def test_scan_inputs_from_the_kernel_path(fp32):
    """With `scan` (speculative-decoding rollback), the kernel path fills the same per-token Scan as the
    op-by-op path, and M.state_at on it rebuilds the state after every token."""
    cfg, p = fp32
    cache = _prefilled(cfg, p, M.FP32, B=1)
    ids = _ids(cfg, 1, 9, seed=4)
    s0, s1 = {}, {}
    _, l0, c0 = M.forward_chunked(cfg, p, ids, cache, M.FP32, scan=s0)
    _, l1, c1 = M.forward_chunked(cfg, p, ids, cache, M.FP32_K, scan=s1)
    assert rel(l1, l0) < MIXER_TOL
    for pre in s0:
        for name, a, b in zip(M.Scan._fields, s0[pre], s1[pre]):
            assert a.shape == b.shape and rel(b, a) < MIXER_TOL, (pre, name)
        st = M.state_at(s1[pre], 8)
        i = int(pre.split(".")[2])
        assert rel(st.ssm, c1[i].ssm) < MIXER_TOL
