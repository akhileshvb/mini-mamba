"""Quantized recurrent state (mamba3/qstate.py) and the split decode path (mamba3/kernels.py).

  - pack / unpack == eval.state_decay row-scale RTN fake quant exactly, 4 / 8 / 16 bits;
  - one decode step on packed state (RTN) == fp32-state kernel on dequantized state, then same fake
    quant: identical codes, angle, k, v; y up to summation order;
  - stochastic rounding (hash-based) unbiased: mean of many draws approaches value;
  - split fp32-state decode (q/k prep kernel + main kernel) bit-identical to fused kernel.
"""

from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from eval.state_decay import bits_fq
from mamba3 import kernels as K
from mamba3 import model as M
from mamba3 import qstate as Q
from mamba3.model import LayerState

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")


@pytest.fixture(scope="module", params=["siso-187m", "mimo-187m"])
def model(request):
    path = ROOT / "weights" / f"{request.param}-mlx"
    if not (path / "model.safetensors").exists():
        pytest.skip(f"needs weights/{request.param}-mlx")
    return M.load_model(path, prec=M.NATIVE_BF16)


def _state(cfg, B, seed=0):
    mx.random.seed(seed)
    return LayerState(*(mx.random.normal(a.shape).astype(a.dtype) * 0.3 for a in M.init_cache(cfg, B)[0].arrays()))


def _bits(cfg, seed=0):
    return np.random.default_rng(seed).choice([4, 8, 16], size=(cfg.n_layer, cfg.nheads))


def test_pack_unpack_is_fake_quant(model):
    cfg, p = model
    H, P, N = cfg.nheads, cfg.headdim, cfg.d_state
    bits = _bits(cfg)[0]
    lay = Q.make_layout(bits, P, N)
    mx.random.seed(1)
    x = mx.random.normal((3, H, P, N)) * mx.exp(mx.random.normal((3, H, P, 1)))
    assert mx.array_equal(Q.unpack(Q.pack(x, lay), lay, H, P, N), bits_fq(bits, group="row")(x))


@pytest.mark.parametrize("B", [1, 16])
def test_step_rtn_matches_fake_quant(model, B, monkeypatch):
    cfg, p = model
    monkeypatch.setattr(Q, "STOCHASTIC", False)
    monkeypatch.setattr(Q, "_kernels", {})
    H, P, N = cfg.nheads, cfg.headdim, cfg.d_state
    bits = _bits(cfg)
    pq = Q.attach(p, cfg, bits)
    i, pre = 3, "backbone.layers.3.mixer"
    lay = pq[f"{pre}.state_layout"]
    u = mx.random.normal((B, cfg.d_model)).astype(mx.bfloat16)
    st = _state(cfg, B)
    sq = Q.pack(st.ssm, lay)
    o_q, s_q = M.mixer_step(cfg, pq, pre, u, LayerState(st.angle, sq, st.k, st.v), M.NATIVE_BF16_K)
    o_f, s_f = M.mixer_step(cfg, p, pre, u, LayerState(st.angle, Q.unpack(sq, lay, H, P, N), st.k, st.v), M.NATIVE_BF16_K)
    assert mx.array_equal(Q.unpack(s_q.ssm, lay, H, P, N), bits_fq(bits[i], group="row")(s_f.ssm))
    for a, b in ((s_q.angle, s_f.angle), (s_q.k, s_f.k), (s_q.v, s_f.v)):
        assert mx.array_equal(a, b)
    err = float(mx.max(mx.abs((o_q - o_f).astype(mx.float32))) / mx.max(mx.abs(o_f.astype(mx.float32))))
    assert err < 1e-2      # bf16 output; y sums differ only in order (lane-contiguous columns)


def test_stochastic_rounding_unbiased(model, monkeypatch):
    """Steps with slightly different inputs (new hash seeds): each draw's rounding error vs its own
    unquantized state averages ~0, Bernoulli-sized spread."""
    cfg, p = model
    monkeypatch.setattr(Q, "STOCHASTIC", True)
    monkeypatch.setattr(Q, "_kernels", {})
    H, P, N = cfg.nheads, cfg.headdim, cfg.d_state
    pq = Q.attach(p, cfg, np.full((cfg.n_layer, H), 4))
    pre = "backbone.layers.0.mixer"
    lay = pq[f"{pre}.state_layout"]
    st = _state(cfg, 1)
    sq = Q.pack(st.ssm, lay)
    u0 = mx.random.normal((1, cfg.d_model)).astype(mx.bfloat16)
    deq = Q.unpack(sq, lay, H, P, N)
    errs = []
    for _ in range(256):
        u = u0 + (mx.random.normal(u0.shape) * 1e-2).astype(mx.bfloat16)
        _, s = M.mixer_step(cfg, pq, pre, u, LayerState(st.angle, sq, st.k, st.v), M.NATIVE_BF16_K)
        _, s_f = M.mixer_step(cfg, p, pre, u, LayerState(st.angle, deq, st.k, st.v), M.NATIVE_BF16_K)
        delta = mx.max(mx.abs(s_f.ssm), axis=-1, keepdims=True) / 7
        errs.append((Q.unpack(s.ssm, lay, H, P, N) - s_f.ssm) / delta)
    e = mx.stack(errs)                               # rounding error in units of quant step
    bias = float(mx.mean(mx.abs(mx.mean(e, axis=0))))
    assert bias < 0.05, bias                         # ~ sd / 16 for 256 draws; RTN keeps its sign
    assert 0.15 < float(mx.mean(mx.std(e, axis=0))) < 0.5   # Bernoulli noise, sd <= 1/2


@pytest.mark.parametrize("B", [8, 33])
def test_split_decode_bit_identical(model, B, monkeypatch):
    cfg, p = model
    pre = "backbone.layers.5.mixer"
    u = mx.random.normal((B, cfg.d_model)).astype(mx.bfloat16)
    st = _state(cfg, B)
    out = {}
    for name, thr in (("fused", 10**9), ("split", 1)):
        monkeypatch.setattr(K, "SPLIT_MIN_BATCH", thr)
        o, s = M.mixer_step(cfg, p, pre, u, st, M.NATIVE_BF16_K)
        out[name] = (o, *s.arrays())
    assert all(mx.array_equal(a, b) for a, b in zip(out["fused"], out["split"]))
