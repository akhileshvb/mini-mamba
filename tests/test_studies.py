"""Smoke tests for the building blocks the eval studies rely on (mamba3/quant.py, eval/*)."""

from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from eval.rank import layer_budget
from eval.spec_decode import iid, simulate
from mamba3 import model as M
from mamba3 import quant as Q

ROOT = Path(__file__).resolve().parent.parent


def _weights(model):
    path = ROOT / "weights" / f"{model}-mlx"
    if not (path / "model.safetensors").exists():
        pytest.skip(f"needs weights/{model}-mlx")
    return M.load_model(path)


@pytest.fixture(scope="module")
def siso():
    return _weights("siso-187m")


@pytest.mark.parametrize("bits", [3, 4, 8])
def test_pack_codes_matches_mx_quantize(bits):
    w = mx.array(np.random.default_rng(bits).standard_normal((16, 256)).astype(np.float32))
    wq, s, b = mx.quantize(w, group_size=Q.GROUP, bits=bits)
    deq = np.array(mx.dequantize(wq, s, b, Q.GROUP, bits), np.float64)
    srep, brep = (np.repeat(np.array(a, np.float64), Q.GROUP, axis=1) for a in (s, b))
    codes = np.rint((deq - brep) / srep).astype(np.int64)
    assert np.array_equal(np.array(Q.pack_codes(codes, bits)), np.array(wq))


@pytest.mark.parametrize("use_h", [False, True], ids=["rtn", "gptq"])
def test_gptq_codes_are_what_the_kernel_runs(use_h):
    rng = np.random.default_rng(0)
    W = rng.standard_normal((32, 256)) * 0.05
    X = rng.standard_normal((512, 256)) @ (np.eye(256) + 0.3 * rng.standard_normal((256, 256)))
    codes, S, B, deq = Q.gptq_codes(W, X.T @ X if use_h else None, 4)
    qw = Q.qweight(codes, S, B, 4)
    assert Q.weight_exactness({"w": qw}, {"w": mx.array(deq)}) == 0.0
    x = mx.array(rng.standard_normal((4, 256)).astype(np.float32))
    y = M._lin(x, qw, M.FP32).astype(mx.float32)
    np.testing.assert_allclose(np.array(y), np.array(x.astype(mx.bfloat16).astype(mx.float32) @ mx.array(deq).T),
                               rtol=0.05, atol=0.05)


def test_gptq_beats_rtn_on_its_objective():
    rng = np.random.default_rng(1)
    W = rng.standard_normal((32, 256))
    X = rng.standard_normal((1024, 256)) @ (np.eye(256) + 0.5 * rng.standard_normal((256, 256)))
    H = X.T @ X
    loss = lambda Wq: np.trace((W - Wq) @ H @ (W - Wq).T)  # noqa: E731
    _, _, _, rtn = Q.gptq_codes(W, None, 4)
    _, _, _, gq = Q.gptq_codes(W, H, 4)
    assert loss(gq) < loss(rtn)


def _ids(cfg, n=48):
    return np.random.default_rng(0).integers(0, cfg.vocab_size, (1, n)).astype(np.int32)


def test_residual_rotation_is_exact_in_fp32(siso):
    cfg, p = siso
    q = Q.rotate_residual_online(cfg, p, Q.residual_rotation(cfg.d_model))
    eq = Q.fp_equivalence(cfg, p, q, _ids(cfg), decode_steps=4)
    assert eq["prefill_maxabs_logit"] < 1e-3 and eq["decode4_maxabs_logit"] < 1e-3


@pytest.mark.parametrize("model", ["siso-187m", "mimo-187m"])
def test_state_dim_rotation_exact_only_off_the_rope_dims(model):
    """(a) Hadamard on the 64 non-RoPE state dims is exact; (b) one over all 128 dims mixes the
    rotary pairs and is not (measured max |Δ logit| ~1e-4 vs ~20 on a 256-token prefill)."""
    cfg, p = _weights(model)
    ids = _ids(cfg)
    a = Q.fp_equivalence(cfg, p, Q.state_dim_rotate(cfg, p, Q.plain_state_dims(cfg)), ids, decode_steps=4)
    b = Q.fp_equivalence(cfg, p, Q.state_dim_rotate(cfg, p, list(range(cfg.d_state))), ids, decode_steps=4)
    assert a["prefill_maxabs_logit"] < 1e-3 and a["decode4_maxabs_logit"] < 1e-3
    assert b["prefill_maxabs_logit"] > 1.0


def test_build_real_kernels_match_fake_quant(siso):
    cfg, p = siso
    fake, real = Q.build(cfg, p, None, 4, "rtn", hadamard=True, xrot=False, vocab_bits=None)
    assert Q.weight_exactness(real, fake) == 0.0
    ids = mx.array(_ids(cfg, 32))
    _, f32, _ = M.forward_chunked(cfg, fake, ids, prec=M.FP32)
    _, bf, _ = M.forward_chunked(cfg, real, ids, prec=M.NATIVE_BF16)
    rel = float(mx.sqrt(mx.mean((bf.astype(mx.float32) - f32) ** 2) / mx.mean(f32 ** 2)))
    assert rel < 0.03          # the bf16-arithmetic floor (measured 0.008-0.01 on real text)


def test_spec_decode_cost_model_all_accepted():
    agree = np.ones((2, 40), bool)
    t_fwd = {n: 1.0 + 0.1 * n for n in range(1, 10)}
    s, i = simulate(agree, 4, 0.5, t_fwd), iid(1.0, 4, 0.5, t_fwd)
    assert s["tokens_per_round"] == i["tokens_per_round_iid"] == 5
    assert np.isclose(s["ms_per_token"], i["ms_per_token_iid"])


def test_layer_budget_keeps_one_rank_per_layer():
    imp = np.random.default_rng(0).random((12, 4))
    keep = layer_budget(imp, 12 * 3)
    assert all(len(k) == 1 for k in keep)
    assert sum(len(k) for k in layer_budget(imp, 10)) == 48 - 10
