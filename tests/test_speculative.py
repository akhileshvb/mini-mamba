"""Speculative decoding (mamba3/speculative.py): state rebuild, draft basis, exactness vs greedy (fp32)."""

from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mamba3 import model as M
from mamba3 import quant as Q
from mamba3 import speculative as S

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module", params=["siso-187m", "mimo-187m"])
def model(request):
    path = ROOT / "weights" / f"{request.param}-mlx"
    if not (path / "model.safetensors").exists():
        pytest.skip(f"needs weights/{request.param}-mlx")
    return M.load_model(path)


def _ids(cfg, n, seed=0):
    return np.random.default_rng(seed).integers(0, cfg.vocab_size, n).astype(np.int32)


def _maxdiff(a: M.Cache, b: M.Cache) -> float:
    return max(float(mx.max(mx.abs(x - y))) for sa, sb in zip(a, b) for x, y in zip(sa.arrays(), sb.arrays()))


def test_state_at_matches_forward_on_the_prefix(model):
    cfg, p = model
    _, _, cache = M.forward_chunked(cfg, p, mx.array(_ids(cfg, 40)[None]))
    ids = mx.array(_ids(cfg, 9, seed=1)[None])
    scans = {}
    M.forward_chunked(cfg, p, ids, cache, scan=scans)
    scans = [scans[f"backbone.layers.{i}.mixer"] for i in range(cfg.n_layer)]
    for j in (0, 3, 8):
        ref = M.forward_loop(cfg, p, ids[:, :j + 1], cache, logits=False)[2]
        assert _maxdiff(S.cache_at(scans, j, M.FP32), ref) < 1e-3


def test_synced_cache_in_x_rotated_draft_is_exact(model):
    cfg, p = model
    px = Q.x_rotate(cfg, p)
    _, _, cache = M.forward_chunked(cfg, p, mx.array(_ids(cfg, 40)[None]))
    tok = mx.array([7])
    _, a, _ = M.step(cfg, p, tok, cache)
    _, b, _ = M.step(cfg, px, tok, S.to_draft_basis(px, cache))
    assert float(mx.max(mx.abs(a - b))) < 1e-3


@pytest.mark.parametrize("sync", [True, False], ids=["sync", "own-state"])
@pytest.mark.parametrize("rollback", S.ROLLBACKS)
def test_matches_greedy(model, rollback, sync):
    cfg, p = model
    dec = S.SpecDecoder(cfg, p, Q.quantize_params(p, bits=4), M.FP32, rollback, sync)
    prompt = _ids(cfg, 24)
    res = dec.generate(prompt, 40, k=4)
    assert np.array_equal(res.tokens, dec.greedy(prompt, 40).tokens)
    assert 0 < res.acceptance < 1


@pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")
def test_matches_greedy_on_fused_kernels(model):
    cfg, p = model
    dec = S.SpecDecoder(cfg, p, Q.quantize_params(p, bits=4), M.FP32_K)
    prompt = _ids(cfg, 24)
    assert np.array_equal(dec.generate(prompt, 40, k=4).tokens, dec.greedy(prompt, 40).tokens)


def test_self_draft_accepts_everything(model):
    cfg, p = model
    res = S.SpecDecoder(cfg, p, p, M.FP32).generate(_ids(cfg, 24), 30, k=4)
    assert res.accepted == [4] * len(res.accepted)
