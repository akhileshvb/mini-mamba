"""Certified exact argmax from a quantized lm_head (mamba3/certified.py)."""

from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mamba3 import certified as C
from mamba3 import model as M
from mamba3 import speculative as S

WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
metal = pytest.mark.skipif(not mx.metal.is_available(), reason="fused kernels need Metal")


@pytest.fixture(scope="module", params=["siso-187m", "mimo-187m"])
def model(request):
    path = WEIGHTS / f"{request.param}-mlx"
    if not path.exists():
        pytest.skip(f"{path} missing")
    return M.load_model(path)


def _hidden(cfg, p, seed, L=256):
    ids = np.random.default_rng(seed).integers(0, cfg.vocab_size, (2, L)).astype(np.int32)
    fh, _, _ = M.forward_chunked(cfg, p, mx.array(ids), logits=False)
    return fh.reshape(-1, cfg.d_model)


@pytest.mark.parametrize("bits,k", [(8, 16), (6, 32), (4, 32)])
def test_certified_argmax_is_exact(model, bits, k):
    """Wherever it certifies, the token is the exact fp32 argmax; at 8 bits nearly always (random-token
    inputs give flat logits, the hardest case for the bound)."""
    cfg, p = model
    W = p["lm_head.weight"]
    head = C.CertifiedHead.from_features(W, np.array(_hidden(cfg, p, 0)), k=k, bits=bits, max_cand=64)
    h = _hidden(cfg, p, 1)
    tok, ok, n = head(h)
    truth = np.array(mx.argmax(h @ W.astype(mx.float32).T, -1))
    tok, ok = np.array(tok), np.array(ok)
    assert np.all(tok[ok] == truth[ok])
    if bits == 8:
        assert ok.mean() > 0.9


@metal
def test_hybrid_with_certified_head_matches_greedy(model):
    cfg, p = model
    from mamba3 import quant as Q
    head = C.CertifiedHead.from_features(p["lm_head.weight"], np.array(_hidden(cfg, p, 0)), k=16, bits=6, max_cand=64)
    dec = S.HybridSpecDecoder(cfg, p, cfg, Q.quantize_params(p, bits=4), M.FP32_K, k_max=3, k_ngram=6,
                              ngram_min=2, cert=head)
    rng = np.random.default_rng(0)
    rep = rng.integers(0, cfg.vocab_size, 12).astype(np.int32)
    prompt = np.concatenate([rep, rep, rep[:6]])
    res = dec.generate(prompt, 48)
    ref = S.SpecDecoder(cfg, p, p, M.FP32_K).greedy(prompt, 48)
    assert np.array_equal(res.tokens, ref.tokens)
