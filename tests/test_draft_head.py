"""The recurrent draft head (mamba3/draft_head.py): reading verified pairs in pieces equals one pass,
and speculative decoding with the head returns exactly the target's greedy output."""

from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mamba3 import draft_head as DH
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


def _ids(cfg, n, seed=0):
    return np.random.default_rng(seed).integers(0, cfg.vocab_size, n).astype(np.int32)


def _head(cfg, p):
    return DH.init_head(cfg, p, -1, 1.0, 0.05, 10.0)


@metal
def test_head_reads_in_pieces_like_one_pass(model):
    """The decoder advances the head over verified pairs in pieces (1 token: step; a few: the fused
    multi-token pass; many: the chunked scan). The state and ĥ must match one chunked pass."""
    cfg, p = model
    dec = DH.HeadSpecDecoder(cfg, p, _head(cfg, p), M.FP32_K, k=3, k_ngram=4, head_bits=0, lm_bits=0)
    L = 20
    feats = mx.random.normal((L, cfg.d_model), key=mx.random.key(0))
    nxt = _ids(cfg, L).tolist()
    ref_h, ref_st = DH.head_seq(dec.hcfg, dec.hp, dec.emb, feats[None], mx.array(nxt)[None], None, M.FP32)
    st, pos = M.init_cache(dec.hcfg, 1)[0], 0
    for n in (7, 1, 3, 5, 1, 3):        # chunked, step, multistep, multistep, step, multistep
        st, f, _ = dec._head_read(st, feats[pos:pos + n], nxt[pos:pos + n])
        pos += n
    assert pos == L
    assert float(mx.abs(f - ref_h[:, -1]).max()) < 1e-3
    for a, b in zip(st.arrays(), ref_st.arrays()):
        assert float(mx.abs(a - b).max()) < 1e-3


@metal
def test_head_decoder_matches_greedy(model):
    """n-gram and head rounds (a repetitive prompt), fp32 kernels: exactly the target's greedy output."""
    cfg, p = model
    dec = DH.HeadSpecDecoder(cfg, p, _head(cfg, p), M.FP32_K, k=3, k_ngram=6, ngram_min=2, refine=False,
                             head_bits=0, lm_bits=0)
    rep = _ids(cfg, 12)
    prompt = np.concatenate([rep, rep, rep[:6]])
    res = dec.generate(prompt, 48)
    ref = S.SpecDecoder(cfg, p, p, M.FP32_K).greedy(prompt, 48)
    assert np.array_equal(res.tokens, ref.tokens)
    assert dec.stats["ngram_rounds"] > 0 and dec.stats["model_rounds"] > 0
