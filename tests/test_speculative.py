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


# --- multi-token decode kernel (mamba3/multistep.py) and the hybrid decoder -------------------------

metal = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")


@metal
@pytest.mark.parametrize("prec", [M.FP32_K, M.NATIVE_BF16_K], ids=["fp32", "bf16"])
def test_multistep_kernel_is_the_decode_kernel_looped(model, prec):
    """On the same in_proj rows, one T-token call equals T decode-kernel calls bit for bit (the state
    is rounded to its storage dtypes between tokens, as the cache stores it)."""
    from mamba3 import kernels as K
    from mamba3 import multistep as MS
    cfg, p = model
    p = M.cast_params(p, prec)
    lc, pre = cfg.layer(3), "backbone.layers.3.mixer"
    mx.random.seed(0)
    st0 = M.write_state(pre, M.LayerState(*[mx.random.normal(a.shape) * 0.5 for a in M.init_cache(cfg, 2)[3].arrays()]),
                        prec, None)
    zx = mx.random.normal((2, 6, sum(lc.split_sizes))).astype(prec.dtype)
    y, st = MS.mixer_core(lc, p, pre, zx, st0, prec)
    w_in = p[f"{pre}.in_proj.weight"]
    orig, s, ys = M._lin, st0, []
    try:
        for t in range(zx.shape[1]):
            M._lin = lambda x, w, pr, _z=zx[:, t]: _z if w is w_in else x   # in_proj -> the given rows, out_proj -> identity
            yt, s = K.mixer_step_fused(lc, p, pre, mx.zeros((2, cfg.d_model), prec.dtype), s, prec)
            ys.append(yt)
    finally:
        M._lin = orig
    assert mx.array_equal(y, mx.stack(ys, axis=1)).item()
    for a, b in zip(st.arrays(), s.arrays()):
        assert mx.array_equal(a, b).item()


@metal
def test_multistep_forward_and_rollback(model):
    from mamba3 import multistep as MS
    cfg, p = model
    prec = M.FP32_K
    _, _, cache = M.forward_chunked(cfg, p, mx.array(_ids(cfg, 40)[None]), prec=prec)
    ids = mx.array(_ids(cfg, 7, seed=1)[None])
    saved = []
    lg, c = MS.forward_steps(cfg, p, ids, cache, prec, saved)
    ref_c, ref_lg = cache, []
    for j in range(ids.shape[1]):
        _, l, ref_c = M.step(cfg, p, ids[:, j], ref_c, prec)
        ref_lg.append(l)
        if j in (0, 3):
            assert _maxdiff(MS.rollback_cache(cfg, p, saved, cache, j + 1, prec), ref_c) < 1e-3
    assert float(mx.max(mx.abs(lg - mx.stack(ref_lg, axis=1)))) < 1e-3
    assert _maxdiff(c, ref_c) < 1e-3


def test_ngram_draft():
    ctx = [1, 2, 3, 4, 5, 9, 9, 1, 2, 3]
    assert S.ngram_draft(ctx, 3) == [4, 5, 9]
    assert S.ngram_draft(ctx, 3, ngram_min=4) == []
    assert S.ngram_draft([1, 2, 3, 7, 1, 2, 3, 8, 1, 2, 3], 2) == [8, 1]    # the most recent match


@metal
@pytest.mark.parametrize("multistep", [True, False], ids=["multistep", "chunked"])
def test_hybrid_matches_greedy(model, multistep):
    """A draft with its own cfg and state (here the W4 copy, passed as a separate model), n-gram
    rounds included (a repetitive prompt), fp32 kernels: exactly the target's greedy output."""
    cfg, p = model
    dec = S.HybridSpecDecoder(cfg, p, cfg, Q.quantize_params(p, bits=4), M.FP32_K, k_max=3, k_ngram=6,
                              ngram_min=2, multistep=multistep)
    rep = _ids(cfg, 12)
    prompt = np.concatenate([rep, rep, rep[:6]])
    res = dec.generate(prompt, 48)
    ref = S.SpecDecoder(cfg, p, p, M.FP32_K).greedy(prompt, 48)
    assert np.array_equal(res.tokens, ref.tokens)
    assert dec.stats["ngram_rounds"] > 0 and dec.stats["model_rounds"] > 0


@metal
def test_hybrid_context_and_stop(model):
    """Continuing a read context gives the same tokens as one long prompt (the n-gram lookup sees the
    context too), and generation ends at the first stop token, keeping it."""
    cfg, p = model
    dec = S.HybridSpecDecoder(cfg, p, cfg, Q.quantize_params(p, bits=8), M.FP32_K, k_max=3, k_ngram=6, ngram_min=2)
    rep = _ids(cfg, 12)
    doc, prompt = np.concatenate([rep, rep, rep[:6]]), _ids(cfg, 8, seed=3)
    whole = dec.generate(np.concatenate([doc, prompt]), 48).tokens
    assert np.array_equal(dec.generate(prompt, 48, context=dec.read(doc)).tokens, whole)
    stop = int(whole[20])
    first = int(np.argmax(whole == stop))
    assert np.array_equal(dec.generate(np.concatenate([doc, prompt]), 48, stop=(stop,)).tokens, whole[:first + 1])


def test_loop_guard():
    g = S.LoopGuard(3)
    assert g.feed([1, 2, 3, 4]) is None
    assert g.feed([5, 2, 3, 4, 9]) == 3             # 2 3 4 again: stop at its last token
    assert S.LoopGuard(2).feed([7, 7, 7]) == 2       # a period-1 loop


@metal
def test_hybrid_loop_stop(model):
    """loop_stop ends the output where LoopGuard does on the full greedy output, however the rounds
    split it (n-gram rounds on a repetitive prompt included)."""
    cfg, p = model
    dec = S.HybridSpecDecoder(cfg, p, cfg, Q.quantize_params(p, bits=8), M.FP32_K, k_max=3, k_ngram=6, ngram_min=2)
    rep = _ids(cfg, 12)
    prompt = np.concatenate([rep, rep, rep[:6]])
    whole = dec.generate(prompt, 64).tokens
    for n in (2, 4, 8):
        end = S.LoopGuard(n).feed(whole)
        expect = whole if end is None else whole[:end + 1]
        assert np.array_equal(dec.generate(prompt, 64, loop_stop=n).tokens, expect)


def test_hybrid_low_bit_draft_head_matches_greedy(model):
    """A W4 draft lm_head with exact top-8 rescoring (draft_rows): the target's greedy output."""
    cfg, p = model
    dq = Q.quantize_params(p, bits=8, lm_head_bits=4)
    dec = S.HybridSpecDecoder(cfg, p, cfg, dq, M.FP32_K, k_max=3, k_ngram=6, ngram_min=2,
                              draft_rows=p["backbone.embedding.weight"])
    rep = _ids(cfg, 12)
    prompt = np.concatenate([rep, rep, rep[:6], _ids(cfg, 8, seed=3)])
    res = dec.generate(prompt, 64)
    ref = S.SpecDecoder(cfg, p, p, M.FP32_K).greedy(prompt, 64)
    assert np.array_equal(res.tokens, ref.tokens)
