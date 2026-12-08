"""Composable context caches (mamba3/compose.py).

  - a segment appended to the state it was recorded after gives back the state the model reached (all layers);
  - appended to a different context it is exact in layer 0, SISO and MIMO, whether it was recorded from a
    blank or a warm state (this checks the decay, the rotation and the open trapezoid write);
  - join is append's associativity: append(append(c, a), b) == append(c, join(a, b));
  - pack / unpack round-trip and are much smaller than the segment;
  - on text, a segment recorded after a warm preamble carries an earlier document through, and one
    recorded from a blank state loses most of it (the reason for the preamble).
"""

from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mamba3 import compose as C
from mamba3 import model as M

ROOT = Path(__file__).resolve().parent.parent
PREC = M.NATIVE_BF16_K
pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")
_models = {}


def load(name):
    path = ROOT / f"weights/{name}-mlx"
    if not (path / "model.safetensors").exists():
        pytest.skip(f"needs weights/{name}-mlx")
    if name not in _models:
        _models[name] = M.load_model(path, prec=PREC)
    return _models[name]


def ids(seed, n, batch=2):
    return np.random.default_rng(seed).integers(1000, 30000, size=(batch, n))


def run(cfg, p, x, cache=None):
    return M.forward_chunked(cfg, p, mx.array(x), cache=cache, prec=PREC, logits=False)[2]


def rel(a, b):
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    return float(mx.sqrt(mx.sum((a - b) ** 2) / mx.sum(a ** 2)))


def close(got, want, tol):
    assert rel(want.ssm, got.ssm) < tol, rel(want.ssm, got.ssm)
    assert rel(want.k, got.k) < tol and rel(want.v, got.v) < tol
    assert float(mx.abs(mx.sin((got.angle.astype(mx.float32) - want.angle.astype(mx.float32)) / 2)).max()) < tol


@pytest.mark.parametrize("name", ["siso-187m", "mimo-187m"])
def test_same_base_is_exact(name):
    cfg, p = load(name)
    base = run(cfg, p, ids(0, 48))
    seg, after = C.segment(cfg, p, ids(1, 40), base, PREC)
    assert seg.tokens == 40
    for got, want in zip(C.append(cfg, p, base, seg), after):
        close(got, want, 2e-3)
        assert got.ssm.dtype == want.ssm.dtype and got.k.dtype == want.k.dtype


@pytest.mark.parametrize("name", ["siso-187m", "mimo-187m"])
@pytest.mark.parametrize("warm", [False, True])
def test_layer0_exact_after_any_context(name, warm):
    cfg, p = load(name)
    a, b = ids(2, 56), ids(3, 40)
    seg, _ = C.segment(cfg, p, b, run(cfg, p, ids(4, 32)) if warm else None, PREC)
    ctx = run(cfg, p, a)
    want = run(cfg, p, b, ctx)
    got = C.append(cfg, p, ctx, seg)
    close(got[0], want[0], 2e-3)
    assert rel(want[-1].ssm, got[-1].ssm) > 0.05          # and it is an approximation above layer 0


def test_join_is_associative():
    cfg, p = load("siso-187m")
    base = run(cfg, p, ids(5, 32))
    a, _ = C.segment(cfg, p, ids(6, 24), base, PREC)
    b, _ = C.segment(cfg, p, ids(7, 40), base, PREC)
    ctx = run(cfg, p, ids(8, 48))
    ab = C.join(cfg, p, a, b)
    assert ab.tokens == 64
    for got, want in zip(C.append(cfg, p, ctx, ab), C.append(cfg, p, C.append(cfg, p, ctx, a), b)):
        close(got, want, 2e-3)


def test_pack_roundtrip():
    cfg, p = load("siso-187m")
    seg, _ = C.segment(cfg, p, ids(9, 64, batch=1), run(cfg, p, ids(10, 32, batch=1)), PREC)
    gain = np.full((cfg.n_layer, cfg.nheads), 10.0)
    blob = C.pack(seg, gain, theta=1e-6)
    back = C.unpack(blob)
    assert back.tokens == seg.tokens
    dense = sum(a.size * 4 for a in seg.arrays())
    assert len(blob) < dense
    for s0, s1, l0, l1, d0, d1 in zip(seg.state, back.state, seg.logdec, back.logdec, seg.lead, back.lead):
        assert rel(s0.ssm, s1.ssm) < 0.02 and rel(s0.k, s1.k) < 0.02
        assert float(mx.abs(l0 - l1).max()) == 0 and float(mx.abs(d0 - d1).max()) == 0
    assert len(C.pack(seg, gain, theta=3e-3)) * 4 < len(blob)
    two, _ = C.segment(cfg, p, ids(9, 16), None, PREC)
    with pytest.raises(ValueError):
        C.pack(two, gain)
    with pytest.raises(ValueError):
        C.unpack(b"nope")
    with pytest.raises(ValueError):
        C.segment(cfg, p, ids(9, 1), None, PREC)


def test_warm_segment_keeps_the_earlier_document():
    from eval import common
    if not common.TOKEN_CACHE.exists():
        pytest.skip("needs the WikiText token cache")
    cfg, p = load("siso-187m")
    E = p["lm_head.weight"].astype(mx.float32)
    w = common.windows(385, 12, skip=8)[:, 1:].reshape(4, 3, 384)
    pre, a, b = common.windows(768, 4, skip=60), w[:, 0], w[:, 1]
    warm = run(cfg, p, pre)
    ctx = run(cfg, p, a, warm)

    def recall(cache):                                     # re-read the start of a, score the rest of it
        fh = M.forward_chunked(cfg, p, mx.array(a[:, :256]), cache=cache, prec=PREC, logits=False)[0]
        lg = fh[:, 95:-1].astype(mx.float32) @ E.T
        tgt = mx.array(a[:, 96:256])
        return float(-mx.take_along_axis(lg - mx.logsumexp(lg, -1, keepdims=True), tgt[..., None], -1).mean())

    true = recall(run(cfg, p, b, ctx))
    gone = recall(run(cfg, p, b, warm))
    warm_seg = recall(C.append(cfg, p, ctx, C.segment(cfg, p, b, warm, PREC)[0]))
    blank_seg = recall(C.append(cfg, p, ctx, C.segment(cfg, p, b, None, PREC)[0]))
    assert true < gone - 0.3                                # the model does remember a
    assert warm_seg < true + 0.5 * (gone - true), (true, warm_seg, blank_seg, gone)
    assert blank_seg > warm_seg + 0.1, (true, warm_seg, blank_seg, gone)
