"""State checkpoints (mamba3/statecodec.py).

  - the bit packer round-trips every width;
  - the allocation is non-increasing along a head's components, keeps the top one, and grows with the gain;
  - decode(encode(cache)) has the original shapes and dtypes, is deterministic, and its error falls as
    theta falls (near-lossless at a tiny theta), while the file grows;
  - a fresh (all-zero) state survives;
  - on a real state, the checkpoint is much smaller than the state and the model continues from it
    with nearly the same predictions.
"""

from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mamba3 import model as M
from mamba3 import statecodec as SC

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 7, 8, 16])
def test_pack_roundtrip(bits):
    v = np.random.default_rng(bits).integers(0, 2 ** bits, size=1001)
    buf = SC._pack(v, bits)
    assert len(buf) == SC._nbytes(len(v), bits)
    assert np.array_equal(SC._unpack(memoryview(buf), len(v), bits), v)


def test_allocation_shape():
    rng = np.random.default_rng(0)
    s = np.sort(rng.random((5, 16)) ** 4, -1)[:, ::-1]
    gain = np.array([1.0, 2.0, 10.0, 100.0, 500.0])
    b = SC.allocate(s, gain, theta=1e-2)
    assert np.all(np.diff(b, axis=-1) <= 0) and np.all(b[:, 0] >= 2) and b.max() <= 8
    assert set(np.unique(b)) <= {0, 2, 3, 4, 5, 6, 7, 8}
    same = SC.allocate(np.repeat(s[:1], 5, 0), gain, theta=1e-2)
    assert np.all(np.diff(same.sum(-1)) >= 0) and same[-1].sum() > same[0].sum()      # slower decay, more bits
    assert np.array_equal(SC.allocate(s, gain, 1e-2, gamma=0.0), SC.allocate(s, np.ones(5), 1e-2))
    assert np.all(SC.allocate(np.zeros((2, 16)), gain[:2], 1e-2) == 0)


def _random_cache(H=6, P=16, N=32, S=8, R=1, L=3, seed=0, dtype=mx.float32):
    """Low-rank-plus-noise states, like a decayed sum of rank-1 writes."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(L):
        x, k = rng.normal(size=(H, P, 12)), rng.normal(size=(H, N, 12))
        w = 0.6 ** np.arange(12)
        ssm = np.einsum("hpj,hnj,j->hpn", x, k, w)[None]
        out.append(M.LayerState(angle=mx.array(rng.uniform(-20, 20, (1, H, S)).astype(np.float32)),
                                ssm=mx.array(ssm.astype(np.float32)).astype(dtype),
                                k=mx.array(rng.normal(size=(1, R, H, N)).astype(np.float32)),
                                v=mx.array(rng.normal(size=(1, H, P)).astype(np.float32))))
    return tuple(out), np.exp(rng.uniform(0, 5, (L, H)))


def _rel(a, b):
    a, b = np.array(a.astype(mx.float32), np.float64), np.array(b.astype(mx.float32), np.float64)
    return float(np.sum((a - b) ** 2) / np.sum(a ** 2))


@pytest.mark.parametrize("dtype,R", [(mx.float32, 1), (mx.bfloat16, 1), (mx.float32, 4)])
def test_roundtrip(dtype, R):
    cache, gain = _random_cache(dtype=dtype, R=R)
    sizes, errs = [], []
    for theta in (1e-7, 1e-3, 1e-1):
        blob = SC.encode(cache, gain, theta=theta)
        assert blob == SC.encode(cache, gain, theta=theta)
        back = SC.decode(blob)
        for a, b in zip(cache, back):
            assert [x.shape for x in a.arrays()] == [x.shape for x in b.arrays()]
            assert [x.dtype for x in a.arrays()] == [x.dtype for x in b.arrays()]
        sizes.append(len(blob))
        errs.append(max(_rel(a.ssm, b.ssm) for a, b in zip(cache, back)))
        # small fields: 8-bit k and v, 16-bit angle modulo 2 pi
        for a, b in zip(cache, back):
            assert _rel(a.k, b.k) < 1e-3 and _rel(a.v, b.v) < 1e-3
            d = np.array(a.angle) - np.array(b.angle)
            assert np.abs(np.angle(np.exp(1j * d))).max() < 2 * np.pi / 65536 + 1e-5
    assert sizes[0] > sizes[1] > sizes[2] and errs[0] < errs[1] < errs[2]
    assert errs[0] < 1e-3                                  # 8-bit columns of all components
    assert SC.decode(SC.encode(cache, gain, compress=False))[0].ssm.shape == cache[0].ssm.shape


def test_rank_follows_allocation():
    cache, gain = _random_cache()
    st = {}
    SC.encode(cache, gain, theta=1e-2, stats=st)
    assert st["rank"].shape == gain.shape and st["rank"].min() >= 1 and st["rank"].max() <= 12
    lo, hi = {}, {}
    SC.encode(cache, gain, theta=1e-1, stats=lo)
    SC.encode(cache, gain, theta=1e-4, stats=hi)
    assert np.all(lo["rank"] <= hi["rank"])


def test_zero_state_and_errors():
    cache = tuple(M.LayerState(mx.zeros((1, 4, 8)), mx.zeros((1, 4, 16, 32)), mx.zeros((1, 1, 4, 32)), mx.zeros((1, 4, 16)))
                  for _ in range(2))
    back = SC.decode(SC.encode(cache, np.ones((2, 4))))
    assert all(float(mx.abs(a).max()) == 0 for st in back for a in st.arrays())
    with pytest.raises(ValueError):
        SC.encode(cache, np.ones((3, 4)))
    two = tuple(M.LayerState(*(mx.concatenate([a, a]) for a in st.arrays())) for st in cache)
    with pytest.raises(ValueError):
        SC.encode(two, np.ones((2, 4)))
    with pytest.raises(ValueError):
        SC.decode(b"nope")


@pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")
def test_real_state_continues():
    path, gf = ROOT / "weights/siso-187m-mlx", ROOT / "results/state_decay_gain_siso-187m.npy"
    if not (path / "model.safetensors").exists() or not gf.exists():
        pytest.skip("needs weights/siso-187m-mlx and its decay statistic")
    prec = M.NATIVE_BF16_K
    cfg, p = M.load_model(path, prec=prec)
    ids = np.random.default_rng(0).integers(1000, 30000, size=(1, 320))
    ids[0, 160:288] = ids[0, 16:144]                       # a repeat, so the state matters
    _, _, cache = M.forward_chunked(cfg, p, mx.array(ids[:, :256]), prec=prec, logits=False)
    blob = SC.encode(cache, np.load(gf), theta=1e-3)
    assert len(blob) * 10 < SC.dense_bytes(cache)
    _, l0, _ = M.forward_chunked(cfg, p, mx.array(ids[:, 256:]), cache=cache, prec=prec)
    _, l1, _ = M.forward_chunked(cfg, p, mx.array(ids[:, 256:]), cache=SC.decode(blob), prec=prec)
    p0 = l0.astype(mx.float32) - mx.logsumexp(l0.astype(mx.float32), -1, keepdims=True)
    p1 = l1.astype(mx.float32) - mx.logsumexp(l1.astype(mx.float32), -1, keepdims=True)
    kl = float((mx.exp(p0) * (p0 - p1)).sum(-1).mean())
    assert kl < 0.05, kl
