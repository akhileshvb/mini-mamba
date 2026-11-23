"""Shared by the eval studies: WikiText-103 windows, per-position NLL / KL, the Evaluator, output
and plot style."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from mamba3 import model as M
from mamba3.quant import forward_hidden

DATA = Path("data")
WIKITEXT = DATA / "wikitext/wikitext-103-raw-v1/test-00000-of-00001.parquet"
WIKITEXT_TRAIN = DATA / "wikitext/wikitext-103-raw-v1/train-00000-of-00002.parquet"
TOKENIZER = DATA / "tokenizer-llama31"
TOKEN_CACHE = DATA / "wikitext103_test_llama31_ids.npy"
TRAIN_CACHE = DATA / "wikitext103_train0_llama31_ids.npy"
BOS = 128000
MODELS = ("siso-187m", "mimo-187m")


def tokenizer():
    from transformers import AutoTokenizer
    if not (TOKENIZER / "tokenizer.json").exists():
        raise SystemExit("missing tokenizer; see README")
    return AutoTokenizer.from_pretrained(str(TOKENIZER))


def wikitext_ids() -> np.ndarray:
    """WikiText-103 test, raw text concatenated, Llama-3.1 tokenized (no special tokens). Cached."""
    if TOKEN_CACHE.exists():
        return np.load(TOKEN_CACHE)
    import pyarrow.parquet as pq
    if not WIKITEXT.exists():
        raise SystemExit("missing data; see README")
    ids = tokenizer()("".join(pq.read_table(WIKITEXT).column("text").to_pylist()), add_special_tokens=False).input_ids
    arr = np.array(ids, dtype=np.int32)
    np.save(TOKEN_CACHE, arr)
    return arr


def windows(win: int, n: int, skip: int = 0, bos: int = BOS) -> np.ndarray:
    """(n, win) int32: BOS + (win - 1) test tokens each, non-overlapping, after `skip` windows of
    the same length (so calibration and evaluation windows never overlap)."""
    ids, k = wikitext_ids(), win - 1
    if (skip + n) * k > len(ids):
        raise ValueError(f"WikiText-103 test has {len(ids)} tokens: not enough for {skip + n} x {win}")
    return np.array([[bos] + list(ids[(skip + j) * k:(skip + j + 1) * k]) for j in range(n)], dtype=np.int32)


def all_windows(win: int, bos: int = BOS) -> np.ndarray:
    ids, k = wikitext_ids(), win - 1
    return np.array([[bos] + list(ids[j * k:(j + 1) * k]) for j in range(len(ids) // k)], dtype=np.int32)


def train_windows(n: int = 64, win: int = 2049, bos: int = BOS) -> np.ndarray:
    """Calibration windows from WikiText-103 train (first shard, first 12M characters). Cached."""
    if not TRAIN_CACHE.exists():
        import pyarrow.parquet as pq
        text = "".join(pq.read_table(WIKITEXT_TRAIN).column("text").to_pylist())[:12_000_000]
        np.save(TRAIN_CACHE, np.array(tokenizer()(text, add_special_tokens=False).input_ids, np.int32))
    ids, k = np.load(TRAIN_CACHE), win - 1
    assert n * k <= len(ids)
    return np.array([[bos] + list(ids[j * k:(j + 1) * k]) for j in range(n)], np.int32)


def eval_windows() -> np.ndarray:
    """The 4 x 4096 test windows of the weight-quantization studies."""
    return windows(4097, 4, skip=2)


def _logprobs(p, fh):
    lg = M._lin(fh, p["lm_head.weight"], M.FP32).astype(mx.float32)
    return lg - mx.logsumexp(lg, axis=-1, keepdims=True)


def nll_per_position(p, fh, ids, chunk: int = 512) -> np.ndarray:
    """(B, L-1) next-token NLL."""
    ids = mx.array(ids)
    out = []
    for c0 in range(0, fh.shape[1] - 1, chunk):
        c1 = min(c0 + chunk, fh.shape[1] - 1)
        lp = _logprobs(p, fh[:, c0:c1])
        out.append(-mx.take_along_axis(lp, ids[:, c0 + 1:c1 + 1, None], axis=-1)[..., 0])
        mx.eval(out[-1])
    return np.array(mx.concatenate(out, axis=1), dtype=np.float64)


def kl_dnll_per_position(p, fh_base, fh, ids, chunk: int = 512, p_pert=None) -> tuple[np.ndarray, np.ndarray]:
    """(B, L-1) KL(base || perturbed) and ΔNLL = NLL(perturbed) - NLL(base). The perturbed model
    is scored with p_pert's lm_head (default p's: only right if lm_head is unchanged)."""
    ids = mx.array(ids)
    p_pert = p if p_pert is None else p_pert
    kls, ds = [], []
    for c0 in range(0, fh.shape[1] - 1, chunk):
        c1 = min(c0 + chunk, fh.shape[1] - 1)
        lb, lq = _logprobs(p, fh_base[:, c0:c1]), _logprobs(p_pert, fh[:, c0:c1])
        kls.append(mx.sum(mx.exp(lb) * (lb - lq), axis=-1))
        tgt = ids[:, c0 + 1:c1 + 1, None]
        ds.append(mx.take_along_axis(lb, tgt, axis=-1)[..., 0] - mx.take_along_axis(lq, tgt, axis=-1)[..., 0])
        mx.eval(kls[-1], ds[-1])
    return (np.array(mx.concatenate(kls, axis=1), dtype=np.float64),
            np.array(mx.concatenate(ds, axis=1), dtype=np.float64))


def bucket(x: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean over windows, then over position buckets of `size`: (bucket centers, values)."""
    m = x.mean(0) if x.ndim == 2 else x
    n = len(m) // size
    return (np.arange(n) + 0.5) * size, m[: n * size].reshape(n, size).mean(1)


def curve_rows(kl, d, size: int = 256, **keys) -> list[dict]:
    xc, kb = bucket(kl, size)
    _, db = bucket(d, size)
    return [{**keys, "position": float(x), "kl": float(a), "dnll": float(b)} for x, a, b in zip(xc, kb, db)]


def spearman(x, y) -> float:
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


class Evaluator:
    """fp32 + wrap baseline on fixed windows; scores perturbed models (each with its own lm_head)."""

    def __init__(self, cfg, p, ids):
        self.cfg, self.p, self.ids = cfg, p, ids
        self.fh0 = forward_hidden(cfg, p, ids)

    def __call__(self, name, p, quant=None, cfg=None, curves=None, **extra) -> dict:
        t0 = time.time()
        fh = forward_hidden(cfg or self.cfg, p, self.ids, quant)
        kl, d = kl_dnll_per_position(self.p, self.fh0, fh, self.ids, p_pert=p)
        row = {"config": name, **extra, "positions": int(kl.shape[1]), "mean_dnll": float(d.mean()),
               "mean_kl": float(kl.mean()),
               **{f"mean_kl_{a}_{b}": float(kl[:, a:b].mean()) for a, b in ((0, 512), (512, 2048), (2048, 4096))
                  if b <= kl.shape[1]}}
        if curves is not None:
            curves += curve_rows(kl, d, **{k: v for k, v in extra.items() if k == "model"}, config=name)
        print(f"  {name:58s} ΔNLL {row['mean_dnll']:+.4f}  KL {row['mean_kl']:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        return row


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))
    print(f"wrote {path}")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}")


SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#c9c8c2", "#e8e7e3"
BLUE = {300: "#6da7ec", 450: "#2a78d6", 550: "#1c5cab", 700: "#0d366b"}


def plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as pyplot
    return pyplot


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=9)


def save(fig, path: Path, dpi: int = 160) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=SURFACE)
    print(f"wrote {path}")
