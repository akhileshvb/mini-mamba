"""Angle-state drift studies.

    python -m eval.angle_drift drift      [--steps 2048]   # fp32 vs bf16-rounded in_proj (torch reference)
    python -m eval.angle_drift offset                      # (a) constant angle offsets mid-sequence
    python -m eval.angle_drift quant                       # (b) b-bit fake-quant of angles / dd_dt
    python -m eval.angle_drift timescale                   # (c) per-head rotation-rate error vs retention
    python -m eval.angle_drift all

Hypothesis under test: only RELATIVE angle error matters, i.e. the error in θ_t - θ_s over the span
(t - s) the state actually remembers. An absolute offset or a slow drift common to the whole history
is harmless. (a)-(c) use the MLX fp32 model on real text (WikiText-103 test, Llama-3.1 tokenizer);
see the section "Follow-up studies" below. The `drift` study is documented next.

drift: uses the torch reference (mamba3/reference_torch.py). Two runs consume the IDENTICAL token
stream:
  * fp32: the plain reference.
  * bf16-in_proj: the same, but in_proj's output (z, x, B, C, dd_dt, dd_A, trap, angles) is
    rounded to bf16, which is where CUDA's dominant angle error comes from (docs/mamba3_math.md §2).
    Nothing else is rounded.
Prompt: the 32-token golden decode prompt. Continuation: sampled from the fp32 run at T=1 with a
fixed seed. Greedy decoding of a 187M model falls into repetition loops where every NLL is ~0 and
differences vanish.

Per step it records, per layer, the RMS circular distance between the two angle states (rad),
plus the next-token NLL under each run and KL(fp32 || bf16). Writes CSV + PNG to --out.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from mamba3 import reference_torch as R

GOLDEN_DECODE = Path("tests/golden/siso-187m/decode_trimmed.npz")


def bf16_round(name, t):
    return t.to(torch.bfloat16).float()


def circ_rms(a: torch.Tensor, b: torch.Tensor) -> float:
    d = torch.remainder(a.double() - b.double() + math.pi, 2 * math.pi) - math.pi
    return d.square().mean().sqrt().item()


def run(steps: int, seed: int):
    cfg, p = R.load_model("weights/siso-187m")
    prompt = torch.from_numpy(np.load(GOLDEN_DECODE)["prompt_ids"])
    _, lg32, st32 = R.forward(cfg, p, prompt)
    _, lgbf, stbf = R.forward(cfg, p, prompt, in_proj_hook=bf16_round)
    l32, lbf = lg32[:, -1], lgbf[:, -1]
    gen = torch.Generator().manual_seed(seed)
    rows = []
    for s in range(steps):
        lp32, lpbf = F.log_softmax(l32[0].double(), -1), F.log_softmax(lbf[0].double(), -1)
        tok = torch.multinomial(lp32.exp(), 1, generator=gen)  # (1,)
        kl = (lp32.exp() * (lp32 - lpbf)).sum().item()
        nll32, nllbf = -lp32[tok].item(), -lpbf[tok].item()
        _, l32 = R.model_step(cfg, p, tok, st32)
        _, lbf = R.model_step(cfg, p, tok, stbf, in_proj_hook=bf16_round)
        rows.append({"step": s, "token": int(tok), "nll_fp32": nll32, "nll_bf16": nllbf,
                     "dnll": nllbf - nll32, "kl_fp32_bf16": kl,
                     **{f"angle_rms_L{i}": circ_rms(st32[i].angle, stbf[i].angle) for i in range(cfg.n_layer)}})
        if s % 256 == 0:
            print(f"step {s:4d}: angle rms L0 {rows[-1]['angle_rms_L0']:.4f} L11 {rows[-1]['angle_rms_L11']:.4f} "
                  f"|dnll| {abs(rows[-1]['dnll']):.4f} kl {kl:.2e}")
    return cfg, rows


def rolling(x: np.ndarray, w: int) -> np.ndarray:
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.full_like(x, np.nan)
    out[w - 1:] = (c[w:] - c[:-w]) / w
    return out


def plot(rows, n_layer: int, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Tokens: reference palette (light). Ordinal blue ramp steps 300/500/700 for highlighted layers.
    SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#c9c8c2", "#e8e7e3"
    HIGHLIGHT = {0: "#6da7ec", 6: "#256abf", 11: "#0d366b"}
    step = np.array([r["step"] for r in rows])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7.2), sharex=True, facecolor=SURFACE,
                                   gridspec_kw={"height_ratios": [3, 2], "hspace": 0.18})
    for ax in (ax1, ax2):
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(MUTED)
        ax.tick_params(colors=INK2, labelsize=9)

    for i in range(n_layer):
        y = np.array([r[f"angle_rms_L{i}"] for r in rows])
        if i in HIGHLIGHT:
            continue
        ax1.plot(step, y, color=MUTED, linewidth=1.0, zorder=1)
    ends = {}
    for i, col in HIGHLIGHT.items():
        y = np.array([r[f"angle_rms_L{i}"] for r in rows])
        ax1.plot(step, y, color=col, linewidth=2.0, zorder=3, label=f"layer {i}")
        ends[i] = y[-1]
    # End labels, pushed apart to >= ~11 pt on the log axis so they never collide.
    placed = []
    for i in sorted(ends, key=lambda j: ends[j]):
        dy = 0.0
        for prev_y, prev_dy in placed:
            gap_pt = 72 * np.log10(ends[i] / prev_y) * 1.6 + dy - prev_dy   # ~pt per decade at this size
            if gap_pt < 11:
                dy = prev_dy + 11 - 72 * np.log10(ends[i] / prev_y) * 1.6
        placed.append((ends[i], dy))
        ax1.annotate(f"L{i}", (step[-1], ends[i]), xytext=(6, dy), textcoords="offset points",
                     va="center", fontsize=9, color=INK)
    ax1.plot([], [], color=MUTED, linewidth=1.0, label="other layers")
    ax1.set_yscale("log")
    ax1.set_ylabel("RMS angle-state divergence (rad)", color=INK2, fontsize=10)
    ax1.set_title("Angle-state divergence, fp32 vs bf16-rounded in_proj output (torch reference)",
                  color=INK, fontsize=11, loc="left")
    ax1.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="lower right")

    d = np.array([r["dnll"] for r in rows])
    ax2.plot(step, d, color=MUTED, linewidth=0.6, zorder=1, label="per-token ΔNLL (bf16 − fp32)")
    ax2.plot(step, rolling(np.abs(d), 64), color="#256abf", linewidth=2.0, zorder=3,
             label="|ΔNLL|, 64-token rolling mean")
    ax2.axhline(0, color=INK2, linewidth=0.8)
    ax2.set_ylabel("ΔNLL (nats)", color=INK2, fontsize=10)
    ax2.set_xlabel("decode step (after 32-token prompt)", color=INK2, fontsize=10)
    ax2.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper left")
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=SURFACE)


def main_drift(args):
    cfg, rows = run(args.steps, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    csv_path, png_path = args.out / "angle_drift.csv", args.out / "angle_drift.png"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    plot(rows, cfg.n_layer, png_path)
    d = np.array([r["dnll"] for r in rows])
    for a, b in ((0, 256), (256, 1024), (1024, len(rows))):
        print(f"steps {a}-{b}: mean|dNLL| {np.abs(d[a:b]).mean():.4f}, mean dNLL {d[a:b].mean():+.4f}, "
              f"mean KL {np.mean([r['kl_fp32_bf16'] for r in rows[a:b]]):.2e}, "
              f"angle rms L0/L11 at end {rows[b-1]['angle_rms_L0']:.3f}/{rows[b-1]['angle_rms_L11']:.3f}")
    print(f"mean NLL fp32 {np.mean([r['nll_fp32'] for r in rows]):.4f}, bf16 {np.mean([r['nll_bf16'] for r in rows]):.4f}")
    print(f"wrote {csv_path}, {png_path}")



# ======================================================================================
# Follow-up studies (a)-(c): MLX fp32 model, real text, teacher-forced via forward_chunked
# (same math as stepping; validated against the torch reference at ~1e-6, tests/test_mlx.py).
# ======================================================================================

WIKITEXT = Path("data/wikitext/wikitext-103-raw-v1/test-00000-of-00001.parquet")
TOKENIZER = Path("data/tokenizer-llama31")
WIN = 2080                     # 1 BOS + 2079 text tokens; 2048-step horizon after a 32-token prefix
N_CALIB, N_EVAL = 2, 4         # non-overlapping windows: calibration first, then evaluation
BLUE = {300: "#6da7ec", 450: "#2a78d6", 550: "#1c5cab", 700: "#0d366b"}
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#c9c8c2", "#e8e7e3"


def text_windows():
    """(calib (N_CALIB, WIN), eval (N_EVAL, WIN)) int32 token windows from WikiText-103 test."""
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    if not WIKITEXT.exists() or not (TOKENIZER / "tokenizer.json").exists():
        raise SystemExit("missing data; see README (hf download Salesforce/wikitext, unsloth/Meta-Llama-3.1-8B)")
    tok = AutoTokenizer.from_pretrained(str(TOKENIZER))
    ids = tok("".join(pq.read_table(WIKITEXT).column("text").to_pylist()), add_special_tokens=False).input_ids
    n = WIN - 1
    wins = [[tok.bos_token_id] + ids[k * n:(k + 1) * n] for k in range(N_CALIB + N_EVAL)]
    arr = np.array(wins, dtype=np.int32)
    return arr[:N_CALIB], arr[N_CALIB:]


def _mx():
    import mlx.core as mx
    from mamba3 import model as M
    return mx, M


def nll_per_position(cfg, p, final_hidden, ids, chunk=256):
    """(B, L-1) next-token NLL from final hidden states, without materializing (B, L, V) logits."""
    mx, M = _mx()
    out = []
    for c0 in range(0, final_hidden.shape[1] - 1, chunk):
        c1 = min(c0 + chunk, final_hidden.shape[1] - 1)
        lg = M._lin(final_hidden[:, c0:c1], p["lm_head.weight"], M.FP32).astype(mx.float32)
        tgt = mx.take_along_axis(lg, ids[:, c0 + 1:c1 + 1, None], axis=-1)[..., 0]
        out.append(mx.logsumexp(lg, axis=-1) - tgt)
    r = mx.concatenate(out, axis=1)
    mx.eval(r)
    return np.array(r, dtype=np.float64)


def eval_nll(cfg, p, ids, quant=None, cache=None, prec=None):
    mx, M = _mx()
    prec = M.FP32 if prec is None else prec
    fh, _, cache = M.forward_chunked(cfg, p, mx.array(ids), cache=cache, quant=quant, prec=prec, logits=False)
    return nll_per_position(cfg, p, fh, mx.array(ids)), cache


def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=9)


def _fig(nrows, height):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(nrows, 1, figsize=(9, height), facecolor=SURFACE, squeeze=False)
    for ax in axes[:, 0]:
        _style(ax)
    return fig, axes[:, 0]


# ---- (a) constant angle offset mid-sequence --------------------------------------------

def offset_cache(cache, c: float, consistent: bool, M):
    """Add c rad to every angle state. If `consistent`, also rotate the stored k and ssm by c:
    a pure change of reference frame, which must leave every future output unchanged. Otherwise
    the angle is offset against a history rotated by the old angles: a relative-angle error of c."""
    out = []
    for st in cache:
        ang = st.angle + c
        if consistent:
            off = (ang - st.angle)
            k = M.rotate_pairwise(st.k, off[:, None])            # (B, R, H, N)
            ssm = M.rotate_pairwise(st.ssm, off[:, :, None])     # rotate each P-row's N vector
            out.append(M.LayerState(angle=ang, ssm=ssm, k=k, v=st.v))
        else:
            out.append(M.LayerState(angle=ang, ssm=st.ssm, k=st.k, v=st.v))
    return tuple(out)


def main_offset(args):
    mx, M = _mx()
    cfg, p = M.load_model()
    _, ev = text_windows()
    T0 = 1024                                       # offset applied after this many tokens
    _, _, c0 = M.forward_chunked(cfg, p, mx.array(ev[:, :T0]), logits=False)
    rest = ev[:, T0 - 1:]                           # overlap one token so NLL targets line up
    base, _ = eval_nll(cfg, p, rest[:, 1:], cache=c0)
    variants = [("consistent offset c=1 rad (angle + k + ssm)", 1.0, True)] + \
               [(f"angle-only offset c={c:g} rad", c, False) for c in (0.01, 0.1, 1.0)]
    rows, curves = {}, {}
    for name, c, cons in variants:
        nll, _ = eval_nll(cfg, p, rest[:, 1:], cache=offset_cache(c0, c, cons, M))
        d = nll - base                                 # (B, L-1)
        curves[name] = np.abs(d).mean(0)
        rows[name] = {"mean_dnll": float(d.mean()), "max_abs_dnll": float(np.abs(d).max()),
                      "mean_abs_dnll_first64": float(np.abs(d[:, :64]).mean()),
                      "mean_abs_dnll_last512": float(np.abs(d[:, -512:]).mean())}
        print(f"{name:45s} mean ΔNLL {d.mean():+.2e}  max|ΔNLL| {np.abs(d).max():.2e}  "
              f"mean|ΔNLL| first 64 {rows[name]['mean_abs_dnll_first64']:.2e} last 512 {rows[name]['mean_abs_dnll_last512']:.2e}")
    fig, (ax,) = _fig(1, 4.6)
    x = np.arange(1, len(next(iter(curves.values()))) + 1)
    colors = [INK, BLUE[300], BLUE[550], BLUE[700]]
    for (name, *_), col in zip(variants, colors):
        y = rolling(np.maximum(curves[name], 1e-12), 16)
        ax.plot(x, y, color=col, linewidth=2.0, linestyle="--" if "consistent" in name else "-", label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(f"tokens after the offset (offset applied at token {T0})", color=INK2, fontsize=10)
    ax.set_ylabel("|ΔNLL| (nats), 16-token rolling mean", color=INK2, fontsize=10)
    ax.set_title("Angle offset applied mid-sequence: frame change vs mismatch with stored history",
                 color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="center left", bbox_to_anchor=(0.0, 0.3))
    _save(fig, args.out / "angle_offset.png")
    _write_json(args.out / "angle_offset.json", {"offset_at_token": T0, "windows": int(ev.shape[0]), "variants": rows})


# ---- (b) b-bit fake quantization of the angles / dd_dt slices ---------------------------

def calib_absmax(cfg, p, calib, slices, prec=None):
    """Per-layer absmax of each in_proj slice over the calibration windows."""
    mx, M = _mx()
    rec = {}
    M.forward_chunked(cfg, p, mx.array(calib), prec=M.FP32 if prec is None else prec, record=rec, logits=False)
    bounds = np.cumsum([0] + cfg.split_sizes)
    idx = {n: i for i, n in enumerate(M.IN_PROJ_SLICES)}
    out = {}
    for i in range(cfg.n_layer):
        z = rec[f"backbone.layers.{i}.mixer.in_proj.out0"]
        for s in slices:
            out[(i, s)] = float(mx.abs(z[..., int(bounds[idx[s]]):int(bounds[idx[s] + 1])]).max())
    return out


def uniform_fq(absmax: float, bits: int, mode: str):
    """Symmetric uniform b-bit fake quant on [-absmax, absmax]. mode 'rtn' (unbiased on average)
    or 'floor' (biased: -Δ/2 on average, the deliberately systematic error)."""
    mx, _ = _mx()
    qmax = 2 ** (bits - 1) - 1
    delta = absmax / qmax
    rnd = mx.round if mode == "rtn" else mx.floor
    return lambda x: mx.clip(rnd(x / delta), -qmax, qmax) * delta


def main_quant(args):
    """Quantization experiment: fp32 with wrap_angles on (eval/common.py QUANT_PREC)."""
    mx, M = _mx()
    from eval.common import QUANT_PREC
    cfg, p = M.load_model()
    calib, ev = text_windows()
    slices, bits_list, modes = ("angles", "dd_dt"), (8, 6, 4, 3), ("rtn", "floor")
    amax = calib_absmax(cfg, p, calib, slices, prec=QUANT_PREC)
    base, _ = eval_nll(cfg, p, ev, prec=QUANT_PREC)
    print(f"baseline mean NLL {base.mean():.4f} nats over {ev.shape[0]} x {ev.shape[1] - 1} tokens")
    res, curves = {}, {}
    for s in slices:
        for bits in bits_list:
            for mode in modes:
                q = M.QuantConfig(rules=[(f"backbone.layers.{i}.mixer.in_proj.{s}", uniform_fq(amax[(i, s)], bits, mode))
                                         for i in range(cfg.n_layer)])
                nll, _ = eval_nll(cfg, p, ev, quant=q, prec=QUANT_PREC)
                d = (nll - base).mean(0)                                    # mean over windows, per position
                curves[(s, bits, mode)] = d
                thirds = [float(d[a:b].mean()) for a, b in ((32, 712), (712, 1392), (1392, len(d)))]
                res[f"{s}/{bits}b/{mode}"] = {"mean_dnll": float(d.mean()), "mean_dnll_by_third": thirds}
                print(f"{s:6s} {bits}b {mode:5s}: mean ΔNLL {d.mean():+.4f}  by third of sequence "
                      + " ".join(f"{t:+.4f}" for t in thirds))
    fig, axes = _fig(2, 8.4)
    fig.set_size_inches(11, 8.4)
    shades = dict(zip(bits_list, (BLUE[300], BLUE[450], BLUE[550], BLUE[700])))
    B = 256                                                     # position bucket (tokens)
    n = (ev.shape[1] - 1) // B
    xc = (np.arange(n) + 0.5) * B
    for ax, s in zip(axes, slices):
        for bits in bits_list:
            for mode in modes:
                y = curves[(s, bits, mode)][: n * B].reshape(n, B).mean(1)
                ax.plot(xc, y, color=shades[bits], linewidth=2.0, marker="o", markersize=4,
                        linestyle="-" if mode == "rtn" else "--",
                        label=f"{bits}-bit, {'round-to-nearest' if mode == 'rtn' else 'floor (biased)'}")
        ax.axhline(0, color=INK2, linewidth=0.8)
        ax.set_yscale("symlog", linthresh=1e-3)
        ax.set_ylabel(f"ΔNLL (nats), mean per {B}-token bucket", color=INK2, fontsize=10)
        ax.set_title(f"Fake-quantized in_proj slice: {s} (per-layer absmax range)", color=INK, fontsize=11, loc="left")
    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    axes[-1].set_xlabel("token position (teacher-forced real text)", color=INK2, fontsize=10)
    fig.subplots_adjust(hspace=0.3)
    _save(fig, args.out / "angle_quant.png")
    _write_json(args.out / "angle_quant.json", {"precision": QUANT_PREC.name, "baseline_mean_nll": float(base.mean()), "absmax": {f"L{i}/{s}": v for (i, s), v in amax.items()}, "results": res})


# ---- (c) per-head rotation-rate error vs retention timescale -----------------------------

def head_stats(cfg, p, calib):
    """Per (layer, head): retention timescale τ = 1 / mean(-A·dt) [tokens], and mean |angle
    increment| ω = mean |π·tanh(angles)·dt| [rad/token], over the calibration windows."""
    mx, M = _mx()
    rec = {}
    M.forward_chunked(cfg, p, mx.array(calib), record=rec, logits=False)
    tau, omega = np.zeros((cfg.n_layer, cfg.nheads)), np.zeros((cfg.n_layer, cfg.nheads))
    for i in range(cfg.n_layer):
        pre = f"backbone.layers.{i}.mixer"
        _, _, _, _, dd_dt, dd_A, _, ang = M.split_in_proj(cfg, rec[f"{pre}.in_proj.out0"])
        A = mx.minimum(-M.heavy_tail_activation(dd_A), -cfg.A_floor)
        dt = M.softplus(dd_dt + p[f"{pre}.dt_bias"])
        inc = math.pi * mx.abs(mx.tanh(ang))[..., None, :] * dt[..., None]      # (B, L, H, S)
        tau[i] = np.array(1.0 / mx.mean(-A * dt, axis=(0, 1)))
        omega[i] = np.array(mx.mean(inc, axis=(0, 1, 3)))
    return tau, omega


def kl_and_dnll(cfg, p, fh_base, fh, ids, chunk=256):
    """Mean per-token KL(base || perturbed) and mean ΔNLL (perturbed - base), from final hidden
    states, in position chunks (no full (B, L, V) logits held)."""
    mx, M = _mx()
    kl_sum, d_sum, n = 0.0, 0.0, 0
    W = p["lm_head.weight"]
    for c0 in range(0, fh.shape[1] - 1, chunk):
        c1 = min(c0 + chunk, fh.shape[1] - 1)
        lb = M._lin(fh_base[:, c0:c1], W, M.FP32)
        lp = M._lin(fh[:, c0:c1], W, M.FP32)
        lb = lb - mx.logsumexp(lb, axis=-1, keepdims=True)
        lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
        kl = mx.sum(mx.exp(lb) * (lb - lp), axis=-1)
        tgt = ids[:, c0 + 1:c1 + 1, None]
        d = mx.take_along_axis(lb, tgt, axis=-1)[..., 0] - mx.take_along_axis(lp, tgt, axis=-1)[..., 0]
        kl_sum += float(kl.sum())
        d_sum += float(d.sum())
        n += kl.size
    return kl_sum / n, d_sum / n


def main_timescale(args):
    mx, M = _mx()
    cfg, p = M.load_model()
    calib, ev = text_windows()
    ev = ev[:2]                                     # 288 runs; 2 windows keeps this to a few minutes
    tau, omega = head_stats(cfg, p, calib)
    ids = mx.array(ev)
    fh_base, _, _ = M.forward_chunked(cfg, p, ids, logits=False)
    mx.eval(fh_base)
    eps = 0.05                                      # +5% rotation-rate error on one head
    kl, dnll = np.zeros((cfg.n_layer, cfg.nheads)), np.zeros((cfg.n_layer, cfg.nheads))
    for i in range(cfg.n_layer):
        for h in range(cfg.nheads):
            scale = mx.array(np.where(np.arange(cfg.nheads) == h, 1 + eps, 1.0).astype(np.float32))[:, None]
            q = M.QuantConfig(rules=[(f"backbone.layers.{i}.mixer.angle_inc", lambda x, s=scale: x * s)])
            fh, _, _ = M.forward_chunked(cfg, p, ids, quant=q, logits=False)
            kl[i, h], dnll[i, h] = kl_and_dnll(cfg, p, fh_base, fh, ids)
        print(f"layer {i}: KL per head {kl[i].min():.1e}..{kl[i].max():.1e}, ΔNLL {dnll[i].min():+.1e}..{dnll[i].max():+.1e}")
    x1, x2 = tau.ravel(), (tau * omega).ravel()
    rho = {"kl_vs_tau": spearman(x1, kl.ravel()), "kl_vs_tau_omega": spearman(x2, kl.ravel()),
           "kl_vs_omega": spearman(omega.ravel(), kl.ravel()),
           "dnll_vs_tau": spearman(x1, dnll.ravel()), "dnll_vs_tau_omega": spearman(x2, dnll.ravel())}
    print("Spearman: " + ", ".join(f"{k} {v:+.2f}" for k, v in rho.items()))
    fig, axes = _fig(3, 11.5)
    panels = ((axes[0], x1, kl.ravel(), "retention timescale τ = 1/mean(−A·dt) (tokens)", "KL(base‖perturbed) per token", rho["kl_vs_tau"], "log"),
              (axes[1], x2, kl.ravel(), "τ·ω: rotation accumulated over the retention window (rad)", "KL(base‖perturbed) per token", rho["kl_vs_tau_omega"], "log"),
              (axes[2], x1, dnll.ravel(), "retention timescale τ = 1/mean(−A·dt) (tokens)", "ΔNLL (nats), mean over tokens", rho["dnll_vs_tau"], "symlog"))
    for ax, x, y, xl, yl, r, ys in panels:
        ax.scatter(x, y, s=18, color=BLUE[450], edgecolors=SURFACE, linewidths=0.6, zorder=3)
        ax.set_xscale("log")
        if ys == "symlog":
            ax.set_yscale("symlog", linthresh=1e-5)
            ax.axhline(0, color=INK2, linewidth=0.8)
        else:
            ax.set_yscale("log")
        ax.set_xlabel(xl, color=INK2, fontsize=10)
        ax.set_ylabel(yl, color=INK2, fontsize=10)
        ax.text(0.99, 0.04, f"Spearman ρ = {r:+.2f}", transform=ax.transAxes, ha="right", color=INK2, fontsize=9)
    axes[0].set_title(f"+{eps:.0%} rotation-rate error on one head at a time (288 heads, 2 x 2080 tokens)",
                      color=INK, fontsize=11, loc="left")
    fig.subplots_adjust(hspace=0.4)
    _save(fig, args.out / "angle_timescale.png")
    with open(args.out / "angle_timescale.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layer", "head", "tau_tokens", "omega_rad_per_token", "tau_x_omega_rad", "kl", "dnll"])
        for i in range(cfg.n_layer):
            for h in range(cfg.nheads):
                w.writerow([i, h, tau[i, h], omega[i, h], tau[i, h] * omega[i, h], kl[i, h], dnll[i, h]])
    _write_json(args.out / "angle_timescale.json", {"eps": eps, "windows": int(ev.shape[0]), "spearman": rho})


def spearman(x, y) -> float:
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    print(f"wrote {path}")


def _write_json(path: Path, obj) -> None:
    import json
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("study", nargs="?", default="drift", choices=["drift", "offset", "quant", "timescale", "all"])
    ap.add_argument("--steps", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    studies = {"drift": main_drift, "offset": main_offset, "quant": main_quant, "timescale": main_timescale}
    for name in (studies if args.study == "all" else [args.study]):
        studies[name](args)


if __name__ == "__main__":
    main()
