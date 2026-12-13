"""Angle-state studies (default SISO 187M; --model mimo-1.5b etc.). Hypothesis: only relative angle error over the span the state
remembers matters; an absolute offset or a common drift is harmless.

    python -m eval.angles drift       # torch reference: fp32 vs bf16-rounded in_proj, 2048 sampled steps
    python -m eval.angles offset      # constant angle offset mid-sequence (frame change vs mismatch)
    python -m eval.angles quant       # b-bit fake quant of the angles / dd_dt slices
    python -m eval.angles timescale   # +5% rotation rate on one head vs its retention timescale
    python -m eval.angles all

drift samples at T=1 from the fp32 run (greedy decoding of a 187M model loops, and every NLL goes
to ~0). The other studies use the MLX model on WikiText-103: 2 calibration then 4 evaluation
windows of 2080 tokens.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
import torch.nn.functional as F

from eval.common import (BLUE, INK, INK2, MUTED, SURFACE, kl_dnll_per_position, nll_per_position, plt, save,
                         spearman, style, windows, write_json)
from mamba3 import model as M
from mamba3 import reference_torch as R
from mamba3.quant import QUANT_PREC, calib_absmax, uniform_fq

GOLDEN_DECODE = Path("tests/golden/siso-187m/decode_trimmed.npz")
WIN, N_CALIB, N_EVAL = 2080, 2, 4


def text_windows():
    return windows(WIN, N_CALIB), windows(WIN, N_EVAL, skip=N_CALIB)


def rolling(x: np.ndarray, w: int) -> np.ndarray:
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.full_like(x, np.nan)
    out[w - 1:] = (c[w:] - c[:-w]) / w
    return out


def _row(cache, b: int):
    return tuple(M.LayerState(*(a[b:b + 1] for a in st.arrays())) for st in cache)


def _cat(caches):
    return tuple(M.LayerState(*(mx.concatenate([c[i].arrays()[j] for c in caches]) for j in range(len(M.STATE_FIELDS))))
                 for i in range(len(caches[0])))


def prefill_cache(cfg, p, ids, prec=M.FP32):
    """Cache after ids (B, L), one window at a time."""
    out = []
    for b in range(ids.shape[0]):
        _, _, c = M.forward_chunked(cfg, p, mx.array(ids[b:b + 1]), prec=prec, logits=False)
        mx.eval([st.arrays() for st in c])
        out.append(c)
    return _cat(out)


def eval_nll(cfg, p, ids, quant=None, cache=None, prec=M.FP32):
    """(B, L-1) NLL, one window at a time (windows are independent; a 1.5B fp32 batch of 4 x 2080 does not fit)."""
    nlls, caches = [], []
    for b in range(ids.shape[0]):
        fh, _, c = M.forward_chunked(cfg, p, mx.array(ids[b:b + 1]), cache=None if cache is None else _row(cache, b),
                                     quant=quant, prec=prec, logits=False)
        nlls.append(nll_per_position(p, fh, ids[b:b + 1], chunk=256))
        caches.append(c)
        del fh
    return np.concatenate(nlls), _cat(caches)


def _fig(nrows, height, width=9):
    fig, axes = plt().subplots(nrows, 1, figsize=(width, height), facecolor=SURFACE, squeeze=False)
    for ax in axes[:, 0]:
        style(ax)
    return fig, axes[:, 0]


# ---- drift ---------------------------------------------------------------------------

def bf16_round(name, t):
    return t.to(torch.bfloat16).float()


def circ_rms(a: torch.Tensor, b: torch.Tensor) -> float:
    d = torch.remainder(a.double() - b.double() + math.pi, 2 * math.pi) - math.pi
    return d.square().mean().sqrt().item()


def run_drift(steps: int, seed: int):
    cfg, p = R.load_model("weights/siso-187m")
    prompt = torch.from_numpy(np.load(GOLDEN_DECODE)["prompt_ids"])
    _, lg32, st32 = R.forward(cfg, p, prompt)
    _, lgbf, stbf = R.forward(cfg, p, prompt, in_proj_hook=bf16_round)
    l32, lbf = lg32[:, -1], lgbf[:, -1]
    gen = torch.Generator().manual_seed(seed)
    rows = []
    for s in range(steps):
        lp32, lpbf = F.log_softmax(l32[0].double(), -1), F.log_softmax(lbf[0].double(), -1)
        tok = torch.multinomial(lp32.exp(), 1, generator=gen)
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


def plot_drift(rows, n_layer: int, path: Path) -> None:
    highlight = {0: BLUE[300], 6: "#256abf", 11: BLUE[700]}
    step = np.array([r["step"] for r in rows])
    fig, (ax1, ax2) = plt().subplots(2, 1, figsize=(9, 7.2), sharex=True, facecolor=SURFACE,
                                     gridspec_kw={"height_ratios": [3, 2], "hspace": 0.18})
    style(ax1)
    style(ax2)
    for i in range(n_layer):
        if i not in highlight:
            ax1.plot(step, [r[f"angle_rms_L{i}"] for r in rows], color=MUTED, linewidth=1.0, zorder=1)
    ends = {}
    for i, col in highlight.items():
        y = np.array([r[f"angle_rms_L{i}"] for r in rows])
        ax1.plot(step, y, color=col, linewidth=2.0, zorder=3, label=f"layer {i}")
        ends[i] = y[-1]
    placed = []                      # end labels at least ~11 pt apart on the log axis
    for i in sorted(ends, key=lambda j: ends[j]):
        dy = 0.0
        for prev_y, prev_dy in placed:
            if 72 * np.log10(ends[i] / prev_y) * 1.6 + dy - prev_dy < 11:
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
    ax2.plot(step, rolling(np.abs(d), 64), color="#256abf", linewidth=2.0, zorder=3, label="|ΔNLL|, 64-token rolling mean")
    ax2.axhline(0, color=INK2, linewidth=0.8)
    ax2.set_ylabel("ΔNLL (nats)", color=INK2, fontsize=10)
    ax2.set_xlabel("decode step (after 32-token prompt)", color=INK2, fontsize=10)
    ax2.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper left")
    save(fig, path)


def main_drift(args):
    cfg, rows = run_drift(args.steps, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "angle_drift.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    plot_drift(rows, cfg.n_layer, args.out / "angle_drift.png")
    d = np.array([r["dnll"] for r in rows])
    for a, b in ((0, 256), (256, 1024), (1024, len(rows))):
        print(f"steps {a}-{b}: mean|dNLL| {np.abs(d[a:b]).mean():.4f}, mean dNLL {d[a:b].mean():+.4f}, "
              f"mean KL {np.mean([r['kl_fp32_bf16'] for r in rows[a:b]]):.2e}")


# ---- offset --------------------------------------------------------------------------

def offset_cache(cfg, cache, c: float, consistent: bool):
    """Add c rad to every angle state. consistent: also rotate the stored k and ssm by c (a pure
    change of frame, which must leave every output unchanged); otherwise a relative error of c."""
    out = []
    for st in cache:
        ang = st.angle + c
        if consistent:
            off = ang - st.angle
            out.append(M.LayerState(angle=ang, ssm=M.rotate(cfg, st.ssm, off[:, :, None]),     # SISO pairs (2i, 2i+1),
                                    k=M.rotate(cfg, st.k, off[:, None]), v=st.v))             # MIMO (i, N/2 + i)
        else:
            out.append(M.LayerState(angle=ang, ssm=st.ssm, k=st.k, v=st.v))
    return tuple(out)


def main_offset(args):
    cfg, p = M.load_model(f"weights/{args.model}-mlx")
    _, ev = text_windows()
    T0 = 1024
    c0 = prefill_cache(cfg, p, ev[:, :T0])
    rest = ev[:, T0 - 1:]                           # overlap one token so NLL targets line up
    base, _ = eval_nll(cfg, p, rest[:, 1:], cache=c0)
    variants = [("consistent offset c=1 rad (angle + k + ssm)", 1.0, True)] + \
               [(f"angle-only offset c={c:g} rad", c, False) for c in (0.01, 0.1, 1.0)]
    rows, curves = {}, {}
    for name, c, cons in variants:
        nll, _ = eval_nll(cfg, p, rest[:, 1:], cache=offset_cache(cfg, c0, c, cons))
        d = nll - base
        curves[name] = np.abs(d).mean(0)
        rows[name] = {"mean_dnll": float(d.mean()), "max_abs_dnll": float(np.abs(d).max()),
                      "mean_abs_dnll_first64": float(np.abs(d[:, :64]).mean()),
                      "mean_abs_dnll_last512": float(np.abs(d[:, -512:]).mean())}
        print(f"{name:45s} mean ΔNLL {d.mean():+.2e}  max|ΔNLL| {np.abs(d).max():.2e}")
    fig, (ax,) = _fig(1, 4.6)
    x = np.arange(1, len(next(iter(curves.values()))) + 1)
    for (name, *_), col in zip(variants, [INK, BLUE[300], BLUE[550], BLUE[700]]):
        ax.plot(x, rolling(np.maximum(curves[name], 1e-12), 16), color=col, linewidth=2.0,
                linestyle="--" if "consistent" in name else "-", label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(f"tokens after the offset (offset applied at token {T0})", color=INK2, fontsize=10)
    ax.set_ylabel("|ΔNLL| (nats), 16-token rolling mean", color=INK2, fontsize=10)
    ax.set_title("Angle offset applied mid-sequence: frame change vs mismatch with stored history",
                 color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="center left", bbox_to_anchor=(0.0, 0.3))
    save(fig, args.out / "angle_offset.png")
    write_json(args.out / "angle_offset.json", {"model": args.model, "offset_at_token": T0, "windows": int(ev.shape[0]),
                                                "variants": rows})


# ---- quant ---------------------------------------------------------------------------

def main_quant(args):
    cfg, p = M.load_model(f"weights/{args.model}-mlx")
    calib, ev = text_windows()
    slices, bits_list, modes = ("angles", "dd_dt"), (8, 6, 4, 3), ("rtn", "floor")
    amax = calib_absmax(cfg, p, calib, slices)
    base, _ = eval_nll(cfg, p, ev, prec=QUANT_PREC)
    res, curves = {}, {}
    for s in slices:
        for bits in bits_list:
            for mode in modes:
                q = M.QuantConfig(rules=[(f"backbone.layers.{i}.mixer.in_proj.{s}", uniform_fq(amax[(i, s)], bits, mode))
                                         for i in range(cfg.n_layer)])
                nll, _ = eval_nll(cfg, p, ev, quant=q, prec=QUANT_PREC)
                d = (nll - base).mean(0)
                curves[(s, bits, mode)] = d
                thirds = [float(d[a:b].mean()) for a, b in ((32, 712), (712, 1392), (1392, len(d)))]
                res[f"{s}/{bits}b/{mode}"] = {"mean_dnll": float(d.mean()), "mean_dnll_by_third": thirds}
                print(f"{s:6s} {bits}b {mode:5s}: mean ΔNLL {d.mean():+.4f}  by third " + " ".join(f"{t:+.4f}" for t in thirds))
    fig, axes = _fig(2, 8.4, width=11)
    shades = dict(zip(bits_list, (BLUE[300], BLUE[450], BLUE[550], BLUE[700])))
    B = 256
    n = (ev.shape[1] - 1) // B
    xc = (np.arange(n) + 0.5) * B
    for ax, s in zip(axes, slices):
        for bits in bits_list:
            for mode in modes:
                ax.plot(xc, curves[(s, bits, mode)][: n * B].reshape(n, B).mean(1), color=shades[bits], linewidth=2.0,
                        marker="o", markersize=4, linestyle="-" if mode == "rtn" else "--",
                        label=f"{bits}-bit, {'round-to-nearest' if mode == 'rtn' else 'floor (biased)'}")
        ax.axhline(0, color=INK2, linewidth=0.8)
        ax.set_yscale("symlog", linthresh=1e-3)
        ax.set_ylabel(f"ΔNLL (nats), mean per {B}-token bucket", color=INK2, fontsize=10)
        ax.set_title(f"Fake-quantized in_proj slice: {s} (per-layer absmax range)", color=INK, fontsize=11, loc="left")
    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    axes[-1].set_xlabel("token position (teacher-forced real text)", color=INK2, fontsize=10)
    fig.subplots_adjust(hspace=0.3)
    save(fig, args.out / "angle_quant.png")
    write_json(args.out / "angle_quant.json", {"model": args.model, "precision": QUANT_PREC.name, "baseline_mean_nll": float(base.mean()),
                                               "absmax": {f"L{i}/{s}": v for (i, s), v in amax.items()}, "results": res})


# ---- timescale -----------------------------------------------------------------------

def head_stats(cfg, p, calib):
    """Per (layer, head): retention τ = 1 / mean(-A·dt) [tokens], mean |angle increment| ω [rad/token]."""
    rec = {}
    M.forward_chunked(cfg, p, mx.array(calib), record=rec, logits=False)
    tau, omega = np.zeros((cfg.n_layer, cfg.nheads)), np.zeros((cfg.n_layer, cfg.nheads))
    for i in range(cfg.n_layer):
        pre = f"backbone.layers.{i}.mixer"
        _, _, _, _, dd_dt, dd_A, _, ang = M.split_in_proj(cfg, rec[f"{pre}.in_proj.out0"])
        A = mx.minimum(-M.heavy_tail_activation(dd_A), -cfg.A_floor)
        dt = M.softplus(dd_dt + p[f"{pre}.dt_bias"])
        inc = math.pi * mx.abs(mx.tanh(ang))[..., None, :] * dt[..., None]
        tau[i] = np.array(1.0 / mx.mean(-A * dt, axis=(0, 1)))
        omega[i] = np.array(mx.mean(inc, axis=(0, 1, 3)))
    return tau, omega


def main_timescale(args):
    cfg, p = M.load_model(f"weights/{args.model}-mlx")
    calib, ev = text_windows()
    ev = ev[:2]
    tau, omega = head_stats(cfg, p, calib)
    ids = mx.array(ev)
    fh_base, _, _ = M.forward_chunked(cfg, p, ids, logits=False)
    mx.eval(fh_base)
    eps = 0.05
    kl, dnll = np.zeros((cfg.n_layer, cfg.nheads)), np.zeros((cfg.n_layer, cfg.nheads))
    for i in range(cfg.n_layer):
        for h in range(cfg.nheads):
            scale = mx.array(np.where(np.arange(cfg.nheads) == h, 1 + eps, 1.0).astype(np.float32))[:, None]
            q = M.QuantConfig(rules=[(f"backbone.layers.{i}.mixer.angle_inc", lambda x, s=scale: x * s)])
            fh, _, _ = M.forward_chunked(cfg, p, ids, quant=q, logits=False)
            k, d = kl_dnll_per_position(p, fh_base, fh, ev, chunk=256)
            kl[i, h], dnll[i, h] = k.mean(), d.mean()
        print(f"layer {i}: KL per head {kl[i].min():.1e}..{kl[i].max():.1e}")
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
    axes[0].set_title(f"+{eps:.0%} rotation-rate error on one head at a time ({cfg.n_layer * cfg.nheads} heads, "
                      f"{ev.shape[0]} x {ev.shape[1]} tokens)",
                      color=INK, fontsize=11, loc="left")
    fig.subplots_adjust(hspace=0.4)
    save(fig, args.out / "angle_timescale.png")
    with open(args.out / "angle_timescale.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layer", "head", "tau_tokens", "omega_rad_per_token", "tau_x_omega_rad", "kl", "dnll"])
        for i in range(cfg.n_layer):
            for h in range(cfg.nheads):
                w.writerow([i, h, tau[i, h], omega[i, h], tau[i, h] * omega[i, h], kl[i, h], dnll[i, h]])
    write_json(args.out / "angle_timescale.json", {"eps": eps, "windows": int(ev.shape[0]), "spearman": rho})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("study", choices=["drift", "offset", "quant", "timescale", "all"])
    ap.add_argument("--steps", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--model", default="siso-187m", help="offset / quant / timescale: checkpoint under weights/")
    args = ap.parse_args()
    studies = {"drift": main_drift, "offset": main_offset, "quant": main_quant, "timescale": main_timescale}
    for name in (studies if args.study == "all" else [args.study]):
        studies[name](args)


if __name__ == "__main__":
    main()
