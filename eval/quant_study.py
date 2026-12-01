"""Quantization studies, SISO and MIMO 187M, WikiText-103. Quality runs are fp32 + wrapped angles
(QUANT_PREC) with fake quant, scored as ΔNLL and KL(fp || quantized) vs the unquantized model.

    python -m eval.quant_study <study>

Activations and states:
  ef              (SISO) angles / dd_dt slices at 4 / 3 bits: RTN vs floor, with / without error feedback
  loo             (SISO) all in_proj slices at 4 bits except one at 8; static vs per-token scales
  weights [--long] angles / dd_dt in_proj rows at 8 / 4 / 3 bits, and per-channel W4A8, to 4096 (8192) tokens
  state           ssm (8 / 4 bit, per-head scale) and wrapped angle (16 / 8 bit) state on every decode write
  state_rounding  ssm writes at 8 / 4 bits: RTN vs stochastic rounding vs error feedback (fp32 residual)
                  [--models mimo-1.5b --state-bits 8 --out results/1.5b]
Weights (g64 = mx.quantize affine groups of 64; calibration: 64 x 2048 WikiText-103 train tokens;
evaluation: 4 x 4096 test windows):
  granularity     W4 per-channel vs g64, A8 at Linear inputs vs at in_proj slices
  modules         W4 on one module type at a time
  method          per-slice sensitivity, greedy bit allocation (4.0 / 3.5 / 3.0 bits), GPTQ, bias correction
  method_exact    exact optimum of the same allocation objective (needs method's results)
  hadamard        residual-stream rotation (offline, untied lm_head) and per-head x rotation, W4A8 / W4A4
Deployable, weight-only (real mx.quantized_matmul):
  deploy_table    W4 / W3, RTN / GPTQ / + residual Hadamard / + x Hadamard, vocab bf16 / W8 / W4; A8 / A4 secondary
  deploy_pipeline real kernels: parity vs fake quant, MB, compiled decode (median of 3), prefill, ppl (needs deploy_table)
  deploy_zeroshot lm-eval zero-shot of the deploy_pipeline models
  deploy_save     [--models siso-1.5b mimo-1.5b --bits 4 --lean --out results/1.5b] build the deploy_pipeline
                  models, save them to weights/<model>-W<bits>-deploy, then MB / decode / prefill / ppl
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from eval.bench import bench_decode, bench_prefill, weight_bytes
from eval.common import (INK, INK2, MODELS, MUTED, SURFACE, Evaluator, all_windows, curve_rows, eval_windows,
                         kl_dnll_per_position, plt, save, style, train_windows, windows, write_csv, write_json)
from mamba3 import model as M
from mamba3.quant import (MODULES, QUANT_PREC, SLICES, act_in, act_slices, angle_fq, avg_bits, bias_correction,
                          build, build_name, calib_absmax, check_gptq_grid, dense_bf16, ef_fq, ef_per_token_fq,
                          error_summary, forward_hidden, fp_equivalence, g64, gptq_in_proj, hessians, in_proj_by_slice,
                          per_channel, per_token_fq, quantize_modules, quantize_rows, residual_rotation, rotate_residual,
                          slice_rows, ssm_fq, ssm_fq_ef, ssm_fq_sr, uniform_fq, weight_exactness, wkey, with_stats,
                          x_rotate)

CALIB_WIN, N_CALIB = 2080, 2          # calibration windows of the activation studies (tokens 0..4157)
EF_WIN, N_EF = 2080, 4
BUCKET = 256
SPANS = ((0, 512), (512, 2048), (2048, 4096))


def _rules(cfg, slice_fns):
    """slice_fns: {slice: fn(layer) -> fake quant}."""
    return M.QuantConfig(rules=[(f"backbone.layers.{i}.mixer.in_proj.{s}", f(i))
                                for s, f in slice_fns.items() for i in range(cfg.n_layer)])


def meta(**kw):
    return {"precision": QUANT_PREC.name, "eval": "WikiText-103 test, 4 x 4096 (skip 2 windows)",
            "calibration": "WikiText-103 train, 64 x 2048", "weight_format": "g64 = mx.quantize affine, group 64", **kw}


def main_ef(args):
    cfg, p = M.load_model("weights/siso-187m-mlx")
    calib = windows(CALIB_WIN, N_CALIB)
    ev = windows(EF_WIN, N_EF, skip=N_CALIB)
    amax = calib_absmax(cfg, p, calib, SLICES)
    fh0 = forward_hidden(cfg, p, ev)
    rows = []

    def run(name, slice_q):
        """slice_q: {slice: (bits, rounding, ef)}."""
        stats = {(s, i): {} for s in slice_q for i in range(cfg.n_layer)}

        def maker(s):
            bits, mode, ef = slice_q[s]

            def f(i):
                if ef:
                    return ef_fq(amax[(i, s)], bits, mode, stats[(s, i)])
                return with_stats(uniform_fq(amax[(i, s)], bits, mode), amax[(i, s)] / (2 ** (bits - 1) - 1), stats[(s, i)])
            return f
        t0 = time.time()
        fh = forward_hidden(cfg, p, ev, quant=_rules(cfg, {s: maker(s) for s in slice_q}))
        kl, d = kl_dnll_per_position(p, fh0, fh, ev)
        row = {"config": name, "mean_dnll": float(d.mean()), "mean_kl": float(kl.mean())}
        for s in ("angles", "dd_dt"):
            if s in slice_q:
                e = error_summary({k: v for k, v in stats.items() if k[0] == s})
                row.update({f"{s}_bias_mean_abs_delta": e["bias_mean_abs_delta"], f"{s}_std_mean_delta": e["std_mean_delta"]})
        rest = [s for s in slice_q if s not in ("angles", "dd_dt")]
        if rest:
            e = error_summary({k: v for k, v in stats.items() if k[0] in rest})
            row.update({"other_bias_mean_abs_delta": e["bias_mean_abs_delta"], "other_std_mean_delta": e["std_mean_delta"]})
        rows.append(row)
        print(f"{name:42s} ΔNLL {row['mean_dnll']:+.4f}  KL {row['mean_kl']:.4f}  ({time.time() - t0:.0f}s)")

    for s in ("angles", "dd_dt"):
        for bits in (4, 3):
            for mode in ("rtn", "floor"):
                for ef in (False, True):
                    run(f"{s} {bits}b {'EF+' if ef else ''}{mode}", {s: (bits, mode, ef)})
    for bits in (4, 3):
        run(f"all slices {bits}b rtn", {s: (bits, "rtn", False) for s in SLICES})
        run(f"angles 8b rtn, other slices {bits}b rtn", {s: ((8, "rtn", False) if s == "angles" else (bits, "rtn", False)) for s in SLICES})
        run(f"angles {bits}b EF+rtn, other slices {bits}b rtn", {s: ((bits, "rtn", True) if s == "angles" else (bits, "rtn", False)) for s in SLICES})
    m = {"model": "siso-187m", "precision": QUANT_PREC.name, "eval": f"{N_EF} x {EF_WIN - 1} positions",
         "scale": "one per (layer, slice), calibration absmax", "units": "bias / std in quant steps Δ"}
    write_json(args.out / "quant_ef.json", {"meta": m, "rows": rows})
    write_csv(args.out / "quant_ef.csv", rows)


def main_loo(args):
    cfg, p = M.load_model("weights/siso-187m-mlx")
    calib = windows(CALIB_WIN, N_CALIB)
    ev = windows(EF_WIN, N_EF, skip=N_CALIB)
    amax = calib_absmax(cfg, p, calib, SLICES)
    fh0 = forward_hidden(cfg, p, ev)
    rows = []
    for gran in ("static per-(layer,slice)", "per-token"):
        def q(bits, s, gran=gran):
            if gran == "per-token":
                return lambda i: per_token_fq(bits)
            return lambda i: uniform_fq(amax[(i, s)], bits, "rtn")
        configs = [("all 4b", None, 4), ("all 8b", None, 8)] + [(f"all 4b except {s} at 8b", s, 4) for s in SLICES]
        for name, keep, bits in configs:
            fh = forward_hidden(cfg, p, ev, quant=_rules(cfg, {s: q(8 if s == keep else bits, s) for s in SLICES}))
            kl, d = kl_dnll_per_position(p, fh0, fh, ev)
            rows.append({"granularity": gran, "config": name, "slice_at_8b": keep or "", "mean_dnll": float(d.mean()),
                         "mean_kl": float(kl.mean())})
            print(f"[{gran}] {name:30s} ΔNLL {d.mean():+.4f}  KL {kl.mean():.4f}")
    m = {"model": "siso-187m", "precision": QUANT_PREC.name, "eval": f"{N_EF} x {EF_WIN - 1} positions",
         "quantized": "in_proj output activation slices only (RTN, symmetric); weights unquantized"}
    write_json(args.out / "quant_loo.json", {"meta": m, "rows": rows})
    write_csv(args.out / "quant_loo.csv", rows)


def output_bias(cfg, p, pq, rec, s: str) -> dict:
    """Weight-quant output error e = u (W_q - W)ᵀ on the fp run's in_proj inputs u, per channel:
    mean over (layer, channel) of |mean e| / rms e (1 = pure bias) and |mean e| / std(W u)."""
    rows = slice_rows(cfg, s)
    ratio, rel = [], []
    for i in range(cfg.n_layer):
        k = wkey(i, "mixer.in_proj")
        u = rec[f"backbone.layers.{i}.mixer.in0"].reshape(-1, cfg.d_model)
        e = np.array(u @ (pq[k][rows] - p[k][rows]).T, np.float64)
        y = np.array(u @ p[k][rows].T, np.float64)
        m, rms = e.mean(0), np.sqrt((e ** 2).mean(0))
        ratio.append(np.abs(m) / rms)
        rel.append(np.abs(m) / y.std(0))
    ratio, rel = np.concatenate(ratio), np.concatenate(rel)
    return {"bias_over_rms_err": float(ratio.mean()), "bias_over_signal_std": float(rel.mean()),
            "bias_over_rms_err_max": float(ratio.max())}


def _score(model, name, kl, d, summary, curves, **extra) -> dict:
    row = {"model": model, "config": name, **extra, "positions": int(kl.shape[1]),
           "mean_dnll": float(d.mean()), "mean_kl": float(kl.mean())}
    summary.append(row)
    curves += curve_rows(kl, d, BUCKET, model=model, config=name)
    return row


def main_weights(args):
    win, n = (8193, 2) if args.long else (4097, 4)
    tag = "8192" if args.long else "4096"
    summary, curves = [], []
    spans = {f"mean_kl_{a}_{b}": (a, b) for a, b in ((0, 512), (512, 2048), (2048, None))}
    for model in MODELS:
        cfg, p = M.load_model(f"weights/{model}-mlx")
        amax = calib_absmax(cfg, p, windows(CALIB_WIN, N_CALIB), ("angles", "dd_dt"))
        ev = windows(win, n, skip=2 if not args.long else 1)        # after the calibration tokens
        rec = {}
        fh0 = forward_hidden(cfg, p, ev, record=rec)
        for cfg_name, ef in (("W4A8", False), ("W4A8 + angles EF", True)):
            t0 = time.time()
            pq = quantize_modules(cfg, p, fmt=per_channel)
            slice_q = {s: (lambda i: ef_per_token_fq(8)) if (ef and s == "angles") else (lambda i: per_token_fq(8))
                       for s in SLICES}
            kl, d = kl_dnll_per_position(p, fh0, forward_hidden(cfg, pq, ev, quant=_rules(cfg, slice_q)), ev)
            row = _score(model, cfg_name, kl, d, summary, curves, slice="all", bits=4, ef=ef)
            row.update({k: float(kl[:, a:b].mean()) for k, (a, b) in spans.items() if b is None or b <= kl.shape[1]})
            print(f"[{model}] {cfg_name:34s} ΔNLL {row['mean_dnll']:+.4f}  KL {row['mean_kl']:.4f}  ({time.time() - t0:.0f}s)")
        configs = [(s, b, False) for s in ("angles", "dd_dt") for b in (8, 4, 3)] + [("angles", b, True) for b in (4, 3)]
        for s, bits, ef in configs:
            t0 = time.time()
            pq = dict(p)
            for i in range(cfg.n_layer):
                pq[wkey(i, "mixer.in_proj")] = quantize_rows(p[wkey(i, "mixer.in_proj")], slice_rows(cfg, s), bits)
            mx.eval(pq)
            quant = _rules(cfg, {s: lambda i, s=s, bits=bits: ef_fq(amax[(i, s)], bits, "rtn")}) if ef else None
            kl, d = kl_dnll_per_position(p, fh0, forward_hidden(cfg, pq, ev, quant=quant), ev)
            name = f"W[{s}] {bits}b rtn/channel" + (f" + act {bits}b EF" if ef else "")
            row = _score(model, name, kl, d, summary, curves, slice=s, bits=bits, ef=ef)
            row.update({k: float(kl[:, a:b].mean()) for k, (a, b) in spans.items() if b is None or b <= kl.shape[1]})
            row.update(output_bias(cfg, p, pq, rec, s))
            print(f"[{model}] {name:34s} ΔNLL {row['mean_dnll']:+.4f}  KL {row['mean_kl']:.4f}  ({time.time() - t0:.0f}s)")
    write_json(args.out / f"quant_weights_{tag}.json", {"meta": {"precision": QUANT_PREC.name, "windows": n, "window": win - 1}, "rows": summary})
    write_csv(args.out / f"quant_weights_{tag}.csv", summary)
    write_csv(args.out / f"quant_weights_{tag}_curves.csv", curves)
    plot_kl_curves(curves, args.out / f"quant_weights_{tag}.png", f"in_proj weight rows quantized (per-channel RTN), {n} windows")


def decode_hidden(cfg, p, ids, quant=None, compiled=True, carry: list | None = None) -> mx.array:
    """Teacher-forced decode of every token (state written each step): final hidden (B, L, D).
    Eager when a hook draws random numbers or carries state between calls (carry: arrays to eval)."""
    step = (M.compile_step(cfg, p, QUANT_PREC, quant, logits=False) if compiled else
            (lambda t, c: M.step(cfg, p, t, c, QUANT_PREC, quant, logits=False)))
    cache, out = M.init_cache(cfg, ids.shape[0]), []
    for t in range(ids.shape[1]):
        fh, _, cache = step(mx.array(ids[:, t]), cache)
        mx.eval(fh, [st.arrays() for st in cache], carry or [])
        if carry:
            carry.clear()
        out.append(fh)
    return mx.stack(out, axis=1)


def _state_row(model, name, kl, d, summary, curves, dnll_spans=False, **extra):
    row = _score(model, name, kl, d, summary, curves, **extra)
    row.update({f"mean_kl_{a}_{b}": float(kl[:, a:b].mean()) for a, b in SPANS})
    if dnll_spans:
        row.update({f"mean_dnll_{a}_{b}": float(d[:, a:b].mean()) for a, b in SPANS})
    print(f"[{model}] {name:34s} ΔNLL {row['mean_dnll']:+.4f}  KL {row['mean_kl']:.5f}  KL by span "
          + " ".join(f"{row[f'mean_kl_{a}_{b}']:.5f}" for a, b in SPANS), flush=True)


def main_state(args):
    summary, curves = [], []
    for model in args.models:
        cfg, p = M.load_model(f"weights/{model}-mlx")
        ev = windows(4097, 4, skip=2)
        fh0 = decode_hidden(cfg, p, ev)
        for field, bits in [(f, b) for f, b in (("ssm", 8), ("ssm", 4), ("angle", 16), ("angle", 8)) if f in args.state_fields]:
            fn = ssm_fq(bits) if field == "ssm" else angle_fq(bits)
            fh = decode_hidden(cfg, p, ev, M.QuantConfig(rules=[(f"backbone.layers.*.mixer.state.{field}", fn)]))
            kl, d = kl_dnll_per_position(p, fh0, fh, ev)
            name = f"{field} state {bits}b" + (" per-head scale" if field == "ssm" else " on [0, 2π)")
            _state_row(model, name, kl, d, summary, curves)
    write_json(args.out / "quant_state.json", {"meta": {"precision": QUANT_PREC.name, "windows": 4, "window": 4096,
                                                        "path": "compiled step per token (state written every token)"},
                                               "rows": summary})
    write_csv(args.out / "quant_state.csv", summary)
    write_csv(args.out / "quant_state_curves.csv", curves)
    plot_kl_curves(curves, args.out / "quant_state.png", "recurrent state fake-quantized on every write, 4 windows")


def main_state_rounding(args):
    summary, curves = [], []
    for model in args.models:
        cfg, p = M.load_model(f"weights/{model}-mlx")
        ev = windows(4097, 4, skip=2)
        fh0 = decode_hidden(cfg, p, ev, compiled=False)
        for bits in args.state_bits:
            for mode in ("rtn", "stochastic", "error feedback"):
                carry = []
                if mode == "error feedback":
                    rules = [(f"backbone.layers.{i}.mixer.state.ssm", ssm_fq_ef(bits, carry)) for i in range(cfg.n_layer)]
                else:
                    rules = [("backbone.layers.*.mixer.state.ssm", ssm_fq(bits) if mode == "rtn" else ssm_fq_sr(bits))]
                fh = decode_hidden(cfg, p, ev, M.QuantConfig(rules=rules), compiled=False, carry=carry)
                kl, d = kl_dnll_per_position(p, fh0, fh, ev)
                _state_row(model, f"ssm {bits}b per-head, {mode}", kl, d, summary, curves, dnll_spans=True,
                           bits=bits, rounding=mode)
            mx.clear_cache()
    write_json(args.out / "quant_state_rounding.json", {"meta": {"precision": QUANT_PREC.name, "windows": 4, "window": 4096,
                                                                 "path": "eager step per token (state written every token)"},
                                                        "rows": summary})
    write_csv(args.out / "quant_state_rounding.csv", summary)
    write_csv(args.out / "quant_state_rounding_curves.csv", curves)
    plot_kl_curves(curves, args.out / "quant_state_rounding.png", "ssm state on every write: RTN / stochastic / EF, 4 windows")


def plot_kl_curves(curves, path: Path, title: str) -> None:
    models = sorted({c["model"] for c in curves})
    configs = list(dict.fromkeys(c["config"] for c in curves))
    palette = ["#2a78d6", "#e07a2b", "#3a9e5c", "#c2413a", "#7b5bc4", "#8c6d1f", "#d4589c", "#5b8f9e", "#9a9a2e", "#4a4a4a"]
    fig, axes = plt().subplots(len(models), 1, figsize=(11, 3.8 * len(models)), facecolor=SURFACE, squeeze=False)
    for ax, model in zip(axes[:, 0], models):
        style(ax)
        for j, c in enumerate(configs):
            pts = [r for r in curves if r["model"] == model and r["config"] == c]
            if pts:
                ax.plot([r["position"] for r in pts], [max(r["kl"], 1e-7) for r in pts], color=palette[j % len(palette)],
                        linewidth=2, marker="o", markersize=3, label=c)
        ax.set_yscale("log")
        ax.axvline(2048, color=MUTED, linewidth=1, linestyle=":")
        ax.set_title(f"{model}: {title}", color=INK, fontsize=11, loc="left")
        ax.set_ylabel(f"KL(fp || quant), mean per {BUCKET}-token bucket", color=INK2, fontsize=9)
    axes[0, 0].legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    axes[-1, 0].set_xlabel("token position (WikiText-103; dotted: 2048 training context)", color=INK2, fontsize=10)
    fig.subplots_adjust(hspace=0.35)
    save(fig, path)


def main_granularity(args):
    rows, curves = [], []
    for model in MODELS:
        print(f"[{model}]", flush=True)
        cfg, p = M.load_model(f"weights/{model}-mlx")
        ev = Evaluator(cfg, p, eval_windows())
        pc, gq = quantize_modules(cfg, p, fmt=per_channel), quantize_modules(cfg, p, fmt=g64)
        for name, pp, quant, w, a in (
                ("W4 per-channel + A8slices (earlier W4A8)", pc, act_slices(8), "per-channel", "A8slices"),
                ("W4 g64 + A8slices", gq, act_slices(8), "g64", "A8slices"),
                ("W4 per-channel + A8in", pc, act_in(8), "per-channel", "A8in"),
                ("W4 g64 + A8in (W4A8 default)", gq, act_in(8), "g64", "A8in"),
                ("W4 per-channel only", pc, None, "per-channel", "none"),
                ("W4 g64 only", gq, None, "g64", "none"),
                ("A8in only", p, act_in(8), "fp", "A8in"),
                ("A8slices only", p, act_slices(8), "fp", "A8slices")):
            rows.append(ev(name, pp, quant, curves=curves, model=model, weights=w, acts=a))
    write_json(args.out / "wquant_granularity.json", {"meta": meta(), "rows": rows})
    write_csv(args.out / "wquant_granularity.csv", rows)
    write_csv(args.out / "wquant_granularity_curves.csv", curves)


def main_modules(args):
    rows = []
    for model in MODELS:
        print(f"[{model}]", flush=True)
        cfg, p = M.load_model(f"weights/{model}-mlx")
        ev = Evaluator(cfg, p, eval_windows())
        rows.append(ev("A8in only", p, act_in(8), model=model, w4_modules="none"))
        for m in MODULES:
            rows.append(ev(f"W4 g64 {m} + A8in", quantize_modules(cfg, p, (m,)), act_in(8), model=model, w4_modules=m))
            rows.append(ev(f"W4 g64 {m} only", quantize_modules(cfg, p, (m,)), None, model=model, w4_modules=m + " (no A)"))
        rows.append(ev("W4 g64 all + A8in", quantize_modules(cfg, p), act_in(8), model=model, w4_modules="all"))
        n_w = {m: sum(p[wkey(i, m)].size for i in range(cfg.n_layer)) for m in MODULES}
        for r in rows:
            if r["model"] == model and r["w4_modules"].split(" ")[0] in n_w:
                r["weights_share"] = n_w[r["w4_modules"].split(" ")[0]] / sum(n_w.values())
    write_json(args.out / "wquant_modules.json", {"meta": meta(), "rows": rows})
    write_csv(args.out / "wquant_modules.csv", rows)


SENS_BITS = (2, 3, 4, 8)
REST = ("mixer.out_proj", "mlp.fc1", "mlp.fc2")


def sensitivity(cfg, p) -> dict:
    """KL_s(b): only slice s's in_proj rows (all layers) at b bits g64, on 2 x 2048 test windows."""
    ev = Evaluator(cfg, p, windows(2049, 2, skip=4))
    kl = {}
    for s in SLICES:
        for b in SENS_BITS:
            q = dict(p)
            for i in range(cfg.n_layer):
                q[wkey(i, "mixer.in_proj")] = in_proj_by_slice(cfg, p[wkey(i, "mixer.in_proj")], {s: b})
            mx.eval(q)
            kl[(s, b)] = ev(f"in_proj[{s}] {b}b g64", q)["mean_kl"]
    return kl


def _slice_rows_n(cfg):
    return {s: slice_rows(cfg, s).stop - slice_rows(cfg, s).start for s in SLICES}


def allocate(cfg, kl: dict, budget: float) -> dict:
    """Greedy KL-per-bit from 2 bits everywhere, within `budget` average bits over in_proj rows."""
    rows = _slice_rows_n(cfg)
    total = sum(rows.values())
    bits = {s: SENS_BITS[0] for s in SLICES}
    while True:
        used = sum(rows[s] * bits[s] for s in SLICES)
        best, best_gain = None, 0.0
        for s in SLICES:
            k = SENS_BITS.index(bits[s])
            if k + 1 == len(SENS_BITS):
                continue
            nb = SENS_BITS[k + 1]
            if used + rows[s] * (nb - bits[s]) > budget * total + 1e-9:
                continue
            gain = (kl[(s, bits[s])] - kl[(s, nb)]) / ((nb - bits[s]) * rows[s])
            if gain > best_gain:
                best, best_gain = (s, nb), gain
        if best is None:
            return bits
        bits[best[0]] = best[1]


def allocate_exact(cfg, kl: dict, budget: float) -> dict:
    """The same objective (Σ_s KL_s(b_s) within the budget), all 4^8 allocations enumerated."""
    rows = np.array(list(_slice_rows_n(cfg).values()), float)
    best, best_kl = None, np.inf
    for combo in itertools.product(SENS_BITS, repeat=len(SLICES)):
        if (rows * combo).sum() > budget * rows.sum() + 1e-9:
            continue
        tot = sum(kl[(s, b)] for s, b in zip(SLICES, combo))
        if tot < best_kl:
            best, best_kl = combo, tot
    return dict(zip(SLICES, best))


def main_method(args):
    rows, curves, alloc_rows = [], [], []
    cal = train_windows()
    for model in MODELS:
        print(f"[{model}] sensitivity", flush=True)
        cfg, p = M.load_model(f"weights/{model}-mlx")
        kl = sensitivity(cfg, p)
        for (s, b), v in kl.items():
            alloc_rows.append({"model": model, "kind": "sensitivity", "slice": s, "bits": b, "kl": v,
                               "rows_per_layer": _slice_rows_n(cfg)[s]})
        H = hessians(cfg, p, cal)
        ev = Evaluator(cfg, p, eval_windows())
        rows.append(ev("ref: in_proj fp, rest W4 g64, A8in", quantize_modules(cfg, p, REST), act_in(8), curves=curves,
                       model=model, budget=None, method="fp in_proj", avg_bits=16.0))
        for budget in (4.0, 3.5, 3.0):
            bits = allocate(cfg, kl, budget)
            alloc_rows.append({"model": model, "kind": "allocation", "budget": budget, "avg_bits": avg_bits(cfg, bits),
                               **{f"bits_{s}": bits[s] for s in SLICES}})
            print(f"[{model}] budget {budget}: {bits} (avg {avg_bits(cfg, bits):.3f})", flush=True)
            configs = []
            if budget == int(budget):
                uni = {s: int(budget) for s in SLICES}
                configs += [("uniform RTN", uni, False), ("uniform GPTQ", uni, True)]
            configs += [("allocated RTN", bits, False), ("allocated GPTQ", bits, True)]
            for method, sb, use_gptq in configs:
                t0 = time.time()
                if use_gptq:
                    ip = gptq_in_proj(cfg, p, H, sb)
                    grid = max(check_gptq_grid(cfg, ip[i], sb) for i in range(cfg.n_layer))
                else:
                    ip = {i: in_proj_by_slice(cfg, p[wkey(i, "mixer.in_proj")], sb) for i in range(cfg.n_layer)}
                    grid = 0.0
                pq = quantize_modules(cfg, p, REST, in_proj=ip)
                extra = dict(model=model, budget=budget, method=method, avg_bits=avg_bits(cfg, sb),
                             bits=" ".join(f"{s}:{sb[s]}" for s in SLICES), regrid_maxabs=grid,
                             quantize_s=round(time.time() - t0, 1))
                rows.append(ev(f"{method} @ {budget}", pq, act_in(8), curves=curves, **extra))
                if method == "allocated GPTQ" or (method == "uniform RTN" and budget == 4.0):
                    bc = bias_correction(cfg, p, pq, cal[:16])
                    bc.rules += [("*.input", per_token_fq(8))]
                    rows.append(ev(f"{method} @ {budget} + bias corr", pq, bc, curves=curves,
                                   **{**extra, "method": method + " + bias corr"}))
        mx.clear_cache()
    write_json(args.out / "wquant_method.json", {"meta": meta(gptq="in_proj, damp 0.01, natural order, Hessian from fp model",
                                                              bias_correction="16 train windows, quantized model's own inputs"),
                                                 "rows": rows, "allocation": alloc_rows})
    write_csv(args.out / "wquant_method.csv", rows)
    write_csv(args.out / "wquant_method_alloc.csv", alloc_rows)
    write_csv(args.out / "wquant_method_curves.csv", curves)
    plot_method_curves(curves, args.out / "wquant_method.png")


def main_method_exact(args):
    import csv
    sens = [r for r in csv.DictReader(open(args.out / "wquant_method_alloc.csv")) if r["kind"] == "sensitivity"]
    rows, alloc_rows = [], []
    cal = train_windows()
    for model in MODELS:
        print(f"[{model}]", flush=True)
        cfg, p = M.load_model(f"weights/{model}-mlx")
        kl = {(r["slice"], int(r["bits"])): float(r["kl"]) for r in sens if r["model"] == model}
        H = hessians(cfg, p, cal)
        ev = Evaluator(cfg, p, eval_windows())
        for budget in (4.0, 3.5, 3.0):
            for how, fn in (("greedy", allocate), ("exact", allocate_exact)):
                bits = fn(cfg, kl, budget)
                pred = sum(kl[(s, bits[s])] for s in SLICES)
                alloc_rows.append({"model": model, "budget": budget, "allocator": how, "avg_bits": avg_bits(cfg, bits),
                                   "predicted_sum_kl": pred, **{f"bits_{s}": bits[s] for s in SLICES}})
                print(f"  {budget} {how}: {bits} avg {avg_bits(cfg, bits):.3f}, Σ isolated KL {pred:.4f}", flush=True)
                if how == "greedy":
                    continue
                for method, use_gptq in (("RTN", False), ("GPTQ", True)):
                    ip = (gptq_in_proj(cfg, p, H, bits) if use_gptq else
                          {i: in_proj_by_slice(cfg, p[wkey(i, "mixer.in_proj")], bits) for i in range(cfg.n_layer)})
                    pq = quantize_modules(cfg, p, REST, in_proj=ip)
                    rows.append(ev(f"exact-allocated {method} @ {budget}", pq, act_in(8), model=model, budget=budget,
                                   method=f"exact-allocated {method}", avg_bits=avg_bits(cfg, bits),
                                   bits=" ".join(f"{s}:{bits[s]}" for s in SLICES)))
        mx.clear_cache()
    write_json(args.out / "wquant_method_exact.json", {"meta": meta(), "rows": rows, "allocation": alloc_rows})
    write_csv(args.out / "wquant_method_exact.csv", rows)
    write_csv(args.out / "wquant_method_exact_alloc.csv", alloc_rows)


def plot_method_curves(curves, path: Path):
    keep = ("ref: in_proj fp, rest W4 g64, A8in", "uniform RTN @ 4.0", "allocated GPTQ @ 4.0",
            "allocated GPTQ @ 4.0 + bias corr", "allocated GPTQ @ 3.0", "allocated GPTQ @ 3.0 + bias corr")
    colors = ("#8a8a8a", "#2a6fdb", "#0f9d58", "#0b5d36", "#e8710a", "#a04c00")
    fig, axes = plt().subplots(1, 2, figsize=(12, 4), facecolor=SURFACE, sharey=True)
    for ax, model in zip(axes, MODELS):
        for name, c in zip(keep, colors):
            pts = [r for r in curves if r.get("model") == model and r["config"] == name]
            if pts:
                ax.plot([r["position"] for r in pts], [r["dnll"] for r in pts], color=c, lw=2, label=name)
        ax.set_title(model, color=INK, loc="left")
        ax.set_xlabel("token position", color=INK2)
        ax.axhline(0, color=INK2, lw=0.5)
        ax.set_facecolor(SURFACE)
    axes[0].set_ylabel("ΔNLL (nats/token)", color=INK2)
    axes[1].legend(fontsize=7, frameon=False)
    save(fig, path, dpi=150)


def main_hadamard(args):
    rows, eq = [], []
    cal = train_windows()
    for model in MODELS:
        print(f"[{model}]", flush=True)
        cfg, p = M.load_model(f"weights/{model}-mlx")
        ev = Evaluator(cfg, p, eval_windows())
        short = windows(257, 2, skip=40)
        pr = rotate_residual(cfg, p, residual_rotation(cfg.d_model))
        eq.append({"model": model, "rotation": "residual Q (H12 x H64, random signs)", **fp_equivalence(cfg, p, pr, short)})
        px = x_rotate(cfg, p)
        eq.append({"model": model, "rotation": "per-head x (H64)", **fp_equivalence(cfg, p, px, short)})
        print("  fp32 equivalence:", eq[-2:], flush=True)
        rows.append(ev("rotated residual, no quant", pr, model=model, rot="residual", exp="7a"))
        alloc_row = [r for r in json.load(open(args.out / "wquant_method.json"))["allocation"]
                     if r["model"] == model and r["kind"] == "allocation" and r["budget"] == 4.0][0]
        alloc = {s: int(alloc_row[f"bits_{s}"]) for s in SLICES}
        for rot_name, base in (("none", p), ("residual", pr)):
            w4 = quantize_modules(cfg, base)
            m5 = quantize_modules(cfg, base, REST, in_proj=gptq_in_proj(cfg, base, hessians(cfg, base, cal), alloc))
            for a in (8, 4):
                rows.append(ev(f"[rot {rot_name}] W4 g64 RTN + A{a}in", w4, act_in(a), model=model, rot=rot_name, exp="7a", acts=f"A{a}in"))
                rows.append(ev(f"[rot {rot_name}] method 5 (alloc GPTQ @4.0) + A{a}in", m5, act_in(a), model=model, rot=rot_name, exp="7a", acts=f"A{a}in"))
            mx.clear_cache()
        xs = "*.mixer.in_proj.x"
        for rot_name, base in (("none", p), ("x per-head", px)):
            pw = quantize_modules(cfg, base, (), in_proj={i: in_proj_by_slice(cfg, base[wkey(i, "mixer.in_proj")], {"x": 4})
                                                          for i in range(cfg.n_layer)})
            for name, pp, quant in (("x act A8", base, M.QuantConfig(rules=[(xs, per_token_fq(8))])),
                                    ("x act A4", base, M.QuantConfig(rules=[(xs, per_token_fq(4))])),
                                    ("x rows W4 g64", pw, None),
                                    ("x rows W4 g64 + x act A4", pw, M.QuantConfig(rules=[(xs, per_token_fq(4))]))):
                rows.append(ev(f"[rot {rot_name}] {name}", pp, quant, model=model, rot=rot_name, exp="7b"))
        mx.clear_cache()
    write_json(args.out / "wquant_hadamard.json", {"meta": meta(), "fp32_equivalence": eq, "rows": rows})
    write_csv(args.out / "wquant_hadamard.csv", rows)
    write_csv(args.out / "wquant_hadamard_equivalence.csv", eq)


TABLE = [  # (bits, method, residual hadamard, x hadamard, vocab bits)
    (4, "rtn", False, False, None), (4, "gptq", False, False, None), (4, "gptq", True, False, None),
    (4, "gptq", True, True, None), (4, "gptq", True, False, 8), (4, "gptq", True, False, 4), (4, "rtn", False, False, 8),
    (3, "rtn", False, False, None), (3, "gptq", False, False, None), (3, "gptq", True, False, None),
    (3, "gptq", True, True, None), (3, "gptq", True, False, 8),
]
PIPELINE = [(4, "gptq", True, 8), (3, "gptq", True, 8)]   # x Hadamard chosen from deploy_table


def main_deploy_table(args):
    rows, curves = [], []
    cal = train_windows()
    for model in MODELS:
        print(f"[{model}]", flush=True)
        cfg, p = M.load_model(f"weights/{model}-mlx")
        ev = Evaluator(cfg, p, eval_windows())
        Hc = {}
        for bits, method, had, xr, vb in TABLE:
            t0 = time.time()
            fake, _ = build(cfg, p, cal, bits, method, had, xr, vb, Hc)
            name = build_name(bits, method, had, xr, vb)
            m = dict(model=model, bits=bits, method=method, residual_hadamard=had, x_hadamard=xr,
                     vocab="bf16" if vb is None else f"W{vb}", build_s=round(time.time() - t0, 1))
            rows.append(ev(name + " | weight-only", fake, curves=curves, acts="A16", **m))
            if vb is None and not xr:
                for a in (8, 4):
                    rows.append(ev(name + f" | A{a}in", fake, act_in(a), acts=f"A{a}in", **m))
            mx.clear_cache()
    write_json(args.out / "deploy_table.json", {"meta": {"precision": "fp32 + wrap, fake quant (dequantized g64 weights, bf16 scales)",
                                                         "eval": "WikiText-103 test 4 x 4096", "calibration": "WikiText-103 train 64 x 2048",
                                                         "gptq": "all block Linears, damp 0.01, natural order, non-sequential"},
                                                "rows": rows})
    write_csv(args.out / "deploy_table.csv", rows)
    write_csv(args.out / "deploy_table_curves.csv", curves)


def choose_xrot(out: Path, model: str, bits: int) -> bool:
    rows = [r for r in json.load(open(out / "deploy_table.json"))["rows"]
            if r["model"] == model and r["bits"] == bits and r["method"] == "gptq" and r["residual_hadamard"]
            and r["vocab"] == "bf16" and r["acts"] == "A16"]
    by = {r["x_hadamard"]: r["mean_dnll"] for r in rows}
    return by.get(True, 1e9) < by.get(False, 1e9)


def pipeline_models(out: Path, model: str):
    cfg, p = M.load_model(f"weights/{model}-mlx")
    cal = train_windows()
    Hc, models = {}, []
    for bits, method, had, vb in PIPELINE:
        xr = choose_xrot(out, model, bits)
        fake, real = build(cfg, p, cal, bits, method, had, xr, vb, Hc)
        models.append((build_name(bits, method, had, xr, vb), bits, xr, fake, real))
    return cfg, models


def _cmp(a, b, prefix) -> dict:
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    la, lb = a - mx.logsumexp(a, -1, keepdims=True), b - mx.logsumexp(b, -1, keepdims=True)
    return {f"{prefix}_logit_relrms": float(mx.sqrt(mx.mean((a - b) ** 2) / mx.mean(b ** 2))),
            f"{prefix}_kl": float(mx.mean(mx.sum(mx.exp(lb) * (lb - la), -1))),
            f"{prefix}_top1": float(mx.mean(mx.argmax(a, -1) == mx.argmax(b, -1)))}


def parity(cfg, real, fake, ids) -> dict:
    """Real kernels (native_bf16) vs the fake-quant fp32 model, next to the same weights as dense
    bf16 vs fp32 (the bf16-arithmetic floor), plus exactness of the packed weights."""
    _, f32, _ = M.forward_chunked(cfg, fake, mx.array(ids), prec=M.FP32)
    _, a, _ = M.forward_chunked(cfg, real, mx.array(ids), prec=M.NATIVE_BF16)
    out = _cmp(a, f32, "real_vs_fake_fp32")
    del a
    _, b, _ = M.forward_chunked(cfg, dense_bf16(fake), mx.array(ids), prec=M.NATIVE_BF16)
    out.update(_cmp(b, f32, "dense_bf16_vs_fake_fp32"))
    out["weights_max_abs_diff"] = weight_exactness(real, fake)
    return out


def speed_and_ppl(cfg, p) -> dict:
    from eval.quality import window_nll
    ms = [bench_decode(cfg, p, M.NATIVE_BF16, compiled=True)["median_ms"] for _ in range(3)]
    return {"weight_mb": weight_bytes(p)["total"] / 1e6, "decode_ms": statistics.median(ms),
            "decode_ms_runs": " ".join(f"{m:.2f}" for m in ms),
            **{f"prefill{n}_ms": bench_prefill(cfg, p, M.NATIVE_BF16, n, reps=3)["median_s"] * 1e3 for n in (1024, 4096)},
            "ppl_ctx2048": float(math.exp(window_nll(cfg, p, M.NATIVE_BF16, all_windows(2048), 2).mean()))}


def main_deploy_pipeline(args):
    rows = []
    ev_ids = windows(1025, 1, skip=8)
    for model in MODELS:
        mx.clear_cache()
        cfg_bf, p_bf = M.load_model(f"weights/{model}-mlx", prec=M.NATIVE_BF16)
        rows.append({"model": model, "config": "bf16", **speed_and_ppl(cfg_bf, p_bf)})
        print(rows[-1], flush=True)
        cfg, models = pipeline_models(args.out, model)
        for name, bits, xr, fake, real in models:
            rows.append({"model": model, "config": name, "bits": bits, "x_hadamard": xr, **parity(cfg, real, fake, ev_ids),
                         **speed_and_ppl(cfg, real)})
            print(f"  {rows[-1]}", flush=True)
            mx.clear_cache()
    write_json(args.out / "deploy_pipeline.json", {"meta": {"precision": "native_bf16, real mx.quantized_matmul",
                                                            "decode": "compiled, median of 3 runs of 256 tokens",
                                                            "ppl": "WikiText-103 test, all 2048 windows"}, "rows": rows})
    write_csv(args.out / "deploy_pipeline.csv", rows)


def deploy_dir(model: str, bits: int) -> Path:
    return Path(f"weights/{model}-W{bits}-deploy")


def main_deploy_save(args):
    """The deploy_pipeline models for any checkpoint (e.g. --models siso-1.5b mimo-1.5b), saved to
    weights/<model>-W<bits>-deploy (--lean: build(fake=False), no fake-quant copy and fp32 Hessians, which
    fits 1.5B in 24 GB); x Hadamard as deploy_table chose for the same variant at 187M. Then bf16 and
    each saved model: MB, compiled decode, prefill and perplexity as deploy_pipeline -> deploy_save.{json,csv}."""
    from mamba3.quant import load_deploy, save_deploy
    cal, rows = train_windows(), []
    for model in args.models:
        ref = f"{model.split('-')[0]}-187m"
        cfg_bf, p_bf = M.load_model(f"weights/{model}-mlx", prec=M.NATIVE_BF16)
        rows.append({"model": model, "config": "bf16", **speed_and_ppl(cfg_bf, p_bf)})
        print(rows[-1], flush=True)
        del p_bf
        mx.clear_cache()
        for bits in args.bits:
            method, had, vb = next((m, h, v) for b, m, h, v in PIPELINE if b == bits)
            xr = choose_xrot(Path("results"), ref, bits)
            name, dst = build_name(bits, method, had, xr, vb), deploy_dir(model, bits)
            if not (dst / "model.safetensors").exists():
                t0 = time.time()
                cfg = M.Config.from_json(f"weights/{model}-mlx/config.json")
                _, real = build(cfg, M.load_model(f"weights/{model}-mlx")[1], cal, bits, method, had, xr, vb, fake=not args.lean)
                save_deploy(real, Path(f"weights/{model}-mlx/config.json"), dst,
                            {"model": model, "config": name, "x_hadamard_from": ref, "build_s": round(time.time() - t0),
                             "calibration": "WikiText-103 train 64 x 2048",
                             "hessians": "fp32 sums (lean build)" if args.lean else "float64"})
                print(f"[{model}] built {name} in {time.time() - t0:.0f} s -> {dst}", flush=True)
                del real
                mx.clear_cache()
            cfg, real = load_deploy(dst)
            rows.append({"model": model, "config": name, "bits": bits, "x_hadamard": xr, **speed_and_ppl(cfg, real)})
            print(f"  {rows[-1]}", flush=True)
            del real
            mx.clear_cache()
    write_json(args.out / "deploy_save.json", {"meta": {"precision": "native_bf16, real mx.quantized_matmul",
                                                        "build": "lean (fp32 Hessians)" if args.lean else "as deploy_pipeline",
                                                            "decode": "compiled, median of 3 runs of 256 tokens",
                                                            "ppl": "WikiText-103 test, all 2048 windows"}, "rows": rows})
    write_csv(args.out / "deploy_save.csv", rows)


def main_deploy_zeroshot(args):
    import lm_eval
    from eval.quality import TASKS, make_lm
    for model in MODELS:
        cfg, models = pipeline_models(args.out, model)
        for name, bits, xr, fake, real in models:
            del fake
            t0 = time.time()
            lm = make_lm(model, "native_bf16", params=(cfg, real))
            out = lm_eval.simple_evaluate(model=lm, tasks=TASKS, num_fewshot=0, bootstrap_iters=1000, log_samples=False)
            res = {t: {k: v for k, v in out["results"][t].items() if isinstance(v, (int, float))} for t in TASKS}
            write_json(args.out / f"quality_zeroshot_{model}_W{bits}-deploy.json",
                       {"meta": {"model": model, "config": name, "precision": "native_bf16 real kernels",
                                 "lm_eval": lm_eval.__version__, "num_fewshot": 0, "seconds": round(time.time() - t0)},
                        "results": res})
            mx.clear_cache()


STUDIES = {"ef": main_ef, "loo": main_loo, "weights": main_weights, "state": main_state,
           "state_rounding": main_state_rounding, "granularity": main_granularity, "modules": main_modules,
           "method": main_method, "method_exact": main_method_exact, "hadamard": main_hadamard,
           "deploy_table": main_deploy_table, "deploy_pipeline": main_deploy_pipeline,
           "deploy_zeroshot": main_deploy_zeroshot, "deploy_save": main_deploy_save}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("study", choices=list(STUDIES))
    ap.add_argument("--long", action="store_true", help="weights: 2 windows of 8192 instead of 4 of 4096")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--models", nargs="+", default=list(MODELS), help="deploy_save: checkpoints under weights/")
    ap.add_argument("--bits", nargs="+", type=int, default=[4], help="deploy_save: block bit widths (of PIPELINE)")
    ap.add_argument("--lean", action="store_true", help="deploy_save: fp32 Hessians, no fake-quant copy (1.5B)")
    ap.add_argument("--state-bits", nargs="+", type=int, default=[8, 4], help="state_rounding: bit widths")
    ap.add_argument("--state-fields", nargs="+", default=["ssm", "angle"], choices=["ssm", "angle"], help="state: which state")
    args = ap.parse_args()
    mx.set_cache_limit(2 * 2**30)
    STUDIES[args.study](args)


if __name__ == "__main__":
    main()
