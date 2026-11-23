"""Quantization studies on real text (WikiText-103 test), fp32 MLX model with wrap_angles on.

    python -m eval.quant_study ef       [--out results/]   # activation slices: RTN / floor / error feedback
    python -m eval.quant_study loo                         # 4-bit leave-one-out over in_proj slices
    python -m eval.quant_study weights  [--long]           # angle-path weight rows; W4A8
    python -m eval.quant_study state                       # recurrent states on write (decode path)
    python -m eval.quant_study state_rounding              # ssm writes: RTN vs stochastic rounding vs EF

ef (SISO): the angles and dd_dt in_proj slices at 4 and 3 bits, one scale per (layer, slice) from
  calibration absmax, with round-to-nearest, floor, and error feedback (EF) on top of either:
  v_t = x_t + r_{t-1}, q_t = Q(v_t), r_t = v_t - q_t, per channel (eval/common.py:ef_fq). Baselines:
  every in_proj slice at N-bit RTN, and the same with the angles slice kept at 8-bit RTN. Per
  quantized channel: mean error (bias) and its std over all evaluated tokens, in units of the
  quant step Δ. Metrics: mean ΔNLL and mean KL(fp || quantized) over 4 x 2079 positions.

loo (SISO, table-(b) windows): every in_proj slice at 4 bits except one at 8 bits, for each slice,
  plus all-4-bit and all-8-bit references; two granularities: static (one scale per (layer, slice)
  from calibration absmax, as in `ef`) and dynamic per-token (one scale per token per slice).

weights (SISO and MIMO): (1) only the in_proj weight rows producing the angles slice, or only the
  dd_dt rows, at 8 / 4 / 3 bits, symmetric per-output-channel RTN (absmax per row); "+EF" (angles
  only): the same slice's activation also quantized at N bits with error feedback, calibrated
  scale. (2) The main realistic config W4A8: every block Linear weight (in_proj, out_proj, fc1,
  fc2) 4-bit per output channel, the tied embedding / lm_head unquantized; every in_proj output
  slice 8-bit with a per-token scale; with and without error feedback on the angles slice (per-token
  scale). ΔNLL and KL vs token position out to 4096 (4 windows; --long: 8192, 2 windows).
  Per-channel output bias of the weight-row configs: the error e = (W_q - W) u on the fp model's own
  in_proj inputs u over the evaluated tokens; reported as |mean e| / rms e (1 = a pure bias, 0 =
  zero-mean noise) and |mean e| / std(W u) (bias relative to the channel's signal).

state (SISO and MIMO): fake quant of the recurrent state on every write, in the decode path (each
  token is a compiled step(); the chunked prefill only writes the final state): ssm at 8 / 4 bits
  with one symmetric scale per head (absmax over P x N, per step), and separately the wrapped
  angle state in [0, 2π) at 16 / 8 bits (uniform, Δ = 2π / 2^b). ΔNLL and KL vs position out to
  4096 (4 windows decoded as a batch), against the unquantized decode.

state_rounding (SISO and MIMO): the ssm state at 8 / 4 bits (per-head scale as in `state`) with
  (a) round-to-nearest (the `state` numbers, rerun here on the same path), (b) stochastic rounding
  q = Δ·floor(x/Δ + u), u ~ U[0, 1) fresh per element and write (unbiased: E[q] = x), (c) error
  feedback on writes: v = x + r, q = RTN(v), r = v - q per layer (r is kept in fp32: the same bytes
  as the unquantized state, so (c) measures what EF could recover, not a memory saving; r is not
  decayed by the next step's α). Eager step (not compiled: (b) draws random numbers and (c) carries
  r between calls), 4 windows of 4096 decoded as a batch, vs the unquantized eager decode.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from eval.common import (QUANT_PREC, bucket, calib_absmax, ef_fq, ef_per_token_fq, error_summary,
                         kl_dnll_per_position, per_token_fq, uniform_fq, windows, with_stats, write_csv,
                         write_json)
from mamba3 import model as M

CALIB_WIN, N_CALIB = 2080, 2          # the calibration windows of eval/angle_drift.py (tokens 0..4157)
EF_WIN, N_EF = 2080, 4                # table (b) evaluation windows
SLICES = M.IN_PROJ_SLICES
BUCKET = 256


def _forward(cfg, p, ids, quant=None, record=None):
    fh, _, _ = M.forward_chunked(cfg, p, mx.array(ids), prec=QUANT_PREC, quant=quant, record=record, logits=False)
    mx.eval(fh)
    return fh


def _rules(cfg, slice_fns):
    """slice_fns: {slice: fn(layer) -> fake quant}."""
    return M.QuantConfig(rules=[(f"backbone.layers.{i}.mixer.in_proj.{s}", f(i))
                                for s, f in slice_fns.items() for i in range(cfg.n_layer)])


# ======================================================================================
# ef: activation slices, RTN / floor / error feedback
# ======================================================================================

def main_ef(args):
    cfg, p = M.load_model("weights/siso-187m-mlx")
    calib = windows(CALIB_WIN, N_CALIB)
    ev = windows(EF_WIN, N_EF, skip=N_CALIB)
    amax = calib_absmax(cfg, p, calib, SLICES)
    fh0 = _forward(cfg, p, ev)
    rows = []

    def run(name, slice_q):
        """slice_q: {slice: (bits, rounding, ef)}."""
        stats = {(s, i): {} for s in slice_q for i in range(cfg.n_layer)}

        def maker(s):
            bits, mode, ef = slice_q[s]

            def f(i):
                qmax = 2 ** (bits - 1) - 1
                delta = amax[(i, s)] / qmax
                if ef:
                    return ef_fq(amax[(i, s)], bits, mode, stats[(s, i)])
                return with_stats(uniform_fq(amax[(i, s)], bits, mode), delta, stats[(s, i)])
            return f
        t0 = time.time()
        fh = _forward(cfg, p, ev, quant=_rules(cfg, {s: maker(s) for s in slice_q}))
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
        print(f"{name:42s} ΔNLL {row['mean_dnll']:+.4f}  KL {row['mean_kl']:.4f}  "
              + "  ".join(f"{k} {v:.3f}" for k, v in row.items() if k.endswith("_delta")) + f"  ({time.time() - t0:.0f}s)")

    for s in ("angles", "dd_dt"):
        for bits in (4, 3):
            for mode in ("rtn", "floor"):
                for ef in (False, True):
                    run(f"{s} {bits}b {'EF+' if ef else ''}{mode}", {s: (bits, mode, ef)})
    for bits in (4, 3):
        run(f"all slices {bits}b rtn", {s: (bits, "rtn", False) for s in SLICES})
        run(f"angles 8b rtn, other slices {bits}b rtn", {s: ((8, "rtn", False) if s == "angles" else (bits, "rtn", False)) for s in SLICES})
        run(f"angles {bits}b EF+rtn, other slices {bits}b rtn", {s: ((bits, "rtn", True) if s == "angles" else (bits, "rtn", False)) for s in SLICES})
    meta = {"model": "siso-187m", "precision": QUANT_PREC.name, "eval": f"{N_EF} x {EF_WIN - 1} positions",
            "scale": "one per (layer, slice), calibration absmax", "units": "bias / std in quant steps Δ"}
    write_json(args.out / "quant_ef.json", {"meta": meta, "rows": rows})
    write_csv(args.out / "quant_ef.csv", rows)


# ======================================================================================
# loo: 4-bit leave-one-out over the in_proj slices
# ======================================================================================

def main_loo(args):
    cfg, p = M.load_model("weights/siso-187m-mlx")
    calib = windows(CALIB_WIN, N_CALIB)
    ev = windows(EF_WIN, N_EF, skip=N_CALIB)
    amax = calib_absmax(cfg, p, calib, SLICES)
    fh0 = _forward(cfg, p, ev)
    rows = []
    for gran in ("static per-(layer,slice)", "per-token"):
        def q(bits, s, gran=gran):
            if gran == "per-token":
                return lambda i: per_token_fq(bits)
            return lambda i: uniform_fq(amax[(i, s)], bits, "rtn")
        configs = [("all 4b", None, 4), ("all 8b", None, 8)] + [(f"all 4b except {s} at 8b", s, 4) for s in SLICES]
        for name, keep, bits in configs:
            fh = _forward(cfg, p, ev, quant=_rules(cfg, {s: q(8 if s == keep else bits, s) for s in SLICES}))
            kl, d = kl_dnll_per_position(p, fh0, fh, ev)
            rows.append({"granularity": gran, "config": name, "slice_at_8b": keep or "", "mean_dnll": float(d.mean()),
                         "mean_kl": float(kl.mean())})
            print(f"[{gran}] {name:30s} ΔNLL {d.mean():+.4f}  KL {kl.mean():.4f}")
    meta = {"model": "siso-187m", "precision": QUANT_PREC.name, "eval": f"{N_EF} x {EF_WIN - 1} positions",
            "quantized": "in_proj output activation slices only (RTN, symmetric); weights unquantized"}
    write_json(args.out / "quant_loo.json", {"meta": meta, "rows": rows})
    write_csv(args.out / "quant_loo.csv", rows)


# ======================================================================================
# weights: in_proj rows of the angles / dd_dt slices
# ======================================================================================

def slice_rows(cfg, s: str) -> slice:
    b = np.cumsum([0] + cfg.split_sizes)
    i = SLICES.index(s)
    return slice(int(b[i]), int(b[i + 1]))


def quantize_rows(w: mx.array, rows: slice, bits: int) -> mx.array:
    """Symmetric per-output-channel RTN of w[rows] (absmax per row); other rows unchanged."""
    qmax = 2 ** (bits - 1) - 1
    sub = w[rows]
    delta = mx.max(mx.abs(sub), axis=1, keepdims=True) / qmax
    q = mx.clip(mx.round(sub / delta), -qmax, qmax) * delta
    return mx.concatenate([w[:rows.start], q, w[rows.stop:]], axis=0)


def w4_all_linears(cfg, p) -> dict:
    """Every block Linear (in_proj, out_proj, fc1, fc2) at 4 bits, symmetric per output channel.
    The tied embedding / lm_head is left unquantized."""
    q = dict(p)
    for i in range(cfg.n_layer):
        for k in ("mixer.in_proj", "mixer.out_proj", "mlp.fc1", "mlp.fc2"):
            name = f"backbone.layers.{i}.{k}.weight"
            q[name] = quantize_rows(p[name], slice(0, p[name].shape[0]), 4)
    mx.eval(q)
    return q


def output_bias(cfg, p, pq, rec, s: str) -> dict:
    """Weight-quant output error e = u (W_q - W)ᵀ on the fp run's own in_proj inputs u, per channel:
    mean over (layer, channel) of |mean e| / rms e and |mean e| / std(W u)."""
    rows = slice_rows(cfg, s)
    ratio, rel = [], []
    for i in range(cfg.n_layer):
        k = f"backbone.layers.{i}.mixer.in_proj.weight"
        u = rec[f"backbone.layers.{i}.mixer.in0"].reshape(-1, cfg.d_model)
        dW = (pq[k][rows] - p[k][rows]).T
        e = np.array(u @ dW, np.float64)
        y = np.array(u @ p[k][rows].T, np.float64)
        m, rms = e.mean(0), np.sqrt((e ** 2).mean(0))
        ratio.append(np.abs(m) / rms)
        rel.append(np.abs(m) / y.std(0))
    ratio, rel = np.concatenate(ratio), np.concatenate(rel)
    return {"bias_over_rms_err": float(ratio.mean()), "bias_over_signal_std": float(rel.mean()),
            "bias_over_rms_err_max": float(ratio.max())}


def main_weights(args):
    win, n = (8193, 2) if args.long else (4097, 4)
    tag = "8192" if args.long else "4096"
    summary, curves = [], []
    for model in ("siso-187m", "mimo-187m"):
        cfg, p = M.load_model(f"weights/{model}-mlx")
        calib = windows(CALIB_WIN, N_CALIB)
        amax = calib_absmax(cfg, p, calib, ("angles", "dd_dt"))
        ev = windows(win, n, skip=2 if not args.long else 1)        # starts after the calibration tokens
        rec = {}
        fh0 = _forward(cfg, p, ev, record=rec)
        configs = [(s, b, False) for s in ("angles", "dd_dt") for b in (8, 4, 3)]
        configs += [("angles", b, True) for b in (4, 3)]           # error feedback: angles only
        for cfg_name, ef in (("W4A8", False), ("W4A8 + angles EF", True)):
            t0 = time.time()
            pq = w4_all_linears(cfg, p)
            slice_q = {s: (lambda i: ef_per_token_fq(8)) if (ef and s == "angles") else (lambda i: per_token_fq(8))
                       for s in SLICES}
            fh = _forward(cfg, pq, ev, quant=_rules(cfg, slice_q))
            kl, d = kl_dnll_per_position(p, fh0, fh, ev)
            row = {"model": model, "config": cfg_name, "slice": "all", "bits": 4, "ef": ef, "positions": int(kl.shape[1]),
                   "mean_dnll": float(d.mean()), "mean_kl": float(kl.mean()),
                   **{f"mean_kl_{a}_{b}": float(kl[:, a:b].mean()) for a, b in ((0, 512), (512, 2048), (2048, None))
                      if b is None or b <= kl.shape[1]}}
            summary.append(row)
            xc, kb = bucket(kl, BUCKET)
            _, db = bucket(d, BUCKET)
            curves += [{"model": model, "config": cfg_name, "position": float(x), "kl": float(a), "dnll": float(b)}
                       for x, a, b in zip(xc, kb, db)]
            print(f"[{model}] {cfg_name:34s} ΔNLL {row['mean_dnll']:+.4f}  KL {row['mean_kl']:.4f}  ({time.time() - t0:.0f}s)")
        for s, bits, ef in configs:
            t0 = time.time()
            pq = dict(p)
            for i in range(cfg.n_layer):
                k = f"backbone.layers.{i}.mixer.in_proj.weight"
                pq[k] = quantize_rows(p[k], slice_rows(cfg, s), bits)
            mx.eval(pq)
            quant = _rules(cfg, {s: lambda i, s=s, bits=bits: ef_fq(amax[(i, s)], bits, "rtn")}) if ef else None
            fh = _forward(cfg, pq, ev, quant=quant)
            kl, d = kl_dnll_per_position(p, fh0, fh, ev)
            name = f"W[{s}] {bits}b rtn/channel" + (f" + act {bits}b EF" if ef else "")
            row = {"model": model, "config": name, "slice": s, "bits": bits, "ef": ef, "positions": int(kl.shape[1]),
                   "mean_dnll": float(d.mean()), "mean_kl": float(kl.mean()),
                   **{f"mean_kl_{a}_{b}": float(kl[:, a:b].mean()) for a, b in ((0, 512), (512, 2048), (2048, None))
                      if b is None or b <= kl.shape[1]},
                   **output_bias(cfg, p, pq, rec, s)}
            summary.append(row)
            xc, kb = bucket(kl, BUCKET)
            _, db = bucket(d, BUCKET)
            curves += [{"model": model, "config": name, "position": float(x), "kl": float(a), "dnll": float(b)}
                       for x, a, b in zip(xc, kb, db)]
            print(f"[{model}] {name:34s} ΔNLL {row['mean_dnll']:+.4f}  KL {row['mean_kl']:.4f}  "
                  f"|bias|/rms err {row['bias_over_rms_err']:.2f}  |bias|/signal {row['bias_over_signal_std']:.3f}  ({time.time() - t0:.0f}s)")
    write_json(args.out / f"quant_weights_{tag}.json", {"meta": {"precision": QUANT_PREC.name, "windows": n, "window": win - 1}, "rows": summary})
    write_csv(args.out / f"quant_weights_{tag}.csv", summary)
    write_csv(args.out / f"quant_weights_{tag}_curves.csv", curves)
    plot_curves(curves, args.out / f"quant_weights_{tag}.png", f"in_proj weight rows quantized (per-channel RTN), {n} windows")


# ======================================================================================
# state: recurrent states on write
# ======================================================================================

def ssm_fq(bits: int):
    """Symmetric b-bit, one scale per (batch, head): absmax over (P, N) at each write."""
    qmax = 2 ** (bits - 1) - 1

    def fn(x):
        delta = mx.maximum(mx.max(mx.abs(x), axis=(-2, -1), keepdims=True), 1e-30) / qmax
        return mx.clip(mx.round(x / delta), -qmax, qmax) * delta
    return fn


def angle_fq(bits: int):
    """Uniform b-bit on [0, 2π) (wrapped angle state); the top code wraps to 0."""
    delta = 2 * math.pi / 2 ** bits
    return lambda a: M.wrap_angle(mx.round(a / delta) * delta)


def decode_hidden(cfg, p, ids, quant=None) -> mx.array:
    """Teacher-forced decode of every token with the compiled step: final hidden (B, L, D)."""
    step = M.compile_step(cfg, p, QUANT_PREC, quant, logits=False)
    cache, out = M.init_cache(cfg, ids.shape[0]), []
    for t in range(ids.shape[1]):
        fh, _, cache = step(mx.array(ids[:, t]), cache)
        mx.eval(fh, [st.arrays() for st in cache])
        out.append(fh)
    return mx.stack(out, axis=1)


def ssm_fq_sr(bits: int, seed: int = 0):
    """Stochastic rounding, one scale per (batch, head) as ssm_fq."""
    qmax = 2 ** (bits - 1) - 1
    key = [mx.random.key(seed)]

    def fn(x):
        key[0], sub = mx.random.split(key[0])
        delta = mx.maximum(mx.max(mx.abs(x), axis=(-2, -1), keepdims=True), 1e-30) / qmax
        u = mx.random.uniform(shape=x.shape, key=sub)
        return mx.clip(mx.floor(x / delta + u), -qmax, qmax) * delta
    return fn


def ssm_fq_ef(bits: int, carry: list):
    """Error feedback on writes for one layer; `carry` collects the residual arrays (to eval)."""
    rtn = ssm_fq(bits)
    r = [None]

    def fn(x):
        v = x if r[0] is None else x + r[0]
        q = rtn(v)
        r[0] = v - q
        carry.append(r[0])
        return q
    return fn


def decode_hidden_eager(cfg, p, ids, quant=None, carry: list | None = None) -> mx.array:
    cache, out = M.init_cache(cfg, ids.shape[0]), []
    for t in range(ids.shape[1]):
        fh, _, cache = M.step(cfg, p, mx.array(ids[:, t]), cache, QUANT_PREC, quant, logits=False)
        mx.eval(fh, [st.arrays() for st in cache], carry or [])
        if carry:
            carry.clear()
        out.append(fh)
    return mx.stack(out, axis=1)


def main_state_rounding(args):
    win, n = 4097, 4
    summary, curves = [], []
    for model in ("siso-187m", "mimo-187m"):
        cfg, p = M.load_model(f"weights/{model}-mlx")
        ev = windows(win, n, skip=2)
        t0 = time.time()
        fh0 = decode_hidden_eager(cfg, p, ev)
        print(f"[{model}] unquantized eager decode of {n} x {win} tokens: {time.time() - t0:.0f}s", flush=True)
        for bits in (8, 4):
            for mode in ("rtn", "stochastic", "error feedback"):
                t0 = time.time()
                carry = []
                if mode == "error feedback":
                    rules = [(f"backbone.layers.{i}.mixer.state.ssm", ssm_fq_ef(bits, carry)) for i in range(cfg.n_layer)]
                else:
                    rules = [("backbone.layers.*.mixer.state.ssm", ssm_fq(bits) if mode == "rtn" else ssm_fq_sr(bits))]
                fh = decode_hidden_eager(cfg, p, ev, M.QuantConfig(rules=rules), carry)
                kl, d = kl_dnll_per_position(p, fh0, fh, ev)
                name = f"ssm {bits}b per-head, {mode}"
                row = {"model": model, "config": name, "bits": bits, "rounding": mode, "positions": int(kl.shape[1]),
                       "mean_dnll": float(d.mean()), "mean_kl": float(kl.mean()),
                       **{f"mean_kl_{a}_{b}": float(kl[:, a:b].mean()) for a, b in ((0, 512), (512, 2048), (2048, 4096))},
                       **{f"mean_dnll_{a}_{b}": float(d[:, a:b].mean()) for a, b in ((0, 512), (512, 2048), (2048, 4096))}}
                summary.append(row)
                xc, kb = bucket(kl, BUCKET)
                _, db = bucket(d, BUCKET)
                curves += [{"model": model, "config": name, "position": float(x), "kl": float(a), "dnll": float(b)}
                           for x, a, b in zip(xc, kb, db)]
                print(f"[{model}] {name:34s} ΔNLL {row['mean_dnll']:+.4f}  KL {row['mean_kl']:.4f}  KL by span "
                      f"{row['mean_kl_0_512']:.4f} {row['mean_kl_512_2048']:.4f} {row['mean_kl_2048_4096']:.4f}  ({time.time() - t0:.0f}s)", flush=True)
            mx.clear_cache()
    write_json(args.out / "quant_state_rounding.json", {"meta": {"precision": QUANT_PREC.name, "windows": n, "window": win - 1,
                                                                 "path": "eager step per token (state written every token)"},
                                                        "rows": summary})
    write_csv(args.out / "quant_state_rounding.csv", summary)
    write_csv(args.out / "quant_state_rounding_curves.csv", curves)
    plot_curves(curves, args.out / "quant_state_rounding.png", f"ssm state on every write: RTN / stochastic / EF, {n} windows")


def main_state(args):
    win, n = 4097, 4
    summary, curves = [], []
    for model in ("siso-187m", "mimo-187m"):
        cfg, p = M.load_model(f"weights/{model}-mlx")
        ev = windows(win, n, skip=2)
        t0 = time.time()
        fh0 = decode_hidden(cfg, p, ev)
        print(f"[{model}] unquantized decode of {n} x {win} tokens: {time.time() - t0:.0f}s")
        configs = [("ssm", 8), ("ssm", 4), ("angle", 16), ("angle", 8)]
        for field, bits in configs:
            t0 = time.time()
            fn = ssm_fq(bits) if field == "ssm" else angle_fq(bits)
            quant = M.QuantConfig(rules=[(f"backbone.layers.*.mixer.state.{field}", fn)])
            fh = decode_hidden(cfg, p, ev, quant)
            kl, d = kl_dnll_per_position(p, fh0, fh, ev)
            name = f"{field} state {bits}b" + (" per-head scale" if field == "ssm" else " on [0, 2π)")
            row = {"model": model, "config": name, "positions": int(kl.shape[1]), "mean_dnll": float(d.mean()),
                   "mean_kl": float(kl.mean()),
                   **{f"mean_kl_{a}_{b}": float(kl[:, a:b].mean()) for a, b in ((0, 512), (512, 2048), (2048, 4096))}}
            summary.append(row)
            xc, kb = bucket(kl, BUCKET)
            _, db = bucket(d, BUCKET)
            curves += [{"model": model, "config": name, "position": float(x), "kl": float(a), "dnll": float(b)}
                       for x, a, b in zip(xc, kb, db)]
            print(f"[{model}] {name:30s} ΔNLL {row['mean_dnll']:+.4f}  KL {row['mean_kl']:.5f}  "
                  f"KL by span {row['mean_kl_0_512']:.5f} {row['mean_kl_512_2048']:.5f} {row['mean_kl_2048_4096']:.5f}  ({time.time() - t0:.0f}s)")
    write_json(args.out / "quant_state.json", {"meta": {"precision": QUANT_PREC.name, "windows": n, "window": win - 1,
                                                        "path": "compiled step per token (state written every token)"},
                                               "rows": summary})
    write_csv(args.out / "quant_state.csv", summary)
    write_csv(args.out / "quant_state_curves.csv", curves)
    plot_curves(curves, args.out / "quant_state.png", f"recurrent state fake-quantized on every write, {n} windows")


# ======================================================================================
# Plot: KL vs position per model
# ======================================================================================

def plot_curves(curves, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from eval.angle_drift import GRID, INK, INK2, MUTED, SURFACE, _style
    models = sorted({c["model"] for c in curves})
    configs = list(dict.fromkeys(c["config"] for c in curves))
    palette = ["#2a78d6", "#e07a2b", "#3a9e5c", "#c2413a", "#7b5bc4", "#8c6d1f", "#d4589c", "#5b8f9e", "#9a9a2e", "#4a4a4a"]
    fig, axes = plt.subplots(len(models), 1, figsize=(11, 3.8 * len(models)), facecolor=SURFACE, squeeze=False)
    for ax, model in zip(axes[:, 0], models):
        _style(ax)
        for j, cfg in enumerate(configs):
            pts = [c for c in curves if c["model"] == model and c["config"] == cfg]
            if pts:
                ax.plot([c["position"] for c in pts], [max(c["kl"], 1e-7) for c in pts], color=palette[j % len(palette)],
                        linewidth=2, marker="o", markersize=3, label=cfg)
        ax.set_yscale("log")
        ax.axvline(2048, color=MUTED, linewidth=1, linestyle=":")
        ax.set_title(f"{model}: {title}", color=INK, fontsize=11, loc="left")
        ax.set_ylabel(f"KL(fp || quant), mean per {BUCKET}-token bucket", color=INK2, fontsize=9)
    axes[0, 0].legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    axes[-1, 0].set_xlabel("token position (WikiText-103; dotted: 2048 training context)", color=INK2, fontsize=10)
    fig.subplots_adjust(hspace=0.35)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    print(f"wrote {path}")
    del GRID


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("study", choices=["ef", "loo", "weights", "state", "state_rounding"])
    ap.add_argument("--long", action="store_true", help="weights: 2 windows of 8192 instead of 4 of 4096")
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    {"ef": main_ef, "loo": main_loo, "weights": main_weights, "state": main_state,
     "state_rounding": main_state_rounding}[args.study](args)


if __name__ == "__main__":
    main()
