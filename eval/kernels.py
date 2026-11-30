"""Fused Metal kernels (mamba3/kernels.py) vs the op-by-op MLX path vs the mlx-lm community port.

    python -m eval.kernels baseline    # end to end: decode (batch 1/4/16, sync and pipelined), prefill, memory, quality
    python -m eval.kernels breakdown   # where the time goes: decode components, prefill per layer
    python -m eval.kernels deploy      # kernels on the W4 / W3 deploy models (needs results/deploy_table.json)
    python -m eval.kernels baseline --models siso-1.5b mimo-1.5b --suffix _1.5b   # other sizes

Implementations, all native bf16 on the same converted weights:
  mlx-lm PR #1021  ml-explore/mlx-lm#1021 "Add Mamba3" (installed from refs/pull/1021/head), unmodified:
                   one per-token loop of MLX ops for prefill and decode. Prefill is fed in 512-token
                   pieces (evaluated after each, as mlx-lm's generate does with prefill_step_size).
                   Run as mlx-lm runs it: every parameter bf16. Skipped if mlx_lm is not installed.
  op-by-op         this repo's MLX model, Precision native_bf16 (compiled decode step, chunked prefill).
  kernels          the same with Precision native_bf16_kernels: fused decode step, MMA chunk scan with
                   q/k built inside it, mx.fast.rms_norm block norms.
Decode is greedy from a 128-token random prompt: "sync" evaluates each step before building the next
(median ms/step); "pipelined" queues step t+1 with mx.async_eval before reading token t (mean).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from eval.bench import bench_decode, bench_prefill, system_info, weight_bytes
from eval.common import INK, INK2, MODELS, SURFACE, kl_dnll_per_position, plt, save, windows, write_csv, write_json
from mamba3 import kernels as K
from mamba3 import model as M

REF, KER = M.NATIVE_BF16, M.NATIVE_BF16_K
PREFILL_LENS = (128, 1024, 4096)
BATCHES = (1, 4, 16)


# ---------------------------------------------------------------- mlx-lm PR #1021 baseline

def load_pr(model: str):
    try:
        from mlx_lm.models import mamba3 as P
    except ImportError:
        return None
    pm = P.Model(P.ModelArgs.from_dict(json.loads(Path(f"weights/{model}/config.json").read_text())))
    pm.load_weights(list(pm.sanitize(mx.load(f"weights/{model}-mlx/model.safetensors")).items()))
    mx.eval(pm.parameters())
    return pm


def _pr_prefill(pm, ids, piece=512):
    cache = pm.make_cache()
    for c in range(0, ids.shape[1], piece):
        lg = pm(ids[:, c:c + piece], cache)
        mx.eval(lg, [c_.state for c_ in cache])
    return lg[:, -1], cache


def pr_prefill(pm, L, reps):
    ids = mx.array(np.random.default_rng(L).integers(0, 128256, (1, L)))
    _pr_prefill(pm, ids[:, :min(L, 128)])
    mx.reset_peak_memory()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        _pr_prefill(pm, ids)
        ts.append(time.perf_counter() - t0)
    return {"median_s": statistics.median(ts), "peak_mem_gb": mx.get_peak_memory() / 1e9, "reps": reps}


def pr_decode(pm, batch, pipelined, n=128, warmup=16):
    ids = mx.array(np.random.default_rng(0).integers(0, 128256, (batch, 128)))
    lg, cache = _pr_prefill(pm, ids)
    tok = mx.argmax(lg, axis=-1)

    def nxt(tok):
        t = mx.argmax(pm(tok[:, None], cache)[:, -1], axis=-1)
        return t
    for _ in range(warmup):
        tok = nxt(tok)
        mx.eval(tok, [c_.state for c_ in cache])
    if pipelined:
        t0 = time.perf_counter()
        for _ in range(n):
            new = nxt(tok)
            mx.async_eval(new, [c_.state for c_ in cache])
            tok.tolist()
            tok = new
        mx.eval(tok)
        return (time.perf_counter() - t0) / n * 1e3
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        tok = nxt(tok)
        mx.eval(tok, [c_.state for c_ in cache])
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1e3


# ---------------------------------------------------------------- baseline

def state_bytes(cfg) -> dict:
    """Decode state per sequence, all layers, fp32. Ours: angle, ssm, k (R rotated B rows), v (x).
    PR #1021: state, previous outer product sum_r x_r (x) k_r (a second H x P x N), angle."""
    H, P, N, R, S, nl = cfg.nheads, cfg.headdim, cfg.d_state, cfg.mimo_rank, cfg.num_rope_angles, cfg.n_layer
    ours = nl * 4 * (H * S + H * P * N + R * H * N + H * P)
    pr = nl * 4 * (H * S + 2 * H * P * N)
    return {"ours_mb": ours / 1e6, "pr1021_mb": pr / 1e6}


def quality(model, cfg, p, ev) -> dict:
    """Kernels vs op-by-op, native bf16, chunked forward over WikiText windows. Yardstick: op-by-op bf16
    vs op-by-op fp32 on the same windows (what bf16 itself costs)."""
    fh0, _, _ = M.forward_chunked(cfg, p, mx.array(ev), prec=REF, logits=False)
    fh1, _, _ = M.forward_chunked(cfg, p, mx.array(ev), prec=KER, logits=False)
    kl, d = kl_dnll_per_position(p, fh0, fh1, ev)
    _, p32 = M.load_model(f"weights/{model}-mlx", prec=M.FP32)
    fh2, _, _ = M.forward_chunked(cfg, p32, mx.array(ev), prec=M.FP32, logits=False)
    kl_f, d_f = kl_dnll_per_position(p32, fh2, fh0, ev, p_pert=p)
    return {"kl_kernels_vs_opbyop": float(kl.mean()), "dnll_kernels_vs_opbyop": float(d.mean()),
            "kl_bf16_vs_fp32": float(kl_f.mean()), "dnll_bf16_vs_fp32": float(d_f.mean())}


def main_baseline(args):
    """Each implementation runs with only its own weights resident (peak memory is per implementation):
    ours (op-by-op and kernels, which share one set of weights) first, then the PR's model alone."""
    rows, meta = [], {"system": system_info(), "load_avg_at_start": os.getloadavg(),
                      "implementations": __doc__.split("Decode is")[0].strip()}
    extra = {}
    ev = windows(2049, 2, skip=4)
    decode_modes = [(B, pipelined) for B in BATCHES for pipelined in (False, True)]
    for model in args.models:
        cfg, p = M.load_model(f"weights/{model}-mlx", prec=REF)
        for L in PREFILL_LENS:
            for name, prec in (("op-by-op", REF), ("kernels", KER)):
                mx.clear_cache()
                r = bench_prefill(cfg, p, prec, L, reps=3)
                rows.append({"model": model, "impl": name, "phase": "prefill", "L": L, "batch": 1,
                             "ms": r["median_s"] * 1e3, "tokens_per_s": L / r["median_s"], "peak_mem_gb": r["peak_mem_gb"]})
        for B, pipelined in decode_modes:
            for name, prec in (("op-by-op", REF), ("kernels", KER)):
                mx.clear_cache()
                r = bench_decode(cfg, p, prec, compiled=True, pipelined=pipelined, batch=B)
                rows.append({"model": model, "impl": name, "phase": f"decode {'pipelined' if pipelined else 'sync'}",
                             "L": 128, "batch": B, "ms": r["median_ms"], "tokens_per_s": B * 1e3 / r["median_ms"],
                             "peak_mem_gb": r["peak_mem_gb"]})
        q = quality(model, cfg, p, ev)
        extra[model] = {"weights": weight_bytes(p), "state": state_bytes(cfg), "quality": q}
        del p
        mx.clear_cache()

        pm = None if args.no_pr else load_pr(model)
        if pm is not None:
            for L in PREFILL_LENS:
                mx.clear_cache()
                r = pr_prefill(pm, L, reps=1 if L >= 4096 else 3)
                rows.append({"model": model, "impl": "mlx-lm PR #1021", "phase": "prefill", "L": L, "batch": 1,
                             "ms": r["median_s"] * 1e3, "tokens_per_s": L / r["median_s"], "peak_mem_gb": r["peak_mem_gb"]})
            for B, pipelined in decode_modes:
                mx.clear_cache()
                ms = pr_decode(pm, B, pipelined)
                rows.append({"model": model, "impl": "mlx-lm PR #1021", "phase": f"decode {'pipelined' if pipelined else 'sync'}",
                             "L": 128, "batch": B, "ms": ms, "tokens_per_s": B * 1e3 / ms})
            del pm
            mx.clear_cache()
        for L in PREFILL_LENS:
            _print(rows, model, "prefill", L)
        for B, pipelined in decode_modes:
            _print(rows, model, f"decode {'pipelined' if pipelined else 'sync'}", B)
        print(f"[{model}] quality: {q}\n[{model}] state per sequence: {extra[model]['state']}", flush=True)
    meta["load_avg_at_end"] = os.getloadavg()
    write_json(args.out / f"kernels_baseline{args.suffix}.json", {"meta": meta, "rows": rows, "per_model": extra})
    write_csv(args.out / f"kernels_baseline{args.suffix}.csv", rows)


def _print(rows, model, phase, key):
    sel = [r for r in rows if r["model"] == model and r["phase"] == phase
           and (r["L"] == key if phase == "prefill" else r["batch"] == key)]
    base = next(r["ms"] for r in sel if r["impl"] == "op-by-op")
    lab = f"L={key}" if phase == "prefill" else f"B={key}"
    print(f"[{model}] {phase:16s} {lab:7s} " + " | ".join(
        f"{r['impl']}: {r['ms']:8.2f} ms (x{base / r['ms']:.2f})"
        + (f" {r['peak_mem_gb']:.2f} GB" if phase == "prefill" else "") for r in sel), flush=True)


# ---------------------------------------------------------------- breakdown

def _tm(fn, reps=7, warm=2):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1e3


def _no_core_mixer(cfg, p, prefix, u, st, prec=M.FP32, quant=None, phase="step", record=None):
    """in_proj -> (x slice) -> out_proj: the mixer with its SSM core removed (timing only)."""
    zxbc = M._lin(u, p[f"{prefix}.in_proj.weight"], prec)
    return M._lin(zxbc[..., cfg.d_inner:2 * cfg.d_inner], p[f"{prefix}.out_proj.weight"], prec), st


def decode_breakdown(cfg, p) -> list[dict]:
    out = []
    for name, prec in (("op-by-op", REF), ("kernels", KER)):
        full = bench_decode(cfg, p, prec, compiled=True)["median_ms"]
        orig_step, defaults = M.mixer_step, M.block_step.__defaults__
        M.block_step.__defaults__ = defaults[:-1] + (_no_core_mixer,)
        try:
            no_core = bench_decode(cfg, p, prec, compiled=True)["median_ms"]
        finally:
            M.block_step.__defaults__ = defaults
            M.mixer_step = orig_step
        out.append({"impl": name, "step_ms": full, "without_ssm_core_ms": no_core, "ssm_core_ms": full - no_core})
    h = mx.random.normal((1, cfg.d_model)).astype(mx.bfloat16)
    lm = mx.compile(lambda h: h @ p["lm_head.weight"].T)
    lm_ms = _tm(lambda: mx.eval(lm(h)), reps=200, warm=20)
    for r in out:
        r["lm_head_ms"] = lm_ms
    return out


def prefill_breakdown(cfg, p, L) -> dict:
    """Per layer (layer 0, random input): the whole mixer three ways, and the kernel path's parts."""
    B, H, P, N, R, S = 1, cfg.nheads, cfg.headdim, cfg.d_state, cfg.mimo_rank, cfg.num_rope_angles
    rk = lambda *s: mx.random.normal(s, key=mx.random.key(len(s)))  # noqa: E731
    pre = "backbone.layers.0.mixer"
    u = rk(B, L, cfg.d_model).astype(mx.bfloat16)
    st = M.LayerState.zeros(cfg, B)
    r = {"L": L,
         "mixer_opbyop_ms": _tm(lambda: mx.eval(*M.mixer_chunked(cfg, p, pre, u, st, REF)), reps=3),
         "mixer_kernels_ms": _tm(lambda: mx.eval(*M.mixer_chunked(cfg, p, pre, u, st, KER)), reps=3)}
    for mode, key in (("mma", "mixer_kernels_qk_materialized_ms"), ("scalar", "mixer_kernels_v1_scan_ms")):
        K.PREFILL_SCAN = mode
        try:
            r[key] = _tm(lambda: mx.eval(*M.mixer_chunked(cfg, p, pre, u, st, KER)), reps=3)
        finally:
            K.PREFILL_SCAN = "auto"
    x, z = rk(B, L, H, P), rk(B, L, H, P)
    q, k = rk(B, L, R, H, N) * 0.1, rk(B, L, R, H, N) * 0.1
    a, g = -mx.abs(rk(B, L, H)) * 0.01, mx.abs(rk(B, L, H)) * 0.01
    Bn, Cn, ang = rk(B, L, R, N), rk(B, L, R, N), rk(B, L, H, S)
    mx.eval(x, z, q, k, a, g, Bn, Cn, ang)
    r["scan_mma_qk_ms"] = _tm(lambda: mx.eval(*K.chunk_scan_mma_qk(cfg, p, pre, x, z, Bn, Cn, ang, a, g, 2 * g,
                                                                   st.ssm, KER)))
    r["scan_mma_ms"] = _tm(lambda: mx.eval(*K.chunk_scan_mma(cfg, p, pre, x, z, q, k, a, g, 2 * g, st.ssm, KER)))
    r["qk_rotate_ms"] = _tm(lambda: mx.eval(*K.qk_rotate(cfg, p, pre, Bn, Cn, ang)))
    r["in_proj_ms"] = _tm(lambda: mx.eval(M._lin(u, p[f"{pre}.in_proj.weight"], REF)))
    return r


def main_breakdown(args):
    dec, pre = [], []
    for model in args.models:
        cfg, p = M.load_model(f"weights/{model}-mlx", prec=REF)
        for r in decode_breakdown(cfg, p):
            dec.append({"model": model, **r})
            print(f"[{model}] decode {r['impl']:8s}: step {r['step_ms']:.2f} ms = SSM core {r['ssm_core_ms']:.2f} "
                  f"+ rest {r['without_ssm_core_ms']:.2f} (of which lm_head {r['lm_head_ms']:.2f})", flush=True)
        for L in (1024, 4096):
            r = prefill_breakdown(cfg, p, L)
            pre.append({"model": model, **r})
            print(f"[{model}] prefill per layer L={L}: " + ", ".join(f"{k} {v:.1f}" for k, v in r.items() if k != "L"), flush=True)
            mx.clear_cache()
    write_json(args.out / f"kernels_breakdown{args.suffix}.json", {"meta": {"system": system_info(), "precision": "native_bf16",
                                                              "load_avg_at_end": os.getloadavg()},
                                                     "decode": dec, "prefill_per_layer": pre})
    write_csv(args.out / f"kernels_breakdown{args.suffix}.csv", [{"part": "decode", **r} for r in dec] +
              [{"part": "prefill_per_layer", **r} for r in pre])
    plot_breakdown(dec, pre, args.out / f"kernels_breakdown{args.suffix}.png")


def plot_breakdown(dec, pre, path: Path):
    fig, axes = plt().subplots(1, 2, figsize=(11, 3.8), facecolor=SURFACE)
    ax = axes[0]
    labels, core, rest = [], [], []
    for r in dec:
        labels.append(f"{r['model'].split('-')[0]}\n{r['impl']}")
        core.append(r["ssm_core_ms"])
        rest.append(r["without_ssm_core_ms"])
    xs = np.arange(len(labels))
    ax.bar(xs, rest, color="#9db4d8", label="linears, norms, lm_head")
    ax.bar(xs, core, bottom=rest, color="#2a6fdb", label="SSM core")
    ax.set_xticks(xs, labels, fontsize=8, color=INK2)
    ax.set_ylabel("ms / token (compiled, batch 1)", color=INK2)
    ax.set_title("decode step", color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    rows = [r for r in pre if r["L"] == 4096]
    labels = [r["model"].split("-")[0] for r in rows]
    xs = np.arange(len(rows))
    w = 0.2
    for i, (key, lab, c) in enumerate((("mixer_opbyop_ms", "op-by-op", "#9db4d8"),
                                       ("mixer_kernels_v1_scan_ms", "kernels, scalar scan", "#e8710a"),
                                       ("mixer_kernels_qk_materialized_ms", "kernels, MMA scan, q/k in memory", "#7f9fd6"),
                                       ("mixer_kernels_ms", "kernels, MMA scan, q/k in scan", "#2a6fdb"))):
        ax.bar(xs + (i - 1.5) * w, [r[key] for r in rows], w, color=c, label=lab)
    ax.set_xticks(xs, labels, color=INK2)
    ax.set_ylabel("ms per layer (prefill 4096 tokens)", color=INK2)
    ax.set_title("prefill, one mixer", color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8)
    for a in axes:
        a.set_facecolor(SURFACE)
        a.tick_params(colors=INK2)
    save(fig, path, dpi=150)


# ---------------------------------------------------------------- deploy models

def main_deploy(args):
    """The W4 / W3 GPTQ deploy models of eval.quant_study deploy_pipeline (real mx.quantized_matmul,
    online residual Hadamard, x Hadamard where deploy_table chose it, W8 tied vocab), rebuilt the same
    way, vs bf16; each with the op-by-op mixer and with the kernels. Quality: kernels vs op-by-op on
    the same weights (KL, ΔNLL over 2 x 2048 WikiText test windows)."""
    from eval.quant_study import pipeline_models
    rows = []
    ev = windows(2049, 2, skip=4)
    for model in args.models:
        cfg, p_bf = M.load_model(f"weights/{model}-mlx", prec=REF)
        _, deploy = pipeline_models(args.out, model)
        configs = [("bf16", p_bf)] + [(name, real) for name, _, _, _, real in deploy]
        del deploy
        mx.clear_cache()
        for name, p in configs:
            fh0, _, _ = M.forward_chunked(cfg, p, mx.array(ev), prec=REF, logits=False)
            fh1, _, _ = M.forward_chunked(cfg, p, mx.array(ev), prec=KER, logits=False)
            kl, d = kl_dnll_per_position(p, fh0, fh1, ev)
            del fh0, fh1
            for impl, prec in (("op-by-op", REF), ("kernels", KER)):
                mx.clear_cache()
                row = {"model": model, "weights": name, "impl": impl, "weight_mb": weight_bytes(p)["total"] / 1e6,
                       "decode_sync_ms": bench_decode(cfg, p, prec, compiled=True)["median_ms"],
                       "decode_pipelined_ms": bench_decode(cfg, p, prec, compiled=True, pipelined=True)["median_ms"],
                       **{f"prefill{L}_ms": bench_prefill(cfg, p, prec, L, reps=3)["median_s"] * 1e3 for L in (1024, 4096)}}
                if impl == "kernels":
                    row.update({"kl_vs_opbyop": float(kl.mean()), "dnll_vs_opbyop": float(d.mean())})
                rows.append(row)
                print(f"[{model}] {name:52s} {impl:8s} {row['weight_mb']:5.0f} MB  decode {row['decode_sync_ms']:.2f} / "
                      f"{row['decode_pipelined_ms']:.2f} ms (sync / pipelined)  prefill 1024 {row['prefill1024_ms']:.0f} ms, "
                      f"4096 {row['prefill4096_ms']:.0f} ms" + (f"  KL vs op-by-op {row['kl_vs_opbyop']:.1e}" if impl == "kernels" else ""),
                      flush=True)
        del configs, p_bf
        mx.clear_cache()
    write_json(args.out / f"kernels_deploy{args.suffix}.json", {"meta": {"system": system_info(), "load_avg_at_end": os.getloadavg(),
                                                           "precision": "native_bf16", "decode": "compiled, batch 1, 128-token prompt",
                                                           "quality": "kernels vs op-by-op, same weights, 2 x 2048 WikiText-103 test"},
                                                  "rows": rows})
    write_csv(args.out / f"kernels_deploy{args.suffix}.csv", rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("study", choices=["baseline", "breakdown", "deploy"])
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--no-pr", action="store_true", help="skip the mlx-lm PR #1021 baseline")
    ap.add_argument("--models", nargs="+", default=list(MODELS), help="weights/<model>-mlx, e.g. mimo-1.5b")
    ap.add_argument("--suffix", default="", help="appended to the output file names, e.g. _1.5b")
    args = ap.parse_args()
    mx.set_cache_limit(2 * 2**30)
    {"baseline": main_baseline, "breakdown": main_breakdown, "deploy": main_deploy}[args.study](args)


if __name__ == "__main__":
    main()
