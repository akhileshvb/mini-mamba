"""Decay-aware precision for the recurrent ssm state.

    python -m eval.state_decay sens    # per head: decay statistic vs KL when only that head is quantized
    python -m eval.state_decay alloc   # bits per head from the decay statistic vs uniform bits vs shuffled
    python -m eval.state_decay kernel      # the real quantized-state kernel (mamba3/qstate.py) on WikiText
    python -m eval.state_decay throughput  # decode ms/step vs batch: fused / split fp32 state vs int8 / int8+int4
    python -m eval.state_decay stability   # is the per-head decay statistic a property of the model or the text?

Theory: the ssm state is h_t = α_t h_{t-1} + update. A rounding error injected at every write decays
like the state, so its variance builds up by g_t = 1 + α_t² g_{t-1} (= 1 / (1 - α²) for constant α).
Heads that forget slowly (α -> 1) should accumulate more error and be more sensitive.

1. stats: teacher-forced decode on WikiText-103 test; per (layer, head): mean log α, mean g_t.
2. per head: only that head's ssm state is fake-quantized (b-bit RTN, absmax scale over P x N) on
   every decode write; everything else fp32. KL(fp || quantized) and ΔNLL vs the unquantized model.
3. Spearman rank correlation of the per-head KL with mean g and with mean α.

alloc: decay statistics from WikiText-103 train (calibration), evaluation on test. Every head's ssm
state is fake-quantized on every write at b_h bits:
  uniform   b_h = b
  decay     b_h = clip(round(b0 + ½ log2 g_h), lo, 16)   (one bit per 4x error-variance gain)
  shuffled  the decay bit vector randomly permuted across (layer, head): same bit budget and bit
            histogram, assignment unrelated to decay (control)
Average bits = mean of b_h over heads (every head's state has the same P x N size).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from eval.common import kl_dnll_per_position, train_windows, windows, write_csv, write_json
from eval.quant_study import decode_hidden
from mamba3 import model as M
from mamba3.quant import QUANT_PREC, ssm_fq


LOAD_PREC = {"fp32": M.FP32, "bf16": M.NATIVE_BF16}   # weight storage at load (bf16: half the memory, e.g. 1.5B)


def decay_stats(cfg, p, ids) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per (layer, head): mean log α, mean g_t (error-variance gain), mean ‖h‖_F over the decode."""
    L, H = cfg.n_layer, cfg.nheads
    seen: dict[int, dict] = {i: {} for i in range(L)}

    def grab(i, name):
        def fn(x):
            seen[i][name] = x
            return x
        return fn

    def state_norm(i):
        def fn(x):
            seen[i]["hnorm"] = mx.sqrt(mx.sum(x * x, axis=(-2, -1)))
            return x
        return fn

    rules = []
    for i in range(L):
        pre = f"backbone.layers.{i}.mixer"
        rules += [(f"{pre}.in_proj.dd_dt", grab(i, "dd_dt")), (f"{pre}.in_proj.dd_A", grab(i, "dd_A")),
                  (f"{pre}.state.ssm", state_norm(i))]
    quant = M.QuantConfig(rules=rules)
    Bsz, T = ids.shape
    g = np.zeros((L, Bsz, H))
    sum_log_a, sum_g, sum_h = np.zeros((L, H)), np.zeros((L, H)), np.zeros((L, H))
    cache = M.init_cache(cfg, Bsz)
    for t in range(T):
        _, _, cache = M.step(cfg, p, mx.array(ids[:, t]), cache, QUANT_PREC, quant, logits=False)
        mx.eval([st.arrays() for st in cache])
        for i in range(L):
            s = seen[i]
            A = mx.minimum(-M.heavy_tail_activation(s["dd_A"].astype(mx.float32)), -cfg.A_floor)
            dt = M.softplus(s["dd_dt"].astype(mx.float32) + p[f"backbone.layers.{i}.mixer.dt_bias"])
            log_a = np.array(A * dt, np.float64).reshape(Bsz, H)
            g[i] = 1 + np.exp(2 * log_a) * g[i]
            sum_log_a[i] += log_a.sum(0)
            sum_g[i] += g[i].sum(0)
            sum_h[i] += np.array(s["hnorm"], np.float64).reshape(Bsz, H).sum(0)
    n = Bsz * T
    return sum_log_a / n, sum_g / n, sum_h / n


def one_head_fq(bits: int, head: int, H: int):
    rtn = ssm_fq(bits)
    mask = (mx.arange(H) == head).reshape(1, H, 1, 1)
    return lambda x: mx.where(mask, rtn(x), x)


def spearman(a, b) -> float:
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def bits_fq(bits: np.ndarray, stochastic: bool = False, seed: int = 0, group: str = "head"):
    """ssm_fq with one bit width per head; bits: (H,) ints (>= 17 means leave unquantized).
    stochastic: round down or up with probability given by the fraction (unbiased).
    group: absmax scale over the head's (P, N) state ("head") or over each row of N ("row")."""
    b = np.asarray(bits)
    qmax = mx.array((2.0 ** (np.minimum(b, 16) - 1) - 1).reshape(1, -1, 1, 1), mx.float32)
    keep = mx.array((b >= 17).reshape(1, -1, 1, 1))
    key = [mx.random.key(seed)]

    def fn(x):
        axes = (-2, -1) if group == "head" else (-1,)
        delta = mx.maximum(mx.max(mx.abs(x), axis=axes, keepdims=True), 1e-30) / qmax
        if stochastic:
            key[0], sub = mx.random.split(key[0])
            c = mx.floor(x / delta + mx.random.uniform(shape=x.shape, key=sub))
        else:
            c = mx.round(x / delta)
        return mx.where(keep, x, mx.clip(c, -qmax, qmax) * delta)
    return fn


def alloc_quant(bits: np.ndarray, stochastic: bool = False, group: str = "head") -> M.QuantConfig:
    """bits: (n_layer, H)."""
    return M.QuantConfig(rules=[(f"backbone.layers.{i}.mixer.state.ssm", bits_fq(bits[i], stochastic, seed=i, group=group))
                                for i in range(bits.shape[0])])


def decay_bits(gain: np.ndarray, b0: float, coef: float = 0.5, lo: int = 2, hi: int = 16) -> np.ndarray:
    return np.clip(np.round(b0 + coef * np.log2(gain)), lo, hi).astype(int)


def decay_bits_at(gain: np.ndarray, target: float, coef: float) -> np.ndarray:
    """decay_bits with b0 chosen so the average is as close to `target` as rounding allows."""
    cands = [decay_bits(gain, b0, coef) for b0 in np.arange(-8, 16, 0.01)]
    return min(cands, key=lambda b: abs(b.mean() - target))


def main_sens(args):
    ev = windows(args.len + 1, args.windows, skip=2)
    meta = {"precision": QUANT_PREC.name, "weights": args.load_prec, "windows": args.windows, "window": args.len, "bits": args.bits,
            "quant": "one head's ssm state, RTN, absmax scale over (P, N), every decode write"}
    rows, summary = [], []
    for model in args.models:
        cfg, p = M.load_model(f"weights/{model}-mlx", prec=LOAD_PREC[args.load_prec])
        t0 = time.time()
        log_a, gain, hnorm = decay_stats(cfg, p, ev)
        print(f"[{model}] decay stats {time.time() - t0:.0f}s; mean α range {np.exp(log_a).min():.4f}..{np.exp(log_a).max():.4f}, "
              f"g range {gain.min():.1f}..{gain.max():.1f}", flush=True)
        fh0 = decode_hidden(cfg, p, ev)
        heads = np.unique(np.linspace(0, cfg.nheads - 1, args.heads_per_layer).round().astype(int))
        layers = range(cfg.n_layer) if args.layers is None else args.layers
        for i in layers:
            for h in heads:
                t0 = time.time()
                q = M.QuantConfig(rules=[(f"backbone.layers.{i}.mixer.state.ssm", one_head_fq(args.bits, int(h), cfg.nheads))])
                kl, d = kl_dnll_per_position(p, fh0, decode_hidden(cfg, p, ev, q), ev)
                r = {"model": model, "layer": i, "head": int(h), "mean_alpha": float(np.exp(log_a[i, h])),
                     "mean_log_alpha": float(log_a[i, h]), "mean_gain": float(gain[i, h]),
                     "mean_state_norm": float(hnorm[i, h]), "kl": float(kl.mean()), "dnll": float(d.mean()),
                     "kl_last_quarter": float(kl[:, -kl.shape[1] // 4:].mean())}
                rows.append(r)
                print(f"[{model}] L{i:2d} H{h:2d} α {r['mean_alpha']:.4f} g {r['mean_gain']:8.1f}  KL {r['kl']:.2e} "
                      f"({time.time() - t0:.0f}s)", flush=True)
                mx.clear_cache()
        mr = [r for r in rows if r["model"] == model]
        kl = np.array([r["kl"] for r in mr])
        s = {"model": model, "heads": len(mr),
             "spearman_kl_vs_gain": spearman(kl, [r["mean_gain"] for r in mr]),
             "spearman_kl_vs_alpha": spearman(kl, [r["mean_log_alpha"] for r in mr]),
             "spearman_kl_vs_state_norm": spearman(kl, [r["mean_state_norm"] for r in mr]),
             "spearman_kl_vs_layer": spearman(kl, [r["layer"] for r in mr])}
        summary.append(s)
        print(f"[{model}] " + "  ".join(f"{k} {v:+.3f}" for k, v in s.items() if k.startswith("spearman")), flush=True)
        write_json(args.out / "state_decay_sens.json", {"meta": meta, "summary": summary, "rows": rows})
        write_csv(args.out / "state_decay_sens.csv", rows)


def main_alloc(args):
    ev = windows(args.len + 1, args.windows, skip=2)
    cal = train_windows(args.cal_windows, args.cal_len + 1)
    rows = []
    rng = np.random.default_rng(0)
    for model in args.models:
        cfg, p = M.load_model(f"weights/{model}-mlx")
        _, gain, _ = decay_stats(cfg, p, cal)
        np.save(args.out / f"state_decay_gain_{model}.npy", gain)
        fh0 = decode_hidden(cfg, p, ev)
        shape = (cfg.n_layer, cfg.nheads)
        sr = args.rounding == "stochastic"
        tag = " SR" if sr else ""
        tag += "" if args.group == "head" else " row-scale"
        configs = [(f"uniform {b}b{tag}", "uniform", np.full(shape, b)) for b in args.uniform]
        for target in args.target_bits:
            for c in args.coefs:
                configs.append((f"decay c={c:g} @{target:g}b{tag}", f"decay c={c:g}", decay_bits_at(gain, target, c)))
        order = np.argsort(gain.ravel())          # fastest-forgetting first
        for f in args.int4_frac:
            for hi in args.int16_frac:
                bits = np.full(gain.size, 8)
                n4, n16 = int(round(f * gain.size)), int(round(hi * gain.size))
                bits[order[:n4]] = 4
                if n16:
                    bits[order[-n16:]] = 16
                name = f"int8, int4 for fastest {f:.0%}" + (f", 16b for slowest {hi:.0%}" if n16 else "")
                configs.append((name + tag, "classes", bits.reshape(shape)))
                if args.shuffles and not n16:
                    configs.append((f"int8, int4 for random {f:.0%}{tag}", "classes shuffled", rng.permutation(bits).reshape(shape)))
        for b0 in args.b0:
            bits = decay_bits(gain, b0)
            configs.append((f"decay b0={b0:g}{tag}", "decay", bits))
            if b0 in args.shuffle_b0:
                for s in range(args.shuffles):
                    configs.append((f"shuffled b0={b0:g} #{s}{tag}", "shuffled", rng.permutation(bits.ravel()).reshape(shape)))
        for name, kind, bits in configs:
            t0 = time.time()
            fh = decode_hidden(cfg, p, ev, alloc_quant(bits, sr, args.group), compiled=not sr)
            kl, d = kl_dnll_per_position(p, fh0, fh, ev)
            q = kl.shape[1] // 4
            r = {"model": model, "config": name, "kind": kind, "rounding": args.rounding, "group": args.group, "avg_bits": float(bits.mean()),
                 "min_bits": int(bits.min()), "max_bits": int(bits.max()),
                 "kl": float(kl.mean()), "dnll": float(d.mean()),
                 "kl_first_quarter": float(kl[:, :q].mean()), "kl_last_quarter": float(kl[:, -q:].mean()),
                 "bit_histogram": " ".join(f"{b}:{c}" for b, c in zip(*np.unique(bits, return_counts=True)))}
            rows.append(r)
            print(f"[{model}] {name:22s} avg {r['avg_bits']:5.2f} b  KL {r['kl']:.2e}  ΔNLL {r['dnll']:+.4f}  "
                  f"KL first/last quarter {r['kl_first_quarter']:.1e}/{r['kl_last_quarter']:.1e}  "
                  f"[{r['bit_histogram']}]  ({time.time() - t0:.0f}s)", flush=True)
            mx.clear_cache()
        meta = {"precision": QUANT_PREC.name, "eval": f"{args.windows} x {args.len} WikiText-103 test",
                "calibration": f"decay statistics on {args.cal_windows} x {args.cal_len} WikiText-103 train",
                "quant": f"every head's ssm state, {args.rounding}, absmax scale per {'(P, N) head' if args.group == 'head' else 'row of N'}, every decode write"}
        stem = "state_decay_alloc" + ("_sr" if sr else "") + args.suffix
        write_json(args.out / f"{stem}.json", {"meta": meta, "rows": rows})
        write_csv(args.out / f"{stem}.csv", rows)


def model_gain(cfg, p, model: str, out: Path, cal_windows: int = 2, cal_len: int = 2048) -> np.ndarray:
    """Per (layer, head) mean error-variance gain on WikiText-103 train, cached in out."""
    f = out / f"state_decay_gain_{model}.npy"
    if f.exists():
        return np.load(f)
    _, gain, _ = decay_stats(cfg, p, train_windows(cal_windows, cal_len + 1))
    np.save(f, gain)
    return gain


def class_bits(gain: np.ndarray, frac4: float, order: np.ndarray | None = None) -> np.ndarray:
    """int8 everywhere, int4 for a fraction of the heads: the fastest-forgetting ones (lowest gain),
    or those first in `order` (e.g. a random permutation, the control)."""
    order = np.argsort(gain.ravel()) if order is None else order
    bits = np.full(gain.size, 8)
    bits[order[:int(round(frac4 * gain.size))]] = 4
    return bits.reshape(gain.shape)


def kernel_configs(gain, rng):
    return [("int8", np.full(gain.shape, 8)), ("int8 + int4 fastest 40%", class_bits(gain, 0.4)),
            ("int8 + int4 random 40%", class_bits(gain, 0.4, rng.permutation(gain.size)))]


def main_kernel(args):
    """Teacher-forced decode with the quantized-state kernel vs the same kernels with an fp32 state."""
    from dataclasses import replace
    from mamba3 import qstate as Q
    prec = replace(M.FP32_K if args.kernel_prec == "fp32" else M.NATIVE_BF16_K, wrap_angles=True)
    ev = windows(args.len + 1, args.windows, skip=2)
    rows = []

    def decode(cfg, p, packed):
        step = M.compile_step(cfg, p, prec, logits=False)
        cache = M.init_cache(cfg, ev.shape[0])
        cache = Q.pack_cache(cfg, p, cache) if packed else cache
        out = []
        for t in range(ev.shape[1]):
            fh, _, cache = step(mx.array(ev[:, t]), cache)
            mx.eval(fh, [st.arrays() for st in cache])
            out.append(fh)
        return mx.stack(out, axis=1)

    for model in args.models:
        cfg, p = M.load_model(f"weights/{model}-mlx", prec=prec)
        gain = model_gain(cfg, p, model, args.out)
        fh0 = decode(cfg, p, False)
        for sto in (True, False):
            Q.STOCHASTIC, Q._kernels = sto, {}
            for name, bits in kernel_configs(gain, np.random.default_rng(0)):
                t0 = time.time()
                kl, d = kl_dnll_per_position(p, fh0, decode(cfg, Q.attach(p, cfg, bits), True), ev, chunk=128)
                lay = Q.make_layout(bits[0], cfg.headdim, cfg.d_state)
                r = {"model": model, "config": name, "rounding": "stochastic" if sto else "rtn",
                     "avg_bits": float(bits.mean()), "kl": float(kl.mean()), "dnll": float(d.mean()),
                     "state_mb_per_seq": sum(Q.make_layout(b, cfg.headdim, cfg.d_state).bytes_per_seq for b in bits) / 1e6,
                     "fp32_state_mb_per_seq": 4 * cfg.n_layer * cfg.nheads * cfg.headdim * cfg.d_state / 1e6}
                rows.append(r)
                print(f"[{model}] kernel {r['rounding']:10s} {name:24s} {r['avg_bits']:.2f} b  KL {r['kl']:.2e}  "
                      f"ΔNLL {r['dnll']:+.4f}  state {r['state_mb_per_seq']:.1f} / {r['fp32_state_mb_per_seq']:.1f} MB  "
                      f"({time.time() - t0:.0f}s)", flush=True)
                mx.clear_cache()
        Q.STOCHASTIC, Q._kernels = True, {}
        meta = {"precision": prec.name + " + wrapped angles", "eval": f"{args.windows} x {args.len} WikiText-103 test",
                "baseline": "the same kernels with an fp32 state", "quant": "mamba3/qstate.py, row scales"}
        write_json(args.out / f"state_decay_kernel{args.suffix}.json", {"meta": meta, "rows": rows})
        write_csv(args.out / f"state_decay_kernel{args.suffix}.csv", rows)


def main_throughput(args):
    """Pipelined greedy decode (eval.bench) from a 128-token prompt, native bf16 + kernels."""
    from eval.bench import _bench_decode_pipelined, _prefill_last_logits
    from mamba3 import kernels as K
    from mamba3 import qstate as Q
    mx.set_cache_limit(4 * 2**30)
    rows = []
    for model in args.models:
        cfg, p = M.load_model(f"weights/{model}-mlx", prec=M.NATIVE_BF16)
        gain = model_gain(cfg, p, model, args.out)
        configs = [("fp32 state, fused kernel", p), ("fp32 state, split kernel", p),
                   ("int8", Q.attach(p, cfg, np.full(gain.shape, 8))),
                   ("int8 + int4 fastest 40%", Q.attach(p, cfg, class_bits(gain, 0.4)))]
        for B in args.batches:
            ids = mx.array(np.random.default_rng(0).integers(0, cfg.vocab_size, (B, 128)))
            logits, cache0 = _prefill_last_logits(cfg, p, ids, M.NATIVE_BF16_K)
            tok = mx.argmax(logits, axis=-1)
            line = []
            for name, pp in configs:
                K.SPLIT_MIN_BATCH = 10**9 if "fused" in name else 8
                cache = cache0 if pp is p else Q.pack_cache(cfg, pp, cache0)
                r = _bench_decode_pipelined(M.compile_step(cfg, pp, M.NATIVE_BF16_K), tok, cache, True, 128, B)
                mb = sum(int(np.prod(st.ssm.shape)) * st.ssm.itemsize for st in cache) / B / 1e6
                rows.append({"model": model, "batch": B, "config": name, "ms_per_step": r["median_ms"],
                             "tokens_per_s": r["tokens_per_s"], "state_mb_per_seq": mb})
                line.append(f"{name} {r['median_ms']:.2f}")
                del cache
                mx.clear_cache()
            K.SPLIT_MIN_BATCH = 8
            print(f"[{model}] B={B:3d} ms/step: " + " | ".join(line), flush=True)
            del cache0
            mx.clear_cache()
        write_json(args.out / f"state_decay_throughput{args.suffix}.json",
                   {"meta": {"decode": "compiled, pipelined, native bf16 + kernels, 128-token random prompt",
                             "load_avg_at_end": list(__import__("os").getloadavg())}, "rows": rows})
        write_csv(args.out / f"state_decay_throughput{args.suffix}.csv", rows)


def stability_corpora(n: int, L: int) -> dict[str, list[np.ndarray]]:
    """Token windows (no BOS) from WikiText test and from text unlike the WikiText-train calibration."""
    import glob
    from eval.common import tokenizer, wikitext_ids
    rng, tok, wt = np.random.default_rng(0), tokenizer(), wikitext_ids()
    files = sorted(glob.glob(str(Path(np.__file__).parent / "linalg" / "*.py"))) + sorted(glob.glob(str(Path(np.__file__).parent / "lib" / "*.py")))
    code = np.array(tok("".join(open(f).read() for f in files), add_special_tokens=False).input_ids)
    rep = np.array(tok(" the cat sat on the mat.", add_special_tokens=False).input_ids)
    return {"WikiText test": [w[1:] for w in windows(L + 1, n, skip=2)],
            "shuffled WikiText tokens": [rng.permutation(wt[i * L:(i + 1) * L]) for i in range(50, 50 + n)],
            "Python source code": [code[i * L:(i + 1) * L] for i in range(n)],
            "uniform random tokens": [rng.integers(0, 128000, L) for _ in range(n)],
            "one phrase repeated": [np.tile(rep, L // len(rep) + 1)[:L]]}


def main_stability(args):
    """Per-head mean gain g on each corpus vs the WikiText-train calibration: rank correlation, overlap of the
    int4 set (fastest 40%), and the largest g among the calibration's int4 heads (what int4 must tolerate)."""
    from eval.common import BOS
    corpora = stability_corpora(args.windows, args.len)
    rows, per_head = [], {}
    for model in args.models:
        cfg, p = M.load_model(f"weights/{model}-mlx", prec=LOAD_PREC[args.load_prec])
        if args.load_prec == "fp32":
            g_cal = model_gain(cfg, p, model, Path("results")).ravel()
        else:      # calibrate at the same weight precision as the test corpora (not the cached fp32 gain)
            g_cal = decay_stats(cfg, p, train_windows(args.cal_windows, args.cal_len + 1))[1].ravel()
        k = int(round(0.4 * g_cal.size))
        fast_cal = np.argsort(g_cal)[:k]
        slow_cal = np.setdiff1d(np.arange(g_cal.size), fast_cal)
        per_head[f"{model}/calibration"] = g_cal.tolist()
        for name, wins in corpora.items():
            for j, w in enumerate(wins):
                t0 = time.time()
                g = decay_stats(cfg, p, np.array([[BOS] + list(w)], dtype=np.int32))[1].ravel()
                per_head[f"{model}/{name}/{j}"] = g.tolist()
                r = g / g_cal
                row = {"model": model, "corpus": name, "window": j, "tokens": len(w),
                       "spearman_vs_cal": spearman(g_cal, g),
                       "int4_overlap": len(set(np.argsort(g)[:k]) & set(fast_cal)) / k,
                       "g_ratio_median": float(np.median(r)), "g_ratio_p5": float(np.percentile(r, 5)),
                       "g_ratio_p95": float(np.percentile(r, 95)),
                       "int4_heads_max_g": float(g[fast_cal].max()), "int8_heads_median_g": float(np.median(g[slow_cal])),
                       "g_min": float(g.min()), "g_max": float(g.max())}
                rows.append(row)
                print(f"[{model}] {name:26s} #{j}  spearman {row['spearman_vs_cal']:.3f}  int4 overlap {row['int4_overlap']:.0%}  "
                      f"g/g_cal median {row['g_ratio_median']:.2f}  int4 max g {row['int4_heads_max_g']:.1f} vs int8 median "
                      f"{row['int8_heads_median_g']:.1f}  ({time.time() - t0:.0f}s)", flush=True)
                mx.clear_cache()
        del p
        mx.clear_cache()
        meta = {"calibration": f"{args.cal_windows} x {args.cal_len} WikiText-103 train", "weights": args.load_prec, "window": args.len,
                "int4 set": "fastest-forgetting 40% of heads by calibration g"}
        write_json(args.out / f"state_decay_stability{args.suffix}.json", {"meta": meta, "rows": rows, "per_head_gain": per_head})
        write_csv(args.out / f"state_decay_stability{args.suffix}.csv", rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("study", choices=["sens", "alloc", "kernel", "throughput", "stability"])
    ap.add_argument("--models", nargs="+", default=["mimo-187m", "siso-187m"])
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--windows", type=int, default=2)
    ap.add_argument("--len", type=int, default=2048)
    # sens
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--heads-per-layer", type=int, default=24, help="evenly spaced subset of heads per layer")
    ap.add_argument("--layers", type=int, nargs="+", default=None)
    # alloc
    ap.add_argument("--cal-windows", type=int, default=2)
    ap.add_argument("--cal-len", type=int, default=2048)
    ap.add_argument("--uniform", type=int, nargs="*", default=[4, 6, 8, 10, 12])
    ap.add_argument("--b0", type=float, nargs="*", default=[2, 3, 4, 5, 6, 7])
    ap.add_argument("--shuffle-b0", type=float, nargs="*", default=[4, 6])
    ap.add_argument("--shuffles", type=int, default=2)
    ap.add_argument("--rounding", choices=["rtn", "stochastic"], default="rtn")
    ap.add_argument("--group", choices=["head", "row"], default="head", help="absmax scale granularity")
    ap.add_argument("--coefs", type=float, nargs="+", default=[], help="bits = b0 + coef * log2 g, b0 set for --target-bits")
    ap.add_argument("--target-bits", type=float, nargs="+", default=[])
    ap.add_argument("--suffix", default="", help="appended to the output file stem")
    ap.add_argument("--int4-frac", type=float, nargs="*", default=[], help="kernel classes: int8, int4 for the fastest fraction")
    ap.add_argument("--int16-frac", type=float, nargs="*", default=[0.0], help="... and 16 bits for the slowest fraction")
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 16, 64, 128])
    ap.add_argument("--load-prec", choices=["fp32", "bf16"], default="fp32", help="sens / stability: weight storage")
    ap.add_argument("--kernel-prec", choices=["fp32", "bf16"], default="fp32", help="kernel: weights / compute precision")
    args = ap.parse_args()
    mx.set_cache_limit(2 * 2**30)
    {"sens": main_sens, "alloc": main_alloc, "kernel": main_kernel, "throughput": main_throughput, "stability": main_stability}[args.study](args)


if __name__ == "__main__":
    main()
