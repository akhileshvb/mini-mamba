"""Results-section figures: three lettered composites and the single panels they were developed from."""
import numpy as np
import pandas as pd
from plotnine import (
    aes,
    element_text,
    facet_grid,
    facet_wrap,
    geom_col,
    geom_hline,
    geom_line,
    geom_path,
    geom_point,
    geom_text,
    ggplot,
    guide_legend,
    guides,
    labs,
    position_dodge,
    scale_color_manual,
    scale_fill_manual,
    scale_shape_manual,
    scale_x_continuous,
    scale_x_log10,
    scale_y_continuous,
    scale_y_log10,
    theme,
)

from .common import BASE, BASE_D, CTRL, GRIDX, MODEL, OURS, OURS_L, THEME, assemble, frame, load_json, models, rows, save_panel

FINAL_CODEC = "transform (ours), theta=0.003, aux 4b"
LADDER = ["mlx-lm port", "fused kernels", "+ 187M drafter", "+ exact verify", "+ prompt lookup", "+ W8 target",
          "+ W4 target, cert. head"]


# ---------------------------------------------------------------- shared data
def ladder_data():
    """Decode tokens/s at each step of the speculation ladder, per 1.5B model.

    Reads 1.5b/kernels_baseline.csv (mlx-lm port), 1.5b/hybrid/spec_hybrid.csv and 1.5b/fast{,_mimo}/spec_fast.csv.
    """
    names = {"greedy (fused kernels)": "fused kernels", "187m draft (chunked verify)": "+ 187M drafter",
             "+ multistep verify": "+ exact verify", "+ n-gram lookup": "+ prompt lookup", "+ W8 target": "+ W8 target"}
    mlx = {r["model"]: float(r["ms"]) for r in rows("1.5b/kernels_baseline.csv")
           if r["impl"] == "mlx-lm PR #1021" and r["phase"] == "decode pipelined" and r["batch"] == "1"}
    d = [dict(model=m, step="mlx-lm port", ms=mlx[m]) for m in mlx]
    d += [dict(model=r["model"], step=names[r["config"]], ms=float(r["ms_per_token"]))
          for r in rows("1.5b/hybrid/spec_hybrid.csv")]
    for m, run in (("siso-1.5b", "fast"), ("mimo-1.5b", "fast_mimo")):
        fast = {r["decoder"]: float(r["ms_per_token"]) for r in rows(f"1.5b/{run}/spec_fast.csv") if r["set"] == "wikitext"}
        d.append(dict(model=m, step="+ W4 target, cert. head", ms=fast["hybrid W4 + cert"]))
    d = models(pd.DataFrame(d))
    d["tps"] = 1000 / d.ms
    base = {m: float(d[(d.model == m) & (d.step == "mlx-lm port")].tps.iloc[0]) for m in d.model.unique()}
    d["lab"] = [f"{t:.0f}\n{t / base[m]:.1f}×" for m, t in zip(d.model, d.tps, strict=True)]
    d["kind"] = ["baseline" if s in ("mlx-lm port", "fused kernels") else "ours" for s in d.step]
    return d


def ladder_plot(d, tick_labels, y_title, tick_size):
    d = d.copy()
    wrap = dict(zip(LADDER, tick_labels, strict=True))
    d["step"] = pd.Categorical(d.step.map(wrap), tick_labels)
    return (ggplot(d, aes("step", "tps", fill="kind")) + geom_col(width=0.68)
            + geom_text(aes(label="lab"), va="bottom", nudge_y=4, size=5.8, color="#222222", lineheight=0.95)
            + facet_wrap("~model", nrow=1) + scale_fill_manual(values=[BASE, OURS])
            + scale_y_continuous(limits=(0, 330), breaks=[0, 100, 200, 300], expand=(0, 0))
            + labs(x="", y=y_title)
            + THEME + theme(legend_position="none", axis_text_x=element_text(size=tick_size, lineheight=0.95)))


def checkpoint_data(scenarios, control_label):
    """State-checkpoint size vs. KL per codec family, plus the final codec's point (results/state_checkpoint/<model>.csv)."""
    d, final = [], []
    for m in MODEL:
        for r in rows(f"state_checkpoint/{m}.csv"):
            if r["scenario"] not in scenarios:
                continue
            meth = r["method"]
            fam = ("decay-weighted codec (ours)" if meth.startswith("transform (ours)") and "aux" not in meth else
                   control_label if meth.startswith("transform, gamma=0") else
                   "dense int8 / int4" if meth in ("dense int8", "dense int4") else None)
            point = dict(model=m, scenario=scenarios[r["scenario"]], mb=float(r["MB"]), kl=float(r["kl"]))
            if fam:
                d.append(dict(point, fam=fam))
            if meth == FINAL_CODEC:
                final.append(dict(point, ratio=float(r["ratio"])))
    d, final = models(pd.DataFrame(d)), models(pd.DataFrame(final))
    d["fam"] = pd.Categorical(d.fam, ["dense int8 / int4", control_label, "decay-weighted codec (ours)"])
    return d.sort_values("mb"), final


def recall_data(labels):
    """Recall NLL on earlier documents when cached documents are appended (results/compose/<model>.csv, WikiText)."""
    q = [dict(model=m, docs=r["docs"], method=labels[r["method"]], nll=float(r["recall_nll_earlier"]))
         for m in MODEL for r in rows(f"compose/{m}.csv") if r["scenario"] == "wiki" and r["method"] in labels]
    q = models(pd.DataFrame(q))
    q["method"] = pd.Categorical(q.method, list(labels.values()))
    q["docs"] = pd.Categorical(q.docs, ["2", "4", "8"])
    return q


def stack_1p5b(configs):
    """Rows of 1.5b/stack.csv for the given configs, with display names and sizes in GB."""
    st = frame("1.5b/stack.csv")
    st = st[st.config.isin(configs)].copy()
    st["weights"] = st.weights_mb.astype(float) / 1e3
    st["working"] = (st.footprint_mb.astype(float) - st.weights_mb.astype(float)) / 1e3
    st["total"] = st.footprint_mb.astype(float) / 1e3
    return st


# ---------------------------------------------------------------- single panels
def rounding_schemes():
    """KL over token position for an 8-bit state under three rounding schemes, 187M models (quant_state_rounding_curves.csv)."""
    c = frame("quant_state_rounding_curves.csv")
    c = c[c.config.str.startswith("ssm 8b")].copy()
    c["scheme"] = pd.Categorical(c.config.str.split(", ").str[-1].map({"rtn": "round-to-nearest", "stochastic": "stochastic",
                                                                      "error feedback": "error feedback"}),
                                 ["round-to-nearest", "stochastic", "error feedback"])
    c["position"], c["kl"] = c.position.astype(float), c.kl.astype(float)
    c = models(c)
    return (ggplot(c, aes("position", "kl", color="scheme")) + geom_line(size=0.8)
            + facet_wrap("~model", nrow=1) + scale_y_log10()
            + scale_x_continuous(breaks=[0, 1024, 2048, 3072, 4096], labels=["0", "1k", "2k", "3k", "4k"])
            + scale_color_manual(values=[BASE_D, OURS_L, OURS])
            + labs(x="token position", y="KL vs. fp32 state") + THEME)


def decay_precision():
    """KL vs. average state bits, uniform vs. decay-aware per-head precision, 187M models (state_decay_alloc_sr.csv)."""
    a = frame("state_decay_alloc_sr.csv")
    a = a[a.kind.isin(["uniform", "decay"])].copy()
    a["avg_bits"], a["kl"] = a.avg_bits.astype(float), a.kl.astype(float)
    a["kind"] = pd.Categorical(a.kind.map({"uniform": "same bits for every head", "decay": "bits set by decay (ours)"}),
                               ["same bits for every head", "bits set by decay (ours)"])
    a = models(a)
    return (ggplot(a, aes("avg_bits", "kl", color="kind", shape="kind"))
            + geom_line(size=0.8) + geom_point(size=1.8, fill="white", stroke=0.7)
            + facet_wrap("~model", nrow=1) + scale_y_log10() + scale_x_continuous(breaks=[4, 6, 8, 10, 12])
            + scale_color_manual(values=[BASE_D, OURS]) + scale_shape_manual(values=["o", "o"])
            + labs(x="average bits per state value", y="KL vs. fp32 state") + THEME + GRIDX)


def deployed_state_size():
    """Recurrent state per sequence for fp32, int8 and decay-aware int8+int4, 1.5B models (state_decay_kernel_1.5b_*.csv)."""
    d = []
    for v in ("siso", "mimo"):
        k = [r for r in rows(f"state_decay_kernel_1.5b_{v}.csv") if r["rounding"] == "stochastic"]
        m = k[0]["model"]
        fp = float(k[0]["fp32_state_mb_per_seq"])
        d.append(dict(model=m, cfg="fp32 state", mb=fp, lab=f"{fp:.1f} MB"))
        for cfg, lab in (("int8", "int8"), ("int8 + int4 fastest 40%", "int8 + int4, decay-aware (ours)")):
            r = next(r for r in k if r["config"] == cfg)
            mb, kl = float(r["state_mb_per_seq"]), float(r["kl"])
            d.append(dict(model=m, cfg=lab, mb=mb, lab=f"{mb:.1f} MB\nKL {kl:.3f}"))
    d = models(pd.DataFrame(d))
    d["cfg"] = pd.Categorical(d.cfg, ["fp32 state", "int8", "int8 + int4, decay-aware (ours)"])
    return (ggplot(d, aes("model", "mb", fill="cfg")) + geom_col(position=position_dodge(0.78), width=0.72)
            + geom_text(aes(label="lab", group="cfg"), position=position_dodge(0.78), va="bottom", size=5.6,
                        color="#222222", lineheight=0.95)
            + scale_fill_manual(values=[BASE, OURS_L, OURS]) + scale_y_continuous(limits=(0, 58), expand=(0, 0))
            + labs(x="", y="recurrent state per sequence (MB)")
            + THEME + guides(fill=guide_legend(nrow=1)))


def checkpoint_tradeoff():
    """Checkpoint size vs. KL for each codec on WikiText and the copy task, all models (state_checkpoint/<model>.csv)."""
    d, final = checkpoint_data({"wiki2048": "WikiText", "copy": "copy task"}, "codec without decay weight")
    wiki = final[final.scenario == "WikiText"]
    return (ggplot(d, aes("mb", "kl", color="fam")) + geom_line(size=0.7) + geom_point(size=1.5)
            + geom_point(data=final, mapping=aes("mb", "kl"), inherit_aes=False, shape="*", size=4.2, color="#111111")
            + geom_text(data=wiki, mapping=aes("mb", "kl", label="mb"), inherit_aes=False, format_string="{:.2f} MB",
                        ha="right", va="top", nudge_x=-0.06, nudge_y=-0.25, size=5.6, color="#111111")
            + facet_grid("scenario~model")
            + scale_x_log10(breaks=[0.1, 0.3, 1, 3, 10], labels=["0.1", "0.3", "1", "3", "10"], limits=(0.07, 20))
            + scale_y_log10(breaks=[1e-4, 1e-3, 1e-2, 1e-1, 1], labels=["$10^{-4}$", "$10^{-3}$", "$10^{-2}$", "$10^{-1}$", "1"])
            + scale_color_manual(values=[BASE, CTRL, OURS])
            + labs(x="saved state (MB)", y="KL vs. uncompressed state")
            + THEME + GRIDX + theme(strip_text_y=element_text(angle=-90, ha="center")))


def append_recall():
    """Recall NLL on earlier documents for true context, warm/blank segments and last-document-only (compose/<model>.csv)."""
    q = recall_data({"true (run the model)": "model reads everything", "warm segment": "warm preamble (ours)",
                     "blank segment (published composition)": "empty state (prior work)",
                     "last document only": "last document only"})
    return (ggplot(q, aes("docs", "nll", fill="method")) + geom_col(position=position_dodge(0.84), width=0.78)
            + facet_wrap("~model", nrow=1) + scale_fill_manual(values=[BASE_D, OURS, CTRL, "#d0d0d0"])
            + scale_y_continuous(expand=(0, 0, 0.05, 0))
            + labs(x="documents in the context", y="recall NLL, earlier documents\n(lower is better)")
            + THEME + guides(fill=guide_legend(nrow=1)))


def prefill_time():
    """Prefill seconds vs. prompt length for the mlx-lm port and our op-by-op and fused paths (1.5b/kernels_baseline.csv)."""
    kb = frame("1.5b/kernels_baseline.csv")
    kb = kb[(kb.phase == "prefill") & (kb.batch == "1")].copy()
    kb["L"], kb["s"] = kb.L.astype(int), kb.ms.astype(float) / 1e3
    kb["impl"] = pd.Categorical(kb.impl.map({"mlx-lm PR #1021": "mlx-lm port", "op-by-op": "ours, op-by-op",
                                             "kernels": "ours, fused kernels"}),
                                ["mlx-lm port", "ours, op-by-op", "ours, fused kernels"])
    kb = models(kb)
    return (ggplot(kb, aes("L", "s", color="impl")) + geom_line(size=0.8) + geom_point(size=1.6)
            + facet_wrap("~model", nrow=1) + scale_x_log10(breaks=[128, 1024, 4096]) + scale_y_log10()
            + scale_color_manual(values=[BASE, BASE_D, OURS])
            + labs(x="prompt length (tokens)", y="prefill time (s)") + THEME + GRIDX)


def decode_ladder():
    """Decode tokens/s at each step of the speculation ladder, 1.5B models (see ladder_data)."""
    return ladder_plot(ladder_data(), ["mlx-lm\nport", "fused\nkernels", "+ 187M\ndrafter", "+ exact\nverify",
                                       "+ prompt\nlookup", "+ W8\ntarget", "+ W4,\ncert. head"],
                       "decode throughput (tokens/s)", 6.3)


def heldout_speedup():
    """Speedup over greedy bf16 per prompt category on held-out prompts, 1.5B models (1.5b/fast{,_mimo}/spec_fast.csv)."""
    decoders = {"hybrid bf16": "hybrid, bf16 target", "hybrid W4 + cert": "hybrid, W4 target + certified head"}
    cats = {"x_code": "code", "x_chat": "chat", "x_math": "math", "x_structured": "structured", "x_prose": "prose",
            "x_other_language": "other language", "x_rewrite": "rewrite"}
    c = [dict(model=m, decoder=decoders[r["decoder"]], cat=lab, x=float(r[k]))
         for m, run in (("siso-1.5b", "fast"), ("mimo-1.5b", "fast_mimo"))
         for r in rows(f"1.5b/{run}/spec_fast.csv") if r["set"] == "heldout" and r["decoder"] in decoders
         for k, lab in cats.items()]
    c = models(pd.DataFrame(c))
    c["cat"] = pd.Categorical(c.cat, list(cats.values()))
    c["decoder"] = pd.Categorical(c.decoder, list(decoders.values()))
    return (ggplot(c, aes("cat", "x", fill="decoder")) + geom_col(position=position_dodge(0.8), width=0.74)
            + geom_hline(yintercept=1, color="#333333", size=0.4) + facet_wrap("~model", ncol=1)
            + scale_fill_manual(values=[OURS_L, OURS]) + scale_y_continuous(expand=(0, 0, 0.08, 0), breaks=[0, 1, 2, 3, 4, 5, 6])
            + labs(x="", y="speedup vs. greedy (bf16)") + THEME)


def memory_breakdown():
    """Peak memory split into weights and working memory per deployment config, 1.5B models (1.5b/stack.csv)."""
    names = {"mlx-lm PR #1021": "mlx-lm port", "bf16 + kernels": "fused kernels", "W8 + kernels": "+ W8 weights",
             "W4 + kernels": "+ W4 weights"}
    st = stack_1p5b(names)
    st["cfg"] = pd.Categorical(st.config.map(names), list(names.values()))
    m = st.melt(id_vars=["model", "cfg"], value_vars=["weights", "working"], var_name="part", value_name="gb")
    m["part"] = pd.Categorical(m.part.map({"weights": "weights", "working": "working memory and state"}),
                               ["working memory and state", "weights"])
    m = models(m)
    t = models(st[["model", "cfg", "total"]].copy())
    b0 = {k: float(t[(t.model == k) & (t.cfg == "mlx-lm port")].total.iloc[0]) for k in t.model.unique()}
    t["lab"] = [f"{v:.1f} GB\n{b0[k] / v:.1f}× less" if c != "mlx-lm port" else f"{v:.1f} GB"
                for k, c, v in zip(t.model, t.cfg, t.total, strict=True)]
    return (ggplot(m, aes("cfg", "gb", fill="part")) + geom_col(width=0.66)
            + geom_text(data=t, mapping=aes("cfg", "total", label="lab"), inherit_aes=False, va="bottom", nudge_y=0.08,
                        size=5.8, lineheight=0.95, color="#222222")
            + facet_wrap("~model", nrow=1) + scale_fill_manual(values=["#cfd9e4", OURS])
            + scale_y_continuous(limits=(0, 5.6), breaks=[0, 1, 2, 3, 4, 5], expand=(0, 0))
            + labs(x="", y="peak memory (GB)")
            + THEME + theme(axis_text_x=element_text(size=6.3, lineheight=0.95))
            + guides(fill=guide_legend(reverse=True)))


def compression(top_pad=0.22):
    """Uncompressed vs. compressed weights, live state and saved checkpoint, 1.5B models.

    Reads 1.5b/stack.csv, state_decay_kernel_1.5b_*.csv and state_checkpoint/<model>.csv.
    """
    st = frame("1.5b/stack.csv")
    d = []
    for m in ("siso-1.5b", "mimo-1.5b"):
        w = {r.config: float(r.weights_mb) for r in st[st.model == m].itertuples()}
        kv = {r["config"]: r for r in rows(f"state_decay_kernel_1.5b_{m.split('-')[0]}.csv") if r["rounding"] == "stochastic"}
        c = next(r for r in rows(f"state_checkpoint/{m}.csv") if r["scenario"] == "wiki2048" and r["method"] == FINAL_CODEC)
        for what, full, ours in (("weights (GB)", w["bf16 + kernels"] / 1e3, w["W4 + kernels"] / 1e3),
                                 ("live decoding state (MB)", float(kv["int8"]["fp32_state_mb_per_seq"]),
                                  float(kv["int8 + int4 fastest 40%"]["state_mb_per_seq"])),
                                 ("saved context checkpoint (MB)", float(c["MB"]) * float(c["ratio"]), float(c["MB"]))):
            d += [dict(model=m, what=what, who="uncompressed", v=full), dict(model=m, what=what, who="ours", v=ours)]
    d = models(pd.DataFrame(d))
    d["what"] = pd.Categorical(d.what, ["weights (GB)", "live decoding state (MB)", "saved context checkpoint (MB)"])
    d["who"] = pd.Categorical(d.who, ["uncompressed", "ours"])
    full = d[d.who == "uncompressed"].set_index(["model", "what"]).v

    def fmt(v):
        return f"{v:.2f}" if v < 10 else f"{v:.1f}"

    d["lab"] = [fmt(v) if w == "uncompressed" else f"{fmt(v)}\n{full[(m, q)] / v:.0f}×"
                for m, q, w, v in zip(d.model, d.what, d.who, d.v, strict=True)]
    return (ggplot(d, aes("model", "v", fill="who")) + geom_col(position=position_dodge(0.76), width=0.7)
            + geom_text(aes(label="lab", group="who"), position=position_dodge(0.76), va="bottom", size=5.6, color="#222222",
                        lineheight=0.95)
            + facet_wrap("~what", nrow=1, scales="free_y") + scale_fill_manual(values=[BASE, OURS])
            + scale_y_continuous(expand=(0, 0, top_pad, 0)) + labs(x="", y="size") + THEME)


PANELS = {
    "fig_results_state_a": (rounding_schemes, 5.5, 2.0),
    "fig_results_state_b": (decay_precision, 5.5, 2.1),
    "fig_results_state_c": (deployed_state_size, 4.2, 2.4),
    "fig_results_contexts_a": (checkpoint_tradeoff, 5.5, 3.0),
    "fig_results_contexts_b": (append_recall, 5.5, 2.3),
    "fig_results_decode_a": (prefill_time, 5.5, 2.0),
    "fig_results_decode_b": (decode_ladder, 5.5, 2.5),
    "fig_results_decode_c": (heldout_speedup, 5.5, 3.3),
    "fig_results_memory": (memory_breakdown, 5.5, 2.5),
    "fig_results_compression": (compression, 5.5, 2.4),
}


# ---------------------------------------------------------------- composite panels
def speed_quality(ladder):
    """WikiText perplexity vs. decode tokens/s along the ladder, 1.5B models (1.5b/stack.csv for perplexity)."""
    ppl = {(r["model"], r["config"]): float(r["ppl"]) for r in rows("1.5b/stack.csv")}
    target = {"mlx-lm port": "mlx-lm PR #1021", "+ prompt lookup": "bf16 + kernels", "+ W8 target": "W8 + kernels",
              "+ W4 target, cert. head": "W4 + kernels"}
    short = {"mlx-lm port": "mlx-lm", "+ prompt lookup": "+ spec. decoding", "+ W8 target": "+ W8",
             "+ W4 target, cert. head": "+ W4"}
    raw = {v: k for k, v in MODEL.items()}
    d = pd.DataFrame([dict(model=str(r.model), s=r.step, tps=r.tps, ppl=ppl[(raw[str(r.model)], target[r.step])])
                      for r in ladder.itertuples() if r.step in target])
    d["model"] = pd.Categorical(d.model, ["SISO-1.5B", "MIMO-1.5B"])
    d["lab"] = d.s.map(short)
    d = d.sort_values(["model", "tps"])
    siso, mimo = d[d.model == "SISO-1.5B"], d[d.model == "MIMO-1.5B"]
    spec = "+ prompt lookup"
    return (ggplot(d, aes("tps", "ppl", color="model")) + geom_path(size=0.7) + geom_point(size=1.8)
            + geom_text(siso[siso.s != spec], aes(label="lab"), va="bottom", ha="right", nudge_y=0.02, size=5.6,
                        show_legend=False)
            + geom_text(siso[siso.s == spec], aes(label="lab"), va="top", ha="right", nudge_y=-0.02, nudge_x=-4, size=5.6,
                        show_legend=False)
            + geom_text(mimo[mimo.s != spec], aes(label="lab"), va="top", ha="left", nudge_y=-0.02, nudge_x=3, size=5.6,
                        show_legend=False)
            + geom_text(mimo[mimo.s == spec], aes(label="lab"), va="bottom", ha="right", nudge_y=0.02, nudge_x=-2,
                        size=5.6, show_legend=False)
            + scale_color_manual(values={"SISO-1.5B": OURS, "MIMO-1.5B": OURS_L})
            + scale_x_continuous(limits=(30, 290), breaks=[50, 100, 150, 200, 250])
            + scale_y_continuous(limits=(11.35, 12.1), breaks=[11.4, 11.6, 11.8, 12.0])
            + labs(x="decode (tokens/s)", y="WikiText perplexity") + THEME + GRIDX
            + theme(legend_position=(0.03, 0.98), legend_justification=(0, 1), legend_direction="vertical"))


def prefill_throughput():
    """Prefill tokens/s vs. prompt length, mlx-lm port vs. fused kernels, with the 4k speedup (1.5b/kernels_baseline.csv)."""
    kb = frame("1.5b/kernels_baseline.csv")
    kb = kb[(kb.phase == "prefill") & (kb.batch == "1") & (kb.impl != "op-by-op")].copy()
    kb["L"], kb["tps"] = kb.L.astype(int), kb.tokens_per_s.astype(float)
    kb["impl"] = pd.Categorical(kb.impl.map({"mlx-lm PR #1021": "mlx-lm port", "kernels": "ours (fused kernels)"}),
                                ["mlx-lm port", "ours (fused kernels)"])
    kb = models(kb)
    r = kb[kb.L == 4096].pivot_table(index="model", columns="impl", values="tps", observed=True).reset_index()
    r["lab"] = (r["ours (fused kernels)"] / r["mlx-lm port"]).map(lambda v: f"{v:.0f}×")
    r["y"] = np.sqrt(r["ours (fused kernels)"] * r["mlx-lm port"])
    return (ggplot(kb, aes("L", "tps", color="impl")) + geom_line(size=0.8) + geom_point(size=1.6)
            + geom_text(r, aes(x=4096, y="y", label="lab"), inherit_aes=False, ha="left", nudge_x=0.06, size=6.5,
                        color="#111111", fontweight="bold")
            + facet_wrap("~model", nrow=1) + scale_color_manual(values=[BASE, OURS])
            + scale_x_log10(breaks=[128, 1024, 4096], limits=(100, 9000))
            + scale_y_log10(breaks=[100, 300, 1000, 3000], limits=(80, 4000))
            + labs(x="prompt length (tokens)", y="prefill (tokens/s)") + THEME + GRIDX)


def peak_memory():
    """Peak memory (weights + working memory) per deployment config with reduction vs. mlx-lm, 1.5B models (1.5b/stack.csv)."""
    names = {"mlx-lm PR #1021": "mlx-lm\nport", "bf16 + kernels": "fused\nkernels", "W8 + kernels": "+ W8",
             "W4 + kernels": "+ W4"}
    st = stack_1p5b(names)
    st["cfg"] = pd.Categorical(st.config.map(names), list(names.values()))
    st = st.rename(columns={"working": "working memory"})
    m = models(st.melt(id_vars=["model", "cfg"], value_vars=["weights", "working memory"], var_name="part", value_name="gb"))
    m["part"] = pd.Categorical(m.part, ["working memory", "weights"])
    t = models(st[["model", "cfg", "total"]].copy())
    b0 = {k: float(t[(t.model == k) & (t.cfg == "mlx-lm\nport")].total.iloc[0]) for k in t.model.unique()}
    t["lab"] = [f"{v:.1f}" if c.startswith("mlx") else f"{v:.1f}\n{b0[k] / v:.1f}×"
                for k, c, v in zip(t.model, t.cfg, t.total, strict=True)]
    return (ggplot(m, aes("cfg", "gb", fill="part")) + geom_col(width=0.66)
            + geom_text(t, aes("cfg", "total", label="lab"), inherit_aes=False, va="bottom", nudge_y=0.08, size=5.6,
                        color="#222222", lineheight=0.95)
            + facet_wrap("~model", nrow=1) + scale_fill_manual(values=["#cfd9e4", OURS])
            + scale_y_continuous(limits=(0, 5.6), breaks=[0, 1, 2, 3, 4, 5], expand=(0, 0))
            + labs(x="", y="peak memory (GB)") + THEME + theme(axis_text_x=element_text(size=6.3, lineheight=0.95))
            + guides(fill=guide_legend(reverse=True)))


def decay_bits():
    """KL vs. average state bits, same bits per head vs. decay-aware, 187M models (state_decay_alloc_sr.csv)."""
    a = frame("state_decay_alloc_sr.csv")
    a = a[a.kind.isin(["uniform", "decay"])].copy()
    a["avg_bits"], a["kl"] = a.avg_bits.astype(float), a.kl.astype(float)
    a["kind"] = pd.Categorical(a.kind.map({"uniform": "same bits per head", "decay": "decay-aware (ours)"}),
                               ["same bits per head", "decay-aware (ours)"])
    a = models(a)
    return (ggplot(a, aes("avg_bits", "kl", color="kind")) + geom_line(size=0.8) + geom_point(size=1.5)
            + facet_wrap("~model", nrow=1)
            + scale_y_log10(breaks=[1e-3, 1e-2, 1e-1, 1, 10], labels=["$10^{-3}$", "$10^{-2}$", "$10^{-1}$", "1", "10"])
            + scale_x_continuous(breaks=[4, 6, 8, 10, 12]) + scale_color_manual(values=[BASE_D, OURS])
            + labs(x="average bits per state value", y="KL vs. fp32 state") + THEME + GRIDX)


def codec():
    """Checkpoint size vs. KL per codec on WikiText, with the final codec's size and ratio (state_checkpoint/<model>.csv)."""
    d, final = checkpoint_data({"wiki2048": "WikiText"}, "codec, no decay weight")
    final["lab"] = [f"{mb:.2f} MB\n{r:.0f}×" for mb, r in zip(final.mb, final.ratio, strict=True)]
    return (ggplot(d, aes("mb", "kl", color="fam")) + geom_line(size=0.7) + geom_point(size=1.4)
            + geom_point(final, aes("mb", "kl"), inherit_aes=False, shape="*", size=4.2, color="#111111")
            + geom_text(final, aes("mb", "kl", label="lab"), inherit_aes=False, ha="right", va="top", nudge_x=-0.07,
                        nudge_y=-0.2, size=5.5, color="#111111", lineheight=0.95)
            + facet_wrap("~model", nrow=1)
            + scale_x_log10(breaks=[0.1, 0.3, 1, 3, 10], labels=["0.1", "0.3", "1", "3", "10"], limits=(0.06, 20))
            + scale_y_log10(breaks=[1e-4, 1e-3, 1e-2, 1e-1, 1], labels=["$10^{-4}$", "$10^{-3}$", "$10^{-2}$", "$10^{-1}$", "1"])
            + scale_color_manual(values=[BASE, CTRL, OURS])
            + labs(x="saved state (MB)", y="KL vs. full state") + THEME + GRIDX)


def compose_recall():
    """Recall NLL on earlier documents: full context vs. cached warm/empty segments vs. last doc (compose/<model>.csv)."""
    q = recall_data({"true (run the model)": "full context", "warm segment": "cached, warm preamble (ours)",
                     "blank segment (published composition)": "cached, empty state (prior work)",
                     "last document only": "last doc only"})
    return (ggplot(q, aes("docs", "nll", fill="method")) + geom_col(position=position_dodge(0.84), width=0.8)
            + facet_wrap("~model", nrow=1) + scale_fill_manual(values=[BASE_D, OURS, CTRL, "#d6d6d6"])
            + scale_y_continuous(expand=(0, 0, 0.05, 0))
            + labs(x="documents in the context", y="NLL on earlier documents\n(lower is better)")
            + THEME + guides(fill=guide_legend(nrow=1)))


def resume():
    """Time to resume a context: prefill vs. loading checkpoints vs. appending cached states, 1.5B (compose/<model>.json)."""
    d, lab = [], []
    for m in ("siso-1.5b", "mimo-1.5b"):
        latency = load_json(f"compose/{m}.json")["latency"]
        longest = max(x["tokens"] for x in latency)
        for r in latency:
            n, disk = r["tokens"], r["prefill_ms"] / r["speedup_from_disk"] / 1e3
            d += [dict(model=m, n=n, how="re-read the documents (prefill)", s=r["prefill_ms"] / 1e3),
                  dict(model=m, n=n, how="load compressed checkpoints from disk", s=disk),
                  dict(model=m, n=n, how="append cached states in memory", s=r["append_ms"] / 1e3)]
            if n == longest:
                lab += [dict(model=m, n=n, s=r["append_ms"] / 1e3, t=f"{r['speedup']:.0f}×"),
                        dict(model=m, n=n, s=disk, t=f"{r['speedup_from_disk']:.1f}×")]
    d, lab = models(pd.DataFrame(d)), models(pd.DataFrame(lab))
    d["how"] = pd.Categorical(d.how, ["re-read the documents (prefill)", "load compressed checkpoints from disk",
                                      "append cached states in memory"])
    return (ggplot(d, aes("n", "s", color="how")) + geom_line(size=0.8) + geom_point(size=1.6)
            + geom_text(lab, aes("n", "s", label="t"), inherit_aes=False, ha="left", nudge_x=0.08, size=6, color="#111111",
                        fontweight="bold")
            + facet_wrap("~model", nrow=1) + scale_color_manual(values=[BASE, OURS_L, OURS])
            + scale_x_log10(breaks=[512, 2048, 8192], labels=["512", "2k", "8k"], limits=(400, 16000))
            + scale_y_log10(breaks=[0.001, 0.01, 0.1, 1, 10], labels=["1 ms", "10 ms", "0.1 s", "1 s", "10 s"])
            + labs(x="context length (tokens)", y="time to resume context") + THEME + GRIDX
            + guides(color=guide_legend(ncol=1)) + theme(legend_position="right"))


def make(out, panels_out):
    for name, (build, w, h) in PANELS.items():
        save_panel(build(), panels_out, name, w, h)

    ladder = ladder_data()
    throughput_ladder = ladder_plot(ladder, ["mlx-lm\nport", "fused\nkernels", "+187M\ndrafter", "+exact\nverify",
                                             "+prompt\nlookup", "+W8\ntarget", "+W4,\ncert. head"], "decode (tokens/s)", 6.2)
    assemble([([(throughput_ladder, "a", 5.5)], 2.45),
              ([(speed_quality(ladder), "b", 2.55), (prefill_throughput(), "c", 2.95)], 2.25)],
             out / "fig_results_throughput.pdf")
    assemble([([(compression(top_pad=0.24), "a", 5.5)], 2.3),
              ([(peak_memory(), "b", 2.85), (decay_bits(), "c", 2.65)], 2.35)],
             out / "fig_results_memory_compression.pdf")
    assemble([([(codec(), "a", 5.5)], 2.15), ([(compose_recall(), "b", 5.5)], 2.2), ([(resume(), "c", 5.5)], 2.0)],
             out / "fig_results_contexts.pdf")
