"""Analysis-section figures: two lettered composites and the single panels they are built from."""
import numpy as np
import pandas as pd
from plotnine import (
    aes,
    annotate,
    coord_flip,
    element_blank,
    element_line,
    element_text,
    facet_wrap,
    geom_col,
    geom_hline,
    geom_line,
    geom_linerange,
    geom_point,
    geom_text,
    geom_tile,
    ggplot,
    guide_legend,
    guides,
    labs,
    position_dodge,
    scale_color_manual,
    scale_fill_gradient,
    scale_fill_manual,
    scale_linetype_manual,
    scale_shape_manual,
    scale_x_continuous,
    scale_x_log10,
    scale_y_continuous,
    scale_y_log10,
    scale_y_reverse,
    theme,
)

from .common import (
    BANDWIDTH_GBS,
    BASE_D,
    CTRL,
    GRIDX,
    MODEL,
    OURS,
    OURS_L,
    RESULTS,
    THEME,
    assemble,
    frame,
    load_json,
    models,
    rows,
    save_panel,
)

LARGE = ("siso-1.5b", "mimo-1.5b")


def log10_power_labels(values):
    return [f"$10^{{{int(round(np.log10(x)))}}}$" for x in values]


def bytes_vs_time():
    """ms per token vs. weight bytes read, op-by-op and fused, against the bandwidth floor, 1.5B models (1.5b/stack.csv)."""
    names = {"bf16": "bf16, op-by-op", "bf16 + kernels": "bf16, fused", "W8 + kernels": "W8, fused", "W4 + kernels": "W4, fused"}
    st = frame("1.5b/stack.csv")
    st = st[st.config.isin(names)].copy()
    st["cfg"], st["gb"], st["ms"] = st.config.map(names), st.weights_mb.astype(float) / 1e3, st.ms_per_token.astype(float)
    st["kind"] = ["op-by-op" if c == "bf16" else "fused" for c in st.config]
    st = models(st)
    floor = pd.DataFrame({"gb": np.linspace(0, 3.3, 20)})
    floor["ms"] = floor.gb / (BANDWIDTH_GBS / 1e3)
    return (ggplot(st, aes("gb", "ms")) + geom_line(data=floor, linetype="dashed", color=BASE_D, size=0.5)
            + geom_point(aes(color="kind"), size=2.2) + facet_wrap("~model", nrow=1)
            + geom_text(aes(label="cfg"), ha="right", nudge_x=-0.09, size=6, color="#333333")
            + annotate("text", x=2.35, y=5.0, label="bytes ÷ 273 GB/s", size=6, color=BASE_D)
            + scale_color_manual(values={"op-by-op": BASE_D, "fused": OURS})
            + scale_x_continuous(limits=(0, 3.3)) + scale_y_continuous(limits=(0, 17))
            + labs(x="weights read per token (GB)", y="ms per token")
            + THEME + GRIDX + theme(legend_position="none"))


def decode_breakdown():
    """Decode step time split into SSM core, output head and the rest, op-by-op vs. fused (kernels_breakdown.csv, 1.5b/)."""
    br = pd.concat([frame("kernels_breakdown.csv"), frame("1.5b/kernels_breakdown.csv")])
    br = br[br.part == "decode"].copy()
    for c in ("ssm_core_ms", "lm_head_ms", "without_ssm_core_ms"):
        br[c] = br[c].astype(float)
    br["rest"] = br.without_ssm_core_ms - br.lm_head_ms
    m = br.melt(id_vars=["model", "impl"], value_vars=["ssm_core_ms", "lm_head_ms", "rest"], var_name="part", value_name="ms")
    parts = {"ssm_core_ms": "SSM core", "lm_head_ms": "output head", "rest": "projections, norms, other"}
    m["part"] = pd.Categorical(m.part.map(parts),
                               ["projections, norms, other", "output head", "SSM core"])
    m["impl"] = pd.Categorical(m.impl.map({"op-by-op": "op-by-op", "kernels": "fused"}), ["op-by-op", "fused"])
    m = models(m)
    return (ggplot(m, aes("impl", "ms", fill="part")) + geom_col(width=0.65) + facet_wrap("~model", nrow=1, scales="free_y")
            + scale_fill_manual(values=["#d9d9d9", OURS_L, OURS])
            + labs(x="", y="ms per decode step") + THEME)


def self_draft(keep=tuple(MODEL)):
    """Decode tokens/s with and without self-speculative drafting at bf16 and W4 (stack.csv for 187M, 1.5b/stack.csv for 1.5B)."""
    cfgs = (("bf16 + kernels", "bf16", "no drafter"), ("bf16 + kernels + spec (W4 draft)", "bf16\n+ self-draft", "self-draft"),
            ("W4 + kernels", "W4", "no drafter"), ("W4 + kernels + spec (W3 RTN draft)", "W4\n+ self-draft", "self-draft"))
    d = []
    for m in keep:
        st = {r["config"]: r["ms_per_token"] for r in rows("1.5b/stack.csv" if m in LARGE else "stack.csv") if r["model"] == m}
        for cfg, lab, draft in cfgs:
            if st.get(cfg):
                d.append(dict(model=m, cfg=lab, draft=draft, tps=1000 / float(st[cfg])))
    d = models(pd.DataFrame(d))
    d["cfg"] = pd.Categorical(d.cfg, [c[1] for c in cfgs])
    d["draft"] = pd.Categorical(d.draft, ["no drafter", "self-draft"])
    d["lab"] = d.tps.map(lambda v: f"{v:.0f}")
    return (ggplot(d, aes("cfg", "tps", fill="draft")) + geom_col(width=0.68)
            + geom_text(aes(label="lab"), va="bottom", size=5.8, nudge_y=6, color="#222222")
            + facet_wrap("~model", nrow=1, scales="free_y")
            + scale_fill_manual(values=[OURS, CTRL]) + scale_y_continuous(expand=(0, 0, 0.14, 0))
            + labs(x="", y="decode throughput (tokens/s)")
            + THEME + theme(axis_text_x=element_text(size=6, lineheight=0.95)))


def gain_sensitivity():
    """Per-head KL when only that head is stored at 4 bits vs. its error gain, 187M models (state_decay_sens.csv, siso_sens/)."""
    s = pd.concat([frame("siso_sens/state_decay_sens.csv"), frame("state_decay_sens.csv")])
    s["g"], s["kl"] = s.mean_gain.astype(float), s.kl.astype(float)
    s = models(s)
    lab = pd.DataFrame([dict(model=m, txt=f"Spearman ρ = {g.g.rank().corr(g.kl.rank()):.2f}")
                        for m, g in s.groupby("model", observed=True)])
    lab["model"] = pd.Categorical(lab.model, s.model.cat.categories)
    return (ggplot(s, aes("g", "kl")) + geom_point(color=OURS, alpha=0.6, size=1.1, stroke=0)
            + scale_x_log10() + scale_y_log10(labels=log10_power_labels) + facet_wrap("~model")
            + geom_text(data=lab, mapping=aes(label="txt"), x=s.g.max(), y=s.kl.min() * 1.3, ha="right", size=6.2,
                        inherit_aes=False)
            + labs(x=r"error gain $\bar g_h$", y="KL, only this head at 4 bits")
            + THEME + GRIDX)


def gain_stability():
    """Rank correlation of per-head gain on other corpora with the calibration gain, 1.5B (state_decay_stability_1.5b.csv)."""
    st = frame("state_decay_stability_1.5b.csv")
    st["rho"] = st.spearman_vs_cal.astype(float)
    st = models(st)
    st["corpus"] = pd.Categorical(st.corpus, ["one phrase repeated", "uniform random tokens", "shuffled WikiText tokens",
                                              "Python source code", "WikiText test"])
    return (ggplot(st, aes("corpus", "rho", color="model")) + geom_point(size=2, position=position_dodge(0.4))
            + coord_flip() + scale_y_continuous(limits=(0.95, 1.0)) + scale_color_manual(values=[OURS_L, OURS])
            + labs(x="", y="rank correlation of $\\bar g_h$ with calibration")
            + THEME + theme(panel_grid_major_y=element_blank(), panel_grid_major_x=element_line(color="#e5e5e5", size=0.35)))


def gain_vs_rank(keep=tuple(MODEL)):
    """Per-head rank holding 99% of state energy vs. error gain (state_checkpoint/<model>.json)."""
    d = []
    for m in keep:
        j = load_json(f"state_checkpoint/{m}.json")["rank"]
        d += [dict(model=m, g=a, r=b) for a, b in zip(np.ravel(j["gain"]), np.ravel(j["rank99_per_head"]), strict=True)]
    d = models(pd.DataFrame(d))
    return (ggplot(d, aes("g", "r")) + geom_point(color=OURS, alpha=0.3, size=0.6, stroke=0) + facet_wrap("~model", nrow=1)
            + scale_x_log10(breaks=[1, 10, 100]) + scale_y_log10()
            + labs(x=r"error gain $\bar g_h$", y="rank for 99% of state energy")
            + THEME + GRIDX)


def compose_decay():
    """State surviving a document relative to a 4k-token prefix, vs. how much context precedes it (compose/<model>.json)."""
    d = []
    for m in MODEL:
        for r in load_json(f"compose/{m}.json")["decay"]:
            p = r["prefix"]
            n = 0.12 if p == "blank state" else 1 if p == "BOS" else int(p.split("-")[0])
            d.append(dict(n=n, v=r["survive_ratio_median"], variant=m.split("-")[0].upper(),
                          size="187M" if "187m" in m else "1.5B"))
    d = pd.DataFrame(d)
    d["variant"] = pd.Categorical(d.variant, ["SISO", "MIMO"])
    d["size"] = pd.Categorical(d["size"], ["187M", "1.5B"])
    return (ggplot(d, aes("n", "v", color="size")) + geom_hline(yintercept=1, linetype="dashed", color=BASE_D, size=0.4)
            + facet_wrap("~variant", nrow=1)
            + geom_line(size=0.8) + geom_point(size=1.6)
            + scale_x_log10(breaks=[0.12, 64, 1024, 4096], labels=["empty", "64", "1k", "4k"], limits=(0.08, 6000))
            + scale_color_manual(values={"187M": OURS_L, "1.5B": OURS}) + scale_y_continuous(limits=(0, 1.7))
            + labs(x="context before the document (tokens)", y="state kept across the document\n(relative to 4k-token context)")
            + THEME + GRIDX)


def rank_pruning():
    """KL when removing MIMO rank components together vs. the sum of single removals, MIMO-187M (rank_prune.csv)."""
    r = frame("rank_prune.csv")
    r = r[r.kind == "per-head (masked)"].copy()
    r["f"] = 100 * r.fraction_removed.astype(float)
    m = r.melt(id_vars=["f"], value_vars=["mean_kl", "sum_single_kl_removed"], var_name="k", value_name="kl")
    m["kl"] = m.kl.astype(float)
    m["k"] = pd.Categorical(m.k.map({"mean_kl": "removed together", "sum_single_kl_removed": "sum of single removals"}),
                            ["removed together", "sum of single removals"])
    return (ggplot(m, aes("f", "kl", color="k", linetype="k")) + geom_line(size=0.8) + geom_point(size=1.5)
            + scale_y_log10() + scale_color_manual(values=[CTRL, BASE_D]) + scale_linetype_manual(values=["solid", "dashed"])
            + labs(x="MIMO rank components removed (%)", y="KL vs. full model")
            + THEME + GRIDX + guides(color=guide_legend(ncol=1), linetype=guide_legend(ncol=1)))


def gain_map():
    """Per-head error gain by layer, heads sorted within each layer, all models (state_decay_gain_<model>.npy)."""
    d = []
    for m in MODEL:
        g = np.load(RESULTS / f"state_decay_gain_{m}.npy")
        n_layers, n_heads = g.shape
        for layer in range(n_layers):
            for i, v in enumerate(np.sort(g[layer])[::-1]):
                d.append(dict(model=m, layer=layer + 1, h=(i + 0.5) / n_heads, g=np.log10(v), hw=1 / n_heads))
    d = models(pd.DataFrame(d))
    return (ggplot(d, aes("h", "layer", fill="g")) + geom_tile(aes(width="hw"), height=1)
            + facet_wrap("~model", nrow=1, scales="free_y")
            + scale_fill_gradient(low="#f2f5f9", high="#173a5c", breaks=[0, 1, 2], labels=["1", "10", "100"], name="")
            + scale_x_continuous(breaks=[0, 0.5, 1], labels=["0", "50", "100"], expand=(0, 0))
            + scale_y_reverse(expand=(0, 0), breaks=[1, 6, 12, 18, 24])
            + labs(x="heads in the layer, sorted by gain (%)", y="layer")
            + THEME + theme(legend_position="right", legend_key_height=40, legend_key_width=6, axis_line_x=element_blank(),
                            panel_grid_major_y=element_blank()))


def head_ordering():
    """KL vs. share of heads at int4, int4 heads chosen by gain vs. at random, 187M (state_decay_alloc_classes.csv)."""
    d = []
    for r in rows("state_decay_alloc_classes.csv"):
        kind = r["kind"]
        frac = 0 if kind == "uniform" else int(r["config"].split("% ")[0].split()[-1])
        how = {"uniform": ["gain-ordered (ours)", "random heads"], "classes": ["gain-ordered (ours)"]}.get(kind, ["random heads"])
        d += [dict(model=r["model"], f=frac, kl=float(r["kl"]), how=lab) for lab in how]
    d = models(pd.DataFrame(d))
    return (ggplot(d, aes("f", "kl", color="how")) + geom_line(size=0.8) + geom_point(size=1.6)
            + facet_wrap("~model", nrow=1) + scale_y_log10(breaks=[0.01, 0.1, 1], labels=["0.01", "0.1", "1"])
            + scale_x_continuous(breaks=[0, 25, 40, 50])
            + scale_color_manual(values={"gain-ordered (ours)": OURS, "random heads": CTRL})
            + labs(x="heads stored at int4, rest int8 (%)", y="KL vs. fp32 state")
            + THEME + GRIDX)


def roofline():
    """ms per token vs. GB read per emitted token, labelled with % of peak bandwidth, all models.

    Reads stack.csv, 1.5b/stack.csv and, for speculative decoding, 1.5b/fast{,_mimo}/spec_fast.csv. Bytes per emitted
    token under speculation are estimated as one target pass plus three W8 187M drafter steps on model-drafted rounds,
    divided by the tokens accepted per verify.
    """
    labels = {"bf16 + kernels": "bf16", "W8 + kernels": "W8", "W4 + kernels": "W4", "mlx-lm PR #1021": "mlx-lm"}
    small = pd.read_csv(RESULTS / "stack.csv")
    large = pd.read_csv(RESULTS / "1.5b/stack.csv")
    small = small[small.config.isin(["bf16 + kernels", "W8 + kernels"])]
    large = large[large.config.isin(labels)]
    pts = [dict(model=r.model, lab=labels[r.config], gb=(r.weights_mb + r.state_mb) / 1e3, ms=r.ms_per_token,
                kind="one token per pass") for r in pd.concat([large, small]).itertuples()]
    gb_read = {(p["model"], p["lab"]): p["gb"] for p in pts}
    for m, run in (("siso-1.5b", "fast"), ("mimo-1.5b", "fast_mimo")):
        drafter = gb_read[(m.replace("1.5b", "187m"), "W8")]
        for r in rows(f"1.5b/{run}/spec_fast.csv"):
            if r["set"] == "wikitext" and r["decoder"] == "hybrid W4 + cert":
                n, mr, tpv = float(r["ngram_rounds"]), float(r["model_rounds"]), float(r["tokens_per_verify"])
                gb = (gb_read[(m, "W4")] + mr / (n + mr) * 3 * drafter) / tpv
                pts.append(dict(model=m, lab="W4 + hybrid spec.", gb=gb, ms=float(r["ms_per_token"]),
                                kind="speculative (est. bytes)"))
    d = pd.DataFrame(pts)
    d["eff"] = (d.gb / BANDWIDTH_GBS * 1e3) / d.ms
    d["size"] = np.where(d.model.str.contains("187m"), "187M", "1.5B")
    d["variant"] = pd.Categorical(d.model.str.split("-").str[0].str.upper(), ["SISO", "MIMO"])
    d["txt"] = d.lab + "  " + (100 * d.eff).round().astype(int).astype(str) + "%"
    below = (d.lab == "bf16") & (d["size"] == "1.5B")
    line = pd.DataFrame(dict(gb=np.geomspace(0.17, 4, 20)))
    line["ms"] = line.gb / BANDWIDTH_GBS * 1e3
    return (ggplot(d, aes("gb", "ms")) + geom_line(data=line, color=BASE_D, linetype="dashed", size=0.4)
            + geom_point(aes(color="kind", shape="size"), size=2.2)
            + geom_text(d[~below & (d.gb >= 0.5)], aes(label="txt"), nudge_y=0.075, nudge_x=-0.02, ha="right", size=5.6,
                        color="#333333")
            + geom_text(d[~below & (d.gb < 0.5)], aes(label="txt"), nudge_x=0.05, ha="left", size=5.6, color="#333333")
            + geom_text(d[below], aes(label="txt"), nudge_y=-0.075, nudge_x=-0.02, ha="right", size=5.6, color="#333333")
            + facet_wrap("~variant", nrow=1)
            + annotate("text", x=1.25, y=2.05, label="273 GB/s floor", size=5.8, color=BASE_D, angle=22)
            + scale_x_log10(breaks=[0.2, 0.5, 1, 2, 3], labels=["0.2", "0.5", "1", "2", "3"])
            + scale_y_log10(breaks=[1, 2, 5, 10, 20], limits=(0.6, 22))
            + scale_color_manual(values={"one token per pass": OURS, "speculative (est. bytes)": CTRL})
            + scale_shape_manual(values={"187M": "o", "1.5B": "s"})
            + labs(x="GB read from memory per emitted token", y="ms per token")
            + THEME + GRIDX)


def batch_speedup():
    """Measured int8-vs-fp32-state decode speedup vs. batch size, against a pure bytes model, 1.5B.

    Reads state_decay_throughput_1.5b.csv; the bytes model uses SISO-1.5B bf16 weights (1.5b/stack.csv) and its
    per-sequence fp32 and int8 state sizes (state_decay_kernel_1.5b_siso.csv).
    """
    t = pd.read_csv(RESULTS / "state_decay_throughput_1.5b.csv")
    d = []
    for (m, b), g in t.groupby(["model", "batch"]):
        base = g[g.config == "fp32 state, fused kernel"].ms_per_step.iloc[0]
        q = g[g.config == "int8"].ms_per_step.iloc[0]
        d.append(dict(b=b, s=base / q, who=f"{MODEL[m]}, measured", how="measured"))
    weights = next(float(r["weights_mb"]) for r in rows("1.5b/stack.csv")
                   if r["model"] == "siso-1.5b" and r["config"] == "bf16 + kernels") / 1e3
    int8 = next(r for r in rows("state_decay_kernel_1.5b_siso.csv") if r["config"] == "int8" and r["rounding"] == "stochastic")
    fp32_state, int8_state = float(int8["fp32_state_mb_per_seq"]) / 1e3, float(int8["state_mb_per_seq"]) / 1e3
    bytes_model = "if decode were purely bytes-bound"
    for b in (1, 4, 8, 16, 24, 32, 48, 64):
        d.append(dict(b=b, s=(weights + b * fp32_state) / (weights + b * int8_state), who=bytes_model, how="bytes model"))
    d = pd.DataFrame(d)
    ticks = [1, 16, 32, 48, 64]
    tick_labels = [f"{b}\n({100 * b * fp32_state / (weights + b * fp32_state):.0f}%)" for b in ticks]
    measured = d[d.how == "measured"]
    return (ggplot(d, aes("b", "s", color="who")) + geom_hline(yintercept=1, color="#333333", size=0.4)
            + geom_line(d[d.how == "bytes model"], linetype="dashed", size=0.6)
            + geom_line(measured, size=0.8) + geom_point(measured, size=1.8)
            + scale_color_manual(values={bytes_model: BASE_D, "SISO-1.5B, measured": OURS, "MIMO-1.5B, measured": OURS_L})
            + scale_x_continuous(breaks=ticks, labels=tick_labels)
            + scale_y_continuous(limits=(0.98, 1.5))
            + guides(color=guide_legend(ncol=1))
            + labs(x="concurrent sequences (state share of bytes)", y="decode speedup, int8 vs fp32 state")
            + THEME + GRIDX + theme(legend_position="right"))


def activation_quant():
    """KL of W4 RTN / GPTQ / GPTQ+Hadamard models with bf16, 8-bit and 4-bit activations, 187M (deploy_table.csv)."""
    methods = {"W4 RTN, vocab bf16": "RTN", "W4 GPTQ, vocab bf16": "GPTQ",
               "W4 GPTQ + residual Hadamard, vocab bf16": "GPTQ +\nHadamard"}
    acts = {"weight-only": "bf16 activations", "A8in": "8-bit inputs", "A4in": "4-bit inputs"}
    d = []
    for r in rows("deploy_table.csv"):
        c, a = r["config"].split(" | ")
        if c in methods:
            d.append(dict(model=r["model"], w=methods[c], a=acts[a], kl=float(r["mean_kl"])))
    d = models(pd.DataFrame(d))
    d["w"] = pd.Categorical(d.w, list(methods.values()))
    d["a"] = pd.Categorical(d.a, list(acts.values()))
    return (ggplot(d, aes("w", "kl", color="a"))
            + geom_linerange(aes(ymin=0.02, ymax="kl"), position=position_dodge(0.6), size=0.9)
            + geom_point(position=position_dodge(0.6), size=2)
            + facet_wrap("~model", nrow=1) + scale_y_log10(breaks=[0.03, 0.1, 0.3, 1, 3], labels=["0.03", "0.1", "0.3", "1", "3"])
            + scale_color_manual(values=[OURS_L, OURS, CTRL])
            + labs(x="4-bit weight method", y="KL vs. bf16 model")
            + THEME)


def rank_per_layer():
    """KL from dropping one MIMO rank per layer vs. the all-W4 model, MIMO-187M (rank_contrib_layer.csv, deploy_table.csv)."""
    r = pd.read_csv(RESULTS / "rank_contrib_layer.csv")
    g = r.groupby("layer").kl.agg(["min", "max"]).reset_index()
    g["L"] = g.layer + 1
    w4 = next(float(x["mean_kl"]) for x in rows("deploy_table.csv")
              if x["model"] == "mimo-187m" and x["config"] == "W4 GPTQ + residual Hadamard, vocab W8 | weight-only")
    return (ggplot(g) + geom_hline(yintercept=w4, linetype="dashed", color=BASE_D, size=0.4)
            + annotate("text", x=12.4, y=w4 * 0.8, label="all weights at W4", ha="right", va="top", size=5.8, color=BASE_D)
            + geom_linerange(aes("L", ymin="min", ymax="max"), color=OURS_L, size=1.6)
            + geom_point(aes("L", "min"), color=CTRL, size=1.8) + geom_point(aes("L", "max"), color=OURS, size=1.4)
            + scale_x_continuous(breaks=range(1, 13)) + scale_y_log10(breaks=[0.03, 0.1, 0.3], labels=["0.03", "0.1", "0.3"])
            + labs(x="layer", y="KL, one rank removed in the layer")
            + THEME + GRIDX)


PANELS = {
    "fig_analysis_bytes_a": (bytes_vs_time, 5.5, 2.0),
    "fig_analysis_bytes_b": (decode_breakdown, 5.5, 2.2),
    "fig_analysis_compete": (self_draft, 5.5, 2.4),
    "fig_analysis_decay_a": (gain_sensitivity, 4.2, 2.2),
    "fig_analysis_decay_b": (gain_stability, 3.2, 2.2),
    "fig_analysis_decay_c": (gain_vs_rank, 5.5, 2.0),
    "fig_analysis_compose_decay": (compose_decay, 5.5, 2.3),
    "fig_analysis_rank": (rank_pruning, 3.2, 2.3),
    "fig_analysis_gainmap": (gain_map, 5.5, 2.3),
    "fig_analysis_ordering": (head_ordering, 3.8, 2.3),
    "fig_analysis_roofline": (roofline, 5.5, 2.7),
    "fig_analysis_batch": (batch_speedup, 4.6, 2.3),
    "fig_analysis_actquant": (activation_quant, 4.2, 2.3),
    "fig_analysis_rankcontrib": (rank_per_layer, 3.6, 2.3),
}


def make(out, panels_out):
    for name, (build, w, h) in PANELS.items():
        save_panel(build(), panels_out, name, w, h)

    compose = compose_decay() + labs(y="state kept across a document\n(relative to 4k-token context)")
    assemble([([(gain_map(), "a", 5.5)], 2.15),
              ([(gain_sensitivity(), "b", 2.75), (head_ordering(), "c", 2.75)], 2.3),
              ([(gain_vs_rank(keep=LARGE), "d", 2.35), (compose, "e", 3.15)], 2.3)],
             out / "fig_analysis_decay.pdf")
    batch = batch_speedup() + theme(legend_position="top") + guides(color=guide_legend(ncol=1))
    assemble([([(roofline(), "a", 5.5)], 2.6),
              ([(batch, "b", 2.6), (self_draft(keep=LARGE), "c", 2.9)], 2.45),
              ([(activation_quant(), "d", 3.1), (rank_pruning(), "e", 2.4)], 2.3)],
             out / "fig_analysis_decode_negative.pdf")
