"""New Analysis figures. python analysis_v2.py <bundle dir> <out dir>"""
exec(open(__file__.replace("analysis_v2.py", "plots.py")).read().split("# =============================================================== RESULTS")[0])
P = B / "poster"
BW = 273.0  # GB/s, M4 Pro peak


def fig_gainmap():
    d = []
    for m in MODEL:
        g = np.load(R / f"state_decay_gain_{m}.npy")
        for l in range(g.shape[0]):
            for i, v in enumerate(np.sort(g[l])[::-1]):
                d.append(dict(model=m, layer=l + 1, h=(i + 0.5) / g.shape[1], g=np.log10(v), L=g.shape[0]))
    d = models(pd.DataFrame(d))
    d["depth"] = (d.layer - 0.5) / d.L
    d["hw"] = 1 / d.groupby("model", observed=True).h.transform("count") * d.L
    p = (ggplot(d, aes("h", "layer", fill="g")) + geom_tile(aes(width="hw"), height=1)
         + facet_wrap("~model", nrow=1, scales="free_y")
         + scale_fill_gradient(low="#f2f5f9", high="#173a5c", breaks=[0, 1, 2], labels=["1", "10", "100"], name="")
         + scale_x_continuous(breaks=[0, 0.5, 1], labels=["0", "50", "100"], expand=(0, 0))
         + scale_y_reverse(expand=(0, 0), breaks=[1, 6, 12, 18, 24])
         + labs(x="heads in the layer, sorted by gain (%)", y="layer", title=r"Where the long-memory heads are (error gain $\bar g_h$)")
         + THEME + theme(legend_position="right", legend_key_height=40, legend_key_width=6, axis_line_x=element_blank(),
                         panel_grid_major_y=element_blank()))
    save(p, "fig_analysis_gainmap", h=2.3)


def fig_ordering():
    d = []
    for r in rows(R / "state_decay_alloc_classes.csv"):
        kind = r["kind"]
        frac = 0 if kind == "uniform" else int(r["config"].split("% ")[0].split()[-1])
        for lab in (["gain-ordered (ours)", "random heads"] if kind == "uniform" else
                    ["gain-ordered (ours)"] if kind == "classes" else ["random heads"]):
            d.append(dict(model=r["model"], f=frac, kl=float(r["kl"]), how=lab))
    d = models(pd.DataFrame(d))
    d["model"] = pd.Categorical(d.model.astype(str), ["SISO-187M", "MIMO-187M"])
    p = (ggplot(d, aes("f", "kl", color="how")) + geom_line(size=0.8) + geom_point(size=1.6)
         + facet_wrap("~model", nrow=1) + scale_y_log10(breaks=[0.01, 0.1, 1], labels=["0.01", "0.1", "1"])
         + scale_x_continuous(breaks=[0, 25, 40, 50])
         + scale_color_manual(values={"gain-ordered (ours)": OURS, "random heads": CTRL})
         + labs(x="heads stored at int4, rest int8 (%)", y="KL vs. fp32 state", title="Same bits, different heads")
         + THEME + GRIDX)
    save(p, "fig_analysis_ordering", w=3.8, h=2.3)


def fig_roofline():
    st = pd.read_csv(P / "stack_1.5b.csv")
    pts = []
    def add(model, lab, gb, ms, kind):
        pts.append(dict(model=model, lab=lab, gb=gb, ms=ms, kind=kind))
    for _, r in st.iterrows():
        gb = (r.weights_mb + r.state_mb) / 1e3
        lab = {"bf16 + kernels": "bf16", "W8 + kernels": "W8", "W4 + kernels": "W4", "mlx-lm PR #1021": "mlx-lm"}.get(r.config)
        if lab:
            add(r.model, lab, gb, r.ms_per_token, "one token per pass")
    s187 = {"siso": [(0.3739 + 0.0097, 2.047, "bf16"), (0.1988 + 0.0097, 1.287, "W8")],
            "mimo": [(0.3757 + 0.0101, 2.083, "bf16"), (0.2006 + 0.0101, 1.330, "W8")]}
    for v, L in s187.items():
        for gb, ms, lab in L:
            add(f"{v}-187m", lab, gb, ms, "one token per pass")
    # speculation: GB read per emitted token (estimate: one target pass + k=3 drafter steps on model rounds)
    tgt = {m: (st[(st.model == m) & (st.config == "W4 + kernels")].iloc[0]) for m in ("siso-1.5b", "mimo-1.5b")}
    draft = {"siso-1.5b": 0.2085, "mimo-1.5b": 0.2107}
    for m, d in (("siso-1.5b", "fast_v4"), ("mimo-1.5b", "fast_v4_mimo")):
        for r in rows(R / f"1.5b/{d}/spec_fast.csv"):
            if r["set"] == "wikitext" and r["decoder"] == "hybrid W4 + cert":
                n, mr, tpv = float(r["ngram_rounds"]), float(r["model_rounds"]), float(r["tokens_per_verify"])
                gb = ((tgt[m].weights_mb + tgt[m].state_mb) / 1e3 + mr / (n + mr) * 3 * draft[m]) / tpv
                add(m, "W4 + hybrid spec.", gb, float(r["ms_per_token"]), "speculative (est. bytes)")
    d = pd.DataFrame(pts)
    d["eff"] = (d.gb / BW * 1e3) / d.ms
    d["size"] = np.where(d.model.str.contains("187m"), "187M", "1.5B")
    d["variant"] = pd.Categorical(d.model.str.split("-").str[0].str.upper(), ["SISO", "MIMO"])
    d["txt"] = d.lab + "  " + (100 * d.eff).round().astype(int).astype(str) + "%"
    d["ny"] = np.where(d.lab == "mlx-lm", 0.09, np.where((d.lab == "bf16") & (d["size"] == "1.5B"), -0.09, 0.07))
    line = pd.DataFrame(dict(gb=np.geomspace(0.17, 4, 20)))
    line["ms"] = line.gb / BW * 1e3
    p = (ggplot(d, aes("gb", "ms")) + geom_line(data=line, color=BASE_D, linetype="dashed", size=0.4)
         + geom_point(aes(color="kind", shape="size"), size=2.2)
         + geom_text(d[(d.ny > 0) & (d.gb >= 0.5)], aes(label="txt"), nudge_y=0.075, nudge_x=-0.02, ha="right", size=5.6, color="#333333")
         + geom_text(d[(d.ny > 0) & (d.gb < 0.5)], aes(label="txt"), nudge_x=0.05, ha="left", size=5.6, color="#333333")
         + geom_text(d[d.ny < 0], aes(label="txt"), nudge_y=-0.075, nudge_x=-0.02, ha="right", size=5.6, color="#333333")
         + facet_wrap("~variant", nrow=1)
         + annotate("text", x=1.25, y=2.05, label="273 GB/s floor", size=5.8, color=BASE_D, angle=22)
         + scale_x_log10(breaks=[0.2, 0.5, 1, 2, 3], labels=["0.2", "0.5", "1", "2", "3"])
         + scale_y_log10(breaks=[1, 2, 5, 10, 20], limits=(0.6, 22))
         + scale_color_manual(values={"one token per pass": OURS, "speculative (est. bytes)": CTRL})
         + scale_shape_manual(values={"187M": "o", "1.5B": "s"})
         + labs(x="GB read from memory per emitted token", y="ms per token",
                title="Decode time follows bytes read (labels: % of peak bandwidth achieved)")
         + THEME + GRIDX)
    save(p, "fig_analysis_roofline", h=2.7)


def fig_batch():
    t = pd.read_csv(R / "state_decay_throughput_1.5b.csv")
    d = []
    for (m, b), g in t.groupby(["model", "batch"]):
        base = g[g.config == "fp32 state, fused kernel"].ms_per_step.iloc[0]
        q = g[g.config == "int8"].ms_per_step.iloc[0]
        d.append(dict(model=m, b=b, s=base / q, how="measured"))
    W = 2.99
    for b in (1, 4, 8, 16, 24, 32, 48, 64):
        d.append(dict(model="pred", b=b, s=(W + b * 0.0503) / (W + b * 0.0130), how="bytes model"))
    d = pd.DataFrame(d)
    d["who"] = np.where(d.how == "bytes model", "if decode were purely bytes-bound", d.model.map(MODEL) + ", measured")
    share = pd.DataFrame(dict(b=[1, 16, 32, 64]))
    share["y"] = 0.985
    share["txt"] = (100 * share.b * 0.0503 / (W + share.b * 0.0503)).round().astype(int).astype(str) + "%"
    p = (ggplot(d, aes("b", "s", color="who")) + geom_hline(yintercept=1, color="#333333", size=0.4)
         + geom_line(d[d.how == "bytes model"], linetype="dashed", size=0.6)
         + geom_line(d[d.how != "bytes model"], size=0.8) + geom_point(d[d.how != "bytes model"], size=1.8)
         + scale_color_manual(values={"if decode were purely bytes-bound": BASE_D, "SISO-1.5B, measured": OURS,
                                      "MIMO-1.5B, measured": OURS_L})
         + scale_x_continuous(breaks=[1, 16, 32, 48, 64], labels=["1\n(2%)", "16\n(21%)", "32\n(35%)", "48\n(45%)", "64\n(52%)"])
         + scale_y_continuous(limits=(0.98, 1.5))
         + guides(color=guide_legend(ncol=1))
         + labs(x="concurrent sequences (state share of bytes)", y="decode speedup, int8 vs fp32 state",
                title="State compression pays in speed only with many sequences")
         + THEME + GRIDX + theme(legend_position="right"))
    save(p, "fig_analysis_batch", w=4.6, h=2.3)


def fig_actquant():
    d = []
    for r in rows(R / "deploy_table.csv"):
        c, acts = r["config"].split(" | ")
        if c not in ("W4 RTN, vocab bf16", "W4 GPTQ, vocab bf16", "W4 GPTQ + residual Hadamard, vocab bf16"):
            continue
        d.append(dict(model=r["model"], w={"W4 RTN, vocab bf16": "RTN", "W4 GPTQ, vocab bf16": "GPTQ",
                                            "W4 GPTQ + residual Hadamard, vocab bf16": "GPTQ +\nHadamard"}[c],
                      a={"weight-only": "bf16 activations", "A8in": "8-bit inputs", "A4in": "4-bit inputs"}[acts],
                      kl=float(r["mean_kl"])))
    d = models(pd.DataFrame(d))
    d["w"] = pd.Categorical(d.w, ["RTN", "GPTQ", "GPTQ +\nHadamard"])
    d["a"] = pd.Categorical(d.a, ["bf16 activations", "8-bit inputs", "4-bit inputs"])
    p = (ggplot(d, aes("w", "kl", color="a"))
         + geom_linerange(aes(ymin=0.02, ymax="kl"), position=position_dodge(0.6), size=0.9)
         + geom_point(position=position_dodge(0.6), size=2)
         + facet_wrap("~model", nrow=1) + scale_y_log10(breaks=[0.03, 0.1, 0.3, 1, 3], labels=["0.03", "0.1", "0.3", "1", "3"])
         + scale_color_manual(values=[OURS_L, OURS, CTRL])
         + labs(x="4-bit weight method", y="KL vs. bf16 model", title="4-bit activations fail even with rotation")
         + THEME)
    save(p, "fig_analysis_actquant", w=4.2, h=2.3)


def fig_rankcontrib():
    r = pd.read_csv(R / "rank_contrib_layer.csv")
    g = r.groupby("layer").kl.agg(["min", "max"]).reset_index()
    g["L"] = g.layer + 1
    w4 = [float(x["mean_kl"]) for x in rows(R / "deploy_table.csv")
          if x["model"] == "mimo-187m" and x["config"] == "W4 GPTQ + residual Hadamard, vocab W8 | weight-only"][0]
    p = (ggplot(g) + geom_hline(yintercept=w4, linetype="dashed", color=BASE_D, size=0.4)
         + annotate("text", x=12.4, y=w4 * 0.8, label="all weights at W4", ha="right", va="top", size=5.8, color=BASE_D)
         + geom_linerange(aes("L", ymin="min", ymax="max"), color=OURS_L, size=1.6)
         + geom_point(aes("L", "min"), color=CTRL, size=1.8) + geom_point(aes("L", "max"), color=OURS, size=1.4)
         + scale_x_continuous(breaks=range(1, 13)) + scale_y_log10(breaks=[0.03, 0.1, 0.3], labels=["0.03", "0.1", "0.3"])
         + labs(x="layer", y="KL, one rank removed in the layer",
                title="Dropping one rank in one layer vs. W4 everywhere")
         + THEME + GRIDX)
    save(p, "fig_analysis_rankcontrib", w=3.6, h=2.3)


fig_gainmap(); fig_ordering(); fig_roofline(); fig_batch(); fig_actquant(); fig_rankcontrib()
print("ok")
