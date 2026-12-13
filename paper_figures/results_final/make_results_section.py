"""Results section: three composite figures. python results_v3.py <bundle dir> <out dir>"""
exec(open(__file__.replace("results_v3.py", "plots.py")).read().split("# =============================================================== RESULTS")[0])
import tempfile
from pypdf import PdfReader, PdfWriter, PageObject, Transformation

TMP = Path(tempfile.mkdtemp())
TAG = theme(plot_title=element_text(weight="bold", size=9.5, ha="left", color="#111111", margin={"b": 2}))
PT = 72


def align_floor_labels(fig):
    """Rotate any 'GB/s floor' label to the on-screen angle of the line ms = GB / 273 and seat it just below the line."""
    fig.canvas.draw()
    px = fig.dpi / 72
    for ax in fig.axes:
        for t in ax.texts:
            if "GB/s floor" not in t.get_text():
                continue
            L = lambda x: (np.log10(x), np.log10(x / 0.273))   # plotnine hands log10-transformed data to matplotlib
            x0, x1 = 1.3, 2.2
            p0, p1 = ax.transData.transform([L(x0), L(x1)])
            ang = np.arctan2(p1[1] - p0[1], p1[0] - p0[0])
            mid = ax.transData.transform([L(np.sqrt(x0 * x1))])[0]
            off = 9 * px * np.array([np.sin(ang), -np.cos(ang)])       # 7 pt toward the lower-right side of the line
            pos = ax.transAxes.inverted().transform([mid + off])[0]
            t.set_transform(ax.transAxes)
            t.set_position(pos)
            t.set_rotation(np.degrees(ang))
            t.set_rotation_mode("anchor")
            t.set_ha("center")
            t.set_va("center")


def place_tag(fig, tag):
    """Put the panel letter at the top-left corner of the panel's drawn content (y-axis title, strips, legend)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    from matplotlib.transforms import Bbox
    boxes = [ax.get_tightbbox(r) for ax in fig.axes]
    boxes += [t.get_window_extent(r) for t in fig.texts if t.get_text().strip()]
    boxes += [a.get_window_extent(r) for a in fig.artists if a.get_visible()]
    bb = Bbox.union([b for b in boxes if b is not None and b.width > 0])
    W, H = fig.get_size_inches() * fig.dpi
    x, y = bb.x0 / W, bb.y1 / H
    fig.text(x, min(y + 0.012, 0.999), tag, ha="left", va="bottom" if y < 0.94 else "top",
             fontsize=10, fontweight="bold", family="Lato", color="#111111")


def render(p, tag, w, h):
    f = TMP / f"{tag}_{w}_{h}.pdf"
    fig = (p + theme(figure_size=(w, h), plot_margin_left=0.02, plot_margin_top=0.075)).draw()
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    FigureCanvasAgg(fig)
    align_floor_labels(fig)
    place_tag(fig, tag)
    fig.savefig(f)
    return f


def assemble(rows_, name, W=5.5):
    """rows_: list of rows; each row a list of (ggplot, tag, width); row height = h"""
    H = sum(h for _, h in rows_)
    page = PageObject.create_blank_page(width=W * PT, height=H * PT)
    y = H
    for items, h in rows_:
        y -= h
        x = 0
        for p, tag, w in items:
            src = PdfReader(render(p, tag, w, h)).pages[0]
            page.merge_transformed_page(src, Transformation().translate(x * PT, y * PT))
            x += w
    wr = PdfWriter()
    wr.add_page(page)
    with open(OUT / f"{name}.pdf", "wb") as fh:
        wr.write(fh)


# ------------------------------------------------------------------ Figure 1: throughput
def ladder():
    h = pd.DataFrame(rows(R / "1.5b/hybrid/spec_hybrid.csv"))
    mlx = {r["model"]: float(r["ms"]) for r in rows(R / "1.5b/kernels_baseline.csv")
           if r["impl"] == "mlx-lm PR #1021" and r["phase"] == "decode pipelined" and r["batch"] == "1"}
    names = {"greedy (fused kernels)": "fused kernels", "187m draft (chunked verify)": "+ 187M drafter",
             "+ multistep verify": "+ exact verify", "+ n-gram lookup": "+ prompt lookup", "+ W8 target": "+ W8 target"}
    L = [dict(model=m, step="mlx-lm port", ms=mlx[m]) for m in mlx]
    L += [dict(model=r["model"], step=names[r["config"]], ms=float(r["ms_per_token"])) for _, r in h.iterrows()]
    for m, d in (("siso-1.5b", "fast_v4"), ("mimo-1.5b", "fast_v4_mimo")):
        fv = {r["decoder"]: float(r["ms_per_token"]) for r in rows(R / f"1.5b/{d}/spec_fast.csv") if r["set"] == "wikitext"}
        L.append(dict(model=m, step="+ W4 target, cert. head", ms=fv["hybrid W4 + cert"]))
    L = models(pd.DataFrame(L))
    order = ["mlx-lm port", "fused kernels", "+ 187M drafter", "+ exact verify", "+ prompt lookup", "+ W8 target",
             "+ W4 target, cert. head"]
    wrap = dict(zip(order, ["mlx-lm\nport", "fused\nkernels", "+187M\ndrafter", "+exact\nverify", "+prompt\nlookup",
                            "+W8\ntarget", "+W4,\ncert. head"]))
    L["tps"] = 1000 / L.ms
    base = {m: float(L[(L.model == m) & (L.step == "mlx-lm port")].tps.iloc[0]) for m in L.model.unique()}
    L["lab"] = [f"{t:.0f}\n{t / base[m]:.1f}×" for m, t in zip(L.model, L.tps)]
    L["kind"] = ["baseline" if s in ("mlx-lm port", "fused kernels") else "ours" for s in L.step]
    L["step"] = pd.Categorical(L.step.map(wrap), [wrap[o] for o in order])
    return L, (ggplot(L, aes("step", "tps", fill="kind")) + geom_col(width=0.68)
               + geom_text(aes(label="lab"), va="bottom", nudge_y=4, size=5.8, color="#222222", lineheight=0.95)
               + facet_wrap("~model", nrow=1) + scale_fill_manual(values=[BASE, OURS])
               + scale_y_continuous(limits=(0, 330), breaks=[0, 100, 200, 300], expand=(0, 0))
               + labs(x="", y="decode (tokens/s)")
               + THEME + theme(legend_position="none", axis_text_x=element_text(size=6.2, lineheight=0.95)))


def speed_quality(L):
    st = pd.DataFrame(rows(B / "poster/stack_1.5b.csv"))
    ppl = {(r.model, r.config): float(r.ppl) for r in st.itertuples()}
    tgt = {"mlx-lm port": "mlx-lm PR #1021", "fused kernels": "bf16 + kernels", "+ prompt lookup": "bf16 + kernels",
           "+ W8 target": "W8 + kernels", "+ W4 target, cert. head": "W4 + kernels"}
    inv = {k: v for k, v in zip(L.step.cat.categories, ["mlx-lm port", "fused kernels", "+ 187M drafter", "+ exact verify",
                                                         "+ prompt lookup", "+ W8 target", "+ W4 target, cert. head"])}
    d = []
    for r in L.itertuples():
        s = inv[r.step]
        if s in tgt:
            raw = {"SISO-1.5B": "siso-1.5b", "MIMO-1.5B": "mimo-1.5b"}[str(r.model)]
            d.append(dict(model=str(r.model), s=s, tps=r.tps, ppl=ppl[(raw, tgt[s])]))
    d = pd.DataFrame(d)
    d["model"] = pd.Categorical(d.model, ["SISO-1.5B", "MIMO-1.5B"])
    d = d[d.s != "fused kernels"].copy()
    short = {"mlx-lm port": "mlx-lm", "+ prompt lookup": "+ spec. decoding", "+ W8 target": "+ W8",
             "+ W4 target, cert. head": "+ W4"}
    d["lab"] = d.s.map(short)
    d = d.sort_values(["model", "tps"])
    up = d[d.model == "SISO-1.5B"]
    up_l, up_r = up[up.s.isin(["+ prompt lookup"])], up[~up.s.isin(["+ prompt lookup"])]
    lo = d[d.model == "MIMO-1.5B"]
    return (ggplot(d, aes("tps", "ppl", color="model")) + geom_path(size=0.7) + geom_point(size=1.8)
            + geom_text(up_r, aes(label="lab"), va="bottom", ha="right", nudge_y=0.02, size=5.6, show_legend=False)
            + geom_text(up_l, aes(label="lab"), va="top", ha="right", nudge_y=-0.02, nudge_x=-4, size=5.6, show_legend=False)
            + geom_text(lo[lo.s != "+ prompt lookup"], aes(label="lab"), va="top", ha="left", nudge_y=-0.02, nudge_x=3, size=5.6,
                        show_legend=False)
            + geom_text(lo[lo.s == "+ prompt lookup"], aes(label="lab"), va="bottom", ha="right", nudge_y=0.02, nudge_x=-2,
                        size=5.6, show_legend=False)
            + scale_color_manual(values={"SISO-1.5B": OURS, "MIMO-1.5B": OURS_L})
            + scale_x_continuous(limits=(30, 290), breaks=[50, 100, 150, 200, 250])
            + scale_y_continuous(limits=(11.35, 12.1), breaks=[11.4, 11.6, 11.8, 12.0])
            + labs(x="decode (tokens/s)", y="WikiText perplexity") + THEME + GRIDX
            + theme(legend_position=(0.03, 0.98), legend_justification=(0, 1), legend_direction="vertical"))


def prefill():
    kb = pd.DataFrame(rows(R / "1.5b/kernels_baseline.csv"))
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
            + scale_x_log10(breaks=[128, 1024, 4096], limits=(100, 9000)) + scale_y_log10(breaks=[100, 300, 1000, 3000],
                                                                                        limits=(80, 4000))
            + labs(x="prompt length (tokens)", y="prefill (tokens/s)") + THEME + GRIDX)


L, pa = ladder()
assemble([([(pa, "a", 5.5)], 2.45), ([(speed_quality(L), "b", 2.55), (prefill(), "c", 2.95)], 2.25)], "fig_results_throughput")


# ------------------------------------------------------------------ Figure 2: memory and compression
def compression():
    st = pd.DataFrame(rows(B / "poster/stack_1.5b.csv"))
    d = []
    for m in ("siso-1.5b", "mimo-1.5b"):
        w = {r.config: float(r.weights_mb) for r in st[st.model == m].itertuples()}
        d += [dict(model=m, what="weights (GB)", who="uncompressed", v=w["bf16 + kernels"] / 1e3),
              dict(model=m, what="weights (GB)", who="ours", v=w["W4 + kernels"] / 1e3)]
        kv = {r["config"]: r for r in rows(R / f"state_decay_kernel_1.5b_{m.split('-')[0]}.csv") if r["rounding"] == "stochastic"}
        d += [dict(model=m, what="live decoding state (MB)", who="uncompressed", v=float(kv["int8"]["fp32_state_mb_per_seq"])),
              dict(model=m, what="live decoding state (MB)", who="ours", v=float(kv["int8 + int4 fastest 40%"]["state_mb_per_seq"]))]
        c = [r for r in rows(R / f"state_checkpoint/{m}.csv") if r["scenario"] == "wiki2048"
             and r["method"] == "transform (ours), theta=0.003, aux 4b"][0]
        d += [dict(model=m, what="saved context checkpoint (MB)", who="uncompressed", v=float(c["MB"]) * float(c["ratio"])),
              dict(model=m, what="saved context checkpoint (MB)", who="ours", v=float(c["MB"]))]
    d = models(pd.DataFrame(d))
    d["what"] = pd.Categorical(d.what, ["weights (GB)", "live decoding state (MB)", "saved context checkpoint (MB)"])
    d["who"] = pd.Categorical(d.who, ["uncompressed", "ours"])
    u = d[d.who == "uncompressed"].set_index(["model", "what"]).v
    fmt = lambda v: f"{v:.2f}" if v < 10 else f"{v:.1f}"
    d["lab"] = [fmt(v) if w == "uncompressed" else f"{fmt(v)}\n{u[(m, q)] / v:.0f}×" for m, q, w, v in zip(d.model, d.what, d.who, d.v)]
    return (ggplot(d, aes("model", "v", fill="who")) + geom_col(position=position_dodge(0.76), width=0.7)
            + geom_text(aes(label="lab", group="who"), position=position_dodge(0.76), va="bottom", size=5.6, color="#222222",
                        lineheight=0.95)
            + facet_wrap("~what", nrow=1, scales="free_y") + scale_fill_manual(values=[BASE, OURS])
            + scale_y_continuous(expand=(0, 0, 0.24, 0)) + labs(x="", y="size") + THEME)


def peak_memory():
    st = pd.DataFrame(rows(B / "poster/stack_1.5b.csv"))
    keep = {"mlx-lm PR #1021": "mlx-lm\nport", "bf16 + kernels": "fused\nkernels", "W8 + kernels": "+ W8", "W4 + kernels": "+ W4"}
    st = st[st.config.isin(keep)].copy()
    st["cfg"] = pd.Categorical(st.config.map(keep), list(keep.values()))
    st["weights"] = st.weights_mb.astype(float) / 1e3
    st["working memory"] = (st.footprint_mb.astype(float) - st.weights_mb.astype(float)) / 1e3
    st["total"] = st.footprint_mb.astype(float) / 1e3
    m = models(st.melt(id_vars=["model", "cfg"], value_vars=["weights", "working memory"], var_name="part", value_name="gb"))
    m["part"] = pd.Categorical(m.part, ["working memory", "weights"])
    t = models(st[["model", "cfg", "total"]].copy())
    b0 = {k: float(t[(t.model == k) & (t.cfg == "mlx-lm\nport")].total.iloc[0]) for k in t.model.unique()}
    t["lab"] = [f"{v:.1f}" if c.startswith("mlx") else f"{v:.1f}\n{b0[k] / v:.1f}×" for k, c, v in zip(t.model, t.cfg, t.total)]
    return (ggplot(m, aes("cfg", "gb", fill="part")) + geom_col(width=0.66)
            + geom_text(t, aes("cfg", "total", label="lab"), inherit_aes=False, va="bottom", nudge_y=0.08, size=5.6,
                        color="#222222", lineheight=0.95)
            + facet_wrap("~model", nrow=1) + scale_fill_manual(values=["#cfd9e4", OURS])
            + scale_y_continuous(limits=(0, 5.6), breaks=[0, 1, 2, 3, 4, 5], expand=(0, 0))
            + labs(x="", y="peak memory (GB)") + THEME + theme(axis_text_x=element_text(size=6.3, lineheight=0.95))
            + guides(fill=guide_legend(reverse=True)))


def decay_bits():
    a = pd.DataFrame(rows(R / "state_decay_alloc_sr.csv"))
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


assemble([([(compression(), "a", 5.5)], 2.3), ([(peak_memory(), "b", 2.85), (decay_bits(), "c", 2.65)], 2.35)],
         "fig_results_memory_compression")


# ------------------------------------------------------------------ Figure 3: reusable contexts
def codec():
    d, fin = [], []
    for m in MODEL:
        for r in rows(R / f"state_checkpoint/{m}.csv"):
            if r["scenario"] != "wiki2048":
                continue
            meth = r["method"]
            fam = ("decay-weighted codec (ours)" if meth.startswith("transform (ours)") and "aux" not in meth else
                   "codec, no decay weight" if meth.startswith("transform, gamma=0") else
                   "dense int8 / int4" if meth in ("dense int8", "dense int4") else None)
            if fam:
                d.append(dict(model=m, fam=fam, mb=float(r["MB"]), kl=float(r["kl"])))
            if meth == "transform (ours), theta=0.003, aux 4b":
                fin.append(dict(model=m, mb=float(r["MB"]), kl=float(r["kl"]), ratio=float(r["ratio"])))
    d, fin = models(pd.DataFrame(d)), models(pd.DataFrame(fin))
    d["fam"] = pd.Categorical(d.fam, ["dense int8 / int4", "codec, no decay weight", "decay-weighted codec (ours)"])
    fin["lab"] = [f"{mb:.2f} MB\n{r:.0f}×" for mb, r in zip(fin.mb, fin.ratio)]
    return (ggplot(d.sort_values("mb"), aes("mb", "kl", color="fam")) + geom_line(size=0.7) + geom_point(size=1.4)
            + geom_point(fin, aes("mb", "kl"), inherit_aes=False, shape="*", size=4.2, color="#111111")
            + geom_text(fin, aes("mb", "kl", label="lab"), inherit_aes=False, ha="right", va="top", nudge_x=-0.07,
                        nudge_y=-0.2, size=5.5, color="#111111", lineheight=0.95)
            + facet_wrap("~model", nrow=1)
            + scale_x_log10(breaks=[0.1, 0.3, 1, 3, 10], labels=["0.1", "0.3", "1", "3", "10"], limits=(0.06, 20))
            + scale_y_log10(breaks=[1e-4, 1e-3, 1e-2, 1e-1, 1], labels=["$10^{-4}$", "$10^{-3}$", "$10^{-2}$", "$10^{-1}$", "1"])
            + scale_color_manual(values=[BASE, CTRL, OURS])
            + labs(x="saved state (MB)", y="KL vs. full state") + THEME + GRIDX)


def compose_recall():
    keep = {"true (run the model)": "full context", "warm segment": "cached, warm preamble (ours)",
            "blank segment (published composition)": "cached, empty state (prior work)", "last document only": "last doc only"}
    q = []
    for m in MODEL:
        for r in rows(R / f"compose/{m}.csv"):
            if r["scenario"] == "wiki" and r["method"] in keep:
                q.append(dict(model=m, docs=r["docs"], method=keep[r["method"]], nll=float(r["recall_nll_earlier"])))
    q = models(pd.DataFrame(q))
    q["method"] = pd.Categorical(q.method, list(keep.values()))
    q["docs"] = pd.Categorical(q.docs, ["2", "4", "8"])
    return (ggplot(q, aes("docs", "nll", fill="method")) + geom_col(position=position_dodge(0.84), width=0.8)
            + facet_wrap("~model", nrow=1) + scale_fill_manual(values=[BASE_D, OURS, CTRL, "#d6d6d6"])
            + scale_y_continuous(expand=(0, 0, 0.05, 0))
            + labs(x="documents in the context", y="NLL on earlier documents\n(lower is better)")
            + THEME + guides(fill=guide_legend(nrow=1)))


def resume():
    d, lab = [], []
    for m in ("siso-1.5b", "mimo-1.5b"):
        for r in json.load(open(R / f"compose/{m}.json"))["latency"]:
            n = r["tokens"]
            d += [dict(model=m, n=n, how="re-read the documents (prefill)", s=r["prefill_ms"] / 1e3),
                  dict(model=m, n=n, how="load compressed checkpoints from disk", s=r["prefill_ms"] / r["speedup_from_disk"] / 1e3),
                  dict(model=m, n=n, how="append cached states in memory", s=r["append_ms"] / 1e3)]
            if n == max(x["tokens"] for x in json.load(open(R / f"compose/{m}.json"))["latency"]):
                lab.append(dict(model=m, n=n, s=r["append_ms"] / 1e3, t=f"{r['speedup']:.0f}×"))
                lab.append(dict(model=m, n=n, s=r["prefill_ms"] / r["speedup_from_disk"] / 1e3, t=f"{r['speedup_from_disk']:.1f}×"))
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


assemble([([(codec(), "a", 5.5)], 2.15), ([(compose_recall(), "b", 5.5)], 2.2), ([(resume(), "c", 5.5)], 2.0)],
         "fig_results_contexts")
print("ok")
