"""Results and Analysis figures (plotnine = ggplot2 grammar). python plots.py <bundle dir> <out dir>"""
import csv
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import font_manager
from plotnine import *  # noqa: F403
from plotnine.composition import Compose  # noqa: F401

warnings.filterwarnings("ignore")
B, OUT = Path(sys.argv[1]), Path(sys.argv[2])
R = B / "results"
OUT.mkdir(parents=True, exist_ok=True)
for f in Path("/home/claude/figs/fonts").glob("*.ttf"):
    font_manager.fontManager.addfont(str(f))

OURS, OURS_L, BASE, BASE_D, CTRL = "#2f5d8a", "#8fb0cf", "#a6a6a6", "#5c5c5c", "#c8642a"
MODEL = {"siso-187m": "SISO-187M", "mimo-187m": "MIMO-187M", "siso-1.5b": "SISO-1.5B", "mimo-1.5b": "MIMO-1.5B"}

THEME = (theme_classic(base_size=8, base_family="Lato")
         + theme(text=element_text(color="#111111"),
                 panel_grid_major_y=element_line(color="#ebebeb", size=0.3), panel_grid_major_x=element_blank(),
                 panel_grid_minor=element_blank(),
                 axis_line=element_line(color="#222222", size=0.45),
                 axis_ticks_major=element_line(color="#222222", size=0.45), axis_ticks_length=2.5,
                 axis_text=element_text(color="#222222", size=7), axis_title=element_text(size=8, color="#111111"),
                 strip_text=element_text(size=7.5, ha="center", color="#111111", weight="semibold"),
                 strip_background=element_blank(), panel_spacing=0.025,
                 legend_position="top", legend_title=element_blank(), legend_text=element_text(size=7),
                 legend_key_size=8, legend_box_spacing=0.01, legend_margin=0, legend_background=element_blank(),
                 plot_title=element_blank(),
                 plot_background=element_rect(fill="white", color="white"), figure_size=(5.5, 2.2)))
GRIDX = theme(panel_grid_major_x=element_line(color="#ebebeb", size=0.3))


def rows(p):
    return list(csv.DictReader(open(p)))


def save(p, name, w=5.5, h=2.2):
    p = p + theme(figure_size=(w, h), plot_title=element_blank())
    for ext in ("pdf", "png"):
        p.save(OUT / f"{name}.{ext}", dpi=300, verbose=False)


def models(df, col="model"):
    df[col] = pd.Categorical(df[col].map(MODEL), [v for v in MODEL.values() if v in set(df[col].map(MODEL))])
    return df


# =============================================================== RESULTS
# --- Figure: state compression -------------------------------------------------------------
def fig_state():
    # (a) KL over position, 8-bit state, rounding schemes, 187M both
    c = pd.DataFrame(rows(R / "quant_state_rounding_curves.csv"))
    c = c[c.config.str.startswith("ssm 8b")]
    c["scheme"] = c.config.str.split(", ").str[-1].map({"rtn": "round-to-nearest", "stochastic": "stochastic",
                                                         "error feedback": "error feedback"})
    c["scheme"] = pd.Categorical(c.scheme, ["round-to-nearest", "stochastic", "error feedback"])
    c["position"], c["kl"] = c.position.astype(float), c.kl.astype(float)
    c = models(c)
    pa = (ggplot(c, aes("position", "kl", color="scheme")) + geom_line(size=0.8)
          + facet_wrap("~model", nrow=1) + scale_y_log10() + scale_x_continuous(breaks=[0, 1024, 2048, 3072, 4096], labels=["0", "1k", "2k", "3k", "4k"])
          + scale_color_manual(values=[BASE_D, OURS_L, OURS])
          + labs(x="token position", y="KL vs. fp32 state", title="(a) 8-bit state: how it is rounded") + THEME)

    # (b) Pareto: uniform vs decay-aware vs shuffled, 187M both (stochastic rounding)
    a = pd.DataFrame(rows(R / "state_decay_alloc_sr.csv"))
    a["avg_bits"], a["kl"] = a.avg_bits.astype(float), a.kl.astype(float)
    a["kind"] = a.kind.map({"uniform": "same bits for every head", "decay": "bits set by decay (ours)",
                            "shuffled": "decay bits, shuffled heads"})
    a["kind"] = pd.Categorical(a.kind, ["same bits for every head", "bits set by decay (ours)", "decay bits, shuffled heads"])
    a = a[a.kind != "decay bits, shuffled heads"].copy()
    a["kind"] = a.kind.cat.remove_unused_categories()
    a = models(a)
    lines = a
    pb = (ggplot(a, aes("avg_bits", "kl", color="kind", shape="kind"))
          + geom_line(data=lines, size=0.8) + geom_point(size=1.8, fill="white", stroke=0.7)
          + facet_wrap("~model", nrow=1) + scale_y_log10() + scale_x_continuous(breaks=[4, 6, 8, 10, 12])
          + scale_color_manual(values=[BASE_D, OURS]) + scale_shape_manual(values=["o", "o"])
          + labs(x="average bits per state value", y="KL vs. fp32 state", title="(b) Decay-aware precision") + THEME + GRIDX)

    # (c) deployed kernel, 1.5B both: KL for the three configurations
    k = pd.concat([pd.DataFrame(rows(R / f"state_decay_kernel_1.5b_{m}.csv")) for m in ("siso", "mimo")])
    k = k[k.rounding == "stochastic"].copy()
    rowsK = []
    for m, g in k.groupby("model"):
        fp = float(g.fp32_state_mb_per_seq.iloc[0])
        rowsK.append(dict(model=m, cfg="fp32 state", mb=fp, lab=f"{fp:.1f} MB"))
        for c, lab in (("int8", "int8"), ("int8 + int4 fastest 40%", "int8 + int4, decay-aware (ours)")):
            r = g[g.config == c].iloc[0]
            mb, kl = float(r.state_mb_per_seq), float(r.kl)
            rowsK.append(dict(model=m, cfg=lab, mb=mb, lab=f"{mb:.1f} MB\nKL {kl:.3f}"))
    k = models(pd.DataFrame(rowsK))
    k["cfg"] = pd.Categorical(k.cfg, ["fp32 state", "int8", "int8 + int4, decay-aware (ours)"])
    pc = (ggplot(k, aes("model", "mb", fill="cfg")) + geom_col(position=position_dodge(0.78), width=0.72)
          + geom_text(aes(label="lab", group="cfg"), position=position_dodge(0.78), va="bottom", size=5.6,
                      color="#222222", lineheight=0.95)
          + scale_fill_manual(values=[BASE, OURS_L, OURS]) + scale_y_continuous(limits=(0, 58), expand=(0, 0))
          + labs(x="", y="recurrent state per sequence (MB)")
          + THEME + guides(fill=guide_legend(nrow=1)))
    save(pa, "fig_results_state_a", h=2.0)
    save(pb, "fig_results_state_b", h=2.1)
    save(pc, "fig_results_state_c", w=4.2, h=2.4)


# --- Figure: reusable contexts -------------------------------------------------------------
def fig_contexts():
    d = []
    for m in ("siso-187m", "mimo-187m", "siso-1.5b", "mimo-1.5b"):
        for r in rows(R / f"state_checkpoint/{m}.csv"):
            if r["scenario"] not in ("wiki2048", "copy"):
                continue
            meth = r["method"]
            fam = ("decay-weighted codec (ours)" if meth.startswith("transform (ours)") and "aux" not in meth else
                   "codec without decay weight" if meth.startswith("transform, gamma=0") else
                   "dense int8 / int4" if meth in ("dense int8", "dense int4") else None)
            if fam:
                d.append(dict(model=m, scenario={"wiki2048": "WikiText", "copy": "copy task"}[r["scenario"]],
                              fam=fam, mb=float(r["MB"]), kl=float(r["kl"])))
    fin = []
    for m in ("siso-187m", "mimo-187m", "siso-1.5b", "mimo-1.5b"):
        for r in rows(R / f"state_checkpoint/{m}.csv"):
            if r["scenario"] in ("wiki2048", "copy") and r["method"] == "transform (ours), theta=0.003, aux 4b":
                fin.append(dict(model=m, scenario={"wiki2048": "WikiText", "copy": "copy task"}[r["scenario"]],
                                fam="final: + 4-bit side info", mb=float(r["MB"]), kl=float(r["kl"])))
    fin = models(pd.DataFrame(fin))
    d = models(pd.DataFrame(d))
    d["fam"] = pd.Categorical(d.fam, ["dense int8 / int4", "codec without decay weight", "decay-weighted codec (ours)"])
    d = d.sort_values("mb")
    pa = (ggplot(d, aes("mb", "kl", color="fam")) + geom_line(size=0.7) + geom_point(size=1.5)
          + geom_point(data=fin, mapping=aes("mb", "kl"), inherit_aes=False, shape="*", size=4.2, color="#111111")
          + geom_text(data=fin[fin.scenario == "WikiText"], mapping=aes("mb", "kl", label="mb"), inherit_aes=False,
                      format_string="{:.2f} MB", ha="right", va="top", nudge_x=-0.06, nudge_y=-0.25, size=5.6, color="#111111")
          + facet_grid("scenario~model") + scale_x_log10(breaks=[0.1, 0.3, 1, 3, 10], labels=["0.1", "0.3", "1", "3", "10"], limits=(0.07, 20))
          + scale_y_log10(breaks=[1e-4, 1e-3, 1e-2, 1e-1, 1], labels=["$10^{-4}$", "$10^{-3}$", "$10^{-2}$", "$10^{-1}$", "1"])
          + scale_color_manual(values=[BASE, CTRL, OURS])
          + labs(x="saved state (MB)", y="KL vs. uncompressed state", title="(a) State checkpoints: size vs. fidelity")
          + THEME + GRIDX + theme(strip_text_y=element_text(angle=-90, ha="center")))

    q = []
    keep = {"true (run the model)": "model reads everything", "warm segment": "warm preamble (ours)",
            "blank segment (published composition)": "empty state (prior work)", "last document only": "last document only"}
    for m in ("siso-187m", "mimo-187m", "siso-1.5b", "mimo-1.5b"):
        for r in rows(R / f"compose/{m}.csv"):
            if r["scenario"] == "wiki" and r["method"] in keep:
                q.append(dict(model=m, docs=r["docs"], method=keep[r["method"]], nll=float(r["recall_nll_earlier"])))
    q = models(pd.DataFrame(q))
    q["method"] = pd.Categorical(q.method, list(keep.values()))
    q["docs"] = pd.Categorical(q.docs, ["2", "4", "8"])
    pb = (ggplot(q, aes("docs", "nll", fill="method")) + geom_col(position=position_dodge(0.84), width=0.78)
          + facet_wrap("~model", nrow=1) + scale_fill_manual(values=[BASE_D, OURS, CTRL, "#d0d0d0"])
          + scale_y_continuous(expand=(0, 0, 0.05, 0))
          + labs(x="documents in the context", y="recall NLL, earlier documents\n(lower is better)",
                 title="(b) Appending cached documents")
          + THEME + guides(fill=guide_legend(nrow=1)))
    save(pa, "fig_results_contexts_a", w=5.5, h=3.0)
    save(pb, "fig_results_contexts_b", h=2.3)


# --- Figure: decode throughput -------------------------------------------------------------
def fig_decode():
    kb = pd.DataFrame(rows(R / "1.5b/kernels_baseline.csv"))
    kb = kb[(kb.phase == "prefill") & (kb.batch == "1")].copy()
    kb["L"], kb["s"] = kb.L.astype(int), kb.ms.astype(float) / 1e3
    kb["impl"] = kb.impl.map({"mlx-lm PR #1021": "mlx-lm port", "op-by-op": "ours, op-by-op", "kernels": "ours, fused kernels"})
    kb["impl"] = pd.Categorical(kb.impl, ["mlx-lm port", "ours, op-by-op", "ours, fused kernels"])
    kb = models(kb)
    pa = (ggplot(kb, aes("L", "s", color="impl")) + geom_line(size=0.8) + geom_point(size=1.6)
          + facet_wrap("~model", nrow=1) + scale_x_log10(breaks=[128, 1024, 4096]) + scale_y_log10()
          + scale_color_manual(values=[BASE, BASE_D, OURS])
          + labs(x="prompt length (tokens)", y="prefill time (s)", title="(a) Prefill") + THEME + GRIDX)

    # (b) speculation ladder: ms/token, both models (spec_hybrid) + W4 + certified (SISO, fast_v4 wikitext)
    h = pd.DataFrame(rows(R / "1.5b/hybrid/spec_hybrid.csv"))
    mlx = {r["model"]: float(r["ms"]) for r in rows(R / "1.5b/kernels_baseline.csv")
           if r["impl"] == "mlx-lm PR #1021" and r["phase"] == "decode pipelined" and r["batch"] == "1"}
    names = {"greedy (fused kernels)": "greedy, fused kernels", "187m draft (chunked verify)": "+ 187M drafter",
             "+ multistep verify": "+ bit-exact verify", "+ n-gram lookup": "+ prompt lookup", "+ W8 target": "+ W8 target"}
    L = [dict(model=m, step="mlx-lm port", ms=mlx[m]) for m in mlx]
    L += [dict(model=r["model"], step=names[r["config"]], ms=float(r["ms_per_token"])) for _, r in h.iterrows()]
    for m, d in (("siso-1.5b", "fast_v4"), ("mimo-1.5b", "fast_v4_mimo")):
        fv = {r["decoder"]: float(r["ms_per_token"]) for r in rows(R / f"1.5b/{d}/spec_fast.csv") if r["set"] == "wikitext"}
        L.append(dict(model=m, step="+ W4 target, certified head", ms=fv["hybrid W4 + cert"]))
    L = models(pd.DataFrame(L))
    order = ["mlx-lm port", "greedy, fused kernels", "+ 187M drafter", "+ bit-exact verify", "+ prompt lookup", "+ W8 target",
             "+ W4 target, certified head"]
    wrap = {"mlx-lm port": "mlx-lm\nport", "greedy, fused kernels": "fused\nkernels", "+ 187M drafter": "+ 187M\ndrafter",
            "+ bit-exact verify": "+ exact\nverify", "+ prompt lookup": "+ prompt\nlookup", "+ W8 target": "+ W8\ntarget",
            "+ W4 target, certified head": "+ W4,\ncert. head"}
    L["step"] = pd.Categorical(L.step.map(wrap), [wrap[o] for o in order])
    L["tps"] = 1000 / L.ms
    base = {m: float(L[(L.model == m) & (L.step == wrap["mlx-lm port"])].tps.iloc[0]) for m in L.model.unique()}
    L["lab"] = [f"{t:.0f}\n{t / base[m]:.1f}×" for m, t in zip(L.model, L.tps)]
    L["kind"] = ["baseline" if s in (wrap["mlx-lm port"], wrap["greedy, fused kernels"]) else "ours" for s in L.step]
    pb = (ggplot(L, aes("step", "tps", fill="kind")) + geom_col(width=0.68)
          + geom_text(aes(label="lab"), va="bottom", nudge_y=4, size=5.8, color="#222222", lineheight=0.95)
          + facet_wrap("~model", nrow=1) + scale_fill_manual(values=[BASE, OURS])
          + scale_y_continuous(limits=(0, 330), breaks=[0, 100, 200, 300], expand=(0, 0))
          + labs(x="", y="decode throughput (tokens/s)")
          + THEME + theme(legend_position="none", axis_text_x=element_text(size=6.3, lineheight=0.95)))

    # (c) per-category speedup on held-out prompts (SISO-1.5B)
    f = [dict(r, model=m) for m, d in (("siso-1.5b", "fast_v4"), ("mimo-1.5b", "fast_v4_mimo"))
         for r in rows(R / f"1.5b/{d}/spec_fast.csv")
         if r["set"] == "heldout" and r["decoder"] in ("hybrid bf16", "hybrid W4 + cert")]
    cats = {"x_code": "code", "x_chat": "chat", "x_math": "math", "x_structured": "structured", "x_prose": "prose",
            "x_other_language": "other language", "x_rewrite": "rewrite"}
    C = [dict(decoder={"hybrid bf16": "hybrid, bf16 target", "hybrid W4 + cert": "hybrid, W4 target + certified head"}[r["decoder"]],
              cat=lab, x=float(r[k]), model=r["model"]) for r in f for k, lab in cats.items()]
    C = models(pd.DataFrame(C))
    C["cat"] = pd.Categorical(C.cat, list(cats.values()))
    C["decoder"] = pd.Categorical(C.decoder, ["hybrid, bf16 target", "hybrid, W4 target + certified head"])
    pc = (ggplot(C, aes("cat", "x", fill="decoder")) + geom_col(position=position_dodge(0.8), width=0.74)
          + geom_hline(yintercept=1, color="#333333", size=0.4) + facet_wrap("~model", ncol=1)
          + scale_fill_manual(values=[OURS_L, OURS]) + scale_y_continuous(expand=(0, 0, 0.08, 0), breaks=[0, 1, 2, 3, 4, 5, 6])
          + labs(x="", y="speedup vs. greedy (bf16)", title="(c) Held-out prompts by category") + THEME)
    save(pa, "fig_results_decode_a", h=2.0)
    save(pb, "fig_results_decode_b", h=2.5)
    save(pc, "fig_results_decode_c", h=3.3)


def fig_memory():
    st = pd.concat([pd.DataFrame(rows(B / "poster/stack_1.5b.csv"))])
    keep = {"mlx-lm PR #1021": "mlx-lm port", "bf16 + kernels": "fused kernels",
            "W8 + kernels": "kernels + W8", "W4 + kernels": "kernels + W4"}
    st = st[st.config.isin(keep)].copy()
    st["cfg"] = st.config.map(keep)
    st["weights"] = st.weights_mb.astype(float) / 1e3
    st["working"] = (st.footprint_mb.astype(float) - st.weights_mb.astype(float)) / 1e3
    m = st.melt(id_vars=["model", "cfg"], value_vars=["weights", "working"], var_name="part", value_name="gb")
    m["part"] = m.part.map({"weights": "weights", "working": "working memory and state"})
    m["part"] = pd.Categorical(m.part, ["working memory and state", "weights"])
    wrap = {"mlx-lm port": "mlx-lm port", "fused kernels": "fused kernels", "kernels + W8": "+ W8 weights",
            "kernels + W4": "+ W4 weights"}
    m["cfg"] = pd.Categorical(m.cfg.map(wrap), list(wrap.values()))
    m = models(m)
    tot = st.assign(total=st.footprint_mb.astype(float) / 1e3)[["model", "cfg", "total"]]
    tot = models(tot)
    tot["cfg"] = pd.Categorical(tot.cfg.map(wrap), list(wrap.values()))
    b0 = {m: float(tot[(tot.model == m) & (tot.cfg == "mlx-lm port")].total.iloc[0]) for m in tot.model.unique()}
    tot["lab"] = [f"{v:.1f} GB\n{b0[m] / v:.1f}× less" if c != "mlx-lm port" else f"{v:.1f} GB" for m, c, v in zip(tot.model, tot.cfg, tot.total)]
    p = (ggplot(m, aes("cfg", "gb", fill="part")) + geom_col(width=0.66)
         + geom_text(data=tot, mapping=aes("cfg", "total", label="lab"), inherit_aes=False, va="bottom", nudge_y=0.08, size=5.8, lineheight=0.95,
                     color="#222222")
         + facet_wrap("~model", nrow=1) + scale_fill_manual(values=["#cfd9e4", OURS])
         + scale_y_continuous(limits=(0, 5.6), breaks=[0, 1, 2, 3, 4, 5], expand=(0, 0))
         + labs(x="", y="peak memory (GB)")
         + THEME + theme(axis_text_x=element_text(size=6.3, lineheight=0.95))
         + guides(fill=guide_legend(reverse=True)))
    save(p, "fig_results_memory", h=2.5)


def fig_compression():
    st = pd.DataFrame(rows(B / "poster/stack_1.5b.csv"))
    d = []
    for m in ("siso-1.5b", "mimo-1.5b"):
        w = {r.config: float(r.weights_mb) for r in st[st.model == m].itertuples()}
        d += [dict(model=m, what="weights (GB)", who="bf16 / fp32", v=w["bf16 + kernels"] / 1e3),
              dict(model=m, what="weights (GB)", who="ours", v=w["W4 + kernels"] / 1e3)]
        kv = {r["config"]: r for r in rows(R / f"state_decay_kernel_1.5b_{m.split('-')[0]}.csv") if r["rounding"] == "stochastic"}
        d += [dict(model=m, what="live decoding state (MB)", who="bf16 / fp32", v=float(kv["int8"]["fp32_state_mb_per_seq"])),
              dict(model=m, what="live decoding state (MB)", who="ours", v=float(kv["int8 + int4 fastest 40%"]["state_mb_per_seq"]))]
        c = [r for r in rows(R / f"state_checkpoint/{m}.csv") if r["scenario"] == "wiki2048"
             and r["method"] == "transform (ours), theta=0.003, aux 4b"][0]
        d += [dict(model=m, what="saved context checkpoint (MB)", who="bf16 / fp32", v=float(c["MB"]) * float(c["ratio"])),
              dict(model=m, what="saved context checkpoint (MB)", who="ours", v=float(c["MB"]))]
    d = models(pd.DataFrame(d))
    d["what"] = pd.Categorical(d.what, ["weights (GB)", "live decoding state (MB)", "saved context checkpoint (MB)"])
    d["who"] = pd.Categorical(d.who.map({"bf16 / fp32": "uncompressed", "ours": "ours"}), ["uncompressed", "ours"])
    r = d.pivot_table(index=["model", "what"], columns="who", values="v", observed=True).reset_index()
    d = d.merge(r, on=["model", "what"])
    d["lab"] = [f"{v:.2f}" if v < 10 else f"{v:.1f}" for v in d.v]
    d.loc[d.who == "ours", "lab"] = [f"{v:.2f}\n{u / v:.0f}×" if v < 10 else f"{v:.1f}\n{u / v:.0f}×"
                                     for v, u in zip(d[d.who == "ours"].v, d[d.who == "ours"].uncompressed)]
    d["v2"] = d.v
    p = (ggplot(d, aes("model", "v", fill="who")) + geom_col(position=position_dodge(0.76), width=0.7)
         + geom_text(aes(label="lab", group="who"), position=position_dodge(0.76), va="bottom", size=5.6, color="#222222",
                     lineheight=0.95)
         + facet_wrap("~what", nrow=1, scales="free_y") + scale_fill_manual(values=[BASE, OURS])
         + scale_y_continuous(expand=(0, 0, 0.22, 0))
         + labs(x="", y="size") + THEME)
    save(p, "fig_results_compression", h=2.4)


# =============================================================== ANALYSIS
def fig_bytes():
    st = pd.DataFrame(rows(B / "poster/stack_1.5b.csv"))
    keep = {"bf16": "bf16, op-by-op", "bf16 + kernels": "bf16, fused", "W8 + kernels": "W8, fused", "W4 + kernels": "W4, fused"}
    st = st[st.config.isin(keep)].copy()
    st["cfg"], st["gb"], st["ms"] = st.config.map(keep), st.weights_mb.astype(float) / 1e3, st.ms_per_token.astype(float)
    st["kind"] = ["op-by-op" if c == "bf16" else "fused" for c in st.config]
    st = models(st)
    floor = pd.DataFrame({"gb": np.linspace(0, 3.3, 20)})
    floor["ms"] = floor.gb / 0.273
    pa = (ggplot(st, aes("gb", "ms")) + geom_line(data=floor, linetype="dashed", color=BASE_D, size=0.5)
          + geom_point(aes(color="kind"), size=2.2) + facet_wrap("~model", nrow=1)
          + geom_text(aes(label="cfg"), ha="right", nudge_x=-0.09, size=6, color="#333333")
          + annotate("text", x=2.35, y=5.0, label="bytes ÷ 273 GB/s", size=6, color=BASE_D)
          + scale_color_manual(values={"op-by-op": BASE_D, "fused": OURS})
          + scale_x_continuous(limits=(0, 3.3)) + scale_y_continuous(limits=(0, 17))
          + labs(x="weights read per token (GB)", y="ms per token", title="(a) Decode time follows bytes read")
          + THEME + GRIDX + theme(legend_position="none"))

    br = pd.concat([pd.DataFrame(rows(R / "kernels_breakdown.csv")), pd.DataFrame(rows(R / "1.5b/kernels_breakdown.csv"))])
    br = br[br.part == "decode"].copy()
    for c in ("step_ms", "ssm_core_ms", "lm_head_ms", "without_ssm_core_ms"):
        br[c] = br[c].astype(float)
    br["rest"] = br.without_ssm_core_ms - br.lm_head_ms
    m = br.melt(id_vars=["model", "impl"], value_vars=["ssm_core_ms", "lm_head_ms", "rest"], var_name="part", value_name="ms")
    m["part"] = m.part.map({"ssm_core_ms": "SSM core", "lm_head_ms": "output head", "rest": "projections, norms, other"})
    m["part"] = pd.Categorical(m.part, ["projections, norms, other", "output head", "SSM core"])
    m["impl"] = pd.Categorical(m.impl.map({"op-by-op": "op-by-op", "kernels": "fused"}), ["op-by-op", "fused"])
    m = models(m)
    pb = (ggplot(m, aes("impl", "ms", fill="part")) + geom_col(width=0.65) + facet_wrap("~model", nrow=1, scales="free_y")
          + scale_fill_manual(values=["#d9d9d9", OURS_L, OURS])
          + labs(x="", y="ms per decode step", title="(b) Where decode time goes") + THEME)
    save(pa, "fig_analysis_bytes_a", h=2.0)
    save(pb, "fig_analysis_bytes_b", h=2.2)


def fig_compete():
    d = []
    cfgs = (("bf16 + kernels", "bf16", "no drafter"), ("bf16 + kernels + spec (W4 draft)", "bf16\n+ self-draft", "self-draft"),
            ("W4 + kernels", "W4", "no drafter"), ("W4 + kernels + spec (W3 RTN draft)", "W4\n+ self-draft", "self-draft"))
    for m, path in (("siso-187m", "poster/stack_187m.csv"), ("mimo-187m", "poster/stack_187m.csv"),
                    ("siso-1.5b", "poster/stack_1.5b.csv"), ("mimo-1.5b", "poster/stack_1.5b.csv")):
        st = {r["config"]: r["ms_per_token"] for r in rows(B / path) if r["model"] == m}
        for cfg, lab, draft in cfgs:
            v = st.get(cfg, "")
            if v.replace(".", "", 1).isdigit():
                d.append(dict(model=m, cfg=lab, draft=draft, tps=1000 / float(v)))
    d = models(pd.DataFrame(d))
    d["cfg"] = pd.Categorical(d.cfg, [c[1] for c in cfgs])
    d["draft"] = pd.Categorical(d.draft, ["no drafter", "self-draft"])
    d["lab"] = d.tps.map(lambda v: f"{v:.0f}")
    p = (ggplot(d, aes("cfg", "tps", fill="draft")) + geom_col(width=0.68)
         + geom_text(aes(label="lab"), va="bottom", size=5.8, nudge_y=6, color="#222222")
         + facet_wrap("~model", nrow=1, scales="free_y")
         + scale_fill_manual(values=[OURS, CTRL]) + scale_y_continuous(expand=(0, 0, 0.14, 0))
         + labs(x="", y="decode throughput (tokens/s)")
         + THEME + theme(axis_text_x=element_text(size=6, lineheight=0.95)))
    save(p, "fig_analysis_compete", h=2.4)


def fig_decay():
    s = pd.concat([pd.DataFrame(rows(R / "siso_sens/state_decay_sens.csv")), pd.DataFrame(rows(R / "state_decay_sens.csv"))])
    s["g"], s["kl"] = s.mean_gain.astype(float), s.kl.astype(float)
    s["model"] = pd.Categorical(s.model.map(MODEL), ["SISO-187M", "MIMO-187M"])
    lab = pd.DataFrame([dict(model=m, txt=f"Spearman ρ = {g.g.rank().corr(g.kl.rank()):.2f}") for m, g in s.groupby("model", observed=True)])
    lab["model"] = pd.Categorical(lab.model, ["SISO-187M", "MIMO-187M"])
    pa = (ggplot(s, aes("g", "kl")) + geom_point(color=OURS, alpha=0.6, size=1.1, stroke=0)
          + scale_x_log10() + scale_y_log10(labels=lambda v: [f"$10^{{{int(round(np.log10(x)))}}}$" for x in v]) + facet_wrap("~model")
          + geom_text(data=lab, mapping=aes(label="txt"), x=s.g.max(), y=s.kl.min() * 1.3, ha="right", size=6.2, inherit_aes=False)
          + labs(x=r"error gain $\bar g_h$", y="KL, only this head at 4 bits", title="(a) Sensitivity follows gain")
          + THEME + GRIDX)

    st = pd.DataFrame(rows(R / "state_decay_stability_1.5b.csv"))
    st["rho"], st["ov"] = st.spearman_vs_cal.astype(float), 100 * st.int4_overlap.astype(float)
    st = models(st)
    st["corpus"] = pd.Categorical(st.corpus, ["WikiText test", "Python source code", "shuffled WikiText tokens",
                                              "uniform random tokens", "one phrase repeated"][::-1])
    pb = (ggplot(st, aes("corpus", "rho", color="model")) + geom_point(size=2, position=position_dodge(0.4))
          + coord_flip() + scale_y_continuous(limits=(0.95, 1.0)) + scale_color_manual(values=[OURS_L, OURS])
          + labs(x="", y="rank correlation of $\\bar g_h$ with calibration", title="(b) Gain is a property of the model")
          + THEME + theme(panel_grid_major_y=element_blank(), panel_grid_major_x=element_line(color="#e5e5e5", size=0.35)))

    rk = []
    for m in ("siso-187m", "mimo-187m", "siso-1.5b", "mimo-1.5b"):
        j = json.load(open(R / f"state_checkpoint/{m}.json"))["rank"]
        g, r = np.array(j["gain"]).ravel(), np.array(j["rank99_per_head"]).ravel()
        rk += [dict(model=m, g=a, r=b) for a, b in zip(g, r)]
    rk = models(pd.DataFrame(rk))
    pc = (ggplot(rk, aes("g", "r")) + geom_point(color=OURS, alpha=0.3, size=0.6, stroke=0) + facet_wrap("~model", nrow=1)
          + scale_x_log10(breaks=[1, 10, 100]) + scale_y_log10()
          + labs(x=r"error gain $\bar g_h$", y="rank for 99% of state energy", title="(c) Compressibility follows gain")
          + THEME + GRIDX)
    save(pa, "fig_analysis_decay_a", w=4.2, h=2.2)
    save(pb, "fig_analysis_decay_b", w=3.2, h=2.2)
    save(pc, "fig_analysis_decay_c", w=5.5, h=2.0)


def fig_compose_decay():
    d = []
    for m in ("siso-187m", "mimo-187m", "siso-1.5b", "mimo-1.5b"):
        for r in json.load(open(R / f"compose/{m}.json"))["decay"]:
            p = r["prefix"]
            n = 0.12 if p == "blank state" else 1 if p == "BOS" else int(p.split("-")[0])
            d.append(dict(model=m, n=n, v=r["survive_ratio_median"], variant=m.split("-")[0].upper(),
                          size="187M" if "187m" in m else "1.5B"))
    d = pd.DataFrame(d)
    d["variant"] = pd.Categorical(d.variant, ["SISO", "MIMO"])
    d["size"] = pd.Categorical(d["size"], ["187M", "1.5B"])
    p = (ggplot(d, aes("n", "v", color="size")) + geom_hline(yintercept=1, linetype="dashed", color=BASE_D, size=0.4)
         + facet_wrap("~variant", nrow=1)
         + geom_line(size=0.8) + geom_point(size=1.6) + scale_x_log10(breaks=[0.12, 64, 1024, 4096],
                                                                      labels=["empty", "64", "1k", "4k"], limits=(0.08, 6000))
         + scale_color_manual(values={"187M": OURS_L, "1.5B": OURS}) + scale_y_continuous(limits=(0, 1.7))
         + labs(x="context before the document (tokens)", y="state kept across the document\n(relative to 4k-token context)",
                title="Decay over a document depends on how much precedes it")
         + THEME + GRIDX)
    save(p, "fig_analysis_compose_decay", w=5.5, h=2.3)


def fig_rank():
    r = pd.DataFrame(rows(R / "rank_prune.csv"))
    r = r[r.kind == "per-head (masked)"].copy()
    r["f"] = 100 * r.fraction_removed.astype(float)
    m = r.melt(id_vars=["f"], value_vars=["mean_kl", "sum_single_kl_removed"], var_name="k", value_name="kl")
    m["kl"] = m.kl.astype(float)
    m["k"] = pd.Categorical(m.k.map({"mean_kl": "removed together", "sum_single_kl_removed": "sum of single removals"}),
                            ["removed together", "sum of single removals"])
    p = (ggplot(m, aes("f", "kl", color="k", linetype="k")) + geom_line(size=0.8) + geom_point(size=1.5)
         + scale_y_log10() + scale_color_manual(values=[CTRL, BASE_D]) + scale_linetype_manual(values=["solid", "dashed"])
         + labs(x="MIMO rank components removed (%)", y="KL vs. full model", title="MIMO rank pruning (MIMO-187M)")
         + THEME + GRIDX + guides(color=guide_legend(ncol=1), linetype=guide_legend(ncol=1)))
    save(p, "fig_analysis_rank", w=3.2, h=2.3)


fig_state(); fig_contexts(); fig_decode(); fig_memory(); fig_compression()
fig_bytes(); fig_compete(); fig_decay(); fig_compose_decay(); fig_rank()
print("ok")
