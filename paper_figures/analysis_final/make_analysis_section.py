"""Analysis section: two composite figures. python analysis_final.py <bundle dir> <out dir>"""
import sys
HERE = __file__.rsplit("/", 1)[0]
src1 = open(f"{HERE}/plots.py").read()
src1 = src1[:src1.rindex("fig_state(); fig_contexts()")]
exec(src1)
src2 = open(f"{HERE}/analysis_v2.py").read()
src2 = src2.split("\n", 2)[2]                       # drop docstring + exec of plots.py header
src2 = src2[:src2.rindex("fig_gainmap(); fig_ordering()")]
exec(src2)
r3 = open(f"{HERE}/results_v3.py").read()
exec(r3[r3.index("import tempfile"):r3.index("# ------------------------------------------------------------------ Figure 1")])

CAP = {}
def save(p, name, w=5.5, h=2.2):                   # capture instead of writing
    CAP[name] = p

fig_decay(); fig_compose_decay(); fig_rank(); fig_compete()
fig_gainmap(); fig_ordering(); fig_roofline(); fig_batch(); fig_actquant()

def sub(p, keep, col="model"):
    p.data = p.data[p.data[col].astype(str).isin(keep)].copy()
    p.data[col] = p.data[col].cat.remove_unused_categories() if hasattr(p.data[col], "cat") else p.data[col]
    return p

TOP1 = theme(legend_position="top", legend_direction="horizontal")
rank_gain = sub(CAP["fig_analysis_decay_c"], ["SISO-1.5B", "MIMO-1.5B"])
compete = sub(CAP["fig_analysis_compete"], ["SISO-1.5B", "MIMO-1.5B"])
batch = CAP["fig_analysis_batch"] + theme(legend_position="top") + guides(color=guide_legend(ncol=1))
compose_decay = CAP["fig_analysis_compose_decay"] + labs(y="state kept across a document\n(relative to 4k-token context)")

assemble([([(CAP["fig_analysis_gainmap"], "a", 5.5)], 2.15),
          ([(CAP["fig_analysis_decay_a"], "b", 2.75), (CAP["fig_analysis_ordering"], "c", 2.75)], 2.3),
          ([(rank_gain, "d", 2.35), (compose_decay, "e", 3.15)], 2.3)],
         "fig_analysis_decay")
assemble([([(CAP["fig_analysis_roofline"], "a", 5.5)], 2.6),
          ([(batch, "b", 2.6), (compete, "c", 2.9)], 2.45),
          ([(CAP["fig_analysis_actquant"], "d", 3.1), (CAP["fig_analysis_rank"], "e", 2.4)], 2.3)],
         "fig_analysis_decode_negative")
print("ok")
