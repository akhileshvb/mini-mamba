"""Method schematics: fig_method_compression.pdf and fig_method_decode.pdf (no data).

Usage: python method_schematics.py <out dir>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)

FONT_DIR = Path(__file__).resolve().parent / "fonts"      # Lato TTFs (SIL OFL)
for f in FONT_DIR.glob("*.ttf"):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({"font.family": "Lato", "font.size": 8, "mathtext.fontset": "stix",
                     "pdf.fonttype": 42, "ps.fonttype": 42})

K = "#1a1a1a"        # lines, text
G = "#6b6b6b"        # secondary text
L = "#f0f0f0"        # light fill
M = "#d4d4d4"        # mid fill
A = "#2f5d8a"        # accent (state / kept)
AL = "#dbe5ef"       # accent, light
R = "#b5562a"        # rejected
LW = 0.6


CAP = 0.62          # canvas units reserved below each panel for its caption
SCALE = 0.4375      # inches per canvas unit, shared by every panel of both figures
GAP_X, GAP_Y = 0.25, 0.10   # inches between panels


def canvas(ax, w, h):
    ax.set_xlim(0, w)
    ax.set_ylim(-CAP, h)
    ax.axis("off")
    ax._w = w


def layout(rows, h=3.6, width=5.5):
    """Place panels at one shared scale: rows = [[w1, w2], ...] in canvas units."""
    row_h = (h + CAP) * SCALE
    fig_h = len(rows) * row_h + (len(rows) - 1) * GAP_Y
    fig = plt.figure(figsize=(width, fig_h))
    axs = []
    for r, ws in enumerate(rows):
        total = sum(ws) * SCALE + GAP_X * (len(ws) - 1)
        x = (width - total) / 2
        y = fig_h - (r + 1) * row_h - r * GAP_Y
        for w in ws:
            axs.append(fig.add_axes([x / width, y / fig_h, w * SCALE / width, row_h / fig_h]))
            x += w * SCALE + GAP_X
    return fig, axs


def rect(ax, x, y, w, h, text="", fc="white", ec=K, lw=LW, fs=8, color=K, ls="-", **kw):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, ls=ls, **kw))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color)


def arrow(ax, p, q, color=K, lw=LW, ls="-", rad=0.0, head=5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=head, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def line(ax, xs, ys, color=K, lw=LW, ls="-"):
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="butt")


def node(ax, x, y, s, r=0.17, fs=8):
    ax.add_patch(Circle((x, y), r, fc="white", ec=K, lw=LW))
    ax.text(x, y, s, ha="center", va="center", fontsize=fs)


def grid_block(ax, x, y, w, h, n=4, m=4, fc=AL, ec=A, shade=None):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=LW))
    for i in range(1, n):
        line(ax, [x + i * w / n] * 2, [y, y + h], color=ec, lw=0.3)
    for j in range(1, m):
        line(ax, [x, x + w], [y + j * h / m] * 2, color=ec, lw=0.3)


def sub(ax, text):
    ax.text(ax._w / 2, -0.22, text, ha="center", va="top", fontsize=8.5)


# ===================================================================== compression
def compression():
    fig, axs = layout([[6.4, 5.6], [6.2, 5.8]])

    # (a) state update with quantization and error feedback
    ax = axs[0]
    W, H = 6.4, 3.6
    canvas(ax, W, H)
    y = 1.75
    rect(ax, 0.05, y - 0.28, 0.75, 0.56, r"$\hat S_{t-1}$")
    arrow(ax, (0.8, y), (1.33, y))
    node(ax, 1.5, y, r"$\times$")
    ax.text(1.5, y + 0.3, r"$\alpha_t$", ha="center", va="bottom", fontsize=8)
    arrow(ax, (1.67, y), (2.23, y))
    node(ax, 2.4, y, "+")
    ax.text(2.4, 3.15, r"$\beta_t x_{t-1}k_{t-1}^{\top}+\gamma_t x_t k_t^{\top}$", ha="center", va="center", fontsize=7.5)
    arrow(ax, (2.4, 2.95), (2.4, y + 0.17))
    arrow(ax, (2.57, y), (3.13, y))
    ax.text(2.85, y + 0.08, r"$\tilde S_t$", ha="center", va="bottom", fontsize=8)
    node(ax, 3.3, y, "+")
    arrow(ax, (3.47, y), (3.95, y))
    rect(ax, 3.95, y - 0.3, 0.75, 0.6, r"$Q_b$", fc=L)
    arrow(ax, (4.7, y), (5.55, y))
    rect(ax, 5.55, y - 0.28, 0.8, 0.56, r"$\hat S_t$")
    # residual r_t = v - Q(v), delayed and fed back (dashed)
    D = (0, (3, 2))
    xv, xs_ = 3.7, 5.1
    for xx in (xv, xs_):
        ax.plot([xx], [y], "o", ms=2.2, color=K)
    line(ax, [xv, xv], [y, 1.0], ls=D)
    arrow(ax, (xv, 1.0), (xs_ - 0.13, 1.0), ls=D)
    arrow(ax, (xs_, y), (xs_, 1.13), ls=D)
    node(ax, xs_, 1.0, "−", r=0.13, fs=8)
    line(ax, [xs_, xs_, 3.55], [0.87, 0.52, 0.52], ls=D)
    arrow(ax, (3.56, 0.52), (3.5, 0.52), ls=D)
    rect(ax, 3.1, 0.32, 0.4, 0.4, r"$z^{-1}$", fs=7.5)
    arrow(ax, (3.3, 0.72), (3.3, y - 0.17), ls=D)
    ax.text(5.25, 0.62, r"$r_t$", fontsize=8, va="center")
    ax.text(3.62, 0.24, "error feedback (dashed)", fontsize=7.5, color=G, ha="left", va="center")
    ax.text(0.05, 0.9, r"$e_t=\alpha_t e_{t-1}+\epsilon_t$", fontsize=8)
    ax.text(0.05, 0.4, r"$\mathrm{Var}(e)\propto g=1/(1-\alpha^2)$", fontsize=8)
    sub(ax, "(a) Quantized state update with error feedback")

    # (b) decay-aware per-head precision
    ax = axs[1]
    W, H = 5.6, 3.6
    canvas(ax, W, H)
    ax.text(W / 2, 3.3, r"$b_h=b_0+\frac{1}{2}\log_2 \bar g_h$", ha="center", va="center", fontsize=9)
    alphas = ["0.30", "0.55", "0.70", "0.90", "0.97", "0.99", "0.999"]
    gs = ["1.1", "1.4", "2.0", "5.3", "17", "50", "500"]
    x0, bw, gap = 0.25, 0.58, 0.17
    for i, (a_, g_) in enumerate(zip(alphas, gs)):
        x = x0 + i * (bw + gap)
        int4 = i < 3
        n = 2 if int4 else 4
        grid_block(ax, x, 1.45, bw, 1.1, n=n, m=n, fc=L if int4 else AL, ec=G if int4 else A)
        ax.text(x + bw / 2, 1.2, a_, ha="center", va="center", fontsize=7)
        ax.text(x + bw / 2, 0.88, g_, ha="center", va="center", fontsize=7)
    ax.text(0.12, 1.2, r"$\alpha$", ha="right", va="center", fontsize=7.5, color=G)
    ax.text(0.12, 0.88, r"$\bar g$", ha="right", va="center", fontsize=7.5, color=G)
    xa, xb = x0, x0 + 3 * (bw + gap) - gap
    xc, xd = x0 + 3 * (bw + gap), x0 + 7 * (bw + gap) - gap
    for (p, q, lab) in ((xa, xb, "int4"), (xc, xd, "int8")):
        line(ax, [p, p, q, q], [2.68, 2.78, 2.78, 2.68], lw=0.5)
        ax.text((p + q) / 2, 2.84, lab, ha="center", va="bottom", fontsize=8)
    arrow(ax, (0.25, 0.45), (5.4, 0.45), lw=0.5, head=4)
    ax.text(2.8, 0.18, "heads sorted by error gain (slower decay)", ha="center", va="center", fontsize=7.5, color=G)
    sub(ax, "(b) Decay-aware per-head precision")

    # (c) checkpoint codec
    ax = axs[2]
    W, H = 6.2, 3.6
    canvas(ax, W, H)
    grid_block(ax, 0.1, 1.15, 1.05, 1.3, n=6, m=7)
    ax.text(0.62, 0.9, r"$S\in\mathbb{R}^{P\times N}$", ha="center", va="center", fontsize=7.5)
    ax.text(1.36, 1.8, "=", ha="center", va="center", fontsize=10)
    comps = [(1.6, 8), (2.65, 6), (3.7, 5), (5.36, None)]
    for j, (x, b) in enumerate(comps):
        kept = b is not None
        ec, fc, ls = (A, AL, "-") if kept else (G, "white", (0, (2, 1.5)))
        ax.add_patch(Rectangle((x, 1.15), 0.16, 1.3, fc=fc, ec=ec, lw=LW, ls=ls))
        ax.add_patch(Rectangle((x + 0.22, 2.29), 0.56, 0.16, fc=fc, ec=ec, lw=LW, ls=ls))
        ax.text(x + 0.39, 0.9, f"{b} bits" if kept else "dropped", ha="center", va="center", fontsize=7,
                color=K if kept else G)
        if j < 2:
            ax.text(x + 0.6, 1.8, "+", ha="center", va="center", fontsize=9)
    for xx, t in ((4.3, "+"), (4.61, r"$\cdots$"), (4.92, "+")):
        ax.text(xx, 1.8, t, ha="center", va="center", fontsize=9)
    ax.text(W / 2, 3.25, r"$S = s_1 u_1 v_1^{\top} + s_2 u_2 v_2^{\top} + \cdots$,  $s_1 \geq s_2 \geq \cdots$", ha="center", va="center", fontsize=8)
    ax.text(W / 2, 0.35, r"$b_j=\frac{1}{2}\log_2\left(\bar g_h\, s_j^2\,/\,\theta\,\|S\|_F^2\right)$",
            ha="center", va="center", fontsize=8)
    sub(ax, "(c) State checkpoint codec")

    # (d) composable context caches
    ax = axs[3]
    W, H = 5.8, 3.6
    canvas(ax, W, H)
    ax.text(0.05, 3.25, "Record once", fontsize=8, style="italic")
    rect(ax, 0.05, 2.25, 1.55, 0.55, r"preamble $G$", fc=L, fs=7.5)
    rect(ax, 1.6, 2.25, 1.55, 0.55, r"document $B$", fc=AL, ec=A, fs=7.5)
    arrow(ax, (3.15, 2.525), (3.45, 2.525))
    rect(ax, 3.45, 2.2, 2.3, 0.65, "", ec=A)
    ax.text(4.6, 2.525, r"$(\hat W_B,\ D_B,\ \ell_B,\ \Delta\theta_B)$", ha="center", va="center", fontsize=7.5)
    ax.text(0.05, 1.55, "Append to any context", fontsize=8, style="italic")
    rect(ax, 0.05, 0.6, 1.55, 0.55, r"context $A$", fc=L, fs=7.5)
    ax.text(1.85, 0.875, "+", ha="center", va="center", fontsize=9)
    rect(ax, 2.1, 0.6, 1.2, 0.55, "segment", ec=A, fs=7.5)
    arrow(ax, (4.6, 2.2), (2.7, 1.15), lw=0.5, ls=(0, (3, 2)), color=A, rad=-0.1)
    arrow(ax, (3.3, 0.875), (3.65, 0.875))
    rect(ax, 3.65, 0.6, 1.25, 0.55, r"$S(A\!\cdot\!B)$", fc=AL, ec=A, fs=7.5)
    ax.text(W / 2, 0.15, r"$S(A\!\cdot\!B)=D_B\,[S(A)+\ell_B\,x_A k_A^{\top}]+\hat W_B\,R(\theta_A)^{\top}$",
            ha="center", va="center", fontsize=8)
    sub(ax, "(d) Composable context caches")

    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_method_compression.{ext}", dpi=600)
    plt.close(fig)


# ===================================================================== decode
def decode():
    fig, axs = layout([[5.6, 5.6], [4.2, 7.1]])

    # (a) fused decode step
    ax = axs[0]
    W, H = 5.6, 3.6
    canvas(ax, W, H)
    ax.text(0.05, 3.3, "Op-by-op", fontsize=8, style="italic")
    for i in range(7):
        x = 0.1 + i * 0.5
        rect(ax, x, 2.45, 0.38, 0.38, fc=L)
        arrow(ax, (x + 0.12, 2.45), (x + 0.12, 2.0), lw=0.45, head=3.5)
        arrow(ax, (x + 0.29, 2.0), (x + 0.29, 2.45), lw=0.45, head=3.5)
        if i < 6:
            line(ax, [x + 0.38, x + 0.5], [2.64, 2.64], lw=0.45)
    rect(ax, 0.1, 1.72, 3.38, 0.28, "device memory", fc=M, fs=7)
    ax.text(3.65, 2.38, "~30 intermediate\narrays per layer", fontsize=7, color=G, va="center")
    ax.text(0.05, 1.3, "Fused", fontsize=8, style="italic")
    rect(ax, 0.1, 0.45, 0.75, 0.55, r"$W_{\rm in}x$", fs=7.5)
    arrow(ax, (0.85, 0.725), (1.15, 0.725))
    rect(ax, 1.15, 0.3, 2.75, 0.85, "", ec=A, fc=AL)
    ax.text(2.525, 0.88, "one kernel per layer", ha="center", va="center", fontsize=7.3)
    ax.text(2.525, 0.55, "state held in registers", ha="center", va="center", fontsize=6.8, color=G)
    arrow(ax, (3.9, 0.725), (4.2, 0.725))
    rect(ax, 4.2, 0.45, 0.85, 0.55, r"$W_{\rm out}y$", fs=7.5)
    sub(ax, "(a) Fused decode step")

    # (b) chunked prefill
    ax = axs[1]
    W, H = 5.6, 3.6
    canvas(ax, W, H)
    ax.text(W / 2, 3.3, "prompt split into chunks of $32/R$ tokens", ha="center", fontsize=8)
    for c in range(4):
        x = 0.25 + c * 1.35
        ax.add_patch(Rectangle((x, 1.55), 0.95, 0.95, fc="white", ec="none"))
        ax.add_patch(Polygon([[x, 2.5], [x, 1.55], [x + 0.95, 1.55]], closed=True, fc=M, ec="none"))
        grid_block(ax, x, 1.55, 0.95, 0.95, n=4, m=4, fc="none", ec=G)
        ax.text(x + 0.475, 2.75, f"chunk {c + 1}", ha="center", fontsize=7, color=G)
        node(ax, x + 0.475, 0.95, r"$S$", r=0.2, fs=7.5)
        arrow(ax, (x + 0.475, 1.55), (x + 0.475, 1.15), lw=0.5, head=4)
        if c < 3:
            arrow(ax, (x + 0.675, 0.95), (x + 1.35 + 0.275, 0.95), color=A)
    ax.text(W / 2, 0.38, "intra-chunk products on 8×8 matrix units;\nstate carried between chunks; $q,k$ formed on chip",
            ha="center", va="center", fontsize=7, color=G)
    sub(ax, "(b) Chunked-scan prefill")

    # (c) certified head
    ax = axs[2]
    W, H = 4.2, 3.6
    canvas(ax, W, H)
    zs = [(3.0, 0.32), (2.75, 0.40), (2.25, 0.28), (1.7, 0.33), (1.25, 0.30), (0.85, 0.30)]
    lo = max(z - b for z, b in zs)
    for i, (z, b) in enumerate(zs):
        y = 2.85 - i * 0.36
        keep = z + b >= lo
        c = A if keep else G
        line(ax, [0.6 + z - b, 0.6 + z + b], [y, y], color=c, lw=1.6 if keep else 0.9)
        ax.plot([0.6 + z], [y], "o", ms=2.3, color="white", mec=c, mew=0.7)
    line(ax, [0.6 + lo] * 2, [0.85, 3.1], ls=(0, (3, 2)), lw=0.5)
    ax.text(0.6 + lo + 0.06, 0.85, "best lower\nbound", fontsize=6.8, va="bottom", color=G)
    ax.text(0.15, 3.25, r"$\hat z_j\pm b_j$ from an 8-bit head", fontsize=7.5)
    ax.text(W / 2, 0.38, "kept intervals are rescored in bf16;\nthe rest cannot be the argmax", ha="center",
            va="center", fontsize=7, color=G)
    sub(ax, "(c) Certified output head")

    # (d) speculative round
    ax = axs[3]
    W, H = 7.1, 3.6
    canvas(ax, W, H)
    bw, gap, x0 = 0.62, 0.1, 1.35
    rows = {"draft": 2.65, "verify": 1.55, "emit": 0.4}
    for k, y in rows.items():
        ax.text(0.05, y + 0.28, k, fontsize=8, style="italic", va="center")
    for i in range(4):
        lookup = i < 2
        rect(ax, x0 + i * (bw + gap), rows["draft"], bw, 0.56, f"$d_{i + 1}$", fc=L if lookup else AL,
             ec=G if lookup else A, fs=8)
        arrow(ax, (x0 + i * (bw + gap) + bw / 2, rows["draft"]), (x0 + i * (bw + gap) + bw / 2, rows["verify"] + 0.56 + 0.08),
              lw=0.45, head=4)
    line(ax, [x0, x0 + 2 * bw + gap], [rows["draft"] + 0.7] * 2, lw=0.5)
    ax.text(x0 + bw + gap / 2, rows["draft"] + 0.78, "lookup", ha="center", fontsize=7, color=G)
    line(ax, [x0 + 2 * (bw + gap), x0 + 4 * bw + 3 * gap], [rows["draft"] + 0.7] * 2, lw=0.5, color=A)
    ax.text(x0 + 3 * (bw + gap) - gap / 2, rows["draft"] + 0.78, "187M model", ha="center", fontsize=7, color=A)
    rect(ax, x0 - 0.08, rows["verify"] - 0.08, 5 * (bw + gap) + 0.06, 0.72, "", ec=K, lw=0.5, ls=(0, (3, 2)))
    for i in range(5):
        rect(ax, x0 + i * (bw + gap), rows["verify"], bw, 0.56, f"$g_{i + 1}$", fs=8)
    for i, s in enumerate(["=", "=", r"$\neq$"]):
        ax.text(x0 + i * (bw + gap) + bw / 2, rows["verify"] - 0.28, s, ha="center", va="center", fontsize=8,
                color=R if i == 2 else K)
    ax.text(x0 + 5 * (bw + gap) + 0.05, rows["verify"] + 0.28, "1.5B target: one\nmulti-token pass\nof the decode kernel",
            fontsize=6.8, va="center", color=G)
    for i, (t, fc, ec) in enumerate([("$d_1$", L, G), ("$d_2$", L, G), ("$g_3$", "white", R)]):
        rect(ax, x0 + i * (bw + gap), rows["emit"], bw, 0.56, t, fc=fc, ec=ec, fs=8)
    ax.text(x0 + 3 * (bw + gap) + 0.05, rows["emit"] + 0.28,
            "accept the matching prefix and\nthe target's token; rebuild the\nstate at $d_2$ from saved inputs",
            fontsize=6.8, va="center", color=G)
    sub(ax, "(d) One round of hybrid speculative decoding")

    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_method_decode.{ext}", dpi=600)
    plt.close(fig)


compression()
decode()
print("ok")
