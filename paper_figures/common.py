"""Shared paths, palette, plot theme, data helpers and the PDF panel assembly used by every figure."""
import csv
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.transforms import Bbox
from plotnine import element_blank, element_line, element_rect, element_text, theme, theme_classic
from pypdf import PageObject, PdfReader, PdfWriter, Transformation

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
FONTS = HERE / "fonts"

OURS, OURS_L, BASE, BASE_D, CTRL = "#2f5d8a", "#8fb0cf", "#a6a6a6", "#5c5c5c", "#c8642a"
MODEL = {"siso-187m": "SISO-187M", "mimo-187m": "MIMO-187M", "siso-1.5b": "SISO-1.5B", "mimo-1.5b": "MIMO-1.5B"}
BANDWIDTH_GBS = 273.0  # M4 Pro peak memory bandwidth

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


def register_fonts():
    for f in FONTS.glob("*.ttf"):
        font_manager.fontManager.addfont(str(f))


def rows(name):
    """Rows of results/<name> as dicts of strings."""
    with open(RESULTS / name, newline="") as fh:
        return list(csv.DictReader(fh))


def frame(name):
    """results/<name> as a DataFrame of strings."""
    return pd.DataFrame(rows(name))


def load_json(name):
    with open(RESULTS / name) as fh:
        return json.load(fh)


def models(df, col="model"):
    """Replace model ids with display names, as a categorical in the canonical model order."""
    present = set(df[col].map(MODEL))
    df[col] = pd.Categorical(df[col].map(MODEL), [v for v in MODEL.values() if v in present])
    return df


def save_panel(p, out, name, w=5.5, h=2.2):
    """Write a single-panel figure as out/<name>.pdf and .png."""
    p = p + theme(figure_size=(w, h), plot_title=element_blank())
    for ext in ("pdf", "png"):
        p.save(out / f"{name}.{ext}", dpi=300, verbose=False)


# ---------------------------------------------------------------- multi-panel assembly
PT = 72  # PDF points per inch


def _align_floor_labels(fig):
    """Rotate any 'GB/s floor' label to the on-screen angle of the line ms = GB / 273 and seat it just below the line."""
    fig.canvas.draw()
    px = fig.dpi / 72

    def to_data(x):  # plotnine hands log10-transformed data to matplotlib
        return np.log10(x), np.log10(x / (BANDWIDTH_GBS / 1e3))

    for ax in fig.axes:
        for t in ax.texts:
            if "GB/s floor" not in t.get_text():
                continue
            x0, x1 = 1.3, 2.2
            p0, p1 = ax.transData.transform([to_data(x0), to_data(x1)])
            ang = np.arctan2(p1[1] - p0[1], p1[0] - p0[0])
            mid = ax.transData.transform([to_data(np.sqrt(x0 * x1))])[0]
            off = 9 * px * np.array([np.sin(ang), -np.cos(ang)])
            t.set_transform(ax.transAxes)
            t.set_position(ax.transAxes.inverted().transform([mid + off])[0])
            t.set_rotation(np.degrees(ang))
            t.set_rotation_mode("anchor")
            t.set_ha("center")
            t.set_va("center")


def _place_tag(fig, tag):
    """Put the panel letter at the top-left corner of the panel's drawn content (y-axis title, strips, legend)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = [ax.get_tightbbox(r) for ax in fig.axes]
    boxes += [t.get_window_extent(r) for t in fig.texts if t.get_text().strip()]
    boxes += [a.get_window_extent(r) for a in fig.artists if a.get_visible()]
    bb = Bbox.union([b for b in boxes if b is not None and b.width > 0])
    W, H = fig.get_size_inches() * fig.dpi
    x, y = bb.x0 / W, bb.y1 / H
    fig.text(x, min(y + 0.012, 0.999), tag, ha="left", va="bottom" if y < 0.94 else "top",
             fontsize=10, fontweight="bold", family="Lato", color="#111111")


def _render(p, tag, w, h):
    fig = (p + theme(figure_size=(w, h), plot_margin_left=0.02, plot_margin_top=0.075)).draw()
    FigureCanvasAgg(fig)
    _align_floor_labels(fig)
    _place_tag(fig, tag)
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf")
    return buf


def assemble(layout, path, width=5.5):
    """Tile lettered panels into one PDF page.

    layout: list of (row, height), each row a list of (ggplot, tag, width); sizes in inches.
    """
    total_h = sum(h for _, h in layout)
    page = PageObject.create_blank_page(width=width * PT, height=total_h * PT)
    y = total_h
    for items, h in layout:
        y -= h
        x = 0
        for p, tag, w in items:
            src = PdfReader(_render(p, tag, w, h)).pages[0]
            page.merge_transformed_page(src, Transformation().translate(x * PT, y * PT))
            x += w
    writer = PdfWriter()
    writer.add_page(page)
    with open(path, "wb") as fh:
        writer.write(fh)
