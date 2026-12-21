#!/usr/bin/env python
"""ECOSENSE scatter of prediction against reference, by litter-trap group.

Two layouts, both in the panel style of the paper's fig_ecosense_scatter_hdhp: one shared 0-21 LAI scale with a
locked aspect, the dashed 1:1 line, the OLS fit of prediction on reference in the
method's color, and a metric box with R2(1:1) and MAE (uncalibrated) and R2(fit)
and the fitted line (calibrated). The method colors and labels come from
scripts/plot_ecosense_timeseries.py.

    --layout groups       (main text, fig:eco-scatter) rows: the three methods;
                          columns: all, deciduous, mixed/coniferous litter traps;
                          against HDHP-LAI (the orientation of the references layout
                          and the appendix grid)
    --layout references   (appendix, fig:eco-scatter-all) rows: the three methods;
                          columns: LT-LAI (deciduous traps), DHP-LAI and HDHP-LAI
                          (all traps), the paper's basis

Both layouts are drawn at their printed size, the manuscript's text width (\\linewidth,
16 cm), and are included at that width, so the font sizes below are the printed ones. The
panels share their axes, with tick labels on the outer panels only, and the figure height is
fitted so that the square panels fill the width.

A small symbol in the upper-left corner of every panel names the traps it holds:
two broadleaf trees for the deciduous traps, a conifer and a broadleaf tree for the
mixed/coniferous traps, and both, joined by a plus, for all traps.

Inputs   runs/summary/exp14_17/trap_groups/<group>/pairs/<key>_<ref>.csv and
         results_groups_long.csv (metrics, fitted lines; scripts/make_table_trap_groups.py)
         (--groups-dir replaces runs/summary/exp14_17/trap_groups, e.g. by the view-cone
         variant runs/summary/exp14_17/trap_groups_cone)
Outputs  runs/summary/exp14_17/trap_groups/paper/fig_ecosense_scatter_groups_hdhp.{pdf,png}
         runs/summary/exp14_17/trap_groups/paper/fig_ecosense_scatter_references.{pdf,png}
         (--outdir, default <groups-dir>/paper)

A value above the shared scale stops the script; with --fit-scale the scale is
widened to the data instead (0 to ceil(max) + 1 LAI), as for the view-cone variant.

Run with the project env:
    python scripts/plot_ecosense_scatter_groups.py --layout groups

scripts/make_paper_v2_ecosense.py draws both layouts for the second model generation.

Both layouts draw the points in the style "dots" of fig:synthetic-scatter
(scripts/plot_synthetic_scatter.py):
  - filled dots without a white edge, in the group colors;
  - the OLS fit and the row labels in black;
  - a legend of the method groups below the panels.
The dots are larger and less transparent than there (DOTS), because a panel holds 60 to 600 points instead of
4,410. The default style of panel() is "legacy" (white-edged points and a fit in the method color).

A negative R2(1:1) in the metric box prints a real minus sign, not a hyphen. The uncalibrated errors print as
MAE_{1:1} and RMSE_{1:1}, next to MAE_fit and RMSE_fit.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import plot_ecosense_timeseries as pet    # noqa: E402  (METHODS, colors, scale, rcParams)

import matplotlib.pyplot as plt           # noqa: E402
from matplotlib.patches import Ellipse, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

GROUPS_DIR = REPO / "runs" / "summary" / "exp14_17" / "trap_groups"
GROUP_ROWS = [("all", "All"), ("deciduous", "Deciduous"), ("mixed_conifer", "Mixed/coniferous")]
# (target, trap group it is scored on, display name), the paper's basis
REFERENCE_COLS = [("LT", "deciduous", "LT-LAI"), ("DHP", "all", "DHP-LAI"),
                  ("HDHP", "all", "HDHP-LAI")]
REF_COL = {"HDHP": "HDHP_sub", "DHP": "DHPLAI", "LT": "LTLAI"}
ICON = {"deciduous": ["d", "d"], "mixed_conifer": ["c", "d"],
        "all": ["d", "d", "+", "c", "d"]}
ICON_FILL, ICON_EDGE = "#d9d9d9", "#555555"
# Printed sizes in pt (the figure is drawn at its printed width, the manuscript's \linewidth).
TEXT_WIDTH_IN = 16.0 / 2.54
FS_TITLE, FS_ROW, FS_AXLABEL, FS_TICK = 10.0, 9.5, 9.5, 8.5
# Metric-box fonts, tried from the largest down. The first at which every box clears the 1:1
# line by BOX_CLEARANCE (axes fraction, about 2 pt) is kept, because the box sits in the
# corner below the line that no point reaches.
FS_BOX = (8.0, 7.75, 7.5, 7.25, 7.0, 6.75, 6.5, 6.25, 6.0)
BOX_CLEARANCE = 0.015
# tight_layout pads in units of the font size, and the margin of the saved figure in inches
TIGHT = dict(pad=0.15, h_pad=0.6, w_pad=0.8)
PAD_IN = 0.02
# Both layouts, in the style of fig:synthetic-scatter: dots without edge, black fit, and a legend of
# the method groups (the labels of plot_synthetic_scatter.GROUP_COLOR) below the panels.
DOTS = dict(s=8, alpha=0.6, lw=0)
LEGEND_IN = 0.34
METHOD_GROUP = {"Gap-fraction baseline": "gap-fraction baseline", "Feature-MLP": "hand-crafted features",
                "Random Forest": "hand-crafted features", "PointNet++": "raw-point encoder",
                "PointNet": "raw-point encoder", "KPConv": "raw-point encoder"}


def draw_icon(ax, kinds: list[str]) -> None:
    """Small trees on a white card, upper-left, in axes coordinates.

    d = broadleaf tree (round crown), c = conifer (triangular crown), + = plus sign.
    The card stays inside the corner that no scatter reaches, left of x = 0.22.
    """
    x0, base = 0.028, 0.888
    w, gap, plus_w = 0.040, 0.008, 0.030
    trunk_w, trunk_h, crown_h = 0.008, 0.018, 0.050
    total = sum(plus_w if k == "+" else w + gap for k in kinds) - gap
    ax.add_patch(FancyBboxPatch((x0 - 0.010, base - 0.010), total + 0.020,
                                trunk_h + crown_h + 0.022,
                                boxstyle="round,pad=0,rounding_size=0.012",
                                transform=ax.transAxes, fc="white", ec="#c8c8c8", lw=0.6,
                                alpha=0.95, zorder=5.5))
    x = x0
    for k in kinds:
        if k == "+":
            ax.text(x + plus_w / 2 - gap / 2, base + (trunk_h + crown_h) / 2, "+",
                    transform=ax.transAxes, ha="center", va="center", fontsize=7.5,
                    color=ICON_EDGE, zorder=6)
            x += plus_w
            continue
        ax.add_patch(Rectangle((x + (w - trunk_w) / 2, base), trunk_w, trunk_h,
                               transform=ax.transAxes, fc=ICON_EDGE, ec="none", zorder=6))
        if k == "d":
            ax.add_patch(Ellipse((x + w / 2, base + trunk_h + crown_h / 2 - 0.003), w,
                                 crown_h, transform=ax.transAxes, fc=ICON_FILL,
                                 ec=ICON_EDGE, lw=0.6, zorder=6))
        else:
            ax.add_patch(Polygon([(x + 0.002, base + trunk_h * 0.6),
                                  (x + w - 0.002, base + trunk_h * 0.6),
                                  (x + w / 2, base + trunk_h + crown_h)], closed=True,
                                 transform=ax.transAxes, fc=ICON_FILL, ec=ICON_EDGE,
                                 lw=0.6, zorder=6))
        x += w + gap


def metric_box(ax, r: pd.Series, fontsize: float):
    a, b = float(r["fit_slope"]), float(r["fit_intercept"])
    r2_1to1 = f"{r['r2']:.2f}".replace("-", "\N{MINUS SIGN}")
    return ax.text(0.972, 0.030,
                   f"$\\mathbf{{uncalibrated}}$\n"
                   f"$R^2_{{1:1}}$ = {r2_1to1}\n"
                   f"$\\mathrm{{MAE}}_{{1:1}}$ = {r['mae']:.2f}\n"
                   f"$\\mathbf{{calibrated}}$\n"
                   f"$R^2_{{fit}}$ = {r['fit_r2']:.2f}\n"
                   f"$y_{{fit}} = {a:.2f}\\,x {b:+.2f}$",
                   transform=ax.transAxes, va="bottom", ha="right", fontsize=fontsize,
                   color=pet.INK, linespacing=1.20, zorder=5,
                   bbox=dict(boxstyle="round,pad=0.20", facecolor="white",
                             edgecolor="#c8c8c8", linewidth=0.6, alpha=0.95))


def box_margins(fig, boxes) -> float:
    """Smallest distance of a metric box below the 1:1 line, in axes fraction, as printed.

    The boxes are measured with the PDF renderer: the Agg canvas at its 130 dpi
    lays out the mathtext lines of the box up to 25 % taller than the PDF does, which held
    the box font below the size the panel has room for."""
    import io
    from matplotlib.backends.backend_pdf import PdfFile, RendererPdf
    fig.canvas.draw()                                   # applies the equal aspect
    dpi = fig.dpi
    w, h = fig.get_size_inches()
    rend = RendererPdf(PdfFile(io.BytesIO()), 72, h * 72, w * 72)
    fig.set_dpi(72)                                     # display units = points, as in the PDF
    try:
        out = []
        for ax, t in boxes:
            bb = t.get_window_extent(rend)
            patch = t.get_bbox_patch()
            if patch is not None:                       # the box pad, in units of the font size
                bb = bb.padded(patch.get_boxstyle().pad * t.get_fontsize())
            bb = bb.transformed(ax.transAxes.inverted())
            out.append(bb.x0 - bb.y1)
    finally:
        fig.set_dpi(dpi)
    return min(out)


def square_cells(fig, nrows: int, bottom_in: float = 0.0, **pads) -> None:
    """Fit the figure height so that tight_layout leaves square grid cells: the locked-aspect
    panels then fill the figure width with no slack. bottom_in (inches) stays free under the
    panels, e.g. for a figure legend; pads default to TIGHT."""
    pads = {**TIGHT, **pads}
    w = fig.get_size_inches()[0]
    for _ in range(8):
        h = fig.get_size_inches()[1]
        fig.tight_layout(rect=(0, bottom_in / h, 1, 1), **pads)
        cell = fig.axes[0].get_position(original=True)
        excess = cell.height * h - cell.width * w        # inches per row
        if abs(excess) < 1e-3:
            return
        fig.set_size_inches(w, h - nrows * excess)
    raise SystemExit("the figure height did not converge to square panels")


def panel(ax, d: pd.DataFrame, r: pd.Series, col: str, color: str, smax: float,
          style: str = "legacy"):
    x, y = d[col].to_numpy(), d["model_LAI"].to_numpy()
    ax.plot([0, smax], [0, smax], ls="--", lw=0.9, color="#888888", zorder=1)
    a, b = float(r["fit_slope"]), float(r["fit_intercept"])
    xr = np.linspace(float(x.min()), float(x.max()), 10)
    if style == "dots":                # the style of fig:synthetic-scatter
        ax.scatter(x, y, color=color, zorder=3, **DOTS)
        ax.plot(xr, a * xr + b, color=pet.INK, lw=1.1, zorder=4)
    else:                              # the "legacy" style
        ax.scatter(x, y, s=10, color=color, alpha=0.75, lw=0.4, edgecolor="white", zorder=3)
        ax.plot(xr, a * xr + b, color=color, lw=1.2, zorder=2)
    ax.set_xlim(0, smax)
    ax.set_ylim(0, smax)
    ticks = list(range(0, int(smax) + 1, 5))      # = pet.SCATTER_TICKS on the 0-21 scale
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.tick_params(labelsize=FS_TICK, length=3, pad=2)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color=pet.GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def draw(layout: str, out: Path, fit_scale: bool = False) -> None:
    res = pd.read_csv(GROUPS_DIR / "results_groups_long.csv")
    res = res[res.woody_variant == "mean (primary)"].set_index(["model", "trap_group", "target"])
    methods = pet.METHODS
    if layout == "groups":
        # one row per method, one column per group (GROUP_ROWS keeps its name for the
        # generators that import it as a name lookup)
        cells = [[(m, g, "HDHP") for g, _ in GROUP_ROWS] for m in methods]
    else:
        cells = [[(m, g, t) for t, g, _ in REFERENCE_COLS] for m in methods]
    data = {}
    for row in cells:
        for m, g, t in row:
            data[(m["key"], g, t)] = pd.read_csv(GROUPS_DIR / g / "pairs" / f"{m['key']}_{t}.csv")
    worst = max(float(max(d[REF_COL[t]].max(), d["model_LAI"].max()))
                for (k, g, t), d in data.items())
    smax = pet.SCATTER_MAX
    if worst > smax:
        if not fit_scale:
            raise SystemExit(f"largest value {worst:.2f} exceeds the shared scale {smax}")
        smax = float(np.ceil(worst)) + 1.0
        print(f"--fit-scale: largest value {worst:.2f} exceeds the shared scale "
              f"{pet.SCATTER_MAX}; this figure uses 0-{smax:g}")

    fig, axes = plt.subplots(len(cells), 3, figsize=(TEXT_WIDTH_IN, TEXT_WIDTH_IN),
                             squeeze=False, sharex=True, sharey=True)
    boxes = []
    for i, row in enumerate(cells):
        for j, (m, g, t) in enumerate(row):
            ax = axes[i, j]
            r = res.loc[(m["key"], g, t)]
            panel(ax, data[(m["key"], g, t)], r, REF_COL[t], m["color"], smax, style="dots")
            boxes.append((ax, metric_box(ax, r, FS_BOX[0])))
            draw_icon(ax, ICON[g])
            name = GROUP_ROWS[j][1] if layout == "groups" else REFERENCE_COLS[j][2]
            if i == 0:
                ax.set_title(f"{name} ($n={int(r['n'])}$)", fontsize=FS_TITLE,
                             color=pet.INK, pad=4)
            if j == 0:
                ax.set_ylabel(f"{m['label']}\npredicted LAI", fontsize=FS_ROW,
                              color=pet.INK, labelpad=3)
            if i == len(cells) - 1:
                ax.set_xlabel("HDHP-LAI" if layout == "groups" else "reference LAI",
                              fontsize=FS_AXLABEL, labelpad=3)
    for ax in axes.ravel():
        ax.label_outer()
    # legend of the method groups below the panels, as in fig:synthetic-scatter
    from matplotlib.lines import Line2D
    square_cells(fig, len(cells), bottom_in=LEGEND_IN)
    handles = [Line2D([], [], ls="", marker="o", ms=5, mfc=m["color"], mec="none", alpha=0.8)
               for m in methods]
    fig.legend(handles, [METHOD_GROUP[m["label"]] for m in methods], loc="lower center",
               ncol=len(methods), frameon=False, fontsize=9.0, bbox_to_anchor=(0.5, 0.0),
               handletextpad=0.3, columnspacing=1.6)
    for fs in FS_BOX:                 # the boxes sit inside the panels: the layout stays
        for _, t in boxes:
            t.set_fontsize(fs)
        margin = box_margins(fig, boxes)
        if margin > BOX_CLEARANCE:
            break
    else:
        raise SystemExit("a metric box crosses the 1:1 line at every font size tried")
    w, h = fig.get_size_inches()
    print(f"largest value {worst:.2f} <= {smax}; tightest box margin {margin:.3f} "
          f"(box font {fs} pt); figure {w:.2f} x {h:.2f} in")
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), pad_inches=PAD_IN,
                    dpi=300 if ext == "png" else None)
    plt.close(fig)
    print(f"wrote {out}.{{pdf,png}}")


def main() -> None:
    global GROUPS_DIR
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", choices=["groups", "references"], default="groups")
    ap.add_argument("--groups-dir", default=str(GROUPS_DIR),
                    help="output of scripts/make_table_trap_groups.py to read")
    ap.add_argument("--outdir", default=None, help="default: <groups-dir>/paper")
    ap.add_argument("--fit-scale", action="store_true",
                    help="widen the shared 0-21 LAI scale to the data instead of stopping "
                         "when a value exceeds it")
    args = ap.parse_args()
    GROUPS_DIR = Path(args.groups_dir)
    outdir = Path(args.outdir) if args.outdir else GROUPS_DIR / "paper"
    outdir.mkdir(parents=True, exist_ok=True)
    stem = "fig_ecosense_scatter_groups_hdhp" if args.layout == "groups" \
        else "fig_ecosense_scatter_references"
    draw(args.layout, outdir / stem, fit_scale=args.fit_scale)


if __name__ == "__main__":
    main()
