#!/usr/bin/env python
"""ECOSENSE scatter grid: five methods against HDHP-LAI, by litter-trap group.

Appendix figure fig:eco-scatter-grid. Rows are five methods (METHODS: gap fraction,
Random Forest, Feature-MLP, PointNet++, KPConv); columns are the litter-trap groups in
the paper's order: all 24 traps, the 15 deciduous and the 9 mixed/coniferous traps.
The points are colored by trap group (the colors of fig:gapfactor), so the column over
all traps shows where each group lies. The panels follow the paper's scatter figures
(scripts/plot_ecosense_scatter_groups.py): one shared 0-21 LAI scale with a locked
aspect, the dashed 1:1 line, the OLS fit of prediction on reference (black here,
because color carries the trap group), and the same metric box, which states
R2(1:1) and MAE (uncalibrated) and R2(fit) and the fitted line (calibrated, fitted
within each group).

The layout is drawn at its printed size (\\linewidth of the manuscript, 16 cm), so
the font sizes below are the printed ones and match fig:eco-scatter. The panels fill that
width and the figure height follows the number of rows
(plot_ecosense_scatter_groups.square_cells), with the fonts, panel style and metric-box
check of plot_ecosense_scatter_groups.py; three rows fit a page with a caption.
scripts/make_paper_v2_ecosense.py draws this figure for the second model generation.

Inputs   runs/summary/exp14_17/trap_groups/<group>/pairs/<key>_HDHP.csv and
         results_groups_long.csv (scripts/make_table_trap_groups.py)
         (--groups-dir replaces runs/summary/exp14_17/trap_groups, e.g. by the view-cone
         variant runs/summary/exp14_17/trap_groups_cone)
Output   runs/summary/exp14_17/trap_groups/paper/fig_ecosense_scatter_grid_hdhp.{pdf,png}
         (--outdir, default <groups-dir>/paper)

A value above the shared scale stops the script; with --fit-scale the scale is
widened to the data instead (0 to ceil(max) + 1 LAI), as for the view-cone variant.

Run with the project env:
    python scripts/plot_ecosense_scatter_grid.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import plot_ecosense_scatter_groups as pesg   # noqa: E402  (metric_box, box_margins)
import plot_ecosense_timeseries as pet        # noqa: E402  (scale, ticks, ink, rcParams)
import plot_paper_figures as ppf              # noqa: E402  (model labels)

import matplotlib.pyplot as plt               # noqa: E402
from matplotlib.lines import Line2D           # noqa: E402

GROUPS_DIR = REPO / "runs" / "summary" / "exp14_17" / "trap_groups"
METHODS = ["plot_gap", "exp16b", "exp16d", "exp16", "exp16c"]
COLUMNS = [("all", "All"), ("deciduous", "Deciduous"), ("mixed_conifer", "Mixed/coniferous")]
# The trap-group colors of fig:gapfactor (scripts/plot_gap_fraction_factor.py).
GROUP_COLOR = {"deciduous": "#2a78d6", "mixed_conifer": "#eb6834"}
GROUP_LEGEND = {"deciduous": "deciduous positions",
                "mixed_conifer": "mixed/coniferous positions"}
# Printed sizes in pt (the figure is drawn at its printed width), as in fig:eco-scatter.
WIDTH_IN = pesg.TEXT_WIDTH_IN
FS_TITLE, FS_ROW, FS_AXLABEL, FS_TICK = pesg.FS_TITLE, pesg.FS_ROW, pesg.FS_AXLABEL, pesg.FS_TICK
FS_LEGEND = 9.0
FS_BOX = pesg.FS_BOX
LEGEND_IN = 0.30            # height kept free under the panels for the legend
# Tick labels only on the outer panels: the rows share one scale, and the room saved goes
# to the panels, so the metric box clears the 1:1 line at a larger printed size.


def load() -> tuple[dict, pd.DataFrame]:
    res = pd.read_csv(GROUPS_DIR / "results_groups_long.csv")
    res = res[(res.woody_variant == "mean (primary)") & (res.target == "HDHP")]
    res = res.set_index(["model", "trap_group"])
    data = {}
    for k in METHODS:
        for g, _ in COLUMNS:
            d = pd.read_csv(GROUPS_DIR / g / "pairs" / f"{k}_HDHP.csv")
            d = d.dropna(subset=["HDHP_sub", "model_LAI"])
            n = int(res.loc[(k, g), "n"])
            if len(d) != n:
                raise SystemExit(f"{k}/{g}: {len(d)} pairs but n = {n} in results_groups_long")
            if g != "all" and set(d["trap_group"]) != {g}:
                raise SystemExit(f"{k}/{g}: pairs hold traps of another group")
            data[(k, g)] = d
    return data, res


def metric_box(ax, r: pd.Series, fontsize: float):
    """pesg.metric_box with a tighter pad and line spacing, set closer to the corner;
    the content is unchanged. The spacing is 1.15, so that the subscript of R2(1:1)
    clears the MAE line under it."""
    t = pesg.metric_box(ax, r, fontsize)
    t.set_linespacing(1.15)
    t.set_position((0.985, 0.017))
    t.get_bbox_patch().set_boxstyle("round,pad=0.14")
    return t


def panel(ax, d: pd.DataFrame, r: pd.Series, smax: float) -> None:
    ax.plot([0, smax], [0, smax], ls="--", lw=0.9, color="#888888", zorder=1)
    for g in ("deciduous", "mixed_conifer"):
        s = d[d["trap_group"] == g]
        if len(s):
            ax.scatter(s["HDHP_sub"], s["model_LAI"], s=10, color=GROUP_COLOR[g], alpha=0.75,
                       lw=0.4, edgecolor="white", zorder=3)
    a, b = float(r["fit_slope"]), float(r["fit_intercept"])
    xr = np.linspace(float(d["HDHP_sub"].min()), float(d["HDHP_sub"].max()), 10)
    ax.plot(xr, a * xr + b, color=pet.INK, lw=1.2, zorder=4)
    ticks = list(range(0, int(smax) + 1, 5))      # = pet.SCATTER_TICKS on the 0-21 scale
    ax.set_xlim(0, smax)
    ax.set_ylim(0, smax)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.tick_params(labelsize=FS_TICK, length=3, pad=2)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color=pet.GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def draw(out: Path, fit_scale: bool = False) -> None:
    data, res = load()
    smax = pet.SCATTER_MAX
    worst = max(float(max(d["HDHP_sub"].max(), d["model_LAI"].max())) for d in data.values())
    if worst > smax:
        if not fit_scale:
            raise SystemExit(f"largest value {worst:.2f} exceeds the shared scale {smax}")
        smax = float(np.ceil(worst)) + 1.0
        print(f"--fit-scale: largest value {worst:.2f} exceeds the shared scale "
              f"{pet.SCATTER_MAX}; this figure uses 0-{smax:g}")
    nrows = len(METHODS)
    fig, axes = plt.subplots(nrows, len(COLUMNS), squeeze=False, sharex=True, sharey=True,
                             figsize=(WIDTH_IN, WIDTH_IN * nrows / len(COLUMNS)))
    boxes = []
    for i, k in enumerate(METHODS):
        for j, (g, name) in enumerate(COLUMNS):
            ax, r = axes[i, j], res.loc[(k, g)]
            panel(ax, data[(k, g)], r, smax)
            boxes.append((ax, metric_box(ax, r, FS_BOX[0])))
            if i == 0:
                ax.set_title(f"{name} ($n={int(r['n'])}$)", fontsize=FS_TITLE,
                             color=pet.INK, pad=4)
            if j == 0:
                ax.set_ylabel(f"{ppf.MODEL_LABEL.get(k, k)}\npredicted LAI",
                              fontsize=FS_ROW, color=pet.INK, labelpad=3)
            if i == nrows - 1:
                ax.set_xlabel("HDHP-LAI", fontsize=FS_AXLABEL, labelpad=3)
    for ax in axes.ravel():
        ax.label_outer()
    handles = [Line2D([], [], ls="", marker="o", ms=5.5, mfc=GROUP_COLOR[g], mec="white",
                      mew=0.4, alpha=0.9) for g in GROUP_COLOR]
    fig.legend(handles, [GROUP_LEGEND[g] for g in GROUP_COLOR], loc="lower center",
               ncol=2, frameon=False, fontsize=FS_LEGEND, bbox_to_anchor=(0.5, 0.0),
               handletextpad=0.3, columnspacing=1.6)
    pesg.square_cells(fig, nrows, bottom_in=LEGEND_IN)
    for fs in FS_BOX:                 # the boxes sit inside the panels: the layout stays
        for _, t in boxes:
            t.set_fontsize(fs)
        margin = pesg.box_margins(fig, boxes)
        if margin > pesg.BOX_CLEARANCE:
            break
    else:
        raise SystemExit("a metric box crosses the 1:1 line at every font size tried")
    w, h = fig.get_size_inches()
    print(f"largest value {worst:.2f} <= {smax}; tightest box margin {margin:.3f} "
          f"(box font {fs} pt); figure {w:.2f} x {h:.2f} in")
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), pad_inches=pesg.PAD_IN,
                    dpi=300 if ext == "png" else None)
    plt.close(fig)
    print(f"wrote {out}.{{pdf,png}}")


def main() -> None:
    global GROUPS_DIR
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups-dir", default=str(GROUPS_DIR),
                    help="output of scripts/make_table_trap_groups.py to read")
    ap.add_argument("--outdir", default=None, help="default: <groups-dir>/paper")
    ap.add_argument("--fit-scale", action="store_true",
                    help="widen the shared 0-21 LAI scale to the data instead of stopping "
                         "when a value exceeds it")
    args = ap.parse_args()
    GROUPS_DIR = Path(args.groups_dir)
    outdir = Path(args.outdir) if args.outdir else GROUPS_DIR / "paper"
    draw(outdir / "fig_ecosense_scatter_grid_hdhp", fit_scale=args.fit_scale)


if __name__ == "__main__":
    main()
