#!/usr/bin/env python
"""Predicted against label LAI on the held-out synthetic stands, all eight trained models (appendix figure).

The synthetic counterpart of fig:eco-scatter-grid, for fig:synthetic-scatter. Part 1 shows the total LAI of each
prediction column, part 2 the partial LAI of each 2 m height bin of the vertical profile. Both are uncalibrated, on the
test partition of v2_foliage_max75_zshift with its augmentation variants (n = 4,410 columns, 110,250 bins), the n of
tab:synthetic, and the panels follow the paper's scatter figures (scripts/plot_ecosense_scatter_grid.py): the
printed width of 16 cm, one shared scale with a locked aspect per part, the dashed 1:1 line, the OLS fit of prediction
on label, and the metric box of plot_ecosense_scatter_groups.metric_box (R2(1:1) and MAE uncalibrated, R2(fit) and
the fitted line). Both parts draw their points as dots in the model-group colors, with the model-group legend below
the panels and no density color bar. In both parts each row holds one model group (cells()). The hand-crafted-feature
models fill two of three panels in the first row, so the empty cell is the top right one.

The metric boxes sit in the lower right corner, where the other scatter figures put them (BOX_CORNER), and both parts
print them at FS_SYNTH = 6.5 pt. The 1:1 line is a hard limit; the fit line is only checked and reported: at 6.5 pt
the box touches the end of the fit line in the Random Forest panels (total: at its corner, profile: about 2 LAI units
of the line), and keeping every fit line clear would need 6.0 pt.

Every metric drawn is checked against runs/summary/exp21_23/v2_foliage_max75_zshift/results_long.csv (the values of
tab:synthetic) and the script stops on a difference above 5e-4.

Inputs   runs/v2_foliage_max75_zshift_exp21*/eval/predictions_total.csv and predictions_profile.npz (the Random
         Forest: runs/v2_foliage_max75_zshift_exp21b_baselines/random_forest/eval/)
         runs/summary/exp21_23/v2_foliage_max75_zshift/results_long.csv
Outputs  runs/summary/exp21_23/v2_foliage_max75_zshift_paper/synthetic_scatter/
             fig_synthetic_scatter_total.{pdf,png}      part 1
             fig_synthetic_scatter_profile.{pdf,png}    part 2
             metrics.csv                                the drawn metrics next to results_long.csv
Run with the project env from the repo root:
    python scripts/plot_synthetic_scatter.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_ecosense_scatter_groups as pesg  # noqa: E402  (metric_box, box_margins, square_cells, sizes)
import plot_ecosense_timeseries as pet       # noqa: E402  (INK, GRID, rcParams)

import matplotlib.pyplot as plt              # noqa: E402
from matplotlib.lines import Line2D          # noqa: E402

RUNS = REPO / "runs"
RESULTS = RUNS / "summary/exp21_23/v2_foliage_max75_zshift/results_long.csv"
OUT = RUNS / "summary/exp21_23/v2_foliage_max75_zshift_paper/synthetic_scatter"
# The eight trained models in the paper's model order.
MODELS = [
    ("exp21d", "Feature-MLP", "hand-crafted features", "v2_foliage_max75_zshift_exp21d_feature_mlp/eval"),
    ("exp21b", "Random Forest", "hand-crafted features", "v2_foliage_max75_zshift_exp21b_baselines/random_forest/eval"),
    ("exp21", "PointNet++", "raw-point encoder", "v2_foliage_max75_zshift_exp21/eval"),
    ("exp21a", "PointNet", "raw-point encoder", "v2_foliage_max75_zshift_exp21a_pointnetsimple/eval"),
    ("exp21c", "KPConv", "raw-point encoder", "v2_foliage_max75_zshift_exp21c_kpconv/eval"),
    ("exp21e", "Fusion-A", "fusion", "v2_foliage_max75_zshift_exp21e_pointnetpp_feature_mlp/eval"),
    ("exp21f", "Fusion-B", "fusion", "v2_foliage_max75_zshift_exp21f_pointnetpp_feature_mlp_optimized_fusion/eval"),
    ("exp21g", "Fusion-C", "fusion", "v2_foliage_max75_zshift_exp21g_pointnetpp_feature_mlp_optimized_fusion_2/eval"),
]
# Darker shades of the model-group palette (plot_paper_figures.GROUP_COLORS), as the point colors of fig:eco-scatter.
GROUP_COLOR = {"hand-crafted features": "#4f8a4a", "raw-point encoder": "#3a6ea5", "fusion": "#7d5ba6"}
N_COLUMNS, N_BINS = 4410, 4410 * 25
NCOLS = 3
LEGEND_IN = 0.34


def cells() -> dict:
    """(row, column) of each model's panel: one row per model group, in the order of GROUP_COLOR (hand-crafted
    features, raw-point encoder, fusion), and the models of a group from the left in the paper's model order."""
    out, used = {}, {}
    for key, _, group, _ in MODELS:
        r = list(GROUP_COLOR).index(group)
        out[key] = (r, used.get(r, 0))
        used[r] = used.get(r, 0) + 1
    assert max(used.values()) <= NCOLS
    return out


def load():
    tot, prof = {}, {}
    for key, _, _, rel in MODELS:
        t = pd.read_csv(RUNS / rel / "predictions_total.csv")
        z = np.load(RUNS / rel / "predictions_profile.npz", allow_pickle=True)
        assert len(t) == N_COLUMNS and z["gt"].shape == (N_COLUMNS, 25), key
        tot[key] = (t["gt_total"].to_numpy(float), t["pred_total"].to_numpy(float))
        prof[key] = (z["gt"].astype(float).ravel(), z["pred"].astype(float).ravel())
    return tot, prof


def metrics(y, p) -> dict:
    e = p - y
    slope, intercept = np.polyfit(y, p, 1)                      # OLS of prediction on label
    return dict(r2=1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2), fit_r2=np.corrcoef(y, p)[0, 1] ** 2,
                mae=np.mean(np.abs(e)), fit_slope=slope, fit_intercept=intercept)


def check(rows: list[dict]) -> pd.DataFrame:
    ref = pd.read_csv(RESULTS)
    ref = ref[ref["domain"] == "synthetic"].set_index(["model", "target"])
    m = pd.DataFrame(rows)
    for col, rc in (("r2", "R2_1to1"), ("fit_r2", "R2_fit"), ("mae", "MAE"), ("fit_slope", "slope")):
        m[f"{rc}_results_long"] = [ref.loc[(k, t), rc] for k, t in zip(m["key"], m["target"])]
        bad = (m[col] - m[f"{rc}_results_long"]).abs() > 5e-4
        if bad.any():
            raise SystemExit(f"{col} differs from results_long.csv:\n{m[bad]}")
    return m


CORNERS = {"lower right": dict(xy=(0.972, 0.030), ha="right", va="bottom"),
           "upper left": dict(xy=(0.028, 0.972), ha="left", va="top")}
BOX_CORNER = "lower right"      # as in the other scatter figures (pesg.metric_box anchors there too)
FS_SYNTH = 6.5                  # box font of both parts (7.25 pt is the largest clear of the 1:1 line)


def box_extents(fig, boxes):
    """Bounding boxes of the metric boxes in axes fraction, measured with the PDF renderer as printed
    (as plot_ecosense_scatter_groups.box_margins does)."""
    import io
    from matplotlib.backends.backend_pdf import PdfFile, RendererPdf
    fig.canvas.draw()
    dpi = fig.dpi
    w, h = fig.get_size_inches()
    rend = RendererPdf(PdfFile(io.BytesIO()), 72, h * 72, w * 72)
    fig.set_dpi(72)
    try:
        out = []
        for ax, t in boxes:
            bb = t.get_window_extent(rend)
            patch = t.get_bbox_patch()
            if patch is not None:
                bb = bb.padded(patch.get_boxstyle().pad * t.get_fontsize())
            out.append(bb.transformed(ax.transAxes.inverted()))
    finally:
        fig.set_dpi(dpi)
    return out


def fit_margin(b, fit) -> float:
    """Distance of the OLS fit line above a lower-right box, in axes fraction (inf if the line ends left of the box).
    fit = (slope, intercept, x_end, smax) in data units; the line rises, so it is lowest over the box at its left edge."""
    a, c, x_end, smax = fit
    if b.x0 * smax >= x_end:
        return float("inf")
    return (a * b.x0 * smax + c) / smax - b.y1


def place_boxes(fig, boxes, points, fits=None, fs_max=None):
    """Put the metric boxes in BOX_CORNER at the largest font of pesg.FS_BOX (at most fs_max) that keeps every box clear
    of the 1:1 line (the axes run 0-smax on both sides, so the line is the diagonal of the axes). The corner is fixed
    (BOX_CORNER), as in the other scatter figures. The OLS fit lines (fits, one (slope, intercept, x_end, smax) per box)
    are only checked: the fourth value returned lists the panels whose fit line runs into the box."""
    spec = CORNERS[BOX_CORNER]
    chosen = None
    for fs in pesg.FS_BOX:
        if fs_max is not None and fs > fs_max:
            continue
        for _, t in boxes:
            t.set_fontsize(fs)
            t.set_position(spec["xy"])
            t.set_ha(spec["ha"])
            t.set_va(spec["va"])
        ext = box_extents(fig, boxes)
        margin = min(b.x0 - b.y1 for b in ext)
        if margin > pesg.BOX_CLEARANCE:
            chosen = (fs, ext)
            break
    if chosen is None:
        raise SystemExit(f"no font of pesg.FS_BOX keeps the metric boxes in the {BOX_CORNER} corner clear of the lines")
    fs, ext = chosen
    hidden = 0
    for b, (u, v) in zip(ext, points):
        hidden += int(((u >= b.x0) & (u <= b.x1) & (v >= b.y0) & (v <= b.y1)).sum())
    touch = [] if fits is None else [i for i, (b, f) in enumerate(zip(ext, fits)) if fit_margin(b, f) <= 0]
    return BOX_CORNER, fs, hidden, touch


def frame(ax, smax: float, step: int):
    ax.plot([0, smax], [0, smax], ls="--", lw=0.9, color="#888888", zorder=1)
    ticks = list(range(0, int(smax) + 1, step))
    ax.set_xlim(0, smax)
    ax.set_ylim(0, smax)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.tick_params(labelsize=pesg.FS_TICK, length=3, pad=2)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color=pet.GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def draw(part: str, data: dict, out: Path, rows: list[dict], fs_max=None, save=True) -> float:
    allv = np.concatenate([np.concatenate(v) for v in data.values()])
    smax = float(np.ceil(allv.max())) + (1.0 if part == "total" else 0.5)
    step = 10 if part == "total" else 5
    cell = cells()
    nrows = len(GROUP_COLOR)
    fig, axes = plt.subplots(nrows, NCOLS, squeeze=False, sharex=True, sharey=True,
                             figsize=(pesg.TEXT_WIDTH_IN, pesg.TEXT_WIDTH_IN * nrows / NCOLS))
    boxes, fits = [], []
    for key, label, group, _ in MODELS:
        ax = axes[cell[key]]
        y, p = data[key]
        frame(ax, smax, step)
        ax.scatter(y, p, s=4, color=GROUP_COLOR[group], alpha=0.35, lw=0, zorder=3, rasterized=True)
        r = metrics(y, p)
        rows.append(dict(key=key, model=label, target=part, n=len(y), **r))
        xr = np.linspace(0, float(y.max()), 10)
        ax.plot(xr, r["fit_slope"] * xr + r["fit_intercept"], color=pet.INK, lw=1.1, zorder=4)
        t = pesg.metric_box(ax, pd.Series(r), pesg.FS_BOX[0])
        t.get_bbox_patch().set_alpha(0.8)                     # the few outliers under a box stay visible
        boxes.append((ax, t))
        fits.append((r["fit_slope"], r["fit_intercept"], float(y.max()), smax))
        ax.set_title(label, fontsize=pesg.FS_TITLE, color=pet.INK, pad=3)
    used = set(cell.values())
    for rc in np.ndindex(axes.shape):
        if rc not in used:
            axes[rc].set_visible(False)
    name = "label total LAI" if part == "total" else "label partial LAI"
    bottom = {c: max(r for r, cc in used if cc == c) for _, c in used}     # lowest panel of each column
    for (r, c) in used:
        ax = axes[r, c]
        if c == 0:
            ax.set_ylabel(name.replace("label", "predicted"), fontsize=pesg.FS_AXLABEL, labelpad=2)
        if r == bottom[c]:
            ax.set_xlabel(name, fontsize=pesg.FS_AXLABEL, labelpad=2)
            ax.xaxis.set_tick_params(labelbottom=True)
    pesg.square_cells(fig, nrows, bottom_in=LEGEND_IN)
    handles = [Line2D([], [], ls="", marker="o", ms=5, mfc=c, mec="none", alpha=0.8) for c in GROUP_COLOR.values()]
    fig.legend(handles, list(GROUP_COLOR), loc="lower center", ncol=3, frameon=False, fontsize=9.0,
               bbox_to_anchor=(0.5, 0.0), handletextpad=0.3, columnspacing=1.6)
    points = [(data[k][0] / smax, data[k][1] / smax) for k, *_ in MODELS]    # axes fraction, in the order of boxes
    corner, fs, hidden, touch = place_boxes(fig, boxes, points, fits, fs_max)
    if not save:
        plt.close(fig)
        return fs
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), pad_inches=pesg.PAD_IN, dpi=300 if ext == "png" else None,
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    w, h = fig.get_size_inches()
    plt.close(fig)
    print(f"wrote {out}.{{pdf,png}}: {w * 2.54:.1f} x {h * 2.54:.1f} cm, scale 0-{smax:g}, boxes {corner} at "
          f"{fs} pt, {hidden} of {sum(len(u) for u, _ in points)} points under a box; fit line into the box: "
          f"{', '.join(MODELS[i][1] for i in touch) or 'none'}")
    return fs


def main():
    tot, prof = load()
    rows: list[dict] = []
    draw("total", tot, OUT / "fig_synthetic_scatter_total", rows, fs_max=FS_SYNTH)
    draw("profile", prof, OUT / "fig_synthetic_scatter_profile", rows, fs_max=FS_SYNTH)
    m = check(rows)
    m.to_csv(OUT / "metrics.csv", index=False)
    print(m[["model", "target", "n", "r2", "fit_r2", "mae", "fit_slope"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
