#!/usr/bin/env python
"""ECOSENSE transfer R² figure with the uncalibrated column drawn to its full range.

``plot_paper_figures.py`` clips every uncalibrated R²(1:1) bar at -1.05 and
prints the exact value beside it, which keeps the range near zero readable but
hides how far below zero the raw-point encoders fall. This generator draws the
same figure as its ``fig_transfer_r2`` without that clip: every uncalibrated bar
reaches its true value, down to the most negative one, and still prints it. The
calibrated column is drawn exactly as ``plot_paper_figures.py`` draws it.

Layout
------
One row per ECOSENSE reference (DHP-LAI, LT-LAI, HDHP-LAI) and two columns,
R²(1:1) uncalibrated and R²(fit) calibrated, as in fig_transfer_r2. Each column
keeps one y scale down its three rows, so the references can be compared down a
column; a per-row scale would draw an R²(1:1) of -3.8 as long as one of -15.

Headroom
--------
The value labels are rotated 90 degrees and sit beyond the end of their bar, so
they extend past the data. ``plot_paper_figures.py`` pads both ends of an axis by
the longest label, as a fraction of the data range. Over a range of 16 R² units
that leaves a quarter of each panel empty above zero, where only four-character
labels sit. Here the limits of the uncalibrated column are solved from the
rendered label extents instead: the smallest shared range in which every bar
and every label fits, plus a margin of MARGIN at each end.

Inputs
------
    <results-dir>/results_long.csv    R2_1to1 and R2_fit per model and reference

Outputs  (<outdir>/)
--------------------
    <stem>.{pdf,png}                  default stem fig_transfer_r2_fullrange

Imports the palette, model labels, font scale, bar panel, legend and save
helpers from scripts/plot_paper_figures.py. Its bar panel clips only a metric
named ``R2_1to1``, so the uncalibrated values are passed under the column name
FULL; a check after drawing stops the script if any bar is drawn shorter than
its value, so a change to that clipping rule cannot pass silently.

Run with the project env:
    python \
        scripts/plot_transfer_r2_fullrange.py \
        --results-dir runs/summary/exp14_17/new_foliage_max75 \
        --outdir runs/summary/exp14_17/new_foliage_max75_paper_nofusion_nopointnet \
        --exclude exp17 exp17b exp17d exp16e exp16f exp16g exp16a
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
sys.path.insert(0, str(Path(__file__).resolve().parent))

import plot_paper_figures as ppf  # noqa: E402  (palette, labels, _bar_panel, _legend, _save)

import matplotlib.pyplot as plt  # noqa: E402  (after ppf pins the Agg backend)

# A copy of R2_1to1 under another name. plot_paper_figures._bar_panel clips a
# metric only when it is called "R2_1to1", so this copy is drawn in full.
FULL = "R2_1to1_full"
# Free space between the outermost value label and the axis edge, as a fraction
# of the axis range.
MARGIN = 0.02
UNCAL_TITLE = dict(ppf.COLS_SKILL)["R2_1to1"]
CAL_TITLE = dict(ppf.COLS_SKILL)["R2_fit"]


def load(results_dir: Path, exclude: list[str] | None) -> pd.DataFrame:
    """ECOSENSE rows of the long results, with the unclipped copy of R2_1to1."""
    df = pd.read_csv(results_dir / "results_long.csv")
    df = df[df.domain == "ecosense"].copy()
    if exclude:
        before = df.model.nunique()
        df = df[~df.model.isin(exclude)].copy()
        print(f"excluded {before - df.model.nunique()} model(s): {' '.join(exclude)}")
    df["group"] = df["group"].replace(ppf.GROUP_REMAP)
    df[FULL] = df["R2_1to1"]
    return df


def check_unclipped(ax, sub: pd.DataFrame) -> None:
    """Stop if any bar of the panel is drawn shorter than the value it stands for."""
    heights = np.sort([p.get_height() for p in ax.patches])
    values = np.sort(sub[FULL].to_numpy(dtype=float))
    if len(heights) != len(values) or not np.allclose(heights, values):
        raise SystemExit(
            "a bar is drawn shorter than its value: plot_paper_figures._bar_panel "
            f"now clips the metric {FULL!r} as well, so this figure would be clipped")


def fit_column(axes, renderer) -> tuple[float, float]:
    """Smallest y range, shared by one column, that holds every bar and label.

    A label is anchored at a fixed data height beyond its bar end, but its
    extent in data units grows with the axis range, because its size is fixed
    on the page. Each label of height ``f`` (a fraction of the axis height)
    therefore asks for ``y + f * span`` at the top or ``y - f * span`` at the
    bottom, and the range is the fixed point of that condition. It converges
    because the label fractions sum to far less than one.
    """
    top = bottom = 0.0
    ups, downs = [], []
    for ax in axes:
        ax_px = ax.get_window_extent(renderer).height
        for p in ax.patches:          # bars run from 0 to their height
            top, bottom = max(top, p.get_height()), min(bottom, p.get_height())
        for t in ax.texts:            # the value labels, one per bar
            frac = t.get_window_extent(renderer).height / ax_px
            y = t.get_position()[1]
            (ups if t.get_va() == "bottom" else downs).append((y, frac))
    span = (top - bottom) or 1.0
    for _ in range(100):
        hi = max([top] + [y + f * span for y, f in ups]) + MARGIN * span
        lo = min([bottom] + [y - f * span for y, f in downs]) - MARGIN * span
        if abs((hi - lo) - span) <= 1e-9 * span:
            break
        span = hi - lo
    for ax in axes:
        ax.set_ylim(lo, hi)
    return lo, hi


def figure(df: pd.DataFrame, outdir: Path, stem: str, suptitle: str,
           figsize=(10, 11)) -> None:
    rows = ppf._eco_rows(df)
    fig, axes = plt.subplots(len(rows), 2, figsize=figsize,
                             sharex="col", squeeze=False)
    cal_wants = []
    for r, (tgt, rlabel) in enumerate(rows):
        sub = df[df.target == tgt]
        last = r == len(rows) - 1
        ppf._bar_panel(axes[r, 0], sub, FULL, ref=None,
                       title=UNCAL_TITLE if r == 0 else "", show_xticklabels=last)
        check_unclipped(axes[r, 0], sub)
        cal_wants.append(ppf._bar_panel(axes[r, 1], sub, "R2_fit", ref=None,
                                        title=CAL_TITLE if r == 0 else "",
                                        show_xticklabels=last))
        axes[r, 0].set_ylabel(rlabel, fontsize=ppf.FS_AXLABEL, fontweight="bold")
    # Calibrated column: one scale down the column, exactly as _grid shares it.
    lo, hi = min(w[0] for w in cal_wants), max(w[1] for w in cal_wants)
    for r in range(len(rows)):
        axes[r, 1].set_ylim(lo, hi)
    fig.suptitle(suptitle, fontsize=ppf.FS_SUPTITLE, fontweight="bold", y=0.99)
    ppf._legend(fig, set(df.group))
    # The label fractions depend on the final axis heights, so lay out first and
    # fit afterwards; the second pass absorbs the change in y tick label width.
    renderer = fig.canvas.get_renderer()
    for _ in range(2):
        fig.tight_layout(rect=(0, 0.04, 1, 0.97))
        lo, hi = fit_column(axes[:, 0], renderer)
    print(f"uncalibrated column y range: {lo:.2f} to {hi:.2f}")
    ppf._save(fig, str(outdir / stem))


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="new_foliage_max75")
    ap.add_argument("--results-dir", default=None,
                    help="directory holding results_long.csv. "
                         "Default: runs/summary/<dataset>/")
    ap.add_argument("--outdir", default=None,
                    help="default: runs/summary/<dataset>_paper/")
    ap.add_argument("--stem", default="fig_transfer_r2_fullrange",
                    help="output file stem (without extension)")
    ap.add_argument("--suptitle",
                    default="Coefficient of determination on real ECOSENSE data")
    ap.add_argument("--exclude", nargs="*", default=None,
                    help="model keys to leave out, e.g. the return-channel ablation "
                         "(exp17 exp17b exp17d), the fusion runs (exp16e exp16f "
                         "exp16g) and the PointNet control (exp16a)")
    args = ap.parse_args()

    resdir = Path(args.results_dir) if args.results_dir \
        else RUNS / "summary" / args.dataset
    outdir = Path(args.outdir) if args.outdir \
        else RUNS / "summary" / f"{args.dataset}_paper"
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"reading results from {resdir / 'results_long.csv'}")
    df = load(resdir, args.exclude)
    print(f"{df.model.nunique()} methods: {' '.join(sorted(df.model.unique()))}")
    figure(df, outdir, args.stem, args.suptitle)
    print("Done. Output in", outdir)


if __name__ == "__main__":
    main()
