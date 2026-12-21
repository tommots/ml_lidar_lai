#!/usr/bin/env python
"""Return-channel ablation R² figure with the uncalibrated column at full range.

``plot_return_channels.py`` clips every uncalibrated R²(1:1) bar at -1.05 and
prints the exact value beside it. This generator draws the same paired-bar
figure as its ``fig_return_channels_r2`` without that clip: every uncalibrated
bar reaches its true value and still prints it. It is the counterpart of
``plot_transfer_r2_fullrange.py``, and the two figures follow one convention.

Layout
------
As fig_return_channels_r2: one row per target (synthetic total LAI, DHP-LAI,
LT-LAI, HDHP-LAI) and two columns, R²(1:1) uncalibrated and R²(fit) calibrated.
Each model is a pair of bars, with the return channels (left) and without them
(right).

Scales
------
- The three ECOSENSE rows of the uncalibrated column share one y scale, so an
  R²(1:1) of -3.8 is drawn shorter than one of -8.6. ``--per-panel`` gives each
  of the three its own range instead.
- The synthetic row keeps the range plot_return_channels.py gives it. Its values
  are all positive and never clipped, and on the ECOSENSE scale they would
  shrink to slivers.
- The calibrated column is drawn exactly as plot_return_channels.py draws it.
- The ECOSENSE limits are solved from the rendered label extents by
  ``plot_transfer_r2_fullrange.fit_column``: the smallest range in which every
  bar and every printed value fits.

Inputs
------
    <results-dir>/results_long.csv    R2_1to1, R2_fit, n
    <results-dir>/results_wide.csv    read by plot_return_channels.load

Outputs  (<outdir>/)
--------------------
    <stem>.{pdf,png}                  default stem fig_return_channels_r2_fullrange

Imports the model pairs, targets, data loading and paired bar panel from
scripts/plot_return_channels.py, and the column fit from
scripts/plot_transfer_r2_fullrange.py. The paired panel clips
only a metric named ``R2_1to1``, so the uncalibrated values are passed under the
column name ``plot_transfer_r2_fullrange.FULL``; a check after drawing stops the
script if any bar is drawn shorter than its value.

Run with the project env:
    python \
        scripts/plot_return_channels_fullrange.py \
        --results-dir runs/summary/exp14_17/new_foliage_max75 \
        --outdir runs/summary/exp14_17/new_foliage_max75_paper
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

import plot_paper_figures as ppf          # noqa: E402  (palette, fonts, _save)
import plot_return_channels as prc        # noqa: E402  (PAIRS, TARGETS, load, _paired_panel, _legend)
import plot_transfer_r2_fullrange as tr2  # noqa: E402  (FULL, fit_column)

import matplotlib.pyplot as plt           # noqa: E402  (after ppf pins the Agg backend)

UNCAL_TITLE = dict(prc.COLS_R2)["R2_1to1"]
CAL_TITLE = dict(prc.COLS_R2)["R2_fit"]


def check_unclipped(ax, d: pd.DataFrame, domain: str, target: str) -> None:
    """Stop if any bar of the panel is drawn shorter than the value it stands for."""
    want = np.sort([prc._cell(d, m, domain, target, tr2.FULL)
                    for pair in prc.PAIRS for m in pair[:2]])
    heights = np.sort([p.get_height() for p in ax.patches])
    if len(heights) != len(want) or not np.allclose(heights, want):
        raise SystemExit(
            "a bar is drawn shorter than its value: plot_return_channels._paired_panel "
            f"now clips the metric {tr2.FULL!r} as well, so this figure would be clipped")


def figure(d: pd.DataFrame, outdir: Path, stem: str, suptitle: str,
           per_panel: bool = False, figsize=(10, 12)) -> None:
    fig, axes = plt.subplots(len(prc.TARGETS), 2, figsize=figsize,
                             sharex="col", squeeze=False)
    eco = []
    for r, (domain, target, rlabel) in enumerate(prc.TARGETS):
        n = d[(d.domain == domain) & (d.target == target)]["n"].dropna().unique()
        lab = f"{rlabel} (n = {int(n[0])})" if len(n) == 1 else rlabel
        last = r == len(prc.TARGETS) - 1
        prc._paired_panel(axes[r, 0], d, domain, target, tr2.FULL,
                          UNCAL_TITLE if r == 0 else "", show_xticklabels=last)
        check_unclipped(axes[r, 0], d, domain, target)
        prc._paired_panel(axes[r, 1], d, domain, target, "R2_fit",
                          CAL_TITLE if r == 0 else "", show_xticklabels=last)
        axes[r, 0].set_ylabel(lab, fontsize=ppf.FS_AXLABEL, fontweight="bold")
        if domain == "ecosense":
            eco.append(axes[r, 0])

    # Legend, title and label alignment exactly as plot_return_channels.figure,
    # whose legend helper is shared rather than copied.
    prc._legend(fig)
    fig.suptitle(suptitle, fontsize=ppf.FS_SUPTITLE, fontweight="bold", y=0.99)
    fig.align_ylabels(axes[:, 0])

    # The label fractions depend on the final axis heights, so lay out first and
    # fit afterwards; the second pass absorbs the change in y tick label width.
    fit_sets = [[ax] for ax in eco] if per_panel else [eco]
    renderer = fig.canvas.get_renderer()
    for _ in range(2):
        fig.tight_layout(rect=(0, 0.04, 1, 0.97))
        limits = [tr2.fit_column(axs, renderer) for axs in fit_sets]
    for lo, hi in limits:
        print(f"uncalibrated ECOSENSE y range: {lo:.2f} to {hi:.2f}")
    ppf._save(fig, str(outdir / stem))


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="new_foliage_max75")
    ap.add_argument("--results-dir", default=None,
                    help="directory holding results_long.csv and results_wide.csv. "
                         "Default: runs/summary/<dataset>/")
    ap.add_argument("--outdir", default=None,
                    help="default: runs/summary/<dataset>_paper/")
    ap.add_argument("--stem", default="fig_return_channels_r2_fullrange",
                    help="output file stem (without extension)")
    ap.add_argument("--suptitle",
                    default="Return-channel ablation: coefficient of determination")
    ap.add_argument("--per-panel", action="store_true",
                    help="give each ECOSENSE panel of the uncalibrated column its own "
                         "y range instead of one range shared by the three")
    args = ap.parse_args()

    resdir = Path(args.results_dir) if args.results_dir \
        else RUNS / "summary" / args.dataset
    outdir = Path(args.outdir) if args.outdir \
        else RUNS / "summary" / f"{args.dataset}_paper"
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"reading results from {resdir}")
    d = prc.load(resdir)
    d[tr2.FULL] = d["R2_1to1"]
    missing = [(m, dom, t, k) for pair in prc.PAIRS for m in pair[:2]
               for dom, t, _ in prc.TARGETS for k in ("R2_1to1", "R2_fit")
               if not np.isfinite(prc._cell(d, m, dom, t, k))]
    if missing:
        raise SystemExit("missing metrics: " + "; ".join(map(str, missing[:8])))

    figure(d, outdir, args.stem, args.suptitle, per_panel=args.per_panel)
    print("Done. Output in", outdir)


if __name__ == "__main__":
    main()
