#!/usr/bin/env python
"""Synthetic-domain bar figure, laid out as the ECOSENSE transfer figures.

The transfer side has a pair of bar figures (fig_transfer_r2, fig_transfer_mae);
this generator supplies the synthetic counterpart, so both domains are read the
same way.

Layout
------
One figure, two rows by two columns, **total LAI only**:

                    uncalibrated            calibrated
    agreement       R2(1:1)                 R2(fit)
    error           MAE                     MAE_fit

Rows share a y scale so the two calibration states are directly comparable;
columns do not, because an R2 and an error in LAI units are different
quantities.

Why total LAI only. The vertical LAI profile has no calibrated error: the
summary writes ``synthetic:total:MAE_fit`` but no ``synthetic:profile:MAE_fit``,
so the right-hand column simply does not exist for it. The profile is therefore
carried by the appendix table (R2, both calibration states) and by
fig_synthetic_error (MAE and RMSE, uncalibrated), not by this figure.

Inputs
------
    runs/summary/<results-dir>/results_long.csv    R2_1to1, R2_fit, MAE
    runs/summary/<results-dir>/results_wide.csv    <domain>:<target>:MAE_fit

Outputs  (runs/summary/<dataset>_paper/)
----------------------------------------
    fig_synthetic_bars.{pdf,png}

Writes one figure into the paper output folder and imports the palette, model
labels, font scale and bar-panel drawing from
scripts/plot_paper_figures.py rather than copying them, so the bars, value
labels and headroom rules stay identical to the transfer figures. That module
is import-safe: it selects the Agg backend and defines constants at import
time, and does nothing else outside main().

Run with the project env:
    python \
        scripts/plot_synthetic_bars.py \
        --results-dir runs/summary/exp14_17/new_foliage_max75 \
        --outdir runs/summary/exp14_17/new_foliage_max75_paper \
        --exclude exp17 exp17b exp17d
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

import plot_paper_figures as ppf  # noqa: E402  (palette, labels, _bar_panel, _save)

import matplotlib.pyplot as plt  # noqa: E402  (after ppf pins the Agg backend)

# One row per quantity, one column per calibration state. The panel titles keep
# the naming pattern used by every other paper figure ("<metric>, <state>") so a
# reader moving between the synthetic and the transfer figures reads the same
# labels.
# The row label is the Unicode superscript, not mathtext: matplotlib renders a
# $...$ label through the mathtext engine, which ignores the Text object's
# fontweight, so "$R^2$" would come out light against a bold "MAE [LAI]" below it.
# The panel titles in this same figure already use "R²" for that reason.
ROWS = [
    ("R²", [("R2_1to1", "R²(1:1), uncalibrated"),
            ("R2_fit", "R²(fit), calibrated")]),
    ("MAE [LAI]", [("MAE", "MAE, uncalibrated"),
                   ("MAE_fit", "MAE, calibrated")]),
]


def load(results_dir: Path, exclude: list[str] | None) -> pd.DataFrame:
    """Long results for the synthetic total, with calibrated errors merged in."""
    df = pd.read_csv(results_dir / "results_long.csv")
    df = df[(df.domain == "synthetic") & (df.target == "total")].copy()
    if exclude:
        before = df.model.nunique()
        df = df[~df.model.isin(exclude)].copy()
        print(f"excluded {before - df.model.nunique()} model(s): {' '.join(exclude)}")
    df["group"] = df["group"].replace(ppf.GROUP_REMAP)

    # Calibrated error magnitudes are not calibration-invariant and live only in
    # the wide CSV, as "<domain>:<target>:<metric>" columns. Merge them on by
    # model, exactly as plot_paper_figures.py does for the transfer figures.
    wide = pd.read_csv(results_dir / "results_wide.csv")
    fit = {}
    for _, w in wide.iterrows():
        for col in w.index:
            if col.endswith(":MAE_fit"):
                dom, tgt, metric = col.split(":")
                fit[(w["model"], dom, tgt)] = w[col]
    df["MAE_fit"] = [fit.get((m, "synthetic", "total"), np.nan) for m in df.model]
    missing = df.loc[df.MAE_fit.isna(), "model"].tolist()
    if missing:
        raise SystemExit(
            "no synthetic:total:MAE_fit for: " + " ".join(missing) +
            "  (re-run scripts/summarize_results.py for this family)")
    return df


def figure(df: pd.DataFrame, outdir: Path, stem: str, suptitle: str,
           figsize=(10, 8)) -> None:
    fig, axes = plt.subplots(len(ROWS), 2, figsize=figsize,
                             sharex="col", squeeze=False)
    for r, (rlabel, cols) in enumerate(ROWS):
        wants = []
        for c, (metric, ctitle) in enumerate(cols):
            ax = axes[r, c]
            wants.append(ppf._bar_panel(ax, df, metric, ref=None, title=ctitle,
                                        show_xticklabels=(r == len(ROWS) - 1)))
            if c == 0:
                ax.set_ylabel(rlabel, fontsize=ppf.FS_AXLABEL, fontweight="bold")
        # Share the scale across a row: the two panels hold the same quantity in
        # its two calibration states, and the comparison the row is there to make
        # is only readable if both are drawn against one axis.
        lo, hi = min(w[0] for w in wants), max(w[1] for w in wants)
        for c in range(2):
            axes[r, c].set_ylim(lo, hi)
    fig.suptitle(suptitle, fontsize=ppf.FS_SUPTITLE, fontweight="bold", y=0.99)
    ppf._legend(fig, set(df.group))
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    ppf._save(fig, str(outdir / stem))


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="new_foliage_max75")
    ap.add_argument("--results-dir", default=None,
                    help="directory holding results_long.csv / results_wide.csv. "
                         "Default: runs/summary/<dataset>/")
    ap.add_argument("--outdir", default=None,
                    help="default: runs/summary/<dataset>_paper/")
    ap.add_argument("--stem", default="fig_synthetic_bars",
                    help="output file stem (without extension)")
    # The figure title matches the title sentence of the caption of fig:synthetic.
    ap.add_argument("--suptitle", default="Model performance on synthetic data")
    ap.add_argument("--exclude", nargs="*", default=None,
                    help="model keys to leave out, e.g. the return-channel "
                         "ablation (exp17 exp17b exp17d)")
    args = ap.parse_args()

    resdir = Path(args.results_dir) if args.results_dir \
        else RUNS / "summary" / args.dataset
    outdir = Path(args.outdir) if args.outdir \
        else RUNS / "summary" / f"{args.dataset}_paper"
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"reading results from {resdir}")
    df = load(resdir, args.exclude)
    print(f"{len(df)} models: {' '.join(df.model)}")
    figure(df, outdir, args.stem, args.suptitle)
    print("Done. Output in", outdir)


if __name__ == "__main__":
    main()
