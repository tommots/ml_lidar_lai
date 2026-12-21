#!/usr/bin/env python
"""Return-channel ablation figures restricted to a chosen set of ECOSENSE references.

The main text evaluates real-data transfer against HDHP-LAI alone and keeps the
two short-term references (LT-LAI, DHP-LAI) for the appendix tables. This
generator draws the two return-channel figures with only the synthetic row and the
selected references:

                      uncalibrated          calibrated
    synthetic total   R2(1:1) / MAE         R2(fit) / MAE_fit
    HDHP-LAI                ...                   ...

    <stem-r2>   as fig_return_channels_r2_fullrange: paired bars, the uncalibrated
                R2(1:1) drawn to its full negative range, never clipped
    <stem-mae>  as fig_return_channels_mae

The values against all three references stay in tables/return_channels.tex
(tab:returnchannels), which this generator does not touch.

Sets the row list of scripts/plot_return_channels.py (TARGETS) for this process
and calls the figure functions of that script and of
scripts/plot_return_channels_fullrange.py unchanged, so the bars, labels, tints,
legend (plot_return_channels._legend) and full-range fit are exactly theirs.

Inputs
------
    <results-dir>/results_long.csv    R2_1to1, R2_fit, MAE, n
    <results-dir>/results_wide.csv    <domain>:<target>:MAE_fit

Outputs  (<outdir>/)
--------------------
    fig_return_channels_r2_fullrange<suffix>.{pdf,png}
    fig_return_channels_mae<suffix>.{pdf,png}
    default suffix: _<references, lower case, joined by "_">, e.g. _hdhp

Run with the project env:
    python \
        scripts/plot_return_channels_reference.py \
        --results-dir runs/summary/exp14_17/new_foliage_max75 \
        --outdir runs/summary/exp14_17/new_foliage_max75_paper \
        --references HDHP
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
sys.path.insert(0, str(Path(__file__).resolve().parent))

import plot_return_channels as prc             # noqa: E402  (TARGETS, load, figure)
import plot_return_channels_fullrange as prcf  # noqa: E402  (figure)
import plot_transfer_r2_fullrange as tr2       # noqa: E402  (FULL)

# The ECOSENSE rows of plot_return_channels.TARGETS, keyed by target.
ECO_ROWS = {row[1]: row for row in prc.TARGETS if row[0] == "ecosense"}
SYN_ROW = next(row for row in prc.TARGETS if row[0] == "synthetic")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="new_foliage_max75")
    ap.add_argument("--results-dir", default=None,
                    help="directory holding results_long.csv and results_wide.csv. "
                         "Default: runs/summary/<dataset>/")
    ap.add_argument("--outdir", default=None,
                    help="default: runs/summary/<dataset>_paper/")
    ap.add_argument("--references", nargs="+", default=["HDHP"],
                    choices=list(ECO_ROWS),
                    help="ECOSENSE references to draw below the synthetic row, in "
                         "this order (default: %(default)s)")
    ap.add_argument("--suffix", default=None,
                    help="appended to both output stems; default _<references>")
    args = ap.parse_args()

    resdir = Path(args.results_dir) if args.results_dir \
        else RUNS / "summary" / args.dataset
    outdir = Path(args.outdir) if args.outdir \
        else RUNS / "summary" / f"{args.dataset}_paper"
    outdir.mkdir(parents=True, exist_ok=True)
    suffix = args.suffix if args.suffix is not None \
        else "_" + "_".join(r.lower() for r in args.references)

    # Both figure functions read the row list from plot_return_channels at call
    # time, so rebinding it here restricts every panel, label and fit to it.
    prc.TARGETS = [SYN_ROW] + [ECO_ROWS[r] for r in args.references]
    print("rows: " + ", ".join(lab for _, _, lab in prc.TARGETS))

    print(f"reading results from {resdir}")
    d = prc.load(resdir)
    d[tr2.FULL] = d["R2_1to1"]
    missing = [(m, dom, t, k) for pair in prc.PAIRS for m in pair[:2]
               for dom, t, _ in prc.TARGETS
               for k in ("R2_1to1", "R2_fit", "MAE", "MAE_fit")
               if not np.isfinite(prc._cell(d, m, dom, t, k))]
    if missing:
        raise SystemExit("missing metrics: " + "; ".join(map(str, missing[:8])))

    # Height per row as in the four-row originals (10 x 12 in for four rows);
    # two rows give the 10 x 8 in of fig_synthetic_bars, plus the shared title
    # and legend band.
    figsize = (10, 2.0 + 3.0 * len(prc.TARGETS))
    prcf.figure(d, outdir, f"fig_return_channels_r2_fullrange{suffix}",
                "Return-channel ablation: coefficient of determination",
                figsize=figsize)
    prc.figure(d, outdir, f"fig_return_channels_mae{suffix}",
               "Return-channel ablation: error", prc.COLS_MAE, figsize=figsize)
    print("Done. Output in", outdir)


if __name__ == "__main__":
    main()
