#!/usr/bin/env python
"""Paper figures & tables — in-scope (synthetic + ecosense transfer).

Inputs
------
    runs/summary/<dataset>/results_long.csv     (produced by scripts/summarize_results.py)

Outputs  (runs/summary/<dataset>_paper/)
----------------------------------------
    fig_synthetic.{pdf,png}        synthetic total + profile: R2(1:1) and R2(fit) by model group
    fig_transfer_r2.{pdf,png}     ecosense DHP/LT/HDHP: R2(1:1) and R2(fit), incl. Beer-Lambert
    fig_transfer_error.{pdf,png}  ecosense DHP/LT/HDHP: RMSE uncalibrated vs. calibrated
    table_synthetic.tex / .csv     synthetic total + profile metrics
    table_transfer.tex  / .csv    ecosense metrics (three references)

Scope
-----
This generator covers the synthetic comparison and the ECOSENSE absolute-LAI transfer
benchmark.

Reported metrics follow the project convention (see summarize_results.py):
    R2(1:1)  = coeff. of determination about the 1:1 line (= Nash-Sutcliffe
               efficiency); uncalibrated skill, can be negative
    R2(fit)  = squared Pearson correlation (= variance explained by the OLS line);
               calibration-invariant -> the calibrated skill ceiling
    RMSE     = error magnitude, uncalibrated (domain units)
    RMSE_fit = error magnitude after a 2-parameter (slope+offset) linear calibration
The same 2-parameter calibration is applied to every method incl. Beer-Lambert,
which makes that baseline deliberately conservative.

Writes the <dataset>_paper/ output folder and only reads runs/summary/<dataset>/
(or --results-dir).

Run with the project env:
    python scripts/plot_paper_figures.py --dataset v2_foliage_max75_zshift \
        --results-dir runs/summary/exp21_23/v2_foliage_max75_zshift
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"

# architecture-family palette — matches scripts/summarize_results.py so the
# paper's visual language is consistent across generators.
GROUP_COLORS = {
    "gap-fraction baseline": "#dd7e6b",
    "raw-point encoder":      "#9fc5e8",
    "hand-crafted features":  "#b6d7a8",
    "fusion":                 "#d9c2f0",
}
GROUP_ORDER = list(GROUP_COLORS)

# One font scale for every paper figure. These are sized for a printed page at
# \linewidth, where 6.5 pt bar labels are not legible.
FS_VALUE = 9        # numbers printed at the end of each bar
FS_TICK = 10        # model names and axis ticks
FS_PANEL = 12       # column titles
FS_AXLABEL = 12     # row labels
FS_LEGEND = 11
FS_SUPTITLE = 15
EDGE = "#444444"

# The Random Forest and the Feature-MLP consume the *same* hand-crafted feature
# vector (see models/feature_mlp.py: "the per-sample hand-crafted feature vector
# that the Random-Forest baseline uses") and differ only in the regressor, so the
# paper reports them as one representation-defined group. The upstream summary
# CSVs keep them separate; remap here rather than editing summarize_results.py.
GROUP_REMAP = {
    "Beer-Lambert (physics)": "gap-fraction baseline",
    "Random Forest":      "hand-crafted features",
    "hand-feature model": "hand-crafted features",
}

# Fixed model order + human labels (physics baseline first, then by group).
# One experiment generation per synthetic data generation, same eight models in
# the same roles: exp10* = the 10 m-spacing VLS data, exp13* = the 13.68 m one.
# Both families are listed so --dataset selects the group; keys are unique across generations,
# so the surplus entries simply never match.
_FAMILY_SUFFIXES = [
    ("b", "Random Forest"),
    ("d", "Feature-MLP"),
    ("",  "PointNet++"),
    ("a", "PointNet"),
    ("c", "KPConv"),
    ("e", "Fusion-A"),
    ("f", "Fusion-B"),
    ("g", "Fusion-C"),
]
# exp16* = exp13* re-trained with the on-the-fly augmentation disabled.
_FAMILIES = ("exp10", "exp13", "exp16")

# exp17* is the return-channel ablation: same data and models as exp16, with the
# two per-point return channels and the descriptor's frac_nreturns_gt1 removed.
# It carries its own labels so a combined figure never shows two bars both
# called "PointNet++".
_NORETURN_FAMILY = "exp17"
_NORETURN_SUFFIXES = [("b", "Random Forest"), ("d", "Feature-MLP"), ("", "PointNet++")]

MODEL_ORDER = ["plot_gap", "beer_lambert"] + [
    f"{fam}{sfx}" for fam in _FAMILIES for sfx, _ in _FAMILY_SUFFIXES
] + [f"{_NORETURN_FAMILY}{sfx}" for sfx, _ in _NORETURN_SUFFIXES]
MODEL_LABEL = {"plot_gap": "Gap fraction", "beer_lambert": "Beer–Lambert"}
MODEL_LABEL.update({f"{fam}{sfx}": label
                    for fam in _FAMILIES for sfx, label in _FAMILY_SUFFIXES})
MODEL_LABEL.update({f"{_NORETURN_FAMILY}{sfx}": f"{label} (no returns)"
                    for sfx, label in _NORETURN_SUFFIXES})


def _order(df: pd.DataFrame) -> pd.DataFrame:
    present = [m for m in MODEL_ORDER if m in set(df["model"])]
    return df.set_index("model").loc[present].reset_index()


def _bar_panel(ax, sub, metric, ref=None, title="", show_xticklabels=True):
    sub = _order(sub)
    x = np.arange(len(sub))
    colors = [GROUP_COLORS.get(g, "#cccccc") for g in sub["group"]]
    vals = sub[metric].to_numpy(dtype=float)
    # clip very negative uncalibrated R2 so the informative range stays readable
    plotted = np.clip(vals, -1.05, None) if metric == "R2_1to1" else vals
    ax.bar(x, plotted, color=colors, edgecolor=EDGE, linewidth=0.6)
    if ref is not None:
        ax.axhline(ref, color="#333333", lw=0.8, ls="--")
    # The gap between a bar and its label is a fraction of the axis range, not a
    # fixed number of LAI: panels here span anything from 0.2 to 25, and a fixed
    # offset reads as a wide gap in the small ones and as a collision in the large.
    span_raw = (max(plotted.max(), 0.0) - min(plotted.min(), 0.0)) or 1.0
    off = 0.015 * span_raw
    for xi, v, pv in zip(x, vals, plotted):
        ax.text(xi, pv + (off if pv >= 0 else -off), f"{v:.2f}",
                ha="center", va="bottom" if pv >= 0 else "top",
                fontsize=FS_VALUE, rotation=90)
    # The value labels are rotated 90 degrees and sit beyond the end of their
    # bar, so they extend past the data range. Reserve headroom for them,
    # otherwise a label on the tallest bar prints outside the axes box (and a
    # label under the most negative bar collides with the tick labels). The
    # padding scales with the label length because the text is vertical: a
    # six-character "-23.76" is twice as tall as "0.27".
    longest = max(len(f"{v:.2f}") for v in vals)
    lo, hi = min(plotted.min(), 0.0), max(plotted.max(), 0.0)
    span = (hi - lo) or 1.0
    pad = (0.06 + 0.052 * longest) * span
    want = (lo - (pad if (plotted < 0).any() else 0.02 * span), hi + pad)
    ax.set_ylim(*want)
    ax.set_xticks(x)
    # Only the bottom row of a column carries model names; sharex keeps the
    # panels aligned, and repeating eleven rotated labels per row would cost
    # more vertical space than the panels themselves.
    if show_xticklabels:
        ax.set_xticklabels([MODEL_LABEL.get(m, m) for m in sub["model"]],
                           rotation=45, ha="right", fontsize=FS_TICK)
    else:
        ax.set_xticklabels([])
    ax.set_title(title, fontsize=FS_PANEL, fontweight="bold")
    ax.axhline(0, color="#888888", lw=0.6)
    ax.tick_params(axis="y", labelsize=FS_TICK)
    ax.grid(axis="y", ls=":", alpha=0.4)
    # Returned so the caller can reconcile a shared row: with sharey="row" the
    # last panel drawn would otherwise impose its limits on the whole row, and a
    # taller bar in an earlier panel would have its label clipped.
    return want


def _legend(fig, groups):
    handles = [plt.Rectangle((0, 0), 1, 1, fc=GROUP_COLORS[g], ec=EDGE)
               for g in GROUP_ORDER if g in groups]
    labels = [g for g in GROUP_ORDER if g in groups]
    fig.legend(handles, labels, loc="lower center", ncol=len(labels),
               frameon=False, fontsize=FS_LEGEND, bbox_to_anchor=(0.5, -0.02))


def _save(fig, stem):
    for ext in ("pdf", "png"):
        fig.savefig(f"{stem}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", stem + ".{pdf,png}")


# Every figure is laid out the same way: one row per target, and exactly two
# columns, the uncalibrated metric and its calibrated counterpart. Two columns
# keeps the figures narrow enough to be readable at manuscript width; a
# target-per-column layout is too wide for eleven models.
SYN_ROWS = [("total", "Total LAI"), ("profile", "Vertical LAI profile")]
# Row labels for the ECOSENSE figures. The reference name carries its own meaning
# (it is defined once in the Methods), so the bracket holds the sample count and
# nothing else: "short-term", "long-term" and "litter trap" are dropped. n is a
# property of the reference rather than of the method, so it is constant down a
# row and belongs in the row label. It is read from the data, not hardcoded.
ECO_TARGETS = [("DHP", "DHP-LAI"), ("LT", "LT-LAI"), ("HDHP", "HDHP-LAI")]


def _eco_rows(df):
    rows = []
    for tgt, name in ECO_TARGETS:
        n = df.loc[df.target == tgt, "n"].dropna().unique()
        rows.append((tgt, f"{name} (n = {int(n[0])})" if len(n) == 1 else name))
    return rows

COLS_SKILL = [("R2_1to1", "R²(1:1), uncalibrated"),
              ("R2_fit", "R²(fit), calibrated")]
COLS_MAE = [("MAE", "MAE, uncalibrated"), ("MAE_fit", "MAE, calibrated")]
COLS_RMSE = [("RMSE", "RMSE, uncalibrated"), ("RMSE_fit", "RMSE, calibrated")]
# The synthetic labels are exact and on the prediction scale, so no calibration
# is applied there; that figure shows the two error metrics side by side instead.
COLS_SYN_ERROR = [("MAE", "MAE, uncalibrated"), ("RMSE", "RMSE, uncalibrated")]


def _grid(df, outdir, stem, suptitle, rows, cols, figsize, share_cols=True):
    """Bar grid with one row per target and one column per metric.

    ``share_cols`` puts every panel of a column on one scale so the targets can
    be compared down the column. It is switched off where the columns hold
    different quantities whose ranges do not overlap.
    """
    fig, axes = plt.subplots(len(rows), len(cols), figsize=figsize,
                             sharex="col", squeeze=False)
    for c, (metric, ctitle) in enumerate(cols):
        wants = []
        for r, (tgt, rlabel) in enumerate(rows):
            ax = axes[r, c]
            wants.append(_bar_panel(ax, df[df.target == tgt], metric, ref=None,
                                    title=ctitle if r == 0 else "",
                                    show_xticklabels=(r == len(rows) - 1)))
            if c == 0:
                ax.set_ylabel(rlabel, fontsize=FS_AXLABEL, fontweight="bold")
        if share_cols:
            lo, hi = min(w[0] for w in wants), max(w[1] for w in wants)
            for r in range(len(rows)):
                axes[r, c].set_ylim(lo, hi)
    fig.suptitle(suptitle, fontsize=FS_SUPTITLE, fontweight="bold", y=0.99)
    _legend(fig, set(df.group))
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    _save(fig, str(outdir / stem))


def fig_synthetic(df, outdir):
    d = df[(df.domain == "synthetic") & (df.target.isin(["total", "profile"]))]
    _grid(d, outdir, "fig_synthetic", "Skill on synthetic test data",
          SYN_ROWS, COLS_SKILL, (10, 8))


def fig_synthetic_error(df, outdir):
    d = df[(df.domain == "synthetic") & (df.target.isin(["total", "profile"]))]
    # Total LAI and per-height-bin partial LAI differ by an order of magnitude,
    # so the rows cannot share a scale down a column here.
    _grid(d, outdir, "fig_synthetic_error", "Error on synthetic test data",
          SYN_ROWS, COLS_SYN_ERROR, (10, 8), share_cols=False)


def fig_transfer_r2(df, outdir):
    d = df[df.domain == "ecosense"]
    _grid(d, outdir, "fig_transfer_r2", "Coefficient of determination on real ECOSENSE data",
          _eco_rows(d), COLS_SKILL, (10, 11))


def fig_transfer_mae(df, outdir):
    d = df[df.domain == "ecosense"]
    _grid(d, outdir, "fig_transfer_mae", "Error on real ECOSENSE data (MAE)",
          _eco_rows(d), COLS_MAE, (10, 11))


def fig_transfer_rmse(df, outdir):
    d = df[df.domain == "ecosense"]
    _grid(d, outdir, "fig_transfer_rmse", "Error on real ECOSENSE data (RMSE)",
          _eco_rows(d), COLS_RMSE, (10, 11))


def _pivot_table(df, domain, targets, metrics):
    d = df[(df.domain == domain) & (df.target.isin(targets))].copy()
    d = _order(d)
    d["label"] = d["model"].map(MODEL_LABEL)
    recs = []
    for _, r in d.iterrows():
        rec = {"Model": r["label"], "Group": r["group"], "Target": r["target"]}
        for m in metrics:
            rec[m] = r[m]
        recs.append(rec)
    return pd.DataFrame(recs)


def make_tables(df, outdir):
    ind = _pivot_table(df, "synthetic", ["total", "profile"],
                       ["R2_1to1", "R2_fit", "MAE", "RMSE", "slope", "bias"])
    ind.to_csv(outdir / "table_synthetic.csv", index=False)
    with open(outdir / "table_synthetic.tex", "w") as fh:
        fh.write(ind.to_latex(index=False, float_format="%.3f",
                              caption="Skill on synthetic test stands.",
                              label="tab:synthetic"))
    tr = _pivot_table(df, "ecosense", ["DHP", "LT", "HDHP"],
                      ["R2_1to1", "R2_fit", "MAE", "RMSE", "MAE_fit",
                       "RMSE_fit", "slope", "bias"])
    tr.to_csv(outdir / "table_transfer.csv", index=False)
    with open(outdir / "table_transfer.tex", "w") as fh:
        fh.write(tr.to_latex(index=False, float_format="%.3f",
                             caption="Transfer skill on ecosense.",
                             label="tab:transfer"))
    print("wrote tables (synthetic, transfer) as .csv and .tex")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="foliage_max75")
    ap.add_argument("--outdir", default=None,
                    help="default: runs/summary/<dataset>_paper/")
    ap.add_argument("--exclude", nargs="*", default=None,
                    help="model keys to leave out of the figures, e.g. the "
                         "return-channel ablation (exp17 exp17b exp17d) when the "
                         "headline figures should show only the configuration the "
                         "paper adopts. The excluded runs still appear in their own "
                         "table, so nothing is hidden.")
    ap.add_argument("--results-dir", default=None,
                    help="directory holding results_long.csv / results_wide.csv. "
                         "Default: runs/summary/<dataset>/. Set this when a second "
                         "experiment family was summarized into its own folder, so "
                         "the figures are built from that family rather than from "
                         "whatever last wrote the default location.")
    args = ap.parse_args()

    resdir = Path(args.results_dir) if args.results_dir else RUNS / "summary" / args.dataset
    src = resdir / "results_long.csv"
    print(f"reading results from {src}")
    df = pd.read_csv(src)
    if args.exclude:
        before = df.model.nunique()
        df = df[~df.model.isin(args.exclude)].copy()
        print(f"excluded {before - df.model.nunique()} model(s): {' '.join(args.exclude)}")
    df["group"] = df["group"].replace(GROUP_REMAP)

    # calibrated error magnitudes (MAE_fit / RMSE_fit) live only in the wide CSV;
    # merge them onto the long rows by (model, domain, target).
    wide = pd.read_csv(resdir / "results_wide.csv")
    fit = {}
    for _, w in wide.iterrows():
        for col in w.index:
            if col.endswith(":MAE_fit") or col.endswith(":RMSE_fit"):
                dom, tgt, metric = col.split(":")
                fit[(w["model"], dom, tgt, metric)] = w[col]
    df["MAE_fit"] = [fit.get((m, d, t, "MAE_fit"), np.nan)
                     for m, d, t in zip(df.model, df.domain, df.target)]
    df["RMSE_fit"] = [fit.get((m, d, t, "RMSE_fit"), np.nan)
                      for m, d, t in zip(df.model, df.domain, df.target)]

    outdir = Path(args.outdir) if args.outdir else \
        RUNS / "summary" / f"{args.dataset}_paper"
    outdir.mkdir(parents=True, exist_ok=True)

    fig_synthetic(df, outdir)
    fig_synthetic_error(df, outdir)
    fig_transfer_r2(df, outdir)
    fig_transfer_mae(df, outdir)
    fig_transfer_rmse(df, outdir)
    make_tables(df, outdir)
    print("Done. Outputs in", outdir)


if __name__ == "__main__":
    main()
