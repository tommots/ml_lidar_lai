#!/usr/bin/env python
"""Random-Forest hand-crafted-feature importances — paper figure & table.

Shows which of the 35 hand-crafted features the Random Forest actually uses, for
each of its two heads (total LAI and the vertical LAI profile). The contrast
between the two heads is the point of the figure: the total-LAI forest leans on
canopy-amount / penetration aggregates, the profile forest on height-locating
percentiles.

Inputs
------
    runs/<experiment>/random_forest/fit_summary.json
        written by ml-lidar-lai-baselines (src/ml_lidar_lai/cli/baselines.py) at fit time; contains
        ``feature_importance_total`` and ``feature_importance_profile``
        (sklearn impurity-based / MDI importances, each summing to 1.0)

Outputs  (runs/summary/<dataset>_paper/)
----------------------------------------
    fig_feature_importance.{pdf,png}   grouped horizontal bars, both heads
    table_feature_importance.csv       per-feature importance, both heads
    table_feature_importance.tex       block-aggregated LaTeX table for the paper

Feature blocks (the 35-dim vector, see models/baselines.py:handcrafted_feature_vector)
    n_points            total point count in the 2 m x 2 m prediction footprint   (1)
    count_z0..z{n_z-1}  point count per height bin                                (n_z)
    z_p05..z_p95        height percentiles 5/25/50/75/95                          (5)
    z_mean, z_std       mean / std of height                                      (2)
    z_entropy           Shannon entropy of the height-bin counts                  (1)
    frac_nreturns_gt1   fraction of points with more than one return              (1)

These are impurity-based (MDI) importances.
They are biased toward continuous / high-cardinality predictors and they split
credit among correlated features -- the n_z bin counts are strongly correlated
with one another and with n_points, so their individual shares are diluted.
Read them as "what this fitted forest leans on", not as a causal ranking.
Aggregating to blocks (as the .tex table does) mitigates the splitting, not the
bias. A permutation-importance re-run would be the stricter check.

Writes into the paper output folder alongside plot_paper_figures.py and only reads the
runs/<exp>/ bundles. scripts/make_paper_v2_docs.py runs it for the paper (featimp).

Run with the project env:
    python scripts/plot_feature_importance.py \
        --experiment v2_foliage_max75_zshift_exp21b_baselines
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"

# one color per feature block, in the paper's palette family
BLOCK_COLORS = {
    "point count":       "#ffe599",
    "height-bin counts": "#b6d7a8",
    "height percentiles": "#9fc5e8",
    "height mean/std":   "#c9daf8",
    "vertical entropy":  "#d9c2f0",
    "multi-return frac.": "#dd7e6b",
}
EDGE = "#444444"

# display label -> (block, matching rule)
DISPLAY = [
    ("n_points",          "point count",        "total point count"),
    ("__bins__",          "height-bin counts",  "height-bin counts ($\\Sigma$)"),
    ("z_p05",             "height percentiles", "height $p_{5}$"),
    ("z_p25",             "height percentiles", "height $p_{25}$"),
    ("z_p50",             "height percentiles", "height $p_{50}$"),
    ("z_p75",             "height percentiles", "height $p_{75}$"),
    ("z_p95",             "height percentiles", "height $p_{95}$"),
    ("z_mean",            "height mean/std",    "height mean"),
    ("z_std",             "height mean/std",    "height std."),
    ("z_entropy",         "vertical entropy",   "vertical entropy"),
    ("frac_nreturns_gt1", "multi-return frac.", "multi-return fraction"),
]

HEADS = [("feature_importance_total", "Total LAI"),
         ("feature_importance_profile", "Vertical LAI profile")]


def _collapse(imp: dict) -> dict:
    """Sum the n_z bin-count importances into a single __bins__ entry."""
    out = {k: float(v) for k, v in imp.items() if not k.startswith("count_z")}
    out["__bins__"] = float(sum(v for k, v in imp.items() if k.startswith("count_z")))
    return out


def _panel(ax, imp: dict, title: str, show_labels: bool, xmax: float):
    vals = [imp.get(key, 0.0) for key, _, _ in DISPLAY]
    labels = [lab for _, _, lab in DISPLAY]
    colors = [BLOCK_COLORS[blk] for _, blk, _ in DISPLAY]
    y = np.arange(len(vals))[::-1]          # first entry at the top
    ax.barh(y, vals, color=colors, edgecolor=EDGE, linewidth=0.6)
    for yi, v in zip(y, vals):
        ax.text(v + 0.008, yi, f"{v:.3f}", va="center", fontsize=9.8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels if show_labels else [], fontsize=11.1)
    ax.set_xlabel("impurity-based importance (MDI)", fontsize=11.7)
    ax.set_title(title, fontsize=13, fontweight="bold")
    # shared across panels so bar lengths are directly comparable between heads
    ax.set_xlim(0, xmax)
    ax.grid(axis="x", ls=":", lw=0.5, color="#bbbbbb")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", default="foliage_max75_exp10b_baselines",
                    help="run dir under runs/ holding random_forest/fit_summary.json")
    ap.add_argument("--dataset", default="foliage_max75",
                    help="names the output group runs/summary/<dataset>_paper/")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    src = RUNS / args.experiment / "random_forest" / "fit_summary.json"
    summary = json.loads(src.read_text())
    n_z = int(summary["params"]["n_z"])
    print(f"read {src}  (n_z={n_z}, dz={summary['params']['dz']})")

    outdir = Path(args.outdir) if args.outdir else RUNS / "summary" / f"{args.dataset}_paper"
    outdir.mkdir(parents=True, exist_ok=True)

    heads = {label: _collapse(summary[key]) for key, label in HEADS}

    # ---- figure -----------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    xmax = max(v for imp in heads.values() for v in imp.values()) * 1.22
    for ax, (label, imp) in zip(axes, heads.items()):
        _panel(ax, imp, label, show_labels=(ax is axes[0]), xmax=xmax)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c, ec=EDGE) for c in BLOCK_COLORS.values()]
    fig.legend(handles, list(BLOCK_COLORS), loc="lower center",
               ncol=len(BLOCK_COLORS), frameon=False, fontsize=10.4,
               bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Random-Forest feature importance on the hand-crafted descriptor",
                 fontsize=15.6, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    stem = str(outdir / "fig_feature_importance")
    for ext in ("pdf", "png"):
        fig.savefig(f"{stem}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", stem + ".{pdf,png}")

    # ---- per-feature CSV (uncollapsed, full 35) ---------------------------
    full = pd.DataFrame({
        "feature": list(summary["feature_importance_total"]),
        "importance_total": list(summary["feature_importance_total"].values()),
        "importance_profile": list(summary["feature_importance_profile"].values()),
    })
    full.to_csv(outdir / "table_feature_importance.csv", index=False)

    # ---- block-aggregated LaTeX table -------------------------------------
    blocks: dict[str, list[str]] = {}
    for key, blk, _ in DISPLAY:
        blocks.setdefault(blk, []).append(key)
    rows = []
    for blk, keys in blocks.items():
        n = n_z if "__bins__" in keys else len(keys)
        rows.append({
            "Feature block": blk,
            "n": n,
            "Total LAI": sum(heads["Total LAI"].get(k, 0.0) for k in keys),
            "Vertical LAI profile": sum(heads["Vertical LAI profile"].get(k, 0.0) for k in keys),
        })
    tab = pd.DataFrame(rows).sort_values("Total LAI", ascending=False)
    with open(outdir / "table_feature_importance.tex", "w") as fh:
        fh.write(tab.to_latex(index=False, float_format="%.3f",
                              caption="Random-Forest impurity-based feature importance, "
                                      "aggregated by feature block.",
                              label="tab:featimp"))
    print("wrote table_feature_importance.{csv,tex}")
    print(tab.to_string(index=False, float_format="%.3f".__mod__))
    print("Done. Outputs in", outdir)


if __name__ == "__main__":
    main()
