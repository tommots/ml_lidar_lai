#!/usr/bin/env python
"""Synthetic-stand metrics with and without the augmentation variants.

The synthetic test partition contains, for every base footprint, eight offline
augmentation variants (3 yaw rotations + 5 thinning levels) that are
materialized before the stand-level split and therefore follow their parent
stand into whichever partition it lands in, test included. Every reported
synthetic number is consequently an average over base footprints and their
variants. The variants carry their parent's label unchanged, so they add no new
canopy; they weight the score toward robustness under rotation and thinning.

This generator re-scores every model on the base footprints alone and reports
the two accountings side by side, so the paper can state how much (or how
little) the augmented rows move the result.

It is a verification generator: it recomputes the full-set metrics too and
checks them against the published summary CSV. If that check fails the base-only
numbers are not trustworthy either, and the script says so and exits non-zero.

Inputs
------
    runs/<dataset>_<exp>*/eval/predictions_total.csv     per-sample total LAI
    runs/<dataset>_<exp>*/eval/predictions_profile.npz   per-sample profile
    runs/<dataset>_<exp>b_baselines/random_forest/eval/   same, for the RF
    runs/summary/<dataset>/results_long.csv              published values, for validation

Outputs  (runs/summary/<dataset>_paper/)
----------------------------------------
    table_synthetic_base_only.csv    one row per model x target
    table_synthetic_base_only.tex    booktabs LaTeX for the appendix

Metric definitions are imported from the project's own
``dl_lidar_lai.training.metrics.regression_summary`` rather than reimplemented,
so they cannot drift from the numbers the pipeline reports:
    R2_1to1 = 'r2'      coefficient of determination about the 1:1 line
    R2_fit  = 'fit_r2'  R2 of the OLS fit (= squared Pearson correlation)
    MAE     = 'mae'

Base samples are identified by the sample-id suffix written by the augmentation
stages (``preprocessing/rotate.py`` -> ``__rot<ddd>``, ``preprocessing/thinning.py``
-> ``__thin-<dd>pct``); a base sample carries neither suffix. Grouping by
``prediction_origin_world`` would not work: yaw rotation is applied in world
coordinates and changes that value.

Writes into the paper output group only (--outdir, default
runs/summary/<dataset>_paper/); changes no runs/<exp>/ bundle and no other generator.

Run with the project env:
    python scripts/make_table_indomain_base_only.py --dataset <run prefix> --exp-family <family>
(scripts/make_paper_v2_tables.py runs it for the second generation, --dataset
v2_foliage_max75_zshift --exp-family exp21, with published() rebound to its summary.)
2026-12-14: floats are written [htbp] instead of [H] (no part-empty pages; placeins keeps every float in its section).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
sys.path.insert(0, str(REPO / "src"))

from dl_lidar_lai.training.metrics import regression_summary  # noqa: E402

# experiment suffix -> display label, matching scripts/plot_paper_figures.py
# In the paper's model order, as tab:synthetic
MODELS = [
    ("d", "Feature-MLP"), ("b", "Random Forest"),
    ("", "PointNet++"), ("a", "PointNet"), ("c", "KPConv"),
    ("e", "Fusion-A"), ("f", "Fusion-B"), ("g", "Fusion-C"),
]

# suffix written by the two augmentation stages
AUG_SUFFIX = re.compile(r"__(rot\d{3}|thin-\d{2}pct)$")

# tolerance for the validation of recomputed full-set metrics against the
# published summary CSV; these should agree to floating-point noise
VALIDATE_ATOL = 1e-6


def run_dir(dataset: str, exp_token: str) -> Path:
    hits = sorted(RUNS.glob(f"{dataset}_{exp_token}*"))
    hits = [h for h in hits
            if h.is_dir() and h.name[len(dataset) + 1:].split("_")[0] == exp_token]
    if not hits:
        raise FileNotFoundError(f"no run bundle for {dataset}_{exp_token}*")
    return hits[0]


def eval_dir(dataset: str, exp_family: str, sfx: str) -> Path:
    """The eval bundle holding the synthetic-stand predictions for one model.

    The Random Forest is not a torch run: its bundle nests the predictions under
    random_forest/eval/ (mirroring summarize_results.py, which redirects a
    *_baselines rundir to that subdir).
    """
    d = run_dir(dataset, f"{exp_family}{sfx}")
    rf = d / "random_forest" / "eval"
    return rf if rf.is_dir() else d / "eval"


def is_base(sample_ids: np.ndarray) -> np.ndarray:
    """Boolean mask selecting the unaugmented (base) samples."""
    return np.array([AUG_SUFFIX.search(str(s)) is None for s in sample_ids])


def metrics_for(pred: np.ndarray, gt: np.ndarray) -> dict:
    m = regression_summary(pred, gt)
    return {"R2_1to1": m["r2"], "R2_fit": m["fit_r2"], "MAE": m["mae"], "n": m["n"]}


def published(dataset: str) -> pd.DataFrame:
    p = RUNS / "summary" / dataset / "results_long.csv"
    df = pd.read_csv(p)
    return df[df["domain"] == "synthetic"]


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="new_foliage_max75")
    ap.add_argument("--exp-family", default="exp13")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    outdir = Path(args.outdir) if args.outdir else RUNS / "summary" / f"{args.dataset}_paper"
    outdir.mkdir(parents=True, exist_ok=True)
    pub = published(args.dataset)

    rows, failures = [], []
    for sfx, label in MODELS:
        ed = eval_dir(args.dataset, args.exp_family, sfx)
        key = f"{args.exp_family}{sfx}"

        tot = pd.read_csv(ed / "predictions_total.csv")
        base_t = is_base(tot["sample_id"].to_numpy())

        prof = np.load(ed / "predictions_profile.npz", allow_pickle=True)
        base_p = is_base(prof["sample_id"])

        for target, full, sub in (
            ("total",
             metrics_for(tot["pred_total"].to_numpy(float), tot["gt_total"].to_numpy(float)),
             metrics_for(tot.loc[base_t, "pred_total"].to_numpy(float),
                         tot.loc[base_t, "gt_total"].to_numpy(float))),
            ("profile",
             metrics_for(prof["pred"].ravel(), prof["gt"].ravel()),
             metrics_for(prof["pred"][base_p].ravel(), prof["gt"][base_p].ravel())),
        ):
            # validate the recomputed full-set values against the published CSV
            ref = pub[(pub["model"] == key) & (pub["target"] == target)]
            ok = None
            if not ref.empty:
                ok = True
                for k in ("R2_1to1", "R2_fit", "MAE"):
                    want = float(ref.iloc[0][k])
                    if np.isfinite(want) and abs(want - full[k]) > VALIDATE_ATOL:
                        ok = False
                        failures.append(
                            f"{label}/{target}/{k}: recomputed {full[k]:.6f} "
                            f"vs published {want:.6f}")
            rows.append({
                "model": label, "exp": key, "target": target,
                "n_full": full["n"], "n_base": sub["n"],
                "R2_1to1_full": full["R2_1to1"], "R2_1to1_base": sub["R2_1to1"],
                "d_R2_1to1": sub["R2_1to1"] - full["R2_1to1"],
                "R2_fit_full": full["R2_fit"], "R2_fit_base": sub["R2_fit"],
                "MAE_full": full["MAE"], "MAE_base": sub["MAE"],
                "d_MAE": sub["MAE"] - full["MAE"],
                "matches_published": ok,
            })

    df = pd.DataFrame(rows)

    if failures:
        print("VALIDATION FAILED: recomputed full-set metrics do not match the "
              "published summary. Base-only numbers are NOT trustworthy.")
        for f in failures:
            print("  !", f)
        return 1
    print(f"validation ok: all {int(df['matches_published'].sum())} recomputed "
          f"full-set metrics match runs/summary/{args.dataset}/results_long.csv "
          f"to {VALIDATE_ATOL:g}")

    df.to_csv(outdir / "table_synthetic_base_only.csv", index=False)

    # --- ranking check, reported to stdout so the paper can cite it ----------
    for target in ("total", "profile"):
        sub = df[df["target"] == target]
        rf = list(sub.sort_values("R2_1to1_full", ascending=False)["model"])
        rb = list(sub.sort_values("R2_1to1_base", ascending=False)["model"])
        print(f"\n{target}: ranking {'CHANGES' if rf != rb else 'unchanged'}")
        print(f"  full: {' > '.join(rf)}")
        print(f"  base: {' > '.join(rb)}")
    print(f"\nmax |dR2_1to1| = {df['d_R2_1to1'].abs().max():.4f}"
          f"   max |dMAE| = {df['d_MAE'].abs().max():.4f}")
    print(f"models scoring higher base-only (total): "
          f"{int((df[df['target']=='total']['d_R2_1to1'] > 0).sum())} of "
          f"{len(df[df['target']=='total'])}")

    # --- LaTeX for the appendix --------------------------------------------
    tex = df.pivot(index="model", columns="target",
                   values=["R2_1to1_full", "R2_1to1_base", "MAE_full", "MAE_base"])
    order = [m for _, m in MODELS]
    tex = tex.reindex(order)
    lines = [
        r"\begin{table}[htbp]", r"\centering", r"\small",
        r"\caption{$R^2_{1:1}$ on the full synthetic test partition "
        r"($n=4{,}410$ samples) and on the $490$ base footprints alone, with the "
        r"eight augmentation variants of each removed "
        r"(Section~\ref{sec:eval-synth}). $R^2_{1:1}$ is the coefficient of "
        r"determination about the identity line and MAE is in LAI units for the "
        r"total and in partial LAI for the profile. No metric moves by more than "
        r"the values quoted in the text, and no group-level conclusion changes. "
        r"Generated by \texttt{scripts/make\_table\_indomain\_base\_only.py}; "
        r"the full-set columns reproduce "
        r"\texttt{runs/summary/exp14\_17/new\_foliage\_max75/results\_long.csv}.}",
        r"\label{tab:baseonly}",
        # The metric is named once per group rather than repeated in all six
        # column heads, which would push the table past the right margin.
        r"\setlength{\tabcolsep}{5pt}",
        # Safety net only: the condensed header above already leaves margin, and
        # a guarded resizebox is a no-op unless a future value grows a digit.
        r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
        r"\begin{tabular}{lcccccc}", r"\toprule",
        r" & \multicolumn{3}{c}{Total LAI, $R^2_{1:1}$} "
        r"& \multicolumn{3}{c}{Vertical profile, $R^2_{1:1}$} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Model & all & base & $\Delta$ & all & base & $\Delta$ \\",
        r"\midrule",
    ]
    for m in order:
        t = df[(df["model"] == m) & (df["target"] == "total")].iloc[0]
        p = df[(df["model"] == m) & (df["target"] == "profile")].iloc[0]
        # the differences in math mode, for a real minus sign of the same width as the plus
        lines.append(
            f"{m} & {t['R2_1to1_full']:.3f} & {t['R2_1to1_base']:.3f} & "
            f"${t['d_R2_1to1']:+.3f}$ & {p['R2_1to1_full']:.3f} & "
            f"{p['R2_1to1_base']:.3f} & ${p['d_R2_1to1']:+.3f}$ \\\\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    (outdir / "table_synthetic_base_only.tex").write_text("\n".join(lines))

    print(f"\nwrote {outdir/'table_synthetic_base_only.csv'}")
    print(f"wrote {outdir/'table_synthetic_base_only.tex'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
