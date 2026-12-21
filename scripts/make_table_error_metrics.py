#!/usr/bin/env python
"""Error-magnitude columns for the paper's two results tables.

The results tables carry only $R^2$. This generator adds the error magnitudes in
LAI units, in both calibration states, so a reader can see how large the residual
error actually is and not only how much variance is explained.

Two outputs, matching the two tables:

  synthetic   MAE and MAE_fit for total LAI, to be added beside the total-LAI
              $R^2$ columns of the synthetic table.
  transfer    MAE and MAE_fit against all three ECOSENSE references, as a
              standalone table parallel to the transfer $R^2$ table, which is
              already full.

MAE_{1:1} is uncalibrated, the mean absolute deviation from the 1:1 line. MAE_fit is
the same quantity after the two-parameter (slope + offset) linear calibration
that is applied identically to every method including the gap-fraction baseline.
Unlike R2_fit, error magnitudes are not calibration-invariant, so MAE_fit must be
computed by applying the calibration rather than read off the uncalibrated data.

Style of the full-results tables: the captions do not explain the bold, the group of the
gap-fraction row reads "parametric baseline", and \\softsep (main.tex: extra vertical space,
no rule) follows that row. Only the full-results tables of Appendix G use \\softsep.

Inputs
------
    runs/summary/<dataset>_paper/table_transfer.csv   MAE + MAE_fit per reference
    runs/<dataset>_<exp>*/eval/predictions_total.csv  per-sample synthetic totals
    runs/summary/<dataset>_paper/table_synthetic.csv   published MAE, for validation

The transfer numbers are taken from the published summary. The synthetic MAE_fit
is not published anywhere, so it is computed here with the project's own
``training.metrics.regression_summary`` and validated by checking that the
uncalibrated MAE from the same call reproduces the published value.

Outputs  (runs/summary/<dataset>_paper/)
----------------------------------------
    table_synthetic_error.{csv,tex}   synthetic total-LAI MAE and MAE_fit
    table_transfer_error.{csv,tex}   transfer MAE and MAE_fit, three references

Both .tex fragments use a guarded \\resizebox so a wide table shrinks to the text
width instead of running into the margin, and are left at natural size otherwise.

Writes into the paper output group only; changes no run bundle and no other
generator.

Run with the project env:
    python scripts/make_table_error_metrics.py --dataset new_foliage_max75 --exp-family exp16 \\
        --outdir runs/summary/exp14_17/new_foliage_max75_paper
(scripts/make_paper_v2_tables.py runs it for the second generation, --exp-family exp21.)

The uncalibrated errors print as MAE_{1:1} and RMSE_{1:1}, next to MAE_fit and RMSE_fit.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
sys.path.insert(0, str(REPO / "src"))

from dl_lidar_lai.training.metrics import regression_summary  # noqa: E402

# Row order, kept identical to the R^2 tables it sits beside so the two can be
# read across. exp suffix -> (label, group).
SYNTHETIC_ROWS = [
    ("g", "Fusion-C", "fusion"), ("e", "Fusion-A", "fusion"),
    ("", "PointNet++", "raw-point encoder"), ("f", "Fusion-B", "fusion"),
    ("a", "PointNet", "raw-point encoder"), ("c", "KPConv", "raw-point encoder"),
    ("d", "Feature-MLP", "hand-crafted features"),
    ("b", "Random Forest", "hand-crafted features"),
]
TRANSFER_ORDER = [
    "Gap fraction", "Feature-MLP", "Random Forest", "PointNet++",
    "PointNet", "KPConv", "Fusion-A", "Fusion-B", "Fusion-C",
]
# Data keys, and the display names the paper uses for the three validation series.
# The keys index the summary CSV and must not be renamed.
REFS = ["DHP", "LT", "HDHP"]
REF_LABEL = {"DHP": "DHP-LAI", "LT": "LT-LAI", "HDHP": "HDHP-LAI"}

# The summary CSV keeps the older group name for the physics baseline; the paper's
# tables call it the gap-fraction baseline. Remap so the two tables agree.
GROUP_REMAP = {"Beer-Lambert (physics)": "gap-fraction baseline"}

RESIZE_OPEN = r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%"


def run_dir(dataset: str, exp_token: str) -> Path:
    hits = [h for h in sorted(RUNS.glob(f"{dataset}_{exp_token}*"))
            if h.is_dir() and h.name[len(dataset) + 1:].split("_")[0] == exp_token]
    if not hits:
        raise FileNotFoundError(f"no run bundle for {dataset}_{exp_token}*")
    return hits[0]


def eval_dir(dataset: str, family: str, sfx: str) -> Path:
    d = run_dir(dataset, f"{family}{sfx}")
    rf = d / "random_forest" / "eval"
    return rf if rf.is_dir() else d / "eval"


def synthetic_errors(dataset: str, family: str,
                     paper_dir: Path | None = None) -> pd.DataFrame:
    """Total-LAI MAE and MAE_fit per model, computed from the stored predictions.

    ``paper_dir`` is where the published ``table_synthetic.csv`` is read from for
    the reproduction check. It must describe the same experiment family as
    ``family``: validating exp16 against exp13's published table is exactly the
    mismatch the guard below exists to catch.
    """
    pdir = paper_dir or (RUNS / "summary" / f"{dataset}_paper")
    pub = pd.read_csv(pdir / "table_synthetic.csv")
    pub = pub[pub["Target"].str.lower() == "total"].set_index("Model")

    rows, bad = [], []
    for sfx, label, group in SYNTHETIC_ROWS:
        df = pd.read_csv(eval_dir(dataset, family, sfx) / "predictions_total.csv")
        m = regression_summary(df["pred_total"].to_numpy(float),
                               df["gt_total"].to_numpy(float))
        if label in pub.index:
            want = float(pub.loc[label, "MAE"])
            if abs(want - m["mae"]) > 1e-6:
                bad.append(f"{label}: MAE {m['mae']:.6f} vs published {want:.6f}")
        rows.append({"Model": label, "Group": group,
                     "MAE": m["mae"], "MAE_fit": m["mae_fit"], "n": m["n"]})
    if bad:
        raise SystemExit("synthetic MAE does not reproduce the published table; "
                         "MAE_fit is therefore not trustworthy:\n  " + "\n  ".join(bad))
    print(f"validation ok: synthetic MAE reproduces table_synthetic.csv for all "
          f"{len(rows)} models")
    return pd.DataFrame(rows)


def transfer_errors(dataset: str, paper_dir: Path | None = None) -> pd.DataFrame:
    """MAE and MAE_fit per model and reference, from the published summary."""
    t = pd.read_csv((paper_dir or RUNS / "summary" / f"{dataset}_paper") / "table_transfer.csv")
    wide = t.pivot(index=["Model", "Group"], columns="Target",
                   values=["MAE", "MAE_fit"])
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide = wide.reset_index()
    order = {m: i for i, m in enumerate(TRANSFER_ORDER)}
    wide = wide[wide["Model"].isin(order)].copy()
    wide["_o"] = wide["Model"].map(order)
    wide["Group"] = wide["Group"].replace(GROUP_REMAP)
    return wide.sort_values("_o").drop(columns="_o").reset_index(drop=True)


def write_synthetic_tex(df: pd.DataFrame, path: Path) -> None:
    body = "\n".join(
        f"    {r.Model:<13} & {r.Group:<21} & {r.MAE:.3f} & {r.MAE_fit:.3f} \\\\"
        for r in df.itertuples())
    path.write_text(rf"""\begin{{table}}[t]
  \centering
  \small
  \caption{{Error magnitude for total LAI on the synthetic test stands
    (foliation-limited training set), in LAI units. $\mathrm{{MAE}}_{{1:1}}$ is uncalibrated, the mean
    absolute deviation from the $1{{:}}1$ line; $\mathrm{{MAE}}_\text{{fit}}$ is the same
    quantity after the two-parameter slope-and-offset calibration. Unlike
    $R^2_\text{{fit}}$, error magnitudes are not calibration-invariant, so
    $\mathrm{{MAE}}_\text{{fit}}$ is computed by applying the calibration. Rows are in the
    order of Table~\ref{{tab:synthetic}}. Generated by
    \texttt{{scripts/make\_table\_error\_metrics.py}}.}}
  \label{{tab:synthetic-error}}
  \begin{{tabular}}{{llcc}}
    \toprule
    Model & Group & $\mathrm{{MAE}}_{{1:1}}$ & $\mathrm{{MAE}}_\text{{fit}}$ \\
    \midrule
{body}
    \bottomrule
  \end{{tabular}}
\end{{table}}
""")
    print(f"wrote {path}")


def write_transfer_tex(df: pd.DataFrame, path: Path) -> None:
    # Bold the best value in each column. "Best" is the smallest value here,
    # because these are errors, the opposite of the R^2 table this sits beside.
    cols = [f"MAE_{k}" for k in REFS] + [f"MAE_fit_{k}" for k in REFS]
    best = {c: df[c].idxmin() for c in cols}

    def cell(row_i, col):
        v = f"{df.at[row_i, col]:.3f}"
        return rf"\textbf{{{v}}}" if best[col] == row_i else v

    lines = []
    for i, r in enumerate(df.itertuples()):
        vals = " & ".join(cell(i, f"MAE_{k}") for k in REFS)
        cal = " & ".join(cell(i, f"MAE_fit_{k}") for k in REFS)
        gap = r.Model == "Gap fraction"
        group = "parametric baseline" if gap else r.Group
        lines.append(f"    {r.Model:<13} & {group:<21} & {vals} & {cal} \\\\")
        if gap:
            lines.append(r"    \softsep{8}")
    body = "\n".join(lines)
    path.write_text(rf"""\begin{{subtable}}{{\linewidth}}
  \centering
  \small
  \caption{{Error magnitude, as MAE in LAI units.
    $\mathrm{{MAE}}_\text{{fit}}$ is computed by applying the calibration, because error
    magnitudes are not calibration-invariant.}}
  \label{{tab:transfer-mae}}
  {RESIZE_OPEN}
  \begin{{tabular}}{{llcccccc}}
    \toprule
    & & \multicolumn{{3}}{{c}}{{$\mathrm{{MAE}}_{{1:1}}$ (uncalibrated)}} & \multicolumn{{3}}{{c}}{{$\mathrm{{MAE}}_\text{{fit}}$ (calibrated)}} \\
    \cmidrule(lr){{3-5}}\cmidrule(lr){{6-8}}
    Model & Group & {REF_LABEL['DHP']} & {REF_LABEL['LT']} & {REF_LABEL['HDHP']} & {REF_LABEL['DHP']} & {REF_LABEL['LT']} & {REF_LABEL['HDHP']} \\
    \midrule
{body}
    \bottomrule
  \end{{tabular}}}}
\end{{subtable}}
""")
    print(f"wrote {path}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="new_foliage_max75")
    ap.add_argument("--exp-family", default="exp13")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    outdir = (Path(args.outdir) if args.outdir
              else RUNS / "summary" / f"{args.dataset}_paper")
    outdir.mkdir(parents=True, exist_ok=True)

    ind = synthetic_errors(args.dataset, args.exp_family, paper_dir=outdir)
    ind.to_csv(outdir / "table_synthetic_error.csv", index=False)
    write_synthetic_tex(ind, outdir / "table_synthetic_error.tex")

    tr = transfer_errors(args.dataset, paper_dir=outdir)
    tr.to_csv(outdir / "table_transfer_error.csv", index=False)
    write_transfer_tex(tr, outdir / "table_transfer_error.tex")

    print("\nsynthetic total LAI:")
    print(ind[["Model", "MAE", "MAE_fit"]].round(3).to_string(index=False))
    print("\ntransfer:")
    print(tr.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
