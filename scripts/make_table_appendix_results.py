#!/usr/bin/env python
"""Appendix result tables: the full metric set of every model.

Every number the paper reports has to be readable in a table, so the appendix
tables carry, beside R2 and MAE, the RMSE in both calibration states and the
vertical LAI profile.

Two fragments are written, each meant to be \\input into sections/appendix.tex:

  table_appendix_synthetic.tex   one table, two sub-tables:
                                 (a) total LAI: R2(1:1), R2(fit), MAE, MAE_fit,
                                     RMSE, RMSE_fit
                                 (b) vertical LAI profile: the same six metrics
  table_appendix_transfer_rmse.tex   one sub-table, RMSE and RMSE_fit against the
                                 three ECOSENSE references, shaped to sit beside
                                 the MAE sub-table that make_table_error_metrics.py
                                 writes.

The profile's calibrated errors. Every eval bundle holds MAE_fit and RMSE_fit for
the profile (profile_overall, pooled over all height bins of all samples), and
scripts/summarize_results.py writes them as ``synthetic:profile:*`` to
results_wide.csv (WIDE_EXTRA), so the profile sub-table has the six columns of the
total. A results_wide.csv without them stops the script.

Row order. The transfer sub-table follows the fixed order of the MAE sub-table it
sits beside (TRANSFER_ORDER), so a model's MAE and its RMSE can be read across. The
synthetic sub-tables take the same order, without the gap-fraction baseline, which
has no synthetic rows.

Style of the full-results tables: the captions do not explain the bold, the group of
the gap-fraction row reads "parametric baseline", and \\softsep (main.tex: extra
vertical space, no rule) follows that row. Only the full-results tables of Appendix G
use \\softsep.

Inputs
------
    <results-dir>/results_long.csv        synthetic R2, MAE, RMSE
    <results-dir>/results_wide.csv        synthetic *_fit errors
    <outdir>/table_transfer.csv           transfer RMSE, RMSE_fit
    (defaults: --results-dir runs/summary/<dataset>/, --outdir runs/summary/<dataset>_paper/)

Outputs  (<outdir>/)
--------------------
    table_appendix_synthetic.{csv,tex}
    table_appendix_transfer_rmse.{csv,tex}

Both .tex fragments use the same guarded \\resizebox as the other tables, so a
wide one shrinks to the text width instead of running into the margin.

Writes only these fragments into the paper output group; reads no run bundle and
changes no other generator. Model labels and the group remap are imported from
scripts/plot_paper_figures.py so the tables and the figures name the same model
the same way.

Run with the project env:
    python scripts/make_table_appendix_results.py \\
        --results-dir runs/summary/exp14_17/new_foliage_max75 \\
        --outdir runs/summary/exp14_17/new_foliage_max75_paper \\
        --exclude exp17 exp17b exp17d

The uncalibrated errors print as MAE_{1:1} and RMSE_{1:1}, next to MAE_fit and RMSE_fit.
2026-12-14: floats are written [htbp] instead of [H] (no part-empty pages; placeins keeps every float in its section).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
sys.path.insert(0, str(Path(__file__).resolve().parent))

import plot_paper_figures as ppf  # noqa: E402  (MODEL_LABEL, GROUP_REMAP, MODEL_ORDER)

RESIZE_OPEN = r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%"

REFS = ["DHP", "LT", "HDHP"]
REF_LABEL = {"DHP": "DHP-LAI", "LT": "LT-LAI", "HDHP": "HDHP-LAI"}
# Fixed order of the MAE sub-table this one sits beside, so the two read across.
TRANSFER_ORDER = ["Gap fraction", "Feature-MLP", "Random Forest", "PointNet++",
                  "PointNet", "KPConv", "Fusion-A", "Fusion-B", "Fusion-C"]

# metric key -> (column header, "max" or "min" is best)
HEAD = {
    "R2_1to1": (r"$R^2_{1:1}$", "max"),
    "R2_fit": (r"$R^2_\text{fit}$", "max"),
    "MAE": (r"$\mathrm{MAE}_{1:1}$", "min"),
    "MAE_fit": (r"$\mathrm{MAE}_\text{fit}$", "min"),
    "RMSE": (r"$\mathrm{RMSE}_{1:1}$", "min"),
    "RMSE_fit": (r"$\mathrm{RMSE}_\text{fit}$", "min"),
}


def _cells(df: pd.DataFrame, metrics: list[str], fmt: dict[str, str]) -> list[str]:
    """Table body rows, with the best value in each metric column bolded."""
    best = {m: (df[m].idxmax() if HEAD[m][1] == "max" else df[m].idxmin())
            for m in metrics}
    rows = []
    for i in df.index:
        vals = []
        for m in metrics:
            v = fmt[m] % df.at[i, m]
            vals.append(rf"\textbf{{{v}}}" if best[m] == i else v)
        rows.append(f"    {df.at[i, 'Model']:<13} & {df.at[i, 'Group']:<21} & "
                    + " & ".join(vals) + r" \\")
    return rows


def synthetic(results_dir: Path, exclude: list[str] | None) -> dict[str, pd.DataFrame]:
    long = pd.read_csv(results_dir / "results_long.csv")
    long = long[long.domain == "synthetic"].copy()
    if exclude:
        long = long[~long.model.isin(exclude)].copy()
    long["group"] = long["group"].replace(ppf.GROUP_REMAP)

    wide = pd.read_csv(results_dir / "results_wide.csv").set_index("model")
    out = {}
    for tgt in ("total", "profile"):
        d = long[long.target == tgt].copy()
        d["Model"] = d["model"].map(ppf.MODEL_LABEL)
        d = d.rename(columns={"group": "Group"})
        for m in ("MAE_fit", "RMSE_fit"):
            col = f"synthetic:{tgt}:{m}"
            if col not in wide.columns:     # the profile's: see the docstring
                raise SystemExit(f"{results_dir / 'results_wide.csv'} has no {col}; re-run "
                                 "scripts/summarize_results.py (make_paper_v2.py summary)")
            d[m] = [wide.at[k, col] for k in d["model"]]
        out[tgt] = d
    # The fixed order of the transfer tables, so a model sits in the same row of both
    # sub-tables and of tab:transfer and tab:hdhp-groups (docstring).
    models = set(out["total"]["Model"])
    if not models <= set(TRANSFER_ORDER):
        raise SystemExit(f"not in TRANSFER_ORDER: {sorted(models - set(TRANSFER_ORDER))}")
    order = [m for m in TRANSFER_ORDER if m in models]
    for tgt in out:
        out[tgt] = (out[tgt].set_index("Model").loc[order].reset_index()
                    .reset_index(drop=True))
    return out


def write_synthetic_tex(d: dict[str, pd.DataFrame], path: Path, n_total: int) -> None:
    tot_m = ["R2_1to1", "R2_fit", "MAE", "MAE_fit", "RMSE", "RMSE_fit"]
    pro_m = tot_m                       # the six columns of the total (docstring)
    fmt3 = {m: "%.3f" for m in HEAD}
    tot = "\n".join(_cells(d["total"], tot_m, fmt3))
    pro = "\n".join(_cells(d["profile"], pro_m, fmt3))
    tot_head = " & ".join(HEAD[m][0] for m in tot_m)
    pro_head = " & ".join(HEAD[m][0] for m in pro_m)
    path.write_text(rf"""\begin{{table}}[htbp]
  \centering
  \small
  \caption{{Coefficient of determination and error on synthetic test stands: total LAI in (a), vertical LAI
    profile in (b). The $\text{{fit}}$ subscript marks the value after the two-parameter
    calibration, which has to be applied because error magnitudes, unlike $R^2_\text{{fit}}$, are
    not calibration-invariant. Errors are in LAI units for the total and in partial LAI for the
    profile. Both parts share one row order.
    $n={n_total}$ (Section~\ref{{sec:eval-synth}}).}}
  \label{{tab:synthetic}}

  \begin{{subtable}}{{\linewidth}}
    \centering
    \small
    \caption{{Total LAI.}}
    \label{{tab:synthetic-total}}
    {RESIZE_OPEN}
  \begin{{tabular}}{{llcccccc}}
    \toprule
    Model & Group & {tot_head} \\
    \midrule
{tot}
    \bottomrule
  \end{{tabular}}}}
  \end{{subtable}}

  \vspace{{1.1em}}

  \begin{{subtable}}{{\linewidth}}
    \centering
    \small
    \caption{{Vertical LAI profile, as partial LAI per 2\,m height bin.}}
    \label{{tab:synthetic-profile}}
    {RESIZE_OPEN}
  \begin{{tabular}}{{llcccccc}}
    \toprule
    Model & Group & {pro_head} \\
    \midrule
{pro}
    \bottomrule
  \end{{tabular}}}}
  \end{{subtable}}
\end{{table}}
""")
    print(f"wrote {path}")


def transfer_rmse(paper_dir: Path) -> pd.DataFrame:
    t = pd.read_csv(paper_dir / "table_transfer.csv")
    t["Group"] = t["Group"].replace(ppf.GROUP_REMAP)
    wide = t.pivot(index=["Model", "Group"], columns="Target",
                   values=["RMSE", "RMSE_fit"])
    wide.columns = [f"{m}_{k}" for m, k in wide.columns]
    wide = wide.reset_index()
    wide = (wide.set_index("Model").loc[TRANSFER_ORDER].reset_index()
            .reset_index(drop=True))
    return wide


def write_transfer_tex(df: pd.DataFrame, path: Path) -> None:
    cols = [f"RMSE_{k}" for k in REFS] + [f"RMSE_fit_{k}" for k in REFS]
    best = {c: df[c].idxmin() for c in cols}

    def cell(i, col):
        v = f"{df.at[i, col]:.3f}"
        return rf"\textbf{{{v}}}" if best[col] == i else v

    lines = []
    for i in df.index:
        vals = " & ".join(cell(i, f"RMSE_{k}") for k in REFS)
        cal = " & ".join(cell(i, f"RMSE_fit_{k}") for k in REFS)
        gap = df.at[i, "Model"] == "Gap fraction"
        group = "parametric baseline" if gap else df.at[i, "Group"]
        lines.append(f"    {df.at[i, 'Model']:<13} & {group:<21} & {vals} & {cal} \\\\")
        if gap:
            lines.append(r"    \softsep{8}")
    body = "\n".join(lines)
    path.write_text(rf"""\begin{{subtable}}{{\linewidth}}
  \centering
  \small
  \caption{{Error magnitude, as RMSE in LAI units, which weights the tail of the error
    distribution more heavily than MAE.}}
  \label{{tab:transfer-rmse}}
  {RESIZE_OPEN}
  \begin{{tabular}}{{llcccccc}}
    \toprule
    & & \multicolumn{{3}}{{c}}{{$\mathrm{{RMSE}}_{{1:1}}$ (uncalibrated)}} & \multicolumn{{3}}{{c}}{{$\mathrm{{RMSE}}_\text{{fit}}$ (calibrated)}} \\
    \cmidrule(lr){{3-5}}\cmidrule(lr){{6-8}}
    Model & Group & {REF_LABEL['DHP']} & {REF_LABEL['LT']} & {REF_LABEL['HDHP']} & {REF_LABEL['DHP']} & {REF_LABEL['LT']} & {REF_LABEL['HDHP']} \\
    \midrule
{body}
    \bottomrule
  \end{{tabular}}}}
\end{{subtable}}
""")
    print(f"wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="new_foliage_max75")
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--exclude", nargs="*", default=None)
    args = ap.parse_args()

    resdir = Path(args.results_dir) if args.results_dir \
        else RUNS / "summary" / args.dataset
    outdir = Path(args.outdir) if args.outdir \
        else RUNS / "summary" / f"{args.dataset}_paper"
    outdir.mkdir(parents=True, exist_ok=True)

    syn = synthetic(resdir, args.exclude)
    n_total = int(syn["total"]["n"].iloc[0])
    write_synthetic_tex(syn, outdir / "table_appendix_synthetic.tex", n_total)
    pd.concat([syn["total"].assign(Target="total"),
               syn["profile"].assign(Target="profile")]).to_csv(
        outdir / "table_appendix_synthetic.csv", index=False)

    tr = transfer_rmse(outdir)
    write_transfer_tex(tr, outdir / "table_appendix_transfer_rmse.tex")
    tr.to_csv(outdir / "table_appendix_transfer_rmse.csv", index=False)
    print("Done. Outputs in", outdir)


if __name__ == "__main__":
    main()
