#!/usr/bin/env python
"""Every method against HDHP-LAI by group of reference positions: the appendix table tab:hdhp-groups.

The main text shows the gap-fraction baseline, the Feature-MLP and PointNet++ only. This table
gives every method of the appendix tables against HDHP-LAI, over all 24 reference positions and per group of
positions, in all metrics of tab:metrics:

    uncalibrated   R2(1:1), RMSE, MAE, bias, slope a (OLS of prediction on reference)
    calibrated     R2(fit), RMSE_fit, MAE_fit, with the calibration fitted within each group

In each group of positions and ranked column the best value at two decimals is bold and the next
distinct value is underlined, ties included, as in the other full-results tables. The bias and the
slope are not ranked.

The values are read, not recomputed, from the scoring of scripts/make_table_trap_groups.py (run
through scripts/make_paper_v2.py trapgroups), which also feeds fig:transfer. The block of all 24
positions must reproduce the paper basis to 1e-5, or nothing is written.

Inputs
------
    runs/summary/exp21_23/trap_groups/results_groups_long.csv        target HDHP, "mean (primary)"
    runs/summary/exp21_23/trap_groups/paper_basis/results_long.csv   check of the block of all 24

Outputs (runs/summary/exp21_23/trap_groups/paper_appendix/)
-----------------------------------------------------------
    table_hdhp_groups.csv    trap_group, n_traps, n, model, label and the eight metrics
    table_hdhp_groups.tex    the float, copied to the manuscript's tables/hdhp_groups.tex

Run with the project env:
    python scripts/make_table_hdhp_groups.py

The uncalibrated errors print as MAE_{1:1} and RMSE_{1:1}, next to MAE_fit and RMSE_fit.
2026-12-14: floats are written [htbp] instead of [H] (no part-empty pages; placeins keeps every float in its section).
"""
from __future__ import annotations

import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import make_paper_v2 as P2  # noqa: E402  (keys, labels and paths of the second generation)

TG = P2.TG_OUT
OUT = TG / "paper_appendix"
STEM = "table_hdhp_groups"
# The paper's model order: the baseline, then the trained models.
KEYS = ["plot_gap", *P2.MAIN_KEYS]
GROUPS = [("all", "All {k} reference positions"), ("deciduous", "{k} deciduous positions"),
          ("mixed_conifer", "{k} mixed/coniferous positions")]
# (column in results_groups_long, header, best: max / min / None = not ranked)
COLUMNS = [("r2", r"$R^2_{1:1}$", "max"), ("rmse", r"$\mathrm{RMSE}_{1:1}$", "min"), ("mae", r"$\mathrm{MAE}_{1:1}$", "min"),
           ("bias", "Bias", None), ("fit_slope", r"Slope $a$", None),
           ("fit_r2", r"$R^2_\text{fit}$", "max"), ("rmse_fit", r"$\mathrm{RMSE}_\text{fit}$", "min"),
           ("mae_fit", r"$\mathrm{MAE}_\text{fit}$", "min")]
# results_groups_long column -> paper_basis/results_long column, for the check of all 24 positions
BASIS = {"r2": "R2_1to1", "rmse": "RMSE", "mae": "MAE", "bias": "bias", "fit_slope": "slope",
         "fit_r2": "R2_fit"}

CAPTION = r"""Model performance on real data against HDHP-LAI for every method, by group of reference positions: all $24$ positions ($n=600$), the $15$ deciduous ($n=375$) and the $9$ mixed/coniferous positions ($n=225$), each on $25$ dates.
    The uncalibrated metrics are $R^2_{1:1}$, $\mathrm{RMSE}_{1:1}$, $\mathrm{MAE}_{1:1}$, the bias and the slope $a$ (Table~\ref{tab:metrics}), and the calibrated ones $R^2_\text{fit}$, $\mathrm{RMSE}_\text{fit}$ and $\mathrm{MAE}_\text{fit}$, with the calibration fitted within each group.
    Errors and bias are in LAI units.
    Every method has a higher $R^2_{1:1}$ and $R^2_\text{fit}$ at the deciduous than at the mixed/coniferous positions."""
# Two decimals, as everywhere in the paper (scripts/make_table_two_decimals.py),
# rounded half up from the unrounded values; ties at two decimals share the bold.
CENT = Decimal("0.01")


def two(v: float) -> Decimal:
    return Decimal(repr(float(v))).quantize(CENT, ROUND_HALF_UP)


def load() -> pd.DataFrame:
    g = pd.read_csv(TG / "results_groups_long.csv")
    g = g[(g.woody_variant == "mean (primary)") & (g.target == "HDHP") & g.model.isin(KEYS)]
    missing = {(d, k) for d, _ in GROUPS for k in KEYS} - set(zip(g.trap_group, g.model))
    if missing or g.duplicated(["trap_group", "model"]).any():
        raise SystemExit(f"results_groups_long.csv: missing {sorted(missing)} or duplicate rows")
    for d, _ in GROUPS:
        if g.loc[g.trap_group == d, "n"].nunique() != 1:
            raise SystemExit(f"methods disagree on n in the {d} group")
    # The block of all 24 positions is fig:transfer's and tab:transfer's basis: it must match.
    basis = pd.read_csv(TG / "paper_basis" / "results_long.csv")
    basis = basis[(basis.domain == "ecosense") & (basis.target == "HDHP")].set_index("model")
    a = g[g.trap_group == "all"].set_index("model")
    for col, bcol in BASIS.items():
        diff = np.abs(a.loc[KEYS, col].to_numpy() - basis.loc[KEYS, bcol].to_numpy()).max()
        if not diff < 1e-5:
            raise SystemExit(f"all 24 positions: {col} differs from the paper basis by {diff:.2e}")
    g = g.assign(label=g.model.map(P2.LABEL))
    order = {k: i for i, k in enumerate(KEYS)}
    g = g.sort_values(["trap_group", "model"], key=lambda s: s.map(
        {d: i for i, (d, _) in enumerate(GROUPS)} if s.name == "trap_group" else order))
    return g[["trap_group", "n_traps", "n", "model", "label", *[c for c, _, _ in COLUMNS]]]


def fmt(v: float) -> str:
    s = f"{two(v):.2f}"
    if s == "-0.00":
        s = "0.00"
    return f"${s}$" if s.startswith("-") else s


def marked(s: str, is_best: bool, is_second: bool) -> str:
    """A cell with its mark. A bold negative needs \\boldmath, because \\textbf stops at math mode."""
    if is_best:
        return rf"\textbf{{\boldmath{s}}}" if s.startswith("$") else rf"\textbf{{{s}}}"
    return rf"\underline{{{s}}}" if is_second else s


def latex(df: pd.DataFrame) -> str:
    head = " & ".join(["Model", *[h for _, h, _ in COLUMNS]])
    rows = []
    for d, title in GROUPS:
        sub = df[df.trap_group == d].set_index("model").loc[KEYS]
        k, n = int(sub.n_traps.iloc[0]), int(sub.n.iloc[0])
        # every method equal to the best at two decimals is bold, and every method equal to the
        # next distinct value is underlined
        best, second = {}, {}
        for c, _, how in COLUMNS:
            if how:
                r = sub[c].map(two)
                order = sorted(set(r), reverse=how == "max")
                best[c] = set(r.index[r == order[0]])
                second[c] = set(r.index[r == order[1]])
        rows += [r"    \midrule",
                 rf"    \multicolumn{{{len(COLUMNS) + 1}}}{{l}}{{\emph{{{title.format(k=f'${k}$')} ($n={n}$)}}}} \\",
                 r"    \addlinespace[2pt]"]
        for key, r in sub.iterrows():
            cells = [marked(fmt(r[c]), key in best.get(c, ()), key in second.get(c, ()))
                     for c, _, _ in COLUMNS]
            rows.append(f"    {r.label:<13} & " + " & ".join(cells) + r" \\")
            if key == "plot_gap":   # soft rule after the baseline, defined in main.tex
                rows.append(rf"    \softsep{{{len(COLUMNS) + 1}}}")
    src = ("% source: runs/summary/exp21_23/trap_groups/results_groups_long.csv (target HDHP, "
           "woody_variant mean (primary); " + ", ".join(KEYS) + "), from "
           "scripts/make_table_hdhp_groups.py, which checks the block of all 24 positions against "
           "trap_groups/paper_basis/results_long.csv")
    return "\n".join([
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \small",
        rf"  \caption{{{CAPTION}}}",
        f"  {src}",
        r"  \label{tab:hdhp-groups}",
        r"  \resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
        rf"  \begin{{tabular}}{{l{'c' * len(COLUMNS)}}}",
        r"    \toprule",
        r"    & \multicolumn{5}{c}{Uncalibrated} & \multicolumn{3}{c}{Calibrated} \\",
        r"    \cmidrule(lr){2-6}\cmidrule(lr){7-9}",
        f"    {head} \\\\",
        *rows,
        r"    \bottomrule",
        r"  \end{tabular}}",
        r"\end{table}",
        ""])


def main() -> int:
    df = load()
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{STEM}.csv", index=False)
    (OUT / f"{STEM}.tex").write_text(latex(df))
    print(df.round(3).to_string(index=False))
    print(f"wrote {(OUT / STEM).relative_to(REPO)}.{{csv,tex}}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
