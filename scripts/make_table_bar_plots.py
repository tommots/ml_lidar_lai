#!/usr/bin/env python
"""The paper's main-text result tables, in the style of the appendix result tables.

The main text reports results as tables, not bar plots. Each table is a subset of the full
appendix table where they overlap, and its short caption states no findings. The
feature-importance figure and the point-density figure remain figures.

    table                float it replaces   subset of           rows
    tab:synthetic-main   fig:synthetic       tab:synthetic       Feature-MLP, PointNet++; total LAI
                                                                 and vertical profile as two blocks
    tab:transfer-main    fig:transfer        tab:hdhp-groups     gap fraction, Feature-MLP, PointNet++
    tab:cone             fig:cone            (none)              gap fraction and the four trained models

The return-channel bar plots have no table here, because tab:returnchannels holds their values.

tab:cone has the layout of tab:returnchannels and tab:subset-full, the side-experiment tables that
show the comparison of two cases directly: each trained model on the canopy cylinder and the view
cone in adjacent rows, and one row for the gap-fraction baseline, which keeps the cylinder. Its rows
follow the paper's model order. It is written without bold, because
scripts/make_table_two_decimals.py marks the winner of each pair in the manuscript copy.

Style, as in the appendix tables: booktabs, \\small, model and group columns, the uncalibrated
metrics before the calibrated ones, two decimals rounded half up from the unrounded values, and in
every ranked column the best value in bold, ties at two decimals included. The group of the
gap-fraction row reads "parametric baseline". A four-decimal source value that lies exactly on the
two-decimal boundary stops the script.

A group that compares at least three items also has its second best value underlined, the next
distinct value at two decimals. Here that is tab:transfer-main, with three methods per group of
positions. tab:synthetic-main compares two models per block and is marked in bold only.

No \\softsep follows the gap-fraction row, because only the full-results tables of Appendix G use it.
The captions explain each mark at its first use: tab:synthetic-main, the first table with bold, says
"The better value per output is in bold.", and tab:transfer-main, the first with an underline,
explains both marks. No other caption explains them.

Changed 2026-12-10 (after a co-author's comment): the bold sentence of
tab:synthetic-main is new, because until then the bold was explained only in the next table. The two
captions are also written as the manuscript has had them since 2026-11-26 ("Table~\\ref{...} shows",
without "Appendix~\\ref{app:tables},"), so a rerun no longer reverts them.

Changed 2026-12-11: the manuscript's edits of 2026-12-10 to both captions are written too: the bold
sentence of tab:synthetic-main before the pointer to the appendix table, and "HDHP-LAI (total LAI)" in
tab:transfer-main.

Inputs
------
    runs/summary/exp21_23/v2_foliage_max75_zshift/results_{long,wide}.csv     synthetic
    runs/summary/exp21_23/trap_groups/results_groups_long.csv                 HDHP-LAI by group
    runs/summary/exp21_23/trap_groups_cone/comparison/table_cone_vs_cylinder_hdhp.csv

Outputs (runs/summary/exp21_23/bar_plot_tables/)
------------------------------------------------
    table_main_synthetic.{csv,tex}   -> the manuscript's tables/main_synthetic.tex
    table_main_transfer.{csv,tex}    -> the manuscript's tables/main_transfer.tex
    table_cone.{csv,tex}             -> the manuscript's tables/cone_vs_cylinder.tex

Run with the project env:
    python scripts/make_table_bar_plots.py

The uncalibrated errors print as MAE_{1:1} and RMSE_{1:1}, next to MAE_fit and RMSE_fit.
2026-12-14: floats are written [htbp] instead of [H] (no part-empty pages; placeins keeps every float in its section).
"""
from __future__ import annotations

import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import make_paper_v2 as P2  # noqa: E402  (labels of the second generation)

RUNS = REPO / "runs" / "summary" / "exp21_23"
OUT = RUNS / "bar_plot_tables"
SYN = RUNS / "v2_foliage_max75_zshift"
TG = RUNS / "trap_groups"
CONE = RUNS / "trap_groups_cone" / "comparison" / "table_cone_vs_cylinder_hdhp.csv"
# The group column calls the gap-fraction baseline the parametric baseline.
GROUP = {"plot_gap": "parametric baseline", "exp21b": "hand-crafted features",
         "exp21d": "hand-crafted features", "exp21": "raw-point encoder",
         "exp21c": "raw-point encoder"}
BLOCKS = [("all", "All {k} reference positions"), ("deciduous", "{k} deciduous positions"),
          ("mixed_conifer", "{k} mixed/coniferous positions")]
CENT = Decimal("0.01")


def two(v: float) -> Decimal:
    exact = Decimal(repr(float(v)))
    if exact.as_tuple().exponent >= -4 and (exact * 100) % 1 == Decimal("0.5"):
        raise SystemExit(f"{v} lies on the two-decimal boundary; take a more precise source")
    return exact.quantize(CENT, ROUND_HALF_UP)


def cell(v: Decimal | None, bold: bool, second: bool = False) -> str:
    if v is None:
        return "--"
    s = f"{v:.2f}"
    s = "0.00" if s == "-0.00" else s
    if s.startswith("-"):
        # a bold negative needs \boldmath, because \textbf does not reach into math mode
        s = rf"\boldmath${s}$" if bold else f"${s}$"
    return rf"\textbf{{{s}}}" if bold else rf"\underline{{{s}}}" if second else s


def rows_tex(keys: list[str], values: dict, ranked: dict) -> list[str]:
    """values[key] = list of Decimal or None per column; ranked[col] = 'max' / 'min'."""
    best, second = {}, {}
    for c, how in ranked.items():
        col = [values[k][c] for k in keys if values[k][c] is not None]
        order = sorted(set(col), reverse=how == "max")
        best[c] = order[0]
        if len(col) >= 3 and len(order) > 1:     # a second best only among at least three items
            second[c] = order[1]
    out = []
    for k in keys:
        cells = [cell(v, v is not None and v == best.get(c), v is not None and v == second.get(c))
                 for c, v in enumerate(values[k])]
        out.append(f"    {P2.LABEL[k]:<13} & {GROUP[k]:<21} & " + " & ".join(cells) + r" \\")
    return out


def table(caption: str, label: str, colspec: str, head: list[str], body: list[str],
          source: str) -> str:
    return "\n".join([
        r"\begin{table}[htbp]", r"  \centering", r"  \small", rf"  \caption{{{caption}}}",
        f"  % source: {source}", rf"  \label{{{label}}}",
        r"  \resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
        rf"  \begin{{tabular}}{{{colspec}}}", r"    \toprule", *head, r"    \midrule", *body,
        r"    \bottomrule", r"  \end{tabular}}", r"\end{table}", ""])


HEAD_4 = [r"    & & \multicolumn{2}{c}{Uncalibrated} & \multicolumn{2}{c}{Calibrated} \\",
          r"    \cmidrule(lr){3-4}\cmidrule(lr){5-6}",
          r"    Model & Group & $R^2_{1:1}$ & $\mathrm{RMSE}_{1:1}$ & $R^2_\text{fit}$ & $\mathrm{RMSE}_\text{fit}$ \\"]
RANK_4 = {0: "max", 1: "min", 2: "max", 3: "min"}


def synthetic() -> tuple[str, pd.DataFrame]:
    """Total LAI and the vertical LAI profile as two blocks, as the groups of tab:transfer-main.
    The profile's RMSE_fit is read from results_wide.csv (synthetic:profile:*, written by
    scripts/summarize_results.py, WIDE_EXTRA)."""
    keys = ["exp21d", "exp21"]
    long = pd.read_csv(SYN / "results_long.csv")
    long = long[long.domain == "synthetic"].set_index(["target", "model"])
    wide = pd.read_csv(SYN / "results_wide.csv").set_index("model")
    body, frames = [], []
    for target, title in (("total", "Total LAI"), ("profile", "Vertical LAI profile")):
        sub = long.loc[target].loc[keys]
        fit = wide.loc[keys, f"synthetic:{target}:RMSE_fit"]
        if fit.isna().any():
            raise SystemExit(f"results_wide.csv has no synthetic:{target}:RMSE_fit for "
                             f"{fit[fit.isna()].index.tolist()}")
        df = pd.DataFrame({"R2_1to1": sub["R2_1to1"], "RMSE": sub["RMSE"],
                           "R2_fit": sub["R2_fit"], "RMSE_fit": fit, "n": sub["n"]})
        if body:
            body.append(r"    \midrule")
        body.append(rf"    \multicolumn{{6}}{{l}}{{\emph{{{title}}}}} \\")
        values = {k: [two(v) for v in df.loc[k, ["R2_1to1", "RMSE", "R2_fit", "RMSE_fit"]]]
                  for k in keys}
        body += rows_tex(keys, values, RANK_4)
        frames.append(df.assign(target=target))
    n = int(long.loc["total"].loc[keys, "n"].iloc[0])
    caption = (rf"Model performance on held-out synthetic test stands ($n={n}$; "
               r"Section~\ref{sec:eval-synth}). Errors in LAI units, for the profile in partial LAI "
               r"per height bin. The better value per output is in bold. "
               r"Table~\ref{tab:synthetic} shows all models.")
    src = ("runs/summary/exp21_23/v2_foliage_max75_zshift/results_long.csv (R2_1to1, RMSE, R2_fit; "
           "synthetic, total and profile) and results_wide.csv (synthetic:{total,profile}:RMSE_fit), "
           "exp21d and exp21, from scripts/make_table_bar_plots.py; replaces the bar plot "
           "fig:synthetic")
    return table(caption, "tab:synthetic-main", "llcccc", HEAD_4, body, src), \
        pd.concat(frames).reset_index()


def transfer() -> tuple[str, pd.DataFrame]:
    keys = ["plot_gap", "exp21d", "exp21"]
    g = pd.read_csv(TG / "results_groups_long.csv")
    g = g[(g.woody_variant == "mean (primary)") & (g.target == "HDHP")].set_index(
        ["trap_group", "model"])
    body, frames = [], []
    for d, title in BLOCKS:
        sub = g.loc[d].loc[keys, ["r2", "rmse", "fit_r2", "rmse_fit", "n", "n_traps"]]
        if sub["n"].nunique() != 1:
            raise SystemExit(f"methods disagree on n in the {d} group")
        k, n = int(sub["n_traps"].iloc[0]), int(sub["n"].iloc[0])
        if body:
            body.append(r"    \midrule")
        body.append(rf"    \multicolumn{{6}}{{l}}{{\emph{{{title.format(k=f'${k}$')} ($n={n}$)}}}} \\")
        values = {m: [two(v) for v in sub.loc[m, ["r2", "rmse", "fit_r2", "rmse_fit"]]]
                  for m in keys}
        body += rows_tex(keys, values, RANK_4)
        frames.append(sub.assign(trap_group=d))
    caption = (r"Model performance on real data against HDHP-LAI (total LAI), over all $24$ reference positions "
               r"and by group of positions, each on $25$ dates. Errors in LAI units. "
               r"Table~\ref{tab:hdhp-groups} shows all methods and "
               r"metrics. The best value per group is in bold and the second best underlined.")
    src = ("runs/summary/exp21_23/trap_groups/results_groups_long.csv (r2, rmse, fit_r2, rmse_fit; "
           "target HDHP, woody_variant mean (primary)), plot_gap, exp21d, exp21, from "
           "scripts/make_table_bar_plots.py; a subset of tab:hdhp-groups; replaces the bar plot "
           "fig:transfer")
    return table(caption, "tab:transfer-main", "llcccc", HEAD_4, body, src), \
        pd.concat(frames).reset_index()


def cone() -> tuple[str, pd.DataFrame]:
    keys = ["plot_gap", "exp21d", "exp21b", "exp21", "exp21c"]
    c = pd.read_csv(CONE)
    c = c[c.trap_group == "all"].set_index("model").loc[keys]
    if c["n"].nunique() != 1:
        raise SystemExit("methods disagree on n")
    cols = ["R2_1to1_cylinder", "R2_1to1_cone", "MAE_cylinder", "MAE_cone",
            "R2_fit_cylinder", "R2_fit_cone", "MAE_fit_cylinder", "MAE_fit_cone"]
    body = []
    for i, k in enumerate(keys):
        if i:
            body.append(r"    \addlinespace")
        for case, shown in (("cylinder", "canopy cylinder"), ("cone", "view cone")):
            # the gap-fraction baseline has no vertical profile and keeps the cylinder
            if k == "plot_gap" and case == "cone":
                continue
            cells = " & ".join(cell(two(c.at[k, f"{m}_{case}"]), False)
                               for m in ("R2_1to1", "R2_fit", "MAE", "MAE_fit"))
            body.append(f"    {P2.LABEL[k]:<13} & {shown:<15} & {cells} \\\\")
    head = [r"    Model & Aggregation & $R^2_{1:1}$ & $R^2_\text{fit}$ & $\mathrm{MAE}_{1:1}$ & "
            r"$\mathrm{MAE}_\text{fit}$ \\"]
    n = int(c["n"].iloc[0])
    caption = (r"Model performance on real data in the canopy cylinder and within the "
               r"$20^{\circ}$ view cone of the field references, against HDHP-LAI over all $24$ "
               rf"reference positions on $25$ dates ($n={n}$). The gap-fraction baseline keeps the "
               r"cylinder, and the calibration is fitted separately for cylinder and cone. Errors "
               r"are in LAI units, and the $\text{fit}$ subscript marks the calibrated value.")
    src = ("runs/summary/exp21_23/trap_groups_cone/comparison/table_cone_vs_cylinder_hdhp.csv "
           "(trap_group all), from scripts/make_paper_v2_cone.py compare "
           "(scripts/make_table_cone_vs_cylinder.py), tabulated by scripts/make_table_bar_plots.py; "
           "the winner of each pair in bold from scripts/make_table_two_decimals.py; replaces the "
           "bar plot fig:cone")
    return table(caption, "tab:cone", "llcccc", head, body, src), c[cols + ["n"]].reset_index()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for stem, build in (("table_main_synthetic", synthetic), ("table_main_transfer", transfer),
                        ("table_cone", cone)):
        tex, df = build()
        (OUT / f"{stem}.tex").write_text(tex)
        df.to_csv(OUT / f"{stem}.csv", index=False)
        print(f"wrote {(OUT / stem).relative_to(REPO)}.{{tex,csv}}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
