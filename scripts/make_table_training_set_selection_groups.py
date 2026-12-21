#!/usr/bin/env python
"""Training-set selection tables (tab:subset, tab:subset-full) on the 24-trap basis.

scripts/make_table_training_set_selection_reference.py writes both tables from the
deciduous run bundles. This generator writes the same two tables from the paper's
24-trap basis in runs/summary/exp14_17/trap_groups/results_groups_long.csv (written by
scripts/make_table_trap_groups.py): HDHP-LAI and DHP-LAI on all 24 reference positions,
LT-LAI on the 15 deciduous positions. tab:subset (not in the paper) goes through that
script's LaTeX writer.

Paired layout of tab:subset-full. to_latex_paired() writes it in the layout of
tab:returnchannels (scripts/plot_return_channels.py), so that the results of the two
training sets compare directly: one block per reference, in that table's block order,
and each model on the two training sets in adjacent rows, with the metric columns R2(1:1),
R2(fit), MAE and MAE(fit), plus the bias that the appendix text and the Discussion quote.
The rows follow the paper's model order. Values are written at three decimals, because
scripts/make_table_two_decimals.py rounds them in the manuscript copy from the unrounded
source values and sets the winner of each pair in bold.

The table has no synthetic part like (a) of tab:returnchannels: the two training sets have
disjoint test stands, so their synthetic scores are not a direct comparison.

--groups-dir replaces runs/summary/exp14_17/trap_groups, e.g. by the view-cone variant
runs/summary/exp14_17/trap_groups_cone; the source named in the CSV and the LaTeX
comment follows it.

Outputs (--outdir, default <groups-dir>/paper/, i.e. runs/summary/exp14_17/trap_groups/paper/)
-----------------------------------------------------------------------------------------------
    training_set_selection_hdhp.{csv,tex}   main text, label tab:subset
    training_set_selection_full.{csv,tex}   appendix, label tab:subset-full

Changed 2026-12-09: a thin space before every percent sign, as in the rest of the paper (after a co-author's
comment); the adopted training set and the caption read 75 percent with it; scripts/make_table_two_decimals.py accepts the new label.

Run with the project env:
    python scripts/make_table_training_set_selection_groups.py
(scripts/make_paper_v2_appendix.py subset runs it for the second generation.)

The uncalibrated errors print as MAE_{1:1} and RMSE_{1:1}, next to MAE_fit and RMSE_fit.
2026-12-14: floats are written [htbp] instead of [H] (no part-empty pages; placeins keeps every float in its section).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import make_table_training_set_selection as mts             # noqa: E402
import make_table_training_set_selection_reference as mtsr  # noqa: E402

GROUPS_LONG = REPO / "runs" / "summary" / "exp14_17" / "trap_groups" / "results_groups_long.csv"
# The paper's basis: HDHP-LAI and DHP-LAI on all 24 traps, LT-LAI on the 15 deciduous.
BASIS = {"HDHP": "all", "DHP": "all", "LT": "deciduous"}
OUT = REPO / "runs" / "summary" / "exp14_17" / "trap_groups" / "paper"
# (training-set label from mts.DATASETS, model name) -> results key
KEYS = {"Full stand set": {"PointNet++": "exp14", "Random Forest": "exp14b",
                           "Feature-MLP": "exp14d"},
        "adopted": {"PointNet++": "exp16", "Random Forest": "exp16b", "Feature-MLP": "exp16d"}}
# tab:subset-full in the layout of tab:returnchannels: block order, metrics, plus the bias;
# rows in the paper's model order
PAIRED_REFS = ["DHP", "LT", "HDHP"]
PAIRED_MODELS = ["Feature-MLP", "Random Forest", "PointNet++"]
PAIRED_METRICS = ["r2_1to1", "r2_fit", "mae", "mae_fit", "bias"]
# row labels of the two training sets, read by scripts/make_table_two_decimals.py (_subset)
FULL_SET, ADOPTED_SET = "full stand set", r"foliation $\le$ 75\,\%"


def _shown(p: Path) -> str:
    """p relative to the repository when it lies inside it, else as given."""
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


def build() -> pd.DataFrame:
    res = pd.read_csv(GROUPS_LONG)
    res = res[res.woody_variant == "mean (primary)"].set_index(["model", "trap_group", "target"])
    rows = []
    for label, _ in mts.DATASETS:
        keys = KEYS["Full stand set"] if label == "Full stand set" else KEYS["adopted"]
        for model in mts.MODEL_ORDER:
            k = keys[model]
            row = {"Training set": label, "Model": model,
                   "run": f"{_shown(GROUPS_LONG)} [{k}]"}
            for ref, _ in mts.REFS:
                r = res.loc[(k, BASIS[ref], ref)]
                row[f"{ref}_bias"] = float(r["bias"])
                row[f"{ref}_r2_1to1"] = float(r["r2"])
                row[f"{ref}_r2_fit"] = float(r["fit_r2"])
                row[f"{ref}_mae"] = float(r["mae"])
                row[f"{ref}_mae_fit"] = float(r["mae_fit"])
                row[f"{ref}_n"] = int(r["n"])
            rows.append(row)
    return pd.DataFrame(rows)


def _num(x: float) -> str:
    s = f"{x:.3f}"
    return f"${s}$" if s.startswith("-") else s


def to_latex_paired(df: pd.DataFrame) -> str:
    """tab:subset-full: per reference, each model on the two training sets in adjacent rows."""
    (full_label, _), (adopted_label, _) = mts.DATASETS
    ns = {ref: int(df[f"{ref}_n"].iloc[0]) for ref in PAIRED_REFS}
    caption = (
        "Training-set comparison: transfer against the three ECOSENSE references after training "
        "on the full stand set and on the adopted set with foliation $\\le$ 75\\,\\%, with otherwise "
        "identical settings. All values are total LAI, errors and bias are in LAI units, and the "
        "$\\text{fit}$ subscript marks the calibrated value. Positive bias is overprediction. "
        f"$n={ns['DHP']}$ for DHP-LAI ($24$ reference positions on $4$ dates), $n={ns['LT']}$ for "
        f"LT-LAI ($15$ deciduous positions on $4$ dates) and $n={ns['HDHP']}$ for HDHP-LAI ($24$ "
        "positions on $25$ dates)."
    )
    out = [
        "\\begin{table}[htbp]", "  \\centering", "  \\small",
        f"  \\caption{{{caption}}}",
        "  % source: scripts/make_table_training_set_selection_groups.py (full table)",
        "  \\label{tab:subset-full}",
        "  \\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%",
        "  \\begin{tabular}{llccccc}", "    \\toprule",
        "    Model & Training set & $R^2_{1:1}$ & $R^2_\\text{fit}$ & $\\mathrm{MAE}_{1:1}$ & "
        "$\\mathrm{MAE}_\\text{fit}$ & Bias \\\\",
        "    \\midrule",
    ]
    for i, ref in enumerate(PAIRED_REFS):
        if i:
            out.append("    \\addlinespace")
        out.append(f"    \\multicolumn{{7}}{{l}}{{\\emph{{{mtsr.REF_NAME[ref]}}}}} \\\\")
        for j, model in enumerate(PAIRED_MODELS):
            if j:
                out.append("    \\addlinespace")
            for label, shown in ((full_label, FULL_SET), (adopted_label, ADOPTED_SET)):
                r = df[(df["Training set"] == label) & (df["Model"] == model)].iloc[0]
                cells = " & ".join(_num(r[f"{ref}_{k}"]) for k in PAIRED_METRICS)
                out.append(f"    {model:<13} & {shown:<20} & {cells} \\\\")
    out += ["    \\bottomrule", "  \\end{tabular}}", "\\end{table}", ""]
    return "\n".join(out)


def main() -> None:
    global GROUPS_LONG, OUT
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups-dir", default=str(GROUPS_LONG.parent),
                    help="output of scripts/make_table_trap_groups.py to read")
    ap.add_argument("--outdir", default=None, help="default: <groups-dir>/paper")
    args = ap.parse_args()
    groups_dir = Path(args.groups_dir).absolute()
    GROUPS_LONG, OUT = groups_dir / GROUPS_LONG.name, groups_dir / OUT.name
    outdir = Path(args.outdir) if args.outdir else OUT
    outdir.mkdir(parents=True, exist_ok=True)
    mts.DATASETS = mts.datasets_for("exp14_16")
    mts.FAMILY_TEX, mts.FAMILY_TEX_PLAIN = r"exp14\_16", "exp14_16"

    full = build()
    single = mtsr.to_latex_single(full, "HDHP", "exp14_16").replace(
        "% source: scripts/make_table_training_set_selection_reference.py --family exp14_16 "
        "--reference HDHP",
        "% source: scripts/make_table_training_set_selection_groups.py "
        f"({_shown(GROUPS_LONG)})")
    tex_full = to_latex_paired(full)
    cols = ["Training set", "Model", "run"] + [f"HDHP_{k}" for k in ("r2_1to1", "bias", "n")]
    full[cols].to_csv(outdir / "training_set_selection_hdhp.csv", index=False)
    (outdir / "training_set_selection_hdhp.tex").write_text(single)
    (outdir / "training_set_selection_full.tex").write_text(tex_full)
    full.to_csv(outdir / "training_set_selection_full.csv", index=False)
    print(full[cols].drop(columns=["run"]).to_string(index=False))
    mts.check_monotone(full)
    print(f"wrote {outdir}/training_set_selection_hdhp.{{csv,tex}} and "
          "training_set_selection_full.{csv,tex}")


if __name__ == "__main__":
    main()
