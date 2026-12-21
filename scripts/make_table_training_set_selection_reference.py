#!/usr/bin/env python
"""Training-set selection table against one reference, plus the full table for the appendix.

The main text evaluates real-data transfer against HDHP-LAI alone and keeps the
two short-term references (LT-LAI, DHP-LAI) for the appendix. This generator writes
both tables of Section 3.1.1 from the run bundles that
scripts/make_table_training_set_selection.py reads:

    training_set_selection_<ref>.tex   main text, label tab:subset: the chosen
                                       reference only, R2(1:1) and transfer bias
    training_set_selection_full.tex    appendix, label tab:subset-full: all three
                                       references, the table of the original
                                       generator with its label and caption
                                       adapted to sit beside the first

It imports the run layout, the metric extraction, the full-table
LaTeX writer and the improvement check from
scripts/make_table_training_set_selection.py, and restricts its reference list
(REFS) for this process where only one reference is wanted. That file is not
edited, and its own output (training_set_selection.tex) is left as it is.

Inputs (run dirs, each holding <ECO_GLOB>/summary.json)
------------------------------------------------------
    full stand set     runs/new_allstands_exp14*     (+ exp14b RF, exp14d F-MLP)
    foliation <= 75%   runs/new_foliage_max75_exp16* (+ exp16b RF, exp16d F-MLP)

Outputs (runs/summary/exp14_17/training_set_selection/)
-------------------------------------------------------
    training_set_selection_<ref>.{csv,tex}
    training_set_selection_full.tex

Run with the project env:
    python scripts/make_table_training_set_selection_reference.py \
        --family exp14_16 --reference HDHP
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

import make_table_training_set_selection as mts  # noqa: E402

REF_NAME = {"LT": "LT-LAI", "DHP": "DHP-LAI", "HDHP": "HDHP-LAI"}
ALL_REFS = list(mts.REFS)


def _fmt(x, d=2) -> str:
    if x is None or pd.isna(x):
        return ""
    s = f"{x:.{d}f}"
    return f"${s}$" if s.startswith("-") else s


def to_latex_single(df: pd.DataFrame, ref: str, family: str) -> str:
    """Main-text table: one reference, R2(1:1) and transfer bias side by side."""
    name = REF_NAME[ref]
    n = int(df[f"{ref}_n"].dropna().iloc[0])
    caption = (
        "Effect of the synthetic training set on label-free transfer against "
        f"{name}. Three models spanning the two supervised representation "
        "families are trained on each candidate set and applied "
        "\\emph{uncalibrated} to ECOSENSE. $R^2_{1:1}$ is the coefficient of "
        "determination about the identity line; transfer bias is "
        "mean(prediction $-$ reference) in LAI units, positive $=$ "
        f"overprediction. $n{{=}}{n}$. Table~\\ref{{tab:subset-full}} adds the "
        "two short-term references."
    )
    out = [
        "\\begin{table}[htbp]", "\\centering", "\\small",
        f"\\caption{{{caption}}}", "\\label{tab:subset}",
        "% source: scripts/make_table_training_set_selection_reference.py "
        f"--family {family} --reference {ref}",
        "\\begin{tabular}{llcc}", "\\toprule",
        "Training set & Model & $R^2_{1:1}$ & Transfer bias (LAI) \\\\",
        "\\midrule",
    ]
    for label, _ in mts.DATASETS:
        blk = df[df["Training set"] == label]
        for i, (_, r) in enumerate(blk.iterrows()):
            first = label if i == 0 else ""
            out.append(f"{first} & {r['Model']} & {_fmt(r[f'{ref}_r2_1to1'])} & "
                       f"{_fmt(r[f'{ref}_bias'])} \\\\")
        if label != mts.DATASETS[-1][0]:
            out.append("\\addlinespace")
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(out)


def to_latex_full(df: pd.DataFrame, ref: str, family: str) -> str:
    """Appendix table: the original three-reference table, relabelled.

    The body is mts.to_latex unchanged; only the label, the opening of the
    caption and the source comment differ, so the two tables cannot carry the
    same label and the appendix one points back at the main-text one.
    """
    tex = mts.to_latex(df)
    swaps = [
        ("\\label{tab:subset}", "\\label{tab:subset-full}"),
        ("\\caption{Effect of the synthetic training set on label-free transfer. ",
         "\\caption{Effect of the synthetic training set on label-free transfer, "
         "against all three ECOSENSE references; Table~\\ref{tab:subset} gives "
         f"{REF_NAME[ref]} alone. "),
        (f"% source: scripts/make_table_training_set_selection.py --family {family}",
         "% source: scripts/make_table_training_set_selection_reference.py "
         f"--family {family} (full table)"),
    ]
    for old, new in swaps:
        if old not in tex:
            raise SystemExit(f"make_table_training_set_selection.to_latex changed; "
                             f"cannot find {old!r}")
        tex = tex.replace(old, new)
    return tex


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir",
                    default=str(RUNS / "summary" / "exp14_17" / "training_set_selection"))
    ap.add_argument("--family", default="exp14_16", choices=sorted(mts.FAMILIES),
                    help="which generation of runs to read (default: %(default)s)")
    ap.add_argument("--reference", default="HDHP", choices=list(REF_NAME),
                    help="reference of the main-text table (default: %(default)s)")
    args = ap.parse_args()

    mts.DATASETS = mts.datasets_for(args.family)
    mts.FAMILY_TEX = args.family.replace("_", r"\_")
    mts.FAMILY_TEX_PLAIN = args.family
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    full = mts.build()   # every reference, as the original generator reads them
    tag = args.reference.lower()
    cols = ["Training set", "Model", "run"] + [
        f"{args.reference}_{k}" for k in ("r2_1to1", "bias", "n")]
    full[cols].to_csv(outdir / f"training_set_selection_{tag}.csv", index=False)
    (outdir / f"training_set_selection_{tag}.tex").write_text(
        to_latex_single(full, args.reference, args.family))
    (outdir / "training_set_selection_full.tex").write_text(
        to_latex_full(full, args.reference, args.family))
    print(f"wrote {outdir}/training_set_selection_{tag}.{{csv,tex}} and "
          f"training_set_selection_full.tex")
    print("\n" + full[cols].drop(columns=["run"]).to_string(index=False))

    # The improvement check of the original, restricted to the chosen reference.
    mts.REFS = [r for r in ALL_REFS if r[0] == args.reference]
    mts.check_monotone(full)


if __name__ == "__main__":
    main()
