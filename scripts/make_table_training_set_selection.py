#!/usr/bin/env python
"""Training-set selection table, three models across the two representation families.

The paper's Section 3.1.1 tests a directional hypothesis: The Grove grows
canopies denser than any real stand of this kind, so if that over-density is a
substantive cause of transfer error, training on less dense stands should
improve label-free transfer. Two choices shape the table:

1.  The Feature-MLP is included. It is the model the paper carries forward as
    the best label-free method, so its behavior on the candidate training sets
    has to be visible. It is a third model, not a replacement for the Random
    Forest: the Feature-MLP does not overpredict on the full stand set (it is
    slightly negative), so it cannot carry the overprediction argument alone.

2.  R^2(1:1) is the headline block and comes first. It is the only metric that
    improves for every model against every reference; the transfer bias
    improves for PointNet++ and the Random Forest but not for the Feature-MLP.

All three models are applied uncalibrated to the real ecosense site. Transfer
bias is mean(prediction - reference) in LAI units, positive = overprediction;
R^2(1:1) is the coefficient of determination about the identity line.

The long-term reference is the uncalibrated harmonized DHP series (HDHP_sub);
the slope-calibrated HDHPLAI variant is not used in the results or the paper.

Inputs (run dirs, each holding <ECO_GLOB>/summary.json)
------------------------------------------------------
    full stand set     runs/new_allstands_exp14*     (+ exp14b RF, exp14d F-MLP)
    foliation <= 75%   runs/new_foliage_max75_exp16* (+ exp16b RF, exp16d F-MLP)

A conifer-free ``deciduous`` set (runs/new_deciduous_exp15*) is not part of the table: it lowers the maximum sample LAI
but raises the median stand LAI, so it is not a density restriction.

Outputs (--outdir, default runs/summary/exp14_17/training_set_selection/)
-------------------------------------------------------------------------
    training_set_selection.csv   tidy table
    training_set_selection.tex   booktabs LaTeX table for the manuscript

Run with the project env:
    python scripts/make_table_training_set_selection.py --family exp14_16
2026-12-14: floats are written [htbp] instead of [H] (no part-empty pages; placeins keeps every float in its section).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"

# Ecosense evaluation directory to score. Narrow enough that a run bundle
# holding several evaluations resolves to the intended one.
ECO_GLOB = "ecosense_validation_*srccut_dtmz_gridcut1m_res1m"

# One generation per key: (all-stands tag, foliage-cap tag). The deciduous
# runs (exp15) are not part of the table.
FAMILIES = {
    "exp14_16": ("exp14", "exp16"),
}

# Row order inside each training-set block. It matches the model order of the
# appendix transfer table (hand-crafted features first, then the raw-point
# encoder), so a reader moving between the two tables does not have to re-orient.
# Each entry is (display name, run-dir glob suffix builder).
MODEL_ORDER = ["Feature-MLP", "Random Forest", "PointNet++"]


def datasets_for(family: str):
    """[(training-set label, {model: run-dir glob}), ...] in narrative order."""
    try:
        a, f = FAMILIES[family]
    except KeyError:
        raise SystemExit(f"unknown --family {family!r}; choose from {sorted(FAMILIES)}")
    return [
        ("Full stand set", {
            "PointNet++":    f"new_allstands_{a}_pointnet2*",
            "Random Forest": f"new_allstands_{a}b_*/random_forest",
            "Feature-MLP":   f"new_allstands_{a}d_feature_mlp",
        }),
        (r"Foliation $\le$ 75\% (adopted)", {
            "PointNet++":    f"new_foliage_max75_{f}",
            "Random Forest": f"new_foliage_max75_{f}b_*/random_forest",
            "Feature-MLP":   f"new_foliage_max75_{f}d_feature_mlp",
        }),
    ]


DATASETS = datasets_for("exp14_16")   # rebound in main() from --family
FAMILY_TEX = r"exp14\_16"             # rebound in main() from --family
FAMILY_TEX_PLAIN = "exp14_16"          # unescaped, for the LaTeX comment

# (column label, summary.json accessor)
REFS = [
    ("LT",   lambda s: s.get("model_vs_LTLAI") or {}),
    ("DHP",  lambda s: s.get("model_vs_DHPLAI") or {}),
    ("HDHP", lambda s: (((s.get("longterm_dhp") or {}).get("uncalibrated") or {})
                        .get("model_vs_HDHP") or {})),
]


def _resolve(pattern: str) -> Path:
    """Resolve a run-dir glob to exactly one directory.

    An exact directory match wins over a longer sibling, so that the plain
    ``new_deciduous_exp15`` pattern does not silently pick up
    ``new_deciduous_exp15b_baselines``.
    """
    exact = RUNS / pattern
    if exact.is_dir():
        return exact
    hits = sorted(p for p in glob.glob(str(RUNS / pattern)) if os.path.isdir(p))
    if not hits:
        raise SystemExit(f"no run directory matches {pattern!r} under {RUNS}")
    if len(hits) > 1:
        raise SystemExit(f"pattern {pattern!r} is ambiguous: {hits}")
    return Path(hits[0])


def _metrics(run_dir: Path) -> dict:
    hits = sorted(glob.glob(str(run_dir / ECO_GLOB / "summary.json")))
    if not hits:
        raise SystemExit(f"no {ECO_GLOB}/summary.json in {run_dir}")
    s = json.load(open(hits[0]))
    row: dict = {}
    for name, get in REFS:
        m = get(s)
        row[f"{name}_bias"] = m.get("bias")
        row[f"{name}_r2_1to1"] = m.get("r2")
        row[f"{name}_n"] = m.get("n")
    return row


def build() -> pd.DataFrame:
    rows = []
    for label, patterns in DATASETS:
        for model in MODEL_ORDER:
            run_dir = _resolve(patterns[model])
            rows.append({"Training set": label, "Model": model,
                         "run": os.path.relpath(run_dir, REPO),
                         **_metrics(run_dir)})
    return pd.DataFrame(rows)


def check_monotone(df: pd.DataFrame) -> None:
    """Report whether each metric improves across the training sets, in order.

    The paper claims R^2(1:1) rises for every model against every reference.
    That claim is generated from the data, so it is verified here rather than
    asserted in prose. With two training sets the check is a single comparison;
    it stays a monotonicity check so that restoring a third set needs no edit.
    """
    order = [lab for lab, _ in DATASETS]
    arrows = " -> ".join(("full" if i == 0 else
                          "adopted" if i == len(order) - 1 else lab)
                         for i, lab in enumerate(order))
    print(f"\nimprovement across the {len(order)} training sets ({arrows}):")
    for metric, want in (("r2_1to1", "rises"), ("bias", "falls")):
        bad = []
        for model in MODEL_ORDER:
            for ref, _ in REFS:
                vals = [float(df[(df["Training set"] == lab)
                                 & (df["Model"] == model)][f"{ref}_{metric}"].iloc[0])
                        for lab in order]
                ok = (all(x < y for x, y in zip(vals, vals[1:])) if want == "rises"
                      else all(x > y for x, y in zip(vals, vals[1:])))
                if not ok:
                    bad.append(f"{model}/{ref}: " + " -> ".join(f"{v:.3f}" for v in vals))
        n = len(MODEL_ORDER) * len(REFS)
        print(f"  {metric:8s} {want:6s} in {n - len(bad)}/{n} model x reference cells")
        for b in bad:
            print(f"      NOT monotone  {b}")


def to_latex(df: pd.DataFrame) -> str:
    def fmt(x, d=2):
        if x is None or pd.isna(x):
            return ""
        s = f"{x:.{d}f}"
        return f"${s}$" if s.startswith("-") else s

    ns = {name: int(df[f"{name}_n"].dropna().iloc[0]) for name, _ in REFS}
    caption = (
        "Effect of the synthetic training set on label-free transfer. "
        "Three models spanning the two supervised representation families are "
        "trained on each candidate set and applied \\emph{uncalibrated} to "
        "ECOSENSE. $R^2_{1:1}$ is the coefficient of determination about the "
        "identity line; transfer bias is mean(prediction $-$ reference) in LAI "
        "units, positive $=$ overprediction. "
        f"$n{{=}}{ns['LT']}$ for LT-LAI and DHP-LAI, $n{{=}}{ns['HDHP']}$ for "
        "HDHP-LAI."
    )
    out = [
        "\\begin{table}[htbp]", "\\centering", "\\small",
        f"\\caption{{{caption}}}", "\\label{tab:subset}",
        f"% source: scripts/make_table_training_set_selection.py --family {FAMILY_TEX_PLAIN}",
        # Eight columns of which six carry an 8-character header do not fit the
        # article text block at \\small. Tightening the inter-column padding
        # recovers most of the overflow at full size; the guarded \\resizebox
        # then scales only if anything is still too wide, and leaves the table
        # untouched otherwise. Same pattern as tables/transfer_error.tex.
        "\\setlength{\\tabcolsep}{4pt}",
        "\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%",
        "\\begin{tabular}{llcccccc}", "\\toprule",
        " & & \\multicolumn{3}{c}{$R^2_{1:1}$} "
        "& \\multicolumn{3}{c}{Transfer bias (LAI)} \\\\",
        "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
        "Training set & Model & LT-LAI & DHP-LAI & HDHP-LAI "
        "& LT-LAI & DHP-LAI & HDHP-LAI \\\\",
        "\\midrule",
    ]
    for label, _ in DATASETS:
        blk = df[df["Training set"] == label]
        for i, (_, r) in enumerate(blk.iterrows()):
            first = label if i == 0 else ""
            out.append(
                f"{first} & {r['Model']} & "
                f"{fmt(r['LT_r2_1to1'])} & {fmt(r['DHP_r2_1to1'])} & "
                f"{fmt(r['HDHP_r2_1to1'])} & "
                f"{fmt(r['LT_bias'])} & {fmt(r['DHP_bias'])} & {fmt(r['HDHP_bias'])} \\\\"
            )
        if label != DATASETS[-1][0]:
            out.append("\\addlinespace")
    out += ["\\bottomrule", "\\end{tabular}}", "\\end{table}", ""]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir",
                    default=str(RUNS / "summary" / "exp14_17" / "training_set_selection"))
    ap.add_argument("--family", default="exp14_16", choices=sorted(FAMILIES),
                    help="which generation of runs to read (default: %(default)s)")
    args = ap.parse_args()

    global DATASETS, FAMILY_TEX, FAMILY_TEX_PLAIN
    DATASETS = datasets_for(args.family)
    FAMILY_TEX = args.family.replace("_", r"\_")
    FAMILY_TEX_PLAIN = args.family

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = build()
    csv_path = outdir / "training_set_selection.csv"
    df.to_csv(csv_path, index=False)
    print("wrote", csv_path)

    tex_path = outdir / "training_set_selection.tex"
    tex_path.write_text(to_latex(df))
    print("wrote", tex_path)
    print("\n" + df.drop(columns=["run"]).to_string(index=False))
    check_monotone(df)


if __name__ == "__main__":
    main()
