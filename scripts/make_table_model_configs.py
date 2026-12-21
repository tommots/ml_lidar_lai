#!/usr/bin/env python
"""Model-configuration table for the paper appendix.

Emits one row per compared model with its representation, encoder/regressor,
the hyperparameters that actually differ between runs, and the trained
parameter count -- read from the resolved configs and run manifests so the
table cannot drift from what was run.

Inputs (run folders runs/<dataset>_<exp>*, <exp> from --exp-family)
------
    runs/<dataset>_<exp>*/config_resolved.yaml   resolved config per run
    runs/<dataset>_<exp>*/run_manifest.json      model.n_parameters
    runs/<dataset>_<exp>b_baselines/random_forest/fit_summary.json
                                                 Random-Forest params (no manifest)

Outputs  (--outdir, default runs/summary/<dataset>_paper/)
----------------------------------------------------------
    table_model_configs.csv     one row per model
    table_model_configs.tex     booktabs LaTeX for the appendix

Notes
-----
The Random Forest and Beer-Lambert are not torch models: the former reports its
forest size instead of a parameter count, the latter has a single optical
constant and no training. Both are marked accordingly rather than left blank.

Writes into the paper output group only; changes no runs/<exp>/ bundle and no
other generator.

Run with the project env:
    python scripts/make_table_model_configs.py --dataset new_foliage_max75 --exp-family exp16 \\
        --outdir runs/summary/exp14_17/new_foliage_max75_paper
(scripts/make_paper_v2_docs.py modelconfigs runs it for the second generation, --exp-family exp21.)
2026-12-14: floats are written [htbp] instead of [H] (no part-empty pages; placeins keeps every float in its section).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"

# experiment suffix within a family -> (display label, group, representation).
# The family is chosen with --exp-family so the table describes whichever
# generation of runs the paper reports. Rows in the paper's model order.
MODEL_SUFFIXES = [
    ("d", "Feature-MLP",   "hand-crafted features", "35-d descriptor"),
    ("b", "Random Forest", "hand-crafted features", "35-d descriptor"),
    ("",  "PointNet++",    "raw-point encoder",     "16,384 points"),
    ("a", "PointNet",      "raw-point encoder",     "16,384 points"),
    ("c", "KPConv",        "raw-point encoder",     "16,384 points"),
    ("e", "Fusion-A",      "fusion",                "points + descriptor"),
    ("f", "Fusion-B",      "fusion",                "points + descriptor"),
    ("g", "Fusion-C",      "fusion",                "points + descriptor"),
]


def models_for(family: str):
    return [(f"{family}{sfx}", lbl, grp, rep)
            for sfx, lbl, grp, rep in MODEL_SUFFIXES]


MODELS = models_for("exp10")   # rebound in main() from --exp-family

# model-config keys worth reporting, in display order
FUSION_KEYS = ["fuse_point_proj", "fuse_normalize", "fuse_point_dropout",
               "fuse_aux_head", "fuse_aux_weight"]


def _run_dir(dataset: str, exp: str) -> Path | None:
    hits = sorted(RUNS.glob(f"{dataset}_{exp}_*")) + sorted(RUNS.glob(f"{dataset}_{exp}"))
    # 'exp10' must not swallow exp10a/b/c...: compare the experiment token that
    # follows the dataset prefix (the dataset name itself contains underscores).
    hits = [h for h in hits
            if h.is_dir() and h.name[len(dataset) + 1:].split("_")[0] == exp]
    return hits[0] if hits else None


def _fmt(v) -> str:
    if v is None:
        return "--"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def _encoder_detail(mcfg: dict, label: str) -> str:
    """Short description of the encoder / regressor configuration.

    Dispatch on the *model name*, never on which keys happen to be present:
    the resolved config for ``pointnet`` still carries the inherited
    ``sa_layers`` block, but PointNetLAI never reads it (it has no local
    hierarchy -- that is what makes it the control), so keying off
    ``sa_layers`` would credit it with set abstraction it does not use.
    KPConv likewise stores its schedule under ``stages``, not ``sa_layers``.
    """
    name = str(mcfg.get("name", "")).lower()
    if name == "pointnet":
        gm = "-".join(str(h) for h in (mcfg.get("global_mlp") or []))
        return f"global max-pool, no local hierarchy; global MLP {gm}"
    if name.startswith("pointnet2"):
        sa = mcfg.get("sa_layers") or []
        radii = ", ".join(_fmt(l.get("radius")) for l in sa)
        return f"{len(sa)} SA layers (SSG), radii {radii}"
    if name == "kpconv":
        st = mcfg.get("stages") or []
        radii = ", ".join(_fmt(l.get("radius")) for l in st)
        return (f"{len(st)} stages, radii {radii}; "
                f"{mcfg.get('n_kernel_points')} kernel points")
    if "feature_mlp" in name:
        return "hidden " + "-".join(str(h) for h in (mcfg.get("hidden") or []))
    return "--"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="foliage_max75")
    ap.add_argument("--exp-family", default="exp10",
                    help="experiment family whose resolved configs are read, "
                         "e.g. exp16 (default: %(default)s)")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    outdir = Path(args.outdir) if args.outdir else RUNS / "summary" / f"{args.dataset}_paper"
    outdir.mkdir(parents=True, exist_ok=True)

    rows = []
    for exp, label, group, representation in models_for(args.exp_family):
        d = _run_dir(args.dataset, exp)
        if d is None:
            print(f"  ! no run dir for {exp}; skipped")
            continue
        if label == "Random Forest":
            # Random Forest: not a torch run -- config and params live under
            # random_forest/, and there is no run_manifest.json.
            fs = json.loads((d / "random_forest" / "fit_summary.json").read_text())
            p = fs.get("params", {})
            mcfg = {}
            detail = (f"{p.get('n_estimators')} trees, "
                      f"min samples/leaf {p.get('min_samples_leaf')}")
            size = f"{p.get('n_estimators')} trees"
        else:
            cfg = yaml.safe_load((d / "config_resolved.yaml").read_text())
            mcfg = cfg.get("model", {}) or {}
            man = json.loads((d / "run_manifest.json").read_text())
            n_par = man.get("model", {}).get("n_parameters")
            detail = _encoder_detail(mcfg, label)
            size = f"{n_par/1e6:.2f} M" if n_par else "--"

        extras = ""
        if group == "fusion":
            present = [f"{k.replace('fuse_', '').replace('_', ' ')} {_fmt(mcfg.get(k))}"
                       for k in FUSION_KEYS if mcfg.get(k) is not None]
            extras = "; ".join(present) if present else "plain concatenation"

        rows.append({
            "Model": label,
            "Group": group,
            "Input representation": representation,
            "Encoder / regressor": detail,
            "Fusion settings": extras or "--",
            "Size": size,
            "_run": d.name,
        })
        print(f"  {label:14s} <- {d.name}")

    df = pd.DataFrame(rows)
    df.to_csv(outdir / "table_model_configs.csv", index=False)

    # LaTeX-ise only for the .tex; the CSV stays plain text. Escaping is
    # column-aware on purpose: a blanket "--"->"---" would also rewrite the
    # layer-width separators ("256-256-128"), and a blanket " M"->"\,M" would
    # corrupt "global MLP".
    tx = df.drop(columns=["_run"]).copy()
    for col in tx.columns:
        tx[col] = (tx[col].astype(str)
                   .str.replace("_", r"\_", regex=False)
                   .str.replace("16,384", r"16{,}384", regex=False))
        # em dash only for whole cells that are the empty placeholder
        tx[col] = tx[col].where(tx[col] != "--", r"--")
    tx["Size"] = tx["Size"].str.replace(r"^([\d.]+) M$", r"\1\\,M", regex=True)
    tex = tx.to_latex(
        index=False, escape=False,
        # Wrapping columns for the three that carry prose. Fixed widths let the
        # long encoder and fusion settings break over lines instead of forcing
        # the whole table through a \resizebox, which shrank every cell to
        # roughly half the body-text size.
        # All six columns are proportional to \linewidth so the total width is
        # bounded by construction. Absolute cm widths left the l and r columns
        # free to take their natural width, which pushed the table past the
        # right margin. The fractions sum to 0.86, leaving room for the
        # inter-column padding set below.
        column_format=(r"p{0.11\linewidth} p{0.11\linewidth} p{0.10\linewidth} "
                       r"p{0.25\linewidth} p{0.21\linewidth} p{0.08\linewidth}"),
        caption=("Configuration of every compared model, read from the resolved run "
                 "configs and manifests. Radii are in the normalized frame whose $xy$ "
                 "unit is the 6\\,m context width. Size is the trained parameter count "
                 "(forest size for the Random Forest)."),
        label="tab:modelconfigs",
    )
    # Paper-ready: pin with [H] (project convention). No \resizebox: the p
    # columns above already keep the table inside \linewidth, and scaling would
    # undo the point of wrapping. \footnotesize plus tighter inter-column
    # padding buys the width the wrapped columns need.
    tex = (tex.replace(r"\begin{table}",
                       "\\begin{table}[htbp]\n\\centering\n\\footnotesize\n"
                       "\\setlength{\\tabcolsep}{3pt}")
              .replace(r"\begin{tabular}", "\\begin{tabular}")
              .replace(r"\end{tabular}", "\\end{tabular}"))
    # Ragged-right inside the wrapped columns; justified text in a 3 cm column
    # opens large inter-word gaps.
    tex = tex.replace(r"\begin{tabular}", "\\raggedright\n\\begin{tabular}", 1)
    (outdir / "table_model_configs.tex").write_text(tex)
    print("wrote table_model_configs.{csv,tex} ->", outdir)


if __name__ == "__main__":
    main()
