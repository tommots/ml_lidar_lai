#!/usr/bin/env python
"""Leaf area kept by the mesh simplification, per species and setting (paper: Appendix app:meshes,
Table tab:leaf-area-kept; cited in the Methods mesh-simplification paragraph).

For each of the six species, the leaf area of the tree as simplified, as a percentage of the
original leaf area, at the minor and at the major reduction of tab:meshsettings. The trees are those
of fig:mesh-simplification, the six-species stand at 5 m target
height; each tree's leaf area is the sum over its twig models (The Grove Twig models), each counted
as often as growpy copies it into the tree. The major reduction is applied to the same twig models.

Inputs (read-only)
------------------
    runs/summary/mesh_simplification/facts.json   species.<key>.tree_parts.leaf.<o|minor|major>.area_m2,
                                                   from scripts/plot_mesh_simplification.py --stage detail

Outputs (--outdir, default runs/summary/mesh_simplification/)
-------------------------------------------------------------
    table_leaf_area_kept.csv   species, original leaf area (m2), kept share per setting (%)
    table_leaf_area_kept.tex   the float the manuscript inputs as tables/mesh_leaf_area.tex

Changed 2026-12-09: a thin space before every percent sign, as in the rest of the paper (after a co-author's
comment); the caption reads 100 percent with it.

Run with the project env:
    python scripts/make_table_mesh_leaf_area.py
2026-12-14: floats are written [htbp] instead of [H] (no part-empty pages; placeins keeps every float in its section).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import plot_grove_meshes as G  # noqa: E402  species order

DEFAULT_OUT = REPO / "runs" / "summary" / "mesh_simplification"
FACTS = DEFAULT_OUT / "facts.json"
# the row names of tab:meshsettings
NAME = {"selected_european_beech": "Beech", "selected_european_oak": "Oak",
        "selected_paper_birch": "Birch", "selected_sycamore_maple": "Maple",
        "selected_scots_pine": "Scots pine", "selected_silver_fir": "Silver fir"}


def table(facts: dict) -> pd.DataFrame:
    rows = []
    for sp in G.SPECIES_ORDER:
        key = G.SPECIES[sp][0]
        leaf = facts["species"][key]["tree_parts"]["leaf"]
        rows.append(dict(species=NAME[key], leaf_area_original_m2=leaf["o"]["area_m2"],
                         **{f"kept_{s}_pct": 100 * leaf[s]["area_m2"] / leaf["o"]["area_m2"]
                            for s in ("minor", "major")}))
    return pd.DataFrame(rows)


def latex(df: pd.DataFrame, stand: str) -> str:
    body = "\n".join(f"    {r.species:<11s} & {r.kept_minor_pct:.2f} & {r.kept_major_pct:.2f} \\\\"
                     for r in df.itertuples())
    return rf"""\begin{{table}}[htbp]
  \centering
  \small
  \caption{{Leaf area kept by the mesh simplification, as the percentage of the original leaf area of each tree, at the minor and the major reduction (Table~\ref{{tab:meshsettings}}).
    The trees are those of Figure~\ref{{fig:mesh-simplification}}, with each The Grove Twig model counted as often as it is copied into the tree.
    Values above 100\,\% mean that the simplified leaves are larger than the original ones.}}
  % source: runs/summary/mesh_simplification/table_leaf_area_kept.tex and .csv, from scripts/make_table_mesh_leaf_area.py, on runs/summary/mesh_simplification/facts.json (species.<key>.tree_parts.leaf.<state>.area_m2, scripts/plot_mesh_simplification.py --stage detail), the six trees of {stand}
  \label{{tab:leaf-area-kept}}
  \begin{{tabular}}{{lcc}}
    \toprule
    & \multicolumn{{2}}{{c}}{{Leaf area kept [\%]}} \\
    \cmidrule(lr){{2-3}}
    Species & Minor reduction & Major reduction \\
    \midrule
{body}
    \bottomrule
  \end{{tabular}}
\end{{table}}
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--outdir", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args()
    facts = json.loads(FACTS.read_text())
    df = table(facts)
    a.outdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.outdir / "table_leaf_area_kept.csv", index=False, float_format="%.4f")
    (a.outdir / "table_leaf_area_kept.tex").write_text(latex(df, facts["stand"]))
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
