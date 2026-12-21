#!/usr/bin/env python
"""Synthetic stand inventory, split so each row has one mesh simplification setting.

A composition whose stands are meshed at two reduction settings would, grouped by
composition only, show "minor, major" in one row and merge the target heights, twig
densities and foliation levels of both, so a reader could not tell which stand was
simplified how.

This generator splits every such composition into one row per setting, and
computes the target heights, twig densities, foliation levels, stand count and LAI
range for each half from the stands that belong to it. The twig density is one of
the five parameters the Methods says the inventory spans and one of the parameters
the split rows differ in.

Where the setting comes from. It is not stored as a field; it is encoded in
``stand_id`` as the mesh resolution, the number of vertices around the tree base:
``_res16`` is the major reduction and the absence of the token is the default
resolution of 32, the minor reduction (Appendix, mesh simplification settings).
Every other column is likewise parsed from ``stand_id``, so nothing here is
hand-maintained except the species labels, which the id does not spell out.

2026-12-09: the column is "Side-twig density [%]" (was "Twig density [-]"). The parameter is The Grove's
twig Density, the share of side twigs kept (growpy keeps each side twig with that probability; end twigs
always stay), and the values parsed from stand_id are percent, so "[-]" was the wrong unit.

The caption gives the per-object cap as 13 GB: the largest stand mesh is 12.26 GiB
(13.16 GB decimal) in runs/summary/compute/scans.csv.

Inputs (read-only)
------------------
    data/<version>/voxels_1m/stands_index.parquet   stand_id, overall_lai, the rows of the
                                                    stands of --dataset <version>/<subset>
                                                    (scripts/synthetic_data.py; a legacy name
                                                    such as v2_all_stands is an alias)

Outputs (--outdir, default runs/summary/stands/)
------------------------------------------------
    table_stand_inventory_split.{csv,tex}

--dataset defaults to the subset v1/all_stands; the paper's tables use --dataset
v2/foliage_max75 and v2/all_stands.

Run with the project env:
    python scripts/make_table_stands_by_simplification.py
2026-12-14: floats are written [htbp] instead of [H] (no part-empty pages; placeins keeps every float in its section).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import synthetic_data as SD  # noqa: E402  the synthetic datasets, read through the layout resolver

OUTDIR = REPO / "runs" / "summary" / "stands"

# Mesh resolution token in stand_id -> the reduction setting it names. 32 is the
# default and is written as no token at all.
RES_TO_SETTING = {"32": "minor", "16": "major"}

# stand_id family -> the species composition, which the id does not spell out.
# The wording of the composition column of the paper's inventory table.
COMPOSITION = {
    "stand_2trees_beech": "2 beech",
    "stand_2trees_maple": "2 maple",
    "stand_4trees_beechmaple": "beech + 3 maple",
    "stand_4trees_deciduous": "beech, oak, birch, maple",
    "stand_5trees_beechmaple": "beech + 4 maple",
    "stand_5trees_mixed": "fir, beech, birch, oak, maple",
    "stand_6trees_all": "beech, oak, birch, maple, fir, pine",
}
# Row order: by tree count, then the two halves of a split composition with the
# minor reduction (shorter stands) first.
FAMILY_ORDER = list(COMPOSITION)
SETTING_ORDER = {"minor": 0, "major": 1}

RESIZE = r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%"


def parse(dataset: str) -> pd.DataFrame:
    ref = SD.dataset(dataset)
    src = f"{SD.rel(ref.kind_dir('voxels_1m') / SD.STANDS_INDEX)} (the stands of {SD.name(ref)})"
    d = SD.stands_index(ref)
    s = d["stand_id"].astype(str)
    out = d.assign(
        family=s.str.extract(r"^(stand_\d+trees_[a-z]+)")[0],
        trees=s.str.extract(r"^stand_(\d+)trees")[0].astype(int),
        spacing=s.str.extract(r"_dist(\d+)m")[0].astype(int),
        height=s.str.extract(r"_height(\d+)m")[0].astype(int),
        twig=s.str.extract(r"_dens(\d+)")[0].astype(int),
        foliation=s.str.extract(r"_foliage(\d+)")[0].astype(int),
        res=s.str.extract(r"_res(\d+)")[0].fillna("32"),
    )
    bad = out[out.family.isna() | out.height.isna()]
    if len(bad):
        raise SystemExit(f"unparsed stand_id(s): {list(bad['stand_id'][:5])}")
    out["setting"] = out["res"].map(RES_TO_SETTING)
    if out["setting"].isna().any():
        raise SystemExit(f"unknown mesh resolution(s): "
                         f"{sorted(set(out.loc[out.setting.isna(), 'res']))}")
    print(f"read {len(out)} stands from {src}")
    return out


def collapse(d: pd.DataFrame) -> pd.DataFrame:
    """One row per (composition, simplification setting)."""
    def lst(v):
        return ", ".join(str(x) for x in sorted(set(v)))

    rows = []
    for (fam, setting), g in d.groupby(["family", "setting"]):
        rows.append({
            "Composition": COMPOSITION.get(fam, fam),
            "Trees": int(g.trees.iloc[0]),
            "Spacing": int(g.spacing.iloc[0]),
            "Target height": lst(g.height),
            "Side-twig density": lst(g.twig),
            "Simplification": setting,
            "Foliation": lst(g.foliation),
            "n": len(g),
            "LAI min": g.overall_lai.min(),
            "LAI max": g.overall_lai.max(),
            "_fam": fam,
        })
    r = pd.DataFrame(rows)
    r["_o1"] = r["_fam"].map({f: i for i, f in enumerate(FAMILY_ORDER)})
    r["_o2"] = r["Simplification"].map(SETTING_ORDER)
    return r.sort_values(["_o1", "_o2"]).drop(columns=["_o1", "_o2"]).reset_index(drop=True)


def _range(lo: float, hi: float) -> str:
    """A one-stand row has no range to show, so print the single value."""
    return f"{lo:.1f}" if abs(hi - lo) < 0.05 else f"{lo:.1f}--{hi:.1f}"


def write_tex(r: pd.DataFrame, d: pd.DataFrame, path: Path) -> None:
    body = []
    for i, row in r.iterrows():
        # a rule between compositions, so the two halves of a split one read as a pair
        if i and row["_fam"] != r.at[i - 1, "_fam"]:
            body.append(r"    \addlinespace")
        body.append(
            f"    {row['Composition']:<35} & {row['Trees']} & {row['Spacing']} & "
            f"{row['Target height']:<10} & {row['Side-twig density']:<10} & "
            f"{row['Simplification']:<5} & {row['Foliation']:<18} & {row['n']:>2} & "
            f"{_range(row['LAI min'], row['LAI max'])} \\\\")
    tex = rf"""\begin{{table}}[htbp]
  \centering
  \small
  \caption{{Synthetic stand inventory, one row per composition type at one mesh
    simplification setting, so a composition meshed at both settings appears twice and the
    parameters listed are those of the stands carrying that setting.
    \emph{{Simplification}} is the mesh reduction applied before scanning
    (Appendix~\ref{{app:meshes}}), chosen per stand so that every whole-stand mesh stayed within
    the 13\,GB per-object cap, which is why taller stands carry the stronger reduction.
    LAI is the whole-stand LAI, one value per stand.
    Derived from the stand identifiers by
    \texttt{{scripts/make\_table\_stands\_by\_simplification.py}}.}}
  \label{{tab:stand-inventory}}
  \setlength{{\tabcolsep}}{{4pt}}
  {RESIZE}
  \begin{{tabular}}{{lccccclrc}}
    \toprule
    Composition & Trees & Spacing [m] & Target height [m] & Side-twig density [\%] & Simplification & Foliation [\%] & $n$ & LAI (min--max) \\
    \midrule
{chr(10).join(body)}
    \midrule
    \textbf{{Total}} & & & & & & & \textbf{{{int(r['n'].sum())}}} & {d.overall_lai.min():.1f}--{d.overall_lai.max():.1f} \\
    \bottomrule
  \end{{tabular}}}}
\end{{table}}
"""
    path.write_text(tex)
    print(f"wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="v1/all_stands",
                    help="synthetic subset <version>/<subset> or a legacy name (default: %(default)s)")
    ap.add_argument("--outdir", default=str(OUTDIR))
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    d = parse(args.dataset)
    r = collapse(d)
    if int(r["n"].sum()) != len(d):
        raise SystemExit(f"row counts sum to {int(r['n'].sum())}, expected {len(d)}")
    mixed = [c for c, g in r.groupby("Composition") if len(g) > 1]
    print(f"{len(r)} rows; compositions split by setting: {mixed or 'none'}")
    r.drop(columns=["_fam"]).to_csv(outdir / "table_stand_inventory_split.csv",
                                    index=False)
    write_tex(r, d, outdir / "table_stand_inventory_split.tex")


if __name__ == "__main__":
    main()
