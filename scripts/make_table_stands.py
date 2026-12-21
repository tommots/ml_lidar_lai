#!/usr/bin/env python
"""Synthetic training-dataset overview tables (stand inventory + subset summary).

Inputs (read-only)
------------------
    data/v1/voxels_1m/stands_index.parquet, the rows of the stands of the subsets
    v1/all_stands and v1/foliage_max75 (scripts/synthetic_data.py)
        one row per stand: `stand_id`, `overall_lai`, `n_points_kept`, `zarr_path`, ...
    data/v1/voxels_1m/<stand>/<stand>.zarr   the 1 m leaf-area grids (footprint and species LAI)
    <growpy>/data/input/<stand_type>.csv (GROWPY_INPUT)
        per-stand-type tree layout (fid,species,x,y,dbh,height,z); x/y are the
        fixed tree positions (the heights are adapted per stand when meshing).

Outputs (runs/summary/stands/)
------------------------------
    table_stand_inventory.{csv,tex}   one row per composition family:
        composition, #trees, min. spacing (from the layout CSV), target heights
        and foliation levels (parsed from stand_id), n stands, total-LAI range.
    table_dataset_subsets.{csv,tex}   one row per dataset (all_stands /
        foliage_max75): n stands, selection rule, total-LAI min/median/max,
        role. The conifer-free subset v1/deciduous is not part of the tables.

The paper's tables come from make_table_stands_by_simplification.py (stand
inventory) and make_table_dataset_subsets.py (stand sets), which imports this
module's layout-CSV map (FAMILY_CSV, GROWPY_INPUT). The footprint LAI here tiles
each stand's whole 1 m leaf-area grid into 2 m x 2 m blocks, stand margins included.

Everything is derived from the data, so it is reproducible and cannot drift
from the stands used. The `stand_id` encodes the generation parameters,
e.g. `stand_2trees_beech_dist5m_height15m_dens050_res16_foliage025`.

Run with the project env:
    python scripts/make_table_stands.py
"""
from __future__ import annotations

import itertools
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import zarr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import synthetic_data as SD  # noqa: E402  the synthetic datasets, read through the layout resolver
from ml_lidar_lai.utils import upstream as U  # noqa: E402

# the subsets <name> of the tables: the generation-1 data
VERSION = "v1"
GROWPY_INPUT = U.get("growpy") / "data" / "input"   # upstream location growpy (src/ml_lidar_lai/utils/upstream.py)
OUTDIR = REPO / "runs" / "summary" / "stands"

# composition family (from stand_id) -> its growpy layout CSV basename
FAMILY_CSV = {
    "stand_2trees_beech": "stand_2trees_beech",
    "stand_2trees_maple": "stand_2trees_maple",
    "stand_4trees_beechmaple": "stand_4trees_beechmaple",
    "stand_4trees_deciduous": "stand_4trees_deciduous",
    "stand_5trees_beechmaple": "stand_5trees_beechmaple",
    "stand_5trees_mixed": "stand_5trees_mixed",
    "stand_6trees_all": "stand_6trees",
}
SPECIES_SHORT = {
    "european beech": "beech", "sycamore maple": "maple", "european oak": "oak",
    "paper birch": "birch", "silver fir": "fir", "scots pine": "pine",
}
STAND_RE = re.compile(
    r"stand_(?P<ntrees>\d+)trees_(?P<comp>[a-z]+)_dist(?P<dist>\d+)m_"
    r"height(?P<height>\d+)m_dens(?P<dens>\d+)(?:_res(?P<res>\d+))?_foliage(?P<fol>\d+)")


CONIFER = {"fir", "pine"}


def _family(stand_id: str) -> str:
    m = STAND_RE.match(stand_id)
    return f"stand_{m['ntrees']}trees_{m['comp']}" if m else stand_id


def _footprint_lai(grid: "np.ndarray") -> "np.ndarray":
    """Per-2x2 m-footprint LAI (full vertical column, /A_g) from a 1 m leaf-area grid."""
    col = grid.sum(axis=2)                       # (nx, ny) leaf area per 1 m column
    nx, ny = col.shape
    return np.array([col[i:i + 2, j:j + 2].sum() / 4.0
                     for i in range(0, nx - 1, 2) for j in range(0, ny - 1, 2)])


def _stands(name: str) -> tuple:
    """(DatasetRef, stands index rows) of the subset <VERSION>/<name>."""
    ref = SD.dataset(f"{VERSION}/{name}")
    return ref, SD.stands_index(ref)


def footprint_stats(df: pd.DataFrame, ref) -> "np.ndarray":
    """Concatenated per-footprint LAI over all stands in df (reads the zarr grids)."""
    out = []
    for zp in df["zarr_path"]:
        z = zarr.open(str(ref.resolve(zp)), mode="r")
        out.append(_footprint_lai(np.asarray(z["leaf_area_m2"])))
    return np.concatenate(out)


def species_tree_lai(df: pd.DataFrame, ref) -> pd.DataFrame:
    """Peak 2x2 m-footprint LAI under each tree, tagged by species (isolates crown density
    from the stand-level dilution that hides it in the per-stand average)."""
    rows = []
    for _, r in df.iterrows():
        fam = _family(str(r["stand_id"]))
        csv = pd.read_csv(GROWPY_INPUT / f"{FAMILY_CSV[fam]}.csv")
        z = zarr.open(str(ref.resolve(r["zarr_path"])), mode="r")
        col = np.asarray(z["leaf_area_m2"]).sum(axis=2)
        nx, ny = col.shape
        ox, oy, _ = r["origin"]; res = r["resolution"]
        for _, t in csv.iterrows():
            sp = SPECIES_SHORT.get(str(t["species"]).lower().replace("selected ", "").strip(), "?")
            ci = int(round((float(t["x"]) - ox) / res)); cj = int(round((float(t["y"]) - oy) / res))
            best = 0.0
            for i in range(max(0, ci - 2), min(nx - 1, ci + 1)):
                for j in range(max(0, cj - 2), min(ny - 1, cj + 1)):
                    best = max(best, col[i:i + 2, j:j + 2].sum() / 4.0)
            rows.append({"species": sp, "conifer": sp in CONIFER, "tree_footprint_lai": best})
    return pd.DataFrame(rows)


def _layout(csv_base: str):
    """Return (composition string, n_trees, min nearest-neighbor spacing [m])."""
    df = pd.read_csv(GROWPY_INPUT / f"{csv_base}.csv")
    pts = list(zip(df["x"].astype(float), df["y"].astype(float)))
    nn = min(math.dist(a, b) for a, b in itertools.combinations(pts, 2))
    counts: dict[str, int] = {}
    for s in df["species"]:
        key = SPECIES_SHORT.get(str(s).lower().replace("selected ", "").strip(), str(s))
        counts[key] = counts.get(key, 0) + 1
    comp = ", ".join(f"{n}\\,{sp}" for sp, n in counts.items())
    return comp, len(df), nn


def _fmt_levels(vals) -> str:
    return ", ".join(str(int(v)) for v in sorted(set(int(x) for x in vals)))


def build_inventory() -> pd.DataFrame:
    _, df = _stands("all_stands")
    parsed = df["stand_id"].astype(str).str.extract(STAND_RE)
    df = pd.concat([df, parsed], axis=1)
    df["family"] = df["stand_id"].astype(str).map(_family)

    rows = []
    for fam, g in df.groupby("family"):
        comp, ntrees, nn = _layout(FAMILY_CSV.get(fam, fam.replace("_all", "")))
        rows.append({
            "family": fam,
            "Composition": comp,
            "Trees": ntrees,
            "Min. spacing [m]": f"{nn:.0f}",
            "Target height [m]": _fmt_levels(g["height"]),
            "Foliation [\\%]": _fmt_levels(g["fol"]),
            "Stands": len(g),
            "Total LAI (min--max)": f"{g['overall_lai'].min():.1f}--{g['overall_lai'].max():.1f}",
        })
    inv = pd.DataFrame(rows).sort_values("Stands", ascending=False).reset_index(drop=True)
    # total row
    total = {"family": "TOTAL", "Composition": "", "Trees": "", "Min. spacing [m]": "",
             "Target height [m]": "", "Foliation [\\%]": "", "Stands": int(inv["Stands"].sum()),
             "Total LAI (min--max)": f"{df['overall_lai'].min():.1f}--{df['overall_lai'].max():.1f}"}
    inv = pd.concat([inv, pd.DataFrame([total])], ignore_index=True)
    return inv


def build_subsets() -> pd.DataFrame:
    meta = {
        "all_stands": ("all 73 stands (every foliation level, all 6 species)",
                       "full set; overpredicts LAI, not used for training"),
        "foliage_max75": ("foliation $\\le$ 75\\,\\% of the original mesh",
                          "reference training set (all headline results)"),
    }
    rows = []
    for name, (rule, role) in meta.items():
        ref, d = _stands(name)
        lai = d["overall_lai"]
        fp = footprint_stats(d, ref)
        rows.append({
            "Dataset": name.replace("_", "\\_"),
            "Stands": len(d),
            "Selection": rule,
            "Stand LAI (min/med/max)": f"{lai.min():.2f} / {lai.median():.2f} / {lai.max():.2f}",
            "Footprint LAI (med/p99/max)":
                f"{np.median(fp):.1f} / {np.percentile(fp, 99):.0f} / {fp.max():.0f}",
            "Role": role,
        })
    return pd.DataFrame(rows)


def main() -> None:
    U.require("growpy")
    OUTDIR.mkdir(parents=True, exist_ok=True)
    inv = build_inventory()
    sub = build_subsets()

    inv.drop(columns=["family"]).to_csv(OUTDIR / "table_stand_inventory.csv", index=False)
    sub.to_csv(OUTDIR / "table_dataset_subsets.csv", index=False)
    with open(OUTDIR / "table_stand_inventory.tex", "w") as fh:
        fh.write(inv.drop(columns=["family"]).to_latex(
            index=False, escape=False, column_format="lccccrc",
            caption="Synthetic stand inventory (all\\_stands).", label="tab:stand-inventory"))
    with open(OUTDIR / "table_dataset_subsets.tex", "w") as fh:
        fh.write(sub.to_latex(
            index=False, escape=False, column_format="lrllll",
            caption="Training dataset and its sub-selections.", label="tab:datasets"))

    # per-species crown density (isolates the conifer effect that per-stand LAI hides)
    ref_all, df_all = _stands("all_stands")
    spec = (species_tree_lai(df_all, ref_all)
            .groupby("species")["tree_footprint_lai"]
            .agg(n="count", median="median", mean="mean", max="max")
            .round(1).sort_values("median", ascending=False))
    spec.to_csv(OUTDIR / "table_species_density.csv")

    print("=== stand inventory ===")
    print(inv.drop(columns=["family"]).to_string(index=False))
    print("\n=== dataset subsets ===")
    print(sub.to_string(index=False))
    print("\n=== per-species peak footprint LAI (crown density) ===")
    print(spec.to_string())
    print("\nwrote", OUTDIR)


if __name__ == "__main__":
    main()
