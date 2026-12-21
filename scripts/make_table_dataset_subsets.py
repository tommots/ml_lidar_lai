#!/usr/bin/env python
"""Leaf area of the full synthetic stand set against the training set (tab:datasets), and
the stand LAI of the fully foliated stands against the same meshes under the foliation cap.

The sample LAI is the training target itself, the ``total_lai`` label of each sample
(``sum_k profile_partial_lai[k]``, preprocessing/samples.py), over the original samples
without augmentation variants. Tiling each stand's whole 1 m leaf-area grid into
2 m x 2 m blocks, as scripts/make_table_stands.py does, would include the stand margins
that never become a label and the leaf area below the 1 m ground cut. The stand LAI is
``overall_lai`` of stands_index, the whole-stand LAI, one value per stand.

It also checks that the training set is the full set minus its fully foliated stands,
which is what the manuscript says, and names the stand that holds the largest sample and
the tree nearest to that sample's prediction column.

The foliation comparison pairs every fully foliated stand with the stand grown from the
same mesh at the highest foliation the training set retains (60 to 75 %, depending on the
composition). Foliation removes randomly selected whole leaves from the fully foliated
mesh (mesh_foliage_degree.py of the mesh-generation tools), so a pair differs in foliation
only. Its stand LAI is set against --reference-max, the upper end of the seasonal maxima
of 6 to 8 that Jonckheere et al. (2004), after Beadle (1993), give for deciduous forest.

Inputs (read-only)
------------------
A stand set is a synthetic subset <version>/<subset> (scripts/synthetic_data.py):
    data/<version>/voxels_1m/stands_index.parquet   stand_id, overall_lai (the rows of the
                                                    subset's stands, in its stored order)
    data/<version>/subsets/<subset>/samples_index.parquet
                                                    stand_id, total_lai, augmentation,
                                                    prediction_origin_world,
                                                    prediction_size_m
    <growpy>/data/input/<stand_type>.csv (make_table_stands.GROWPY_INPUT)
        tree layout per composition (species, x, y), through make_table_stands.FAMILY_CSV

Outputs (--outdir, default runs/summary/stands/dataset_subsets/)
----------------------------------------------------------------
    table_dataset_subsets.csv          one row per stand set
    table_dataset_subsets.tex          the appendix table, label tab:datasets
    table_stand_lai_by_foliation.csv   the fully foliated stands, the same meshes at
                                       their highest retained foliation, and all
                                       retained stands
    stand_lai_foliation_pairs.csv      one row per fully foliated stand and its
                                       counterpart at the highest retained foliation

Changed 2026-12-09: a thin space before every percent sign, as in the rest of the paper (after a co-author's
comment); the label of the training set reads 75 percent with it.

Run with the project env:
    python scripts/make_table_dataset_subsets.py
2026-12-14: floats are written [htbp] instead of [H] (no part-empty pages; placeins keeps every float in its section).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_table_stands import FAMILY_CSV, GROWPY_INPUT  # noqa: E402

import synthetic_data as SD  # noqa: E402  the synthetic datasets, read through the layout resolver

REPO = Path(__file__).resolve().parents[1]
OUTDIR = REPO / "runs" / "summary" / "stands" / "dataset_subsets"

# (synthetic subset <version>/<subset>, row label in the paper). The first is the full set,
# the second the training set; the labels match the rows of tab:subset-full.
SETS = [("v1/all_stands", "Full stand set"),
        ("v1/foliage_max75", r"Foliation $\le$ 75\,\% (adopted)")]
# Compositions with a conifer (silver fir or Scots pine) among their trees.
CONIFER_FAMILIES = {"stand_5trees_mixed", "stand_6trees_all"}


def foliation(stand_ids: pd.Series) -> pd.Series:
    """Foliation in percent, parsed from the ``_foliageNNN`` token of the stand id."""
    return stand_ids.astype(str).str.extract(r"_foliage(\d+)")[0].astype(int)


def family(stand_id: str) -> str:
    return stand_id.split("_dist")[0]


def mesh(stand_ids: pd.Series) -> pd.Series:
    """The stand id without its foliation token, shared by all foliation levels of a mesh."""
    return stand_ids.astype(str).str.replace(r"_foliage\d+$", "", regex=True)


def original_samples(dataset: str) -> pd.DataFrame:
    samples = SD.subset_index(SD.dataset(dataset))
    orig = samples[samples["augmentation"] == "none"]
    if orig.empty:
        raise SystemExit(f"{dataset}: no samples with augmentation == 'none'")
    return orig


def nearest_trees(sample: pd.Series) -> tuple[str, float, str, float]:
    """Species and distance of the two stems nearest to the center of a prediction column.

    Stem positions are the fixed x/y of the growpy layout CSV of the composition, in the
    frame the meshes and samples share."""
    layout = pd.read_csv(GROWPY_INPUT / f"{FAMILY_CSV[family(sample.stand_id)]}.csv")
    origin = np.asarray(sample.prediction_origin_world, dtype=float)[:2]
    size = np.asarray(sample.prediction_size_m, dtype=float)[:2]
    centre = origin + size / 2
    d = np.hypot(layout["x"] - centre[0], layout["y"] - centre[1])
    order = np.argsort(d.to_numpy())
    name = lambda i: str(layout["species"].iloc[i]).replace("Selected ", "")
    return name(order[0]), float(d.iloc[order[0]]), name(order[1]), float(d.iloc[order[1]])


def summarize(dataset: str, label: str) -> dict:
    stands = SD.stands_index(SD.dataset(dataset))
    orig = original_samples(dataset)
    if set(orig["stand_id"]) != set(stands["stand_id"]):
        raise SystemExit(f"{dataset}: the samples and the stand index list different stands")
    lai = stands["overall_lai"]
    lab = orig["total_lai"].to_numpy()
    top = orig.loc[orig["total_lai"].idxmax()]
    tree, dist, tree2, dist2 = nearest_trees(top)
    print(f"{dataset}: {len(stands)} stands, {len(orig)} samples; largest sample "
          f"{top.total_lai:.2f} in {top.stand_id}, nearest stem {tree} at {dist:.2f} m "
          f"(next: {tree2} at {dist2:.2f} m)")
    return {
        "stand_set": label,
        "dataset": dataset,
        "n_stands": len(stands),
        "stand_lai_min": lai.min(),
        "stand_lai_median": lai.median(),
        "stand_lai_max": lai.max(),
        "n_samples": len(orig),
        "sample_lai_median": float(np.median(lab)),
        "sample_lai_p99": float(np.percentile(lab, 99)),
        "sample_lai_max": float(lab.max()),
        "max_sample_stand": top.stand_id,
        "max_sample_nearest_tree": tree,
        "max_sample_nearest_tree_m": dist,
        "max_sample_second_tree": tree2,
        "max_sample_second_tree_m": dist2,
        "foliation_max_pct": int(foliation(stands["stand_id"]).max()),
        "_ids": set(stands["stand_id"]),
    }


def foliation_pairs(full_set: str, train_set: str) -> pd.DataFrame:
    """Each fully foliated stand against its mesh at the highest retained foliation."""
    st = SD.stands_index(SD.dataset(full_set))
    st = st.assign(foliation=foliation(st["stand_id"]), mesh=mesh(st["stand_id"]))
    train_ids = set(SD.stands_index(SD.dataset(train_set))["stand_id"])
    full = st[st["foliation"] == 100].set_index("mesh")
    kept = st[st["stand_id"].isin(train_ids)]
    top = kept.loc[kept.groupby("mesh")["foliation"].idxmax()].set_index("mesh")
    missing = sorted(set(full.index) - set(top.index))
    if missing:
        raise SystemExit(f"fully foliated stands without a retained counterpart: {missing}")
    colmax = pd.concat([original_samples(full_set), original_samples(train_set)]) \
        .groupby("stand_id")["total_lai"].max()
    p = full.join(top, lsuffix="_100", rsuffix="_top", how="inner").reset_index()
    p["lai_ratio"] = p["overall_lai_top"] / p["overall_lai_100"]
    p["foliation_ratio"] = p["foliation_top"] / 100
    p["column_lai_max_100"] = p["stand_id_100"].map(colmax)
    p["column_lai_max_top"] = p["stand_id_top"].map(colmax)
    p["conifer"] = p["mesh"].map(family).isin(CONIFER_FAMILIES)
    return p[["mesh", "conifer", "stand_id_100", "overall_lai_100", "column_lai_max_100",
              "stand_id_top", "foliation_top", "overall_lai_top", "column_lai_max_top",
              "lai_ratio", "foliation_ratio"]]


def by_foliation(pairs: pd.DataFrame, train_set: str, reference_max: float) -> pd.DataFrame:
    kept = SD.stands_index(SD.dataset(train_set))
    kept_colmax = original_samples(train_set).groupby("stand_id")["total_lai"].max()
    groups = [
        ("fully foliated (100 %), excluded", pairs["overall_lai_100"],
         [100], pairs.set_index("stand_id_100")["column_lai_max_100"]),
        ("same meshes at their highest retained foliation", pairs["overall_lai_top"],
         sorted(pairs["foliation_top"].unique()), pairs.set_index("stand_id_top")["column_lai_max_top"]),
        ("all retained stands (foliation <= 75 %)", kept["overall_lai"],
         sorted(foliation(kept["stand_id"]).unique()), kept_colmax),
    ]
    rows = []
    for name, lai, levels, colmax in groups:
        rows.append({
            "group": name, "n_stands": len(lai),
            "foliation_min_pct": int(min(levels)), "foliation_max_pct": int(max(levels)),
            "stand_lai_min": lai.min(), "stand_lai_median": lai.median(),
            "stand_lai_max": lai.max(),
            "reference_max": reference_max,
            "n_above_reference_max": int((lai > reference_max).sum()),
            "median_over_reference_max": lai.median() / reference_max,
            "column_lai_max": colmax.max(), "column_lai_max_stand": colmax.idxmax(),
        })
    return pd.DataFrame(rows)


def write_tex(rows: list[dict], n_excluded: int, path: Path) -> None:
    body = "\n".join(
        f"    {r['stand_set']} & {r['n_stands']} & "
        f"{r['stand_lai_min']:.2f} / {r['stand_lai_median']:.2f} / {r['stand_lai_max']:.2f} & "
        f"{r['sample_lai_median']:.1f} / {r['sample_lai_p99']:.0f} / {r['sample_lai_max']:.0f} \\\\"
        for r in rows)
    n_samples = " and ".join(f"${r['n_samples']:,}$".replace(",", "{,}") for r in rows)
    src = path.with_suffix(".csv").resolve()
    if src.is_relative_to(REPO):
        src = src.relative_to(REPO)
    tex = rf"""\begin{{table}}[htbp]
  \centering
  \small
  \caption{{Leaf area of the full synthetic stand set and of the training set, which excludes the ${n_excluded}$ fully foliated stands.
    \emph{{Stand LAI}} is the whole-stand LAI, one value per stand.
    \emph{{Sample LAI}} is the label of one synthetic sample, the total LAI of its 2\,m $\times$ 2\,m prediction column, over the {n_samples} samples of the two sets without augmentation variants.}}
  % source: {src}, from scripts/make_table_dataset_subsets.py
  \label{{tab:datasets}}
  \setlength{{\tabcolsep}}{{5pt}}
  \begin{{tabular}}{{lrcc}}
    \toprule
    Stand set & Stands & Stand LAI & Sample LAI \\
              &        & (min/med/max) & (med/p99/max) \\
    \midrule
{body}
    \bottomrule
  \end{{tabular}}
\end{{table}}
"""
    path.write_text(tex)
    print(f"wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default=str(OUTDIR))
    ap.add_argument("--reference-max", type=float, default=8.0,
                    help="upper end of the seasonal maxima of deciduous forest (default 8)")
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    full, train = (summarize(d, label) for d, label in SETS)
    if not train["_ids"] <= full["_ids"]:
        raise SystemExit("the training set holds stands that are not in the full set")
    excluded = pd.Series(sorted(full["_ids"] - train["_ids"]))
    levels = sorted(set(foliation(excluded)))
    print(f"{len(excluded)} stands of the full set are not in the training set; "
          f"their foliation levels: {levels}")
    if levels != [100]:
        raise SystemExit("the excluded stands are not exactly the fully foliated ones")

    rows = [full, train]
    pd.DataFrame([{k: v for k, v in r.items() if k != "_ids"} for r in rows]).to_csv(
        outdir / "table_dataset_subsets.csv", index=False)
    print(f"wrote {outdir / 'table_dataset_subsets.csv'}")
    write_tex(rows, len(excluded), outdir / "table_dataset_subsets.tex")

    pairs = foliation_pairs(SETS[0][0], SETS[1][0])
    if len(pairs) != len(excluded):
        raise SystemExit(f"{len(pairs)} pairs for {len(excluded)} fully foliated stands")
    off = (pairs["lai_ratio"] - pairs["foliation_ratio"]).abs().max()
    print(f"{len(pairs)} pairs; stand LAI ratio minus foliation ratio at most {off:.4f}")
    pairs.to_csv(outdir / "stand_lai_foliation_pairs.csv", index=False)
    table = by_foliation(pairs, SETS[1][0], args.reference_max)
    table.to_csv(outdir / "table_stand_lai_by_foliation.csv", index=False)
    print(table.round(2).to_string(index=False))
    print(f"wrote {outdir / 'stand_lai_foliation_pairs.csv'} and "
          f"{outdir / 'table_stand_lai_by_foliation.csv'}")


if __name__ == "__main__":
    main()
