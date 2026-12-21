#!/usr/bin/env python
"""Methods overview figure (fig:overview) with the ECOSENSE counts of the 24-trap basis.

scripts/plot_methods_overview.py prints, in panel (d), the number of ECOSENSE
trap-dates with an HDHP-LAI reference and their column samples. It counts them in the
PointNet++ ECOSENSE bundle, which holds the 15 deciduous litter traps (375 trap-dates,
40,875 samples). The paper evaluates all 24 traps. This wrapper swaps in the same
count over all 24 traps and redraws the figure with that script's own compose stage
from its cached panel renders, so everything else in the figure stays as that script
draws it (without the swap, the redraw reproduces fig_methods_overview.pdf apart from
the PDF creation date).

Count: trap-dates of the 24 traps with an HDHP-LAI value at a LiDAR date
(runs/summary/exp14_17/trap_groups/all/pairs/exp16_HDHP.csv), and the column samples
of those trap-dates in the PointNet++ predictions: the 15 deciduous traps from the
paper bundle (runs/new_foliage_max75_exp16/ecosense_validation_*/), the 9
mixed/coniferous traps from runs/ecosense_mixed_conifer_traps/exp16/.

Inputs   the plot_methods_overview.py cache, runs/summary/new_foliage_max75_paper/methods_fig_cache/
Output   runs/summary/exp14_17/trap_groups/paper/fig_methods_overview.{pdf,png}

Run with the project env (no GPU, about 10 s):
    python scripts/plot_methods_overview_groups.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import plot_methods_overview as pmo   # noqa: E402

GROUPS_DIR = REPO / "runs" / "summary" / "exp14_17" / "trap_groups"
CACHE = REPO / "runs" / "summary" / "new_foliage_max75_paper" / "methods_fig_cache"
PAIRS = GROUPS_DIR / "all" / "pairs" / "exp16_HDHP.csv"
NINE = REPO / "runs" / "ecosense_mixed_conifer_traps" / "exp16" / "predictions_per_lt_date.csv"


def ecosense_counts_24() -> tuple[int, int]:
    """(trap-dates with an HDHP-LAI reference, their column samples) over all 24 traps."""
    bundles = sorted((REPO / "runs" / "new_foliage_max75_exp16").glob("ecosense_validation_*"))
    if len(bundles) != 1:
        raise SystemExit(f"expected one PointNet++ ECOSENSE bundle, found {len(bundles)}")
    per = pd.concat([pd.read_csv(bundles[0] / "predictions_per_lt_date.csv"),
                     pd.read_csv(NINE)], ignore_index=True)[["lt", "date", "n_samples"]]
    if per.duplicated(["lt", "date"]).any():
        raise SystemExit("a trap-date appears in both prediction sets")
    pairs = pd.read_csv(PAIRS)
    keep = pairs.loc[pairs["HDHP_sub"].notna(), ["lt", "date"]]
    m = per.merge(keep, on=["lt", "date"], how="inner")
    if len(m) != len(keep) or m["lt"].nunique() != 24:
        raise SystemExit(f"{len(m)} of {len(keep)} reference trap-dates have predictions "
                         f"over {m['lt'].nunique()} traps")
    return int(len(m)), int(m["n_samples"].sum())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default=str(GROUPS_DIR / "paper"))
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    n = ecosense_counts_24()
    print(f"ECOSENSE panel (d): {n[0]} trap-dates, {n[1]:,} column samples "
          f"(15-trap count was {pmo.ecosense_counts()})")
    # compose() looks the function up in its module at call time, so this swap reaches it.
    pmo.ecosense_counts = ecosense_counts_24
    pmo.compose(CACHE, outdir, "v1/foliage_max75")      # the subset data/v1/subsets/foliage_max75


if __name__ == "__main__":
    main()
