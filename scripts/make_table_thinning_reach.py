#!/usr/bin/env python
"""How often the thinning augmentation actually changes a model's input.

Why this exists
---------------
The Methods state that invariance to absolute return density comes from the
fixed ``n_points_per_sample`` subsample rather than from the thinning
augmentation. That statement rests on a simple fact about the sample set: every
sample is reduced to a fixed point count before it reaches a model, so
discarding a fraction of the points beforehand changes what the model reads
only when the remaining count falls below that target. Drawing k points from a
randomly thinned cloud is otherwise the same draw as taking k from the original.

This quantifies that, per offline thinning level, so the numbers quoted in the
paper are reproducible instead of asserted.

Inputs
------
    data/<version>/subsets/<subset>/samples_index.parquet   n_points per stored sample of
                                                   --dataset <version>/<subset>
                                                   (scripts/synthetic_data.py; a legacy name
                                                   such as new_foliage_max75 is an alias)
    --k                                            subsample target (default 16384,
                                                   = data.n_points_per_sample)

Outputs  (--outdir, default runs/summary/<label>_paper/; <label> is the legacy name of the
--------  subset if it has one, e.g. new_foliage_max75, else <version>_<subset>)
    thinning_reach.csv    one row per thinning level: keep fraction, the share of
                          samples falling below k, and the median point count

Reads a parquet index and writes one small CSV. No GPU, no run bundle touched.

Run with the project env:
    python scripts/make_table_thinning_reach.py --dataset v1/foliage_max75
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import synthetic_data as SD  # noqa: E402  the synthetic datasets, read through the layout resolver

# The offline thinning levels, as percentages of points REMOVED
# (configs/augment.yaml -> thinning.remove_percent_list).
REMOVE_PERCENT = [0, 10, 20, 30, 40, 50]


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="v1/foliage_max75",
                    help="synthetic subset <version>/<subset> or a legacy name (default: %(default)s)")
    ap.add_argument("--k", type=int, default=16384,
                    help="fixed subsample target, data.n_points_per_sample")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    ref = SD.dataset(args.dataset)
    if not ref.index_file.is_file():
        raise SystemExit(f"missing {ref.index_file}")
    n = SD.subset_index(ref, columns=["n_points"])["n_points"].to_numpy()

    rows = []
    for rp in REMOVE_PERCENT:
        keep = 1.0 - rp / 100.0
        below = float((n * keep < args.k).mean() * 100.0)
        rows.append({
            "remove_percent": rp,
            "keep_fraction": round(keep, 2),
            "pct_samples_below_k": round(below, 2),
            "median_points_after": float(pd.Series(n * keep).median()),
        })
    df = pd.DataFrame(rows)

    outdir = Path(args.outdir) if args.outdir else \
        REPO / "runs" / "summary" / f"{SD.label(ref)}_paper"
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / "thinning_reach.csv"
    df.to_csv(out, index=False)

    print(f"dataset {args.dataset}: {len(n):,} stored samples, "
          f"median {pd.Series(n).median():,.0f} points, subsample target k={args.k:,}\n")
    print(df.to_string(index=False))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
