#!/usr/bin/env python
"""Relation between the leaf-off minimum and the leaf-on maximum of the deciduous litter traps
(the second paragraph of app:leafoff), computed from the quantities of tab:leafoff.

tab:leafoff (scripts/make_table_trap_groups.py) takes the leaf-off minimum of each deciduous
trap and season from the legacy PAI export (``deciduous_minima``) and the leaf-on maximum from
the evaluated HDHP-LAI series, as the season's maximum of HDHP_sub plus the trap's own minimum
(``leaf_on_from_evaluated``). This generator regresses the table's minimum on the table's maximum, per season, with the table
generator's own ``leaf_on_from_evaluated``, so that the text and the table describe the same
quantities, and stops unless it reproduces the season means the table prints.

Inputs (read-only; written by make_table_trap_groups.py, for the paper through
scripts/make_paper_v2.py trapgroups)
------------------------------------------------------------------------------------
    <groups-dir>/reference/woody_offsets_per_trap.csv   lt, period, season, woody_min, carried
    <groups-dir>/reference/reference_hdhp_long.csv      lt, date, period, HDHP_sub
    <groups-dir>/table_leafoff_offsets.csv              season means, for the reproduction check

Outputs (<groups-dir>/leafoff_relation/)
----------------------------------------
    leafoff_relation_per_trap.csv   one row per deciduous trap and season: minimum, its date,
                                    leaf-on maximum, its date
    leafoff_relation.csv            one row per season: n, slope, intercept, Pearson r, R2, p,
                                    Spearman rho and its p, and the means the table prints
    leafoff_relation.json           the same per season, plus the reproduction check

Seasons whose minimum is carried from an earlier season (the 2026 season) are left out, as in
the table.

It imports the functions of make_table_trap_groups.py and does not modify them.

Run with the project env:
    python scripts/make_table_leafoff_offset_relation.py --groups-dir runs/summary/exp21_23/trap_groups
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import make_table_trap_groups as mt  # noqa: E402  (leaf_on_from_evaluated, the table's maximum)

GROUPS_DIR = REPO / "runs" / "summary" / "exp21_23" / "trap_groups"
TOL = 1e-5          # the table CSV prints six decimals


def relation(sub: pd.DataFrame) -> dict:
    """Ordinary least squares of the minimum on the maximum, and the rank correlation."""
    x, y = sub["leaf_on_max"].to_numpy(float), sub["woody_min"].to_numpy(float)
    ols = stats.linregress(x, y)
    rho = stats.spearmanr(x, y)
    return dict(n=int(len(sub)), slope=float(ols.slope), intercept=float(ols.intercept),
                pearson_r=float(ols.rvalue), r2=float(ols.rvalue ** 2), p=float(ols.pvalue),
                spearman_rho=float(rho.correlation), spearman_p=float(rho.pvalue),
                min_mean=float(y.mean()), max_mean=float(x.mean()))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups-dir", default=str(GROUPS_DIR),
                    help="trap_groups directory of make_table_trap_groups.py "
                         "(default: runs/summary/exp21_23/trap_groups)")
    args = ap.parse_args()
    groups = Path(args.groups_dir)
    out = groups / "leafoff_relation"
    out.mkdir(parents=True, exist_ok=True)

    minima = pd.read_csv(groups / "reference" / "woody_offsets_per_trap.csv")
    hdhp = pd.read_csv(groups / "reference" / "reference_hdhp_long.csv")
    table = pd.read_csv(groups / "table_leafoff_offsets.csv")

    own = minima[~minima["carried"].astype(bool)].copy()
    per_trap = mt.leaf_on_from_evaluated(own, hdhp)

    rows, checks = [], {}
    for (period, season), sub in per_trap.groupby(["period", "season"]):
        row = dict(period=int(period), season=season, **relation(sub))
        printed = table[table["season"] == season]
        if len(printed) != 1:
            raise SystemExit(f"{season}: not exactly one row in table_leafoff_offsets.csv")
        printed = printed.iloc[0]
        diffs = {"min_mean": abs(row["min_mean"] - float(printed["mean"])),
                 "max_mean": abs(row["max_mean"] - float(printed["leaf_on_max_mean"])),
                 "ratio_mean": abs(float(sub["min_over_max"].mean())
                                   - float(printed["ratio_mean"]))}
        if max(diffs.values()) > TOL:
            raise SystemExit(f"{season}: the table means are not reproduced: {diffs}")
        checks[season] = {k: float(v) for k, v in diffs.items()}
        rows.append(row)
        print(f"{season}: n={row['n']}  R2={row['r2']:.4f}  p={row['p']:.4f}  "
              f"slope={row['slope']:.4f}  rho={row['spearman_rho']:.3f} (p={row['spearman_p']:.3f})"
              f"  means: minimum {row['min_mean']:.3f}, maximum {row['max_mean']:.3f}")

    keep = ["lt", "period", "season", "woody_min", "min_date", "leaf_on_max", "max_date",
            "min_over_max"]
    per_trap[keep].sort_values(["period", "lt"]).to_csv(
        out / "leafoff_relation_per_trap.csv", index=False, float_format="%.6f")
    res = pd.DataFrame(rows)
    res.to_csv(out / "leafoff_relation.csv", index=False, float_format="%.6g")
    (out / "leafoff_relation.json").write_text(json.dumps(
        {"definition": "woody_min (leaf-off minimum of the season, tab:leafoff) regressed on "
                       "leaf_on_max (season maximum of HDHP_sub plus the trap's own minimum, "
                       "make_table_trap_groups.leaf_on_from_evaluated); 15 deciduous litter traps",
         "seasons": {r["season"]: {k: v for k, v in r.items() if k != "season"} for r in rows},
         "reproduction_check_abs_diff": checks},
        indent=2, default=lambda v: float(v) if isinstance(v, np.floating) else v))
    print(f"wrote {out}/leafoff_relation.csv, leafoff_relation.json, leafoff_relation_per_trap.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
