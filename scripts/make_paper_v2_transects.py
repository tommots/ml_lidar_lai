#!/usr/bin/env python
"""fig:eco-transects for the second model generation: PointNet++ exp21 in place of exp16.

The figure's generator, scripts/plot_ecosense_transects.py, is imported unchanged and its main()
is run with the paper's options. These are the generator's defaults, except for the model and the
trap-group directory:

    --traps LT11 LT21  --dates 2025-08-07 2025-11-04 2026-02-25 2026-04-17
    --date-labels Summer Autumn Winter Spring  --slab LT11:we:5 LT21:ew:4
    --point-color rgb_bright  --model exp21
    --groups-dir runs/summary/exp21_23/trap_groups
    --outdir runs/summary/exp21_23/trap_groups/paper

These names in the generator module are rebound before its main() runs:
    GROUPS_DIR  runs/summary/exp21_23/trap_groups: paper_cylinder_value() reads this module
                constant, not --groups-dir
    METHOD      the generator's registry, with the second generation under the paper's short
                labels (make_paper_v2.v2_methods), so that exp21 is "PointNet++"

The script then recomputes, from the new CSV, the statistics that the results paragraph
"Vertical profile at two positions" quotes, each as the paragraph's source comment defines it.
The columns under the conifer at LT21 are those whose winter green_share_above_15m is at least 0.95
(the source comment). The columns under bare beech are those whose share is below 0.10. There are
five columns of each kind; the green share comes from the returns, not from the model.

Inputs
    runs/ecosense_profiles/exp21/profiles_{deciduous,mixed_conifer}.npz
    data/validation/ecosense/cubes_littertraps_ext28/clipped_cubes_<date>/<LT>_cube.laz
    data/validation/ecosense/samples_ext26m_..._gridcut1m_res1m/{samples,cubes}_index.csv
    runs/summary/exp21_23/trap_groups/
        predictions_per_lt_date/exp21.csv   the paper's cylinder value
        all/pairs/exp21_HDHP.csv            calibration, HDHP-LAI at the flight date
        reference/trap_groups.csv           litter-trap group
Outputs  runs/summary/exp21_23/trap_groups/paper/
    fig_ecosense_transects_hdhp_LT11_LT21.{pdf,png,csv}

Run with the project env from the repo root:
    python scripts/make_paper_v2_transects.py
    (add --stats-only to print the paragraph statistics from the CSVs already written)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import make_paper_v2 as P2  # noqa: E402

MODEL = P2.MAIN                                   # exp21, in the role of exp16 (PointNet++)


@P2.under_out
def _paths() -> None:
    """The output folder under P2.OUT (rebound by --out-root)."""
    global OUTDIR
    OUTDIR = P2.TG_OUT / "paper"


NAME = "fig_ecosense_transects_hdhp_LT11_LT21"

SUMMER, AUTUMN, WINTER, SPRING = "2025-08-07", "2025-11-04", "2026-02-25", "2026-04-17"
PAPER_OPTIONS = ["--traps", "LT11", "LT21",
                 "--dates", SUMMER, AUTUMN, WINTER, SPRING,
                 "--date-labels", "Summer", "Autumn", "Winter", "Spring",
                 "--slab", "LT11:we:5", "LT21:ew:4",
                 "--point-color", "rgb_bright"]

# The paragraph's source comment: LAI below 18 m = bin00_cal..bin08_cal, above 30 m =
# bin15_cal..bin24_cal; conifer columns: winter green share above 15 m at least 0.95.
N_COLUMNS, DZ_M = 11, 2.0
BINS = [f"bin{z:02d}_cal" for z in range(25)]
BELOW_18_M, ABOVE_30_M = BINS[:9], BINS[15:]
CONIFER_GREEN, BARE_GREEN = 0.95, 0.10
CROWN_LAI = 0.1          # a bin "holds LAI" at the conifer's height from this value on


def render(model: str = MODEL, groups_dir: Path | None = None, outdir: Path | None = None) -> Path:
    """plot_ecosense_transects.main() for ``model`` with the paper's options; the CSV path.
    groups_dir and outdir default to P2.TG_OUT and OUTDIR at call time (--out-root)."""
    groups_dir = P2.TG_OUT if groups_dir is None else groups_dir
    out = Path(OUTDIR if outdir is None else outdir).resolve()
    import make_table_trap_groups as tg
    import plot_ecosense_transects as pt
    pt.GROUPS_DIR = Path(groups_dir)
    pt.METHOD = {**tg.METHOD, **{m.key: m for m in P2.v2_methods(tg)}}
    sys.argv = ["plot_ecosense_transects.py", *PAPER_OPTIONS, "--model", model,
                "--groups-dir", str(groups_dir), "--outdir", str(out)]
    pt.main()
    return out / f"{NAME}.csv"


def paragraph_stats(csv: Path) -> dict:
    """The statistics of the paragraph "Vertical profile at two positions", from one CSV."""
    d = pd.read_csv(csv, dtype={"lt": str, "date": str})

    def rows(lt: str, date: str) -> pd.DataFrame:
        r = d[(d["lt"] == lt) & (d["date"] == date)]
        if len(r) != N_COLUMNS:
            raise ValueError(f"{csv.name}: {len(r)} columns for {lt} {date}")
        return r

    def cylinder(lt: str, date: str, col: str) -> float:
        v = rows(lt, date)[col].unique()
        if len(v) != 1:
            raise ValueError(f"{csv.name}: {len(v)} values of {col} for {lt} {date}")
        return float(v[0])

    def crown_top(r: pd.DataFrame) -> float:
        """Top (m) of the highest bin with at least CROWN_LAI in any column of ``r``."""
        k = np.flatnonzero((r[BINS].to_numpy() >= CROWN_LAI).any(axis=0))
        return DZ_M * (k.max() + 1) if len(k) else 0.0

    def per_column(values) -> str:
        return " ".join(f"{v:.2f}" for v in values)

    s = {}
    r = rows("LT11", SUMMER)
    above18 = 1.0 - r[BELOW_18_M].sum(axis=1) / r["column_total_cal"]
    s["LT11 summer: least share of a column's LAI above 18 m (%)"] = 100 * above18.min()
    s["LT11 summer: columns with at least 90 % of their LAI above 18 m"] = \
        f"{int((above18 >= 0.9).sum())} of {N_COLUMNS}"
    s["LT11 summer: share above 18 m per column, along -10..10 m (%)"] = \
        " ".join(f"{100 * v:.0f}" for v in above18)
    s["LT11 summer: share above 18 m, all 11 columns pooled (%)"] = \
        100 * (1.0 - r[BELOW_18_M].to_numpy().sum() / r["column_total_cal"].sum())
    for date, season in ((SPRING, "spring"), (AUTUMN, "autumn")):
        for col, what in (("cylinder_cal", "calibrated cylinder value"), ("HDHP_LAI", "HDHP-LAI")):
            s[f"LT11 {season} {date}: {what}, % of summer"] = \
                100 * cylinder("LT11", date, col) / cylinder("LT11", SUMMER, col)
    w11 = rows("LT11", WINTER)
    s["LT11 winter: columns below LAI 1.0"] = \
        f"{int((w11['column_total_cal'] < 1.0).sum())} of {N_COLUMNS}"
    s["LT11 winter: column LAI, along -10..10 m"] = per_column(w11["column_total_cal"])

    w21 = rows("LT21", WINTER)
    green = w21["green_share_above_15m"]
    conifer, beech = w21[green >= CONIFER_GREEN], w21[green < BARE_GREEN]
    s["LT21 winter: conifer columns (along_m)"] = " ".join(f"{a:+g}" for a in conifer["along_m"])
    s["LT21 winter: conifer columns, LAI range"] = \
        f"{conifer['column_total_cal'].min():.2f} to {conifer['column_total_cal'].max():.2f}"
    s["LT21 winter: conifer columns, LAI per column"] = per_column(conifer["column_total_cal"])
    s["LT21 winter: bare-beech columns (along_m)"] = " ".join(f"{a:+g}" for a in beech["along_m"])
    s["LT21 winter: bare-beech columns below LAI 0.1"] = \
        f"{int((beech['column_total_cal'] < 0.1).sum())} of {len(beech)}"
    s["LT21 winter: bare-beech columns, LAI per column"] = per_column(beech["column_total_cal"])
    for lt in ("LT21", "LT11"):
        s[f"{lt} winter: calibrated cylinder value vs HDHP-LAI"] = \
            f"{cylinder(lt, WINTER, 'cylinder_cal'):.2f} vs {cylinder(lt, WINTER, 'HDHP_LAI'):.2f}"

    above = d[ABOVE_30_M].to_numpy()
    i, k = np.unravel_index(above.argmax(), above.shape)
    at = d.iloc[i]
    s["largest LAI of a height bin above 30 m (both traps, all dates)"] = float(above.max())
    s["  where"] = (f"{at['lt']} {at['date']} along {at['along_m']:+g} m, "
                    f"bin {30 + DZ_M * k:g}-{32 + DZ_M * k:g} m")
    for lt in ("LT11", "LT21"):
        s[f"{lt}: largest LAI of a height bin above 30 m"] = \
            float(d.loc[d["lt"] == lt, ABOVE_30_M].to_numpy().max())

    # The conifer at LT21 on every flight: the columns found in winter, where only it is green.
    c = d[(d["lt"] == "LT21") & d["ix"].isin(set(conifer["ix"]))]
    cw = c[c["date"] == WINTER]
    s["LT21 conifer columns: crown top, largest height_p995_m (m)"] = c["height_p995_m"].max()
    s[f"LT21 conifer columns: top of the highest bin with >= {CROWN_LAI:g} LAI, winter (m)"] = \
        crown_top(cw)
    s[f"LT21 conifer columns: top of the highest bin with >= {CROWN_LAI:g} LAI, all dates (m)"] = \
        crown_top(c)
    s["LT21 conifer columns, winter: share of their LAI above 30 m (%)"] = \
        100 * cw[ABOVE_30_M].to_numpy().sum() / cw["column_total_cal"].sum()
    for lo in (30, 36):
        s[f"LT21 conifer columns, winter: LAI in {lo}-44 m, per column"] = \
            per_column(cw[BINS[int(lo / DZ_M):22]].sum(axis=1))
    return s


def print_stats(csv_path: Path) -> None:
    stats = paragraph_stats(csv_path)

    def fmt(v) -> str:
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    w = max(map(len, stats))
    print(f"\nParagraph 'Vertical profile at two positions': {P2.LABEL[MODEL]} ({MODEL}), calibrated")
    for name, v in stats.items():
        print(f"{name:{w}}  {fmt(v)}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stats-only", action="store_true",
                    help="print the paragraph statistics from the CSVs already written")
    P2.add_out_root(ap)
    args = ap.parse_args()
    P2.set_out_root(args.out_root)
    csv = OUTDIR / f"{NAME}.csv" if args.stats_only else render()
    print_stats(csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
