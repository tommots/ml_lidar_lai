#!/usr/bin/env python
"""Covered area and point density of one ECOSENSE UAV LiDAR acquisition.

One acquisition date consists of two flights (M1, M2) over two adjoining areas.
This generator rasterizes the returns of all flights of a date onto one
horizontal grid and reports:

    area_ha             area of the grid cells that hold at least one return
    returns_per_m2      all returns divided by that area (mean density)
    pulses_per_m2       first returns (return_number == 1) divided by that area
    p05/p50/p95         percentiles of the per-cell return density

The covered area is a raster count, not a bounding box: the merged cloud is not
rectangular, and its bounding box overstates the area. Cells at the swath
fringe hold few returns, so the median per-cell density is reported beside the
mean.

Inputs
------
    <date-dir>/*.laz | *.las       the flights of one date (M1, M2)

Outputs  (<outdir>/, default runs/summary/ecosense_acquisition/)
-----------------------------------------------------------------
    acquisition_stats_<date>.json  the statistics above, per flight and merged
    acquisition_stats_<date>.csv   the same as one table

Reads the point clouds only; writes nothing next to them.

Run with the project env:
    python scripts/make_table_ecosense_acquisition.py --date-dir <flight data>/2024_09_20
    (default --date-dir: <ecosense_flights>/2024_09_20, the flights of 2024-09-20; the folder of the flight
    dates is the upstream location ecosense_flights, src/dl_lidar_lai/utils/upstream.py)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import laspy
import numpy as np
import pandas as pd

from dl_lidar_lai.utils import upstream as U

REPO = Path(__file__).resolve().parents[1]
DEFAULT_DATE_DIR = U.get("ecosense_flights") / "2024_09_20"


def stats(count: np.ndarray, first: np.ndarray, cell: float) -> dict:
    occ = count > 0
    area_m2 = float(occ.sum()) * cell * cell
    dens = count[occ] / (cell * cell)
    return {
        "area_ha": area_m2 / 1e4,
        "n_returns": int(count.sum()),
        "n_first_returns": int(first.sum()),
        "returns_per_m2": float(count.sum()) / area_m2,
        "pulses_per_m2": float(first.sum()) / area_m2,
        "returns_per_m2_p05": float(np.percentile(dens, 5)),
        "returns_per_m2_p50": float(np.percentile(dens, 50)),
        "returns_per_m2_p95": float(np.percentile(dens, 95)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date-dir", type=Path, default=DEFAULT_DATE_DIR)
    ap.add_argument("--cell", type=float, default=1.0, help="grid cell size (m)")
    ap.add_argument("--chunk", type=int, default=20_000_000, help="points per read")
    ap.add_argument("--outdir", type=Path,
                    default=REPO / "runs" / "summary" / "ecosense_acquisition")
    args = ap.parse_args()
    if args.date_dir == DEFAULT_DATE_DIR:
        U.require("ecosense_flights")

    files = sorted(list(args.date_dir.glob("*.laz")) + list(args.date_dir.glob("*.las")))
    if not files:
        raise SystemExit(f"no .laz/.las files in {args.date_dir}")
    mins, maxs = [], []
    for f in files:
        with laspy.open(f) as r:
            mins.append(r.header.mins[:2]); maxs.append(r.header.maxs[:2])
    x0, y0 = np.min(mins, axis=0)
    x1, y1 = np.max(maxs, axis=0)
    nx = int(np.ceil((x1 - x0) / args.cell)) + 1
    ny = int(np.ceil((y1 - y0) / args.cell)) + 1

    merged_c = np.zeros(nx * ny, np.int64)
    merged_f = np.zeros(nx * ny, np.int64)
    rows = []
    for f in files:
        c = np.zeros(nx * ny, np.int64)
        fr = np.zeros(nx * ny, np.int64)
        with laspy.open(f) as r:
            for pts in r.chunk_iterator(args.chunk):
                ix = ((np.asarray(pts.x) - x0) / args.cell).astype(np.int64)
                iy = ((np.asarray(pts.y) - y0) / args.cell).astype(np.int64)
                k = iy * nx + ix
                c += np.bincount(k, minlength=nx * ny)
                fr += np.bincount(k[np.asarray(pts.return_number) == 1], minlength=nx * ny)
        merged_c += c
        merged_f += fr
        rows.append({"cloud": f.stem, **stats(c, fr, args.cell)})
        print(f"  {f.name}: {rows[-1]['n_returns']:,} returns, {rows[-1]['area_ha']:.2f} ha")
    rows.append({"cloud": "merged", **stats(merged_c, merged_f, args.cell)})

    date = args.date_dir.name
    args.outdir.mkdir(parents=True, exist_ok=True)
    meta = {"date": date, "date_dir": str(args.date_dir), "cell_m": args.cell,
            "files": [f.name for f in files], "stats": rows}
    (args.outdir / f"acquisition_stats_{date}.json").write_text(json.dumps(meta, indent=2))
    df = pd.DataFrame(rows)
    df.to_csv(args.outdir / f"acquisition_stats_{date}.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    print(f"wrote {args.outdir / f'acquisition_stats_{date}.json'}")


if __name__ == "__main__":
    main()
