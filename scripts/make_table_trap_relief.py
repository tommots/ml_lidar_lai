#!/usr/bin/env python
"""Terrain relief at ECOSENSE, at the two scales the Methods quotes.

The Methods motivate the DTM-referenced ground cut with the terrain relief at
the site. The relief inside a whole 28 m x 28 m extraction cube is an artifact of
how the cubes are clipped and not a quantity the reader meets anywhere else. The
relief that matters is the one inside the crown buffer the predictions are
aggregated over: a disk of radius ``eval.buffer_radius_m`` (10.9 m, the 20 degree
half-angle footprint) centered on the trap.

This computes, per trap, the elevation range of the site DTM inside that disk,
using the project's own DTM reader and coordinate transform so the sampling
matches what the evaluation pipeline does.

Inputs
------
    configs/ecosense.yaml        DTM path + CRS, trap coordinate CSV, buffer radius
    the site DTM GeoTIFF         via validation.dtm.load_dtm_from_cfg
    the trap coordinate CSV      via validation.ecosense.load_lt_coordinates

Two scales are reported, because the Methods needs both. The buffer relief
motivates referencing against a DTM at all. The context-window relief is what a
single sample origin actually has to absorb, since a sample's z=0 is the lowest
DTM elevation in its own context window, and is therefore the smaller number that
shows the referencing works.

Outputs  (runs/summary/ecosense_terrain/)
-----------------------------------------
    trap_buffer_relief.csv       one row per trap: min, max, relief, n samples
    context_window_relief.csv    one row per evaluation sample window

Sampling is on a regular grid at the DTM cell size, masked to the disk, so the
reported range is the true min/max over the buffer and not a corner estimate.
Traps are restricted to those actually scored (``eval.litter_traps`` when set),
because relief under a trap that never enters the comparison is irrelevant to
the claim the Methods makes.

Reads the DTM and the config, writes two CSVs under runs/summary/.

Run with the project env:
    python scripts/make_table_trap_relief.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from dl_lidar_lai.validation.dtm import load_dtm_from_cfg, transform_xy  # noqa: E402
from dl_lidar_lai.validation.ecosense import (  # noqa: E402
    load_lt_coordinates, spec_from_cfg, footprint_centers, buffer_required_cells,
)


def buffer_relief(dtm, x: float, y: float, radius: float) -> dict:
    """Elevation min/max/range of the DTM inside a disk, sampled on its own grid."""
    step = float(min(dtm.pixel_size_x, dtm.pixel_size_y))
    n = int(np.ceil(2 * radius / step)) + 1
    off = np.linspace(-radius, radius, n)
    gx, gy = np.meshgrid(x + off, y + off)
    inside = (gx - x) ** 2 + (gy - y) ** 2 <= radius ** 2
    z = dtm.sample(gx[inside].ravel(), gy[inside].ravel())
    z = z[np.isfinite(z)]
    if z.size == 0:
        return {"z_min": np.nan, "z_max": np.nan, "relief": np.nan, "n": 0}
    return {"z_min": float(z.min()), "z_max": float(z.max()),
            "relief": float(z.max() - z.min()), "n": int(z.size)}


def window_relief(dtm, x: float, y: float, side: float) -> float:
    """Elevation range of the DTM inside an axis-aligned square window."""
    step = float(min(dtm.pixel_size_x, dtm.pixel_size_y))
    n = int(np.ceil(side / step)) + 1
    off = np.linspace(-side / 2.0, side / 2.0, n)
    gx, gy = np.meshgrid(x + off, y + off)
    z = dtm.sample(gx.ravel(), gy.ravel())
    z = z[np.isfinite(z)]
    return float(z.max() - z.min()) if z.size else np.nan


def context_window_relief(cfg, dtm, dtm_crs, coords, wanted, radius, cubes_crs):
    """Per-sample DTM range inside the context window each sample origin spans.

    A sample's z=0 is the lowest DTM elevation in its own context window, so the
    relief that single origin has to absorb is exactly the DTM range inside that
    window. Computed for every buffer footprint of every evaluation trap, which
    is the same geometry the evaluation uses.
    """
    spec = spec_from_cfg(cfg)
    centers = footprint_centers(spec)
    cells = buffer_required_cells(spec, radius)
    side = float(spec.context_size_xy)
    rows = []
    for name in sorted(wanted):
        c = coords.get(name)
        if c is None:
            continue
        for ix, iy in cells:
            x, y = c.easting + centers[ix], c.northing + centers[iy]
            if cubes_crs and dtm_crs and cubes_crs != dtm_crs:
                xa, ya = transform_xy(np.array([x]), np.array([y]), cubes_crs, dtm_crs)
                x, y = float(xa[0]), float(ya[0])
            rows.append({"trap": name, "ix": ix, "iy": iy,
                         "relief": window_relief(dtm, x, y, side)})
    return pd.DataFrame(rows), side, len(cells)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "configs" / "ecosense.yaml"))
    ap.add_argument("--radius", type=float, default=None,
                    help="buffer radius in m; default: eval.buffer_radius_m")
    ap.add_argument("--outdir", default=str(REPO / "runs" / "summary" / "ecosense_terrain"))
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    radius = float(args.radius if args.radius is not None
                   else cfg["eval"]["buffer_radius_m"])

    dtm, dtm_crs = load_dtm_from_cfg(cfg)
    eco = cfg["ecosense"]
    coords = load_lt_coordinates(
        Path(eco["coordinates_csv"]),
        src_crs=eco.get("coordinates_csv_crs"),
        dst_crs=eco.get("cubes_crs"),
        name_col=eco.get("coordinates_csv_name_col", "Name"),
        lon_col=eco.get("coordinates_csv_lon_col", "Longitude"),
        lat_col=eco.get("coordinates_csv_lat_col", "Latitude"),
    )
    wanted = cfg["eval"].get("litter_traps") or sorted(coords)
    cubes_crs = eco.get("cubes_crs")

    rows = []
    for name in sorted(wanted):
        c = coords.get(name)
        if c is None:
            print(f"  ! no coordinate for {name}, skipped")
            continue
        x, y = c.easting, c.northing
        if cubes_crs and dtm_crs and cubes_crs != dtm_crs:
            xa, ya = transform_xy(np.array([x]), np.array([y]), cubes_crs, dtm_crs)
            x, y = float(xa[0]), float(ya[0])
        rows.append({"trap": name, **buffer_relief(dtm, x, y, radius)})

    df = pd.DataFrame(rows).sort_values("relief", ascending=False)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(outdir / "trap_buffer_relief.csv", index=False)

    print(f"\nbuffer radius {radius:g} m, {len(df)} trap(s), "
          f"DTM cell {min(dtm.pixel_size_x, dtm.pixel_size_y):g} m")
    print(df.round(2).to_string(index=False))
    ok = df["relief"].notna()
    print(f"\nrelief: max {df.loc[ok, 'relief'].max():.1f} m "
          f"({df.loc[df['relief'].idxmax(), 'trap']}), "
          f"median {df.loc[ok, 'relief'].median():.1f} m, "
          f"min {df.loc[ok, 'relief'].min():.1f} m")
    print(f"wrote {outdir / 'trap_buffer_relief.csv'}")

    # --- per-sample context-window relief -----------------------------------
    win, side, n_cells = context_window_relief(
        cfg, dtm, dtm_crs, coords, wanted, radius, cubes_crs)
    win.to_csv(outdir / "context_window_relief.csv", index=False)
    r = win["relief"].dropna()
    print(f"\ncontext window {side:g} m x {side:g} m, {n_cells} footprints per trap, "
          f"{len(r)} windows")
    print(f"  DTM range inside a context window: median {r.median():.2f} m, "
          f"IQR {r.quantile(.25):.2f}-{r.quantile(.75):.2f} m, "
          f"5-95 pct {r.quantile(.05):.2f}-{r.quantile(.95):.2f} m, "
          f"min {r.min():.2f} m, max {r.max():.2f} m")
    print(f"wrote {outdir / 'context_window_relief.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
