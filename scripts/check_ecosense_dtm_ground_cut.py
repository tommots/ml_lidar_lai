#!/usr/bin/env python
"""Verify that the ecosense ground cut really removes the terrain.

Reads the raw (uncut) ecosense cubes, reconstructs world coordinates from the
per-cube bookkeeping (``lt_easting`` / ``lt_northing`` / ``cube_min_z``), and
samples the DTM configured under ``ground_cut.dtm`` to get every point's true
height above ground (AGL). It then scores the two cut modes against that
reference, per (litter trap, date):

    residual ground : points with AGL < `--ground-band` m that survive the cut
                      -> terrain the cut failed to remove
    over-cut        : points with AGL >= cut floor that the cut removes anyway
                      -> real understory thrown away

The flat cut (a constant floor above the cube minimum, the alternative to the DTM
cut) is evaluated at ``--flat-floor`` (default 4 m) and the DTM cut at
``ground_cut.cut_floor_m``.

Outputs (under ``--out-dir``, default <output_root>/dtm_ground_cut_check):
    ecosense_dtm_ground_cut_check.csv   one row per (LT, date)
    ecosense_dtm_ground_cut_check.png   per-LT residual-ground / over-cut bars
    cube_profile_<LT>_<date>.png        xz side view of a cube: terrain (DTM),
                                        both cut surfaces, and the points each
                                        mode removes

Run with the project env:
    python scripts/check_ecosense_dtm_ground_cut.py --config configs/ecosense.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ml_lidar_lai.cli.ecosense_cut_ground import build_cutter
from ml_lidar_lai.utils.config import load_config
from ml_lidar_lai.validation.ecosense import samples_subdir_from_cfg
from ml_lidar_lai.validation.ground_cut import DtmGroundCut

DEFAULT_PROFILE_CUBES = ["LT14_2024-10-25", "LT11_2024-10-25"]


def _raw_cubes_dir(cfg: dict) -> Path:
    return Path(cfg["output_root"]) / samples_subdir_from_cfg(cfg) / "cubes"


def _agl_for_cube(cutter: DtmGroundCut, path: Path):
    payload = dict(np.load(path, allow_pickle=False))
    xyz = payload["points_xyz"]
    agl = cutter.height_above_ground(payload, source=str(path))
    return payload, xyz, agl


def _score(xyz, agl, *, flat_floor: float, dtm_floor: float, ground_band: float) -> dict:
    keep_flat = xyz[:, 2] >= flat_floor
    keep_dtm = agl >= dtm_floor
    is_ground = agl < ground_band
    n = int(agl.size)
    terrain_z = xyz[:, 2] - agl   # DTM surface expressed in the cube's local z
    return {
        "n_points": n,
        "terrain_relief_m": float(np.nanmax(terrain_z) - np.nanmin(terrain_z)),
        "agl_min_m": float(np.nanmin(agl)),
        "flat_kept_frac": float(keep_flat.mean()),
        "flat_residual_ground": int((is_ground & keep_flat).sum()),
        "flat_residual_ground_frac": float((is_ground & keep_flat).mean()),
        "flat_overcut": int(((agl >= flat_floor) & ~keep_flat).sum()),
        "flat_overcut_vs_dtmfloor": int(((agl >= dtm_floor) & ~keep_flat).sum()),
        "flat_overcut_vs_dtmfloor_frac": float(((agl >= dtm_floor) & ~keep_flat).mean()),
        "dtm_kept_frac": float(keep_dtm.mean()),
        "dtm_residual_ground": int((is_ground & keep_dtm).sum()),
        "dtm_residual_ground_frac": float((is_ground & keep_dtm).mean()),
        "dtm_max_agl_removed_m": float(np.nanmax(agl[~keep_dtm])) if (~keep_dtm).any() else float("nan"),
        "dtm_min_agl_kept_m": float(np.nanmin(agl[keep_dtm])) if keep_dtm.any() else float("nan"),
    }


def _plot_profile(payload, xyz, agl, *, flat_floor, dtm_floor, out_path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    terrain_z = xyz[:, 2] - agl          # DTM surface in the cube's local z frame
    keep_flat = xyz[:, 2] >= flat_floor
    keep_dtm = agl >= dtm_floor

    rng = np.random.default_rng(0)
    n_max = 120_000
    sel = (rng.choice(xyz.shape[0], n_max, replace=False)
           if xyz.shape[0] > n_max else np.arange(xyz.shape[0]))

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    for ax, keep, label, floor_label in (
        (axes[0], keep_flat, f"flat cut @ {flat_floor:g} m above cube minimum",
         "flat cut surface"),
        (axes[1], keep_dtm, f"DTM cut @ {dtm_floor:g} m above ground",
         "DTM cut surface"),
    ):
        s = sel
        ax.scatter(xyz[s][keep[s], 0], xyz[s][keep[s], 2], s=0.4, c="#3b7dd8",
                   alpha=0.25, linewidths=0, label="kept")
        ax.scatter(xyz[s][~keep[s], 0], xyz[s][~keep[s], 2], s=0.6, c="#d1495b",
                   alpha=0.5, linewidths=0, label="removed")
        # terrain and cut surfaces as a function of x (binned median over y)
        order = np.argsort(xyz[:, 0])
        xs = xyz[order, 0]
        ts = terrain_z[order]
        bins = np.linspace(xs.min(), xs.max(), 120)
        idx = np.clip(np.digitize(xs, bins) - 1, 0, len(bins) - 2)
        med = np.full(len(bins) - 1, np.nan)
        lo = np.full(len(bins) - 1, np.nan)
        hi = np.full(len(bins) - 1, np.nan)
        for b in range(len(bins) - 1):
            m = idx == b
            if m.any():
                med[b], lo[b], hi[b] = (np.nanmedian(ts[m]), np.nanmin(ts[m]),
                                        np.nanmax(ts[m]))
        centers = 0.5 * (bins[:-1] + bins[1:])
        ax.fill_between(centers, lo, hi, color="0.6", alpha=0.35, lw=0,
                        label="DTM range across y")
        ax.plot(centers, med, color="k", lw=1.4, label="DTM (median over y)")
        if label.startswith("flat"):
            ax.axhline(flat_floor, color="#d1495b", ls="--", lw=1.6,
                       label=floor_label)
        else:
            ax.plot(centers, med + dtm_floor, color="#d1495b", ls="--", lw=1.6,
                    label=floor_label)
        ax.set_title(label, fontsize=11)
        ax.set_xlabel("x [m] (LT-local)")
        ax.set_ylim(-1, min(40, float(np.nanmax(xyz[:, 2])) + 2))
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("z [m] (relative to cube minimum)")
    axes[1].legend(loc="upper right", fontsize=8, markerscale=8, framealpha=0.9)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_summary(df: pd.DataFrame, out_path: Path, *, flat_floor, dtm_floor,
                  ground_band):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    g = df.groupby("lt").agg(
        flat_res=("flat_residual_ground_frac", "mean"),
        dtm_res=("dtm_residual_ground_frac", "mean"),
        flat_over=("flat_overcut_vs_dtmfloor_frac", "mean"),
        relief=("terrain_relief_m", "max"),
    ).reset_index()
    x = np.arange(len(g))
    w = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    axes[0].bar(x - w / 2, 100 * g.flat_res, w, color="#d1495b",
                label=f"flat cut @ {flat_floor:g} m")
    axes[0].bar(x + w / 2, 100 * g.dtm_res, w, color="#3b7dd8",
                label=f"DTM cut @ {dtm_floor:g} m")
    axes[0].set_ylabel(f"residual ground\n(% of points with AGL < {ground_band:g} m surviving)")
    axes[0].set_title("Ground the cut fails to remove")
    axes[1].bar(x, 100 * g.flat_over, w * 1.4, color="#8a8a8a")
    axes[1].set_ylabel(f"% of all points")
    axes[1].set_title(f"Understory the flat cut removes\n(AGL between {dtm_floor:g} m and the flat floor)")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([f"{lt}\n({r:.1f} m relief)" for lt, r in
                            zip(g["lt"], g["relief"])], fontsize=8)
        ax.grid(alpha=0.2, axis="y")
    axes[0].legend(fontsize=9)
    fig.suptitle("Ecosense ground cut, checked against the DTM "
                 "(mean over all acquisition dates)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", "-c", default="configs/ecosense.yaml")
    ap.add_argument("--flat-floor", type=float, default=4.0,
                    help="flat cut floor to compare against (default: 4 m)")
    ap.add_argument("--ground-band", type=float, default=0.5,
                    help="points below this AGL count as ground (default: 0.5 m)")
    ap.add_argument("--litter-traps", nargs="*", default=None,
                    help="default: eval.litter_traps from the config")
    ap.add_argument("--profile-cubes", nargs="*", default=DEFAULT_PROFILE_CUBES,
                    help="<LT>_<date> stems to render side-view profiles for")
    ap.add_argument("--out-dir", default=None,
                    help="default: <output_root>/dtm_ground_cut_check")
    args = ap.parse_args()

    cfg = load_config(args.config)
    # This check scores CUBES, which have no per-sample context window, so it
    # always uses the plain per-point terrain-following rule as its reference
    # truth — even when the config selects the gridded per-cell floor.
    cutter = build_cutter(cfg, for_cubes=True)
    if not isinstance(cutter, DtmGroundCut):
        raise SystemExit(
            "this check needs an enabled top-level `dtm:` block in the config "
            "(it uses the DTM as the reference truth for both cut modes)"
        )
    cutter.nodata = "keep"   # diagnose nodata rather than abort on it
    dtm_floor = float(cutter.cut_floor_m)

    lts = args.litter_traps or (cfg.get("eval") or {}).get("litter_traps") \
        or (cfg.get("ecosense") or {}).get("litter_traps")
    cubes_dir = _raw_cubes_dir(cfg)
    out_dir = Path(args.out_dir or (Path(cfg["output_root"]) / "dtm_ground_cut_check"))
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for lt in lts:
        for path in sorted(cubes_dir.glob(f"{lt}_*.npz")):
            payload, xyz, agl = _agl_for_cube(cutter, path)
            row = {"lt": lt, "date": str(payload["date"]), "cube": path.stem,
                   "nodata_frac": float(np.isnan(agl).mean())}
            row.update(_score(xyz, agl, flat_floor=args.flat_floor,
                              dtm_floor=dtm_floor, ground_band=args.ground_band))
            rows.append(row)
            print(f"{path.stem:24s} relief={row['terrain_relief_m']:5.2f} m  "
                  f"flat: keep {row['flat_kept_frac']:.3f}, "
                  f"residual ground {row['flat_residual_ground']:7d} "
                  f"({100*row['flat_residual_ground_frac']:5.2f}%), "
                  f"over-cut {100*row['flat_overcut_vs_dtmfloor_frac']:5.2f}%  |  "
                  f"dtm: keep {row['dtm_kept_frac']:.3f}, "
                  f"residual ground {row['dtm_residual_ground']:d}")

            if path.stem in (args.profile_cubes or []):
                _plot_profile(
                    payload, xyz, agl, flat_floor=args.flat_floor,
                    dtm_floor=dtm_floor,
                    out_path=out_dir / f"cube_profile_{path.stem}.png",
                    title=(f"{path.stem} — ground cut vs. DTM "
                           f"(terrain relief {row['terrain_relief_m']:.1f} m in the cube)"),
                )

    df = pd.DataFrame(rows)
    csv = out_dir / "ecosense_dtm_ground_cut_check.csv"
    df.to_csv(csv, index=False)
    _plot_summary(df, out_dir / "ecosense_dtm_ground_cut_check.png",
                  flat_floor=args.flat_floor, dtm_floor=dtm_floor,
                  ground_band=args.ground_band)

    n = int(df.n_points.sum())
    print("\n" + "=" * 78)
    n_lt = df["lt"].nunique()
    print(f"{len(df)} cubes, {n:,} points, {n_lt} litter traps")
    print(f"lowest height-above-DTM anywhere : {df.agl_min_m.min():+.2f} m "
          f"(negative = LiDAR below the DTM surface)")
    print(f"DTM nodata hits                  : {df.nodata_frac.max():.4%} (worst cube)")
    print(f"flat cut @ {args.flat_floor:g} m : residual ground "
          f"{df.flat_residual_ground.sum():,} pts ({100*df.flat_residual_ground.sum()/n:.3f}%), "
          f"in {(df.flat_residual_ground > 0).sum()}/{len(df)} cubes")
    print(f"                          over-cut understory "
          f"{df.flat_overcut_vs_dtmfloor.sum():,} pts "
          f"({100*df.flat_overcut_vs_dtmfloor.sum()/n:.3f}%)")
    print(f"DTM cut  @ {dtm_floor:g} m : residual ground "
          f"{df.dtm_residual_ground.sum():,} pts, in "
          f"{(df.dtm_residual_ground > 0).sum()}/{len(df)} cubes")
    print("=" * 78)
    print(f"wrote {csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
