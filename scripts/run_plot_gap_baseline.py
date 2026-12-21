#!/usr/bin/env python
"""Run the plot-scale gap-fraction baseline over the ecosense cubes.

This is the driver for :mod:`ml_lidar_lai.validation.plot_gap_baseline` — the
second, parallel physics baseline that produces **one LAI value per (litter
trap, date)** by inverting a single gap fraction over a circular plot, with no
vertical profile. The per-footprint ``BeerLambertBaseline`` runs through
``ml-lidar-lai-ecosense-evaluate --baseline beer_lambert``.

Why it reads the cubes, not the packed samples
----------------------------------------------
The packed samples would be faster to read, but three properties of them are
wrong for a plot-scale gap fraction:

* **They overlap.** Context windows are 6 x 6 m on a 2 m stride, so pooling their
  points would count most returns three times over in each axis. Only the 2 x 2 m
  prediction footprints tile without overlap, and restricting to those discards
  the returns between footprint centers and the plot edge.
* **They are quantized to squares.** The plot is a disk; a mosaic of 2 m squares
  "touched by" the disk is a different area, and the difference is largest
  exactly at the perimeter where most of the area lives.
* **They are filtered.** ``samples.min_points_per_sample = 100`` drops sparse
  footprints — precisely the ones with the most sky, which biases a gap fraction
  low.

The clipped cubes have none of these problems: every return, exact geometry, and
``scan_angle_rank`` retained so theta can be measured rather than assumed. The
cost is that the cubes are not height-normalized, so the DTM is applied here —
reusing ``validation.dtm``, the same 0.1 m raster and nearest-neighbor sampler
the rest of the ecosense pipeline uses.

Output
------
A run bundle under ``<output_dir>/<experiment_name>/plot_gap/<auto-name>/``
containing ``predictions_per_sample.csv`` (one row per plot, the schema
``validation.eval`` expects), ``predictions_per_lt_date.csv``, ``summary.json``
with the full parameter provenance, and — when ``--score`` is passed — the
merged ground-truth comparison and metrics.

Usage
-----
    python scripts/run_plot_gap_baseline.py                    # all configured traps
    python scripts/run_plot_gap_baseline.py --workers 8 --score
    python scripts/run_plot_gap_baseline.py --limit 20         # smoke test
    python scripts/run_plot_gap_baseline.py --omega 0.9 --alpha 0.3   # sensitivity
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ml_lidar_lai.validation.dtm import load_dtm_from_cfg, transform_xy
from ml_lidar_lai.validation.ecosense import cube_template, load_lt_coordinates
from ml_lidar_lai.validation.plot_gap_baseline import (
    PlotGapBaseline, make_plot_gap_baseline, select_plot,
)

REPO = Path(__file__).resolve().parents[1]

# Worker-global state: the DTM raster is ~90 MB, so it is loaded once per
# process rather than passed through the task queue.
_W: dict = {}


def _safe_corr(a: pd.Series, b: pd.Series) -> float | None:
    """Pearson r over the finite pairs, or None when there are too few."""
    m = np.isfinite(a) & np.isfinite(b)
    if int(m.sum()) < 3 or a[m].nunique() < 2 or b[m].nunique() < 2:
        return None
    return float(np.corrcoef(a[m], b[m])[0, 1])


def _date_from_dirname(name: str) -> str | None:
    """``clipped_cubes_2024_06_29`` -> ``2024-06-29``."""
    m = re.search(r"(\d{4})[_-](\d{2})[_-](\d{2})", name)
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else None


def _init_worker(cfg_path: str, params: dict) -> None:
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    dtm, dtm_crs = load_dtm_from_cfg(cfg)
    _W["dtm"] = dtm
    _W["dtm_crs"] = dtm_crs
    _W["cubes_crs"] = cfg["ecosense"].get("cubes_crs", "EPSG:25832")
    _W["model"] = PlotGapBaseline(**params)


def _process_cube(task: tuple) -> dict | None:
    """Invert one (trap, date) plot. Runs in a worker process."""
    las_path, lt, date, cx, cy = task
    import laspy

    model: PlotGapBaseline = _W["model"]
    try:
        las = laspy.read(las_path)
    except Exception as exc:                      # a corrupt/missing cube must not kill the run
        return {"lt": lt, "date": date, "error": f"{type(exc).__name__}: {exc}"}

    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    n_cube = int(x.size)

    mask = select_plot(x, y, cx, cy, model.plot_radius_m)
    if not mask.any():
        return {"lt": lt, "date": date, "error": "no returns inside the plot disk"}

    xs, ys = transform_xy(x[mask], y[mask], _W["cubes_crs"], _W["dtm_crs"])
    # Per-point DTM lookup: the 1.8 m ground threshold is height above the terrain
    # directly beneath each return, never a plane through the plot. This matters a
    # lot here — relief inside the 10.9 m disk reaches ~6 m. Using a flat plane at
    # the plot minimum instead collapses the ground-return fraction by up to 7x on
    # the steepest traps and inflates LAI by ~60%.
    ground_z = _W["dtm"].sample(xs, ys)
    z_agl = np.asarray(las.z, dtype=np.float64)[mask] - ground_z

    sa = None
    if model.use_measured_scan_angle:
        for dim in ("scan_angle_rank", "scan_angle"):
            if dim in las.point_format.dimension_names:
                raw = np.asarray(getattr(las, dim), dtype=np.float64)[mask]
                # LAS 1.4 `scan_angle` is stored in 0.006 deg increments;
                # LAS <=1.3 `scan_angle_rank` is already whole degrees.
                sa = raw * 0.006 if dim == "scan_angle" else raw
                break

    # Points the DTM could not resolve would poison the ground count silently.
    finite = np.isfinite(z_agl)
    if not finite.all():
        z_agl = z_agl[finite]
        if sa is not None:
            sa = sa[finite]

    # Terrain diagnostics, so the "does slope bias the retrieval?" question can be
    # answered from the full run rather than assumed. `dtm_relief_m` is the ground
    # elevation range inside the plot; `slope_deg` the equivalent uniform slope
    # across the disk. A correlation between these and the retrieved LAI would
    # indicate the ground threshold is still behaving differently on steep plots.
    gz = ground_z[np.isfinite(ground_z)]
    relief = float(gz.max() - gz.min()) if gz.size else float("nan")
    slope_deg = (float(np.degrees(np.arctan(relief / (2.0 * model.plot_radius_m))))
                 if gz.size else float("nan"))

    res = model.invert(z_agl, sa)
    res.update({
        "lt": lt, "date": date, "stand_id": f"{lt}_{date}",
        "sample_id": f"{lt}_{date}__plot", "n_points_cube": n_cube,
        "n_nodata_dtm": int((~finite).sum()),
        "dtm_relief_m": relief, "slope_deg": slope_deg, "error": "",
    })
    return res


def build_tasks(cfg: dict, cubes_root: Path, traps: list[str] | None) -> list[tuple]:
    eco = cfg["ecosense"]
    coords = load_lt_coordinates(
        eco["coordinates_csv"],
        src_crs=eco.get("coordinates_csv_crs", "EPSG:4326"),
        dst_crs=eco.get("cubes_crs", "EPSG:25832"),
        name_col=eco.get("coordinates_csv_name_col", "Name"),
        lon_col=eco.get("coordinates_csv_lon_col", "Longitude"),
        lat_col=eco.get("coordinates_csv_lat_col", "Latitude"),
    )
    template = cube_template(cfg)
    wanted = set(traps) if traps else None

    tasks: list[tuple] = []
    for sub in sorted(p for p in cubes_root.iterdir() if p.is_dir()):
        date = _date_from_dirname(sub.name)
        if date is None:
            continue
        for lt in sorted(coords):
            las = sub / template.format(lt=lt)
            if (wanted is not None and lt not in wanted) or not las.is_file():
                continue
            c = coords[lt]
            tasks.append((str(las), lt, date, c.easting, c.northing))
    return tasks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "configs/ecosense.yaml"))
    ap.add_argument("--cubes-root", default=None,
                    help="override ecosense.cubes_root (defaults to the config value)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="process only the first N plots")
    ap.add_argument("--all-traps", action="store_true",
                    help="process every trap found, not just eval.litter_traps")
    ap.add_argument("--score", action="store_true",
                    help="also join the in-situ references and write metrics")
    # sensitivity overrides — the config block holds the defaults
    ap.add_argument("--omega", type=float, default=None)
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--G", type=float, default=None)
    ap.add_argument("--plot-radius", type=float, default=None)
    ap.add_argument("--out-name", default=None, help="override the auto bundle name")
    ap.add_argument("--plots-only", nargs="?", const="", default=None, metavar="BUNDLE_DIR",
                    help="skip the cubes entirely: re-score and re-draw the figures from an "
                         "existing bundle's predictions_per_lt_date.csv. Pass a bundle path, "
                         "or nothing to use the auto-named bundle for the current parameters. "
                         "The inversion is NOT resume-aware otherwise — a plain re-run re-reads "
                         "every cube (~99 GB, ~16 min).")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    bcfg = cfg.get("baselines", {}) or {}
    model = make_plot_gap_baseline(bcfg)
    for attr, val in (("omega", args.omega), ("alpha", args.alpha),
                      ("G", args.G), ("plot_radius_m", args.plot_radius)):
        if val is not None:
            setattr(model, attr, val)
    model.__post_init__()                      # re-validate after any override

    # Auto bundle name is a pure function of the parameters, so --plots-only can
    # find the bundle a previous run wrote without being told where it is.
    auto_name = args.out_name or (
        f"ecosense_plotgap_r{model.plot_radius_m:g}m_G{model.G:g}"
        f"_om{model.omega:g}_al{model.alpha:g}"
    )
    bundle_root = Path((cfg.get("baselines", {}) or {}).get("output_dir", "runs")) / \
        (cfg.get("baselines", {}) or {}).get("experiment_name", "ecosense_baselines") / "plot_gap"

    # ---- plots-only: re-score and re-draw from an existing bundle ---------
    if args.plots_only is not None:
        out_dir = Path(args.plots_only) if args.plots_only else bundle_root / auto_name
        pld_path = out_dir / "predictions_per_lt_date.csv"
        if not pld_path.exists():
            raise SystemExit(
                f"{pld_path} not found — --plots-only needs a bundle a previous run wrote"
            )
        per_lt = pd.read_csv(pld_path)
        print(f"plots-only: re-scoring {len(per_lt)} (trap, date) rows from {out_dir}")
        print("  cubes are NOT read")
        scores = _score_and_plot(cfg, per_lt, out_dir, out_dir.name)

        # Preserve everything the inversion recorded; refresh only the scores.
        # The long-term track carries datetime.date objects; reuse eval's encoder.
        from ml_lidar_lai.validation.eval import _json_default
        spath = out_dir / "summary.json"
        summary = json.loads(spath.read_text()) if spath.exists() else {}
        summary.pop("scores", None)            # drop the old nested layout if present
        summary.update(scores)                 # top level, see the note in main()
        spath.write_text(json.dumps(summary, indent=2, default=_json_default))

        figs = sorted((out_dir / "plots").glob("*.png"))
        print(f"\nwrote {len(figs)} figure(s) to {out_dir / 'plots'}:")
        for f in figs:
            print(f"  {f.name}")
        for ref in ("model_vs_LTLAI", "model_vs_DHPLAI"):
            m = scores.get(ref)
            if m:
                print(f"  {ref}: n={m['n']} MAE={m['mae']:.3f} R2(1:1)={m['r2']:.3f} "
                      f"R2(fit)={m['fit_r2']:.3f} bias={m['bias']:+.3f}")
        return

    cubes_root = Path(args.cubes_root or cfg["ecosense"]["cubes_root"])
    traps = None if args.all_traps else (
        (cfg.get("eval", {}) or {}).get("litter_traps")
        or cfg["ecosense"].get("litter_traps")
    )
    tasks = build_tasks(cfg, cubes_root, traps)
    if args.limit:
        tasks = tasks[: args.limit]
    if not tasks:
        raise SystemExit(f"no cubes matched under {cubes_root}")

    n_traps = len({t[1] for t in tasks})
    n_dates = len({t[2] for t in tasks})
    print(f"plot-gap baseline: {len(tasks)} plots ({n_traps} traps x {n_dates} dates)")
    print(f"  radius {model.plot_radius_m} m | G={model.G} | omega={model.omega} | "
          f"alpha={model.alpha} | (1-alpha)/omega={model.correction_factor:.4f}")
    print(f"  reading cubes from {cubes_root}")

    params = {f.name: getattr(model, f.name) for f in model.__dataclass_fields__.values()}
    t0 = time.perf_counter()
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers,
                             initializer=_init_worker,
                             initargs=(args.config, params)) as ex:
        for i, r in enumerate(ex.map(_process_cube, tasks, chunksize=1), 1):
            if r is not None:
                rows.append(r)
            if i % 25 == 0 or i == len(tasks):
                el = time.perf_counter() - t0
                print(f"  {i}/{len(tasks)}  ({el:.0f}s elapsed, "
                      f"{el / i * (len(tasks) - i):.0f}s left)", flush=True)

    df = pd.DataFrame(rows)
    bad = df[df.get("error", "").astype(bool)] if "error" in df else df.iloc[:0]
    if len(bad):
        print(f"\n{len(bad)} plot(s) failed:")
        for _, r in bad.head(10).iterrows():
            print(f"  {r['lt']} {r['date']}: {r['error']}")
    df = df[~df.get("error", "").astype(bool)].copy() if "error" in df else df

    # ---- write the bundle ------------------------------------------------
    base_exp = bcfg.get("experiment_name", "ecosense_baselines")
    out_name = auto_name                       # computed above, shared with --plots-only
    out_dir = Path(bcfg.get("output_dir", "runs")) / base_exp / "plot_gap" / out_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # `pred_total` + `stand_id`/`sample_id` keep the schema validation.eval reads,
    # so the downstream aggregation and plots work unchanged. There is exactly one
    # "sample" per plot, so aggregation is a no-op that preserves the value.
    df["pred_total"] = df["lai"]
    df["n_points_raw"] = df["n_total"]
    df = df.sort_values(["lt", "date"]).reset_index(drop=True)
    df.to_csv(out_dir / "predictions_per_sample.csv", index=False)

    per_lt = (df.groupby(["lt", "date"], as_index=False)
                .agg(model_LAI=("lai", "mean"), pai=("pai", "mean"),
                     pai_eff=("pai_eff", "mean"), gap_fraction=("gap_fraction", "mean"),
                     scan_zenith_deg=("scan_zenith_deg", "mean"), k=("k", "mean"),
                     n_points=("n_total", "sum")))
    per_lt["model_LAI_std"] = 0.0          # one plot per (lt, date): no spread to report
    per_lt["n_samples"] = 1
    per_lt.to_csv(out_dir / "predictions_per_lt_date.csv", index=False)

    summary = {
        "baseline": "plot_gap",
        "provenance": model.provenance(),
        "n_plots": int(len(df)),
        "n_failed": int(len(bad)),
        "n_litter_traps": int(df["lt"].nunique()),
        "n_dates": int(df["date"].nunique()),
        "cubes_root": str(cubes_root),
        "wall_time_s": round(time.perf_counter() - t0, 1),
        "gap_fraction_mean": float(df["gap_fraction"].mean()),
        "gap_saturated_frac": float(df["gap_saturated"].mean()),
        "scan_zenith_deg_mean": float(df["scan_zenith_deg"].mean()),
        "scan_zenith_measured_frac": float((df["scan_zenith_source"] == "measured").mean()),
        "pai_eff_mean": float(df["pai_eff"].mean()),
        "pai_mean": float(df["pai"].mean()),
        "lai_mean": float(df["lai"].mean()),
        "terrain": {
            "dtm_relief_m_mean": float(df["dtm_relief_m"].mean()),
            "dtm_relief_m_max": float(df["dtm_relief_m"].max()),
            "slope_deg_mean": float(df["slope_deg"].mean()),
            "slope_deg_max": float(df["slope_deg"].max()),
            "n_nodata_dtm_total": int(df["n_nodata_dtm"].sum()),
            # If |corr| is large the terrain-following threshold is still leaving a
            # slope signature in the retrieval and needs investigating.
            "corr_relief_vs_gap": _safe_corr(df["dtm_relief_m"], df["gap_fraction"]),
            "corr_relief_vs_lai": _safe_corr(df["dtm_relief_m"], df["lai"]),
        },
    }

    if args.score:
        # Merged at the top level, not nested: scripts/summarize_results.py reads
        # `model_vs_DHPLAI`, `model_vs_LTLAI` and `longterm_dhp.uncalibrated
        # .model_vs_HDHP` from the root of an ecosense bundle's summary.json, so
        # matching that schema lets this baseline drop straight into the standard
        # cross-model summary alongside every trained model.
        summary.update(_score_and_plot(cfg, per_lt, out_dir, out_name))

    # `default=` matters: the long-term DHP track carries datetime.date objects.
    from ml_lidar_lai.validation.eval import _json_default
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=_json_default))

    print(f"\nmean effective PAI {summary['pai_eff_mean']:.3f} -> "
          f"PAI {summary['pai_mean']:.3f} -> LAI {summary['lai_mean']:.3f}")
    print(f"mean scan zenith {summary['scan_zenith_deg_mean']:.2f} deg "
          f"(k = {model.G / np.cos(np.radians(summary['scan_zenith_deg_mean'])):.4f})")
    print(f"wall time {summary['wall_time_s']:.0f}s")
    print(f"wrote {out_dir}")


def _score_and_plot(cfg: dict, per_lt: pd.DataFrame, out_dir: Path,
                    exp_name: str) -> dict:
    """Join the in-situ references, compute metrics, and draw the figures.

    Scoring uses the *same* joining the main ecosense CLI applies to every other
    model (``cli/ecosense_evaluate.py``): when
    ``eval.ground_truth_interpolation.enabled`` is set, the LT/DHP series are
    linearly interpolated onto the flight dates with the configured
    ``extrapolate`` / ``max_gap_days``; otherwise a strict inner join on
    (lt, date). Matching that branch is what makes this baseline's numbers
    comparable with the deep models rather than merely plausible — a strict join
    scores 45 pairs where the configured path scores 60.

    Figures mirror the ``beer_lambert`` bundle with two deliberate omissions:

    * **no vertical-profile figure** — this baseline produces a single value per
      plot by design, so there is no profile to draw;
    * **no buffer-spread figure** — that plot shows the scatter *between* the
      2 x 2 m footprints inside the crown buffer, and there is exactly one plot
      per (trap, date) here, so the spread is undefined.

    ``validation.eval.write_outputs`` is deliberately not reused: it hard-codes
    both of those plots and requires the profile columns.
    """
    from ml_lidar_lai.validation.eval import (
        load_lt_results, merge_with_ground_truth,
        interpolate_ground_truth_to_model_dates, outer_merge_with_ground_truth,
        summarize, plot_temporal_per_lt, plot_temporal_combined,
        plot_scatter, plot_residuals,
    )
    ev = cfg.get("eval", {}) or {}
    gt = load_lt_results(
        ev["ground_truth_csv"],
        litter_traps=ev.get("litter_traps"),
        dhp_offleaf=ev.get("dhp_offleaf_subtract"),
        exclude_dates=ev.get("exclude_dates"),
    )
    interp = ev.get("ground_truth_interpolation") or {}
    if bool(interp.get("enabled", False)):
        mg = interp.get("max_gap_days")
        merged = interpolate_ground_truth_to_model_dates(
            per_lt, gt,
            extrapolate=bool(interp.get("extrapolate", False)),
            max_gap_days=float(mg) if mg is not None else None,
        )
        join = "interpolated"
    else:
        merged = merge_with_ground_truth(per_lt, gt)
        join = "strict inner join"
    merged.to_csv(out_dir / "predictions_vs_groundtruth.csv", index=False)

    # Outer view for the temporal figures: every flight and every in-situ
    # measurement is drawn, even on dates where only one of them exists.
    outer = outer_merge_with_ground_truth(per_lt, gt)
    outer.to_csv(out_dir / "predictions_vs_groundtruth_outer.csv", index=False)

    plots = out_dir / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    plot_temporal_per_lt(outer, plots, exp_name=exp_name)
    plot_temporal_combined(outer, plots, exp_name=exp_name)
    plot_scatter(merged, plots, exp_name=exp_name)
    plot_residuals(merged, plots, exp_name=exp_name)

    out = summarize(merged)
    out["join"] = join
    out["n_rows"] = int(len(merged))

    # ---- long-term harmonized DHP track (same as the other bundles) --------
    lt_cfg = ev.get("longterm_dhp") or {}
    if bool(lt_cfg.get("enabled", False)):
        try:
            from ml_lidar_lai.cli.ecosense_evaluate import _run_longterm_track
            from ml_lidar_lai.validation.eval import write_longterm_outputs
            ex = ev.get("exclude_dates") or {}
            excl = ex.get("HDHP") or ex.get("HDHPLAI") or ex.get("longterm")
            track = _run_longterm_track(
                lt_cfg=lt_cfg,
                eco_lts=ev.get("litter_traps"),
                per_lt_date_full=per_lt,
                gt_short=gt,
                exclude_hdhp=set(excl) if excl else None,
            )
            ldr = lt_cfg.get("date_range") or {}
            write_longterm_outputs(
                merged_long=track["merged_long"],
                merged_long_uncal=track["merged_long_uncal"],
                hdhp_cal=track["hdhp_cal"],
                gt_short=gt,
                model_pld_long=track["model_pld_long"],
                out_dir=out_dir,
                calibration=track["summary"].get("calibration"),
                date_start=ldr.get("start"), date_end=ldr.get("end"),
                exp_name=exp_name,
            )
            out["longterm_dhp"] = track["summary"]
        except Exception as exc:                 # a broken HDHP track must not lose the run
            out["longterm_dhp"] = {"enabled": True, "error": f"{type(exc).__name__}: {exc}"}
    else:
        out["longterm_dhp"] = {"enabled": False}
    return out


if __name__ == "__main__":
    main()