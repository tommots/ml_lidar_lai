#!/usr/bin/env python
"""ECOSENSE predictions of the learned models inside the hemispherical photo's view cone.

Stage B of the cone experiment, which re-evaluates every ECOSENSE result of the paper with
the learned models evaluated inside the 20 deg view cone of the hemispherical photos
(HDHP-LAI is computed within a 20 deg view zenith angle) instead of the 10.9 m canopy
cylinder of the paper (the mean of its 109 prediction columns of 2 m x 2 m). From the
per-sample vertical profiles of Stage A, this script computes one prediction per
(litter trap, LiDAR date) for every cone variant and for the cylinder. The output uses the
layout of the paper's predictions_per_lt_date/, so Stage C scores it with
`scripts/make_table_trap_groups.py --pld-dir`. Inference does not run here.

Inputs
------
    --profiles-root (default runs/ecosense_profiles/, Stage A), one folder per model:
        <key>/profiles_deciduous.npz, <key>/profiles_mixed_conifer.npz
            sample_id, lt, date ('YYYY-MM-DD'), pred_total (float64 [N]), profile (float32 [N, 25])
        <key>/done.json (written last; folders without it are reported, never used),
        <key>/verify.json, <key>/provenance.json (copied into run_info.json)
    sample files <samples_dir>/<sample_id>.npz (configs/ecosense.yaml, resolved as the
        evaluation CLI does): prediction_origin_world, prediction_size_m,
        sample_ground_z_world, lt, date, lt_easting, lt_northing. Read once, then cached.
    the DTM of configs/ecosense.yaml (dtm.path), sampled at each trap
    runs/summary/exp14_17/trap_groups/predictions_per_lt_date/<key>.csv: the paper's
        series, for the identity check; plot_gap.csv defines the 24 x 38 (trap, date) grid

Outputs (--out, default runs/summary/exp14_17/trap_groups_cone/)
----------------------------------------------------------------
    geometry/sample_geometry.csv          sample_id, lt, date, x, y, z0 (cache)
    geometry/trap_apex.csv                lt, z_trap: DTM at the trap (cache)
    geometry/geometry_meta.json           sources of the cache, trap coordinates
    cone_predictions/<variant>/<key>.csv  lt, date, model_LAI, n_samples: one row per
                                          (trap, date), 24 traps x 38 dates
    cone_predictions/<ALT>/<key>.csv      the Random Forest's other profile mode (below),
                                          same layout, for every processed model;
                                          <ALT> = cone20_cam1.0_rfraw (--rf-profile
                                          scaled) or cone20_cam1.0_rfscaled (raw)
    cone_predictions/cone_long.csv        model, lt, date, one column per variant (<ALT>
                                          after the seven), cylinder_profile_sum
    cone_predictions/identity_check.csv   per model: recomputed cylinder vs the paper's series
    cone_predictions/README.md            variants and estimator
    cone_predictions/run_info.json        settings, coverage and diagnostics per model
cone_long.csv, identity_check.csv and run_info.json are merged by model: a run with
--models replaces those models' rows and keeps the others (with their columns). For the
models it processes, a run removes their file from an <ALT> folder it does not write
(the other mode's, or both with --no-rf-alt), so no <ALT> file is left from older profiles.

Variants (half-angle, camera height above the DTM at the trap)
--------------------------------------------------------------
    cone20_cam1.0  20 deg, 1.0 m   main: the photo's 0-20 deg zenith range
    cone15_cam1.0  15 deg, 1.0 m   sensitivity, half-angle
    cone25_cam1.0  25 deg, 1.0 m
    cone30_cam1.0  30 deg, 1.0 m
    cone20_cam0.5  20 deg, 0.5 m   sensitivity, camera height
    cone20_cam1.5  20 deg, 1.5 m
    cylinder       the paper's estimate (mean of the 109 column totals), recomputed
    <ALT>          20 deg, 1.0 m   the Random Forest's other profile mode (--no-rf-alt: off)
        cone20_cam1.0_rfraw     with --rf-profile scaled (default): Random Forest raw
        cone20_cam1.0_rfscaled  with --rf-profile raw: Random Forest scaled
      The neural models have one profile: their <ALT> file is a byte-identical copy of
      cone20_cam1.0/<key>.csv, so Stage C scores <ALT> as a complete variant.

Estimator
---------
The estimator, cone_lai():
  - Columns. The column center is (x, y) = prediction_origin_world[:2] +
    prediction_size_m[:2] / 2, in trap-centered meters (x east, y north), and
    d = hypot(x, y).
  - Bins. Profile bin k (0 = lowest, 25 bins) spans [2k, 2k + 2) m above
    sample_ground_z_world (z0). Its center is zc = z0 + 2k + 1.
  - Apex. The apex is the camera, at DTM(trap) + camera height. Then dh = zc - apex.
  - A bin is inside the cone if dh > 0 and d <= dh * tan(half-angle). Its layer is
    floor(dh / 2).
  - Cone LAI = the sum over layers of the mean partial LAI of the inside bins of that
    layer.
  - Cylinder = the mean of pred_total over the trap-date's columns, which must be
    exactly 109.
Random Forest (--rf-profile): its total and profile forests are separate, so
sum(profile) != pred_total. With 'scaled' (default), each column's profile is multiplied
by pred_total / sum(profile) (all zeros where the sum is 0), so the cone redistributes the
paper's total. With 'raw', the profile forest is used as it is. The other mode is computed
in the same run for the main cone (same estimator, same geometry) and written to <ALT>, so
both can be scored before one is chosen. The neural models' profiles sum to pred_total by
construction and are used as they are.
The gap-fraction baseline has no vertical profile. It has no file here and keeps its
cylinder value in every variant: make_table_trap_groups.py reads it from its bundles.

Checks
------
  - Coverage. In normal mode every model must cover all 24 traps x 38 dates (912
    trap-dates), each with exactly 109 columns. A model that fails this is not written
    and the exit code is 1. --allow-partial only reports the coverage (tests, previews);
    it needs an explicit --out.
  - Identity. Per model, the recomputed cylinder is compared with the paper's series.
    A warning is printed above 0.01 LAI, or when a trap-date has no stored value.
  - Diagnostics. A 90 deg cone ~ the profile total, which catches a broken geometry
    (warning above 1 LAI). For each model, the profile totals are compared with
    pred_total.
  - Exit code. 0 when every wanted model was written complete. 1 when a model failed,
    or (normal mode) a wanted model has no done.json; the other models are still
    written. 2 for a usage error.

Runtime and resources (CPU only, no GPU)
----------------------------------------
  - Geometry. 99,408 sample files are read once, in --workers processes (default 16,
    one BLAS thread each).
    - Measured with 16 workers and a warm page cache: all 99,408 files
      in 4 s; other subsets read at 4,000-9,000 files/s, which would take 11-25 s.
      Expect a few minutes from a cold disk.
    - Later runs reuse the cache: 0 files read.
  - Cone. 1.7 s per model, measured (912 trap-dates x 7 cones, single-threaded), so
    under 1 min for the 14 models of tiers 1-3. The other-mode variant <ALT> adds one
    cone per trap-date for a Random Forest (+0.1-0.2 s; measured: 20.4 s instead of
    20.1 s for all 14 models) and nothing for a neural model.
  - Total. About 1 min for the first run with a warm page cache (one model end to end:
    9 s), a few minutes cold; under 1 min afterwards.
  - Memory. Under 1 GB in the main process (0.55 GB measured); while the geometry is
    read, the 16 workers add about 2.3 GB RSS for a few seconds. Disk: about 15 MB
    (7 MB of it the geometry cache).

Run from the repo root, with the project env
--------------------------------------------
    PY=python                             # the interpreter of the project env
    S=scripts/make_ecosense_cone_predictions.py

    $PY $S --dry-run                      # what would run, cache state, estimate
    $PY $S                                # every model folder with done.json
    $PY $S --models exp16 exp16d          # only these (rows of others are kept)
    $PY $S --rf-profile raw               # Random Forest raw; <ALT> = ..._rfscaled
    $PY $S --no-rf-alt                    # without the other-mode variant <ALT>
    nohup $PY $S > runs/ecosense_profiles/_logs/cone_predictions.log 2>&1 &

Next (Stage C), e.g. the main variant and the Random Forest's other profile mode:
    $PY scripts/make_table_trap_groups.py \\
        --pld-dir runs/summary/exp14_17/trap_groups_cone/cone_predictions/cone20_cam1.0 \\
        --out runs/summary/exp14_17/trap_groups_cone
    $PY scripts/make_table_trap_groups.py \\
        --pld-dir runs/summary/exp14_17/trap_groups_cone/cone_predictions/cone20_cam1.0_rfraw \\
        --out runs/summary/exp14_17/trap_groups_cone/sensitivity/cone20_cam1.0_rfraw
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_table_trap_groups as tg                                # noqa: E402

REPO = tg.REPO
PROFILES_ROOT = REPO / "runs" / "ecosense_profiles"
DEFAULT_OUT = REPO / "runs" / "summary" / "exp14_17" / "trap_groups_cone"
STORED_DIR = tg.DEFAULT_OUT / "predictions_per_lt_date"
PASSES = (("deciduous", "profiles_deciduous.npz"),
          ("mixed_conifer", "profiles_mixed_conifer.npz"))
NPZ_KEYS = ("sample_id", "lt", "date", "pred_total", "profile")
N_BINS, N_COLUMNS, N_TRAPS, N_DATES = 25, 109, 24, 38
# Cone variants: folder name -> (half-angle in degrees, camera height above the DTM in m).
CONES = {"cone20_cam1.0": (20.0, 1.0), "cone15_cam1.0": (15.0, 1.0),
         "cone25_cam1.0": (25.0, 1.0), "cone30_cam1.0": (30.0, 1.0),
         "cone20_cam0.5": (20.0, 0.5), "cone20_cam1.5": (20.0, 1.5)}
MAIN, CYLINDER = "cone20_cam1.0", "cylinder"
VARIANTS = (*CONES, CYLINDER)
# The Random Forest's other profile mode in the main cone (<ALT>), named after the mode it
# holds: --rf-profile -> folder. Neural models: a copy of the main variant.
OTHER_MODE = {"scaled": "raw", "raw": "scaled"}
RF_ALT = {mode: f"{MAIN}_rf{other}" for mode, other in OTHER_MODE.items()}
# cone_long.csv column order: the seven variants, any <ALT>, then the diagnostic.
LONG_COLS = ["model", "lt", "date", *VARIANTS, *RF_ALT.values(), "cylinder_profile_sum"]
CHECK_CONE = (90.0, 1.0)     # diagnostic only: a 90 deg cone ~ the profile total
WARN_DEV = 0.01              # LAI: identity check (recomputed cylinder vs paper)
WARN_CHECK_CONE = 1.0        # LAI: 90 deg cone vs profile total (gross geometry error)
GEO_COLS = ["sample_id", "lt", "date", "x", "y", "z0"]
CHUNK = 500                  # sample files per geometry task
ONE_THREAD = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
LEARNED = {m.key: m for m in tg.METHODS if m.kind in ("ckpt", "rf")}


class ModelError(Exception):
    """A problem with one model's profiles: the model is skipped, the others go on."""


def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def _say(msg: str = "") -> None:
    print(msg, flush=True)


def _rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(REPO))
    except ValueError:
        return str(p)


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    """Lossless (shortest round-trip floats), atomic."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _read_csv(path: Path, **kw) -> pd.DataFrame:
    """Exact float parsing: pandas' default parser is not round-trip exact."""
    return pd.read_csv(path, float_precision="round_trip", **kw)


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:                                            # pragma: no cover
        return "unknown"


# --------------------------------------------------------------------------- #
# the estimator                                                               #
# --------------------------------------------------------------------------- #
def cone_lai(prof: np.ndarray, x: np.ndarray, y: np.ndarray, z0: np.ndarray,
             z_trap: float, half_angle: float, cam_h: float) -> float:
    """Sum over 2 m layers above the camera of the mean partial LAI inside the cone.

    prof [n, 25] partial LAI per column and bin; x, y column centers (m,
    trap-centered); z0 sample_ground_z_world per column; z_trap the DTM at the trap.
    """
    d = np.hypot(x, y)[:, None]
    zc = z0[:, None] + 2.0 * np.arange(prof.shape[1])[None, :] + 1.0
    dh = zc - (z_trap + cam_h)
    inside = (dh > 0) & (d <= dh * np.tan(np.radians(half_angle)))
    layer = np.floor(dh / 2.0).astype(int)
    total = 0.0
    for j in np.unique(layer[inside]):
        sel = inside & (layer == j)
        total += float(prof[sel].mean())
    return total


# --------------------------------------------------------------------------- #
# discovery and loading                                                       #
# --------------------------------------------------------------------------- #
def _state(root: Path, key: str) -> str:
    d = root / key
    if (d / "done.json").is_file():
        return "done"
    if (root / f".{key}.part").exists() or (root / f"{key}.part").exists():
        return "unfinished (.part)"
    if d.exists():
        return "no done.json"
    return "missing"


def discover(root: Path, models: list[str] | None, tiers: set[int]):
    """(models to process, {model: state} of the wanted ones that are not done, all states)."""
    states = {k: _state(root, k) for k in LEARNED}
    if models:
        wanted = list(dict.fromkeys(models))
    else:
        wanted = [k for k, m in LEARNED.items() if states[k] == "done" or m.tier in tiers]
    todo = [k for k in wanted if states[k] == "done"]
    missing = {k: states[k] for k in wanted if states[k] != "done"}
    return todo, missing, states


def _npz(path: Path, keys) -> dict:
    if not path.is_file():
        raise ModelError(f"{path} is missing")
    try:
        with np.load(path, allow_pickle=False) as z:
            absent = [k for k in keys if k not in z.files]
            if absent:
                raise ModelError(f"{path} lacks {absent} (has {sorted(z.files)})")
            return {k: z[k] for k in keys}
    except ValueError as exc:
        if "allow_pickle" not in str(exc):
            raise
    # Object (not '<U') string arrays: our own Stage A output, so loading them is safe.
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in keys}


def _strings(a) -> np.ndarray:
    return np.asarray(a).astype(str)


def _dates(a) -> np.ndarray:
    return np.array([s[:10] for s in _strings(a)], dtype=str)


def load_index(d: Path) -> pd.DataFrame:
    """sample_id, lt, date of both profile files (cheap: the profiles are not read)."""
    frames = []
    for grp, fname in PASSES:
        a = _npz(d / fname, ("sample_id", "lt", "date"))
        frames.append(pd.DataFrame({"sample_id": _strings(a["sample_id"]),
                                    "lt": _strings(a["lt"]), "date": _dates(a["date"])}))
    return pd.concat(frames, ignore_index=True)


def precheck(idx: pd.DataFrame, grid: pd.DataFrame | None, partial: bool) -> dict:
    """Exactly 109 columns per trap-date; in normal mode all 24 traps x 38 dates."""
    if idx.empty:
        raise ModelError("the profile files hold no samples")
    if idx["sample_id"].duplicated().any():
        raise ModelError("duplicate sample_id across or within the two profile files")
    n = idx.groupby(["lt", "date"]).size()
    bad = n[n != N_COLUMNS]
    if len(bad):
        lst = [f"{a} {b}: {c}" for (a, b), c in bad.items()]
        raise ModelError(f"{len(bad)} trap-date(s) without exactly {N_COLUMNS} columns: "
                         f"{', '.join(lst[:8])}{' ...' if len(lst) > 8 else ''}")
    cov = _coverage(n.reset_index()[["lt", "date"]], grid)
    if not partial and not cov.get("complete"):
        by = cov.get("missing_by_trap", {})
        whole = [t for t, c in by.items() if c == N_DATES]
        some = [f"{t} ({c})" for t, c in by.items() if c != N_DATES]
        raise ModelError(
            f"INCOMPLETE: {cov['n_trap_dates']} of {cov.get('n_expected', '?')} trap-dates "
            f"({cov['n_traps']} traps x {cov['n_dates']} dates); "
            f"traps missing entirely ({len(whole)}): {' '.join(whole) or '-'}; "
            f"traps missing some dates: {' '.join(some) or '-'}"
            f"{'; not in the paper grid: ' + ', '.join(cov['extra']) if cov.get('extra') else ''}")
    return cov


def load_profiles(d: Path, groups: dict) -> dict:
    """Both passes of one model, validated and sorted by (lt, date, sample_id)."""
    parts = []
    for grp, fname in PASSES:
        a = _npz(d / fname, NPZ_KEYS)
        sid, lt, date = _strings(a["sample_id"]), _strings(a["lt"]), _dates(a["date"])
        pt = np.asarray(a["pred_total"], dtype=np.float64)
        prof = np.asarray(a["profile"])
        n = len(sid)
        if not (len(lt) == len(date) == len(pt) == n and prof.shape == (n, N_BINS)
                and np.issubdtype(prof.dtype, np.floating)):
            raise ModelError(f"{fname}: inconsistent arrays (sample_id {sid.shape}, lt "
                             f"{lt.shape}, date {date.shape}, pred_total {pt.shape}, profile "
                             f"{prof.shape} {prof.dtype}); expected profile [N, {N_BINS}]")
        outside = sorted(set(lt) - set(groups[grp]))
        if outside:
            raise ModelError(f"{fname} holds traps outside the {grp} group: {outside}")
        prefix = np.char.add(np.char.add(lt, "_"), np.char.add(date, "__c"))
        if n and not np.char.startswith(sid, prefix).all():
            i = int(np.flatnonzero(~np.char.startswith(sid, prefix))[0])
            raise ModelError(f"{fname}: sample_id {sid[i]} does not match lt {lt[i]}, "
                             f"date {date[i]}")
        if not (np.isfinite(pt).all() and np.isfinite(prof).all()):
            raise ModelError(f"{fname}: non-finite pred_total or profile values")
        parts.append((sid, lt, date, pt, prof))
    sid, lt, date, pt = (np.concatenate([p[i] for p in parts]) for i in range(4))
    prof = np.concatenate([p[4] for p in parts])
    if not len(sid):
        raise ModelError("the profile files hold no samples")
    if len(np.unique(sid)) != len(sid):
        raise ModelError("duplicate sample_id across or within the two profile files")
    order = np.lexsort((sid, date, lt))
    return {"sample_id": sid[order], "lt": lt[order], "date": date[order],
            "pred_total": pt[order], "profile": prof[order]}


def _find(obj, key: str) -> list:
    """Every value stored under `key` anywhere in a JSON object."""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            out += [v] if k == key else _find(v, key)
    elif isinstance(obj, list):
        for v in obj:
            out += _find(v, key)
    return out


def _json(path: Path):
    try:
        return json.loads(path.read_text()) if path.is_file() else None
    except (OSError, ValueError) as exc:
        return {"_unreadable": str(exc)}


# --------------------------------------------------------------------------- #
# geometry (sample files -> cache)                                            #
# --------------------------------------------------------------------------- #
def _read_chunk(task: tuple[str, list[str]]) -> list[tuple]:
    """Geometry of some sample files (runs in a worker process)."""
    samples_dir, ids = task
    rows = []
    for sid in ids:
        with np.load(os.path.join(samples_dir, f"{sid}.npz"), allow_pickle=False) as d:
            o, s = d["prediction_origin_world"], d["prediction_size_m"]
            rows.append((sid, str(d["sample_id"]), str(d["lt"]), str(d["date"]),
                         float(o[0] + s[0] / 2), float(o[1] + s[1] / 2),
                         float(d["sample_ground_z_world"]), float(d["lt_easting"]),
                         float(d["lt_northing"]), float(s[0]), float(s[1])))
    return rows


def read_geometry(ids: list[str], samples_dir: Path, workers: int) -> pd.DataFrame:
    tasks = [(str(samples_dir), ids[i:i + CHUNK]) for i in range(0, len(ids), CHUNK)]
    t0, rows, done, step = time.time(), [], 0, max(1, len(tasks) // 10)
    workers = max(1, min(workers, len(tasks)))
    _say(f"[{_now()}] reading the geometry of {len(ids)} sample files from {samples_dir} "
         f"({workers} worker{'s' if workers > 1 else ''})")
    pool = None
    # Workers only unpack small arrays: one BLAS/OpenMP thread each (inherited at spawn).
    saved = {k: os.environ.get(k) for k in ONE_THREAD}
    try:
        if workers > 1:
            # spawn, not fork: this process already runs a BLAS thread pool
            os.environ.update(ONE_THREAD)
            pool = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"))
            results = pool.map(_read_chunk, tasks)
        else:
            results = map(_read_chunk, tasks)
        for i, r in enumerate(results, 1):
            rows += r
            done += len(r)
            if i % step == 0 or i == len(tasks):
                _say(f"  {done}/{len(ids)} files, {time.time() - t0:.0f} s")
    except FileNotFoundError as exc:
        raise SystemExit(f"sample file missing: {exc.filename}") from None
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    g = pd.DataFrame(rows, columns=["sample_id", "file_sample_id", "lt", "date", "x", "y",
                                    "z0", "e", "n", "size_x", "size_y"])
    bad = g[g["sample_id"] != g["file_sample_id"]]
    if len(bad):
        raise SystemExit(f"{len(bad)} sample files hold another sample_id, e.g. "
                         f"{bad['sample_id'].iloc[0]} -> {bad['file_sample_id'].iloc[0]}")
    if not (np.allclose(g["size_x"], 2.0) and np.allclose(g["size_y"], 2.0)):
        raise SystemExit("prediction_size_m is not 2 m x 2 m in every sample")
    if not np.isfinite(g[["x", "y", "z0", "e", "n"]].to_numpy()).all():
        raise SystemExit("non-finite geometry in the sample files")
    return g


def _trap_coords(g: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Trap position (EPSG:25832) per trap; must be the same in every sample of the trap."""
    out = {}
    for lt, s in g.groupby("lt"):
        spread = max(np.ptp(s["e"].to_numpy()), np.ptp(s["n"].to_numpy()))
        if spread > 0.01:
            raise SystemExit(f"{lt}: lt_easting/lt_northing differ by {spread:.3f} m between "
                             f"its sample files")
        out[str(lt)] = (float(s["e"].iloc[0]), float(s["n"].iloc[0]))
    return out


def trap_apex(coords: dict[str, tuple[float, float]], cfg: dict) -> dict[str, float]:
    """DTM elevation at each trap (nearest neighbor)."""
    from dl_lidar_lai.validation.dtm import load_dtm_from_cfg, transform_xy

    dtm, dcrs = load_dtm_from_cfg(cfg)
    traps = sorted(coords)
    cubes_crs = (cfg.get("ecosense") or {}).get("cubes_crs", "EPSG:25832")
    xs, ys = transform_xy(np.array([coords[t][0] for t in traps]),
                          np.array([coords[t][1] for t in traps]), cubes_crs, dcrs)
    z = dtm.sample(np.asarray(xs), np.asarray(ys))
    if np.isnan(z).any():
        raise SystemExit(f"the DTM has no value at {[t for t, v in zip(traps, z) if np.isnan(v)]}")
    return {t: float(v) for t, v in zip(traps, z)}


def geometry(ids: np.ndarray, geo_dir: Path, samples_dir: Path, cfg: dict, workers: int,
             rebuild: bool) -> tuple[pd.DataFrame, dict[str, float], dict]:
    """Sample geometry and trap apex for `ids`: from the cache, reading only what is missing."""
    from dl_lidar_lai.validation.dtm import dtm_config

    geo_f, apex_f, meta_f = (geo_dir / "sample_geometry.csv", geo_dir / "trap_apex.csv",
                             geo_dir / "geometry_meta.json")
    dtm_path = str(dtm_config(cfg).get("path"))
    meta = (_json(meta_f) or {}) if not rebuild else {}
    geo, apex = pd.DataFrame(columns=GEO_COLS), {}
    if not rebuild and geo_f.is_file():
        if meta.get("samples_dir") not in (None, str(samples_dir)):
            _say(f"geometry cache was read from {meta['samples_dir']}, not {samples_dir}: "
                 f"rebuilding it")
            meta = {}
        else:
            geo = _read_csv(geo_f, dtype={"sample_id": str, "lt": str, "date": str})[GEO_COLS]
            if geo["sample_id"].duplicated().any():
                raise SystemExit(f"{geo_f} lists a sample twice; run with --rebuild-geometry")
            if apex_f.is_file() and meta.get("dtm_path") == dtm_path:
                a = _read_csv(apex_f, dtype={"lt": str})
                apex = dict(zip(a["lt"], a["z_trap"].astype(float)))
    elif rebuild:
        _say("--rebuild-geometry: reading every sample file again")
    coords = {k: tuple(v) for k, v in (meta.get("trap_coords") or {}).items()}

    have = set(geo["sample_id"])
    need = [s for s in ids if s not in have]
    changed = False
    if need:
        fresh = read_geometry(need, samples_dir, workers)
        coords.update(_trap_coords(fresh))
        geo = pd.concat([geo, fresh[GEO_COLS]], ignore_index=True) if len(geo) else fresh[GEO_COLS]
        changed = True
    else:
        _say(f"geometry: all {len(ids)} samples from the cache {_rel(geo_f)}")
    wanted = geo.set_index("sample_id").loc[list(ids)]
    traps = sorted(set(wanted["lt"]))
    no_apex = [t for t in traps if t not in apex]
    if no_apex:
        no_coords = [t for t in no_apex if t not in coords]
        if no_coords:               # cached geometry without the trap coordinates
            first = wanted.reset_index().groupby("lt")["sample_id"].first()
            coords.update(_trap_coords(read_geometry([first[t] for t in no_coords],
                                                     samples_dir, 1)))
        apex.update(trap_apex({t: coords[t] for t in no_apex}, cfg))
        _say(f"trap apex: DTM sampled at {len(no_apex)} trap(s)")
        changed = True
    if changed:
        geo = geo.sort_values(["lt", "date", "sample_id"]).reset_index(drop=True)
        _write_csv(geo, geo_f)
        _write_csv(pd.DataFrame({"lt": sorted(apex), "z_trap": [apex[t] for t in sorted(apex)]}),
                   apex_f)
        meta = {"script": "scripts/make_ecosense_cone_predictions.py", "updated": _now(),
                "samples_dir": str(samples_dir), "dtm_path": dtm_path,
                "cubes_crs": (cfg.get("ecosense") or {}).get("cubes_crs", "EPSG:25832"),
                "n_samples": int(len(geo)), "n_traps": int(geo["lt"].nunique()),
                "x_y": "column centre = prediction_origin_world[:2] + prediction_size_m[:2] / 2, "
                       "metres, trap-centred, x east, y north",
                "z0": "sample_ground_z_world (bin k spans [2k, 2k + 2) m above it)",
                "z_trap": "DTM (nearest neighbour) at lt_easting, lt_northing",
                "trap_coords": {t: list(coords[t]) for t in sorted(coords)}}
        _write_text(meta_f, json.dumps(meta, indent=2))
        _say(f"geometry cache: {len(geo)} samples, {len(apex)} traps -> {_rel(geo_dir)}")
    return wanted, apex, meta


# --------------------------------------------------------------------------- #
# per model                                                                   #
# --------------------------------------------------------------------------- #
def expected_grid(stored_dir: Path, groups: dict) -> pd.DataFrame | None:
    """The paper's (trap, date) grid: the gap-fraction baseline's 24 x 38 pairs."""
    f = stored_dir / "plot_gap.csv"
    if not f.is_file():
        return None
    g = pd.read_csv(f, usecols=["lt", "date"], dtype=str)
    if (sorted(g["lt"].unique()) != sorted(groups["all"]) or g["date"].nunique() != N_DATES
            or len(g) != N_TRAPS * N_DATES or g.duplicated().any()):
        raise SystemExit(f"{f}: expected the {N_TRAPS} traps x {N_DATES} dates of the paper, "
                         f"found {g['lt'].nunique()} traps x {g['date'].nunique()} dates "
                         f"({len(g)} rows)")
    return g


def _coverage(res: pd.DataFrame, grid: pd.DataFrame | None) -> dict:
    have = set(zip(res["lt"], res["date"]))
    info = {"n_trap_dates": len(have), "n_traps": int(res["lt"].nunique()),
            "n_dates": int(res["date"].nunique()), "columns_per_trap_date": N_COLUMNS}
    if grid is None:
        info.update(complete=None, note="no reference grid (plot_gap.csv) to compare with")
        return info
    want = set(zip(grid["lt"], grid["date"]))
    miss, extra = sorted(want - have), sorted(have - want)
    info.update(n_expected=len(want), n_missing=len(miss), n_extra=len(extra),
                complete=not miss and not extra)
    if miss:
        by = pd.DataFrame(miss, columns=["lt", "date"]).groupby("lt")["date"].count()
        info["missing_by_trap"] = {k: int(v) for k, v in by.items()}
    if extra:
        info["extra"] = [f"{a} {b}" for a, b in extra[:20]]
    return info


def _scaled(raw: np.ndarray, pt: np.ndarray, psum: np.ndarray) -> tuple[np.ndarray, dict]:
    """Random Forest 'scaled': each column's profile x pred_total / sum(profile), zeros
    where the sum is 0; and what that loses."""
    ok = psum > 0
    f = np.divide(pt, psum, out=np.zeros_like(pt), where=ok)
    return raw.astype(np.float64) * f[:, None], {
        "rf_zero_profile_columns": int((~ok).sum()),
        "rf_zero_profile_lost_lai_sum": float(pt[~ok].sum())}


def cone_model(key: str, d: Path, groups: dict, geo: pd.DataFrame, apex: dict,
               rf_profile: str, alt: str | None = None):
    """Per (trap, date): cylinder, profile sum and every cone variant of one model; with
    `alt` (an RF_ALT folder name) also the main cone with the Random Forest's other
    profile mode (the main cone's values for a neural model)."""
    m = LEARNED[key]
    a = load_profiles(d, groups)
    sid, lt, date, pt = a["sample_id"], a["lt"], a["date"], a["pred_total"]
    raw = a["profile"]
    psum = raw.astype(np.float64).sum(axis=1)
    info = {"kind": m.kind, "label": m.label, "tier": m.tier, "n_samples": int(len(sid)),
            "profile_dtype": str(raw.dtype),
            "profile_sum_minus_pred_total": {"max_abs": float(np.abs(psum - pt).max()),
                                             "mean": float((psum - pt).mean())}}
    if m.kind == "rf" and rf_profile == "scaled":
        prof, lost = _scaled(raw, pt, psum)
        info["rf_profile"] = "scaled"
        info.update(lost)
    else:
        prof = raw
        if m.kind == "rf":
            info["rf_profile"] = "raw"
    # <ALT>: the same estimator and geometry as the main cone, on the other mode's profile
    alt_prof, alt_info = None, None
    if alt and m.kind == "rf":
        other = OTHER_MODE[rf_profile]
        alt_info = {"variant": alt, "rf_profile": other}
        if other == "scaled":
            alt_prof, lost = _scaled(raw, pt, psum)
            alt_info.update(lost)
        else:
            alt_prof = raw
    elif alt:
        alt_info = {"variant": alt, "values": f"copy of {MAIN} (one profile)"}
    gi = geo.index.get_indexer(sid)
    if (gi < 0).any():
        raise ModelError(f"{int((gi < 0).sum())} samples without geometry")
    if not ((geo["lt"].to_numpy()[gi] == lt).all() and (geo["date"].to_numpy()[gi] == date).all()):
        raise ModelError("lt/date of the profiles differ from the sample files")
    x, y, z0 = (geo[c].to_numpy(dtype=np.float64)[gi] for c in ("x", "y", "z0"))
    if np.hypot(x, y).max() > 15.0:
        raise ModelError(f"column centres up to {np.hypot(x, y).max():.1f} m from the trap: "
                         f"prediction_origin_world is not trap-centred")

    change = (lt[1:] != lt[:-1]) | (date[1:] != date[:-1])
    starts = np.r_[0, np.flatnonzero(change) + 1]
    stops = np.r_[starts[1:], len(sid)]
    counts = stops - starts
    if (counts != N_COLUMNS).any():
        bad = [f"{lt[s]} {date[s]}: {c}" for s, c in zip(starts, counts) if c != N_COLUMNS]
        raise ModelError(f"{len(bad)} trap-date(s) without exactly {N_COLUMNS} columns: "
                         f"{', '.join(bad[:8])}{' ...' if len(bad) > 8 else ''}")
    rows, check = [], []
    for s, e in zip(starts, stops):
        p, xs, ys, zs, zt = prof[s:e], x[s:e], y[s:e], z0[s:e], apex[lt[s]]
        r = {"model": key, "lt": lt[s], "date": date[s], "n_samples": int(e - s)}
        for v, (ang, cam) in CONES.items():
            r[v] = cone_lai(p, xs, ys, zs, zt, ang, cam)
        r[CYLINDER] = float(pt[s:e].mean())
        if alt:
            r[alt] = r[MAIN] if alt_prof is None else \
                cone_lai(alt_prof[s:e], xs, ys, zs, zt, *CONES[MAIN])
        r["cylinder_profile_sum"] = float(p.astype(np.float64).sum(axis=1).mean())
        rows.append(r)
        check.append(cone_lai(p, xs, ys, zs, zt, *CHECK_CONE) - r["cylinder_profile_sum"])
    res = pd.DataFrame(rows)
    check = np.asarray(check)
    info["cone90_minus_profile_sum"] = {"max_abs": float(np.abs(check).max()),
                                        "mean": float(check.mean())}
    if alt_info is not None:
        dev = res[alt] - res[MAIN]
        alt_info["minus_main"] = {"max_abs": float(dev.abs().max()), "mean": float(dev.mean())}
        info["alt_variant"] = alt_info
    return res, info


def identity(key: str, res: pd.DataFrame, stored_dir: Path) -> dict:
    f = stored_dir / f"{key}.csv"
    row = {"model": key, "n_trap_dates_compared": 0, "max_abs_dev": np.nan,
           "mean_abs_dev": np.nan, "worst_lt": "", "worst_date": "", "n_only_recomputed": 0,
           "n_only_stored": 0, f"exceeds_{WARN_DEV}": False, "stored_file": _rel(f)}
    if not f.is_file():
        row["stored_file"] += " (missing)"
        row["n_only_recomputed"] = len(res)
        return row
    st = _read_csv(f, dtype={"lt": str, "date": str})[["lt", "date", "model_LAI"]]
    j = res[["lt", "date", CYLINDER]].merge(st, on=["lt", "date"], how="outer", indicator=True)
    both = j[j["_merge"] == "both"]
    dev = (both[CYLINDER] - both["model_LAI"]).abs()
    row.update(n_trap_dates_compared=int(len(both)),
               n_only_recomputed=int((j["_merge"] == "left_only").sum()),
               n_only_stored=int((j["_merge"] == "right_only").sum()))
    if len(both):
        w = both.loc[dev.idxmax()]
        row.update(max_abs_dev=float(dev.max()), mean_abs_dev=float(dev.mean()),
                   worst_lt=w["lt"], worst_date=w["date"])
        row[f"exceeds_{WARN_DEV}"] = bool(dev.max() > WARN_DEV)
    return row


# --------------------------------------------------------------------------- #
# writers                                                                     #
# --------------------------------------------------------------------------- #
def write_model(res: pd.DataFrame, key: str, cdir: Path, variants=VARIANTS) -> None:
    for v in variants:
        df = res[["lt", "date", v, "n_samples"]].rename(columns={v: "model_LAI"})
        _write_csv(df.sort_values(["lt", "date"]).reset_index(drop=True), cdir / v / f"{key}.csv")


def merge_write(path: Path, new: pd.DataFrame, sort: list[str],
                columns: list[str] | None = None) -> pd.DataFrame:
    """Replace the rows of the models in `new`, keep the others (and their columns, e.g.
    an <ALT> column this run does not write: empty in its rows). `columns` orders them."""
    if path.is_file():
        old = _read_csv(path, dtype={"model": str, "lt": str, "date": str})
        old = old[~old["model"].isin(set(new["model"]))]
        if len(old):
            keep = [c for c in new.columns if c in old.columns]
            new = pd.concat([old[keep + [c for c in old.columns if c not in keep]], new],
                            ignore_index=True)
    if columns:
        new = new[[c for c in columns if c in new.columns]
                  + [c for c in new.columns if c not in columns]]
    order = {k: i for i, k in enumerate(LEARNED)}
    new = new.sort_values(sort, key=lambda c: c.map(order) if c.name == "model" else c)
    _write_csv(new.reset_index(drop=True), path)
    return new


README = """# ECOSENSE predictions inside the DHP view cone

Written by `scripts/make_ecosense_cone_predictions.py` (Stage B of the cone experiment)
from the per-sample vertical profiles in `runs/ecosense_profiles/` (Stage A).

Each variant folder holds one file per learned model, `<key>.csv`, with the columns
`lt, date, model_LAI, n_samples`. There is one row per litter trap and LiDAR date
(24 traps x 38 dates). `n_samples` is the number of prediction columns: the 109
columns of 2 m x 2 m in the 10.9 m canopy cylinder. The layout follows
`runs/summary/exp14_17/trap_groups/predictions_per_lt_date/`, so the variants are scored
with `scripts/make_table_trap_groups.py --pld-dir cone_predictions/<variant>`.

## Variants

| folder | evaluation | role |
|---|---|---|
| `cone20_cam1.0` | 20° view cone, camera 1.0 m above the DTM at the trap | main: the photo's 0–20° zenith range of HDHP-LAI |
| `cone15_cam1.0` | 15° cone, camera 1.0 m | sensitivity: half-angle |
| `cone25_cam1.0` | 25° cone, camera 1.0 m | sensitivity: half-angle |
| `cone30_cam1.0` | 30° cone, camera 1.0 m | sensitivity: half-angle |
| `cone20_cam0.5` | 20° cone, camera 0.5 m | sensitivity: camera height |
| `cone20_cam1.5` | 20° cone, camera 1.5 m | sensitivity: camera height |
| `cylinder` | mean of the 109 column totals (the paper's), recomputed from the profiles | identity check |
| `cone20_cam1.0_rfraw` | as `cone20_cam1.0`, Random Forest with its raw profile; written with `--rf-profile scaled` (default) | the Random Forest's other profile mode |
| `cone20_cam1.0_rfscaled` | as `cone20_cam1.0`, Random Forest with its scaled profile; written with `--rf-profile raw` | the Random Forest's other profile mode |

## Estimator

The estimator is `cone_lai()` of `scripts/make_ecosense_cone_predictions.py`.

- **Column.** Its centre is (x, y) = `prediction_origin_world[:2]` + 1 m, in
  trap-centred metres (x east, y north). d = hypot(x, y) is the distance from the trap.
- **Bins.** Profile bin k (0 = lowest, 25 bins) spans [2k, 2k + 2) m above the sample's
  `sample_ground_z_world` (z0). Its centre is zc = z0 + 2k + 1.
- **Apex.** The camera, at the DTM elevation at the trap plus the camera height. The
  height of a bin centre above the camera is dh = zc − apex.
- **Inside.** A bin is inside the cone if dh > 0 and d ≤ dh · tan(half-angle). Its layer
  is floor(dh / 2 m).
- **Cone LAI.** The sum over layers of the mean partial LAI of the inside bins of that
  layer. This is the LAI of a horizontally uniform canopy with the cone's mean leaf
  area density at every height.
- **Limits.**
  - Only the cylinder's columns exist. About 30 m above the camera, the 20° cone becomes
    wider than the cylinder.
  - Bins below the camera never count. A 90° cone is therefore close to, but not equal
    to, the profile total.
  - The absolute cone levels depend on the estimator. The leaf-off/leaf-on ratios are
    robust across estimators, the levels are not.
  - The camera height is not documented; the 0.5 m and 1.5 m variants bracket the
    assumed 1.0 m.

## Model types

- **Neural models.** The profile sums to `pred_total` by construction and is used as it
  is.
- **Random Forest** (`exp16b`, `exp17b`, `exp14b`, `exp15b`). The total and profile
  forests are separate, so the profile does not sum to `pred_total`.
  - `--rf-profile scaled` (default): each column's profile is multiplied by
    `pred_total / sum(profile)`. A column whose profile sums to 0 becomes zeros. The cone
    thus redistributes the paper's total.
  - `--rf-profile raw`: the profile forest is used as it is.
  - `run_info.json` records the mode of each model.
  - **The other mode.** The same run also evaluates the main cone (20°, camera 1.0 m,
    same estimator and geometry) with the other mode: `cone20_cam1.0_rfraw/` with
    `scaled`, `cone20_cam1.0_rfscaled/` with `raw`. Both can then be scored (Stage C)
    and compared before one is chosen. The neural models have one profile; their files
    there are byte-identical copies of `cone20_cam1.0/`, so the folder is a complete
    variant. `--no-rf-alt` switches it off.
  - A run removes the files of the models it processes from the other-mode folder it
    does not write (both with `--no-rf-alt`), so none is left from older profiles.
- **Gap-fraction baseline.** It has no vertical profile and no file here, and keeps its
  cylinder value in every variant: `make_table_trap_groups.py` reads it from its bundles.

## Other files

- `cone_long.csv`: model, lt, date, one column per variant (the other-mode variant after
  `cylinder`; empty for a model without it), and `cylinder_profile_sum`, the mean over
  the columns of the profile the main cones use (for the Random Forest, the scaled or raw
  profile of `--rf-profile`).
- `identity_check.csv`: per model, the recomputed cylinder against the paper's series
  `runs/summary/exp14_17/trap_groups/predictions_per_lt_date/<key>.csv`. Above 0.01
  LAI, the profiles do not reproduce the paper's predictions.
- `run_info.json`: settings, coverage, Stage A's verify.json, and per-model diagnostics.
  These are the profile-sum vs `pred_total` comparison, the 90° cone vs profile
  total, and the other-mode variant (`alt_variant`: mode, difference to the main cone).
- `../geometry/`: the cached column geometry (`sample_geometry.csv`: x, y, z0 per
  sample) and the camera apex (`trap_apex.csv`: DTM at each trap).
"""


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profiles-root", default=str(PROFILES_ROOT),
                    help="Stage A output: <key>/profiles_{deciduous,mixed_conifer}.npz, done.json")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--models", nargs="+", default=None, metavar="KEY",
                    help="only these models (default: every model folder with done.json)")
    ap.add_argument("--tiers", nargs="+", type=int, default=[1, 2, 3],
                    help="tiers expected without --models; a missing one is reported "
                         "(default 1 2 3, the paper's 14 learned models)")
    ap.add_argument("--rf-profile", choices=["scaled", "raw"], default="scaled",
                    help="Random Forest profiles: scaled to pred_total per column "
                         "(default) or as predicted")
    ap.add_argument("--no-rf-alt", action="store_true",
                    help="do not write the Random Forest's other profile mode "
                         f"({RF_ALT['scaled']}/ with scaled, {RF_ALT['raw']}/ with raw)")
    ap.add_argument("--workers", type=int, default=16,
                    help="processes reading the sample files (geometry), default 16")
    ap.add_argument("--rebuild-geometry", action="store_true",
                    help="read every sample file again instead of using the cache")
    ap.add_argument("--samples-dir", default=None,
                    help="sample files (default: resolved from configs/ecosense.yaml)")
    ap.add_argument("--stored-dir", default=str(STORED_DIR),
                    help="the paper's per-(trap, date) series for the identity check")
    ap.add_argument("--allow-partial", action="store_true",
                    help="accept models that cover only some traps or dates (tests, "
                         "previews): coverage is reported, not enforced; needs --out")
    ap.add_argument("--dry-run", action="store_true",
                    help="list what would run and the geometry cache state; write nothing")
    args = ap.parse_args()

    from dl_lidar_lai.cli.ecosense_evaluate import _resolve_samples_dir
    from dl_lidar_lai.utils.config import load_config

    t_start = time.time()
    root, out, stored_dir = Path(args.profiles_root), Path(args.out), Path(args.stored_dir)
    unknown = [k for k in (args.models or []) if k not in LEARNED]
    if unknown:
        ap.error(f"unknown or non-learned model key(s) {unknown}; known: {list(LEARNED)}")
    if args.workers < 1:
        ap.error("--workers must be at least 1")
    if args.allow_partial and out.resolve() == DEFAULT_OUT.resolve():
        ap.error(f"--allow-partial writes incomplete series; give an --out other than "
                 f"{_rel(DEFAULT_OUT)}")
    cfg = load_config(str(tg.ECOSENSE_CFG))
    groups = tg.trap_groups(cfg)
    samples_dir = Path(args.samples_dir) if args.samples_dir else _resolve_samples_dir(cfg)[0]
    if not samples_dir.is_dir():
        raise SystemExit(f"samples directory not found: {samples_dir}")
    cdir, geo_dir = out / "cone_predictions", out / "geometry"
    # <ALT>: the Random Forest's other profile mode in the main cone (None: switched off)
    alt = None if args.no_rf_alt else RF_ALT[args.rf_profile]
    written = (*VARIANTS, alt) if alt else VARIANTS

    todo, missing, states = discover(root, args.models, set(args.tiers))
    _say(f"profiles root: {root}")
    _say(f"{'tier':>4} {'key':8s} {'kind':5s} {'state':20s} label")
    for k, m in LEARNED.items():
        if args.models and k not in args.models:
            continue
        if not args.models and states[k] == "missing" and m.tier not in args.tiers:
            continue
        _say(f"{m.tier:>4} {k:8s} {m.kind:5s} {states[k]:20s} {m.label}")
    others = sorted(p.name for p in root.iterdir() if p.is_dir() and p.name not in LEARNED
                    and not p.name.startswith(("_", "."))) if root.is_dir() else []
    if others:
        _say(f"ignored (not a learned model of the registry): {' '.join(others)}")
    if missing:
        _say(f"NOT AVAILABLE ({len(missing)}): "
             + ", ".join(f"{k} [{s}]" for k, s in missing.items()))
    if not todo:
        _say(f"no finished model folder (done.json) to process in {root}")
        return 1

    grid = expected_grid(stored_dir, groups)
    if grid is None and not args.allow_partial:
        raise SystemExit(f"{stored_dir / 'plot_gap.csv'} is missing: cannot check that every "
                         f"model covers the paper's {N_TRAPS} traps x {N_DATES} dates")
    # Coverage first (cheap), so an incomplete model fails before any sample file is read.
    ids_by_model, covs, failed = {}, {}, {}
    for k in todo:
        try:
            idx = load_index(root / k)
            covs[k] = precheck(idx, grid, args.allow_partial)
            ids_by_model[k] = idx["sample_id"].to_numpy(dtype=str)
        except ModelError as exc:
            failed[k] = str(exc)
            _say(f"FAILED  {k:8s} {exc}")
    all_ids = np.unique(np.concatenate(list(ids_by_model.values()))) if ids_by_model \
        else np.array([], dtype=str)

    if args.dry_run:
        cached = 0
        if (geo_dir / "sample_geometry.csv").is_file() and not args.rebuild_geometry:
            cached = int(pd.read_csv(geo_dir / "sample_geometry.csv", usecols=["sample_id"])
                         ["sample_id"].isin(set(all_ids)).sum())
        n_read = len(all_ids) - cached
        _say(f"\nwould process {len(ids_by_model)} model(s): {' '.join(ids_by_model)}")
        for k, c in covs.items():
            _say(f"  {k:8s} {c['n_traps']} traps x {c['n_dates']} dates = {c['n_trap_dates']} "
                 f"trap-dates x {N_COLUMNS} columns"
                 f"{'' if c.get('complete') else ' (PARTIAL)'}")
        rate = 4000 * min(args.workers, 16) / 16        # files/s, measured
        _say(f"samples: {len(all_ids)} distinct; geometry cache {_rel(geo_dir)}: {cached} "
             f"cached, {n_read} to read from {samples_dir} with {args.workers} workers "
             f"(~{n_read / rate:.0f} s with a warm page cache, a few min cold)")
        _say(f"cone computation: ~2 s per model -> ~{2 * len(ids_by_model)} s; Random Forest "
             f"profiles: {args.rf_profile}; output {_rel(out)}")
        _say(f"the Random Forest's other profile mode: "
             + (f"{OTHER_MODE[args.rf_profile]} -> {_rel(cdir / alt)}/ (neural models: a "
                f"copy of {MAIN})" if alt else "not written (--no-rf-alt)"))
        stale = [cdir / a / f"{k}.csv" for k in ids_by_model for a in RF_ALT.values()
                 if a != alt and (cdir / a / f"{k}.csv").is_file()]
        if stale:
            _say(f"would remove {len(stale)} file(s) of the processed models from "
                 f"{', '.join(sorted({f.parent.name for f in stale}))} (not written by this run)")
        _say(f"coverage check: {'reported only (--allow-partial)' if args.allow_partial else 'enforced'}"
             f" against {N_TRAPS} traps x {N_DATES} dates x {N_COLUMNS} columns")
        return 0

    results, infos, ident, apex, meta, incomplete, removed = [], {}, [], {}, {}, [], []
    if ids_by_model:
        geo, apex, meta = geometry(all_ids, geo_dir, samples_dir, cfg, args.workers,
                                   args.rebuild_geometry)
        dist = np.hypot(geo["x"], geo["y"])
        _say(f"geometry: column centres {dist.min():.2f}-{dist.max():.2f} m from the trap; "
             f"apex at {len(apex)} trap(s)")
    for k in ids_by_model:
        t0 = time.time()
        try:
            res, info = cone_model(k, root / k, groups, geo, apex, args.rf_profile, alt)
            info["coverage"] = covs[k]
        except ModelError as exc:
            failed[k] = str(exc)
            _say(f"[{_now()}] FAILED  {k:8s} {exc}")
            continue
        prov = _json(root / k / "provenance.json")
        used = sorted({str(v) for v in _find(prov, "samples_dir")})
        if used and str(samples_dir) not in used:
            info["samples_dir_warning"] = f"Stage A used {used}, geometry from {samples_dir}"
        info.update(stage_a_verify=_json(root / k / "verify.json"), stage_a_samples_dir=used,
                    stage_a_done=_json(root / k / "done.json"), processed=_now(),
                    seconds=round(time.time() - t0, 1))
        write_model(res, k, cdir, written)
        # An <ALT> folder this run does not write must not keep this model's older file.
        for a in RF_ALT.values():
            f = cdir / a / f"{k}.csv"
            if a != alt and f.is_file():
                f.unlink()
                removed.append(_rel(f))
        idr = identity(k, res, stored_dir)
        info["identity"] = {c: idr[c] for c in ("n_trap_dates_compared", "max_abs_dev",
                                                "mean_abs_dev", "worst_lt", "worst_date")}
        results.append(res)
        infos[k] = info
        ident.append(idr)
        cov = info["coverage"]
        state = ("complete" if cov.get("complete") else
                 f"PARTIAL ({cov['n_trap_dates']}/{cov.get('n_expected', '?')})")
        _say(f"[{_now()}] ok      {k:8s} {cov['n_traps']} traps x {cov['n_dates']} dates = "
             f"{cov['n_trap_dates']} trap-dates x {N_COLUMNS} columns, {state}; identity max "
             f"|dev| {idr['max_abs_dev']:.2g}; {info['seconds']:.1f} s")
        if "samples_dir_warning" in info:
            _say(f"WARNING {k}: {info['samples_dir_warning']}")

    for a in {Path(f).parent.name for f in removed}:     # an <ALT> folder emptied above
        if (cdir / a).is_dir() and not any((cdir / a).iterdir()):
            (cdir / a).rmdir()

    if results:
        long = pd.concat(results, ignore_index=True)[["model", "lt", "date", *written,
                                                      "cylinder_profile_sum"]]
        long = merge_write(cdir / "cone_long.csv", long, ["model", "lt", "date"], LONG_COLS)
        idf = merge_write(cdir / "identity_check.csv", pd.DataFrame(ident), ["model"])
        _write_text(cdir / "README.md", README)
        prev = _json(cdir / "run_info.json") or {}
        models_info = {k: v for k, v in (prev.get("models") or {}).items() if k not in infos}
        models_info.update(infos)
        alt_spec = None if alt is None else {
            "half_angle_deg": CONES[MAIN][0], "camera_m": CONES[MAIN][1],
            "rf_profile": OTHER_MODE[args.rf_profile],
            "neural_models": f"byte-identical copy of {MAIN}/<key>.csv (one profile)"}
        run_info = {
            "script": "scripts/make_ecosense_cone_predictions.py", "updated": _now(),
            "variants": {v: {"half_angle_deg": a, "camera_m": h} for v, (a, h) in CONES.items()}
            | {CYLINDER: "mean of pred_total over the 109 columns (the paper's estimate)"}
            | ({alt: alt_spec} if alt else {}),
            "main_variant": MAIN,
            "alt_variant": alt,
            "geometry": {"dir": str(geo_dir.resolve()), "samples_dir": meta.get("samples_dir"),
                         "dtm_path": meta.get("dtm_path"), "n_cached": meta.get("n_samples"),
                         "apex": {t: apex[t] for t in sorted(apex)}},
            "last_run": {"profiles_root": str(root.resolve()), "out": str(out.resolve()),
                         "samples_dir": str(samples_dir), "stored_dir": str(stored_dir),
                         "rf_profile": args.rf_profile, "alt_variant": alt,
                         "allow_partial": args.allow_partial,
                         "processed": list(infos), "failed": failed,
                         "not_available": missing, "removed_alt_files": removed,
                         "git_commit": _git_commit(),
                         "wall_time_s": round(time.time() - t_start, 1)},
            "models": {k: models_info[k] for k in LEARNED if k in models_info}}
        _write_text(cdir / "run_info.json", json.dumps(run_info, indent=2, default=str))

        _say("\nper model (this run): mean over trap-dates, LAI")
        tab = pd.concat(results).groupby("model", sort=False)[
            [CYLINDER, *CONES, *([alt] if alt else [])]].mean()
        tab["identity_max_dev"] = [infos[k]["identity"]["max_abs_dev"] for k in tab.index]
        tab["cone90_check"] = [infos[k]["cone90_minus_profile_sum"]["max_abs"] for k in tab.index]
        with pd.option_context("display.width", 220):
            _say(tab.round(3).to_string())
        if alt:
            _say(f"{alt}: the main cone with the Random Forest's {OTHER_MODE[args.rf_profile]} "
                 f"profile (--rf-profile {args.rf_profile} in the other columns); neural "
                 f"models: = {MAIN}")
        _say(f"\nwrote {_rel(cdir)}/{{{','.join(written)}}}/<key>.csv for "
             f"{len(infos)} model(s), cone_long.csv ({len(long)} rows, "
             f"{long['model'].nunique()} models), identity_check.csv, README.md, run_info.json")
        if removed:
            _say(f"removed {len(removed)} file(s) of the processed models from "
                 f"{', '.join(sorted({Path(f).parent.name for f in removed}))}: this run does "
                 f"not write {'that variant' if alt else 'the other-mode variant (--no-rf-alt)'}")

        # A trap-date without a stored value (file missing, other date format) is not checked.
        warn = idf[(idf[f"exceeds_{WARN_DEV}"].astype(bool) | (idf["n_only_recomputed"] > 0))
                   & idf["model"].isin(list(infos))]
        if len(warn):
            _say(f"\n{'!' * 78}\nWARNING: the recomputed cylinder deviates from the paper's "
                 f"series by more than {WARN_DEV} LAI, or trap-dates have no stored value:")
            for _, r in warn.iterrows():
                _say(f"  {r['model']:8s} max |dev| {r['max_abs_dev']:.4f} at {r['worst_lt']} "
                     f"{r['worst_date']} ({r['n_trap_dates_compared']} trap-dates compared, "
                     f"{r['n_only_recomputed']} not in {r['stored_file']})")
            _say("Their profiles do not reproduce the paper's predictions, or could not be "
                 "checked: check Stage A's verify.json before using their cone values.\n"
                 + "!" * 78)
        geo_bad = [k for k, v in infos.items()
                   if v["cone90_minus_profile_sum"]["max_abs"] > WARN_CHECK_CONE]
        if geo_bad:
            _say(f"WARNING: a 90 deg cone differs from the profile total by more than "
                 f"{WARN_CHECK_CONE} LAI for {', '.join(geo_bad)}: check the geometry")
        incomplete = [k for k, v in infos.items() if not v["coverage"].get("complete")]
        if incomplete:
            _say(f"PARTIAL coverage (--allow-partial): {', '.join(incomplete)}; these series "
                 f"are not the {N_TRAPS} x {N_DATES} trap-dates Stage C needs")
        else:
            _say(f"coverage: every processed model has all {N_TRAPS} traps x {N_DATES} dates "
                 f"x {N_COLUMNS} columns")
    if failed:
        _say(f"\nFAILED ({len(failed)}), nothing written for them:")
        for k, msg in failed.items():
            _say(f"  {k}: {msg}")
    if missing:
        _say(f"\nnot available ({len(missing)}): "
             + ", ".join(f"{k} [{s}]" for k, s in missing.items()))
    _say(f"\ndone in {time.time() - t_start:.0f} s")
    if results and not failed and not missing and not incomplete:
        _say(f"next (Stage C, main variant):\n  {sys.executable} scripts/make_table_trap_groups.py "
             f"--pld-dir {_rel(cdir / MAIN)} --out {_rel(out)}")
        if alt:
            _say(f"  the Random Forest's other profile mode:\n  {sys.executable} "
                 f"scripts/make_table_trap_groups.py --pld-dir {_rel(cdir / alt)} "
                 f"--out {_rel(out / 'sensitivity' / alt)}")
    return 1 if failed or (missing and not args.allow_partial) else 0


if __name__ == "__main__":
    sys.exit(main())
