#!/usr/bin/env python
"""Tests of the ECOSENSE source: every number is checked against the runs/ and data/ artifacts.

Inputs (read-only): the raw LAS cubes, the gridcut model-input sample NPZs, samples_index /
cubes_index, runs/ecosense_profiles, runs/summary/exp21_23/trap_groups (the paper's summary:
series exp21_23, the references and the gap fraction), the trap geometry of
runs/summary/exp21_23/trap_groups_cone/geometry (trap_apex.csv, geometry_meta.json), the DTM
(only for the window bit-exactness check; skipped if the mount is unreadable).
Output: the test items in a scratch cache (``LAI_VIEWER_TEST_CACHE`` or ``--cache``;
default <tmp>/lai_viewer_test_cache) and a pass/fail line with the numeric deviation per check.

    cd viewer
    $PY tests/test_ecosense.py --cache /path/to/scratch/cache [--reuse]
    LAI_VIEWER_TEST_CACHE=/path/to/scratch/cache $PY -m pytest tests/test_ecosense.py

Every item is prepared in its own subprocess (wall time, peak RSS); ``--reuse`` keeps
items that are already in the cache.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

VIEWER = Path(__file__).resolve().parents[1]
if str(VIEWER) not in sys.path:
    sys.path.insert(0, str(VIEWER))

from lai_viewer import ecosense_static as est  # noqa: E402
from lai_viewer import fmt  # noqa: E402
from lai_viewer.config import REPO, RUNS, SYNTHETIC_DATA  # noqa: E402
from lai_viewer.registry import DATASETS, LEARNED, MODEL, ZSHIFT_DATA  # noqa: E402
from lai_viewer.sources import ecosense as eco  # noqa: E402

CACHE = Path(os.environ.get("LAI_VIEWER_TEST_CACHE",
                            Path(tempfile.gettempdir()) / "lai_viewer_test_cache"))
REUSE = os.environ.get("LAI_VIEWER_TEST_REUSE", "") == "1"
ITEMS = {
    "eco-LT11-2025-08-07": "leaf-on, deciduous",
    "eco-LT11-2025-02-07": "leaf-off",
    "eco-LT12-2025-07-02": "mixed, conifer-dominated",
    "eco-LT14-2024-07-26": "steepest trap",
    "eco-LT33-2024-06-07": "no references",
    "eco-LT63-2026-03-17": "largest cube",
}
# (item, [(ix, iy)]): interior samples, whose 6 x 6 m context lies inside the 22 m square
GROUND_SAMPLES = {
    "eco-LT11-2025-08-07": [(5, 5), (1, 1), (9, 3), (2, 8)],
    "eco-LT14-2024-07-26": [(5, 5), (1, 9), (9, 1), (4, 7)],
    "eco-LT12-2025-07-02": [(3, 6), (8, 8)],
}
# the expected period and month class of the test flights
DATE_INFO = {"2025-08-07": ("2025/26", "May-Sep"), "2025-02-07": ("2024/25", "Dec-Mar"),
             "2025-07-02": ("2025/26", "May-Sep"), "2024-07-26": ("2024/25", "May-Sep"),
             "2024-06-07": ("2024/25", "May-Sep"), "2026-03-17": ("2026", "Dec-Mar")}
# the paper's summary (scripts/make_paper_v2.py): series exp21_23, the references and the gap
# fraction
TG = RUNS / "summary" / "exp21_23" / "trap_groups"
PAPER_MODELS = ["exp21d", "exp21b", "exp21", "exp21a", "exp21c", "exp21e", "exp21f", "exp21g", "exp23d", "exp23b", "exp23", "exp22d", "exp22b", "exp22"]   # the paper's 14 models, registry order
# model series (spec): display order and labels
SERIES_LABEL = {"exp21_23": "The paper's models"}
GC = est.SAMPLES_GC
LOG: list[tuple[str, bool, str]] = []


def report(name: str, ok: bool, detail: str = "") -> None:
    LOG.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)
    assert ok, f"{name}: {detail}"


# --------------------------------------------------------------------------- #
# Preparation (one subprocess per item: wall time and peak RSS of that item)  #
# --------------------------------------------------------------------------- #
_CHILD = """
import json, resource, sys, time
sys.path.insert(0, {viewer!r})
t0 = time.time()
from lai_viewer.sources.ecosense import EcosenseSource
t1 = time.time()
EcosenseSource().prepare({iid!r}, {cache!r})
print("RESULT " + json.dumps({{"seconds": time.time() - t1, "import_seconds": t1 - t0,
      "maxrss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}}))
"""


@lru_cache(maxsize=1)
def prepared() -> dict[str, dict]:
    stats = {}
    est.build_all(CACHE)                      # all 24 trap caches (needed for the z_ref check)
    for iid in ITEMS:
        d = CACHE / "items" / iid
        if REUSE and fmt.read_manifest(d) is not None:
            stats[iid] = {"seconds": None, "maxrss_mb": None, "reused": True}
        else:
            code = _CHILD.format(viewer=str(VIEWER), iid=iid, cache=str(CACHE))
            r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"prepare {iid} failed:\n{r.stderr[-3000:]}")
            line = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")][-1]
            stats[iid] = json.loads(line[7:])
        m = fmt.read_manifest(d)
        stats[iid]["points"] = m["points"]["count"]
        stats[iid]["size_bytes"] = m["size_bytes"] + (d / fmt.MANIFEST).stat().st_size
    return stats


def manifest(iid: str) -> dict:
    prepared()
    return fmt.read_manifest(CACHE / "items" / iid)


def grids(iid: str) -> dict[str, np.ndarray]:
    prepared()
    return fmt.read_grids(CACHE / "items" / iid)


@lru_cache(maxsize=None)
def csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"lt": str, "date": str}, float_precision="round_trip")


def series_of(key: str) -> str:
    """The spec's series of a model key: exp21*/exp22*/exp23* (the paper's models) -> exp21_23."""
    return {"exp21": "exp21_23", "exp22": "exp21_23", "exp23": "exp21_23"}[key[:5]]


def summary_of(key: str) -> Path:
    """The trap-group summary of a method's series: the paper's (TG) for exp21_23 and the gap
    fraction."""
    return {"exp21_23": TG}[series_of(key)] if key != "plot_gap" else TG


def calibration_rows(summary: Path) -> pd.DataFrame:
    rl = csv(summary / "results_groups_long.csv")
    return rl[(rl["trap_group"] == "all") & (rl["target"] == "HDHP")
              & (rl["woody_variant"] == "mean (primary)")].set_index("model")


def expected_keys() -> list[str]:
    """The layers a fresh prepare must write, from the files: the models with done.json
    (registry order)."""
    return [m.key for m in LEARNED if (RUNS / "ecosense_profiles" / m.key / "done.json").is_file()]


@lru_cache(maxsize=2)
def cube(iid: str) -> eco.CubePoints:
    prepared()
    lt, date = eco.parse_item_id(iid)
    return eco.read_cube(lt, date, est.load_trap_static(lt, CACHE, build=False))


def sample_ground(lt: str, date: str) -> np.ndarray:
    """g [11, 11] straight from the 121 gridcut sample NPZs of one cube."""
    g = np.full((11, 11), np.nan)
    for ix in range(11):
        for iy in range(11):
            with np.load(GC / "samples" / f"{lt}_{date}__c{ix:03d}_{iy:03d}.npz") as z:
                g[iy, ix] = float(z["sample_ground_z_world"])
    return g


# --------------------------------------------------------------------------- #
# Checks                                                                      #
# --------------------------------------------------------------------------- #
def test_catalog() -> None:
    code = ("import sys, time; sys.path.insert(0, %r); t0 = time.time(); "
            "from lai_viewer.sources.ecosense import EcosenseSource; t1 = time.time(); "
            "s = EcosenseSource(); n = len(s.list_items()); t2 = time.time(); s.list_items(); "
            "t3 = time.time(); print(n, t1 - t0, t2 - t1, t3 - t2)" % str(VIEWER))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         check=True).stdout.split()
    n, t_imp, t_first, t_again = int(out[0]), *map(float, out[1:])
    report("catalog list_items() time", t_first < 0.5,
           f"first call {t_first:.3f} s (fresh process; import {t_imp:.2f} s), cached {t_again * 1e3:.3f} ms")
    items = eco.EcosenseSource().list_items()
    ids = [e["id"] for e in items]
    report("catalog 912 unique items", len(items) == 912 == n and len(set(ids)) == 912,
           f"{len(items)} items, {len(set(ids))} unique")
    by_group: dict[str, set] = {}
    for e in items:
        by_group.setdefault(e["group"], set()).add(e["meta"]["trap"])
    report("catalog 15 + 9 traps", len(by_group.get("eco-deciduous", ())) == 15
           and len(by_group.get("eco-mixed_conifer", ())) == 9,
           f"{ {k: len(v) for k, v in by_group.items()} }")
    df = pd.DataFrame([e["meta"] for e in items])
    per = df.groupby("trap")[["has_hdhp", "has_dhp", "has_lt"]].sum()
    dates = df.groupby("trap")["date"].nunique()
    groups = df.groupby("trap")["canopy_group"].first()
    ok_lt = all(per.loc[t, "has_lt"] == (4 if groups[t] == "deciduous" else 0) for t in per.index)
    report("catalog has_hdhp on exactly 25 dates per trap",
           bool((per["has_hdhp"] == 25).all()) and bool((dates == 38).all()),
           f"has_hdhp per trap min {per['has_hdhp'].min()} max {per['has_hdhp'].max()}; dates "
           f"per trap {dates.min()}-{dates.max()}")
    report("catalog has_dhp 4 / has_lt 4 (deciduous) or 0 per trap",
           bool((per["has_dhp"] == 4).all()) and ok_lt,
           f"has_dhp {sorted(set(per['has_dhp']))}, has_lt {sorted(set(per['has_lt']))}")
    tg = csv(TG / "reference" / "trap_groups.csv").set_index("lt")
    meta_ok = all(e["meta"]["canopy_group"] == tg.loc[e["meta"]["trap"], "group"]
                  and e["meta"]["canopy"] == tg.loc[e["meta"]["trap"], "canopy"]
                  and e["meta"]["evergreen_share"] == tg.loc[e["meta"]["trap"], "evergreen_share"]
                  for e in items)
    ex = next(e for e in items if e["id"] == "eco-LT62-2025-05-14")
    report("catalog meta / labels", meta_ok and ex["label"] == "ECOSENSE · LT62 · 2025-05-14"
           and ex["short_label"] == "LT62 · 2025-05-14"
           and ex["subtitle"].startswith("Deciduous position · ") and ex["tags"][0] == "deciduous",
           f"trap_groups.csv fields equal; {ex['label']!r} / {ex['subtitle']!r}")


def test_layers() -> None:
    expected = expected_keys()
    n_per = {s: sum(series_of(k) == s for k in expected) for s in SERIES_LABEL}
    worst = {"item_vs_mean": 0.0, "item_vs_csv": 0.0, "rf_sum": 0.0, "nn_sum": 0.0,
             "raw_vs_npz": 0.0, "mean_vs_grid": 0.0}
    n_layers = 0
    mask_ok = cells_ok = order_ok = defaults_ok = True
    zero_cols = 0
    for iid in ITEMS:
        lt, date = eco.parse_item_id(iid)
        m, g = manifest(iid), grids(iid)
        group = csv(TG / "reference" / "trap_groups.csv").set_index("lt").loc[lt, "group"]
        mask = g["mask"] > 0.5
        order_ok &= [la["id"] for la in m["layers"]] == expected
        defaults_ok &= m["default_layer"] == "exp21d" and m["compare_default"] == "exp21"
        mask_ok &= int(mask.sum()) == 109 and np.array_equal(mask, est.cylinder_mask())
        for la in m["layers"]:
            n_layers += 1
            k = la["id"]
            prof, tot = g[la["profile"]].astype(np.float64), g[la["total"]].astype(np.float64)
            # the profiles' own cell set, from an independent read of the npz
            with np.load(RUNS / "ecosense_profiles" / k / f"profiles_{group}.npz") as z:
                sel = (z["lt"] == lt) & (z["date"] == date)
                sid, pt, raw = z["sample_id"][sel], z["pred_total"][sel], z["profile"][sel]
            ix = np.array([int(s[-7:-4]) for s in sid])
            iy = np.array([int(s[-3:]) for s in sid])
            cells = np.zeros((11, 11), bool)
            cells[iy, ix] = True
            cells_ok &= len(sid) == 109 and np.array_equal(cells, mask)
            cells_ok &= bool(np.isfinite(tot[mask]).all() and np.isnan(tot[~mask]).all()
                             and np.isnan(prof[~mask]).all())
            paper = csv(summary_of(k) / "predictions_per_lt_date" / f"{k}.csv")
            v = float(paper.loc[(paper["lt"] == lt) & (paper["date"] == date), "model_LAI"].iloc[0])
            worst["item_vs_csv"] = max(worst["item_vs_csv"], abs(la["item_value"] - v))
            worst["item_vs_mean"] = max(worst["item_vs_mean"], abs(la["item_value"] - la["mean_total"]))
            worst["mean_vs_grid"] = max(worst["mean_vs_grid"],
                                        abs(la["mean_total"] - float(pt.mean())),
                                        abs(la["mean_total"] - float(tot[mask].mean())))
            s = prof[mask].sum(axis=1)
            if MODEL[k].kind == "rf":
                pos = tot[mask] > 0
                worst["rf_sum"] = max(worst["rf_sum"], float(np.abs(s[pos] - tot[mask][pos]).max()))
                zero_cols += int((~pos).sum())
                cells_ok &= bool(np.all(prof[mask][~pos] == 0))
                rawg = g[la["profile_raw"]]
                worst["raw_vs_npz"] = max(worst["raw_vs_npz"],
                                          float(np.abs(rawg[iy, ix] - raw).max()))
                cells_ok &= "rescaled" in la["notes"] and la["kind"] == "model"
            else:
                worst["nn_sum"] = max(worst["nn_sum"], float(np.abs(s - tot[mask]).max()))
            cells_ok &= la["held_out"] is None and la["calibration"]["target"] == "HDHP-LAI"
    report(f"layers: {len(expected)} learned models ("
           + " + ".join(f"{n} {s}" for s, n in n_per.items()) + ") in registry order; defaults "
           "exp21d (Feature-MLP) / exp21 (PointNet++)",
           order_ok and defaults_ok and n_layers == len(expected) * len(ITEMS)
           and expected == PAPER_MODELS,
           f"{n_layers} layers, {expected}")
    report("layers: item_value == mean_total (1e-5)", worst["item_vs_mean"] <= 1e-5,
           f"max |item_value - mean_total| = {worst['item_vs_mean']:.2e}")
    report("layers: item_value == its series' CSV model_LAI (the paper's summary, "
           "runs/summary/exp21_23/trap_groups)",
           worst["item_vs_csv"] == 0.0,
           f"max |item_value - predictions_per_lt_date| = {worst['item_vs_csv']:.2e}")
    report("layers: mean_total == mean pred_total == mean of the total grid (1e-5)",
           worst["mean_vs_grid"] <= 1e-5, f"max dev {worst['mean_vs_grid']:.2e}")
    report("layers: RF sum(profile) == total where total > 0 (1e-4); zero columns all 0",
           worst["rf_sum"] <= 1e-4, f"max |sum - total| {worst['rf_sum']:.2e}; "
           f"{zero_cols} zero-total RF columns in the test items")
    report("layers: neural sum(profile) == total (1e-4)", worst["nn_sum"] <= 1e-4,
           f"max |sum - total| {worst['nn_sum']:.2e}")
    report("layers: RF profile_raw == npz profile", worst["raw_vs_npz"] == 0.0,
           f"max dev {worst['raw_vs_npz']:.2e}")
    report("layers: mask == the profiles' 109 cells == cylinder rule; NaN off the mask",
           mask_ok and cells_ok, "every layer of every test item")


def test_calibration_and_values() -> None:
    dev_cal, n_cal, ok_n = 0.0, 0, True
    pg = csv(TG / "predictions_per_lt_date" / "plot_gap.csv")
    dev_pg, ok_b = 0.0, True
    for iid in ITEMS:
        lt, date = eco.parse_item_id(iid)
        m = manifest(iid)
        for la in m["layers"] + m["values"]["baselines"]:
            k = la.get("id") or la["key"]
            rl = calibration_rows(summary_of(k))
            c = la["calibration"]
            dev_cal = max(dev_cal, abs(c["slope"] - rl.loc[k, "cal_slope"]),
                          abs(c["intercept"] - rl.loc[k, "cal_intercept"]))
            ok_n &= c["n"] == int(rl.loc[k, "n"]) == 600 and int(rl.loc[k, "n_traps"]) == 24
            n_cal += 1
        b = m["values"]["baselines"][0]
        row = pg[(pg["lt"] == lt) & (pg["date"] == date)].iloc[0]
        dev_pg = max(dev_pg, abs(b["value"] - row["model_LAI"]), abs(b["pai_eff"] - row["pai_eff"]))
        ok_b &= b["key"] == "plot_gap" and b["label"] == "Gap fraction" and b["color"] == "#c1553f"
    report("calibration == its series' results_groups_long.csv (all, HDHP, mean (primary)); "
           "n 600 over 24 traps", dev_cal == 0.0 and ok_n,
           f"{n_cal} calibrations, max dev {dev_cal:.2e}")
    report("baseline gap fraction == plot_gap.csv (model_LAI, pai_eff)", dev_pg == 0.0 and ok_b,
           f"max dev {dev_pg:.2e}")


def test_references() -> None:
    files = {"HDHP": (TG / "all" / "pairs" / "plot_gap_HDHP.csv", "HDHP_sub"),
             "DHP": (TG / "all" / "pairs" / "plot_gap_DHP.csv", "DHPLAI"),
             "LT": (TG / "deciduous" / "pairs" / "plot_gap_LT.csv", "LTLAI")}
    camp = {"HDHP": (TG / "reference" / "reference_hdhp_long.csv", "HDHP_sub"),
            "DHP": (TG / "reference" / "reference_dhp_shortterm.csv", "DHPLAI"),
            "LT": (TG / "reference" / "reference_dhp_shortterm.csv", "LTLAI")}
    worst, nulls_ok, interp_ok, n_vals, info_ok = 0.0, True, True, 0, True
    rows = []
    for iid in ITEMS:
        lt, date = eco.parse_item_id(iid)
        m = manifest(iid)
        refs = {r["key"]: r for r in m["values"]["references"]}
        for key, (path, col) in files.items():
            p = csv(path)
            v = p.loc[(p["lt"] == lt) & (p["date"] == date), col]
            got = refs[key]["value"]
            c = csv(camp[key][0])
            on_campaign = bool(((c["lt"] == lt) & (c["date"] == date) & c[camp[key][1]].notna()).any())
            if len(v):
                n_vals += 1
                worst = max(worst, abs(got - float(v.iloc[0])) if got is not None else np.inf)
                interp_ok &= refs[key]["interpolated"] is (not on_campaign)
            else:
                nulls_ok &= got is None and refs[key]["interpolated"] is None
            rows.append(f"{lt} {date} {key}={got}")
        di = m["values"]["date_info"]
        info_ok &= (di["period"], di["month_class"]) == DATE_INFO[date]
    lt33 = {r["key"]: r["value"] for r in manifest("eco-LT33-2024-06-07")["values"]["references"]}
    report("references == pairs files (1e-6)", worst <= 1e-6, f"{n_vals} values, max dev {worst:.2e}")
    report("references null on dates without them; LT33 2024-06-07 has none",
           nulls_ok and all(v is None for v in lt33.values()), f"LT33: {lt33}")
    report("references 'interpolated' false only on campaign dates", interp_ok,
           "checked against reference_hdhp_long.csv / reference_dhp_shortterm.csv")
    report("date_info period / month class", info_ok, ", ".join(
        f"{d}: {v}" for d, v in DATE_INFO.items()))


def test_geometry_static() -> None:
    apex = csv(RUNS / "summary" / "exp21_23" / "trap_groups_cone" / "geometry" / "trap_apex.csv")
    meta = json.loads((RUNS / "summary" / "exp21_23" / "trap_groups_cone" / "geometry"
                       / "geometry_meta.json").read_text())
    prepared()
    dz, dxy, n = 0.0, 0.0, 0
    for lt, z_trap in zip(apex["lt"], apex["z_trap"]):
        st = est.load_trap_static(lt, CACHE, build=False)
        dz = max(dz, abs(st.z_ref - float(z_trap)))
        e, nn = meta["trap_coords"][lt]
        dxy = max(dxy, abs(st.easting - e), abs(st.northing - nn))
        n += 1
    report("z_ref == trap_apex.csv z_trap for all 24 traps", n == 24 and dz == 0.0,
           f"{n} traps, max |z_ref - z_trap| = {dz:.2e}")
    report("trap origin == geometry_meta.json trap_coords", dxy == 0.0, f"max dev {dxy:.2e} m")

    worst_g, worst_npz, worst_rz, rel_range = 0.0, 0.0, 0.0, [np.inf, -np.inf]
    for iid in ITEMS:
        lt, date = eco.parse_item_id(iid)
        st = est.load_trap_static(lt, CACHE, build=False)
        g = grids(iid)
        g_npz = sample_ground(lt, date)
        worst_npz = max(worst_npz, float(np.abs(st.g - g_npz).max()))
        worst_g = max(worst_g, float(np.abs(g["ground"].astype(np.float64) - (g_npz - st.z_ref)).max()))
        rz = g["raster_z"].astype(np.float64) + st.z_ref
        worst_rz = max(worst_rz, float(np.abs(rz - st.fp_mean).max()))
        d = st.fp_mean - g_npz
        rel_range = [min(rel_range[0], d.min()), max(rel_range[1], d.max())]
        t = g["terrain"]
        report(f"{lt} {date}: terrain node (0, 0) == 0 (DTM at the trap), grid 45 x 45",
               t.shape == (45, 45) and t[22, 22] == 0.0, f"terrain[22, 22] = {t[22, 22]}")
    report("ground grid == sample_ground_z_world - z_ref, every footprint (1e-9)", worst_g <= 1e-9,
           f"max dev {worst_g:.2e} (static g vs sample NPZ: {worst_npz:.2e})")
    report("raster_z == mean DTM of the footprint (float32)", worst_rz <= 1e-4,
           f"max dev {worst_rz:.2e} m; footprint mean DTM - g in [{rel_range[0]:.2f}, "
           f"{rel_range[1]:.2f}] m (expected range 0.12-1.49)")


def test_window_bit_exact() -> None:
    try:
        hdr = est.read_dtm_header(est.dtm_path())
    except OSError as e:
        print(f"SKIP  DTM window bit-exactness: DTM unreadable ({e})")
        return
    full = np.memmap(hdr.path, dtype=hdr.dtype, mode="r", offset=hdr.offset,
                     shape=(hdr.height, hdr.width))      # a memory-mapped read of the whole raster
    from dl_lidar_lai.validation.dtm import DTM
    dtm = DTM(values=full, x_origin=hdr.x_origin, y_origin=hdr.y_origin, pixel_size_x=hdr.px,
              pixel_size_y=hdr.py, crs=hdr.crs, path=hdr.path)
    rng = np.random.default_rng(0)
    n_diff = n = 0
    for lt in ("LT11", "LT14", "LT63"):
        st = est.load_trap_static(lt, CACHE, build=False)
        w = st.window
        same = np.array_equal(w.values, np.asarray(full[w.row0:w.row0 + w.values.shape[0],
                                                       w.col0:w.col0 + w.values.shape[1]]))
        X = st.easting + rng.uniform(-14, 14, 200_000)
        Y = st.northing + rng.uniform(-14, 14, 200_000)
        from dl_lidar_lai.validation.dtm import transform_xy
        xd, yd = transform_xy(X, Y, est.cubes_crs(), hdr.crs)
        a, b = st.window.sample(xd, yd), dtm.sample(xd, yd)
        n_diff += int((~((a == b) | (np.isnan(a) & np.isnan(b))) | (not same)).sum())
        n += len(X)
    report("DTM window sampling bit-identical to the full raster (memmap)", n_diff == 0,
           f"{n} random positions within +-14 m of LT11/LT14/LT63, {n_diff} differ")


def test_ground_flag_model_input() -> None:
    cub = csv(est.CUBES_INDEX).groupby("lt")["cube_min_z_world"].first()
    total, n_samples, mism, flips = 0, 0, 0, {}
    for iid, cells in GROUND_SAMPLES.items():
        lt, date = eco.parse_item_id(iid)
        p = cube(iid)
        st = est.load_trap_static(lt, CACHE, build=False)
        zc = float(cub[lt])
        x32, y32 = p.x.astype(np.float32), p.y.astype(np.float32)
        z32c = (p.Z - zc).astype(np.float32)                  # cube frame (validation/ecosense.py make_samples_for_cube)
        flips[iid] = int((p.ground != (p.Z < st.floor[np.floor(p.y + 13).astype(int),
                                                       np.floor(p.x + 13).astype(int)])).sum())
        for ix, iy in cells:
            sx, sy = -13.0 + 2 * ix, -13.0 + 2 * iy
            with np.load(GC / "samples" / f"{lt}_{date}__c{ix:03d}_{iy:03d}.npz") as z:
                ref = np.column_stack([z["points_xyz"].astype(np.float64),
                                       z["points_return_number"], z["points_n_returns"]])
                g = float(z["sample_ground_z_world"])
            win = (x32 >= sx) & (x32 < sx + 6) & (y32 >= sy) & (y32 < sy + 6)
            zs = z32c[win] + zc - g                                # float32, as in validation/ecosense.py make_samples_for_cube
            keep = (zs >= 0) & (zs <= 50) & ~p.ground[win]
            mine = np.column_stack([x32[win][keep], y32[win][keep], zs[keep],
                                    p.return_number[win][keep], p.number_of_returns[win][keep]]
                                   ).astype(np.float64)
            a = mine[np.lexsort(mine.T[::-1])]
            b = ref[np.lexsort(ref.T[::-1])]
            same = a.shape == b.shape and np.array_equal(a, b)
            mism += 0 if same else max(1, abs(len(a) - len(b)))
            total += len(b)
            n_samples += 1
            print(f"      {lt} {date} c{ix:03d}_{iy:03d}: kept {len(a)} vs npz {len(b)} -> "
                  f"{'identical' if same else 'DIFFERENT'} (x, y, z, return number, n returns)")
    report("ground flag reproduces the model input (gridcut sample NPZ points as float32 sets)",
           mism == 0 and n_samples >= 6,
           f"{n_samples} samples of {len(GROUND_SAMPLES)} items, {total} points, {mism} mismatches; "
           f"a float64 rule (Z < floor) would flip {flips} returns per item")


def test_ground_flag_near_tie() -> None:
    """The one kind of return where float32 and float64 rules differ: check it against the NPZs."""
    prepared()
    lt, date = "LT52", "2026-03-17"
    st = est.load_trap_static(lt, CACHE, build=False)
    p = eco.read_cube(lt, date, st)
    fl = st.floor[np.floor(p.y + 13).astype(int), np.floor(p.x + 13).astype(int)]
    idx = np.flatnonzero((p.Z < fl) != p.ground)
    n_ok = n_in = 0
    for j in idx:
        x32, y32 = np.float32(p.x[j]), np.float32(p.y[j])
        for ix in range(11):
            for iy in range(11):
                sx, sy = -13.0 + 2 * ix, -13.0 + 2 * iy
                if not (sx <= x32 < sx + 6 and sy <= y32 < sy + 6):
                    continue
                with np.load(GC / "samples" / f"{lt}_{date}__c{ix:03d}_{iy:03d}.npz") as z:
                    g = float(z["sample_ground_z_world"])
                    zs = (np.array([p.Z[j] - st.cube_min_z]).astype(np.float32)
                          + st.cube_min_z - g)[0]
                    P = z["points_xyz"]
                    found = bool(np.any((P[:, 0] == x32) & (P[:, 1] == y32) & (P[:, 2] == zs)))
                n_in += 1
                n_ok += found == (not p.ground[j])
    report("near-tie returns: float32 ground flag agrees with every model-input sample",
           len(idx) >= 1 and n_ok == n_in > 0,
           f"{lt} {date}: {len(idx)} return(s) where float32 and float64 rules differ "
           f"(Z - floor = {', '.join(f'{d:.2e}' for d in p.Z[idx] - fl[idx])} m); flag agrees "
           f"with {n_ok}/{n_in} sample NPZs")


def test_all_trap_dates() -> None:
    """References, interpolation flags and cylinder values for all 912 trap-dates (no points)."""
    src = eco.EcosenseSource()
    files = {"HDHP": (TG / "all" / "pairs" / "plot_gap_HDHP.csv", "HDHP_sub"),
             "DHP": (TG / "all" / "pairs" / "plot_gap_DHP.csv", "DHPLAI"),
             "LT": (TG / "deciduous" / "pairs" / "plot_gap_LT.csv", "LTLAI")}
    camp = {"HDHP": (TG / "reference" / "reference_hdhp_long.csv", "HDHP_sub"),
            "DHP": (TG / "reference" / "reference_dhp_shortterm.csv", "DHPLAI"),
            "LT": (TG / "reference" / "reference_dhp_shortterm.csv", "LTLAI")}
    want = {k: {(a, b): float(v) for a, b, v in zip(csv(p)["lt"], csv(p)["date"], csv(p)[c])
                if np.isfinite(v)} for k, (p, c) in files.items()}
    camps = {k: set(zip(csv(p)["lt"][csv(p)[c].notna()], csv(p)["date"][csv(p)[c].notna()]))
             for k, (p, c) in camp.items()}
    worst, n_val, bad, n_not_interp = 0.0, {k: 0 for k in files}, 0, {k: 0 for k in files}
    items = src.list_items()
    for e in items:
        lt, date = e["meta"]["trap"], e["meta"]["date"]
        for r in src._references(lt, date):
            k, v = r["key"], want[r["key"]].get((lt, date))
            if v is None:
                bad += r["value"] is not None or r["interpolated"] is not None
                continue
            n_val[k] += 1
            worst = max(worst, abs(r["value"] - v))
            bad += r["interpolated"] is not ((lt, date) not in camps[k])
            n_not_interp[k] += r["interpolated"] is False
    report("references, all 912 trap-dates == pairs files; null without; interpolated flags",
           worst <= 1e-6 and bad == 0 and n_val == {"HDHP": 600, "DHP": 96, "LT": 60},
           f"values {n_val}, max dev {worst:.2e}, {bad} flag/null errors; on a campaign date "
           f"(interpolated false): {n_not_interp}")

    tg = csv(TG / "reference" / "trap_groups.csv").set_index("lt")
    dev, n, zero_cols, zero_bad = 0.0, 0, {}, 0
    models = eco.ecosense_models()
    for model in models:
        paper = csv(summary_of(model.key) / "predictions_per_lt_date" / f"{model.key}.csv")
        pv = {(a, b): float(v) for a, b, v in zip(paper["lt"], paper["date"], paper["model_LAI"])}
        for e in items:
            lt, date = e["meta"]["trap"], e["meta"]["date"]
            fp = eco.model_footprints(model, lt, date, tg.loc[lt, "group"])
            dev = max(dev, abs(float(fp["total_values"].mean()) - pv[(lt, date)]))
            n += 1
            if model.kind == "rf":
                tot = fp["total"][fp["iy"], fp["ix"]]
                prof = fp["profile"][fp["iy"], fp["ix"]].astype(np.float64)
                z = tot == 0
                zero_cols[model.key] = zero_cols.get(model.key, 0) + int(z.sum())
                zero_bad += int(np.any(prof[z] != 0)) + int(np.abs(prof[~z].sum(1) - tot[~z]).max() > 1e-4)
    report(f"cylinder values, all {len(models)} models x 912 trap-dates: mean of footprint totals "
           "== its series' CSV (the paper's summary)",
           n == len(models) * 912 and [m.key for m in models] == expected_keys() and dev <= 1e-5
           and zero_bad == 0,
           f"{n} (model, trap-date) pairs, max |mean - model_LAI| = {dev:.2e}; RF zero-total "
           f"columns {zero_cols} (profile all 0 there), {zero_bad} RF sum errors")


# the z-shift training data of the z-shift series' models by training-dataset key: the subset
# folders of the data layout (version, z-shift subset, its parent subset)
ZSHIFT_SUBSETS = {"v2_foliage_max75": ("v2", "foliage_max75_zshift", "foliage_max75"),
                  "v2_all_stands": ("v2", "all_stands_zshift", "all_stands")}


def zshift_text(ds: str) -> str:
    """The provenance 'training_data' of an ECOSENSE layer of a z-shift model of key ``ds``."""
    if SYNTHETIC_DATA != REPO / "data":      # DL_LIDAR_LAI_DATA_ROOT elsewhere: absolute paths
        return f"{ZSHIFT_DATA[ds].subset_dir} (the z-shift version of {DATASETS[ds][0].subset_dir})"
    v, z, b = ZSHIFT_SUBSETS[ds]
    return f"data/{v}/subsets/{z} (the z-shift version of data/{v}/subsets/{b})"


def test_series() -> None:
    """Model series: catalog keys, layer fields, notes and sources of the paper's series."""
    expected = expected_keys()
    per = {"exp21_23": list(expected)}
    items = eco.EcosenseSource().list_items()
    ok_cat = all(e["meta"]["model_keys"] == expected and e["meta"]["series_models"] == per
                 for e in items)
    report("series: catalog meta.model_keys == the layers of a fresh prepare; series_models",
           ok_cat and expected == PAPER_MODELS and set(MODEL) == {"plot_gap", *PAPER_MODELS},
           "912 entries; " + ", ".join(f"{s} {keys}" for s, keys in per.items()))

    fields_ok = notes_ok = src_ok = True
    for iid in ITEMS:
        m = manifest(iid)
        for la in m["layers"]:
            k = la["id"]
            s = series_of(k)
            fields_ok &= (la["series"], la["series_label"], la["counterpart"]) == (
                s, SERIES_LABEL[s], None)
            summary = str(summary_of(k).relative_to(RUNS.parent))
            src_ok &= (la["calibration"]["source"].startswith(f"{summary}/results_groups_long.csv")
                       and la["provenance"]["cylinder_value"].startswith(
                           f"{summary}/predictions_per_lt_date/{k}.csv"))
            # the paper's words: the paper's stand sets, the height shift, the LAI cap
            notes_ok &= (la["notes"].startswith(
                             "Trained only on synthetic stands: the training partition of the "
                             + ("full stand set" if k.startswith("exp22") else "training set"))
                         and "height shift" in la["notes"] and "44–46 m" in la["notes"]
                         and "LAI cap" in la["notes"]
                         and ("Without any return information" in la["notes"]) == k.startswith("exp23")
                         and la["provenance"]["training_data"] == zshift_text(
                             "v2_all_stands" if k.startswith("exp22") else "v2_foliage_max75"))
        inputs = m["provenance"]["inputs"]
        # the summaries actually read: the gap fraction's (the paper's), then each layer's series
        dirs = [str(d.relative_to(RUNS.parent))
                for d in dict.fromkeys([TG] + [summary_of(la["id"]) for la in m["layers"]])]
        src_ok &= (inputs["cylinder_values"] == [f"{d}/predictions_per_lt_date" for d in dirs]
                   and inputs["calibration"] == [f"{d}/results_groups_long.csv" for d in dirs])
    report("series: layer series / series_label / counterpart (null)", fields_ok,
           f"series {SERIES_LABEL}")
    report("series: notes in the paper's words (the paper's stand set, height shift to 44–46 m, "
           "LAI cap; exp23*: without return information)", notes_ok,
           "Trained only on synthetic stands: the training partition of the ...")
    report("series: calibration / cylinder-value sources name the series' summary; manifest "
           "inputs list it", src_ok, f"{TG.relative_to(RUNS.parent)}")


def test_texts() -> None:
    """Visible texts in the paper's words, without internal terms such as v2 or re-scan."""
    import re
    rows = ["Reference position", "Canopy group", "LiDAR acquisition date", "Points",
            "Ground removal", "Terrain relief in the canopy cylinder", "Acquisition", "Position"]
    # words the paper does not use for these things ('litter trap' only for the physical trap)
    bad = re.compile(r"\bv2\b|re-scan|z-shift|column cap|footprint|cylinder value|\bdisk\b|"
                     r"(?-i:Helios\+\+)|colour|(?<!litter )(?<!litter-)\btraps?\b|\bexp\d|F-MLP|PN\+\+|"
                     r"\bRF\b|Fus-|no-ret|gen 1|intercept|truth|label-free|Beer-Lambert|\bM1\b|"
                     r"flight date|\bseries\b|\btiers?\b|\bitems?\b|cache|manifest|prepar",
                     re.IGNORECASE)
    tg = csv(TG / "reference" / "trap_groups.csv").set_index("lt")
    n_fp = int(est.cylinder_mask().sum())
    rows_ok, hits = True, []
    for iid in ITEMS:
        lt, date = eco.parse_item_id(iid)
        m = manifest(iid)
        info = dict(m["info"])
        group = tg.loc[lt, "group"]
        rows_ok &= ([r[0] for r in m["info"]] == rows and info["Reference position"] == lt
                    and info["LiDAR acquisition date"] == date
                    and info["Canopy group"] == ("deciduous (15 positions)" if group == "deciduous"
                                                 else "mixed/coniferous (9 positions)")
                    and info["Points"].endswith(f" in the {n_fp} prediction columns")
                    and [mk["label"] for mk in m["markers"]] == [f"{lt} litter trap",
                                                                 "canopy cylinder (radius 10.9 m)"]
                    and m["terrain"]["label"] == "Terrain")
        attrs = {a["name"]: a for a in m["points"]["attributes"]}
        rows_ok &= (attrs["ground"]["label"] == "Ground removal"
                    and attrs["ground"]["categories"] == {"0": "kept", "1": "removed"}
                    and attrs["rgb"]["label"] == "RGB color")
        visible = [m["label"], m["short_label"], m["subtitle"], m["description"],
                   m["terrain"]["label"], *(mk["label"] for mk in m["markers"]),
                   *(str(v) for r in m["info"] for v in r[:2])]
        # the shown models
        for la in m["layers"]:
            visible += [la["label"], la["short"], la["notes"], la["group_label"], la["tier_label"],
                        la["calibration"]["description"]]
        for r in m["values"]["references"] + m["values"]["baselines"]:
            visible += [r["label"], r["description"]] + ([r["calibration"]["description"]]
                                                          if r.get("calibration") else [])
        for a in m["points"]["attributes"]:
            visible += [a["label"], *a.get("categories", {}).values()]
        hits += [f"{iid}: {t[:80]!r}" for t in visible if bad.search(t)]
        hd = next(r for r in m["values"]["references"] if r["key"] == "HDHP")
        hits += [f"{iid}: HDHP-LAI called uncalibrated"] if "uncalibrated" in hd["description"] else []
    for g in eco.EcosenseSource().groups():
        hits += [f"group {g['key']}: {t!r}" for t in (g["label"], g["description"]) if bad.search(t)]
    report("texts: info rows, markers, terrain and point attributes in the paper's words",
           rows_ok, " · ".join(rows))
    report("texts: no internal or non-paper words in the visible texts", not hits,
           "; ".join(hits[:4]) or f"{len(ITEMS)} items and both groups clean")


def test_points() -> None:
    worst_pos, attr_bad, geo_bad, lines = 0.0, 0, 0, []
    for iid in ITEMS:
        lt, date = eco.parse_item_id(iid)
        d = CACHE / "items" / iid
        m = manifest(iid)
        xyz, attrs = fmt.read_points(d)
        st = est.load_trap_static(lt, CACHE, build=False)
        h = attrs["height"].astype(np.float64) * 50.0 / 255.0
        ground = attrs["ground"] == 1
        h_on, h_off = h[~ground], h[ground]
        q = m["points"]["position"]["scale"]
        inside = bool(np.all(np.abs(xyz[:, :2]) <= 11.0 + max(q)))
        # bins start at the cell ground: kept returns of a footprint lie >= g + 1 m (cut floor)
        fx = np.clip(np.floor((xyz[:, 0] + 11.0) / 2.0).astype(int), 0, 10)
        fy = np.clip(np.floor((xyz[:, 1] + 11.0) / 2.0).astype(int), 0, 10)
        gg = grids(iid)["ground"].astype(np.float64)
        above = xyz[~ground, 2] - gg[fy[~ground], fx[~ground]]
        geo_bad += int((above < 1.0 - q[2]).sum()) + (0 if inside else 1)
        lines.append(f"{lt} {date}: n {len(xyz):,}, ground share {ground.mean():.3f}, height of "
                     f"removed returns median {np.median(h_off):.2f} p99 {np.percentile(h_off, 99):.2f} "
                     f"max {h_off.max():.2f} m, kept min {h_on.min():.2f} max {h_on.max():.2f} m, "
                     f"kept z - g min {above.min():.3f} m")
        attr_bad += int(np.median(h_off) > 0.6) + int(h_on.max() > 50.0)
        if iid in GROUND_SAMPLES:                # full round trip against the source's arrays
            p = cube(iid)
            order = np.random.default_rng(zlib.crc32(iid.encode())).permutation(len(p.x))
            ref = np.column_stack([p.x, p.y, p.Z - st.z_ref])[order]
            worst_pos = max(worst_pos, float((np.abs(xyz - ref) / np.asarray(q)).max()))
            lo, hi = next(a for a in m["points"]["attributes"] if a["name"] == "intensity")["value_range"]
            exp = {"rgb": p.rgb, "return_number": p.return_number,
                   "number_of_returns": p.number_of_returns, "ground": p.ground.astype(np.uint8),
                   "intensity": fmt.scalar_to_uint8(p.intensity, lo, hi),
                   "height": fmt.scalar_to_uint8(np.clip(p.height, 0, 50), 0, 50)}
            for k, v in exp.items():
                attr_bad += int(not np.array_equal(attrs[k], v[order]))
    for s in lines:
        print("      " + s)
    report("points round trip via fmt.read_points (positions within 0.5 quantum, attributes exact)",
           worst_pos <= 0.5 + 1e-6 and attr_bad == 0,
           f"max position error {worst_pos:.3f} quantum; {attr_bad} attribute / height failures")
    report("points inside |x|,|y| <= 11; kept returns >= ground grid + 1 m in their footprint",
           geo_bad == 0, f"{geo_bad} violations")


def test_no_dtm() -> None:
    """Without the DTM: a missing trap cache fails clearly; a cached trap still prepares."""
    prepared()
    tmp = Path(tempfile.mkdtemp(prefix="eco_nodtm_", dir=CACHE.parent))
    orig = est.dtm_path
    est.dtm_path = lambda: Path("/nonexistent/__unreadable__/dtm.tif")
    try:
        try:
            est.load_trap_static("LT11", tmp)
            msg = None
        except est.StaticCacheError as e:
            msg = str(e)
        report("no DTM + no cache -> StaticCacheError with a clear message",
               msg is not None and "dtm.path" in msg and "build_all" in msg, (msg or "no error")[:160])
        dst = est.static_dir(tmp)
        dst.mkdir(parents=True)
        for f in est.static_paths("LT33", CACHE):
            shutil.copy(f, dst / f.name)
        out = eco.EcosenseSource().prepare("eco-LT33-2024-06-07", tmp)
        a = fmt.read_grids(out)
        b = grids("eco-LT33-2024-06-07")
        same = all(np.array_equal(a[k], b[k], equal_nan=True) for k in b)
        report("no DTM + cached trap -> prepare works, identical grids", same, str(out.name))
    finally:
        est.dtm_path = orig
        shutil.rmtree(tmp, ignore_errors=True)


def test_timing() -> None:
    st = prepared()
    for iid, s in st.items():
        sec = s.get("seconds")
        print(f"      {iid} ({ITEMS[iid]}): {s['points']:,} points, "
              f"{s['size_bytes'] / 1e6:.1f} MB, "
              + (f"{sec:.1f} s, peak RSS {s['maxrss_mb']:.0f} MB" if sec is not None else "reused"))
    secs = [s["seconds"] for s in st.values() if s.get("seconds") is not None]
    rss = [s["maxrss_mb"] for s in st.values() if s.get("maxrss_mb") is not None]
    report("prepare time per item < 20 s", all(x < 20 for x in secs),
           f"max {max(secs):.1f} s" if secs else "reused items (no timing)")
    report("peak RSS per item < 8 GB", all(x < 8192 for x in rss),
           f"max {max(rss):.0f} MB" if rss else "reused items")


TESTS = [test_catalog, test_layers, test_calibration_and_values, test_series, test_texts,
         test_references,
         test_all_trap_dates, test_geometry_static, test_window_bit_exact,
         test_ground_flag_model_input, test_ground_flag_near_tie, test_points, test_no_dtm,
         test_timing]


def main() -> int:
    global CACHE, REUSE
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.add_argument("--reuse", action="store_true", help="keep items already in the cache")
    a = ap.parse_args()
    CACHE, REUSE = a.cache, a.reuse or REUSE
    print(f"cache: {CACHE}")
    t = time.time()
    prepared()
    print(f"prepared {len(ITEMS)} items in {time.time() - t:.1f} s")
    failed = []
    for fn in TESTS:
        try:
            fn()
        except AssertionError:
            failed.append(fn.__name__)
        except Exception as e:                       # report and continue
            failed.append(fn.__name__)
            print(f"ERROR {fn.__name__}: {e.__class__.__name__}: {e}")
    n_ok = sum(ok for _, ok, _ in LOG)
    print(f"\n{n_ok}/{len(LOG)} checks passed" + (f"; failed: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
