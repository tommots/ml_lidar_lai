#!/usr/bin/env python
"""Checks of the virtual laser scanning against the real DJI Zenmuse L2 (paper: Methods, Virtual laser
scanning; Appendix app:vls; Table tab:vls).

1. Settings (vls_settings.json)
   The scanner of the virtual laser scanning, the HELIOS++ default model it was derived from, and the flight
   and pulse settings recorded with every scan run, checked to be identical over all stands.
2. Dead zone (dead_zone_ecosense.csv, dead_zone_scans.csv, dead_zone_trial.csv)
   The distribution of the 3D distance between consecutive returns of the same pulse, whose 1st percentile
   is the dead zone. Only complete pulses are used (all their returns present).
     real L2      16 litter-trap point clouds: L2_TRAPS (deciduous) on the first 2 leaf-on dates of June to
                  August and the first 2 leaf-off dates of December to February; one GPS time per pulse
     synthetic    the original scans (default 4 ns pulse) and the rescans (10 ns) of all 73 stands, and the
                  trial with 8, 10 and 12 ns on two stands; a 10 % time sample (whole GPS seconds with
                  floor(t) % 10 == 0), the pulses recovered from the scanner trajectory
3. Returns per pulse (returns_per_pulse_by_lai.csv)
   Returns per pulse, the shares of pulses with 1 to 5 returns and the ground returns per pulse (returns
   < THR_GROUND above ground), pooled per LAI bin over the interior prediction columns of the original and
   the rescanned stands (interior as in plot_point_density.py) and over the deciduous ECOSENSE trap-dates
   binned by HDHP-LAI (heights above the per-point DTM of configs/ecosense.yaml).
4. Scan geometry (scan_geometry.json)
   Where the simulated and the real L2 point. Synthetic: the off-nadir angle of sampled returns of two rescans,
   from the vector between the platform position at the return's GPS time (scan trajectory) and the return,
   split into its along-track and across-track components (HELIOS++ leaves the LAS scan angle at 0). Real: the
   LAS scan angle of the 16 litter-trap point clouds of the dead-zone check.
summary.json collects the values the manuscript quotes.

vls_settings.json also records the platform (key "platform"): the scanner mount of the HELIOS++ platform
copter_linearpath as used (-90 deg about x, from the platforms.xml of the HELIOS++ tree the scan image is built
from, read inside that image when docker is available) and the HELIOS++ default (175 deg, from the upstream merge
base); scan_geometry.json (check 4) shows that the mount points the L2 model to nadir, as on the ECOSENSE flights.
Both enter Table tab:vls. --settings-only writes these two files only.

Inputs (read-only; <helios> is the HELIOS++ tree VLS)
-----------------------------------------------------
    <helios>/scanner_custom.xml                        scanner of the original scans
    <helios>/python/helios/data/scanners_als.xml       HELIOS++ model dji-zenmuse-l2-non-repetitive (defaults)
    <helios>/python/helios/data/platforms.xml          platform copter_linearpath as scanned; the HELIOS++
                                                       default from git (merge base with HELIOS_UPSTREAM)
    <rescan root>/rescan_manifest.json, docker image helios-bench   the image of the rescans and its platform
    data/v1/checks/paired_stands.json                  the original scan of every stand (run folder name)
    data/v2/checks/v2_scans.json                       the rescan of every stand
    <run>/scan_report/metrics.json, rescan_ok.json, <stand>.log   flight, pulse and echo-window settings
    <VLS output>/penetration_test/pulse8|pulse10|pulse12/<stand>/<run>/   the trial scans
    data/validation/ecosense/cubes_littertraps_ext28/  the litter-trap point clouds (dead zone)
    runs/summary/point_density/counts_synthetic.csv.gz the prediction columns and their interior buffer
    ECOSENSE samples, seasons, trap groups and HDHP-LAI as in plot_point_density.py; the DTM of
    configs/ecosense.yaml (read when the caches are rebuilt; dtm.path must be readable)

Outputs (--outdir, default runs/summary/vls/)
---------------------------------------------
    vls_settings.json, scan_geometry.json, dead_zone_ecosense.csv, dead_zone_scans.csv, dead_zone_trial.csv,
    counts_scans.csv.gz and counts_ecosense_deciduous.csv.gz (caches, --recount),
    returns_per_pulse_by_lai.csv, summary.json

Run with the project env after scripts/plot_point_density.py (~20-30 min with 8 workers):
    python scripts/make_table_vls_checks.py [--recount] [--workers 8]
Only vls_settings.json and scan_geometry.json (~2 min):
    python scripts/make_table_vls_checks.py --settings-only
"""
from __future__ import annotations

import argparse
import glob
import json
import multiprocessing as mp
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
import plot_point_density as pdens       # noqa: E402  interior rule, seasons, ECOSENSE footprints, LAI bins

from ml_lidar_lai.utils import upstream as U  # noqa: E402
VLS = U.get("helios")   # the HELIOS++ tree (upstream location helios, src/ml_lidar_lai/utils/upstream.py)
SCANNER_XML = VLS / "scanner_custom.xml"
DEFAULT_XML = VLS / "python/helios/data/scanners_als.xml"
DEFAULT_ID = "dji-zenmuse-l2-non-repetitive"
PLATFORMS_REL = "python/helios/data/platforms.xml"
PLATFORM_ID = "copter_linearpath"            # helios/scripts/batch_scan.py: helios.platform_from_name(...)
HELIOS_UPSTREAM = "origin/alpha-doc"         # as in scripts/make_table_compute.py
SCAN_IMAGE = "helios-bench"                  # the docker image of the pulse10 rescans
# scan geometry: the stand of fig:mesh-to-point-cloud (10 m) and a 30 m stand of the pulse trial
GEOMETRY_STANDS = ("stand_6trees_all_dist5m_height10m_dens050_foliage060",
                   "stand_5trees_beechmaple_dist5m_height30m_dens050_res16_foliage067")
GEOMETRY_SAMPLE = 400_000                    # returns per stand
ORIG_ROOT = VLS / "example_notebooks/output/ml_data/spacing_13_68m"
TRIAL_ROOT = VLS / "example_notebooks/output/penetration_test"
TRIAL = ("pulse8", "pulse10", "pulse12")
import synthetic_data as SD  # noqa: E402  the synthetic datasets, read through the layout resolver
ORIG_RECORD = SD.record("v1", "paired_stands.json")      # the 4 ns scans of v1
RESCAN_RECORD = SD.record("v2", "v2_scans.json")         # the pulse10 re-scans of v2
COUNTS_SYN = REPO / "runs/summary/point_density/counts_synthetic.csv.gz"
DEFAULT_OUT = REPO / "runs/summary/vls"
LAS = Path("combined/combined_points_classified.las")
TRAJ = Path("combined/combined_trajectory.txt")

THR_GROUND = 1.8                 # m above ground
L2_TRAPS = ("LT11", "LT23", "LT44", "LT62")
SEP_QUANTILES = (0.01, 0.05, 0.25, 0.50)
NOR = [f"nor_{k}" for k in range(1, 6)]
COUNTS = ["n_ret", "n_pulse", "n_ground"] + NOR


# ── settings ────────────────────────────────────────────────────────────────
def scanner_attrs(path: Path, sid: str | None = None) -> dict:
    sc = [s for s in ET.parse(path).getroot().iter("scanner") if sid is None or s.get("id") == sid]
    if len(sc) != 1:
        raise SystemExit(f"{path}: {len(sc)} scanners with id {sid}")
    s = sc[0]
    keys = ["id", "optics", "wavelength_nm", "beamDivergence_rad", "pulseFreqs_Hz", "pulseLength_ns", "maxNOR",
            "accuracy_m", "rangeMin_m"]
    out = {k: s.get(k) for k in keys}
    fwf = s.find("FWFSettings")
    out["beamSampleQuality"] = fwf.get("beamSampleQuality") if fwf is not None else None
    out["winSize_ns"] = fwf.get("winSize_ns") if fwf is not None else None
    out["n_channels"] = len(s.findall("./channels/channel"))
    return out


def the_same(values: list[dict], what: str) -> dict:
    first = json.dumps(values[0], sort_keys=True)
    bad = [v for v in values if json.dumps(v, sort_keys=True) != first]
    if bad:
        raise SystemExit(f"{what} differ between runs: {values[0]} vs {bad[0]}")
    return values[0]


def orig_runs() -> dict[str, Path]:
    """The original scan run of every stand, as recorded by the dataset. The runs lie under ORIG_ROOT (some in
    sub-folders), not at the recorded paths, so they are found by stand and run folder name."""
    out = {}
    for r in json.loads(ORIG_RECORD.read_text()):
        run = Path(r["points_path"]).parent.parent.name
        hits = glob.glob(str(ORIG_ROOT / "**" / r["stand_id"] / run / LAS), recursive=True)
        if len(hits) != 1:
            raise SystemExit(f"{r['stand_id']}: {len(hits)} original scans of run {run}")
        out[r["stand_id"]] = Path(hits[0]).parents[1]
    return out


def rescan_runs() -> dict[str, Path]:
    return {k: Path(v["points_path"]).parents[1] for k, v in json.loads(RESCAN_RECORD.read_text())["stands"].items()}


def trial_runs() -> list[tuple[str, str, Path]]:
    out = []
    for v in TRIAL:
        for sd in sorted((TRIAL_ROOT / v).glob("stand_*")):
            runs = sorted(p for p in sd.iterdir() if (p / LAS).exists())
            out.append((v, sd.name, runs[-1]))
    return out


def hook_window(run: Path) -> float:
    """Echo-detection window (ns) that the channel-0 FWF hook logged for a run."""
    log = next((run / "scan_report").glob("*.log")).read_text(errors="replace")
    m = re.search(r"channel-0 FWF: (\{[^}]*\})", log)
    if not m:
        raise SystemExit(f"{run}: no FWF hook line in the scan log")
    return float(json.loads(m.group(1))["win_size_ns"])


def run_params(run: Path) -> dict:
    m = json.loads((run / "scan_report/metrics.json").read_text())
    out = {k: m["params"][k] for k in ("flight_z", "flight_speed", "strip_spacing", "pulse_freq", "strip_half_width",
                                       "clip_extent_xy")}
    out["n_strips"] = m["survey"]["n_strips"]
    return out


def settings(orig: dict, rescan: dict, trial: list) -> dict:
    ok = [json.loads((r / "scan_report/rescan_ok.json").read_text()) for r in rescan.values()]
    return dict(
        scanner_file=str(SCANNER_XML), scanner=scanner_attrs(SCANNER_XML),
        helios_default_file=str(DEFAULT_XML), helios_default=scanner_attrs(DEFAULT_XML, DEFAULT_ID),
        helios_default_window="winSize_ns = pulseLength_ns / 4 (helios/src/assetloading/XmlAssetsLoader.cpp)",
        flight_original=the_same([run_params(r) for r in orig.values()], "original flight settings"),
        flight_rescan=the_same([run_params(r) for r in rescan.values()], "rescan flight settings"),
        rescan_setting=the_same([{k: o[k] for k in ("pulse_ns", "window_ns", "channel0_fwf")} for o in ok],
                                "rescan pulse settings"),
        trial_window_ns={f"{v} {s}": hook_window(r) for v, s, r in trial},
        n_original=len(orig), n_rescan=len(rescan),
        platform=platform_settings())


# ── platform and scan geometry ──────────────────────────────────────────────
def platform_mount(xml: bytes, pid: str = PLATFORM_ID) -> dict:
    """Scanner mount of platform ``pid`` in a HELIOS++ platforms XML: offset and rotations in file order."""
    pl = [p for p in ET.fromstring(xml).iter("platform") if p.get("id") == pid]
    if len(pl) != 1:
        raise SystemExit(f"{len(pl)} platforms with id {pid}")
    m = pl[0].find("scannerMount")
    return dict(offset_m={k: float(m.get(k, 0)) for k in ("x", "y", "z")},
                rotations=[dict(axis=r.get("axis"), angle_deg=float(r.get("angle_deg"))) for r in m.findall("rot")],
                rotations_attr=m.get("rotations"))


def _git_helios(*args: str) -> bytes:
    return subprocess.run(["git", "-C", str(VLS), *args], check=True, capture_output=True).stdout


def image_platform_mount(image: str) -> dict:
    """The mount in the platforms.xml of the helios package installed in the scan image (needs docker)."""
    code = ("import helios, pathlib, sys; p = pathlib.Path(helios.__file__).parent / 'data' / 'platforms.xml'; "
            "print(p); sys.stdout.flush(); sys.stdout.buffer.write(p.read_bytes())")
    try:
        img_id = subprocess.run(["docker", "image", "inspect", "-f", "{{.Id}}", image], capture_output=True,
                                text=True, timeout=120, check=True).stdout.strip()
        r = subprocess.run(["docker", "run", "--rm", "--entrypoint", "/opt/conda/bin/python", image, "-c", code],
                           capture_output=True, timeout=600, check=True)
    except (OSError, subprocess.SubprocessError) as e:
        return dict(checked=False, reason=f"{type(e).__name__}: {e}"[:300])
    path, _, xml = r.stdout.partition(b"\n")
    return dict(checked=True, image=image, image_id=img_id, file=path.decode(), scanner_mount=platform_mount(xml))


def platform_settings() -> dict:
    """The platform as scanned, its HELIOS++ default, and the check that the scan image carries the former."""
    base = _git_helios("merge-base", "HEAD", HELIOS_UPSTREAM).decode().strip()
    used = platform_mount((VLS / PLATFORMS_REL).read_bytes())
    runs = json.loads((Path(json.loads(RESCAN_RECORD.read_text())["scan_root"]) / "rescan_manifest.json")
                      .read_text())["runs"]
    images = sorted({r["image_id"] for r in (runs if isinstance(runs, list) else runs.values())})
    img = image_platform_mount(SCAN_IMAGE)
    if img["checked"]:
        img["same_image_as_rescans"] = img["image_id"] in images
        if img["scanner_mount"] != used:
            raise SystemExit(f"scanner mount in image {SCAN_IMAGE} {img['scanner_mount']} != {VLS / PLATFORMS_REL} {used}")
    return dict(
        id=PLATFORM_ID, file=str(VLS / PLATFORMS_REL), scanner_mount=used,
        helios_default_file=f"git {base[:8]}:{PLATFORMS_REL}",
        helios_default_version=(f"{_git_helios('describe', '--tags', base).decode().strip()} of "
                                f"{_git_helios('log', '-1', '--format=%cs', base).decode().strip()}, "
                                f"merge base with {HELIOS_UPSTREAM}"),
        helios_default_scanner_mount=platform_mount(_git_helios("show", f"{base}:{PLATFORMS_REL}")),
        rescan_image_ids=images, image_check=img)


def _pct(v: np.ndarray) -> dict:
    return dict(mean=round(float(v.mean()), 2), **{f"p{k}": round(float(np.percentile(v, k)), 2) for k in (1, 50, 99)})


def offnadir_stats(run: Path, n: int = GEOMETRY_SAMPLE, seed: int = 0) -> dict:
    """Off-nadir angle of a random sample of the returns of one scan: the angle from the vertical of the vector
    from the platform position at the return's GPS time (nearest trajectory sample) to the return. Along- and
    across-track components only for returns emitted on the flight lines, which run along x."""
    import laspy
    rng = np.random.default_rng(seed)
    parts = []
    with laspy.open(run / LAS) as f:
        frac = min(1.0, n / f.header.point_count)
        for ch in f.chunk_iterator(5_000_000):
            k = rng.random(len(ch)) < frac
            parts.append(np.column_stack([np.asarray(ch.x)[k], np.asarray(ch.y)[k], np.asarray(ch.z)[k],
                                          np.asarray(ch.gps_time)[k]]))
    p = np.concatenate(parts)
    tr = load_trajectory(run / TRAJ)
    j = np.clip(np.searchsorted(tr[:, 3], p[:, 3]), 1, len(tr) - 1)
    j = np.where(np.abs(tr[j - 1, 3] - p[:, 3]) < np.abs(tr[j, 3] - p[:, 3]), j - 1, j)
    dx, dy, dz = p[:, 0] - tr[j, 0], p[:, 1] - tr[j, 1], tr[j, 2] - p[:, 2]
    vx, vy = np.gradient(tr[:, 0])[j], np.gradient(tr[:, 1])[j]
    line = np.abs(vx) > np.abs(vy)
    off = np.degrees(np.arctan2(np.hypot(dx, dy), dz))
    along = np.degrees(np.arctan2(dx[line] * np.sign(vx[line]), dz[line]))
    across = np.degrees(np.arctan2(dy[line], dz[line]))
    return dict(run=str(run), n_returns=int(len(p)), share_on_flight_lines=round(float(line.mean()), 4),
                max_time_gap_s=round(float(np.abs(tr[j, 3] - p[:, 3]).max()), 4),
                off_nadir_deg=dict(**_pct(off), max=round(float(off.max()), 2)),
                along_track_deg=_pct(along), across_track_deg=_pct(across))


def scan_angle_stats(paths: list[Path]) -> dict:
    """LAS scan angle of the returns of the real point clouds (point formats 6-10 store 0.006 deg units)."""
    import laspy
    a = []
    for p in paths:
        las = laspy.read(p)
        dims = set(las.point_format.dimension_names)
        a.append(np.asarray(las.scan_angle_rank, float) if "scan_angle_rank" in dims
                 else np.asarray(las.scan_angle, float) * 0.006)
    a = np.concatenate(a)
    return dict(n_clouds=len(paths), n_returns=int(a.size),
                scan_angle_deg=dict(**_pct(a), mean_abs=round(float(np.abs(a).mean()), 2),
                                    max_abs=round(float(np.abs(a).max()), 2)))


def scan_geometry(rescan: dict) -> dict:
    cubes = l2_cubes()
    eco = scan_angle_stats([c[3] for c in cubes])
    eco["clouds"] = [f"{d} {lt} ({s})" for s, d, lt, _ in cubes]
    return dict(synthetic={st: offnadir_stats(rescan[st]) for st in GEOMETRY_STANDS}, ecosense=eco,
                note="synthetic: off-nadir angle from the scan trajectory, HELIOS++ writes scan_angle 0; "
                     "ECOSENSE: LAS scan angle of the dead-zone clouds")


# ── consecutive-return separation (dead zone) ───────────────────────────────
def beams_by_gps(gps: np.ndarray) -> np.ndarray:
    """Pulse id per point for the real L2 data: every pulse has its own GPS time."""
    return np.unique(np.asarray(gps, np.float64), return_inverse=True)[1]


def beams_by_direction(gps: np.ndarray, x: np.ndarray, y: np.ndarray, z: np.ndarray,
                       traj: np.ndarray, gap_rad: float = 0.004) -> np.ndarray:
    """Pulse id per point for the multi-channel HELIOS++ output, whose 6 channels share one GPS time.

    All returns of one pulse are collinear with the scanner position at the pulse time. Within one GPS
    time, the unit directions from the scanner to the returns are projected on the group's widest spread
    axis, sorted, and split where consecutive projections differ by more than ``gap_rad`` (the channels
    are ~10.7 mrad apart, the returns of one pulse agree to < 1 mrad)."""
    gps = np.asarray(gps, np.float64)
    o = np.argsort(gps, kind="stable")
    g = gps[o]
    sx, sy, sz = (np.interp(g, traj[:, 3], traj[:, i]) for i in range(3))
    v = np.stack([np.asarray(x, np.float64)[o] - sx, np.asarray(y, np.float64)[o] - sy,
                  np.asarray(z, np.float64)[o] - sz], axis=1)
    u = v / np.linalg.norm(v, axis=1, keepdims=True)
    new_g = np.r_[True, g[1:] != g[:-1]]
    gid = np.cumsum(new_g) - 1
    start = np.flatnonzero(new_g)
    a = u - u[start][gid]
    mag = np.linalg.norm(a, axis=1)
    far = np.zeros(len(start), np.int64)
    order = np.lexsort((mag, gid))
    last = np.r_[np.flatnonzero(np.diff(gid[order])), len(order) - 1]
    far[gid[order][last]] = order[last]
    ax = a[far]
    n = np.linalg.norm(ax, axis=1)
    ax = np.where(n[:, None] > 0, ax / np.where(n > 0, n, 1)[:, None], 0.0)
    s = np.einsum("ij,ij->i", a, ax[gid])
    o2 = np.lexsort((s, gid))
    new_b = np.r_[True, (gid[o2][1:] != gid[o2][:-1]) | (np.diff(s[o2]) > gap_rad)]
    bid = np.empty(len(g), np.int64)
    bid[o2] = np.cumsum(new_b) - 1
    out = np.empty(len(g), np.int64)
    out[o] = bid
    return out


def echo_separations(beam, rn, nr, x, y, z) -> np.ndarray:
    """3D distances (m) between consecutive returns of the same pulse, complete pulses only (point count
    == number of returns, ranks 1..NOR), so that pulses cut by a clip create no spurious pairs."""
    beam, rn, nr = (np.asarray(a, np.int64) for a in (beam, rn, nr))
    if beam.size < 2:
        return np.zeros(0)
    o = np.lexsort((rn, beam))
    beam, rn, nr = beam[o], rn[o], nr[o]
    x, y, z = (np.asarray(a, np.float64)[o] for a in (x, y, z))
    starts = np.r_[0, np.flatnonzero(beam[1:] != beam[:-1]) + 1]
    cnt = np.diff(np.r_[starts, beam.size])
    ok = (cnt == nr[starts]) & (cnt >= 2) & (rn[starts] == 1) & (rn[starts + cnt - 1] == cnt)
    sel = np.repeat(ok, cnt)
    pair = sel[1:] & (beam[1:] == beam[:-1]) & (rn[1:] == rn[:-1] + 1)
    return np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2 + np.diff(z) ** 2)[pair]


def separation_stats(d: np.ndarray) -> dict:
    out = {f"sep_p{int(round(q * 100)):02d}": (float(np.quantile(d, q)) if d.size else np.nan) for q in SEP_QUANTILES}
    out["sep_lt1m"] = float((d < 1.0).mean()) if d.size else np.nan
    out["n_sep_pairs"] = int(d.size)
    return out


def load_trajectory(path: Path) -> np.ndarray:
    """HELIOS++ trajectory -> array (n, 4) of x, y, z and GPS time, sorted by time."""
    t = np.loadtxt(path, usecols=(0, 1, 2, 3))
    return t[np.argsort(t[:, 3], kind="stable")]


def l2_cubes() -> list[tuple[str, str, str, Path]]:
    from ml_lidar_lai.utils.config import load_config
    cfg = load_config(str(pdens.ECO_CFG))
    root, tmpl = Path(cfg["ecosense"]["cubes_root"]), cfg["ecosense"]["cube_filename_template"]
    sea = pdens.season_by_date()
    month = pd.to_datetime(sea["date"]).dt.month
    picks = {"leaf-on": sea[(sea["season"] == "leaf-on") & month.isin([6, 7, 8])]["date"].sort_values().head(2),
             "leaf-off": sea[(sea["season"] == "leaf-off") & month.isin([12, 1, 2])]["date"].sort_values().head(2)}
    return [(s, d, lt, root / f"clipped_cubes_{d.replace('-', '_')}" / tmpl.format(lt=lt))
            for s, dates in picks.items() for d in dates for lt in L2_TRAPS]


def _cube_seps(path: Path) -> np.ndarray:
    import laspy
    las = laspy.read(path)
    return echo_separations(beams_by_gps(las.gps_time), las.return_number, las.number_of_returns,
                            las.x, las.y, las.z).astype(np.float32)


# ── column counts ───────────────────────────────────────────────────────────
def column_counts(x, y, z, rn, nr, origins: np.ndarray) -> dict[str, np.ndarray]:
    """COUNTS per prediction column, on the stand's own 2 m footprint lattice (lower-left ``origins``)."""
    own = origins.min(axis=0)
    oi = np.rint((origins[:, 0] - own[0]) / pdens.CELL).astype(np.int64)
    oj = np.rint((origins[:, 1] - own[1]) / pdens.CELL).astype(np.int64)
    ni, nj = int(oi.max()) + 1, int(oj.max()) + 1
    lut = np.full(ni * nj, -1, np.int64)
    lut[oi * nj + oj] = np.arange(len(origins))
    ci, cj = pdens._floor_index(x, own[0]), pdens._floor_index(y, own[1])
    ok = (ci >= 0) & (ci < ni) & (cj >= 0) & (cj < nj)
    fp = np.full(len(x), -1, np.int64)
    fp[ok] = lut[ci[ok] * nj + cj[ok]]
    hit = fp >= 0
    first = np.asarray(rn) == 1
    nrc = np.clip(np.asarray(nr), 1, 5)

    def bc(mask):
        return np.bincount(fp[hit & mask], minlength=len(origins))

    out = {"n_ret": bc(np.ones(len(x), bool)), "n_pulse": bc(first), "n_ground": bc(np.asarray(z) < THR_GROUND)}
    out |= {f"nor_{k}": bc(first & (nrc == k)) for k in range(1, 6)}
    return out


def _scan_job(job: tuple) -> dict:
    """Separation statistics (10 % time sample) and, given ``origins``, column counts of one synthetic scan."""
    key, run, origins = job
    import laspy
    las = laspy.read(run / LAS)
    x, y, z = (np.asarray(a, np.float64) for a in (las.x, las.y, las.z))
    g = np.asarray(las.gps_time, np.float64)
    rn, nr = np.asarray(las.return_number), np.asarray(las.number_of_returns)
    out = {"key": key, "counts": column_counts(x, y, z, rn, nr, origins) if origins is not None else None}
    k = (np.floor(g).astype(np.int64) % 10) == 0
    beam = beams_by_direction(g[k], x[k], y[k], z[k], load_trajectory(run / TRAJ))
    out["sep"] = separation_stats(echo_separations(beam, rn[k], nr[k], x[k], y[k], z[k]))
    return out


_W: dict = {}


def _eco_chunk(paths: list[str]) -> list[dict]:
    from pyproj import Transformer
    tr = Transformer.from_crs(_W["cubes_crs"], _W["dtm_crs"], always_xy=True)
    rows = []
    for p in paths:
        with np.load(p, allow_pickle=False) as d:
            xyz, rn, nr = d["points_xyz"], d["points_return_number"], d["points_n_returns"]
            o, s = d["prediction_origin_world"], d["prediction_size_m"]
            g0, le, ln = float(d["sample_ground_z_world"]), float(d["lt_easting"]), float(d["lt_northing"])
        m = (xyz[:, 0] >= o[0]) & (xyz[:, 0] < o[0] + s[0]) & (xyz[:, 1] >= o[1]) & (xyz[:, 1] < o[1] + s[1])
        q = xyz[m].astype(np.float64)
        xt, yt = tr.transform(le + q[:, 0], ln + q[:, 1])
        gz = _W["dtm"].sample(np.asarray(xt), np.asarray(yt)).astype(np.float64)
        ok = np.isfinite(gz)                       # points without terrain height count nowhere
        zagl = q[:, 2] + g0 - gz
        first, nrc = (rn[m] == 1) & ok, np.clip(nr[m], 1, 5)
        row = {"sample_id": Path(p).stem, "n_ret": int(ok.sum()), "n_pulse": int(first.sum()),
               "n_ground": int((ok & (zagl < THR_GROUND)).sum()), "n_nodata": int((~ok).sum())}
        row |= {f"nor_{k}": int((first & (nrc == k)).sum()) for k in range(1, 6)}
        rows.append(row)
    return rows


def count_ecosense_deciduous(workers: int) -> pd.DataFrame:
    from ml_lidar_lai.utils.config import load_config
    from ml_lidar_lai.validation.dtm import load_dtm_from_cfg
    cfg = load_config(str(pdens.ECO_CFG))
    _W["dtm"], _W["dtm_crs"] = load_dtm_from_cfg(cfg)
    _W["cubes_crs"] = cfg["ecosense"]["cubes_crs"]
    groups = pd.read_csv(pdens.GROUPS_CSV)
    dec = set(groups.loc[groups["group"] == "deciduous", "lt"])
    files = [f for f in pdens.eco_sample_files() if Path(f).stem[:4] in dec]
    chunks = [files[i:i + 256] for i in range(0, len(files), 256)]
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
        return pd.DataFrame([r for part in ex.map(_eco_chunk, chunks) for r in part])


# ── tables ──────────────────────────────────────────────────────────────────
def pooled(d: pd.DataFrame) -> dict:
    s = d[COUNTS].sum()
    return {"n_columns": len(d), "rpp": s.n_ret / s.n_pulse, "ground_rpp": s.n_ground / s.n_pulse,
            **{f"share_nr{k}": s[f"nor_{k}"] / s.n_pulse for k in range(1, 6)}}


def by_lai(scans: pd.DataFrame, eco: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scan, d in scans.groupby("scan"):
        for b, g in d.assign(bin=pd.cut(d.label_lai, pdens.BINS, right=False, labels=pdens.LABS)).groupby("bin", observed=True):
            rows.append(dict(set=f"synthetic {scan}", bin=str(b), units=g.stand.nunique(), **pooled(g)))
    e = eco[eco.HDHP_sub.notna()]
    for b, g in e.assign(bin=pd.cut(e.HDHP_sub, pdens.BINS, right=False, labels=pdens.LABS)).groupby("bin", observed=True):
        seasons = g.groupby(["lt", "date"]).season.first().value_counts().to_dict()
        rows.append(dict(set="ECOSENSE deciduous", bin=str(b), units=g.groupby(["lt", "date"]).ngroups,
                         trap_dates_by_season=json.dumps(seasons), **pooled(g)))
    t = pd.DataFrame(rows)
    ref = t[t.set == "ECOSENSE deciduous"].set_index("bin").rpp
    t["rpp_ratio_to_ecosense"] = t.rpp / t.bin.map(ref)
    return t


def summary(sett, dz_eco, dz_scans, dz_trial, lai) -> dict:
    allc = dz_eco[dz_eco.cube.notna()]
    pooled_all = dz_eco[(dz_eco.season == "all") & dz_eco.cube.isna()].iloc[0]
    dz = {s: dz_scans[dz_scans.scan == s] for s in ("original", "rescan")}
    r = lai[lai.set != "ECOSENSE deciduous"].dropna(subset=["rpp_ratio_to_ecosense"])
    out = {
        "ecosense_dead_zone_m": round(float(pooled_all.sep_p01), 3),
        "ecosense_dead_zone_per_cloud_m": [round(float(allc.sep_p01.min()), 3), round(float(allc.sep_p01.max()), 3)],
        "ecosense_share_below_1m": round(float(pooled_all.sep_lt1m), 4),
        "ecosense_pairs": int(pooled_all.n_sep_pairs), "ecosense_clouds": int(len(allc)),
        **{f"{s}_dead_zone_m": [round(float(d.sep_p01.min()), 3), round(float(d.sep_p01.max()), 3)] for s, d in dz.items()},
        **{f"{s}_share_below_1m": [round(float(d.sep_lt1m.min()), 4), round(float(d.sep_lt1m.max()), 4)] for s, d in dz.items()},
        "trial_dead_zone_m": {v: [round(float(d.sep_p01.min()), 3), round(float(d.sep_p01.max()), 3)]
                              for v, d in dz_trial.groupby("variant")},
        "rpp_ratio_to_ecosense": {s: dict(zip(d.bin, d.rpp_ratio_to_ecosense.round(3))) for s, d in r.groupby("set")},
        "settings": {"scanner": sett["scanner"], "rescan": sett["rescan_setting"], "flight": sett["flight_rescan"]},
    }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--outdir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--recount", action="store_true", help="rebuild the caches (scans, ECOSENSE counts)")
    ap.add_argument("--settings-only", action="store_true",
                    help="write only vls_settings.json and scan_geometry.json")
    a = ap.parse_args()
    U.require("helios")
    a.outdir.mkdir(parents=True, exist_ok=True)
    orig, rescan, trial = orig_runs(), rescan_runs(), trial_runs()
    sett = settings(orig, rescan, trial)
    (a.outdir / "vls_settings.json").write_text(json.dumps(sett, indent=2) + "\n")
    geom = scan_geometry(rescan)
    (a.outdir / "scan_geometry.json").write_text(json.dumps(geom, indent=2) + "\n")
    if a.settings_only:
        print(json.dumps(sett["platform"], indent=1))
        print(json.dumps(geom, indent=1))
        print(f"wrote {a.outdir / 'vls_settings.json'} and {a.outdir / 'scan_geometry.json'}")
        return 0

    # synthetic scans: column counts of the interior columns and the dead zone, one pass per scan
    cs, dzs, dzt = a.outdir / "counts_scans.csv.gz", a.outdir / "dead_zone_scans.csv", a.outdir / "dead_zone_trial.csv"
    syn = pd.read_csv(COUNTS_SYN)
    syn = syn[syn["buffer_m"] >= np.where(syn["height_m"] >= pdens.TALL_M, pdens.BUFFER_TALL_M, pdens.BUFFER_M)]
    if a.recount or not (cs.exists() and dzs.exists() and dzt.exists()):
        cols = {st: d for st, d in syn.groupby("stand")}
        jobs = [(("original", st), run, cols[st][["x0", "y0"]].to_numpy() if st in cols else None) for st, run in orig.items()]
        jobs += [(("rescan", st), run, cols[st][["x0", "y0"]].to_numpy() if st in cols else None) for st, run in rescan.items()]
        jobs += [(("trial", f"{v}|{st}"), run, None) for v, st, run in trial]
        with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("fork")) as ex:
            res = list(ex.map(_scan_job, jobs))
        parts, dz_rows, tr_rows = [], [], []
        for r in res:
            scan, st = r["key"]
            if scan == "trial":
                v, st = st.split("|")
                tr_rows.append(dict(variant=v, stand=st, window_ns=sett["trial_window_ns"][f"{v} {st}"], **r["sep"]))
                continue
            dz_rows.append(dict(scan=scan, stand=st, **r["sep"]))
            if r["counts"] is not None:
                d = cols[st][["sample_id", "stand", "label_lai"]].copy()
                for k, v in r["counts"].items():
                    d[k] = v
                parts.append(d.assign(scan=scan))
        pd.concat(parts).to_csv(cs, index=False)
        pd.DataFrame(dz_rows).to_csv(dzs, index=False, float_format="%.6g")
        pd.DataFrame(tr_rows).to_csv(dzt, index=False, float_format="%.6g")

    # real L2: dead zone of the litter-trap point clouds
    dze = a.outdir / "dead_zone_ecosense.csv"
    if a.recount or not dze.exists():
        cubes = l2_cubes()
        with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("fork")) as ex:
            seps = list(ex.map(_cube_seps, [c[3] for c in cubes]))
        rows = [dict(season=s, date=d, lt=lt, cube=str(p), **separation_stats(x)) for (s, d, lt, p), x in zip(cubes, seps)]
        for s in ("leaf-on", "leaf-off"):
            rows.append(dict(season=s, n_clouds=sum(c[0] == s for c in cubes),
                             **separation_stats(np.concatenate([x for c, x in zip(cubes, seps) if c[0] == s]))))
        rows.append(dict(season="all", n_clouds=len(cubes), **separation_stats(np.concatenate(seps))))
        pd.DataFrame(rows).to_csv(dze, index=False, float_format="%.6g")

    # real L2: column counts of the deciduous traps, heights above the per-point DTM
    ce = a.outdir / "counts_ecosense_deciduous.csv.gz"
    if a.recount or not ce.exists():
        count_ecosense_deciduous(a.workers).to_csv(ce, index=False)
    eco = pdens.annotate_ecosense(pd.read_csv(ce))
    lai = by_lai(pd.read_csv(cs), eco)
    lai.to_csv(a.outdir / "returns_per_pulse_by_lai.csv", index=False, float_format="%.6g")
    summ = summary(sett, pd.read_csv(dze), pd.read_csv(dzs), pd.read_csv(dzt), lai)
    (a.outdir / "summary.json").write_text(json.dumps(summ, indent=2, default=str) + "\n")
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(json.dumps(summ, indent=1, default=str))
        print(lai.round(4).to_string(index=False))
    print(f"ECOSENSE points without terrain height: {int(eco.n_nodata.sum())}; wrote {a.outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
