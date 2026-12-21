#!/usr/bin/env python3
"""
Batch laser-scanning pipeline – headless version of the interactive notebook the scans were set up in.

Runs the full HELIOS pipeline (scene build → simulation → merge → analysis →
classified LAS) over many OBJ files, strictly one after another.

RAM isolation
─────────────
The VLS pipeline is extremely RAM-hungry and neither ``gc.collect()`` nor
freeing Python references reliably returns the C++/kd-tree allocations to the
OS. This script therefore runs every OBJ in its **own subprocess**: when the
worker exits, the kernel reclaims every byte. That is the equivalent of
killing and restarting the Jupyter kernel between files, done automatically.

Two modes
─────────
driver  (default)  discover/sort the OBJ list and spawn one worker per file
worker  (--worker) process exactly one OBJ, then exit

Usage (see run_batch_scan.sh for the Docker + tmux wrapper):

    # all 73 stands under done/ (incl. foliage_max75/), biggest first
    python scripts/batch_scan.py --sort size-desc

    # smallest first (good for a quick smoke test of the whole set)
    python scripts/batch_scan.py --sort size-asc

    # explicit list instead of auto-discovery
    python scripts/batch_scan.py --obj /path/a/forest_combined.obj \
                                       /path/b/forest_combined.obj

    # just show what would run, in order
    python scripts/batch_scan.py --sort size-desc --dry-run
"""

import argparse
import csv
import gc
import json
import multiprocessing
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import psutil

# Heavy imports (helios, laspy, matplotlib) are deferred to the worker so the
# driver process stays tiny and starts instantly.


# ── Defaults ──────────────────────────────────────────────────────────
# The folder searched for stand meshes when no --obj or --root is given (one sub-folder per stand).
DEFAULT_ROOT = os.environ.get("HELIOS_MESH_ROOT", "")
DEFAULT_PATTERN = "forest_combined.obj"
REPORT_SUBDIR = "scan_report"       # per-scan folder for figures + metrics
STATE_FILE = "batch_state.json"     # progress/resume bookkeeping
LOG_SUBDIR = "_batch_logs"          # per-file logs while a scan is running

# Marker the worker prints so the driver can locate the report folder.
METRICS_MARKER = "##METRICS_JSON="


# ═══════════════════════════════════════════════════════════════════════
# Helpers (straight from the notebook)
# ═══════════════════════════════════════════════════════════════════════

class ResourceMonitor:
    """Context manager that samples RSS (MB) and CPU-core usage."""

    def __init__(self, interval=0.5, max_rss_mb=None):
        self.interval = interval
        self.max_rss_mb = max_rss_mb
        self.ram_log = []
        self.cpu_log = []
        self.elapsed = 0.0
        self._stop = threading.Event()
        self._process = psutil.Process(os.getpid())

    def _sample(self):
        self._process.cpu_percent()
        t0 = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic() - t0
            rss_mb = self._process.memory_info().rss / 1e6
            self.ram_log.append((now, rss_mb))
            self.cpu_log.append((now, self._process.cpu_percent() / 100.0))
            # Log system-level available memory every ~30 s
            if len(self.ram_log) % max(1, int(30 / self.interval)) == 0:
                mem = psutil.virtual_memory()
                avail_gb = mem.available / 1e9
                total_gb = mem.total / 1e9
                print(
                    f"  [monitor] RSS={rss_mb/1e3:.1f} GB | "
                    f"System avail={avail_gb:.1f}/{total_gb:.1f} GB | "
                    f"Cache={mem.cached/1e9:.1f} GB",
                    flush=True,
                )
                if self.max_rss_mb and rss_mb > self.max_rss_mb:
                    print(
                        f"  WARNING: RSS {rss_mb:.0f} MB exceeds limit "
                        f"{self.max_rss_mb:.0f} MB",
                        flush=True,
                    )
            time.sleep(self.interval)

    def __enter__(self):
        self._t0 = time.monotonic()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self.elapsed = time.monotonic() - self._t0

    def summary(self, label=""):
        print(f"--- {label} ---")
        print(f"  Wall time:        {self.elapsed:.1f} s")
        print(f"  Peak RSS:         {self.peak_rss_mb:.1f} MB")
        print(f"  Peak CPU (cores): {self.peak_cpu_cores:.1f}")
        print(f"  Mean CPU (cores): {self.mean_cpu_cores:.1f}")
        print(f"  Samples:          {len(self.ram_log)}")

    # ── Aggregates, also used for the metrics JSON ────────────────────
    @property
    def peak_rss_mb(self):
        return max((rss for _, rss in self.ram_log), default=0.0)

    @property
    def mean_rss_mb(self):
        return (sum(rss for _, rss in self.ram_log) / len(self.ram_log)
                if self.ram_log else 0.0)

    @property
    def peak_cpu_cores(self):
        return max((c for _, c in self.cpu_log), default=0.0)

    @property
    def mean_cpu_cores(self):
        return (sum(c for _, c in self.cpu_log) / len(self.cpu_log)
                if self.cpu_log else 0.0)

    def stats(self):
        return {
            "wall_s": round(self.elapsed, 2),
            "peak_rss_mb": round(self.peak_rss_mb, 1),
            "peak_rss_gb": round(self.peak_rss_mb / 1e3, 2),
            "mean_rss_mb": round(self.mean_rss_mb, 1),
            "peak_cpu_cores": round(self.peak_cpu_cores, 2),
            "mean_cpu_cores": round(self.mean_cpu_cores, 2),
            "n_samples": len(self.ram_log),
            "sample_interval_s": self.interval,
        }

    def write_csv(self, path):
        """Dump the raw RSS/CPU time series so it can be re-plotted later."""
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t_s", "rss_mb", "cpu_cores"])
            for (t, rss), (_, cpu) in zip(self.ram_log, self.cpu_log):
                w.writerow([f"{t:.2f}", f"{rss:.1f}", f"{cpu:.3f}"])


def combine_leg_outputs(output_dir, combined_subdir="combined"):
    import laspy
    import numpy as np

    output_dir = Path(output_dir)
    combined_dir = output_dir / combined_subdir
    combined_dir.mkdir(exist_ok=True)

    las_files = sorted(output_dir.glob("leg*_points.la[sz]"))
    if not las_files:
        print("  No leg LAS files found – skipping LAS merge.")
    else:
        all_las = [laspy.read(f) for f in las_files]
        merged = laspy.LasData(all_las[0].header)
        for dim in all_las[0].point_format.dimension_names:
            merged[dim] = np.concatenate([las[dim] for las in all_las])
        ext = las_files[0].suffix
        merged_path = combined_dir / f"combined_points{ext}"
        merged.write(merged_path)
        total_pts = sum(len(las.points) for las in all_las)
        print(f"  Merged {len(las_files)} LAS -> {merged_path.name}  ({total_pts:,} pts)")

    traj_files = sorted(output_dir.glob("leg*_trajectory.txt"))
    if not traj_files:
        print("  No trajectory files found – skipping merge.")
    else:
        merged_traj = combined_dir / "combined_trajectory.txt"
        with open(merged_traj, "w") as out:
            for tf in traj_files:
                out.write(tf.read_text())
        n_lines = sum(1 for _ in open(merged_traj))
        print(f"  Merged {len(traj_files)} traj -> {merged_traj.name}  ({n_lines:,} lines)")

    return combined_dir


def fmt_bytes(n):
    return f"{n / 1e9:.2f} GB" if n >= 1e9 else f"{n / 1e6:.0f} MB"


def fmt_duration(seconds):
    if seconds is None:
        return "?"
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}h{m:02d}m{s:02d}s" if h else f"{m:d}m{s:02d}s"


def utcnow():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ═══════════════════════════════════════════════════════════════════════
# Classification constants
# ═══════════════════════════════════════════════════════════════════════

MATERIAL_NAMES = {0: "ground", 1: "leaf", 2: "wood"}
SPECIES_CODES = {
    "selected_european_beech": 1,   "selected_european_oak": 2,
    "selected_paper_birch": 3,      "selected_sycamore_maple": 4,
    "selected_silver_fir": 5,       "selected_scots_pine": 6,
}
SPECIES_NAMES = {
    0: "ground",
    1: "European beech",   2: "European oak",
    3: "Paper birch",      4: "Sycamore maple",
    5: "Silver fir",       6: "Scots pine",
}


# ═══════════════════════════════════════════════════════════════════════
# Worker: process a single OBJ
# ═══════════════════════════════════════════════════════════════════════

def step(msg):
    """Print a structured progress line (the driver prefixes the file index)."""
    print(f"  >> {msg}", flush=True)


def process_one_obj(
    path_input_obj: str,
    *,
    output_dir: Path,
    num_threads: int,
    flight_z: float,
    flight_speed: float,
    pulse_freq: int,
    strip_spacing: float,
    strip_half_width: float,
    with_ground: bool,
    ground_scale: float,
    clip_extent_xy: float,
    clip_z_max: float,
    path_input_csv: str | None,
    helios_dir: str,
    max_rss_mb: float | None = None,
):
    import helios
    import laspy
    import matplotlib
    matplotlib.use("Agg")  # headless backend – no display needed
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    import numpy as np
    import pandas as pd

    obj_path = Path(path_input_obj)
    obj_name = obj_path.parent.name
    obj_size = obj_path.stat().st_size

    metrics = {
        "stand": obj_name,
        "obj": str(obj_path),
        "obj_size_bytes": obj_size,
        "obj_size_gb": round(obj_size / 1e9, 3),
        "started_utc": utcnow(),
        "host": os.uname().nodename,
        "params": {
            "num_threads": num_threads,
            "flight_z": flight_z,
            "flight_speed": flight_speed,
            "pulse_freq": pulse_freq,
            "strip_spacing": strip_spacing,
            "strip_half_width": strip_half_width,
            "with_ground": with_ground,
            "ground_scale": ground_scale,
            "clip_extent_xy": clip_extent_xy,
            "clip_z_max": clip_z_max,
        },
        "stages": {},
    }

    # ── 1. Load scene ────────────────────────────────────────────────
    step(f"Loading OBJ ({fmt_bytes(obj_size)}) + building scene …")
    with ResourceMonitor(max_rss_mb=max_rss_mb) as mon_import:
        forest = helios.ScenePart.from_obj(path_input_obj)
        if with_ground:
            gp = helios.ScenePart.from_obj(
                f"{helios_dir}/data/sceneparts/basic/groundplane/groundplane.obj"
            ).scale(ground_scale)
            scene = helios.StaticScene(scene_parts=[gp, forest])
        else:
            scene = helios.StaticScene(scene_parts=[forest])
    mon_import.summary("OBJ import + scene build")
    metrics["stages"]["obj_import_scene_build"] = mon_import.stats()

    # ── 2. Build survey ──────────────────────────────────────────────
    step("Building survey …")
    scanner = helios.Scanner.from_xml(
        f"{helios_dir}/scanner_custom.xml",
        "dji-zenmuse-l2-non-repetitive_custom",
    )
    platform = helios.platform_from_name("copter_linearpath")
    survey = helios.Survey(scanner=scanner, platform=platform, scene=scene)
    survey.name = obj_name

    y_positions = np.arange(
        -strip_half_width, strip_half_width + strip_spacing, strip_spacing
    )
    for i, y in enumerate(y_positions):
        x = strip_half_width if (i % 2 == 0) else -strip_half_width
        survey.add_leg(x=-x, y=y, z=flight_z, speed_m_s=flight_speed,
                       pulse_frequency=pulse_freq)
        survey.add_leg(x= x, y=y, z=flight_z, speed_m_s=flight_speed,
                       pulse_frequency=pulse_freq)
    print(f"  Survey: {len(survey.legs)} legs, y [{y_positions[0]}, {y_positions[-1]}] m")
    metrics["survey"] = {
        "n_legs": len(survey.legs),
        "y_min": float(y_positions[0]),
        "y_max": float(y_positions[-1]),
        "n_strips": len(y_positions),
    }

    # ── 3. Simulate ──────────────────────────────────────────────────
    step("Running simulation …")
    exec_settings = helios.ExecutionSettings(
        num_threads=num_threads,
        kdt_geom_num_threads=num_threads,
    )
    with ResourceMonitor(max_rss_mb=max_rss_mb) as mon_sim:
        output_path = survey.run(
            execution_settings=exec_settings,
            output_dir=str(output_dir),
            verbosity=helios.LogVerbosity.VERBOSE,
            format=helios.OutputFormat.LAS,
        )
    mon_sim.summary("Simulation")
    print(f"  Total wall time  : {mon_import.elapsed + mon_sim.elapsed:.1f} s")
    print(f"  Output directory : {output_path}")
    metrics["stages"]["simulation"] = mon_sim.stats()
    metrics["output_path"] = str(output_path)

    # ── The per-scan report folder lives inside this scan's output ───
    report_dir = Path(output_path) / REPORT_SUBDIR
    report_dir.mkdir(parents=True, exist_ok=True)
    print(f"  Report directory : {report_dir}", flush=True)

    mon_import.write_csv(report_dir / "resources_obj_import.csv")
    mon_sim.write_csv(report_dir / "resources_simulation.csv")

    # ── 4. Combine legs ──────────────────────────────────────────────
    step("Combining leg outputs …")
    with ResourceMonitor(max_rss_mb=max_rss_mb) as mon_merge:
        combined_dir = combine_leg_outputs(output_path)
    metrics["stages"]["combine_legs"] = mon_merge.stats()

    # ── 5. Save resource-usage plots ─────────────────────────────────
    step("Saving resource-usage plots …")
    fig, axes = plt.subplots(2, 2, figsize=(14, 7), sharex="col")
    for col, (label, mon) in enumerate([
        ("OBJ import + scene build", mon_import),
        ("Simulation", mon_sim),
    ]):
        t_ram, rss = zip(*mon.ram_log)
        axes[0, col].plot(t_ram, rss)
        axes[0, col].set_ylabel("RSS (MB)")
        axes[0, col].set_title(f"{label} – peak {mon.peak_rss_mb/1e3:.1f} GB")

        t_cpu, cores = zip(*mon.cpu_log)
        axes[1, col].plot(t_cpu, cores, color="tab:orange")
        axes[1, col].axhline(num_threads, ls="--", color="tab:red", alpha=0.5,
                              label=f"Limit ({num_threads} cores)")
        axes[1, col].set_xlabel("Time (s)")
        axes[1, col].set_ylabel("Cores used")
        axes[1, col].legend()
    fig.suptitle(
        f"{obj_name} – total wall time: {mon_import.elapsed + mon_sim.elapsed:.1f} s",
        fontsize=12,
    )
    plt.tight_layout()
    fig.savefig(report_dir / f"{obj_name}_resources.png", dpi=150)
    plt.close(fig)

    # ── 6. Load + clip combined point cloud ──────────────────────────
    step("Loading combined point cloud …")
    las_path = next(combined_dir.glob("combined_points.la[sz]"))
    las = laspy.read(las_path)

    pos = np.stack([np.array(las.x), np.array(las.y), np.array(las.z)], axis=1)
    cls = np.array(las.classification)
    gps = np.array(las.gps_time)
    amp = np.array(las["heliosAmplitude"])

    print(f"  Loaded {len(pos):,} points from {las_path}")
    n_raw = len(pos)

    half = clip_extent_xy / 2.0
    clip_mask = (
        (pos[:, 0] >= -half) & (pos[:, 0] <= half) &
        (pos[:, 1] >= -half) & (pos[:, 1] <= half) &
        (pos[:, 2] <= clip_z_max)
    )
    pos = pos[clip_mask]
    cls = cls[clip_mask]
    gps = gps[clip_mask]
    amp = amp[clip_mask]
    print(f"  After clipping: {len(pos):,} points")
    metrics["points"] = {"raw": int(n_raw), "clipped": int(len(pos))}
    metrics["combined_las"] = str(las_path)

    # ── 7. Decode classification ─────────────────────────────────────
    step("Decoding classification …")
    material_ids = cls // 10
    tree_ids = cls % 10

    if path_input_csv is not None:
        csv_path = Path(path_input_csv)
    else:
        obj_dir = obj_path.parent
        csv_files = sorted(obj_dir.glob("*.csv"))
        if len(csv_files) == 0:
            raise FileNotFoundError(f"No CSV file found in {obj_dir}")
        if len(csv_files) > 1:
            raise RuntimeError(
                f"Multiple CSV files in {obj_dir}, set --csv explicitly: "
                + ", ".join(f.name for f in csv_files)
            )
        csv_path = csv_files[0]
        print(f"  Auto-discovered CSV: {csv_path}")

    csv_df = pd.read_csv(csv_path)
    csv_df["species_clean"] = (
        csv_df["species"].str.replace(" ", "_").str.replace("-", "_").str.lower()
    )
    fid_to_species_code = {
        int(row["fid"]): SPECIES_CODES[row["species_clean"]]
        for _, row in csv_df.iterrows()
    }
    species_ids = np.array([fid_to_species_code.get(int(tid), 0) for tid in tree_ids])

    materials_present = sorted(set(MATERIAL_NAMES.get(m, "?") for m in np.unique(material_ids)))
    species_present = sorted(set(SPECIES_NAMES.get(s, "?") for s in np.unique(species_ids)))
    print(f"  Material classes : {materials_present}")
    print(f"  Species          : {species_present}")
    print(f"  Tree instances   : {sorted(np.unique(tree_ids))}")
    metrics["csv"] = str(csv_path)
    metrics["materials_present"] = materials_present
    metrics["species_present"] = species_present
    metrics["tree_ids_present"] = [int(t) for t in np.unique(tree_ids)]

    # ── 8. Analysis plots ────────────────────────────────────────────
    step("Generating analysis plots …")

    MAX_PLOT_PTS = 300_000
    rng = np.random.default_rng(42)
    if len(pos) > MAX_PLOT_PTS:
        idx = rng.choice(len(pos), MAX_PLOT_PTS, replace=False)
    else:
        idx = np.arange(len(pos))

    pos_s = pos[idx]
    gps_s = gps[idx]
    material_s = material_ids[idx]
    species_s = species_ids[idx]
    tree_s = tree_ids[idx]

    ISO_ELEV, ISO_AZIM = 30, -60

    def iso_scatter(ax, x, y, z, c, cmap, norm, title, legend_labels=None):
        sc = ax.scatter(x, y, z, c=c, cmap=cmap, norm=norm,
                        s=0.15, alpha=0.6, rasterized=True)
        ax.view_init(elev=ISO_ELEV, azim=ISO_AZIM)
        ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
        ax.set_title(title, fontsize=13)
        if legend_labels is not None:
            handles = [plt.Line2D([0], [0], marker="o", ls="", markersize=6,
                                  color=cmap(norm(val)))
                       for val in sorted(legend_labels)]
            labels = [legend_labels[v] for v in sorted(legend_labels)]
            ax.legend(handles, labels, loc="upper left", fontsize=8,
                      markerscale=1.2, framealpha=0.8)
        return sc

    # ── Orthogonal projections ──
    fig, axes = plt.subplots(3, 2, figsize=(14, 18))
    planes = [
        ("X", "Y", 0, 1, 2),
        ("X", "Z", 0, 2, 1),
        ("Y", "Z", 1, 2, 0),
    ]
    for row, (xlab, ylab, ix, iy, idepth) in enumerate(planes):
        sc = axes[row, 0].scatter(pos_s[:, ix], pos_s[:, iy], s=0.1,
                                   c=gps_s, cmap="viridis", rasterized=True)
        axes[row, 0].set(xlabel=xlab, ylabel=ylab, title=f"{xlab}-{ylab}  (GPS time)")
        axes[row, 0].set_aspect("equal", "box")
        fig.colorbar(sc, ax=axes[row, 0], label="GPS time")

        dlabel = ["X", "Y", "Z"][idepth]
        sc = axes[row, 1].scatter(pos_s[:, ix], pos_s[:, iy], s=0.1,
                                   c=pos_s[:, idepth], cmap="viridis", rasterized=True)
        axes[row, 1].set(xlabel=xlab, ylabel=ylab, title=f"{xlab}-{ylab}  (colored by {dlabel})")
        axes[row, 1].set_aspect("equal", "box")
        fig.colorbar(sc, ax=axes[row, 1], label=dlabel)
    plt.tight_layout()
    fig.savefig(report_dir / f"{obj_name}_projections.png", dpi=150)
    plt.close(fig)

    # ── Material ──
    mat_cmap = mcolors.ListedColormap(["#7f7f7f", "#2ca02c", "#8c564b"])
    mat_norm = mcolors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5], mat_cmap.N)
    mat_legend = {k: v for k, v in MATERIAL_NAMES.items()
                  if k in np.unique(material_s)}
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection="3d")
    iso_scatter(ax, pos_s[:, 0], pos_s[:, 1], pos_s[:, 2],
                c=material_s, cmap=mat_cmap, norm=mat_norm,
                title="Material type", legend_labels=mat_legend)
    plt.tight_layout()
    fig.savefig(report_dir / f"{obj_name}_material.png", dpi=150)
    plt.close(fig)

    # ── Species ──
    sp_colors = ["#7f7f7f", "#1f77b4", "#ff7f0e", "#2ca02c",
                 "#d62728", "#9467bd", "#bcbd22"]
    sp_cmap = mcolors.ListedColormap(sp_colors)
    sp_norm = mcolors.BoundaryNorm(
        [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5], sp_cmap.N
    )
    sp_legend = {k: v for k, v in SPECIES_NAMES.items() if k in np.unique(species_s)}
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection="3d")
    iso_scatter(ax, pos_s[:, 0], pos_s[:, 1], pos_s[:, 2],
                c=species_s, cmap=sp_cmap, norm=sp_norm,
                title="Tree species", legend_labels=sp_legend)
    plt.tight_layout()
    fig.savefig(report_dir / f"{obj_name}_species.png", dpi=150)
    plt.close(fig)

    # ── Tree instance ──
    # Use only the tree ids actually present in the (subsampled) cloud, and
    # remap them to dense indices 0..N-1 so the colormap size and the
    # BoundaryNorm bin count always match. Without this, non-contiguous fids
    # — e.g. when a tree died in growpy and produced no scannable returns —
    # raise "n color bins ... but ncolors = m".
    unique_trees = sorted(int(t) for t in np.unique(tree_s))
    tree_to_idx = {tid: i for i, tid in enumerate(unique_trees)}
    tree_idx = np.array([tree_to_idx[int(t)] for t in tree_s])

    # plt.get_cmap, not plt.cm.get_cmap — the latter was removed in matplotlib 3.9
    _tab10 = plt.get_cmap("tab10")
    inst_colors = []
    for tid in unique_trees:
        if tid == 0:
            inst_colors.append("#7f7f7f")             # ground = gray
        else:
            inst_colors.append(_tab10((tid - 1) % 10))
    tree_cmap = mcolors.ListedColormap(inst_colors)
    tree_norm = mcolors.BoundaryNorm(
        np.arange(-0.5, len(unique_trees) + 0.5, 1), tree_cmap.N
    )
    tree_legend = {tree_to_idx[tid]: ("ground" if tid == 0 else f"tree {tid:02d}")
                   for tid in unique_trees}

    missing_fids = sorted(set(fid_to_species_code) - set(unique_trees))
    if missing_fids:
        print(f"  Warning: fid(s) {missing_fids} declared in CSV are not present "
              f"in the point cloud and are omitted from the tree-instance plot.")
    metrics["missing_fids"] = missing_fids

    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection="3d")
    iso_scatter(ax, pos_s[:, 0], pos_s[:, 1], pos_s[:, 2],
                c=tree_idx, cmap=tree_cmap, norm=tree_norm,
                title="Tree instance", legend_labels=tree_legend)
    plt.tight_layout()
    fig.savefig(report_dir / f"{obj_name}_tree_instance.png", dpi=150)
    plt.close(fig)

    # ── 9. Write classified LAS ──────────────────────────────────────
    step("Writing classified LAS …")
    new_header = laspy.LasHeader(
        point_format=las.header.point_format.id,
        version=las.header.version,
    )
    new_header.scales = las.header.scales
    new_header.offsets = las.header.offsets

    out_las = laspy.LasData(new_header)
    out_las.x = pos[:, 0]
    out_las.y = pos[:, 1]
    out_las.z = pos[:, 2]
    out_las.classification = cls
    out_las.gps_time = gps

    skip_dims = {"X", "Y", "Z", "x", "y", "z", "classification", "gps_time"}
    for dim in las.point_format.standard_dimension_names:
        if dim not in skip_dims:
            src = np.array(las[dim])
            if len(src) != len(pos):
                src = src[clip_mask]
            out_las[dim] = src

    for name in las.point_format.extra_dimension_names:
        if name == "ExtraBytes":
            continue
        arr = np.array(las[name])
        if len(arr) != len(pos):
            arr = arr[clip_mask]
        out_las.add_extra_dim(laspy.ExtraBytesParams(name=name, type=arr.dtype))
        out_las[name] = arr

    out_las.add_extra_dim(laspy.ExtraBytesParams(name="class_material", type=np.uint8))
    out_las.add_extra_dim(laspy.ExtraBytesParams(name="class_fid", type=np.uint8))
    out_las.add_extra_dim(laspy.ExtraBytesParams(name="class_species", type=np.uint8))

    out_las["class_material"] = material_ids.astype(np.uint8)
    out_las["class_fid"] = tree_ids.astype(np.uint8)
    out_las["class_species"] = species_ids.astype(np.uint8)

    out_path = las_path.parent / f"{las_path.stem}_classified{las_path.suffix}"
    out_las.write(out_path)
    print(f"  Wrote {len(out_las.points):,} classified points to {out_path}")
    metrics["points"]["written"] = int(len(out_las.points))
    metrics["classified_las"] = str(out_path)

    # ── 10. Finalize metrics ─────────────────────────────────────────
    metrics["finished_utc"] = utcnow()
    metrics["totals"] = {
        "wall_s": round(sum(s["wall_s"] for s in metrics["stages"].values()), 2),
        "peak_rss_mb": round(max(s["peak_rss_mb"] for s in metrics["stages"].values()), 1),
        "peak_rss_gb": round(max(s["peak_rss_gb"] for s in metrics["stages"].values()), 2),
    }
    metrics_path = report_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"  Metrics written to {metrics_path}")

    # Tell the driver where the report landed so it can file the log there.
    print(f"{METRICS_MARKER}{metrics_path}", flush=True)

    step("DONE ✓")
    return metrics


def run_worker(args):
    """--worker mode: process exactly one OBJ, then exit (RAM is reclaimed)."""
    process_one_obj(
        path_input_obj=args.worker,
        output_dir=Path(args.output_dir),
        num_threads=args.threads,
        flight_z=args.flight_z,
        flight_speed=args.flight_speed,
        pulse_freq=args.pulse_freq,
        strip_spacing=args.strip_spacing,
        strip_half_width=args.strip_half_width,
        with_ground=args.with_ground,
        ground_scale=args.strip_half_width,
        clip_extent_xy=2 * args.strip_half_width,
        clip_z_max=args.clip_z_max,
        path_input_csv=args.csv,
        helios_dir=args.helios_dir,
        max_rss_mb=args.max_rss_gb * 1e3 if args.max_rss_gb else None,
    )
    return 0


# ═══════════════════════════════════════════════════════════════════════
# Driver: discovery, ordering, sequential subprocess execution
# ═══════════════════════════════════════════════════════════════════════

def discover_objs(roots, pattern):
    """Recursively find every `pattern` file under each root."""
    found = []
    seen = set()
    for root in roots:
        root = Path(root).resolve()
        if not root.is_dir():
            print(f"WARNING: root is not a directory, skipping: {root}", file=sys.stderr)
            continue
        for p in sorted(root.rglob(pattern)):
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                found.append(rp)
    return found


def order_objs(objs, sort_mode):
    """Return objs ordered by the requested criterion."""
    if sort_mode == "none":
        return list(objs)
    if sort_mode == "name":
        return sorted(objs, key=lambda p: str(p))
    reverse = sort_mode == "size-desc"
    return sorted(objs, key=lambda p: p.stat().st_size, reverse=reverse)


def load_state(state_path):
    if state_path.exists():
        try:
            return json.loads(state_path.read_text())
        except (json.JSONDecodeError, OSError) as e:
            print(f"WARNING: could not read {state_path} ({e}); starting fresh.",
                  file=sys.stderr)
    return {"runs": [], "results": {}}


def save_state(state_path, state):
    tmp = state_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(state_path)


def build_worker_cmd(args, obj_path):
    cmd = [
        sys.executable, str(Path(__file__).resolve()),
        "--worker", str(obj_path),
        "--output-dir", str(args.output_dir),
        "--threads", str(args.threads),
        "--flight-z", str(args.flight_z),
        "--flight-speed", str(args.flight_speed),
        "--pulse-freq", str(args.pulse_freq),
        "--strip-spacing", str(args.strip_spacing),
        "--strip-half-width", str(args.strip_half_width),
        "--clip-z-max", str(args.clip_z_max),
        "--helios-dir", str(args.helios_dir),
    ]
    if not args.with_ground:
        cmd.append("--no-ground")
    if args.csv:
        cmd += ["--csv", args.csv]
    if args.max_rss_gb:
        cmd += ["--max-rss-gb", str(args.max_rss_gb)]
    return cmd


def sample_process_tree(pid, stop_event, samples, interval=0.5):
    """Sample a worker's RSS from *outside* that worker.

    The in-worker ResourceMonitor is a Python thread, so it is starved
    whenever HELIOS holds the GIL inside a long C++ call — the OBJ import
    typically yields only 2 samples in 4 minutes, which makes its reported
    peak meaningless. Sampling from the driver sidesteps the worker's GIL
    entirely and gives a complete, trustworthy RSS trace for the whole
    worker lifetime, including scene build.
    """
    try:
        proc = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return
    t0 = time.monotonic()
    while not stop_event.is_set():
        try:
            rss = proc.memory_info().rss
            for child in proc.children(recursive=True):
                try:
                    rss += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            samples.append((time.monotonic() - t0, rss / 1e6))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return
        stop_event.wait(interval)


def run_one_subprocess(cmd, log_path, timeout_s=None):
    """Run a worker, streaming its output to both the console and log_path.

    Returns (returncode, metrics_json_path_or_None, elapsed_seconds, rss_samples).
    """
    env = dict(os.environ, PYTHONUNBUFFERED="1", MPLBACKEND="Agg")
    t0 = time.monotonic()
    metrics_path = None
    timed_out = False

    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1, env=env, start_new_session=True,
    )

    # GIL-immune RSS trace, sampled from this (driver) process.
    rss_samples = []
    sampler_stop = threading.Event()
    sampler = threading.Thread(
        target=sample_process_tree, args=(proc.pid, sampler_stop, rss_samples),
        daemon=True,
    )
    sampler.start()

    def _kill_on_timeout():
        nonlocal timed_out
        timed_out = True
        print(f"\n  !! Timeout after {fmt_duration(timeout_s)} – terminating worker.",
              flush=True)
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            time.sleep(20)
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass

    timer = threading.Timer(timeout_s, _kill_on_timeout) if timeout_s else None
    if timer:
        timer.daemon = True
        timer.start()

    try:
        with open(log_path, "w") as lf:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                lf.write(line)
                if line.startswith(METRICS_MARKER):
                    metrics_path = line[len(METRICS_MARKER):].strip()
        proc.wait()
    except KeyboardInterrupt:
        print("\n  Interrupted – terminating worker …", flush=True)
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=30)
        except (ProcessLookupError, PermissionError, subprocess.TimeoutExpired):
            pass
        raise
    finally:
        if timer:
            timer.cancel()
        sampler_stop.set()
        sampler.join(timeout=5)

    rc = -9 if timed_out else proc.returncode
    return rc, metrics_path, time.monotonic() - t0, rss_samples


def run_driver(args):
    # ── Collect the OBJ list ─────────────────────────────────────────
    if args.obj:
        objs = [Path(p).resolve() for p in args.obj]
        missing = [p for p in objs if not p.is_file()]
        if missing:
            for m in missing:
                print(f"ERROR: OBJ file not found: {m}", file=sys.stderr)
            return 1
        source_desc = f"explicit list ({len(objs)} file(s))"
    else:
        if not args.root:
            print("ERROR: give --obj or --root, or set HELIOS_MESH_ROOT", file=sys.stderr)
            return 1
        objs = discover_objs(args.root, args.pattern)
        if not objs:
            print(f"ERROR: no '{args.pattern}' found under: "
                  f"{', '.join(str(r) for r in args.root)}", file=sys.stderr)
            return 1
        source_desc = (f"auto-discovered '{args.pattern}' under "
                       + ", ".join(str(r) for r in args.root))

    objs = order_objs(objs, args.sort)
    if args.limit:
        objs = objs[:args.limit]

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = output_dir / LOG_SUBDIR
    log_dir.mkdir(exist_ok=True)
    state_path = output_dir / STATE_FILE
    state = load_state(state_path)

    # ── Resume: which stands are already done? ────────────────────────
    done_before = {k for k, v in state["results"].items() if v.get("status") == "done"}
    if args.force:
        pending = list(objs)
        skipped = []
    else:
        pending = [p for p in objs if str(p) not in done_before]
        skipped = [p for p in objs if str(p) in done_before]

    total_bytes = sum(p.stat().st_size for p in pending)

    # ── Banner ────────────────────────────────────────────────────────
    print("=" * 78)
    print(f"HELIOS batch scan – {len(pending)} file(s) to process"
          + (f", {len(skipped)} already done (skipped)" if skipped else ""))
    print(f"  Source        : {source_desc}")
    print(f"  Order         : {args.sort}")
    print(f"  Output dir    : {output_dir}")
    print(f"  State file    : {state_path}")
    print(f"  Threads       : {args.threads}   (system cores: {multiprocessing.cpu_count()})")
    mem = psutil.virtual_memory()
    print(f"  Memory visible: {mem.total/1e9:.0f} GB total, {mem.available/1e9:.0f} GB available")
    print(f"  Ground plane  : {'yes' if args.with_ground else 'no'}")
    print(f"  Strip spacing : {args.strip_spacing} m,  half-width {args.strip_half_width} m")
    print(f"  Flight        : z={args.flight_z} m, v={args.flight_speed} m/s, "
          f"{args.pulse_freq} Hz")
    print(f"  Isolation     : one subprocess per OBJ (RAM fully reclaimed between files)")
    print(f"  Total input   : {fmt_bytes(total_bytes)}")
    print("-" * 78)
    for i, p in enumerate(pending):
        print(f"  {i+1:3d}. {fmt_bytes(p.stat().st_size):>9}  {p.parent.name}")
    if skipped:
        print("-" * 78)
        print(f"  Skipping {len(skipped)} already-completed stand(s) "
              f"(use --force to re-scan):")
        for p in skipped:
            print(f"       {p.parent.name}")
    print("=" * 78, flush=True)

    if args.dry_run:
        print("Dry run – nothing executed.")
        return 0
    if not pending:
        print("Nothing to do.")
        return 0

    run_record = {
        "started_utc": utcnow(),
        "n_files": len(pending),
        "sort": args.sort,
        "argv": sys.argv,
    }
    state["runs"].append(run_record)
    save_state(state_path, state)

    # ── Sequential execution ─────────────────────────────────────────
    timeout_s = args.timeout_min * 60 if args.timeout_min else None
    t_batch0 = time.monotonic()
    bytes_done = 0
    failed = []
    interrupted = False

    for i, obj_path in enumerate(pending):
        stand = obj_path.parent.name
        size = obj_path.stat().st_size
        header = f"[{i+1}/{len(pending)}] {stand}"
        print("\n" + "=" * 78)
        print(f"{header}  ({fmt_bytes(size)})")
        print(f"  started {utcnow()}")
        print("=" * 78, flush=True)

        log_path = log_dir / f"{stand}.log"
        entry = {
            "stand": stand,
            "obj": str(obj_path),
            "obj_size_bytes": size,
            "status": "running",
            "started_utc": utcnow(),
            "log": str(log_path),
        }
        state["results"][str(obj_path)] = entry
        save_state(state_path, state)

        try:
            rc, metrics_path, elapsed, rss_samples = run_one_subprocess(
                build_worker_cmd(args, obj_path), log_path, timeout_s
            )
        except KeyboardInterrupt:
            entry.update(status="interrupted", finished_utc=utcnow())
            save_state(state_path, state)
            interrupted = True
            break

        entry["finished_utc"] = utcnow()
        entry["duration_s"] = round(elapsed, 1)
        entry["duration_hms"] = fmt_duration(elapsed)
        entry["returncode"] = rc

        # Externally-measured peak: trustworthy even when the worker's own
        # sampler was GIL-starved during the C++ OBJ import.
        peak_ext_gb = (max(r for _, r in rss_samples) / 1e3) if rss_samples else None
        if peak_ext_gb is not None:
            entry["peak_rss_gb_external"] = round(peak_ext_gb, 2)
            entry["rss_samples"] = len(rss_samples)
            print(f"  Peak RSS (measured by driver): {peak_ext_gb:.1f} GB "
                  f"over {len(rss_samples)} samples")

        if rc == 0 and metrics_path:
            entry["status"] = "done"
            entry["report_dir"] = str(Path(metrics_path).parent)
            entry["metrics"] = str(metrics_path)
            # File the streamed log alongside the figures + metrics.
            try:
                shutil.copy2(log_path, Path(metrics_path).parent / f"{stand}.log")
            except OSError as e:
                print(f"  Warning: could not copy log into report dir: {e}")
            # Full-lifetime RSS trace + the authoritative peak, into the report.
            report_dir = Path(metrics_path).parent
            try:
                with open(report_dir / "resources_worker_rss.csv", "w", newline="") as fh:
                    w = csv.writer(fh)
                    w.writerow(["t_s", "rss_mb"])
                    for t, rss in rss_samples:
                        w.writerow([f"{t:.2f}", f"{rss:.1f}"])
            except OSError as e:
                print(f"  Warning: could not write driver RSS trace: {e}")
            try:
                m = json.loads(Path(metrics_path).read_text())
                entry["peak_rss_gb"] = m.get("totals", {}).get("peak_rss_gb")
                entry["points_written"] = m.get("points", {}).get("written")
                if peak_ext_gb is not None:
                    m["peak_rss_gb_external"] = round(peak_ext_gb, 2)
                    m["peak_rss_note"] = (
                        "peak_rss_gb_external is measured by the driver process and "
                        "covers the whole worker lifetime; the per-stage peaks come "
                        "from an in-worker thread that HELIOS's GIL-holding C++ calls "
                        "can starve (check n_samples before trusting a stage peak)."
                    )
                    Path(metrics_path).write_text(json.dumps(m, indent=2))
            except (OSError, json.JSONDecodeError):
                pass
            status_txt = "✓ DONE"
        else:
            entry["status"] = "failed"
            # rc == -9 is our timeout kill; 137 is an OOM kill by the cgroup.
            if rc == -9:
                entry["error"] = f"timeout after {args.timeout_min} min"
            elif rc in (137, -signal.SIGKILL):
                entry["error"] = ("killed (exit 137) – almost certainly the "
                                  "container memory limit; raise --memory")
            else:
                entry["error"] = f"worker exited with code {rc}"
            failed.append(obj_path)
            status_txt = f"✗ FAILED ({entry['error']})"

        bytes_done += size
        save_state(state_path, state)

        # ── Progress + size-weighted ETA ─────────────────────────────
        batch_elapsed = time.monotonic() - t_batch0
        remaining_bytes = total_bytes - bytes_done
        eta = (batch_elapsed / bytes_done * remaining_bytes) if bytes_done else None
        print("-" * 78)
        print(f"{header}  {status_txt}  in {fmt_duration(elapsed)}")
        print(f"  Progress : {i+1}/{len(pending)} files, "
              f"{fmt_bytes(bytes_done)}/{fmt_bytes(total_bytes)} "
              f"({100*bytes_done/total_bytes:.1f}%)")
        print(f"  Elapsed  : {fmt_duration(batch_elapsed)}   "
              f"ETA: {fmt_duration(eta)}")
        if failed:
            print(f"  Failed so far: {len(failed)}")
        print("-" * 78, flush=True)

        gc.collect()

    # ── Summary ──────────────────────────────────────────────────────
    batch_elapsed = time.monotonic() - t_batch0
    n_done = sum(1 for v in state["results"].values() if v.get("status") == "done")
    run_record["finished_utc"] = utcnow()
    run_record["duration_s"] = round(batch_elapsed, 1)
    run_record["n_failed"] = len(failed)
    run_record["interrupted"] = interrupted
    save_state(state_path, state)

    print("\n" + "=" * 78)
    if interrupted:
        print("BATCH INTERRUPTED")
    print(f"BATCH SUMMARY: {len(pending) - len(failed)}/{len(pending)} succeeded "
          f"this run  ({n_done} stands complete overall)")
    print(f"  Wall time : {fmt_duration(batch_elapsed)}")
    print(f"  State     : {state_path}")
    if failed:
        print("  Failed files (re-run the same command to retry just these):")
        for f in failed:
            print(f"    {f}")
    print("=" * 78, flush=True)
    return 1 if failed else 0


# ═══════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════

def parse_args(argv=None):
    helios_default = str(Path(__file__).resolve().parent.parent)

    p = argparse.ArgumentParser(
        description="Batch HELIOS scan: process many OBJ files strictly "
                    "sequentially, one subprocess each.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    src = p.add_argument_group("input selection")
    src.add_argument("--obj", nargs="+", default=None,
                     help="Explicit OBJ paths to process. Overrides --root "
                          "auto-discovery. Accepts shell globs.")
    src.add_argument("--root", nargs="+", default=[DEFAULT_ROOT] if DEFAULT_ROOT else [],
                     help="Directories searched recursively for --pattern "
                          "(default: $HELIOS_MESH_ROOT)")
    src.add_argument("--pattern", default=DEFAULT_PATTERN,
                     help="Filename to look for beneath each --root")
    src.add_argument("--sort", choices=["size-desc", "size-asc", "name", "none"],
                     default="size-desc",
                     help="Processing order")
    src.add_argument("--limit", type=int, default=None,
                     help="Process at most this many files (after sorting)")

    run = p.add_argument_group("run control")
    run.add_argument("--output-dir",
                     default=str(Path(helios_default) / "example_notebooks" / "output"),
                     help="Where HELIOS writes <stand>/<timestamp>/ output")
    run.add_argument("--force", action="store_true",
                     help="Re-scan stands already marked done in the state file")
    run.add_argument("--dry-run", action="store_true",
                     help="List the files in processing order and exit")
    run.add_argument("--timeout-min", type=float, default=None,
                     help="Kill a single scan after this many minutes "
                          "(default: no timeout)")

    sim = p.add_argument_group("simulation parameters (defaults match l2_thegrove.ipynb)")
    sim.add_argument("--csv", default=None,
                     help="Explicit CSV path (per-tree species). "
                          "If omitted, auto-discovers in each OBJ's folder.")
    sim.add_argument("--threads", type=int, default=40,
                     help="HELIOS worker threads")
    sim.add_argument("--flight-z", type=float, default=60.0,
                     help="AGL flight altitude [m]")
    sim.add_argument("--flight-speed", type=float, default=5.0,
                     help="Platform speed [m/s]")
    sim.add_argument("--pulse-freq", type=int, default=40_000,
                     help="Pulse repetition rate [Hz]")
    sim.add_argument("--strip-spacing", type=float, default=13.68,
                     help="Cross-track strip spacing [m]")
    sim.add_argument("--strip-half-width", type=float, default=40.0,
                     help="Half-width of survey block [m]")
    sim.add_argument("--no-ground", dest="with_ground", action="store_false",
                     help="Exclude the ground plane (included by default)")
    sim.add_argument("--clip-z-max", type=float, default=40.0,
                     help="Max Z for point clipping [m]")
    sim.add_argument("--max-rss-gb", type=float, default=None,
                     help="Warn if a worker's RSS exceeds this value (GB)")
    sim.add_argument("--helios-dir", default=helios_default,
                     help="Root of the helios repository")
    p.set_defaults(with_ground=True)

    p.add_argument("--worker", default=None,
                   help=argparse.SUPPRESS)  # internal: process this one OBJ

    return p.parse_args(argv)


def main():
    args = parse_args()
    if args.worker:
        try:
            return run_worker(args)
        except Exception:
            print(f"\n{'!'*78}")
            print(f"ERROR processing {args.worker}:")
            traceback.print_exc()
            print(f"{'!'*78}\n", flush=True)
            return 1
    return run_driver(args)


if __name__ == "__main__":
    sys.exit(main())
