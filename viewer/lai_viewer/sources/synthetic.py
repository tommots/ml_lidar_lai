"""Synthetic-stand source: the held-out stands with truth and stored model predictions.

Items: the test stands of every training set with a listed model (``models_for``): the 7 test
stands of the training set (foliation <= 75 %) and the 11 of the full stand set, scanned with a
10 ns pulse (data version v2; ``syn-v2-<stand>``, models exp21* / exp23* and exp22*
respectively). A dataset whose splits.json or stands_index.csv cannot be read is skipped with a
warning, so the others stay listed.

Inputs (read-only), through the dataset resolver (``dl_lidar_lai.data.layout.DatasetRef``) of
``registry.DATASETS``: ``<v>/<s>`` = v2/foliage_max75, v2/all_stands; every subset of a version
shares the version's base folders:
    data/<v>/subsets/<s>/splits.json              test splits -> catalog (one item per stand)
    data/<v>/voxels_1m/stands_index.csv           overall_lai (mesh LAI over the bounding box)
    data/<v>/voxels_1m/<stand>/<stand>.zarr       zarr.json attrs (grid origin, shape);
                                                  leaf_area_m2 [x, y, z] (1 m truth voxels)
    data/<v>/samples/<stand>/<stand>__cXXX_YYY.npz
                                                  original samples: profile_partial_lai (truth),
                                                  prediction_origin_world (alignment check)
    data/<v>/filtered_pc/<stand>/combined_points_classified_zmin1m.las
                                                  points (one copy per version)
    runs/<run>/eval/predictions_profile.npz + predictions_total.csv
    (Random Forests: runs/<run>/random_forest/eval/)
                                                  stored test-split predictions of every model
                                                  whose training set holds the stand out (the
                                                  v2_*_zshift_* runs, trained on the z-shift
                                                  subsets, share the test splits of the v2 sets)
Output: ``<cache>/items/syn-v2-<stand>/`` through ``fmt.ItemWriter`` (points, grids, manifest).

Geometry (the source checks it on every prepare and fails loudly otherwise):
  * Item frame = LAS frame: local meters, z up, flat ground at z = 0; the filtered LAS has
    only returns at z >= 1 m.
  * Sample ``<stand>__c{ic0:03d}_{jc0:03d}``: (ic0, jc0) = min corner of the 6 m context
    window in 1 m voxel indices. Footprint (row b, column a) with a = ic0 // 2, b = jc0 // 2
    covers [x0 + 2a, x0 + 2a + 2) x [y0 + 2b, y0 + 2b + 2), x0 = ox + 2, y0 = oy + 2, where
    (ox, oy) is the voxel origin of zarr.json (float64; not the LAS header mins).
  * nx = number of 6 m windows at 2 m stride (preprocessing/samples.py), height bin k = z in
    [2k, 2k + 2).
  * The eval bundles hold 9 rows per footprint (the original + rotated / thinned copies);
    only the original rows (sample_id ^<stand>__c\\d{3}_\\d{3}$) are used.

Usage:
    python -m lai_viewer.sources.synthetic list
    python -m lai_viewer.sources.synthetic prepare syn-v2-<stand> [...] [--cache DIR]
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import re
import struct
import subprocess
import sys
import threading
import time
import zlib
from pathlib import Path

import numpy as np

from dl_lidar_lai.data.layout import DatasetRef

from .. import fmt, registry
from ..config import CELL_M, DEFAULT_CACHE, DZ_M, NZ, REPO
from ..synthetic_meta import (MATERIAL_COLORS, SPECIES, SPECIES_COLORS, COMPOSITION_RANK,
                              parse_stand_name, trees_text)
from .base import Progress, Source, no_progress

# SampleSpec of every dataset build (data/<v>/_internal/records/<build>/logs/run.log): 6 m
# context, 2 m footprint, 2 m stride
CONTEXT_M, STRIDE_M, PAD_M = 6, 2, 2
GROUND_CUT_M = 1.0                 # ground filter / truth zeroed below 1 m (preprocessing/samples.py)
ORIG_RE = re.compile(r"^(?P<stand>.+)__c(?P<i>\d{3})_(?P<j>\d{3})$")   # original samples only
LAS_NAME = "combined_points_classified_zmin1m.las"
STANDS_INDEX = "stands_index.csv"  # the version's voxels_1m index (one row per stand)
# The scan version of a dataset is its data version (registry.DATASETS, ``_scan``; v2: the scans
# with a 10 ns pulse), and the item ids carry it (ID_PREFIX). The points, voxels, samples and
# stands index of a stand are the version's (one copy, shared by every subset of the version).
ID_PREFIX = {"v2": "syn-v2-"}
LAS_CHUNK = 2_000_000
ORIGIN_TOL_M = 1e-4                # prediction_origin_world is float32 (max error seen 9.1e-7 m)
TRUTH_1M_TOL = 1e-4

GROUP_ORDER = ("v2_foliage_max75", "v2_all_stands")
# Visible texts: the paper's words, without internal terms such as v2 or re-scan
GROUP_LABELS = {
    "v2_foliage_max75": "Test stands of the training set",
    "v2_all_stands": "Test stands of the full stand set",
}
# "a test stand of <...>": the paper's stand sets, 'the ' + their registry.DATASETS display names
TRAINING_SET = {ds: f"the {registry.DATASETS[ds][1]}" for ds in GROUP_ORDER}
SPLIT_NAMES = {"train": "training", "val": "validation", "test": "test"}   # the paper's partitions
# the layer a stand opens with: the first of these models it holds (the Feature-MLP, else the
# PointNet++; of the training set, else of the full stand set), else its first neural model, else
# the LAI label
DEFAULT_LAYERS = ("exp21d", "exp22d", "exp21", "exp22")
TRUTH_COLOR = "#1a1a1a"
_VLS = ("HELIOS++ model of the DJI Zenmuse L2, matched to the ECOSENSE acquisition: 60 m above "
        "ground, 5 m/s, flight lines 13.68 m apart, non-repetitive scan pattern")
VLS_TEXT = {   # by scan version
    # the paper's setting (methods, Virtual laser scanning; tab:vls)
    "v2": f"{_VLS}; 10 ns pulse and 2.5 ns echo-detection window, set from the dead zone of the "
          "real sensor",
}
# the paper's composition names (Table tab:stand-inventory, from
# scripts/make_table_stands_by_simplification.py COMPOSITION) and simplification settings
COMPOSITION_TEXT = {
    "2trees_beech": "2 beech",
    "2trees_maple": "2 maple",
    "4trees_beechmaple": "beech + 3 maple",
    "4trees_deciduous": "beech, oak, birch, maple",
    "5trees_beechmaple": "beech + 4 maple",
    "5trees_mixed": "fir, beech, birch, oak, maple",
    "6trees_all": "beech, oak, birch, maple, fir, pine",
}
SIMPLIFICATION = {"res32+fine": "minor", "res16+coarse": "major"}
# LAS class_material: 1 leaf or needle, 2 stem, branches, twig wood and fruits (methods: "Wooden
# parts and fruits are excluded" from the leaf area)
MATERIAL_TEXT = {1: "leaf", 2: "woody parts and fruits"}
# rough preparation cost of one stand in a fresh process (0.29 M points: 1.5 s, 7.6 M points:
# 5.5 s; measured with tests/test_synthetic.py)
EST_SECONDS_BASE, EST_SECONDS_PER_MPTS = 1.5, 0.6
BYTES_PER_POINT = 13               # uint16 xyz + 7 uint8 attributes

_INDEX: dict | None = None
_INDEX_LOCK = threading.Lock()
_GIT_COMMIT: list = []


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _ref(ds: str) -> DatasetRef:
    """The dataset (version + subset) of a training-dataset key (``registry.DATASETS``)."""
    return registry.DATASETS[ds][0]


def _scan(ds: str) -> str:
    """Scan version of a training-dataset key: its data version ('v2': the 10 ns pulse scans)."""
    return _ref(ds).version


def _ds_name(ds: str) -> str:
    """Display name of a training set, e.g. 'foliage ≤ 75 % (51 stands)'."""
    return registry.DATASETS[ds][1]


def _ds_short(ds: str) -> str:
    return _ds_name(ds).split(" (")[0]


def _pct(fraction: float) -> int:
    """Twig density in percent, as in the paper (stand id 'dens050' -> 0.5 -> 50)."""
    return int(round(100 * fraction))


def _composition(p: dict) -> str:
    """The paper's composition name (tab:stand-inventory lists the planted trees)."""
    return COMPOSITION_TEXT[p["composition_key"]]


def _stand_label(p: dict) -> str:
    """'beech + 3 maple · spacing 5 m · target height 22 m · twig density 30 % · foliation 40 %'
    (the paper's stand descriptors, Table tab:stand-inventory)."""
    return (f"{_composition(p)} · spacing {p['spacing_m']} m · target height {p['height_m']} m · "
            f"twig density {_pct(p['twig_density'])} % · foliation {p['foliation_pct']} %")


def _stand_short_label(p: dict) -> str:
    """'4 trees · 22 m · twig density 30 % · foliation 40 %' (unique among the test stands)."""
    return (f"{p['n_trees']} trees · {p['height_m']} m · twig density {_pct(p['twig_density'])} % · "
            f"foliation {p['foliation_pct']} %")


def _rel(path: Path) -> str:
    """Path relative to the repository (provenance), absolute if outside it."""
    try:
        return str(Path(path).relative_to(REPO))
    except ValueError:
        return str(path)


def las_path(stand: str, dataset: str) -> Path:
    """The stand's filtered LAS in the base folder of the dataset's version."""
    return _ref(dataset).kind_dir("filtered_pc") / stand / LAS_NAME


def voxel_zarr_path(ds: str, stand: str) -> Path:
    """The stand's 1 m voxel store in the base folder of the dataset's version."""
    return _ref(ds).kind_dir("voxels_1m") / stand / f"{stand}.zarr"


def samples_dir(ds: str, stand: str) -> Path:
    """The stand's original sample files in the base folder of the dataset's version."""
    return _ref(ds).kind_dir("samples") / stand


def las_point_count(path: Path) -> int:
    """Number of point records from the LAS header (plain struct read: no laspy import)."""
    with open(path, "rb") as fh:
        head = fh.read(255)
    if len(head) < 255 or head[:4] != b"LASF":
        raise ValueError(f"{path}: not a LAS file")
    if (head[24], head[25]) >= (1, 4):
        n = struct.unpack_from("<Q", head, 247)[0]       # LAS 1.4 'number of point records'
        if n:
            return int(n)
    return int(struct.unpack_from("<I", head, 107)[0])   # legacy count


def _n_windows(n_vox: int) -> int:
    """Context windows along one axis (samples.py: starts range(0, max(1, n-6+1), 2), kept if they fit)."""
    return sum(1 for s in range(0, max(1, n_vox - CONTEXT_M + 1), STRIDE_M) if s + CONTEXT_M <= n_vox)


def _git_commit() -> str | None:
    """HEAD of the repository (read-only ``git rev-parse``), cached per process."""
    if not _GIT_COMMIT:
        try:
            r = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                               text=True, timeout=10, check=False)
            commit = r.stdout.strip() if r.returncode == 0 else ""
        except (OSError, subprocess.SubprocessError):
            commit = ""
        _GIT_COMMIT.append(commit or None)
    return _GIT_COMMIT[0]


def models_for(test_datasets: list[str]) -> list[registry.Model]:
    """Learned models whose training set's test split holds the stand, in registry order."""
    return [m for m in registry.LEARNED if m.dataset in test_datasets]


# ---------------------------------------------------------------------------
# catalog
# ---------------------------------------------------------------------------
def _stands_index_path(ds: str) -> Path:
    return _ref(ds).kind_dir("voxels_1m") / STANDS_INDEX


def _read_stands_index(ds: str) -> dict[str, dict]:
    f = _stands_index_path(ds)
    with open(f, newline="") as fh:
        return {row["stand_id"]: row for row in csv.DictReader(fh)}


def _build_index() -> dict:
    """Split roles, stands_index rows and LAS headers of the held-out stands -> catalog entries."""
    roles: dict[tuple[str, str], dict[str, str]] = {}     # (scan version, stand) -> roles
    n_stands, n_test, index, skipped = {}, {}, {}, {}
    # only training sets with a listed model
    for ds in [d for d in GROUP_ORDER if models_for([d])]:
        try:
            sp = json.loads(_ref(ds).splits_file.read_text())
            index[ds] = _read_stands_index(ds)
            n_stands[ds], n_test[ds] = int(sp["n_stands"]), len(sp["stands"]["test"])
        except (OSError, ValueError, KeyError) as e:
            # e.g. a dataset that is being rebuilt: the other datasets stay listed
            skipped[ds] = f"{type(e).__name__}: {e}"
            print(f"lai_viewer: synthetic dataset {ds} skipped ({skipped[ds]})", file=sys.stderr)
            index.pop(ds, None)
            continue
        for split, ids in sp["stands"].items():
            for s in ids:
                roles.setdefault((_scan(ds), s), {})[ds] = split
    entries = []
    for (scan, stand), r in roles.items():
        test_ds = [ds for ds in GROUP_ORDER if r.get(ds) == "test"]
        if not test_ds:
            continue
        entries.append(_catalog_entry(stand, scan, test_ds, r, index[test_ds[0]][stand]))
    entries.sort(key=lambda e: (GROUP_ORDER.index(e["meta"]["test_datasets"][0]), e["sort_key"]))
    return {"entries": entries, "by_id": {e["id"]: e for e in entries},
            "n_stands": n_stands, "n_test": n_test, "skipped": skipped}


def _catalog_entry(stand: str, scan: str, test_ds: list[str], roles: dict[str, str],
                   row: dict) -> dict:
    p = parse_stand_name(stand)
    las = las_path(stand, test_ds[0])
    try:
        n, error = las_point_count(las), None
    except (OSError, ValueError) as e:     # keep the catalog alive; prepare() will fail loudly
        n, error = 0, f"point cloud not readable: {e}"
    points_tag = f"{n / 1e6:.1f} M points" if error is None else "point cloud missing"
    models = models_for(test_ds)
    # the group heading names the stand set; the subtitle only counts
    subtitle = f"{len(models)} models · {points_tag}"
    label, short_label = _stand_label(p), _stand_short_label(p)
    meta = {
        "stand_id": stand,
        "scan": scan,
        "test_datasets": test_ds,
        "split_roles": roles,
        "model_keys": [m.key for m in models],
        "series_models": registry.series_models(models),
        "overall_lai": float(row["overall_lai"]),
        "overall_lai_label": "whole-stand LAI",
        "n_points": n if error is None else None,
        "composition_key": p["composition_key"],
        "composition": p["composition"],
        "n_trees": p["n_trees"],
        "n_trees_present": p["n_trees_present"],
        "dead_fids": p["dead_fids"],
        "species": p["species"],
        "species_codes_present": p["species_codes_present"],
        "spacing_m": p["spacing_m"],
        "height_m": p["height_m"],
        "twig_density": p["twig_density"],
        "foliation_pct": p["foliation_pct"],
        "mesh_setting": p["mesh_setting"],
    }
    if error:
        meta["error"] = error
    # the picker's filter (species, height, foliation, ...): the visible words and the species
    search = " ".join([label, short_label, *p["species"],
                       f"{SIMPLIFICATION[p['mesh_setting']]} simplification", "test stand",
                       *(_ds_name(ds) for ds in test_ds), *(m.label for m in models)]).lower()
    return {
        "id": f"{ID_PREFIX[scan]}{stand}",
        "kind": "synthetic",
        "group": f"syn-{test_ds[0]}",
        "label": label,
        "short_label": short_label,
        "subtitle": subtitle,
        # the group heading names the first stand set; tags only for further ones (none for the
        # paper's stands)
        "tags": [_ds_short(ds) for ds in test_ds[1:]],
        "search": search,
        "sort_key": [COMPOSITION_RANK[p["composition_key"]], p["height_m"], p["twig_density"],
                     p["foliation_pct"], p["mesh_setting"]],
        "est_seconds": round(EST_SECONDS_BASE + EST_SECONDS_PER_MPTS * n / 1e6, 1),
        "est_bytes": int(BYTES_PER_POINT * n + 300_000),
        "meta": meta,
    }


def _index() -> dict:
    global _INDEX
    with _INDEX_LOCK:
        if _INDEX is None:
            _INDEX = _build_index()
        return _INDEX


# ---------------------------------------------------------------------------
# grid, truth, predictions
# ---------------------------------------------------------------------------
def voxel_attrs(ds: str, stand: str) -> dict:
    """zarr.json attributes of the stand's 1 m voxel grid (origin float64, shape [x, y, z])."""
    zpath = voxel_zarr_path(ds, stand)
    attrs = json.loads((zpath / "zarr.json").read_text())["attributes"]
    ox, oy, oz = (float(v) for v in attrs["origin"])
    res = float(attrs["resolution"])
    nvx, nvy, nvz = (int(v) for v in attrs["shape"])
    if res != 1.0 or oz != 0.0:
        raise ValueError(f"{stand}: expected 1 m voxels with origin z 0, got res {res}, oz {oz}")
    return {"zarr": zpath, "origin": (ox, oy, oz), "res": res, "shape": (nvx, nvy, nvz)}


def footprint_grid(vox: dict) -> fmt.GridSpec:
    ox, oy, _ = vox["origin"]
    nvx, nvy, _ = vox["shape"]
    return fmt.GridSpec(x0=ox + PAD_M, y0=oy + PAD_M, nx=_n_windows(nvx), ny=_n_windows(nvy),
                        cell=CELL_M, nz=NZ, dz=DZ_M, ground={"mode": "constant", "z": 0.0})


def truth_from_samples(ds: str, stand: str, grid: fmt.GridSpec) -> dict:
    """Truth profile [ny, nx, 25] (NaN outside the mask) from the original sample files on disk.

    Checks every file: id grammar, cell inside the grid, no duplicate, augmentation 'none',
    prediction_origin_world == (x0 + 2a, y0 + 2b) within ORIGIN_TOL_M.
    """
    sdir = samples_dir(ds, stand)
    prof = np.full((grid.ny, grid.nx, grid.nz), np.nan, dtype=np.float32)
    max_err = 0.0
    files = sorted(sdir.glob(f"{stand}__c*.npz"))
    if not files:
        raise FileNotFoundError(f"no sample files in {sdir}")
    for f in files:
        m = ORIG_RE.match(f.stem)
        if not m or m["stand"] != stand:
            raise ValueError(f"unexpected sample file {f}")
        ic0, jc0 = int(m["i"]), int(m["j"])
        a, b = ic0 // STRIDE_M, jc0 // STRIDE_M
        if ic0 % STRIDE_M or jc0 % STRIDE_M or not (0 <= a < grid.nx and 0 <= b < grid.ny):
            raise ValueError(f"{f.name}: cell ({a}, {b}) outside the {grid.nx} x {grid.ny} grid")
        if np.isfinite(prof[b, a, 0]):
            raise ValueError(f"{f.name}: duplicate footprint ({a}, {b})")
        with np.load(f, allow_pickle=False) as d:      # lazy: points_xyz is never decompressed
            prof[b, a] = d["profile_partial_lai"]
            po = np.asarray(d["prediction_origin_world"], dtype=np.float64)
            aug = str(d["augmentation"]) if "augmentation" in d.files else "none"
        err = max(abs(po[0] - (grid.x0 + CELL_M * a)), abs(po[1] - (grid.y0 + CELL_M * b)))
        if aug != "none" or err > ORIGIN_TOL_M:
            raise ValueError(f"{f.name}: augmentation {aug!r}, origin error {err:.2e} m")
        max_err = max(max_err, err)
    mask = np.isfinite(prof[..., 0])
    total = prof.astype(np.float64).sum(axis=2)          # NaN outside the mask
    return {"profile": prof, "total": total, "mask": mask, "n_samples": len(files),
            "dir": sdir, "max_origin_err": max_err}


def _stats(model_total: np.ndarray, truth_total: np.ndarray) -> dict:
    """Footprint statistics of the total LAI (1-D float64 arrays over the mask cells)."""
    err = model_total - truth_total
    sst = float(((truth_total - truth_total.mean()) ** 2).sum())
    return {"bias": float(err.mean()), "mae": float(np.abs(err).mean()),
            "rmse": float(np.sqrt((err ** 2).mean())),
            "r2_1to1": 1.0 - float((err ** 2).sum()) / sst if sst > 0 else None,
            "n": int(err.size)}


def model_layer(m: registry.Model, stand: str, grid: fmt.GridSpec, truth: dict) -> tuple[dict, dict]:
    """Layer dict + grid arrays of one model from its stored test-split eval (original rows only)."""
    import pandas as pd

    f_npz = m.eval_dir / "predictions_profile.npz"
    f_csv = m.eval_dir / "predictions_total.csv"
    with np.load(f_npz, allow_pickle=False) as d:
        sid = d["sample_id"].astype(str)
        cand = np.flatnonzero(np.char.startswith(sid, f"{stand}__c"))
        rows, cols, rws = [], [], []
        for r in cand:
            mt = ORIG_RE.match(sid[r])
            if mt and mt["stand"] == stand:           # drops __rotXXX / __thin-XXpct copies
                rows.append(int(r))
                cols.append(int(mt["i"]) // STRIDE_M)
                rws.append(int(mt["j"]) // STRIDE_M)
        rows_a = np.asarray(rows, dtype=np.int64)
        pred = np.asarray(d["pred"][rows_a], dtype=np.float32)
        gt = np.asarray(d["gt"][rows_a], dtype=np.float32)
    tab = pd.read_csv(f_csv, usecols=["sample_id", "gt_total", "pred_total"], dtype={"sample_id": str})
    if len(tab) != len(sid) or not (tab["sample_id"].to_numpy(dtype=str) == sid).all():
        raise ValueError(f"{m.key}: {f_csv.name} rows are not in the order of {f_npz.name}")
    a, b = np.asarray(cols, dtype=np.int64), np.asarray(rws, dtype=np.int64)
    cells = set(zip(b.tolist(), a.tolist()))
    want = set(map(tuple, np.argwhere(truth["mask"]).tolist()))
    if len(cells) != len(rows) or cells != want:
        raise ValueError(f"{m.key}: {len(rows)} original rows for {len(want)} footprints of {stand} "
                         f"(missing {sorted(want - cells)[:5]}, extra {sorted(cells - want)[:5]})")
    gt_diff = float(np.abs(gt - truth["profile"][b, a]).max())
    if gt_diff != 0.0:
        raise ValueError(f"{m.key}: eval gt differs from the sample-file truth by {gt_diff:.3g}")

    shape = (grid.ny, grid.nx)
    arrays: dict[str, np.ndarray] = {}
    if m.kind == "rf":
        tot = tab["pred_total"].to_numpy(dtype=np.float64)[rows_a]
        psum = pred.astype(np.float64).sum(axis=1)
        ok = psum > 0
        f = np.divide(tot, psum, out=np.zeros_like(tot), where=ok)
        scaled = pred.astype(np.float64) * f[:, None]
        raw_cube = np.full(shape + (grid.nz,), np.nan, dtype=np.float32)
        raw_cube[b, a] = pred
        arrays[f"profile_raw:{m.key}"] = raw_cube
        prof_vals = scaled
        rf_info = {"rf_zero_profile_columns": int((~ok).sum()),
                   "rf_zero_profile_lost_lai_sum": float(tot[~ok].sum()),
                   "rf_scaled_sum_minus_total_max_abs": float(np.abs(scaled.sum(axis=1) - tot).max())}
    else:
        tot = pred.astype(np.float64).sum(axis=1)
        prof_vals = pred
        rf_info = {}
    cube = np.full(shape + (grid.nz,), np.nan, dtype=np.float32)
    cube[b, a] = prof_vals
    raster = np.full(shape, np.nan, dtype=np.float32)
    raster[b, a] = tot
    arrays[f"profile:{m.key}"] = cube
    arrays[f"total:{m.key}"] = raster

    stats = _stats(tot, truth["total"][b, a])
    stats["description"] = (f"Over the {len(rows)} prediction columns of this stand, not the "
                            "paper's metrics over all test stands.")
    # the paper's words
    notes = [registry.RF_NOTE if m.kind == "rf" else registry.SUM_NOTE]
    series = registry.SERIES[m.series] if m.series else None
    if series is not None and series.zshift:
        head = [f"Trained on the training partition of the {_ds_name(m.dataset)} with {series.zshift}."]
        if not m.returns:
            head.append(registry.NO_RETURNS_NOTE)
        notes = head + [registry.LAI_CAP_NOTE] + notes
    layer = dict(m.layer_meta())
    layer.update(
        profile=f"profile:{m.key}", total=f"total:{m.key}",
        mean_total=float(tot.mean()), held_out=True, notes=" ".join(notes),
        stats=stats,
        provenance={
            "run": f"runs/{m.run}",
            **({"training_data": f"{_rel(m.training_data.subset_dir)} (the z-shift version of "
                                 f"{_rel(_ref(m.dataset).subset_dir)}, same test split)"}
               if m.training_data else {}),
            "profile_file": _rel(f_npz),
            "total_file": _rel(f_csv),
            "total_source": ("predictions_total.csv pred_total (total forest)" if m.kind == "rf"
                             else "sum of predictions_profile.npz pred"),
            "rows_used": len(rows),
            "rows_of_stand": int(cand.size),
            "row_filter": f"sample_id ^{stand}__c\\d{{3}}_\\d{{3}}$ (original footprints; the other "
                          "rows are rotated / thinned copies)",
            "eval_gt_vs_sample_truth_max_abs_diff": gt_diff,
            **rf_info,
        },
    )
    if m.kind == "rf":
        layer["profile_raw"] = f"profile_raw:{m.key}"
    return layer, arrays


def truth_1m(vox: dict, grid: fmt.GridSpec, truth: dict) -> dict:
    """1 m truth voxels: partial LAI per 1 m voxel [ny, nx, nz] (zarr leaf_area_m2 is [x, y, z]).

    The bottom 1 m slice is zeroed as in the samples. Check: summed over 2 x 2 x 2 voxels at
    the 2 m offset of the footprint lattice and divided by 4 (CELL_M² / res², the four 1 m² cells
    of a 2 m column) it must reproduce the truth profile on every mask cell within TRUTH_1M_TOL.
    """
    import zarr

    ox, oy, oz = vox["origin"]
    res = vox["res"]
    nvx, nvy, nvz = vox["shape"]
    g = zarr.open_group(str(vox["zarr"]), mode="r")
    leaf = np.asarray(g["leaf_area_m2"][...], dtype=np.float64)
    if leaf.shape != (nvx, nvy, nvz):
        raise ValueError(f"leaf_area_m2 shape {leaf.shape} != zarr.json shape {(nvx, nvy, nvz)}")
    raw_total = float(leaf.sum())
    k_zero = max(0, min(nvz, int(np.floor((GROUND_CUT_M - oz) / res))))
    leaf[:, :, :k_zero] = 0.0
    lai = np.ascontiguousarray(leaf.transpose(1, 0, 2)) / (res * res)       # [y, x, z]

    ny, nx = grid.ny, grid.nx
    sub = lai[PAD_M:PAD_M + 2 * ny, PAD_M:PAD_M + 2 * nx, :].reshape(ny, 2, nx, 2, nvz).sum(axis=(1, 3))
    nb = (nvz + 1) // 2
    sub = np.concatenate([sub, np.zeros((ny, nx, 2 * nb - nvz))], axis=2)
    binned = sub.reshape(ny, nx, nb, 2).sum(axis=3) / (CELL_M * CELL_M / (res * res))
    agg = np.zeros((ny, nx, grid.nz))
    agg[..., :min(nb, grid.nz)] = binned[..., :grid.nz]
    if nb > grid.nz and binned[..., grid.nz:].any():
        raise ValueError("leaf area above the 50 m profile range")
    mask = truth["mask"]
    diff = float(np.abs(agg[mask] - truth["profile"][mask]).max())
    if diff > TRUTH_1M_TOL:
        raise ValueError(f"1 m truth aggregated to 2 m differs from the sample truth by {diff:.3g}")
    nonzero = np.flatnonzero(lai.reshape(-1, nvz).any(axis=0))
    return {"lai": lai.astype(np.float32),
            "grid": fmt.GridSpec(x0=ox, y0=oy, nx=nvx, ny=nvy, cell=res, nz=nvz, dz=res,
                                 ground={"mode": "constant", "z": 0.0}),
            "check_max_abs_diff": diff, "leaf_area_raw_m2": raw_total,
            "leaf_area_m2": float(leaf.sum()),
            "top_m": float((nonzero.max() + 1) * res) if nonzero.size else 0.0}


# ---------------------------------------------------------------------------
# points
# ---------------------------------------------------------------------------
def read_points(path: Path, progress=lambda f: None) -> dict:
    """Stream the filtered LAS into float64 xyz + uint8 classes + log10 amplitude.

    Chunked read: raw int * scale + offset, extra dims class_material, class_fid,
    class_species and heliosAmplitude; float64 coordinates.
    """
    import laspy

    with laspy.open(str(path)) as f:
        h = f.header
        n = int(h.point_count)
        scale = np.asarray(h.scales, dtype=np.float64)
        offset = np.asarray(h.offsets, dtype=np.float64)
        xyz = np.empty((n, 3), dtype=np.float64)
        out = {k: np.empty(n, dtype=np.uint8)
               for k in ("material", "fid", "species", "return_number", "number_of_returns")}
        log_amp = np.empty(n, dtype=np.float64)
        s = 0
        for ch in f.chunk_iterator(LAS_CHUNK):
            e = s + len(ch)
            xyz[s:e, 0] = np.asarray(ch.X, dtype=np.float64) * scale[0] + offset[0]
            xyz[s:e, 1] = np.asarray(ch.Y, dtype=np.float64) * scale[1] + offset[1]
            xyz[s:e, 2] = np.asarray(ch.Z, dtype=np.float64) * scale[2] + offset[2]
            out["material"][s:e] = ch["class_material"]
            out["fid"][s:e] = ch["class_fid"]
            out["species"][s:e] = ch["class_species"]
            out["return_number"][s:e] = ch.return_number
            out["number_of_returns"][s:e] = ch.number_of_returns
            amp = np.asarray(ch["heliosAmplitude"], dtype=np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                log_amp[s:e] = np.where(amp > 0, np.log10(amp), np.nan)
            s = e
            progress(s / max(n, 1))
        if s != n:
            raise ValueError(f"{path}: read {s} points, header says {n}")
    out.update(xyz=xyz, log_amplitude=log_amp, count=n)
    return out


def _codes(values: np.ndarray) -> list[int]:
    """Codes present in a uint8 array (bincount: much faster than np.unique on millions of points)."""
    return np.flatnonzero(np.bincount(values, minlength=256)).tolist()


def amplitude_range(log_amp: np.ndarray) -> tuple[float, float]:
    """p1..p99 of log10 amplitude over the finite values (the 'amplitude' value_range)."""
    v = log_amp[np.isfinite(log_amp)]
    if v.size == 0:
        return 0.0, 1.0
    lo, hi = (float(x) for x in np.percentile(v, [1.0, 99.0]))
    return (lo, hi) if hi > lo else (lo, lo + 1.0)


def point_attributes(pts: dict, p: dict) -> list[fmt.PointAttribute]:
    """FORMAT.md §2.5 attributes of a synthetic stand."""
    trees = {t["fid"]: t for t in p["trees"]}
    mat = _codes(pts["material"])
    fids = _codes(pts["fid"])
    spc = _codes(pts["species"])
    rn = _codes(pts["return_number"])
    nr = _codes(pts["number_of_returns"])
    lo, hi = amplitude_range(pts["log_amplitude"])
    return [
        fmt.PointAttribute("height", "Height above ground", "scalar",
                           fmt.scalar_to_uint8(pts["xyz"][:, 2], 0.0, 50.0), value_range=(0.0, 50.0),
                           unit="m", description="z of the stand frame (flat virtual ground at z = 0)"),
        fmt.PointAttribute("material", "Plant part", "category", pts["material"],
                           {c: MATERIAL_TEXT.get(c, f"code {c}") for c in mat},
                           colors={c: MATERIAL_COLORS[c] for c in mat if c in MATERIAL_COLORS},
                           description="Plant part hit (LAS class_material): leaf or needle, or "
                                       "the woody parts (stem, branches, twigs) and fruits"),
        fmt.PointAttribute("tree", "Tree", "category", pts["fid"],
                           {c: (f"tree {c} · {trees[c]['species']}" if c in trees else f"tree {c}")
                            for c in fids},
                           description="Tree of the stand (LAS class_fid = fid of the growpy stand CSV)"),
        fmt.PointAttribute("species", "Species", "category", pts["species"],
                           {c: SPECIES.get(c, f"code {c}") for c in spc},
                           colors={c: SPECIES_COLORS[c] for c in spc if c in SPECIES_COLORS},
                           description="Tree species (LAS class_species); colors of the HELIOS++ "
                                       "scan reports"),
        fmt.PointAttribute("return_number", "Return number", "category", pts["return_number"],
                           {c: str(c) for c in rn}),
        fmt.PointAttribute("number_of_returns", "Number of returns", "category",
                           pts["number_of_returns"], {c: str(c) for c in nr}),
        fmt.PointAttribute("amplitude", "Amplitude (log10)", "scalar",
                           fmt.scalar_to_uint8(pts["log_amplitude"], lo, hi), value_range=(lo, hi),
                           description="log10 of the HELIOS++ amplitude (LAS extra dimension "
                                       "heliosAmplitude), scaled over this stand's 1st–99th "
                                       "percentile and clipped outside. The LAS intensity is a "
                                       "coarsely quantized copy of it and is not used."),
    ]


# ---------------------------------------------------------------------------
# texts
# ---------------------------------------------------------------------------
def _description(p: dict, test_ds: list[str]) -> str:
    """The About text in the paper's words, as brief as possible but complete."""
    comp = COMPOSITION_TEXT[p["composition_key"]]
    sets = " and ".join(TRAINING_SET[ds] for ds in test_ds)
    return (f"A synthetic stand of {p['n_trees']} trees ({comp}) with a target height of "
            f"{p['height_m']} m, generated with The Grove and virtually laser-scanned with HELIOS++ "
            f"matched to the ECOSENSE acquisition. A test stand of {sets}: the models shown were "
            "not trained on it.")


def _held_out_text(test_ds: list[str], models: list[registry.Model]) -> str:
    """Per stand set: its name and the number of its models."""
    return "; ".join(f"{_ds_name(ds)}, {sum(m.dataset == ds for m in models)} models"
                     for ds in test_ds)


def _other_sets_text(roles: dict[str, str]) -> str | None:
    """The stand sets that trained on the stand (their training or validation partition)."""
    other = [f"{SPLIT_NAMES.get(sp, sp)} partition of the {_ds_name(ds)}"
             for ds, sp in roles.items() if sp != "test"]
    if not other:
        return None
    return "; ".join(other) + f"; {'its' if len(other) == 1 else 'their'} models are not shown"


# ---------------------------------------------------------------------------
# source
# ---------------------------------------------------------------------------
class SyntheticSource(Source):
    kind = "synthetic"

    def groups(self) -> list[dict]:
        n_test = _index()["n_test"]
        desc = {   # built on demand: a skipped dataset has no counts
            # the paper's stand sets, in the paper's words
            "v2_all_stands": lambda: (f"The {n_test['v2_all_stands']} test stands of the "
                                      f"{_ds_name('v2_all_stands')}, shown with the models trained "
                                      "on that set (side experiment)."),
            "v2_foliage_max75": lambda: (f"The {n_test['v2_foliage_max75']} test stands of the "
                                         f"{_ds_name('v2_foliage_max75')}, not used to train the "
                                         "models shown."),
        }
        return [{"key": f"syn-{ds}", "label": GROUP_LABELS[ds], "kind": self.kind,
                 "description": desc[ds]()} for ds in GROUP_ORDER if ds in n_test]

    def list_items(self) -> list[dict]:
        return copy.deepcopy(_index()["entries"])

    def owns(self, item_id: str) -> bool:
        return item_id in _index()["by_id"]

    def prepare(self, item_id: str, cache_root: Path, progress: Progress = no_progress) -> Path:
        entry = _index()["by_id"].get(item_id)
        if entry is None:
            raise KeyError(f"unknown synthetic item {item_id!r}")
        t_start = time.perf_counter()
        stand, test_ds = entry["meta"]["stand_id"], entry["meta"]["test_datasets"]
        primary = test_ds[0]
        models = models_for(test_ds)

        progress(0.01, "reading the LAI labels")
        vox = voxel_attrs(primary, stand)
        grid = footprint_grid(vox)
        truth = truth_from_samples(primary, stand, grid)
        layers, arrays = [], {}
        for i, m in enumerate(models):
            progress(0.03 + 0.12 * i / len(models), f"reading the predictions: {m.label}")
            layer, arrs = model_layer(m, stand, grid, truth)
            layers.append(layer)
            arrays.update(arrs)
        progress(0.16, "reading the 1 m LAI labels")
        fine = truth_1m(vox, grid, truth)

        las = las_path(stand, primary)
        progress(0.2, f"reading {las_point_count(las):,} points")
        pts = read_points(las, lambda f: progress(0.2 + 0.4 * f, f"reading points ({f:.0%})"))
        attrs = point_attributes(pts, parse_stand_name(stand))
        xyz = pts["xyz"]
        del pts
        manifest = _manifest(entry, vox, grid, truth, layers, fine, models, las, xyz)

        with fmt.ItemWriter(cache_root, item_id) as w:
            progress(0.62, f"writing {len(xyz):,} points")
            w.write_points(xyz, attrs, seed=zlib.crc32(item_id.encode()))
            del xyz, attrs
            progress(0.9, "writing the LAI values")
            w.add_grid("mask", truth["mask"].astype(np.float32))
            w.add_grid("profile:truth", truth["profile"])
            w.add_grid("total:truth", truth["total"].astype(np.float32))
            for name, arr in arrays.items():
                w.add_grid(name, arr)
            w.add_grid("profile1m:truth", fine["lai"])
            manifest["provenance"]["seconds"] = round(time.perf_counter() - t_start, 2)
            out = w.finish(manifest)
        progress(1.0, "done")
        return out


# ---------------------------------------------------------------------------
# manifest
# ---------------------------------------------------------------------------
def _truth_layer(truth: dict) -> dict:
    return dict(
        id="truth", kind="truth", label="LAI label", short="LAI label",
        color=TRUTH_COLOR, profile="profile:truth", total="total:truth",
        mean_total=float(truth["total"][truth["mask"]].mean()),
        notes=("Exact partial LAI of the leaf meshes: one-sided leaf area per 2 m × 2 m prediction "
               "column and 2 m height bin, divided by 4 m²; leaf area below 1 m excluded, as in "
               "the training labels."),
        provenance={"samples": _rel(truth["dir"]), "files": truth["n_samples"],
                    "keys": "profile_partial_lai; total = sum of the profile",
                    "prediction_origin_max_abs_err_m": truth["max_origin_err"]},
    )


def _bounds(xyz: np.ndarray, grid: fmt.GridSpec, vox: dict, truth: dict, fine: dict) -> dict:
    """Points, the footprint columns up to the top truth bin, and the 1 m voxel grid up to its top."""
    bins = np.flatnonzero(np.nan_to_num(truth["profile"][truth["mask"]]).any(axis=0))
    top_2m = float((bins.max() + 1) * grid.dz) if bins.size else 0.0
    ox, oy, _ = vox["origin"]
    nvx, nvy, _ = vox["shape"]
    lo = np.minimum.reduce([xyz.min(axis=0), [grid.x0, grid.y0, 0.0], [ox, oy, 0.0]])
    hi = np.maximum.reduce([xyz.max(axis=0),
                            [grid.x0 + grid.nx * grid.cell, grid.y0 + grid.ny * grid.cell, top_2m],
                            [ox + nvx, oy + nvy, fine["top_m"]]])
    return {"min": lo.tolist(), "max": hi.tolist()}


def _info_rows(p: dict, meta: dict, truth: dict, models: list[registry.Model],
               z_max: float) -> list[list[str]]:
    # the rows are the paper's stand descriptors (Table tab:stand-inventory), without the stand id
    test_ds = meta["test_datasets"]
    mask = truth["mask"]
    n_mask = int(mask.sum())
    row = _read_stands_index(test_ds[0])[meta["stand_id"]]
    info = [
        ["Composition", _composition(p)],
        ["Trees", trees_text(p)],
        ["Spacing", f"{p['spacing_m']} m"],
        ["Target height", f"{p['height_m']} m (highest return {z_max:.1f} m)"],
        ["Twig density", f"{_pct(p['twig_density'])} %"],
        ["Simplification", SIMPLIFICATION[p["mesh_setting"]]],
        ["Foliation", f"{p['foliation_pct']} % of the leaves of the original mesh"],
        ["Test stand of", _held_out_text(test_ds, models)],
    ]
    other = _other_sets_text(meta["split_roles"])
    if other:
        info.append(["Also in", other])
    return info + [
        ["Mean label LAI", f"{truth['total'][mask].mean():.2f} over the {n_mask} prediction columns"],
        ["Whole-stand LAI",
         f"{float(row['overall_lai']):.2f} ({float(row['total_leaf_area_m2']):,.0f} m² one-sided "
         f"leaf area over {float(row['ground_area_m2']):,.0f} m² ground area)"],
        ["Virtual laser scanning", VLS_TEXT[meta["scan"]]],
    ]


def _provenance(meta: dict, vox: dict, truth: dict, layers: list[dict], fine: dict,
                models: list[registry.Model], las: Path, n_points: int) -> dict:
    primary = meta["test_datasets"][0]
    evals = sorted({_rel(m.eval_dir / f) for m in models
                    for f in ("predictions_profile.npz", "predictions_total.csv")})
    splits = [_rel(_ref(ds).splits_file) for ds in meta["split_roles"]]
    for data in dict.fromkeys(m.training_data for m in models if m.training_data):
        # a model of a z-shift series: the split of its z-shift training data
        splits.append(_rel(data.splits_file))
    return {
        "generator": "lai_viewer.sources.synthetic",
        "repo_commit": _git_commit(),
        "paths": "relative to the dl_lidar_lai repository",
        "inputs": {
            "points": {"file": _rel(las), "bytes": las.stat().st_size, "point_count": n_points,
                       "note": "the version's copy, shared by every subset that holds the stand"},
            "samples": _rel(truth["dir"]),
            "voxels": {"zarr": _rel(vox["zarr"]), "array": "leaf_area_m2",
                       "origin": list(vox["origin"]), "shape": list(vox["shape"])},
            "splits": splits,
            "stands_index": _rel(_stands_index_path(primary)),
            "evals": evals,
        },
        "checks": {
            "prediction_origin_max_abs_err_m": truth["max_origin_err"],
            "eval_gt_vs_sample_truth_max_abs_diff": max(
                (lay["provenance"]["eval_gt_vs_sample_truth_max_abs_diff"] for lay in layers),
                default=None),
            "truth_1m_aggregated_vs_samples_max_abs_diff": fine["check_max_abs_diff"],
        },
    }


def _manifest(entry: dict, vox: dict, grid: fmt.GridSpec, truth: dict, layers: list[dict],
              fine: dict, models: list[registry.Model], las: Path, xyz: np.ndarray) -> dict:
    """Manifest fields of one stand (FORMAT.md §2); ItemWriter adds points / grids."""
    meta = entry["meta"]
    p = parse_stand_name(meta["stand_id"])
    keys = [m.key for m in models]
    default = next((k for k in DEFAULT_LAYERS if k in keys), None) or next(
        (m.key for m in models if m.kind == "ckpt"), "truth")
    return dict(
        kind="synthetic", label=entry["label"], short_label=entry["short_label"],
        subtitle=entry["subtitle"],
        description=_description(p, meta["test_datasets"]),
        frame={"name": "stand", "units": "m", "z_up": True, "origin_world": None, "crs": None,
               "description": ("Local frame of the synthetic stand in meters, without a geographic "
                               "reference: x and y horizontal with the origin at the stand center, "
                               "z = height above the flat virtual ground (z = 0). Returns below 1 m "
                               "are removed (ground removal), and the LAI labels exclude the leaf "
                               "area below 1 m.")},
        bounds=_bounds(xyz, grid, vox, truth, fine), grid=grid, mask="mask",
        layers=[_truth_layer(truth), *layers], default_layer=default, compare_default="truth",
        values={"references": [], "baselines": []},
        markers=[{"type": "tree", "x": t["x"], "y": t["y"], "label": t["species"], "fid": t["fid"]}
                 for t in p["trees"] if t["alive"]],
        extra_grids=[{"id": "truth_1m", "label": "LAI label (1 m voxels)",
                      "grid": fine["grid"].meta(), "profile": "profile1m:truth",
                      "description": ("Partial LAI per 1 m voxel: one-sided leaf area per m², "
                                      "without the leaf area below 1 m; summed over 2 × 2 × 2 "
                                      "voxels and divided by 4 (the 4 m² of a prediction column) "
                                      "it gives the LAI label.")}],
        info=_info_rows(p, meta, truth, models, float(xyz[:, 2].max())),
        provenance=_provenance(meta, vox, truth, layers, fine, models, las, len(xyz)),
    )


# ---------------------------------------------------------------------------
# command line (debugging, tests)
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="print the catalog entries")
    pp = sub.add_parser("prepare", help="prepare items into the cache")
    pp.add_argument("ids", nargs="+")
    pp.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    pp.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    src = SyntheticSource()
    if args.cmd == "list":
        for e in src.list_items():
            print(f"{e['id']}\t{e['group']}\t{e['label']}")
        return 0
    for item_id in args.ids:
        def report(f: float, msg: str) -> None:
            if not args.quiet:
                print(json.dumps({"progress": round(f, 3), "message": msg}), flush=True)
        out = src.prepare(item_id, args.cache, report)
        print(json.dumps({"item": item_id, "dir": str(out)}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
