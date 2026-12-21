"""Label-consistent z-shift of training samples (docs/WORKFLOW.md §6.1) — taller-canopy copies.

Reads sample ``.npz`` files written by ``samples.py`` and writes copies whose
whole column sits ``delta_z`` meters higher. Points and labels move together:

    points_xyz[:, 2]          += delta_z
    profile_partial_lai       shifted up by ``delta_z / prediction_size_z_m``
                              bins; the bins below are zero-filled. Raises if
                              any non-zero bin would be pushed past the top bin
                              (index n_z - 1) or any return to or above
                              ``max_height_m``: nothing is silently dropped.
    canopy_top_bin            += delta_z / prediction_size_z_m  (-1 stays -1)
    total_lai                 unchanged (leaf area is moved, not changed)
    n_points, return channels unchanged
    prediction/context origin unchanged (see "frame" below)
    prediction/context size z += delta_z (informational only: the vertical
                              extent of the column content; the loaders use
                              ``max_height_m``, never these sizes, when it is
                              stored, which it is in every sample here)
    sample_id                 ``<sample_id>__zshift+<D>m``
    augmentation              ``zshift+<D>m``
    augmentation_zshift_m     added key: D (float64). It is copied unchanged by
                              thinning (``thinning.py``) and rotation
                              (``rotate.py``), so a thinned or rotated copy of a
                              shifted sample still records its shift even though
                              those stages overwrite ``augmentation``.

Frame (why the labels must move)
--------------------------------
The ground-truth profile is anchored at **world z = 0**, not at the
prediction origin: bin k always spans world z in ``[k * dz, (k + 1) * dz)``
(``samples.py``), the loaders normalize z as ``z / max_height_m`` from world
z = 0 (``data/dataset.py :: normalize_to_footprint``) and the hand-crafted
descriptor bins heights from ``z0 = 0`` (``models/baselines.py``). Moving the
points therefore moves the canopy in the model's frame, and the label has to
move by the same number of bins. The origins stay where they are because
the frame is anchored at z = 0 regardless of them.

Constraints
-----------
* ``delta_z`` must be a positive integer multiple of the bin height
  ``prediction_size_z_m`` (2 m in every dataset here, so an even number of
  meters).
* A sample that already carries ``augmentation_zshift_m`` is refused (no
  accidental double shift).
* Every float32 ``z + delta_z`` that rounds up onto an integer-meter boundary
  is nudged down by one ulp (~1e-6 m), so each return stays in exactly its
  shifted 1 m voxel and 2 m bin and the per-bin return counts of the copy are
  those of the original moved by ``delta_z / dz`` bins.

Caveats (the transform changes elevation, not biology)
------------------------------------------------------
* The shifted column has no returns between the ground cut (``z_min``, 1 m)
  and ``z_min + delta_z``: no stem or understory there, unlike a real stand of
  that height.
* Crown architecture, occlusion, multiple-return statistics and beam
  divergence are those of the shorter stand.

Use
---
* Subset level: :func:`plan_zshift` turns a z-shift subset spec
  (``configs/datasets/<v>/<subset>.yaml``: ``extends`` + ``zshift``), the
  stands table and the parent's lists into the subset's plan (one row per
  original footprint: train/val copies and probe copies). It fails on a stand
  without a height (never skips it). :func:`child_lists` and
  :func:`probe_list` give the subset's lists (parent order + sorted additions).
* Version level: :func:`compute_zshift` writes the planned files that the base
  folders ``data/<v>/samples_zshift*`` do not hold yet (no-clobber publish,
  explicit file lists, never deletes or rewrites a file); a planned file that
  exists must open and carry the planned stand and shift.
* ``dl-lidar-lai-subset build`` and ``scripts/make_zshift_dataset.py`` call
  both. ``dl-lidar-lai-augment-zshift`` (off by default) shifts every sample of
  a stand via :func:`shift_directory` into ``samples_zshift_cli`` (never the
  shared base folder ``samples_zshift``).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from ..data.build import PublishExists, make_dirs, publish_npz
from ..utils.logging_utils import get_logger

_log = get_logger(__name__)

# Key that records the shift (meters) inside a shifted sample and every copy
# derived from it.
ZSHIFT_KEY = "augmentation_zshift_m"


def _file_seed(seed: int, *parts: str) -> int:
    """Deterministic 64-bit seed derived from ``(seed, *parts)``."""
    h = hashlib.blake2b(digest_size=8)
    h.update(str(int(seed)).encode())
    for p in parts:
        h.update(b"\x00")
        h.update(str(p).encode())
    return int.from_bytes(h.digest(), "little", signed=False)


def zshift_tag(delta_z_m: int) -> str:
    """On-disk augmentation tag, e.g. ``zshift+4m``."""
    return f"zshift+{int(delta_z_m)}m"


def zshift_file_name(stem: str, delta_z_m: int) -> str:
    """Output file name of the shifted copy of ``<stem>.npz``."""
    return f"{stem}__{zshift_tag(delta_z_m)}.npz"


def pick_delta_z(
    sample_id: str,
    deltas: Sequence[int],
    *,
    seed: int,
    salt: str = "zshift",
) -> int:
    """Pick one shift from ``deltas``, deterministically per ``sample_id``.

    The draw depends only on ``(seed, salt, sample_id)`` and on the *set* of
    candidate shifts (they are sorted first), so resuming an interrupted run
    or re-ordering the candidate list picks the same shift for the same
    sample. Use a different ``salt`` for an independent draw.
    """
    cands = sorted({int(d) for d in deltas})
    if not cands:
        raise ValueError("deltas must not be empty")
    rng = np.random.default_rng(_file_seed(seed, salt, str(sample_id)))
    return int(cands[int(rng.integers(len(cands)))])


def _bin_height(data: Mapping[str, np.ndarray], n_z: int, bin_height_m: int | None) -> int:
    """Height of one profile bin in meters (an integer)."""
    if bin_height_m is not None:
        dz = float(bin_height_m)
    elif "prediction_size_z_m" in data and int(data["prediction_size_z_m"]) > 0:
        dz = float(data["prediction_size_z_m"])
    elif "max_height_m" in data and int(data["max_height_m"]) > 0 and n_z > 0:
        dz = float(data["max_height_m"]) / n_z
    else:
        raise ValueError(
            "cannot determine the profile bin height: the sample has neither "
            "'prediction_size_z_m' nor 'max_height_m'; pass bin_height_m"
        )
    if dz <= 0 or abs(dz - round(dz)) > 1e-9:
        raise ValueError(f"profile bin height must be a positive whole number of metres (got {dz})")
    return int(round(dz))


def validate_delta_z(delta_z_m: float, bin_height_m: int) -> tuple[int, int]:
    """Return ``(delta_z_int, n_bins)`` or raise ``ValueError``.

    ``delta_z_m`` must be a positive whole multiple of ``bin_height_m`` (with
    2 m bins: an even number of meters) so the profile moves by whole bins.
    """
    d = float(delta_z_m)
    if not np.isfinite(d) or abs(d - round(d)) > 1e-6:
        raise ValueError(f"delta_z must be a whole number of metres (got {delta_z_m})")
    d_int = int(round(d))
    if d_int <= 0:
        raise ValueError(f"delta_z must be positive (got {d_int} m)")
    if d_int % int(bin_height_m) != 0:
        raise ValueError(
            f"delta_z must be a multiple of the {bin_height_m} m profile bin height "
            f"(an even number of metres for 2 m bins) so the label moves by whole "
            f"bins; got {d_int} m"
        )
    return d_int, d_int // int(bin_height_m)


def shift_profile(profile: np.ndarray, n_bins: int) -> np.ndarray:
    """Move a vertical profile up by ``n_bins`` bins, zero-filling below.

    Raises ``ValueError`` if any non-zero value would be pushed past the top
    bin, so leaf area can never be silently dropped.
    """
    prof = np.asarray(profile)
    n_z = prof.shape[0]
    if n_bins < 0:
        raise ValueError(f"n_bins must be >= 0 (got {n_bins})")
    if n_bins == 0:
        return prof.copy()
    lost = prof[max(0, n_z - n_bins):]
    if np.any(lost != 0):
        top = int(np.flatnonzero(prof != 0).max())
        raise ValueError(
            f"z-shift overflow: the profile has non-zero bin {top} and a shift of "
            f"{n_bins} bin(s) would push it past the top bin {n_z - 1}"
        )
    out = np.zeros_like(prof)
    if n_bins < n_z:
        out[n_bins:] = prof[: n_z - n_bins]
    return out


def shift_z_values(z: np.ndarray, delta_z_m: int) -> np.ndarray:
    """Return ``z + delta_z_m`` in ``z``'s dtype, keeping every value's meter.

    ``delta_z_m`` is a whole number of meters, so mathematically
    ``floor(z + d) == floor(z) + d``. In float32 the sum can round up onto
    the next integer boundary (e.g. ``3.9999998 + 8 -> 12.0``), which would
    move that return into the next voxel / bin. Such values are nudged down
    by one ulp. NaN/Inf are passed through.
    """
    z_in = np.asarray(z)
    z64 = z_in.astype(np.float64)
    out = (z64 + float(delta_z_m)).astype(z_in.dtype)
    fin = np.isfinite(z64)
    if fin.any():
        idx = np.flatnonzero(fin)
        want = np.floor(z64[idx]) + float(delta_z_m)
        got = np.floor(out[idx].astype(np.float64))
        hi = got > want
        if hi.any():
            j = idx[hi]
            out[j] = np.nextafter(out[j], np.asarray(-np.inf, dtype=out.dtype))
    return out


def shift_sample_arrays(
    data: Mapping[str, np.ndarray],
    delta_z_m: float,
    *,
    bin_height_m: int | None = None,
) -> dict[str, np.ndarray]:
    """Pure-array z-shift of one sample (see the module docstring).

    ``data`` is the dict of arrays of one sample NPZ; a new dict is returned
    and ``data`` is not modified. Raises ``ValueError`` for an invalid shift,
    an overflowing profile or point cloud, or an already-shifted sample.
    """
    if ZSHIFT_KEY in data:
        raise ValueError(
            f"sample {str(data.get('sample_id', '?'))!r} is already z-shifted "
            f"by {float(data[ZSHIFT_KEY])} m; refusing to shift it again"
        )
    out = {k: np.array(v, copy=True) for k, v in data.items()}

    prof = np.asarray(out["profile_partial_lai"])
    n_z = int(prof.shape[0])
    dz = _bin_height(out, n_z, bin_height_m)
    d, n_bins = validate_delta_z(delta_z_m, dz)
    max_h = float(out["max_height_m"]) if ("max_height_m" in out and int(out["max_height_m"]) > 0) \
        else float(n_z * dz)
    sid = str(out["sample_id"]) if "sample_id" in out else "?"

    # ---- label ---------------------------------------------------------
    try:
        out["profile_partial_lai"] = shift_profile(prof, n_bins)
    except ValueError as e:
        raise ValueError(f"{sid}: {e}") from None
    if "canopy_top_bin" in out:
        ctb = int(out["canopy_top_bin"])
        out["canopy_top_bin"] = np.asarray(ctb + n_bins if ctb >= 0 else ctb,
                                           dtype=np.asarray(data["canopy_top_bin"]).dtype)
    # total_lai is unchanged on purpose (copied as is).

    # ---- points --------------------------------------------------------
    pts = np.asarray(out["points_xyz"])
    if pts.shape[0] > 0:
        z_new = shift_z_values(pts[:, 2], d)
        fin = np.isfinite(z_new)
        if fin.any() and float(np.max(z_new[fin])) >= max_h:
            raise ValueError(
                f"{sid}: z-shift overflow: the highest return would sit at "
                f"{float(np.max(z_new[fin])):.2f} m >= max_height_m = {max_h:g} m "
                f"after a {d} m shift"
            )
        pts = pts.copy()
        pts[:, 2] = z_new
        out["points_xyz"] = pts

    # ---- geometry: origins unchanged, z extents informational ----------
    for key in ("prediction_size_m", "context_size_m"):
        if key in out:
            sz = np.asarray(out[key]).copy()
            sz[2] = sz[2] + d
            out[key] = sz

    # ---- provenance ----------------------------------------------------
    tag = zshift_tag(d)
    sid_old = str(out["sample_id"]) if "sample_id" in out else ""
    out["sample_id"] = np.array(f"{sid_old}__{tag}")
    out["augmentation"] = np.array(tag)
    out[ZSHIFT_KEY] = np.asarray(float(d), dtype=np.float64)
    return out


def _atomic_savez(out_path: Path, data: Mapping[str, np.ndarray], *, replace: bool = False) -> None:
    """``np.savez_compressed`` through the no-clobber publish (``data.build.publish_npz``).

    A temp file in the target folder, fsync, ``os.link`` to the name, unlink the
    temp: a killed process leaves only a ``.<name>.tmp.<pid>.<n>`` temp (never a
    truncated ``.npz``), and an existing file is never overwritten in place
    (base files may be hard-linked): ``PublishExists`` unless ``replace`` (which
    keeps the old file as ``<name>.replaced-<utc>``). The bytes are those of
    ``np.savez_compressed(path, ...)``.
    """
    publish_npz(Path(out_path), data, replace=replace)


def record_from_npz(path: Path) -> dict:
    """Index record of a sample NPZ (header read; ``points_xyz`` is not loaded)."""
    with np.load(path, allow_pickle=False) as d:
        files = set(d.files)
        rec = {
            "stand_id": str(d["stand_id"]),
            "sample_id": str(d["sample_id"]),
            "path": str(path),
            "augmentation": str(d["augmentation"]) if "augmentation" in files else "none",
            "zshift_m": float(d[ZSHIFT_KEY]) if ZSHIFT_KEY in files else 0.0,
            "n_points": int(d["n_points"]),
            "total_lai": float(d["total_lai"]),
            "canopy_top_bin": int(d["canopy_top_bin"]) if "canopy_top_bin" in files else -1,
            "context_size_m": d["context_size_m"].astype(float).tolist(),
            "prediction_size_m": d["prediction_size_m"].astype(float).tolist(),
            "prediction_origin_world": d["prediction_origin_world"].astype(float).tolist(),
        }
    return rec


def is_readable_npz(path: Path, required: Iterable[str] = ("points_xyz",)) -> bool:
    """True if ``path`` opens as a zip and holds every ``required`` array.

    Opening reads the zip's central directory, which is written last, so a
    file truncated by a killed writer fails here.
    """
    try:
        with zipfile.ZipFile(path) as zf:
            names = set(zf.namelist())
    except (OSError, zipfile.BadZipFile):
        return False
    return all(f"{k}.npy" in names for k in required)


def shifted_sample(in_path: Path, *, delta_z_m: float, bin_height_m: int | None = None) -> dict:
    """The arrays of the z-shifted copy of one sample file, as ``shift_sample_npz`` writes them (also used by
    ``dl-lidar-lai-subset restore``, which hashes the bytes before it publishes them)."""
    with np.load(in_path, allow_pickle=False) as d:
        data = {k: d[k] for k in d.files}
    if "sample_id" not in data:
        data["sample_id"] = np.array(Path(in_path).stem)
    return shift_sample_arrays(data, delta_z_m, bin_height_m=bin_height_m)


def shift_sample_npz(
    in_path: Path,
    out_path: Path,
    *,
    delta_z_m: float,
    bin_height_m: int | None = None,
    replace: bool = False,
) -> dict:
    """Write the z-shifted copy of one sample file (no-clobber); return its index record."""
    out = shifted_sample(in_path, delta_z_m=delta_z_m, bin_height_m=bin_height_m)
    _atomic_savez(Path(out_path), out, replace=replace)
    prof = out["profile_partial_lai"]
    return {
        "stand_id": str(out["stand_id"]) if "stand_id" in out else Path(in_path).parent.name,
        "sample_id": str(out["sample_id"]),
        "path": str(out_path),
        "augmentation": str(out["augmentation"]),
        "zshift_m": float(out[ZSHIFT_KEY]),
        "n_points": int(out["n_points"]) if "n_points" in out else int(out["points_xyz"].shape[0]),
        "total_lai": float(out["total_lai"]) if "total_lai" in out else float(np.sum(prof)),
        "canopy_top_bin": int(out["canopy_top_bin"]) if "canopy_top_bin" in out else -1,
        "context_size_m": np.asarray(out["context_size_m"]).astype(float).tolist()
        if "context_size_m" in out else None,
        "prediction_size_m": np.asarray(out["prediction_size_m"]).astype(float).tolist()
        if "prediction_size_m" in out else None,
        "prediction_origin_world": np.asarray(out["prediction_origin_world"]).astype(float).tolist()
        if "prediction_origin_world" in out else None,
        "source_path": str(in_path),
    }


def shift_file_list(
    jobs: Sequence[tuple[str | Path, str | Path, int]],
    *,
    resume: bool = True,
    bin_height_m: int | None = None,
    replace: bool = False,
) -> list[dict]:
    """Shift explicit ``(in_path, out_path, delta_z_m)`` jobs; return records.

    Resume (``resume=True``): an output that already exists and opens as a
    complete NPZ is kept (its record is read back from the header); an
    unreadable one is reported (``ValueError``), never deleted or rewritten.
    ``resume=False``: an existing output is ``PublishExists`` unless
    ``replace`` (the old file is kept as ``<name>.replaced-<utc>``).
    """
    records: list[dict] = []
    n_written = n_skipped = 0
    t0 = time.perf_counter()
    for in_path, out_path, d in jobs:
        in_path, out_path = Path(in_path), Path(out_path)
        if resume and out_path.exists():
            if not is_readable_npz(out_path):
                raise ValueError(f"z-shift: {out_path} exists but does not open as a complete NPZ; "
                                 "it is reported, never rewritten (inspect and remove it by hand)")
            rec = record_from_npz(out_path)
            rec["source_path"] = str(in_path)
            records.append(rec)
            n_skipped += 1
            continue
        records.append(shift_sample_npz(in_path, out_path, delta_z_m=d,
                                        bin_height_m=bin_height_m, replace=replace))
        n_written += 1
    _log.info("z-shift: %d jobs -> %d new, %d kept in %.1fs",
              len(jobs), n_written, n_skipped, time.perf_counter() - t0)
    return records


def shift_directory(
    in_dir: Path,
    out_dir: Path,
    *,
    delta_z_list: Iterable[int],
    per_sample_random: bool = False,
    rng: np.random.Generator | None = None,
    seed: int = 0,
    resume: bool = True,
) -> list[dict]:
    """Shift every ``*.npz`` in ``in_dir`` (the ``dl-lidar-lai-augment-zshift`` path).

    * ``per_sample_random=False``: one copy per shift in ``delta_z_list``.
    * ``per_sample_random=True``: one copy per sample, its shift drawn with
      :func:`pick_delta_z` from ``(seed, sample_id)`` so a resumed run picks
      the same shift. ``rng`` is unused.

    Every shift must be a positive multiple of the samples' bin height (even
    meters for 2 m bins). Resume semantics as in :func:`shift_file_list`.
    """
    raw = list(delta_z_list)
    for d in raw:  # fail before writing anything
        if abs(float(d) - round(float(d))) > 1e-6:
            raise ValueError(f"delta_z must be a whole number of metres (got {d})")
    deltas = [int(round(float(d))) for d in raw]
    if not deltas:
        return []
    make_dirs(out_dir)
    files = sorted(in_dir.glob("*.npz"))
    jobs: list[tuple[Path, Path, int]] = []
    for f in files:
        chosen = [pick_delta_z(f.stem, deltas, seed=seed)] if per_sample_random else deltas
        for d in chosen:
            jobs.append((f, out_dir / zshift_file_name(f.stem, d), d))
    t0 = time.perf_counter()
    records = shift_file_list(jobs, resume=resume)
    _log.info(
        "z-shift [%s]: %d in -> %d out in %.1fs (deltas=%s, per_sample_random=%s)",
        in_dir.name, len(files), len(records), time.perf_counter() - t0,
        deltas, per_sample_random,
    )
    return records


# =============================================================================
# Subset-level planner
# =============================================================================
#
# A z-shift subset (configs/datasets/<v>/<subset>.yaml: ``extends: <parent>`` + a
# ``zshift`` block) adds, for every original footprint of its tall train/val
# stands, one shifted copy (seeded by the footprint id) and its thinned and
# rotated copies, and one probe copy per original footprint of the test stands.
# The plan is the subset's record of that (``zshift_plan.csv``); the files live
# in the version's base folders and are shared with every subset that plans the
# same name (the delta is part of the name).

PLAN_COLUMNS = ("split", "stand_id", "height_m", "sample_id", "zshift_m", "kind", "source_path", "out_path")
ZS_KIND = "samples_zshift"
ZS_THIN_KIND = "samples_zshift_thinned"
ZS_ROT_KIND = "samples_zshift_rotated"
ZS_PROBE_KIND = "samples_zshift_probe"
SHIFT_SPLITS = ("train", "val")
_ORIGINAL_RE = re.compile(r"^samples/(?P<stand>[^/]+)/(?P<fp>(?P=stand)__c\d{3}_\d{3})\.npz$")
FINGERPRINT_RULE = (
    "sha256 (first 16 hex) of the sort_keys JSON of {source, seed, min_height, shift_sets (str keys, sorted), "
    "probe_shifts, thin, angles, smoke, footprints (sorted sample_ids of zshift_plan.csv)}, the key of "
    "scripts/make_zshift_dataset.py (Plan.fingerprint); for subsets built in the layout, source is "
    "'<version>/subsets/<parent>'")


class ZShiftPlanError(ValueError):
    """The z-shift plan cannot be made (a stand without a height, a missing shift set, a wrong stand list)."""


@dataclass(frozen=True)
class PlanRow:
    """One planned shifted copy of one original footprint (version-relative paths)."""
    split: str            # train | val (training copies) or test (probe)
    stand_id: str
    height_m: int
    sample_id: str        # the original footprint id, <stand>__cIII_JJJ
    zshift_m: int
    kind: str             # train_val | probe
    source_path: str      # samples/<stand>/<fp>.npz
    out_path: str         # samples_zshift[_probe]/<stand>/<fp>__zshift+<D>m.npz

    def astuple(self) -> tuple:
        return tuple(getattr(self, c) for c in PLAN_COLUMNS)


def originals_of(files: Iterable[str]) -> dict[str, list[tuple[str, str]]]:
    """{stand: sorted [(footprint id, entry)]} of the original samples (``samples/<stand>/<stand>__cIII_JJJ.npz``)
    among version-relative list entries."""
    out: dict[str, list[tuple[str, str]]] = {}
    for e in files:
        m = _ORIGINAL_RE.match(e)
        if m:
            out.setdefault(m.group("stand"), []).append((m.group("fp"), e))
    return {k: sorted(v) for k, v in out.items()}


def plan_zshift(
    zspec: Mapping,
    *,
    parent_stands: Mapping[str, Sequence[str]],
    parent_files: Mapping[str, Sequence[str]],
    heights: Mapping[str, int | None],
    bin_height_m: int,
) -> list[PlanRow]:
    """The plan of a z-shift subset (see the section comment): the train/val rows by split, stand (parent order)
    and footprint, then the probe rows.

    ``zspec``: the subset spec's ``zshift`` block (min_height_m, shift_sets_m, probe_shifts_m, seed, salt,
    probe_salt, stands, probe_stands). ``parent_stands``/``parent_files``: the parent's split assignment and lists
    (version-relative entries). ``heights``: stand -> nominal_height_m from the version's stands table.

    Every stand of the parent's train/val/test must have a height: a stand without one is an error, never
    skipped. The tall train/val stands must equal ``zspec['stands']``; each needs a shift set; every shift must
    be a positive multiple of the bin height; every tall stand must have at least one original footprint in the
    parent list.
    """
    min_h = int(zspec["min_height_m"])
    sets = {int(k): sorted({int(d) for d in v}) for k, v in zspec["shift_sets_m"].items()}
    probe_shifts = sorted({int(d) for d in zspec.get("probe_shifts_m") or []})
    seed = int(zspec["seed"])
    salt, probe_salt = str(zspec["salt"]), str(zspec["probe_salt"])
    for name, ds in [*((f"{h} m", v) for h, v in sets.items()), ("probe", probe_shifts)]:
        for d in ds:
            try:
                validate_delta_z(d, bin_height_m)
            except ValueError as e:
                raise ZShiftPlanError(f"shift set {name}: {e}") from None

    def height(stand: str) -> int:
        h = heights.get(stand)
        if h is None:
            raise ZShiftPlanError(f"stand {stand} has no height (nominal_height_m) in the stands table; the planner "
                                  "fails rather than skipping it")
        return int(h)

    for split in ("train", "val", "test"):
        for stand in parent_stands.get(split, []):
            height(stand)
    originals = originals_of(e for split in ("train", "val", "test") for e in parent_files.get(split, []))
    rows: list[PlanRow] = []
    for split in SHIFT_SPLITS:
        tall = [s for s in parent_stands.get(split, []) if height(s) >= min_h]
        want = list((zspec.get("stands") or {}).get(split, []))
        if tall != want:
            raise ZShiftPlanError(f"{split}: the stands with height >= {min_h} m are {tall}, zshift.stands.{split} "
                                  f"names {want}")
        for stand in tall:
            h = height(stand)
            if h not in sets:
                raise ZShiftPlanError(f"stand {stand} ({h} m >= {min_h} m) has no shift set in shift_sets_m")
            fps = originals.get(stand, [])
            if not fps:
                raise ZShiftPlanError(f"stand {stand}: no original footprint in the parent's {split} list")
            for fp, src in fps:
                d = pick_delta_z(fp, sets[h], seed=seed, salt=salt)
                rows.append(PlanRow(split, stand, h, fp, d, "train_val", src,
                                    f"{ZS_KIND}/{stand}/{zshift_file_name(fp, d)}"))
    if probe_shifts:
        test = list(parent_stands.get("test", []))
        if "probe_stands" in zspec and list(zspec["probe_stands"]) != test:
            raise ZShiftPlanError(f"probe_stands {list(zspec['probe_stands'])} are not the parent's test stands {test}")
        for stand in test:
            h = height(stand)
            for fp, src in originals.get(stand, []):
                d = pick_delta_z(fp, probe_shifts, seed=seed, salt=probe_salt)
                rows.append(PlanRow("test", stand, h, fp, d, "probe", src,
                                    f"{ZS_PROBE_KIND}/{stand}/{zshift_file_name(fp, d)}"))
    return rows


def derived_names(out_path: str, thin_pcts: Sequence[int], angles: Sequence[int]) -> tuple[list[str], list[str]]:
    """The thinned and rotated copies of a shifted file (version-relative), named as thin/rotate name them."""
    p = Path(out_path)
    stand, stem = p.parent.name, p.stem
    thinned = [f"{ZS_THIN_KIND}/{stand}/{stem}__thin-{int(q):02d}pct.npz" for q in thin_pcts]
    rotated = [f"{ZS_ROT_KIND}/{stand}/{stem}__rot{int(a):03d}.npz" for a in angles]
    return thinned, rotated


def plan_outputs(row: PlanRow, thin_pcts: Sequence[int], angles: Sequence[int]) -> list[str]:
    """Every file a plan row stands for: the shifted copy plus (training rows) its thinned and rotated copies."""
    if row.kind == "probe":
        return [row.out_path]
    t, r = derived_names(row.out_path, thin_pcts, angles)
    return [row.out_path, *t, *r]


def child_lists(parent_files: Mapping[str, Sequence[str]], plan: Sequence[PlanRow], thin_pcts: Sequence[int],
                angles: Sequence[int]) -> dict[str, list[str]]:
    """The z-shift subset's lists: the parent list (order kept) + the sorted new files of that split."""
    out = {}
    for split in parent_files:
        add = sorted(p for r in plan if r.split == split and r.kind == "train_val"
                     for p in plan_outputs(r, thin_pcts, angles))
        out[split] = list(parent_files[split]) + add
    return out


def probe_list(plan: Sequence[PlanRow]) -> list[str]:
    return sorted(r.out_path for r in plan if r.kind == "probe")


def plan_csv_bytes(plan: Sequence[PlanRow]) -> bytes:
    """The bytes of zshift_plan.csv (the format of pandas to_csv)."""
    import pandas as pd

    return pd.DataFrame([r.astuple() for r in plan], columns=list(PLAN_COLUMNS)).to_csv(index=False).encode()


def read_plan_csv(path_or_bytes: str | os.PathLike | bytes) -> list[PlanRow]:
    import csv
    import io

    raw = path_or_bytes if isinstance(path_or_bytes, bytes) else Path(path_or_bytes).read_bytes()
    rows = list(csv.reader(io.StringIO(raw.decode(), newline="")))
    if not rows or tuple(rows[0]) != PLAN_COLUMNS:
        raise ZShiftPlanError(f"zshift plan: header must be {','.join(PLAN_COLUMNS)}")
    return [PlanRow(r[0], r[1], int(r[2]), r[3], int(r[4]), r[5], r[6], r[7]) for r in rows[1:]]


def zshift_fingerprint(source: str, z: Mapping, footprints: Iterable[str]) -> str:
    """The build fingerprint (FINGERPRINT_RULE): ``source`` and the zshift parameters ``z`` (seed, min_height_m,
    shift_sets_m, probe_shifts_m, thin_remove_percent, rotate_angles_deg, smoke)."""
    key = {"source": source, "seed": z["seed"], "min_height": z["min_height_m"],
           "shift_sets": {str(k): v for k, v in sorted((int(k), v) for k, v in z["shift_sets_m"].items())},
           "probe_shifts": z["probe_shifts_m"], "thin": z["thin_remove_percent"], "angles": z["rotate_angles_deg"],
           "smoke": z.get("smoke", False), "footprints": sorted(footprints)}
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]


# =============================================================================
# Version-level compute (explicit plan -> files in the base folders)
# =============================================================================

@dataclass
class ComputeTask:
    """The files of one plan row that are missing from the base (absolute paths; picklable for the pool)."""
    task_id: str
    stand: str
    src: str
    out: str
    delta_z_m: int
    thinned: list            # [(pct, out path)] still to write
    rotated: list            # [(angle, out path)] still to write
    write_shift: bool
    seed: int
    bin_height_m: int


def _check_existing(path: Path, stand: str, delta_z_m: int) -> None:
    """A planned file that exists must open and carry the planned stand and shift (else it is reported)."""
    if not is_readable_npz(path):
        raise ValueError(f"{path}: exists but does not open as a complete NPZ (reported, never rewritten)")
    with np.load(path, allow_pickle=False) as d:
        st = str(d["stand_id"])
        dz = float(d[ZSHIFT_KEY]) if ZSHIFT_KEY in d.files else None
    if st != stand or dz is None or int(round(dz)) != int(delta_z_m):
        raise ValueError(f"{path}: header stand/zshift {st}/{dz} != planned {stand}/{delta_z_m}")


def compute_tasks(version_dir: str | os.PathLike, plan: Sequence[PlanRow], *, thin_pcts: Sequence[int],
                  angles: Sequence[int], seed: int, bin_height_m: int) -> tuple[list[ComputeTask], dict]:
    """Split the plan into the files the base already holds (checked) and the tasks for the missing ones."""
    base = Path(version_dir)
    tasks: list[ComputeTask] = []
    n = {"planned": 0, "present": 0, "missing": 0}
    for r in plan:
        out = base / r.out_path
        names = plan_outputs(r, thin_pcts, angles)
        n["planned"] += len(names)
        have_shift = out.exists()
        if have_shift:
            _check_existing(out, r.stand_id, r.zshift_m)
        thinned, rotated = [], []
        if r.kind == "train_val":
            t, ro = derived_names(r.out_path, thin_pcts, angles)
            for q, rel in zip(thin_pcts, t):
                (thinned.append((int(q), str(base / rel))) if not (base / rel).exists()
                 else _check_existing(base / rel, r.stand_id, r.zshift_m))
            for a, rel in zip(angles, ro):
                (rotated.append((int(a), str(base / rel))) if not (base / rel).exists()
                 else _check_existing(base / rel, r.stand_id, r.zshift_m))
        missing = (0 if have_shift else 1) + len(thinned) + len(rotated)
        n["missing"] += missing
        n["present"] += len(names) - missing
        if missing:
            src = base / r.source_path
            if not have_shift and not src.is_file():
                raise FileNotFoundError(f"{src}: the source footprint of a planned shift is missing")
            tasks.append(ComputeTask(f"{r.stand_id} {r.sample_id}", r.stand_id, str(src), str(out), int(r.zshift_m),
                                     thinned, rotated, not have_shift, int(seed), int(bin_height_m)))
    return tasks, n


def unlisted_present(version_dir: str | os.PathLike, plan: Sequence[PlanRow], *, thin_pcts: Sequence[int],
                     angles: Sequence[int], listed: Mapping[str, tuple[int, str]]) -> list[str]:
    """Planned files that exist in the base but are not in checks/files.sha256 (``listed``: path -> (size, sha256))
    or have another size there: written outside a build, so a builder refuses to adopt them."""
    base = Path(version_dir)
    out = []
    for r in plan:
        for rel in plan_outputs(r, thin_pcts, angles):
            p = base / rel
            if p.exists() and (rel not in listed or listed[rel][0] != p.stat().st_size):
                out.append(rel)
    return out


def run_compute_task(t: ComputeTask) -> list[dict]:
    """Write the missing files of one plan row: the shifted copy (from the original) and the derived copies (from
    the shifted copy, seeded by its file name as in ``thin_directory``). Returns one record per file
    written: {path, sha256, size}."""
    from .rotate import rotate_sample_npz
    from .thinning import _file_seed, thin_sample_npz

    out = Path(t.out)
    written = []

    def rec(p: Path) -> dict:
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        return {"path": str(p), "sha256": h, "size": p.stat().st_size}

    if t.write_shift:
        shift_sample_npz(Path(t.src), out, delta_z_m=t.delta_z_m, bin_height_m=t.bin_height_m)
        written.append(rec(out))
    for pct, p in t.thinned:
        rng = np.random.default_rng(_file_seed(t.seed, "thin", out.name, pct))
        thin_sample_npz(out, Path(p), remove_percent=pct, rng=rng)
        written.append(rec(Path(p)))
    for ang, p in t.rotated:
        rotate_sample_npz(out, Path(p), angle_deg=float(ang))
        written.append(rec(Path(p)))
    return written


def compute_zshift(version_dir: str | os.PathLike, plan: Sequence[PlanRow], *, thin_pcts: Sequence[int],
                   angles: Sequence[int], seed: int, bin_height_m: int, workers: int = 1,
                   dry_run: bool = False) -> dict:
    """Compute every planned file the base does not hold yet (call inside ``data.build.version_lock``).

    Never deletes, renames or rewrites a file: present files are checked (open + stand + shift), missing ones are
    published no-clobber. A planned shift that would overflow the column is refused by ``shift_sample_arrays``.
    Returns {planned, present, missing, written: [{path (version-relative), sha256, size}]}.
    """
    from ..cli._pool import resolve_num_workers, run_per_stand

    base = Path(version_dir)
    tasks, n = compute_tasks(base, plan, thin_pcts=thin_pcts, angles=angles, seed=seed, bin_height_m=bin_height_m)
    if dry_run or not tasks:
        return {**n, "written": []}
    nw = resolve_num_workers(workers, len(tasks))
    results, failures = run_per_stand(run_compute_task, tasks, num_workers=nw, desc="zshift")
    written = [dict(r, path=Path(r["path"]).relative_to(base).as_posix()) for lst in results for r in lst]
    if failures:
        raise RuntimeError(f"z-shift compute: {len(failures)}/{len(tasks)} task(s) failed, first: {failures[:3]} "
                           f"({len(written)} files written, not yet recorded; re-running the same build resumes it: "
                           "it records them and computes the rest)")
    if len(written) != n["missing"]:
        raise RuntimeError(f"z-shift compute: {len(written)} files written for {n['missing']} missing")
    return {**n, "written": sorted(written, key=lambda r: r["path"])}


def union_index_rows(version_dir: str | os.PathLike, plan: Sequence[PlanRow], rels: Iterable[str]) -> dict[str, list]:
    """Rows of the union kind indexes (``samples_zshift*/<kind>_index.parquet``) for the given files, with the
    columns of the existing union indexes (no subset-specific 'split' column)."""
    base = Path(version_dir)
    by_out = {}
    for r in plan:
        for p in plan_outputs(r, [], []):
            by_out[p] = r
    variant = {ZS_KIND: "zshift", ZS_THIN_KIND: "zshift_thinned", ZS_ROT_KIND: "zshift_rotated",
               ZS_PROBE_KIND: "zshift_probe"}
    out: dict[str, list] = {}
    for rel in sorted(rels):
        kind = rel.split("/", 1)[0]
        name = Path(rel).name
        shifted = f"{ZS_PROBE_KIND if kind == ZS_PROBE_KIND else ZS_KIND}/{Path(rel).parent.name}/" + (
            name if kind in (ZS_KIND, ZS_PROBE_KIND) else re.sub(r"__(thin-\d+pct|rot\d{3})\.npz$", ".npz", name))
        r = by_out[shifted]
        rec = record_from_npz(base / rel)
        rec["path"] = rel
        rec.update(variant=variant[kind], height_m=int(r.height_m), source_sample_id=r.sample_id,
                   source_path=r.source_path)
        out.setdefault(kind, []).append(rec)
    return out
