"""Yaw-rotation augmentation (docs/WORKFLOW.md §6.3).

Yaw-only (pitch/roll would break the gravity-aligned z assumption).
The vertical LAI profile is invariant under yaw, so only the point
coordinates and the prediction-footprint metadata are rotated.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Iterable

import numpy as np

from ..data.build import make_dirs, publish_npz
from ..utils.logging_utils import get_logger

_log = get_logger(__name__)
_NONFINITE_WARNED = False


def yaw_matrix(angle_deg: float) -> np.ndarray:
    """Right-handed yaw rotation around z by ``angle_deg``."""
    a = np.deg2rad(angle_deg)
    c, s = np.cos(a), np.sin(a)
    return np.array(
        [[c, -s, 0.0],
         [s,  c, 0.0],
         [0.0, 0.0, 1.0]], dtype=np.float64
    )


def rotate_points(xyz: np.ndarray, angle_deg: float, *, center: np.ndarray | None = None) -> np.ndarray:
    """Rotate ``xyz`` by ``angle_deg`` (yaw) around an optional center.

    With ``center=None`` we rotate around the centroid of the **finite** points
    so that the augmented sample stays at the same effective location for the
    model; the model's normalization later removes the absolute origin anyway.
    Non-finite rows (NaN/Inf) are passed through unchanged so they remain
    visible to downstream sanity checks rather than being silently zeroed.
    """
    xyz64 = np.asarray(xyz, dtype=np.float64)
    if center is None:
        finite = np.isfinite(xyz64).all(axis=1)
        if not finite.any():
            return xyz.copy()
        center = xyz64[finite].mean(axis=0)
    R = yaw_matrix(angle_deg)
    with np.errstate(invalid="ignore", over="ignore"):
        out = (xyz64 - center) @ R.T + center
    bad = ~np.isfinite(xyz64).all(axis=1)
    if bad.any():
        out[bad] = xyz64[bad]  # preserve original NaN/Inf rows
    with np.errstate(invalid="ignore"):
        return out.astype(xyz.dtype)


def rotate_sample_npz(in_path: Path, out_path: Path, *, angle_deg: float, replace: bool = False) -> dict:
    """Write the rotated copy of one sample (no-clobber publish: an existing ``out_path`` is ``PublishExists``
    unless ``replace``; the bytes are those of ``np.savez_compressed(out_path, ...)``)."""
    data = rotated_sample(in_path, angle_deg=angle_deg)
    make_dirs(out_path.parent)
    publish_npz(out_path, data, replace=replace)
    return {
        "sample_id": str(data["sample_id"]),
        "stand_id": str(data["stand_id"]),
        "path": str(out_path),
        "augmentation": str(data["augmentation"]),
    }


def rotated_sample(in_path: Path, *, angle_deg: float) -> dict:
    """The arrays of the rotated copy of one sample, in the order ``rotate_sample_npz`` writes them (also used by
    ``ml-lidar-lai-subset restore``, which hashes the bytes before it publishes them)."""
    with np.load(in_path, allow_pickle=False) as d:
        data = {k: d[k] for k in d.files}

    pts = data["points_xyz"]
    if pts.shape[0] > 0:
        pts64 = pts.astype(np.float64, copy=False)
        finite_mask = np.isfinite(pts64).all(axis=1)
        n_bad = int((~finite_mask).sum())
        if n_bad:
            # Expected to be 0 (voxelize fills every CSR slot). A non-zero count
            # indicates upstream corruption — log once per process at warning
            # level so it is noticed without flooding the log.
            global _NONFINITE_WARNED
            if not _NONFINITE_WARNED:
                _log.warning(
                    "rotate: %s contains %d non-finite point(s) out of %d; "
                    "rotating finite points only and passing bad rows through. "
                    "This indicates upstream NaN/Inf in points_xyz — please "
                    "rebuild the voxel zarr with `ml-lidar-lai-voxelize`. "
                    "Further occurrences will be silenced.",
                    in_path.name, n_bad, pts.shape[0],
                )
                _NONFINITE_WARNED = True
        if not finite_mask.any():
            center = np.zeros(3, dtype=np.float64)
        else:
            center = pts64[finite_mask].mean(axis=0)
        data["points_xyz"] = rotate_points(pts, angle_deg, center=center)

        # Rotate the prediction- and context-footprint *centers* around the
        # same center, then store the corresponding axis-aligned origin so
        # that ``origin + 0.5 * size`` (used by the model's normalize and by
        # the QC plot) equals the rotated bbox center. Rotating the corner
        # directly would offset the derived center
        # by ``R(size/2) - size/2``, which for a 270° yaw of a 2 m footprint
        # is a 2 m shift — large enough to break both training-time
        # normalization and the QC plot.
        po = data["prediction_origin_world"].astype(np.float64)
        ps = data["prediction_size_m"].astype(np.float64)
        co = data["context_origin_world"].astype(np.float64)
        cs = data["context_size_m"].astype(np.float64)
        pred_center = po + 0.5 * ps
        ctx_center = co + 0.5 * cs
        pred_center_rot = rotate_points(pred_center.reshape(1, 3), angle_deg, center=center)[0]
        ctx_center_rot = rotate_points(ctx_center.reshape(1, 3), angle_deg, center=center)[0]
        data["prediction_origin_world"] = (pred_center_rot - 0.5 * ps).astype(np.float32)
        data["context_origin_world"] = (ctx_center_rot - 0.5 * cs).astype(np.float32)

    aug = f"rot{int(angle_deg):03d}"
    sid_old = str(data["sample_id"])
    data["sample_id"] = np.array(f"{sid_old}__{aug}")
    data["augmentation"] = np.array(aug)
    # Persist the rotation parameters so QC tools (plot_samples) can map
    # the rotated context bbox back into the unrotated stand voxel /
    # mesh frame for the leaf-area overlay.
    data["augmentation_rotation_angle_deg"] = np.array(float(angle_deg), dtype=np.float64)
    data["augmentation_rotation_center_world"] = center.astype(np.float64)
    return data


def rotate_directory(
    in_dir: Path, out_dir: Path, *,
    angles_deg: Iterable[float],
    resume: bool = True,
    files: Iterable[Path] | None = None,
    replace: bool = False,
) -> list[dict]:
    """Rotate every ``*.npz`` in ``in_dir`` (or exactly ``files``) by each angle in the list.

    Resume protocol (``resume=True``): an output already on disk is kept if it
    opens as a complete NPZ (rotation is deterministic, so it is bit-identical
    to what would be written); one that does not open is reported
    (``ValueError``), never kept or deleted silently. ``resume=False``: an
    existing output is ``PublishExists`` unless ``replace``.
    """
    from .zshift import is_readable_npz

    make_dirs(out_dir)
    files = sorted(in_dir.glob("*.npz")) if files is None else [Path(f) for f in files]
    angles_deg = list(angles_deg)
    records: list[dict] = []
    n_written = 0
    n_skipped = 0
    t0 = time.perf_counter()
    for f in files:
        for ang in angles_deg:
            out = out_dir / f"{f.stem}__rot{int(ang):03d}.npz"
            if resume and out.exists():
                if not is_readable_npz(out):
                    raise ValueError(f"rotation: {out} exists but does not open as a complete NPZ; it is "
                                     "reported, never kept or rewritten")
                records.append({
                    "sample_id": f"{f.stem}__rot{int(ang):03d}",
                    "stand_id": in_dir.name,
                    "path": str(out),
                    "augmentation": f"rot{int(ang):03d}",
                })
                n_skipped += 1
                continue
            records.append(rotate_sample_npz(f, out, angle_deg=float(ang), replace=replace))
            n_written += 1
    _log.info(
        "rotation [%s]: %d in -> %d out (%d new, %d skipped) in %.1fs (angles=%s)",
        in_dir.name, len(files), len(records), n_written, n_skipped,
        time.perf_counter() - t0, list(angles_deg),
    )
    return records
