"""Random thinning augmentation (docs/WORKFLOW.md §6.2).

Removes a fraction of points from each sample. Ground truth is unchanged
because LAI does not depend on point density.

Also exposed as an on-the-fly augmentation through the same
``thin_points`` helper so the same code path is used in offline + online
modes.
"""
from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path
from typing import Iterable

import numpy as np

from ..data.build import make_dirs, publish_npz
from ..utils.logging_utils import get_logger

_log = get_logger(__name__)


def _file_seed(seed: int, *parts: str) -> int:
    """Deterministic 64-bit seed derived from ``(seed, *parts)``."""
    h = hashlib.blake2b(digest_size=8)
    h.update(str(int(seed)).encode())
    for p in parts:
        h.update(b"\x00")
        h.update(str(p).encode())
    return int.from_bytes(h.digest(), "little", signed=False)


def thin_points(
    xyz: np.ndarray,
    extra: dict[str, np.ndarray] | None = None,
    *,
    keep_fraction: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Randomly subsample ``xyz`` (and any parallel arrays in ``extra``).

    Always keeps at least 1 point so downstream code is happy.
    """
    if not 0.0 < keep_fraction <= 1.0:
        raise ValueError(f"keep_fraction must be in (0, 1] (got {keep_fraction})")
    n = xyz.shape[0]
    if n == 0:
        return xyz, dict(extra or {})
    k = max(1, int(round(n * keep_fraction)))
    if k >= n:
        return xyz, dict(extra or {})
    idx = rng.choice(n, size=k, replace=False)
    out_xyz = xyz[idx]
    out_extra = {key: arr[idx] for key, arr in (extra or {}).items() if arr is not None}
    return out_xyz, out_extra


def thin_sample_npz(in_path: Path, out_path: Path, *, remove_percent: int, rng: np.random.Generator,
                    replace: bool = False) -> dict:
    """Write the thinned copy of one sample (no-clobber publish: an existing ``out_path`` is ``PublishExists``
    unless ``replace``; the bytes are those of ``np.savez_compressed(out_path, ...)``)."""
    data = thinned_sample(in_path, remove_percent=remove_percent, rng=rng)
    make_dirs(out_path.parent)
    publish_npz(out_path, data, replace=replace)
    return {
        "sample_id": str(data["sample_id"]),
        "stand_id": str(data["stand_id"]),
        "path": str(out_path),
        "augmentation": str(data["augmentation"]),
        "n_points": int(data["n_points"]),
    }


def thinned_sample(in_path: Path, *, remove_percent: int, rng: np.random.Generator) -> dict:
    """The arrays of the thinned copy of one sample, in the order ``thin_sample_npz`` writes them (also used by
    ``dl-lidar-lai-subset restore``, which hashes the bytes before it publishes them)."""
    keep_fraction = 1.0 - remove_percent / 100.0
    with np.load(in_path, allow_pickle=False) as d:
        data = {k: d[k] for k in d.files}

    extras: dict[str, np.ndarray] = {}
    if "points_n_returns" in data:
        extras["points_n_returns"] = data["points_n_returns"]
    if "points_return_number" in data:
        extras["points_return_number"] = data["points_return_number"]

    new_xyz, new_extras = thin_points(data["points_xyz"], extras, keep_fraction=keep_fraction, rng=rng)
    data["points_xyz"] = new_xyz
    if "points_n_returns" in new_extras:
        data["points_n_returns"] = new_extras["points_n_returns"]
    if "points_return_number" in new_extras:
        data["points_return_number"] = new_extras["points_return_number"]
    data["n_points"] = np.asarray(new_xyz.shape[0], dtype=np.int64)

    aug = f"thin-{remove_percent:02d}pct"
    sid_old = str(data["sample_id"])
    data["sample_id"] = np.array(f"{sid_old}__{aug}")
    data["augmentation"] = np.array(aug)
    return data


def thin_directory(
    in_dir: Path, out_dir: Path, *,
    remove_percent_list: Iterable[int],
    rng: np.random.Generator | None = None,
    seed: int = 0,
    resume: bool = True,
    files: Iterable[Path] | None = None,
    replace: bool = False,
) -> list[dict]:
    """Thin every ``*.npz`` in ``in_dir`` (or exactly ``files``) by each percentage in the list.

    Resume protocol (``resume=True``): an output already on disk that opens is
    kept (its record is read from the header); one that does not open is
    reported (``ValueError``), never deleted. ``resume=False``: an existing
    output is ``PublishExists`` unless ``replace``. The per-file rng is derived
    deterministically from ``(seed, file_name, pct)`` so that re-running yields
    the same content (``rng`` is unused).
    ``files``: an explicit input list (the layout's builders never glob a
    shared stand folder); default: the sorted ``*.npz`` of ``in_dir``.
    """
    make_dirs(out_dir)
    files = sorted(in_dir.glob("*.npz")) if files is None else [Path(f) for f in files]
    pcts = [int(p) for p in remove_percent_list]
    records: list[dict] = []
    n_written = 0
    n_skipped = 0
    t0 = time.perf_counter()
    for f in files:
        for pct in pcts:
            out = out_dir / f"{f.stem}__thin-{pct:02d}pct.npz"
            if resume and out.exists():
                # Reconstruct a minimal record cheaply from the NPZ header.
                try:
                    with np.load(out, allow_pickle=False) as d:
                        n_pts = int(d["n_points"])
                        sid = str(d["sample_id"])
                        stand = str(d["stand_id"])
                except Exception as e:
                    raise ValueError(f"thinning: {out} exists but does not open ({e}); it is reported, never "
                                     "deleted or rewritten") from None
                else:
                    records.append({
                        "sample_id": sid,
                        "stand_id": stand,
                        "path": str(out),
                        "augmentation": f"thin-{pct:02d}pct",
                        "n_points": n_pts,
                    })
                    n_skipped += 1
                    continue
            file_rng = np.random.default_rng(_file_seed(seed, "thin", f.name, pct))
            records.append(thin_sample_npz(f, out, remove_percent=pct, rng=file_rng, replace=replace))
            n_written += 1
    _log.info(
        "thinning [%s]: %d in -> %d out (%d new, %d skipped) in %.1fs (remove_percent=%s)",
        in_dir.name, len(files), len(records), n_written, n_skipped,
        time.perf_counter() - t0, pcts,
    )
    return records
