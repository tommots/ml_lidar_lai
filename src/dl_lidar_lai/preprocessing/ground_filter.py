"""Ground filter (docs/WORKFLOW.md §3) — remove near-ground returns from a combined point cloud.

The implementation is a simple ``z < z_min`` cutoff because the synthetic
data is generated against a flat virtual ground (no DTM noise). The function
signature is kept ground-filter agnostic so the underlying ``mask`` function
can be swapped (e.g. for a CSF / cloth simulation filter on real UAV LiDAR data).
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from ..utils.logging_utils import get_logger
from ..utils.resources import current_rss_gb

_log = get_logger(__name__)

# A ground-filter is a function ``points_z -> bool_array`` (True == keep).
GroundFilter = Callable[[np.ndarray], np.ndarray]


def zmin_filter(z_min: float) -> GroundFilter:
    """Build a `keep = z >= z_min` filter.

    `z_min` must be a positive integer (in meters). Non-integer values are
    rejected so that the lower z-bins of the ground-truth profile can be
    deterministically zeroed at sample-generation time (see
    ``preprocessing/samples.py`` and docs/DESIGN.md \u00a73).
    """
    if z_min <= 0 or abs(z_min - round(z_min)) > 1e-9:
        raise ValueError(
            f"ground_filter.z_min must be a positive integer (in meters), "
            f"got {z_min!r}."
        )
    z_min_int = int(round(z_min))

    def _f(z: np.ndarray) -> np.ndarray:
        return z >= z_min_int
    _f.__name__ = f"zmin({z_min_int}m)"
    _f.z_min_m = z_min_int  # type: ignore[attr-defined]
    return _f


def filter_las_file(
    in_path: str | Path,
    out_path: str | Path,
    *,
    keep_mask_fn: GroundFilter,
    overwrite: bool = False,
) -> dict:
    """Filter one LAS/LAZ file and write a new file. Returns stats dict.

    The file is **streamed** chunk-by-chunk via laspy's chunk iterator, so
    multi-GB files do not need to be loaded into RAM at once.
    """
    import laspy

    in_path = Path(in_path)
    out_path = Path(out_path)
    if out_path.exists() and not overwrite:
        _log.info("Skipping %s -> %s (exists, overwrite=False)", in_path.name, out_path)
        return {"in_path": str(in_path), "out_path": str(out_path), "skipped": True}

    from ..data.build import make_dirs

    make_dirs(out_path.parent)
    # No in-place write: laspy writes a temp file beside out_path, which is then
    # published no-clobber (overwrite keeps the old file as <name>.replaced-<utc>).
    from ..data.build import publish_tmp, tmp_path

    tmp_out = tmp_path(out_path)
    rss0 = current_rss_gb()
    t0 = time.perf_counter()

    n_in = 0
    n_kept = 0
    chunk_size = 2_000_000  # ~ a few hundred MB peak per chunk

    try:
        with laspy.open(str(in_path)) as reader:
            header = reader.header
            # Open the writer with the same header (point format, scales, etc.); compression follows the output
            # name (laspy would otherwise infer it from the temp name)
            with laspy.open(str(tmp_out), mode="w", header=header,
                            do_compress=out_path.suffix.lower() == ".laz") as writer:
                for chunk in reader.chunk_iterator(chunk_size):
                    n_in += len(chunk)
                    z = np.asarray(chunk.z)  # scaled coordinates
                    keep = keep_mask_fn(z)
                    if keep.dtype != bool:
                        keep = keep.astype(bool)
                    if keep.any():
                        sub = chunk[keep]
                        writer.write_points(sub)
                        n_kept += int(keep.sum())
    except BaseException:
        tmp_out.unlink(missing_ok=True)
        raise

    publish_tmp(tmp_out, out_path, replace=overwrite)
    dt = time.perf_counter() - t0
    n_dropped = n_in - n_kept
    pct_dropped = 100.0 * n_dropped / max(1, n_in)
    rss1 = current_rss_gb()
    _log.info(
        "Filtered %s: %d -> %d points (-%d, %.2f%%) in %.1fs | RSS %.2f -> %.2f GB",
        in_path.name, n_in, n_kept, n_dropped, pct_dropped, dt, rss0, rss1,
    )
    return {
        "in_path": str(in_path),
        "out_path": str(out_path),
        "n_in": n_in,
        "n_kept": n_kept,
        "n_dropped": n_dropped,
        "pct_dropped": pct_dropped,
        "runtime_s": dt,
        "filter": getattr(keep_mask_fn, "__name__", "custom"),
        "skipped": False,
    }


def make_output_path(
    in_path: Path,
    out_dir: Path,
    suffix_template: str,
    *,
    z_min: Optional[float] = None,
) -> Path:
    """Translate ``stand/.../combined_points_classified.las`` into the output layout."""
    suffix = suffix_template
    if z_min is not None:
        # support both ``{z_min:d}`` (integer template) and ``{z_min:.2f}`` (float template)
        try:
            suffix = suffix.format(z_min=int(round(z_min)))
        except (ValueError, TypeError):
            suffix = suffix.format(z_min=float(z_min))
    out_name = f"{in_path.stem}{suffix}{in_path.suffix}"
    return out_dir / out_name
