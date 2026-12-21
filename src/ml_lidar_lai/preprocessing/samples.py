"""Training samples (docs/WORKFLOW.md §5) - generate flexible samples from the 1 m base voxels.

A training sample contains:

    * point coordinates (xyz, optionally number_of_returns) in *world*
      coordinates (m), drawn from the *context column* (full vertical
      extent of the stand voxel grid up to ``max_height_m``),
    * the central *prediction column* (xy-centered inside the context, full
      vertical extent),
    * the vertical ground-truth profile of partial LAI in
      ``n_z = max_height_m // prediction_size_z`` bins inside the
      prediction column (bin 0 spans world z in [0, prediction_size_z)),
    * the aggregated total LAI inside the prediction column,
    * the index of the highest bin with non-zero GT (``canopy_top_bin``),
      used by the masked profile loss.

Aggregation rule (docs/DESIGN.md \u00a71):

    profile_partial_lai[k]  =  ( sum of A_leaf in prediction column at z-bin k )
                               / ( prediction_size_xy ** 2 )
    total_lai               =  sum_k profile_partial_lai[k]

Sample grid:
    * Each sample spans the full column height (no z-context window, no stride_z).
    * The grid strides only in xy; for each stand it starts from the
      stand's minimum (i, j) voxel and walks (x first, then y) by
      ``stride_xy`` until the context window no longer fits.
    * Output profile length is fixed = ``max_height_m // prediction_size_z``.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from ..data.build import make_dirs, publish_bytes, publish_npz, replace_record
from ..utils.logging_utils import get_logger

_log = get_logger(__name__)


@dataclass
class SampleSpec:
    context_size_xy: int          # in voxel units (== meters at 1 m resolution)
    prediction_size_xy: int
    prediction_size_z: int
    stride_xy: int
    max_height_m: int             # vertical extent of every sample (input + output)
    min_points_per_sample: int = 0
    drop_if_no_leaf_in_context: bool = False
    # Force the leaf-area grid to zero in voxels with absolute world-z
    # below this threshold (in meters). Compensates the ground-filter step.
    ground_z_min_m: int = 0

    def __post_init__(self):
        for f in ("context_size_xy", "prediction_size_xy",
                  "prediction_size_z", "stride_xy", "max_height_m"):
            v = getattr(self, f)
            if v <= 0 or int(v) != v:
                raise ValueError(f"{f} must be a positive int (got {v})")
        if self.prediction_size_xy > self.context_size_xy:
            raise ValueError("prediction_size_xy must be <= context_size_xy")
        if (self.context_size_xy - self.prediction_size_xy) % 2 != 0:
            raise ValueError(
                "context_size_xy - prediction_size_xy must be even (centered footprint)"
            )
        if self.max_height_m % self.prediction_size_z != 0:
            raise ValueError(
                f"max_height_m ({self.max_height_m}) must be divisible by "
                f"prediction_size_z ({self.prediction_size_z})"
            )
        if int(self.ground_z_min_m) < 0:
            raise ValueError("ground_z_min_m must be >= 0")
        if int(self.min_points_per_sample) < 0:
            raise ValueError("min_points_per_sample must be >= 0")

    @property
    def n_z(self) -> int:
        """Fixed length of the output profile."""
        return int(self.max_height_m) // int(self.prediction_size_z)


def _load_stand_zarr(zarr_path: Path):
    import zarr
    return zarr.open_group(str(zarr_path), mode="r")


def iter_samples_for_stand(
    *,
    stand_id: str,
    zarr_path: Path,
    spec: SampleSpec,
    skip_sample_ids: Optional[set[str]] = None,
):
    """Yield dicts for every accepted sample of one stand."""
    z = _load_stand_zarr(zarr_path)
    leaf = z["leaf_area_m2"][...]                 # (nx, ny, nz) float32
    counts = z["point_count"][...]                # (nx, ny, nz) uint32
    offsets = z["point_offsets"][...]             # (n_vox + 1,) uint64
    has_xyz = "points_xyz" in z
    pts_xyz = z["points_xyz"] if has_xyz else None
    has_nret = "points_n_returns" in z
    pts_nret = z["points_n_returns"] if has_nret else None
    has_retnum = "points_return_number" in z
    pts_retnum = z["points_return_number"] if has_retnum else None

    origin = np.asarray(z.attrs["origin"], dtype=np.float64)
    resolution = float(z.attrs["resolution"])
    nx, ny, nz_grid = leaf.shape

    # ---- zero out leaf areas below the ground-filter cutoff ---------------
    ground_zmin_m = int(getattr(spec, "ground_z_min_m", 0))
    if ground_zmin_m > 0:
        k_zero = int(np.floor((ground_zmin_m - float(origin[2])) / resolution))
        k_zero = max(0, min(nz_grid, k_zero))
        if k_zero > 0:
            leaf = leaf.copy()
            leaf[:, :, :k_zero] = 0.0
            _log.info(
                "[%s] zeroing leaf areas in bottom %d voxels (< %d m world z)",
                stand_id, k_zero, ground_zmin_m,
            )

    cxy = spec.context_size_xy
    pxy = spec.prediction_size_xy
    pz = spec.prediction_size_z
    s_xy = spec.stride_xy
    pad_xy = (cxy - pxy) // 2

    # --- vertical extent: clamp to grid ------------------------------------
    max_h = int(spec.max_height_m)
    n_z_out = spec.n_z
    # Voxel-index range corresponding to world z in [0, max_h):
    k_grid0 = int(np.floor((0.0 - float(origin[2])) / resolution))
    k_grid1 = int(np.ceil((float(max_h) - float(origin[2])) / resolution))
    k_grid0 = max(0, k_grid0)
    k_grid1 = min(nz_grid, k_grid1)
    if k_grid1 <= k_grid0:
        _log.warning(
            "[%s] voxel grid does not overlap [0, %d) m on world z (origin_z=%.2f, "
            "nz=%d, res=%.2f) -- no samples produced",
            stand_id, max_h, float(origin[2]), nz_grid, resolution,
        )
        return

    # Precompute output-bin assignment for each grid slice along z.
    grid_indices = k_grid0 + np.arange(k_grid1 - k_grid0)
    z_world_floor = float(origin[2]) + grid_indices * resolution
    out_bin = np.floor(z_world_floor / float(pz)).astype(np.int64)
    in_range = (out_bin >= 0) & (out_bin < n_z_out)

    # xy starts: from the stand's minimum (i=0, j=0) voxel and stride by s_xy
    i_starts = list(range(0, max(1, nx - cxy + 1), s_xy))
    j_starts = list(range(0, max(1, ny - cxy + 1), s_xy))
    A_g = (pxy * resolution) ** 2

    def voxel_points(i: int, j: int, k0: int, k1: int) -> tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        # Fetch all points in column (i, j) for grid k in [k0, k1) in one shot.
        # The CSR is contiguous along the flat index, so the slab for one (i, j)
        # column at consecutive k spans contiguous flat indices.
        flat_lo = (i * ny + j) * nz_grid + k0
        flat_hi = (i * ny + j) * nz_grid + k1
        s = int(offsets[flat_lo]); e = int(offsets[flat_hi])
        if e <= s or pts_xyz is None:
            return np.empty((0, 3), dtype=np.float32), None, None
        xyz = np.asarray(pts_xyz[s:e])
        nret = np.asarray(pts_nret[s:e]) if pts_nret is not None else None
        rnum = np.asarray(pts_retnum[s:e]) if pts_retnum is not None else None
        return xyz, nret, rnum

    for jc in j_starts:           # outer = y, inner = x: stride x first, then y
        for ic in i_starts:
            ic0 = ic
            jc0 = jc
            ic1 = ic0 + cxy
            jc1 = jc0 + cxy
            if ic1 > nx or jc1 > ny:
                continue
            ip0 = ic0 + pad_xy
            jp0 = jc0 + pad_xy
            ip1 = ip0 + pxy
            jp1 = jp0 + pxy

            sample_id = f"{stand_id}__c{ic0:03d}_{jc0:03d}"
            if skip_sample_ids is not None and sample_id in skip_sample_ids:
                continue

            # ---- GT profile of length n_z_out ---------------------------
            leaf_col = leaf[ip0:ip1, jp0:jp1, k_grid0:k_grid1].sum(axis=(0, 1))
            profile_partial_lai = np.zeros(n_z_out, dtype=np.float32)
            if in_range.any():
                np.add.at(
                    profile_partial_lai,
                    out_bin[in_range],
                    leaf_col[in_range].astype(np.float32) / np.float32(A_g),
                )
            total_lai = float(profile_partial_lai.sum())
            nz_mask = profile_partial_lai > 1e-9
            canopy_top_bin = int(np.where(nz_mask)[0].max()) if nz_mask.any() else -1

            # ---- Optional early reject ----------------------------------
            cnt_ctx = int(counts[ic0:ic1, jc0:jc1, k_grid0:k_grid1].sum())
            if cnt_ctx == 0:
                continue
            if cnt_ctx < spec.min_points_per_sample:
                continue
            if spec.drop_if_no_leaf_in_context:
                if float(leaf[ic0:ic1, jc0:jc1, k_grid0:k_grid1].sum()) <= 0.0:
                    continue

            # ---- Collect points in the context column -------------------
            xyz_chunks: list[np.ndarray] = []
            nret_chunks: list[np.ndarray] = []
            rnum_chunks: list[np.ndarray] = []
            for i in range(ic0, ic1):
                for j in range(jc0, jc1):
                    xyz_v, nret_v, rnum_v = voxel_points(i, j, k_grid0, k_grid1)
                    if xyz_v.shape[0] > 0:
                        xyz_chunks.append(xyz_v)
                        if nret_v is not None:
                            nret_chunks.append(nret_v)
                        if rnum_v is not None:
                            rnum_chunks.append(rnum_v)
            if not xyz_chunks:
                continue
            xyz_all = np.concatenate(xyz_chunks, axis=0)
            if xyz_all.shape[0] == 0:
                continue
            if xyz_all.shape[0] < spec.min_points_per_sample:
                continue
            nret_all = np.concatenate(nret_chunks, axis=0) if nret_chunks else None
            rnum_all = np.concatenate(rnum_chunks, axis=0) if rnum_chunks else None

            ctx_origin_world = origin + np.array(
                [ic0, jc0, k_grid0], dtype=np.float64
            ) * resolution
            ctx_size_m = np.array(
                [cxy * resolution, cxy * resolution, (k_grid1 - k_grid0) * resolution],
                dtype=np.float32,
            )
            pred_origin_world = origin + np.array(
                [ip0, jp0, k_grid0], dtype=np.float64
            ) * resolution
            pred_size_m = np.array(
                [pxy * resolution, pxy * resolution, (k_grid1 - k_grid0) * resolution],
                dtype=np.float32,
            )

            yield {
                "stand_id": stand_id,
                "sample_id": sample_id,
                "context_origin_world": ctx_origin_world.astype(np.float32),
                "context_size_m": ctx_size_m,
                "prediction_origin_world": pred_origin_world.astype(np.float32),
                "prediction_size_m": pred_size_m,
                "points_xyz": xyz_all.astype(np.float32),
                "points_n_returns": nret_all if nret_all is not None else None,
                "points_return_number": rnum_all if rnum_all is not None else None,
                "n_points": int(xyz_all.shape[0]),
                "profile_partial_lai": profile_partial_lai,
                "total_lai": total_lai,
                "canopy_top_bin": canopy_top_bin,
                "max_height_m": int(spec.max_height_m),
                "prediction_size_z_m": int(spec.prediction_size_z),
                "augmentation": "none",
            }


def write_sample_npz(sample: dict, out_path: Path, *, replace: bool = False) -> None:
    """Write one sample NPZ (no-clobber publish: an existing ``out_path`` is ``PublishExists`` unless ``replace``;
    the bytes are those of ``np.savez_compressed(out_path, ...)``)."""
    make_dirs(out_path.parent)
    payload: dict[str, np.ndarray] = {
        "points_xyz": sample["points_xyz"],
        "context_origin_world": sample["context_origin_world"],
        "context_size_m": sample["context_size_m"],
        "prediction_origin_world": sample["prediction_origin_world"],
        "prediction_size_m": sample["prediction_size_m"],
        "profile_partial_lai": sample["profile_partial_lai"],
        "total_lai": np.asarray(sample["total_lai"], dtype=np.float32),
        "n_points": np.asarray(sample["n_points"], dtype=np.int64),
        "canopy_top_bin": np.asarray(sample.get("canopy_top_bin", -1), dtype=np.int64),
        "max_height_m": np.asarray(sample.get("max_height_m", 0), dtype=np.int64),
        "prediction_size_z_m": np.asarray(sample.get("prediction_size_z_m", 0), dtype=np.int64),
    }
    if sample.get("points_n_returns") is not None:
        payload["points_n_returns"] = sample["points_n_returns"]
    if sample.get("points_return_number") is not None:
        payload["points_return_number"] = sample["points_return_number"]
    payload["stand_id"] = np.array(sample["stand_id"])
    payload["sample_id"] = np.array(sample["sample_id"])
    payload["augmentation"] = np.array(sample.get("augmentation", "none"))
    publish_npz(out_path, payload, replace=replace)


def _rec_path(path: Path, path_base: Path | None) -> str:
    """The path a record stores: version-relative POSIX under ``path_base`` (the layout), else absolute."""
    return Path(path).relative_to(path_base).as_posix() if path_base is not None else str(path)


def _record_from_npz(stand_id: str, npz_path: Path, path_base: Path | None = None) -> dict:
    """Reconstruct a metadata record from an existing NPZ (cheap header read)."""
    with np.load(npz_path, allow_pickle=False) as d:
        return {
            "stand_id": stand_id,
            "sample_id": str(d["sample_id"]),
            "path": _rec_path(npz_path, path_base),
            "n_points": int(d["n_points"]),
            "total_lai": float(d["total_lai"]),
            "canopy_top_bin": int(d["canopy_top_bin"]) if "canopy_top_bin" in d.files else -1,
            "context_size_m": d["context_size_m"].astype(float).tolist(),
            "prediction_size_m": d["prediction_size_m"].astype(float).tolist(),
            "prediction_origin_world": d["prediction_origin_world"].astype(float).tolist(),
            "augmentation": str(d["augmentation"]) if "augmentation" in d.files else "none",
        }


def write_samples_for_stand(
    *,
    stand_id: str,
    zarr_path: Path,
    out_dir: Path,
    spec: SampleSpec,
    resume: bool = True,
    path_base: Path | None = None,
) -> list[dict]:
    """Iterate samples and write one .npz per sample. Returns metadata records.

    Every NPZ goes through the no-clobber publish. ``_records.jsonl`` is written once per call, after the stand
    (published new, or replaced as a whole by a new inode when a resume added samples), never appended in place:
    an in-place append would change every hard-linked name of the file. A crash before the end leaves NPZ without
    records; the resume rebuilds their records from the NPZ headers. ``path_base`` (the layout: ``data/<version>``)
    makes record paths version-relative; without it they stay absolute.
    Unreadable orphans are reported (``ValueError``), never regenerated over.
    """
    make_dirs(out_dir)
    records: list[dict] = []
    skip_ids: set[str] = set()
    records_path = out_dir / "_records.jsonl"
    base = Path(path_base) if path_base is not None else None

    def on_disk(rec_path: str) -> bool:
        p = Path(rec_path)
        return (p if p.is_absolute() or base is None else base / p).exists()

    if resume:
        if records_path.exists():
            with records_path.open() as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if on_disk(rec.get("path", "")):
                        records.append(rec)
                        skip_ids.add(rec["sample_id"])
        for p in sorted(out_dir.glob(f"{stand_id}__c*.npz")):
            sid = p.stem
            if sid in skip_ids:
                continue
            try:
                rec = _record_from_npz(stand_id, p, base)
            except Exception as e:
                raise ValueError(f"[{stand_id}] {p} exists but does not open ({e}); it is reported, never "
                                 "regenerated over (inspect and remove it by hand)") from None
            records.append(rec)
            skip_ids.add(sid)
        if skip_ids:
            _log.info("[%s] resume: %d samples already on disk, will skip",
                      stand_id, len(skip_ids))

    t0 = time.perf_counter()
    n_new = 0
    for sample in iter_samples_for_stand(
        stand_id=stand_id, zarr_path=zarr_path, spec=spec,
        skip_sample_ids=skip_ids if resume else None,
    ):
        out_path = out_dir / f"{sample['sample_id']}.npz"
        write_sample_npz(sample, out_path)
        rec = {
            "stand_id": stand_id,
            "sample_id": sample["sample_id"],
            "path": _rec_path(out_path, base),
            "n_points": sample["n_points"],
            "total_lai": sample["total_lai"],
            "canopy_top_bin": sample["canopy_top_bin"],
            "context_size_m": sample["context_size_m"].tolist(),
            "prediction_size_m": sample["prediction_size_m"].tolist(),
            "prediction_origin_world": sample["prediction_origin_world"].tolist(),
            "augmentation": "none",
        }
        records.append(rec)
        n_new += 1
    text = "".join(json.dumps(r) + "\n" for r in records).encode()
    if not records_path.exists():
        publish_bytes(records_path, text)
    elif n_new or records_path.read_bytes() != text:
        replace_record(records_path, text)
    _log.info(
        "[%s] wrote %d new samples in %.1fs (total on disk: %d)",
        stand_id, n_new, time.perf_counter() - t0, len(records),
    )
    return records
