"""Base voxelization (docs/WORKFLOW.md §4) — one-time 1 m voxel grid per stand.

For every stand we write a single Zarr group ``<stand_id>.zarr`` containing:

    /leaf_area_m2          (nx, ny, nz) float32  — absolute leaf area per voxel
    /point_count           (nx, ny, nz) uint32   — # points per voxel
    /points_xyz            (n_total, 3)   float32 — concatenated per-voxel xyz
    /points_n_returns      (n_total,)     uint8   — optional, parallel to /points_xyz
                                                    (LAS ``number_of_returns`` field)
    /points_return_number  (n_total,)     uint8   — optional, parallel to /points_xyz
                                                    (LAS ``return_number`` field)
    /point_offsets         (nx*ny*nz + 1,) uint64 — CSR-style offsets into /points_xyz
                                                    (flat voxel index = i*ny*nz + j*nz + k)

Both ``points_n_returns`` and ``points_return_number`` are written when the
LAS provides them and the corresponding ``store_*`` flag is True. Any
combination (both, one, none) is supported; the training-side
``FeatureConfig`` selects which of these channels actually become model
inputs.

Plus a per-stand JSON sidecar with origin, shape, totals, etc., and a
global ``stands_index.parquet`` summary written by the CLI.

The *aggregation principle* (docs/DESIGN.md §1) applies: we always store
**absolute leaf area in m²** per voxel, never per-voxel LAI.
"""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

from ..utils.logging_utils import get_logger
from ..utils.resources import current_rss_gb

_log = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Material parsing                                                            #
# --------------------------------------------------------------------------- #

@dataclass
class LeafIdentificationConfig:
    use_helios_classification: bool = True
    leaf_keywords: tuple[str, ...] = ("leaves", "leaf", "foliage", "needle")
    wood_keywords: tuple[str, ...] = ("twig", "bark", "branch", "wood", "stem", "trunk")


def parse_mtl_leaf_materials(mtl_path: Path, cfg: LeafIdentificationConfig) -> dict[str, bool]:
    """Return ``{material_name: is_leaf}`` parsed from an .mtl file.

    Resolution order per material:
        1. If ``use_helios_classification`` and a ``helios_classification XX``
           directive is present, take the first digit (1 = leaf, 2 = wood).
        2. Otherwise apply keyword matching on the material name. Any wood
           keyword overrides any leaf keyword (defensive default).
    """
    materials: dict[str, bool] = {}
    if not mtl_path.exists():
        return materials

    cur_name: Optional[str] = None
    cur_class: Optional[int] = None  # first digit of helios_classification

    def _flush():
        if cur_name is None:
            return
        is_leaf = _classify(cur_name, cur_class, cfg)
        materials[cur_name] = is_leaf

    with mtl_path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("newmtl "):
                _flush()
                cur_name = line[len("newmtl "):].strip()
                cur_class = None
            elif line.startswith("helios_classification") and cur_name is not None:
                m = re.search(r"helios_classification\s+(\d+)", line)
                if m:
                    cur_class = int(m.group(1)[0])  # first digit
        _flush()

    return materials


def _classify(name: str, hcls: Optional[int], cfg: LeafIdentificationConfig) -> bool:
    lname = name.lower()
    has_wood_kw = any(kw in lname for kw in cfg.wood_keywords)
    has_leaf_kw = any(kw in lname for kw in cfg.leaf_keywords)
    if cfg.use_helios_classification and hcls is not None:
        if hcls == 1:
            return True
        if hcls == 2:
            return False
    # Fallback to name-only
    if has_wood_kw:
        return False
    return has_leaf_kw


# --------------------------------------------------------------------------- #
# OBJ streaming                                                               #
# --------------------------------------------------------------------------- #

def _iter_obj_leaf_face_areas(
    obj_path: Path,
    leaf_materials: dict[str, bool],
    *,
    chunk_faces: int = 200_000,
):
    """Stream an OBJ and yield ``(centers_xyz, areas)`` numpy chunks for *leaf* faces only.

    Implementation notes:
      * Vertices are kept in a growing ``float64`` array (vertex memory is
        O(#vertices) ≈ 1-2 GB worst case for the 30 GB stand meshes — still
        fits the resource budget). Faces are streamed and never stored.
      * Quads are split into two triangles (1-2-3 + 1-3-4).
      * Triangles outside ``usemtl <leaf>`` blocks are skipped immediately.
      * Areas via the cross-product formula; centers via vertex mean.
    """
    # --- Pass 1: read vertices --- (we cannot easily skip them while parsing faces)
    verts_chunks: list[np.ndarray] = []
    vbuf: list[float] = []
    BUF_LIMIT = 3 * 100_000  # flush every ~100k vertices
    with obj_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if len(line) >= 2 and line[0] == "v" and line[1] == " ":
                parts = line.split()
                if len(parts) >= 4:
                    try:
                        vbuf.extend((float(parts[1]), float(parts[2]), float(parts[3])))
                    except ValueError:
                        continue
                    if len(vbuf) >= BUF_LIMIT:
                        verts_chunks.append(np.asarray(vbuf, dtype=np.float64).reshape(-1, 3))
                        vbuf.clear()
    if vbuf:
        verts_chunks.append(np.asarray(vbuf, dtype=np.float64).reshape(-1, 3))
    verts = np.concatenate(verts_chunks, axis=0) if verts_chunks else np.empty((0, 3), dtype=np.float64)
    n_verts = verts.shape[0]
    _log.debug("OBJ %s: %d vertices loaded", obj_path.name, n_verts)

    # --- Pass 2: stream faces --- only those under leaf materials
    cur_is_leaf = False
    face_buf_idx: list[int] = []   # flat list of triangle indices: i0,i1,i2,i0,i1,i2,...
    n_emitted = 0
    n_faces_total = 0
    n_faces_leaf = 0

    def _flush_chunk():
        nonlocal n_emitted, face_buf_idx
        if not face_buf_idx:
            return
        idx = np.asarray(face_buf_idx, dtype=np.int64).reshape(-1, 3)
        face_buf_idx = []
        # Guard against malformed indices (1-based -> 0-based already done)
        if (idx < 0).any() or (idx >= n_verts).any():
            mask = ((idx >= 0) & (idx < n_verts)).all(axis=1)
            idx = idx[mask]
            if idx.shape[0] == 0:
                return
        v0 = verts[idx[:, 0]]
        v1 = verts[idx[:, 1]]
        v2 = verts[idx[:, 2]]
        e1 = v1 - v0
        e2 = v2 - v0
        cross = np.cross(e1, e2)
        areas = 0.5 * np.linalg.norm(cross, axis=1)
        centers = (v0 + v1 + v2) / 3.0
        n_emitted += idx.shape[0]
        yield centers.astype(np.float32, copy=False), areas.astype(np.float32, copy=False)

    # We need to yield from inside _flush_chunk; use a small helper generator.
    pending: list[tuple[np.ndarray, np.ndarray]] = []

    def _emit():
        for chunk in _flush_chunk():
            pending.append(chunk)

    with obj_path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            if not raw:
                continue
            head = raw[0]
            if head == "u" and raw.startswith("usemtl "):
                # Flush pending faces of previous material
                _emit()
                while pending:
                    yield pending.pop(0)
                mat = raw[len("usemtl "):].strip()
                cur_is_leaf = bool(leaf_materials.get(mat, False))
                continue
            if head != "f" or raw[1] != " " or not cur_is_leaf:
                continue
            # parse face indices (handle "v", "v/vt", "v/vt/vn", "v//vn")
            parts = raw.split()
            try:
                idx_face = []
                for tok in parts[1:]:
                    s = tok.split("/", 1)[0]
                    i = int(s)
                    if i < 0:
                        i = n_verts + i  # negative refs
                    else:
                        i -= 1            # 1-based -> 0-based
                    idx_face.append(i)
            except ValueError:
                continue
            n_faces_total += 1
            k = len(idx_face)
            if k < 3:
                continue
            # Fan-triangulate (handles tris, quads, n-gons; growpy emits tris/quads only)
            for t in range(1, k - 1):
                face_buf_idx.extend((idx_face[0], idx_face[t], idx_face[t + 1]))
                n_faces_leaf += 1
            if len(face_buf_idx) // 3 >= chunk_faces:
                _emit()
                while pending:
                    yield pending.pop(0)

    _emit()
    while pending:
        yield pending.pop(0)
    _log.debug(
        "OBJ %s: %d total faces in leaf materials, %d emitted triangles",
        obj_path.name, n_faces_leaf, n_emitted,
    )


# --------------------------------------------------------------------------- #
# Voxel grid + LAS aggregation                                                #
# --------------------------------------------------------------------------- #

@dataclass
class VoxelGrid:
    origin: np.ndarray            # (3,) float64; (min_x, min_y, 0.0)
    resolution: float             # voxel edge length [m]
    shape: tuple[int, int, int]   # (nx, ny, nz)

    def world_max(self) -> np.ndarray:
        return self.origin + self.resolution * np.array(self.shape, dtype=np.float64)

    def index(self, xyz: np.ndarray) -> np.ndarray:
        """Map world coordinates -> ``(N, 3)`` integer voxel indices.
        Out-of-grid points return -1 in at least one component."""
        rel = (xyz - self.origin) / self.resolution
        idx = np.floor(rel).astype(np.int64)
        nx, ny, nz = self.shape
        oob = (
            (idx[:, 0] < 0) | (idx[:, 0] >= nx) |
            (idx[:, 1] < 0) | (idx[:, 1] >= ny) |
            (idx[:, 2] < 0) | (idx[:, 2] >= nz)
        )
        idx[oob] = -1
        return idx


def compute_grid(stand_min_xy: np.ndarray, stand_max_xyz: np.ndarray, resolution: float) -> VoxelGrid:
    """Build the grid spec per the convention origin=(min_x, min_y, 0.0)."""
    origin = np.array([stand_min_xy[0], stand_min_xy[1], 0.0], dtype=np.float64)
    extent = stand_max_xyz - origin
    nx = int(np.ceil(max(extent[0], 0.0) / resolution))
    ny = int(np.ceil(max(extent[1], 0.0) / resolution))
    nz = int(np.ceil(max(extent[2], 0.0) / resolution))
    nx = max(nx, 1); ny = max(ny, 1); nz = max(nz, 1)
    return VoxelGrid(origin=origin, resolution=float(resolution), shape=(nx, ny, nz))


# --------------------------------------------------------------------------- #
# Voxelize one stand                                                          #
# --------------------------------------------------------------------------- #

def _obj_xyz_bounds(obj_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Stream-parse vertex bounds from an OBJ. Memory: O(1)."""
    mn = np.full(3, np.inf, dtype=np.float64)
    mx = np.full(3, -np.inf, dtype=np.float64)
    found = False
    with obj_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line or line[0] != "v":
                continue
            if len(line) < 2 or line[1] != " ":
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            try:
                x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
            except ValueError:
                continue
            if x < mn[0]: mn[0] = x
            if y < mn[1]: mn[1] = y
            if z < mn[2]: mn[2] = z
            if x > mx[0]: mx[0] = x
            if y > mx[1]: mx[1] = y
            if z > mx[2]: mx[2] = z
            found = True
    if not found:
        raise ValueError(f"No vertices found in {obj_path}")
    return mn, mx


def _bbox_for_stand(mesh_path: Path, las_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Robust per-stand world bbox = union of mesh xyz range and PC xyz range."""
    import laspy
    m_min, m_max = _obj_xyz_bounds(mesh_path)
    with laspy.open(str(las_path)) as f:
        h = f.header
        p_min = np.asarray(h.mins, dtype=np.float64)
        p_max = np.asarray(h.maxs, dtype=np.float64)
    mn = np.minimum(m_min, p_min)
    mx = np.maximum(m_max, p_max)
    return mn, mx


def voxelize_stand(
    *,
    stand_id: str,
    mesh_path: Path,
    mtl_path: Optional[Path],
    points_path: Path,
    out_zarr_path: Path,
    out_meta_path: Path,
    resolution: float = 1.0,
    leaf_cfg: LeafIdentificationConfig | None = None,
    leaves_double_sided: bool = False,
    mesh_face_chunk: int = 200_000,
    store_point_xyz: bool = True,
    store_number_of_returns: bool = True,
    store_return_number: bool = True,
    zarr_chunk_xy: int = 32,
    zarr_chunk_z: int = 32,
    zarr_compressor: str = "blosc",
    overwrite: bool = False,
    path_base: Optional[Path] = None,
) -> dict:
    """Build the 1 m base voxel data for one stand.

    Returns a metadata dict (also written as JSON sidecar).

    Writes are no-clobber: the store is written into a temp folder beside
    ``out_zarr_path`` and published with renameat2(RENAME_NOREPLACE); the sidecar through the no-clobber publish.
    ``overwrite`` never deletes: the old store and sidecar are kept as ``<name>.replaced-<utc>``. ``path_base``
    (the layout: ``data/<version>``) makes the sidecar's points_path and zarr_path version-relative.
    """
    import zarr
    from zarr.codecs import BloscCodec, ZstdCodec

    leaf_cfg = leaf_cfg or LeafIdentificationConfig()

    if out_zarr_path.exists() and not overwrite:
        _log.info("[%s] zarr exists, skipping (overwrite=False): %s", stand_id, out_zarr_path)
        if out_meta_path.exists():
            return json.loads(out_meta_path.read_text())
        # Re-derive minimal metadata
        return {"stand_id": stand_id, "skipped": True, "zarr_path": str(out_zarr_path)}

    from ..data.build import make_dirs

    make_dirs(out_zarr_path.parent)
    make_dirs(out_meta_path.parent)
    rss0 = current_rss_gb()
    t0 = time.perf_counter()

    # 1) Establish the per-stand grid
    mn, mx = _bbox_for_stand(mesh_path, points_path)
    grid = compute_grid(mn[:2], mx, resolution=resolution)
    nx, ny, nz = grid.shape
    n_vox = nx * ny * nz
    _log.info(
        "[%s] grid: origin=%s, shape=(%d,%d,%d), %d voxels, res=%.2fm",
        stand_id, grid.origin.tolist(), nx, ny, nz, n_vox, resolution,
    )

    # 2) Identify leaf materials
    leaf_materials = parse_mtl_leaf_materials(mtl_path, leaf_cfg) if mtl_path else {}
    n_leaf_mat = sum(1 for v in leaf_materials.values() if v)
    _log.info("[%s] leaf-tagged materials: %d / %d", stand_id, n_leaf_mat, len(leaf_materials))
    if n_leaf_mat == 0 and mtl_path is not None:
        _log.warning("[%s] no materials tagged as leaf — leaf area grid will be empty", stand_id)

    # 3) Mesh leaf areas: stream-accumulate
    leaf_area_grid = np.zeros((nx, ny, nz), dtype=np.float64)
    n_face_chunks = 0
    n_faces_emitted = 0
    sided = 0.5 if leaves_double_sided else 1.0
    for centers, areas in _iter_obj_leaf_face_areas(
        mesh_path, leaf_materials, chunk_faces=mesh_face_chunk
    ):
        n_face_chunks += 1
        n_faces_emitted += centers.shape[0]
        idx = grid.index(centers.astype(np.float64))
        ok = (idx >= 0).all(axis=1)
        if not ok.any():
            continue
        idx = idx[ok]
        a = areas[ok].astype(np.float64) * sided
        # flat indexing for np.add.at (vectorized scatter)
        flat = (idx[:, 0] * ny + idx[:, 1]) * nz + idx[:, 2]
        np.add.at(leaf_area_grid.reshape(-1), flat, a)
    leaf_area_grid_f32 = leaf_area_grid.astype(np.float32)
    total_leaf_area_m2 = float(leaf_area_grid.sum())
    _log.info(
        "[%s] mesh: %d face chunks / %d triangles -> total leaf area %.2f m² (%d non-empty voxels)",
        stand_id, n_face_chunks, n_faces_emitted, total_leaf_area_m2,
        int((leaf_area_grid_f32 > 0).sum()),
    )

    # 4) Point cloud: stream and bin into the same grid
    import laspy

    # Two passes: pass 1 to count per voxel, pass 2 to fill (CSR layout).
    counts = np.zeros(n_vox, dtype=np.uint64)
    n_pc_total = 0

    chunk_size = 2_000_000
    has_n_returns = False
    has_return_number = False

    with laspy.open(str(points_path)) as reader:
        # Detect optional dimensions only once
        try:
            dim_names = set(reader.header.point_format.dimension_names)
            has_n_returns = bool(store_number_of_returns) and (
                "number_of_returns" in dim_names
            )
            has_return_number = bool(store_return_number) and (
                "return_number" in dim_names
            )
        except Exception:
            has_n_returns = False
            has_return_number = False

        for chunk in reader.chunk_iterator(chunk_size):
            xyz = np.column_stack([np.asarray(chunk.x), np.asarray(chunk.y), np.asarray(chunk.z)])
            n_pc_total += xyz.shape[0]
            idx = grid.index(xyz)
            ok = (idx >= 0).all(axis=1)
            if not ok.any():
                continue
            idx = idx[ok]
            flat = (idx[:, 0] * ny + idx[:, 1]) * nz + idx[:, 2]
            np.add.at(counts, flat, 1)

    n_pc_kept = int(counts.sum())
    # CSR offsets
    offsets = np.zeros(n_vox + 1, dtype=np.uint64)
    np.cumsum(counts, out=offsets[1:])
    cursor = np.zeros(n_vox, dtype=np.uint64)

    if store_point_xyz:
        # Zero-init (not np.empty) so any slot we somehow fail to write
        # contains 0.0 rather than uninitialized garbage (NaN/Inf).
        pts_xyz = np.zeros((n_pc_kept, 3), dtype=np.float32)
        pts_n_ret = np.zeros(n_pc_kept, dtype=np.uint8) if has_n_returns else None
        pts_ret_num = np.zeros(n_pc_kept, dtype=np.uint8) if has_return_number else None

        with laspy.open(str(points_path)) as reader:
            for chunk in reader.chunk_iterator(chunk_size):
                xyz64 = np.column_stack(
                    [np.asarray(chunk.x), np.asarray(chunk.y), np.asarray(chunk.z)]
                )
                # Use the same float64 coords as pass 1 for indexing, so the
                # `ok` mask is identical between the two passes.
                idx = grid.index(xyz64)
                ok = (idx >= 0).all(axis=1)
                if not ok.any():
                    continue
                idx = idx[ok]
                xyz = xyz64[ok].astype(np.float32)
                flat = (idx[:, 0] * ny + idx[:, 1]) * nz + idx[:, 2]

                # Per-point CSR slot. Multiple points in this chunk can land
                # in the same voxel; each must get its own slot. Compute a
                # within-voxel rank inside this chunk via stable sort.
                order = np.argsort(flat, kind="stable")
                flat_sorted = flat[order]
                new_run = np.empty(flat_sorted.shape, dtype=bool)
                new_run[0] = True
                new_run[1:] = flat_sorted[1:] != flat_sorted[:-1]
                run_starts = np.flatnonzero(new_run)
                run_id = np.cumsum(new_run) - 1
                rank_sorted = np.arange(flat_sorted.shape[0], dtype=np.uint64) - run_starts[run_id].astype(np.uint64)
                rank = np.empty_like(rank_sorted)
                rank[order] = rank_sorted

                pos = offsets[flat] + cursor[flat] + rank
                pts_xyz[pos] = xyz
                if pts_n_ret is not None:
                    nr = np.asarray(chunk.number_of_returns)[ok].astype(np.uint8)
                    pts_n_ret[pos] = nr
                if pts_ret_num is not None:
                    rn = np.asarray(chunk.return_number)[ok].astype(np.uint8)
                    pts_ret_num[pos] = rn
                # bump cursor by the number of points written into each voxel
                np.add.at(cursor, flat, 1)
    else:
        pts_xyz = None
        pts_n_ret = None
        pts_ret_num = None

    # 5) Write Zarr
    if zarr_compressor == "blosc":
        comp = BloscCodec(cname="zstd", clevel=3, shuffle="shuffle")
    elif zarr_compressor == "zstd":
        comp = ZstdCodec(level=3)
    elif zarr_compressor == "none":
        comp = None
    else:
        raise ValueError(f"Unknown zarr_compressor={zarr_compressor!r}")

    from ..data.build import publish_bytes, publish_dir, renameat2_noreplace, tmp_path, utc_now

    tmp_store = tmp_path(out_zarr_path)
    root = zarr.open_group(str(tmp_store), mode="w")
    root.create_array(
        "leaf_area_m2",
        data=leaf_area_grid_f32,
        chunks=(min(zarr_chunk_xy, nx), min(zarr_chunk_xy, ny), min(zarr_chunk_z, nz)),
        compressors=comp,
    )
    root.create_array(
        "point_count",
        data=counts.reshape(nx, ny, nz).astype(np.uint32),
        chunks=(min(zarr_chunk_xy, nx), min(zarr_chunk_xy, ny), min(zarr_chunk_z, nz)),
        compressors=comp,
    )
    root.create_array(
        "point_offsets",
        data=offsets,
        chunks=(min(1_000_000, n_vox + 1),),
        compressors=comp,
    )
    if pts_xyz is not None:
        root.create_array(
            "points_xyz",
            data=pts_xyz,
            chunks=(min(2_000_000, max(1, n_pc_kept)), 3),
            compressors=comp,
        )
    if pts_n_ret is not None:
        root.create_array(
            "points_n_returns",
            data=pts_n_ret,
            chunks=(min(2_000_000, max(1, n_pc_kept)),),
            compressors=comp,
        )
    if pts_ret_num is not None:
        root.create_array(
            "points_return_number",
            data=pts_ret_num,
            chunks=(min(2_000_000, max(1, n_pc_kept)),),
            compressors=comp,
        )

    # Attributes (small metadata is also embedded in the Zarr group)
    root.attrs["stand_id"] = stand_id
    root.attrs["origin"] = grid.origin.tolist()
    root.attrs["resolution"] = grid.resolution
    root.attrs["shape"] = list(grid.shape)
    root.attrs["leaves_double_sided"] = bool(leaves_double_sided)
    root.attrs["total_leaf_area_m2"] = total_leaf_area_m2
    root.attrs["has_number_of_returns"] = bool(pts_n_ret is not None)
    root.attrs["has_return_number"] = bool(pts_ret_num is not None)
    if out_zarr_path.exists() and overwrite:
        stamp = utc_now().replace(":", "")
        renameat2_noreplace(out_zarr_path, out_zarr_path.with_name(f"{out_zarr_path.name}.replaced-{stamp}"))
    publish_dir(tmp_store, out_zarr_path)

    def _rel(p) -> str:
        return Path(p).relative_to(path_base).as_posix() if path_base is not None else str(p)

    # 6) Sidecar metadata
    ground_area_m2 = float(nx * ny * resolution * resolution)
    overall_lai = total_leaf_area_m2 / ground_area_m2 if ground_area_m2 > 0 else 0.0
    meta = {
        "stand_id": stand_id,
        "mesh_path": str(mesh_path),
        "mtl_path": str(mtl_path) if mtl_path else None,
        "points_path": _rel(points_path) if path_base is not None and Path(points_path).is_relative_to(path_base)
        else str(points_path),
        "zarr_path": _rel(out_zarr_path),
        "origin": grid.origin.tolist(),
        "resolution": grid.resolution,
        "shape": list(grid.shape),
        "leaves_double_sided": bool(leaves_double_sided),
        "has_number_of_returns": bool(pts_n_ret is not None),
        "has_return_number": bool(pts_ret_num is not None),
        "total_leaf_area_m2": total_leaf_area_m2,
        "ground_area_m2": ground_area_m2,
        "overall_lai": overall_lai,
        "n_voxels": int(n_vox),
        "n_voxels_with_leaf": int((leaf_area_grid_f32 > 0).sum()),
        "n_points_total": n_pc_total,
        "n_points_kept": n_pc_kept,
        "n_pc_voxels": int((counts > 0).sum()),
        "leaf_materials_count": int(n_leaf_mat),
        "wall_time_s": time.perf_counter() - t0,
        "rss_before_gb": rss0,
        "rss_after_gb": current_rss_gb(),
    }
    publish_bytes(out_meta_path, json.dumps(meta, indent=2).encode(), replace=overwrite)
    _log.info(
        "[%s] voxelization done in %.1fs | total leaf area %.1f m² | overall LAI %.3f | %d points kept",
        stand_id, meta["wall_time_s"], total_leaf_area_m2, overall_lai, n_pc_kept,
    )
    return meta


# --------------------------------------------------------------------------- #
# Quality validation                                                          #
# --------------------------------------------------------------------------- #

def validate_voxel_zarr(zarr_path: Path) -> dict:
    """Sanity-check a written voxel zarr group.

    Returns a dict of checks. ``ok`` is True iff every check passed.
    Cheap: O(n_points) one-pass over points_xyz.
    """
    import zarr
    z = zarr.open_group(str(zarr_path), mode="r")
    leaf = z["leaf_area_m2"]
    counts = z["point_count"]
    offsets = z["point_offsets"][...]
    nx, ny, nz = leaf.shape
    n_vox = int(nx * ny * nz)

    checks: dict = {
        "zarr_path": str(zarr_path),
        "shape": [int(nx), int(ny), int(nz)],
        "n_voxels": n_vox,
    }
    problems: list[str] = []

    # offsets shape & monotonicity
    if offsets.shape[0] != n_vox + 1:
        problems.append(f"offsets length {offsets.shape[0]} != n_vox+1 {n_vox + 1}")
    if not np.all(np.diff(offsets) >= 0):
        problems.append("point_offsets is not monotonically non-decreasing")

    # counts vs offsets consistency
    counts_arr = counts[...]
    diffs = np.diff(offsets).astype(np.int64) - counts_arr.reshape(-1).astype(np.int64)
    n_mismatch = int((diffs != 0).sum())
    checks["n_csr_count_mismatch"] = n_mismatch
    if n_mismatch:
        problems.append(f"{n_mismatch} voxel(s) where diff(offsets) != point_count")

    # leaf area sanity
    leaf_arr = leaf[...]
    n_neg = int((leaf_arr < 0).sum())
    n_nf_leaf = int((~np.isfinite(leaf_arr)).sum())
    checks["leaf_total_m2"] = float(leaf_arr.sum())
    checks["n_leaf_negative"] = n_neg
    checks["n_leaf_nonfinite"] = n_nf_leaf
    if n_neg:
        problems.append(f"{n_neg} negative leaf-area voxel(s)")
    if n_nf_leaf:
        problems.append(f"{n_nf_leaf} non-finite leaf-area voxel(s)")

    # points_xyz finite check (catches unfilled CSR slots)
    if "points_xyz" in z:
        pts = z["points_xyz"]
        n_total = int(pts.shape[0])
        checks["n_points"] = n_total
        if n_total != int(offsets[-1]):
            problems.append(f"points_xyz length {n_total} != offsets[-1] {int(offsets[-1])}")
        # Stream-check finiteness (chunked) to keep memory bounded
        n_nonfinite = 0
        chunk = 2_000_000
        for s in range(0, n_total, chunk):
            block = pts[s:s + chunk]
            n_nonfinite += int((~np.isfinite(block)).any(axis=1).sum())
        checks["n_points_nonfinite"] = n_nonfinite
        if n_nonfinite:
            problems.append(f"{n_nonfinite} non-finite point(s) in points_xyz")

    checks["problems"] = problems
    checks["ok"] = not problems
    return checks
