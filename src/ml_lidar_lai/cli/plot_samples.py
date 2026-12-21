"""CLI: visualize one or more samples for QC.

For each sample NPZ we render **two** 3-D figures, both displayed in the
sample's own (possibly rotated) coordinate frame so the context bbox is
axis-aligned:

    1. ``<stand>__<sample>.png``
       LiDAR points (subsampled) overlaid with the leaf-area voxel grid
       sliced to the context bbox. Used to verify that the voxel grid
       lines up with the points actually fed to the model.
    2. ``<stand>__<sample>__mesh.png``
       Leaf-mesh triangles in the same context bbox overlaid with the
       leaf-area voxel grid. Used to verify that the per-voxel leaf
       area was computed from the correct mesh fragment (no points are
       shown to keep the canopy geometry readable).

Usage::

    ml-lidar-lai-plot-samples \\
        --config configs/preprocess.yaml \\
        --samples /path/to/sample_a.npz /path/to/sample_b.npz \\
        --out /tmp/sample_qc   (never under data/)

The mesh, voxel and sample roots are read from the merged YAML config
(typically ``configs/preprocess.yaml`` or ``configs/train.yaml``, which
both pull in ``data.yaml``).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

import numpy as np

from ..preprocessing.rotate import rotate_points
from ..preprocessing.voxelize import (
    LeafIdentificationConfig,
    parse_mtl_leaf_materials,
)
from ..utils.io import ensure_dir
from ..utils.logging_utils import get_logger
from ._common import bootstrap

_log = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Mesh streaming (bbox-restricted, leaf-only)                                 #
# --------------------------------------------------------------------------- #

def _stream_leaf_triangles_in_bbox(
    obj_path: Path,
    leaf_materials: dict[str, bool],
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    *,
    max_triangles: int = 80_000,
) -> np.ndarray:
    """Return a ``(M, 3, 3)`` array of leaf triangles whose centroid lies
    inside ``[bbox_min, bbox_max]``. Streams the OBJ; never materializes
    the full mesh in memory.

    A hard cap (``max_triangles``) keeps the matplotlib draw fast even
    for very dense canopies; on hit we return a uniform random subsample.
    """
    bbox_min = np.asarray(bbox_min, dtype=np.float64)
    bbox_max = np.asarray(bbox_max, dtype=np.float64)

    # Pass 1: vertices.
    vbuf: list[float] = []
    with obj_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if len(line) >= 2 and line[0] == "v" and line[1] == " ":
                p = line.split()
                if len(p) >= 4:
                    try:
                        vbuf.extend((float(p[1]), float(p[2]), float(p[3])))
                    except ValueError:
                        continue
    if not vbuf:
        return np.zeros((0, 3, 3), dtype=np.float32)
    verts = np.asarray(vbuf, dtype=np.float64).reshape(-1, 3)
    n_verts = verts.shape[0]
    del vbuf

    # Pass 2: faces; keep only leaf triangles whose centroid is in bbox.
    cur_is_leaf = False
    triangles: list[np.ndarray] = []
    n_kept = 0

    with obj_path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            if not raw:
                continue
            head = raw[0]
            if head == "u" and raw.startswith("usemtl "):
                mat = raw[len("usemtl "):].strip()
                cur_is_leaf = bool(leaf_materials.get(mat, False))
                continue
            if head != "f" or raw[1] != " " or not cur_is_leaf:
                continue
            parts = raw.split()
            try:
                idx_face: list[int] = []
                for tok in parts[1:]:
                    s = tok.split("/", 1)[0]
                    i = int(s)
                    idx_face.append((n_verts + i) if i < 0 else (i - 1))
            except ValueError:
                continue
            k = len(idx_face)
            if k < 3:
                continue
            for t in range(1, k - 1):
                tri_idx = (idx_face[0], idx_face[t], idx_face[t + 1])
                if any(j < 0 or j >= n_verts for j in tri_idx):
                    continue
                tri = verts[list(tri_idx)]
                centroid = tri.mean(axis=0)
                if np.all(centroid >= bbox_min) and np.all(centroid <= bbox_max):
                    triangles.append(tri.astype(np.float32, copy=False))
                    n_kept += 1

    if not triangles:
        return np.zeros((0, 3, 3), dtype=np.float32)
    out = np.stack(triangles, axis=0)
    if out.shape[0] > max_triangles:
        rng = np.random.default_rng(0)
        sel = rng.choice(out.shape[0], size=max_triangles, replace=False)
        out = out[sel]
    return out


# --------------------------------------------------------------------------- #
# Voxel grid slicing                                                          #
# --------------------------------------------------------------------------- #

def _voxel_slice(zarr_path: Path,
                 ctx_origin_world: np.ndarray,
                 ctx_size_m: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Return ``(leaf_block, block_origin_world, resolution)`` for the
    voxel sub-grid covering an axis-aligned bbox in the *original stand*
    frame. Caller is responsible for any post-filtering against the
    sample's actual (possibly rotated) context bbox.
    """
    import zarr
    root = zarr.open_group(str(zarr_path), mode="r")
    grid_origin = np.asarray(root.attrs["origin"], dtype=np.float64)
    res = float(root.attrs["resolution"])
    leaf = root["leaf_area_m2"]

    rel_min = (np.asarray(ctx_origin_world, dtype=np.float64) - grid_origin) / res
    rel_max = rel_min + np.asarray(ctx_size_m, dtype=np.float64) / res
    i0, j0, k0 = (int(np.floor(v)) for v in rel_min)
    i1, j1, k1 = (int(np.ceil(v))  for v in rel_max)
    nx, ny, nz = leaf.shape
    i0 = max(0, i0); j0 = max(0, j0); k0 = max(0, k0)
    i1 = min(nx, i1); j1 = min(ny, j1); k1 = min(nz, k1)
    if i1 <= i0 or j1 <= j0 or k1 <= k0:
        return (np.zeros((0, 0, 0), dtype=np.float32),
                grid_origin, res)
    block = np.asarray(leaf[i0:i1, j0:j1, k0:k1], dtype=np.float32)
    block_origin = grid_origin + np.array([i0, j0, k0], dtype=np.float64) * res
    return block, block_origin, res


# --------------------------------------------------------------------------- #
# Plot                                                                        #
# --------------------------------------------------------------------------- #

def _plot_one(
    sample_npz: Path,
    *,
    voxel_root: Path,
    mesh_root: Path,
    mesh_filename: str,
    mtl_filename: str,
    leaf_cfg: LeafIdentificationConfig,
    out_dir: Path,
    max_points: int = 4096,
    max_triangles: int = 60_000,
    show_mesh: bool = True,
) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    with np.load(sample_npz, allow_pickle=False) as d:
        stand_id = str(d["stand_id"])
        sample_id = str(d["sample_id"])
        pts = d["points_xyz"].astype(np.float32, copy=False)
        ctx_origin = d["context_origin_world"].astype(np.float64)
        ctx_size = d["context_size_m"].astype(np.float64)
        pred_origin = d["prediction_origin_world"].astype(np.float64)
        pred_size = d["prediction_size_m"].astype(np.float64)
        total_lai = float(d["total_lai"])
        n_z = d["profile_partial_lai"].shape[0]
        # Rotation augmentation metadata (added by augment-rotate). When
        # present, voxel grid and mesh live in the *unrotated* stand frame,
        # so we slice them there and rotate forward for display.
        aug_angle = float(d["augmentation_rotation_angle_deg"]) \
            if "augmentation_rotation_angle_deg" in d.files else 0.0
        aug_center = d["augmentation_rotation_center_world"].astype(np.float64) \
            if "augmentation_rotation_center_world" in d.files else None

    is_rotated = abs(aug_angle) > 1e-6 and aug_center is not None
    # Bbox of the context window in the *sample* (possibly rotated) frame.
    bbox_min = ctx_origin
    bbox_max = ctx_origin + ctx_size

    # Voxel/mesh data live in the *original stand* (un-rotated) frame.
    # The context bbox in the sample frame projects to an oriented box in
    # that frame; its axis-aligned envelope is what we must slice. We
    # build the envelope by un-rotating the 8 corners of the sample-frame
    # bbox, then filter the resulting candidates after rotating their
    # centers forward into the sample frame.
    corners_sample = np.array([
        [bbox_min[0], bbox_min[1], bbox_min[2]],
        [bbox_max[0], bbox_min[1], bbox_min[2]],
        [bbox_min[0], bbox_max[1], bbox_min[2]],
        [bbox_max[0], bbox_max[1], bbox_min[2]],
        [bbox_min[0], bbox_min[1], bbox_max[2]],
        [bbox_max[0], bbox_min[1], bbox_max[2]],
        [bbox_min[0], bbox_max[1], bbox_max[2]],
        [bbox_max[0], bbox_max[1], bbox_max[2]],
    ], dtype=np.float64)
    if is_rotated:
        corners_orig = rotate_points(corners_sample, -aug_angle, center=aug_center)
    else:
        corners_orig = corners_sample
    slice_bbox_min = corners_orig.min(axis=0)
    slice_bbox_max = corners_orig.max(axis=0)
    slice_size = slice_bbox_max - slice_bbox_min

    # 1) Voxel block from the stand zarr (resume-tolerant).
    zarr_path = voxel_root / stand_id / f"{stand_id}.zarr"
    if not zarr_path.exists():
        # Flat layout: <voxel_root>/<stand>.zarr
        alt = voxel_root / f"{stand_id}.zarr"
        if alt.exists():
            zarr_path = alt
        else:
            raise FileNotFoundError(
                f"Voxel zarr for stand {stand_id!r} not found "
                f"under {voxel_root}; expected {zarr_path}"
            )
    leaf_block, block_origin, res = _voxel_slice(zarr_path, slice_bbox_min, slice_size)

    # Compute voxel centers in the sample frame and keep only those that
    # actually fall inside the (axis-aligned, sample-frame) context bbox.
    vox_xs_s = vox_ys_s = vox_zs_s = vox_la = np.zeros((0,), dtype=np.float32)
    if leaf_block.size and float(leaf_block.max()) > 0:
        ix, iy, iz = np.where(leaf_block > 0)
        if ix.size:
            la_all = leaf_block[ix, iy, iz]
            xs0 = block_origin[0] + (ix + 0.5) * res
            ys0 = block_origin[1] + (iy + 0.5) * res
            zs0 = block_origin[2] + (iz + 0.5) * res
            centres_orig = np.stack([xs0, ys0, zs0], axis=1)
            if is_rotated:
                centres_sample = rotate_points(centres_orig, aug_angle, center=aug_center)
            else:
                centres_sample = centres_orig
            keep = np.all(centres_sample >= bbox_min, axis=1) & \
                   np.all(centres_sample <= bbox_max, axis=1)
            if keep.any():
                vox_xs_s = centres_sample[keep, 0]
                vox_ys_s = centres_sample[keep, 1]
                vox_zs_s = centres_sample[keep, 2]
                vox_la = la_all[keep]

    # 2) Leaf triangles from the mesh, restricted to the (over-approx)
    # original-frame envelope, then post-filtered in the sample frame.
    triangles = np.zeros((0, 3, 3), dtype=np.float32)
    if show_mesh:
        mesh_path = mesh_root / stand_id / mesh_filename
        mtl_path = mesh_root / stand_id / mtl_filename
        if mesh_path.is_file() and mtl_path.is_file():
            leaf_materials = parse_mtl_leaf_materials(mtl_path, leaf_cfg)
            triangles = _stream_leaf_triangles_in_bbox(
                mesh_path, leaf_materials, slice_bbox_min, slice_bbox_max,
                max_triangles=max_triangles,
            )
        else:
            _log.warning("mesh/mtl missing for stand %s (%s, %s); skipping mesh overlay",
                         stand_id, mesh_path, mtl_path)

    if triangles.shape[0]:
        flat = triangles.reshape(-1, 3)
        if is_rotated:
            flat = rotate_points(flat, aug_angle, center=aug_center)
        tri_sample = flat.reshape(-1, 3, 3)
        # Filter triangles whose centroid falls inside the sample-frame bbox.
        cents = tri_sample.mean(axis=1)
        keep = np.all(cents >= bbox_min, axis=1) & np.all(cents <= bbox_max, axis=1)
        triangles = tri_sample[keep].astype(np.float32, copy=False)

    # 3) Subsample points for fast rendering.
    if pts.shape[0] > max_points:
        rng = np.random.default_rng(0)
        sel = rng.choice(pts.shape[0], size=max_points, replace=False)
        pts_show = pts[sel]
    else:
        pts_show = pts

    ensure_dir(out_dir)
    title_suffix = (
        f"context {tuple(ctx_size.tolist())}, prediction {tuple(pred_size.tolist())}, "
        f"total LAI={total_lai:.3f}, n_z={n_z}, points={pts.shape[0]}"
    )

    # ----- Figure 1: points + voxels (verify voxels fit the points) -----
    out_paths: list[Path] = []
    fig = plt.figure(figsize=(11, 9))
    ax = fig.add_subplot(111, projection="3d")
    sc = _draw_voxels(ax, fig, vox_xs_s, vox_ys_s, vox_zs_s, vox_la)
    if pts_show.shape[0]:
        ax.scatter(pts_show[:, 0], pts_show[:, 1], pts_show[:, 2],
                   s=2, c="black", alpha=0.5,
                   label=f"LiDAR points (shown {pts_show.shape[0]} / {pts.shape[0]})")
    _draw_box(ax, bbox_min, bbox_max, color="C0", lw=1.2, label="context")
    _draw_box(ax, pred_origin, pred_origin + pred_size, color="C3", lw=1.6, label="prediction")
    _finalize_axes(ax, ctx_size)
    ax.set_title(f"{stand_id} / {sample_id}\n{title_suffix}", fontsize=10)
    ax.legend(loc="upper left", fontsize=8)
    out_path = out_dir / f"{stand_id}__{sample_id}.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    out_paths.append(out_path)

    # ----- Figure 2: mesh + voxels (verify voxels fit the mesh) -----
    if show_mesh:
        fig = plt.figure(figsize=(11, 9))
        ax = fig.add_subplot(111, projection="3d")
        if triangles.shape[0]:
            coll = Poly3DCollection(triangles, alpha=0.35, facecolor="forestgreen",
                                    edgecolor="darkgreen", linewidths=0.1)
            ax.add_collection3d(coll)
            # Proxy artist for the legend (Poly3DCollection legend is finicky).
            ax.plot([], [], [], color="forestgreen", lw=4, alpha=0.5,
                    label=f"leaf mesh triangles (n={triangles.shape[0]})")
        else:
            ax.plot([], [], [], color="forestgreen", lw=4, alpha=0.5,
                    label="leaf mesh triangles (n=0)")
        _draw_voxels(ax, fig, vox_xs_s, vox_ys_s, vox_zs_s, vox_la)
        _draw_box(ax, bbox_min, bbox_max, color="C0", lw=1.2, label="context")
        _draw_box(ax, pred_origin, pred_origin + pred_size, color="C3", lw=1.6, label="prediction")
        _finalize_axes(ax, ctx_size)
        ax.set_title(
            f"{stand_id} / {sample_id}  —  mesh vs. LAI voxels\n{title_suffix}",
            fontsize=10,
        )
        ax.legend(loc="upper left", fontsize=8)
        out_path = out_dir / f"{stand_id}__{sample_id}__mesh.png"
        fig.tight_layout()
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        out_paths.append(out_path)

    return out_paths


def _draw_voxels(ax, fig, xs: np.ndarray, ys: np.ndarray, zs: np.ndarray,
                 la: np.ndarray):
    """Scatter LAI voxel centers sized/colored by leaf area; add colorbar."""
    if xs.size == 0:
        return None
    la_norm = la / max(float(la.max()), 1e-6)
    sizes = 30.0 + 200.0 * la_norm
    sc = ax.scatter(xs, ys, zs, s=sizes, c=la, cmap="YlGn",
                    alpha=0.55, edgecolor="darkgreen", linewidths=0.3,
                    label=f"leaf voxels (n={la.size}, max={la.max():.2g} m²)")
    cb = fig.colorbar(sc, ax=ax, fraction=0.025, pad=0.02)
    cb.set_label("leaf area per voxel [m²]")
    return sc


def _finalize_axes(ax, ctx_size: np.ndarray) -> None:
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]")
    ax.set_box_aspect((ctx_size[0], ctx_size[1], max(ctx_size[2], 1.0)))


def _draw_box(ax, mn: np.ndarray, mx: np.ndarray, *, color: str, lw: float, label: str | None) -> None:
    x0, y0, z0 = mn; x1, y1, z1 = mx
    edges = [
        ([x0, x1], [y0, y0], [z0, z0]),
        ([x0, x1], [y1, y1], [z0, z0]),
        ([x0, x1], [y0, y0], [z1, z1]),
        ([x0, x1], [y1, y1], [z1, z1]),
        ([x0, x0], [y0, y1], [z0, z0]),
        ([x1, x1], [y0, y1], [z0, z0]),
        ([x0, x0], [y0, y1], [z1, z1]),
        ([x1, x1], [y0, y1], [z1, z1]),
        ([x0, x0], [y0, y0], [z0, z1]),
        ([x1, x1], [y0, y0], [z0, z1]),
        ([x0, x0], [y1, y1], [z0, z1]),
        ([x1, x1], [y1, y1], [z0, z1]),
    ]
    first = True
    for xs, ys, zs in edges:
        ax.plot(xs, ys, zs, color=color, lw=lw, label=label if first else None)
        first = False


def _resolve_voxel_root(cfg: dict) -> Path:
    """The voxel folder: data/<version>/voxels_1m through the resolver (dataset: {version} or a legacy output_root,
    mapped read-only); for an output_root outside the layout, <output_root>/<voxelize.output_subdir>."""
    from ..data import layout as L

    if L.is_layout_cfg(cfg):
        return L.ref_from_cfg(cfg).kind_dir("voxels_1m")
    vox_subdir = cfg.get("voxelize", {}).get("output_subdir", "voxels_1m")
    return Path(cfg["output_root"]) / vox_subdir


def _resolve_mesh_root(cfg: dict) -> Path:
    """The config's mesh_root, else the one the version's contract records (data/<version>/VERSION.json)."""
    from ..data import build as B
    from ..data import layout as L

    if cfg.get("mesh_root"):
        return Path(cfg["mesh_root"])
    vj = B.read_version_json(L.ref_from_cfg(cfg)) if L.is_layout_cfg(cfg) else None
    root = (((vj or {}).get("spec") or {}).get("contract") or {}).get("upstream", {}).get("mesh_root")
    if not root:
        raise SystemExit("mesh_root: set it in the config (the version's contract records none)")
    return Path(root)


def _leaf_cfg_from(cfg: dict) -> LeafIdentificationConfig:
    leaf = cfg.get("voxelize", {}).get("leaf_identification", {})
    return LeafIdentificationConfig(
        use_helios_classification=bool(leaf.get("use_helios_classification", True)),
        leaf_keywords=tuple(leaf.get("leaf_keywords", ("leaves", "leaf", "foliage", "needle"))),
        wood_keywords=tuple(leaf.get("wood_keywords", ("twig", "bark", "branch", "wood", "stem", "trunk"))),
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Plot LiDAR points + leaf voxel grid + mesh fragment for sample QC.",
    )
    parser.add_argument("--config", "-c", required=True, type=str,
                        help="Merged YAML config (e.g. configs/preprocess.yaml or configs/train.yaml).")
    parser.add_argument("--samples", required=True, nargs="+", type=str,
                        help="One or more sample NPZ paths to render.")
    parser.add_argument("--out", required=True, type=str,
                        help="Output directory for the rendered PNGs.")
    parser.add_argument("--max-points", type=int, default=4096,
                        help="Down-sample LiDAR points for rendering speed (default: 4096).")
    parser.add_argument("--max-triangles", type=int, default=60_000,
                        help="Cap on mesh triangles per figure (default: 60000).")
    parser.add_argument("--no-mesh", action="store_true",
                        help="Skip mesh overlay (useful when meshes are not on this machine).")
    parser.add_argument("--cpu-limit", type=int, default=None,
                        help="Cap BLAS / OMP thread pools.")
    parser.add_argument("--log-dir", default=None, type=str)
    args = parser.parse_args()
    from ..data import build as B

    args.log_dir = args.log_dir or str(B.default_log_dir("plot_samples"))
    B.refuse_out_in_data(args.out)          # PNGs never go into a data root
    cfg = bootstrap(args)

    voxel_root = _resolve_voxel_root(cfg)
    mesh_root = _resolve_mesh_root(cfg)
    mesh_filename = str(cfg.get("mesh_filename", "forest_combined.obj"))
    mtl_filename = str(cfg.get("mtl_filename", "forest_combined.mtl"))
    leaf_cfg = _leaf_cfg_from(cfg)
    out_dir = Path(args.out)
    ensure_dir(out_dir)

    failures: list[tuple[str, str]] = []
    for s in args.samples:
        sp = Path(s)
        if not sp.is_file():
            _log.error("sample not found: %s", sp); failures.append((s, "not found")); continue
        try:
            out_paths = _plot_one(
                sp,
                voxel_root=voxel_root,
                mesh_root=mesh_root,
                mesh_filename=mesh_filename,
                mtl_filename=mtl_filename,
                leaf_cfg=leaf_cfg,
                out_dir=out_dir,
                max_points=int(args.max_points),
                max_triangles=int(args.max_triangles),
                show_mesh=not args.no_mesh,
            )
            for p in out_paths:
                _log.info("wrote %s", p)
        except Exception as e:  # noqa: BLE001
            _log.exception("failed to plot %s: %s", sp, e)
            failures.append((s, f"{type(e).__name__}: {e}"))

    if failures:
        for s, err in failures:
            _log.error("FAILED %s: %s", s, err)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
