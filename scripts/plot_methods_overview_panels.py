#!/usr/bin/env python
"""Panels a to c of fig:overview: one stand and one view across the Methods figures.

On its own, scripts/plot_methods_overview.py draws its panels a and b from
stand_6trees_all_dist5m_height10m_dens000_foliage020 (twig density 0, 20 % foliation), in VTK
from the south-east under a perspective camera at 18 deg elevation. fig:grove-meshes and
fig:mesh-to-point-cloud show the dens050 stand of the same six-species composition from the
south-south-west in orthographic Blender renders. This module provides replacements that give
fig:overview that stand and view, and the label of the gap-fraction box in panel c;
scripts/make_paper_v2_docs.py overview binds them into plot_methods_overview.py at run time.

What it replaces
    STAND      plot_mesh_to_point_cloud.STAND, the six-species stand of fig:grove-meshes at
               60 % foliation (one of the 51 training stands), the stand of
               fig:mesh-to-point-cloud
    VIEW_DIR   plot_mesh_to_point_cloud.STAND_CAM["dir"], azimuth -30 deg and elevation 30 deg,
               orthographic (fig:grove-meshes (a) uses the same azimuth at 24 deg elevation)
    mesh       p_mesh.png: Blender Cycles render of the stand OBJ with the renderer, palette, light,
               shadow catcher and samples of fig:mesh-to-point-cloud (a)
               (scripts/plot_mesh_to_point_cloud_render.py, growpy env)
    cloud, cloudgrid, gtvox
               p_cloud.png, p_cloudgrid.png, p_gtvox.png: the VTK renders of
               plot_methods_overview.py under a parallel projection along VIEW_DIR, without the
               ground plane, which fig:mesh-to-point-cloud (b) does not draw either
    sample     p_sample.png: plot_methods_overview.render_sample, unchanged, for the column
               sample_col() of STAND
    panel c    draw_methods(): the gap-fraction box reads NAME_BASELINE over SUB_BASELINE; the
               sub-text takes one line, which gives the three boxes one height.

Framing
    The four panel-a renders share VIEW_DIR, the canvas of plot_methods_overview (CANVAS) and one
    orthographic scale, so the stand has the same size in all of them. The scale is the
    smallest that holds the voxel lattice of the cloud render inside MARGIN, and that holds the
    stand below CROWN_TOP in the mesh render. CROWN_TOP (0.65) lies just above where compose()
    ends the scan rays under the UAV (0.63). The extent of the stand is measured from its returns
    (the filtered cloud, z >= 1 m) and its
    stem bases (stand_6trees.csv, z = 0). The mesh render puts the crown top at CROWN_TOP. The
    cloud and voxel renders put the bottom of the lattice at MARGIN, which lies 1.8 m below
    the stand in this view. The horizontal center is the lattice's in all of them. frames()
    computes both cameras, and stand.json in the cache records them.

The column sample (panel b)
    The generator's rule for SAMPLE_COL, applied to STAND: of the columns whose returns fill
    every 2 m cell of the 6 m context window (each cell at least MIN_CELL_SHARE of them), the
    one with the tallest label profile, then the most occupied 2 m bins, then the most even
    spread. For the 60 % stand this is c008_006: 6 bins, all occupied, at least 9.1 % of the
    returns in every cell.

Cache (runs/summary/exp21_23/methods_fig_cache/)
    pc.npz, voxels.npz, sample.npz     rebuilt by ensure_stand_cache() when stand.json names
                                       another stand; stand_dens000_foliage020/ holds those of
                                       the generator's own stand (plot_methods_overview.STAND)
    stand.json                         stand, column and both cameras of the current renders
    jobs/overview_stand_mesh.json      the Blender job; meta_overview_stand_mesh.json its camera
    The mesh render loads the OBJ in Blender, so the generator's VTK triangle cache
    (mesh_cache.npz) is not read; its 'wide' render, which reads it, is skipped and is not in
    the figure.

GPU: the mesh render runs Blender on the one card CUDA_VISIBLE_DEVICES leaves visible
(CUDA_DEVICE_ORDER=PCI_BUS_ID), the VTK renders on the EGL device make_paper_v2_docs.py pins.

Run through the wrapper, from the repo root, on one card (CUDA index <gpu>, PCI bus <bus>):
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<gpu> \\
        python scripts/make_paper_v2_docs.py \\
        overview --stage render --only mesh,cloud,cloudgrid,gtvox,sample --gpu-bus <bus>
"""
from __future__ import annotations

import functools
import glob
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import plot_grove_meshes as G  # noqa: E402  palette, light and ground of the Blender renders
import plot_lai_colormap as LC  # noqa: E402  the paper's LAI voxel color map (Fading green)
import plot_mesh_to_point_cloud as MTP  # noqa: E402  stand, camera and Blender job of fig:mesh-to-point-cloud
import plot_methods_overview as MO  # noqa: E402  the generator these functions stand in for
import synthetic_data as SD  # noqa: E402  the synthetic datasets, read through the layout resolver

STAND = MTP.STAND
VIEW_DIR = np.asarray(MTP.STAND_CAM["dir"], float)
CANVAS = (1400, 1350)          # px, the panel-a canvas of plot_methods_overview (compose's IMG_AR)
CROWN_TOP = 0.65               # canvas height at the crown top in the mesh render
MARGIN = 0.02                  # canvas share kept free at the edges
MIN_CELL_SHARE = 0.075         # sample rule: least share of the returns in every 2 m cell
MARKER = "stand.json"
MESH_SCENE = "overview_stand_mesh"

NAME_BASELINE = "State-of-the-art parametric baseline"
SUB_BASELINE = "physics-based Beer–Lambert gap fraction"


# ==========================================================================
# stand, column and cache
# ==========================================================================
def sample_col(dataset: str) -> str:
    """The panel-b column of STAND by the generator's rule (module docstring); dataset: <version>/<subset>."""
    rows = []
    for f in sorted(glob.glob(str(SD.stand_dir(SD.dataset(dataset), "samples", STAND) / f"{STAND}__c*.npz"))):
        s = np.load(f)
        P, co, prof = s["points_xyz"], s["context_origin_world"], s["profile_partial_lai"]
        ix = np.clip(((P[:, 0] - co[0]) // 2).astype(int), 0, 2)
        iy = np.clip(((P[:, 1] - co[1]) // 2).astype(int), 0, 2)
        share = np.bincount(ix * 3 + iy, minlength=9) / max(1, len(P))
        occ = np.nonzero(prof > 0)[0]
        rows.append((Path(f).stem.split("__")[1], float(share.min()),
                     int(occ.max()) + 1 if occ.size else 0, int(occ.size)))
    full = [r for r in rows if r[1] >= MIN_CELL_SHARE]
    if not full:
        raise SystemExit(f"no column of {STAND} fills every 2 m cell of its context window")
    best = max(full, key=lambda r: (r[2], r[3], r[1]))
    return best[0]


def ensure_stand_cache(dataset: str, cache: Path) -> dict:
    """Rebuild pc.npz, voxels.npz and sample.npz when the cache holds another stand or column."""
    want = dict(stand=STAND, sample_col=MO.SAMPLE_COL)
    if MO.STAND != STAND:
        raise SystemExit(f"plot_methods_overview.STAND is {MO.STAND}, not {STAND}")
    marker = cache / MARKER
    have = json.loads(marker.read_text()) if marker.exists() else {}
    if any(have.get(k) != v for k, v in want.items()):
        print(f"  [stand] cache holds {have.get('stand', 'another stand (no ' + MARKER + ')')}; "
              f"rebuilding for {STAND}, column {MO.SAMPLE_COL}")
        MO.build_stand_cache(dataset, cache)
    rec = dict(want, view_dir=VIEW_DIR.tolist(), canvas=list(CANVAS), frames=frames(cache))
    marker.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def check_stand_cache(cache: Path) -> dict:
    """Stop unless the cache's renders are of STAND and its column (compose stage)."""
    marker = cache / MARKER
    have = json.loads(marker.read_text()) if marker.exists() else {}
    if have.get("stand") != STAND or have.get("sample_col") != MO.SAMPLE_COL:
        raise SystemExit(f"the overview cache holds {have.get('stand')}/{have.get('sample_col')}, "
                         f"not {STAND}/{MO.SAMPLE_COL}; run the render stage (module docstring)")
    return have


# ==========================================================================
# the camera
# ==========================================================================
def _screen_axes() -> tuple[np.ndarray, np.ndarray]:
    """Right and up of the view in world coordinates: the camera frame Blender's
    to_track_quat("-Z", "Y") and VTK's view-up (0, 0, 1) both give."""
    d = VIEW_DIR / np.linalg.norm(VIEW_DIR)
    up = np.array([0.0, 0.0, 1.0]) - d[2] * d
    up /= np.linalg.norm(up)
    return np.cross(up, d), up


def _lattice_corners(cache: Path) -> np.ndarray:
    """Corners of the voxel lattice render_cloud_grid draws: every 2 m column holding leaf area,
    from the ground to the top of the tallest occupied cell."""
    la, org, res = MO._label_voxels(cache)
    lai = la / (res * res)
    occupied = lai > 0.01
    ztop = (int(np.argwhere(occupied.any(axis=(0, 1))).max()) + 1) * res
    ij = np.argwhere(occupied.any(axis=2))
    pts = [(org[0] + res * (i + a), org[1] + res * (j + b), z)
           for i, j in ij for a in (0, 1) for b in (0, 1) for z in (0.0, ztop)]
    return np.asarray(pts, float)


@functools.lru_cache(maxsize=None)
def _frames(cache_key: str) -> dict:
    cache = Path(cache_key)
    right, up = _screen_axes()
    crown = np.vstack([np.load(cache / "pc.npz")["xyz"].astype(float),
                       [(x, y, 0.0) for _, x, y in MTP._stand_trees().values()]])
    lattice = _lattice_corners(cache)

    def extent(P):
        u, v = P @ right, P @ up
        return float(u.min()), float(u.max()), float(v.min()), float(v.max())

    cu0, cu1, cv0, cv1 = extent(crown)
    lu0, lu1, lv0, lv1 = extent(lattice)
    aspect = CANVAS[0] / CANVAS[1]
    usable = 1.0 - 2 * MARGIN
    h = max((lu1 - lu0) / (aspect * usable), (lv1 - lv0) / usable, (cv1 - cv0) / (CROWN_TOP - MARGIN))
    h = float(np.ceil(h * 10) / 10)
    u_c = (lu0 + lu1) / 2
    if max(cu1 - u_c, u_c - cu0) > aspect * h / 2:
        raise SystemExit("the stand does not fit the frame of its lattice")

    def frame(v_c):
        return dict(target=[round(float(x), 4) for x in u_c * right + v_c * up], ortho_scale=h)

    return dict(mesh=frame(cv1 - (CROWN_TOP - 0.5) * h), grid=frame(lv0 + (0.5 - MARGIN) * h),
                extent_m=dict(stand=[round(x, 2) for x in (cu0, cu1, cv0, cv1)],
                              lattice=[round(x, 2) for x in (lu0, lu1, lv0, lv1)]))


def frames(cache: Path) -> dict:
    """Orthographic cameras of the mesh render and of the cloud and voxel renders (docstring)."""
    return _frames(str(Path(cache).resolve()))


def _shoot(p, out: Path, frame: dict) -> None:
    """plot_methods_overview._shoot under the parallel projection of ``frame``: VTK's parallel
    scale is half the view height, Blender's orthographic scale (sensor fit vertical) all of it."""
    MO._shoot(p, out, frame["target"], VIEW_DIR, 160.0, parallel=frame["ortho_scale"] / 2)


# ==========================================================================
# renders (signatures of the plot_methods_overview functions they replace)
# ==========================================================================
def render_mesh(cache: Path, out: Path, size=CANVAS) -> None:
    """The stand mesh in Blender Cycles, as fig:mesh-to-point-cloud (a) draws it.

    Blender writes <out>_raw.png; <out> is that render with the shadow catcher's haze removed
    (clean_shadows)."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID" or not vis or "," in vis:
        raise SystemExit("the Blender render needs CUDA_DEVICE_ORDER=PCI_BUS_ID and one card in "
                         "CUDA_VISIBLE_DEVICES")
    out = Path(out)
    raw = out.with_name(f"{out.stem}_raw.png")
    f = frames(cache)["mesh"]
    cam = dict(dir=VIEW_DIR.tolist(), ortho_scale=f["ortho_scale"], res=list(size), target=f["target"])
    job = dict(out_dir=str(out.parent), palette=G.PALETTE, light=G.LIGHT, scene=MESH_SCENE,
               ground=G.GROUND,
               objs=[dict(name="stand", path=str(MTP.MESH_ROOT / STAND / "forest_combined.obj"))],
               shots=[MTP._shot(raw.stem, ["stand", "ground"], cam, MTP.SAMPLES["stand"], False)])
    jp = Path(cache) / "jobs" / f"{MESH_SCENE}.json"
    jp.parent.mkdir(parents=True, exist_ok=True)
    jp.write_text(json.dumps(job, indent=1))
    print(f"  [mesh] Blender Cycles, CUDA_VISIBLE_DEVICES={vis}: {jp}", flush=True)
    subprocess.run([str(MTP.GROWPY_PY), "-I", str(MTP.RENDER_SCRIPT), "--", str(jp)], check=True)
    clean_shadows(raw, out)


def clean_shadows(raw: Path, out: Path) -> None:
    """The shadow treatment of plot_grove_meshes._flatten, kept as RGBA at the render's size.

    The shadow catcher writes black pixels whose alpha is the shadow density, and it records the
    faint occlusion of the sky by the crowns over the whole ground plane, which compose() would
    show as a gray rectangle. For shadow pixels only (near-black, not opaque), alpha below
    G.SHADOW_FLOOR is dropped and the rest fades out over G.SHADOW_FADE of the canvas towards its
    border. Geometry pixels are left untouched. compose() draws the result on white, as _flatten
    composites it for fig:mesh-to-point-cloud (a).
    """
    from matplotlib.image import imread, imsave
    c = imread(str(raw)).astype(np.float32)
    a = c[..., 3]
    lum = c[..., :3] @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    w_sh = np.clip(1.0 - lum / 0.04, 0.0, 1.0) * (a < 0.999)
    h, w = a.shape
    yy, xx = np.mgrid[0:h, 0:w]
    edge = np.minimum.reduce([xx, w - 1 - xx, yy, h - 1 - yy]).astype(np.float32)
    fade = np.clip(edge / (G.SHADOW_FADE * min(h, w)), 0.0, 1.0)
    a_sh = np.clip((a - G.SHADOW_FLOOR) / (1.0 - G.SHADOW_FLOOR), 0.0, 1.0) * fade
    c[..., 3] = a * (1.0 - w_sh) + a_sh * w_sh
    imsave(str(out), np.clip(c, 0.0, 1.0))


def render_cloud(cache: Path, out: Path, size=CANVAS) -> None:
    import pyvista as pv
    P = np.load(cache / "pc.npz")["xyz"]
    p = MO._plotter(size)
    cl = pv.PolyData(P)
    cl["z"] = P[:, 2]
    p.add_mesh(cl, scalars="z", cmap=MO.CLOUD_CMAP, clim=MO.STAND_CLOUD_CLIM, point_size=1.4,
               show_scalar_bar=False)
    _shoot(p, out, frames(cache)["grid"])


def render_cloud_grid(cache: Path, out: Path, size=CANVAS) -> None:
    import pyvista as pv
    P = np.load(cache / "pc.npz")["xyz"]
    g, _ = MO._stand_voxel_grid(cache)
    nx, ny, nz = [n - 1 for n in g.dimensions]
    lai = np.asarray(g.cell_data["lai"], dtype=float).reshape((nx, ny, nz), order="F")
    col = (lai > 0.01).any(axis=2)
    ztop = int(np.argwhere((lai > 0.01).any(axis=(0, 1))).max()) + 1
    full = np.full((nx, ny, nz), np.nan, dtype=float)
    full[col[:, :, None] & (np.arange(nz)[None, None, :] < ztop)] = 1.0
    grid = pv.ImageData(dimensions=g.dimensions, spacing=g.spacing, origin=g.origin)
    grid.cell_data["on"] = full.ravel(order="F")
    lattice = grid.threshold(0.5, scalars="on")
    p = MO._plotter(size)
    p.add_mesh(lattice, style="wireframe", color="#6d7f93", line_width=2.6, opacity=0.75,
               show_scalar_bar=False)
    cl = pv.PolyData(P)
    cl["z"] = P[:, 2]
    p.add_mesh(cl, scalars="z", cmap=MO.CLOUD_CMAP, clim=MO.STAND_CLOUD_CLIM, point_size=2.6,
               show_scalar_bar=False)
    _shoot(p, out, frames(cache)["grid"])


def place_altitude_arrow(fig, cache: Path) -> float:
    """Run the lower end of panel a's 60 m dimension down to the ground of the mesh render.

    compose() starts it at 0.30 of the render's height, where the ground plane of the generator's
    own render ends. The Blender render has no ground plane, so the lower end moves to the lowest
    stem base of the stand, the front of its ground; the label stays where compose() put it.
    Called on the composed figure before each save; returns the new end as a share of the
    render's height.
    """
    from matplotlib.image import AxesImage
    from matplotlib.patches import ArrowStyle, FancyArrowPatch
    shown = [a for a in fig.axes
             if any(isinstance(c, AxesImage) and c.get_array().shape[:2] == (CANVAS[1], CANVAS[0])
                    for c in a.get_children())]
    dims = [p for p in fig.patches if isinstance(p, FancyArrowPatch)
            and isinstance(p.get_arrowstyle(), ArrowStyle.CurveAB)]
    if len(shown) != 3 or len(dims) != 1:
        raise SystemExit(f"panel a: {len(shown)} canvas renders and {len(dims)} dimension arrows "
                         "(expected 3 and 1)")
    box = min(shown, key=lambda a: a.get_position().x0).get_position()
    f = frames(cache)["mesh"]
    _, up = _screen_axes()
    v_stem = min(np.array([x, y, 0.0]) @ up for _, x, y in MTP._stand_trees().values())
    frac = 0.5 + (v_stem - float(np.asarray(f["target"]) @ up)) / f["ortho_scale"]
    (xa, _), top = dims[0]._posA_posB
    dims[0].set_positions((xa, box.y0 + frac * box.height), top)
    return round(float(frac), 4)


# ==========================================================================
# LAI voxels in the viewer's Fading green (plot_lai_colormap.py), panels a, b and d
# ==========================================================================
def colorbar_cmap():
    """The panel-a color bar: Fading green as seen on white, over the bar's range LAI_CLIM."""
    lo, hi = MO.LAI_CLIM
    return LC.seen_cmap(lo / hi, 1.0)


LABEL_KEY_HEX = "#6aa84f"       # plot_methods_overview._sample_legend: the swatch of the labels


def recolor_label_key(fig) -> str:
    """The panel-b key "2 m partial voxel LAI labels" in Fading green at the middle of the color
    bar (LAI_CLIM[1] / 2), instead of the generator's fixed green. Called on the composed figure
    before each save; returns the color."""
    from matplotlib.colors import to_hex
    from matplotlib.patches import Patch
    new = to_hex(LC.seen(0.5))
    keys = [p for leg in fig.legends for p in leg.get_patches()
            if isinstance(p, Patch) and to_hex(p.get_facecolor()) in (LABEL_KEY_HEX, new)]
    if len(keys) != 1:
        raise SystemExit(f"panel b: {len(keys)} label keys of colour {LABEL_KEY_HEX} (expected 1)")
    keys[0].set_facecolor(new)
    return new


def _voxel_boxes(corners: np.ndarray, size, lai: np.ndarray):
    """Every voxel as its own box, as the viewer draws them (one instance per voxel), so that a
    faded voxel shows the voxels behind it. A voxel set rendered as one grid shows only its outer
    surface, which would hide dense voxels behind faded ones. Faces wind outwards, for culling."""
    import pyvista as pv
    c = np.asarray(corners, float)
    d = np.asarray(size, float)
    unit = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
                     (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)], float)
    quads = np.array([(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
                      (2, 3, 7, 6), (0, 4, 7, 3), (1, 2, 6, 5)])
    pts = (c[:, None, :] + unit[None] * d).reshape(-1, 3)
    faces = (quads[None] + 8 * np.arange(len(c))[:, None, None]).reshape(-1, 4)
    poly = pv.PolyData(pts, np.c_[np.full(len(faces), 4), faces].ravel())
    poly.cell_data["rgba"] = np.repeat(LC.voxel_rgba(lai, MO.LAI_CLIM[1]), 6, axis=0)
    return poly


def _add_voxels(p, corners, size, lai) -> None:
    """Translucent voxel boxes: back faces culled, as the viewer's material does, and depth
    peeling for the blending order; no edges, as in the viewer."""
    p.enable_depth_peeling(number_of_peels=100, occlusion_ratio=0.0)
    p.add_mesh(_voxel_boxes(corners, size, lai), scalars="rgba", rgba=True, culling="back",
               ambient=0.3, diffuse=0.75, specular=0.0, show_scalar_bar=False)


def render_gt_voxels(cache: Path, out: Path, size=CANVAS) -> None:
    """Panel a: the stand's label voxels, LAI_CLIM[0] and up, in Fading green."""
    la, org, res = MO._label_voxels(cache)
    lai = la / (res * res)
    ijk = np.argwhere(lai >= MO.LAI_CLIM[0])
    corners = np.c_[org[0] + res * ijk[:, 0], org[1] + res * ijk[:, 1], res * ijk[:, 2]]
    p = MO._plotter(size)
    _add_voxels(p, corners, (res, res, res), lai[tuple(ijk.T)])
    _shoot(p, out, frames(cache)["grid"])


def render_sample(cache: Path, out: Path, size=(1200, 1450)) -> None:
    """plot_methods_overview.render_sample with the column's label voxels in Fading green on the
    figure's shared scale (0 to LAI_CLIM[1]), as every other LAI voxel of the paper. The generator
    draws them on their own leaf-area scale, because its column (0.05 to 1.06 partial LAI) washes
    out on the shared one; this column holds 0.72 to 5.95 between 2 and 10 m."""
    import pyvista as pv
    s = np.load(cache / "sample.npz")
    la, org, res = MO._label_voxels(cache)
    co, po = s["context_origin"], s["pred_origin"]
    ix = int(round((po[0] - org[0]) / res))
    iy = int(round((po[1] - org[1]) / res))
    npred = max(1, int(round(MO.PRED_M / res)))
    sub = la[ix:ix + npred, iy:iy + npred, :] / (res * res)
    ztop = la.shape[2] * res

    p = MO._plotter(size)
    p.add_mesh(MO._ground((co[0] + 3, co[1] + 3), 8.5), color="#eae4d6",
               ambient=0.65, diffuse=0.35)
    p.add_mesh(pv.PolyData(s["points"]), color=MO.C_RETURNS, point_size=3.0,
               opacity=0.85, show_scalar_bar=False)
    ijk = np.argwhere(sub >= MO.LAI_CLIM[0])
    corners = np.c_[po[0] + res * ijk[:, 0], po[1] + res * ijk[:, 1], res * ijk[:, 2]]
    _add_voxels(p, corners, (res, res, res), sub[tuple(ijk.T)])
    p.add_mesh(pv.Box(bounds=(co[0], co[0] + MO.CONTEXT_M, co[1], co[1] + MO.CONTEXT_M, 0, ztop)),
               style="wireframe", color=MO.C_CONTEXT, line_width=34.0)
    p.add_mesh(pv.Box(bounds=(po[0], po[0] + MO.PRED_M, po[1], po[1] + MO.PRED_M, 0, ztop)),
               style="wireframe", color=MO.C_FOOTPRINT, line_width=37.0)
    MO._shoot(p, out, (co[0] + 3, co[1] + 3, ztop * 0.46), MO.SAMPLE_CAM_DIR,
              MO.SAMPLE_CAM_DIST, zoom=MO.SAMPLE_CAM_ZOOM)


def render_volume(org, prof, z0, points, out, clim, cam_ext, z_cap=None,
                  disc_radius=None, size=(1200, 1350), zoom=1.10):
    """plot_methods_overview.render_volume with the predicted voxels in Fading green. The cells
    drawn, the clipped context cloud and the camera are the generator's."""
    import pyvista as pv
    g = MO._mask_cells(MO._lai_volume(org, prof, z0), z_cap=z_cap, disc_radius=disc_radius)
    vol = g.threshold(clim[0], scalars="lai")
    p = MO._plotter(size)
    if points is not None and len(points):
        b = np.array(vol.bounds).reshape(3, 2)
        keep = ((points[:, 0] >= b[0, 0]) & (points[:, 0] <= b[0, 1]) &
                (points[:, 1] >= b[1, 0]) & (points[:, 1] <= b[1, 1]))
        if z_cap is not None:
            keep &= points[:, 2] <= z_cap
        if disc_radius is not None:
            keep &= np.hypot(points[:, 0] - np.mean(b[0]),
                             points[:, 1] - np.mean(b[1])) <= disc_radius
        p.add_mesh(pv.PolyData(points[keep]), color="#9aa5ae", point_size=1.0,
                   opacity=0.30, show_scalar_bar=False)
    nx, ny, nz = [n - 1 for n in g.dimensions]
    v = np.asarray(g.cell_data["lai"], float).reshape((nx, ny, nz), order="F")
    ijk = np.argwhere(np.nan_to_num(v, nan=-1.0) >= clim[0])
    sp = np.asarray(g.spacing, float)
    corners = np.asarray(g.origin, float) + ijk * sp
    _add_voxels(p, corners, sp, v[tuple(ijk.T)])
    b = np.array(vol.bounds).reshape(3, 2)
    ctr = b.mean(1)
    MO._shoot(p, out, (ctr[0], ctr[1], b[2, 0] + (b[2, 1] - b[2, 0]) * 0.40),
              (0.60, -0.68, 0.40), float(cam_ext) * 2.3, zoom=zoom)


def skip_mesh_cache(obj: Path, out: Path) -> None:
    print(f"  [mesh] no VTK triangle cache: panel a's mesh is a Blender render of {Path(obj).name}")


def skip_wide(cache: Path, out: Path, size=None) -> dict:
    """The 'wide' render is not in the figure; keep the cached one and its extent."""
    print("  [render] wide: skipped (not in the figure; it would read the previous stand's mesh_cache.npz)")
    return json.loads((Path(cache) / "wide_extent.json").read_text())


# ==========================================================================
# panel c
# ==========================================================================
def draw_methods(ax) -> None:
    """plot_methods_overview._draw_methods with the gap-fraction box relabeled.

    Changes: NAME_BASELINE and SUB_BASELINE. Boxes and names follow the paper's model order: the
    baseline first, and the Feature-MLP before the Random Forest. The baseline's sub-text takes one
    line, so the three boxes have one height.
    Glyphs, colors, type sizes, box sizes, gaps, margins and the positions of name and sub-text within
    a box are those of the generator.
    """
    from matplotlib.patches import Circle, FancyBboxPatch

    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_facecolor("none")
    rng = np.random.default_rng(3)
    h_box, gap, top = 0.25, 0.075, 0.05
    ys = [1.0 - top - h_box - i * (h_box + gap) for i in range(3)]
    rows = [(NAME_BASELINE, SUB_BASELINE, MO.C_PHYS),
            ("Hand-crafted features", "Feature-MLP · Random Forest", MO.C_HAND),
            ("Raw-point encoders", "PointNet++ · KPConv", MO.C_POINT)]
    tx, name_drop = 0.225, 0.27 * h_box               # name center below the box top
    sub_gap = h_box * (0.73 - 0.244)                  # name center to the sub-text
    for (name, sub, col), y in zip(rows, ys):
        ax.add_patch(FancyBboxPatch((0.005, y), 0.990, h_box,
                                    boxstyle="round,pad=0.004,rounding_size=0.03",
                                    fc=col, ec="#5d5d5d", lw=0.55, zorder=2))
        y_name = y + h_box - name_drop
        ax.text(tx, y_name, name, fontsize=MO.FS_BOX, va="center", zorder=4, color=MO.INK)
        ax.text(tx, y_name - sub_gap, sub, fontsize=MO.FS_SUB, va="center", zorder=4, color="#454545")

    def feature_glyph(x, y, w, h, scale=1.0):
        """A feature vector feeding a decision split."""
        for i in range(6):
            ax.add_patch(FancyBboxPatch((x + i * w / 6.4, y + h * 0.60),
                                        w / 9.5, h * 0.30, boxstyle="square,pad=0",
                                        fc="#3f6b32", ec="none", zorder=5))
        for tx_ in (0.26, 0.74):
            ax.plot([x + w * 0.5, x + w * tx_], [y + h * 0.52, y + h * 0.08],
                    color="#3f6b32", lw=0.6 * scale, zorder=5)

    def points_glyph(x, y, w, h, n=28, scale=1.0):
        """A point set with nested set-abstraction radii."""
        pts = rng.random((n, 2)) * [w * 0.94, h * 0.94] + [x, y]
        ax.scatter(pts[:, 0], pts[:, 1], s=1.3 * scale ** 2, color="#2b5f8f",
                   zorder=6, linewidths=0)
        for rr in (0.024 * scale, 0.043 * scale):
            ax.add_patch(Circle((x + w * 0.45, y + h * 0.5), rr, fc="none",
                                ec="#2b5f8f", lw=0.55 * scale, zorder=5))

    gx, gw, gh = 0.035, 0.130, 0.566 * 0.25           # the generator's glyph size
    gys = [y + (h_box - gh) / 2 for y in ys]
    feature_glyph(gx, gys[1], gw, gh)
    points_glyph(gx, gys[2], gw, gh)

    # gap fraction: rays attenuating downward through a canopy slab
    x, y, w, h = gx, gys[0], gw, gh
    ax.add_patch(FancyBboxPatch((x, y + h * 0.32), w, h * 0.36,
                                boxstyle="square,pad=0", fc="#efc9bf", ec="none", zorder=3))
    for i in range(5):
        xi = x + w * (0.10 + i * 0.20)
        ax.plot([xi, xi], [y + h * 0.98, y + h * 0.02], color="#a8442c",
                lw=0.95 - i * 0.15, alpha=1.0 - i * 0.14, zorder=5)

    # the longest name was measured to fit; stop if any text overruns its box
    r = ax.figure.canvas.get_renderer()
    for t in ax.texts:
        x1 = t.get_window_extent(r).transformed(ax.transAxes.inverted()).x1
        if x1 > 0.985:
            raise SystemExit(f"panel c: {t.get_text()!r} runs to {x1:.3f} of the box width")
