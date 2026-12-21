"""Per-trap ECOSENSE geometry of the LAI viewer: date-invariant, DTM-derived, cached.

Everything here depends on the litter trap only, never on the flight date, so it is
computed once per trap and stored in ``<cache>/static/ecosense/<LT>.npz`` + ``<LT>.json``
(the JSON is written last and marks the pair as complete):

    z_ref        DTM (nearest neighbor) at the trap; z = 0 of the viewer frame
                 (== runs/summary/exp21_23/trap_groups_cone/geometry/trap_apex.csv z_trap)
    cube_min_z   lowest DTM value in the 26 m cube box (origin of the pipeline's cube z frame;
                 needed to reproduce the float32 ground cut of the model input exactly)
    g            [11, 11] ([iy, ix]) sample_ground_z_world of every footprint, from
                 samples_index.csv (float_precision='round_trip'); profile bin k of
                 footprint (ix, iy) spans world Z [g + 2k, g + 2k + 2)
    floor        [26, 26] gridcut floor in world Z: max DTM in each trap-local 1 m cell
                 [k, k + 1)^2 + cut_floor_m; rows = floor(y) + 13, cols = floor(x) + 13
    fp_mean ...  [11, 11] mean / min / max DTM inside each 2 x 2 m footprint
    terrain      [45, 45] DTM at the 0.5 m nodes over [-11, 11] (rows = y)
    window       the raw DTM pixels around the trap (trap-local +-14 m): the height above the
                 DTM of any point of the 28 m LAS cube can later be computed by the project's
                 nearest-neighbor rule without the DTM mount

Inputs (read-only):
    configs/ecosense.yaml                                  dtm.path, CRS, radii, cut floor
    data/validation/ecosense/samples_..._gridcut1m_res1m/cubes_index.csv     trap origin
    data/validation/ecosense/samples_..._gridcut1m_res1m/samples_index.csv   g per footprint
    the 0.1 m DTM GeoTIFF of ``dtm.path`` (on a network mount that can become unreadable;
    build the caches while it is readable: ``build_all``)

The DTM header is parsed from the GeoTIFF tags (uncompressed float32, contiguous 1-row
strips), and the needed rows are read with one plain read instead of a memory map, so a mount
that disappears raises OSError instead of SIGBUS. Sampling uses the project's own
``dl_lidar_lai.validation.dtm.DTM`` (nearest neighbor, ``floor`` pixel indices), so every
value is bit-identical to the pipeline's.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from dl_lidar_lai.validation.dtm import DTM, _epsg_from_geokeys, transform_xy

from .config import DATA, REPO, RUNS

STATIC_VERSION = 1
ECO_CFG = REPO / "configs" / "ecosense.yaml"
ECO = DATA / "validation" / "ecosense"
# The model-input samples of the paper (configs/ecosense.yaml: 26 m cube, 6 m context, 2 m
# footprints and stride, 50 m height, DTM ground reference, 1 m gridcut).
SAMPLES_GC = ECO / "samples_ext26m_cont6m_pred2m_stride2m_height50m_dtmz_gridcut1m_res1m"
CUBES_INDEX = SAMPLES_GC / "cubes_index.csv"
SAMPLES_INDEX = SAMPLES_GC / "samples_index.csv"
TRAP_APEX = RUNS / "summary" / "exp21_23" / "trap_groups_cone" / "geometry" / "trap_apex.csv"

# Footprint lattice of the models (checked against the config in ``_check_config``):
# context starts -13, -11, ..., 7; footprint (ix, iy) = [cx - 1, cx + 1) x [cy - 1, cy + 1),
# cx = -10 + 2 * ix (validation/ecosense.py ``footprint_centers``, ``make_samples_for_cube``).
N_FP = 11
FP_CELL = 2.0
HALF_BOX = 13.0          # cube_extent_m / 2
CONTEXT = 6.0
FP_CENTRES = -10.0 + FP_CELL * np.arange(N_FP)
SQUARE_HALF = 11.0       # the 109 footprint squares tile [-11, 11]^2
TERRAIN_STEP = 0.5
TERRAIN_N = int(round(2 * SQUARE_HALF / TERRAIN_STEP)) + 1     # 45 nodes
WINDOW_HALF = 14.0       # DTM window: the whole 28 m LAS cube


class StaticCacheError(RuntimeError):
    """The per-trap cache is missing and cannot be built (DTM unreadable)."""


@lru_cache(maxsize=1)
def eco_config() -> dict:
    import yaml
    with open(ECO_CFG) as fh:
        return yaml.safe_load(fh)


def cubes_crs() -> str:
    return str(eco_config()["ecosense"]["cubes_crs"])


def dtm_path() -> Path:
    """configs/ecosense.yaml dtm.path; a relative path is relative to the repository root."""
    p = Path(eco_config()["dtm"]["path"])
    return p if p.is_absolute() else REPO / p


def cylinder_radius() -> float:
    return float(eco_config()["eval"]["buffer_radius_m"])


def cut_floor_m() -> float:
    return float(eco_config()["ground_cut"]["cut_floor_m"])


def cut_cell_m() -> float:
    return float(eco_config()["ground_cut"]["cut_floor_xy_resolution_m"])


def _check_config() -> None:
    """The cached geometry hard-codes the footprint lattice; fail loudly if the config moved."""
    c = eco_config()
    s = c["samples"]
    got = (float(c["ecosense"]["cube_extent_m"]), float(s["context_size_xy"]),
           float(s["prediction_size_xy"]), float(s["stride_xy"]), float(s["prediction_size_z"]),
           float(s["max_height_m"]), str(s["ground_reference"]), cut_cell_m())
    want = (2 * HALF_BOX, CONTEXT, FP_CELL, FP_CELL, 2.0, 50.0, "dtm", 1.0)
    if got != want:
        raise ValueError(f"configs/ecosense.yaml geometry {got} != the viewer's {want}")


def cylinder_mask(radius: float | None = None) -> np.ndarray:
    """bool [11, 11] ([iy, ix]): footprint square touched by the disk (validation/ecosense.py
    ``_square_touches_disk``: max(0,|cx|-1)^2 + max(0,|cy|-1)^2 <= r^2 + 1e-9); 109 cells."""
    r = cylinder_radius() if radius is None else float(radius)
    d = np.maximum(0.0, np.abs(FP_CENTRES) - FP_CELL / 2)
    return (d[:, None] ** 2 + d[None, :] ** 2) <= r * r + 1e-9


# --------------------------------------------------------------------------- #
# Index tables                                                                #
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def trap_origins() -> pd.DataFrame:
    """lt -> lt_easting, lt_northing, cube_min_z_world; one value per trap. The trap positions are
    in the CRS the pipeline assigns to the cubes (configs/ecosense.yaml ecosense.cubes_crs,
    EPSG:25832); the LAS headers of the cubes and the DTM declare EPSG:32632, and pyproj's
    transformation between the two moves a position here by about 0.1 mm."""
    c = pd.read_csv(CUBES_INDEX, float_precision="round_trip")    # default parser: 1-ulp errors
    cols = ["lt_easting", "lt_northing", "cube_min_z_world"]
    n = c.groupby("lt")[cols].nunique()
    if int(n.to_numpy().max()) != 1:
        raise ValueError(f"{CUBES_INDEX}: trap origin varies between dates")
    return c.groupby("lt")[cols].first()


@lru_cache(maxsize=1)
def _ground_table() -> pd.Series:
    idx = pd.read_csv(SAMPLES_INDEX, usecols=["lt", "ix", "iy", "sample_ground_z_world"],
                      float_precision="round_trip")
    if int(idx.groupby(["lt", "ix", "iy"])["sample_ground_z_world"].nunique().max()) != 1:
        raise ValueError(f"{SAMPLES_INDEX}: sample_ground_z_world varies between dates")
    return idx.drop_duplicates(["lt", "ix", "iy"]).set_index(["lt", "iy", "ix"])["sample_ground_z_world"]


def footprint_ground(lt: str) -> np.ndarray:
    """g [11, 11] ([iy, ix], world Z) from samples_index.csv (a copy of the parent dtmz
    index; its sample_ground_z_world holds for the gridcut samples too)."""
    s = _ground_table().loc[lt]
    g = np.full((N_FP, N_FP), np.nan)
    g[s.index.get_level_values("iy"), s.index.get_level_values("ix")] = s.to_numpy(np.float64)
    if np.isnan(g).any():
        raise ValueError(f"{SAMPLES_INDEX}: {lt} lacks {int(np.isnan(g).sum())} footprints")
    return g


def trap_apex() -> dict[str, float]:
    if not TRAP_APEX.is_file():
        return {}
    t = pd.read_csv(TRAP_APEX, float_precision="round_trip")
    return {str(k): float(v) for k, v in zip(t["lt"], t["z_trap"])}


# --------------------------------------------------------------------------- #
# DTM                                                                         #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DtmHeader:
    path: str
    width: int
    height: int
    offset: int          # byte offset of row 0 (contiguous 1-row strips)
    dtype: str           # '<f4' or '>f4'
    x_origin: float      # upper-left corner of pixel (0, 0)
    y_origin: float
    px: float
    py: float
    crs: str


def read_dtm_header(path: str | Path) -> DtmHeader:
    """GeoTIFF tags of the uncompressed float32 DTM (raises OSError if the mount is
    unreadable)."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    path = str(path)
    with Image.open(path) as im:                       # lazy: tags only, no pixel decode
        t = im.tag_v2
        w, h = int(t[256]), int(t[257])
        if t.get(259, 1) != 1 or tuple(t[258]) != (32,) or tuple(t.get(339, (1,))) != (3,):
            raise ValueError(f"{path}: expects an uncompressed float32 GeoTIFF")
        off = np.asarray(t[273], dtype=np.int64)
        cnt = np.asarray(t[279], dtype=np.int64)
        if not (np.all(np.diff(off) == cnt[:-1]) and int(cnt.sum()) == w * h * 4):
            raise ValueError(f"{path}: expects contiguous strips")
        px, py = float(t[33550][0]), float(t[33550][1])
        tp = t[33922]
        x0 = float(tp[3]) - float(tp[0]) * px          # as dtm.DTM._from_geotiff_pillow
        y0 = float(tp[4]) + float(tp[1]) * py
        crs = _epsg_from_geokeys(t.get(34735))
    with open(path, "rb") as fh:
        dt = "<f4" if fh.read(2) == b"II" else ">f4"
    cfg_crs = eco_config()["dtm"].get("crs")
    crs = str(cfg_crs or crs or "")
    if not crs:
        raise ValueError(f"{path}: no CRS in the GeoTIFF and dtm.crs unset")
    return DtmHeader(path, w, h, int(off[0]), dt, x0, y0, px, py, crs)


def read_dtm_rows(hdr: DtmHeader, row0: int, row1: int, col0: int, col1: int) -> np.ndarray:
    """Pixels [row0:row1, col0:col1] as native float32, bit-identical to a memory-mapped read."""
    row_bytes = hdr.width * 4
    with open(hdr.path, "rb") as fh:
        fh.seek(hdr.offset + row0 * row_bytes)
        buf = fh.read((row1 - row0) * row_bytes)
    if len(buf) != (row1 - row0) * row_bytes:
        raise OSError(f"{hdr.path}: short read ({len(buf)} bytes)")
    a = np.frombuffer(buf, dtype=hdr.dtype).reshape(row1 - row0, hdr.width)[:, col0:col1]
    return np.ascontiguousarray(a, dtype=np.float32)


@dataclass
class WindowDTM(DTM):
    """The project's DTM restricted to a pixel window of the full raster.

    ``x_origin`` / ``y_origin`` stay those of the full raster and pixel indices are computed
    exactly as ``DTM.sample`` does before the window offset is subtracted, so every sample
    (and ``probe_box`` / ``box_min`` / ``cell_max`` built on it) is bit-identical to the full
    raster. A position on the raster but outside the window raises instead of giving NaN.
    """

    row0: int = 0
    col0: int = 0
    full_shape: tuple = (0, 0)

    def sample(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        col = np.floor((x - self.x_origin) / self.pixel_size_x).astype(np.int64)
        row = np.floor((self.y_origin - y) / self.pixel_size_y).astype(np.int64)
        on_raster = (col >= 0) & (col < self.full_shape[1]) & (row >= 0) & (row < self.full_shape[0])
        r, c = row - self.row0, col - self.col0
        h, w = self.values.shape
        in_win = (r >= 0) & (r < h) & (c >= 0) & (c < w)
        if np.any(on_raster & ~in_win):
            raise ValueError(f"{int((on_raster & ~in_win).sum())} positions outside the cached "
                             f"DTM window")
        out = np.full(x.shape, np.nan, dtype=np.float32)
        out[on_raster] = self.values[r[on_raster], c[on_raster]]
        return out


# --------------------------------------------------------------------------- #
# The per-trap record                                                         #
# --------------------------------------------------------------------------- #
@dataclass
class TrapStatic:
    lt: str
    easting: float           # trap position in cubes_crs (EPSG:25832; trap_origins)
    northing: float
    z_ref: float             # DTM at the trap (world Z)
    cube_min_z: float        # lowest DTM value in the 26 m box (cubes_index cube_min_z_world)
    g: np.ndarray            # [11, 11] world Z
    floor: np.ndarray        # [26, 26] world Z (float64: max DTM + cut floor)
    fp_mean: np.ndarray      # [11, 11] world Z
    fp_min: np.ndarray
    fp_max: np.ndarray
    terrain: np.ndarray      # [45, 45] world Z (DTM float32 values, as float64)
    relief_disk: float       # max - min DTM over the 0.1 m probes inside the cylinder disk
    window: WindowDTM
    meta: dict = field(default_factory=dict)

    def dtm_at(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """DTM at world X, Y (cubes CRS) by the project's rule: pyproj per point, then the
        nearest pixel (validation/ground_cut.py DtmGroundCut)."""
        xd, yd = transform_xy(np.asarray(X, np.float64), np.asarray(Y, np.float64),
                              cubes_crs(), self.window.crs)
        return self.window.sample(xd, yd)

    def ground_cut(self, x: np.ndarray, y: np.ndarray, Z: np.ndarray) -> np.ndarray:
        """True where the model input's gridcut removed the return (see ``gridcut_removed``)."""
        return gridcut_removed(x, y, Z, self.floor, self.cube_min_z)


def gridcut_removed(x: np.ndarray, y: np.ndarray, Z: np.ndarray, floor: np.ndarray,
                    cube_min_z: float) -> np.ndarray:
    """Ground flag of the model input (validation/ground_cut.py GriddedDtmGroundCut).

    The pipeline keeps a return iff its float32 sample-frame z >= max DTM in its 1 m cell - g
    + 1.0. The sample z is float32(float32(Z - cube_min_z) + cube_min_z) - g, computed in
    float32 (validation/ecosense.py ``make_samples_for_cube``). The subtraction of g is exact
    (Sterbenz), so the rule is the global, g-free ``Z32 < max DTM in the trap-local 1 m cell +
    1.0`` with Z32 the float32-rounded world Z below. The float64 Z would flip near-ties
    (|Z - floor| < ~3e-5 m): e.g. one return of LT52 2026-03-17 lies 2.2e-5 m below its floor in
    float64 but is in all 9 model-input samples that contain it. Cells: floor(x + 13), floor(y + 13);
    every trap's LAS lattice sits >= 1.3e-6 m from an integer, so float32 cell rounding never
    differs.
    """
    zc = np.float32(cube_min_z)
    if float(zc) != float(cube_min_z):
        raise ValueError("cube_min_z is not a float32 DTM value")
    z32 = (np.asarray(Z, np.float64) - float(cube_min_z)).astype(np.float32) + zc
    ci = np.floor(np.asarray(x, np.float64) + HALF_BOX).astype(np.int64)
    ri = np.floor(np.asarray(y, np.float64) + HALF_BOX).astype(np.int64)
    n = floor.shape[0]
    if ci.size and (ci.min() < 0 or ci.max() >= n or ri.min() < 0 or ri.max() >= n):
        raise ValueError("points outside the 26 m gridcut box")
    return z32.astype(np.float64) < floor[ri, ci]


def build_trap_static(lt: str, hdr: DtmHeader | None = None) -> TrapStatic:
    """Compute one trap's record from the DTM (needs the mount)."""
    _check_config()
    o = trap_origins().loc[lt]
    E, N = float(o["lt_easting"]), float(o["lt_northing"])
    cube_min_index = float(o["cube_min_z_world"])
    hdr = hdr or read_dtm_header(dtm_path())
    c25, c32 = cubes_crs(), hdr.crs

    def to_dtm(dx: np.ndarray | float, dy: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        return transform_xy(E + np.atleast_1d(np.asarray(dx, np.float64)),
                            N + np.atleast_1d(np.asarray(dy, np.float64)), c25, c32)

    xs, ys = to_dtm([-WINDOW_HALF, WINDOW_HALF], [-WINDOW_HALF, WINDOW_HALF])
    col0 = max(0, int(np.floor((xs[0] - hdr.x_origin) / hdr.px)) - 2)
    col1 = min(hdr.width, int(np.floor((xs[1] - hdr.x_origin) / hdr.px)) + 3)
    row0 = max(0, int(np.floor((hdr.y_origin - ys[1]) / hdr.py)) - 2)
    row1 = min(hdr.height, int(np.floor((hdr.y_origin - ys[0]) / hdr.py)) + 3)
    vals = read_dtm_rows(hdr, row0, row1, col0, col1)
    win = WindowDTM(values=vals, x_origin=hdr.x_origin, y_origin=hdr.y_origin,
                    pixel_size_x=hdr.px, pixel_size_y=hdr.py, crs=hdr.crs, path=hdr.path,
                    row0=row0, col0=col0, full_shape=(hdr.height, hdr.width))

    # Every window corner the pipeline reprojects (cube box, sample contexts, footprint square),
    # in one pyproj call: transform_xy builds a Transformer per call (~10 ms each).
    starts = -HALF_BOX + FP_CELL * np.arange(N_FP)
    offs = [(-HALF_BOX, -HALF_BOX), (-SQUARE_HALF, -SQUARE_HALF)] + [
        (float(sx), float(sy)) for sy in starts for sx in starts]
    cx, cy = to_dtm([o[0] for o in offs], [o[1] for o in offs])
    corners = {o: (float(a), float(b)) for o, a, b in zip(offs, cx, cy)}

    def corner(dx: float, dy: float) -> tuple[float, float]:
        return corners[(float(dx), float(dy))]

    xt, yt = to_dtm(0.0, 0.0)
    z_ref = float(win.sample(xt, yt)[0])
    crs_shift = [float(xt[0]) - E, float(yt[0]) - N]       # cubes CRS -> DTM CRS at the trap
    # Same calls as validation/ecosense.py (cube_min_z, sample_ground_z) and ground_cut.py.
    cube_min = win.box_min(*corner(-HALF_BOX, -HALF_BOX), 2 * HALF_BOX, 2 * HALF_BOX)
    n_cells = int(round(2 * HALF_BOX / cut_cell_m()))
    cmax = win.cell_max(*corner(-HALF_BOX, -HALF_BOX), cut_cell_m(), n_cells)
    floor = cmax.astype(np.float64) + cut_floor_m()
    g_dtm = np.array([[win.box_min(*corner(-HALF_BOX + FP_CELL * ix, -HALF_BOX + FP_CELL * iy),
                                   CONTEXT, CONTEXT) for ix in range(N_FP)] for iy in range(N_FP)])
    g = footprint_ground(lt)
    # The pipeline builds the floor per sample (6 x 6 cells at the sample's own origin); the
    # global grid must hold every per-sample grid as a sub-block.
    nc, step = int(round(CONTEXT / cut_cell_m())), int(round(FP_CELL / cut_cell_m()))
    floor_dev = 0.0
    for iy in range(N_FP):
        for ix in range(N_FP):
            s = win.cell_max(*corner(-HALF_BOX + FP_CELL * ix, -HALF_BOX + FP_CELL * iy),
                             cut_cell_m(), nc)
            blk = cmax[iy * step:iy * step + nc, ix * step:ix * step + nc]
            floor_dev = max(floor_dev, float(np.nanmax(np.abs(s.astype(np.float64) - blk))))
    # Mean / min / max DTM per footprint over the 0.1 m probes of the 22 m square
    # (rows = +y).
    sq = win.probe_box(*corner(-SQUARE_HALF, -SQUARE_HALF), 2 * SQUARE_HALF, 2 * SQUARE_HALF)
    k = sq.shape[0] // N_FP
    if sq.shape != (N_FP * k, N_FP * k):
        raise ValueError(f"unexpected probe grid {sq.shape}")
    v = sq.astype(np.float64).reshape(N_FP, k, N_FP, k)
    fp_mean, fp_min, fp_max = (np.nanmean(v, axis=(1, 3)), np.nanmin(v, axis=(1, 3)),
                               np.nanmax(v, axis=(1, 3)))
    pc = (np.arange(sq.shape[0]) + 0.5) * (2 * SQUARE_HALF / sq.shape[0]) - SQUARE_HALF
    px_, py_ = np.meshgrid(pc, pc)
    disk = sq[px_ ** 2 + py_ ** 2 <= cylinder_radius() ** 2]
    relief = float(np.nanmax(disk) - np.nanmin(disk))
    nodes = -SQUARE_HALF + TERRAIN_STEP * np.arange(TERRAIN_N)
    gx, gy = np.meshgrid(nodes, nodes)
    terrain = win.sample(*to_dtm(gx.ravel(), gy.ravel())).reshape(gx.shape).astype(np.float64)

    apex = trap_apex()
    meta = {
        "version": STATIC_VERSION, "lt": lt, "easting": E, "northing": N, "z_ref": z_ref,
        "cube_min_z": cube_min_index, "relief_disk_m": relief,
        "cubes_crs": c25, "crs_shift_m": crs_shift, "cylinder_radius_m": cylinder_radius(),
        "cut_floor_m": cut_floor_m(), "cut_cell_m": cut_cell_m(),
        "window": {"row0": row0, "col0": col0, "nrows": int(vals.shape[0]),
                   "ncols": int(vals.shape[1]), "x_origin": hdr.x_origin,
                   "y_origin": hdr.y_origin, "pixel_size_x": hdr.px, "pixel_size_y": hdr.py,
                   "crs": hdr.crs, "raster_shape": [hdr.height, hdr.width],
                   "local_half_extent_m": WINDOW_HALF},
        "terrain_grid": {"x0": -SQUARE_HALF, "y0": -SQUARE_HALF, "nx": TERRAIN_N,
                         "ny": TERRAIN_N, "cell": TERRAIN_STEP},
        "checks": {
            "z_ref_minus_trap_apex": (z_ref - apex[lt]) if lt in apex else None,
            "cube_min_z_dtm_minus_index": cube_min - cube_min_index,
            "g_index_minus_dtm_max_abs": float(np.max(np.abs(g - g_dtm))),
            "floor_per_sample_minus_global_max_abs": floor_dev,
            "nan_in_window": int(np.isnan(vals).sum()),
            "nan_in_square": int(np.isnan(sq).sum()),
            "nan_in_floor": int(np.isnan(cmax).sum()),
        },
        "inputs": {"dtm": hdr.path, "dtm_bytes": os.stat(hdr.path).st_size,
                   "dtm_mtime": time.strftime("%Y-%m-%dT%H:%M:%S",
                                              time.localtime(os.stat(hdr.path).st_mtime)),
                   "cubes_index": str(CUBES_INDEX.relative_to(REPO)),
                   "samples_index": str(SAMPLES_INDEX.relative_to(REPO)),
                   "config": str(ECO_CFG.relative_to(REPO))},
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    return TrapStatic(lt=lt, easting=E, northing=N, z_ref=z_ref, cube_min_z=cube_min_index,
                      g=g, floor=floor, fp_mean=fp_mean, fp_min=fp_min, fp_max=fp_max,
                      terrain=terrain, relief_disk=relief, window=win, meta=meta)


# --------------------------------------------------------------------------- #
# Cache files                                                                 #
# --------------------------------------------------------------------------- #
def static_dir(cache_root: str | Path) -> Path:
    return Path(cache_root) / "static" / "ecosense"


def static_paths(lt: str, cache_root: str | Path) -> tuple[Path, Path]:
    d = static_dir(cache_root)
    return d / f"{lt}.npz", d / f"{lt}.json"


def save_trap_static(st: TrapStatic, cache_root: str | Path) -> tuple[Path, Path]:
    """Write NPZ then JSON, each through a temporary file and ``os.replace``."""
    npz_path, json_path = static_paths(st.lt, cache_root)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    np.savez(buf, g=st.g, floor=st.floor, fp_mean=st.fp_mean, fp_min=st.fp_min,
             fp_max=st.fp_max, terrain=st.terrain, dtm_window=st.window.values)
    data = buf.getvalue()
    meta = dict(st.meta, npz_sha256=hashlib.sha256(data).hexdigest())
    tag = f".part-{os.getpid()}"
    tmp = npz_path.with_name(npz_path.name + tag)
    tmp.write_bytes(data)
    os.replace(tmp, npz_path)
    tmp = json_path.with_name(json_path.name + tag)
    tmp.write_text(json.dumps(meta, indent=1))
    os.replace(tmp, json_path)
    st.meta = meta
    return npz_path, json_path


def _from_files(npz_path: Path, meta: dict) -> TrapStatic:
    data = npz_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != meta.get("npz_sha256"):
        raise ValueError(f"{npz_path}: does not match its JSON (sha256)")
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    w = meta["window"]
    win = WindowDTM(values=a["dtm_window"], x_origin=w["x_origin"], y_origin=w["y_origin"],
                    pixel_size_x=w["pixel_size_x"], pixel_size_y=w["pixel_size_y"],
                    crs=w["crs"], path=meta["inputs"]["dtm"], row0=w["row0"], col0=w["col0"],
                    full_shape=tuple(w["raster_shape"]))
    return TrapStatic(lt=meta["lt"], easting=meta["easting"], northing=meta["northing"],
                      z_ref=meta["z_ref"], cube_min_z=meta["cube_min_z"], g=a["g"],
                      floor=a["floor"], fp_mean=a["fp_mean"], fp_min=a["fp_min"],
                      fp_max=a["fp_max"], terrain=a["terrain"], relief_disk=meta["relief_disk_m"],
                      window=win, meta=meta)


def load_trap_static(lt: str, cache_root: str | Path, *, build: bool = True) -> TrapStatic:
    """The trap's cached record; built (and cached) on first use if the DTM is readable."""
    npz_path, json_path = static_paths(lt, cache_root)
    problem = "missing"
    if json_path.is_file() and npz_path.is_file():
        try:
            meta = json.loads(json_path.read_text())
            if meta.get("version") == STATIC_VERSION:
                return _from_files(npz_path, meta)
            problem = f"version {meta.get('version')} != {STATIC_VERSION}"
        except (OSError, ValueError, KeyError) as e:
            problem = f"unreadable ({e})"
    if not build:
        raise StaticCacheError(f"ECOSENSE trap cache {json_path} is {problem}")
    try:
        hdr = read_dtm_header(dtm_path())
    except OSError as e:
        raise StaticCacheError(
            f"ECOSENSE trap cache {json_path} is {problem} and the DTM {dtm_path()} cannot be "
            f"read ({e.__class__.__name__}: {e}). The DTM is configs/ecosense.yaml dtm.path; with it "
            f"readable, lai_viewer.ecosense_static.build_all(<cache>) builds all trap caches.") from e
    st = build_trap_static(lt, hdr)
    save_trap_static(st, cache_root)
    return st


def build_all(cache_root: str | Path, *, force: bool = False, progress=None) -> dict[str, Path]:
    """Build the caches of all 24 traps at once (one DTM header read). Returns lt -> JSON path."""
    lts = list(trap_origins().index)
    out: dict[str, Path] = {}
    hdr = None
    for i, lt in enumerate(lts):
        if progress:
            progress(i / len(lts), f"static geometry {lt}")
        npz_path, json_path = static_paths(lt, cache_root)
        if not force:
            try:
                load_trap_static(lt, cache_root, build=False)
                out[lt] = json_path
                continue
            except StaticCacheError:
                pass
        if hdr is None:
            try:
                hdr = read_dtm_header(dtm_path())
            except OSError as e:
                raise StaticCacheError(f"DTM {dtm_path()} cannot be read ({e})") from e
        save_trap_static(build_trap_static(lt, hdr), cache_root)
        out[lt] = json_path
    if progress:
        progress(1.0, "static geometry done")
    return out
