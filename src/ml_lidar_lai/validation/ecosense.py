"""Turn raw L2 LiDAR cubes (LAZ or LAS) (18 x 18 x 50 m around each litter trap) into
per-sample NPZ files compatible with :class:`LAISampleDataset`.

Conventions
-----------
* The cube directory layout is::

      <cubes_root>/clipped_cubes_YYYY_MM_DD/<LT>_cube.laz

  The file name follows ``ecosense.cube_filename_template`` (:func:`cube_template`, :func:`cube_path`); laspy reads LAZ (with the
  ``lazrs`` backend) and LAS alike, and the lossless LAZ compression gives the same points as the LAS file.

* Each cube is shifted into a litter-trap-local frame:
    ``x' = x_world - LT_easting``,
    ``y' = y_world - LT_northing``,
    ``z' = z_world - z_min(cube)``        (z >= 0 for every retained point).

* The xy grid uses the same geometry as synthetic samples
  (``context_size_xy``, ``prediction_size_xy``, ``stride_xy``,
  ``max_height_m``). For an 18 m cube with context=6, prediction=2,
  stride=2 the grid yields 7x7 = 49 prediction footprints centered at
  ``xy in {-6, -4, -2, 0, +2, +4, +6}``. The evaluation aggregates only the
  subset whose 2 x 2 m square is touched by the litter-trap crown buffer (see
  :func:`buffer_required_cells`); the larger cube guarantees full context for
  every touched footprint.

* No ground truth is available; ``profile_partial_lai`` and ``total_lai``
  are written as zeros so existing dataloaders can read the files.

* The per-cube full point cloud (after the LT-local shift) is also stored
  under ``<out_root>/cubes/<LT>_<DATE>.npz`` for the cube-visualization
  stage.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from ..utils.io import ensure_dir
from ..utils.logging_utils import get_logger

_log = get_logger(__name__)

_DATE_RE = re.compile(r"clipped_cubes_(\d{4})_(\d{2})_(\d{2})$")
#: File name of one cube in its date folder when the config names none (``ecosense.cube_filename_template``).
CUBE_FILENAME_TEMPLATE = "{lt}_cube.laz"


def cube_template(cfg: dict) -> str:
    """``ecosense.cube_filename_template`` of a config, else :data:`CUBE_FILENAME_TEMPLATE`."""
    return str((cfg.get("ecosense") or {}).get("cube_filename_template") or CUBE_FILENAME_TEMPLATE)


def cube_path(cfg: dict, lt: str, date: str) -> Path:
    """Cube file of position ``lt`` on ``date`` (``YYYY-MM-DD``):
    ``<ecosense.cubes_root>/clipped_cubes_YYYY_MM_DD/<cube_filename_template>``."""
    return (Path(cfg["ecosense"]["cubes_root"]) / f"clipped_cubes_{date.replace('-', '_')}"
            / cube_template(cfg).format(lt=lt))


def _fmt_m(value: float) -> str:
    """Compact meter formatting for directory names (18.0 -> '18', 10.5 -> '10p5')."""
    return ("%g" % float(value)).replace(".", "p")


# --------------------------------------------------------------------------- #
# Litter-trap coordinates                                                     #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class LTCoord:
    name: str            # e.g. "LT11"
    easting: float       # in cubes_crs (default EPSG:25832)
    northing: float


def load_lt_coordinates(
    csv_path: str | Path,
    *,
    src_crs: str = "EPSG:4326",
    dst_crs: str = "EPSG:25832",
    name_col: str = "Name",
    lon_col: str = "Longitude",
    lat_col: str = "Latitude",
) -> dict[str, LTCoord]:
    """Read the LT center coordinates and reproject to ``dst_crs``.

    The CSV holds WGS84 lon/lat by default (``src_crs``). ``dst_crs`` is the
    frame the cube points are taken to be in (``ecosense.cubes_crs``, EPSG:25832,
    ETRS89 / UTM 32N); the LAS headers of the cubes declare EPSG:32632 (WGS 84 /
    UTM 32N). pyproj's default transformation takes the two datums as identical,
    so the two projections of a trap differ by about 0.1 mm at the site. pyproj
    is used for the transform.
    """
    df = pd.read_csv(csv_path)
    missing = {name_col, lon_col, lat_col} - set(df.columns)
    if missing:
        raise ValueError(
            f"{csv_path}: missing required columns {sorted(missing)} "
            f"(have: {list(df.columns)})"
        )
    if src_crs == dst_crs:
        eastings = df[lon_col].astype(float).values
        northings = df[lat_col].astype(float).values
    else:
        try:
            from pyproj import Transformer
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "pyproj is required to reproject LT coordinates. "
                "Install it via `conda install -c conda-forge pyproj` or "
                "`pip install pyproj`."
            ) from e
        tr = Transformer.from_crs(src_crs, dst_crs, always_xy=True)
        eastings, northings = tr.transform(
            df[lon_col].astype(float).values,
            df[lat_col].astype(float).values,
        )
    out: dict[str, LTCoord] = {}
    for name, e, n in zip(df[name_col].astype(str).values, eastings, northings):
        out[str(name).strip()] = LTCoord(str(name).strip(), float(e), float(n))
    _log.info("loaded %d LT coordinates from %s (reprojected %s -> %s)",
              len(out), csv_path, src_crs, dst_crs)
    return out


# --------------------------------------------------------------------------- #
# Cube discovery                                                              #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class CubeFile:
    lt: str                  # "LT11"
    date: str                # "2024-09-20"
    path: Path
    date_dir: Path


def _parse_date_from_dir(name: str) -> Optional[str]:
    m = _DATE_RE.match(name)
    if not m:
        return None
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"


def discover_cubes(
    cubes_root: str | Path,
    *,
    litter_traps: Iterable[str],
    date_start: Optional[str] = None,
    date_end: Optional[str] = None,
    cube_filename_template: str = CUBE_FILENAME_TEMPLATE,
) -> list[CubeFile]:
    """Walk ``cubes_root`` and return the requested (LT, date) cube files.

    Date filters are inclusive ``YYYY-MM-DD`` strings; either may be ``None``.
    Missing files are reported via the logger but do not raise.
    """
    cubes_root = Path(cubes_root)
    if not cubes_root.is_dir():
        raise FileNotFoundError(f"cubes_root not found: {cubes_root}")

    lts = list(dict.fromkeys(str(s).strip() for s in litter_traps))
    if not lts:
        raise ValueError("litter_traps must be non-empty")

    out: list[CubeFile] = []
    missing: list[str] = []
    for date_dir in sorted(cubes_root.iterdir()):
        if not date_dir.is_dir():
            continue
        date = _parse_date_from_dir(date_dir.name)
        if date is None:
            continue
        if date_start is not None and date < date_start:
            continue
        if date_end is not None and date > date_end:
            continue
        for lt in lts:
            f = date_dir / cube_filename_template.format(lt=lt)
            if f.is_file():
                out.append(CubeFile(lt=lt, date=date, path=f, date_dir=date_dir))
            else:
                missing.append(f"{date}/{lt}: {f.name} not found")

    if missing:
        _log.warning("%d expected cube file(s) missing — first 5: %s",
                     len(missing), missing[:5])
    _log.info("discovered %d cube file(s) under %s for %d LT(s) and %d date(s)",
              len(out), cubes_root,
              len({c.lt for c in out}), len({c.date for c in out}))
    return out


# --------------------------------------------------------------------------- #
# Sample geometry & extraction                                                #
# --------------------------------------------------------------------------- #

@dataclass
class EcoSampleSpec:
    cube_extent_m: float = 10.0
    context_size_xy: int = 6
    prediction_size_xy: int = 2
    prediction_size_z: int = 2
    stride_xy: int = 2
    max_height_m: int = 50
    min_points_per_sample: int = 100
    store_number_of_returns: bool = True
    store_return_number: bool = True
    # 'cube' -> z = 0 at the cube's lowest LiDAR return.
    # 'dtm'  -> z = 0 at the lowest DTM elevation inside each sample's own
    #           context window, and the column is truncated at
    #           ``max_height_m`` above that. See docs/WORKFLOW.md §13.2.
    ground_reference: str = "cube"

    def __post_init__(self) -> None:
        for f in ("context_size_xy", "prediction_size_xy",
                  "prediction_size_z", "stride_xy", "max_height_m"):
            v = getattr(self, f)
            if int(v) <= 0 or int(v) != v:
                raise ValueError(f"{f} must be a positive int (got {v!r})")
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
        if self.cube_extent_m < self.context_size_xy:
            raise ValueError(
                f"cube_extent_m ({self.cube_extent_m}) must be >= context_size_xy "
                f"({self.context_size_xy})"
            )
        if str(self.ground_reference).lower() not in ("cube", "dtm"):
            raise ValueError(
                f"ground_reference must be 'cube' or 'dtm' (got "
                f"{self.ground_reference!r})"
            )

    @property
    def n_z(self) -> int:
        return int(self.max_height_m) // int(self.prediction_size_z)

    def output_subdir_name(self) -> str:
        # The cube extent is part of the name: footprints from a 10 m cube and
        # an 18 m cube use the same ``c<ix>_<iy>`` filenames but different xy
        # positions (the LT-centered grid is offset between extents), so the two
        # must never share a directory or a resume run would reuse stale,
        # mis-positioned samples.
        #
        # ``ground_reference`` is part of the name for the same reason: the
        # per-sample DTM frame and the per-cube frame produce identically named
        # samples with completely different z, and must never share a folder.
        name = (
            f"samples_ext{_fmt_m(self.cube_extent_m)}m"
            f"_cont{int(self.context_size_xy)}m"
            f"_pred{int(self.prediction_size_xy)}m"
            f"_stride{int(self.stride_xy)}m"
            f"_height{int(self.max_height_m)}m"
        )
        if str(self.ground_reference).lower() == "dtm":
            name += "_dtmz"
        return name


def spec_kwargs_from_cfg(cfg: dict) -> dict:
    """Build :class:`EcoSampleSpec` kwargs from a config.

    Single source of truth for the sample geometry, so every stage
    (make-samples, cut-ground, plot-cubes, evaluate, diagnostics) resolves the
    same ``output_subdir_name()`` — a mismatch here silently points a stage at
    the wrong folder.
    """
    sm = cfg["samples"]
    eco = cfg.get("ecosense") or {}
    return dict(
        cube_extent_m=float(eco.get("cube_extent_m", 26.0)),
        context_size_xy=int(sm["context_size_xy"]),
        prediction_size_xy=int(sm["prediction_size_xy"]),
        prediction_size_z=int(sm["prediction_size_z"]),
        stride_xy=int(sm["stride_xy"]),
        max_height_m=int(sm["max_height_m"]),
        min_points_per_sample=int(sm.get("min_points_per_sample", 100)),
        store_number_of_returns=bool(eco.get("store_number_of_returns", True)),
        store_return_number=bool(eco.get("store_return_number", True)),
        ground_reference=str(sm.get("ground_reference", "cube")),
    )


def spec_from_cfg(cfg: dict) -> "EcoSampleSpec":
    """The :class:`EcoSampleSpec` a config describes."""
    return EcoSampleSpec(**spec_kwargs_from_cfg(cfg))


def samples_subdir_from_cfg(cfg: dict) -> str:
    """Name of the (uncut) samples folder a config describes."""
    return (cfg["samples"].get("output_subdir")
            or spec_from_cfg(cfg).output_subdir_name())


def _read_las_cube(
    path: Path, *, want_n_returns: bool, want_return_number: bool
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return ``(xyz, nor_dict)`` for one LAZ or LAS cube.

    ``nor_dict`` contains ``number_of_returns`` and/or ``return_number``
    arrays when the LAS provides them and the corresponding flag is True.
    """
    import laspy
    las = laspy.read(str(path))
    xyz = np.column_stack([
        np.asarray(las.x, dtype=np.float64),
        np.asarray(las.y, dtype=np.float64),
        np.asarray(las.z, dtype=np.float64),
    ])
    nor: dict[str, np.ndarray] = {}
    dims = set(las.point_format.dimension_names)
    if want_n_returns:
        if "number_of_returns" in dims:
            nor["number_of_returns"] = np.asarray(
                las.number_of_returns, dtype=np.uint8,
            )
    if want_return_number:
        if "return_number" in dims:
            nor["return_number"] = np.asarray(las.return_number, dtype=np.uint8)
    return xyz, nor


def _clip_to_cube_box(
    xyz_world: np.ndarray, lt: LTCoord, *, cube_extent_m: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Restrict to the cube's xy box and center xy on the litter trap.

    Returns ``(xy_local, z_world, keep)`` — z is left in WORLD elevation so the
    caller can choose the vertical reference. ``keep`` is the per-point mask
    into the input, so companion arrays (return number, ...) stay aligned.

    Points outside the (-cube_extent/2, +cube_extent/2) xy box are dropped
    (the cubes are pre-clipped, but a small tolerance margin is applied).
    """
    half = float(cube_extent_m) * 0.5 + 1e-3
    x = xyz_world[:, 0] - lt.easting
    y = xyz_world[:, 1] - lt.northing
    keep = (x >= -half) & (x <= half) & (y >= -half) & (y <= half)
    xy = np.column_stack([x[keep], y[keep]])
    return xy, xyz_world[keep, 2], keep


def _shift_to_local_frame(
    xyz_world: np.ndarray, lt: LTCoord, *, cube_extent_m: float
) -> tuple[np.ndarray, float]:
    """Per-cube frame: xy centered on the LT, z = 0 at the cube minimum.

    Returns ``(xyz_local, cube_min_z)``. Used when
    ``EcoSampleSpec.ground_reference == 'cube'``.
    """
    xy, z_world, _ = _clip_to_cube_box(xyz_world, lt, cube_extent_m=cube_extent_m)
    if z_world.size == 0:
        return np.empty((0, 3), dtype=np.float32), float("nan")
    z_min = float(z_world.min())
    return (np.column_stack([xy[:, 0], xy[:, 1], z_world - z_min])
            .astype(np.float32), z_min)


def _grid_starts(cube_extent_m: float, context: int, stride: int) -> list[float]:
    """xy starts (corner of context window) inside the cube box."""
    half = float(cube_extent_m) * 0.5
    starts: list[float] = []
    s = -half
    while s + context <= half + 1e-6:
        starts.append(round(s, 6))
        s += stride
    return starts


# --------------------------------------------------------------------------- #
# Buffer-based footprint selection                                            #
# --------------------------------------------------------------------------- #
#
# The litter trap is treated as the center of a circular crown projection of
# radius ``buffer_radius_m`` (the LT represents an ~10 m diameter crown at
# ~30 m height -> ~10 deg half-angle in the hemispherical photos; see
# https://bg.copernicus.org/articles/23/1949/2026/bg-23-1949-2026.html). The
# per-(LT, date) model LAI is the mean over every 2 x 2 m prediction footprint
# whose square intersects that disk. This needs a larger LAS cube (18 m) so
# that the context window of every
# touched footprint is fully populated.

def footprint_centers(spec: EcoSampleSpec) -> list[float]:
    """Per-axis prediction-footprint center offsets from the LT center (m).

    The LT sits at local ``(0, 0)``; a context window starting at ``s`` carries
    a centered prediction footprint whose center is ``s + context_size_xy / 2``.
    """
    half_ctx = float(spec.context_size_xy) / 2.0
    return [round(s + half_ctx, 6)
            for s in _grid_starts(spec.cube_extent_m, spec.context_size_xy,
                                  spec.stride_xy)]


def _square_touches_disk(cx: float, cy: float, half_pred: float,
                         radius: float) -> bool:
    """True if the axis-aligned 2*half_pred square centered at ``(cx, cy)``
    intersects (touches) the disk of ``radius`` centered at the origin."""
    dx = max(0.0, abs(cx) - half_pred)
    dy = max(0.0, abs(cy) - half_pred)
    return (dx * dx + dy * dy) <= radius * radius + 1e-9


def buffer_required_cells(
    spec: EcoSampleSpec, buffer_radius_m: float
) -> list[tuple[int, int]]:
    """``(ix, iy)`` grid cells whose footprint is touched by the buffer disk.

    The litter trap is centered in the cube. A footprint is *required* when its
    2 x 2 m square intersects the disk of radius ``buffer_radius_m`` around the
    LT. Raises :class:`ValueError` when the buffer reaches a footprint that the
    configured ``cube_extent_m`` cannot provide full context for (i.e. the cube
    is too small for the requested buffer radius).
    """
    r = float(buffer_radius_m)
    if r <= 0.0:
        raise ValueError(f"buffer_radius_m must be > 0 (got {r!r})")
    centers = footprint_centers(spec)
    if not centers:
        raise ValueError(
            "no prediction footprints fit in the cube — check cube_extent_m "
            "vs context_size_xy"
        )
    half_pred = float(spec.prediction_size_xy) / 2.0
    max_center = max(centers)
    index_of = {round(c, 6): i for i, c in enumerate(centers)}

    # Enumerate the *ideal* lattice of footprint centers (same stride, centered
    # on the LT) out to the largest offset a touched square can reach, so a
    # buffer that spills past the available grid is detected rather than
    # silently truncated.
    reach = r + half_pred
    stride = float(spec.stride_xy)
    k_max = int(reach // stride) + 1
    lattice = [round(k * stride, 6) for k in range(-k_max, k_max + 1)]

    required: list[tuple[int, int]] = []
    out_of_cube: list[tuple[float, float]] = []
    for cy in lattice:
        for cx in lattice:
            if not _square_touches_disk(cx, cy, half_pred, r):
                continue
            if abs(cx) > max_center + 1e-6 or abs(cy) > max_center + 1e-6:
                out_of_cube.append((cx, cy))
                continue
            ix = index_of.get(round(cx, 6))
            iy = index_of.get(round(cy, 6))
            if ix is None or iy is None:  # off-lattice; should not happen
                out_of_cube.append((cx, cy))
                continue
            required.append((ix, iy))
    if out_of_cube:
        needed = reach * 2.0
        raise ValueError(
            f"buffer_radius_m={r:g} m reaches {len(out_of_cube)} footprint(s) "
            f"outside the available context grid (cube_extent_m="
            f"{spec.cube_extent_m:g} m, footprint centers span "
            f"+/-{max_center:g} m). A buffer of {r:g} m needs cube_extent_m >= "
            f"{needed:g} m. Increase ecosense.cube_extent_m (and use cubes "
            f"clipped to that extent) or reduce eval.buffer_radius_m."
        )
    return sorted(set(required))


def select_buffer_samples(
    sample_files: Iterable[str],
    *,
    spec: EcoSampleSpec,
    buffer_radius_m: float,
) -> list[str]:
    """Restrict ``sample_files`` to the footprints touched by the buffer disk.

    Groups the files by ``(LT, date)`` cube, keeps only the footprints in
    :func:`buffer_required_cells`, and raises :class:`ValueError` if any
    required footprint is missing for a cube (no prediction was produced —
    e.g. the footprint had fewer than ``min_points_per_sample`` points or the
    cube is incomplete). This enforces that the full spatial context the buffer
    needs is actually available before any LAI is computed.
    """
    required = buffer_required_cells(spec, buffer_radius_m)
    required_set = set(required)

    by_cube: dict[str, dict[tuple[int, int], str]] = {}
    for f in sample_files:
        stem = Path(f).stem  # "<LT>_<date>__c<ix>_<iy>"
        try:
            stand_id, cc = stem.split("__c", 1)
            ix_s, iy_s = cc.split("_", 1)
            cell = (int(ix_s), int(iy_s))
        except ValueError:
            continue
        by_cube.setdefault(stand_id, {})[cell] = f

    selected: list[str] = []
    missing: list[str] = []
    for stand_id, cells in by_cube.items():
        for cell in required:
            f = cells.get(cell)
            if f is None:
                missing.append(f"{stand_id} c{cell[0]:03d}_{cell[1]:03d}")
            else:
                selected.append(f)

    if missing:
        preview = ", ".join(missing[:10])
        more = "" if len(missing) <= 10 else f" (+{len(missing) - 10} more)"
        raise ValueError(
            f"{len(missing)} buffer-required footprint(s) have no prediction — "
            f"the necessary spatial context is incomplete for these cubes, so "
            f"no LAI is computed. Missing: {preview}{more}. This usually means a "
            f"touched footprint had fewer than min_points_per_sample points or "
            f"the LAS cube does not cover the full {spec.cube_extent_m:g} m "
            f"extent. Re-clip the cubes to the full extent (or relax "
            f"min_points_per_sample) before evaluating."
        )
    _log.info(
        "buffer selection: radius=%.3f m -> %d footprint(s) per cube, "
        "%d sample file(s) over %d cube(s)",
        float(buffer_radius_m), len(required), len(selected), len(by_cube),
    )
    return sorted(selected)


def make_samples_for_cube(
    *,
    cube: CubeFile,
    lt_coord: LTCoord,
    spec: EcoSampleSpec,
    out_samples_dir: Path,
    out_cubes_dir: Path,
    resume: bool = True,
    dtm: "object | None" = None,
    cubes_crs: Optional[str] = None,
    dtm_crs: Optional[str] = None,
) -> tuple[list[dict], Optional[dict]]:
    """Read one LAS cube and write every grid sample NPZ file to disk.

    Returns ``(records, cube_meta)``. Returns ``([], None)`` if the cube
    is empty after the local-frame clip.

    With ``spec.ground_reference == 'dtm'`` a :class:`~.dtm.DTM` must be
    supplied: every sample then gets its OWN vertical origin \u2014 the lowest DTM
    elevation inside that sample's context window \u2014 and its column is
    truncated to ``[0, max_height_m]`` above that origin. This keeps a sloped
    cube from pushing whole samples' canopies into the wrong z bins, which a
    single per-cube origin does once the relief inside a cube reaches several
    meters (9.3 m at LT14).
    """
    stand_id = f"{cube.lt}_{cube.date}"
    use_dtm = str(spec.ground_reference).lower() == "dtm"
    if use_dtm and dtm is None:
        raise ValueError(
            f"[{stand_id}] ground_reference='dtm' needs a DTM \u2014 pass one via "
            f"`dtm=` (configured under the top-level `dtm:` block)"
        )
    cube_npz = out_cubes_dir / f"{stand_id}.npz"
    sample_files = sorted(out_samples_dir.glob(f"{stand_id}__c*.npz"))
    expected_n = len(_grid_starts(spec.cube_extent_m, spec.context_size_xy,
                                  spec.stride_xy)) ** 2
    if resume and cube_npz.exists() and len(sample_files) == expected_n:
        # Reconstruct lightweight records from disk.
        records = [
            _record_from_npz(stand_id, p, cube.lt, cube.date) for p in sample_files
        ]
        meta = _cube_meta_from_npz(cube_npz)
        return records, meta

    ensure_dir(out_samples_dir)
    ensure_dir(out_cubes_dir)

    xyz_world, nor = _read_las_cube(
        cube.path,
        want_n_returns=bool(spec.store_number_of_returns),
        want_return_number=bool(spec.store_return_number),
    )
    if xyz_world.shape[0] == 0:
        _log.warning("[%s] empty LAS cube", stand_id)
        return [], None

    xy_local, z_world, in_box = _clip_to_cube_box(
        xyz_world, lt_coord, cube_extent_m=spec.cube_extent_m,
    )
    if z_world.size == 0:
        _log.warning("[%s] no points within \u00b1%.2f m of LT center", stand_id, spec.cube_extent_m / 2)
        return [], None
    nor_local: dict[str, np.ndarray] = {k: v[in_box] for k, v in nor.items()}

    def _to_dtm_xy(x: float, y: float) -> tuple[float, float]:
        """Cube-CRS -> DTM-CRS box origin (identity when the two agree)."""
        if not cubes_crs or not dtm_crs:
            return x, y
        from .dtm import transform_xy
        xo, yo = transform_xy(np.array([x]), np.array([y]), cubes_crs, dtm_crs)
        return float(xo[0]), float(yo[0])

    if use_dtm:
        # Cube-level origin, used only for the diagnostic cube dump: the
        # lowest DTM elevation anywhere in the cube's xy footprint.
        half = float(spec.cube_extent_m) * 0.5
        cube_min_z = dtm.box_min(
            *_to_dtm_xy(lt_coord.easting - half, lt_coord.northing - half),
            spec.cube_extent_m, spec.cube_extent_m,
        )
        if not np.isfinite(cube_min_z):
            raise ValueError(
                f"[{stand_id}] the DTM has no valid elevation anywhere in this "
                f"cube's {spec.cube_extent_m:g} m footprint \u2014 wrong raster or "
                f"wrong CRS?"
            )
    else:
        cube_min_z = float(z_world.min())
    xyz_local = np.column_stack(
        [xy_local[:, 0], xy_local[:, 1], z_world - cube_min_z]
    ).astype(np.float32)

    # ----- per-cube full PC dump (used by the cube-visualization stage) ----
    cube_payload = dict(
        points_xyz=xyz_local.astype(np.float32),
        lt=np.array(cube.lt),
        date=np.array(cube.date),
        lt_easting=np.float64(lt_coord.easting),
        lt_northing=np.float64(lt_coord.northing),
        cube_min_z=np.float64(cube_min_z),
        cube_extent_m=np.float32(spec.cube_extent_m),
        max_height_m=np.int64(spec.max_height_m),
        ground_cut_m=np.float32(0.0),
        ground_reference=np.array(str(spec.ground_reference).lower()),
    )
    if "number_of_returns" in nor_local:
        cube_payload["points_n_returns"] = nor_local["number_of_returns"].astype(np.uint8)
    if "return_number" in nor_local:
        cube_payload["points_return_number"] = nor_local["return_number"].astype(np.uint8)
    np.savez_compressed(cube_npz, **cube_payload)

    # ----- per-sample NPZ files --------------------------------------------
    starts = _grid_starts(spec.cube_extent_m, spec.context_size_xy, spec.stride_xy)
    cxy = float(spec.context_size_xy)
    pxy = float(spec.prediction_size_xy)
    pad_xy = (cxy - pxy) / 2.0
    max_h = float(spec.max_height_m)
    n_z_out = spec.n_z
    profile_zero = np.zeros(n_z_out, dtype=np.float32)

    records: list[dict] = []
    for jy, sy in enumerate(starts):
        for ix, sx in enumerate(starts):
            sample_id = f"{stand_id}__c{ix:03d}_{jy:03d}"
            out_path = out_samples_dir / f"{sample_id}.npz"
            if resume and out_path.exists():
                records.append(_record_from_npz(stand_id, out_path,
                                                cube.lt, cube.date))
                continue

            x = xyz_local[:, 0]; y = xyz_local[:, 1]
            in_ctx = (x >= sx) & (x < sx + cxy) & (y >= sy) & (y < sy + cxy)
            xyz_s = xyz_local[in_ctx]
            nor_s: dict[str, np.ndarray] = {
                key: arr[in_ctx] for key, arr in nor_local.items()
            }

            if use_dtm:
                # This sample's own vertical origin: the lowest DTM elevation
                # inside its context window. Everything below it (there is no
                # ground beneath the ground) and everything above
                # origin + max_height_m is dropped, so each sample carries a
                # clean [0, max_height_m] column over its own terrain.
                sample_ground_z = dtm.box_min(
                    *_to_dtm_xy(lt_coord.easting + sx, lt_coord.northing + sy),
                    cxy, cxy,
                )
                if not np.isfinite(sample_ground_z):
                    raise ValueError(
                        f"[{sample_id}] the DTM has no valid elevation in this "
                        f"sample's {cxy:g} x {cxy:g} m context window"
                    )
                z_s = xyz_s[:, 2] + cube_min_z - sample_ground_z
                in_z = (z_s >= 0.0) & (z_s <= max_h)
                xyz_s = np.column_stack(
                    [xyz_s[in_z, 0], xyz_s[in_z, 1], z_s[in_z]]
                ).astype(np.float32)
                nor_s = {key: arr[in_z] for key, arr in nor_s.items()}
            else:
                sample_ground_z = cube_min_z

            n_pts = int(xyz_s.shape[0])
            if n_pts < spec.min_points_per_sample:
                _log.debug(
                    "[%s] sample (%d,%d) skipped (n_points=%d < min=%d)",
                    stand_id, ix, jy, n_pts, spec.min_points_per_sample,
                )
                continue

            ctx_origin = np.array([sx, sy, 0.0], dtype=np.float32)
            ctx_size = np.array([cxy, cxy, max_h], dtype=np.float32)
            pred_origin = np.array([sx + pad_xy, sy + pad_xy, 0.0], dtype=np.float32)
            pred_size = np.array([pxy, pxy, max_h], dtype=np.float32)

            payload: dict[str, np.ndarray] = {
                "points_xyz": xyz_s.astype(np.float32),
                "context_origin_world": ctx_origin,
                "context_size_m": ctx_size,
                "prediction_origin_world": pred_origin,
                "prediction_size_m": pred_size,
                "profile_partial_lai": profile_zero,
                "total_lai": np.float32(0.0),
                "n_points": np.int64(n_pts),
                "canopy_top_bin": np.int64(-1),
                "max_height_m": np.int64(spec.max_height_m),
                "prediction_size_z_m": np.int64(spec.prediction_size_z),
                "stand_id": np.array(stand_id),
                "sample_id": np.array(sample_id),
                "augmentation": np.array("none"),
                # ecosense-specific bookkeeping
                "lt": np.array(cube.lt),
                "date": np.array(cube.date),
                "ix": np.int64(ix),
                "iy": np.int64(jy),
                "ground_cut_m": np.float32(0.0),
                "cube_min_z_world": np.float64(cube_min_z),
                # World anchor of this sample's local frame. With
                # ground_reference='dtm' this is the sample's own DTM minimum
                # and differs from cube_min_z_world; with 'cube' the two are
                # identical. Stored on every sample so downstream stages can
                # reconstruct world coordinates without re-reading the cube or
                # the coordinates CSV.
                "sample_ground_z_world": np.float64(sample_ground_z),
                "lt_easting": np.float64(lt_coord.easting),
                "lt_northing": np.float64(lt_coord.northing),
                "ground_reference": np.array(str(spec.ground_reference).lower()),
            }
            if "number_of_returns" in nor_s:
                payload["points_n_returns"] = nor_s["number_of_returns"].astype(np.uint8)
            if "return_number" in nor_s:
                payload["points_return_number"] = nor_s["return_number"].astype(np.uint8)
            np.savez_compressed(out_path, **payload)
            records.append({
                "stand_id": stand_id,
                "sample_id": sample_id,
                "lt": cube.lt,
                "date": cube.date,
                "ix": ix,
                "iy": jy,
                "path": str(out_path),
                "n_points": n_pts,
                "ground_cut_m": 0.0,
                "sample_ground_z_world": float(sample_ground_z),
            })
    cube_meta = {
        "stand_id": stand_id,
        "lt": cube.lt,
        "date": cube.date,
        "lt_easting": float(lt_coord.easting),
        "lt_northing": float(lt_coord.northing),
        "cube_min_z_world": float(cube_min_z),
        "n_points_total": int(xyz_local.shape[0]),
        "cube_npz_path": str(cube_npz),
        "ground_cut_m": 0.0,
    }
    return records, cube_meta


def _record_from_npz(stand_id: str, npz_path: Path,
                     lt: str, date: str) -> dict:
    with np.load(npz_path, allow_pickle=False) as d:
        return {
            "stand_id": stand_id,
            "sample_id": str(d["sample_id"]),
            "lt": lt,
            "date": date,
            "ix": int(d["ix"]) if "ix" in d.files else -1,
            "iy": int(d["iy"]) if "iy" in d.files else -1,
            "path": str(npz_path),
            "n_points": int(d["n_points"]),
            "ground_cut_m": float(d["ground_cut_m"]) if "ground_cut_m" in d.files else 0.0,
            "sample_ground_z_world": (
                float(d["sample_ground_z_world"])
                if "sample_ground_z_world" in d.files
                else (float(d["cube_min_z_world"]) if "cube_min_z_world" in d.files
                      else float("nan"))
            ),
        }


def _cube_meta_from_npz(cube_npz: Path) -> dict:
    with np.load(cube_npz, allow_pickle=False) as d:
        return {
            "stand_id": f"{str(d['lt'])}_{str(d['date'])}",
            "lt": str(d["lt"]),
            "date": str(d["date"]),
            "lt_easting": float(d["lt_easting"]),
            "lt_northing": float(d["lt_northing"]),
            "cube_min_z_world": float(d["cube_min_z"]),
            "n_points_total": int(d["points_xyz"].shape[0]),
            "cube_npz_path": str(cube_npz),
            "ground_cut_m": float(d["ground_cut_m"]) if "ground_cut_m" in d.files else 0.0,
        }
