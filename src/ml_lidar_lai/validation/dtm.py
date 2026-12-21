"""Minimal read-only GeoTIFF DTM sampler (terrain-following ground cut).

Used by :mod:`validation.ground_cut` to convert the LT-local cube z of every
point into a true **height above ground** so the ground cut follows the real
terrain instead of a flat plane through the cube's lowest point.

Reader backends
---------------
``rasterio`` is used when installed; otherwise a dependency-free fallback
reads the raster through Pillow and pulls the georeferencing straight from
the GeoTIFF tags (``ModelPixelScale`` 33550, ``ModelTiepoint`` 33922,
``GeoKeyDirectory`` 34735). The fallback only handles the north-up,
axis-aligned, single-band case — which is what a DTM export is — and raises
otherwise. This keeps the ecosense pipeline runnable in the existing
``ml_lidar_lai`` env (no rasterio/GDAL python bindings) while still using
rasterio when it is available.

Sampling is **nearest neighbor**. At the 0.1 m DTM grid of the Ettenheim
site the worst-case planimetric error is 7 cm, i.e. well below a centimeter
of elevation error on the local slopes — far smaller than the DTM's own
interpolation uncertainty.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from ..utils.logging_utils import get_logger

_log = get_logger(__name__)

# GeoTIFF tag / geokey ids used by the Pillow fallback.
_TAG_PIXEL_SCALE = 33550
_TAG_TIEPOINT = 33922
_TAG_MODEL_TRANSFORM = 34264
_TAG_GEO_KEY_DIR = 34735
_GEOKEY_PROJECTED_CS = 3072
_GEOKEY_GEOGRAPHIC_CS = 2048


@dataclass
class DTM:
    """A north-up single-band elevation raster with nearest-neighbor lookup.

    ``values`` is indexed ``[row, col]``; ``x_origin`` / ``y_origin`` are the
    map coordinates of the **upper-left corner** of pixel (0, 0) and
    ``pixel_size_x`` / ``pixel_size_y`` are the (positive) cell sizes.
    Nodata cells are stored as NaN.
    """

    values: np.ndarray
    x_origin: float
    y_origin: float
    pixel_size_x: float
    pixel_size_y: float
    crs: Optional[str]
    path: Optional[str] = None

    # ------------------------------------------------------------------ #
    # Loading                                                            #
    # ------------------------------------------------------------------ #
    @classmethod
    def from_geotiff(cls, path: str | Path) -> "DTM":
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"DTM raster not found: {path}")
        try:
            import rasterio  # noqa: F401
        except ImportError:
            dtm = cls._from_geotiff_pillow(path)
        else:
            dtm = cls._from_geotiff_rasterio(path)
        _log.info(
            "loaded DTM %s: %dx%d px, cell %.3g x %.3g m, origin (%.2f, %.2f), "
            "crs=%s, elevation %.2f..%.2f m, nodata %.2f%%",
            path.name, dtm.values.shape[1], dtm.values.shape[0],
            dtm.pixel_size_x, dtm.pixel_size_y, dtm.x_origin, dtm.y_origin,
            dtm.crs, float(np.nanmin(dtm.values)), float(np.nanmax(dtm.values)),
            100.0 * float(np.isnan(dtm.values).mean()),
        )
        return dtm

    @classmethod
    def _from_geotiff_rasterio(cls, path: Path) -> "DTM":
        import rasterio
        with rasterio.open(path) as src:
            if src.count != 1:
                raise ValueError(f"{path}: expected a single-band DTM, got {src.count} bands")
            t = src.transform
            if abs(t.b) > 1e-12 or abs(t.d) > 1e-12:
                raise ValueError(f"{path}: rotated/sheared rasters are not supported")
            arr = src.read(1, masked=True).astype(np.float32).filled(np.nan)
            crs = str(src.crs) if src.crs is not None else None
            return cls(
                values=arr,
                x_origin=float(t.c), y_origin=float(t.f),
                pixel_size_x=float(abs(t.a)), pixel_size_y=float(abs(t.e)),
                crs=crs, path=str(path),
            )

    @classmethod
    def _from_geotiff_pillow(cls, path: Path) -> "DTM":
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None  # DTM tiles are legitimately large
        with Image.open(path) as im:
            tags = im.tag_v2
            if _TAG_MODEL_TRANSFORM in tags and _TAG_TIEPOINT not in tags:
                raise ValueError(
                    f"{path}: georeferenced via ModelTransformation (possibly "
                    f"rotated); install rasterio to read this raster"
                )
            try:
                scale = tags[_TAG_PIXEL_SCALE]
                tiepoint = tags[_TAG_TIEPOINT]
            except KeyError as e:
                raise ValueError(
                    f"{path}: not a georeferenced GeoTIFF (missing tag {e}); "
                    f"install rasterio if this file uses a different convention"
                ) from e
            # ModelTiepoint = (i, j, k, X, Y, Z): raster point (i, j) maps to
            # map point (X, Y). For a plain north-up export i = j = 0.
            i, j = float(tiepoint[0]), float(tiepoint[1])
            px, py = float(scale[0]), float(scale[1])
            x_origin = float(tiepoint[3]) - i * px
            y_origin = float(tiepoint[4]) + j * py
            crs = _epsg_from_geokeys(tags.get(_TAG_GEO_KEY_DIR))
            arr = np.asarray(im)
        if arr.ndim != 2:
            raise ValueError(f"{path}: expected a single-band DTM, got shape {arr.shape}")
        arr = arr.astype(np.float32)
        return cls(
            values=arr, x_origin=x_origin, y_origin=y_origin,
            pixel_size_x=px, pixel_size_y=py, crs=crs, path=str(path),
        )

    # ------------------------------------------------------------------ #
    # Sampling                                                           #
    # ------------------------------------------------------------------ #
    def sample(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Nearest-neighbor elevation at map coordinates ``(x, y)``.

        Returns NaN where the coordinate falls outside the raster or on a
        nodata cell, so callers can decide what to do with unjudgeable points.
        """
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        col = np.floor((x - self.x_origin) / self.pixel_size_x).astype(np.int64)
        row = np.floor((self.y_origin - y) / self.pixel_size_y).astype(np.int64)
        n_rows, n_cols = self.values.shape
        inside = (col >= 0) & (col < n_cols) & (row >= 0) & (row < n_rows)
        out = np.full(x.shape, np.nan, dtype=np.float32)
        out[inside] = self.values[row[inside], col[inside]]
        return out

    # ------------------------------------------------------------------ #
    # Window statistics (per-sample ground reference / per-cell floor)    #
    # ------------------------------------------------------------------ #
    def probe_box(
        self, x0: float, y0: float, width: float, height: float, *,
        step: Optional[float] = None,
    ) -> np.ndarray:
        """Elevations on a regular probe grid covering ``[x0, x0+width) x
        [y0, y0+height)``.

        ``step`` defaults to the raster's own cell size, so every DTM pixel
        inside the box is hit at least once. Probing (rather than slicing the
        array by index) keeps this correct no matter how the box aligns to the
        raster grid, at a negligible cost for the small boxes used here
        (a 6 x 6 m window on a 0.1 m DTM is 3 600 lookups).
        """
        step = float(step if step is not None else min(self.pixel_size_x,
                                                       self.pixel_size_y))
        nx = max(1, int(np.ceil(width / step)))
        ny = max(1, int(np.ceil(height / step)))
        xs = x0 + (np.arange(nx) + 0.5) * (width / nx)
        ys = y0 + (np.arange(ny) + 0.5) * (height / ny)
        gx, gy = np.meshgrid(xs, ys)
        return self.sample(gx.ravel(), gy.ravel()).reshape(ny, nx)

    def box_min(self, x0: float, y0: float, width: float, height: float) -> float:
        """Lowest DTM elevation inside a box (NaN if the box is all nodata)."""
        v = self.probe_box(x0, y0, width, height)
        return float(np.nanmin(v)) if np.isfinite(v).any() else float("nan")

    def cell_max(
        self, x0: float, y0: float, size: float, n_cells: int,
        *, probes_per_cell: Optional[int] = None,
    ) -> np.ndarray:
        """Highest DTM elevation in each cell of an ``n_cells x n_cells`` grid.

        The grid covers ``[x0, x0 + n_cells*size)`` in x and likewise in y.
        Returns a ``(n_cells, n_cells)`` array indexed ``[iy, ix]`` — row 0 is
        the lowest y (the array is flipped relative to raster row order, so it
        matches the ``+y`` convention the sample grid uses).

        The maximum (rather than the mean) is deliberate: it makes the derived
        floor the highest ground in the cell, so no terrain can survive the cut
        anywhere inside it.
        """
        if probes_per_cell is None:
            probes_per_cell = max(1, int(np.ceil(size / min(self.pixel_size_x,
                                                            self.pixel_size_y))))
        p = int(probes_per_cell)
        total = float(size) * int(n_cells)
        v = self.probe_box(x0, y0, total, total, step=float(size) / p)
        # probe_box returns rows in increasing y (ys ascends), so no flip.
        v = v[: n_cells * p, : n_cells * p].reshape(n_cells, p, n_cells, p)
        with np.errstate(invalid="ignore"):
            return np.nanmax(v, axis=(1, 3))


def dtm_config(cfg: dict) -> dict:
    """Return the active DTM config block.

    Both the sample-extraction stage (per-sample ground reference) and the
    ground-cut stage need the DTM, so it lives in a top-level ``dtm:`` block.
    A ``ground_cut.dtm`` block is accepted as a fallback.
    """
    top = cfg.get("dtm")
    if top:
        return dict(top)
    return dict((cfg.get("ground_cut") or {}).get("dtm") or {})


def dtm_enabled(cfg: dict) -> bool:
    """True if a DTM is configured and switched on."""
    return bool(dtm_config(cfg).get("enabled", False))


def load_dtm_from_cfg(cfg: dict) -> tuple["DTM", Optional[str]]:
    """Build the configured :class:`DTM` and resolve its CRS."""
    d = dtm_config(cfg)
    path = d.get("path")
    if not path:
        raise ValueError("dtm.enabled is true but dtm.path is unset")
    dtm = DTM.from_geotiff(path)
    crs = d.get("crs") or dtm.crs
    if crs is None:
        raise ValueError(
            f"{path}: could not determine the DTM CRS from the raster — set "
            f"dtm.crs explicitly"
        )
    return dtm, str(crs)


def _epsg_from_geokeys(geo_key_dir) -> Optional[str]:
    """Pull the projected (or geographic) EPSG code out of a GeoKeyDirectory."""
    if not geo_key_dir or len(geo_key_dir) < 4:
        return None
    keys = list(geo_key_dir)
    n = int(keys[3])
    for k in range(n):
        off = 4 + 4 * k
        if off + 3 >= len(keys):
            break
        key_id, tiff_tag_loc, _count, value = keys[off:off + 4]
        if tiff_tag_loc != 0:
            continue  # value lives in another tag (a string) — not an EPSG code
        if key_id in (_GEOKEY_PROJECTED_CS, _GEOKEY_GEOGRAPHIC_CS) and 0 < value < 32767:
            return f"EPSG:{int(value)}"
    return None


def transform_xy(
    x: np.ndarray, y: np.ndarray, src_crs: Optional[str], dst_crs: Optional[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Reproject ``(x, y)`` from ``src_crs`` to ``dst_crs`` (no-op if equal/None)."""
    if not src_crs or not dst_crs:
        return x, y
    if str(src_crs).strip().upper() == str(dst_crs).strip().upper():
        return x, y
    from pyproj import Transformer
    tr = Transformer.from_crs(str(src_crs), str(dst_crs), always_xy=True)
    xo, yo = tr.transform(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    return np.asarray(xo), np.asarray(yo)
