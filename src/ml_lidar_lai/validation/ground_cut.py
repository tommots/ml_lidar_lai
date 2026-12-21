"""Cut the ground returns out of each ECOSENSE cube.

Inputs : the per-sample NPZ files written by :mod:`ecosense` (z = 0 is the
         lowest point of the originating cube).
Outputs: parallel folder ``<input_subdir>_cut{N}m`` (flat cut) or
         ``<input_subdir>_dtmcut{N}m`` (DTM cut) with the same NPZ schema,
         but with the ground points removed. The remaining z values are
         **never shifted** — this matches the synthetic training pipeline
         (`preprocessing/ground_filter.py`), which only applies
         ``keep = z >= z_min`` and leaves heights untouched.

Cut-method choice
-----------------
Two modes, selected by ``ground_cut.dtm.enabled`` in the config:

``flat`` (default)
    ``keep = z_local >= cut_floor_m``, i.e. a horizontal plane through the
    cube's own lowest point — the same cut-off the synthetic training
    pipeline uses on its (flat-terrain) stands (docs/DESIGN.md §3). On sloped
    terrain the floor must be raised to the cube's full terrain relief,
    which over-cuts the understory on the low side of the slope and still
    leaves real ground where the relief exceeds ``cut_floor_m``.

``dtm`` (terrain-following)
    ``keep = (z_world - DTM(x_world, y_world)) >= cut_floor_m``, i.e.
    ``cut_floor_m`` is a true **height above ground**. World coordinates are
    reconstructed from the LT-local frame using the per-cube bookkeeping the
    sample-extraction stage stored (``lt_easting`` / ``lt_northing`` /
    ``cube_min_z_world``).

    The kept points still carry their original cube-relative z, so the
    canopy keeps the real vertical structure it grew with on the slope —
    only the cut follows the terrain. See docs/WORKFLOW.md §13.3.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Protocol

import numpy as np

from ..utils.io import ensure_dir
from ..utils.logging_utils import get_logger
from .dtm import DTM, dtm_enabled, transform_xy

_log = get_logger(__name__)


def _fmt_m(value: float) -> str:
    """Compact meter formatting for directory names (1.0 -> '1', 0.5 -> '0p5')."""
    return ("%g" % float(value)).replace(".", "p")


def cut_floor_subdir_name(base_name: str, cut_floor_m: float, *,
                          dtm: bool = False) -> str:
    """e.g. ``samples_cont6m_..._height50m`` -> ``..._cut2m`` / ``..._dtmcut1m``.

    The DTM variant gets its own suffix so a terrain-following 1 m cut can
    never be confused with (or resumed on top of) a flat 1 m cut.
    """
    if dtm:
        return f"{base_name}_dtmcut{_fmt_m(cut_floor_m)}m"
    return f"{base_name}_cut{int(round(cut_floor_m))}m"


def cut_enabled_dtm(cfg: dict) -> bool:
    """True if a DTM is configured, i.e. the cut follows the terrain."""
    return dtm_enabled(cfg)


def cut_subdir_suffix_from_cfg(cfg: dict) -> str:
    """The ``_cut…`` folder suffix implied by a config, without loading the DTM.

    Three shapes, one per cut mode:
        ``_cut4m``              flat plane through the cube minimum
        ``_dtmcut1m``           single terrain-following plane per sample
        ``_gridcut1m_res1m``    per-cell stepped floor (needs dtm z-frame samples)
    """
    gc = cfg.get("ground_cut", {}) or {}
    floor = float(gc.get("cut_floor_m", 2.0))
    if not dtm_enabled(cfg):
        return f"_cut{int(round(floor))}m"
    res = gc.get("cut_floor_xy_resolution_m")
    if res:
        return f"_gridcut{_fmt_m(floor)}m_res{_fmt_m(float(res))}m"
    return f"_dtmcut{_fmt_m(floor)}m"


def cut_subdir_name_from_cfg(base_name: str, cfg: dict) -> str:
    """Resolve the ground-cut output folder name straight from a config."""
    return f"{base_name}{cut_subdir_suffix_from_cfg(cfg)}"


# --------------------------------------------------------------------------- #
# Cutters                                                                     #
# --------------------------------------------------------------------------- #

class GroundCutter(Protocol):
    """Decides, per NPZ payload, which points survive the ground cut."""

    mode: str
    cut_floor_m: float

    def keep_mask(self, payload: dict, *, source: str = "") -> np.ndarray: ...


@dataclass
class FlatGroundCut:
    """Horizontal cut-off at ``cut_floor_m`` above the cube's lowest point."""

    cut_floor_m: float
    mode: str = field(default="flat", init=False)

    def keep_mask(self, payload: dict, *, source: str = "") -> np.ndarray:
        return payload["points_xyz"][:, 2] >= float(self.cut_floor_m)


@dataclass
class DtmGroundCut:
    """Terrain-following cut-off at ``cut_floor_m`` above a DTM raster.

    ``lt_coordinates`` maps litter-trap name -> ``(easting, northing)`` in
    ``cubes_crs`` and is only consulted for per-sample NPZs, which (unlike the
    per-cube NPZs) do not store the LT origin themselves.

    ``nodata`` decides what happens to points whose DTM cell is nodata /
    outside the raster: ``'error'`` aborts, ``'drop'`` removes them,
    ``'keep'`` retains them. Either way the run aborts when more than
    ``max_nodata_frac`` of a file's points are unjudgeable, so a
    mis-georeferenced DTM cannot silently pass through.
    """

    dtm: DTM
    cut_floor_m: float
    lt_coordinates: dict[str, tuple[float, float]] = field(default_factory=dict)
    cubes_crs: Optional[str] = None
    dtm_crs: Optional[str] = None
    nodata: str = "error"
    max_nodata_frac: float = 0.01
    mode: str = field(default="dtm", init=False)
    # Diagnostics accumulated over a whole directory pass.
    n_nodata: int = field(default=0, init=False)
    n_seen: int = field(default=0, init=False)
    agl_min: float = field(default=float("inf"), init=False)

    def __post_init__(self) -> None:
        if self.nodata not in ("error", "drop", "keep"):
            raise ValueError(
                f"ground_cut.dtm.nodata must be one of 'error'|'drop'|'keep' "
                f"(got {self.nodata!r})"
            )

    # -- world-frame reconstruction ---------------------------------------
    def _origin(self, payload: dict, source: str) -> tuple[float, float, float]:
        """Return ``(easting, northing, cube_min_z_world)`` for one NPZ."""
        if "lt_easting" in payload and "lt_northing" in payload:
            easting = float(payload["lt_easting"])
            northing = float(payload["lt_northing"])
        else:
            lt = str(payload["lt"]) if "lt" in payload else None
            if lt is None or lt not in self.lt_coordinates:
                raise ValueError(
                    f"{source}: cannot place this NPZ in world coordinates — it "
                    f"carries neither lt_easting/lt_northing nor a litter-trap id "
                    f"({lt!r}) present in the coordinates CSV. Re-run "
                    f"ml-lidar-lai-ecosense-make-samples, or use the flat cut."
                )
            easting, northing = self.lt_coordinates[lt]
        for key in ("cube_min_z_world", "cube_min_z"):
            if key in payload:
                return easting, northing, float(payload[key])
        raise ValueError(
            f"{source}: NPZ has no cube_min_z_world / cube_min_z, so world "
            f"elevations cannot be reconstructed for the DTM cut. Re-run "
            f"ml-lidar-lai-ecosense-make-samples."
        )

    def height_above_ground(self, payload: dict, *, source: str = "") -> np.ndarray:
        xyz = payload["points_xyz"]
        easting, northing, cube_min_z = self._origin(payload, source)
        x_world = xyz[:, 0].astype(np.float64) + easting
        y_world = xyz[:, 1].astype(np.float64) + northing
        z_world = xyz[:, 2].astype(np.float64) + cube_min_z
        x_dtm, y_dtm = transform_xy(x_world, y_world, self.cubes_crs, self.dtm_crs)
        return z_world - self.dtm.sample(x_dtm, y_dtm)

    def keep_mask(self, payload: dict, *, source: str = "") -> np.ndarray:
        agl = self.height_above_ground(payload, source=source)
        missing = np.isnan(agl)
        n_pts = int(agl.size)
        n_missing = int(missing.sum())
        self.n_seen += n_pts
        self.n_nodata += n_missing
        if n_pts and n_missing < n_pts:
            self.agl_min = min(self.agl_min, float(np.nanmin(agl)))
        frac = (n_missing / n_pts) if n_pts else 0.0
        if frac > float(self.max_nodata_frac):
            raise ValueError(
                f"{source}: {frac:.2%} of the points fall on DTM nodata / outside "
                f"the raster ({self.dtm.path}), above the allowed "
                f"{self.max_nodata_frac:.2%}. Check that the DTM covers the site "
                f"and that ground_cut.dtm.crs matches ecosense.cubes_crs."
            )
        if n_missing and self.nodata == "error":
            raise ValueError(
                f"{source}: {n_missing} point(s) fall on DTM nodata / outside the "
                f"raster ({self.dtm.path}). Set ground_cut.dtm.nodata to 'drop' "
                f"or 'keep' to decide their fate explicitly."
            )
        keep = np.zeros(n_pts, dtype=bool)
        valid = ~missing
        keep[valid] = agl[valid] >= float(self.cut_floor_m)
        if self.nodata == "keep":
            keep |= missing
        return keep

    def log_summary(self) -> None:
        if not self.n_seen:
            return
        _log.info(
            "DTM cut diagnostics: %d point-lookups, %.4f%% on nodata (policy=%s), "
            "lowest height-above-DTM seen = %+.2f m",
            self.n_seen, 100.0 * self.n_nodata / self.n_seen, self.nodata,
            self.agl_min if np.isfinite(self.agl_min) else float("nan"),
        )


@dataclass
class GriddedDtmGroundCut:
    """Per-cell terrain-following floor inside each sample.

    The sample's context window is partitioned into square cells of
    ``cell_size_m`` (1 m by default). For each cell the floor is

        floor = max(DTM inside the cell) - sample_ground_z_world + cut_floor_m

    expressed in the sample's own local z, and every point in that cell below
    it is dropped. The resulting cut surface is a stepped plane that tracks the
    terrain, rather than one horizontal plane per sample.

    Using the cell **maximum** (not its mean) is deliberate: the floor then sits
    ``cut_floor_m`` above the *highest* ground in the cell, so no terrain can
    survive anywhere inside it. The price is over-cutting on the downhill side
    of each cell by at most the cell's own relief — which is why the cell should
    stay small relative to the slope (1 m cells hold ~0.1-0.3 m of relief here).

    Requires samples built with ``ground_reference='dtm'`` (they carry
    ``sample_ground_z_world``); older per-cube-framed samples raise.
    """

    dtm: DTM
    cut_floor_m: float
    cell_size_m: float = 1.0
    cubes_crs: Optional[str] = None
    dtm_crs: Optional[str] = None
    nodata: str = "error"
    mode: str = field(default="gridcut", init=False)
    n_seen: int = field(default=0, init=False)
    n_dropped: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.cell_size_m <= 0:
            raise ValueError("cut_floor_xy_resolution_m must be > 0")
        if self.nodata not in ("error", "drop", "keep"):
            raise ValueError(
                f"dtm.nodata must be 'error'|'drop'|'keep' (got {self.nodata!r})"
            )

    def _cell_floors(self, payload: dict, source: str) -> tuple[np.ndarray, float, float, float]:
        """Return ``(floor_grid, sx, sy, ctx)`` in the sample's local frame."""
        for key in ("sample_ground_z_world",):
            if key not in payload:
                raise ValueError(
                    f"{source}: no {key} — this sample was built with the "
                    f"legacy per-cube z frame. Re-run "
                    f"ml-lidar-lai-ecosense-make-samples with "
                    f"samples.ground_reference: dtm, or use the DtmGroundCut."
                )
        ground_z = float(payload["sample_ground_z_world"])
        sx, sy = (float(payload["context_origin_world"][0]),
                  float(payload["context_origin_world"][1]))
        ctx = float(payload["context_size_m"][0])
        easting = float(payload["lt_easting"])
        northing = float(payload["lt_northing"])

        n_cells = int(round(ctx / self.cell_size_m))
        if abs(n_cells * self.cell_size_m - ctx) > 1e-6:
            raise ValueError(
                f"{source}: context_size_xy ({ctx:g} m) is not an integer "
                f"multiple of cut_floor_xy_resolution_m ({self.cell_size_m:g} m)"
            )
        x0, y0 = easting + sx, northing + sy
        if self.cubes_crs and self.dtm_crs:
            (x0,), (y0,) = transform_xy(np.array([x0]), np.array([y0]),
                                        self.cubes_crs, self.dtm_crs)
        cell_max = self.dtm.cell_max(x0, y0, self.cell_size_m, n_cells)
        if np.isnan(cell_max).any():
            n_bad = int(np.isnan(cell_max).sum())
            if self.nodata == "error":
                raise ValueError(
                    f"{source}: {n_bad}/{cell_max.size} floor cell(s) have no "
                    f"DTM data ({self.dtm.path}). Set dtm.nodata to 'drop' or "
                    f"'keep' to decide their fate explicitly."
                )
            # 'drop' -> cut everything in the cell; 'keep' -> cut nothing.
            cell_max = np.where(np.isnan(cell_max),
                                np.inf if self.nodata == "drop" else -np.inf,
                                cell_max)
        return cell_max - ground_z + float(self.cut_floor_m), sx, sy, ctx

    def keep_mask(self, payload: dict, *, source: str = "") -> np.ndarray:
        xyz = payload["points_xyz"]
        floors, sx, sy, ctx = self._cell_floors(payload, source)
        n_cells = floors.shape[0]
        ix = np.clip(((xyz[:, 0] - sx) / self.cell_size_m).astype(np.int64),
                     0, n_cells - 1)
        iy = np.clip(((xyz[:, 1] - sy) / self.cell_size_m).astype(np.int64),
                     0, n_cells - 1)
        keep = xyz[:, 2] >= floors[iy, ix]
        self.n_seen += int(keep.size)
        self.n_dropped += int((~keep).sum())
        return keep

    def log_summary(self) -> None:
        if not self.n_seen:
            return
        _log.info(
            "gridded DTM cut: %d points seen, %d dropped (%.2f%%), "
            "floor = max(DTM) + %.2f m per %.2f m cell",
            self.n_seen, self.n_dropped, 100.0 * self.n_dropped / self.n_seen,
            self.cut_floor_m, self.cell_size_m,
        )


# --------------------------------------------------------------------------- #
# Application                                                                 #
# --------------------------------------------------------------------------- #

def cut_one_npz(
    in_path: Path,
    out_path: Path,
    *,
    cutter: GroundCutter,
    overwrite: bool = False,
) -> dict:
    """Cut one sample/cube NPZ and write a new one. Returns stats dict.

    Kept points retain their original z (no re-flooring), so the model sees
    the same height distribution it was trained on — under the DTM cut too,
    where only the *cut surface* follows the terrain.
    """
    if out_path.exists() and not overwrite:
        return {"in_path": str(in_path), "out_path": str(out_path), "skipped": True}
    ensure_dir(out_path.parent)
    with np.load(in_path, allow_pickle=False) as d:
        payload = {k: d[k] for k in d.files}
    xyz = payload["points_xyz"].astype(np.float32)
    n_in = int(xyz.shape[0])
    keep = cutter.keep_mask(payload, source=str(in_path))
    xyz = xyz[keep]
    payload["points_xyz"] = xyz
    if "points_n_returns" in payload:
        nr = payload["points_n_returns"]
        if nr.shape[0] == n_in:
            payload["points_n_returns"] = nr[keep]
    if "points_return_number" in payload:
        rn = payload["points_return_number"]
        if rn.shape[0] == n_in:
            payload["points_return_number"] = rn[keep]
    if "n_points" in payload:
        payload["n_points"] = np.int64(int(xyz.shape[0]))
    payload["ground_cut_m"] = np.float32(float(cutter.cut_floor_m))
    payload["ground_cut_mode"] = np.array(str(cutter.mode))
    np.savez_compressed(out_path, **payload)
    return {
        "in_path": str(in_path),
        "out_path": str(out_path),
        "n_in": n_in,
        "n_kept": int(xyz.shape[0]),
        "skipped": False,
    }


# Worker-side state. The cutter (and its ~90 MB DTM) is built once per worker
# process, not once per file — the pool uses the 'spawn' start method, so it
# cannot be inherited, and pickling it with every task would dominate runtime.
_WORKER_CUTTER: Optional[GroundCutter] = None


def _worker_init(cutter_factory) -> None:  # pragma: no cover - subprocess
    global _WORKER_CUTTER
    from ..cli._pool import _cap_worker_threads
    _cap_worker_threads()
    _WORKER_CUTTER = cutter_factory()


def _worker_cut(job: tuple[str, str, bool]) -> tuple[int, int, bool]:  # pragma: no cover
    in_path, out_path, overwrite = job
    stats = cut_one_npz(Path(in_path), Path(out_path),
                        cutter=_WORKER_CUTTER, overwrite=overwrite)
    if stats.get("skipped"):
        return 0, 0, True
    return int(stats["n_in"]), int(stats["n_kept"]), False


def cut_directory(
    in_root: Path,
    out_root: Path,
    *,
    cutter: Optional[GroundCutter] = None,
    cut_floor_m: Optional[float] = None,
    resume: bool = True,
    glob: str = "**/*.npz",
    num_workers: int = 1,
    cutter_factory=None,
) -> tuple[int, int]:
    """Mirror ``in_root`` -> ``out_root`` applying :func:`cut_one_npz` to each NPZ.

    Pass either a ready ``cutter`` or a ``cut_floor_m`` (flat cut). Returns ``(n_total, n_written)``; sub-directory
    layout is preserved.

    With ``num_workers > 1`` the files are cut in a process pool. Because the
    pool spawns, the cutter cannot be inherited — pass a picklable
    ``cutter_factory`` (a zero-argument callable returning a fresh cutter) and
    each worker builds its own once. Per-cutter diagnostics counters are then
    local to the workers and are not aggregated back.
    """
    if cutter is None:
        if cutter_factory is not None:
            cutter = cutter_factory()
        elif cut_floor_m is not None:
            cutter = FlatGroundCut(float(cut_floor_m))
        else:
            raise ValueError(
                "cut_directory needs `cutter`, `cutter_factory` or `cut_floor_m`"
            )
    in_root = Path(in_root); out_root = Path(out_root)
    in_files = sorted(in_root.glob(glob))
    n_written = 0
    n_in_total = 0
    n_kept_total = 0
    t0 = time.perf_counter()
    from tqdm import tqdm
    desc = f"{cutter.mode} cut_floor={cutter.cut_floor_m}m"

    jobs = [(str(f), str(out_root / f.relative_to(in_root)), not resume)
            for f in in_files]

    if num_workers > 1 and jobs:
        if cutter_factory is None:
            raise ValueError(
                "cut_directory(num_workers>1) needs a picklable `cutter_factory`"
            )
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        from ..cli._pool import _pop_thread_caps_from_env, _push_thread_caps_into_env
        prev = _push_thread_caps_into_env()
        try:
            with ProcessPoolExecutor(
                max_workers=num_workers, mp_context=mp.get_context("spawn"),
                initializer=_worker_init, initargs=(cutter_factory,),
            ) as ex:
                # chunksize keeps task dispatch cheap for ~10**5 tiny jobs.
                for n_in, n_kept, skipped in tqdm(
                    ex.map(_worker_cut, jobs, chunksize=16),
                    total=len(jobs), desc=desc,
                ):
                    if not skipped:
                        n_written += 1
                        n_in_total += n_in
                        n_kept_total += n_kept
        finally:
            _pop_thread_caps_from_env(prev)
    else:
        for in_path, out_path, overwrite in tqdm(jobs, desc=desc):
            stats = cut_one_npz(Path(in_path), Path(out_path),
                                cutter=cutter, overwrite=overwrite)
            if not stats.get("skipped"):
                n_written += 1
                n_in_total += int(stats["n_in"])
                n_kept_total += int(stats["n_kept"])

    kept_pct = (100.0 * n_kept_total / n_in_total) if n_in_total else float("nan")
    _log.info(
        "ground cut done (%s): %d/%d files written in %.1fs on %d worker(s) "
        "(cut_floor=%.2fm, kept %d/%d points = %.1f%%)",
        cutter.mode, n_written, len(in_files), time.perf_counter() - t0,
        num_workers, cutter.cut_floor_m, n_kept_total, n_in_total, kept_pct,
    )
    return len(in_files), n_written
