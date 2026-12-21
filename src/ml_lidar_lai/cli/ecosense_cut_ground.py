"""CLI: cut the ground out of every ecosense sample (and cube).

Two modes, selected by ``ground_cut.dtm.enabled``:

* flat (default) — drop the lowest ``cut_floor_m`` meters of each cube;
  output lands in ``..._cut{N}m``.
* DTM — drop everything less than ``cut_floor_m`` meters above the terrain
  model; output lands in ``..._dtmcut{N}m``.

Either way the input layout is mirrored under a sibling folder whose name
carries the cut parameter, e.g.
``samples_ext26m_cont6m_pred2m_stride2m_height50m_dtmcut1m``.
"""
from __future__ import annotations

import sys
from pathlib import Path

from ..utils.io import ensure_dir
from ..utils.logging_utils import get_logger
from ..utils.resources import stage_timer
from dataclasses import dataclass

from ..validation.dtm import dtm_config, dtm_enabled, load_dtm_from_cfg
from ..validation.ecosense import load_lt_coordinates, samples_subdir_from_cfg
from ..validation.ground_cut import (
    DtmGroundCut, FlatGroundCut, GriddedDtmGroundCut, cut_directory,
    cut_subdir_name_from_cfg,
)
from ._common import base_parser, bootstrap
from ._pool import resolve_num_workers

_log = get_logger(__name__)


def build_cutter(cfg: dict, *, for_cubes: bool = False):
    """Return the :class:`GroundCutter` selected by ``ground_cut`` in ``cfg``.

    Three modes:
      * no DTM                                  -> :class:`FlatGroundCut`
      * DTM, no ``cut_floor_xy_resolution_m``   -> :class:`DtmGroundCut`
      * DTM + ``cut_floor_xy_resolution_m``     -> :class:`GriddedDtmGroundCut`
    """
    gc = cfg.get("ground_cut", {}) or {}
    cut_floor_m = float(gc.get("cut_floor_m", 2.0))
    if cut_floor_m < 0:
        raise ValueError("ground_cut.cut_floor_m must be >= 0")
    if "refloor" in gc:
        _log.warning(
            "ground_cut.refloor is not supported (the synthetic training "
            "pipeline does not refloor either); ignoring refloor=%s",
            gc["refloor"],
        )
    if not dtm_enabled(cfg):
        _log.info("ground cut mode=flat, cut_floor=%.2f m above the cube minimum",
                  cut_floor_m)
        return FlatGroundCut(cut_floor_m)

    dtm_cfg = dtm_config(cfg)
    eco = cfg.get("ecosense") or {}
    dtm, dtm_crs = load_dtm_from_cfg(cfg)
    cubes_crs = eco.get("cubes_crs")
    nodata = str(dtm_cfg.get("nodata", "error"))

    res = gc.get("cut_floor_xy_resolution_m")
    if res and for_cubes:
        # The per-cube diagnostic dumps have no per-sample context window, so
        # the gridded floor is undefined for them. Cut them with the plain
        # per-point terrain-following rule instead — visually near-identical,
        # and the cube dumps only feed the plot stage.
        res = None
    if res:
        _log.info(
            "ground cut mode=gridcut, floor = max(DTM) + %.2f m per %.2f m cell"
            "\n  dtm: %s (%s)\n  cubes crs: %s",
            cut_floor_m, float(res), dtm_cfg.get("path"), dtm_crs, cubes_crs,
        )
        return GriddedDtmGroundCut(
            dtm=dtm, cut_floor_m=cut_floor_m, cell_size_m=float(res),
            cubes_crs=cubes_crs, dtm_crs=dtm_crs, nodata=nodata,
        )

    lt_coords = load_lt_coordinates(
        eco["coordinates_csv"],
        src_crs=eco.get("coordinates_csv_crs", "EPSG:4326"),
        dst_crs=cubes_crs or "EPSG:25832",
        name_col=eco.get("coordinates_csv_name_col", "Name"),
        lon_col=eco.get("coordinates_csv_lon_col", "Longitude"),
        lat_col=eco.get("coordinates_csv_lat_col", "Latitude"),
    )
    _log.info(
        "ground cut mode=dtm, cut_floor=%.2f m above ground\n  dtm: %s (%s)\n"
        "  cubes crs: %s", cut_floor_m, dtm_cfg.get("path"), dtm_crs, cubes_crs,
    )
    return DtmGroundCut(
        dtm=dtm,
        cut_floor_m=cut_floor_m,
        lt_coordinates={k: (v.easting, v.northing) for k, v in lt_coords.items()},
        cubes_crs=cubes_crs,
        dtm_crs=dtm_crs,
        nodata=nodata,
        max_nodata_frac=float(dtm_cfg.get("max_nodata_frac", 0.01)),
    )


@dataclass
class CutterFactory:
    """Picklable zero-arg factory so pool workers can each build their own
    cutter (the DTM is far too large to ship with every task)."""

    cfg: dict
    for_cubes: bool = False

    def __call__(self):
        return build_cutter(self.cfg, for_cubes=self.for_cubes)


def main() -> int:
    args = base_parser("Cut the lowest N m of every ecosense sample / cube NPZ.").parse_args()
    cfg = bootstrap(args)

    sm = cfg["samples"]
    gc = cfg.get("ground_cut", {}) or {}
    out_root = Path(cfg["output_root"])

    base_subdir = samples_subdir_from_cfg(cfg)

    resume = bool(gc.get("resume", True))

    in_root = out_root / base_subdir
    if not in_root.is_dir():
        _log.error("input samples directory not found: %s "
                   "(run ml-lidar-lai-ecosense-make-samples first)", in_root)
        return 2

    out_root_dir = ensure_dir(out_root / cut_subdir_name_from_cfg(base_subdir, cfg))
    n_files = len(list((in_root / "samples").glob("*.npz"))) if (in_root / "samples").is_dir() else 0
    n_workers = resolve_num_workers(gc.get("num_workers", "auto"), max(1, n_files))
    _log.info("cutting %d sample file(s) with %d worker(s)\n  in : %s\n  out: %s",
              n_files, n_workers, in_root, out_root_dir)

    with stage_timer("ecosense_cut_ground"):
        # samples
        if (in_root / "samples").is_dir():
            cut_directory(
                in_root / "samples", out_root_dir / "samples",
                cutter_factory=CutterFactory(cfg), resume=resume,
                glob="**/*.npz", num_workers=n_workers,
            )
        # cubes (for visualization)
        if (in_root / "cubes").is_dir():
            cut_directory(
                in_root / "cubes", out_root_dir / "cubes",
                cutter_factory=CutterFactory(cfg, for_cubes=True), resume=resume,
                glob="*.npz", num_workers=n_workers,
            )
        # also copy the index files for convenience (cheap)
        for name in ("samples_index.csv", "cubes_index.csv"):
            src = in_root / name
            if src.exists():
                (out_root_dir / name).write_text(src.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
