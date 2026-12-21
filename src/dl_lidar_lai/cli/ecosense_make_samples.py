"""CLI: build per-sample NPZ files from LAS cubes around litter traps.

Reads :mod:`dl_lidar_lai.validation.ecosense` and writes per-sample NPZ
files compatible with :class:`LAISampleDataset`. No ground truth is
available; the GT fields are zeros.

Output layout under ``output_root``::

    <output_root>/<samples_subdir>/samples/<LT>_<DATE>__c<ix>_<iy>.npz
    <output_root>/<samples_subdir>/cubes/<LT>_<DATE>.npz   (full cube PC)
    <output_root>/<samples_subdir>/samples_index.parquet
    <output_root>/<samples_subdir>/cubes_index.parquet
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ..utils.io import ensure_dir
from ..utils.logging_utils import get_logger
from ..utils.resources import stage_timer
from ..validation.dtm import dtm_config, dtm_enabled
from ..validation.ecosense import (
    EcoSampleSpec,
    LTCoord,
    cube_template,
    discover_cubes,
    load_lt_coordinates,
    make_samples_for_cube,
    spec_kwargs_from_cfg,
)
from ._common import base_parser, bootstrap
from ._pool import resolve_num_workers, run_per_stand

_log = get_logger(__name__)


@dataclass
class _Task:
    cube_path: str
    cube_lt: str
    cube_date: str
    lt_easting: float
    lt_northing: float
    spec_kwargs: dict
    out_samples_dir: str
    out_cubes_dir: str
    resume: bool
    dtm_cfg: dict | None = None
    cubes_crs: str | None = None
    task_id: str = field(init=False)

    def __post_init__(self) -> None:
        self.task_id = f"{self.cube_lt}_{self.cube_date}"


# One DTM per worker process, not one per cube: the pool spawns, so the raster
# cannot be inherited, and re-reading ~90 MB for each of 912 cubes would cost
# more than the sample extraction itself.
_WORKER_DTM: dict | None = None


def _worker_dtm(dtm_cfg: dict | None):
    """Load (once per worker) the DTM described by ``dtm_cfg``.

    Returns ``(dtm, dtm_crs)``, or ``(None, None)`` when no DTM is configured.
    """
    global _WORKER_DTM
    if not dtm_cfg:
        return None, None
    from ..validation.dtm import load_dtm_from_cfg
    if _WORKER_DTM is None or _WORKER_DTM["path"] != dtm_cfg.get("path"):
        dtm, crs = load_dtm_from_cfg({"dtm": dtm_cfg})
        _WORKER_DTM = {"path": dtm_cfg.get("path"), "dtm": dtm, "crs": crs}
    return _WORKER_DTM["dtm"], _WORKER_DTM["crs"]


def _process(t: _Task) -> tuple[str, list[dict], dict | None]:
    from ..validation.ecosense import CubeFile  # local to avoid pickling cost
    spec = EcoSampleSpec(**t.spec_kwargs)
    lt = LTCoord(t.cube_lt, t.lt_easting, t.lt_northing)
    cube = CubeFile(
        lt=t.cube_lt, date=t.cube_date,
        path=Path(t.cube_path), date_dir=Path(t.cube_path).parent,
    )
    dtm, dtm_crs = _worker_dtm(t.dtm_cfg)
    records, meta = make_samples_for_cube(
        cube=cube, lt_coord=lt, spec=spec,
        out_samples_dir=Path(t.out_samples_dir),
        out_cubes_dir=Path(t.out_cubes_dir),
        resume=t.resume,
        dtm=dtm, cubes_crs=t.cubes_crs, dtm_crs=dtm_crs,
    )
    return t.task_id, records, meta


def main() -> int:
    args = base_parser(
        "Build per-sample NPZ files from LAS cubes around litter traps."
    ).parse_args()
    cfg = bootstrap(args)
    return build_samples(cfg)


def build_samples(cfg: dict) -> int:
    """Build per-sample NPZ files for the current config and return an exit code.

    Split out from :func:`main` so other entry points (e.g. the Beer-Lambert
    baseline, which needs the uncut samples) can generate the samples on
    demand for the active configuration without shelling out.
    """
    eco = cfg["ecosense"]
    sm = cfg["samples"]
    out_root = Path(cfg["output_root"])

    spec_kwargs = spec_kwargs_from_cfg(cfg)
    if "nor_source" in eco:
        _log.warning(
            "ecosense.nor_source=%r is not used and will be ignored. Both LAS "
            "fields (number_of_returns, return_number) are stored side-by-side "
            "in each sample NPZ; the model picks which channel to use via "
            "data.features in the training config. Toggle storage with "
            "ecosense.store_number_of_returns / ecosense.store_return_number.",
            eco.get("nor_source"),
        )
    spec = EcoSampleSpec(**spec_kwargs)
    _log.info("ecosense sample spec: %s", spec)
    _log.info(
        "NOR storage: number_of_returns=%s, return_number=%s. The trained "
        "model selects one or both via data.features.use_number_of_returns / "
        "data.features.use_return_number; mismatches between dataset and "
        "training config raise a clear RuntimeError at load time.",
        spec.store_number_of_returns, spec.store_return_number,
    )

    samples_subdir = sm.get("output_subdir") or spec.output_subdir_name()
    samples_root = ensure_dir(out_root / samples_subdir)
    out_samples_dir = ensure_dir(samples_root / "samples")
    out_cubes_dir = ensure_dir(samples_root / "cubes")

    # ---- LT coordinates ---------------------------------------------------
    lt_lookup = load_lt_coordinates(
        eco["coordinates_csv"],
        src_crs=str(eco.get("coordinates_csv_crs", "EPSG:4326")),
        dst_crs=str(eco.get("cubes_crs", "EPSG:25832")),
        name_col=str(eco.get("coordinates_csv_name_col", "Name")),
        lon_col=str(eco.get("coordinates_csv_lon_col", "Longitude")),
        lat_col=str(eco.get("coordinates_csv_lat_col", "Latitude")),
    )

    # ---- Cube discovery ---------------------------------------------------
    lts = list(eco.get("litter_traps") or [])
    if not lts:
        _log.error("ecosense.litter_traps is empty — nothing to do")
        return 2
    missing_lts = [lt for lt in lts if lt not in lt_lookup]
    if missing_lts:
        _log.error("LT(s) missing in coordinates CSV: %s", missing_lts)
        return 2

    dr = eco.get("date_range") or {}
    cubes = discover_cubes(
        eco["cubes_root"], litter_traps=lts,
        date_start=str(dr["start"]) if dr.get("start") else None,
        date_end=str(dr["end"]) if dr.get("end") else None,
        cube_filename_template=cube_template(cfg),
    )
    if not cubes:
        _log.error("no cube files discovered under %s", eco["cubes_root"])
        return 2

    # ---- DTM (per-sample ground reference) --------------------------------
    dtm_cfg: dict | None = None
    if spec.ground_reference == "dtm":
        if not dtm_enabled(cfg):
            _log.error(
                "samples.ground_reference: dtm requires an enabled top-level "
                "`dtm:` block (path + enabled: true)"
            )
            return 2
        dtm_cfg = dtm_config(cfg)
        _log.info("per-sample ground reference from DTM: %s", dtm_cfg.get("path"))

    n_workers = resolve_num_workers(sm.get("num_workers", "auto"), len(cubes))
    resume = bool(sm.get("resume", True))
    tasks = [
        _Task(
            cube_path=str(c.path), cube_lt=c.lt, cube_date=c.date,
            lt_easting=lt_lookup[c.lt].easting,
            lt_northing=lt_lookup[c.lt].northing,
            spec_kwargs=spec_kwargs,
            out_samples_dir=str(out_samples_dir),
            out_cubes_dir=str(out_cubes_dir),
            resume=resume,
            dtm_cfg=dtm_cfg,
            cubes_crs=str(eco.get("cubes_crs", "EPSG:25832")),
        )
        for c in cubes
    ]
    _log.info("processing %d cube(s) with %d worker(s); resume=%s",
              len(tasks), n_workers, resume)

    with stage_timer("ecosense_make_samples"):
        results, failures = run_per_stand(
            _process, tasks, num_workers=n_workers,
            desc="ecosense samples",
            label_for=lambda t: t.task_id,
        )

    all_records: list[dict] = []
    all_cubes: list[dict] = []
    for _tid, recs, meta in results:
        all_records.extend(recs)
        if meta is not None:
            all_cubes.append(meta)

    if all_records:
        df = pd.DataFrame(all_records)
        out = samples_root / "samples_index.parquet"
        df.to_parquet(out, index=False)
        df.to_csv(out.with_suffix(".csv"), index=False)
        _log.info(
            "wrote %d sample(s) over %d (LT, date) cube(s) -> %s",
            len(df), df["stand_id"].nunique(), out,
        )
    else:
        _log.warning("no samples written")
    if all_cubes:
        cube_df = pd.DataFrame(all_cubes)
        cube_out = samples_root / "cubes_index.parquet"
        cube_df.to_parquet(cube_out, index=False)
        cube_df.to_csv(cube_out.with_suffix(".csv"), index=False)

    if failures:
        fpath = samples_root / "failures.json"
        fpath.write_text(json.dumps([{"task": s, "error": e} for s, e in failures], indent=2))
        _log.error("%d cube(s) failed, see %s", len(failures), fpath)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
