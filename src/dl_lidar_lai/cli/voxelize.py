"""CLI: 1 m base voxelization (docs/WORKFLOW.md §4).

Per-stand parallelism:
    Each stand is one task in a process pool. Voxelization is RAM-heavy
    (meshes up to ~12 GB on disk peak in a few-GB working set; LAS up to
    ~250 MB), so the worker count defaults to a conservative cap. Override
    with ``voxelize.num_workers`` / ``voxelize.max_workers`` in the config.

Resume:
    A stand whose output zarr exists is skipped (the JSON sidecar is
    re-loaded so the per-stand index still includes it). Set
    ``voxelize.overwrite: true`` to force a rebuild (the old store and sidecar
    are kept as ``<name>.replaced-<utc>``, never deleted).

Layout:
    The config names ``dataset: {version[, root]}`` (a config without
    ``dataset.version`` is refused). Stores go to ``data/<version>/voxels_1m/<stand>/``
    for an explicit stand list, through the no-clobber publish; the filtered LAS
    must exist in ``data/<version>/filtered_pc`` (``voxelize.pc_use_filtered``, default
    true; a missing one is fatal; the suffix default equals filter-ground's ``_zmin{z_min:d}m``); the sidecar and
    the union ``voxels_1m/stands_index.{parquet,csv}`` hold version-relative
    points_path/zarr_path; problems and failures go to the log folder; the
    version records are updated. Version lock and environment guard.

Quality validation:
    After each successful build (or on resume) we run ``validate_voxel_zarr``
    and log any problems. Problem stands are also collected into
    ``voxel_validation_problems.json`` next to the index.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from ..data import build as B
from ..preprocessing.ground_filter import make_output_path
from ..preprocessing.voxelize import (
    LeafIdentificationConfig,
    validate_voxel_zarr,
    voxelize_stand,
)
from ..utils.io import discover_stands, ensure_dir
from ..utils.logging_utils import get_logger
from ..utils.resources import stage_timer
from ._common import base_parser, bootstrap
from ._pool import resolve_num_workers, run_per_stand

_log = get_logger(__name__)


@dataclass
class _Task:
    task_id: str          # stand_id
    stand_id: str
    mesh_path: Path
    mtl_path: Optional[Path]
    points_path: Path
    out_zarr: Path
    out_meta: Path
    resolution: float
    leaf_cfg: LeafIdentificationConfig
    leaves_double_sided: bool
    mesh_face_chunk: int
    store_point_xyz: bool
    store_number_of_returns: bool
    store_return_number: bool
    zarr_chunk_xy: int
    zarr_chunk_z: int
    zarr_compressor: str
    overwrite: bool
    validate: bool
    path_base: Optional[Path] = None


def _process(t: _Task) -> dict:
    """Voxelize one stand (or short-circuit on resume), then validate."""
    resumed = False
    if t.out_zarr.exists() and not t.overwrite:
        if t.out_meta.exists():
            meta = json.loads(t.out_meta.read_text())
            meta["resumed"] = True
        else:
            meta = {"stand_id": t.stand_id, "resumed": True,
                    "zarr_path": str(t.out_zarr)}
        resumed = True
    else:
        meta = voxelize_stand(
            stand_id=t.stand_id,
            mesh_path=t.mesh_path,
            mtl_path=t.mtl_path,
            points_path=t.points_path,
            out_zarr_path=t.out_zarr,
            out_meta_path=t.out_meta,
            resolution=t.resolution,
            leaf_cfg=t.leaf_cfg,
            leaves_double_sided=t.leaves_double_sided,
            mesh_face_chunk=t.mesh_face_chunk,
            store_point_xyz=t.store_point_xyz,
            store_number_of_returns=t.store_number_of_returns,
            store_return_number=t.store_return_number,
            zarr_chunk_xy=t.zarr_chunk_xy,
            zarr_chunk_z=t.zarr_chunk_z,
            zarr_compressor=t.zarr_compressor,
            overwrite=t.overwrite,
            path_base=t.path_base,
        )
        meta["resumed"] = False

    if t.validate:
        # Resume optimization: if the sidecar already records a successful
        # validation, trust it and skip re-opening the zarr. Forces a
        # re-validation only when the previous result was missing or bad.
        prior_ok = meta.get("validation_ok")
        if resumed and prior_ok is True:
            meta.setdefault("validation_problems", [])
            meta.setdefault("n_points_nonfinite", 0)
        else:
            v = validate_voxel_zarr(t.out_zarr)
            meta["validation_ok"] = bool(v["ok"])
            meta["validation_problems"] = v["problems"]
            meta["n_points_nonfinite"] = v.get("n_points_nonfinite", 0)
            # Persist validation result to the sidecar so subsequent resumes
            # can skip the re-check (only when the meta file already exists,
            # i.e. voxelize_stand wrote it for us).
            # The sidecar is a record: replaced by a new inode, never rewritten in place.
            if t.out_meta.exists():
                B.replace_record(t.out_meta, json.dumps(meta, indent=2, default=str).encode())
    return meta


def main() -> int:
    p = B.add_stage_args(base_parser("Build the 1 m base voxel grid (mesh leaf area + point cloud)."))
    args = p.parse_args()
    args.log_dir = args.log_dir or str(B.default_log_dir("voxelize"))
    cfg = bootstrap(args)
    from .filter_ground import SUFFIX_DEFAULT, pairs_for, z_min_of

    # the voxelize and ground_filter settings are taken from the version contract (a differing value is refused)
    t = B.stage_target(cfg, stands=args.stands, allow_env_drift=args.allow_env_drift,
                       stages=("voxelize", "ground_filter"), upstream=True, specs_root=args.specs_root)
    vox = cfg["voxelize"]
    ref = t.ref
    if bool(vox.get("overwrite", False)):
        raise B.Refused(f"voxelize.overwrite: {ref.version} is a recorded version (checks/files.sha256); its names "
                        "are immutable, a changed base is a new version")
    vd = ref.version_dir
    out_root = B.make_dirs(ref.kind_dir("voxels_1m"))
    pairs = pairs_for(cfg, t)

    pc_use_filtered = bool(vox.get("pc_use_filtered", True))
    if pc_use_filtered:
        gf = cfg.get("ground_filter", {})
        z_min = z_min_of(gf)
        suffix_template = str(gf.get("suffix", SUFFIX_DEFAULT))
        gf_root = ref.kind_dir("filtered_pc")

    leaf_cfg = LeafIdentificationConfig(
        use_helios_classification=bool(vox.get("leaf_identification", {}).get("use_helios_classification", True)),
        leaf_keywords=tuple(vox.get("leaf_identification", {}).get("leaf_keywords", ["leaves", "leaf", "foliage", "needle"])),
        wood_keywords=tuple(vox.get("leaf_identification", {}).get("wood_keywords", ["twig", "bark", "branch", "wood", "stem", "trunk"])),
    )

    overwrite = bool(vox.get("overwrite", False))
    validate = bool(vox.get("validate", True))

    if "nor_source" in vox:
        _log.warning(
            "voxelize.nor_source=%r is deprecated and ignored. Both LAS "
            "fields ``number_of_returns`` and ``return_number`` are now "
            "stored side-by-side; toggle them with "
            "voxelize.store_number_of_returns / voxelize.store_return_number.",
            vox.get("nor_source"),
        )

    tasks: list[_Task] = []
    for pair in pairs:
        stand_dir = B.make_dirs(out_root / pair.stand_id)
        zarr_path = stand_dir / f"{pair.stand_id}.zarr"
        meta_path = stand_dir / f"{pair.stand_id}_voxel_meta.json"

        if pc_use_filtered:
            points_path = make_output_path(pair.points_path, gf_root / pair.stand_id, suffix_template, z_min=z_min)
            if not points_path.is_file():
                raise B.BuildError(f"[{pair.stand_id}] no filtered LAS at {points_path}: run filter-ground first "
                                   "(there is no raw-LAS fallback)")
        else:
            points_path = pair.points_path

        tasks.append(_Task(
            task_id=pair.stand_id,
            stand_id=pair.stand_id,
            mesh_path=pair.mesh_path,
            mtl_path=pair.mtl_path,
            points_path=points_path,
            out_zarr=zarr_path,
            out_meta=meta_path,
            resolution=float(vox.get("resolution", 1.0)),
            leaf_cfg=leaf_cfg,
            leaves_double_sided=bool(vox.get("leaves_double_sided", False)),
            mesh_face_chunk=int(vox.get("mesh_face_chunk", 200_000)),
            store_point_xyz=bool(vox.get("store_point_xyz", True)),
            store_number_of_returns=bool(vox.get("store_number_of_returns", True)),
            store_return_number=bool(vox.get("store_return_number", True)),
            zarr_chunk_xy=int(vox.get("zarr_chunk_xy", 32)),
            zarr_chunk_z=int(vox.get("zarr_chunk_z", 32)),
            zarr_compressor=str(vox.get("zarr_compressor", "blosc")),
            overwrite=overwrite,
            validate=validate,
            path_base=vd,
        ))

    if not tasks:
        _log.warning("no stands to voxelize")
        return 0
    B.check_writer(ref, rels=[ref.relativize(t_.out_meta) for t_ in tasks])

    # Voxelize is RAM-heavy (12 GB meshes possible). Default 'auto' but
    # clamped by max_workers (default 4) so we don't trip 400 GB box limits.
    max_workers_cap = int(vox.get("max_workers", 4))
    n_workers = resolve_num_workers(
        vox.get("num_workers", "auto"), len(tasks), max_workers=max_workers_cap,
    )
    _log.info(
        "voxelize: %d stand(s) with %d worker process(es) "
        "(overwrite=%s, validate=%s, max_workers_cap=%d)",
        len(tasks), n_workers, overwrite, validate, max_workers_cap,
    )

    log_dir = Path(args.log_dir)
    stand_dirs = tuple(f"voxels_1m/{t_.stand_id}/" for t_ in tasks)
    stores = tuple(f"voxels_1m/{t_.stand_id}/{t_.stand_id}.zarr/" for t_ in tasks)
    with B.stage_session(t, "voxelize", restores=lambda rel: rel.startswith(stores)) as sess:
        with stage_timer("voxelize"):
            results, failures = run_per_stand(
                _process, tasks, num_workers=n_workers, desc="voxelize",
            )

        bad = [r for r in results if r.get("validation_ok") is False]
        if bad:
            prob_path = ensure_dir(log_dir) / "voxel_validation_problems.json"
            prob_path.write_text(json.dumps(
                [{"stand_id": r.get("stand_id"),
                  "problems": r.get("validation_problems", []),
                  "n_points_nonfinite": r.get("n_points_nonfinite", 0),
                  "zarr_path": r.get("zarr_path")} for r in bad],
                indent=2,
            ))
            _log.error("voxel validation FAILED for %d stand(s); see %s",
                       len(bad), prob_path)
        elif validate:
            _log.info("voxel validation passed for all %d stand(s)", len(results))

        written: dict[str, str] = {}
        new = [r for r in results if not r.get("resumed")]
        for r in new:
            written[ref.relativize(out_root / r["stand_id"] / f"{r['stand_id']}_voxel_meta.json")] = "generated"
        if new:
            for rel in B.merge_union_index(ref, "voxels_1m/stands_index.parquet", pd.DataFrame(new),
                                           key="zarr_path", csv=True):
                written[rel] = "generated"
            _log.info("merged %d stand(s) into %s", len(new), out_root / "stands_index.parquet")
        B.finish_stage(t, written=written, event={"event": "voxelize", "by": "dl-lidar-lai-voxelize",
                                                  "stands": sorted(r["stand_id"] for r in new)},
                       payload=lambda rel: rel.startswith(stores),
                       scope=lambda rel: rel.startswith(stand_dirs), session=sess)

    if failures:
        fail_path = ensure_dir(log_dir) / "failures.json"
        fail_path.write_text(json.dumps(
            [{"stand_id": s, "error": e} for s, e in failures], indent=2,
        ))
        _log.error("voxelize: %d stand(s) failed; see %s", len(failures), fail_path)
        return 1

    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
