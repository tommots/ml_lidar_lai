"""CLI: extract flexible training samples (docs/WORKFLOW.md §5).

The config names ``dataset: {version[, root]}`` (a config without ``dataset.version`` is refused); samples of an
explicit stand list go to ``data/<version>/samples/<stand>/`` from
``data/<version>/voxels_1m/<stand>/<stand>.zarr`` (a missing store is an error, never a silent skip), every NPZ through
the no-clobber publish, ``_records.jsonl`` once per stand (version-relative paths), the rows merged into the union
``samples/samples_index.{parquet,csv}`` (sorted by path), failures into the log folder, and the version records
updated. Version lock and environment guard.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ..data import build as B
from ..preprocessing.samples import SampleSpec, write_samples_for_stand
from ..utils.io import ensure_dir
from ..utils.logging_utils import get_logger
from ..utils.resources import stage_timer
from ._common import base_parser, bootstrap
from ._pool import resolve_num_workers, run_per_stand

_log = get_logger(__name__)


@dataclass
class _Task:
    stand_id: str
    zarr_path: str
    out_dir: str
    spec_kwargs: dict
    resume: bool
    path_base: str | None = None
    task_id: str = field(init=False)

    def __post_init__(self) -> None:
        self.task_id = self.stand_id


def _process(t: _Task) -> tuple[str, list[dict]]:
    """Worker body. Thread caps already enforced by the pool initializer."""
    spec = SampleSpec(**t.spec_kwargs)
    recs = write_samples_for_stand(
        stand_id=t.stand_id,
        zarr_path=Path(t.zarr_path),
        out_dir=Path(t.out_dir),
        spec=spec,
        resume=t.resume,
        path_base=Path(t.path_base) if t.path_base else None,
    )
    return t.stand_id, recs


def main() -> int:
    p = B.add_stage_args(base_parser("Cut training samples from the 1 m base voxels."))
    args = p.parse_args()
    args.log_dir = args.log_dir or str(B.default_log_dir("make_samples"))
    cfg = bootstrap(args)
    t = B.stage_target(cfg, stands=args.stands, allow_env_drift=args.allow_env_drift,
                       stages=("samples", "ground_filter"), specs_root=args.specs_root)
    ref = t.ref

    sm = cfg["samples"]

    # ---- 2.1: resolve ground-truth zero-out below ground-filter cutoff ----
    zero_below_raw = sm.get("zero_profile_below_z_min_m", "from_preprocess")
    if zero_below_raw == "from_preprocess":
        gf = cfg.get("ground_filter", {}) or {}
        if gf.get("enabled", True):
            ground_z_min_m = int(round(float(gf.get("z_min", 0))))
        else:
            ground_z_min_m = 0
    else:
        ground_z_min_m = int(round(float(zero_below_raw)))
    if ground_z_min_m > 0:
        _log.info(
            "GT profile will be zeroed below world-z = %d m to match the "
            "ground-filter cutoff (input/target consistency).", ground_z_min_m,
        )

    spec_kwargs = dict(
        context_size_xy=int(sm["context_size_xy"]),
        prediction_size_xy=int(sm["prediction_size_xy"]),
        prediction_size_z=int(sm["prediction_size_z"]),
        stride_xy=int(sm["stride_xy"]),
        max_height_m=int(sm["max_height_m"]),
        min_points_per_sample=int(sm.get("min_points_per_sample", 0)),
        drop_if_no_leaf_in_context=bool(sm.get("drop_if_no_leaf_in_context", False)),
        ground_z_min_m=ground_z_min_m,
    )
    _log.info("sample spec: %s", SampleSpec(**spec_kwargs))

    vox_root = ref.kind_dir("voxels_1m")
    samples_root = B.make_dirs(ref.kind_dir("samples"))
    resume = bool(sm.get("resume", True))
    if resume:
        _log.info("resume mode ON: stands with completed NPZ + sidecar will be skipped.")
    if not bool(sm.get("per_stand_subdir", True)):
        raise B.Refused("samples.per_stand_subdir: false does not fit the layout (<kind>/<stand>/<file>)")

    zarr_paths = [vox_root / s / f"{s}.zarr" for s in t.stands]
    missing = [z for z in zarr_paths if not z.is_dir()]
    if missing:
        _log.error("%d stand(s) have no voxel store, e.g. %s; run voxelize first.", len(missing), missing[0])
        return 2

    n_workers = resolve_num_workers(sm.get("num_workers", "auto"), len(zarr_paths))
    _log.info("processing %d stands with %d worker process(es)", len(zarr_paths), n_workers)

    tasks: list[_Task] = []
    for zp in zarr_paths:
        stand_id = zp.stem
        out_dir = B.make_dirs(samples_root / stand_id)
        tasks.append(_Task(
            stand_id=stand_id, zarr_path=str(zp), out_dir=str(out_dir),
            spec_kwargs=spec_kwargs, resume=resume, path_base=str(ref.version_dir),
        ))
    B.check_writer(ref, rels=[f"samples/{t_.stand_id}/_records.jsonl" for t_ in tasks])

    stand_dirs = tuple(f"samples/{t_.stand_id}/" for t_ in tasks)
    own_npz = lambda rel: rel.startswith(stand_dirs) and rel.endswith(".npz")  # noqa: E731
    with B.stage_session(t, "make-samples", restores=own_npz) as sess:
        before = B.read_records(ref.version_dir / B.RECORDS_FILE) if (ref.version_dir / B.RECORDS_FILE).is_file() \
            else {}
        with stage_timer("make_samples"):
            results, failures = run_per_stand(
                _process, tasks, num_workers=n_workers, desc="samples",
                label_for=lambda t_: t_.stand_id,
            )

        all_records: list[dict] = []
        for _stand_id, recs in results:
            all_records.extend(recs)

        written: dict[str, str] = {}
        for t_ in tasks:
            rel = f"samples/{t_.stand_id}/_records.jsonl"
            p_ = ref.version_dir / rel
            if p_.is_file() and (rel not in before or before[rel][1] != B.sha256_file(p_)):
                written[rel] = "generated"
        if all_records:
            df = pd.DataFrame(all_records)
            for rel in B.merge_union_index(ref, "samples/" + sm.get("metadata_file", "samples_index.parquet"), df,
                                           key="path", csv=True):
                written[rel] = "generated"
            _log.info(
                "indexed %d samples (%d stands) | mean LAI=%.3f, median n_points=%d",
                len(df), df["stand_id"].nunique(),
                float(df["total_lai"].mean()), int(df["n_points"].median()),
            )
        else:
            _log.warning("no samples written")
        B.finish_stage(t, written=written, event={"event": "make-samples", "by": "ml-lidar-lai-make-samples",
                                                  "stands": sorted(t_.stand_id for t_ in tasks)},
                       payload=own_npz,
                       scope=lambda rel: rel.startswith(stand_dirs), session=sess)

    if failures:
        fpath = ensure_dir(Path(args.log_dir)) / "failures.json"
        fpath.write_text(json.dumps([{"stand_id": s, "error": e} for s, e in failures], indent=2))
        _log.error("%d stand(s) failed, see %s", len(failures), fpath)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
