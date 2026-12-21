"""CLI: label-consistent z-shift of every stand (docs/WORKFLOW.md §6.1; off by default).

Points and the ground-truth profile move up together by an even number of
meters (``preprocessing/zshift.py``: returns ``+delta_z``, the profile
``delta_z / 2`` bins of 2 m up and zero-filled below, ``total_lai`` and the
origins unchanged). See ``docs/DESIGN.md §3``.

This CLI shifts every stand of a version -- the TEST stands included -- so its
output is not a training set on its own. The supported route to the z-shift
training data (tall train/val stands only, test split unchanged, separate probe
set) is a z-shift subset: ``ml-lidar-lai-subset build`` (planner and compute in
``preprocessing/zshift.py``, ``scripts/make_zshift_dataset.py``).

This CLI never writes into a version.
The base folder ``data/<v>/samples_zshift`` is shared by every z-shift subset and
holds one planned delta per footprint; this CLI's draws (another candidate set)
would mix into it. It reads ``data/<version>/samples/<stand>/`` (config
``dataset: {version[, root]}``; a config without ``dataset.version`` is refused) and writes into
``--out DIR`` (required; outside every data root).

Inputs:  ``configs/augment.yaml :: zshift`` (``enabled``, ``delta_z_list``,
         ``per_sample_random``, ``resume``, ``num_workers``)
         and the sample NPZs under ``data/<version>/samples/<stand>/``.
Outputs: ``<out>/samples_zshift_cli/<stand>/<sample>__zshift+<D>m.npz``
         and ``<out>/samples_zshift_cli/samples_zshift_index.parquet``
         (+ ``failures.json`` if a stand failed).
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ..data import build as B
from ..data import layout as L
from ..preprocessing.zshift import shift_directory, validate_delta_z
from ..utils.io import ensure_dir
from ..utils.logging_utils import get_logger
from ..utils.resources import stage_timer
from ._common import base_parser, bootstrap
from ._pool import resolve_num_workers, run_per_stand

_log = get_logger(__name__)

# Fallbacks = configs/augment.yaml :: zshift (even meters: whole 2 m bins).
DEFAULT_DELTA_Z_LIST = [2, 4, 6, 8]
DEFAULT_PER_SAMPLE_RANDOM = True


@dataclass
class _Task:
    task_id: str
    in_dir: str
    out_dir: str
    delta_z_list: list
    per_sample_random: bool
    seed: int
    resume: bool


def _process(t: _Task) -> list[dict]:
    return shift_directory(
        Path(t.in_dir), Path(t.out_dir),
        delta_z_list=t.delta_z_list,
        per_sample_random=t.per_sample_random,
        seed=t.seed,
        resume=t.resume,
    )


OUT_SUBDIR = "samples_zshift_cli"     # never the shared base folder samples_zshift


def main() -> int:
    p = base_parser(
        "Label-consistent z-shift of EVERY stand, test stands included: points and "
        "profile move together (default OFF; training data: ml-lidar-lai-subset build of a z-shift subset)."
    )
    p.add_argument("--out", required=True, help="output folder (outside every data root)")
    args = p.parse_args()
    args.log_dir = args.log_dir or str(B.default_log_dir("augment_zshift"))
    cfg = bootstrap(args)
    out_base = B.refuse_out_in_data(args.out)
    if not (isinstance(cfg.get("dataset"), dict) and cfg["dataset"].get("version")):
        raise B.Refused("augment-zshift reads a version: dataset: {version[, root]} (a legacy output_root is refused)")
    ref = L.ref_from_cfg(cfg)

    z = cfg.get("zshift", {})
    if not z.get("enabled", False):
        _log.warning("zshift.enabled = false; nothing to do")
        return 0

    seed = int(cfg.get("seed", 1337))
    resume = bool(z.get("resume", True))
    delta_z_list = list(z.get("delta_z_list", DEFAULT_DELTA_Z_LIST))
    per_sample_random = bool(z.get("per_sample_random", DEFAULT_PER_SAMPLE_RANDOM))

    # Fail before any work: every shift must move the profile by whole bins.
    bin_h = int(cfg.get("samples", {}).get("prediction_size_z", 2))
    for d in delta_z_list:
        try:
            validate_delta_z(d, bin_h)
        except ValueError as e:
            _log.error("zshift.delta_z_list %s: %s", delta_z_list, e)
            return 2

    samples_root = ref.kind_dir("samples")
    out_root = ensure_dir(out_base / OUT_SUBDIR)
    stands = sorted([d for d in samples_root.iterdir() if d.is_dir()])
    if not stands:
        _log.error("no per-stand sample folders under %s", samples_root)
        return 2
    _log.warning("zshift: shifting EVERY stand under %s (test stands included) -> %s; the "
                 "z-shift training data is a z-shift subset (ml-lidar-lai-subset build) instead",
                 samples_root, out_root)

    tasks = [
        _Task(
            task_id=s.name,
            in_dir=str(s),
            out_dir=str(ensure_dir(out_root / s.name)),
            delta_z_list=list(delta_z_list),
            per_sample_random=per_sample_random,
            seed=seed,
            resume=resume,
        )
        for s in stands
    ]
    n_workers = resolve_num_workers(z.get("num_workers", "auto"), len(tasks))
    _log.info("zshift: %d stands with %d worker process(es) (deltas=%s m, per_sample_random=%s, "
              "resume=%s)", len(tasks), n_workers, delta_z_list, per_sample_random, resume)

    all_records: list[dict] = []
    with stage_timer("zshift"):
        results, failures = run_per_stand(_process, tasks, num_workers=n_workers, desc="zshift")
        for recs in results:
            all_records.extend(recs)

    if all_records:
        df = pd.DataFrame(all_records)
        df.to_parquet(out_root / "samples_zshift_index.parquet", index=False)
    if failures:
        (out_root / "failures.json").write_text(json.dumps(
            [{"stand_id": s, "error": e} for s, e in failures], indent=2))
        _log.error("%d stand(s) failed, see %s/failures.json", len(failures), out_root)
    _log.info("z-shift done: %d samples -> %s", len(all_records), out_root)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
