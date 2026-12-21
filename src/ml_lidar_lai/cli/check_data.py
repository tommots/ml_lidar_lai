"""CLI: verify mesh ↔ scan pairing by filename only.

Intentionally cheap: we only confirm that every stand sub-folder under
``mesh_root`` has a matching sub-folder under ``scan_root`` containing the
expected mesh / point-cloud files. We do not open the meshes or compare
bounding boxes — those OBJ files can be multiple GB each and the spatial
overlap is implied by construction (synthetic scans are simulated from the
mesh in the same coordinate frame).

The config names ``dataset: {version[, root]}`` (a config without ``dataset.version`` is refused). The pairing is
checked for an explicit stand list, with the scan run pinned by the version's stands table (``scan_dir``). The version
record ``data/<version>/checks/paired_stands.json`` is a union per stand: a run for some stands never drops the
others. Problems go
to the log and ``<log dir>/discovery_problems.json``; with ``--no-record`` nothing is written into the version.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from ..data import build as B
from ..utils.io import discover_stands, ensure_dir
from ..utils.logging_utils import get_logger
from ..utils.resources import stage_timer
from ._common import base_parser, bootstrap

_log = get_logger(__name__)
PAIRED = "checks/paired_stands.json"


def main() -> int:
    p = B.add_stage_args(base_parser("Verify mesh ↔ scan filename pairing."))
    p.add_argument("--no-record", action="store_true", help="check only; write nothing into the version")
    args = p.parse_args()
    args.log_dir = args.log_dir or str(B.default_log_dir("check_data"))
    cfg = bootstrap(args)
    t = B.stage_target(cfg, stands=args.stands, allow_env_drift=args.allow_env_drift, upstream=True,
                       specs_root=args.specs_root)
    if not args.no_record:
        # a frozen version takes only files of its regeneration oracle (paired_stands.json is none): use --no-record
        B.check_writer(t.ref, rels=[PAIRED])

    with stage_timer("discover_stands"):
        pairs, problems = discover_stands(
            mesh_root=cfg["mesh_root"],
            scan_root=cfg["scan_root"],
            mesh_filename=cfg.get("mesh_filename", "forest_combined.obj"),
            mtl_filename=cfg.get("mtl_filename", "forest_combined.mtl"),
            points_glob=cfg.get(
                "points_glob",
                "**/combined/combined_points_classified.la[sz]",
            ),
            include=t.stands,
            pinned_scan_dirs=t.scan_dirs or None,
        )
    missing = sorted(set(t.stands) - {pp.stand_id for pp in pairs})
    problems = list(problems) + [f"{s}: not paired" for s in missing if not any(q.startswith(s) for q in problems)]

    _log.info("paired stands: %d; discovery issues: %d", len(pairs), len(problems))
    for q in problems:
        _log.warning("discovery issue: %s", q)
    log_dir = ensure_dir(Path(args.log_dir))
    (log_dir / "discovery_problems.json").write_text(json.dumps(problems, indent=2))
    if not args.no_record and pairs:
        with B.stage_session(t, "check-data") as sess:
            rel = B.merge_json_list(t.ref, PAIRED,
                                    [{"stand_id": pp.stand_id, "mesh_path": str(pp.mesh_path),
                                      "points_path": str(pp.points_path)} for pp in pairs], key="stand_id")
            B.finish_stage(t, written={rel: "generated"}, event={"event": "check-data", "by": "ml-lidar-lai-check-data",
                                                                  "stands": sorted(pp.stand_id for pp in pairs)},
                           session=sess)
    _log.info("paired: %d, problems: %d", len(pairs), len(problems))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
