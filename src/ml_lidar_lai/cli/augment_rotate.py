"""CLI: yaw-rotation augmentation (docs/WORKFLOW.md §6.3).

The config names ``dataset: {version[, root]}`` (a config without ``dataset.version`` is refused); for an explicit
stand list, the originals listed in the union index
``data/<version>/samples/samples_index.parquet`` are rotated into
``data/<version>/samples_rotated/<stand>/<sample>__rot<AAA>.npz`` through the no-clobber publish (resume keeps an
existing output only if it opens). The rows go into the union ``samples_rotated/samples_rotated_index.parquet``
(version-relative paths, sorted); the version records are updated. A frozen version accepts only outputs listed in
its regeneration oracle; in any version, an output listed there (a derived file the tree lacks) is recorded only if
it matches its oracle row. An existing file is never rewritten. Version lock, environment guard.
"""
from __future__ import annotations

import sys
from pathlib import Path

from ..data import build as B
from ..preprocessing.rotate import rotate_directory
from ..utils.logging_utils import get_logger
from ._common import base_parser, bootstrap

_log = get_logger(__name__)


def _process(t: dict) -> list[dict]:
    return rotate_directory(
        Path(t["in_dir"]), Path(t["out_dir"]),
        angles_deg=t["angles_deg"], resume=t["resume"],
        files=[Path(f) for f in t["files"]],
    )


def main() -> int:
    p = B.add_stage_args(base_parser("Yaw-rotation augmentation (offline)."))
    args = p.parse_args()
    args.log_dir = args.log_dir or str(B.default_log_dir("augment_rotate"))
    cfg = bootstrap(args)

    r = cfg.get("rotate", {})
    if not r.get("enabled", False):
        _log.warning("rotate.enabled = false; nothing to do")
        return 0
    t = B.stage_target(cfg, stands=args.stands, allow_env_drift=args.allow_env_drift, stages=("rotate",),
                       specs_root=args.specs_root)
    angles = [int(a) for a in r.get("angles_deg", [90, 180, 270])]
    rc = B.run_augment_stage(
        cfg, t, kind="samples_rotated", block="rotate", fn=_process,
        params={"angles_deg": angles, "resume": bool(r.get("resume", True))},
        outputs_of=lambda f: [f"{f.stem}__rot{a:03d}.npz" for a in angles],
        num_workers=r.get("num_workers", "auto"), desc="rotate", log_dir=Path(args.log_dir))
    _log.info("rotation augmentation done (exit %d)", rc)
    return rc


if __name__ == "__main__":
    sys.exit(main())
