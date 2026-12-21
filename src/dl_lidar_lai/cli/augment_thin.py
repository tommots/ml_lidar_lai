"""CLI: random thinning augmentation (docs/WORKFLOW.md §6.2).

The config names ``dataset: {version[, root]}`` (a config without ``dataset.version`` is refused); for an explicit
stand list, the originals listed in the union index
``data/<version>/samples/samples_index.parquet`` (never a glob of a shared stand folder) are thinned into
``data/<version>/samples_thinned/<stand>/<sample>__thin-<PP>pct.npz`` through the no-clobber publish; the rng of each
output is seeded by (seed, 'thin', input file name, pct), so a file never depends on the subset. The rows go into the
union ``samples_thinned/samples_thinned_index.parquet`` (version-relative paths, sorted); the version records are
updated. A frozen version accepts only outputs listed in its regeneration oracle; in any version, an output listed
there (a derived file the tree lacks) is recorded only if it matches its oracle row. An existing file is never
rewritten. Version lock, environment guard.
"""
from __future__ import annotations

import sys
from pathlib import Path

from ..data import build as B
from ..preprocessing.thinning import thin_directory
from ..utils.logging_utils import get_logger
from ._common import base_parser, bootstrap

_log = get_logger(__name__)


def _process(t: dict) -> list[dict]:
    return thin_directory(
        Path(t["in_dir"]), Path(t["out_dir"]),
        remove_percent_list=t["remove_percent_list"],
        seed=t["seed"],
        resume=t["resume"],
        files=[Path(f) for f in t["files"]],
    )


def main() -> int:
    p = B.add_stage_args(base_parser("Random thinning augmentation (offline)."))
    args = p.parse_args()
    args.log_dir = args.log_dir or str(B.default_log_dir("augment_thin"))
    cfg = bootstrap(args)

    th = cfg.get("thinning", {})
    if not th.get("enabled", False):
        _log.warning("thinning.enabled = false; nothing to do")
        return 0
    t = B.stage_target(cfg, stands=args.stands, allow_env_drift=args.allow_env_drift, stages=("thinning",),
                       specs_root=args.specs_root)
    pcts = [int(x) for x in th.get("remove_percent_list", [10, 20, 30, 40, 50])]
    rc = B.run_augment_stage(
        cfg, t, kind="samples_thinned", block="thin", fn=_process,
        params={"remove_percent_list": pcts, "seed": int(cfg.get("seed", 1337)), "resume": bool(th.get("resume", True))},
        outputs_of=lambda f: [f"{f.stem}__thin-{q:02d}pct.npz" for q in pcts],
        num_workers=th.get("num_workers", "auto"), desc="thinning", log_dir=Path(args.log_dir))
    _log.info("thinning augmentation done (exit %d)", rc)
    return rc


if __name__ == "__main__":
    sys.exit(main())
