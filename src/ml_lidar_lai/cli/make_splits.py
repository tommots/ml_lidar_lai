"""CLI: stand-level train/val/test split of a data root outside the layout (docs/WORKFLOW.md §7).

The lists of a synthetic subset are built by ``ml-lidar-lai-subset build`` from its spec
(``configs/datasets/<v>/<subset>.yaml``: rule + pinned assignment), so this CLI refuses a config that names
``dataset: {version, ...}`` (a subset spec exists or is to be written: use ``ml-lidar-lai-subset draft`` / ``build``)
and an ``output_root`` that is a legacy root (read-only). It writes splits only for an ``output_root`` outside every
data root; there, a resume never places stands that appeared on disk into a split (``allow_new_stands`` is off) and
the list file is replaced by a new inode, never rewritten in place.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from ..data import build as B
from ..data import layout as L
from ..data import specs as S
from ..splits.stand_split import build_splits
from ..training.inputs import data_roots
from ..utils.logging_utils import get_logger
from ._common import base_parser, bootstrap

_log = get_logger(__name__)


def main() -> int:
    args = base_parser("Build leakage-free stand-level splits across all sample variant dirs.").parse_args()
    args.log_dir = args.log_dir or str(B.default_log_dir("make_splits"))
    cfg = bootstrap(args)

    ds = cfg.get("dataset")
    if isinstance(ds, dict) and ds.get("version"):
        p = S.subset_spec_path(str(ds["version"]), str(ds.get("subset") or "all_stands"))
        state = "exists" if p.is_file() else "is the spec to write"
        raise B.Refused(f"make-splits does not write subsets of the layout ({p} {state}): use "
                        "ml-lidar-lai-subset draft/build")
    output_root = Path(cfg["output_root"])
    if L.is_legacy_path(output_root):
        raise B.Refused(f"output_root {output_root} is a legacy root (read-only)")
    B.check_root(output_root)
    # The output_root lies outside every data root (a version folder there would get an unlisted
    # samples/splits.json).
    real = os.path.realpath(os.path.abspath(output_root))
    for base in sorted({os.path.realpath(b) for b in (*B.PROTECTED_DATA_ROOTS, L.data_root(), *data_roots())}):
        if real == base or real.startswith(base.rstrip(os.sep) + os.sep):
            raise B.Refused(f"output_root {output_root} lies in the data root {base}: synthetic subsets there are "
                            "built by ml-lidar-lai-subset draft/build")
    sm = cfg["samples"]
    sp = cfg["splits"]
    variant_subdirs = sp.get("variant_subdirs") or [sm.get("output_subdir", "samples")]
    roots = [output_root / sub for sub in variant_subdirs]
    out_path = output_root / sm.get("output_subdir", "samples") / sp.get("output_file", "splits.json")

    build_splits(
        sample_roots=roots,
        ratios=sp["ratios"],
        seed=int(cfg.get("seed", 1337)),
        out_path=out_path,
        resume=bool(sp.get("resume", True)),
    )
    _log.info("splits written to %s", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
