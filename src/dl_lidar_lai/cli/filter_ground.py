"""CLI: ground filter (docs/WORKFLOW.md §3).

Writes ``data/<version>/filtered_pc/<stand>/<stem><suffix>.las`` for an explicit stand list: the config names
``dataset: {version[, root]}`` (a config without ``dataset.version`` is refused), the scan run of each
stand is the one pinned in the version's stands table (``scan_dir``), outputs go through the no-clobber publish
(an existing file is kept, never rewritten in place; ``overwrite`` keeps the old one as ``<name>.replaced-<utc>``),
``filtered_pc/ground_filter_stats.json`` is merged per stand with version-relative ``out_path``, and the version
records are updated (VERSION.json append log). Runs under the version lock and the environment guard.
"""
from __future__ import annotations

import sys
from pathlib import Path

from tqdm import tqdm

from ..data import build as B
from ..preprocessing.ground_filter import filter_las_file, make_output_path, zmin_filter
from ..utils.io import discover_stands
from ..utils.logging_utils import get_logger
from ..utils.resources import stage_timer
from ._common import base_parser, bootstrap

_log = get_logger(__name__)
SUFFIX_DEFAULT = "_zmin{z_min:d}m"      # the one default of filter-ground and voxelize


def z_min_of(gf: dict) -> int:
    z_min_raw = gf.get("z_min", 1)
    if not (isinstance(z_min_raw, (int, float)) and float(z_min_raw) > 0
            and abs(float(z_min_raw) - round(float(z_min_raw))) < 1e-9):
        raise ValueError(
            f"ground_filter.z_min must be a positive integer (in meters), "
            f"got {z_min_raw!r}. Required so the ground-truth profile can be "
            f"deterministically zeroed below z_min (docs/DESIGN.md §3)."
        )
    return int(round(float(z_min_raw)))


def pairs_for(cfg: dict, t: B.StageTarget):
    """The stand pairs of the explicit stand list, scans pinned to the stands table's scan_dir (fatal if one is
    missing)."""
    pairs, problems = discover_stands(
        mesh_root=cfg["mesh_root"],
        scan_root=cfg["scan_root"],
        mesh_filename=cfg.get("mesh_filename", "forest_combined.obj"),
        mtl_filename=cfg.get("mtl_filename", "forest_combined.mtl"),
        points_glob=cfg.get("points_glob", "**/combined/combined_points_classified.la[sz]"),
        include=t.stands,
        pinned_scan_dirs=t.scan_dirs or None,
    )
    missing = sorted(set(t.stands) - {p.stand_id for p in pairs})
    if missing:
        raise B.BuildError(f"{len(missing)} stand(s) of the explicit list not paired: {missing[:3]} ({problems[:3]})")
    return pairs


def main() -> int:
    p = B.add_stage_args(base_parser("Remove near-ground points from each combined LAS/LAZ."))
    args = p.parse_args()
    args.log_dir = args.log_dir or str(B.default_log_dir("filter_ground"))
    cfg = bootstrap(args)

    if not (cfg.get("ground_filter") or {}).get("enabled", True):
        _log.warning("ground_filter.enabled = false; nothing to do")
        return 0
    # z_min and suffix are taken from the version contract (a differing config value is refused)
    t = B.stage_target(cfg, stands=args.stands, allow_env_drift=args.allow_env_drift, stages=("ground_filter",),
                       upstream=True, specs_root=args.specs_root)
    ref = t.ref
    gf = cfg["ground_filter"]
    z_min = z_min_of(gf)
    suffix_template = str(gf.get("suffix", SUFFIX_DEFAULT))
    overwrite = bool(gf.get("overwrite", False))
    if overwrite:
        # a recorded version never replaces a name (version contract: a changed base needs a new version)
        raise B.Refused(f"ground_filter.overwrite: {ref.version} is a recorded version (checks/files.sha256); its "
                        "names are immutable, a changed base is a new version")
    pairs = pairs_for(cfg, t)
    out_root = ref.kind_dir("filtered_pc")
    outs = {pair.stand_id: make_output_path(pair.points_path, out_root / pair.stand_id, suffix_template, z_min=z_min)
            for pair in pairs}
    B.check_writer(ref, rels=[ref.relativize(o) for o in outs.values()])

    keep = zmin_filter(z_min)
    stats = []
    failed = []
    out_rels = {ref.relativize(o) for o in outs.values()}
    with B.stage_session(t, "filter-ground", restores=out_rels.__contains__) as sess, stage_timer("ground_filter"):
        for pair in tqdm(pairs, desc="ground filter"):
            B.make_dirs(out_root / pair.stand_id)
            out_path = outs[pair.stand_id]
            try:
                s = filter_las_file(pair.points_path, out_path, keep_mask_fn=keep, overwrite=overwrite)
            except Exception as e:
                _log.exception("ground filter failed for %s: %s", pair.stand_id, e)
                failed.append(pair.stand_id)
                continue
            s["out_path"] = ref.relativize(out_path)
            if not s.get("skipped"):
                stats.append(s)
        written = {}
        if stats:
            written[B.merge_json_list(ref, "filtered_pc/ground_filter_stats.json", stats, key="out_path")] = "generated"
        B.finish_stage(t, written=written, event={"event": "filter-ground", "stands": [s["out_path"] for s in stats],
                                                  "by": "dl-lidar-lai-filter-ground"},
                       payload=out_rels, session=sess)
    _log.info("ground filter complete: %d files written under %s (%d failed)", len(stats), out_root, len(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
