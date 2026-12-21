"""CLI: restore the missing ECOSENSE sample files (uncut and ground-cut) from the LiDAR cubes, or record the
checksum lists and the content fingerprints of complete sample folders.

    ml-lidar-lai-ecosense-restore --config configs/ecosense.yaml                    # dry run: missing files, problems
    ml-lidar-lai-ecosense-restore --config configs/ecosense.yaml --check-present 20 # read-only: 20 files per folder
    ml-lidar-lai-ecosense-restore --config configs/ecosense.yaml --apply --workers 8
    ml-lidar-lai-ecosense-restore --config configs/ecosense.yaml --apply --folders cut   # cut samples only
    ml-lidar-lai-ecosense-restore --config configs/ecosense.yaml --record           # once, on complete folders
    ml-lidar-lai-ecosense-restore --config configs/ecosense.yaml --record-content   # once, on complete folders

See :mod:`ml_lidar_lai.validation.ecosense_restore` for the contract. A regenerated file is accepted by its bytes,
or by its content when the bytes differ (``--exact``: by its bytes only). Exit codes: 0 done (or nothing to do), 1 a
``--check-present`` file is not accepted, 2 a regenerated file is not accepted or a cube failed, 3 refused
(problems in the dry run, or nothing written).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from ..data import build as B
from ..utils.logging_utils import get_logger
from ..validation import ecosense_restore as R
from ._common import base_parser, bootstrap

_log = get_logger(__name__)


def _check_present_arg(v: str) -> int | str:
    if v == "all":
        return "all"
    n = int(v)
    if n < 1:
        raise ValueError("--check-present needs a positive count or 'all'")
    return n


def main() -> int:
    p = base_parser("Restore the missing ECOSENSE sample files from the LiDAR cubes, or record complete folders.")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--dry-run", action="store_true", help="report only (the default)")
    g.add_argument("--apply", action="store_true", help="restore the missing files")
    g.add_argument("--record", action="store_true",
                   help="write env.json, files.sha256 and records.sha256 of each complete folder (once)")
    g.add_argument("--record-content", action="store_true",
                   help="write content.jsonl.gz, the content fingerprints of each complete folder (once)")
    p.add_argument("--folders", default="uncut,cut",
                   help="comma list of uncut, cut (default both; 'cut' alone computes the uncut files in the "
                        "temporary folder only)")
    p.add_argument("--workers", type=int, default=1, help="cubes processed in parallel (default 1)")
    p.add_argument("--check-present", type=_check_present_arg, default=None, metavar="N|all",
                   help="read-only: regenerate N random present files per folder (or all) and compare them")
    p.add_argument("--sample-seed", type=int, default=0, help="seed of the --check-present selection")
    p.add_argument("--exact", action="store_true",
                   help="accept a regenerated file only with its listed sha256, not by its content")
    p.add_argument("--tmp-dir", default=None, help="folder for the temporary per-cube files (default: the system's)")
    p.add_argument("--report", default=None, help="write the result as JSON to this file")
    args = p.parse_args()
    cfg = bootstrap(args)
    folders = tuple(s.strip() for s in args.folders.split(",") if s.strip())
    bad = [f for f in folders if f not in R.FOLDERS]
    if bad:
        _log.error("--folders: unknown %s (use %s)", bad, ", ".join(R.FOLDERS))
        return 3
    try:
        if args.record:
            res = R.record(cfg, folders, workers=max(1, args.workers))
        elif args.record_content:
            res = R.record_content(cfg, folders, workers=max(1, args.workers))
        else:
            res = R.restore(cfg, folders=folders, apply=args.apply, workers=args.workers,
                            check_present=args.check_present, sample_seed=args.sample_seed, tmp_dir=args.tmp_dir,
                            exact=args.exact)
    except B.Refused as e:
        _log.error("refused: %s", e)
        return 3
    except R.RestoreError as e:
        _log.error("%s", e)
        return 2
    _print(res)
    if args.report:
        Path(args.report).write_text(json.dumps(res, indent=1, default=str) + "\n")
    if args.record or args.record_content:
        return 0
    cp = res.get("check_present")
    if cp and cp["n_failures"]:
        return 1
    if not args.apply and res.get("problems"):
        return 3
    return 0


def _print(res: dict) -> None:
    if res.get("action") is None:          # --record, --record-content
        for key, r in res.items():
            if "records" in r:
                print(f"{key}: recorded {r['payload_files']} payload file(s) ({r['payload_bytes'] / 1e9:.2f} GB) "
                      f"and {len(r['records'])} record(s) in {r['folder']}")
            else:
                print(f"{key}: content record of {r['files']} file(s) ({r['record_bytes'] / 1e6:.1f} MB) in "
                      f"{r['folder']}")
        return
    for key, r in res["per_folder"].items():
        line = (f"{key}: {r['listed']} listed, {r['present']} present, {r['missing']} missing  ({r['folder']})")
        print(line)
        if not r.get("content_record"):
            print(f"  no {R.CONTENT_NAME}: a regenerated file is accepted only with its listed sha256")
        if r["unlisted"]:
            print(f"  {r['unlisted']} payload file(s) not in files.sha256 (left as they are)")
        if r["records_missing"]:
            print(f"  records missing (never restored): {', '.join(r['records_missing'])}")
        if r["env_drift"]:
            print(f"  environment differs from the recorded one: {r['env_drift']} (the sha256 check still decides)")
    print(f"cubes to read: {res['cubes_to_read']}")
    for pr in res["problems"][:20]:
        print(f"PROBLEM {pr}")
    if len(res["problems"]) > 20:
        print(f"... {len(res['problems']) - 20} more problem(s)")
    cp = res.get("check_present")
    if cp:
        print(f"check-present: {cp['accepted']} of {cp['checked']} file(s) accepted ({_levels(cp)}), "
              f"{cp['n_failures']} cube(s) failed" + (f": {cp['failures'][:3]}" if cp["failures"] else ""))
    if res["action"] == "restore":
        print(f"restored {res.get('restored', 0)} file(s): {res.get('restored_per_folder', {})}"
              + (f" ({_levels(res['levels'])})" if res.get("levels") else ""))
    elif any(r["missing"] for r in res["per_folder"].values()) and not res["problems"]:
        print("apply: ml-lidar-lai-ecosense-restore --config <config> --apply [--workers N]")


def _levels(c: dict) -> str:
    return (f"{c['bytes']} by bytes, {c['content']} by content, {c['equivalent']} equivalent, largest relative "
            f"deviation {c['max_rel_dev']:.2g}")


if __name__ == "__main__":
    sys.exit(main())
