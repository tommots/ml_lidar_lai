#!/usr/bin/env python
"""The v2 synthetic datasets: the v1 datasets rebuilt from the pulse10 re-scans.

Why
---
The HELIOS++ default detector resolves returns 0.39 m apart, while the DJI Zenmuse L2 resolves
none closer than ~1.1 m. A 10 ns pulse with a 2.5 ns echo window reproduces the L2. All 73 stands
were re-scanned with it. The v2 datasets are the v1 datasets with only the scans changed: same
meshes, stands, settings and split assignment. A retraining on them measures the effect of the
dead zone on the transfer.

Definitions
-----------
v2 is one dataset version, data/v2/ (one base per kind, shared by its subsets); what a subset
holds is its spec in git (docs/DATA.md §3):

    configs/datasets/v2.yaml                 upstream roots (flat MESH_ROOT, SCAN_ROOT), scan
                                             setting, stage settings, env pins, the subsets
    configs/datasets/v2/stands.csv           one row per stand (foliage %, height, scan run, ...)
    configs/datasets/v2/<subset>.yaml        rule + pinned split assignment (foliage_max75:
                                             foliage_pct <= 75, 51 stands; all_stands: True, 73),
                                             or extends + zshift (the z-shift children)

The build configs of the two base subsets, configs/generated/v2/v2_<dataset>.yaml, are fixed
records (configs/generated/README.md); the build records (checks/v2_scans.json, v2_verify.json,
v2_build_done.json) are under data/v2/_internal/records/, and the version contract does not
allow rebuilding the base (docs/DATA.md §4). The commands are read-only:

    show     [SUBSET ...]   the specs: stands per split, the scan run of every stand (stands.csv)
    scans    SUBSET         are the subset's scans in SCAN_ROOT finished and verified (rescan_ok.json,
                            pulse10, hook confirmed, exactly one run per stand)?
                            exit 0 = ready, 3 = not yet, 1 = a problem
    configs  [DATASET ...]  check that the fixed configs/generated/v2/<dataset>.yaml equal the
                            specs (stands, split assignment, roots, scan setting, stage settings);
                            writes nothing (--force is refused)
    verify   SUBSET         dl-lidar-lai-subset verify --version v2 --subset SUBSET (read only;
                            checks/v2_verify.json is never rewritten)
    done     SUBSET         exit 0 if the subset is built (or frozen) and data/v2/subsets/<s>/
                            subset.json holds its current spec; 3 = not built; 1 = another spec
    paired, seed-splits     not available (the base is not rebuilt): exit 1 with a note

SUBSET is a subset of v2 (foliage_max75, all_stands, foliage_max75_zshift, all_stands_zshift);
the alias names v2_foliage_max75 and v2_all_stands are accepted (layout.LEGACY_ROOTS).
The data root is $DL_LIDAR_LAI_DATA_ROOT or REPO/data (dl_lidar_lai.data.layout).
"""
from __future__ import annotations

import argparse
import fcntl
import json
import subprocess
import sys
from pathlib import Path

import yaml

from dl_lidar_lai.data import layout as L
from dl_lidar_lai.data import specs as S

REPO = Path(__file__).resolve().parents[1]
VERSION = "v2"
CFG_DIR = REPO / "configs" / "generated" / "v2"          # fixed build configs (configs/generated/README.md)
RESCAN_LOG_DIR = REPO / "experimental" / "penetration_test" / "rescan" / "logs"

LAS_REL = Path("combined") / "combined_points_classified.las"
HOOK_MARKER = "[pentest hook]"
SPLITS = L.SPLITS
# QA flags that mean the detector setting did not take effect (stop); the third QA flag
# ("canopy returns per pulse not reduced") is reported but does not stop the build.
QA_FATAL = ("dead zone too short", "too many close returns")
# the fixed build configs of the two base subsets (configs/generated/v2/<alias name>.yaml)
FROZEN_CONFIGS = {"v2_foliage_max75": "foliage_max75", "v2_all_stands": "all_stands"}
RETIRED = {
    "paired": "the scan record of every v2 stand is data/v2/checks/v2_scans.json and stands.csv "
              "(scan_run, scan_dir); the pairing is part of the version build",
    "seed-splits": "the split assignment is pinned in configs/datasets/v2/<subset>.yaml; "
                   "dl-lidar-lai-subset build writes a new subset's lists",
}


# =============================================================================
# helpers
# =============================================================================

class Fail(Exception):
    pass


def version_spec() -> dict:
    try:
        return S.load_version(VERSION)
    except S.SpecError as exc:
        raise Fail(str(exc)) from None


def subset_name(name: str) -> str:
    """A v2 subset name from a subset or an alias name (v2_foliage_max75 -> foliage_max75)."""
    if name in L.LEGACY_ROOTS:
        v, s = L.LEGACY_ROOTS[name]
        if v != VERSION:
            raise Fail(f"{name} is a {v} dataset, not {VERSION}")
        name = s
    if name not in version_spec()["subsets"]:
        raise Fail(f"unknown subset {name!r}; {VERSION} has {', '.join(version_spec()['subsets'])}")
    return name


def subset_spec(name: str) -> dict:
    try:
        return S.load_subset(VERSION, subset_name(name))
    except S.SpecError as exc:
        raise Fail(str(exc)) from None


def stands_of(spec: dict) -> list[str]:
    a = spec["assignment"]
    return sorted(s for k in SPLITS for s in a[k])


def stands_table() -> dict[str, dict]:
    p = S.specs_root() / VERSION / S.STANDS_FILE
    return {r["stand_id"]: r for r in S.read_stands(p)}


def scan_root() -> Path:
    return Path(version_spec()["contract"]["upstream"]["scan_root"])


def scan_setting() -> dict:
    return dict(version_spec()["contract"]["upstream"]["scan_setting"])


def scan_runs(stand: str) -> list[Path]:
    d = scan_root() / stand
    return sorted(p for p in d.iterdir() if p.is_dir()) if d.is_dir() else []


# =============================================================================
# show
# =============================================================================

def cmd_show(args) -> int:
    rows = stands_table()
    for name in [subset_name(n) for n in (args.subsets or version_spec()["subsets"])]:
        spec = subset_spec(name)
        ref = L.DatasetRef(VERSION, name)
        print(f"{VERSION}/{name}: {len(stands_of(spec))} stands, lifecycle {spec['lifecycle']} -- {spec['label']}")
        print(f"  rule    {spec['rule']}{'   (extends ' + spec['extends'] + ')' if 'extends' in spec else ''}")
        print(f"  spec    {S.subset_spec_path(VERSION, name)}")
        print(f"  data    {ref.subset_dir}{'' if ref.subset_json.is_file() else '   (not built here)'}")
        if "zshift" in spec:
            z = spec["zshift"]
            print(f"  zshift  min height {z['min_height_m']} m, shift sets {dict(z['shift_sets_m'])}, "
                  f"probe shifts {z['probe_shifts_m']}")
        for split in SPLITS:
            print(f"  {split} ({len(spec['assignment'][split])}):")
            for s in spec["assignment"][split]:
                r = rows.get(s) or {}
                print(f"    {s:70s} scan run {r.get('scan_run') or '?'}")
    return 0


# =============================================================================
# scans (upstream, read only)
# =============================================================================

def _runner_active() -> bool:
    lock = RESCAN_LOG_DIR / "runner.lock"
    if not lock.is_file():
        return False
    with open(lock) as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(f, fcntl.LOCK_UN)
    return False


def cmd_scans(args) -> int:
    name = subset_name(args.subset)
    stands = stands_of(subset_spec(name))
    want = scan_setting()
    ready, pending, errors, notes = [], [], [], []
    for s in stands:
        runs = scan_runs(s)
        verified = [r for r in runs if (r / "scan_report" / "rescan_ok.json").is_file()]
        if not verified:
            pending.append(s)
            continue
        if len(runs) != 1:
            errors.append(f"{s}: {len(runs)} run folders ({', '.join(r.name for r in runs)}); "
                          f"check-data takes the newest LAS, so exactly the verified run must remain")
            continue
        run = runs[0]
        rec = json.loads((run / "scan_report" / "rescan_ok.json").read_text())
        bad = {k: rec.get(k) for k, v in want.items() if rec.get(k) != v}
        if bad:
            errors.append(f"{s}: rescan_ok.json has {bad}, expected {want}")
            continue
        las = run / LAS_REL
        if not las.is_file() or las.stat().st_size == 0:
            errors.append(f"{s}: {las} missing or empty")
            continue
        hook = Path(rec.get("hook_confirmed_in") or "")
        if not hook.is_file():
            notes.append(f"{s}: scan log {hook} not found (the hook was confirmed when the scan was verified)")
        elif HOOK_MARKER not in hook.read_text(errors="replace"):
            errors.append(f"{s}: no '{HOOK_MARKER}' line in {hook}")
            continue
        ready.append(s)

    qa = RESCAN_LOG_DIR / "qa.csv"
    if qa.is_file():
        import pandas as pd
        t = pd.read_csv(qa)
        t["flag"] = t["flag"].fillna("")
        t = t[t.stand.isin(stands)]
        for _, r in t[t.flag.isin(QA_FATAL)].iterrows():
            errors.append(f"{r.stand}: rescan QA flag '{r.flag}' (sep_p01 {r.sep_p01:.2f} m, "
                          f"< 1 m {r.sep_lt1m:.3f})")
        for _, r in t[(t.flag != "") & ~t.flag.isin(QA_FATAL)].iterrows():
            notes.append(f"{r.stand}: rescan QA note '{r.flag}' (canopy returns per pulse x"
                         f"{r.canopy_rpp_ratio:.2f} of the original)")
        missing = sorted(set(ready) - set(t.stand))
        if missing:
            notes.append(f"rescan QA ({qa}) does not cover {len(missing)} of the stands yet")
    else:
        notes.append(f"rescan QA ({qa}) not written yet: it runs after the last scan; the scans "
                     f"themselves are verified (setting, hook, LAS)")
    if _runner_active():
        notes.append("the rescan runner is still active (scanning other stands or running the QA)")

    print(f"{VERSION}/{name}: {len(ready)}/{len(stands)} scans verified, {len(pending)} not finished, "
          f"{len(errors)} problems")
    for n in notes:
        print(f"  note: {n}")
    for e in errors:
        print(f"  PROBLEM: {e}")
    if pending:
        print(f"  not finished: {', '.join(pending[:6])}{' ...' if len(pending) > 6 else ''}")
    return 1 if errors else (3 if pending else 0)


# =============================================================================
# configs: the fixed build configs against the specs (read only)
# =============================================================================

def config_problems(legacy_name: str) -> list[str]:
    p = CFG_DIR / f"{legacy_name}.yaml"
    if not p.is_file():
        return [f"{p} missing (a fixed build record: restore it from git)"]
    have = yaml.safe_load(p.read_text())
    spec = subset_spec(FROZEN_CONFIGS[legacy_name])
    v = version_spec()
    up, stages = v["contract"]["upstream"], v["contract"]["stages"]
    out = []
    if have.get("include_stands") != stands_of(spec):
        out.append("include_stands differ from the subset spec's assignment")
    dd = have.get("dataset_definition") or {}
    if {k: list(dd.get("splits", {}).get(k) or []) for k in SPLITS} != {k: list(spec["assignment"][k]) for k in SPLITS}:
        out.append("dataset_definition.splits differ from the subset spec's assignment")
    for k in ("mesh_root", "scan_root"):
        if str(have.get(k)) != str(up[k]):
            out.append(f"{k} {have.get(k)} != the version spec's {up[k]}")
    if dict(dd.get("scan_setting") or {}) != dict(up["scan_setting"]):
        out.append(f"scan_setting {dd.get('scan_setting')} != the version spec's {up['scan_setting']}")
    if int(have.get("seed", -1)) != int(stages["seed"]):
        out.append(f"seed {have.get('seed')} != the version spec's {stages['seed']}")
    for block, keys in S.STAGE_KEYS.items():
        if block == "zshift":                      # not part of a base build config
            continue
        for k in keys:
            if (have.get(block) or {}).get(k) != stages[block][k]:
                out.append(f"{block}.{k} {(have.get(block) or {}).get(k)!r} != the version spec's {stages[block][k]!r}")
    return out


def cmd_configs(args) -> int:
    if args.force:
        print("ERROR: configs/generated/v2/*.yaml are fixed build records; "
              "a new subset is a spec under configs/datasets/v2/ (nothing is rewritten)",
              file=sys.stderr)
        return 1
    rc = 0
    names = args.datasets or list(FROZEN_CONFIGS)
    for name in names:
        legacy = name if name in FROZEN_CONFIGS else {s: n for n, s in FROZEN_CONFIGS.items()}.get(name)
        if legacy is None:
            raise Fail(f"{name}: no frozen build config (only {', '.join(FROZEN_CONFIGS)})")
        problems = config_problems(legacy)
        p = CFG_DIR / f"{legacy}.yaml"
        if problems:
            rc = 1
            print(f"ERROR: {p} differs from the specs:", file=sys.stderr)
            for x in problems:
                print(f"  {x}", file=sys.stderr)
        else:
            print(f"{p}: equal to the specs ({FROZEN_CONFIGS[legacy]}: "
                  f"{len(yaml.safe_load(p.read_text())['include_stands'])} stands; frozen, not rewritten)")
    return rc


# =============================================================================
# verify, done
# =============================================================================

def cmd_verify(args) -> int:
    name = subset_name(args.subset)
    cmd = [sys.executable, "-m", "dl_lidar_lai.cli.subset", "verify", "--version", VERSION, "--subset", name]
    print("$ " + " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=str(REPO)).returncode


def cmd_done(args) -> int:
    """exit 0 if the subset is built (or frozen) and its subset.json holds the current spec."""
    name = subset_name(args.subset)
    spec = S.load_subset(VERSION, name, resolve=False)
    ref = L.DatasetRef(VERSION, name)
    if spec["lifecycle"] == "draft" or not ref.subset_json.is_file():
        return 3
    rec = json.loads(ref.subset_json.read_text())
    if json.loads(json.dumps(rec.get("spec"))) != json.loads(json.dumps(spec)):
        print(f"  PROBLEM: {ref.subset_json}: built from another spec than "
              f"{S.subset_spec_path(VERSION, name)}", file=sys.stderr)
        return 1
    print(f"{VERSION}/{name}: {spec['lifecycle']} ({ref.subset_json})")
    return 0


def cmd_retired(args) -> int:
    print(f"ERROR: '{args.cmd}' is not available: {RETIRED[args.cmd]}",
          file=sys.stderr)
    return 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("configs", help="check configs/generated/v2/<dataset>.yaml against the specs")
    p.add_argument("datasets", nargs="*")
    p.add_argument("--force", action="store_true", help="refused: the configs are fixed build records")
    p.add_argument("--dry-run", action="store_true", help="(accepted; writes nothing)")
    p.set_defaults(func=cmd_configs)
    for cmd, fn in [("scans", cmd_scans), ("verify", cmd_verify), ("done", cmd_done)]:
        p = sub.add_parser(cmd)
        p.add_argument("subset", help="a v2 subset (or its legacy name v2_<subset>)")
        p.set_defaults(func=fn)
    for cmd in RETIRED:
        p = sub.add_parser(cmd, help="not available (the base is not rebuilt)")
        p.add_argument("dataset", nargs="?")
        p.set_defaults(func=cmd_retired)
    p = sub.add_parser("show", help="the specs: stands per split, scan run per stand")
    p.add_argument("subsets", nargs="*")
    p.set_defaults(func=cmd_show)
    args = ap.parse_args(argv)
    try:
        return args.func(args)
    except Fail as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
