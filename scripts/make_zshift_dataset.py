#!/usr/bin/env python
"""Z-shift data of the synthetic layout: a subset-level planner and a version-level compute.

Why z-shift
-----------
Synthetic training labels end at ~32 m (in ``foliage_max75`` the highest canopy-top bin is 15, i.e. 30-32 m), so
every model trained on them predicts almost no LAI above ~30 m, while ECOSENSE crowns reach ~38 m. A z-shift subset
adds label-consistent z-shifted copies (points and profile move together, ``dl_lidar_lai.preprocessing.zshift``)
of the footprints of the tallest train and val stands; its test list stays the parent's, file for file.

Layout (docs/DATA.md §3; the transform: docs/DESIGN.md §3.4)
------------------------------------------------------------
A z-shift subset is a spec, ``configs/datasets/<v>/<subset>.yaml`` (``extends: <parent>`` + a ``zshift`` block:
min_height_m, shift_sets_m, probe_shifts_m, seed, salts, thin/rotate parameters, variants, stands, probe_stands).
Its files live in the version's base folders, shared by every subset that plans the same name (the delta is in the
name):

    data/<v>/samples_zshift/<stand>/<fp>__zshift+<D>m.npz
    data/<v>/samples_zshift_thinned/<stand>/<fp>__zshift+<D>m__thin-<PP>pct.npz
    data/<v>/samples_zshift_rotated/<stand>/<fp>__zshift+<D>m__rot<AAA>.npz
    data/<v>/samples_zshift_probe/<stand>/<fp>__zshift+<D>m.npz            (test stands, diagnostics only)

Writers refuse legacy dataset roots (data/<ds>_zshift). The work is split in two:

    plan     Subset level. The plan of a z-shift subset from its spec, the version's stands table (heights) and the
             parent's lists: one row per original footprint (train/val copies; probe copies of the test stands),
             delta = pick_delta_z(footprint, shift set of its height, seed, salt). Fails on a stand without a height
             (nominal_height_m), on a tall stand without a shift set and on zshift.stands that differ from the rule.
             Writes the plan CSV (``zshift_plan.csv`` format, version-relative paths); nothing under data/.
    compute  Version level. From an explicit plan CSV: computes every planned file the base does not hold yet
             (shifted copy from the original; thinned and rotated copies from the shifted copy, seeded by its file
             name), never deletes, renames or rewrites a file (no-clobber publish; a present file must open and carry
             the planned stand and shift), extends the union z-shift indexes and updates the version records
             (checks/files.sha256, checks/records.sha256, VERSION.json integrity and append log), all under the
             version lock and the environment guard.

``dl-lidar-lai-subset build --version V --subset S`` runs both and writes the subset folder (lists, probe list, plan,
index, subset.json); use this script to inspect a plan or to compute a plan on its own.

Usage
-----
    python scripts/make_zshift_dataset.py plan --version v2 --subset foliage_max75_zshift --out /tmp/plan.csv
    python scripts/make_zshift_dataset.py compute --version v2 --plan /tmp/plan.csv --root <scratch data root> \\
        --workers 16 [--dry-run] [--allow-env-drift]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from dl_lidar_lai.data import build as B
from dl_lidar_lai.data import layout as L
from dl_lidar_lai.data import specs as S
from dl_lidar_lai.preprocessing import zshift as zs
from dl_lidar_lai.utils.logging_utils import get_logger, setup_logging

REPO = Path(__file__).resolve().parents[1]
_log = get_logger("make_zshift_dataset")

# Heights (m) of the label-height table: share of the training footprints with leaf area at or above each.
# 40-44 m cover the 45 m shift sets of the v2 datasets.
LABEL_HEIGHTS_M = (28, 30, 32, 34, 36, 38, 40, 42, 44)


class BuildError(RuntimeError):
    """A precondition or consistency check failed; the message says what to do."""


def label_height_table(ctb_src: np.ndarray, ctb_new: np.ndarray, bin_h: int, *, title: str, log: bool = True) -> dict:
    """Train footprints with leaf area at or above each of ``LABEL_HEIGHTS_M``.

    ``ctb_src``: canopy-top bins of the train originals, ``ctb_new``: of the shifted train originals (derived copies
    repeat their parent's label and are not counted). A footprint has leaf area at or above ``z`` when its canopy-top
    bin is >= ``z // bin_h``.
    """
    both = np.concatenate([np.asarray(ctb_src, int), np.asarray(ctb_new, int)])
    n_src, n_both = len(ctb_src), len(both)
    out = {}
    if log:
        _log.info("%s", title)
    for z in LABEL_HEIGHTS_M:
        k = z // bin_h
        a, b = int((np.asarray(ctb_src) >= k).sum()), int((both >= k).sum())
        out[f">={z}m"] = {"source": [a, n_src], "with_zshift": [b, n_both]}
        if log:
            _log.info("  >= %d m: source %d/%d (%.1f %%) -> with z-shift %d/%d (%.1f %%)", z, a,
                      n_src, 100.0 * a / max(1, n_src), b, n_both, 100.0 * b / max(1, n_both))
    return out


# =============================================================================
# plan (subset level)
# =============================================================================
def subset_plan(ref: L.DatasetRef, specs_root: str | None = None) -> tuple[list[zs.PlanRow], dict]:
    """The plan of the z-shift subset ``ref`` (reads the specs and the parent's splits.json; writes nothing)."""
    from dl_lidar_lai.cli.subset import load_ctx, make_plan, read_raw_lists

    ctx = load_ctx(ref, specs_root)
    if not ctx.is_zshift:
        raise BuildError(f"{ref.version}/{ref.subset} is not a z-shift subset (no 'extends' + 'zshift')")
    S.check_against_stands(ctx.spec, ctx.rows)
    parent = read_raw_lists(ref.subsets_dir / ctx.raw["extends"] / L.SPLITS_FILE)
    plan = make_plan(ctx, parent)
    return plan, {"ctx": ctx, "parent": parent}


def expected_label_heights(ref: L.DatasetRef, ctx, plan: Sequence[zs.PlanRow]) -> dict | None:
    """The label-height table predicted from the plan: a shifted original's canopy-top bin is its source's + delta /
    bin height (-1 stays -1). Reads the parent subset's index (canopy_top_bin)."""
    import pandas as pd

    p = ref.subsets_dir / ctx.raw["extends"] / L.INDEX_FILE
    if not p.is_file():
        return None
    ix = pd.read_parquet(p, columns=["stand_id", "sample_id", "canopy_top_bin"])
    tr = ix[ix.stand_id.isin(ctx.spec["assignment"]["train"])]
    ctb_of = dict(zip(tr.sample_id, tr.canopy_top_bin.astype(int)))
    jobs = [r for r in plan if r.split == "train"]
    if any(r.sample_id not in ctb_of for r in jobs):
        return None
    dz = ctx.bin_height_m
    new = np.array([ctb_of[r.sample_id] + r.zshift_m // dz if ctb_of[r.sample_id] >= 0 else -1 for r in jobs], int)
    return label_height_table(tr.canopy_top_bin.to_numpy(), new, dz,
                              title="expected label heights (from the plan): train footprints with leaf area at")


def cmd_plan(a: argparse.Namespace) -> int:
    ref = L.DatasetRef(a.version, a.subset, Path(a.root) if a.root else L.data_root())
    plan, extra = subset_plan(ref, a.specs_root)
    ctx = extra["ctx"]
    by = {}
    for r in plan:
        by.setdefault((r.split, r.stand_id, r.height_m), []).append(r.zshift_m)
    for (split, stand, h), ds in sorted(by.items()):
        hist = ", ".join(f"+{d}m:{ds.count(d)}" for d in sorted(set(ds)))
        _log.info("  %-5s %2d m  %-66s %4d footprints  [%s]", split, h, stand, len(ds), hist)
    if any(r.split == "train" for r in plan):
        expected_label_heights(ref, ctx, plan)
    data = zs.plan_csv_bytes(plan)
    if a.out:
        out = Path(a.out)
        B.check_root(out.parent, smoke=True)          # never into a data root
        B.publish_bytes(out, data)
        _log.info("plan: %d rows -> %s", len(plan), out)
    have = ref.plan_file
    if have.is_file():
        same = have.read_bytes() == data
        _log.info("plan %s the subset's %s", "EQUALS" if same else "DIFFERS FROM", have)
        if not same and a.check:
            return 1
    print(json.dumps({"rows": len(plan), "train_val": sum(r.kind == "train_val" for r in plan),
                      "probe": sum(r.kind == "probe" for r in plan)}))
    return 0


# =============================================================================
# compute (version level)
# =============================================================================
def compute(ref: L.DatasetRef, plan: Sequence[zs.PlanRow], *, thin: Sequence[int], angles: Sequence[int], seed: int,
            bin_height_m: int, workers: int = 1, dry_run: bool = False, allow_env_drift: bool = False,
            event: dict | None = None, version_spec_path: Path | None = None) -> dict:
    """Compute the missing files of an explicit plan into data/<v> and update the version records (and the
    integrity block of the version spec file ``version_spec_path``, so spec and VERSION.json stay equal)."""
    from dl_lidar_lai.cli.subset import missing_union_rows, planned_outputs

    tasks, counts = zs.compute_tasks(ref.version_dir, plan, thin_pcts=thin, angles=angles, seed=seed,
                                     bin_height_m=bin_height_m)
    _log.info("compute: %d planned files, %d in the base, %d missing", counts["planned"], counts["present"],
              counts["missing"])
    key = f"z-shift compute {ref.version}"
    j = B.read_journal(ref)
    resuming = j is not None and j.get("key") == key
    stray = zs.unlisted_present(ref.version_dir, plan, thin_pcts=thin, angles=angles,
                                listed=B.read_files(ref.version_dir / B.FILES_FILE))
    if stray and not resuming:
        raise B.Refused(f"{len(stray)} planned file(s) exist in the base but are not in checks/files.sha256, e.g. "
                        f"{stray[0]} (written outside a build; never adopted silently)")
    if dry_run or not (counts["missing"] or stray):
        return {**counts, "written": 0}
    planned = planned_outputs(plan, thin, angles)
    B.check_writer(ref, rels=planned)
    with B.build_session(ref, key, cmd=" ".join(sys.argv)) as sess:
        vj = B.read_version_json(ref)
        env = B.check_env(vj, allow_drift=allow_env_drift)
        res = zs.compute_zshift(ref.version_dir, plan, thin_pcts=thin, angles=angles, seed=seed,
                                bin_height_m=bin_height_m, workers=workers)
        new = {w["path"]: w["sha256"] for w in res["written"]}
        written: dict[str, str] = {}
        rows = zs.union_index_rows(ref.version_dir, plan, missing_union_rows(ref, planned))
        for kind, recs in sorted(rows.items()):
            first = not (ref.version_dir / kind / f"{kind}_index.parquet").exists()
            for rel in B.merge_union_index(ref, f"{kind}/{kind}_index.parquet", recs, csv=True if first else None):
                written[rel] = "generated"
        ev = B.additive_update(ref, written=written, files_sha256=new, env=env, version_spec_path=version_spec_path,
                               payload_written=planned, session=sess,
                               event=event or {"event": "z-shift compute", "by": "scripts/make_zshift_dataset.py",
                                               "what": f"{len(new)} new files from a {len(plan)}-row plan",
                                               "seed": int(seed), "thin": list(thin), "angles": list(angles)})
    return {**counts, "written": len(new), "event": ev}


def cmd_compute(a: argparse.Namespace) -> int:
    ref = L.DatasetRef(a.version, root=Path(a.root) if a.root else L.data_root())
    vspec = S.load_version(a.version, a.specs_root)
    vj = B.read_version_json(ref)
    if vj is not None:
        probs = S.additive_spec_problems(vj["spec"], vspec)
        j = B.refuse_foreign_journal(ref, f"z-shift compute {ref.version}")
        resuming = j is not None                    # resuming: the spec may be ahead of VERSION.json
        if probs or (vj["spec"].get("integrity") != vspec.get("integrity") and not resuming):
            raise B.Refused(f"{S.version_spec_path(a.version, a.specs_root)} differs from {ref.version_json}: "
                            + ("; ".join(probs) or "integrity"))
    st = vspec["contract"]["stages"]
    thin = [int(x) for x in a.thin.split(",") if x] if a.thin is not None else list(st["thinning"]["remove_percent_list"])
    angles = [int(x) for x in a.angles.split(",") if x] if a.angles is not None else list(st["rotate"]["angles_deg"])
    seed = int(a.seed) if a.seed is not None else int(st["seed"])
    # The computed files are shared by name across subsets, and a name carries neither the thinning seed
    # nor the stage lists; only the version's stage settings (or no thinned/rotated copies at all) are accepted.
    if seed != int(st["seed"]):
        raise B.Refused(f"--seed {seed} != the version's stage seed {st['seed']} (the thinned z-shift copies are "
                        "shared by name; their bytes follow the version's seed)")
    if thin and thin != list(st["thinning"]["remove_percent_list"]):
        raise B.Refused(f"--thin {thin} != the version's thinning stage {st['thinning']['remove_percent_list']} "
                        "(or '' for no thinned copies)")
    if angles and angles != list(st["rotate"]["angles_deg"]):
        raise B.Refused(f"--angles {angles} != the version's rotate stage {st['rotate']['angles_deg']} "
                        "(or '' for no rotated copies)")
    plan = zs.read_plan_csv(Path(a.plan))
    for r in plan:
        for p in (r.source_path, r.out_path):
            L.check_relative_entry(p)
    res = compute(ref, plan, thin=thin, angles=angles, seed=seed,
                  bin_height_m=int(st["samples"]["prediction_size_z"]), workers=a.workers, dry_run=a.dry_run,
                  allow_env_drift=a.allow_env_drift, version_spec_path=S.version_spec_path(a.version, a.specs_root))
    print(json.dumps({k: v for k, v in res.items() if k != "event"}))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="the plan of a z-shift subset (subset level; writes nothing under data/)")
    p.add_argument("--version", required=True)
    p.add_argument("--subset", required=True)
    p.add_argument("--out", default=None, help="write the plan CSV here (outside data/)")
    p.add_argument("--check", action="store_true", help="exit 1 if the subset's zshift_plan.csv differs")
    c = sub.add_parser("compute", help="compute an explicit plan into the version base (version level)")
    c.add_argument("--version", required=True)
    c.add_argument("--plan", required=True, help="plan CSV (zshift_plan.csv format, version-relative paths)")
    c.add_argument("--thin", default=None, help="thinning remove-percent list (default: the version's stage)")
    c.add_argument("--angles", default=None, help="rotation angles (default: the version's stage)")
    c.add_argument("--seed", default=None, help="thinning seed (only the version's stage seed is accepted)")
    c.add_argument("--workers", type=int, default=16)
    c.add_argument("--dry-run", action="store_true")
    c.add_argument("--allow-env-drift", action="store_true")
    for q in (p, c):
        q.add_argument("--root", default=None, help=f"data root (default ${L.DATA_ROOT_ENV} or REPO/data)")
        q.add_argument("--specs-root", default=None)
        q.add_argument("--log-dir", default=None, help="log folder (default REPO/logs/make_zshift_dataset)")
    a = ap.parse_args(argv)
    setup_logging(log_dir=Path(a.log_dir) if a.log_dir else REPO / "logs" / "make_zshift_dataset",
                  log_file=f"{a.cmd}.log")
    try:
        return cmd_plan(a) if a.cmd == "plan" else cmd_compute(a)
    except (BuildError, B.BuildError, S.SpecError, L.LayoutError, zs.ZShiftPlanError, OSError) as e:
        _log.error("FAILED: %s: %s", type(e).__name__, e)
        return 3 if isinstance(e, B.Refused) else 1


if __name__ == "__main__":
    sys.exit(main())
