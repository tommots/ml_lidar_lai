"""CLI: build, verify, draft or restore the subsets and versions of the synthetic data (``dl-lidar-lai-subset``).

    dl-lidar-lai-subset verify --version V --subset S [--root DATA] [--specs-root DIR] [--no-files]
                               [--subset-dir DIR] [--stores]
    dl-lidar-lai-subset build  --version V --subset S [--root DATA] [--specs-root DIR] [--out DIR] [--dry-run]
                               [--pack] [--workers N] [--allow-env-drift] [--log-dir DIR]
    dl-lidar-lai-subset draft  --version V --subset S --rule RULE --label TEXT [--seed 1337]
                               [--ratios 0.7,0.15,0.15] [--variants samples,samples_thinned,samples_rotated]
                               [--specs-root DIR] [--write | --spec-out FILE]
    dl-lidar-lai-subset draft  --version V --subset S --extends P --label TEXT --min-height H
                               --shift-sets 'H:d1,d2;H2:...' --probe-shifts d1,d2 [--write | --spec-out FILE]
    dl-lidar-lai-subset recover --version V [--remove-temps]
    dl-lidar-lai-subset version-init --version V [--root DATA] [--specs-root DIR] [--allow-env-drift]
    dl-lidar-lai-subset version-unfreeze --version V [--root DATA] [--specs-root DIR]
                               [--dry-run | --apply --reason TEXT]
    dl-lidar-lai-subset restore --version V [--root DATA] [--dry-run | --apply] [--workers N]
                               [--allow-env-drift] [--check-present N|all] [--sample-seed S] [--exact]
    dl-lidar-lai-subset record-content --version V [--root DATA] [--workers N]

The subset spec ``<specs-root>/<V>/<S>.yaml`` (default ``REPO/configs/datasets``) is the authority (docs/DATA.md §3).

verify (read-only) checks a built subset folder ``data/<V>/subsets/<S>/`` against its spec, the stands table and the
version base: the spec copies in subset.json and VERSION.json; the rule against the pinned assignment; every list
(n and sha256 as pinned, entries version-relative, the list rule reproduced: a base subset's lists are the
code-point sorted base files of its stands and variants, the version's regeneration oracle included, a z-shift
subset's are the parent lists plus the sorted files of its plan; every entry exists, or, for a frozen subset, is in the
version's regeneration oracle); the index order
(``index.order: legacy``: the order of ``<S>.index_order.txt.gz``; ``canonical``: the union index filtered); for
z-shift subsets the plan
(``zshift_plan.csv`` recomputed byte for byte from the spec), the probe list and the build fingerprint; and the
store sidecars that exist (``store_info.json`` against the list; ``--stores`` also re-hashes every store file).
``--subset-dir DIR`` verifies a folder built with ``build --out DIR``. Exit 0 = all passed, 1 = a check failed.

build makes a new subset (a frozen or built subset is only verified):
* a base subset (rule + assignment): its lists from the version's files (checks/files.sha256 and, if the version
  has one, its regeneration oracle), its index from the union index; every listed file must already be in the base
  (adding stands is a version operation). A planned entry that the regeneration oracle lists and the tree lacks
  (v1's rotated, thinned and z-shift copies) is never skipped: the build refuses before writing anything and names the
  kinds, the stands and the stage that regenerates them (dl-lidar-lai-augment-rotate, dl-lidar-lai-augment-thin, the
  z-shift compute of a z-shift subset build);
* a z-shift subset (extends + zshift): the plan (fails on a stand without a height), then the planned files the
  base lacks are computed into the version's base folders (version lock, environment guard, no-clobber publish),
  the union z-shift indexes are extended, and the lists, probe list and plan written (the parent's entries must
  all be in the base, as for a base subset; a planned file of the regeneration oracle is computed and must match
  its oracle row, a planned file outside it is new payload);
* the subset folder data/<V>/subsets/<S>/ (splits.json, samples_index.parquet/.csv, subset.json, [probe_files.json,
  zshift_plan.csv]); the subset spec gets lifecycle 'built' with its list and index pins; the version records
  (checks/files.sha256, checks/records.sha256, the version spec's integrity, VERSION.json and its append log) are
  updated (``data.build.additive_update``).
``--out DIR`` builds the subset folder into DIR instead (DIR must not exist and must lie outside every data root;
the version is only read, the spec files are not touched, the updated spec goes to DIR/<S>.yaml); a z-shift subset
whose planned files are not all in the base cannot be built with --out. ``--dry-run`` prints the plan only.
``--pack`` packs the zarr stores afterwards through ``dl-lidar-lai-pack-zarr``.

draft writes a draft base-subset spec with the assignment computed from the rule (``split_stands``: the sorted
stands shuffled with random.Random(seed), the rule of make-splits), to ``--spec-out`` or, with
``--write``, into the specs root (also appending the name to the version spec's subsets). With ``--extends P`` it
writes a z-shift child of P instead: seed, salts, thinning and rotation from the version's stages, the variants
mirrored from P, the z-shift and probe stands from the planner rule, P's pack block restated.

Interrupted builds: an in-place build runs in a build session (``data.build.build_session``: a preflight
before it writes anything, a journal ``data/<V>/.build-journal.json`` while it runs). Re-running the same build
resumes it; ``recover`` reports what a build left (journal, leftovers of a killed process, record problems),
lists the unrecorded files (never deletes them), removes dead temps with ``--remove-temps`` and drops a journal once
the tree is consistent again.

restore regenerates the derived sample files (rotated, thinned, z-shift, probe and the z-shift copies'
thinned and rotated copies) that checks/files.sha256 lists and the tree lacks, e.g. in a published copy that left
them out; each is published only if its bytes have the listed sha256, or, with checks/content.jsonl.gz, if its
content matches the file's fingerprint (``data.restore``, ``data.content``; ``--exact``: bytes only). A dry run by
default; ``--check-present`` also regenerates present files in memory and checks them (read-only). record-content
writes checks/content.jsonl.gz once, from a complete version.

version-init creates a new version data/<V>/ from its draft spec <specs-root>/<V>.yaml and stands table (VERSION.json,
empty checks files, the spec's integrity pins) before its stages run (``data.build.version_init``). It sets the
version's lifecycle draft -> built, in the spec's 'lifecycle:' line and VERSION.json alike, and records the change in
the append-log event 'version initialised'; a draft version spec is one that is not initialized yet.

version-unfreeze moves a frozen version to lifecycle 'built' so that new subsets and new payload can be added to
it (``data.build.version_unfreeze``). It is a dry run unless ``--apply`` (with ``--reason TEXT``, recorded with the
login name, the time and the previous lifecycle in the VERSION.json append log). It rewrites only the version spec's
lifecycle line and VERSION.json (same_spec holds between them; the integrity pins stay), never payload, under the
writer guards and a build session like every other writer. The frozen subsets stay frozen: they remain the record of
their runs, their list entries may stay absent if the regeneration oracle lists them, and pack-zarr gives one a new
store only for a split without a store and only once every entry of that split exists. Existing payload is never
overwritten in any version: modifying data means adding files.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..data import build as B
from ..data import layout as L
from ..data import specs as S
from ..preprocessing import zshift as Z
from ..utils.logging_utils import get_logger, setup_logging

_log = get_logger("dl_lidar_lai.subset")
TOOL = "dl-lidar-lai-subset"
BASE_VARIANTS = ("samples", "samples_thinned", "samples_rotated")
ZSHIFT_OF = {"samples": Z.ZS_KIND, "samples_thinned": Z.ZS_THIN_KIND, "samples_rotated": Z.ZS_ROT_KIND}


# =====================================================================================================================
# loading
# =====================================================================================================================
@dataclass
class Ctx:
    ref: L.DatasetRef
    specs_root: Path
    vspec: dict
    raw: dict                       # the subset spec as written
    spec: dict                      # effective (inherited fields filled in)
    parent_raw: dict | None
    rows: list[dict]                # the stands table (specs root copy)
    vj: dict | None = None

    @property
    def is_zshift(self) -> bool:
        return "extends" in self.raw

    @property
    def spec_path(self) -> Path:
        return S.subset_spec_path(self.ref.version, self.ref.subset, self.specs_root)

    @property
    def heights(self) -> dict[str, int | None]:
        return {r["stand_id"]: r["nominal_height_m"] for r in self.rows}

    @property
    def bin_height_m(self) -> int:
        return int(self.vspec["contract"]["stages"]["samples"]["prediction_size_z"])


def load_ctx(ref: L.DatasetRef, specs_root: str | os.PathLike | None = None) -> Ctx:
    sr = S.specs_root(specs_root)
    vspec = S.load_version(ref.version, sr)
    raw = S.load_subset(ref.version, ref.subset, sr, resolve=False)
    parent = S.load_subset(ref.version, raw["extends"], sr, resolve=False) if "extends" in raw else None
    spec = S.effective_subset(raw, parent)
    stands_path = S.specs_root(sr) / ref.version / S.STANDS_FILE
    sb = stands_path.read_bytes()
    if B.sha256_bytes(sb) != vspec["stands"]["sha256"]:
        raise S.SpecError(f"{stands_path}: sha256 differs from the version spec's stands.sha256")
    rows = S.read_stands(sb)
    return Ctx(ref, sr, vspec, raw, spec, parent, rows, B.read_version_json(ref))


def read_raw_lists(path: Path) -> dict:
    """A list file as stored (version-relative entries), never resolved."""
    return json.loads(path.read_text())


def base_files(ref: L.DatasetRef, vj: Mapping | None) -> list[str]:
    """The version's per-stand npz entries: checks/files.sha256, plus its regeneration oracle if it has one, in any
    lifecycle: a file the tree lacks stays in the list rule, so a frozen subset's lists reproduce
    and a new subset never silently loses an entry; whether an entry may be absent is decided per subset
    (``_check_entries``, ``refuse_oracle_gaps``)."""
    files = [p for p in B.read_files(ref.version_dir / B.FILES_FILE) if p.endswith(".npz") and p.count("/") == 2]
    files += [p for p in B.regeneration_oracle(ref, vj) if p.endswith(".npz") and p.count("/") == 2]
    return L.code_point_sorted(set(files))


# The stage that writes each derived kind, so the one that regenerates a missing file of the regeneration oracle.
_ZSHIFT_COMPUTE = "the z-shift compute of dl-lidar-lai-subset build (a z-shift subset whose plan names them)"
REGENERATED_BY = {
    "samples_rotated": "dl-lidar-lai-augment-rotate --config <cfg: dataset.version, rotate.enabled: true>",
    "samples_thinned": "dl-lidar-lai-augment-thin --config <cfg: dataset.version, thinning.enabled: true>",
    Z.ZS_KIND: _ZSHIFT_COMPUTE, Z.ZS_THIN_KIND: _ZSHIFT_COMPUTE, Z.ZS_ROT_KIND: _ZSHIFT_COMPUTE,
    Z.ZS_PROBE_KIND: _ZSHIFT_COMPUTE,
}


def oracle_gaps(ref: L.DatasetRef, entries: Sequence[str], vj: Mapping | None) -> list[str]:
    """The entries that are in the version's regeneration oracle and absent from the base (not regenerated)."""
    oracle = B.regeneration_oracle(ref, vj)
    return [e for e in entries if e in oracle and not (ref.version_dir / e).is_file()] if oracle else []


def refuse_oracle_gaps(ref: L.DatasetRef, gaps: Sequence[str]) -> None:
    """A new subset never lists a missing file and its list rule never skips one: refuse the build (before anything
    is written), naming per kind the files, the stands and the stage that regenerates them."""
    if not gaps:
        return
    by_kind: dict[str, list[str]] = {}
    for e in gaps:
        by_kind.setdefault(S.kind_of(e), []).append(e)
    parts = []
    for kind, es in sorted(by_kind.items()):
        stands = sorted({e.split("/")[1] for e in es})
        shown = ",".join(stands[:6]) + (f",... (+{len(stands) - 6} more)" if len(stands) > 6 else "")
        parts.append(f"{kind}: {len(es)} file(s) of {len(stands)} stand(s) [{shown}], e.g. {es[0]}; regenerate with "
                     f"{REGENERATED_BY.get(kind, 'the stage that writes ' + kind)} --stands <those stands>")
    n = f"{len(gaps)} planned list entr{'y is' if len(gaps) == 1 else 'ies are'}"
    raise B.Refused(f"{ref.version}/{ref.subset}: {n} "
                    "deleted files of the regeneration oracle, absent from the base (a new subset never lists a "
                    "missing file and never skips one): " + "; ".join(parts) + ". Regenerate them first (each is "
                    "checked against its oracle row), then build again; nothing was written")


def base_lists(spec: Mapping, files: Sequence[str]) -> dict[str, list[str]]:
    """The list rule of a base subset: per split, the code-point sorted base files of its stands and variants."""
    a, variants = spec["assignment"], set(spec["variants"])
    split_of = {s: k for k in L.SPLITS for s in a[k]}
    out: dict[str, list[str]] = {k: [] for k in L.SPLITS}
    for e in files:
        kind, stand, _name = e.split("/")
        if kind in variants and stand in split_of:
            out[split_of[stand]].append(e)
    return {k: L.code_point_sorted(v) for k, v in out.items()}


def zshift_params(spec: Mapping) -> tuple[list[int], list[int], int]:
    z = spec["zshift"]
    return [int(p) for p in z["thin_remove_percent"]], [int(a) for a in z["rotate_angles_deg"]], int(z["seed"])


def check_zshift_variants(ctx: Ctx) -> None:
    """Every footprint gets the variants every footprint has: the z-shift variants mirror the parent's."""
    want = sorted(ZSHIFT_OF[k] for k in ctx.parent_raw["variants"] if k in ZSHIFT_OF)
    if sorted(ctx.raw["zshift"]["variants"]) != want:
        raise S.SpecError(f"{ctx.ref.subset}: zshift.variants {ctx.raw['zshift']['variants']} must mirror the "
                          f"parent's variants {ctx.parent_raw['variants']} ({want})")
    thin, angles, seed = zshift_params(ctx.spec)
    st = ctx.vspec["contract"]["stages"]
    if (Z.ZS_THIN_KIND in want and thin != list(st["thinning"]["remove_percent_list"])) or \
            (Z.ZS_ROT_KIND in want and angles != list(st["rotate"]["angles_deg"])):
        raise S.SpecError(f"{ctx.ref.subset}: thin_remove_percent/rotate_angles_deg differ from the version's "
                          "thinning/rotate stage (every footprint must get the same variants)")
    # The base holds the union of every subset's z-shift files by NAME, and a name carries the delta but
    # not the thinning seed; so every z-shift subset of a version thins with the version's stage seed (salt and
    # probe_salt may differ: they only choose the delta, which is in the name).
    if seed != int(st["seed"]):
        raise S.SpecError(f"{ctx.ref.subset}: zshift.seed {seed} != the version's stage seed {st['seed']} (the "
                          "thinned z-shift copies are shared by name across subsets, so their seed is the version's)")
    # The pack parameters are part of the subset and are not inherited: a child of a packed parent restates them,
    # or it could be built (and its z-shift copies computed) but never packed (its spec is then immutable).
    if "pack" in ctx.parent_raw and "pack" not in ctx.raw:
        raise S.SpecError(f"{ctx.ref.subset}: the parent {ctx.raw['extends']} has a 'pack' block and the child none; "
                          "restate the parent's pack block (dl-lidar-lai-subset draft --extends writes it)")


def derived_params(ctx: Ctx) -> tuple[list[int], list[int], int]:
    thin, angles, seed = zshift_params(ctx.spec)
    v = set(ctx.raw["zshift"]["variants"])
    return (thin if Z.ZS_THIN_KIND in v else []), (angles if Z.ZS_ROT_KIND in v else []), seed


def make_plan(ctx: Ctx, parent_splits: Mapping) -> list[Z.PlanRow]:
    return Z.plan_zshift(ctx.raw["zshift"], parent_stands=ctx.parent_raw["assignment"],
                         parent_files=parent_splits["files"], heights=ctx.heights, bin_height_m=ctx.bin_height_m)


# =====================================================================================================================
# verify
# =====================================================================================================================
@dataclass
class Report:
    checks: list[dict] = field(default_factory=list)

    def add(self, name: str, ok: bool, detail: str) -> bool:
        self.checks.append({"check": name, "ok": bool(ok), "detail": detail})
        (_log.info if ok else _log.error)("[%s] %s: %s", "ok" if ok else "FAIL", name, detail)
        return ok

    @property
    def ok(self) -> bool:
        return all(c["ok"] for c in self.checks)


def _try(rep: Report, name: str, fn) -> Any:
    try:
        return fn()
    except (S.SpecError, L.LayoutError, B.BuildError, Z.ZShiftPlanError, OSError, KeyError, ValueError) as e:
        rep.add(name, False, f"{type(e).__name__}: {e}")
        return None


def _strip_notes(o: Any) -> Any:
    return S._strip_notes(json.loads(json.dumps(o)))


def verify_subset(ref: L.DatasetRef, specs_root: str | os.PathLike | None = None, *, check_files: bool = True,
                  subset_dir: Path | None = None, check_stores: bool = False) -> Report:
    """All read-only checks of a built subset (see the module docstring). ``subset_dir``: a folder built with
    --out instead of data/<V>/subsets/<S>/. ``check_stores``: also re-hash every store file against its
    store_info.json content sha256 (slow: reads the whole store)."""
    rep = Report()
    ctx = _try(rep, "spec", lambda: load_ctx(ref, specs_root))
    if ctx is None:
        return rep
    if "lists" not in ctx.raw or "index" not in ctx.raw:
        # a draft spec pins nothing yet (reported as a failed check, not a KeyError)
        rep.add("spec", False, f"{ctx.spec_path}: lifecycle {ctx.raw['lifecycle']}, no list/index pins to verify "
                               "against (a draft is built first; a folder built with --out is verified with a specs "
                               "root that holds its OUT/<subset>.yaml)")
        return rep
    sd = Path(subset_dir) if subset_dir is not None else ref.subset_dir
    vd = ref.version_dir
    vj = ctx.vj or {}
    spec_bytes = ctx.spec_path.read_bytes()
    # ---- spec copies --------------------------------------------------------------------------------------------
    sj = _try(rep, "spec", lambda: json.loads((sd / L.SUBSET_JSON).read_text()))
    if sj is None:
        return rep
    rep.add("spec", _strip_notes(sj.get("spec")) == _strip_notes(ctx.raw),
            "subset.json spec == the spec file" + ("" if sj.get("spec_sha256") == B.sha256_bytes(spec_bytes)
                                                   else " (file hash differs: a note or comment changed)"))
    if subset_dir is None:
        ent = (vj.get("subsets") or {}).get(ref.subset) or {}
        rep.add("spec", ent.get("lifecycle") == ctx.raw["lifecycle"] and ent.get("spec_sha256") == sj.get("spec_sha256"),
                f"VERSION.json subsets.{ref.subset} = {ent} (subset.json spec_sha256 {str(sj.get('spec_sha256'))[:12]})")
        probs = S.additive_spec_problems(vj.get("spec") or {}, ctx.vspec)
        rep.add("spec", not probs and (vj.get("spec") or {}).get("integrity") == ctx.vspec.get("integrity"),
                "version spec == VERSION.json spec (integrity included)" if not probs else "; ".join(probs))
        data_stands = vd / "checks" / S.STANDS_FILE
        rep.add("spec", data_stands.read_bytes() == (ctx.specs_root / ref.version / S.STANDS_FILE).read_bytes(),
                f"{data_stands} == the specs' stands.csv")
    if _try(rep, "rule", lambda: S.check_against_stands(ctx.spec, ctx.rows) or True):
        rep.add("rule", True, f"rule {ctx.spec['rule']!r} gives the pinned assignment "
                              f"({'/'.join(str(len(ctx.spec['assignment'][k])) for k in L.SPLITS)} stands)")
    # ---- lists --------------------------------------------------------------------------------------------------
    splits = _try(rep, "lists", lambda: read_raw_lists(sd / L.SPLITS_FILE))
    if splits is None:
        return rep
    files = splits.get("files") or {}
    if _try(rep, "list sha256", lambda: S.check_list_facts(files, ctx.raw["lists"][L.SPLITS_FILE], "splits.json")
            or True):
        rep.add("list sha256", True, ", ".join(f"{k} n={len(files[k])} {L.list_sha256(files[k])[:12]}"
                                                 for k in L.SPLITS))
    rep.add("list sha256", sj.get("lists") == ctx.raw["lists"], "subset.json lists == the spec's pins")
    rep.add("lists", splits.get("stands") == {k: ctx.spec["assignment"][k] for k in L.SPLITS},
            "splits.json stands == the pinned assignment")
    plan = None
    parent_splits = None
    if ctx.is_zshift:
        parent_splits = _try(rep, "lists", lambda: read_raw_lists(ref.subsets_dir / ctx.raw["extends"] / L.SPLITS_FILE))
        if parent_splits is not None:
            plan = _try(rep, "plan", lambda: make_plan(ctx, parent_splits))
        if plan is not None:
            thin, angles, _ = derived_params(ctx)
            want = Z.child_lists(parent_splits["files"], plan, thin, angles)
            rep.add("lists", files == want, "lists == parent lists + the sorted files of the recomputed plan "
                                            f"(+{', +'.join(str(len(want[k]) - len(parent_splits['files'][k])) for k in L.SPLITS)})")
            _try(rep, "lists", lambda: S.check_child_lists(parent_splits["files"], files,
                                                            ctx.raw["zshift"]["variants"], "splits.json"))
    else:
        bf = _try(rep, "lists", lambda: base_files(ref, ctx.vj))
        if bf is not None:
            want = base_lists(ctx.spec, bf)
            rep.add("lists", files == want, "lists == the code-point sorted base files of the assigned stands and "
                                            f"variants {ctx.spec['variants']}")
            for k in L.SPLITS:
                _try(rep, "lists", lambda k=k: S.check_sorted_list(files.get(k, []), f"splits.json[{k}]"))
    entries = [e for k in L.SPLITS for e in files.get(k, [])]
    probe = None
    if ctx.is_zshift:
        probe = _try(rep, "probe", lambda: read_raw_lists(sd / L.PROBE_FILE))
        if probe is not None:
            entries += probe["files"]["test"]
    if check_files:
        _check_entries(rep, ref, ctx, entries)
    # ---- index --------------------------------------------------------------------------------------------------
    _verify_index(rep, ref, ctx, sd, sj)
    # ---- probe, plan, fingerprint (z-shift) ---------------------------------------------------------------------
    if ctx.is_zshift and plan is not None:
        got = (sd / L.PLAN_FILE).read_bytes() if (sd / L.PLAN_FILE).is_file() else b""
        rep.add("plan", got == Z.plan_csv_bytes(plan),
                f"zshift_plan.csv == the plan recomputed from the spec ({sum(r.kind == 'train_val' for r in plan)} "
                f"train/val + {sum(r.kind == 'probe' for r in plan)} probe footprints)")
        if probe is not None:
            if _try(rep, "probe", lambda: S.check_list_facts(probe["files"], ctx.raw["lists"][L.PROBE_FILE],
                                                              "probe_files.json") or True):
                rep.add("probe", probe["files"]["test"] == Z.probe_list(plan),
                        f"probe list (n={len(probe['files']['test'])}) == the plan's probe files, sorted; pins equal")
            rep.add("probe", probe.get("stands") == {"test": ctx.raw["zshift"]["probe_stands"]},
                    "probe stands == the parent's test stands")
        _verify_fingerprint(rep, ref, splits, sj, plan)
        thin, angles, _ = derived_params(ctx)
        # every planned file in the base has its union-index row (files the regeneration oracle lists and the tree
        # lacks are checked by the entries check above)
        planned = [e for e in planned_outputs(plan, thin, angles) if (vd / e).is_file()]
        miss = _try(rep, "plan", lambda: missing_union_rows(ref, planned))
        if miss is not None:
            rep.add("plan", not miss, f"every planned file in the base ({len(planned)}) has a row in its union kind "
                    "index" + (f"; {len(miss)} without a row, e.g. {miss[:2]}" if miss else ""))
    # ---- stores (zarr is optional: a copy without zarr/ verifies) ---------------------------------------------------
    _verify_stores(rep, ref, sd, sj, files, check_content=check_stores)
    return rep


def _verify_stores(rep: Report, ref: L.DatasetRef, sd: Path, sj: Mapping, files: Mapping, *,
                   check_content: bool = False) -> None:
    """The stores subset.json lists and every zarr/<split>/store_info.json on disk (a subset built by this CLI lists
    none). An absent zarr/ or zarr/<split>/ folder is optional. ``check_content`` re-hashes the store files
    against files.content_sha256 (``specs.store_files``: reads every chunk file)."""
    zd = sd / "zarr"
    listed = dict(sj.get("stores") or {})
    found = {p.parent.name: f"zarr/{p.parent.name}/{L.STORE_INFO}" for p in sorted(zd.glob(f"*/{L.STORE_INFO}"))} \
        if zd.is_dir() else {}
    if not zd.exists():
        rep.add("stores", True, "zarr/ absent: no store to check (zarr is optional)"
                + (f"; subset.json lists {sorted(listed)}" if listed else ""))
        return
    for split in sorted(set(listed) | set(found)):
        rel = listed.get(split) or found[split]
        if not (sd / rel).is_file():
            ok = not (zd / split).exists()
            rep.add("stores", ok, f"zarr/{split}/ absent (optional)" if ok else
                    f"{rel}: missing although zarr/{split}/ exists")
            continue
        info = _try(rep, "stores", lambda rel=rel: S.validate_store_info(json.loads((sd / rel).read_text()),
                                                                         where=str(sd / rel)))
        if info is None:
            continue
        lst = files.get(split) or []
        rep.add("stores", (info["version"], info["subset"], info["split"]) == (ref.version, ref.subset, split)
                and info["list"]["sha256"] == L.list_sha256(lst) and info["n"] == len(lst)
                and info["spec_sha256"] == sj.get("spec_sha256"),
                f"{rel}: {info['version']}/{info['subset']}/{info['split']}, list sha256 and n == splits.json[{split}], "
                "spec_sha256 == subset.json")
        store = zd / split / L.STORE_NAME
        if not store.exists():
            rep.add("stores", True, f"zarr/{split}/{L.STORE_NAME} absent (store_info.json only)")
        elif check_content:
            got = _try(rep, "stores", lambda store=store: S.store_content_sha256(S.store_files(store)))
            if got is not None:
                rep.add("stores", got == info["files"]["content_sha256"],
                        f"zarr/{split}/{L.STORE_NAME}: content sha256 {got[:12]} == store_info files.content_sha256")


def planned_outputs(plan: Sequence[Z.PlanRow], thin: Sequence[int], angles: Sequence[int]) -> list[str]:
    """Every base file of a z-shift plan (shifted, thinned, rotated and probe copies), sorted."""
    return sorted({e for r in plan for e in Z.plan_outputs(r, thin, angles)})


def missing_union_rows(ref: L.DatasetRef, rels: Sequence[str]) -> list[str]:
    """The files of ``rels`` without a row in their union kind index ``<kind>/<kind>_index.parquet``."""
    import pandas as pd

    by_kind: dict[str, list[str]] = {}
    for e in rels:
        by_kind.setdefault(e.split("/", 1)[0], []).append(e)
    out: list[str] = []
    for kind, es in sorted(by_kind.items()):
        p = ref.version_dir / kind / f"{kind}_index.parquet"
        have = set(pd.read_parquet(p, columns=["path"])["path"].astype(str)) if p.is_file() else set()
        out += [e for e in es if e not in have]
    return sorted(out)


def _check_entries(rep: Report, ref: L.DatasetRef, ctx: Ctx, entries: Sequence[str]) -> None:
    vd = ref.version_dir
    bad = []
    for e in entries:
        try:
            if ref.resolve(e, legacy=False) != vd / e:
                bad.append(e)
        except L.LayoutError:
            bad.append(e)
    missing = [e for e in entries if not (vd / e).is_file()]
    oracle = B.regeneration_oracle(ref, ctx.vj) if missing else set()
    not_in_oracle = [e for e in missing if e not in oracle]
    rep.add("lists", not bad, f"{len(entries)} entries are version-relative and resolve under {vd}"
            + (f"; bad: {bad[:3]}" if bad else ""))
    # the subset's lifecycle decides: a frozen subset's entries may be absent if the oracle
    # lists them (in a frozen or a built version), a built subset lists only files in the base
    frozen = ctx.raw["lifecycle"] == "frozen"
    rep.add("lists", not not_in_oracle and (frozen or not missing),
            f"{len(entries) - len(missing)} entries exist"
            + (f", {len(missing)} absent and all in the regeneration oracle" if missing and not not_in_oracle
               and frozen else "")
            + (f"; {len(missing)} absent (in the regeneration oracle, but a {ctx.raw['lifecycle']} subset lists "
               f"only files in the base), e.g. {missing[:2]}" if missing and not not_in_oracle and not frozen else "")
            + (f"; {len(not_in_oracle)} absent and not in the oracle, e.g. {not_in_oracle[:2]}" if not_in_oracle
               else ""))


def _verify_index(rep: Report, ref: L.DatasetRef, ctx: Ctx, sd: Path, sj: Mapping) -> None:
    import pandas as pd

    ix = _try(rep, "index", lambda: pd.read_parquet(sd / L.INDEX_FILE, columns=["stand_id", "sample_id", "path"]))
    if ix is None:
        return
    ids = ix["sample_id"].astype(str).tolist()
    pin = ctx.raw["index"]
    rep.add("index", S.index_facts(ids) == {"n": pin["n"], "sha256": pin["sha256"]},
            f"samples_index.parquet sample_id order: n={len(ids)} sha256={L.list_sha256(ids)[:12]} == the spec's pin")
    if pin["order"] == "legacy":
        order = _try(rep, "index", lambda: S.read_index_order(ctx.specs_root / ref.version / pin["file"]))
        if order is not None:
            rep.add("index", order == ids, f"row order == {pin['file']} (the legacy order)")
    else:
        union = pd.read_parquet(ref.version_dir / "samples" / "samples_index.parquet", columns=["stand_id", "sample_id"])
        stands = set(_index_stands(ctx))
        want = union[union["stand_id"].isin(stands)]["sample_id"].astype(str).tolist()
        rep.add("index", want == ids, "row order == the union index filtered to the subset's stands")
    rep.add("index", sj.get("index") == {"file": L.INDEX_FILE, "order": pin["order"], "n": pin["n"],
                                          "sha256": pin["sha256"]}, "subset.json index == the spec's pin")
    stands = set(_index_stands(ctx))
    paths = ix["path"].astype(str).tolist()
    rel_ok = all(not p.startswith("/") and p.startswith("samples/") for p in paths)
    rep.add("index", rel_ok and set(ix["stand_id"].astype(str)) <= stands,
            "index paths are version-relative samples/ entries of the subset's stands")


def _index_stands(ctx: Ctx) -> list[str]:
    return [s for k in L.SPLITS for s in ctx.spec["assignment"][k]]


def _verify_fingerprint(rep: Report, ref: L.DatasetRef, splits: Mapping, sj: Mapping, plan: Sequence) -> None:
    zb = (sj.get("build") or {}).get("zshift") or {}
    basis = zb.get("fingerprint_basis") or {}
    if "legacy_data_prefix" in basis:
        source = f"{basis['legacy_data_prefix'].rstrip('/')}/{basis['legacy_source_root']}"
    else:
        source = basis.get("source")
    z = splits.get("zshift") or {}
    try:
        fp = Z.zshift_fingerprint(source, z, [r.sample_id for r in plan])
    except (KeyError, TypeError) as e:
        rep.add("plan", False, f"fingerprint: {type(e).__name__}: {e}")
        return
    rep.add("plan", fp == zb.get("fingerprint") == z.get("fingerprint"),
            f"build fingerprint {fp} reproduces from build.zshift.fingerprint_basis (source {source})")


# =====================================================================================================================
# build
# =====================================================================================================================
def _out_dir_ok(out: Path, root: Path | None = None) -> Path:
    o = Path(os.path.abspath(out))
    if os.path.lexists(o):
        raise B.Refused(f"--out {o} exists (it must not)")
    r = os.path.realpath(o.parent)
    for base in (*B.PROTECTED_DATA_ROOTS, os.fspath(L.data_root()), *([os.fspath(root)] if root else [])):
        if B._is_under(r, os.path.realpath(base)) or B._is_under(os.fspath(o), base):
            raise B.Refused(f"--out {o} lies under the data root {base}")
    return o


def built_spec(ctx: Ctx, lists: Mapping, index: Mapping) -> dict:
    """The subset spec with lifecycle 'built' and its list and index pins (key order of the specs in configs/datasets)."""
    order = ("version", "subset", "label", "lifecycle", "legacy_root", "extends", "rule", "assignment", "variants",
             "zshift", "pack", "lists", "index", "note")
    d = dict(ctx.raw)
    d["lifecycle"] = "built"
    d["lists"] = lists
    d["index"] = index
    out = {k: d[k] for k in order if k in d}
    S.validate_subset(out)
    return out


def build_subset(ref: L.DatasetRef, specs_root: str | os.PathLike | None = None, *, out: str | os.PathLike | None = None,
                 dry_run: bool = False, workers: int = 1, allow_env_drift: bool = False, pack: bool = False) -> dict:
    """Build a new subset (see the module docstring). Returns a summary dict.

    An in-place build runs in a ``data.build.build_session`` (preflight before any write, journal). Its
    writes come in an order that a re-run can finish: the z-shift copies, the union index rows of every planned file
    that has none, the subset folder (written into a temp folder and published whole), the version records
    (``additive_update``, which adopts only the planned files), and last the spec files in git. An interrupted build
    is resumed by running the same build again; a build whose version records already hold the subset only writes
    its spec files. ``pack``: the subset is packed afterwards (the spec must have a 'pack' block: checked first)."""
    import pandas as pd

    ctx = load_ctx(ref, specs_root)
    out_dir = _out_dir_ok(Path(out), ref.root) if out is not None else None
    vj = ctx.vj
    key = f"subset build {ref.version}/{ref.subset}"
    journal = B.read_journal(ref) if out_dir is None else None
    resuming = journal is not None and journal.get("key") == key
    if journal is not None and not resuming and ctx.raw["lifecycle"] == "draft":
        B.refuse_foreign_journal(ref, key)          # an unfinished build comes first (before any spec check)
    if out_dir is None and ctx.raw["lifecycle"] == "draft" and vj is not None \
            and ref.subset in (vj.get("subsets") or {}):
        return _finish_recorded(ctx, vj)
    if ctx.raw["lifecycle"] in ("built", "frozen") or (out_dir is None and ref.subset_dir.exists() and not resuming):
        _log.info("%s/%s is %s (or its folder exists): verifying only", ref.version, ref.subset, ctx.raw["lifecycle"])
        rep = verify_subset(ref, specs_root)
        return {"action": "verified", "ok": rep.ok, "checks": rep.checks}
    if vj is None:
        life = ctx.vspec["lifecycle"]
        why = (f"the version spec is a draft: initialise the version first with dl-lidar-lai-subset version-init "
               f"--version {ref.version}" if life == "draft" else
               f"the version spec is {life}, not a draft: pass the data root that holds this version (--root), or "
               "recover a version-init that stopped before writing VERSION.json (docs/DATA.md §5.2)")
        raise B.BuildError(f"{ref.version_json}: missing ({why})")
    if pack and "pack" not in ctx.raw:
        raise B.Refused(f"{ctx.spec_path}: --pack, but the spec has no 'pack' block (nothing was written)")
    why = B.spec_disagreement(ref, vj, ctx.vspec, S.version_spec_path(ref.version, ctx.specs_root))
    if why:
        raise B.Refused(why)
    if vj["spec"].get("integrity") != ctx.vspec.get("integrity") and not resuming:
        raise B.Refused(f"{S.version_spec_path(ref.version, ctx.specs_root)}: integrity differs from VERSION.json "
                        "(the spec file is behind or ahead of the data)")
    if ref.subset not in ctx.vspec["subsets"]:
        raise S.SpecError(f"{ref.subset} is not listed in the version spec's subsets")
    if ref.subset in (vj.get("subsets") or {}):
        raise B.Refused(f"{ref.subset} is already recorded in VERSION.json")
    S.check_against_stands(ctx.spec, ctx.rows)
    thin, angles, seed = ([], [], 0)
    plan: list[Z.PlanRow] = []
    planned: list[str] = []
    if ctx.is_zshift:
        check_zshift_variants(ctx)
        thin, angles, seed = derived_params(ctx)
        parent_dir = ref.subsets_dir / ctx.raw["extends"]
        if not (parent_dir / L.SPLITS_FILE).is_file():
            raise B.BuildError(f"the parent {ctx.raw['extends']} is not built ({parent_dir / L.SPLITS_FILE} missing)")
        parent_splits = read_raw_lists(parent_dir / L.SPLITS_FILE)
        S.check_list_facts(parent_splits["files"], ctx.parent_raw["lists"][L.SPLITS_FILE], "parent splits.json")
        plan = make_plan(ctx, parent_splits)
        planned = planned_outputs(plan, thin, angles)
        lists = Z.child_lists(parent_splits["files"], plan, thin, angles)
        S.check_child_lists(parent_splits["files"], lists, ctx.raw["zshift"]["variants"], "splits.json")
        # the parent's entries (a frozen parent may list oracle files the tree lacks): this build lists them but
        # does not compute them, so they must be in the base
        refuse_oracle_gaps(ref, oracle_gaps(ref, [e for k in L.SPLITS for e in parent_splits["files"][k]], vj))
        tasks, counts = Z.compute_tasks(ref.version_dir, plan, thin_pcts=thin, angles=angles, seed=seed,
                                        bin_height_m=ctx.bin_height_m)
        stray = Z.unlisted_present(ref.version_dir, plan, thin_pcts=thin, angles=angles,
                                   listed=B.read_files(ref.version_dir / B.FILES_FILE))
        if stray and not resuming:
            raise B.Refused(f"{len(stray)} planned file(s) exist in the base but are not in checks/files.sha256 "
                            f"(written outside a build), e.g. {stray[0]}; inspect them, never adopted silently")
        if stray:
            _log.info("resume: %d planned file(s) of the interrupted run are in the base and will be recorded",
                      len(stray))
        _log.info("z-shift plan: %d train/val + %d probe footprints; %d planned files, %d in the base, %d missing",
                  sum(r.kind == "train_val" for r in plan), sum(r.kind == "probe" for r in plan), counts["planned"],
                  counts["present"], counts["missing"])
    else:
        bf = base_files(ref, vj)
        lists = base_lists(ctx.spec, bf)
        refuse_oracle_gaps(ref, oracle_gaps(ref, [e for k in L.SPLITS for e in lists[k]], vj))
        absent = [e for k in L.SPLITS for e in lists[k] if not (ref.version_dir / e).is_file()]
        if absent:
            raise B.BuildError(f"{len(absent)} listed file(s) are not in the base, e.g. {absent[0]} (adding stands or "
                               "variants is a version operation)")
        counts = {"planned": 0, "present": 0, "missing": 0}
        for k in L.SPLITS:
            for st in ctx.spec["assignment"][k]:
                for kind in ctx.spec["variants"]:
                    if not any(e.startswith(f"{kind}/{st}/") for e in lists[k]):
                        raise B.BuildError(f"stand {st} has no {kind} files in the base")
    summary = {"version": ref.version, "subset": ref.subset, "lists": {k: len(v) for k, v in lists.items()},
               "plan_rows": len(plan), "zshift_files": counts}
    if dry_run:
        _log.info("dry run: %s", summary)
        return {"action": "dry-run", **summary}
    if out_dir is not None and counts["missing"]:
        raise B.Refused(f"{counts['missing']} planned file(s) are not in the base; --out cannot compute into the "
                        "base (build on a writable root)")

    def docs(env: dict | None) -> tuple[dict[str, bytes], dict]:
        """The files of the subset folder (name -> bytes) and what the spec files need."""
        out_files: dict[str, bytes] = {}
        files_block = {k: lists[k] for k in L.SPLITS}
        a = ctx.spec["assignment"]
        splits_doc: dict[str, Any] = {
            "seed": a["seed"], "ratios": a["ratios"], "n_stands": sum(len(a[k]) for k in L.SPLITS),
            "stands": {k: a[k] for k in L.SPLITS}, "n_files_per_split": {k: len(v) for k, v in files_block.items()},
            "files": files_block}
        index_file = ctx.specs_root / ref.version / f"{ref.subset}.index_order.txt.gz"
        if ctx.is_zshift:
            z = ctx.raw["zshift"]
            psrc = f"subsets/{ctx.raw['extends']}"
            params = {"seed": z["seed"], "min_height_m": z["min_height_m"],
                      "shift_sets_m": {str(k): v for k, v in sorted((int(k), v) for k, v in z["shift_sets_m"].items())},
                      "probe_shifts_m": z["probe_shifts_m"], "thin_remove_percent": thin, "rotate_angles_deg": angles,
                      "smoke": False}
            source = f"{ref.version}/{psrc}"
            fp = Z.zshift_fingerprint(source, params, [r.sample_id for r in plan])
            parent_n = {k: len(parent_splits["files"][k]) for k in L.SPLITS}
            splits_doc["zshift"] = {
                "built_by": TOOL, "built_utc": B.utc_now(), "source_splits": f"{psrc}/{L.SPLITS_FILE}",
                "source_n_files_per_split": parent_n,
                "added_n_files_per_split": {k: len(lists[k]) - parent_n[k] for k in L.SPLITS},
                "test_list_identical_to_source": lists["test"] == parent_splits["files"]["test"],
                "zshift_stands": {k: list(z["stands"][k]) for k in ("train", "val")},
                "variant_subdirs": list(ctx.spec["variants"]), "probe_file": f"{L.PROBE_FILE} (not a split)",
                "source": psrc, "out_root": f"subsets/{ref.subset}", **params,
                "bin_height_m": ctx.bin_height_m, "fingerprint": fp}
            probe = Z.probe_list(plan)
            probe_doc = {
                "kind": "zshift_probe",
                "note": ("Diagnostics only; NOT part of splits.json. Never train, select or calibrate on it. One shift "
                         "per original footprint of every test stand; files are listed under files.test so that "
                         "dl-lidar-lai-evaluate can score them via splits.output_file: probe_files.json (use another "
                         "eval.out_subdir)."),
                "seed": z["seed"], "probe_shifts_m": z["probe_shifts_m"], "stands": {"test": list(z["probe_stands"])},
                "n_files_per_split": {"test": len(probe)}, "files": {"test": probe}}
            out_files[L.PROBE_FILE] = B.json_bytes(probe_doc)
            out_files[L.PLAN_FILE] = Z.plan_csv_bytes(plan)
            pdir = ref.subsets_dir / ctx.raw["extends"]
            ix_bytes = (pdir / L.INDEX_FILE).read_bytes()
            csv_bytes = (pdir / "samples_index.csv").read_bytes() if (pdir / "samples_index.csv").is_file() else None
            ppin = ctx.parent_raw["index"]
            index_pin = {"order": ppin["order"], **({"file": index_file.name} if ppin["order"] == "legacy" else {}),
                         "n": ppin["n"], "sha256": ppin["sha256"]}
            order_bytes = ((ctx.specs_root / ref.version / ppin["file"]).read_bytes() if ppin["order"] == "legacy"
                           else None)
        else:
            union = pd.read_parquet(ref.version_dir / "samples" / "samples_index.parquet")
            stands = set(_index_stands(ctx))
            sub = union[union["stand_id"].isin(stands)].reset_index(drop=True)
            import io
            buf = io.BytesIO()
            sub.to_parquet(buf, index=False)
            ix_bytes, csv_bytes = buf.getvalue(), sub.to_csv(index=False).encode()
            ids = sub["sample_id"].astype(str).tolist()
            index_pin = {"order": "canonical", **S.index_facts(ids)}
            order_bytes = None
        out_files[L.SPLITS_FILE] = B.json_bytes(splits_doc)
        out_files[L.INDEX_FILE] = ix_bytes
        if csv_bytes is not None:
            out_files["samples_index.csv"] = csv_bytes
        list_pins = {L.SPLITS_FILE: S.list_facts(files_block)}
        if ctx.is_zshift:
            list_pins[L.PROBE_FILE] = S.list_facts({"test": probe})
        new_spec = built_spec(ctx, list_pins, index_pin)
        spec_bytes = B.dump_spec_like(ctx.spec_path, new_spec)
        sj: dict[str, Any] = {
            "version": ref.version, "subset": ref.subset, "spec_file": f"configs/datasets/{ref.version}/{ref.subset}.yaml",
            "spec_sha256": B.sha256_bytes(spec_bytes), "spec": new_spec, "lists": list_pins,
            "index": {"file": L.INDEX_FILE, "order": index_pin["order"], "n": index_pin["n"],
                      "sha256": index_pin["sha256"]},
            "stores": {}, "build": {"by": TOOL, "utc": B.utc_now(), **({"env": env} if env else {})}}
        if ctx.is_zshift:
            sj["parent"] = {"subset": ctx.raw["extends"],
                            "spec_sha256": B.sha256_bytes(S.subset_spec_path(ref.version, ctx.raw["extends"],
                                                                             ctx.specs_root).read_bytes()),
                            "lists": ctx.parent_raw["lists"]}
            zz = splits_doc["zshift"]
            sj["build"]["zshift"] = {k: zz[k] for k in ("built_by", "built_utc", "fingerprint",
                                                        "source_n_files_per_split", "added_n_files_per_split",
                                                        "test_list_identical_to_source")}
            sj["build"]["zshift"]["fingerprint_basis"] = {"source": source, "rule": Z.FINGERPRINT_RULE}
            sj["build"]["zshift"]["plan"] = {"rows": len(plan), **{k: counts[k] for k in ("planned", "present", "missing")}}
        out_files[L.SUBSET_JSON] = B.json_bytes(sj)
        return out_files, {"spec": new_spec, "spec_bytes": spec_bytes, "order_bytes": order_bytes,
                           "index_order_path": index_file, "lists": files_block}

    if out_dir is not None:
        out_files, res = docs(None)
        out_dir.mkdir(parents=True, exist_ok=False)
        for n, data in out_files.items():
            B.publish_bytes(out_dir / n, data)
        B.publish_bytes(out_dir / f"{ref.subset}.yaml", res["spec_bytes"])
        if res["order_bytes"] is not None:
            B.publish_bytes(out_dir / res["index_order_path"].name, res["order_bytes"])
        _log.info("built %s/%s into %s (the version was only read)", ref.version, ref.subset, out_dir)
        return {"action": "built-out", "out": str(out_dir), **summary}

    B.check_writer(ref)
    if ctx.is_zshift:
        B.check_writer(ref, rels=planned, vj=vj)
    B.check_specs_root(ctx.spec_path)
    with B.build_session(ref, key, cmd=" ".join(sys.argv)) as sess:
        vj = B.read_version_json(ref)
        env = B.check_env(vj, allow_drift=allow_env_drift)
        written_records: dict[str, str] = {}
        new_payload: dict[str, str] = {}
        if ctx.is_zshift:
            res_c = Z.compute_zshift(ref.version_dir, plan, thin_pcts=thin, angles=angles, seed=seed,
                                     bin_height_m=ctx.bin_height_m, workers=workers)
            new_payload = {w["path"]: w["sha256"] for w in res_c["written"]}
            oracle = B.regeneration_oracle(ref, vj)
            if oracle:                   # a computed file of the oracle matches its row before any record is written
                listed = B.read_files(ref.version_dir / B.FILES_FILE)
                B.check_regenerated(ref, [e for e in planned if e in oracle and e not in listed
                                          and (ref.version_dir / e).is_file()], vj)
            # rows for every planned file that has none (the new files, and those an interrupted run published)
            rows = Z.union_index_rows(ref.version_dir, plan, missing_union_rows(ref, planned))
            for kind, recs in sorted(rows.items()):
                for rel in B.merge_union_index(ref, f"{kind}/{kind}_index.parquet", recs,
                                               csv=True if not (ref.version_dir / kind / f"{kind}_index.parquet").exists()
                                               else None):
                    written_records[rel] = "generated"
            _log.info("z-shift compute: %d files written into the base", len(new_payload))
        out_files, res = docs(env)
        if ref.subset_dir.exists():          # published by the interrupted run (resume only, see above)
            names = _reusable_subset_dir(ref, out_files, res)
            _log.info("resume: the subset folder of the interrupted run matches this build; it is recorded as is")
        else:
            tmp = B.tmp_path(ref.subset_dir)
            B.make_dirs(tmp)
            for n, data in out_files.items():
                B.publish_bytes(tmp / n, data)
            B.publish_dir(tmp, ref.subset_dir)
            names = list(out_files)
        for n in names:
            written_records[f"subsets/{ref.subset}/{n}"] = "generated"
        ev = B.additive_update(
            ref, written=written_records, files_sha256=new_payload, payload_written=planned, session=sess,
            event={"event": "subset built", "subset": ref.subset, "by": TOOL,
                   "what": (f"z-shift subset (extends {ctx.raw['extends']}): {len(plan)} plan rows, "
                            f"{len(new_payload)} new base files" if ctx.is_zshift else
                            f"base subset by rule {ctx.spec['rule']!r}")},
            version_spec_path=S.version_spec_path(ref.version, ctx.specs_root),
            subsets={ref.subset: {"spec_sha256": B.sha256_bytes(res["spec_bytes"]), "lifecycle": "built"}}, env=env)
        # the spec files in git come last: the data records are complete first, so a build that stops here is
        # finished from them (``_finish_recorded``)
        _write_spec_files(ctx, res["spec_bytes"], res["order_bytes"], res["index_order_path"])
    _log.info("built %s/%s: %s; version records updated (%s)", ref.version, ref.subset, summary["lists"],
              ev["integrity"])
    return {"action": "built", **summary, "new_payload": len(new_payload), "event": ev,
            **({"resumed": True} if sess.resume else {})}


def _write_spec_files(ctx: Ctx, spec_bytes: bytes, order_bytes: bytes | None, order_path: Path) -> None:
    B.write_spec_file(ctx.spec_path, spec_bytes)
    if order_bytes is not None and not order_path.exists():
        B.publish_spec_file(order_path, order_bytes)


def _reusable_subset_dir(ref: L.DatasetRef, out_files: Mapping[str, bytes], res: Mapping) -> list[str]:
    """The subset folder an interrupted build published, if it is what this build makes (else Refused): the same
    files; byte-equal except splits.json and subset.json, whose build times differ: there the lists and the spec."""
    sd = ref.subset_dir
    have = sorted(p.name for p in sd.iterdir())
    if have != sorted(out_files):
        raise B.Refused(f"{sd}: holds {have}, this build makes {sorted(out_files)}; inspect it")
    for n, data in out_files.items():
        got = (sd / n).read_bytes()
        if n == L.SPLITS_FILE:
            same = json.loads(got)["files"] == res["lists"]
        elif n == L.SUBSET_JSON:
            d = json.loads(got)
            same = d.get("spec") == res["spec"] and d.get("spec_sha256") == B.sha256_bytes(res["spec_bytes"])
        else:
            same = got == data
        if not same:
            raise B.Refused(f"{sd / n}: differs from what this build makes (an interrupted build of another spec?); "
                            "inspect it")
    return have


def _finish_recorded(ctx: Ctx, vj: Mapping) -> dict:
    """The version records hold the subset but its spec file is still a draft: the build stopped after
    ``additive_update``. Writes the spec files from the recorded subset.json (its spec sha256 is the one VERSION.json
    pins), nothing under data/."""
    ref = ctx.ref
    sj = json.loads(ref.subset_json.read_text())
    want = ((vj.get("subsets") or {}).get(ref.subset) or {}).get("spec_sha256")
    spec_bytes = B.dump_spec_like(ctx.spec_path, sj["spec"])
    if B.sha256_bytes(spec_bytes) != want or sj.get("spec_sha256") != want:
        raise B.Refused(f"{ref.subset}: VERSION.json records spec sha256 {str(want)[:12]}, the subset.json spec "
                        f"gives {B.sha256_bytes(spec_bytes)[:12]}; inspect {ref.subset_dir}")
    order_bytes = None
    order_path = ctx.specs_root / ref.version / f"{ref.subset}.index_order.txt.gz"
    if sj["spec"]["index"]["order"] == "legacy" and ctx.parent_raw is not None:
        order_bytes = (ctx.specs_root / ref.version / ctx.parent_raw["index"]["file"]).read_bytes()
    with B.version_lock(ref):
        _write_spec_files(ctx, spec_bytes, order_bytes, order_path)
        j = B.read_journal(ref)
        if j is not None and j.get("key") == f"subset build {ref.version}/{ref.subset}" and not B.tree_problems(ref):
            os.unlink(B.journal_path(ref))
    _log.info("%s/%s: recorded in VERSION.json; wrote its spec file (the build had stopped before it)",
              ref.version, ref.subset)
    return {"action": "finished", "version": ref.version, "subset": ref.subset}


# =====================================================================================================================
# draft
# =====================================================================================================================
def default_pack(vspec: Mapping) -> dict:
    """The default pack block, that of the subsets of v1 and v2 (chunk 256 samples, blosc zstd 3 + shuffle, strings
    zstd 0), with the column geometry of the version's samples stage."""
    sm = vspec["contract"]["stages"]["samples"]
    return {"chunk_samples": 256, "chunk_points": 1000000,
            "codec": {"name": "blosc", "cname": "zstd", "clevel": 3, "shuffle": "shuffle"},
            "string_codec": {"name": "zstd", "level": 0},
            "n_z": int(sm["max_height_m"]) // int(sm["prediction_size_z"]), "max_height_m": int(sm["max_height_m"]),
            "prediction_size_z_m": int(sm["prediction_size_z"])}


def draft_spec(version: str, subset: str, *, rule: str, label: str, rows: Sequence[Mapping], seed: int = 1337,
               ratios: Mapping[str, float] | None = None, variants: Sequence[str] = BASE_VARIANTS,
               note: str | None = None, pack: Mapping | None = None) -> dict:
    """A draft base-subset spec: the rule's stands assigned by ``split_stands`` (random.Random(seed).shuffle of the
    sorted stand ids), the assignment then pinned; ``pack``: the pack block (``default_pack``)."""
    from ..splits.stand_split import split_stands

    ratios = dict(ratios or {"train": 0.7, "val": 0.15, "test": 0.15})
    stands = S.resolve_rule(rule, rows)
    if not stands:
        raise S.SpecError(f"rule {rule!r} selects no stand")
    a = split_stands(stands, ratios=ratios, seed=seed)
    d = {"version": version, "subset": subset, "label": label, "lifecycle": "draft", "rule": rule,
         "assignment": {"seed": seed, "ratios": {k: ratios[k] for k in L.SPLITS}, **{k: a[k] for k in L.SPLITS}},
         "variants": list(variants)}
    if pack is not None:
        d["pack"] = dict(pack)
    if note:
        d["note"] = note
    return S.validate_subset(d)


def draft_zshift_spec(version: str, subset: str, *, parent: Mapping, vspec: Mapping, rows: Sequence[Mapping],
                      label: str, min_height_m: int, shift_sets_m: Mapping[int, Sequence[int]],
                      probe_shifts_m: Sequence[int], note: str | None = None) -> dict:
    """A draft z-shift child spec: ``extends`` the parent; seed, salts, thinning percentages and rotation
    angles from the version's stages; the z-shift variants mirror the parent's variants; the z-shift stands are the
    parent's train/val stands with nominal_height_m >= min_height_m (``specs.zshift_selection``: each needs a shift
    set), the probe stands its test stands; the parent's pack block restated."""
    st = vspec["contract"]["stages"]
    z: dict[str, Any] = {
        "min_height_m": int(min_height_m),
        "shift_sets_m": {int(h): sorted(int(x) for x in d) for h, d in sorted(shift_sets_m.items())},
        "probe_shifts_m": [int(x) for x in probe_shifts_m], "seed": int(st["seed"]),
        "salt": st["zshift"]["salt"], "probe_salt": st["zshift"]["probe_salt"],
        "thin_remove_percent": list(st["thinning"]["remove_percent_list"]),
        "rotate_angles_deg": list(st["rotate"]["angles_deg"]),
        "variants": [ZSHIFT_OF[k] for k in parent["variants"] if k in ZSHIFT_OF]}
    z["stands"] = S.zshift_selection({"subset": subset, "assignment": parent["assignment"], "zshift": z}, rows)
    z["probe_stands"] = list(parent["assignment"]["test"])
    d: dict[str, Any] = {"version": version, "subset": subset, "label": label, "lifecycle": "draft",
                         "extends": parent["subset"], "zshift": z}
    if "pack" in parent:
        d["pack"] = dict(parent["pack"])
    if note:
        d["note"] = note
    S.validate_subset(d)
    S.effective_subset(d, parent)
    return d


def _shift_sets(text: str) -> dict[int, list[int]]:
    """'25:4,6,8;30:2,4' -> {25: [4, 6, 8], 30: [2, 4]}."""
    out: dict[int, list[int]] = {}
    for part in (p for p in text.split(";") if p.strip()):
        h, _, ds = part.partition(":")
        out[int(h)] = [int(x) for x in ds.split(",") if x.strip()]
    if not out:
        raise S.SpecError(f"--shift-sets {text!r}: expected 'H:d1,d2;H2:...'")
    return out


# =====================================================================================================================
# CLI
# =====================================================================================================================
def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog=TOOL, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build", "verify", "draft", "recover", "version-init", "version-unfreeze", "restore",
                 "record-content"):
        p = sub.add_parser(name)
        p.add_argument("--version", required=True)
        p.add_argument("--subset", required=name in ("build", "verify", "draft"), default=None)
        p.add_argument("--root", default=None, help=f"data root (default ${L.DATA_ROOT_ENV} or REPO/data)")
        p.add_argument("--specs-root", default=None, help=f"configs/datasets folder (default ${S.SPECS_ROOT_ENV} or "
                                                          "REPO/configs/datasets)")
        p.add_argument("--log-dir", default=None, help="log folder (default REPO/logs/subset; never data/)")
        p.add_argument("--report", default=None, help="write the JSON result here (never under data/)")
        if name == "verify":
            p.add_argument("--no-files", action="store_true", help="skip the per-entry existence check")
            p.add_argument("--subset-dir", default=None, help="verify a folder built with --out instead")
            p.add_argument("--stores", action="store_true",
                           help="also re-hash every zarr store file against its store_info.json (reads the stores)")
        if name == "build":
            p.add_argument("--out", default=None, help="build the subset folder here (must not exist, outside data/)")
            p.add_argument("--dry-run", action="store_true")
            p.add_argument("--pack", action="store_true", help="pack the zarr stores afterwards (dl-lidar-lai-pack-zarr)")
            p.add_argument("--workers", type=int, default=1)
            p.add_argument("--allow-env-drift", action="store_true")
        if name == "draft":
            p.add_argument("--label", required=True)
            p.add_argument("--rule", default=None, help="a base subset: the rule over the stands table")
            p.add_argument("--extends", default=None, help="a z-shift subset: the parent subset (built)")
            p.add_argument("--min-height", type=int, default=None, help="z-shift: train/val stands >= this height")
            p.add_argument("--shift-sets", default=None, help="z-shift: 'H:d1,d2;H2:...' deltas (m) per stand height")
            p.add_argument("--probe-shifts", default=None, help="z-shift: probe deltas (m), comma-separated")
            p.add_argument("--seed", type=int, default=1337)
            p.add_argument("--ratios", default="0.7,0.15,0.15")
            p.add_argument("--variants", default=",".join(BASE_VARIANTS))
            p.add_argument("--note", default=None)
            g = p.add_mutually_exclusive_group(required=True)
            g.add_argument("--write", action="store_true", help="write into the specs root (and list it in the version)")
            g.add_argument("--spec-out", default=None)
        if name == "recover":
            p.add_argument("--remove-temps", action="store_true",
                           help="remove the temps of dead builders (never a listed or published name)")
        if name == "version-init":
            p.add_argument("--allow-env-drift", action="store_true")
        if name == "version-unfreeze":
            g = p.add_mutually_exclusive_group()
            g.add_argument("--dry-run", action="store_true",
                           help="report what would be written and what refuses the apply now (the default)")
            g.add_argument("--apply", action="store_true",
                           help="rewrite the version spec's lifecycle frozen -> built and VERSION.json (never payload; "
                                "existing files are never overwritten in any version)")
            p.add_argument("--reason", default=None, help="why (required with --apply; goes into the append log)")
        if name == "restore":
            g = p.add_mutually_exclusive_group()
            g.add_argument("--dry-run", action="store_true",
                           help="report the listed, present and missing derived files and what refuses an apply "
                                "(the default)")
            g.add_argument("--apply", action="store_true",
                           help="regenerate the missing derived files; each is published only if it is accepted by "
                                "its listed sha256 or, with checks/content.jsonl.gz, by its content")
            p.add_argument("--workers", type=int, default=1)
            p.add_argument("--allow-env-drift", action="store_true")
            p.add_argument("--check-present", default=None,
                           help="also regenerate N random present files per kind, or 'all', in memory and check them "
                                "as a restore does (read-only)")
            p.add_argument("--sample-seed", type=int, default=0, help="the seed of --check-present N")
            p.add_argument("--exact", action="store_true",
                           help="accept a regenerated file only with its listed sha256, not by its content")
        if name == "record-content":
            p.add_argument("--workers", type=int, default=8)
    return ap


def _pack(ref: L.DatasetRef, out: str | None, specs_root: str | None, log_dir: Path, *,
          allow_env_drift: bool = False) -> int:
    """Delegate to ``dl-lidar-lai-pack-zarr``: in place (data/<v>/subsets/<s>/zarr, version records
    updated) or, after ``build --out OUT``, a verification copy ``OUT/zarr/<split>/store.zarr`` read through
    ``--subset-dir OUT``. The config is a temp file outside data/. ``allow_env_drift``: build's --allow-env-drift is
    passed on, so the pack step accepts (and records) the drift the build accepted."""
    import subprocess
    import tempfile

    import yaml

    cfg = {"dataset": {"version": ref.version, "subset": ref.subset, "root": os.fspath(ref.root)}}
    log_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, dir=log_dir, prefix="pack_") as f:
        yaml.safe_dump(cfg, f)
    cmd = [sys.executable, "-m", "dl_lidar_lai.cli.pack_zarr", "--config", f.name, "--log-dir", os.fspath(log_dir)]
    if out:
        cmd += ["--out", os.path.join(out, "zarr"), "--subset-dir", os.fspath(out)]
    elif specs_root:
        cmd += ["--specs-root", os.fspath(specs_root)]
    if allow_env_drift:
        cmd += ["--allow-env-drift"]
    _log.info("pack: $ %s", " ".join(cmd))
    try:
        return subprocess.run(cmd, check=False).returncode
    finally:
        os.unlink(f.name)


def _print_unfreeze(result: Mapping, ref: L.DatasetRef) -> None:
    act = result["action"]
    head = {"dry-run": "DRY RUN, nothing written", "unfrozen": "applied", "finished": "finished an interrupted apply",
            "unchanged": "already unfrozen, nothing written"}[act]
    print(f"{TOOL} version-unfreeze {ref.version}: {head}; lifecycle {result['lifecycle']['from']} -> "
          f"{result['lifecycle']['to']}")
    verb = "would replace" if act == "dry-run" else "replaced"
    for w in result["writes"]:
        if w["path"] == "VERSION.json":
            print(f"  {verb} {ref.version_json} ({w['what']})")
        else:
            print(f"  {verb} {w['path']} (sha256 {w['sha256_now'][:12]} -> {w['sha256_new'][:12]}"
                  f"{'; only its lifecycle line changes' if w['lifecycle_line_only'] else ''})")
    print(f"  no payload, no checks file; subsets: "
          + ", ".join(f"{n} ({life})" for n, life in sorted(result["subsets"].items())))
    if result.get("event"):
        ev = result["event"]
        print(f"  append-log event: {ev['event']!r} by {ev['user']} ({ev['by']}), reason {ev['reason']!r}, "
              f"previous lifecycle {ev['previous_lifecycle']}")
    if act == "dry-run":
        for b in result["blockers"]:
            print(f"  the apply would be refused now: {b}")
        if not result["blockers"]:
            print(f"  apply: {TOOL} version-unfreeze --version {ref.version} --apply --reason TEXT")


def _print_restore(result: Mapping, ref: L.DatasetRef) -> None:
    if result["action"] == "restore":
        print(f"{TOOL} restore {ref.version}: applied; {result['missing']} listed derived file(s) were missing")
    else:
        print(f"{TOOL} restore {ref.version}: DRY RUN, nothing written; {result['missing']} listed derived file(s) "
              "missing")
    for kind, c in result["per_kind"].items():
        print(f"  {kind:24s} listed {c.get('listed', 0):6d}  present {c.get('present', 0):6d}  "
              f"missing {c.get('missing', 0):6d}")
    if not result.get("content_record"):
        print(f"  no checks/content.jsonl.gz: a regenerated file is accepted only with its listed sha256")
    if result.get("env_drift"):
        print(f"  environment drift (recorded; every file is still checked by its bytes or content): "
              f"{result['env_drift']}")
    for q in result["problems"][:10]:
        print(f"  problem: {q}")
    if len(result["problems"]) > 10:
        print(f"  ... {len(result['problems'])} problems")
    for b in result.get("blockers", [])[:10]:
        print(f"  the apply would be refused now: {b}")
    cp = result.get("check_present")
    if cp:
        print(f"  check-present: {cp['accepted']}/{cp['checked']} accepted ({cp['bytes']} by bytes, {cp['content']} "
              f"by content, {cp['equivalent']} equivalent, largest relative deviation {cp['max_rel_dev']:.2g}), "
              f"{cp['n_failures']} stand(s) failed")
        for f in cp["failures"][:5]:
            print(f"    failed: {f}")
    if result["action"] == "restore":
        lv = result.get("levels")
        print(f"  restored {result['restored']} file(s): {result.get('restored_per_kind', {})}"
              + (f" ({lv['bytes']} by bytes, {lv['content']} by content, {lv['equivalent']} equivalent)" if lv else ""))
    elif result["missing"] and not result["problems"] and not result.get("blockers"):
        print(f"  apply: {TOOL} restore --version {ref.version} --apply [--workers N]")


def _draft(a: argparse.Namespace, ref: L.DatasetRef | None = None) -> dict:
    sr = S.specs_root(a.specs_root)
    rows = S.read_stands(sr / a.version / S.STANDS_FILE)
    vspec = S.load_version(a.version, sr)
    if (a.rule is None) == (a.extends is None):
        raise S.SpecError("draft: give --rule (a base subset) or --extends (a z-shift subset)")
    if a.extends is not None:
        if a.min_height is None or not a.shift_sets or not a.probe_shifts:
            raise S.SpecError("draft --extends: --min-height, --shift-sets and --probe-shifts are required")
        parent = S.load_subset(a.version, a.extends, sr, resolve=False)
        d = draft_zshift_spec(a.version, a.subset, parent=parent, vspec=vspec, rows=rows, label=a.label,
                              min_height_m=a.min_height, shift_sets_m=_shift_sets(a.shift_sets),
                              probe_shifts_m=[int(x) for x in a.probe_shifts.split(",") if x.strip()], note=a.note)
    else:
        ratios = dict(zip(L.SPLITS, (float(x) for x in a.ratios.split(","))))
        d = draft_spec(a.version, a.subset, rule=a.rule, label=a.label, rows=rows, seed=a.seed, ratios=ratios,
                       variants=[v for v in a.variants.split(",") if v], note=a.note, pack=default_pack(vspec))
    text = S.dump_yaml(d, header=f"Subset spec {a.version}/{a.subset} (draft, written by {TOOL} draft).\n"
                                 "Lifecycle draft: dl-lidar-lai-subset build pins its lists and index.")
    if a.write:
        p = S.subset_spec_path(a.version, a.subset, sr)
        if p.exists():
            raise B.Refused(f"{p} exists")
        vj = B.read_version_json(ref) if ref is not None else None
        why = B.spec_disagreement(ref, vj, vspec, S.version_spec_path(a.version, sr)) if vj is not None else None
        if why:                              # the version spec is rewritten below
            raise B.Refused(f"{why}; nothing was written")
        B.publish_spec_file(p, text.encode())
        vp = S.version_spec_path(a.version, sr)
        v = S.load_version(a.version, sr)
        if a.subset not in v["subsets"]:
            v["subsets"].append(a.subset)
            B.write_spec_file(vp, B.dump_spec_like(vp, v))
        print(f"wrote {p} (and listed it in {vp})")
    else:
        B.publish_spec_file(Path(a.spec_out), text.encode())
        print(f"wrote {a.spec_out}")
    return {"action": "draft", "spec": d}


def main(argv: Sequence[str] | None = None) -> int:
    a = _parser().parse_args(argv)
    result: dict = {"action": a.cmd}
    try:
        log_dir = B.refuse_out_in_data(a.log_dir, "--log-dir") if a.log_dir else L.REPO / "logs" / "subset"
        if a.report:
            B.refuse_out_in_data(a.report, "--report")
        setup_logging(log_dir=log_dir, log_file=f"{a.cmd}.log")
        root = Path(a.root).absolute() if a.root else L.data_root()
        ref = L.DatasetRef(a.version, getattr(a, "subset", None), root)
        if a.cmd == "verify":
            rep = verify_subset(ref, a.specs_root, check_files=not a.no_files,
                                subset_dir=Path(a.subset_dir).absolute() if a.subset_dir else None,
                                check_stores=a.stores)
            result = {"action": "verify", "ok": rep.ok, "checks": rep.checks}
            n_bad = sum(not c["ok"] for c in rep.checks)
            print(f"{TOOL} verify {a.version}/{a.subset}: {'PASSED' if rep.ok else 'FAILED'} "
                  f"({len(rep.checks) - n_bad} ok, {n_bad} failed)")
            rc = 0 if rep.ok else 1
        elif a.cmd == "build":
            result = build_subset(ref, a.specs_root, out=a.out, dry_run=a.dry_run, workers=a.workers,
                                  allow_env_drift=a.allow_env_drift, pack=a.pack)
            rc = 0 if result.get("ok", True) else 1
            # pack after a build; a verified (built) subset only if it has no stores yet
            if a.pack and rc == 0 and not a.dry_run and (result["action"] != "verified" or not ref.zarr_dir.exists()):
                rc = _pack(ref, a.out, a.specs_root, log_dir, allow_env_drift=a.allow_env_drift)
            print(f"{TOOL} build {a.version}/{a.subset}: {result['action']} {result.get('lists', '')}")
        elif a.cmd == "recover":
            result = {"action": "recover", **B.recover(ref, remove_temps=a.remove_temps)}
            j = result["journal"]
            print(f"{TOOL} recover {a.version}: {'consistent' if result['consistent'] else 'NOT consistent'}; "
                  f"journal {'none' if j is None else repr(j.get('key')) + (' removed' if result['journal_removed'] else ' kept')}; "
                  f"{len(result['leftovers'])} leftover(s), {len(result['removed'])} removed, "
                  f"{len(result['problems'])} record problem(s)")
            for q in result["problems"][:10]:
                print(f"  problem: {q}")
            for q in result["unrecorded"][:20]:
                print(f"  unrecorded: {q}")
            if result["unrecorded"]:
                print(f"  {len(result['unrecorded'])} unrecorded file(s) (never deleted by this tool; a failed build's "
                      "outputs are cleared by hand, docs/DATA.md §5)")
            if j is not None and not result["journal_removed"]:
                print(f"  the interrupted build resumes when it is run again: {j.get('cmd') or j.get('key')}")
            rc = 0 if result["consistent"] else 1
        elif a.cmd == "version-unfreeze":
            result = B.version_unfreeze(ref, specs_root=a.specs_root, reason=a.reason, apply=a.apply)
            _print_unfreeze(result, ref)
            rc = 3 if result.get("blockers") else 0
        elif a.cmd == "restore":
            from ..data import restore as R

            cp = a.check_present
            if cp is not None and cp != "all":
                cp = int(cp)
                if cp < 1:
                    raise S.SpecError("--check-present: a positive count or 'all'")
            result = R.restore(ref, apply=a.apply, workers=a.workers, allow_env_drift=a.allow_env_drift,
                               check_present=cp, sample_seed=a.sample_seed, cmd=" ".join(sys.argv), exact=a.exact,
                               specs_root=a.specs_root)
            _print_restore(result, ref)
            rc = 0
            if result.get("check_present", {}).get("n_failures"):
                rc = 1
            if not a.apply and (result["problems"] or result.get("blockers")):
                rc = 3
        elif a.cmd == "record-content":
            from ..data import restore as R

            result = R.record_content(ref, workers=a.workers, cmd=" ".join(sys.argv), specs_root=a.specs_root)
            print(f"{TOOL} record-content {ref.version}: {result['files']} file(s), "
                  f"{result['record_bytes'] / 1e6:.1f} MB -> {ref.version_dir / R.CONTENT_FILE}")
            rc = 0
        elif a.cmd == "version-init":
            ev = B.version_init(ref, specs_root=a.specs_root, allow_env_drift=a.allow_env_drift)
            result = {"action": "version-init", "event": ev}
            print(f"{TOOL} version-init {a.version}: {ev['stands']} stands; lifecycle {ev['previous_lifecycle']} -> "
                  f"{ev['lifecycle']}; {ref.version_json} written")
            rc = 0
        else:
            result = _draft(a, ref)
            rc = 0
    except (S.SpecError, L.LayoutError, B.BuildError, Z.ZShiftPlanError, OSError) as e:
        _log.error("%s: %s", type(e).__name__, e)
        print(f"{TOOL} {a.cmd}: {type(e).__name__}: {e}", file=sys.stderr)
        result, rc = {"action": a.cmd, "error": f"{type(e).__name__}: {e}"}, 3 if isinstance(e, B.Refused) else 2
    if a.report:
        Path(a.report).write_text(json.dumps(result, indent=2, default=str) + "\n")
    return rc


if __name__ == "__main__":
    sys.exit(main())
