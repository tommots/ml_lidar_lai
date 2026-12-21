"""Dataset specs: the version spec, the subset specs and the stands table.

The specs in git are the authority over the synthetic datasets (docs/DATA.md §3):

    configs/datasets/<version>.yaml                    version spec: label, lifecycle, contract (upstream pins,
                                                       stage settings, env lock), kinds, stands table, integrity
    configs/datasets/<version>/stands.csv              stands table (one row per stand, typed columns, see STANDS)
    configs/datasets/<version>/<subset>.yaml           subset spec: rule + pinned assignment, or ``extends`` + zshift
    configs/datasets/<version>/<subset>.index_order.txt.gz
                                                       ``index.order: legacy``: the sample_id order of the index

Copies live in data/<version>/ (VERSION.json, checks/stands.csv, subsets/<s>/subset.json). The loaders here are small
and strict: an unknown or missing key is an error, never a default.

Lifecycles (``LIFECYCLES``): a version spec is a draft until ``ml-lidar-lai-subset version-init`` initializes it
(a draft has no integrity pins); version-init writes the integrity pins and sets 'built', in the spec file and
VERSION.json alike. A built version takes new files, new subsets and new stores; a frozen one only the files of its
regeneration oracle, and ``ml-lidar-lai-subset version-unfreeze`` moves it to 'built'. A subset spec is a draft
until ``ml-lidar-lai-subset build`` pins its lists and index ('built'). A built or frozen subset pins the sha256 of
each ordered list (``layout.list_sha256``: UTF-8, '\\n'-joined version-relative entries in list order). A frozen
version only holds frozen subsets; a built version may hold frozen ones too (v1: its subsets are frozen, the record
of the runs trained on them).

Subset rules are Python-syntax expressions over the stands table (``foliage_pct <= 75``, ``n_conifers == 0``,
``True``); names are columns, and a missing column or an empty value is an error. Only comparisons, ``and``/``or``/
``not``, ``in`` with literal tuples/lists, and literals are allowed.

A z-shift subset ``extends`` its parent: stands, assignment and test list are inherited and never restated. Its lists
are the parent lists with sorted additions appended (``check_child_lists``), and its zshift stands are the parent's
train/val stands with ``nominal_height_m >= zshift.min_height_m`` (``zshift_selection``).

``contract_sha256`` hashes the version contract without its location and annotation fields (``contract_hash_view``:
the env lock paths, mesh_root, scan_root, growpy.repo and every ``note``). ``VERSION.json`` also records
``spec_sha256``, the hash of the spec file as built; a later edit of a location field, a note or a comment changes the
file but not what the data is, so a spec file is compared with the recorded spec through ``same_spec``
(``spec_hash_view``: the spec without those fields), never by its file hash alone. The zarr sidecar
``store_info.json`` has one schema (``validate_store_info``) and one content rule (``store_content_sha256``) for every
writer and reader.
"""
from __future__ import annotations

import ast
import csv
import gzip
import hashlib
import io
import os
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml

from . import layout as L

SPECS_ROOT = L.REPO / "configs" / "datasets"
LIFECYCLES: tuple[str, ...] = ("draft", "built", "frozen")
INDEX_ORDERS: tuple[str, ...] = ("legacy", "canonical")
LIST_FILES: tuple[str, ...] = (L.SPLITS_FILE, L.PROBE_FILE)
STANDS_FILE = "stands.csv"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class SpecError(ValueError):
    """A spec, a stands table or a list that does not fit the schema (never silently repaired)."""


# --- schema helpers ------------------------------------------------------------------------------------------------
def _fail(where: str, msg: str) -> None:
    raise SpecError(f"{where}: {msg}")


def _keys(d: Any, where: str, required: Iterable[str], optional: Iterable[str] = ()) -> Mapping:
    if not isinstance(d, Mapping):
        _fail(where, f"expected a mapping, got {type(d).__name__}")
    req, opt = set(required), set(optional)
    unknown = sorted(str(k) for k in d if k not in req | opt)
    missing = sorted(k for k in req if k not in d)
    if unknown:
        _fail(where, f"unknown key(s) {unknown}")
    if missing:
        _fail(where, f"missing key(s) {missing}")
    return d


def _str(v: Any, where: str, *, empty: bool = False) -> str:
    if not isinstance(v, str) or (not empty and not v):
        _fail(where, f"expected a{'' if empty else ' non-empty'} string, got {v!r}")
    return v


def _int(v: Any, where: str, *, minimum: int | None = None) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        _fail(where, f"expected an integer, got {v!r}")
    if minimum is not None and v < minimum:
        _fail(where, f"expected >= {minimum}, got {v}")
    return v


def _num(v: Any, where: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        _fail(where, f"expected a number, got {v!r}")
    return float(v)


def _bool(v: Any, where: str) -> bool:
    if not isinstance(v, bool):
        _fail(where, f"expected true/false, got {v!r}")
    return v


def _hex(v: Any, where: str) -> str:
    if not isinstance(v, str) or not _HEX64.match(v):
        _fail(where, f"expected a sha256 hex digest, got {v!r}")
    return v


def _abs(v: Any, where: str) -> str:
    s = _str(v, where)
    if not os.path.isabs(s):
        _fail(where, f"expected an absolute path, got {s!r}")
    return s


def _location(v: Any, where: str) -> str:
    """A file location: repo-relative POSIX path (normalized, no '..') or an absolute path."""
    s = _str(v, where)
    if os.path.isabs(s):
        if os.path.normpath(s) != s:
            _fail(where, f"expected a normalised absolute path, got {s!r}")
        return s
    if "\\" in s or os.path.normpath(s) != s or any(p in (".", "..") for p in s.split("/")):
        _fail(where, f"expected a normalised repo-relative POSIX path without '..', got {s!r}")
    return s


def _name(v: Any, where: str) -> str:
    try:
        return L._check_name(v, where)
    except L.LayoutError as e:
        raise SpecError(str(e)) from None


def _list(v: Any, where: str, item, *, unique: bool = True, empty: bool = True) -> list:
    if not isinstance(v, list):
        _fail(where, f"expected a list, got {type(v).__name__}")
    if not empty and not v:
        _fail(where, "expected a non-empty list")
    out = [item(x, f"{where}[{i}]") for i, x in enumerate(v)]
    if unique and len(set(map(repr, out))) != len(out):
        _fail(where, "duplicate items")
    return out


def _kinds(v: Any, where: str) -> list[str]:
    out = _list(v, where, _str, empty=False)
    bad = [k for k in out if k not in L.KINDS]
    if bad:
        _fail(where, f"unknown kind(s) {bad} (expected from {', '.join(L.KINDS)})")
    return out


def _ints(v: Any, where: str) -> list[int]:
    return _list(v, where, _int, empty=False)


# --- version spec --------------------------------------------------------------------------------------------------
# Stage settings that fix the bytes under existing names (the immutable part with upstream and env). Run-time knobs
# (workers, overwrite, resume, output folders) are not part of a version.
STAGE_KEYS: Mapping[str, tuple[str, ...]] = {
    "ground_filter": ("z_min", "suffix"),
    "voxelize": ("resolution", "zarr_chunk_xy", "zarr_chunk_z", "zarr_compressor", "leaf_identification",
                 "leaves_double_sided", "mesh_face_chunk", "pc_use_filtered", "store_point_xyz",
                 "store_number_of_returns", "store_return_number", "validate"),
    "samples": ("context_size_xy", "prediction_size_xy", "prediction_size_z", "stride_xy", "max_height_m",
                "min_points_per_sample", "drop_if_no_leaf_in_context", "zero_profile_below_z_min_m", "format",
                "per_stand_subdir"),
    "thinning": ("remove_percent_list",),
    "rotate": ("angles_deg",),
    "zshift": ("salt", "probe_salt"),
}


def validate_version(spec: Any, *, where: str = "version spec") -> dict:
    """Check a version spec (as loaded from YAML); returns it unchanged."""
    d = _keys(spec, where, ("version", "label", "lifecycle", "contract", "kinds", "stands", "subsets"),
              ("integrity", "legacy_roots", "note"))
    _name(d["version"], f"{where}.version")
    _str(d["label"], f"{where}.label")
    if d["lifecycle"] not in LIFECYCLES:
        _fail(f"{where}.lifecycle", f"expected one of {LIFECYCLES}, got {d['lifecycle']!r}")
    c = _keys(d["contract"], f"{where}.contract", ("upstream", "stages", "env"))
    w = f"{where}.contract.upstream"
    u = _keys(c["upstream"], w, ("mesh_root", "growpy", "scan_root", "scan_setting", "scan_runs", "helios_build"))
    _abs(u["mesh_root"], f"{w}.mesh_root")
    _abs(u["scan_root"], f"{w}.scan_root")
    g = _keys(u["growpy"], f"{w}.growpy", ("repo", "commit", "note"))
    _abs(g["repo"], f"{w}.growpy.repo")
    if g["commit"] is not None:
        _str(g["commit"], f"{w}.growpy.commit")
    _str(g["note"], f"{w}.growpy.note")
    ss = _keys(u["scan_setting"], f"{w}.scan_setting", ("setting", "pulse_ns", "window_ns"))
    _str(ss["setting"], f"{w}.scan_setting.setting")
    _num(ss["pulse_ns"], f"{w}.scan_setting.pulse_ns")
    _num(ss["window_ns"], f"{w}.scan_setting.window_ns")
    _str(u["scan_runs"], f"{w}.scan_runs")
    hb = _keys(u["helios_build"], f"{w}.helios_build", ("version", "docker_image"), ("predecessor_image",))
    _str(hb["version"], f"{w}.helios_build.version")
    _str(hb["docker_image"], f"{w}.helios_build.docker_image")
    if "predecessor_image" in hb:   # stands scanned before docker_image existed (same build string, other image id)
        pi = _keys(hb["predecessor_image"], f"{w}.helios_build.predecessor_image", ("stands", "note"))
        if _list(pi["stands"], f"{w}.helios_build.predecessor_image.stands", _str, empty=False) != sorted(pi["stands"]):
            _fail(f"{w}.helios_build.predecessor_image.stands", "stands must be sorted")
        _str(pi["note"], f"{w}.helios_build.predecessor_image.note")
    w = f"{where}.contract.stages"
    st = _keys(c["stages"], w, ("seed",) + tuple(STAGE_KEYS))
    _int(st["seed"], f"{w}.seed")
    for block, keys in STAGE_KEYS.items():
        _keys(st[block], f"{w}.{block}", keys)
    _ints(st["thinning"]["remove_percent_list"], f"{w}.thinning.remove_percent_list")
    _ints(st["rotate"]["angles_deg"], f"{w}.rotate.angles_deg")
    _str(st["zshift"]["salt"], f"{w}.zshift.salt")
    _str(st["zshift"]["probe_salt"], f"{w}.zshift.probe_salt")
    w = f"{where}.contract.env"
    e = _keys(c["env"], w, ("lock_file", "lock_sha256", "pip_lock_file", "pip_lock_sha256", "pins"))
    _location(e["lock_file"], f"{w}.lock_file")                # conda explicit lock (repo: configs/env/)
    _hex(e["lock_sha256"], f"{w}.lock_sha256")
    _location(e["pip_lock_file"], f"{w}.pip_lock_file")        # pip freeze of the same env
    _hex(e["pip_lock_sha256"], f"{w}.pip_lock_sha256")
    if not isinstance(e["pins"], Mapping) or not e["pins"]:
        _fail(f"{w}.pins", "expected a non-empty mapping package -> version")
    for k, v in e["pins"].items():
        _str(k, f"{w}.pins key")
        _str(v, f"{w}.pins.{k}")
    _kinds(d["kinds"], f"{where}.kinds")
    s = _keys(d["stands"], f"{where}.stands", ("file", "n", "sha256"))
    if s["file"] != STANDS_FILE:
        _fail(f"{where}.stands.file", f"expected {STANDS_FILE!r}")
    _int(s["n"], f"{where}.stands.n", minimum=1)
    _hex(s["sha256"], f"{where}.stands.sha256")
    for i, n in enumerate(_list(d["subsets"], f"{where}.subsets", _str)):
        _name(n, f"{where}.subsets[{i}]")
    if "integrity" in d:
        w = f"{where}.integrity"
        it = _keys(d["integrity"], w, ("files_sha256", "files_n", "records_sha256", "records_n"),
                   ("regeneration_oracle",))
        _hex(it["files_sha256"], f"{w}.files_sha256")
        _int(it["files_n"], f"{w}.files_n", minimum=0)
        _hex(it["records_sha256"], f"{w}.records_sha256")      # checks/records.sha256 (every non-payload file)
        _int(it["records_n"], f"{w}.records_n", minimum=0)
        if "regeneration_oracle" in it:
            ro = _keys(it["regeneration_oracle"], f"{w}.regeneration_oracle", ("file", "n", "sha256"))
            _str(ro["file"], f"{w}.regeneration_oracle.file")
            _int(ro["n"], f"{w}.regeneration_oracle.n", minimum=0)
            _hex(ro["sha256"], f"{w}.regeneration_oracle.sha256")
    elif d["lifecycle"] != "draft":
        _fail(where, f"lifecycle {d['lifecycle']!r} needs 'integrity' (checks/files.sha256)")
    if "legacy_roots" in d:
        _list(d["legacy_roots"], f"{where}.legacy_roots", _str)
    if "note" in d:
        _str(d["note"], f"{where}.note")
    return d


# Location and annotation fields of the contract. They say where a pinned file lies or
# explain a pin, not what it holds, so contract_sha256 leaves them out: moving the env lock or a mesh/scan root, or
# rewording a note, keeps the contract. The content stays pinned: the lock sha256s, stands.csv (generator_csv_sha256,
# scan_run, scan_dir; its sha256 is in the version spec) and the scan setting.
CONTRACT_LOCATION_FIELDS: tuple[tuple[str, ...], ...] = (
    ("env", "lock_file"), ("env", "pip_lock_file"),
    ("upstream", "mesh_root"), ("upstream", "scan_root"), ("upstream", "growpy", "repo"),
)
CONTRACT_ANNOTATION_KEY = "note"          # left out at any depth of the contract


def contract_unhashed_fields() -> str:
    """The fields contract_sha256 leaves out, as text (the version YAML header names them)."""
    return ", ".join(".".join(p) for p in CONTRACT_LOCATION_FIELDS) + f" and every key named {CONTRACT_ANNOTATION_KEY!r}"


def _strip_notes(o: Any) -> Any:
    if isinstance(o, Mapping):
        return {k: _strip_notes(v) for k, v in o.items() if k != CONTRACT_ANNOTATION_KEY}
    if isinstance(o, (list, tuple)):
        return [_strip_notes(v) for v in o]
    return o


def contract_hash_view(contract: Mapping) -> dict:
    """The contract without its location and annotation fields: what contract_sha256 hashes."""
    c = _strip_notes(contract)
    for path in CONTRACT_LOCATION_FIELDS:
        d = c
        for k in path[:-1]:
            d = d.get(k) if isinstance(d, dict) else None
        if isinstance(d, dict):
            d.pop(path[-1], None)
    return c


def contract_sha256(spec: Mapping) -> str:
    """sha256 of the immutable part of a version spec: canonical JSON of ``contract_hash_view(contract)``."""
    import json

    view = contract_hash_view(spec["contract"])
    return hashlib.sha256(json.dumps(view, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def spec_hash_view(spec: Mapping) -> dict:
    """A version spec without its location and annotation fields: the contract as ``contract_hash_view`` and
    every key named 'note' left out, at any depth. ``VERSION.json`` records ``spec_sha256``, the hash of the spec
    file as built; after the build the file may change in a location field (env lock paths, mesh_root, scan_root,
    growpy.repo), a note or a YAML comment without changing what the data is. Every check that compares a spec file
    with the spec recorded in the data compares this view (``same_spec``), never the file hash alone."""
    v = _strip_notes(spec)
    v["contract"] = contract_hash_view(spec["contract"])
    return v


def same_spec(a: Mapping, b: Mapping) -> bool:
    """True if two version specs describe the same data: equal ``spec_hash_view``. Integer and string keys are
    compared as JSON (the YAML spec and its JSON copy in VERSION.json)."""
    import json

    def canon(s: Mapping) -> str:
        return json.dumps(spec_hash_view(json.loads(json.dumps(s))), sort_keys=True, separators=(",", ":"))

    return canon(a) == canon(b)


# --- subset spec ---------------------------------------------------------------------------------------------------
_SUBSET_REQ = ("version", "subset", "label", "lifecycle")
_SUBSET_OPT = ("legacy_root", "extends", "rule", "assignment", "variants", "zshift", "pack", "lists", "index", "note")
_BASE_ONLY = ("rule", "assignment", "variants")
_PACK_KEYS = ("chunk_samples", "chunk_points", "codec", "string_codec", "n_z", "max_height_m", "prediction_size_z_m")
_ZSHIFT_KEYS = ("min_height_m", "shift_sets_m", "probe_shifts_m", "seed", "salt", "probe_salt", "thin_remove_percent",
                "rotate_angles_deg", "variants", "stands", "probe_stands")


def _validate_pack(v: Any, w: str) -> Mapping:
    """The pack block of a subset spec or a store_info.json."""
    p = _keys(v, w, _PACK_KEYS)
    for k in ("chunk_samples", "chunk_points", "n_z", "max_height_m", "prediction_size_z_m"):
        _int(p[k], f"{w}.{k}", minimum=1)
    c = _keys(p["codec"], f"{w}.codec", ("name", "cname", "clevel", "shuffle"))
    _str(c["name"], f"{w}.codec.name"), _str(c["cname"], f"{w}.codec.cname"), _str(c["shuffle"], f"{w}.codec.shuffle")
    _int(c["clevel"], f"{w}.codec.clevel")
    sc = _keys(p["string_codec"], f"{w}.string_codec", ("name", "level"))
    _str(sc["name"], f"{w}.string_codec.name")
    _int(sc["level"], f"{w}.string_codec.level")
    return p


def _list_facts(v: Any, where: str, splits: Sequence[str]) -> None:
    d = _keys(v, where, (), splits)
    if not d:
        _fail(where, "no list")
    for k, f in d.items():
        f = _keys(f, f"{where}.{k}", ("n", "sha256"))
        _int(f["n"], f"{where}.{k}.n", minimum=0)
        _hex(f["sha256"], f"{where}.{k}.sha256")


def validate_subset(spec: Any, *, where: str = "subset spec") -> dict:
    """Check a subset spec as written (without its parent); returns it unchanged."""
    d = _keys(spec, where, _SUBSET_REQ, _SUBSET_OPT)
    _name(d["version"], f"{where}.version")
    _name(d["subset"], f"{where}.subset")
    _str(d["label"], f"{where}.label")
    if d["lifecycle"] not in LIFECYCLES:
        _fail(f"{where}.lifecycle", f"expected one of {LIFECYCLES}, got {d['lifecycle']!r}")
    if "legacy_root" in d:
        if d["legacy_root"] not in L.LEGACY_ROOTS:
            _fail(f"{where}.legacy_root", f"not a legacy root: {d['legacy_root']!r}")
        if L.LEGACY_ROOTS[d["legacy_root"]] != (d["version"], d["subset"]):
            _fail(f"{where}.legacy_root", f"{d['legacy_root']} maps to {L.LEGACY_ROOTS[d['legacy_root']]}")
    if "extends" in d:
        _name(d["extends"], f"{where}.extends")
        if d["extends"] == d["subset"]:
            _fail(f"{where}.extends", "a subset cannot extend itself")
        restated = [k for k in _BASE_ONLY if k in d]
        if restated:
            _fail(where, f"extends {d['extends']!r}: {restated} are inherited and must not be restated")
        if "zshift" not in d:
            _fail(where, "a subset with 'extends' needs a 'zshift' block")
    else:
        missing = [k for k in _BASE_ONLY if k not in d]
        if missing:
            _fail(where, f"missing key(s) {missing} (a subset without 'extends' states its own rule and stands)")
        if "zshift" in d:
            _fail(where, "'zshift' needs 'extends: <parent>'")
        _str(d["rule"], f"{where}.rule")
        parse_rule(d["rule"])
        a = _keys(d["assignment"], f"{where}.assignment", ("seed", "ratios") + L.SPLITS)
        _int(a["seed"], f"{where}.assignment.seed")
        r = _keys(a["ratios"], f"{where}.assignment.ratios", L.SPLITS)
        for k in L.SPLITS:
            _num(r[k], f"{where}.assignment.ratios.{k}")
        seen: set[str] = set()
        for k in L.SPLITS:
            stands = _list(a[k], f"{where}.assignment.{k}", _str)
            if stands != sorted(stands):
                _fail(f"{where}.assignment.{k}", "stands must be sorted")
            dup = seen & set(stands)
            if dup:
                _fail(f"{where}.assignment.{k}", f"stand(s) in two splits: {sorted(dup)}")
            seen |= set(stands)
        _kinds(d["variants"], f"{where}.variants")
    if "zshift" in d:
        w = f"{where}.zshift"
        z = _keys(d["zshift"], w, _ZSHIFT_KEYS)
        _int(z["min_height_m"], f"{w}.min_height_m", minimum=0)
        if not isinstance(z["shift_sets_m"], Mapping) or not z["shift_sets_m"]:
            _fail(f"{w}.shift_sets_m", "expected a non-empty mapping height_m -> [deltas]")
        for h, deltas in z["shift_sets_m"].items():
            _int(h, f"{w}.shift_sets_m key")
            if _ints(deltas, f"{w}.shift_sets_m.{h}") != sorted(deltas):
                _fail(f"{w}.shift_sets_m.{h}", "deltas must be sorted")
        _ints(z["probe_shifts_m"], f"{w}.probe_shifts_m")
        _int(z["seed"], f"{w}.seed")
        _str(z["salt"], f"{w}.salt")
        _str(z["probe_salt"], f"{w}.probe_salt")
        _ints(z["thin_remove_percent"], f"{w}.thin_remove_percent")
        _ints(z["rotate_angles_deg"], f"{w}.rotate_angles_deg")
        zk = _kinds(z["variants"], f"{w}.variants")
        if any(not k.startswith("samples_zshift") or k == "samples_zshift_probe" for k in zk):
            _fail(f"{w}.variants", "z-shift variants are samples_zshift[_thinned|_rotated] only")
        zs = _keys(z["stands"], f"{w}.stands", ("train", "val"))
        for k in ("train", "val"):
            if _list(zs[k], f"{w}.stands.{k}", _str) != sorted(zs[k]):
                _fail(f"{w}.stands.{k}", "stands must be sorted")
        if _list(z["probe_stands"], f"{w}.probe_stands", _str) != sorted(z["probe_stands"]):
            _fail(f"{w}.probe_stands", "stands must be sorted")
    if "pack" in d:
        _validate_pack(d["pack"], f"{where}.pack")
    if "lists" in d:
        w = f"{where}.lists"
        ls = _keys(d["lists"], w, (L.SPLITS_FILE,), (L.PROBE_FILE,))
        _list_facts(ls[L.SPLITS_FILE], f"{w}.{L.SPLITS_FILE}", L.SPLITS)
        if L.PROBE_FILE in ls:
            if "zshift" not in d:
                _fail(f"{w}.{L.PROBE_FILE}", "only z-shift subsets have a probe list")
            _list_facts(ls[L.PROBE_FILE], f"{w}.{L.PROBE_FILE}", ("test",))
    if "index" in d:
        w = f"{where}.index"
        ix = _keys(d["index"], w, ("order", "n", "sha256"), ("file",))
        if ix["order"] not in INDEX_ORDERS:
            _fail(f"{w}.order", f"expected one of {INDEX_ORDERS}")
        if ix["order"] == "legacy" and ix.get("file") != f"{d['subset']}.index_order.txt.gz":
            _fail(f"{w}.file", f"a legacy index order lives in {d['subset']}.index_order.txt.gz")
        _int(ix["n"], f"{w}.n", minimum=0)
        _hex(ix["sha256"], f"{w}.sha256")
    if d["lifecycle"] in ("built", "frozen"):
        for k in ("lists", "index"):
            if k not in d:
                _fail(where, f"lifecycle {d['lifecycle']!r} needs {k!r}")
    if "note" in d:
        _str(d["note"], f"{where}.note")
    return d


def effective_subset(spec: Mapping, parent: Mapping | None) -> dict:
    """The subset with inherited fields filled in: rule, assignment and variants (+ the zshift variants)."""
    if "extends" not in spec:
        if parent is not None:
            raise SpecError(f"{spec['subset']}: has no 'extends' but a parent was given")
        return dict(spec)
    if parent is None or parent.get("subset") != spec["extends"]:
        raise SpecError(f"{spec['subset']}: extends {spec['extends']!r}, parent spec missing")
    if "extends" in parent:
        raise SpecError(f"{spec['subset']}: parent {parent['subset']!r} extends another subset (one level only)")
    if parent["version"] != spec["version"]:
        raise SpecError(f"{spec['subset']}: parent of another version ({parent['version']})")
    if spec["lifecycle"] in ("built", "frozen") and parent["lifecycle"] == "draft":
        raise SpecError(f"{spec['subset']}: {spec['lifecycle']} child of a draft parent")
    out = dict(spec)
    for k in _BASE_ONLY:
        out[k] = parent[k]
    out["variants"] = list(parent["variants"]) + [k for k in spec["zshift"]["variants"] if k not in parent["variants"]]
    a = parent["assignment"]
    z = spec["zshift"]
    bad = sorted(set(z["stands"]["train"]) - set(a["train"])) + sorted(set(z["stands"]["val"]) - set(a["val"]))
    if bad:
        raise SpecError(f"{spec['subset']}: zshift stands outside the parent's train/val split: {bad}")
    if z["probe_stands"] != a["test"]:
        raise SpecError(f"{spec['subset']}: probe_stands must be the parent's test stands")
    return out


# --- files ---------------------------------------------------------------------------------------------------------
# The specs root of a smoke or scratch run: $ML_LIDAR_LAI_SPECS_ROOT, so a driver can point
# every CLI at a scratch copy of configs/datasets (a scratch data root must never rewrite the specs in git).
SPECS_ROOT_ENV = "ML_LIDAR_LAI_SPECS_ROOT"


def specs_root(root: str | os.PathLike | None = None) -> Path:
    """The specs root: ``root``, else $ML_LIDAR_LAI_SPECS_ROOT, else REPO/configs/datasets (``SPECS_ROOT``)."""
    if root is not None:
        return Path(root)
    env = os.environ.get(SPECS_ROOT_ENV)
    return Path(env) if env else SPECS_ROOT


def version_spec_path(version: str, root: str | os.PathLike | None = None) -> Path:
    return specs_root(root) / f"{_name(version, 'version')}.yaml"


def subset_spec_path(version: str, subset: str, root: str | os.PathLike | None = None) -> Path:
    return specs_root(root) / _name(version, "version") / f"{_name(subset, 'subset')}.yaml"


def file_sha256(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_yaml(path: Path) -> Any:
    if not path.is_file():
        raise SpecError(f"{path}: no such spec")
    try:
        return yaml.safe_load(path.read_text())
    except yaml.YAMLError as e:
        raise SpecError(f"{path}: not valid YAML ({e})") from None


def parse_version(data: bytes, where: str = "version spec") -> dict:
    """A validated version spec from its bytes (a git blob, say), parsed like ``load_version`` reads its file."""
    try:
        d = yaml.safe_load(data.decode())
    except (yaml.YAMLError, UnicodeDecodeError) as e:
        raise SpecError(f"{where}: not valid YAML ({e})") from None
    return validate_version(d, where=where)


def load_version(version: str, root: str | os.PathLike | None = None) -> dict:
    """The validated version spec configs/datasets/<version>.yaml; its subset specs must exist."""
    p = version_spec_path(version, root)
    d = validate_version(_load_yaml(p), where=str(p))
    if d["version"] != version:
        raise SpecError(f"{p}: names version {d['version']!r}")
    for s in d["subsets"]:
        if not subset_spec_path(version, s, root).is_file():
            raise SpecError(f"{p}: subset {s!r} has no spec file")
    return d


def load_subset(version: str, subset: str, root: str | os.PathLike | None = None, *, resolve: bool = True) -> dict:
    """The validated subset spec; with ``resolve`` the effective spec (inherited fields filled in from ``extends``)."""
    p = subset_spec_path(version, subset, root)
    d = validate_subset(_load_yaml(p), where=str(p))
    if (d["version"], d["subset"]) != (version, subset):
        raise SpecError(f"{p}: names {d['version']}/{d['subset']}")
    v = load_version(version, root)
    if subset not in v["subsets"]:
        raise SpecError(f"{p}: not listed in the version spec's subsets")
    if v["lifecycle"] == "frozen" and d["lifecycle"] != "frozen":
        raise SpecError(f"{p}: version {version} is frozen, so its subsets must be frozen")
    if not resolve:
        return d
    parent = load_subset(version, d["extends"], root, resolve=False) if "extends" in d else None
    return effective_subset(d, parent)


def dump_yaml(obj: Any, *, header: str = "") -> str:
    """Deterministic YAML text of a spec (key order as given; a '# '-prefixed header)."""
    body = yaml.safe_dump(obj, sort_keys=False, default_flow_style=False, allow_unicode=True, width=120)
    head = "".join(f"# {line}\n" if line else "#\n" for line in header.splitlines())
    return head + body


# --- stands table --------------------------------------------------------------------------------------------------
# Columns, types and meaning. Filled from the generator metadata (growpy CSV per stand), the scan record and the voxel
# stores, cross-checked against the stand id where both exist.
STANDS: tuple[tuple[str, type], ...] = (
    ("stand_id", str),               # the stand id (folder name)
    ("family", str),                 # stand_<N>trees_<composition> (id prefix)
    ("composition", str),            # composition token of the id (beech, maple, beechmaple, deciduous, mixed, all)
    ("species", str),                # ';'-joined sorted species of the generator CSV
    ("n_trees", int),                # rows of the generator CSV (== <N> of the id)
    ("n_conifers", int),             # rows of a conifer species (Silver fir, Scots pine)
    ("nominal_height_m", int),       # generator target height (CSV height == heightNNm of the id)
    ("min_distance_m", int),         # distNm of the id (== nearest-neighbor distance of the CSV positions)
    ("twig_density", float),         # densNNN of the id / 100
    ("res_token", str),              # 'res16' if the id has it, else ''
    ("foliage_pct", int),            # foliageNNN of the id
    ("canopy_top_m", float),         # top of the highest voxel with leaf area (voxel store of the version)
    ("generator_csv", str),          # the growpy input CSV in the stand's mesh folder
    ("generator_csv_sha256", str),
    ("scan_run", str),               # the scan run of the version's scan record
    ("scan_dir", str),               # the scan run folder relative to contract.upstream.scan_root (resolved at build)
)
STAND_COLUMNS: tuple[str, ...] = tuple(c for c, _ in STANDS)


def _cell(v: Any, typ: type) -> str:
    if typ is float:
        return repr(float(v))
    if typ is int:
        if isinstance(v, bool) or not isinstance(v, int):
            raise SpecError(f"stands table: expected an integer, got {v!r}")
        return str(v)
    return str(v)


def stands_csv_bytes(rows: Iterable[Mapping]) -> bytes:
    """The stands table as CSV (header, '\\n', rows sorted by stand_id, fixed number formats)."""
    rows = sorted(rows, key=lambda r: r["stand_id"])
    buf = io.StringIO(newline="")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(STAND_COLUMNS)
    ids = set()
    for r in rows:
        extra = sorted(set(r) - set(STAND_COLUMNS))
        if extra:
            raise SpecError(f"stands table: unknown column(s) {extra}")
        if r["stand_id"] in ids:
            raise SpecError(f"stands table: duplicate stand {r['stand_id']}")
        ids.add(r["stand_id"])
        w.writerow([_cell(r[c], t) for c, t in STANDS])
    return buf.getvalue().encode()


def read_stands(path_or_bytes: str | os.PathLike | bytes) -> list[dict]:
    """Read a stands table; typed values; strict header; rows must be sorted and unique."""
    raw = path_or_bytes if isinstance(path_or_bytes, bytes) else Path(path_or_bytes).read_bytes()
    rows = list(csv.reader(io.StringIO(raw.decode(), newline="")))
    if not rows or tuple(rows[0]) != STAND_COLUMNS:
        raise SpecError(f"stands table: header must be {','.join(STAND_COLUMNS)}")
    out = []
    for i, r in enumerate(rows[1:], 2):
        if len(r) != len(STANDS):
            raise SpecError(f"stands table line {i}: {len(r)} cells, expected {len(STANDS)}")
        row = {}
        for (c, t), v in zip(STANDS, r):
            if t is str:
                row[c] = v
            elif v == "":
                row[c] = None
            else:
                try:
                    row[c] = t(v)
                except ValueError:
                    raise SpecError(f"stands table line {i}: {c}={v!r} is not {t.__name__}") from None
        out.append(row)
    ids = [r["stand_id"] for r in out]
    if ids != sorted(ids) or len(set(ids)) != len(ids):
        raise SpecError("stands table: stand ids must be sorted and unique")
    return out


# --- rules ---------------------------------------------------------------------------------------------------------
_CMP = {ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b, ast.Lt: lambda a, b: a < b,
        ast.LtE: lambda a, b: a <= b, ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b,
        ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b}


def parse_rule(rule: str) -> ast.Expression:
    """Parse a subset rule; only literals, column names, comparisons, and/or/not and literal tuples are allowed."""
    try:
        tree = ast.parse(rule, mode="eval")
    except SyntaxError as e:
        raise SpecError(f"rule {rule!r}: {e.msg}") from None
    for node in ast.walk(tree):
        ok = isinstance(node, (ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.Compare,
                               ast.Name, ast.Load, ast.Constant, ast.Tuple, ast.List)) or type(node) in _CMP
        if not ok:
            raise SpecError(f"rule {rule!r}: {type(node).__name__} is not allowed")
        if isinstance(node, (ast.Tuple, ast.List)) and not all(isinstance(e, ast.Constant) for e in node.elts):
            raise SpecError(f"rule {rule!r}: tuples may hold literals only")
    return tree


def eval_rule(rule: str | ast.Expression, row: Mapping) -> bool:
    tree = parse_rule(rule) if isinstance(rule, str) else rule

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, (ast.Tuple, ast.List)):
            return tuple(e.value for e in n.elts)
        if isinstance(n, ast.Name):
            if n.id not in row:
                raise SpecError(f"rule: no column {n.id!r} in the stands table")
            v = row[n.id]
            if v is None or v == "":
                raise SpecError(f"rule: stand {row.get('stand_id')!r} has no value for {n.id!r}")
            return v
        if isinstance(n, ast.UnaryOp):
            return not ev(n.operand)
        if isinstance(n, ast.BoolOp):
            vals = (ev(v) for v in n.values)
            return all(vals) if isinstance(n.op, ast.And) else any(vals)
        if isinstance(n, ast.Compare):
            left = ev(n.left)
            for op, right in zip(n.ops, n.comparators):
                r = ev(right)
                if not _CMP[type(op)](left, r):
                    return False
                left = r
            return True
        raise SpecError(f"rule: {type(n).__name__} is not allowed")  # unreachable after parse_rule

    v = ev(tree)
    if not isinstance(v, bool):
        raise SpecError(f"rule {ast.unparse(tree)!r}: evaluates to {type(v).__name__}, not a boolean")
    return v


def resolve_rule(rule: str, rows: Iterable[Mapping]) -> list[str]:
    """Sorted stand ids for which the rule holds."""
    tree = parse_rule(rule)
    return sorted(r["stand_id"] for r in rows if eval_rule(tree, r))


def check_against_stands(spec: Mapping, rows: Sequence[Mapping]) -> None:
    """The effective subset spec against the stands table: rule == assignment stands, zshift selection, shift sets."""
    by_id = {r["stand_id"]: r for r in rows}
    a = spec["assignment"]
    assigned = sorted(s for k in L.SPLITS for s in a[k])
    unknown = sorted(set(assigned) - set(by_id))
    if unknown:
        raise SpecError(f"{spec['subset']}: stand(s) not in the stands table: {unknown}")
    ruled = resolve_rule(spec["rule"], rows)
    if ruled != assigned:
        raise SpecError(f"{spec['subset']}: rule {spec['rule']!r} gives {len(ruled)} stands, the assignment holds "
                        f"{len(assigned)} (only rule: {sorted(set(ruled) - set(assigned))[:5]}, only assignment: "
                        f"{sorted(set(assigned) - set(ruled))[:5]})")
    if "zshift" in spec:
        want = zshift_selection(spec, rows)
        if want != spec["zshift"]["stands"]:
            raise SpecError(f"{spec['subset']}: zshift.stands differ from the rule (nominal_height_m >= "
                            f"{spec['zshift']['min_height_m']} among train/val): {want}")


def zshift_selection(spec: Mapping, rows: Sequence[Mapping]) -> dict[str, list[str]]:
    """Train/val stands of the (effective) spec with nominal_height_m >= min_height_m; every one needs a shift set."""
    by_id = {r["stand_id"]: r for r in rows}
    z = spec["zshift"]
    out: dict[str, list[str]] = {}
    for k in ("train", "val"):
        chosen = []
        for s in spec["assignment"][k]:
            h = by_id[s].get("nominal_height_m")
            if h is None:
                raise SpecError(f"{spec['subset']}: stand {s} has no nominal_height_m")
            if h >= z["min_height_m"]:
                if h not in z["shift_sets_m"]:
                    raise SpecError(f"{spec['subset']}: stand {s} ({h} m) has no shift set")
                chosen.append(s)
        out[k] = sorted(chosen)
    return out


# --- lists ---------------------------------------------------------------------------------------------------------
def list_facts(files: Mapping[str, Sequence[str]]) -> dict[str, dict]:
    """{split: {n, sha256}} of a list file's ``files`` (version-relative entries, in list order)."""
    out = {}
    for k, v in files.items():
        for e in v:
            L.check_relative_entry(e)
        out[k] = {"n": len(v), "sha256": L.list_sha256(v)}
    return out


def check_list_facts(files: Mapping[str, Sequence[str]], facts: Mapping[str, Mapping], where: str) -> None:
    got = list_facts(files)
    if set(got) != set(facts):
        raise SpecError(f"{where}: splits {sorted(got)} != spec {sorted(facts)}")
    for k, f in facts.items():
        if got[k] != dict(f):
            raise SpecError(f"{where}: list {k!r} has n={got[k]['n']} sha256={got[k]['sha256'][:12]}, the spec pins "
                            f"n={f['n']} sha256={f['sha256'][:12]}")


def check_sorted_list(entries: Sequence[str], where: str) -> None:
    """A base list: code-point sorted, no duplicates."""
    if list(entries) != L.code_point_sorted(entries):
        raise SpecError(f"{where}: not in code-point order")
    if len(set(entries)) != len(entries):
        raise SpecError(f"{where}: duplicate entries")


def kind_of(entry: str) -> str:
    return L.check_relative_entry(entry).split("/", 1)[0]


def check_child_lists(parent: Mapping[str, Sequence[str]], child: Mapping[str, Sequence[str]],
                      zshift_variants: Sequence[str], where: str) -> dict[str, int]:
    """A z-shift child list = the parent list + sorted additions in z-shift kinds; the test list is the parent's.

    Returns the number of added entries per split.
    """
    if set(parent) != set(child):
        raise SpecError(f"{where}: splits {sorted(child)} != parent {sorted(parent)}")
    added = {}
    for k in parent:
        p, c = list(parent[k]), list(child[k])
        if c[: len(p)] != p:
            raise SpecError(f"{where}: the parent's {k} list is not a prefix of the child's")
        extra = c[len(p):]
        if k == "test" and extra:
            raise SpecError(f"{where}: the test list differs from the parent's")
        if extra != sorted(extra) or len(set(extra)) != len(extra):
            raise SpecError(f"{where}: the {k} additions are not sorted and unique")
        bad = [e for e in extra if kind_of(e) not in zshift_variants]
        if bad:
            raise SpecError(f"{where}: {k} additions outside {list(zshift_variants)}: {bad[:3]}")
        dup = set(extra) & set(p)
        if dup:
            raise SpecError(f"{where}: {k} additions already in the parent list: {sorted(dup)[:3]}")
        added[k] = len(extra)
    return added


# --- index order ---------------------------------------------------------------------------------------------------
def index_order_bytes(sample_ids: Sequence[str]) -> bytes:
    """gzip of '\\n'-terminated sample ids, deterministic (no name, mtime 0)."""
    for s in sample_ids:
        if not isinstance(s, str) or not s or "\n" in s:
            raise SpecError(f"index order: bad sample id {s!r}")
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0, compresslevel=9) as f:
        f.write("".join(f"{s}\n" for s in sample_ids).encode())
    return buf.getvalue()


def read_index_order(path_or_bytes: str | os.PathLike | bytes) -> list[str]:
    raw = path_or_bytes if isinstance(path_or_bytes, bytes) else Path(path_or_bytes).read_bytes()
    text = gzip.decompress(raw).decode()
    if text and not text.endswith("\n"):
        raise SpecError("index order: missing final newline")
    return text.split("\n")[:-1] if text else []


def index_facts(sample_ids: Sequence[str]) -> dict:
    return {"n": len(sample_ids), "sha256": L.list_sha256(sample_ids)}


# --- zarr store sidecar (store_info.json) --------------------------------------------------------------------------
# One rule for files.content_sha256, shared by pack-zarr (writes store_info.json) and train (checks it): sha256 of
# 'relpath\tsize\tsha256\n' over the regular files of the store, sorted by relpath (POSIX, relative to the store
# folder; code-point order).
STORE_INFO_REQ = ("version", "subset", "split", "store", "n", "list", "spec_sha256", "pack", "attrs", "files",
                  "release", "hardlinked_with")
STORE_INFO_OPT = ("migrated_from",)


def store_content_text(files: Iterable[tuple[str, int, str]]) -> str:
    """The text that ``store_content_sha256`` hashes, from (relpath, size, sha256) of every regular store file."""
    rows = sorted((str(r), int(s), str(h)) for r, s, h in files)
    rels = [r for r, _, _ in rows]
    if len(set(rels)) != len(rels):
        raise SpecError("store content: a file is listed twice")
    for r, s, h in rows:
        if not r or r.startswith("/") or "\\" in r or "\t" in r or "\n" in r \
                or any(p in ("", ".", "..") for p in r.split("/")) or s < 0 or not _HEX64.match(h):
            raise SpecError(f"store content: bad row {r!r} {s} {h!r}")
    return "".join(f"{r}\t{s}\t{h}\n" for r, s, h in rows)


def store_content_sha256(files: Iterable[tuple[str, int, str]]) -> str:
    """files.content_sha256 of a store_info.json (see store_content_text)."""
    return hashlib.sha256(store_content_text(files).encode()).hexdigest()


def store_files(store: str | os.PathLike) -> list[tuple[str, int, str]]:
    """(relpath, size, sha256) of every regular file below a store folder, sorted by relpath.

    The store must be a real folder; a symlink or special file anywhere below it is an error (never followed).
    """
    import stat

    base = Path(store)
    try:
        if not stat.S_ISDIR(os.lstat(base).st_mode):
            raise SpecError(f"{base}: not a folder (a store is a real folder, not a symlink or file)")
    except FileNotFoundError:
        raise SpecError(f"{base}: no such store") from None

    def bad(p: Path, mode: int) -> SpecError:
        return SpecError(f"{p}: not a regular file or folder (mode {oct(mode)})")

    out = []
    for dp, dns, fns in os.walk(base, followlinks=False):
        for n in dns:
            m = os.lstat(Path(dp) / n).st_mode
            if not stat.S_ISDIR(m):
                raise bad(Path(dp) / n, m)
        for n in fns:
            p = Path(dp) / n
            st = os.lstat(p)
            if not stat.S_ISREG(st.st_mode):
                raise bad(p, st.st_mode)
            out.append((p.relative_to(base).as_posix(), st.st_size, file_sha256(p)))
    return sorted(out)


def validate_store_info(info: Any, *, where: str = "store_info.json") -> dict:
    """Check a store_info.json document (strict keys and types); returns it unchanged."""
    d = _keys(info, where, STORE_INFO_REQ, STORE_INFO_OPT)
    _name(d["version"], f"{where}.version")
    _name(d["subset"], f"{where}.subset")
    if d["split"] not in L.SPLITS:
        _fail(f"{where}.split", f"expected one of {L.SPLITS}, got {d['split']!r}")
    want = f"subsets/{d['subset']}/zarr/{d['split']}/{L.STORE_NAME}"
    if d["store"] != want:
        _fail(f"{where}.store", f"expected {want!r}, got {d['store']!r}")
    _int(d["n"], f"{where}.n", minimum=0)
    ls = _keys(d["list"], f"{where}.list", ("file", "split", "n", "sha256"))
    if ls["file"] != f"subsets/{d['subset']}/{L.SPLITS_FILE}" or ls["split"] != d["split"]:
        _fail(f"{where}.list", f"names {ls['file']}[{ls['split']}], not this store's list")
    if _int(ls["n"], f"{where}.list.n", minimum=0) != d["n"]:
        _fail(f"{where}.list.n", f"{ls['n']} list entries, the store holds n={d['n']}")
    _hex(ls["sha256"], f"{where}.list.sha256")
    _hex(d["spec_sha256"], f"{where}.spec_sha256")
    _validate_pack(d["pack"], f"{where}.pack")
    if not isinstance(d["attrs"], Mapping):
        _fail(f"{where}.attrs", "expected a mapping (the store's metadata attributes)")
    f = _keys(d["files"], f"{where}.files", ("n", "bytes", "content_sha256"))
    _int(f["n"], f"{where}.files.n", minimum=1)
    _int(f["bytes"], f"{where}.files.bytes", minimum=0)
    _hex(f["content_sha256"], f"{where}.files.content_sha256")
    if d["release"] is not None:
        _str(d["release"], f"{where}.release")
    if d["hardlinked_with"] is not None:
        hw = _str(d["hardlinked_with"], f"{where}.hardlinked_with")
        if not re.match(rf"^subsets/[a-z0-9][a-z0-9_]*/zarr/({'|'.join(L.SPLITS)})/{re.escape(L.STORE_NAME)}$", hw) \
                or hw == d["store"]:
            _fail(f"{where}.hardlinked_with", f"not another store of the version: {hw!r}")
    if "migrated_from" in d:
        _str(d["migrated_from"], f"{where}.migrated_from")
    return d


# --- additive version changes ------------------------------------------------------------------------------------
# A build may add names to a version (docs/DATA.md §3, version contract): a new subset appended to ``subsets`` and new
# integrity pins. Everything else of the version spec must stay as recorded in VERSION.json.
ADDITIVE_VERSION_KEYS: tuple[str, ...] = ("subsets", "integrity")
# The integrity pins a build updates (the checks files); every other integrity key (the regeneration oracle pin) is
# fixed with the data and must stay as VERSION.json records it.
INTEGRITY_PIN_KEYS: tuple[str, ...] = ("files_sha256", "files_n", "records_sha256", "records_n")


def fixed_integrity(spec: Mapping) -> dict:
    """The integrity keys of a version spec that no build changes (all but ``INTEGRITY_PIN_KEYS``)."""
    return {k: v for k, v in (spec.get("integrity") or {}).items() if k not in INTEGRITY_PIN_KEYS}


def additive_spec_problems(recorded: Mapping, current: Mapping) -> list[str]:
    """Why ``current`` (the spec file) is not ``recorded`` (VERSION.json ``spec``) plus additive changes only.

    Allowed: the fields ``same_spec`` ignores (location fields, notes), new subset names appended to ``subsets``,
    and other files_*/records_* ``integrity`` pins; every other integrity key (``regeneration_oracle``) must be equal
    (``fixed_integrity``). A difference in the lifecycle alone is named as such: it is no content change, and only
    version-init and version-unfreeze set a version's lifecycle, in both copies. Returns the problems (empty = an
    allowed change or none)."""
    import json

    def view(s: Mapping) -> dict:
        v = json.loads(json.dumps(s))
        for k in ADDITIVE_VERSION_KEYS:
            v.pop(k, None)
        return v

    probs = []
    rv, cv = view(recorded), view(current)
    if not same_spec(dict(rv, lifecycle=cv.get("lifecycle")), cv):
        probs.append("the version spec differs from VERSION.json beyond location fields, notes, subsets and "
                     "integrity (a content change needs a new version)")
    elif rv.get("lifecycle") != cv.get("lifecycle"):
        probs.append("only the lifecycle differs from VERSION.json (no content change; ml-lidar-lai-subset "
                     "version-init and version-unfreeze set a version's lifecycle, in both copies)")
    ri, ci = fixed_integrity(recorded), fixed_integrity(current)
    if json.dumps(ri, sort_keys=True) != json.dumps(ci, sort_keys=True):
        probs.append(f"integrity {sorted(set(ri) | set(ci))} differs from VERSION.json (a build changes only the "
                     "files/records pins; the regeneration oracle pin never changes)")
    rs, cs = list(recorded.get("subsets") or []), list(current.get("subsets") or [])
    if cs[: len(rs)] != rs:
        probs.append(f"subsets {cs} do not start with the recorded {rs} (names are never removed or reordered)")
    return probs
