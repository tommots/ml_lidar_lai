"""Synthetic dataset layout: versions, subsets and the path resolver (docs/DATA.md §2).

    data/<version>/                      one deduplicated base per kind, shared by every subset of the version
        VERSION.json                     version spec copy, build facts, append log, environment pins
        checks/                          version-level records (stands.csv, files.sha256, scan records, ...)
        logs/                            builder logs
        filtered_pc/ voxels_1m/          per stand: <kind>/<stand>/...
        samples/ samples_rotated/ samples_thinned/
        samples_zshift/ samples_zshift_rotated/ samples_zshift_thinned/ samples_zshift_probe/
        subsets/<subset>/                what defines a subset, no payload except the zarr stores:
            subset.json                  the spec plus build facts
            splits.json                  {"files": {split: [version-relative entries, in list order]}, ...}
            samples_index.parquet        the subset's ordered index (``index.order: legacy``: the pinned row order)
            probe_files.json             z-shift subsets: the probe list (version-relative entries)
            zshift_plan.csv              z-shift subsets: the plan the version-level z-shift step computed
            zarr/<split>/store.zarr      training stores (the only copies of base data), store_info.json beside
        _internal/records/<legacy>/...   verbatim byte copies of the legacy roots' checks/, logs/, build/ and of
                                         every converted file (read-only history, not published)

Entries of splits.json and probe_files.json, and the path columns of the indexes, are POSIX paths relative to
data/<version>/, e.g. ``samples/<stand>/<stand>__c010_012.npz``. Their order is part of the dataset: the evaluation
subsample is seeded by the position in the list. The kind folder names are fixed (KINDS): a Python code-point sort
of the relative entries reproduces the list order of the existing subsets only with exactly these names.

Legacy roots are the data root names that archived run configs address (data/new_* and data/v2_*, under the
prefixes of ``LEGACY_DATA_PREFIXES``); they do not exist on disk. They are reached only through ``map_legacy_path``,
a read-only name map for archived run configs (runs/<exp>/config_resolved.yaml stays as written). Nothing is ever read
from a legacy root through this module: every legacy path is mapped into data/<version>/. Writers name a version
explicitly (``dataset: {version, subset}``) and never a legacy root.

The data root defaults to REPO/data and can be redirected with the environment variable DL_LIDAR_LAI_DATA_ROOT
(scratch builds and tests; builders refuse REPO/data for smoke runs).
"""
from __future__ import annotations

import hashlib
import json
import os
import posixpath
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Iterable, Mapping

REPO = Path(__file__).resolve().parents[3]
DATA_ROOT_ENV = "DL_LIDAR_LAI_DATA_ROOT"

# Kind folders of a version. Fixed names: the code-point sort of list entries, and so the list order, depends on them.
KINDS: tuple[str, ...] = (
    "filtered_pc",
    "voxels_1m",
    "samples",
    "samples_rotated",
    "samples_thinned",
    "samples_zshift",
    "samples_zshift_probe",
    "samples_zshift_rotated",
    "samples_zshift_thinned",
)
SAMPLE_KINDS: tuple[str, ...] = tuple(k for k in KINDS if k.startswith("samples"))
SPLITS: tuple[str, ...] = ("train", "val", "test")

# Files of a subset folder.
SUBSET_JSON = "subset.json"
SPLITS_FILE = "splits.json"
INDEX_FILE = "samples_index.parquet"
PROBE_FILE = "probe_files.json"
PLAN_FILE = "zshift_plan.csv"
STORE_NAME = "store.zarr"
STORE_INFO = "store_info.json"

# The eight legacy roots of the synthetic data and their (version, subset).
LEGACY_ROOTS: Mapping[str, tuple[str, str]] = {
    "new_all_stands": ("v1", "all_stands"),
    "new_deciduous": ("v1", "deciduous"),
    "new_foliage_max75": ("v1", "foliage_max75"),
    "new_foliage_max75_zshift": ("v1", "foliage_max75_zshift"),
    "v2_all_stands": ("v2", "all_stands"),
    "v2_foliage_max75": ("v2", "foliage_max75"),
    "v2_all_stands_zshift": ("v2", "all_stands_zshift"),
    "v2_foliage_max75_zshift": ("v2", "foliage_max75_zshift"),
}
# Data prefixes of the legacy roots (absolute paths in archived run configs, splits and indexes).
LEGACY_DATA_PREFIXES: tuple[str, ...] = (
    "/mnt/ssds/tj1023/dl_lidar_lai/data",
    "/mnt/data/tj1023/dl_lidar_lai/data",
)
# Files of a legacy <root>/samples/ folder that belong to the subset, mapped into subsets/<subset>/.
_LEGACY_SUBSET_FILES: Mapping[str, str] = {
    "splits.json": SPLITS_FILE,
    "samples_index.parquet": INDEX_FILE,
    "samples_index.csv": "samples_index.csv",
    "probe_files.json": PROBE_FILE,
}
_LEGACY_RECORD_DIRS = ("checks", "logs", "build")
# The z-shift roots reached these folders of their parent root through symlinks (legacy layout): a record
# path through such a folder names the parent root's file, whose verbatim copy is under _internal/records/<parent>/.
_LEGACY_LINKED_PARENT: Mapping[str, str] = {
    "new_foliage_max75_zshift": "new_foliage_max75",
    "v2_all_stands_zshift": "v2_all_stands",
    "v2_foliage_max75_zshift": "v2_foliage_max75",
}
_LEGACY_LINKED_DIRS = ("checks", "filtered_pc", "voxels_1m", "samples_rotated", "samples_thinned")
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_]*$")


class LayoutError(ValueError):
    """A path or name that does not fit the dataset layout (never silently repaired)."""


def data_root() -> Path:
    """The data root: $DL_LIDAR_LAI_DATA_ROOT if set, else REPO/data."""
    v = os.environ.get(DATA_ROOT_ENV)
    return Path(v) if v else REPO / "data"


def _norm(p: str | os.PathLike) -> str:
    """Absolute, normalized path string; symlinks are not resolved (the layout is addressed by name)."""
    s = os.fspath(p)
    if not os.path.isabs(s):
        raise LayoutError(f"{s}: expected an absolute path")
    return os.path.normpath(s)


def _under(p: str, base: str) -> bool:
    return p == base or p.startswith(base.rstrip(os.sep) + os.sep)


def _check_name(name: str, what: str) -> str:
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise LayoutError(f"{what} {name!r}: lower-case letters, digits and '_' only")
    return name


def check_relative_entry(entry: str) -> str:
    """Validate a version-relative entry: POSIX, normalized, no '..', at least kind/<x>; returns it unchanged."""
    if not isinstance(entry, str) or not entry:
        raise LayoutError(f"{entry!r}: empty entry")
    if entry.startswith("/") or "\\" in entry or posixpath.normpath(entry) != entry:
        raise LayoutError(f"{entry!r}: not a normalised relative POSIX path")
    parts = PurePosixPath(entry).parts
    if any(p in ("", ".", "..") for p in parts) or len(parts) < 2:
        raise LayoutError(f"{entry!r}: needs <kind>/<...> without '.' or '..'")
    return entry


@dataclass(frozen=True)
class DatasetRef:
    """A synthetic dataset: ``data/<version>`` and optionally one of its subsets."""

    version: str
    subset: str | None = None
    root: Path = field(default_factory=data_root)

    def __post_init__(self) -> None:
        _check_name(self.version, "version")
        if self.subset is not None:
            _check_name(self.subset, "subset")
        object.__setattr__(self, "root", Path(_norm(self.root)))

    # --- folders and files -------------------------------------------------------------------------------------
    @property
    def version_dir(self) -> Path:
        return self.root / self.version

    @property
    def subsets_dir(self) -> Path:
        return self.version_dir / "subsets"

    @property
    def subset_dir(self) -> Path:
        if self.subset is None:
            raise LayoutError(f"{self.version}: no subset given")
        return self.subsets_dir / self.subset

    def kind_dir(self, kind: str) -> Path:
        if kind not in KINDS:
            raise LayoutError(f"unknown kind {kind!r} (expected one of {', '.join(KINDS)})")
        return self.version_dir / kind

    @property
    def checks_dir(self) -> Path:
        return self.version_dir / "checks"

    @property
    def logs_dir(self) -> Path:
        return self.version_dir / "logs"

    @property
    def records_dir(self) -> Path:
        return self.version_dir / "_internal" / "records"

    @property
    def version_json(self) -> Path:
        return self.version_dir / "VERSION.json"

    @property
    def lock_file(self) -> Path:
        return self.version_dir / ".lock"

    @property
    def subset_json(self) -> Path:
        return self.subset_dir / SUBSET_JSON

    @property
    def splits_file(self) -> Path:
        return self.subset_dir / SPLITS_FILE

    @property
    def index_file(self) -> Path:
        return self.subset_dir / INDEX_FILE

    @property
    def probe_file(self) -> Path:
        return self.subset_dir / PROBE_FILE

    @property
    def plan_file(self) -> Path:
        return self.subset_dir / PLAN_FILE

    @property
    def zarr_dir(self) -> Path:
        return self.subset_dir / "zarr"

    def zarr_store(self, split: str) -> Path:
        if split not in SPLITS:
            raise LayoutError(f"unknown split {split!r}")
        return self.zarr_dir / split / STORE_NAME

    def store_info(self, split: str) -> Path:
        return self.zarr_store(split).parent / STORE_INFO

    # --- entries -----------------------------------------------------------------------------------------------
    def resolve(self, entry: str | os.PathLike, *, legacy: bool = True) -> Path:
        """Absolute path of a list entry.

        Relative entries are taken relative to data/<version>/. Absolute entries must lie under it, or be legacy
        paths (mapped by ``map_legacy_path`` into this version when ``legacy``); anything else is an error.
        """
        s = os.fspath(entry)
        if os.path.isabs(s):
            p = _norm(s)
            if _under(p, os.fspath(self.version_dir)):
                return Path(p)
            if legacy and is_legacy_path(p):
                q = map_legacy_path(p, root=self.root)
                if not _under(os.fspath(q), os.fspath(self.version_dir)):
                    raise LayoutError(f"{s}: legacy path of another version than {self.version}")
                return q
            raise LayoutError(f"{s}: absolute path outside {self.version_dir}")
        return self.version_dir.joinpath(*PurePosixPath(check_relative_entry(s)).parts)

    def relativize(self, path: str | os.PathLike) -> str:
        """Version-relative POSIX entry of an absolute path under data/<version>/."""
        p = _norm(path)
        base = os.fspath(self.version_dir)
        if not _under(p, base) or p == base:
            raise LayoutError(f"{path}: not under {base}")
        return check_relative_entry(PurePosixPath(Path(p).relative_to(base)).as_posix())

    def resolve_all(self, entries: Iterable[str], *, legacy: bool = True) -> list[str]:
        """``resolve`` over a list, order kept, as strings (the type the loaders always passed around)."""
        return [os.fspath(self.resolve(e, legacy=legacy)) for e in entries]


# --- legacy name map (read-only) -----------------------------------------------------------------------------------
def parse_legacy(path: str | os.PathLike) -> tuple[str, tuple[str, ...]] | None:
    """(legacy root name, remaining parts) of a path under a legacy root, else None."""
    p = _norm(path)
    for prefix in LEGACY_DATA_PREFIXES:
        if _under(p, prefix) and p != prefix:
            parts = PurePosixPath(p[len(prefix):].lstrip("/")).parts
            if parts and parts[0] in LEGACY_ROOTS:
                return parts[0], tuple(parts[1:])
    return None


def is_legacy_path(path: str | os.PathLike) -> bool:
    try:
        return parse_legacy(path) is not None
    except LayoutError:
        return False


def map_legacy_path(path: str | os.PathLike, *, root: str | os.PathLike | None = None) -> Path:
    """Map a path under a legacy root to the layout (no file access).

    <legacy>                                 -> data/<v>/subsets/<s>
    <legacy>/samples/{splits.json, samples_index.parquet, samples_index.csv, probe_files.json}
                                             -> data/<v>/subsets/<s>/{splits.json, samples_index.parquet, ...}
    <legacy>/samples/zarr[/<split>/...]      -> data/<v>/subsets/<s>/zarr[/<split>/...]
    <legacy>/<kind>/<stand>[/<file>]         -> data/<v>/<kind>/<stand>[/<file>]      (payload, shared base; a stand
                                                folder maps to the base stand folder, so map(dir)/x == map(dir/x))
    <legacy>/<kind>/<other file>             -> data/<v>/_internal/records/<legacy>/<kind>/<file>
                                                (per-root kind indexes: verbatim copies, the legacy content)
    <legacy>/{checks,logs,build}/...         -> data/<v>/_internal/records/<legacy>/...
    A record path of a z-shift root through one of its legacy folder symlinks (checks/, filtered_pc/, voxels_1m/,
    samples_rotated/, samples_thinned/ -> its parent root) maps to the parent root's records copy. A whole kind folder
    (<legacy>/<kind>) and anything else raise LayoutError.
    A per-stand meta file of a subset root (<legacy>/voxels_1m/<s>/<s>_voxel_meta.json, <legacy>/samples/<s>/
    _records.jsonl) maps to the version's base copy, which was built from the all_stands root: its timings
    (wall_time_s, rss_*) and, in v1, its mesh_path/mtl_path differ from the subset root's file, while origin,
    resolution, overall_lai and shape are equal. The subset root's verbatim file stays in
    data/<v>/_internal/records/<legacy>/<kind>/<s>/.
    """
    parsed = parse_legacy(path)
    if parsed is None:
        raise LayoutError(f"{path}: not under a legacy root ({', '.join(LEGACY_ROOTS)})")
    name, rest = parsed
    version, subset = LEGACY_ROOTS[name]
    ref = DatasetRef(version, subset, Path(root) if root is not None else data_root())
    if not rest:
        return ref.subset_dir
    head = rest[0]
    records_root = _LEGACY_LINKED_PARENT.get(name, name) if head in _LEGACY_LINKED_DIRS else name
    if head == "samples" and len(rest) == 2 and rest[1] in _LEGACY_SUBSET_FILES:
        return ref.subset_dir / _LEGACY_SUBSET_FILES[rest[1]]
    if head == "samples" and len(rest) >= 2 and rest[1] == "zarr":
        if len(rest) >= 3 and rest[2] not in SPLITS:
            raise LayoutError(f"{path}: unknown zarr split {rest[2]!r}")
        return ref.zarr_dir.joinpath(*rest[2:])
    if head in KINDS:
        if len(rest) >= 2 and rest[1].startswith("stand_"):
            return ref.version_dir.joinpath(*rest)
        if len(rest) == 2:
            return ref.records_dir.joinpath(records_root, *rest)
        raise LayoutError(f"{path}: unexpected entry in the legacy {head}/ folder")
    if head in _LEGACY_RECORD_DIRS:
        return ref.records_dir.joinpath(records_root, *rest)
    raise LayoutError(f"{path}: no mapping for {head!r} under the legacy root {name}")


def legacy_ref(path: str | os.PathLike, *, root: str | os.PathLike | None = None) -> DatasetRef:
    """DatasetRef (version, subset) of a legacy root or of any path under it."""
    parsed = parse_legacy(path)
    if parsed is None:
        raise LayoutError(f"{path}: not under a legacy root")
    version, subset = LEGACY_ROOTS[parsed[0]]
    return DatasetRef(version, subset, Path(root) if root is not None else data_root())


def ref_for_file(path: str | os.PathLike) -> DatasetRef | None:
    """DatasetRef of a file inside data/<version>/subsets/<subset>/ (any data root), or of a legacy path; else None."""
    p = _norm(path)
    if is_legacy_path(p):
        return legacy_ref(p)
    parts = Path(p).parts
    for i in range(len(parts) - 2, 0, -1):
        if parts[i] == "subsets" and i + 1 < len(parts) and i >= 2:
            try:
                return DatasetRef(parts[i - 1], parts[i + 1], Path(*parts[: i - 1]))
            except LayoutError:
                return None
    return None


# --- configs -------------------------------------------------------------------------------------------------------
def ref_from_cfg(cfg: Mapping) -> DatasetRef:
    """The dataset of a config: ``dataset: {version, subset[, root]}``, else a legacy ``output_root`` (read-only)."""
    ds = cfg.get("dataset")
    if isinstance(ds, Mapping) and ds.get("version"):
        root = ds.get("root")
        return DatasetRef(str(ds["version"]), ds.get("subset"), Path(root) if root else data_root())
    out = cfg.get("output_root")
    if out and is_legacy_path(out):
        return legacy_ref(out)
    raise LayoutError("the config names neither dataset.version/subset nor a legacy synthetic output_root")


def is_layout_cfg(cfg: Mapping) -> bool:
    """True if the config addresses the synthetic layout (dataset.version) or a legacy synthetic root."""
    ds = cfg.get("dataset")
    if isinstance(ds, Mapping) and ds.get("version"):
        return True
    out = cfg.get("output_root")
    return bool(out) and is_legacy_path(out)


def splits_file_from_cfg(cfg: Mapping) -> Path:
    """The list file a training, evaluation or scoring run reads.

    Configs with ``dataset``: data/<v>/subsets/<s>/splits.json, or probe_files.json when ``splits.output_file`` says
    so. Archived run configs with a legacy ``output_root``: output_root/samples.output_subdir/splits.output_file,
    mapped through the legacy name map. Any other config (a data root outside the layout) keeps its literal path.
    """
    out_file = str(((cfg.get("splits") or {}).get("output_file")) or SPLITS_FILE)
    ds = cfg.get("dataset")
    if isinstance(ds, Mapping) and ds.get("version"):
        ref = ref_from_cfg(cfg)
        if out_file == SPLITS_FILE:
            return ref.splits_file
        if out_file == PROBE_FILE:
            return ref.probe_file
        raise LayoutError(f"splits.output_file {out_file!r}: expected {SPLITS_FILE} or {PROBE_FILE}")
    p = Path(cfg["output_root"]) / str((cfg.get("samples") or {}).get("output_subdir", "samples")) / out_file
    return map_legacy_path(p) if is_legacy_path(p) else p


# --- lists ---------------------------------------------------------------------------------------------------------
def list_sha256(entries: Iterable[str]) -> str:
    """sha256 of a list: UTF-8, version-relative entries joined by '\\n', in list order (no trailing newline)."""
    return hashlib.sha256("\n".join(entries).encode("utf-8")).hexdigest()


def code_point_sorted(entries: Iterable[str]) -> list[str]:
    """The list order rule: Python code-point sort of version-relative entries (never a locale sort)."""
    return sorted(entries)


def read_list_file(path: str | os.PathLike, *, ref: DatasetRef | None = None) -> dict:
    """Read splits.json or probe_files.json; every entry of ``files`` resolved to an absolute path, order kept.

    A legacy path is first mapped into the layout, so a legacy file is never read. Files outside the layout and
    outside the legacy roots are returned unchanged (data roots outside the layout).
    """
    p = Path(path)
    if is_legacy_path(p):
        ref = ref or legacy_ref(p)
        p = map_legacy_path(p, root=ref.root)
    d = json.loads(p.read_text())
    ref = ref or ref_for_file(p)
    if ref is None:
        return d
    d["files"] = {k: ref.resolve_all(v) for k, v in (d.get("files") or {}).items()}
    return d
