"""Builder mechanics of the synthetic dataset layout (docs/DATA.md).

Every producer that writes into ``data/<version>/`` goes through this module:

* **Guards** (``check_writer``): a writer names a version explicitly (``dataset: {version, subset}``), never a legacy
  root; it refuses a frozen version (only files of its regeneration oracle may be regenerated) and, in smoke and test
  runs, the real data roots (REPO/data and the data prefixes of the legacy roots).
* **Lock** (``version_lock``): ``data/<version>/.lock``, flock, never waits (a second builder is refused).
* **No-clobber publish** (``publish_with``, ``publish_bytes``, ``publish_npz``, ``publish_tmp``, ``publish_dir``):
  write a temp file in the target folder, fsync, ``os.link(tmp, dst)``, unlink the temp, fsync the folder. An
  existing ``dst`` is an error (``PublishExists``); ``replace=True`` keeps the old file as
  ``<name>.replaced-<utc>``. Nothing is ever rewritten in place: a payload file can have more than one name (hard
  links), so an in-place write would change every name of the inode. Folders (voxel zarr stores) are published with
  renameat2(RENAME_NOREPLACE).
* **Version records** (``replace_record``): VERSION.json, checks/files.sha256, checks/records.sha256 and the union
  kind indexes are records a build updates: a new inode by atomic rename (the old one is never written), and the
  previous sha256 goes into the append log.
* **Environment guard** (``check_env``): the running versions of numpy, zlib, zarr, numcodecs, laspy, pandas,
  pyarrow and python against ``VERSION.json`` ``spec.contract.env.pins``; drift is refused unless
  ``allow_drift`` (then recorded).
* **The record rule** (``classify``, ``version_records``, ``records_sha256_bytes``, ``files_sha256_bytes``): every
  regular file of data/<v> is either
  - base payload (``checks/files.sha256``: header ``path size sha256``): a file of a kind folder that is an npz, a
    filtered_pc LAS, or inside a ``*.zarr`` folder;
  - a zarr chunk file of a subset store (``subsets/<s>/zarr/<split>/store.zarr/...``): in neither file (zarr is
    optional, a published copy without it must still verify);
  - VERSION.json, checks/records.sha256 itself and the builder lock ``.lock``: in neither file;
  - everything else, a record (``checks/records.sha256``: header ``path size sha256 class``; class converted |
    generated | record).
  Rows are in Python code-point order of the version-relative path; every row ends with '\\n'.
* **Additive builds** (``additive_update``): after a builder added files, rewrite both files from the tree, check
  that nothing listed before was lost or changed unless the builder says it wrote it, update the integrity pins of
  the version spec and VERSION.json, and append an event to ``VERSION.json`` ``append_log``. New payload the build
  did not write or plan (``payload_written``) is refused, as are record rows whose file is gone (unless named in
  ``removed``) and, in a frozen version, regenerated payload whose size or header facts differ from its
  regeneration-oracle row. Rows of the optional publishable parts (``_internal/`` and ``subsets/<s>/zarr/<split>/``)
  are kept while that folder is absent (a published copy without them verifies).
* **Build sessions** (``build_session``): every in-place builder runs under the version lock with a preflight
  before it writes anything (leftovers of a killed builder, version records that do not match the tree, a journal
  of another build: refused, naming them) and a journal ``data/<v>/.build-journal.json`` (in neither checks file)
  that stays only if the build left the tree inconsistent. Re-running the same build resumes it (its dead temps are
  removed, its own unlisted outputs adopted within the build's declared scope); ``dl-lidar-lai-subset recover``
  shows and clears what an abandoned build left, and lists what a failed build published but never recorded
  (``unrecorded_files``) without deleting it.
* Published files are read-only (0444) and new folders get no group/other write (0755, setgid kept).
* Stage CLIs take their stage settings from the version contract (a differing config value is refused) and need
  an initialized version (``version_init``: VERSION.json, empty checks files, the stands table).

Lifecycle and the regeneration oracle:

* ``version_init`` (``dl-lidar-lai-subset version-init``) moves a draft version spec (one not initialized yet: no
  integrity pins) to lifecycle 'built' when it writes the integrity pins, in the version spec and VERSION.json alike;
  its append-log event 'version initialised' records the previous lifecycle.
* ``version_unfreeze`` (``dl-lidar-lai-subset version-unfreeze``) moves a frozen version to lifecycle 'built', in
  the version spec and VERSION.json alike, with an append-log event (who, when, why, the previous lifecycle). It
  never touches payload or the checks files; the frozen subsets stay frozen (a built version may hold them).
* The regeneration-oracle rules depend on whether a version has an oracle, not on its lifecycle: a regenerated file
  of an oracle path must match its oracle row in any lifecycle (``additive_update``); a frozen version still takes
  only oracle files. Modifying data means adding files: an existing file is never rewritten, in any version.
* The oracle is read once per process and file (``_oracle``). Every writer that reads the version spec refuses,
  before its first write, a spec file that disagrees with VERSION.json beyond additive changes
  (``spec_disagreement``: a half-finished unfreeze is named, a lifecycle that differs is named with both values, and
  the integrity pins other than files_*/records_*, i.e. the regeneration oracle, must be equal).
"""
from __future__ import annotations

import contextlib
import ctypes
import datetime as _dt
import errno
import fcntl
import hashlib
import io
import itertools
import json
import os
import re
import stat
import sys
from dataclasses import dataclass
from dataclasses import field as dataclasses_field
from pathlib import Path
from typing import Any, BinaryIO, Callable, Iterable, Iterator, Mapping, Sequence

from . import layout as L

RECORDS_FILE = "checks/records.sha256"
FILES_FILE = "checks/files.sha256"
RECORDS_HEADER = ("path", "size", "sha256", "class")
FILES_HEADER = ("path", "size", "sha256")
RECORD_CLASSES = ("converted", "generated", "record")
LOCK_NAME = ".lock"
JOURNAL_NAME = ".build-journal.json"
# Regular files of data/<v> that are in neither checks file (the record rule, plus the builder lock and the journal).
NOT_LISTED = ("VERSION.json", RECORDS_FILE, LOCK_NAME, JOURNAL_NAME)
# Modes of what a builder publishes (group-read-only): files read-only like the rest of the tree, folders without
# group/other write (the setgid bit a parent passes on is kept).
FILE_MODE = 0o444
DIR_MODE = 0o755
SPEC_FILE_MODE = 0o664         # spec files in git (configs/datasets) keep the repo's mode, they are not data
ENV_PACKAGES = ("python", "numpy", "zlib", "zarr", "numcodecs", "laspy", "pandas", "pyarrow")
SMOKE_ENV = "DL_LIDAR_LAI_SMOKE"
# The data roots a smoke or test run must never write: the repo's data/ and the data prefixes of the legacy roots.
PROTECTED_DATA_ROOTS: tuple[str, ...] = (os.fspath(L.REPO / "data"), *L.LEGACY_DATA_PREFIXES)
_STORE_RE = re.compile(rf"^subsets/[^/]+/zarr/({'|'.join(L.SPLITS)})/{re.escape(L.STORE_NAME)}/")
_SUBSET_GENERATED_RE = re.compile(rf"^subsets/[^/]+/({re.escape(L.SUBSET_JSON)}|zarr/[^/]+/{re.escape(L.STORE_INFO)})$")
# The files of class 'generated' in the records of a converted version (``migration_class``); every other
# converted file has class 'converted'.
_M2_GENERATED = ("checks/stands.csv", FILES_FILE, "checks/regeneration_oracle.tsv.gz",
                 # written later by data.restore: the content record and the files a restore accepted by content
                 "checks/content.jsonl.gz", "checks/restored_by_content.tsv")


class BuildError(RuntimeError):
    """A builder precondition failed (nothing was written by the failing step)."""


class Refused(BuildError):
    """A guard refused the write (legacy root, frozen version, protected root)."""


class PublishExists(BuildError, FileExistsError):
    """The no-clobber publish found an existing file at the destination."""


class EnvDrift(BuildError):
    """The running environment differs from the version's pins."""


class LockBusy(BuildError):
    """Another builder holds the version lock."""


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def json_bytes(obj: Any) -> bytes:
    """JSON in the layout's format (VERSION.json, subset.json, store_info.json): indent 2, final newline."""
    return (json.dumps(obj, indent=2) + "\n").encode()


# =====================================================================================================================
# guards
# =====================================================================================================================
def _real(p: str | os.PathLike) -> str:
    return os.path.realpath(os.fspath(p))


def _is_under(p: str, base: str) -> bool:
    return p == base or p.startswith(base.rstrip(os.sep) + os.sep)


def is_smoke_run() -> bool:
    """A smoke or test run: ``$DL_LIDAR_LAI_SMOKE`` set to 1/true/yes, or running under pytest."""
    return os.environ.get(SMOKE_ENV, "").lower() in ("1", "true", "yes") or "PYTEST_CURRENT_TEST" in os.environ


def check_root(root: str | os.PathLike, *, smoke: bool | None = None) -> Path:
    """Refuse a smoke/test write into a protected data root (realpath; also through symlinks)."""
    smoke = is_smoke_run() if smoke is None else smoke
    r = _real(root)
    if smoke:
        for base in PROTECTED_DATA_ROOTS:
            if _is_under(r, _real(base)) or _is_under(os.path.normpath(os.fspath(root)), base):
                raise Refused(f"{root}: a smoke/test run must not write into {base} (use a scratch root, "
                              f"${L.DATA_ROOT_ENV} or dataset.root)")
    return Path(r)


GIT_SPECS_ROOT = L.REPO / "configs" / "datasets"


def check_specs_root(path: str | os.PathLike, *, smoke: bool | None = None) -> Path:
    """Refuse a smoke/test write into the specs in git (REPO/configs/datasets): a scratch data root goes with a
    scratch specs root (``--specs-root`` or $DL_LIDAR_LAI_SPECS_ROOT), never with the specs of the real data."""
    smoke = is_smoke_run() if smoke is None else smoke
    if smoke and _is_under(_real(path), _real(GIT_SPECS_ROOT)):
        raise Refused(f"{path}: a smoke/test run must not rewrite the specs in git ({GIT_SPECS_ROOT}); pass a scratch "
                      "copy with --specs-root or $DL_LIDAR_LAI_SPECS_ROOT")
    return Path(path)


def read_version_json(ref: L.DatasetRef) -> dict | None:
    p = ref.version_json
    return json.loads(p.read_text()) if p.is_file() else None


def lifecycle_of(ref: L.DatasetRef, vj: Mapping | None = None) -> str | None:
    vj = read_version_json(ref) if vj is None else vj
    return ((vj or {}).get("spec") or {}).get("lifecycle")


# The regeneration oracle as loaded: v1's is 1.6 MB of gzip (82,440 rows) and a check runs
# per file, so it is read, hashed against its VERSION.json pin and parsed once per process and file. The key is the
# file's identity (device, inode, size, mtime, ctime) and the pin: a replaced or rewritten oracle, or another pin,
# reloads (and re-checks) it. Callers never mutate what it returns.
_ORACLE_CACHE: dict[tuple, tuple[list[str], frozenset[str], dict[str, dict[str, str]]]] = {}


def _load_oracle(p: Path, pin: str) -> tuple[list[str], frozenset[str], dict[str, dict[str, str]]]:
    """Read, check against ``pin`` and parse one oracle file: (lines, paths, {path: row})."""
    import gzip

    raw = p.read_bytes()
    if sha256_bytes(raw) != pin:
        raise Refused(f"{p}: sha256 differs from VERSION.json integrity.regeneration_oracle")
    lines = gzip.decompress(raw).decode().splitlines()
    if not lines or lines[0].split("\t")[0] != "path":
        raise Refused(f"{p}: no 'path' header")
    head = lines[0].split("\t")
    rows = {r[0]: dict(zip(head, r)) for r in (ln.split("\t") for ln in lines[1:] if ln)}
    return lines, frozenset(rows), rows


def _oracle(ref: L.DatasetRef, vj: Mapping | None) -> tuple[list[str], frozenset[str], dict[str, dict[str, str]]]:
    vj = read_version_json(ref) if vj is None else vj
    ro = (((vj or {}).get("spec") or {}).get("integrity") or {}).get("regeneration_oracle")
    if not ro:
        return [], frozenset(), {}
    p = ref.checks_dir / ro["file"]
    st = os.stat(p)
    key = (os.path.realpath(p), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, ro["sha256"])
    if key not in _ORACLE_CACHE:
        _ORACLE_CACHE.clear()                    # one oracle per process is enough (v1's): no unbounded growth
        _ORACLE_CACHE[key] = _load_oracle(p, ro["sha256"])
    return _ORACLE_CACHE[key]


def _oracle_lines(ref: L.DatasetRef, vj: Mapping | None) -> list[str]:
    return _oracle(ref, vj)[0]


def regeneration_oracle(ref: L.DatasetRef, vj: Mapping | None = None) -> frozenset[str]:
    """The version-relative paths of the version's regeneration oracle (checks/regeneration_oracle.tsv.gz: files
    the tree lacks on purpose and that may be regenerated, e.g. v1's derived sample files); empty for a version
    without one. A frozen
    version may write only these; in any lifecycle a regenerated one must match its row (``oracle_mismatches``)."""
    return _oracle(ref, vj)[1]


def regeneration_oracle_rows(ref: L.DatasetRef, vj: Mapping | None = None) -> dict[str, dict[str, str]]:
    """{path: {column: value}} of the regeneration oracle (empty values: not known for that file)."""
    return _oracle(ref, vj)[2]


# Oracle columns a regenerated npz must reproduce where the oracle knows them; 'size' is checked for every file.
_ORACLE_NPZ_FACTS = ("stand_id", "sample_id", "n_points", "zshift_m", "total_lai", "canopy_top_bin")


def oracle_mismatches(ref: L.DatasetRef, rels: Iterable[str], vj: Mapping | None = None) -> list[str]:
    """Regenerated files whose size or header facts differ from their oracle row, in any lifecycle (a path without
    a row is reported too: a frozen version checks every new file, another version only those of its oracle)."""
    import numpy as np

    rows = regeneration_oracle_rows(ref, vj)
    out = []
    for rel in sorted(rels):
        row = rows.get(rel)
        if row is None:
            out.append(f"{rel}: not in the regeneration oracle")
            continue
        p = ref.version_dir / rel
        if row.get("size") and int(row["size"]) != p.stat().st_size:
            out.append(f"{rel}: size {p.stat().st_size} != oracle {row['size']}")
            continue
        if not rel.endswith(".npz"):
            continue
        with np.load(p, allow_pickle=False) as d:
            for k in _ORACLE_NPZ_FACTS:
                want = row.get(k, "")
                key = {"zshift_m": "augmentation_zshift_m"}.get(k, k)
                if want == "" or key not in d.files:
                    continue
                got = d[key]
                same = (str(got) == want) if got.dtype.kind in "US" else \
                    (np.float32(float(want)) == np.float32(got)) if got.dtype.kind == "f" else int(got) == int(want)
                if not same:
                    out.append(f"{rel}: {k} {got!r} != oracle {want!r}")
    return out


def check_regenerated(ref: L.DatasetRef, rels: Iterable[str], vj: Mapping | None = None) -> None:
    """Refuse (``BuildError``) new payload that does not match the regeneration oracle: in a frozen version every
    new file (one outside the oracle too), in any other version every new file whose path is in its oracle (a
    regenerated file); files outside the oracle are new payload. A builder calls it right
    after it wrote payload and before it writes any record (union index, subset folder, checks files);
    ``additive_update`` calls it again. A version without an oracle passes without reading anything."""
    vj = read_version_json(ref) if vj is None else vj
    rels = sorted(set(rels))
    if not rels:
        return
    frozen = lifecycle_of(ref, vj) == "frozen"
    oracle = regeneration_oracle(ref, vj)          # once per call (cached per process, see _oracle)
    regen = rels if frozen else [p for p in rels if p in oracle]
    bad = oracle_mismatches(ref, regen, vj) if regen else []
    if bad:
        raise BuildError(f"{'frozen ' if frozen else ''}{ref.version}: {len(bad)} regenerated file(s) differ from "
                         f"the regeneration oracle, e.g. {bad[:2]} (nothing was recorded)")


def check_writer(ref: L.DatasetRef, *, smoke: bool | None = None, rels: Iterable[str] | None = None,
                 vj: Mapping | None = None, frozen_ok: bool = False) -> None:
    """The writer guards for a write into ``ref`` (raises ``Refused``).

    * never a legacy root (data/new_*, data/v2_*), not even as the parent of a version folder;
    * smoke/test runs never in REPO/data or the real data mount;
    * a frozen version only for files of its regeneration oracle (``rels``; ``frozen_ok`` for read-only callers and
      for ``version_unfreeze``, which lifts exactly this guard).
    """
    vd = os.fspath(ref.version_dir)
    if L.is_legacy_path(vd) or L.is_legacy_path(os.fspath(ref.root)):
        raise Refused(f"{vd}: under a legacy root; writers name a version (dataset.version), never a legacy root")
    check_root(ref.root, smoke=smoke)
    vj = read_version_json(ref) if vj is None else vj
    if lifecycle_of(ref, vj) == "frozen" and not frozen_ok:
        want = sorted(set(rels or ()))
        if not want:
            raise Refused(f"{ref.version} is frozen: only files of its regeneration oracle may be regenerated "
                          "(name them)")
        oracle = regeneration_oracle(ref, vj)
        bad = [r for r in want if r not in oracle]
        if bad:
            raise Refused(f"{ref.version} is frozen: {len(bad)} file(s) not in its regeneration oracle, e.g. {bad[0]}")


def ref_for_writer(cfg: Mapping, *, smoke: bool | None = None) -> L.DatasetRef:
    """The DatasetRef a writer of this config writes into: ``dataset.version`` is required; a legacy output_root is
    refused (legacy roots are read-only, for archived run configs)."""
    ds = cfg.get("dataset")
    if not (isinstance(ds, Mapping) and ds.get("version")):
        out = cfg.get("output_root")
        if out and L.is_legacy_path(out):
            raise Refused(f"output_root {out} is a legacy root (read-only); writers need dataset: {{version, subset}}")
        raise Refused("a writer needs dataset: {version[, subset, root]} in its config (output_root is not used)")
    ref = L.ref_from_cfg(cfg)
    check_root(ref.root, smoke=smoke)
    return ref


# =====================================================================================================================
# lock
# =====================================================================================================================
@contextlib.contextmanager
def version_lock(ref: L.DatasetRef, *, shared: bool = False) -> Iterator[Path]:
    """flock on data/<version>/.lock (created on first use); never waits. A sealed version (no owner write on
    data/<v>) is refused here, before anything is written."""
    ref.version_dir.mkdir(parents=True, exist_ok=True)
    p = ref.lock_file
    try:
        fd = os.open(p, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)
    except PermissionError as e:
        mode = oct(stat.S_IMODE(os.stat(ref.version_dir).st_mode))
        raise Refused(f"{p}: cannot open the version lock ({e.strerror}); {ref.version_dir} is sealed (mode {mode}): "
                      "a build needs owner write on the version's folders; nothing was written") from None
    try:
        try:
            fcntl.flock(fd, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        except BlockingIOError:
            raise LockBusy(f"{p}: another builder holds the version lock") from None
        yield p
    finally:
        os.close(fd)


# =====================================================================================================================
# no-clobber publish
# =====================================================================================================================
_seq = itertools.count()
TMP_RE = re.compile(r"^\.(?P<name>.+)\.tmp\.(?P<pid>\d+)\.(?P<seq>\d+)$")


def tmp_path(dst: str | os.PathLike) -> Path:
    """A temp name in the target folder (same file system): ``.<name>.tmp.<pid>.<seq>``."""
    d = Path(dst)
    return d.parent / f".{d.name}.tmp.{os.getpid()}.{next(_seq)}"


def fsync_dir(d: str | os.PathLike) -> None:
    fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_file(p: Path) -> None:
    fd = os.open(p, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _keep_replaced(dst: Path) -> Path:
    keep = dst.with_name(f"{dst.name}.replaced-{utc_now().replace(':', '')}")
    os.link(dst, keep)          # EEXIST if a replaced copy of this second exists: never clobbered
    os.unlink(dst)
    return keep


def make_dirs(path: str | os.PathLike) -> Path:
    """``mkdir -p`` whose new folders get DIR_MODE (no group/other write; a setgid bit passed on is kept)."""
    p = Path(path)
    missing = []
    q = p
    while not os.path.lexists(q):
        missing.append(q)
        q = q.parent
    for d in reversed(missing):
        try:
            os.mkdir(d)
        except FileExistsError:
            continue
        os.chmod(d, DIR_MODE | (os.stat(d).st_mode & stat.S_ISGID))
    if not p.is_dir():
        raise BuildError(f"{p}: not a folder")
    return p


def seal_tree(top: str | os.PathLike) -> None:
    """Give a freshly published folder tree (a zarr store) the published modes: files FILE_MODE, folders DIR_MODE."""
    for dp, _dns, fns in os.walk(top, followlinks=False):
        os.chmod(dp, DIR_MODE | (os.stat(dp).st_mode & stat.S_ISGID))
        for n in fns:
            os.chmod(Path(dp) / n, FILE_MODE)


def publish_tmp(tmp: str | os.PathLike, dst: str | os.PathLike, *, replace: bool = False,
                mode: int | None = FILE_MODE) -> Path:
    """Publish a finished temp file (same folder) under ``dst``: fsync, link, unlink the temp, fsync the folder.

    ``dst`` existing is ``PublishExists`` (the temp is removed); ``replace`` keeps the old file as
    ``<name>.replaced-<utc>`` first. ``mode``: the mode of the published file (default read-only; None: as created).
    """
    tmp, dst = Path(tmp), Path(dst)
    if tmp.parent != dst.parent:
        raise BuildError(f"{tmp}: the temp must be in the target folder {dst.parent}")
    try:
        _fsync_file(tmp)
        if mode is not None:
            os.chmod(tmp, mode)
        if replace and os.path.lexists(dst):
            _keep_replaced(dst)
        try:
            os.link(tmp, dst)
        except FileExistsError:
            raise PublishExists(f"{dst} exists (no-clobber publish; a replacement needs replace=True)") from None
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
    fsync_dir(dst.parent)
    return dst


def publish_with(dst: str | os.PathLike, write: Callable[[BinaryIO], None], *, replace: bool = False,
                 mode: int | None = FILE_MODE) -> Path:
    """Write ``dst`` through ``write(fh)`` into a temp file, then ``publish_tmp``. Checks EEXIST before writing."""
    dst = Path(dst)
    make_dirs(dst.parent)
    if not replace and os.path.lexists(dst):
        raise PublishExists(f"{dst} exists (no-clobber publish; a replacement needs replace=True)")
    tmp = tmp_path(dst)
    try:
        with open(tmp, "xb") as fh:
            write(fh)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise
    return publish_tmp(tmp, dst, replace=replace, mode=mode)


def publish_bytes(dst: str | os.PathLike, data: bytes, *, replace: bool = False,
                  mode: int | None = FILE_MODE) -> Path:
    return publish_with(dst, lambda fh: fh.write(data), replace=replace, mode=mode)


def publish_npz(dst: str | os.PathLike, arrays: Mapping[str, Any], *, replace: bool = False) -> Path:
    """``np.savez_compressed`` through the no-clobber publish (same bytes as savez to the path: checked in tests)."""
    import numpy as np

    return publish_with(dst, lambda fh: np.savez_compressed(fh, **arrays), replace=replace)


_LIBC = None


def renameat2_noreplace(src: str | os.PathLike, dst: str | os.PathLike) -> None:
    """rename(2) that never replaces: renameat2(AT_FDCWD, src, AT_FDCWD, dst, RENAME_NOREPLACE) (Linux)."""
    global _LIBC
    if _LIBC is None:
        _LIBC = ctypes.CDLL(None, use_errno=True)
    f = getattr(_LIBC, "renameat2", None)
    if f is None:
        raise Refused("renameat2 is not available; refusing a folder publish without RENAME_NOREPLACE")
    f.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    f.restype = ctypes.c_int
    if f(-100, os.fsencode(os.fspath(src)), -100, os.fsencode(os.fspath(dst)), 1) != 0:
        e = ctypes.get_errno()
        if e == errno.EEXIST:
            raise PublishExists(f"{dst} exists (no-clobber publish)")
        raise OSError(e, os.strerror(e), os.fspath(src), None, os.fspath(dst))


def publish_dir(tmp_dir: str | os.PathLike, dst: str | os.PathLike) -> Path:
    """Publish a finished folder (a voxel zarr store written into a temp folder beside ``dst``): no clobber."""
    tmp_dir, dst = Path(tmp_dir), Path(dst)
    if tmp_dir.parent != dst.parent:
        raise BuildError(f"{tmp_dir}: the temp folder must be in the target folder {dst.parent}")
    for dp, _dns, fns in os.walk(tmp_dir):
        for n in fns:
            _fsync_file(Path(dp) / n)
        fsync_dir(dp)
    seal_tree(tmp_dir)
    renameat2_noreplace(tmp_dir, dst)
    fsync_dir(dst.parent)
    return dst


def replace_record(dst: str | os.PathLike, data: bytes, *, mode: int | None = FILE_MODE) -> str | None:
    """Replace a version record (VERSION.json, checks/*.sha256, a union index) by a new inode (atomic rename).

    Returns the sha256 of the replaced file (None if there was none). A hard-linked file (nlink > 1) is refused:
    records are never linked, payload never goes through here. ``mode``: the new file's mode (default read-only).
    """
    dst = Path(dst)
    make_dirs(dst.parent)
    old = None
    if os.path.lexists(dst):
        st = os.lstat(dst)
        if not stat.S_ISREG(st.st_mode):
            raise BuildError(f"{dst}: not a regular file")
        if st.st_nlink > 1:
            raise Refused(f"{dst}: has {st.st_nlink} names (hard-linked payload?); refusing to replace it")
        old = sha256_file(dst)
    tmp = tmp_path(dst)
    try:
        with open(tmp, "xb") as fh:
            fh.write(data)
            fh.flush()
            if mode is not None:
                os.fchmod(fh.fileno(), mode)
            os.fsync(fh.fileno())
        os.replace(tmp, dst)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise
    fsync_dir(dst.parent)
    return old


# =====================================================================================================================
# environment guard
# =====================================================================================================================
def running_env() -> dict[str, str | None]:
    """The running versions of ENV_PACKAGES (None if not installed), formatted like the version pins."""
    import zlib

    out: dict[str, str | None] = {"python": ".".join(map(str, sys.version_info[:3])), "zlib": zlib.ZLIB_RUNTIME_VERSION}
    for pkg in ("numpy", "zarr", "numcodecs", "laspy", "pandas", "pyarrow"):
        try:
            out[pkg] = __import__(pkg).__version__
        except ImportError:
            out[pkg] = None
    return {k: out[k] for k in ENV_PACKAGES}


def env_pins(vj: Mapping) -> dict[str, str]:
    """``spec.contract.env.pins`` of a VERSION.json (or the ``contract.env.pins`` of a version spec)."""
    spec = vj.get("spec", vj)
    pins = (((spec or {}).get("contract") or {}).get("env") or {}).get("pins")
    if not isinstance(pins, Mapping) or not pins:
        raise BuildError("no contract.env.pins in the version record")
    return dict(pins)


def env_drift(pins: Mapping[str, str], running: Mapping[str, str | None] | None = None) -> dict[str, list]:
    """{package: [pinned, running]} for every guarded package that differs (a missing pin is drift too)."""
    running = running_env() if running is None else running
    return {k: [pins.get(k), running.get(k)] for k in ENV_PACKAGES if pins.get(k) != running.get(k)}


def check_env(vj: Mapping, *, allow_drift: bool = False, running: Mapping[str, str | None] | None = None) -> dict:
    """Compare the running env with the version pins; refuse drift unless ``allow_drift``. Returns the record that
    goes into the append log: {running, drift, allow_env_drift}."""
    running = running_env() if running is None else dict(running)
    drift = env_drift(env_pins(vj), running)
    if drift and not allow_drift:
        raise EnvDrift(f"the environment differs from the version pins: {drift} (npz/zarr bytes depend on them; "
                       "--allow-env-drift records the drift and builds anyway)")
    return {"running": running, "drift": drift, "allow_env_drift": bool(allow_drift)}


# =====================================================================================================================
# the record rule: which file goes where
# =====================================================================================================================
def is_payload_rel(rel: str) -> bool:
    """The payload rule: inside a ``*.zarr`` folder, an npz, a filtered_pc LAS."""
    parts = rel.split("/")
    if any(p.endswith(".zarr") for p in parts[:-1]):
        return True
    if rel.endswith(".npz"):
        return True
    return rel.endswith(".las") and "filtered_pc" in parts


def classify(rel: str) -> str:
    """'files' (checks/files.sha256), 'store' (subset zarr chunk files: in neither), 'skip' (VERSION.json,
    records.sha256, .lock) or 'records' (checks/records.sha256) for a version-relative path of a regular file."""
    if rel in NOT_LISTED:
        return "skip"
    head = rel.split("/", 1)[0]
    if head in L.KINDS and is_payload_rel(rel):
        return "files"
    if _STORE_RE.match(rel):
        return "store"
    return "records"


def migration_class(rel: str) -> str:
    """The class of a record in a version converted into this layout (v1, v2): verbatim copies under
    ``_internal/records/`` 'record', the files generated with the layout 'generated' (stands.csv, files.sha256, the
    v1 oracle, subset.json, store_info.json), every other converted file 'converted'. Used only to reproduce these
    records; a builder names the class of what it writes."""
    if rel.startswith("_internal/records/"):
        return "record"
    if rel in _M2_GENERATED or _SUBSET_GENERATED_RE.match(rel):
        return "generated"
    return "converted"


def records_sha256_bytes(rows: Iterable[tuple[str, int, str, str]]) -> bytes:
    """checks/records.sha256: header ``path size sha256 class``, one '\\n'-ended row per file, in the given order."""
    return ("\t".join(RECORDS_HEADER) + "\n" + "".join(f"{p}\t{s}\t{h}\t{c}\n" for p, s, h, c in rows)).encode()


def files_sha256_bytes(rows: Iterable[tuple[str, int, str]]) -> bytes:
    """checks/files.sha256: header ``path size sha256``, one '\\n'-ended row per base payload file."""
    return ("\t".join(FILES_HEADER) + "\n" + "".join(f"{p}\t{s}\t{h}\n" for p, s, h in rows)).encode()


def _check_rows(rows: Sequence[tuple], what: str) -> None:
    for i, r in enumerate(rows):
        p = r[0]
        if not p or "\t" in p or "\n" in p or (i and rows[i - 1][0] >= p):
            raise BuildError(f"{what}: bad, repeated or unsorted path {p!r}")
        if len(r) == 4 and r[3] not in RECORD_CLASSES:
            raise BuildError(f"{what}: {p}: class {r[3]!r}")


def _read_tsv(path: Path, header: Sequence[str]) -> list[list[str]]:
    lines = path.read_text().split("\n")
    if lines[-1] != "":
        raise BuildError(f"{path}: no final newline")
    if lines[0].split("\t") != list(header):
        raise BuildError(f"{path}: header {lines[0]!r}, expected {' '.join(header)}")
    rows = [ln.split("\t") for ln in lines[1:-1]]
    for r in rows:
        if len(r) != len(header):
            raise BuildError(f"{path}: row {r[:1]} has {len(r)} cells")
    return rows


def read_records(path: str | os.PathLike) -> dict[str, tuple[int, str, str]]:
    rows = _read_tsv(Path(path), RECORDS_HEADER)
    out = {p: (int(s), h, c) for p, s, h, c in rows}
    if len(out) != len(rows) or [r[0] for r in rows] != sorted(out):
        raise BuildError(f"{path}: rows not unique and in code-point order")
    bad = sorted(p for p, (_s, _h, c) in out.items() if c not in RECORD_CLASSES)
    if bad:
        raise BuildError(f"{path}: unknown class in {bad[:3]}")
    return out


def read_files(path: str | os.PathLike) -> dict[str, tuple[int, str]]:
    rows = _read_tsv(Path(path), FILES_HEADER)
    out = {p: (int(s), h) for p, s, h in rows}
    if len(out) != len(rows) or [r[0] for r in rows] != sorted(out):
        raise BuildError(f"{path}: rows not unique and in code-point order")
    return out


def scan_version(version_dir: str | os.PathLike) -> dict[str, tuple[str, int]]:
    """{version-relative path: (classify(path), size)} of every regular file below data/<v>; a symlink or special
    file is an error (the layout has none)."""
    base = Path(version_dir)
    out: dict[str, tuple[str, int]] = {}
    for dp, dns, fns in os.walk(base, followlinks=False):
        for n in dns:
            if not stat.S_ISDIR(os.lstat(Path(dp) / n).st_mode):
                raise BuildError(f"{Path(dp) / n}: not a regular folder (symlink?)")
        for n in fns:
            p = Path(dp) / n
            st = os.lstat(p)
            if not stat.S_ISREG(st.st_mode):
                raise BuildError(f"{p}: not a regular file (symlink?)")
            rel = p.relative_to(base).as_posix()
            out[rel] = (classify(rel), st.st_size)
    return out


@dataclass
class VersionRecords:
    files_rows: list[tuple[str, int, str]]
    records_rows: list[tuple[str, int, str, str]]

    @property
    def files_bytes(self) -> bytes:
        return files_sha256_bytes(self.files_rows)

    @property
    def records_bytes(self) -> bytes:
        return records_sha256_bytes(self.records_rows)


_OPTIONAL_STORE_RE = re.compile(rf"^(subsets/[^/]+/zarr/({'|'.join(L.SPLITS)}))/")


def optional_part(rel: str) -> str | None:
    """The optional publishable folder a record belongs to: ``_internal`` (verbatim history, outside the
    publishable tree) or ``subsets/<s>/zarr/<split>`` (zarr is optional), else None. A copy of a version without
    such a folder (a published copy without zarr or without _internal) keeps its rows in checks/records.sha256."""
    if rel.startswith("_internal/"):
        return "_internal"
    m = _OPTIONAL_STORE_RE.match(rel)
    return m.group(1) if m else None


def absent_optional_rows(version_dir: str | os.PathLike, prior_records: Mapping[str, tuple[int, str, str]],
                         tree: Mapping[str, Any] | None = None) -> dict[str, tuple[int, str, str]]:
    """Prior record rows whose optional folder (``optional_part``) is absent as a whole: kept, not lost."""
    base = Path(version_dir)
    out: dict[str, tuple[int, str, str]] = {}
    absent: dict[str, bool] = {}
    for rel, row in prior_records.items():
        if tree is not None and rel in tree:
            continue
        part = optional_part(rel)
        if part is None:
            continue
        if part not in absent:
            absent[part] = not os.path.lexists(base / part)
        if absent[part]:
            out[rel] = row
    return out


def version_records(version_dir: str | os.PathLike, *, prior_files: Mapping[str, tuple[int, str]] | None = None,
                    prior_records: Mapping[str, tuple[int, str, str]] | None = None,
                    classes: Mapping[str, str] | None = None, rehash_payload: bool = False,
                    files_sha256: Mapping[str, str] | None = None) -> VersionRecords:
    """Both checks files of a version, from the tree.

    Payload sha256 come from ``files_sha256`` (new files a builder hashed), else from ``prior_files`` when the size is
    unchanged (``rehash_payload`` re-reads them), else from the file. Records are always hashed. A record's class is
    ``classes[rel]`` (what the builder wrote), else its prior class if its bytes are unchanged, else, with no prior
    records at all, ``migration_class``; a record that changed or appeared without the builder naming it is an error.
    Prior rows of an absent optional folder (``absent_optional_rows``) are kept as they are.
    The rows of ``checks/records.sha256`` itself are not listed; ``checks/files.sha256`` is listed as it is on disk,
    so write files.sha256 first (``additive_update`` does).
    """
    base = Path(version_dir)
    tree = scan_version(base)
    classes = dict(classes or {})
    files_sha256 = dict(files_sha256 or {})
    frows: list[tuple[str, int, str]] = []
    rrows: list[tuple[str, int, str, str]] = []
    for rel in sorted(tree):
        cat, size = tree[rel]
        if cat == "files":
            if rel in files_sha256:
                h = files_sha256[rel]
            elif prior_files is not None and rel in prior_files and prior_files[rel][0] == size and not rehash_payload:
                h = prior_files[rel][1]
            else:
                h = sha256_file(base / rel)
            frows.append((rel, size, h))
        elif cat == "records":
            h = sha256_file(base / rel)
            if rel in classes:
                cls = classes[rel]
            elif prior_records is None:
                cls = migration_class(rel)
            elif rel in prior_records and prior_records[rel][:2] == (size, h):
                cls = prior_records[rel][2]
            elif rel in prior_records:
                raise BuildError(f"{base / rel}: changed since checks/records.sha256 and not written by this build")
            else:
                raise BuildError(f"{base / rel}: a record that is not in checks/records.sha256 and not written by "
                                 "this build")
            if cls not in RECORD_CLASSES:
                raise BuildError(f"{rel}: class {cls!r}")
            rrows.append((rel, size, h, cls))
    if prior_records:
        kept = absent_optional_rows(base, prior_records, tree)
        if kept:
            rrows = sorted(rrows + [(rel, *row) for rel, row in kept.items()])
    _check_rows(frows, FILES_FILE)
    _check_rows(rrows, RECORDS_FILE)
    return VersionRecords(frows, rrows)


def integrity_pins(vr: VersionRecords) -> dict:
    return {"files_sha256": sha256_bytes(vr.files_bytes), "files_n": len(vr.files_rows),
            "records_sha256": sha256_bytes(vr.records_bytes), "records_n": len(vr.records_rows)}


def kinds_summary(files_rows: Iterable[tuple[str, int, str]]) -> dict[str, dict]:
    """VERSION.json ``kinds``: files and bytes per base kind (sorted by kind name)."""
    out: dict[str, dict] = {}
    for rel, size, _h in files_rows:
        k = out.setdefault(rel.split("/", 1)[0], {"files": 0, "bytes": 0})
        k["files"] += 1
        k["bytes"] += int(size)
    return {k: out[k] for k in sorted(out)}


def missing_payload(ref: L.DatasetRef) -> list[str]:
    """Payload listed in checks/files.sha256 that is not in the tree."""
    return [p for p in read_files(ref.version_dir / FILES_FILE) if not os.path.lexists(ref.version_dir / p)]


def verify_version_records(ref: L.DatasetRef, *, rehash: bool = False,
                           missing_ok: Callable[[str], bool] | None = None) -> list[str]:
    """The tree check: both checks files equal the tree (records with sha256; payload by size, with
    ``rehash`` also by sha256), byte for byte, and VERSION.json pins both. Returns the problems (empty = pass).
    ``missing_ok``: listed payload that may be absent (a build that restores it; ``build_session``)."""
    probs: list[str] = []
    vd = ref.version_dir
    try:
        prior_files = read_files(vd / FILES_FILE)
        prior_records = read_records(vd / RECORDS_FILE)
    except (OSError, BuildError) as e:
        return [f"{ref.version}: {e}"]
    try:
        vr = version_records(vd, prior_files=prior_files, prior_records=prior_records, rehash_payload=rehash)
    except BuildError as e:
        return [f"{ref.version}: {e}"]
    want_files = (vd / FILES_FILE).read_bytes()
    if missing_ok is not None:
        want_files = files_sha256_bytes([(p, s_, h) for p, (s_, h) in prior_files.items()
                                         if os.path.lexists(vd / p) or not missing_ok(p)])
    if vr.files_bytes != want_files:
        miss = sorted(set(prior_files) - {r[0] for r in vr.files_rows})
        extra = sorted({r[0] for r in vr.files_rows} - set(prior_files))
        probs.append(f"{FILES_FILE}: differs from the tree ({len(miss)} missing {miss[:2]}, {len(extra)} unlisted "
                     f"{extra[:2]})")
    if vr.records_bytes != (vd / RECORDS_FILE).read_bytes():
        miss = sorted(set(prior_records) - {r[0] for r in vr.records_rows})
        extra = sorted({r[0] for r in vr.records_rows} - set(prior_records))
        probs.append(f"{RECORDS_FILE}: differs from the tree ({len(miss)} missing {miss[:2]}, {len(extra)} unlisted "
                     f"{extra[:2]})")
    vj = read_version_json(ref) or {}
    it = (vj.get("spec") or {}).get("integrity") or {}
    pins = {"files_sha256": sha256_file(vd / FILES_FILE), "files_n": len(prior_files),
            "records_sha256": sha256_file(vd / RECORDS_FILE), "records_n": len(prior_records)}
    for k, v in pins.items():
        if it.get(k) != v:
            probs.append(f"VERSION.json spec.integrity.{k} = {it.get(k)!r}, the file gives {v!r}")
    return probs


# =====================================================================================================================
# build sessions: preflight, leftovers of killed builders, journal, resume
# =====================================================================================================================
# Temp names of the builders: publish_with/replace_record/voxelize stores (TMP_RE, files or folders), pack-zarr's
# store_info.json temp and its partial store folder.
_LEFTOVER_RES: tuple[re.Pattern, ...] = (
    TMP_RE,
    re.compile(r"^\.(?P<name>.+)\.tmp-(?P<pid>\d+)$"),
    re.compile(r"^\.pack\.partial-(?P<pid>\d+)$"),
)


@dataclass
class Leftover:
    rel: str                 # version-relative path
    pid: int                 # the process that made it
    is_dir: bool
    target: str | None       # the published name a temp file stands for (same folder), if the pattern names one


def _leftover(name: str) -> tuple[int, str | None] | None:
    for rx in _LEFTOVER_RES:
        m = rx.match(name)
        if m:
            return int(m.group("pid")), m.groupdict().get("name")
    return None


def find_leftovers(version_dir: str | os.PathLike) -> list[Leftover]:
    """Builder temps below data/<v> (a killed or crashed builder leaves them; a finished one never does)."""
    base = Path(version_dir)
    out: list[Leftover] = []
    for dp, dns, fns in os.walk(base, followlinks=False):
        keep = []
        for n in dns:
            hit = _leftover(n)
            if hit:
                out.append(Leftover((Path(dp) / n).relative_to(base).as_posix(), hit[0], True, hit[1]))
            else:
                keep.append(n)
        dns[:] = keep
        for n in fns:
            hit = _leftover(n)
            if hit:
                out.append(Leftover((Path(dp) / n).relative_to(base).as_posix(), hit[0], False, hit[1]))
    return sorted(out, key=lambda x: x.rel)


def pid_alive(pid: int) -> bool:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def removable_leftover(version_dir: str | os.PathLike, x: Leftover) -> str | None:
    """Why a leftover must not be removed (None = safe): its process still runs, or it holds a name that is
    published (a file with more names than its own temp name and the published name it stands for, a symlink, or
    a folder with such a file)."""
    base = Path(version_dir)
    p = base / x.rel
    if pid_alive(x.pid):
        return f"process {x.pid} is running"
    st = os.lstat(p)
    if x.is_dir:
        if not stat.S_ISDIR(st.st_mode):
            return "not a folder"
        for dp, dns, fns in os.walk(p, followlinks=False):
            for n in dns + fns:
                s = os.lstat(Path(dp) / n)
                if stat.S_ISLNK(s.st_mode) or (not stat.S_ISDIR(s.st_mode) and
                                               (not stat.S_ISREG(s.st_mode) or s.st_nlink != 1)):
                    return f"{Path(dp, n).relative_to(base)}: not a plain unlinked temp file"
        return None
    if not stat.S_ISREG(st.st_mode):
        return "not a regular file"
    if st.st_nlink == 1:
        return None
    if x.target and st.st_nlink == 2:
        t = p.parent / x.target
        try:
            ts = os.lstat(t)
        except FileNotFoundError:
            return f"{st.st_nlink} names, the published name {x.target} is absent"
        if (ts.st_dev, ts.st_ino) == (st.st_dev, st.st_ino):
            return None          # killed between os.link(tmp, dst) and os.unlink(tmp): only the temp name goes
    return f"{st.st_nlink} names"


def remove_leftovers(version_dir: str | os.PathLike, items: Sequence[Leftover]) -> list[str]:
    """Remove builder temps of dead processes (``removable_leftover``); refuses (removing nothing) if one is not
    safe. Never touches a listed or published name: a temp file goes only if it is its inode's only name or the
    second name of the file it published; a temp folder only if it holds plain files with one name each."""
    base = Path(version_dir)
    bad = [(x.rel, why) for x in items if (why := removable_leftover(base, x))]
    if bad:
        raise Refused(f"{len(bad)} builder leftover(s) cannot be removed safely: "
                      + "; ".join(f"{r} ({w})" for r, w in bad[:5]))
    done = []
    for x in items:
        p = base / x.rel
        if x.is_dir:
            for dp, dns, fns in os.walk(p, topdown=False, followlinks=False):
                for n in fns:
                    os.unlink(Path(dp) / n)
                for n in dns:
                    os.rmdir(Path(dp) / n)
            os.rmdir(p)
        else:
            os.unlink(p)
        fsync_dir(p.parent)
        done.append(x.rel)
    return done


def journal_path(ref: L.DatasetRef) -> Path:
    return ref.version_dir / JOURNAL_NAME


def read_journal(ref: L.DatasetRef) -> dict | None:
    p = journal_path(ref)
    return json.loads(p.read_text()) if p.is_file() else None


def refuse_foreign_journal(ref: L.DatasetRef, key: str) -> dict | None:
    """The journal of ``key`` (a resume) or None; a journal of another build is refused (it did not finish)."""
    prior = read_journal(ref)
    if prior is not None and prior.get("key") != key:
        again = prior.get("cmd") or "the same command"
        raise Refused(f"{journal_path(ref)}: the build {prior.get('key')!r} (started {prior.get('started')}, "
                      f"pid {prior.get('pid')}) did not finish; re-run it to resume ({again}), or see "
                      f"dl-lidar-lai-subset recover --version {ref.version}")
    return prior


@dataclass
class BuildSession:
    """An in-place build of a version (``build_session``)."""
    ref: L.DatasetRef
    key: str
    resume: bool                     # a journal of the same build was found: an interrupted run is resumed
    journal: dict
    removed: list[str]               # leftovers of the dead run that were removed
    restore: list[str] = dataclasses_field(default_factory=list)   # listed payload absent at the start that the
    #                                  build rewrites (``restores``); additive_update re-hashes it against the list


def _records_state(ref: L.DatasetRef) -> dict:
    vd = ref.version_dir
    return {"files_sha256": sha256_file(vd / FILES_FILE) if (vd / FILES_FILE).is_file() else None,
            "records_sha256": sha256_file(vd / RECORDS_FILE) if (vd / RECORDS_FILE).is_file() else None,
            "version_json_sha256": sha256_file(ref.version_json) if ref.version_json.is_file() else None}


def orphan_stores(ref: L.DatasetRef) -> list[str]:
    """Subset stores without their store_info.json (a pack that stopped between the store and its sidecar)."""
    return sorted(p.relative_to(ref.version_dir).as_posix()
                  for p in ref.subsets_dir.glob(f"*/zarr/*/{L.STORE_NAME}") if not (p.parent / L.STORE_INFO).exists())


def tree_problems(ref: L.DatasetRef) -> list[str]:
    """Why data/<v> is not in a finished state: builder leftovers, stores without store_info.json and version-record
    problems (empty = finished)."""
    left = find_leftovers(ref.version_dir)
    return ([f"leftover {x.rel} (pid {x.pid})" for x in left] + [f"{r}: no store_info.json" for r in orphan_stores(ref)]
            + verify_version_records(ref))


@contextlib.contextmanager
def build_session(ref: L.DatasetRef, key: str, *, cmd: str | None = None,
                  restores: Callable[[str], bool] | None = None) -> Iterator[BuildSession]:
    """Run an in-place build of data/<v> (subset build, z-shift compute, pack in place, a stage CLI).

    Under the version lock and before anything is written (the preflight):
    * a journal of another build (``.build-journal.json``: that build did not finish) is refused: re-run that build
      (it resumes), or ``dl-lidar-lai-subset recover`` once the tree is consistent again;
    * without a journal: builder leftovers (temps of a killed run) and version records that do not match the tree
      (``verify_version_records``) are refused, naming them; nothing is removed or adopted;
    * with a journal of this build (``key``): the run resumes. The dead run's leftovers are removed (temps only,
      ``remove_leftovers``); its published but unrecorded outputs are left to the build, whose final
      ``additive_update`` adopts only what the build declares as its outputs.
    The journal is written next and removed when the build finished. If the build raises, the journal stays only if
    the tree is not consistent (so a refusal or a failure before the first write leaves nothing behind).
    ``restores``: listed payload the build rewrites under its name (a lost file regenerated): absent such files do
    not fail the preflight; ``additive_update`` then requires their listed sha256.
    """
    if not ref.version_json.is_file():
        raise BuildError(f"{ref.version_json}: missing (an uninitialised version: dl-lidar-lai-subset version-init "
                         "creates VERSION.json and the empty checks files first)")
    with version_lock(ref):
        prior = refuse_foreign_journal(ref, key)
        resume = prior is not None
        left = find_leftovers(ref.version_dir)
        removed: list[str] = []
        if left and not resume:
            raise Refused(f"{len(left)} leftover(s) of a killed builder in {ref.version_dir} and no build journal "
                          f"(nothing was written): {', '.join(x.rel for x in left[:4])}; inspect them "
                          f"(dl-lidar-lai-subset recover --version {ref.version} lists them and removes dead temps "
                          "with --remove-temps)")
        if left:
            removed = remove_leftovers(ref.version_dir, left)
            _log_info(f"resume {key}: removed {len(removed)} leftover(s) of the interrupted run")
        restore = sorted(p for p in missing_payload(ref) if restores is not None and restores(p))
        if not resume:
            probs = [f"{r}: a store without store_info.json" for r in orphan_stores(ref)] \
                + verify_version_records(ref, missing_ok=restores)
            if probs:
                raise Refused(f"the version records of {ref.version} do not match the tree (nothing was written): "
                              + "; ".join(probs[:4]))
        j = {"key": key, "cmd": cmd, "pid": os.getpid(), "utc": utc_now(),
             "started": (prior or {}).get("started") or utc_now(),
             "resumes": int((prior or {}).get("resumes", -1)) + 1,
             "at_start": (prior or {}).get("at_start") or _records_state(ref)}
        replace_record(journal_path(ref), json_bytes(j))
        sess = BuildSession(ref, key, resume, j, removed, restore)
        try:
            yield sess
        except BaseException:
            try:
                listed = read_files(ref.version_dir / FILES_FILE)
                restored_ok = all(not os.path.lexists(ref.version_dir / p) or
                                  sha256_file(ref.version_dir / p) == listed[p][1] for p in restore)
                if restored_ok and not tree_problems(ref):   # the build left nothing behind: no resume needed
                    os.unlink(journal_path(ref))
                    fsync_dir(ref.version_dir)
            except Exception:  # noqa: BLE001 - the journal stays when in doubt
                pass
            raise
        os.unlink(journal_path(ref))
        fsync_dir(ref.version_dir)


def unrecorded_files(ref: L.DatasetRef) -> list[str]:
    """Regular files below data/<v> that neither checks file lists: payload and records (the zarr chunk files of
    subset stores, VERSION.json, records.sha256, the lock and the journal are in neither by design)."""
    vd = ref.version_dir
    files, recs = read_files(vd / FILES_FILE), read_records(vd / RECORDS_FILE)
    return sorted(rel for rel, (cat, _s) in scan_version(vd).items()
                  if cat in ("files", "records") and rel not in files and rel not in recs)


def recover(ref: L.DatasetRef, *, remove_temps: bool = False) -> dict:
    """What an interrupted build left in data/<v> (``dl-lidar-lai-subset recover``), under the version lock.

    Reports the journal, the leftovers, the version-record problems and the unrecorded files (read-only list: a
    failed build's published but unrecorded outputs, e.g. regenerated files that did not match their oracle row;
    this tool never deletes them, docs/DATA.md §5 says how to clear them by hand).
    ``remove_temps`` removes the temps of dead builders (``remove_leftovers``: never a listed or published name). A
    journal whose tree is consistent again (no leftovers, records == tree) is removed: that build left nothing to
    resume. Unrecorded outputs are never adopted here: re-run the journal's build to resume it."""
    with version_lock(ref):
        j = read_journal(ref)
        left = find_leftovers(ref.version_dir)
        removed: list[str] = []
        if left and remove_temps:
            removed = remove_leftovers(ref.version_dir, left)
            left = find_leftovers(ref.version_dir)
        probs = [f"{r}: a store without store_info.json" for r in orphan_stores(ref)] + verify_version_records(ref)
        try:
            unrec = unrecorded_files(ref)
        except (OSError, BuildError):
            unrec = []
        dropped = False
        if j is not None and not left and not probs:
            os.unlink(journal_path(ref))
            fsync_dir(ref.version_dir)
            dropped = True
        return {"journal": j, "journal_removed": dropped, "leftovers": [x.rel for x in left], "removed": removed,
                "problems": probs, "consistent": not left and not probs, "unrecorded": unrec}


# =====================================================================================================================
# additive builds
# =====================================================================================================================
def spec_header(text: str) -> str:
    """The comment header of a spec file (the '# ' lines before the first key), for specs.dump_yaml."""
    head = []
    for ln in text.splitlines():
        if not ln.startswith("#"):
            break
        head.append(ln[2:] if ln.startswith("# ") else "")
    return "\n".join(head)


def dump_spec_like(path: str | os.PathLike, spec: Mapping) -> bytes:
    """A spec dumped with the comment header of the file at ``path`` (byte-identical for an unchanged spec)."""
    from . import specs as S

    p = Path(path)
    header = spec_header(p.read_text()) if p.is_file() else ""
    return S.dump_yaml(dict(spec), header=header).encode()


def write_spec_file(path: str | os.PathLike, data: bytes) -> str | None:
    """Replace a spec file of the specs root (configs/datasets: git, not data) atomically; returns the old sha256.
    The file keeps its mode (a new one gets SPEC_FILE_MODE); a smoke/test run never writes the specs in git."""
    check_specs_root(path)
    p = Path(path)
    mode = stat.S_IMODE(os.stat(p).st_mode) if p.is_file() else SPEC_FILE_MODE
    return replace_record(path, data, mode=mode)


def publish_spec_file(path: str | os.PathLike, data: bytes) -> Path:
    """A new spec file of the specs root (no clobber, SPEC_FILE_MODE; never the specs in git from a smoke/test run)."""
    check_specs_root(path)
    return publish_bytes(path, data, mode=SPEC_FILE_MODE)


def additive_update(ref: L.DatasetRef, *, written: Mapping[str, str], event: Mapping[str, Any],
                    version_spec_path: str | os.PathLike | None = None, subsets: Mapping[str, Mapping] | None = None,
                    files_sha256: Mapping[str, str] | None = None, env: Mapping | None = None,
                    payload_written: Iterable[str] | Callable[[str], bool] | None = None,
                    removed: Iterable[str] = (), session: "BuildSession | None" = None,
                    content_accepted: Mapping[str, str] | None = None) -> dict:
    """Bring the version records up to date after a build added files (call it inside ``version_lock``).

    ``written``: version-relative path -> class ('generated', ...) of every record file the build wrote or replaced
    (payload needs no class). ``files_sha256``: sha256 of the new payload files the build hashed while writing (others
    are read). ``version_spec_path``: the version spec file of the specs root, whose integrity block (and subsets
    list, if ``subsets`` names a new one) is rewritten; VERSION.json then pins its new sha256. ``subsets``: entries
    for VERSION.json ``subsets`` ({name: {spec_sha256, lifecycle}}). Refuses if a listed payload file disappeared or
    changed size, or a record changed that the build did not name. Returns the append-log event.

    New payload must be the build's own: in ``files_sha256`` or allowed by ``payload_written`` (the paths,
    or a predicate, of what the build wrote or planned; a resumed build adopts its interrupted run's outputs this
    way). Anything else is refused, never adopted silently. A record row whose file is gone is refused unless it is
    named in ``removed`` (recorded in the event); rows of an absent optional folder are kept (``optional_part``). In a
    frozen version every new payload file must match its regeneration-oracle row (``oracle_mismatches``); in any other
    version every new payload file whose path is in the version's oracle must, so a regenerated file is never
    recorded with other bytes than the listed one; files outside the oracle are new
    payload. The check comes before any record is written.

    ``content_accepted``: path -> sha256 of listed payload files that a restore accepted by their content
    (``data.restore``): their row may change, to exactly that sha256, and to nothing else.
    """
    from . import specs as S

    vd = ref.version_dir
    vj = read_version_json(ref)
    if vj is None:
        raise BuildError(f"{ref.version_json}: missing (a version is created by the version builder)")
    prior_files = read_files(vd / FILES_FILE)
    prior_records = read_records(vd / RECORDS_FILE)
    classes = dict(written)
    classes.setdefault(FILES_FILE, "generated")
    restored = {p: sha256_file(vd / p) for p in (session.restore if session is not None else ())
                if os.path.lexists(vd / p)}
    vr = version_records(vd, prior_files=prior_files, prior_records=prior_records, classes=classes,
                         files_sha256={**restored, **(files_sha256 or {})})
    got_files = {r[0]: (r[1], r[2]) for r in vr.files_rows}
    lost = [p for p in prior_files if p not in got_files]
    accepted = dict(content_accepted or {})
    changed = [p for p in prior_files if p in got_files and got_files[p] != prior_files[p]
               and not (p in accepted and got_files[p][1] == accepted[p])]
    if lost or changed:
        raise BuildError(f"not additive: {len(lost)} listed payload file(s) gone {lost[:2]}, {len(changed)} changed "
                         f"{changed[:2]}")
    added_payload = sorted(set(got_files) - set(prior_files))
    own = set(files_sha256 or {})
    if callable(payload_written):
        allowed = lambda p: p in own or payload_written(p)  # noqa: E731
    else:
        pw = own | set(payload_written or ())
        allowed = pw.__contains__
    foreign = [p for p in added_payload if not allowed(p)]
    if foreign:
        raise BuildError(f"{len(foreign)} unlisted payload file(s) this build did not write or plan, e.g. "
                         f"{foreign[:2]}: never adopted silently (inspect them; a build that was interrupted is "
                         "resumed by re-running that build)")
    removed = sorted(set(removed))
    got_records = {r[0] for r in vr.records_rows}
    lost_records = sorted(p for p in prior_records if p not in got_records and p not in removed)
    if lost_records:
        raise BuildError(f"{len(lost_records)} record(s) listed in {RECORDS_FILE} are gone, e.g. {lost_records[:2]}: "
                         "a lost record is restored or explicitly removed, never dropped by the next build")
    check_regenerated(ref, added_payload, vj)
    if version_spec_path is not None:
        # the spec file as it is now (it may list subsets not built yet); checked before any record is written
        spec = S.parse_version(Path(version_spec_path).read_bytes(), where=str(version_spec_path))
        probs = S.additive_spec_problems(vj["spec"], spec)
        if probs:
            raise Refused(f"{version_spec_path}: " + "; ".join(probs))
    else:
        spec = json.loads(json.dumps(vj["spec"]))
    # files.sha256 first (it is a record of records.sha256), then records.sha256 from the tree
    replaced: dict[str, list] = {}
    old = replace_record(vd / FILES_FILE, vr.files_bytes)
    replaced[FILES_FILE] = [old, sha256_bytes(vr.files_bytes)]
    vr = version_records(vd, prior_files=prior_files, prior_records=prior_records, classes=classes,
                         files_sha256={**(files_sha256 or {}), **{p: h for p, (_s, h) in got_files.items()}})
    old = replace_record(vd / RECORDS_FILE, vr.records_bytes)
    replaced[RECORDS_FILE] = [old, sha256_bytes(vr.records_bytes)]
    for rel in sorted(written):
        if rel in prior_records:
            replaced.setdefault(rel, [prior_records[rel][1], sha256_file(vd / rel)])
    pins = integrity_pins(vr)
    # the new pins; every other integrity key (the regeneration oracle pin) comes from VERSION.json, never from the
    # spec file (a spec file without it must not drop it from the data)
    keep = S.fixed_integrity(vj["spec"])
    cur = spec.get("integrity") or {}
    merged = {k: (keep[k] if k in keep else cur[k]) for k in cur if k in S.INTEGRITY_PIN_KEYS or k in keep}
    merged.update({k: x for k, x in keep.items() if k not in merged})
    spec["integrity"] = {**merged, **pins}
    for name in (subsets or {}):
        if name not in spec["subsets"]:
            spec["subsets"].append(name)
    S.validate_version(spec)
    if version_spec_path is not None:
        data = dump_spec_like(version_spec_path, spec)
        if not S.same_spec(S.parse_version(data), spec):
            raise BuildError("the rewritten version spec does not parse back to the same spec")
        write_spec_file(version_spec_path, data)
        vj["spec_sha256"] = sha256_bytes(data)
    vj["spec"] = spec
    for name, entry in (subsets or {}).items():
        vj.setdefault("subsets", {})[name] = dict(entry)
    vj["kinds"] = kinds_summary(vr.files_rows)
    ev = {"date": utc_now()[:10], "utc": utc_now(), **dict(event), "added_payload": len(added_payload),
          "added_payload_bytes": sum(got_files[p][0] for p in added_payload),
          "records_written": sorted(written), "replaced": replaced, "integrity": pins,
          "spec_sha256": vj.get("spec_sha256")}
    if removed:
        ev["records_removed"] = removed
    if restored:
        ev["payload_restored"] = len(restored)       # listed files rewritten under their name, sha256 as listed
    if session is not None and session.resume:
        # the interrupted run's outputs are part of this event; at_start = the checks files when it began
        ev["resumed"] = {"started": session.journal.get("started"), "resumes": session.journal.get("resumes"),
                         "at_start": session.journal.get("at_start"), "leftovers_removed": len(session.removed)}
    if env is not None:
        ev["env"] = dict(env)
    vj.setdefault("append_log", []).append(ev)
    replace_record(ref.version_json, json_bytes(vj))
    return ev


# =====================================================================================================================
# union kind indexes
# =====================================================================================================================
def merge_union_index(ref: L.DatasetRef, rel: str, new_rows: "Any", *, key: str = "path",
                      csv: bool | None = None) -> list[str]:
    """Add rows to a union kind index (``<kind>/<name>.parquet``, version-relative paths, sorted by ``key``).

    Rows whose key is already listed must be equal (an existing row is never changed); the merged frame is sorted by
    ``key`` (stable) and replaces the index (and its .csv twin when one exists or ``csv`` is True). Returns the
    version-relative paths written.
    """
    import pandas as pd

    path = ref.version_dir / rel
    new = pd.DataFrame(new_rows)
    if key not in new.columns:
        raise BuildError(f"{rel}: new rows have no {key!r} column")
    for v in new[key]:
        L.check_relative_entry(v)
    if path.is_file():
        cur = pd.read_parquet(path)
        if list(cur.columns) != list(new.columns):
            if set(cur.columns) != set(new.columns):
                raise BuildError(f"{rel}: columns {list(new.columns)} differ from the index {list(cur.columns)}")
            new = new[list(cur.columns)]
        have = set(cur[key])
        dup = new[new[key].isin(have)]
        new = new[~new[key].isin(have)]
        if len(dup):
            old = cur.set_index(key).loc[list(dup[key])]
            a = dup.set_index(key)[old.columns]
            if not a.astype(str).equals(old.astype(str)):
                raise BuildError(f"{rel}: {len(dup)} row(s) already listed with other values")
        out = pd.concat([cur, new], ignore_index=True) if len(new) else cur
    else:
        out = new
    out = out.sort_values(key, kind="stable").reset_index(drop=True)
    written = []
    buf = io.BytesIO()
    out.to_parquet(buf, index=False)
    replace_record(path, buf.getvalue())
    written.append(rel)
    csv_path = path.with_suffix(".csv")
    if csv or (csv is None and csv_path.is_file()):
        replace_record(csv_path, out.to_csv(index=False).encode())
        written.append(Path(rel).with_suffix(".csv").as_posix())
    return written


# =====================================================================================================================
# stage CLIs (filter-ground, voxelize, make-samples, augment-*, check-data): the shared setup
# =====================================================================================================================
def default_log_dir(command: str) -> Path:
    """Default CLI log folder: REPO/logs/<command>/ (never under data/)."""
    return L.REPO / "logs" / command


def add_stage_args(p: "Any") -> "Any":
    """Arguments every writing stage CLI takes besides --config/--log-dir/--cpu-limit."""
    p.add_argument("--stands", default=None,
                   help="explicit stand list: comma-separated ids or @FILE (one id per line); default: the config's "
                        "'stands' or 'include_stands', else the version's stands table")
    p.add_argument("--allow-env-drift", action="store_true",
                   help="build although numpy/zlib/zarr/numcodecs/laspy/... differ from VERSION.json (recorded)")
    p.add_argument("--specs-root", default=None,
                   help="configs/datasets folder whose version spec gets the new integrity pins (default "
                        "$DL_LIDAR_LAI_SPECS_ROOT or REPO/configs/datasets)")
    return p


def refuse_out_in_data(out: str | os.PathLike, what: str = "--out") -> Path:
    """A QC/export output must lie outside every data root (a file in data/<v> would be an unlisted record)."""
    o = Path(os.path.abspath(out))
    for base in (*PROTECTED_DATA_ROOTS, os.fspath(L.data_root())):
        if _is_under(_real(o), _real(base)) or _is_under(os.fspath(o), base):
            raise Refused(f"{what} {o} lies under the data root {base}; write QC output elsewhere")
    return o


@dataclass
class StageTarget:
    """Where a stage CLI writes: the version (never a legacy root), its VERSION.json, the env record, the stands."""
    ref: L.DatasetRef
    vj: dict | None
    env: dict | None
    stands: list[str]
    scan_dirs: dict[str, str]          # stand -> scan run folder relative to the scan root (stands.csv scan_dir)
    specs_root: Path | None = None     # the specs root whose version spec gets the integrity pins (None: default)
    version_spec_path: Path | None = None   # that spec file, if it exists (it describes this version's data)


def _same_setting(a: Any, b: Any) -> bool:
    """A config value against the contract's, numbers compared by value (1 == 1.0), containers element-wise."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same_setting(x, y) for x, y in zip(a, b))
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return set(a) == set(b) and all(_same_setting(a[k], b[k]) for k in a)
    return a == b


def apply_contract(cfg: dict, vj: Mapping, *, stages: Sequence[str] = (), upstream: bool = False,
                   version_spec: Mapping | None = None) -> list[str]:
    """Take a stage's settings from the version contract: every key of ``contract.stages.<block>``
    (``specs.STAGE_KEYS``) that the config sets must equal the contract's value, a key it does not set is filled in
    from the contract (so no code default can differ); 'thinning' also fixes the seed. ``upstream``: mesh_root and
    scan_root must be the contract's (VERSION.json, or the current version spec, where a moved root is recorded); a
    config that does not set one gets the contract's (the version spec's if both name one).
    Mutates ``cfg``; returns the differences (a differing setting needs a new version)."""
    import copy

    from . import specs as S

    contract = (vj.get("spec") or {}).get("contract") or {}
    st = contract.get("stages") or {}
    probs = []
    for block in stages:
        want = st.get(block)
        if not isinstance(want, Mapping):
            probs.append(f"the version contract has no stage {block!r}")
            continue
        have = cfg.get(block)
        if have is None:
            have = cfg[block] = {}
        for k in S.STAGE_KEYS[block]:
            if k in have:
                if not _same_setting(have[k], want[k]):
                    probs.append(f"{block}.{k} = {have[k]!r}, the version contract pins {want[k]!r}")
            else:
                have[k] = copy.deepcopy(want[k])
    if "thinning" in stages:
        if "seed" in cfg and not _same_setting(cfg["seed"], st.get("seed")):
            probs.append(f"seed = {cfg['seed']!r}, the version contract pins {st.get('seed')!r}")
        cfg["seed"] = st.get("seed")
    if upstream:
        for k in ("mesh_root", "scan_root"):
            named = [c["upstream"][k] for c in ((version_spec or {}).get("contract"), contract)
                     if isinstance(c, Mapping) and isinstance(c.get("upstream"), Mapping) and c["upstream"].get(k)]
            ok = {os.path.normpath(str(v)) for v in named}
            got = cfg.get(k)
            if got is None and named:   # not set: the contract's root (the version spec's first: a moved root)
                cfg[k] = got = str(named[0])
            if got is None or os.path.normpath(str(got)) not in ok:
                probs.append(f"{k} = {got!r}, the version contract names {sorted(ok)}")
    return probs


def _stand_list(arg: str | None, cfg: Mapping, ref: L.DatasetRef,
                specs_root: str | os.PathLike | None = None) -> tuple[list[str], dict[str, str]]:
    from . import specs as S

    scan_dirs: dict[str, str] = {}
    table = S.specs_root(specs_root) / ref.version / S.STANDS_FILE
    data_table = ref.checks_dir / S.STANDS_FILE
    for t in (table, data_table):
        if t.is_file():
            scan_dirs = {r["stand_id"]: r["scan_dir"] for r in S.read_stands(t) if r.get("scan_dir")}
            break
    if arg:
        ids = (Path(arg[1:]).read_text().split() if arg.startswith("@") else [s for s in arg.split(",") if s])
    elif cfg.get("stands") or cfg.get("include_stands"):
        ids = list(cfg.get("stands") or cfg.get("include_stands"))
    elif scan_dirs:
        ids = sorted(scan_dirs)
    else:
        raise Refused("no explicit stand list: pass --stands, set 'stands' in the config, or give the version a "
                      "stands table (configs/datasets/<v>/stands.csv)")
    excl = set(cfg.get("exclude_stands") or ())
    ids = sorted(s for s in dict.fromkeys(ids) if s not in excl)
    if not ids:
        raise Refused("the stand list is empty")
    return ids, scan_dirs


def stage_target(cfg: dict, *, stands: str | None = None, allow_env_drift: bool = False,
                 smoke: bool | None = None, stages: Sequence[str] = (), upstream: bool = False,
                 specs_root: str | os.PathLike | None = None) -> StageTarget:
    """Resolve and guard the target of a writing stage CLI (see ``check_writer``; frozen versions are checked per
    output with ``check_writer(..., rels=...)``).

    The version must be initialized (VERSION.json and its checks files: ``version_init``), so every stage
    runs under the environment guard and keeps the version records; the config's ``stages`` blocks (and with
    ``upstream`` mesh_root/scan_root) are taken from the version contract (``apply_contract``: a differing value is
    refused); the version spec of ``specs_root`` (if it exists) must describe this data (same integrity as
    VERSION.json, and no difference beyond the additive ones, ``spec_disagreement``), so the stage can update both."""
    from . import specs as S

    ref = ref_for_writer(cfg, smoke=smoke)
    check_writer(ref, smoke=smoke, frozen_ok=True)
    vj = read_version_json(ref)
    if vj is None or not (ref.version_dir / FILES_FILE).is_file():
        raise Refused(f"{ref.version_json}: missing (or no {FILES_FILE}): a stage writes only into an initialised "
                      f"version (dl-lidar-lai-subset version-init --version {ref.version}), so it runs under the "
                      "environment guard and keeps the version records")
    spec_path = S.version_spec_path(ref.version, specs_root)
    vspec = None
    if spec_path.is_file():
        check_specs_root(spec_path, smoke=smoke)
        vspec = S.parse_version(spec_path.read_bytes(), where=str(spec_path))
        why = spec_disagreement(ref, vj, vspec, spec_path)   # before any write
        if why:
            raise Refused(f"{why}; nothing was written")
        if vspec.get("integrity") != (vj.get("spec") or {}).get("integrity") and read_journal(ref) is None:
            raise Refused(f"{spec_path}: integrity differs from {ref.version_json} (the spec file is behind or ahead "
                          "of the data, or describes another copy; pass the matching --specs-root)")
    probs = apply_contract(cfg, vj, stages=stages, upstream=upstream, version_spec=vspec)
    if probs:
        raise Refused(f"the config differs from the contract of {ref.version} ({'; '.join(probs[:4])}): a different "
                      "stage setting is a new version, never added to this one")
    env = check_env(vj, allow_drift=allow_env_drift)
    ids, scan_dirs = _stand_list(stands, cfg, ref, specs_root)
    return StageTarget(ref, vj, env, ids, scan_dirs, Path(specs_root) if specs_root else None,
                       spec_path if vspec is not None else None)


def stage_session(t: StageTarget, stage: str, *, restores: Callable[[str], bool] | None = None):
    """The build session of a stage CLI (``build_session``; key: the stage and the version). ``restores``: the
    listed payload the stage would rewrite under its own name (its outputs), so a lost one can be regenerated."""
    return build_session(t.ref, f"{stage} {t.ref.version}", cmd=" ".join(sys.argv), restores=restores)


def unlisted_records(ref: L.DatasetRef) -> list[str]:
    """Records in the tree that checks/records.sha256 does not list."""
    prior = read_records(ref.version_dir / RECORDS_FILE)
    return sorted(rel for rel, (cat, _s) in scan_version(ref.version_dir).items() if cat == "records" and rel not in prior)


def finish_stage(t: StageTarget, *, written: Mapping[str, str], event: Mapping[str, Any],
                 payload: Iterable[str] | Callable[[str], bool] | None = None,
                 scope: Callable[[str], bool] | None = None, session: BuildSession | None = None) -> dict | None:
    """After a stage wrote into the version: the version records (``additive_update``), and the version spec of the
    specs root when it exists (``StageTarget.version_spec_path``).

    ``payload``: the payload the stage wrote or would write (paths or a predicate; nothing else may appear).
    ``scope``: on a resumed session, the records of the interrupted run inside the stage's folders (a predicate on
    the version-relative path) are adopted as 'generated' records of this run."""
    vd = t.ref.version_dir
    if t.vj is None or not (vd / FILES_FILE).is_file():
        return None
    written = dict(written)
    if session is not None and session.resume and scope is not None:
        for rel in unlisted_records(t.ref):
            if scope(rel):
                written.setdefault(rel, "generated")
    return additive_update(t.ref, written=written, event=event, env=t.env, version_spec_path=t.version_spec_path,
                           payload_written=payload if payload is not None else scope, session=session)


def merge_json_list(ref: L.DatasetRef, rel: str, new: Sequence[Mapping], *, key: str) -> str:
    """A JSON list record (ground_filter_stats.json, paired_stands.json) as a union by ``key``: existing entries are
    kept, new keys added, sorted by key, the file replaced by a new inode."""
    p = ref.version_dir / rel
    cur = json.loads(p.read_text()) if p.is_file() else []
    have = {str(e[key]) for e in cur}
    out = list(cur) + [dict(e) for e in new if str(e[key]) not in have]
    out.sort(key=lambda e: str(e[key]))
    replace_record(p, json.dumps(out, indent=2).encode())
    return rel


def stand_originals(ref: L.DatasetRef, stands: Sequence[str]) -> dict[str, list[Path]]:
    """{stand: [absolute npz]} of the original samples of each stand, from the union samples index (explicit lists:
    a stage never globs a shared stand folder). A stand without rows is an error."""
    import pandas as pd

    p = ref.version_dir / "samples" / "samples_index.parquet"
    if not p.is_file():
        raise BuildError(f"{p} missing: run make-samples first")
    ix = pd.read_parquet(p, columns=["stand_id", "path"])
    out: dict[str, list[Path]] = {}
    for s in stands:
        rels = sorted(ix.loc[ix["stand_id"] == s, "path"].astype(str))
        if not rels:
            raise BuildError(f"stand {s}: no rows in {p}")
        out[s] = [ref.resolve(r, legacy=False) for r in rels]
    return out


def run_augment_stage(cfg: Mapping, t: StageTarget, *, kind: str, block: str, fn: Callable, params: Mapping,
                      outputs_of: Callable[[Path], list[str]], num_workers: Any, desc: str, log_dir: Path) -> int:
    """The shared body of augment-thin and augment-rotate on the layout: explicit input lists, outputs into
    data/<v>/<kind>/<stand>/ (no-clobber), the union index <kind>/<kind>_index.parquet merged by relative path, the
    version records updated. ``fn(task)`` is the per-stand worker; ``outputs_of(npz)`` the output names of one
    input (for the frozen-version oracle check)."""
    from ..cli._pool import resolve_num_workers, run_per_stand
    import pandas as pd

    ref = t.ref
    out_root = ref.kind_dir(kind)
    origs = stand_originals(ref, t.stands)
    outputs = {f"{kind}/{s}/{n}" for s, fs in origs.items() for f in fs for n in outputs_of(f)}
    check_writer(ref, rels=sorted(outputs))
    tasks = [{"task_id": s, "in_dir": str(ref.kind_dir("samples") / s), "out_dir": str(out_root / s),
              "files": [str(f) for f in fs], **params} for s, fs in origs.items()]
    nw = resolve_num_workers(num_workers, len(tasks))
    _log_info(f"{desc}: {len(tasks)} stands with {nw} worker process(es)")
    with stage_session(t, f"augment-{block}", restores=outputs.__contains__) as sess:
        results, failures = run_per_stand(fn, tasks, num_workers=nw, desc=desc,
                                          label_for=lambda x: x["task_id"])
        oracle = regeneration_oracle(ref, t.vj)
        if oracle:                       # regenerated oracle files match their oracle row before any record
            listed = read_files(ref.version_dir / FILES_FILE)
            check_regenerated(ref, [o for o in outputs if o in oracle and o not in listed
                                    and (ref.version_dir / o).is_file()], t.vj)
        recs = [dict(r, path=ref.relativize(r["path"])) for lst in results for r in lst]
        written: dict[str, str] = {}
        if recs:
            for rel in merge_union_index(ref, f"{kind}/{kind}_index.parquet", pd.DataFrame(recs), key="path"):
                written[rel] = "generated"
        finish_stage(t, written=written, event={"event": block, "by": f"dl-lidar-lai-augment-{block}",
                                                "stands": sorted(origs)}, payload=outputs, session=sess)
    if failures:
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "failures.json").write_text(json.dumps([{"stand_id": s, "error": e} for s, e in failures],
                                                          indent=2))
        return 1
    return 0


# =====================================================================================================================
# a new version
# =====================================================================================================================
INIT_EVENT = "version initialised"
INITIALIZED_LIFECYCLE = "built"


def version_init(ref: L.DatasetRef, *, specs_root: str | os.PathLike | None = None,
                 allow_env_drift: bool = False) -> dict:
    """Initialize a new version data/<V>/ from its draft spec (``dl-lidar-lai-subset version-init``), before any stage.

    Needs ``<specs-root>/<V>.yaml`` (lifecycle draft, no integrity, no subsets yet: the contract with upstream pins,
    stage settings and env pins) and ``<specs-root>/<V>/stands.csv`` (its sha256 and row count as the spec pins).
    data/<V>/ must be absent or empty. Writes, under the version lock: checks/stands.csv, an empty
    checks/files.sha256, checks/records.sha256 (both rows), then the version spec with its integrity pins and
    lifecycle 'built' (the 'lifecycle:' line changes, the integrity block is added), and last VERSION.json (the spec,
    contract_sha256, the append log's 'version initialised' event with the previous lifecycle 'draft', the new
    lifecycle 'built' and the environment record). Both copies are then checked as every writer checks them
    (``spec_disagreement``, equal integrity pins). From then on every stage CLI and subset build keeps the version
    records (``stage_target``, ``additive_update``). A draft is thus a version spec that is not initialized yet. If
    it is interrupted before VERSION.json, data/<V>/ holds no payload: remove it, remove the spec's integrity block
    (if written) and set its lifecycle back to 'draft', then run it again."""
    from . import specs as S

    check_writer(ref)
    sp = S.version_spec_path(ref.version, specs_root)
    check_specs_root(sp)
    spec = S.parse_version(sp.read_bytes(), where=str(sp))
    if spec["version"] != ref.version:
        raise Refused(f"{sp}: names version {spec['version']!r}")
    if spec["lifecycle"] != "draft" or "integrity" in spec or spec["subsets"]:
        hint = ""
        if not ref.version_json.exists() and not spec["subsets"] \
                and ("integrity" in spec or spec["lifecycle"] == INITIALIZED_LIFECYCLE):
            hint = (f"; {ref.version_json} is missing: pass the data root that holds this version (--root), or "
                    "recover by hand a version-init that stopped before writing it (docs/DATA.md §5.2)")
        raise Refused(f"{sp}: version-init starts a NEW version (lifecycle draft, no integrity, no subsets yet); got "
                      f"lifecycle {spec['lifecycle']!r}, integrity {'present' if 'integrity' in spec else 'absent'}, "
                      f"subsets {spec['subsets']}" + hint)
    stands_path = S.specs_root(specs_root) / ref.version / S.STANDS_FILE
    sb = stands_path.read_bytes()
    rows = S.read_stands(sb)
    if sha256_bytes(sb) != spec["stands"]["sha256"] or len(rows) != spec["stands"]["n"]:
        raise Refused(f"{stands_path}: sha256/rows ({sha256_bytes(sb)[:12]}, {len(rows)}) differ from the spec's "
                      f"stands pin ({spec['stands']['sha256'][:12]}, {spec['stands']['n']})")
    vd = ref.version_dir
    if vd.exists() and any(vd.iterdir()):
        raise Refused(f"{vd} exists and is not empty (version-init makes a new version; adding to an existing one is "
                      "an additive build)")
    env = check_env({"spec": spec}, allow_drift=allow_env_drift)
    make_dirs(vd)
    with version_lock(ref):
        publish_bytes(vd / "checks" / S.STANDS_FILE, sb)
        replace_record(vd / FILES_FILE, files_sha256_bytes([]))
        vr = version_records(vd, prior_records={},
                             classes={f"checks/{S.STANDS_FILE}": "generated", FILES_FILE: "generated"})
        replace_record(vd / RECORDS_FILE, vr.records_bytes)
        pins = integrity_pins(vr)
        previous = spec["lifecycle"]
        spec["lifecycle"] = INITIALIZED_LIFECYCLE          # key order kept: the 'lifecycle:' line changes in place
        spec["integrity"] = pins
        S.validate_version(spec)
        data = dump_spec_like(sp, spec)
        if not S.same_spec(S.parse_version(data), spec):
            raise BuildError("the rewritten version spec does not parse back to the same spec")
        write_spec_file(sp, data)
        ev = {"date": utc_now()[:10], "utc": utc_now(), "event": INIT_EVENT,
              "by": "dl-lidar-lai-subset version-init", "previous_lifecycle": previous,
              "lifecycle": INITIALIZED_LIFECYCLE, "stands": len(rows), "integrity": pins,
              "spec_sha256": sha256_bytes(data), "env": env}
        vj = {"version": ref.version, "spec_file": f"configs/datasets/{ref.version}.yaml",
              "spec_sha256": sha256_bytes(data), "contract_sha256": S.contract_sha256(spec), "spec": spec,
              "subsets": {}, "kinds": kinds_summary(vr.files_rows), "append_log": [ev]}
        replace_record(ref.version_json, json_bytes(vj))
        # both copies as every writer checks them before its first write
        vj = read_version_json(ref) or {}
        raw = sp.read_bytes()
        written = S.parse_version(raw, where=str(sp))
        if spec_disagreement(ref, vj, written, sp) is not None or vj.get("spec_sha256") != sha256_bytes(raw) \
                or written.get("integrity") != (vj.get("spec") or {}).get("integrity") \
                or written["lifecycle"] != INITIALIZED_LIFECYCLE:
            raise BuildError(f"{ref.version}: VERSION.json and {sp} disagree after version-init; inspect both")
    return ev


# =====================================================================================================================
# unfreeze a version
# =====================================================================================================================
UNFREEZE_EVENT = "version unfrozen"
UNFROZEN_LIFECYCLE = "built"


def _spec_without_lifecycle_line(raw: bytes, new: bytes, old_life: str, new_life: str) -> bool:
    """True if the new spec file is the old one with only its 'lifecycle:' line changed."""
    a, b = f"\nlifecycle: {old_life}\n".encode(), f"\nlifecycle: {new_life}\n".encode()
    return raw.count(a) == 1 and raw.replace(a, b) == new


def _unfreeze_plan(ref: L.DatasetRef, spec_path: Path, reason: str | None) -> dict:
    """What ``version_unfreeze`` writes (read-only). ``state``: 'apply' (both copies frozen), 'finish' (an apply that
    stopped after VERSION.json: it records the unfreeze event, the spec file is still frozen and otherwise equal; no
    journal is needed to finish it) or 'done' (both built after an unfreeze). Raises ``Refused`` if the version cannot
    be unfrozen: not frozen, or the spec file does not describe the recorded data (``specs.same_spec``, integrity
    included), or a subset that is not frozen. Whether the apply may run now is ``unfreeze_problems``."""
    from . import specs as S

    vj = read_version_json(ref)
    if vj is None:
        raise BuildError(f"{ref.version_json}: missing (no version to unfreeze)")
    if not spec_path.is_file():
        raise BuildError(f"{spec_path}: no such spec (pass the specs root of this data with --specs-root)")
    raw = spec_path.read_bytes()
    spec = S.parse_version(raw, where=str(spec_path))
    if spec["version"] != ref.version:
        raise Refused(f"{spec_path}: names version {spec['version']!r}")
    rec = json.loads(json.dumps(vj.get("spec") or {}))
    life_rec, life_file = rec.get("lifecycle"), spec["lifecycle"]
    events = [e for e in vj.get("append_log") or [] if e.get("event") == UNFREEZE_EVENT]
    if life_rec == life_file == "frozen":
        state, previous = "apply", "frozen"
    elif events and life_rec == UNFROZEN_LIFECYCLE and life_file in ("frozen", UNFROZEN_LIFECYCLE):
        state = "finish" if life_file == "frozen" else "done"
        previous = events[-1].get("previous_lifecycle")
    else:
        raise Refused(f"{ref.version}: lifecycle {life_rec!r} in {ref.version_json}, {life_file!r} in {spec_path}: "
                      "only a frozen version is unfrozen (nothing was written)")
    if not S.same_spec(dict(rec, lifecycle=life_file), spec) or rec.get("integrity") != spec.get("integrity"):
        raise Refused(f"{spec_path}: differs from {ref.version_json} beyond location fields, notes and comments (or in "
                      "its integrity pins): the spec file must describe this data (pass the matching --specs-root); "
                      "nothing was written")
    kept = {}
    for name in spec["subsets"]:
        life = S.load_subset(ref.version, name, spec_path.parent, resolve=False)["lifecycle"]
        recorded = ((vj.get("subsets") or {}).get(name) or {}).get("lifecycle")
        if state == "apply" and (life != "frozen" or recorded != "frozen"):
            raise Refused(f"{ref.version}/{name}: lifecycle {life!r} (spec) / {recorded!r} (VERSION.json); a frozen "
                          "version holds frozen subsets only")
        kept[name] = life
    new_spec = dict(spec, lifecycle=UNFROZEN_LIFECYCLE)           # key order kept
    S.validate_version(new_spec)
    data = dump_spec_like(spec_path, new_spec)
    if not S.same_spec(S.parse_version(data), new_spec):
        raise BuildError("the rewritten version spec does not parse back to the same spec")
    new_vj = json.loads(json.dumps(vj))
    utc = utc_now()
    ev = {"date": utc[:10], "utc": utc, "event": UNFREEZE_EVENT, "by": "dl-lidar-lai-subset version-unfreeze",
          "user": _user(), "reason": reason, "previous_lifecycle": "frozen", "lifecycle": UNFROZEN_LIFECYCLE,
          "previous_spec_sha256": vj.get("spec_sha256"), "spec_sha256": sha256_bytes(data),
          "subsets_kept_frozen": sorted(n for n, life in kept.items() if life == "frozen"),
          "integrity": {k: (rec.get("integrity") or {}).get(k) for k in ("files_sha256", "files_n", "records_sha256",
                                                                          "records_n")},
          "rule": ("new subsets and new payload may be added; an existing file is never rewritten; the frozen subsets "
                   "stay frozen; a file of the regeneration oracle is recorded only if it matches its oracle row")}
    if state == "apply":
        new_vj["spec"]["lifecycle"] = UNFROZEN_LIFECYCLE
        new_vj["spec_sha256"] = sha256_bytes(data)
        if new_vj.get("contract_sha256") != S.contract_sha256(new_vj["spec"]):
            raise Refused(f"{ref.version_json}: contract_sha256 does not match its spec's contract; inspect it")
        new_vj.setdefault("append_log", []).append(ev)
    elif state == "finish" and sha256_bytes(data) != vj.get("spec_sha256"):
        raise Refused(f"{ref.version_json} records spec sha256 {str(vj.get('spec_sha256'))[:12]} for the unfrozen "
                      f"spec, {spec_path} would get {sha256_bytes(data)[:12]}; inspect both")
    return {"state": state, "version": ref.version, "spec_path": spec_path, "spec_bytes": data, "spec_old": raw,
            "version_json": new_vj, "event": ev if state == "apply" else None, "subsets": kept,
            "previous": previous, "now": {"VERSION.json": life_rec, "spec": life_file},
            "lifecycle_line_only": _spec_without_lifecycle_line(raw, data, life_file, UNFROZEN_LIFECYCLE)
            if state != "done" else True}


def _user() -> str:
    import getpass

    try:
        return getpass.getuser()
    except Exception:  # noqa: BLE001 - no login name (a container): recorded as unknown
        return "unknown"


def _replaceable(p: Path, what: str) -> str | None:
    """Why ``replace_record`` could not replace ``p`` (a regular file with one name in a writable folder), or
    None."""
    try:
        st = os.lstat(p)
    except FileNotFoundError:
        return f"{p}: missing ({what})"
    if not stat.S_ISREG(st.st_mode):
        return f"{p}: not a regular file ({what})"
    if st.st_nlink > 1:
        return f"{p}: has {st.st_nlink} names ({what} is replaced by a new inode; a hard-linked file is refused)"
    if not os.access(p.parent, os.W_OK | os.X_OK):
        mode = oct(stat.S_IMODE(os.stat(p.parent).st_mode))
        return f"{p.parent}: not writable (mode {mode}; {what} is replaced by a new inode there)"
    return None


def unfreeze_problems(ref: L.DatasetRef, spec_path: Path, plan: Mapping | None = None, *,
                      smoke: bool | None = None) -> list[str]:
    """Why ``version_unfreeze(..., apply=True)`` is refused now (read-only; empty = it runs), checked before its first
    write: the writer guards (legacy root, smoke/test runs on a real root), the specs in git from
    a test, a sealed version folder, both targets (VERSION.json and the spec file: a regular file with one name in a
    writable folder; the version lock), a rewrite that would change more than the
    spec's lifecycle line, and the build-session preflight (a journal of another build, leftovers of a killed
    builder, version records that do not match the tree)."""
    out: list[str] = []
    for check in (lambda: check_writer(ref, smoke=smoke, frozen_ok=True),
                  lambda: check_specs_root(spec_path, smoke=smoke)):
        try:
            check()
        except Refused as e:
            out.append(str(e))
    vd = ref.version_dir
    if vd.is_dir() and not os.access(vd, os.W_OK | os.X_OK):
        out.append(f"{vd} is sealed (mode {oct(stat.S_IMODE(os.stat(vd).st_mode))}): the version lock and "
                   "VERSION.json need owner write")
    elif vd.is_dir():
        why = _replaceable(ref.version_json, "VERSION.json")
        if why:
            out.append(why)
        if ref.lock_file.exists() and not os.access(ref.lock_file, os.R_OK | os.W_OK):
            out.append(f"{ref.lock_file}: the version lock cannot be opened for writing")
    if plan is None or plan.get("state") != "done":
        why = _replaceable(spec_path, "the version spec")
        if why:
            out.append(why)
    if plan is not None and plan.get("state") in ("apply", "finish") and not plan.get("lifecycle_line_only"):
        out.append(f"{spec_path}: rewriting it would change more than its 'lifecycle:' line (a comment or formatting "
                   "outside the header comment would be lost); move such comments into the header or remove them, "
                   "then run again")
    if vd.is_dir():
        j = read_journal(ref)
        if j is not None and j.get("key") != f"version-unfreeze {ref.version}":
            out.append(f"{journal_path(ref)}: the build {j.get('key')!r} did not finish")
        left = find_leftovers(vd)
        if left:
            out.append(f"{len(left)} leftover(s) of a killed builder, e.g. {left[0].rel}")
        if j is None:
            out += [f"version records: {p}" for p in verify_version_records(ref)[:4]]
    return out


def unfreeze_blockers(ref: L.DatasetRef, spec_path: Path, *, smoke: bool | None = None) -> list[str]:
    """``unfreeze_problems`` with the plan (the dry run's list)."""
    return unfreeze_problems(ref, spec_path, _unfreeze_plan(ref, spec_path, None), smoke=smoke)


def version_unfreeze(ref: L.DatasetRef, *, specs_root: str | os.PathLike | None = None, reason: str | None = None,
                     apply: bool = False) -> dict:
    """Move a frozen version to lifecycle 'built' (``dl-lidar-lai-subset version-unfreeze``): afterwards new subsets
    and new payload may be added to it, additively; an existing file is never rewritten.

    It rewrites exactly two files, never payload and never the checks files (so the integrity pins stay as they
    are): VERSION.json (``spec.lifecycle``, ``spec_sha256``, an append-log event with who, when, why and the previous
    lifecycle) first, then ``<specs-root>/<V>.yaml`` (only its ``lifecycle:`` line changes, else the apply is
    refused; ``same_spec`` holds between the two). The frozen subsets stay frozen (a built version may hold frozen
    subsets): their lists keep the regeneration oracle's entries, which may stay absent; a new subset never lists one
    that is absent (``dl-lidar-lai-subset build`` refuses it, naming the stage that regenerates it).

    Without ``apply`` (the default) it only reports what it would write and what would refuse the apply now
    (``unfreeze_problems``): nothing is written. With ``apply`` (``reason`` required) every one of those
    preconditions is checked before the first write, then it runs under a build session (the version lock, the
    preflight, the journal) like every writer. An apply that stopped after VERSION.json ('finish': VERSION.json built
    with the unfreeze event, the spec file still frozen) is finished by running it again, with or without a journal;
    until then every writer refuses the version (``spec_disagreement``). A version unfrozen already ('done') is
    reported without taking the lock."""
    from . import specs as S

    sp = S.version_spec_path(ref.version, specs_root)
    if not apply:
        plan = _unfreeze_plan(ref, sp, reason)
        return {"action": "dry-run", **_unfreeze_summary(plan), "blockers": unfreeze_problems(ref, sp, plan)}
    if not (reason or "").strip():
        raise BuildError("version-unfreeze --apply needs --reason TEXT (it goes into the append log)")
    check_writer(ref, frozen_ok=True)          # every guard but the frozen one, which this command lifts
    check_specs_root(sp)
    plan = _unfreeze_plan(ref, sp, reason)     # a version that cannot be unfrozen is refused before the lock
    if plan["state"] == "done":
        return {"action": "unchanged", **_unfreeze_summary(plan)}
    probs = unfreeze_problems(ref, sp, plan)
    if probs:
        raise Refused("version-unfreeze: " + "; ".join(probs) + "; nothing was written")
    with build_session(ref, f"version-unfreeze {ref.version}", cmd=" ".join(sys.argv)):
        plan = _unfreeze_plan(ref, sp, reason)  # again, under the lock
        if plan["state"] == "done":
            return {"action": "unchanged", **_unfreeze_summary(plan)}
        probs = unfreeze_problems(ref, sp, plan)
        if probs:
            raise Refused("version-unfreeze: " + "; ".join(probs) + "; nothing was written")
        if plan["state"] == "apply":
            replace_record(ref.version_json, json_bytes(plan["version_json"]))   # the data record (append log) first
        write_spec_file(sp, plan["spec_bytes"])                                   # then the spec in git
        vj = read_version_json(ref) or {}
        spec = S.parse_version(sp.read_bytes(), where=str(sp))
        if not (S.same_spec(vj.get("spec") or {}, spec) and vj.get("spec_sha256") == sha256_bytes(sp.read_bytes())
                and spec["lifecycle"] == UNFROZEN_LIFECYCLE):
            raise BuildError(f"{ref.version}: VERSION.json and {sp} disagree after the unfreeze; inspect both")
    _log_info(f"{ref.version}: unfrozen (lifecycle {plan['previous']} -> {UNFROZEN_LIFECYCLE}); {sp} and "
              f"{ref.version_json} rewritten, no payload touched")
    return {"action": "unfrozen" if plan["state"] == "apply" else "finished", **_unfreeze_summary(plan)}


def _unfreeze_summary(plan: Mapping) -> dict:
    sp = Path(plan["spec_path"])
    return {"version": plan["version"], "state": plan["state"],
            "lifecycle": {"from": plan["previous"], "to": UNFROZEN_LIFECYCLE, "now": dict(plan["now"])},
            "writes": ([] if plan["state"] == "done" else
                       ([{"path": "VERSION.json", "what": "spec.lifecycle, spec_sha256, append_log event "
                                                         f"{UNFREEZE_EVENT!r}"}] if plan["state"] == "apply" else [])
                       + [{"path": os.fspath(sp), "sha256_now": sha256_bytes(plan["spec_old"]),
                           "sha256_new": sha256_bytes(plan["spec_bytes"]),
                           "lifecycle_line_only": plan["lifecycle_line_only"]}]),
            "event": plan["event"], "subsets": dict(plan["subsets"]), "payload_written": 0}


def spec_disagreement(ref: L.DatasetRef, vj: Mapping | None, vspec: Mapping,
                      spec_path: str | os.PathLike) -> str | None:
    """Why the version spec file and VERSION.json's spec disagree beyond what a build changes additively (location
    fields, notes, comments, appended subset names, integrity pins), with what to do; None if they agree. Every
    writer that reads the spec file checks it before its first write: a half-finished
    ``version-unfreeze`` (VERSION.json built, the spec file frozen) is refused until it is finished. A lifecycle that
    differs is named with both values; VERSION.json holds the one that version-init or version-unfreeze set."""
    from . import specs as S

    rec = (vj or {}).get("spec") or {}
    probs = S.additive_spec_problems(rec, vspec)
    if not probs:
        return None
    a, b = rec.get("lifecycle"), vspec.get("lifecycle")
    hint = ""
    if a != b:
        hint = f"; lifecycle {a!r} in {ref.version_json}, {b!r} in {spec_path}"
        if (a, b) == (UNFROZEN_LIFECYCLE, "frozen") and \
                any(e.get("event") == UNFREEZE_EVENT for e in (vj or {}).get("append_log") or []):
            hint += (": an unfreeze stopped half way; finish it with dl-lidar-lai-subset version-unfreeze --version "
                     f"{ref.version} --apply --reason TEXT")
        elif a in S.LIFECYCLES:
            hint += f": set the spec file's lifecycle line to {a!r}, as VERSION.json records it"
    return f"{spec_path}: " + "; ".join(probs) + hint


def _log_info(msg: str) -> None:
    from ..utils.logging_utils import get_logger

    get_logger(__name__).info("%s", msg)
