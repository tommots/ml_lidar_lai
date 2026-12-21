"""Restore the ECOSENSE sample folders from the LiDAR cubes: the files a folder's ``files.sha256`` lists and the
folder lacks.

    ml-lidar-lai-ecosense-restore --config configs/ecosense.yaml [--dry-run | --apply | --record | --record-content]
                                  [--folders uncut,cut] [--workers N] [--check-present N|all] [--sample-seed S]
                                  [--exact] [--tmp-dir DIR] [--report FILE]

The two sample folders of a configuration (docs/WORKFLOW.md §13.2, §13.3) hold the same file names:

    uncut  <output_root>/<samples folder>/        samples/<LT>_<DATE>__c<ix>_<iy>.npz, cubes/<LT>_<DATE>.npz
    cut    <output_root>/<samples folder>_<cut>/  the ground-cut copies of the same files

Each folder carries four records, written once from a complete folder (the first three by ``--record``, the
content record by ``--record-content``):

    files.sha256    the payload (every file below samples/ and cubes/), in the format of the synthetic data's
                    checks/files.sha256 (path, size, sha256; docs/DATA.md §4.1): what a restore regenerates
    records.sha256  every other file of the folder (the indexes, env.json): checked, never written
    env.json        the versions of the environment that wrote the payload (the npz bytes depend on numpy and zlib)
    content.jsonl.gz  the content fingerprint of every payload file (``data.content``): the check of a
                    regenerated file whose bytes differ, e.g. on another operating system

A restore regenerates cube by cube with the stage functions themselves: ``make_samples_for_cube`` writes the
uncut files of the cube into a temporary folder, and ``cut_one_npz`` with the configured cutters (the gridded DTM
cut for samples, the per-point rule for cubes) writes the cut files from them. A cut file whose uncut input is
present is cut from that file without reading the cube. With ``--folders cut`` the uncut files are computed in the
temporary folder only, so a copy can hold the cut samples without the uncut ones.

Acceptance: a regenerated file is published if its bytes have the listed size and sha256 (level ``bytes``), or,
when they differ and the folder has a content record, if its arrays match the file's fingerprint (level
``content``: the same arrays; ``equivalent``: the same structure and integers, floats within the last bits; see
``data.content``). ``--exact`` accepts only ``bytes``. Anything else stops that cube and nothing is published
under that name. The result counts the files per level.

Contract:
* no-clobber publish with the mode of a new file of the folder; never overwrites, deletes or touches a present
  file, and never writes a record;
* one restore at a time per output root (``.ecosense-restore.lock``); an interrupted restore resumes when it is
  run again (finished files are present, the rest is missing);
* the cubes are read through ``ecosense.cubes_root`` and ``ecosense.cube_filename_template``, so LAZ and LAS cubes
  serve alike (lossless LAZ gives the same samples).

``--check-present N|all`` (read-only, no lock): regenerate N random present files per folder (or all of them) from
the cubes and check them as a restore does.
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import random
import shutil
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from ..data import build as B
from ..data import content as C
from ..utils.logging_utils import get_logger
from .ecosense import (
    CubeFile,
    EcoSampleSpec,
    LTCoord,
    cube_template,
    discover_cubes,
    load_lt_coordinates,
    samples_subdir_from_cfg,
    spec_kwargs_from_cfg,
)
from .ground_cut import cut_one_npz, cut_subdir_name_from_cfg

_log = get_logger(__name__)

FOLDERS = ("uncut", "cut")
PAYLOAD_DIRS = ("samples", "cubes")
FILES_NAME = "files.sha256"
RECORDS_NAME = "records.sha256"
ENV_NAME = "env.json"
LOCK_NAME = ".ecosense-restore.lock"
CONTENT_NAME = C.CONTENT_NAME


class RestoreError(B.BuildError):
    """A file that cannot be restored, or a regenerated file that matches neither its bytes nor its content."""


# --------------------------------------------------------------------------- #
# Folders and records                                                         #
# --------------------------------------------------------------------------- #
def folder_paths(cfg: Mapping) -> dict[str, Path]:
    """The uncut and the cut sample folder of a configuration."""
    out_root = Path(cfg["output_root"])
    base = samples_subdir_from_cfg(dict(cfg))
    return {"uncut": out_root / base, "cut": out_root / cut_subdir_name_from_cfg(base, dict(cfg))}


def cube_id(rel: str) -> str:
    """``<LT>_<DATE>`` of a payload path ``samples/<LT>_<DATE>__c<ix>_<iy>.npz`` or ``cubes/<LT>_<DATE>.npz``."""
    parts = rel.split("/")
    if len(parts) != 2 or parts[0] not in PAYLOAD_DIRS or not parts[1].endswith(".npz"):
        raise RestoreError(f"{rel}: not a payload file samples/<name>.npz or cubes/<name>.npz")
    return parts[1][:-4].split("__", 1)[0]


def _is_temp(name: str) -> bool:
    return name.startswith(".") and ".tmp." in name


def scan_payload(folder: Path) -> list[str]:
    """Folder-relative paths of the payload files present (temp files of an interrupted publish excluded)."""
    out: list[str] = []
    for d in PAYLOAD_DIRS:
        p = folder / d
        if p.is_dir():
            out += [f"{d}/{n}" for n in os.listdir(p) if n.endswith(".npz") and not _is_temp(n)]
    return sorted(out)


def scan_records(folder: Path) -> list[str]:
    """The record files of a folder: every regular file directly in it except the lists, the content record and
    the lock."""
    skip = {FILES_NAME, RECORDS_NAME, LOCK_NAME, CONTENT_NAME}
    return sorted(n for n in os.listdir(folder)
                  if (folder / n).is_file() and n not in skip and not _is_temp(n))


def _hash_one(path: Path) -> tuple[int, str]:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return path.stat().st_size, h.hexdigest()


def _hash_many(folder: Path, rels: Sequence[str], workers: int) -> dict[str, tuple[int, str]]:
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        res = list(ex.map(lambda r: _hash_one(folder / r), rels))
    return dict(zip(rels, res))


def _tsv(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> bytes:
    return ("\t".join(header) + "\n" + "".join("\t".join(str(c) for c in r) + "\n" for r in rows)).encode()


def record(cfg: Mapping, folders: Sequence[str] = FOLDERS, *, workers: int = 8) -> dict:
    """Write ``env.json``, ``files.sha256`` and ``records.sha256`` of each folder from its present files. Refuses a
    folder that has any of them already (a record is written once)."""
    paths = folder_paths(cfg)
    out: dict[str, Any] = {}
    for key in folders:
        f = paths[key]
        if not f.is_dir():
            raise B.Refused(f"{f}: no such folder; build it with the stage commands first")
        have = [n for n in (FILES_NAME, RECORDS_NAME, ENV_NAME) if os.path.lexists(f / n)]
        if have:
            raise B.Refused(f"{f}: {', '.join(have)} exist; a record is written once")
    for key in folders:
        f = paths[key]
        payload = scan_payload(f)
        if not payload:
            raise B.Refused(f"{f}: no payload files below {' or '.join(PAYLOAD_DIRS)}/")
        listed = _hash_many(f, payload, workers)
        B.publish_bytes(f / ENV_NAME, (json.dumps({"written_by": "ml-lidar-lai-ecosense-restore --record",
                                                   "env": B.running_env()}, indent=1) + "\n").encode())
        B.publish_bytes(f / FILES_NAME, _tsv(B.FILES_HEADER, ((r, *listed[r]) for r in payload)))
        recs = scan_records(f)
        rh = _hash_many(f, recs, workers)
        B.publish_bytes(f / RECORDS_NAME, _tsv(B.FILES_HEADER, ((r, *rh[r]) for r in recs)))
        out[key] = {"folder": os.fspath(f), "payload_files": len(payload),
                    "payload_bytes": sum(s for s, _ in listed.values()), "records": recs}
        _log.info("recorded %s: %d payload file(s), %d record(s)", f, len(payload), len(recs))
    return out


def _fingerprint_one(args: tuple[str, str, tuple[int, str]]) -> dict:
    folder, rel, listed = args
    return C.fingerprint_file(folder, rel, listed)


def record_content(cfg: Mapping, folders: Sequence[str] = FOLDERS, *, workers: int = 8) -> dict:
    """Write ``content.jsonl.gz`` of each folder: the fingerprint of every listed payload file, each read and
    checked against its listed sha256 first. Refuses a folder without ``files.sha256``, with a payload file
    missing, or with a content record already (it is written once)."""
    from concurrent.futures import ProcessPoolExecutor

    paths = folder_paths(cfg)
    lists = {}
    for key in folders:
        f = paths[key]
        if os.path.lexists(f / CONTENT_NAME):
            raise B.Refused(f"{f / CONTENT_NAME} exists; a record is written once")
        files, _, _ = read_lists(f)
        miss = [r for r in files if not os.path.lexists(f / r)]
        if miss:
            raise B.Refused(f"{f}: {len(miss)} listed payload file(s) missing, e.g. {miss[0]}; the content record "
                            "is written from a complete folder")
        lists[key] = files
    out: dict[str, Any] = {}
    for key in folders:
        f, files = paths[key], lists[key]
        jobs = [(os.fspath(f), r, files[r]) for r in sorted(files)]
        with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
            rows = list(ex.map(_fingerprint_one, jobs, chunksize=64))
        data = C.record_bytes(rows)
        B.publish_bytes(f / CONTENT_NAME, data)
        out[key] = {"folder": os.fspath(f), "files": len(rows), "record_bytes": len(data)}
        _log.info("content record of %s: %d file(s), %.1f MB", f, len(rows), len(data) / 1e6)
    return out


def read_content(folder: Path, files: Mapping[str, tuple[int, str]],
                 want: Iterable[str]) -> tuple[dict[str, dict] | None, list[str]]:
    """The rows of ``want`` in the content record of a folder (None without a record) and the problems: a wanted
    file without a row, or a row whose size or sha256 differs from ``files.sha256``."""
    p = folder / CONTENT_NAME
    if not p.is_file():
        return None, []
    want = set(want)
    rows = C.read_record(p, only=want)
    probs = [f"{p}: no row for {r}" for r in sorted(want - set(rows))][:3]
    probs += [f"{p}: {r} has another size or sha256 than in {FILES_NAME}" for r in sorted(rows)
              if (int(rows[r]["size"]), rows[r]["sha256"]) != (int(files[r][0]), files[r][1])][:3]
    return rows, probs


def read_lists(folder: Path) -> tuple[dict[str, tuple[int, str]], dict[str, tuple[int, str]], dict | None]:
    """``files.sha256``, ``records.sha256`` and ``env.json`` of a folder (KeyError-free: missing lists raise)."""
    if not (folder / FILES_NAME).is_file():
        raise RestoreError(f"{folder / FILES_NAME} is missing: the folder was not recorded "
                           "(ml-lidar-lai-ecosense-restore --record on the complete folder)")
    files = B.read_files(folder / FILES_NAME)
    recs = B.read_files(folder / RECORDS_NAME) if (folder / RECORDS_NAME).is_file() else {}
    env = json.loads((folder / ENV_NAME).read_text()) if (folder / ENV_NAME).is_file() else None
    return files, recs, env


# --------------------------------------------------------------------------- #
# Plan                                                                        #
# --------------------------------------------------------------------------- #
def _cube_inputs(cfg: Mapping, cubes: Sequence[str]) -> tuple[dict[str, dict], list[str]]:
    """Per cube id: the cube file and the reference-position coordinates; the problems (missing inputs)."""
    eco = cfg["ecosense"]
    problems: list[str] = []
    try:
        lt_lookup = load_lt_coordinates(
            eco["coordinates_csv"],
            src_crs=str(eco.get("coordinates_csv_crs", "EPSG:4326")),
            dst_crs=str(eco.get("cubes_crs", "EPSG:25832")),
            name_col=str(eco.get("coordinates_csv_name_col", "Name")),
            lon_col=str(eco.get("coordinates_csv_lon_col", "Longitude")),
            lat_col=str(eco.get("coordinates_csv_lat_col", "Latitude")),
        )
    except (OSError, KeyError, ValueError) as e:
        return {}, [f"ecosense.coordinates_csv: {e}"]
    lts = sorted({c.split("_", 1)[0] for c in cubes})
    found = {f"{c.lt}_{c.date}": c for c in discover_cubes(
        eco["cubes_root"], litter_traps=lts, date_start=None, date_end=None,
        cube_filename_template=cube_template(cfg))} if cubes else {}
    out: dict[str, dict] = {}
    for cid in cubes:
        lt = cid.split("_", 1)[0]
        if lt not in lt_lookup:
            problems.append(f"{cid}: {lt} is not in ecosense.coordinates_csv")
            continue
        c = found.get(cid)
        if c is None:
            problems.append(f"{cid}: no cube file under ecosense.cubes_root "
                            f"({cube_template(cfg)})")
            continue
        out[cid] = {"cube_path": os.fspath(c.path), "lt": c.lt, "date": c.date,
                    "easting": float(lt_lookup[lt].easting), "northing": float(lt_lookup[lt].northing)}
    return out, problems


def _dtm_problem(cfg: Mapping) -> str | None:
    from .dtm import dtm_config, dtm_enabled

    if not dtm_enabled(dict(cfg)):
        return None
    p = dtm_config(dict(cfg)).get("path")
    return None if p and Path(p).is_file() else f"dtm.path: {p} is not a file"


def make_plan(cfg: Mapping, folders: Sequence[str] = FOLDERS) -> dict:
    """Per folder the listed, present and missing payload files; the cubes to process; the problems."""
    paths = folder_paths(cfg)
    lists: dict[str, dict[str, tuple[int, str]]] = {}
    per_folder: dict[str, dict] = {}
    problems: list[str] = []
    missing: dict[str, list[str]] = {}
    contents: dict[str, dict[str, dict]] = {}
    for key in folders:
        f = paths[key]
        try:
            files, recs, env = read_lists(f)
        except RestoreError as e:
            problems.append(str(e))
            continue
        lists[key] = files
        present = [r for r in files if os.path.lexists(f / r)]
        miss = sorted(set(files) - set(present))
        missing[key] = miss
        unlisted = sorted(set(scan_payload(f)) - set(files)) if f.is_dir() else []
        rec_missing = [r for r in recs if not os.path.lexists(f / r)]
        drift = ({k: (v, B.running_env().get(k)) for k, v in (env or {}).get("env", {}).items()
                  if B.running_env().get(k) != v} if env else {})
        content, cprobs = read_content(f, files, miss)
        problems += cprobs
        contents[key] = content or {}
        per_folder[key] = {"folder": os.fspath(f), "listed": len(files), "present": len(present),
                           "missing": len(miss), "unlisted": len(unlisted), "records_missing": rec_missing,
                           "env_drift": drift, "content_record": content is not None}
        for r in miss:
            try:
                cube_id(r)
            except RestoreError as e:
                problems.append(str(e))
    # cut files whose uncut input is present are cut from it; every other missing file needs its cube
    u = paths["uncut"]
    need_cube: set[str] = set()
    for key, miss in missing.items():
        for r in miss:
            if key == "uncut" or not os.path.lexists(u / r):
                need_cube.add(cube_id(r))
    inputs, p2 = _cube_inputs(cfg, sorted(need_cube))
    problems += p2
    if need_cube or missing.get("cut"):
        dp = _dtm_problem(cfg)
        if dp:
            problems.append(dp)
    return {"paths": {k: os.fspath(v) for k, v in paths.items()}, "lists": lists, "missing": missing,
            "per_folder": per_folder, "cubes": inputs, "need_cube": sorted(need_cube), "problems": problems,
            "content": contents}


# --------------------------------------------------------------------------- #
# Worker                                                                      #
# --------------------------------------------------------------------------- #
_WORKER: dict[str, Any] = {}


def _worker_state(cfg: Mapping) -> dict[str, Any]:
    """The DTM of the sample stage and the two cutters, built once per worker process."""
    key = json.dumps(cfg, sort_keys=True, default=str)
    if _WORKER.get("key") != key:
        from ..cli.ecosense_cut_ground import build_cutter
        from .dtm import dtm_enabled, load_dtm_from_cfg

        spec = EcoSampleSpec(**spec_kwargs_from_cfg(dict(cfg)))
        dtm = dtm_crs = None
        if str(spec.ground_reference).lower() == "dtm":
            dtm, dtm_crs = load_dtm_from_cfg(dict(cfg))
        _WORKER.clear()
        _WORKER.update(key=key, spec=spec, dtm=dtm, dtm_crs=dtm_crs,
                       cut_samples=build_cutter(dict(cfg)), cut_cubes=build_cutter(dict(cfg), for_cubes=True),
                       dtm_on=dtm_enabled(dict(cfg)))
    return _WORKER


def _accept(data: bytes, rel: str, listed: tuple[int, str], fp: Mapping | None, exact: bool,
            what: str) -> tuple[str, float]:
    """(level, largest relative deviation) of a regenerated file: ``bytes`` if it has the listed size and sha256,
    else (with a fingerprint, without ``exact``) its content level. Raises when it is not accepted."""
    size, sha = listed
    h = hashlib.sha256(data).hexdigest()
    if len(data) == int(size) and h == sha:
        return "bytes", 0.0
    msg = (f"{what}/{rel}: the regenerated bytes ({len(data)} bytes, sha256 {h[:16]}) differ from the listed ones "
           f"({size} bytes, {sha[:16]})")
    if fp is None or exact:
        raise RestoreError(msg + ("" if exact else f" and the folder has no {CONTENT_NAME}") +
                           "; nothing was published under this name")
    level, dev, reasons = C.compare(C.load_npz(data), fp)
    if level == "differs":
        raise RestoreError(msg + f", and its arrays differ from the content record ({'; '.join(reasons[:3])}); "
                           "nothing was published under this name")
    return level, dev


def run_task(t: Mapping) -> dict:
    """Regenerate the files of one cube; publish each (``write``) only if it is accepted (``_accept``). The first
    file that is not raises: nothing is published under that name and the cube stops there."""
    cfg = t["cfg"]
    st = _worker_state(cfg)
    u, c = Path(t["uncut"]), Path(t["cut"])
    tmp = Path(tempfile.mkdtemp(prefix=f"ecosense-restore-{t['cube']}-", dir=t.get("tmp_dir")))
    done: list[str] = []
    levels: dict[str, tuple[str, float]] = {}
    try:
        tu, tc = tmp / "uncut", tmp / "cut"
        if t["regen"]:
            from .ecosense import make_samples_for_cube

            inp = t["input"]
            cube = CubeFile(lt=inp["lt"], date=inp["date"], path=Path(inp["cube_path"]),
                            date_dir=Path(inp["cube_path"]).parent)
            make_samples_for_cube(
                cube=cube, lt_coord=LTCoord(inp["lt"], inp["easting"], inp["northing"]), spec=st["spec"],
                out_samples_dir=tu / "samples", out_cubes_dir=tu / "cubes", resume=False,
                dtm=st["dtm"], cubes_crs=str(cfg["ecosense"].get("cubes_crs", "EPSG:25832")), dtm_crs=st["dtm_crs"])
        for rel in t["uncut_need"]:
            p = tu / rel
            if not p.is_file():
                raise RestoreError(f"uncut/{rel}: the cube does not produce this file (sparser than the minimum "
                                   "point count, or another cube or configuration)")
            data = p.read_bytes()
            levels[f"uncut/{rel}"] = _accept(data, rel, t["uncut_listed"][rel], t["uncut_fp"].get(rel),
                                             t["exact"], "uncut")
            if t["write"]:
                B.publish_bytes(u / rel, data, mode=None)
            done.append(f"uncut/{rel}")
        for rel in t["cut_need"]:
            src = tu / rel if t["regen"] and (tu / rel).is_file() else u / rel
            if not src.is_file():
                raise RestoreError(f"cut/{rel}: its uncut input {src.name} is neither present nor produced by the cube")
            out = tc / rel
            cutter = st["cut_samples"] if rel.startswith("samples/") else st["cut_cubes"]
            cut_one_npz(src, out, cutter=cutter, overwrite=True)
            data = out.read_bytes()
            levels[f"cut/{rel}"] = _accept(data, rel, t["cut_listed"][rel], t["cut_fp"].get(rel), t["exact"], "cut")
            if t["write"]:
                B.publish_bytes(c / rel, data, mode=None)
            done.append(f"cut/{rel}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return {"cube": t["cube"], "done": done, "levels": levels}


def _tasks(cfg: Mapping, plan: Mapping, pick: Mapping[str, Sequence[str]], *, write: bool, force_regen: bool,
           tmp_dir: str | None, exact: bool = False) -> list[dict]:
    """One task per cube with the picked files of each folder."""
    by_cube: dict[str, dict[str, list[str]]] = {}
    for key, rels in pick.items():
        for r in rels:
            by_cube.setdefault(cube_id(r), {"uncut": [], "cut": []})[key].append(r)
    u = Path(plan["paths"]["uncut"])
    fps = {k: (plan.get("content") or {}).get(k) or {} for k in FOLDERS}
    tasks = []
    for cid, need in sorted(by_cube.items()):
        regen = force_regen or bool(need["uncut"]) or any(not os.path.lexists(u / r) for r in need["cut"])
        tasks.append({"cube": cid, "cfg": dict(cfg), "uncut": plan["paths"]["uncut"], "cut": plan["paths"]["cut"],
                      "regen": regen, "input": plan["cubes"].get(cid), "write": write, "tmp_dir": tmp_dir,
                      "uncut_need": sorted(need["uncut"]), "cut_need": sorted(need["cut"]),
                      "uncut_listed": {r: plan["lists"]["uncut"][r] for r in need["uncut"]},
                      "cut_listed": {r: plan["lists"]["cut"][r] for r in need["cut"]},
                      "uncut_fp": {r: fps["uncut"][r] for r in need["uncut"] if r in fps["uncut"]},
                      "cut_fp": {r: fps["cut"][r] for r in need["cut"] if r in fps["cut"]}, "exact": exact})
    return tasks


def _run(tasks: list[dict], workers: int, desc: str) -> tuple[list[str], list[tuple[str, str]], dict]:
    """(accepted files, failures, per file (level, deviation))."""
    from ..cli._pool import resolve_num_workers, run_per_stand

    if not tasks:
        return [], [], {}
    nw = resolve_num_workers(workers, len(tasks))
    results, failures = run_per_stand(run_task, tasks, num_workers=nw, desc=desc, label_for=lambda x: x["cube"])
    levels = {k: v for res in results for k, v in res["levels"].items()}
    return sorted(r for res in results for r in res["done"]), failures, levels


def _level_counts(levels: Mapping[str, tuple[str, float]]) -> dict:
    counts = Counter(lv for lv, _ in levels.values())
    return {**{lv: counts.get(lv, 0) for lv in C.LEVELS},
            "max_rel_dev": max((d for _, d in levels.values()), default=0.0)}


@contextlib.contextmanager
def _lock(output_root: Path):
    fd = os.open(output_root / LOCK_NAME, os.O_CREAT | os.O_RDWR, 0o664)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise B.Refused(f"another restore holds {output_root / LOCK_NAME}") from None
        yield
    finally:
        os.close(fd)


# --------------------------------------------------------------------------- #
# Entry point                                                                 #
# --------------------------------------------------------------------------- #
def restore(cfg: Mapping, *, folders: Sequence[str] = FOLDERS, apply: bool = False, workers: int = 1,
            check_present: int | str | None = None, sample_seed: int = 0, tmp_dir: str | None = None,
            exact: bool = False) -> dict:
    """Dry run (default): per folder the listed, present and missing payload files and the problems; with
    ``check_present`` also a read-only regeneration of present files. ``apply``: restore the missing files (see the
    module docstring). Returns the result; raises ``Refused`` (nothing written) or ``RestoreError``."""
    folders = tuple(k for k in FOLDERS if k in folders)
    if not folders:
        raise RestoreError(f"--folders: name at least one of {', '.join(FOLDERS)}")
    plan = make_plan(cfg, folders)
    res: dict[str, Any] = {"action": "restore" if apply else "restore-dry-run", "folders": list(folders),
                           "per_folder": plan["per_folder"], "cubes_to_read": len(plan["need_cube"]),
                           "problems": plan["problems"]}
    if check_present:
        if plan["problems"] and not plan["lists"]:
            raise RestoreError("; ".join(plan["problems"][:4]))
        rng = random.Random(sample_seed)
        pick: dict[str, list[str]] = {}
        for key in folders:
            f = Path(plan["paths"][key])
            pres = sorted(r for r in plan["lists"].get(key, {}) if os.path.lexists(f / r))
            pick[key] = pres if check_present == "all" else sorted(rng.sample(pres, min(int(check_present), len(pres))))
        cubes = sorted({cube_id(r) for rels in pick.values() for r in rels})
        inputs, p2 = _cube_inputs(cfg, cubes)
        if p2:
            raise RestoreError("; ".join(p2[:4]))
        contents = {}
        for key in folders:
            rows, cprobs = read_content(Path(plan["paths"][key]), plan["lists"][key], pick[key])
            if cprobs:
                raise RestoreError("; ".join(cprobs[:4]))
            contents[key] = rows or {}
        plan_c = {**plan, "cubes": inputs, "content": contents}
        ok, failures, levels = _run(_tasks(cfg, plan_c, pick, write=False, force_regen=True, tmp_dir=tmp_dir,
                                           exact=exact), workers, "restore check")
        n = sum(len(v) for v in pick.values())
        res["check_present"] = {"checked": n, "accepted": len(ok), **_level_counts(levels),
                                "failures": failures[:20], "n_failures": len(failures)}
    if not apply:
        return res
    if plan["problems"]:
        raise B.Refused(f"{len(plan['problems'])} problem(s), nothing was written: " + "; ".join(plan["problems"][:4]))
    todo = {k: plan["missing"].get(k, []) for k in folders}
    if not any(todo.values()):
        res["restored"] = 0
        return res
    out_root = Path(cfg["output_root"])
    with _lock(out_root):
        plan = make_plan(cfg, folders)          # again under the lock: another run may have restored files
        todo = {k: plan["missing"].get(k, []) for k in folders}
        done, failures, levels = _run(_tasks(cfg, plan, todo, write=True, force_regen=False, tmp_dir=tmp_dir,
                                             exact=exact), workers, "restore")
    counts = Counter(r.split("/", 1)[0] for r in done)
    res.update({"restored": len(done), "restored_per_folder": dict(sorted(counts.items())),
                "levels": _level_counts(levels)})
    if failures:
        raise RestoreError(f"{len(failures)} cube(s) failed, first: {failures[:3]} ({len(done)} accepted file(s) "
                           "restored; fix the cause and run the same command again: it resumes)")
    return res
