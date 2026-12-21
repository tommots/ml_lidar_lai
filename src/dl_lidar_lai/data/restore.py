"""Restore the derived sample files of a version that its records list and its tree lacks.

    dl-lidar-lai-subset restore --version V [--root DATA] [--dry-run | --apply] [--workers N] [--allow-env-drift]
                                [--check-present N|all] [--sample-seed S] [--exact]
    dl-lidar-lai-subset record-content --version V [--workers N]

Why: a published copy of a version may leave out the derived sample folders and keep only the originals, the
records and ``checks/files.sha256``; the rest is regenerated with this command (docs/DATA.md §6). With the pinned
environment, every derived file of v2 regenerates byte for byte from the originals; on another platform a file is
accepted by its content (``checks/content.jsonl.gz``, ``data.content``).

What is restored: a file of a ``DERIVED_KINDS`` folder that ``checks/files.sha256`` lists and the tree lacks. Its
recipe is read from its name, which the builders derive from their parameters (``recipe``):

    samples_rotated/<st>/<stem>__rot<AAA>.npz        rotated_sample(samples/<st>/<stem>.npz, AAA)
    samples_thinned/<st>/<stem>__thin-<PP>pct.npz    thinned_sample(samples/<st>/<stem>.npz, PP), rng seeded by
                                                     (contract.stages.seed, 'thin', '<stem>.npz', PP)
    samples_zshift/<st>/<fp>__zshift+<D>m.npz        shifted_sample(samples/<st>/<fp>.npz, D), bin height
    samples_zshift_probe/<st>/<fp>__zshift+<D>m.npz      contract.stages.samples.prediction_size_z
    samples_zshift_rotated/<st>/<stem>__rot<AAA>.npz rotated copy of samples_zshift/<st>/<stem>.npz
    samples_zshift_thinned/<st>/<stem>__thin-<PP>pct.npz  thinned copy of samples_zshift/<st>/<stem>.npz, rng seeded
                                                     by the zshift.seed of the z-shift subsets that plan it

Every shifted file must be named by a row of a z-shift subset's ``zshift_plan.csv`` (same source and shift), and
every subset that plans it must agree on the seed of its thinned copies. A missing file whose input is missing too
is restored after its input (a shifted copy before its thinned and rotated copies); an original
(``samples/``) is never restored.

Contract:
* a restored file (``np.savez_compressed`` into memory: the bytes ``publish_npz`` writes) is published if it has the
  listed size and sha256 (level ``bytes``), or, when the bytes differ and the version has a content record, if its
  arrays match the file's fingerprint (levels ``content`` and ``equivalent``, ``data.content``; ``--exact``: bytes
  only). Anything else stops that stand and nothing is published under that name. A file accepted by its content
  has other bytes than listed: the final ``additive_update`` records its new size and sha256 in
  ``checks/files.sha256``, and ``checks/restored_by_content.tsv`` keeps the listed and the new size and sha256, the
  level and the largest relative deviation of every such file;
* no-clobber publish, files 0444; never overwrites, never deletes and never touches a present file; the only
  records it writes are the ones above (the union kind indexes, the plans and the lists stay as they are);
* a build session (``data.build.build_session``, key ``restore <V>``): its preflight refuses a tree whose records
  do not match it, except for the restorable missing files; a failed or interrupted restore resumes when it is run
  again; at the end ``additive_update`` re-hashes every restored file against its listed sha256 and appends the
  event ``restore`` to VERSION.json;
* the environment guard (npz bytes depend on numpy and zlib): ``--allow-env-drift`` records the drift. With a
  content record and without ``--exact`` the drift is recorded and not refused, since the content check decides;
* the writer guards (``check_writer``): no legacy root, no sealed version or folder (every target folder needs
  owner write, checked before the first write), and in a frozen version only files of its regeneration oracle.
  v1's derived copies are not listed in its files.sha256 (its regeneration oracle lists them): they are regenerated
  by the stage CLIs and z-shift subset builds against the oracle, not by this command.

``--check-present N|all`` (read-only, no lock): regenerate N random present files per kind (or all of them) in memory
and check them as a restore does.

``record-content`` writes ``checks/content.jsonl.gz`` once, from a complete version: the fingerprint of every listed
derived file, each read and checked against its listed sha256 first.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from . import build as B
from . import content as C
from . import layout as L

DERIVED_KINDS = ("samples_rotated", "samples_thinned", "samples_zshift", "samples_zshift_probe",
                 "samples_zshift_rotated", "samples_zshift_thinned")
_SOURCE_KIND = {"samples_rotated": "samples", "samples_thinned": "samples", "samples_zshift": "samples",
                "samples_zshift_probe": "samples", "samples_zshift_rotated": "samples_zshift",
                "samples_zshift_thinned": "samples_zshift"}
_ROT = re.compile(r"^(?P<stem>.+)__rot(?P<a>\d{3})\.npz$")
_THIN = re.compile(r"^(?P<stem>.+)__thin-(?P<p>\d{2})pct\.npz$")
_SHIFT = re.compile(r"^(?P<fp>.+)__zshift\+(?P<d>\d+)m\.npz$")
CONTENT_FILE = "checks/" + C.CONTENT_NAME                    # version-relative
ACCEPTED_FILE = "checks/restored_by_content.tsv"
ACCEPTED_HEADER = ("path", "listed_size", "listed_sha256", "size", "sha256", "level", "max_rel_dev")


class RestoreError(B.BuildError):
    """A file that cannot be restored, or a regenerated file that matches neither its bytes nor its content."""


@dataclass(frozen=True)
class Job:
    op: str          # rot | thin | shift
    src: str         # version-relative input
    out: str         # version-relative output (listed in checks/files.sha256)
    param: int       # angle (deg), percent removed, or shift (m)
    seed: int = 0    # thin only: the seed of _file_seed

    @property
    def order(self) -> int:
        """Inputs first: a shifted copy (0) before the copies made from it (1)."""
        return 0 if self.op == "shift" else 1


def recipe(rel: str) -> Job:
    """The job that regenerates the derived file ``rel`` (the name round-trips through the builders' name rule).
    The seed of a thinned copy is filled in by ``make_plan``."""
    parts = rel.split("/")
    if len(parts) != 3 or parts[0] not in DERIVED_KINDS or not parts[2].endswith(".npz"):
        raise RestoreError(f"{rel}: not a derived file <kind>/<stand>/<name>.npz of {', '.join(DERIVED_KINDS)}")
    kind, st, name = parts
    src_kind = _SOURCE_KIND[kind]
    if kind in ("samples_rotated", "samples_zshift_rotated"):
        m = _ROT.match(name)
        if m and f"{m['stem']}__rot{int(m['a']):03d}.npz" == name:
            return Job("rot", f"{src_kind}/{st}/{m['stem']}.npz", rel, int(m["a"]))
    elif kind in ("samples_thinned", "samples_zshift_thinned"):
        m = _THIN.match(name)
        if m and f"{m['stem']}__thin-{int(m['p']):02d}pct.npz" == name and 0 < int(m["p"]) < 100:
            return Job("thin", f"{src_kind}/{st}/{m['stem']}.npz", rel, int(m["p"]))
    else:
        from ..preprocessing.zshift import zshift_file_name

        m = _SHIFT.match(name)
        if m and zshift_file_name(m["fp"], int(m["d"])) == name and int(m["d"]) > 0:
            return Job("shift", f"{src_kind}/{st}/{m['fp']}.npz", rel, int(m["d"]))
    raise RestoreError(f"{rel}: the name does not follow the builders' rule for {kind}")


def npz_bytes(arrays: Mapping[str, Any]) -> bytes:
    """The bytes ``publish_npz`` writes for ``arrays`` (``np.savez_compressed`` into a seekable stream; the npz
    members carry numpy's fixed date 1980-01-01, so equal arrays give equal bytes)."""
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def regenerate(version_dir: str | os.PathLike, job: Job, *, bin_height_m: int) -> bytes:
    """The bytes of ``job.out``, computed from ``job.src`` with the builders' own functions."""
    return regenerate_arrays(version_dir, job, bin_height_m=bin_height_m)[1]


def regenerate_arrays(version_dir: str | os.PathLike, job: Job, *, bin_height_m: int) -> tuple[dict, bytes]:
    """(arrays, bytes) of ``job.out``."""
    from ..preprocessing.rotate import rotated_sample
    from ..preprocessing.thinning import _file_seed, thinned_sample
    from ..preprocessing.zshift import shifted_sample

    src = Path(version_dir) / job.src
    if job.op == "rot":
        arrays = rotated_sample(src, angle_deg=float(job.param))
    elif job.op == "thin":
        arrays = thinned_sample(src, remove_percent=job.param,
                                rng=np.random.default_rng(_file_seed(job.seed, "thin", src.name, job.param)))
    elif job.op == "shift":
        arrays = shifted_sample(src, delta_z_m=float(job.param), bin_height_m=bin_height_m)
    else:
        raise RestoreError(f"{job.out}: unknown op {job.op!r}")
    return arrays, npz_bytes(arrays)


def _zshift_plans(version_dir: Path) -> tuple[dict[str, list[tuple[str, int, str]]], dict[str, set[int]]]:
    """From the z-shift subsets of the tree: out_path -> [(source_path, zshift_m, subset)] of every plan row, and
    shifted train/val out_path -> the zshift.seed values of the subsets that plan it (from subset.json)."""
    rows: dict[str, list[tuple[str, int, str]]] = {}
    seeds: dict[str, set[int]] = {}
    sub_root = version_dir / "subsets"
    if not sub_root.is_dir():
        return rows, seeds
    for sd in sorted(p for p in sub_root.iterdir() if p.is_dir()):
        plan = sd / L.PLAN_FILE
        if not plan.is_file():
            continue
        sj = json.loads((sd / "subset.json").read_text())
        seed = int(sj["spec"]["zshift"]["seed"])
        with open(plan, newline="") as fh:
            for r in csv.DictReader(fh):
                rows.setdefault(r["out_path"], []).append((r["source_path"], int(float(r["zshift_m"])), sd.name))
                if r["kind"] == "train_val":
                    seeds.setdefault(r["out_path"], set()).add(seed)
    return rows, seeds


def make_plan(ref: L.DatasetRef, vj: Mapping, listed: Mapping[str, tuple[int, str]]) -> dict:
    """Every listed derived file with its job; the problems that refuse a restore of the missing ones."""
    vd = ref.version_dir
    stages = vj["spec"]["contract"]["stages"]
    stage_seed = int(stages["seed"])
    bin_h = int(stages["samples"]["prediction_size_z"])
    plan_rows, plan_seeds = _zshift_plans(vd)
    jobs: dict[str, Job] = {}
    problems: list[str] = []
    for rel in sorted(p for p in listed if p.split("/", 1)[0] in DERIVED_KINDS):
        try:
            j = recipe(rel)
        except RestoreError as e:
            problems.append(str(e))
            continue
        if j.op == "shift":
            named = plan_rows.get(rel, [])
            if not named:
                problems.append(f"{rel}: no zshift_plan.csv of a z-shift subset names it")
                continue
            bad = [s for (src, d, s) in named if (src, d) != (j.src, j.param)]
            if bad:
                problems.append(f"{rel}: the plan of {bad[0]} names another source or shift")
                continue
        if j.op == "thin":
            if j.src.startswith("samples_zshift/"):
                s = plan_seeds.get(j.src, set())
                if len(s) != 1:
                    problems.append(f"{rel}: the z-shift subsets that plan {j.src} give the seeds {sorted(s)} "
                                    "(exactly one expected)")
                    continue
                j = Job(j.op, j.src, j.out, j.param, next(iter(s)))
            else:
                j = Job(j.op, j.src, j.out, j.param, stage_seed)
        jobs[rel] = j
    present = {rel for rel in jobs if os.path.lexists(vd / rel)}
    missing = sorted(set(jobs) - present)
    for rel in missing:
        src = jobs[rel].src
        if not os.path.lexists(vd / src) and src not in jobs:
            problems.append(f"{rel}: its input {src} is missing and cannot be restored (an original is never "
                            "restored)")
    per_kind: dict[str, Counter] = {}
    for rel in jobs:
        c = per_kind.setdefault(rel.split("/", 1)[0], Counter())
        c["listed"] += 1
        c["present" if rel in present else "missing"] += 1
    return {"jobs": jobs, "present": sorted(present), "missing": missing, "problems": problems,
            "bin_height_m": bin_h, "per_kind": {k: dict(per_kind[k]) for k in DERIVED_KINDS if k in per_kind}}


def _tasks(version_dir: Path, rels: Sequence[str], jobs: Mapping[str, Job], listed: Mapping[str, tuple[int, str]],
           *, bin_h: int, write: bool, content: Mapping[str, Mapping] | None = None, exact: bool = False) -> list[dict]:
    """One task per stand; inside a stand the shifted copies come before the copies made from them."""
    by_stand: dict[str, list[Job]] = {}
    for rel in rels:
        by_stand.setdefault(rel.split("/")[1], []).append(jobs[rel])
    content = content or {}
    return [{"task_id": st, "vd": os.fspath(version_dir), "bin_h": bin_h, "write": write, "exact": exact,
             "jobs": [(j.op, j.src, j.out, j.param, j.seed) for j in sorted(js, key=lambda j: (j.order, j.out))],
             "listed": {j.out: tuple(listed[j.out]) for j in js},
             "content": {j.out: content[j.out] for j in js if j.out in content}}
            for st, js in sorted(by_stand.items())]


def accept(arrays: Mapping[str, Any], data: bytes, rel: str, listed: tuple[int, str], fp: Mapping | None,
           exact: bool) -> tuple[str, float]:
    """(level, largest relative deviation) of a regenerated file: ``bytes`` with its listed size and sha256, else
    (with a fingerprint, without ``exact``) its content level. Raises ``RestoreError`` when it is not accepted."""
    size, sha = listed
    h = hashlib.sha256(data).hexdigest()
    if len(data) == int(size) and h == sha:
        return "bytes", 0.0
    msg = f"{rel}: the regenerated bytes ({len(data)} bytes, sha256 {h[:16]}) differ from the listed ones ({size} " \
          f"bytes, {sha[:16]})"
    if fp is None or exact:
        raise RestoreError(msg + ("" if exact else f" and {CONTENT_FILE} holds no fingerprint of it") +
                           "; nothing was published under this name")
    level, dev, reasons = C.compare(arrays, fp)
    if level == "differs":
        raise RestoreError(msg + f", and its arrays differ from its fingerprint ({'; '.join(reasons[:3])}); "
                           "nothing was published under this name")
    return level, dev


def run_task(t: Mapping) -> dict:
    """Regenerate the jobs of one stand; publish each (``write``) only if it is accepted (``accept``). The first file
    that is not raises: nothing is published under that name and the stand stops there."""
    vd = Path(t["vd"])
    done: list[str] = []
    levels: dict[str, tuple] = {}
    for op, src, rel, prm, seed in t["jobs"]:
        arrays, b = regenerate_arrays(vd, Job(op, src, rel, prm, seed), bin_height_m=t["bin_h"])
        level, dev = accept(arrays, b, rel, t["listed"][rel], t["content"].get(rel), t["exact"])
        levels[rel] = (level, dev, len(b), hashlib.sha256(b).hexdigest())
        if t["write"]:
            B.publish_bytes(vd / rel, b)
        done.append(rel)
    return {"stand": t["task_id"], "done": done, "levels": levels}


def _run(tasks: list[dict], workers: int, desc: str) -> tuple[list[str], list[tuple[str, str]], dict]:
    """(accepted files, failures, per file (level, deviation, size, sha256))."""
    from ..cli._pool import resolve_num_workers, run_per_stand

    if not tasks:
        return [], [], {}
    nw = resolve_num_workers(workers, len(tasks))
    results, failures = run_per_stand(run_task, tasks, num_workers=nw, desc=desc, label_for=lambda x: x["task_id"])
    levels = {k: v for res in results for k, v in res["levels"].items()}
    return sorted(r for res in results for r in res["done"]), failures, levels


def level_counts(levels: Mapping[str, Sequence]) -> dict:
    counts = Counter(v[0] for v in levels.values())
    return {**{lv: counts.get(lv, 0) for lv in C.LEVELS},
            "max_rel_dev": max((float(v[1]) for v in levels.values()), default=0.0)}


def read_content(version_dir: Path, listed: Mapping[str, tuple[int, str]],
                 want: Sequence[str]) -> tuple[dict[str, dict] | None, list[str]]:
    """The fingerprints of ``want`` (None without a content record) and the problems: a wanted file without a
    row, or a row whose size or sha256 differs from the file's original listing (``checks/files.sha256``, or for a
    file accepted by its content the listed values that ``checks/restored_by_content.tsv`` keeps)."""
    p = version_dir / CONTENT_FILE
    if not p.is_file():
        return None, []
    rows = C.read_record(p, only=want)
    acc = _accepted_rows(version_dir)

    def original(r: str) -> tuple[int, str]:
        return (int(acc[r][1]), acc[r][2]) if r in acc else (int(listed[r][0]), listed[r][1])

    probs = [f"{CONTENT_FILE}: no row for {r}" for r in sorted(set(want) - set(rows))][:3]
    probs += [f"{CONTENT_FILE}: {r} has another size or sha256 than its listing" for r in sorted(rows)
              if (int(rows[r]["size"]), rows[r]["sha256"]) != original(r)][:3]
    return rows, probs


def _accepted_rows(version_dir: Path) -> dict[str, list[str]]:
    p = version_dir / ACCEPTED_FILE
    if not p.is_file():
        return {}
    lines = p.read_text().splitlines()
    return {ln.split("\t")[0]: ln.split("\t") for ln in lines[1:] if ln}


def accepted_bytes(rows: Mapping[str, Sequence[str]]) -> bytes:
    return ("\t".join(ACCEPTED_HEADER) + "\n" + "".join("\t".join(map(str, rows[k])) + "\n"
                                                    for k in sorted(rows))).encode()


def unwritable(version_dir: Path, rels: Sequence[str]) -> list[str]:
    """The folders a restore of ``rels`` would write into (the parent, or its nearest existing ancestor inside the
    version) that lack owner write: a sealed version or folder. The version lock alone does not show it when the
    lock file exists already."""
    out: set[str] = set()
    vd = Path(version_dir)
    for d in {(vd / r).parent for r in rels} | {vd}:
        while not d.exists() and d != vd:
            d = d.parent
        if not os.access(d, os.W_OK | os.X_OK):
            out.add(os.fspath(d))
    return sorted(out)


def blockers(ref: L.DatasetRef, jobs: Mapping[str, Job], missing: Sequence[str]) -> list[str]:
    """What refuses an apply now (read-only): the writer guards, a sealed version, another build's journal,
    leftovers, and version records that do not match the tree beyond the restorable missing files."""
    out: list[str] = []
    try:
        B.check_writer(ref, rels=missing or None, frozen_ok=not missing)
    except B.Refused as e:
        out.append(str(e))
    vd = ref.version_dir
    bad = unwritable(vd, missing)
    if bad:
        out.append(f"{len(bad)} folder(s) are sealed or not writable, e.g. {bad[0]}")
    j = B.read_journal(ref)
    if j is not None and j.get("key") != f"restore {ref.version}":
        out.append(f"the journal of another build ({j.get('key')!r}) is in {vd}: re-run that build or "
                   "dl-lidar-lai-subset recover")
    if j is None:
        left = B.find_leftovers(vd)
        if left:
            out.append(f"{len(left)} leftover(s) of a killed builder, e.g. {left[0].rel} (dl-lidar-lai-subset recover)")
        out += [f"version records: {p}" for p in B.verify_version_records(ref, missing_ok=jobs.__contains__)]
    return out


def restore(ref: L.DatasetRef, *, apply: bool = False, workers: int = 1, allow_env_drift: bool = False,
            check_present: int | str | None = None, sample_seed: int = 0, cmd: str | None = None,
            exact: bool = False, specs_root: str | os.PathLike | None = None) -> dict:
    """Dry run (default): the listed, present and missing derived files per kind, the problems and the blockers; with
    ``check_present`` also a read-only regeneration of present files. ``apply``: restore the missing files (see the
    module docstring). Returns the result; raises ``Refused`` (nothing written) or ``RestoreError``."""
    vd = ref.version_dir
    vj = B.read_version_json(ref)
    if vj is None or not (vd / B.FILES_FILE).is_file():
        raise RestoreError(f"{ref.version_json} or {vd / B.FILES_FILE} is missing: not an initialised version")
    listed = B.read_files(vd / B.FILES_FILE)
    p = make_plan(ref, vj, listed)
    jobs, missing = p["jobs"], p["missing"]
    has_content = (vd / CONTENT_FILE).is_file()
    env = B.check_env(vj, allow_drift=allow_env_drift or (has_content and not exact))
    content, cprobs = read_content(vd, listed, missing)
    p["problems"] += cprobs
    res: dict[str, Any] = {"action": "restore" if apply else "restore-dry-run", "version": ref.version,
                           "per_kind": p["per_kind"], "missing": len(missing), "problems": p["problems"],
                           "env_drift": env["drift"], "content_record": has_content}
    if check_present:
        pres = p["present"]
        if check_present != "all":
            rng = random.Random(sample_seed)
            pick: list[str] = []
            for k in DERIVED_KINDS:
                ks = [r for r in pres if r.split("/", 1)[0] == k]
                pick += rng.sample(ks, min(int(check_present), len(ks)))
            pres = sorted(pick)
        fps, probs = read_content(vd, listed, pres)
        if probs:
            raise RestoreError("; ".join(probs[:4]))
        ok, failures, levels = _run(_tasks(vd, pres, jobs, listed, bin_h=p["bin_height_m"], write=False,
                                           content=fps, exact=exact), workers, "restore check")
        res["check_present"] = {"checked": len(pres), "accepted": len(ok), **level_counts(levels),
                                "failures": failures[:20], "n_failures": len(failures)}
    if not apply:
        res["blockers"] = blockers(ref, jobs, missing) if missing else []
        return res
    if p["problems"]:
        raise B.Refused(f"{len(p['problems'])} problem(s), nothing was written: " + "; ".join(p["problems"][:4]))
    if not missing:
        res["restored"] = 0
        return res
    B.check_writer(ref, rels=missing)
    bad = unwritable(vd, missing)
    if bad:
        raise B.Refused(f"{len(bad)} folder(s) are sealed or not writable, e.g. {bad[0]}; nothing was written")
    with B.build_session(ref, f"restore {ref.version}", cmd=cmd, restores=jobs.__contains__) as sess:
        todo = [r for r in sess.restore if r in jobs]
        done, failures, levels = _run(_tasks(vd, todo, jobs, listed, bin_h=p["bin_height_m"], write=True,
                                             content=content, exact=exact), workers, "restore")
        if failures:
            raise RestoreError(f"{len(failures)} stand(s) failed, first: {failures[:3]} ({len(done)} accepted "
                               "files restored; fix the cause and run the same command again: it resumes)")
        # a resumed run: the files its interrupted run published are present; those with other bytes than listed
        # are checked by their content again
        earlier = [r for r in sess.restore if r in jobs and r not in levels and os.path.lexists(vd / r)]
        other = []
        for r in earlier:
            h = B.sha256_file(vd / r)
            if h == listed[r][1]:
                levels[r] = ("bytes", 0.0, (vd / r).stat().st_size, h)
            else:
                other.append((r, h))
        if other:
            fps, probs = read_content(vd, listed, [r for r, _ in other])
            if probs:
                raise RestoreError("; ".join(probs[:4]))
            for r, h in other:
                data = (vd / r).read_bytes()
                levels[r] = (*accept(C.load_npz(data), data, r, listed[r], (fps or {}).get(r), exact), len(data), h)
        by_content = {r: v for r, v in levels.items() if v[0] != "bytes"}
        written: dict[str, str] = {}
        if by_content:
            rows = _accepted_rows(vd)
            for r, (lv, dev, size, sha) in by_content.items():
                rows[r] = [r, listed[r][0], listed[r][1], size, sha, lv, f"{dev:.3g}"]
            B.replace_record(vd / ACCEPTED_FILE, accepted_bytes(rows))
            written[ACCEPTED_FILE] = "generated"
        counts = Counter(r.split("/", 1)[0] for r in done)
        lc = level_counts(levels)
        # new checksums change the integrity pins: the version spec of the specs root follows, as after a pack
        from . import specs as S

        spec_path = S.version_spec_path(ref.version, specs_root) if by_content else None
        ev = B.additive_update(ref, written=written, env=env, session=sess,
                               version_spec_path=spec_path if spec_path is not None and spec_path.is_file() else None,
                               content_accepted={r: v[3] for r, v in by_content.items()},
                               event={"event": "restore", "by": "dl-lidar-lai-subset restore",
                                      "restored_per_kind": dict(sorted(counts.items())),
                                      "levels": {k: lc[k] for k in C.LEVELS}, "max_rel_dev": lc["max_rel_dev"]})
    res.update({"restored": len(done), "restored_per_kind": dict(sorted(counts.items())), "levels": lc,
                "event": ev})
    return res


def _fingerprint_one(args: tuple[str, str, tuple[int, str]]) -> dict:
    vd, rel, listed = args
    return C.fingerprint_file(vd, rel, listed)


def record_content(ref: L.DatasetRef, *, workers: int = 8, cmd: str | None = None,
                   specs_root: str | os.PathLike | None = None) -> dict:
    """Write ``checks/content.jsonl.gz`` once: the fingerprint of every listed derived file of a complete version,
    each checked against its listed sha256 first; recorded through ``additive_update`` (event ``record-content``)."""
    from concurrent.futures import ProcessPoolExecutor

    vd = ref.version_dir
    vj = B.read_version_json(ref)
    if vj is None or not (vd / B.FILES_FILE).is_file():
        raise RestoreError(f"{ref.version_json} or {vd / B.FILES_FILE} is missing: not an initialised version")
    if os.path.lexists(vd / CONTENT_FILE):
        raise B.Refused(f"{vd / CONTENT_FILE} exists; a record is written once")
    listed = B.read_files(vd / B.FILES_FILE)
    rels = sorted(r for r in listed if r.split("/", 1)[0] in DERIVED_KINDS)
    miss = [r for r in rels if not os.path.lexists(vd / r)]
    if miss:
        raise B.Refused(f"{len(miss)} listed derived file(s) missing, e.g. {miss[0]}: the content record is written "
                        "from a complete version (restore them first)")
    env = B.check_env(vj)
    B.check_writer(ref)
    with B.build_session(ref, f"record-content {ref.version}", cmd=cmd) as sess:
        with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
            rows = list(ex.map(_fingerprint_one, [(os.fspath(vd), r, listed[r]) for r in rels], chunksize=64))
        data = C.record_bytes(rows)
        B.publish_bytes(vd / CONTENT_FILE, data)
        from . import specs as S

        spec_path = S.version_spec_path(ref.version, specs_root)
        ev = B.additive_update(ref, written={CONTENT_FILE: "generated"}, env=env, session=sess,
                               version_spec_path=spec_path if spec_path.is_file() else None,
                               event={"event": "record-content", "by": "dl-lidar-lai-subset record-content",
                                      "files": len(rows), "sha256": hashlib.sha256(data).hexdigest()})
    return {"version": ref.version, "files": len(rows), "record_bytes": len(data), "event": ev}
