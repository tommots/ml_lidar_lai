"""Unfreezing a version and the regeneration-oracle rules of a built version with frozen subsets (as v1).

``dl-lidar-lai-subset version-unfreeze`` moves a frozen version to 'built'; its frozen subsets stay frozen. The
regeneration-oracle rules then depend on whether the version has an oracle, not on its lifecycle: a frozen subset's
entries may stay absent, a new subset refuses absent oracle entries (naming the stage that regenerates them), a
regenerated oracle file must match its row, a file outside the oracle is new payload, and pack-zarr gives a frozen
subset new stores only. Existing payload is never rewritten.

Every test runs on the tiny scratch version ``vt`` (tests/test_build_subset.py), turned into a v1-like state by
``_v1_like``: a frozen version whose regeneration oracle lists the removed rotated and thinned copies of one stand,
and a frozen subset 'gen1' whose lists still name them. Nothing outside ``tmp_path`` is written and no real data is
read.
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_build_safety import _freeze, _rerecord, _rewrite_version, _stage, _vj, _vref, _zs_files  # noqa: E402
from test_build_subset import common, draft_base, run, version, write_child  # noqa: E402,F401

from dl_lidar_lai.cli import subset as SUB  # noqa: E402
from dl_lidar_lai.data import build as B  # noqa: E402
from dl_lidar_lai.data import layout as L  # noqa: E402
from dl_lidar_lai.data import specs as S  # noqa: E402

DERIVED = ("samples_rotated", "samples_thinned")


# --------------------------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------------------------
def _snapshot(*roots: Path, dir_mtimes: bool = True) -> dict:
    """Every entry below the roots: inode, mode, size, mtime and (files) sha256. ``dir_mtimes=False``: folders by
    inode and mode only (a refused build session writes and removes its journal)."""
    out = {}
    for root in roots:
        for dp, dns, fns in os.walk(root):
            for n in dns + fns:
                p = Path(dp) / n
                st = os.lstat(p)
                reg = stat.S_ISREG(st.st_mode)
                out[os.fspath(p)] = (st.st_ino, st.st_mode, st.st_size if reg or dir_mtimes else None,
                                     st.st_mtime_ns if reg or dir_mtimes else None,
                                     B.sha256_file(p) if reg else None)
    return out


def _payload(v) -> dict:
    """{version-relative path: (inode, sha256)} of every payload file (checks/files.sha256 class; the union indexes
    in the kind folders are records, replaced by a new inode when a stage merges rows)."""
    vd = v["vd"]
    return {p.relative_to(vd).as_posix(): (p.stat().st_ino, B.sha256_file(p))
            for k in L.KINDS if (vd / k).is_dir() for p in (vd / k).rglob("*")
            if p.is_file() and B.classify(p.relative_to(vd).as_posix()) == "files"}


def _freeze_subset(v, name: str) -> None:
    """Mark a built subset frozen in its spec file, subset.json and VERSION.json."""
    p = v["specs"] / "vt" / f"{name}.yaml"
    d = yaml.safe_load(p.read_text())
    d["lifecycle"] = "frozen"
    data = B.dump_spec_like(p, d)
    B.write_spec_file(p, data)
    ref = L.DatasetRef("vt", name, v["root"])
    sj = json.loads(ref.subset_json.read_text())
    sj.update(spec=d, spec_sha256=hashlib.sha256(data).hexdigest())
    B.replace_record(ref.subset_json, B.json_bytes(sj))
    vj = _vj(v)
    vj["subsets"][name] = {"spec_sha256": sj["spec_sha256"], "lifecycle": "frozen"}
    B.replace_record(v["vd"] / "VERSION.json", B.json_bytes(vj))
    _rerecord(v, {f"subsets/{name}/{L.SUBSET_JSON}": "generated"})


def _v1_like(v, *, tamper: str | None = None) -> dict:
    """vt in a v1-like state: frozen subset 'gen1' (built while every file existed), then the rotated and thinned
    copies of one of its train stands removed and listed in the regeneration oracle, the version frozen.
    ``tamper``: 'size' or 'n_points' makes the oracle row of the first deleted file wrong."""
    draft_base(v, "gen1")
    assert run("build", *common(v), "--subset", "gen1") == 0
    gen1 = S.load_subset("vt", "gen1", v["specs"], resolve=False)
    st = gen1["assignment"]["train"][0]
    rows, deleted = [], {}
    for kind in DERIVED:
        for f in sorted((v["vd"] / kind / st).glob("*.npz")):
            with np.load(f) as d:
                rows.append({"path": f"{kind}/{st}/{f.name}", "kind": kind, "stand_id": st,
                             "sample_id": str(d["sample_id"]), "n_points": int(d["n_points"]),
                             "total_lai": repr(float(d["total_lai"])), "size": f.stat().st_size})
            deleted[f"{kind}/{st}/{f.name}"] = f.read_bytes()
            f.unlink()                                  # removed: gone and not listed
    if tamper == "size":
        rows[0]["size"] += 1
    elif tamper == "n_points":
        rows[0]["n_points"] += 1
    _rerecord(v)
    _freeze_subset(v, "gen1")
    _freeze(v, rows)
    assert _vj(v)["spec"]["lifecycle"] == "frozen"
    assert SUB.verify_subset(L.DatasetRef("vt", "gen1", v["root"]), v["specs"]).ok     # as v1 verifies
    return {"stand": st, "rows": rows, "deleted": deleted, "lists": json.loads(
        L.DatasetRef("vt", "gen1", v["root"]).splits_file.read_text())["files"]}


def _unfreeze_by_hand(v) -> None:
    """The state version-unfreeze leaves (lifecycle built in the spec file and VERSION.json), without the command:
    the build, oracle and pack rules are tested on their own."""
    _rewrite_version(v, lambda s: s.__setitem__("lifecycle", "built"))


def _regenerate(v, tmp_path: Path, monkeypatch, stand: str, *, kinds=DERIVED) -> list[int]:
    """augment-rotate / augment-thin of one stand (the stages that regenerate v1's missing copies)."""
    monkeypatch.setattr(S, "SPECS_ROOT", v["specs"])
    rcs = []
    for kind in kinds:
        mod, block = ("augment_rotate", "rotate") if kind == "samples_rotated" else ("augment_thin", "thinning")
        cfg = tmp_path / f"{mod}.yaml"
        cfg.write_text(yaml.safe_dump({"dataset": {"version": "vt", "root": str(v["root"])},
                                       block: {"enabled": True, "num_workers": 1}}))
        rcs.append(_stage(mod, ["--config", str(cfg), "--log-dir", str(tmp_path / f"log_{mod}"), "--stands", stand],
                          monkeypatch))
    return rcs


def _unfreeze(v, *extra: str) -> int:
    return run("version-unfreeze", *common(v), *extra)


def _pack(v, tmp_path: Path, monkeypatch, subset: str, *splits: str) -> int:
    from dl_lidar_lai.cli import pack_zarr as PZ

    cfg = tmp_path / f"pack_{subset}.yaml"
    cfg.write_text(yaml.safe_dump({"dataset": {"version": "vt", "subset": subset, "root": str(v["root"])}}))
    argv = ["pack_zarr", "--config", str(cfg), "--specs-root", str(v["specs"]), "--log-dir", str(tmp_path / "lg"),
            "--workers", "1"] + (["--splits", *splits] if splits else [])
    monkeypatch.setattr(sys, "argv", argv)
    return PZ.main()


# --------------------------------------------------------------------------------------------------------------------
# version-unfreeze
# --------------------------------------------------------------------------------------------------------------------
def test_unfreeze_is_a_dry_run_by_default_and_writes_nothing(version, tmp_path):
    v = version
    _v1_like(v)
    before = _snapshot(v["root"], v["specs"])
    rep = tmp_path / "dry.json"
    assert _unfreeze(v, "--report", str(rep)) == 0
    assert _unfreeze(v, "--dry-run") == 0
    assert _snapshot(v["root"], v["specs"]) == before                  # not even the version lock
    r = json.loads(rep.read_text())
    assert r["action"] == "dry-run" and r["state"] == "apply" and r["blockers"] == []
    assert r["lifecycle"] == {"from": "frozen", "to": "built", "now": {"VERSION.json": "frozen", "spec": "frozen"}}
    assert r["subsets"] == {"gen1": "frozen"}
    assert [w["path"] for w in r["writes"]] == ["VERSION.json", str(v["specs"] / "vt.yaml")]
    assert r["writes"][1]["lifecycle_line_only"] and r["payload_written"] == 0
    assert r["event"]["previous_lifecycle"] == "frozen" and r["event"]["event"] == "version unfrozen"


def test_unfreeze_apply_moves_the_version_to_built_and_keeps_payload_and_frozen_subsets(version):
    v = version
    _v1_like(v)
    vp = v["specs"] / "vt.yaml"
    old_spec, old_vj = vp.read_bytes(), _vj(v)
    payload = _payload(v)
    checks = {n: (v["vd"] / n).read_bytes() for n in (B.FILES_FILE, B.RECORDS_FILE)}
    subset_dir = _snapshot(L.DatasetRef("vt", "gen1", v["root"]).subset_dir)
    assert _unfreeze(v, "--apply") == 2                               # --reason is required
    assert vp.read_bytes() == old_spec and _vj(v) == old_vj
    assert _unfreeze(v, "--apply", "--reason", "test: v1 buildable again") == 0
    new_spec = vp.read_bytes()
    assert new_spec == old_spec.replace(b"\nlifecycle: frozen\n", b"\nlifecycle: built\n")   # only that line
    vj = _vj(v)
    assert vj["spec"]["lifecycle"] == "built" and vj["spec_sha256"] == hashlib.sha256(new_spec).hexdigest()
    assert S.same_spec(vj["spec"], S.parse_version(new_spec))
    assert vj["contract_sha256"] == old_vj["contract_sha256"] and vj["spec"]["integrity"] == old_vj["spec"]["integrity"]
    assert vj["subsets"] == old_vj["subsets"] and vj["kinds"] == old_vj["kinds"]
    ev = vj["append_log"][-1]
    assert len(vj["append_log"]) == len(old_vj["append_log"]) + 1
    assert (ev["event"], ev["reason"], ev["previous_lifecycle"], ev["lifecycle"]) == (
        "version unfrozen", "test: v1 buildable again", "frozen", "built")
    assert ev["user"] and ev["utc"] and ev["previous_spec_sha256"] == old_vj["spec_sha256"]
    assert ev["subsets_kept_frozen"] == ["gen1"]
    # no payload, no checks file, no subset file touched; no journal left; the records still match the tree
    assert _payload(v) == payload and {n: (v["vd"] / n).read_bytes() for n in checks} == checks
    assert _snapshot(L.DatasetRef("vt", "gen1", v["root"]).subset_dir) == subset_dir
    assert B.read_journal(_vref(v)) is None and B.verify_version_records(_vref(v), rehash=True) == []
    # the frozen subset stays frozen and verifies in the built version (its deleted entries are in the oracle)
    assert S.load_subset("vt", "gen1", v["specs"], resolve=False)["lifecycle"] == "frozen"
    rep = SUB.verify_subset(L.DatasetRef("vt", "gen1", v["root"]), v["specs"])
    assert rep.ok and any("absent and all in the regeneration oracle" in c["detail"] for c in rep.checks)
    # a second apply changes nothing
    assert _unfreeze(v, "--apply", "--reason", "again") == 0
    assert _vj(v) == vj and vp.read_bytes() == new_spec


def test_a_built_version_holds_frozen_subsets_and_a_frozen_one_only_frozen(version):
    v = version
    _v1_like(v)
    assert _unfreeze(v, "--apply", "--reason", "t") == 0
    assert S.load_subset("vt", "gen1", v["specs"])["lifecycle"] == "frozen"
    draft_base(v, "new1")                                              # a draft subset in the built version
    vp = v["specs"] / "vt.yaml"
    d = yaml.safe_load(vp.read_text())
    d["lifecycle"] = "frozen"
    vp.write_bytes(B.dump_spec_like(vp, d))
    with pytest.raises(S.SpecError, match="frozen"):
        S.load_subset("vt", "new1", v["specs"])                        # a frozen version holds frozen subsets only


@pytest.mark.parametrize("case", ["never frozen", "sealed", "specs in git", "spec differs", "foreign journal",
                                  "real data root"])
def test_unfreeze_refusals_write_nothing(version, tmp_path, monkeypatch, case):
    v = version
    if case != "never frozen":
        _v1_like(v)
    argv = ["--apply", "--reason", "t"]
    if case == "real data root":
        with pytest.raises(B.Refused, match="smoke/test"):             # refused before the real data is read
            B.version_unfreeze(L.DatasetRef("v1", root=Path(L.LEGACY_DATA_PREFIXES[0])),
                               specs_root=v["specs"], reason="t", apply=True)
        return
    if case == "sealed":
        os.chmod(v["vd"], 0o2555)
    elif case == "spec differs":
        vp = v["specs"] / "vt.yaml"
        d = yaml.safe_load(vp.read_text())
        d["label"] = "another label"
        vp.write_bytes(B.dump_spec_like(vp, d))
    elif case == "foreign journal":
        B.replace_record(B.journal_path(_vref(v)), B.json_bytes({"key": "subset build vt/x", "pid": 1}))
    before = _snapshot(v["root"], v["specs"])
    try:
        if case == "specs in git":                                     # no --specs-root: the specs in git
            monkeypatch.delenv(S.SPECS_ROOT_ENV, raising=False)
            a = ["--version", "vt", "--root", str(v["root"]), "--log-dir", str(tmp_path / "lg")]
            assert run("version-unfreeze", *a, *argv) == 3
            git = B.GIT_SPECS_ROOT
            assert not (git / "vt.yaml").exists()
        else:
            assert _unfreeze(v, *argv) == 3
            if case in ("sealed", "foreign journal"):
                rep = tmp_path / "dry.json"                            # the dry run names the blocker, exit 3
                assert _unfreeze(v, "--report", str(rep)) == 3
                blockers = " ".join(json.loads(rep.read_text())["blockers"])
                assert {"sealed": "sealed", "foreign journal": "did not finish"}[case] in blockers
        assert _snapshot(v["root"], v["specs"]) == before
    finally:
        os.chmod(v["vd"], 0o2755)


def test_an_interrupted_unfreeze_is_finished_by_running_it_again(version, monkeypatch):
    v = version
    _v1_like(v)
    real = B.write_spec_file

    def killed(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(B, "write_spec_file", killed)
    with pytest.raises(KeyboardInterrupt):
        B.version_unfreeze(_vref(v), specs_root=v["specs"], reason="t", apply=True)
    monkeypatch.setattr(B, "write_spec_file", real)
    assert _vj(v)["spec"]["lifecycle"] == "built"
    assert S.load_version("vt", v["specs"])["lifecycle"] == "frozen"   # VERSION.json first, the spec file is left
    draft = SUB.verify_subset(L.DatasetRef("vt", "gen1", v["root"]), v["specs"])
    assert not draft.ok                                                 # the two copies disagree until it is finished
    res = B.version_unfreeze(_vref(v), specs_root=v["specs"], reason="t", apply=True)
    assert res["action"] == "finished" and S.load_version("vt", v["specs"])["lifecycle"] == "built"
    vj = _vj(v)
    assert sum(e.get("event") == "version unfrozen" for e in vj["append_log"]) == 1
    assert vj["spec_sha256"] == hashlib.sha256((v["specs"] / "vt.yaml").read_bytes()).hexdigest()
    assert SUB.verify_subset(L.DatasetRef("vt", "gen1", v["root"]), v["specs"]).ok


# --------------------------------------------------------------------------------------------------------------------
# new subsets: oracle gaps are refused (never skipped), regenerated files match their rows, new payload is added
# --------------------------------------------------------------------------------------------------------------------
def test_a_new_subset_refuses_absent_oracle_files_and_builds_once_they_are_regenerated(version, tmp_path, monkeypatch):
    v = version
    g = _v1_like(v)
    _unfreeze_by_hand(v)
    draft_base(v, "new1")                                     # the same rule, seed and ratios as gen1
    ref = L.DatasetRef("vt", "new1", v["root"])
    before = _snapshot(v["root"])
    for extra in (["--dry-run"], []):
        rep = tmp_path / "r.json"
        assert run("build", *common(v), "--subset", "new1", "--report", str(rep), *extra) == 3
        err = json.loads(rep.read_text())["error"]
        for word in ("samples_rotated", "samples_thinned", "dl-lidar-lai-augment-rotate", "dl-lidar-lai-augment-thin",
                     g["stand"], "regeneration oracle", "nothing was written"):
            assert word in err
    assert _snapshot(v["root"]) == before and not ref.subset_dir.exists()
    assert S.load_subset("vt", "new1", v["specs"], resolve=False)["lifecycle"] == "draft"
    # a subset without the deleted kinds builds as in v2
    assert run("draft", *common(v), "--subset", "orig", "--rule", "foliage_pct <= 75", "--label", "originals",
               "--ratios", "0.5,0.25,0.25", "--variants", "samples", "--write") == 0
    assert run("build", *common(v), "--subset", "orig") == 0
    # regenerated (each file checked against its oracle row): the new subset lists exactly what gen1 lists
    assert _regenerate(v, tmp_path, monkeypatch, g["stand"]) == [0, 0]
    assert {p: (v["vd"] / p).read_bytes() for p in g["deleted"]} == g["deleted"]
    assert run("build", *common(v), "--subset", "new1") == 0
    assert json.loads(ref.splits_file.read_text())["files"] == g["lists"]
    assert SUB.verify_subset(ref, v["specs"]).ok and SUB.verify_subset(L.DatasetRef("vt", "gen1", v["root"]),
                                                                       v["specs"]).ok
    assert B.verify_version_records(_vref(v), rehash=True) == []


def test_a_zshift_child_of_a_frozen_parent_refuses_its_parents_oracle_gaps(version, tmp_path, monkeypatch):
    v = version
    g = _v1_like(v)
    _unfreeze_by_hand(v)
    gen1 = S.load_subset("vt", "gen1", v["specs"], resolve=False)
    write_child(v, gen1, name="gen1_zs")
    before = _snapshot(v["root"])
    rep = tmp_path / "r.json"
    assert run("build", *common(v), "--subset", "gen1_zs", "--workers", "1", "--report", str(rep)) == 3
    err = json.loads(rep.read_text())["error"]
    assert "samples_rotated" in err and "dl-lidar-lai-augment-rotate" in err and g["stand"] in err
    assert _snapshot(v["root"]) == before and _zs_files(v["vd"]) == []     # no z-shift file computed
    # once the parent's entries exist: built; its z-shift copies are not in the oracle, so new payload as in v2
    assert _regenerate(v, tmp_path, monkeypatch, g["stand"]) == [0, 0]
    assert run("build", *common(v), "--subset", "gen1_zs", "--workers", "1") == 0
    zs = _zs_files(v["vd"])
    assert zs and not set(zs) & B.regeneration_oracle(_vref(v))
    assert set(zs) <= set(B.read_files(v["vd"] / B.FILES_FILE))
    assert SUB.verify_subset(L.DatasetRef("vt", "gen1_zs", v["root"]), v["specs"]).ok
    assert B.verify_version_records(_vref(v), rehash=True) == []


@pytest.mark.parametrize("tamper", [None, "size", "n_points"])
def test_regenerated_oracle_files_must_match_their_row_in_a_built_version(version, tmp_path, monkeypatch, tamper):
    v = version
    g = _v1_like(v, tamper=tamper)
    _unfreeze_by_hand(v)
    records = {n: (v["vd"] / n).read_bytes() for n in (B.FILES_FILE, B.RECORDS_FILE, "VERSION.json")}
    if tamper:
        with pytest.raises(B.BuildError, match="differ from the regeneration oracle"):
            _regenerate(v, tmp_path, monkeypatch, g["stand"], kinds=("samples_rotated",))
        assert {n: (v["vd"] / n).read_bytes() for n in records} == records          # nothing recorded
        assert not (v["vd"] / "samples_rotated" / "samples_rotated_index.parquet").exists()   # no union index row
        return
    assert _regenerate(v, tmp_path, monkeypatch, g["stand"]) == [0, 0]
    assert _vj(v)["spec"]["lifecycle"] == "built"
    assert set(g["deleted"]) <= set(B.read_files(v["vd"] / B.FILES_FILE))
    assert B.verify_version_records(_vref(v), rehash=True) == []


@pytest.mark.parametrize("tamper", [None, "size"])
def test_zshift_files_of_the_oracle_are_computed_by_the_build_and_must_match_their_row(version, tmp_path, tamper):
    import shutil

    from dl_lidar_lai.preprocessing import zshift as Z

    v = version
    draft_base(v, "p")
    assert run("build", *common(v), "--subset", "p") == 0
    parent = S.load_subset("vt", "p", v["specs"], resolve=False)
    # the files the child's plan computes, made in plain copies of the version and the specs (their oracle rows)
    probe_root, probe_specs = tmp_path / "probe", tmp_path / "probe_specs"
    shutil.copytree(v["root"], probe_root)
    shutil.copytree(v["specs"], probe_specs)
    write_child(dict(v, specs=probe_specs), parent, name="c")
    ctx = SUB.load_ctx(L.DatasetRef("vt", "c", probe_root), probe_specs)
    plan = SUB.make_plan(ctx, SUB.read_raw_lists(probe_root / "vt" / "subsets" / "p" / L.SPLITS_FILE))
    thin, angles, seed = SUB.derived_params(ctx)
    done = Z.compute_zshift(probe_root / "vt", plan, thin_pcts=thin, angles=angles, seed=seed,
                            bin_height_m=ctx.bin_height_m, workers=1)
    rows = []
    for w in done["written"]:
        with np.load(probe_root / "vt" / w["path"]) as d:
            rows.append({"path": w["path"], "kind": w["path"].split("/")[0], "stand_id": str(d["stand_id"]),
                         "sample_id": str(d["sample_id"]), "n_points": int(d["n_points"]),
                         "zshift_m": int(round(float(d[Z.ZSHIFT_KEY]))), "size": w["size"]})
    assert rows
    if tamper:
        rows[-1]["size"] += 1
    _freeze(v, rows)                                   # an oracle of deleted z-shift copies (v1 has 21,856)
    _unfreeze_by_hand(v)
    write_child(v, parent, name="c")
    records = {n: (v["vd"] / n).read_bytes() for n in (B.FILES_FILE, B.RECORDS_FILE, "VERSION.json")}
    ref = L.DatasetRef("vt", "c", v["root"])
    if tamper:
        assert run("build", *common(v), "--subset", "c", "--workers", "1") == 2
        assert {n: (v["vd"] / n).read_bytes() for n in records} == records         # nothing recorded
        assert not ref.subset_dir.exists() and not list(v["vd"].glob("samples_zshift*/*_index.parquet"))
        return
    assert run("build", *common(v), "--subset", "c", "--workers", "1") == 0
    for r in rows:
        assert (v["vd"] / r["path"]).read_bytes() == (probe_root / "vt" / r["path"]).read_bytes()
    assert SUB.verify_subset(ref, v["specs"]).ok and B.verify_version_records(_vref(v), rehash=True) == []


def test_existing_payload_is_never_rewritten_in_a_built_version_with_an_oracle(version, tmp_path, monkeypatch):
    v = version
    g = _v1_like(v)
    _unfreeze_by_hand(v)
    assert _regenerate(v, tmp_path, monkeypatch, g["stand"]) == [0, 0]
    payload = _payload(v)
    assert _regenerate(v, tmp_path, monkeypatch, g["stand"]) == [0, 0]          # a re-run keeps every file
    assert _payload(v) == payload
    f = v["vd"] / next(iter(g["deleted"]))
    with pytest.raises(B.PublishExists):
        B.publish_bytes(f, b"other bytes")
    assert B.sha256_file(f) == payload[f.relative_to(v["vd"]).as_posix()][1]


# --------------------------------------------------------------------------------------------------------------------
# pack-zarr: a frozen subset of a built version gets new stores only, once every entry exists
# --------------------------------------------------------------------------------------------------------------------
def test_pack_gives_a_frozen_subset_new_stores_only(version, tmp_path, monkeypatch):
    from dl_lidar_lai.data import pack_zarr as P

    v = version
    g = _v1_like(v)
    ref = L.DatasetRef("vt", "gen1", v["root"])
    assert _pack(v, tmp_path, monkeypatch, "gen1") == 2                          # a frozen version: never in place
    assert not ref.zarr_dir.exists()
    _unfreeze_by_hand(v)
    before = _snapshot(v["root"], dir_mtimes=False)
    assert _pack(v, tmp_path, monkeypatch, "gen1", "train") == 2                # its train list has deleted entries
    assert _snapshot(v["root"], dir_mtimes=False) == before and B.read_journal(_vref(v)) is None
    assert _pack(v, tmp_path, monkeypatch, "gen1", "test") == 0                 # the test list is complete
    assert _regenerate(v, tmp_path, monkeypatch, g["stand"]) == [0, 0]
    assert _pack(v, tmp_path, monkeypatch, "gen1", "train", "val") == 0
    info = {s: ref.store_info(s).read_bytes() for s in L.SPLITS}
    assert _pack(v, tmp_path, monkeypatch, "gen1", "test") == 2                 # an existing store stays
    with B.version_lock(_vref(v)):
        with pytest.raises(P.PackError, match="never replaced"):
            P.pack_subset(ref, ["test"], lock_held=True, replace=True)
    assert {s: ref.store_info(s).read_bytes() for s in L.SPLITS} == info
    assert S.load_subset("vt", "gen1", v["specs"], resolve=False)["lifecycle"] == "frozen"
    assert _vj(v)["subsets"]["gen1"]["lifecycle"] == "frozen"
    rep = SUB.verify_subset(ref, v["specs"], check_stores=True)
    assert rep.ok and sum(c["check"] == "stores" and "content sha256" in c["detail"] for c in rep.checks) == 3
    assert B.verify_version_records(_vref(v), rehash=True) == []


# --------------------------------------------------------------------------------------------------------------------
# oracle reads, the half-unfrozen state, the lifecycle line, the 'done' state, recover (lists, never deletes), the
# fixed integrity pins
# --------------------------------------------------------------------------------------------------------------------
def _count_oracle_loads(monkeypatch) -> dict:
    n = {"loads": 0}
    real = B._load_oracle

    def counted(*a, **k):
        n["loads"] += 1
        return real(*a, **k)

    monkeypatch.setattr(B, "_load_oracle", counted)
    B._ORACLE_CACHE.clear()
    return n


def test_the_oracle_is_read_once_per_call_not_once_per_file(version, tmp_path, monkeypatch):
    v = version
    g = _v1_like(v)
    _unfreeze_by_hand(v)
    n = _count_oracle_loads(monkeypatch)
    assert _regenerate(v, tmp_path, monkeypatch, g["stand"]) == [0, 0]   # 2 stage calls over 16 oracle files
    assert len(g["deleted"]) == 16 and 1 <= n["loads"] <= 2              # the oracle is read at most twice
    B._ORACLE_CACHE.clear()
    n["loads"] = 0
    B.check_regenerated(_vref(v), sorted(g["deleted"]), _vj(v))         # 16 files, each checked against its row
    assert n["loads"] == 1


@pytest.mark.parametrize("case", ["specs folder read-only", "spec file hard-linked", "VERSION.json hard-linked"])
def test_the_apply_checks_both_targets_before_its_first_write(version, tmp_path, case):
    v = version
    _v1_like(v)
    vp = v["specs"] / "vt.yaml"
    if case == "spec file hard-linked":
        os.link(vp, tmp_path / "vt.yaml.second_name")
    elif case == "VERSION.json hard-linked":
        os.link(v["vd"] / "VERSION.json", tmp_path / "VERSION.json.second_name")
    mode = stat.S_IMODE(os.stat(v["specs"]).st_mode)
    before = _snapshot(v["root"], v["specs"])
    if case == "specs folder read-only":                 # VERSION.json written, then the spec write fails
        os.chmod(v["specs"], 0o555)
    try:
        rep = tmp_path / "dry.json"
        assert _unfreeze(v, "--report", str(rep)) == 3
        blockers = " ".join(json.loads(rep.read_text())["blockers"])
        assert ("not writable" if case == "specs folder read-only" else "has 2 names") in blockers
        assert _unfreeze(v, "--apply", "--reason", "t") == 3
    finally:
        os.chmod(v["specs"], mode)
    assert _snapshot(v["root"], v["specs"]) == before                    # nothing written, no journal
    assert _vj(v)["spec"]["lifecycle"] == "frozen"


def test_writers_refuse_a_half_unfrozen_version_and_a_rerun_finishes_it(version, tmp_path, monkeypatch):
    v = version
    g = _v1_like(v)
    real = B.write_spec_file

    def disk_full(*a, **k):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(B, "write_spec_file", disk_full)                 # VERSION.json written, the spec write fails
    assert _unfreeze(v, "--apply", "--reason", "t") == 2
    monkeypatch.setattr(B, "write_spec_file", real)
    assert _vj(v)["spec"]["lifecycle"] == "built" and S.load_version("vt", v["specs"])["lifecycle"] == "frozen"
    assert B.read_journal(_vref(v)) is None                              # the half state, without a journal
    rep = tmp_path / "dry.json"
    assert _unfreeze(v, "--report", str(rep)) == 0
    r = json.loads(rep.read_text())
    assert r["state"] == "finish" and [w["path"] for w in r["writes"]] == [str(v["specs"] / "vt.yaml")]
    assert r["lifecycle"] == {"from": "frozen", "to": "built", "now": {"VERSION.json": "built", "spec": "frozen"}}
    # every writer refuses before its first write and names the fix
    before = _snapshot(v["root"], v["specs"])
    with pytest.raises(B.Refused, match="version-unfreeze --version vt --apply"):
        _regenerate(v, tmp_path, monkeypatch, g["stand"], kinds=("samples_rotated",))
    assert _pack(v, tmp_path, monkeypatch, "gen1", "test") == 2
    rr = tmp_path / "draft.json"
    assert run("draft", *common(v), "--subset", "new9", "--rule", "foliage_pct <= 75", "--label", "x", "--write",
               "--report", str(rr)) == 3
    assert "version-unfreeze" in json.loads(rr.read_text())["error"]
    assert _snapshot(v["root"], v["specs"]) == before and B.read_journal(_vref(v)) is None
    # the re-run finishes it (no journal needed): one event, both copies built, the writers run again
    assert _unfreeze(v, "--apply", "--reason", "t", "--report", str(tmp_path / "fin.json")) == 0
    assert json.loads((tmp_path / "fin.json").read_text())["action"] == "finished"
    vj = _vj(v)
    assert sum(e.get("event") == "version unfrozen" for e in vj["append_log"]) == 1
    assert S.load_version("vt", v["specs"])["lifecycle"] == "built"
    assert vj["spec_sha256"] == hashlib.sha256((v["specs"] / "vt.yaml").read_bytes()).hexdigest()
    assert _regenerate(v, tmp_path, monkeypatch, g["stand"], kinds=("samples_rotated",)) == [0]


def test_the_apply_refuses_unless_only_the_lifecycle_line_changes(version, tmp_path):
    v = version
    _v1_like(v)
    vp = v["specs"] / "vt.yaml"
    raw = vp.read_bytes()
    vp.write_bytes(raw.replace(b"\nlifecycle: frozen\n", b"\nlifecycle: frozen\n# a note kept in git\n"))
    before = _snapshot(v["root"], v["specs"])
    rep = tmp_path / "dry.json"
    assert _unfreeze(v, "--report", str(rep)) == 3
    r = json.loads(rep.read_text())
    assert r["writes"][-1]["lifecycle_line_only"] is False
    assert any("more than its 'lifecycle:' line" in b for b in r["blockers"])
    assert _unfreeze(v, "--apply", "--reason", "t") == 3
    assert _snapshot(v["root"], v["specs"]) == before and b"a note kept in git" in vp.read_bytes()
    vp.write_bytes(raw)                                                  # the comment removed: the apply runs
    assert _unfreeze(v, "--apply", "--reason", "t") == 0


def test_a_done_unfreeze_takes_no_lock_and_writes_nothing(version):
    v = version
    _v1_like(v)
    assert _unfreeze(v, "--apply", "--reason", "t") == 0
    before = _snapshot(v["root"], v["specs"])
    with B.version_lock(_vref(v)):                                       # another builder holds the lock
        assert _unfreeze(v, "--apply", "--reason", "again") == 0
        assert _unfreeze(v) == 0
    assert _snapshot(v["root"], v["specs"]) == before


def test_recover_lists_the_unrecorded_files_of_a_failed_regeneration_and_never_deletes_them(version, tmp_path,
                                                                                             monkeypatch):
    v = version
    g = _v1_like(v, tamper="size")
    _unfreeze_by_hand(v)
    with pytest.raises(B.BuildError, match="differ from the regeneration oracle"):
        _regenerate(v, tmp_path, monkeypatch, g["stand"], kinds=("samples_rotated",))
    ref = _vref(v)
    j = B.read_journal(ref)
    assert j["key"].startswith("augment-rotate") and j["started"]
    rot = sorted(p for p in g["deleted"] if p.startswith("samples_rotated/"))
    hand = v["vd"] / "samples" / "HANDCOPY_not_from_the_build.npz"       # a file the build did not write
    hand.write_bytes(b"precious")
    records = {n: (v["vd"] / n).read_bytes() for n in (B.FILES_FILE, B.RECORDS_FILE, "VERSION.json")}
    before = _snapshot(v["root"], v["specs"])
    rep = tmp_path / "r.json"
    assert run("recover", *common(v), "--report", str(rep)) == 1         # listed, nothing removed
    r = json.loads(rep.read_text())
    assert r["unrecorded"] == sorted(rot + ["samples/HANDCOPY_not_from_the_build.npz"]) and not r["journal_removed"]
    assert _snapshot(v["root"], v["specs"]) == before
    with pytest.raises(SystemExit):                                      # no automatic deletion path
        run("recover", *common(v), "--remove-unrecorded")
    assert _snapshot(v["root"], v["specs"]) == before
    # the manual way (docs/DATA.md §5): remove exactly the build's files, then recover drops the journal
    for p in rot:
        os.unlink(v["vd"] / p)
    assert run("recover", *common(v)) == 1 and hand.exists()             # the hand copy is still reported
    hand.unlink()
    assert run("recover", *common(v)) == 0 and B.read_journal(ref) is None
    assert {n: (v["vd"] / n).read_bytes() for n in records} == records
    assert B.verify_version_records(ref, rehash=True) == []


def _drop_oracle_pin(v) -> Path:
    vp = v["specs"] / "vt.yaml"
    d = yaml.safe_load(vp.read_text())
    d["integrity"].pop("regeneration_oracle")
    vp.write_bytes(B.dump_spec_like(vp, d))
    return vp


def test_a_spec_file_without_the_oracle_pin_is_refused_by_every_writer(version, tmp_path, monkeypatch):
    v = version
    g = _v1_like(v)
    _unfreeze_by_hand(v)
    draft_base(v, "n3")
    pin = _vj(v)["spec"]["integrity"]["regeneration_oracle"]
    vp = _drop_oracle_pin(v)                                             # the spec file lost the oracle pin
    ref = _vref(v)
    why = B.spec_disagreement(ref, _vj(v), S.parse_version(vp.read_bytes()), vp)
    assert why and "regeneration_oracle" in why
    before = _snapshot(v["root"], dir_mtimes=False)
    assert _pack(v, tmp_path, monkeypatch, "gen1", "test") == 2         # refused: the pin is never dropped
    with pytest.raises(B.Refused, match="regeneration_oracle"):
        _regenerate(v, tmp_path, monkeypatch, g["stand"], kinds=("samples_rotated",))
    assert run("build", *common(v), "--subset", "n3") == 3
    # the resume path, where the stage CLIs and subset build skip their own integrity check
    for key, call in (("augment-rotate vt", lambda: _regenerate(v, tmp_path, monkeypatch, g["stand"],
                                                                kinds=("samples_rotated",))),
                      ("subset build vt/n3", lambda: run("build", *common(v), "--subset", "n3"))):
        B.replace_record(B.journal_path(ref), B.json_bytes({"key": key, "pid": 1, "started": "x", "resumes": 0,
                                                            "at_start": B._records_state(ref)}))
        try:
            assert call() == 3
        except B.Refused as e:
            assert "regeneration_oracle" in str(e)
        os.unlink(B.journal_path(ref))
    records = {n: (v["vd"] / n).read_bytes() for n in (B.FILES_FILE, B.RECORDS_FILE, "VERSION.json")}
    with pytest.raises(B.Refused, match="regeneration_oracle"):          # additive_update, before any record write
        B.additive_update(ref, written={}, event={"event": "t"}, version_spec_path=vp)
    assert {n: (v["vd"] / n).read_bytes() for n in records} == records
    assert _vj(v)["spec"]["integrity"]["regeneration_oracle"] == pin
    assert _snapshot(v["root"], dir_mtimes=False) == before              # nothing written by any writer


def test_additive_update_takes_the_oracle_pin_from_version_json_never_from_the_spec_file(version, monkeypatch):
    v = version
    _v1_like(v)
    _unfreeze_by_hand(v)
    pin = _vj(v)["spec"]["integrity"]["regeneration_oracle"]
    vp = _drop_oracle_pin(v)
    monkeypatch.setattr(S, "additive_spec_problems", lambda a, b: [])    # even if a check were bypassed
    B.additive_update(_vref(v), written={}, event={"event": "t"}, version_spec_path=vp)
    assert _vj(v)["spec"]["integrity"]["regeneration_oracle"] == pin
    assert S.parse_version(vp.read_bytes())["integrity"]["regeneration_oracle"] == pin
    assert B.regeneration_oracle(_vref(v))                               # the oracle checks stay on
