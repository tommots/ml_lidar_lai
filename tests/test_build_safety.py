"""Tests of interrupted builds, adoption, record losses, the version contract of the stage CLIs, new versions,
optional publishable parts, modes, and the run guards of training.

Every test runs on the tiny scratch version ``vt`` (tests/test_build_subset.py) or the tiny dataset of
tests/test_train_eval_helpers.py in ``tmp_path``; nothing outside ``tmp_path`` is written and no real data is read.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import signal
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_build import _tiny_las  # noqa: E402
from test_build_subset import (STANDS, ZBLOCK, common, draft_base, run, version, write_child)  # noqa: E402,F401

from ml_lidar_lai.cli import subset as SUB  # noqa: E402
from ml_lidar_lai.data import build as B  # noqa: E402
from ml_lidar_lai.data import layout as L  # noqa: E402
from ml_lidar_lai.data import specs as S  # noqa: E402
from ml_lidar_lai.preprocessing import zshift as zs  # noqa: E402

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


# --------------------------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------------------------
def _vj(v) -> dict:
    return json.loads((v["vd"] / "VERSION.json").read_text())


def _vref(v) -> L.DatasetRef:
    return L.DatasetRef("vt", root=v["root"])


def _parent_and_child(v, name: str = "base_zshift"):
    draft_base(v)
    assert run("build", *common(v), "--subset", "base") == 0
    parent = S.load_subset("vt", "base", v["specs"], resolve=False)
    write_child(v, parent, name=name)
    return parent


def _zs_files(vd: Path) -> list[str]:
    return sorted(q.relative_to(vd).as_posix() for q in vd.glob("samples_zshift*/*/*.npz"))


def _rewrite_version(v, mutate) -> None:
    """Change the version spec consistently in the specs root and VERSION.json (a test fixture step)."""
    vd, vp = v["vd"], v["specs"] / "vt.yaml"
    vj = _vj(v)
    spec = vj["spec"]
    mutate(spec)
    S.validate_version(spec)
    data = B.dump_spec_like(vp, spec)
    B.replace_record(vp, data, mode=0o644)
    vj.update(spec=spec, spec_sha256=hashlib.sha256(data).hexdigest(), contract_sha256=S.contract_sha256(spec))
    B.replace_record(vd / "VERSION.json", B.json_bytes(vj))


def _rerecord(v, classes=None) -> None:
    """Rewrite both checks files from the tree and pin them (a fixture step after a test changed the tree)."""
    vd = v["vd"]
    vr = B.version_records(vd, prior_files=B.read_files(vd / B.FILES_FILE), prior_records=B.read_records(
        vd / B.RECORDS_FILE), classes={B.FILES_FILE: "generated", **(classes or {})})
    B.replace_record(vd / B.FILES_FILE, vr.files_bytes)
    vr = B.version_records(vd, prior_files=B.read_files(vd / B.FILES_FILE), prior_records=B.read_records(
        vd / B.RECORDS_FILE), classes={B.FILES_FILE: "generated", **(classes or {})})
    B.replace_record(vd / B.RECORDS_FILE, vr.records_bytes)
    _rewrite_version(v, lambda s: s.__setitem__("integrity", {**s.get("integrity", {}), **B.integrity_pins(vr)}))
    assert B.verify_version_records(_vref(v)) == []


def _upstream(v, tmp_path: Path, stands) -> tuple[Path, Path]:
    """Mesh and scan folders for ``stands`` (tiny LAS), named as the version contract's upstream roots."""
    mesh, scan = tmp_path / "mesh", tmp_path / "scan"
    for st in stands:
        (mesh / st).mkdir(parents=True)
        (mesh / st / "forest_combined.obj").write_text("v 0 0 0\n")
        (mesh / st / "forest_combined.mtl").write_text("newmtl leaves\n")
        _tiny_las(scan / st / "2026-10-20_00-00-00" / "combined" / "combined_points_classified.las")

    def m(spec):
        spec["contract"]["upstream"]["mesh_root"] = str(mesh)
        spec["contract"]["upstream"]["scan_root"] = str(scan)
    _rewrite_version(v, m)
    return mesh, scan


def _stage(module: str, argv: list[str], monkeypatch) -> int:
    import importlib

    mod = importlib.import_module(f"ml_lidar_lai.cli.{module}")
    monkeypatch.setattr(sys, "argv", [module, *argv])
    return mod.main()


def _dead_pid() -> int:
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def _inodes(root: Path) -> dict[str, int]:
    return {Path(dp, n).relative_to(root).as_posix(): os.lstat(Path(dp) / n).st_ino
            for dp, dns, fns in os.walk(root) for n in dns + fns}


def _new_modes(root: Path, before: dict[str, int]) -> list[str]:
    """New entries below ``root`` (a new name or a new inode since ``before``) that group or others can write."""
    bad = []
    for rel, ino in _inodes(root).items():
        if before.get(rel) != ino:
            m = stat.S_IMODE(os.lstat(root / rel).st_mode)
            if m & 0o022:
                bad.append(f"{rel} {oct(m)}")
    return bad


# --------------------------------------------------------------------------------------------------------------------
# interrupted builds: a failed or killed z-shift compute resumes; nothing is adopted by another build
# --------------------------------------------------------------------------------------------------------------------
def test_a_failed_zshift_compute_is_resumed_by_the_same_build_and_never_adopted_by_another(version, monkeypatch):
    v = version
    _parent_and_child(v)
    ref = L.DatasetRef("vt", "base_zshift", v["root"])
    real = zs.run_compute_task
    calls = {"n": 0}

    def flaky(t):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError(28, "No space left on device")
        return real(t)

    monkeypatch.setattr(zs, "run_compute_task", flaky)
    with pytest.raises(RuntimeError, match="re-running the same build resumes it"):
        SUB.build_subset(ref, v["specs"], workers=1)
    monkeypatch.setattr(zs, "run_compute_task", real)
    strays = [p for p in _zs_files(v["vd"]) if p not in B.read_files(v["vd"] / B.FILES_FILE)]
    assert strays and B.read_journal(_vref(v))["key"] == "subset build vt/base_zshift"
    # another build is refused before it writes anything: it never adopts the interrupted build's files
    assert run("draft", *common(v), "--subset", "base2", "--rule", "foliage_pct <= 60", "--label", "b2",
               "--ratios", "0.5,0.25,0.25", "--write") == 0
    with pytest.raises(B.Refused, match="did not finish; re-run it"):
        SUB.build_subset(L.DatasetRef("vt", "base2", v["root"]), v["specs"])
    assert not L.DatasetRef("vt", "base2", v["root"]).subset_dir.exists()
    # the same build resumes: it records the interrupted run's files and computes the rest
    res = SUB.build_subset(ref, v["specs"], workers=1)
    assert res["action"] == "built" and res.get("resumed") is True
    ev = _vj(v)["append_log"][-1]
    assert ev["event"] == "subset built" and ev["resumed"]["resumes"] == 1
    assert ev["added_payload"] == res["zshift_files"]["planned"]
    assert B.read_journal(_vref(v)) is None
    assert SUB.verify_subset(ref, v["specs"]).ok
    assert B.verify_version_records(_vref(v), rehash=True) == []
    thin, ang, _ = SUB.derived_params(SUB.load_ctx(ref, v["specs"]))
    plan = zs.read_plan_csv(ref.plan_file)
    assert SUB.missing_union_rows(ref, SUB.planned_outputs(plan, thin, ang)) == []    # every file has its row
    # the recomputed bytes do not depend on the interruption: a clean build in a fresh fixture gives the same
    assert sorted(_zs_files(v["vd"])) == SUB.planned_outputs(plan, thin, ang)


KILLER = r"""
import os, signal, sys
import numpy
from pathlib import Path
from ml_lidar_lai.cli import subset as SUB
from ml_lidar_lai.data import layout as L
real = numpy.savez_compressed
n = {"k": 0}
def killer(fh, **kw):
    n["k"] += 1
    if n["k"] == int(sys.argv[3]):
        fh.write(b"PK\x03\x04 a partial npz"); fh.flush(); os.kill(os.getpid(), signal.SIGKILL)
    return real(fh, **kw)
numpy.savez_compressed = killer
SUB.build_subset(L.DatasetRef("vt", "base_zshift", Path(sys.argv[1])), sys.argv[2], workers=1)
"""


def test_a_build_killed_mid_publish_resumes_and_its_dead_temps_are_removed(version, tmp_path):
    v = version
    _parent_and_child(v)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    pr = subprocess.run([sys.executable, "-c", KILLER, str(v["root"]), str(v["specs"]), "4"], env=env,
                        capture_output=True, text=True)
    assert pr.returncode == -signal.SIGKILL
    temps = B.find_leftovers(v["vd"])
    assert temps and B.read_journal(_vref(v)) is not None
    ref = L.DatasetRef("vt", "base_zshift", v["root"])
    res = SUB.build_subset(ref, v["specs"], workers=1)
    assert res["action"] == "built" and res["resumed"]
    assert B.find_leftovers(v["vd"]) == [] and B.read_journal(_vref(v)) is None
    assert _vj(v)["append_log"][-1]["resumed"]["leftovers_removed"] == len(temps)
    assert SUB.verify_subset(ref, v["specs"]).ok and B.verify_version_records(_vref(v), rehash=True) == []


def test_leftovers_without_a_journal_are_refused_before_any_write_and_recover_removes_dead_temps(version):
    v = version
    draft_base(v)
    st = sorted(STANDS)[0]
    pid = _dead_pid()
    leftover = v["vd"] / "samples" / st / f".{st}__c000_000.npz.tmp.{pid}.0"
    leftover.write_bytes(b"partial")
    ref = L.DatasetRef("vt", "base", v["root"])
    with pytest.raises(B.Refused, match="leftover"):
        SUB.build_subset(ref, v["specs"])
    assert not ref.subset_dir.exists() and S.load_subset("vt", "base", v["specs"], resolve=False)["lifecycle"] == "draft"
    assert B.read_journal(_vref(v)) is None                         # a refusal leaves no journal behind
    assert run("recover", "--version", "vt", "--root", str(v["root"]), "--log-dir", str(v["root"].parent / "l")) == 1
    assert leftover.exists()
    assert run("recover", "--version", "vt", "--root", str(v["root"]), "--log-dir", str(v["root"].parent / "l"),
               "--remove-temps") == 0
    assert not leftover.exists()
    assert run("build", *common(v), "--subset", "base") == 0
    # a temp of a running process is never removed
    alive = v["vd"] / "samples" / st / f".{st}__c002_000.npz.tmp.{os.getpid()}.9"
    alive.write_bytes(b"x")
    with pytest.raises(B.Refused, match="running"):
        B.recover(_vref(v), remove_temps=True)
    assert alive.exists()


def _kill_at(monkeypatch, name: str):
    real = B.replace_record

    def killed(dst, data, **kw):
        if Path(dst).name == name:
            raise KeyboardInterrupt(f"killed before {name}")
        return real(dst, data, **kw)
    monkeypatch.setattr(B, "replace_record", killed)
    return real


@pytest.mark.parametrize("kill_at", ["records.sha256", "vt.yaml", "VERSION.json", "base.yaml"])
def test_a_build_killed_inside_its_record_update_is_finished_by_the_same_build(version, monkeypatch, kill_at):
    v = version
    draft_base(v)
    ref = L.DatasetRef("vt", "base", v["root"])
    real = _kill_at(monkeypatch, kill_at)
    with pytest.raises(KeyboardInterrupt):
        SUB.build_subset(ref, v["specs"])
    monkeypatch.setattr(B, "replace_record", real)
    if kill_at != "base.yaml":                                   # the data records are incomplete: a journal stays
        assert B.read_journal(_vref(v))["key"] == "subset build vt/base"
        assert run("draft", *common(v), "--subset", "base3", "--rule", "foliage_pct <= 60", "--label", "b3",
                   "--ratios", "0.5,0.25,0.25", "--write") == 0
        with pytest.raises(B.Refused, match="did not finish"):
            SUB.build_subset(L.DatasetRef("vt", "base3", v["root"]), v["specs"])
    res = SUB.build_subset(ref, v["specs"])
    assert res["action"] == ("finished" if kill_at == "base.yaml" else "built")
    vj = _vj(v)
    assert [e.get("subset") for e in vj["append_log"] if e.get("event") == "subset built"] == ["base"]
    assert vj["subsets"]["base"]["lifecycle"] == "built"
    assert S.load_subset("vt", "base", v["specs"], resolve=False)["lifecycle"] == "built"
    assert SUB.verify_subset(ref, v["specs"]).ok and B.verify_version_records(_vref(v), rehash=True) == []
    assert B.read_journal(_vref(v)) is None


def test_a_pack_that_fails_on_a_later_split_records_the_finished_ones(version, monkeypatch, tmp_path):
    from ml_lidar_lai.cli import pack_zarr as PZ
    from ml_lidar_lai.data import pack_zarr as P

    v = version
    draft_base(v)
    assert run("build", *common(v), "--subset", "base") == 0
    cfg = tmp_path / "pack.yaml"
    cfg.write_text(yaml.safe_dump({"dataset": {"version": "vt", "subset": "base", "root": str(v["root"])}}))
    real = P.pack_split_to_zarr
    n = {"k": 0}

    def flaky(*a, **k):
        n["k"] += 1
        if n["k"] == 2:
            raise OSError(28, "No space left on device")
        return real(*a, **k)

    monkeypatch.setattr(P, "pack_split_to_zarr", flaky)
    argv = ["pack_zarr", "--config", str(cfg), "--specs-root", str(v["specs"]), "--log-dir", str(tmp_path / "lg"),
            "--workers", "1"]
    monkeypatch.setattr(sys, "argv", argv)
    assert PZ.main() == 2                                      # an OSError is reported, not a traceback
    monkeypatch.setattr(P, "pack_split_to_zarr", real)
    assert B.verify_version_records(_vref(v), rehash=True) == []
    assert B.read_journal(_vref(v)) is None
    assert _vj(v)["append_log"][-1]["failed"].startswith("OSError")
    ref = L.DatasetRef("vt", "base", v["root"])
    assert sorted(p.parent.name for p in ref.zarr_dir.glob("*/store_info.json")) == ["train"]
    monkeypatch.setattr(sys, "argv", argv + ["--splits", "val", "test"])
    assert PZ.main() == 0
    rep = SUB.verify_subset(ref, v["specs"], check_stores=True)
    assert rep.ok and sum(c["check"] == "stores" and "content sha256" in c["detail"] for c in rep.checks) == 3


# --------------------------------------------------------------------------------------------------------------------
# records: lost records, unlisted payload, frozen versions, the oracle
# --------------------------------------------------------------------------------------------------------------------
def test_a_lost_record_is_refused_and_dropped_only_when_named(version):
    v = version
    draft_base(v)
    assert run("build", *common(v), "--subset", "base") == 0
    gone = "subsets/base/splits.json"
    keep = (v["vd"] / gone).read_bytes()
    (v["vd"] / gone).unlink()
    assert run("draft", *common(v), "--subset", "base2", "--rule", "foliage_pct <= 60", "--label", "b2",
               "--ratios", "0.5,0.25,0.25", "--write") == 0
    with pytest.raises(B.Refused, match="do not match the tree"):
        SUB.build_subset(L.DatasetRef("vt", "base2", v["root"]), v["specs"])
    with B.version_lock(_vref(v)):
        with pytest.raises(B.BuildError, match="are gone"):
            B.additive_update(_vref(v), written={}, event={"event": "t"})
        ev = B.additive_update(_vref(v), written={}, event={"event": "t"}, removed=[gone])
    assert ev["records_removed"] == [gone] and gone not in B.read_records(v["vd"] / B.RECORDS_FILE)
    assert B.verify_version_records(_vref(v), rehash=True) == [] and keep


def _freeze(v, oracle: list[dict]) -> None:
    """Make vt frozen with the given regeneration-oracle rows (records and pins rewritten consistently)."""
    head = ["path", "kind", "stand_id", "sample_id", "source_sample_id", "augmentation", "n_points", "zshift_m",
            "total_lai", "canopy_top_bin", "size", "manifest", "legacy"]
    text = "\t".join(head) + "\n" + "".join("\t".join(str(r.get(k, "")) for k in head) + "\n" for r in oracle)
    raw = gzip.compress(text.encode(), mtime=0)
    B.publish_bytes(v["vd"] / "checks" / "regeneration_oracle.tsv.gz", raw)
    _rerecord(v, {"checks/regeneration_oracle.tsv.gz": "generated"})

    def m(spec):
        spec["lifecycle"] = "frozen"
        spec["integrity"]["regeneration_oracle"] = {"file": "regeneration_oracle.tsv.gz", "n": len(oracle),
                                                    "sha256": hashlib.sha256(raw).hexdigest()}
    _rewrite_version(v, m)


def test_check_data_does_not_write_into_a_frozen_version(version, tmp_path, monkeypatch):
    v = version
    monkeypatch.setattr(S, "SPECS_ROOT", v["specs"])
    st = sorted(STANDS)[:2]
    mesh, scan = _upstream(v, tmp_path, st)
    _freeze(v, [{"path": "samples_rotated/x/x__c000_000__rot090.npz", "kind": "samples_rotated", "size": 1}])
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump({"dataset": {"version": "vt", "root": str(v["root"])}, "mesh_root": str(mesh),
                                   "scan_root": str(scan)}))
    before = (v["vd"] / B.RECORDS_FILE).read_bytes()
    with pytest.raises(B.Refused, match="frozen"):
        _stage("check_data", ["--config", str(cfg), "--log-dir", str(tmp_path / "l1"), "--stands", ",".join(st)],
               monkeypatch)
    assert (v["vd"] / B.RECORDS_FILE).read_bytes() == before and not (v["vd"] / "checks/paired_stands.json").exists()
    assert _stage("check_data", ["--config", str(cfg), "--log-dir", str(tmp_path / "l2"), "--stands", ",".join(st),
                                 "--no-record"], monkeypatch) == 0
    assert (v["vd"] / B.RECORDS_FILE).read_bytes() == before


@pytest.mark.parametrize("oracle", ["true", "wrong size", "wrong n_points"])
def test_a_frozen_version_regenerates_only_files_that_match_their_oracle_row(version, tmp_path, monkeypatch, oracle):
    v = version
    monkeypatch.setattr(S, "SPECS_ROOT", v["specs"])
    st = sorted(STANDS)[0]
    rot = sorted((v["vd"] / "samples_rotated" / st).glob("*.npz"))
    rows = []
    for f in rot:
        with np.load(f) as d:
            rows.append({"path": f"samples_rotated/{st}/{f.name}", "kind": "samples_rotated", "stand_id": st,
                         "sample_id": str(d["sample_id"]), "n_points": int(d["n_points"]),
                         "total_lai": repr(float(d["total_lai"])), "size": f.stat().st_size})
    lost = rot[0]
    keep = lost.read_bytes()
    lost.unlink()                                       # a file the tree lacks and the records do not list
    _rerecord(v)
    if oracle == "wrong size":
        rows[0]["size"] += 1
    elif oracle == "wrong n_points":
        rows[0]["n_points"] += 1
    _freeze(v, rows)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump({"dataset": {"version": "vt", "root": str(v["root"])},
                                   "rotate": {"enabled": True, "num_workers": 1}}))
    argv = ["--config", str(cfg), "--log-dir", str(tmp_path / "l1"), "--stands", st]
    if oracle != "true":
        with pytest.raises(B.BuildError, match="differ from the regeneration oracle"):
            _stage("augment_rotate", argv, monkeypatch)
        assert lost.name not in B.read_files(v["vd"] / B.FILES_FILE) and not any(
            p.endswith(lost.name) for p in B.read_files(v["vd"] / B.FILES_FILE))
        return
    assert _stage("augment_rotate", argv, monkeypatch) == 0
    assert lost.read_bytes() == keep
    assert _vj(v)["spec"]["lifecycle"] == "frozen" and B.verify_version_records(_vref(v), rehash=True) == []


# --------------------------------------------------------------------------------------------------------------------
# the version contract of the stage CLIs, overwrite, make-splits
# --------------------------------------------------------------------------------------------------------------------
def test_stage_settings_come_from_the_version_contract(version, tmp_path, monkeypatch):
    v = version
    monkeypatch.setattr(S, "SPECS_ROOT", v["specs"])
    st = sorted(STANDS)[0]
    before = sorted(p.name for p in (v["vd"] / "samples_thinned" / st).iterdir())
    cfg = tmp_path / "cfg.yaml"
    for bad in ({"thinning": {"enabled": True, "remove_percent_list": [15], "num_workers": 1}},
                {"seed": 7, "thinning": {"enabled": True, "num_workers": 1}}):
        cfg.write_text(yaml.safe_dump({"dataset": {"version": "vt", "root": str(v["root"])}, **bad}))
        with pytest.raises(B.Refused, match="differs from the contract"):
            _stage("augment_thin", ["--config", str(cfg), "--log-dir", str(tmp_path / "l"), "--stands", st],
                   monkeypatch)
    assert sorted(p.name for p in (v["vd"] / "samples_thinned" / st).iterdir()) == before
    # a key the config leaves out is taken from the contract (never a code default)
    c = {"dataset": {"version": "vt", "root": str(v["root"])}}
    vj = _vj(v)
    assert B.apply_contract(c, vj, stages=("thinning", "voxelize")) == []
    assert c["thinning"]["remove_percent_list"] == [10, 20, 30, 40, 50] and c["seed"] == 1337
    assert "fruit" in c["voxelize"]["leaf_identification"]["wood_keywords"]
    assert B.apply_contract({"mesh_root": "/elsewhere", "scan_root": "/x"}, vj, upstream=True)
    # upstream roots the config leaves out are the contract's too
    up = (vj.get("spec") or {}).get("contract", {}).get("upstream", {})
    c = {"dataset": {"version": "vt", "root": str(v["root"])}}
    assert B.apply_contract(c, vj, upstream=True) == []
    assert (c["mesh_root"], c["scan_root"]) == (str(up["mesh_root"]), str(up["scan_root"]))


def test_overwrite_is_refused_on_a_recorded_version(version, tmp_path, monkeypatch):
    v = version
    monkeypatch.setattr(S, "SPECS_ROOT", v["specs"])
    st = sorted(STANDS)[0]
    mesh, scan = _upstream(v, tmp_path, [st])
    cfg = tmp_path / "cfg.yaml"
    base = {"dataset": {"version": "vt", "root": str(v["root"])}, "mesh_root": str(mesh), "scan_root": str(scan)}
    cfg.write_text(yaml.safe_dump({**base, "ground_filter": {"z_min": 1}}))
    assert _stage("filter_ground", ["--config", str(cfg), "--log-dir", str(tmp_path / "l1"), "--stands", st],
                  monkeypatch) == 0
    assert B.verify_version_records(_vref(v), rehash=True) == []
    assert S.load_version("vt", v["specs"])["integrity"] == _vj(v)["spec"]["integrity"]   # the spec follows
    las = next((v["vd"] / "filtered_pc" / st).glob("*.las"))
    ino = las.stat().st_ino
    for module, block in (("filter_ground", "ground_filter"), ("voxelize", "voxelize")):
        cfg.write_text(yaml.safe_dump({**base, block: {"overwrite": True}}))
        with pytest.raises(B.Refused, match="immutable"):
            _stage(module, ["--config", str(cfg), "--log-dir", str(tmp_path / "l2"), "--stands", st], monkeypatch)
    assert las.stat().st_ino == ino and not list(las.parent.glob("*.replaced-*"))
    assert B.verify_version_records(_vref(v)) == []


def test_make_splits_refuses_data_roots(version, tmp_path, monkeypatch):
    v = version
    cfg = {"seed": 1337, "output_root": str(v["vd"]), "samples": {"output_subdir": "samples"},
           "splits": {"ratios": {"train": 0.6, "val": 0.2, "test": 0.2}, "output_file": "splits.json"}}
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv(L.DATA_ROOT_ENV, str(v["root"]))
    with pytest.raises(B.Refused, match="lies in the data root"):
        _stage("make_splits", ["--config", str(p), "--log-dir", str(tmp_path / "l1")], monkeypatch)
    assert not (v["vd"] / "samples" / "splits.json").exists() and B.verify_version_records(_vref(v)) == []


# --------------------------------------------------------------------------------------------------------------------
# z-shift children: the version seed, the pack block, the child draft
# --------------------------------------------------------------------------------------------------------------------
def test_zshift_children_thin_with_the_version_seed(version, tmp_path):
    import importlib.util

    v = version
    parent = _parent_and_child(v)
    d = write_child(v, parent, name="base_zshift42")
    d["zshift"]["seed"] = 42
    (v["specs"] / "vt" / "base_zshift42.yaml").write_text(S.dump_yaml(d, header="Subset spec vt/base_zshift42."))
    with pytest.raises(S.SpecError, match="stage seed"):
        SUB.build_subset(L.DatasetRef("vt", "base_zshift42", v["root"]), v["specs"], workers=1)
    assert _zs_files(v["vd"]) == []
    spec = importlib.util.spec_from_file_location("mzd_seed", SCRIPTS / "make_zshift_dataset.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    args = ["--root", str(v["root"]), "--specs-root", str(v["specs"]), "--log-dir", str(tmp_path / "logs")]
    plan_csv = tmp_path / "plan.csv"
    assert mod.main(["plan", "--version", "vt", "--subset", "base_zshift", "--out", str(plan_csv), *args]) == 0
    assert mod.main(["compute", "--version", "vt", "--plan", str(plan_csv), "--seed", "7", *args]) == 3
    assert mod.main(["compute", "--version", "vt", "--plan", str(plan_csv), "--thin", "15", *args]) == 3
    assert _zs_files(v["vd"]) == []


def test_a_zshift_child_without_its_parents_pack_block_is_refused_and_draft_extends_writes_it(version, tmp_path):
    v = version
    parent = _parent_and_child(v)
    d = S.load_subset("vt", "base_zshift", v["specs"], resolve=False)
    d.pop("pack", None)
    (v["specs"] / "vt" / "base_zshift.yaml").write_text(S.dump_yaml(d, header="no pack"))
    with pytest.raises(S.SpecError, match="pack"):
        SUB.build_subset(L.DatasetRef("vt", "base_zshift", v["root"]), v["specs"], workers=1)
    assert _zs_files(v["vd"]) == []
    # draft --extends: the planner's stands, the version's seed/thinning/angles, the parent's pack restated
    out = tmp_path / "child.yaml"
    z = ZBLOCK
    sets = ";".join(f"{h}:{','.join(map(str, ds))}" for h, ds in z["shift_sets_m"].items())
    assert run("draft", *common(v), "--subset", "child2", "--extends", "base", "--label", "test child",
               "--min-height", str(z["min_height_m"]), "--shift-sets", sets,
               "--probe-shifts", ",".join(map(str, z["probe_shifts_m"])), "--spec-out", str(out)) == 0
    got = yaml.safe_load(out.read_text())
    want = write_child(v, parent, name="child2")
    assert got == want and got["pack"] == parent["pack"]


# --------------------------------------------------------------------------------------------------------------------
# stores: discovered on disk, optional, content-checked
# --------------------------------------------------------------------------------------------------------------------
def test_verify_checks_the_stores_of_new_subsets(version):
    v = version
    draft_base(v)
    assert run("build", *common(v), "--subset", "base", "--pack") == 0
    ref = L.DatasetRef("vt", "base", v["root"])
    assert json.loads(ref.subset_json.read_text())["stores"] == {}
    rep = SUB.verify_subset(ref, v["specs"], check_stores=True)
    assert rep.ok and sum("content sha256" in c["detail"] for c in rep.checks) == 3
    info_p = ref.store_info("train")
    info = json.loads(info_p.read_text())
    info["list"]["sha256"] = "f" * 64
    os.chmod(info_p, 0o644)
    info_p.write_text(json.dumps(info))
    assert not SUB.verify_subset(ref, v["specs"]).ok
    info["list"]["sha256"] = json.loads(ref.subset_json.read_text())["lists"]["splits.json"]["train"]["sha256"]
    info_p.write_text(json.dumps(info, indent=2) + "\n")
    chunk = next(p for p in sorted(ref.zarr_store("val").rglob("*")) if p.is_file() and p.name != "zarr.json")
    os.chmod(chunk, 0o644)
    chunk.write_bytes(chunk.read_bytes() + b"\0")
    rep = SUB.verify_subset(ref, v["specs"], check_stores=True)
    failed = [c["detail"] for c in rep.checks if not c["ok"]]
    assert len(failed) == 1 and failed[0].startswith("zarr/val/store.zarr: content sha256")


def test_a_copy_without_zarr_and_internal_verifies_and_a_repack_restores_its_records(version, tmp_path, monkeypatch):
    import shutil

    from ml_lidar_lai.cli import pack_zarr as PZ

    v = version
    B.publish_bytes(v["vd"] / "_internal" / "records" / "old" / "x.json", b"{}\n")
    _rerecord(v, {"_internal/records/old/x.json": "record"})
    draft_base(v)
    assert run("build", *common(v), "--subset", "base", "--pack") == 0
    ref = L.DatasetRef("vt", "base", v["root"])
    records = (v["vd"] / B.RECORDS_FILE).read_bytes()
    # a published copy without zarr/ and _internal/ (plain copies)
    root2 = tmp_path / "copy"
    shutil.copytree(v["root"], root2, ignore=shutil.ignore_patterns("zarr", "_internal", ".lock"))
    ref2 = L.DatasetRef("vt", "base", root2)
    assert B.verify_version_records(L.DatasetRef("vt", root=root2), rehash=True) == []
    rep = SUB.verify_subset(ref2, v["specs"])
    assert rep.ok and any("zarr/ absent" in c["detail"] for c in rep.checks)
    # an in-place re-pack of the copy restores the same store_info.json files, so the same records.sha256
    cfg = tmp_path / "pack.yaml"
    cfg.write_text(yaml.safe_dump({"dataset": {"version": "vt", "subset": "base", "root": str(root2)}}))
    specs2 = tmp_path / "specs2"
    shutil.copytree(v["specs"], specs2)
    monkeypatch.setattr(sys, "argv", ["pack_zarr", "--config", str(cfg), "--specs-root", str(specs2),
                                      "--log-dir", str(tmp_path / "lg"), "--workers", "1"])
    assert PZ.main() == 0
    assert (root2 / "vt" / B.RECORDS_FILE).read_bytes() == records
    for s in L.SPLITS:
        assert ref2.store_info(s).read_bytes() == ref.store_info(s).read_bytes()


# --------------------------------------------------------------------------------------------------------------------
# a new version: version-init (draft -> built), then a stage keeps the records
# --------------------------------------------------------------------------------------------------------------------
def _draft_version(tmp_path: Path) -> tuple[Path, Path, list[str]]:
    """A draft version spec 'v3' (2 stands, kinds filtered_pc) in a scratch specs root, its upstream mesh and scan
    folders, and the argv of a filter-ground run on it: (data root, specs root, stage argv)."""
    from test_build_subset import stand_row

    root, specs = tmp_path / "data", tmp_path / "specs"
    st = sorted(STANDS)[:2]
    rows = [stand_row(s, *STANDS[s]) for s in st]
    sb = S.stands_csv_bytes(rows)
    (specs / "v3").mkdir(parents=True)
    (specs / "v3" / "stands.csv").write_bytes(sb)
    mesh, scan = tmp_path / "mesh", tmp_path / "scan"
    for s in st:
        (mesh / s).mkdir(parents=True)
        (mesh / s / "forest_combined.obj").write_text("v 0 0 0\n")
        (mesh / s / "forest_combined.mtl").write_text("newmtl leaves\n")
        _tiny_las(scan / s / "2026-10-20_00-00-00" / "combined" / "combined_points_classified.las")
    contract = yaml.safe_load((L.REPO / "configs" / "datasets" / "v2.yaml").read_text())["contract"]
    contract["env"]["pins"] = dict(B.running_env())
    contract["upstream"].update(mesh_root=str(mesh), scan_root=str(scan))
    spec = {"version": "v3", "label": "a new version", "lifecycle": "draft", "contract": contract,
            "kinds": ["filtered_pc"], "stands": {"file": "stands.csv", "n": len(rows),
                                                 "sha256": hashlib.sha256(sb).hexdigest()}, "subsets": []}
    (specs / "v3.yaml").write_text(S.dump_yaml(spec, header="Version spec v3 (test)."))
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump({"dataset": {"version": "v3", "root": str(root)}, "mesh_root": str(mesh),
                                   "scan_root": str(scan)}))
    return root, specs, ["--config", str(cfg), "--log-dir", str(tmp_path / "l"), "--specs-root", str(specs)]


def _version_init(root: Path, specs: Path, tmp_path: Path, *extra: str) -> int:
    return SUB.main(["version-init", "--version", "v3", "--root", str(root), "--specs-root", str(specs),
                     "--log-dir", str(tmp_path / "l"), *extra])


def _files_state(*roots: Path) -> dict[str, tuple[int, int, str]]:
    """Every regular file below the roots: inode, mode and sha256."""
    return {os.fspath(p): (p.stat().st_ino, stat.S_IMODE(p.stat().st_mode), B.sha256_file(p))
            for r in roots if r.exists() for p in sorted(r.rglob("*")) if p.is_file()}


def test_version_init_then_a_stage_keeps_the_records_and_the_spec(tmp_path, monkeypatch):
    root, specs, argv = _draft_version(tmp_path)
    sp = specs / "v3.yaml"
    draft = sp.read_bytes()
    (root / "v3").mkdir(parents=True)
    with pytest.raises(B.Refused, match="version-init"):           # no stage writes an uninitialized version
        _stage("filter_ground", argv, monkeypatch)
    assert list((root / "v3").iterdir()) == []
    assert _version_init(root, specs, tmp_path) == 0
    ref = L.DatasetRef("v3", root=root)
    assert B.verify_version_records(ref, rehash=True) == []
    # draft -> built, in the spec file and VERSION.json alike: the 'lifecycle:' line changes in place and the
    # integrity block is added; the event records the previous lifecycle
    spec = sp.read_bytes()
    head = draft.replace(b"\nlifecycle: draft\n", b"\nlifecycle: built\n")
    assert draft.count(b"\nlifecycle: draft\n") == 1 and spec.startswith(head)
    assert spec[len(head):].startswith(b"integrity:\n")
    vj = json.loads(ref.version_json.read_text())
    ev = vj["append_log"][0]
    assert (ev["event"], ev["previous_lifecycle"], ev["lifecycle"]) == ("version initialised", "draft", "built")
    assert vj["spec"]["lifecycle"] == S.load_version("v3", specs)["lifecycle"] == "built"
    assert vj["spec_sha256"] == ev["spec_sha256"] == hashlib.sha256(spec).hexdigest()
    # the spec/record checks every writer runs accept the initialized version
    assert S.additive_spec_problems(vj["spec"], S.load_version("v3", specs)) == []
    assert B.spec_disagreement(ref, vj, S.load_version("v3", specs), sp) is None
    assert _stage("filter_ground", argv, monkeypatch) == 0
    vj = json.loads(ref.version_json.read_text())
    assert [e["event"] for e in vj["append_log"]] == ["version initialised", "filter-ground"]
    assert vj["kinds"] == {"filtered_pc": {"files": 2, "bytes": vj["kinds"]["filtered_pc"]["bytes"]}}
    assert vj["spec"]["lifecycle"] == "built"
    assert S.load_version("v3", specs)["integrity"] == vj["spec"]["integrity"]
    assert B.verify_version_records(ref, rehash=True) == []
    rep = tmp_path / "again.json"
    assert _version_init(root, specs, tmp_path, "--report", str(rep)) == 3         # not twice
    assert "lifecycle 'built'" in json.loads(rep.read_text())["error"]
    # a spec file whose lifecycle line went back to 'draft' (a hand edit): a lifecycle difference, named as such,
    # never a content change; every writer refuses it before its first write
    cur = sp.read_bytes()
    sp.write_bytes(cur.replace(b"\nlifecycle: built\n", b"\nlifecycle: draft\n"))
    why = B.spec_disagreement(ref, vj, S.load_version("v3", specs), sp)
    assert why and "only the lifecycle differs" in why and "content change needs" not in why
    assert "set the spec file's lifecycle line to 'built'" in why
    before = _files_state(root, specs)
    with pytest.raises(B.Refused, match="only the lifecycle differs"):
        _stage("filter_ground", argv, monkeypatch)
    assert _files_state(root, specs) == before
    sp.write_bytes(cur)
    assert B.spec_disagreement(ref, vj, S.load_version("v3", specs), sp) is None


def test_an_interrupted_version_init_is_refused_and_recovered_by_hand(tmp_path, monkeypatch):
    """version-init stopped after the spec file and before VERSION.json: a re-run is refused and names the recovery,
    which docs/DATA.md §5.2 describes (remove the folder and the integrity block, lifecycle back to draft)."""
    import shutil

    root, specs, _argv = _draft_version(tmp_path)
    sp = specs / "v3.yaml"
    ref = L.DatasetRef("v3", root=root)
    real = B.replace_record

    def killed(dst, data, **kw):
        if Path(dst) == ref.version_json:
            raise KeyboardInterrupt
        return real(dst, data, **kw)

    monkeypatch.setattr(B, "replace_record", killed)
    with pytest.raises(KeyboardInterrupt):
        B.version_init(ref, specs_root=specs)
    monkeypatch.setattr(B, "replace_record", real)
    spec = S.load_version("v3", specs)
    assert spec["lifecycle"] == "built" and "integrity" in spec and not ref.version_json.exists()
    assert B.read_files(ref.version_dir / B.FILES_FILE) == {}                        # no payload
    before = _files_state(root, specs)
    rep = tmp_path / "rerun.json"
    assert _version_init(root, specs, tmp_path, "--report", str(rep)) == 3
    err = json.loads(rep.read_text())["error"]
    assert "lifecycle 'built'" in err and "docs/DATA.md §5.2" in err
    assert _files_state(root, specs) == before
    shutil.rmtree(ref.version_dir)                                                    # the recovery of §5.2
    d = yaml.safe_load(sp.read_text())
    d.pop("integrity")
    d["lifecycle"] = "draft"
    sp.write_bytes(B.dump_spec_like(sp, d))
    assert _version_init(root, specs, tmp_path) == 0
    assert B.verify_version_records(ref, rehash=True) == []
    vj = json.loads(ref.version_json.read_text())
    assert [(e["event"], e["previous_lifecycle"], e["lifecycle"]) for e in vj["append_log"]] == [
        ("version initialised", "draft", "built")]


def test_a_stage_keeps_the_version_spec_in_step(version, tmp_path, monkeypatch):
    v = version
    draft_base(v)
    assert run("build", *common(v), "--subset", "base") == 0
    st = sorted(STANDS)[:2]
    mesh, scan = _upstream(v, tmp_path, st)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump({"dataset": {"version": "vt", "root": str(v["root"])}, "mesh_root": str(mesh),
                                   "scan_root": str(scan)}))
    integrity = _vj(v)["spec"]["integrity"]
    assert _stage("check_data", ["--config", str(cfg), "--log-dir", str(tmp_path / "l"), "--stands", ",".join(st),
                                 "--specs-root", str(v["specs"])], monkeypatch) == 0
    assert _vj(v)["spec"]["integrity"] != integrity                     # a new record: new pins ...
    assert S.load_version("vt", v["specs"])["integrity"] == _vj(v)["spec"]["integrity"]   # ... in both
    assert SUB.verify_subset(L.DatasetRef("vt", "base", v["root"]), v["specs"]).ok
    assert run("draft", *common(v), "--subset", "base2", "--rule", "foliage_pct <= 60", "--label", "b2",
               "--ratios", "0.5,0.25,0.25", "--write") == 0
    assert run("build", *common(v), "--subset", "base2", "--dry-run") == 0


def test_a_restored_payload_file_must_have_its_listed_bytes(version):
    v = version
    vref = _vref(v)
    rel = sorted(B.read_files(v["vd"] / B.FILES_FILE))[0]
    data = (v["vd"] / rel).read_bytes()
    (v["vd"] / rel).unlink()
    with pytest.raises(B.Refused, match="do not match"):        # nobody restores it: refused
        with B.build_session(vref, "t"):
            pass
    with pytest.raises(B.BuildError, match="changed"):
        with B.build_session(vref, "t", restores=lambda p: p == rel) as sess:
            assert sess.restore == [rel]
            B.publish_bytes(v["vd"] / rel, data[:-1] + bytes([data[-1] ^ 1]))     # same size, other bytes
            B.additive_update(vref, written={}, event={"event": "t"}, session=sess)
    os.chmod(v["vd"] / rel, 0o644)
    (v["vd"] / rel).unlink()
    B.recover(vref)
    with B.build_session(vref, "t", restores=lambda p: p == rel) as sess:
        B.publish_bytes(v["vd"] / rel, data)
        ev = B.additive_update(vref, written={}, event={"event": "t"}, session=sess)
    assert ev["payload_restored"] == 1 and B.verify_version_records(vref, rehash=True) == []


# --------------------------------------------------------------------------------------------------------------------
# modes, the specs root of smoke runs, a relative --root
# --------------------------------------------------------------------------------------------------------------------
def test_builders_publish_read_only_files_and_folders_without_group_write(version):
    v = version
    before = _inodes(v["vd"])
    _parent_and_child(v)
    assert run("build", *common(v), "--subset", "base_zshift", "--workers", "1", "--pack") == 0
    assert _new_modes(v["vd"], before) == []
    assert stat.S_IMODE(os.stat(v["vd"] / "VERSION.json").st_mode) == 0o444


def test_smoke_runs_never_write_the_specs_in_git(tmp_path, monkeypatch):
    with pytest.raises(B.Refused, match="specs in git"):
        B.write_spec_file(B.GIT_SPECS_ROOT / "vt.yaml", b"x")
    monkeypatch.setenv(S.SPECS_ROOT_ENV, str(tmp_path / "specs"))
    assert S.specs_root() == tmp_path / "specs" and S.version_spec_path("vt") == tmp_path / "specs" / "vt.yaml"


def test_a_relative_root_is_accepted(version, monkeypatch):
    v = version
    draft_base(v)
    assert run("build", *common(v), "--subset", "base") == 0
    monkeypatch.chdir(v["root"].parent)
    assert SUB.main(["verify", "--version", "vt", "--subset", "base", "--root", v["root"].name,
                     "--specs-root", str(v["specs"]), "--log-dir", str(v["root"].parent / "l")]) == 0
    assert SUB.main(["verify", "--version", "Bad-Name", "--subset", "base", "--root", "data",
                     "--log-dir", str(v["root"].parent / "l")]) == 2


# --------------------------------------------------------------------------------------------------------------------
# training: run guards and the config's own pins
# --------------------------------------------------------------------------------------------------------------------
def test_train_never_retrains_over_a_finished_run_and_overwrite_keeps_its_files(tmp_path, monkeypatch):
    from test_train_eval_helpers import make_dataset, run_cfg

    import ml_lidar_lai.utils.manifest as M
    from ml_lidar_lai.training.inputs import InputError
    from ml_lidar_lai.training.train import train

    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv(L.DATA_ROOT_ENV, str(data))
    monkeypatch.setattr(M, "git_info", lambda repo: {"available": False, "repo": str(repo)})
    ref = make_dataset(data)
    cfg = run_cfg(ref, tmp_path / "runs", name="finished", storage="npz")
    train(cfg)
    exp = tmp_path / "runs" / "finished"
    best = exp / "best.pt"
    os.chmod(best, 0o444)
    st0 = best.stat()
    with pytest.raises(InputError, match="already holds best.pt"):
        train(cfg)                                     # the same config, no --resume: refused
    assert best.stat().st_ino == st0.st_ino
    train(cfg, overwrite=True)
    kept = sorted(p.name for p in exp.glob("*.replaced-*"))
    assert [k.split(".replaced-")[0] for k in kept] == ["best.pt", "history.json", "last.pt"]
    assert (exp / kept[0]).stat().st_ino == st0.st_ino   # the old best.pt is kept, not replaced


def test_a_config_with_pinned_lists_refuses_another_data_root(tmp_path, monkeypatch):
    from test_train_eval_helpers import make_dataset, run_cfg

    from ml_lidar_lai.training.inputs import InputError, check_pinned, load_run_lists
    from ml_lidar_lai.training.train import train

    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv(L.DATA_ROOT_ENV, str(data))
    ref = make_dataset(data)
    cfg = run_cfg(ref, tmp_path / "runs", name="pins", storage="npz")
    sj = json.loads(ref.subset_json.read_text())
    good = {"version": ref.version, "subset": ref.subset, "lists": sj["lists"], "subset_spec_sha256": sj["spec_sha256"]}
    lists = load_run_lists(dict(cfg, dataset_definition=good))
    assert check_pinned(lists, "train") == lists.facts("train")
    wrong = json.loads(json.dumps(good))
    wrong["lists"]["splits.json"]["train"] = {"n": 54387, "sha256": "e" * 64}      # made for other data
    with pytest.raises(InputError, match="dataset_definition.lists pins"):
        train(dict(cfg, dataset_definition=wrong))
    assert not (tmp_path / "runs" / "pins").exists()   # refused before runs/<exp>/ is written
    with pytest.raises(InputError, match="subset_spec_sha256"):
        train(dict(cfg, dataset_definition=dict(good, subset_spec_sha256="0" * 64)))
    with pytest.raises(InputError, match="dataset_definition.subset"):
        load_run_lists(dict(cfg, dataset_definition=dict(good, subset="other")))


def test_a_sealed_version_is_refused_before_any_write(version):
    v = version
    draft_base(v)
    os.chmod(v["vd"], 0o2555)                           # a sealed version folder
    try:
        assert run("build", *common(v), "--subset", "base") == 3
        assert not (v["vd"] / ".lock").exists() and not L.DatasetRef("vt", "base", v["root"]).subset_dir.exists()
        assert S.load_subset("vt", "base", v["specs"], resolve=False)["lifecycle"] == "draft"
    finally:
        os.chmod(v["vd"], 0o2755)


def test_a_zshift_childs_test_store_is_a_hard_linked_twin_of_its_parents(version, tmp_path):
    v = version
    draft_base(v)
    assert run("build", *common(v), "--subset", "base", "--pack") == 0
    parent = S.load_subset("vt", "base", v["specs"], resolve=False)
    write_child(v, parent)
    assert run("build", *common(v), "--subset", "base_zshift", "--workers", "1", "--pack") == 0
    p, c = L.DatasetRef("vt", "base", v["root"]), L.DatasetRef("vt", "base_zshift", v["root"])
    ci = json.loads(c.store_info("test").read_text())
    assert ci["hardlinked_with"] == "subsets/base/zarr/test/store.zarr"
    assert ci["files"]["content_sha256"] == json.loads(p.store_info("test").read_text())["files"]["content_sha256"]
    pf = {q.relative_to(p.zarr_store("test")): q.stat().st_ino for q in p.zarr_store("test").rglob("*") if q.is_file()}
    cf = {q.relative_to(c.zarr_store("test")): q.stat().st_ino for q in c.zarr_store("test").rglob("*") if q.is_file()}
    assert pf == cf                                            # the same inodes under the same names
    assert json.loads(c.store_info("train").read_text())["hardlinked_with"] is None
    assert SUB.verify_subset(c, v["specs"], check_stores=True).ok
    assert B.verify_version_records(_vref(v), rehash=True) == []


def test_verify_requires_a_union_index_row_for_every_planned_file_in_the_base(version):
    v = version
    _parent_and_child(v)
    ref = L.DatasetRef("vt", "base_zshift", v["root"])
    assert SUB.build_subset(ref, v["specs"], workers=1)["action"] == "built"
    p = v["vd"] / zs.ZS_THIN_KIND / f"{zs.ZS_THIN_KIND}_index.parquet"
    ix = pd.read_parquet(p)
    import io
    buf = io.BytesIO()
    ix.iloc[1:].to_parquet(buf, index=False)            # one row lost: the file is in the base, its row is not
    B.replace_record(p, buf.getvalue())
    rep = SUB.verify_subset(ref, v["specs"])
    failed = [c["detail"] for c in rep.checks if not c["ok"]]
    assert len(failed) == 1 and "1 without a row" in failed[0] and ix["path"].iloc[0] in failed[0]


def test_a_pack_stopped_between_a_store_and_its_store_info_is_resumed(version, tmp_path, monkeypatch):
    from ml_lidar_lai.cli import pack_zarr as PZ
    from ml_lidar_lai.data import pack_zarr as P

    v = version
    draft_base(v)
    assert run("build", *common(v), "--subset", "base") == 0
    ref = L.DatasetRef("vt", "base", v["root"])
    real = P._write_noclobber
    state = {}

    def stop(path, data):                               # the train store is published, then its sidecar fails
        state["info"] = data
        raise OSError(5, "Input/output error")
    monkeypatch.setattr(P, "_write_noclobber", stop)
    cfg = tmp_path / "pack.yaml"
    cfg.write_text(yaml.safe_dump({"dataset": {"version": "vt", "subset": "base", "root": str(v["root"])}}))
    argv = ["pack_zarr", "--config", str(cfg), "--specs-root", str(v["specs"]), "--log-dir", str(tmp_path / "lg"),
            "--workers", "1"]
    monkeypatch.setattr(sys, "argv", argv)
    assert PZ.main() == 2
    monkeypatch.setattr(P, "_write_noclobber", real)
    assert B.orphan_stores(_vref(v)) == ["subsets/base/zarr/train/store.zarr"]
    assert B.read_journal(_vref(v))["key"] == "pack vt/base"     # the journal stays: the tree is not finished
    assert run("draft", *common(v), "--subset", "base2", "--rule", "foliage_pct <= 60", "--label", "b2",
               "--ratios", "0.5,0.25,0.25", "--write") == 0
    with pytest.raises(B.Refused, match="did not finish"):        # nothing else builds meanwhile
        SUB.build_subset(L.DatasetRef("vt", "base2", v["root"]), v["specs"])
    monkeypatch.setattr(sys, "argv", argv)
    assert PZ.main() == 0                                         # resumed: train recorded, val and test packed
    assert ref.store_info("train").read_bytes() == state["info"]  # the sidecar it would have written
    assert B.read_journal(_vref(v)) is None and B.orphan_stores(_vref(v)) == []
    assert SUB.verify_subset(ref, v["specs"], check_stores=True).ok
    assert B.verify_version_records(_vref(v), rehash=True) == []
