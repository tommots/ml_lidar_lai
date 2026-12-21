"""Tests of ``dl-lidar-lai-subset restore`` (``data.restore``): the derived sample files that
checks/files.sha256 lists and the tree lacks are regenerated, each published only with its listed sha256.

A tiny version ``vt`` (the fixture of test_build_subset.py: 5 stands, real thinned and rotated copies) gets a base
subset and a z-shift child, so all six derived kinds exist; then derived files are removed in ``tmp_path`` and
restored. Nothing outside ``tmp_path`` is written and no real data is read.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import pytest

from dl_lidar_lai.cli import subset as SUB
from dl_lidar_lai.data import build as B
from dl_lidar_lai.data import content as C
from dl_lidar_lai.data import layout as L
from dl_lidar_lai.data import restore as R

from test_build_subset import common, draft_base, run, version, write_child  # noqa: F401 (fixture)


@pytest.fixture()
def built(version):  # noqa: F811
    """vt with the base subset and its z-shift child built: every derived kind is in the base."""
    v = version
    draft_base(v)
    assert run("build", *common(v), "--subset", "base") == 0
    from dl_lidar_lai.data import specs as S

    parent = S.load_subset("vt", "base", v["specs"], resolve=False)
    write_child(v, parent)
    assert run("build", *common(v), "--subset", "base_zshift") == 0
    v["ref"] = L.DatasetRef("vt", root=v["root"])
    files = B.read_files(v["vd"] / B.FILES_FILE)
    v["derived"] = sorted(p for p in files if p.split("/", 1)[0] in R.DERIVED_KINDS)
    assert {p.split("/", 1)[0] for p in v["derived"]} == set(R.DERIVED_KINDS)
    return v


def tree(vd: Path) -> dict[str, tuple[int, int]]:
    out = {}
    for dp, _dns, fns in os.walk(vd):
        for n in fns:
            p = Path(dp) / n
            st = p.stat()
            out[p.relative_to(vd).as_posix()] = (st.st_ino, st.st_mtime_ns)
    return out


def snapshot(v: dict) -> dict:
    vd = v["vd"]
    return {"files": (vd / B.FILES_FILE).read_bytes(), "records": (vd / B.RECORDS_FILE).read_bytes(),
            "integrity": json.loads((vd / "VERSION.json").read_text())["spec"]["integrity"],
            "spec": (v["specs"] / "vt.yaml").read_bytes()}


def remove(v: dict, rels) -> None:
    for rel in rels:
        (v["vd"] / rel).unlink()


def rc_of(v: dict, *extra: str) -> int:
    return run("restore", *common(v), *extra)


# --------------------------------------------------------------------------- #
def test_recipe_reads_the_builders_names():
    st = "stand_x"
    j = R.recipe(f"samples_rotated/{st}/{st}__c000_000__rot090.npz")
    assert (j.op, j.src, j.param) == ("rot", f"samples/{st}/{st}__c000_000.npz", 90)
    j = R.recipe(f"samples_thinned/{st}/{st}__c000_000__thin-30pct.npz")
    assert (j.op, j.src, j.param) == ("thin", f"samples/{st}/{st}__c000_000.npz", 30)
    j = R.recipe(f"samples_zshift/{st}/{st}__c000_000__zshift+8m.npz")
    assert (j.op, j.src, j.param) == ("shift", f"samples/{st}/{st}__c000_000.npz", 8)
    j = R.recipe(f"samples_zshift_probe/{st}/{st}__c000_000__zshift+12m.npz")
    assert (j.op, j.src, j.param) == ("shift", f"samples/{st}/{st}__c000_000.npz", 12)
    j = R.recipe(f"samples_zshift_thinned/{st}/{st}__c000_000__zshift+8m__thin-10pct.npz")
    assert (j.op, j.src) == ("thin", f"samples_zshift/{st}/{st}__c000_000__zshift+8m.npz")
    j = R.recipe(f"samples_zshift_rotated/{st}/{st}__c000_000__zshift+8m__rot270.npz")
    assert (j.op, j.src, j.param) == ("rot", f"samples_zshift/{st}/{st}__c000_000__zshift+8m.npz", 270)
    for bad in (f"samples/{st}/{st}__c000_000.npz", f"samples_rotated/{st}/{st}__c000_000__rot90.npz",
                f"samples_thinned/{st}/{st}__c000_000__thin-5pct.npz", f"samples_zshift/{st}/x__zshift+08m.npz",
                f"samples_rotated/{st}/sub/{st}__rot090.npz", "samples_rotated/samples_rotated_index.parquet"):
        with pytest.raises(R.RestoreError):
            R.recipe(bad)


def test_restore_round_trip_restores_every_derived_file_with_its_listed_sha256(built, capsys):
    v = built
    before = snapshot(v)
    keep = v["derived"][::7]                       # some derived files stay: they must not be touched
    gone = [p for p in v["derived"] if p not in keep]
    remove(v, gone)
    t0 = tree(v["vd"])
    # dry run: counts, nothing written
    assert rc_of(v) == 0
    out = capsys.readouterr().out
    assert f"{len(gone)} listed derived file(s) missing" in out and "apply: dl-lidar-lai-subset restore" in out
    assert tree(v["vd"]) == t0
    # another writer refuses the incomplete tree (why restore exists)
    with pytest.raises(B.Refused, match="do not match the tree"):
        with B.build_session(v["ref"], "other vt"):
            pass
    # apply
    assert rc_of(v, "--apply", "--workers", "2") == 0
    files = B.read_files(v["vd"] / B.FILES_FILE)
    for rel in gone:
        p = v["vd"] / rel
        assert hashlib.sha256(p.read_bytes()).hexdigest() == files[rel][1]
        assert (p.stat().st_mode & 0o777) == 0o444
    t1 = tree(v["vd"])
    assert all(t1[p] == t0[p] for p in keep)       # present files untouched (inode and mtime)
    assert B.verify_version_records(v["ref"], rehash=True) == []
    after = snapshot(v)
    # the checks files and the pins are byte-identical, so the spec file in git stays in sync with the data
    assert after == before
    vj = json.loads((v["vd"] / "VERSION.json").read_text())
    ev = vj["append_log"][-1]
    assert ev["event"] == "restore" and ev["payload_restored"] == len(gone) and ev["added_payload"] == 0
    assert sum(ev["restored_per_kind"].values()) == len(gone)
    assert not B.journal_path(v["ref"]).exists()
    for s in ("base", "base_zshift"):
        assert SUB.verify_subset(L.DatasetRef("vt", s, v["root"]), v["specs"]).ok
    # a second run has nothing to do
    res = R.restore(v["ref"], apply=True)
    assert res["restored"] == 0 and res["missing"] == 0


def test_check_present_is_read_only_and_finds_every_file_identical(built):
    v = built
    t0 = tree(v["vd"])
    res = R.restore(v["ref"], check_present="all", workers=1)
    cp, n = res["check_present"], len(v["derived"])
    assert (cp["checked"], cp["accepted"], cp["bytes"], cp["content"], cp["equivalent"], cp["n_failures"]) == \
        (n, n, n, 0, 0, 0)
    res = R.restore(v["ref"], check_present=2, sample_seed=3)
    assert res["check_present"]["checked"] == 2 * len(R.DERIVED_KINDS) and res["check_present"]["n_failures"] == 0
    assert tree(v["vd"]) == t0
    assert not B.journal_path(v["ref"]).exists()


def test_a_mismatch_publishes_nothing_under_that_name_and_a_rerun_resumes(built, monkeypatch):
    v = built
    gone = [p for p in v["derived"] if p.startswith("samples_thinned/")][:6]
    remove(v, gone)
    bad = gone[2]
    real = R.regenerate_arrays

    def wrong(vd, job, *, bin_height_m):
        a, b = real(vd, job, bin_height_m=bin_height_m)
        return (a, b[:-1] + bytes([b[-1] ^ 1])) if job.out == bad else (a, b)

    monkeypatch.setattr(R, "regenerate_arrays", wrong)
    with pytest.raises(R.RestoreError, match="stand"):
        R.restore(v["ref"], apply=True, workers=1)
    assert not (v["vd"] / bad).exists()
    files = B.read_files(v["vd"] / B.FILES_FILE)
    for rel in gone:
        p = v["vd"] / rel
        if p.exists():
            assert hashlib.sha256(p.read_bytes()).hexdigest() == files[rel][1]
    assert B.read_journal(v["ref"])["key"] == "restore vt"      # the tree is incomplete: the journal stays
    # the CLI exit code of a failed apply
    assert rc_of(v, "--apply") == 2
    monkeypatch.setattr(R, "regenerate_arrays", real)
    res = R.restore(v["ref"], apply=True, workers=1)
    assert res["restored"] >= 1 and (v["vd"] / bad).exists()
    assert B.verify_version_records(v["ref"], rehash=True) == []
    assert not B.journal_path(v["ref"]).exists()


def test_a_shifted_copy_is_restored_before_its_thinned_and_rotated_copies(built):
    v = built
    shifted = next(p for p in v["derived"] if p.startswith("samples_zshift/"))
    stem = Path(shifted).stem
    deps = [p for p in v["derived"] if p.startswith(("samples_zshift_thinned/", "samples_zshift_rotated/"))
            and Path(p).name.startswith(stem + "__")]
    assert len(deps) == 8
    remove(v, [shifted, *deps])
    res = R.restore(v["ref"], apply=True, workers=1)
    assert res["restored"] == 9
    assert B.verify_version_records(v["ref"], rehash=True) == []


def test_refusals_write_nothing(built, capsys):
    v = built
    gone = [p for p in v["derived"] if p.startswith("samples_rotated/")][:3]
    remove(v, gone)
    # an original that is gone is never restored
    orig = R.recipe(gone[0]).src
    data = (v["vd"] / orig).read_bytes()
    (v["vd"] / orig).unlink()
    t0 = tree(v["vd"])
    assert rc_of(v) == 3
    assert "is missing and cannot be restored" in capsys.readouterr().out
    assert rc_of(v, "--apply") == 3
    assert tree(v["vd"]) == t0 and not B.journal_path(v["ref"]).exists()
    B.publish_bytes(v["vd"] / orig, data)
    # a missing record (a union kind index) is a blocker, never regenerated
    ix = v["vd"] / "samples_zshift" / "samples_zshift_index.parquet"
    assert ix.is_file()
    ixb = ix.read_bytes()
    ix.unlink()
    t0 = tree(v["vd"])
    assert rc_of(v) == 3
    assert "records.sha256" in capsys.readouterr().out
    assert rc_of(v, "--apply") == 3
    assert tree(v["vd"]) == t0
    B.publish_bytes(ix, ixb)
    # a sealed version (every folder 0555), the lock file existing already
    vd = v["vd"]
    assert (vd / ".lock").exists()
    dirs = [Path(dp) for dp, _d, _f in os.walk(vd)]
    for d in sorted(dirs, key=lambda d: -len(d.parts)):
        os.chmod(d, 0o555)
    try:
        t0 = tree(vd)
        assert rc_of(v, "--apply") == 3
        assert "sealed or not writable" in capsys.readouterr().err
        assert tree(vd) == t0
    finally:
        for d in sorted(dirs, key=lambda d: len(d.parts)):
            os.chmod(d, 0o755)
    # environment drift is refused unless allowed
    vj = json.loads((vd / "VERSION.json").read_text())
    real_env = B.running_env

    def drifted():
        e = dict(real_env())
        e["numpy"] = "0.0.0"
        return e

    import dl_lidar_lai.data.build as BB
    try:
        BB.running_env = drifted
        with pytest.raises(B.EnvDrift):
            R.restore(v["ref"], apply=True)
    finally:
        BB.running_env = real_env
    assert json.loads((vd / "VERSION.json").read_text()) == vj
    # and with everything back, the restore works
    assert rc_of(v, "--apply") == 0
    assert B.verify_version_records(v["ref"], rehash=True) == []


# --------------------------------------------------------------------------- #
# content acceptance (another operating system: other compressed bytes, other last bits)
# --------------------------------------------------------------------------- #
def _other_platform(monkeypatch, *, noise: bool):
    """The regenerated files as another platform could write them: uncompressed members (other bytes, the same
    arrays), and with ``noise`` the points moved by one float32 rounding step on every 5th point."""
    real = R.regenerate_arrays

    def other(vd, job, *, bin_height_m):
        a, _ = real(vd, job, bin_height_m=bin_height_m)
        if noise and "points_xyz" in a:
            x = np.array(a["points_xyz"], copy=True)
            x[::5] = np.nextafter(x[::5], np.float32(np.inf))
            a = {**a, "points_xyz": x}
        buf = io.BytesIO()
        np.savez(buf, **a)
        return a, buf.getvalue()

    monkeypatch.setattr(R, "regenerate_arrays", other)


def test_record_content_is_recorded_once_through_the_version_records(built):
    v = built
    res = R.record_content(v["ref"], workers=2, specs_root=v["specs"])
    rows = C.read_record(v["vd"] / R.CONTENT_FILE)
    assert set(rows) == set(v["derived"]) and res["files"] == len(rows)
    assert R.CONTENT_FILE in B.read_records(v["vd"] / B.RECORDS_FILE)
    assert B.verify_version_records(v["ref"], rehash=True) == []
    for s in ("base", "base_zshift"):
        assert SUB.verify_subset(L.DatasetRef("vt", s, v["root"]), v["specs"]).ok
    log = json.loads((v["vd"] / "VERSION.json").read_text())["append_log"]
    assert log[-1]["event"] == "record-content" and log[-1]["files"] == len(rows)
    with pytest.raises(B.Refused, match="written once"):
        R.record_content(v["ref"])


@pytest.mark.parametrize("noise,level", [(False, "content"), (True, "equivalent")])
def test_other_bytes_are_accepted_by_content_and_recorded(built, monkeypatch, noise, level):
    v = built
    R.record_content(v["ref"], workers=1, specs_root=v["specs"])
    gone = [p for p in v["derived"] if p.startswith(("samples_rotated/", "samples_zshift/"))][:4]
    listed0 = B.read_files(v["vd"] / B.FILES_FILE)
    remove(v, gone)
    _other_platform(monkeypatch, noise=noise)
    with pytest.raises(R.RestoreError, match="differ"):
        R.restore(v["ref"], apply=True, workers=1, exact=True)
    assert not any((v["vd"] / r).exists() for r in gone)
    res = R.restore(v["ref"], apply=True, workers=1, specs_root=v["specs"])
    assert res["restored"] == len(gone) and res["levels"][level] == len(gone) and res["levels"]["bytes"] == 0
    listed = B.read_files(v["vd"] / B.FILES_FILE)
    acc = (v["vd"] / R.ACCEPTED_FILE).read_text().splitlines()
    assert acc[0].split("\t") == list(R.ACCEPTED_HEADER) and len(acc) == 1 + len(gone)
    for line in acc[1:]:
        rel, lsize, lsha, size, sha, lv, dev = line.split("\t")
        assert (int(lsize), lsha) == listed0[rel] and listed[rel] == (int(size), sha) and lv == level
        assert hashlib.sha256((v["vd"] / rel).read_bytes()).hexdigest() == sha
    assert B.verify_version_records(v["ref"], rehash=True) == []
    for s in ("base", "base_zshift"):
        assert SUB.verify_subset(L.DatasetRef("vt", s, v["root"]), v["specs"]).ok
    cp = R.restore(v["ref"], check_present="all", workers=1)["check_present"]
    assert cp["n_failures"] == 0 and cp["accepted"] == cp["checked"]


def test_without_a_content_record_other_bytes_are_refused(built, monkeypatch):
    v = built
    gone = [p for p in v["derived"] if p.startswith("samples_rotated/")][:2]
    remove(v, gone)
    _other_platform(monkeypatch, noise=False)
    with pytest.raises(R.RestoreError, match="content.jsonl.gz"):
        R.restore(v["ref"], apply=True, workers=1)
    assert not any((v["vd"] / r).exists() for r in gone)
