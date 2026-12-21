"""Tests for ``dl_lidar_lai.data.build``: no-clobber publish, version lock, environment guard, writer guards and the
record rule of the synthetic data layout.

Everything writes into ``tmp_path``. One test reads the real data/v1 and data/v2 checks files (read-only; skipped when
the tree is absent) to show that the record rule reproduces them byte for byte.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from dl_lidar_lai.data import build as B
from dl_lidar_lai.data import layout as L

REAL_DATA = L.REPO / "data"                    # the data tree of this checkout
LEGACY_DATA = Path(L.LEGACY_DATA_PREFIXES[0])  # the data root the archived run configs record


# --------------------------------------------------------------------------- #
# publish                                                                     #
# --------------------------------------------------------------------------- #
def test_publish_is_no_clobber_and_never_writes_through_a_hard_link(tmp_path: Path):
    a = tmp_path / "d" / "a.bin"
    B.publish_bytes(a, b"one")
    twin = tmp_path / "d" / "twin.bin"
    os.link(a, twin)                                   # a hard-linked payload file
    with pytest.raises(B.PublishExists):
        B.publish_bytes(a, b"two")
    assert a.read_bytes() == twin.read_bytes() == b"one" and a.stat().st_nlink == 2
    # replace: the old inode keeps its other name and a .replaced-<utc> name; the new file is a new inode
    ino = a.stat().st_ino
    B.publish_bytes(a, b"two", replace=True)
    kept = list(a.parent.glob("a.bin.replaced-*"))
    assert a.read_bytes() == b"two" and twin.read_bytes() == b"one" and a.stat().st_ino != ino
    assert len(kept) == 1 and kept[0].stat().st_ino == ino
    assert not [p for p in a.parent.iterdir() if B.TMP_RE.match(p.name)]


def test_publish_tmp_never_replaces_a_name_that_appeared_meanwhile(tmp_path: Path):
    """The race the pre-check cannot close: dst appears after the temp was written; os.link refuses it."""
    dst = tmp_path / "a.npz"
    tmp = B.tmp_path(dst)
    tmp.write_bytes(b"new")
    dst.write_bytes(b"old")
    with pytest.raises(B.PublishExists):
        B.publish_tmp(tmp, dst)
    assert dst.read_bytes() == b"old" and not tmp.exists()


def test_publish_removes_its_temp_when_the_writer_fails(tmp_path: Path):
    def boom(fh):
        fh.write(b"partial")
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        B.publish_with(tmp_path / "x.npz", boom)
    assert list(tmp_path.iterdir()) == []


def test_publish_npz_bytes_equal_savez_to_the_path(tmp_path: Path):
    rng = np.random.default_rng(0)
    arrays = {"points_xyz": rng.normal(size=(500, 3)).astype(np.float32), "stand_id": np.array("s"),
              "n_points": np.asarray(500, dtype=np.int64)}
    np.savez_compressed(tmp_path / "ref.npz", **arrays)
    B.publish_npz(tmp_path / "new.npz", arrays)
    assert (tmp_path / "ref.npz").read_bytes() == (tmp_path / "new.npz").read_bytes()


def test_publish_dir_is_no_clobber(tmp_path: Path):
    t1 = B.tmp_path(tmp_path / "s.zarr")
    (t1 / "c").mkdir(parents=True)
    (t1 / "c" / "0").write_bytes(b"x")
    B.publish_dir(t1, tmp_path / "s.zarr")
    t2 = B.tmp_path(tmp_path / "s.zarr")
    t2.mkdir()
    with pytest.raises(B.PublishExists):
        B.publish_dir(t2, tmp_path / "s.zarr")
    assert (tmp_path / "s.zarr" / "c" / "0").read_bytes() == b"x"


def test_replace_record_makes_a_new_inode_and_refuses_linked_files(tmp_path: Path):
    p = tmp_path / "VERSION.json"
    p.write_bytes(b"{}")
    ino = p.stat().st_ino
    assert B.replace_record(p, b'{"a": 1}') == hashlib.sha256(b"{}").hexdigest()
    assert p.read_bytes() == b'{"a": 1}' and p.stat().st_ino != ino
    os.link(p, tmp_path / "link")
    with pytest.raises(B.Refused, match="hard-linked"):
        B.replace_record(p, b"{}")


# --------------------------------------------------------------------------- #
# lock and environment                                                        #
# --------------------------------------------------------------------------- #
def test_version_lock_refuses_a_second_builder(tmp_path: Path):
    ref = L.DatasetRef("v9", root=tmp_path)
    with B.version_lock(ref):
        with pytest.raises(B.LockBusy):
            with B.version_lock(ref):
                pass
    with B.version_lock(ref):          # released
        pass
    assert ref.lock_file.is_file() and B.classify(".lock") == "skip"


def test_env_guard_refuses_drift_unless_allowed():
    running = B.running_env()
    vj = {"spec": {"contract": {"env": {"pins": dict(running)}}}}
    assert B.check_env(vj)["drift"] == {}
    vj["spec"]["contract"]["env"]["pins"]["numpy"] = "1.0.0"
    with pytest.raises(B.EnvDrift, match="numpy"):
        B.check_env(vj)
    rec = B.check_env(vj, allow_drift=True)
    assert rec["drift"] == {"numpy": ["1.0.0", running["numpy"]]} and rec["allow_env_drift"] is True
    # the running env of this test is the pinned v2 env (numpy 2.4.3, zlib 1.3.2, zarr 3.1.6, ...)
    v2 = json.loads((REAL_DATA / "v2" / "VERSION.json").read_text()) if (REAL_DATA / "v2").is_dir() else None
    if v2 is not None:
        assert B.env_drift(B.env_pins(v2)) == {}


# --------------------------------------------------------------------------- #
# writer guards                                                               #
# --------------------------------------------------------------------------- #
def test_writers_refuse_legacy_roots_and_protected_roots(tmp_path: Path):
    # a legacy root, also as the parent of a version folder
    for root in (f"{L.LEGACY_DATA_PREFIXES[0]}/v2_all_stands", f"{L.LEGACY_DATA_PREFIXES[1]}/new_all_stands"):
        with pytest.raises(B.Refused, match="legacy"):
            B.check_writer(L.DatasetRef("v2", root=root))
    with pytest.raises(B.Refused, match="legacy root"):
        B.ref_for_writer({"output_root": f"{L.LEGACY_DATA_PREFIXES[0]}/v2_foliage_max75"})
    with pytest.raises(B.Refused, match="dataset"):
        B.ref_for_writer({"output_root": str(tmp_path)})
    # smoke and test runs (pytest sets PYTEST_CURRENT_TEST) never write REPO/data or the real data mount
    assert B.is_smoke_run()
    for root in (L.REPO / "data", LEGACY_DATA, LEGACY_DATA / "sub"):
        with pytest.raises(B.Refused, match="smoke/test"):
            B.check_writer(L.DatasetRef("v2", root=root))
    link = tmp_path / "sneaky"
    link.symlink_to(L.REPO)                           # through a symlink too
    with pytest.raises(B.Refused, match="smoke/test"):
        B.check_root(link / "data")


def _frozen_version(root: Path, oracle_paths: list[str]) -> L.DatasetRef:
    ref = L.DatasetRef("v1", root=root)
    ref.checks_dir.mkdir(parents=True)
    text = "path\tkind\n" + "".join(f"{p}\t{p.split('/')[0]}\n" for p in oracle_paths)
    raw = gzip.compress(text.encode(), mtime=0)
    (ref.checks_dir / "regeneration_oracle.tsv.gz").write_bytes(raw)
    vj = {"spec": {"lifecycle": "frozen", "integrity": {"regeneration_oracle": {
        "file": "regeneration_oracle.tsv.gz", "n": len(oracle_paths), "sha256": hashlib.sha256(raw).hexdigest()}}}}
    ref.version_json.write_text(json.dumps(vj))
    return ref


def test_a_frozen_version_accepts_only_its_regeneration_oracle(tmp_path: Path):
    ok = "samples_rotated/s1/s1__c000_000__rot090.npz"
    ref = _frozen_version(tmp_path, [ok])
    B.check_writer(ref, rels=[ok])
    with pytest.raises(B.Refused, match="frozen"):
        B.check_writer(ref)                                    # nothing named
    with pytest.raises(B.Refused, match="not in its regeneration oracle"):
        B.check_writer(ref, rels=[ok, "samples/s1/s1__c000_000.npz"])
    # a tampered oracle is refused, not trusted
    (ref.checks_dir / "regeneration_oracle.tsv.gz").write_bytes(gzip.compress(b"path\tkind\nx/y\tx\n", mtime=0))
    with pytest.raises(B.Refused, match="sha256"):
        B.check_writer(ref, rels=[ok])


# --------------------------------------------------------------------------- #
# the record rule                                                             #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("rel,cat", [
    ("samples/s/s__c000_000.npz", "files"),
    ("filtered_pc/s/combined_points_classified_zmin1m.las", "files"),
    ("voxels_1m/s/s.zarr/leaf_area_m2/c/0/0/0", "files"),
    ("voxels_1m/s/s.zarr/zarr.json", "files"),
    ("voxels_1m/s/s_voxel_meta.json", "records"),
    ("samples/s/_records.jsonl", "records"),
    ("samples_zshift/samples_zshift_index.parquet", "records"),
    ("subsets/x/zarr/train/store.zarr/metadata/zarr.json", "store"),
    ("subsets/x/zarr/train/store_info.json", "records"),
    ("subsets/x/splits.json", "records"),
    ("_internal/records/v2_all_stands/checks/x.json", "records"),
    ("VERSION.json", "skip"), ("checks/records.sha256", "skip"), (".lock", "skip"),
    ("checks/files.sha256", "records"),
])
def test_classify(rel: str, cat: str):
    assert B.classify(rel) == cat


def _tiny_version(vd: Path) -> None:
    for st in ("s1", "s2"):
        (vd / "samples" / st).mkdir(parents=True)
        np.savez_compressed(vd / "samples" / st / f"{st}__c000_000.npz", x=np.arange(3))
        (vd / "samples" / st / "_records.jsonl").write_text('{"a": 1}\n')
    (vd / "checks").mkdir()
    (vd / "checks" / "stands.csv").write_text("stand_id\ns1\ns2\n")
    (vd / "_internal" / "records" / "r").mkdir(parents=True)
    (vd / "_internal" / "records" / "r" / "old.json").write_text("{}")
    st = vd / "subsets" / "x" / "zarr" / "test" / "store.zarr"
    st.mkdir(parents=True)
    (st / "zarr.json").write_text("{}")


def test_version_records_format_order_classes_and_tree_verify(tmp_path: Path):
    vd = tmp_path / "v9"
    _tiny_version(vd)
    vr = B.version_records(vd)
    (vd / B.FILES_FILE).write_bytes(vr.files_bytes)
    vr = B.version_records(vd)
    (vd / B.RECORDS_FILE).write_bytes(vr.records_bytes)
    files = (vd / B.FILES_FILE).read_text().splitlines()
    assert files[0] == "path\tsize\tsha256" and [r.split("\t")[0] for r in files[1:]] == [
        "samples/s1/s1__c000_000.npz", "samples/s2/s2__c000_000.npz"]
    recs = [r.split("\t") for r in (vd / B.RECORDS_FILE).read_text().splitlines()]
    assert recs[0] == ["path", "size", "sha256", "class"]
    assert [(r[0], r[3]) for r in recs[1:]] == [
        ("_internal/records/r/old.json", "record"), ("checks/files.sha256", "generated"),
        ("checks/stands.csv", "generated"), ("samples/s1/_records.jsonl", "converted"),
        ("samples/s2/_records.jsonl", "converted")]
    assert (vd / B.RECORDS_FILE).read_bytes().endswith(b"converted\n")
    vj = {"spec": {"integrity": B.integrity_pins(vr)}}
    (vd / "VERSION.json").write_text(json.dumps(vj))
    ref = L.DatasetRef("v9", root=tmp_path)
    assert B.verify_version_records(ref, rehash=True) == []
    # a changed record, an unlisted record and a lost payload file are all found
    (vd / "samples" / "s1" / "_records.jsonl").write_text('{"a": 2}\n')
    assert any("changed" in p for p in B.verify_version_records(ref))
    (vd / "samples" / "s1" / "_records.jsonl").write_text('{"a": 1}\n')
    (vd / "samples" / "s1" / "stray.json").write_text("{}")
    assert any("not in checks/records.sha256" in p for p in B.verify_version_records(ref))
    (vd / "samples" / "s1" / "stray.json").unlink()
    (vd / "samples" / "s2" / "s2__c000_000.npz").unlink()
    assert any("files.sha256: differs" in p for p in B.verify_version_records(ref))


def test_additive_update_pins_and_append_log_and_refuses_lost_payload(tmp_path: Path):
    vd = tmp_path / "v9"
    _tiny_version(vd)
    vr = B.version_records(vd)
    (vd / B.FILES_FILE).write_bytes(vr.files_bytes)
    vr = B.version_records(vd)
    (vd / B.RECORDS_FILE).write_bytes(vr.records_bytes)
    import yaml

    spec = yaml.safe_load((L.REPO / "configs" / "datasets" / "v2.yaml").read_text())   # a complete version spec
    spec["integrity"] = B.integrity_pins(vr)
    vj = {"version": "v9", "spec": spec, "subsets": {}, "append_log": [{"event": "x"}]}
    (vd / "VERSION.json").write_text(json.dumps(vj))
    ref = L.DatasetRef("v9", root=tmp_path)
    # add a payload file and a record
    np.savez_compressed(vd / "samples" / "s1" / "s1__c002_000.npz", x=np.arange(4))
    (vd / "subsets" / "x" / "splits.json").write_text("{}")
    with B.version_lock(ref):
        with pytest.raises(B.BuildError, match="not written by this build"):
            B.additive_update(ref, written={}, event={"event": "t"})
        # new payload the build did not write or plan is never adopted
        with pytest.raises(B.BuildError, match="did not write or plan"):
            B.additive_update(ref, written={"subsets/x/splits.json": "generated"}, event={"event": "t"})
        ev = B.additive_update(ref, written={"subsets/x/splits.json": "generated"}, event={"event": "t"},
                               payload_written=["samples/s1/s1__c002_000.npz"])
    assert ev["added_payload"] == 1 and ev["records_written"] == ["subsets/x/splits.json"]
    vj2 = json.loads((vd / "VERSION.json").read_text())
    assert [e["event"] for e in vj2["append_log"]] == ["x", "t"]
    assert vj2["spec"]["integrity"] == ev["integrity"] == B.integrity_pins(B.version_records(
        vd, prior_files=B.read_files(vd / B.FILES_FILE), prior_records=B.read_records(vd / B.RECORDS_FILE)))
    assert vj2["kinds"] == {"samples": {"files": 3, "bytes": sum(
        (vd / p).stat().st_size for p in B.read_files(vd / B.FILES_FILE))}}
    assert B.verify_version_records(ref, rehash=True) == []
    assert ".lock" not in (vd / B.RECORDS_FILE).read_text()
    # not additive: a listed payload file is gone
    (vd / "samples" / "s2" / "s2__c000_000.npz").unlink()
    with pytest.raises(B.BuildError, match="not additive"):
        B.additive_update(ref, written={}, event={"event": "t2"})


@pytest.mark.skipif(not (REAL_DATA / "v2" / "checks" / "records.sha256").is_file(), reason="no real data tree")
@pytest.mark.parametrize("version", ["v1", "v2"])
def test_the_rule_reproduces_the_staged_checks_files_of_the_real_tree(version: str):
    """The record rule reproduces data/<v>/checks/{files,records}.sha256 exactly
    (read-only: the tree is walked with lstat, the records are hashed, payload sha256 come from files.sha256)."""
    vd = REAL_DATA / version
    vr = B.version_records(vd, prior_files=B.read_files(vd / B.FILES_FILE))
    assert vr.files_bytes == (vd / B.FILES_FILE).read_bytes()
    assert vr.records_bytes == (vd / B.RECORDS_FILE).read_bytes()
    assert B.verify_version_records(L.DatasetRef(version, root=REAL_DATA)) == []


# --------------------------------------------------------------------------- #
# producers: no in-place writes, explicit lists, relative records              #
# --------------------------------------------------------------------------- #
def _tiny_voxel_store(path: Path, *, nx: int = 8, ny: int = 8, nz: int = 10, seed: int = 0) -> None:
    import zarr

    rng = np.random.default_rng(seed)
    leaf = rng.uniform(0, 1, (nx, ny, nz)).astype(np.float32)
    counts = np.full((nx, ny, nz), 3, dtype=np.uint32)
    offsets = np.concatenate([[0], np.cumsum(counts.ravel())]).astype(np.uint64)
    idx = np.repeat(np.arange(nx * ny * nz), 3)
    i, j, k = np.unravel_index(idx, (nx, ny, nz))
    pts = (np.c_[i, j, k] + rng.uniform(0.05, 0.95, (idx.size, 3))).astype(np.float32)
    g = zarr.open_group(str(path), mode="w")
    for name, data in (("leaf_area_m2", leaf), ("point_count", counts), ("point_offsets", offsets),
                       ("points_xyz", pts)):
        g.create_array(name, data=data)
    g.attrs.update({"origin": [0.0, 0.0, 0.0], "resolution": 1.0, "shape": [nx, ny, nz]})


def test_samples_writer_is_no_clobber_whole_file_records_and_relative_paths(tmp_path: Path):
    from dl_lidar_lai.preprocessing.samples import SampleSpec, write_samples_for_stand

    vd = tmp_path / "v9"
    store = vd / "voxels_1m" / "s1" / "s1.zarr"
    _tiny_voxel_store(store)
    spec = SampleSpec(context_size_xy=6, prediction_size_xy=2, prediction_size_z=2, stride_xy=2, max_height_m=10)
    out = vd / "samples" / "s1"
    recs = write_samples_for_stand(stand_id="s1", zarr_path=store, out_dir=out, spec=spec, path_base=vd)
    assert recs and all(r["path"] == f"samples/s1/{r['sample_id']}.npz" for r in recs)
    lines = (out / "_records.jsonl").read_text().splitlines()
    assert [json.loads(x)["path"] for x in lines] == [r["path"] for r in recs]
    npz = sorted(out.glob("*.npz"))
    inos = {p: p.stat().st_ino for p in npz}
    rec_ino = (out / "_records.jsonl").stat().st_ino
    # resume: nothing rewritten, the records file not replaced
    write_samples_for_stand(stand_id="s1", zarr_path=store, out_dir=out, spec=spec, path_base=vd)
    assert {p: p.stat().st_ino for p in npz} == inos and (out / "_records.jsonl").stat().st_ino == rec_ino
    # a hard-linked sample is never written through: without resume the existing file is an error
    os.link(npz[0], tmp_path / "twin.npz")
    before = (tmp_path / "twin.npz").read_bytes()
    with pytest.raises(B.PublishExists):
        write_samples_for_stand(stand_id="s1", zarr_path=store, out_dir=out, spec=spec, resume=False, path_base=vd)
    assert (tmp_path / "twin.npz").read_bytes() == before
    # a lost sample is regenerated byte-identically and the records file is replaced by a new inode
    lost = npz[-1]
    data = lost.read_bytes()
    lost.unlink()
    write_samples_for_stand(stand_id="s1", zarr_path=store, out_dir=out, spec=spec, path_base=vd)
    assert lost.read_bytes() == data and (out / "_records.jsonl").stat().st_ino != rec_ino


def test_thin_and_rotate_use_explicit_lists_never_write_in_place_and_report_bad_outputs(tmp_path: Path):
    from dl_lidar_lai.preprocessing.rotate import rotate_directory
    from dl_lidar_lai.preprocessing.thinning import thin_directory

    d = tmp_path / "samples" / "s1"
    rng = np.random.default_rng(1)
    for k in range(3):
        B.publish_npz(d / f"s1__c00{k}_000.npz", {
            "points_xyz": rng.normal(size=(50, 3)).astype(np.float32), "n_points": np.asarray(50, dtype=np.int64),
            "stand_id": np.array("s1"), "sample_id": np.array(f"s1__c00{k}_000"), "augmentation": np.array("none"),
            "prediction_origin_world": np.zeros(3, np.float32), "prediction_size_m": np.ones(3, np.float32),
            "context_origin_world": np.zeros(3, np.float32), "context_size_m": np.ones(3, np.float32)})
    (d / "stray__c009_000.npz").write_bytes(b"not a sample")          # another subset's or a stray file
    files = sorted(d.glob("s1__*.npz"))
    th, ro = tmp_path / "thin" / "s1", tmp_path / "rot" / "s1"
    assert len(thin_directory(d, th, remove_percent_list=[10], seed=1337, files=files)) == 3
    assert len(rotate_directory(d, ro, angles_deg=[90], files=files)) == 3
    t0 = sorted(th.glob("*.npz"))[0]
    os.link(t0, tmp_path / "twin.npz")
    with pytest.raises(B.PublishExists):
        thin_directory(d, th, remove_percent_list=[10], seed=1337, files=files, resume=False)
    with pytest.raises(B.PublishExists):
        rotate_directory(d, ro, angles_deg=[90], files=files, resume=False)
    assert (tmp_path / "twin.npz").read_bytes() == t0.read_bytes()
    # a truncated output is reported on resume (never deleted, never kept silently)
    r0 = sorted(ro.glob("*.npz"))[0]
    os.chmod(r0, 0o644)                                              # published read-only
    r0.write_bytes(r0.read_bytes()[:100])
    with pytest.raises(ValueError, match="does not open"):
        rotate_directory(d, ro, angles_deg=[90], files=files)
    t0.unlink()
    t0.write_bytes(b"PK broken")
    with pytest.raises(ValueError, match="does not open"):
        thin_directory(d, th, remove_percent_list=[10], seed=1337, files=files)
    assert t0.read_bytes() == b"PK broken"


def test_build_splits_never_adds_stands_found_on_disk(tmp_path: Path):
    from dl_lidar_lai.splits.stand_split import build_splits

    def sample(root: Path, st: str):
        B.publish_npz(root / st / f"{st}__c000_000.npz", {"stand_id": np.array(st), "x": np.zeros(1)})

    root = tmp_path / "samples"
    for s in ("a", "b", "c", "d"):
        sample(root, s)
    out = tmp_path / "splits.json"
    build_splits(sample_roots=[root], ratios={"train": 0.5, "val": 0.25, "test": 0.25}, seed=0, out_path=out)
    ino = out.stat().st_ino
    sample(root, "e")                                    # a stand of another subset appears in the shared folder
    with pytest.raises(ValueError, match="never adds stands"):
        build_splits(sample_roots=[root], ratios={"train": 0.5, "val": 0.25, "test": 0.25}, seed=0, out_path=out)
    assert out.stat().st_ino == ino
    s = build_splits(sample_roots=[root], ratios={"train": 0.5, "val": 0.25, "test": 0.25}, seed=0, out_path=out,
                     allow_new_stands=True)
    assert "e" in {x for v in s["stands"].values() for x in v} and out.stat().st_ino != ino


def _tiny_las(path: Path, n: int = 400, seed: int = 0) -> None:
    import laspy

    rng = np.random.default_rng(seed)
    hdr = laspy.LasHeader(point_format=1, version="1.2")
    hdr.scales = np.array([0.001, 0.001, 0.001])
    hdr.offsets = np.array([0.0, 0.0, 0.0])
    las = laspy.LasData(hdr)
    las.x, las.y, las.z = rng.uniform(0, 6, n), rng.uniform(0, 6, n), rng.uniform(0, 8, n)
    las.number_of_returns = np.ones(n, dtype=np.uint8)
    las.return_number = np.ones(n, dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    las.write(str(path))


def test_ground_filter_writes_a_temp_then_publishes_the_same_bytes(tmp_path: Path):
    import laspy

    from dl_lidar_lai.preprocessing.ground_filter import filter_las_file, zmin_filter

    src = tmp_path / "scan" / "combined_points_classified.las"
    _tiny_las(src)
    out = tmp_path / "v9" / "filtered_pc" / "s1" / "combined_points_classified_zmin1m.las"
    st = filter_las_file(src, out, keep_mask_fn=zmin_filter(1))
    assert not st["skipped"] and 0 < st["n_kept"] < st["n_in"]
    # the plain route: laspy writing straight into the output path, chunk by chunk
    ref = tmp_path / "legacy.las"
    with laspy.open(str(src)) as r, laspy.open(str(ref), mode="w", header=r.header) as w:
        for ch in r.chunk_iterator(2_000_000):
            w.write_points(ch[np.asarray(ch.z) >= 1])
    assert out.read_bytes() == ref.read_bytes()
    assert sorted(p.name for p in out.parent.iterdir()) == [out.name]          # no temp left
    ino = out.stat().st_ino
    assert filter_las_file(src, out, keep_mask_fn=zmin_filter(1))["skipped"] and out.stat().st_ino == ino
    filter_las_file(src, out, keep_mask_fn=zmin_filter(1), overwrite=True)    # keeps the old file, never truncates it
    assert len(list(out.parent.glob(out.name + ".replaced-*"))) == 1 and out.stat().st_ino != ino


def test_voxelize_publishes_the_store_no_clobber_with_relative_sidecar_paths(tmp_path: Path):
    import zarr

    from dl_lidar_lai.preprocessing.voxelize import voxelize_stand

    mesh = tmp_path / "mesh" / "s1"
    mesh.mkdir(parents=True)
    (mesh / "forest_combined.mtl").write_text("newmtl leaves_beech\nKd 0 1 0\n")
    verts = [(x, y, z) for x in (0.5, 2.5, 4.5) for y in (0.5, 2.5, 4.5) for z in (2.0, 6.0)]
    faces = [(1, 3, 5), (2, 4, 6), (7, 9, 11)]
    (mesh / "forest_combined.obj").write_text("mtllib forest_combined.mtl\n" + "".join(
        f"v {x} {y} {z}\n" for x, y, z in verts) + "usemtl leaves_beech\n" + "".join(
        f"f {a} {b} {c}\n" for a, b, c in faces))
    vd = tmp_path / "v9"
    las = vd / "filtered_pc" / "s1" / "combined_points_classified_zmin1m.las"
    _tiny_las(las)
    out = vd / "voxels_1m" / "s1"
    kw = dict(stand_id="s1", mesh_path=mesh / "forest_combined.obj", mtl_path=mesh / "forest_combined.mtl",
              points_path=las, out_zarr_path=out / "s1.zarr", out_meta_path=out / "s1_voxel_meta.json",
              path_base=vd)
    meta = voxelize_stand(**kw)
    assert meta["zarr_path"] == "voxels_1m/s1/s1.zarr" and meta["points_path"] == las.relative_to(vd).as_posix()
    assert json.loads((out / "s1_voxel_meta.json").read_text())["zarr_path"] == "voxels_1m/s1/s1.zarr"
    assert sorted(p.name for p in out.iterdir()) == ["s1.zarr", "s1_voxel_meta.json"]       # no temp folder left
    g = zarr.open_group(str(out / "s1.zarr"), mode="r")
    assert g["point_count"][...].sum() == 400 and g.attrs["stand_id"] == "s1"
    chunk_inos = {p: p.stat().st_ino for p in (out / "s1.zarr").rglob("*") if p.is_file()}
    voxelize_stand(**kw)                                                    # exists: skipped, nothing touched
    assert {p: p.stat().st_ino for p in chunk_inos} == chunk_inos
    voxelize_stand(**kw, overwrite=True)                                    # the old store is kept, never removed
    kept = list(out.glob("s1.zarr.replaced-*"))
    assert len(kept) == 1 and {p.relative_to(kept[0]) for p in kept[0].rglob("*") if p.is_file()} == {
        p.relative_to(out / "s1.zarr") for p in chunk_inos}


def test_discover_stands_pins_the_scan_run(tmp_path: Path, caplog):
    from dl_lidar_lai.utils.io import discover_stands

    mesh, scan = tmp_path / "mesh", tmp_path / "scan"
    (mesh / "s1").mkdir(parents=True)
    (mesh / "s1" / "forest_combined.obj").write_text("")
    for run, t in (("2026-01-01_00-00-00", 1_000_000_000), ("2026-02-01_00-00-00", 2_000_000_000)):
        p = scan / "s1" / run / "combined" / "combined_points_classified.las"
        p.parent.mkdir(parents=True)
        p.write_text(run)
        os.utime(p, (t, t))
    old = "s1/2026-01-01_00-00-00"
    pairs, probs = discover_stands(mesh, scan, include=["s1"], pinned_scan_dirs={"s1": old})
    assert not probs and pairs[0].points_path == scan / old / "combined" / "combined_points_classified.las"
    pairs, probs = discover_stands(mesh, scan, include=["s1"], pinned_scan_dirs={})
    assert not pairs and "no pinned scan run" in probs[0]
    pairs, _ = discover_stands(mesh, scan, include=["s1"])                 # no pinned scan dir: the newest, warned
    assert pairs[0].points_path.parent.parent.name == "2026-02-01_00-00-00"
