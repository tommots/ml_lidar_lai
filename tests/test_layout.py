"""Tests of the synthetic dataset layout and its legacy name map (dl_lidar_lai.data.layout)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from dl_lidar_lai.data import layout as L
from dl_lidar_lai.splits.stand_split import load_splits

S = "stand_4trees_deciduous_dist4m_height10m_dens000_foliage020"
P_SSD, P_OLD = L.LEGACY_DATA_PREFIXES   # the data roots the archived records name


@pytest.fixture()
def root(tmp_path, monkeypatch):
    r = tmp_path / "data"
    r.mkdir()
    monkeypatch.setenv(L.DATA_ROOT_ENV, str(r))
    return r


def test_ref_paths(root):
    ref = L.DatasetRef("v2", "foliage_max75_zshift")
    assert ref.root == root
    assert ref.version_dir == root / "v2"
    assert ref.splits_file == root / "v2/subsets/foliage_max75_zshift/splits.json"
    assert ref.zarr_store("train") == root / "v2/subsets/foliage_max75_zshift/zarr/train/store.zarr"
    assert ref.store_info("test") == root / "v2/subsets/foliage_max75_zshift/zarr/test/store_info.json"
    assert ref.kind_dir("samples_zshift_probe") == root / "v2/samples_zshift_probe"
    with pytest.raises(L.LayoutError):
        ref.kind_dir("samples_zshift_test")
    with pytest.raises(L.LayoutError):
        ref.zarr_store("holdout")
    with pytest.raises(L.LayoutError):
        L.DatasetRef("V2")
    with pytest.raises(L.LayoutError):
        L.DatasetRef("v2").subset_dir


def test_resolve_relativize(root):
    ref = L.DatasetRef("v2", "all_stands")
    e = f"samples/{S}/{S}__c010_012.npz"
    p = ref.resolve(e)
    assert p == root / "v2" / "samples" / S / f"{S}__c010_012.npz"
    assert ref.relativize(p) == e
    assert ref.resolve(str(p)) == p                       # absolute under the version: accepted
    for bad in ("", "samples", "../v1/samples/x/y.npz", "samples/./x.npz", "samples//x.npz", "/etc/passwd",
                str(root / "v1" / "samples" / S / "x.npz")):
        with pytest.raises(L.LayoutError):
            ref.resolve(bad)
    with pytest.raises(L.LayoutError):
        ref.relativize(root / "v1" / "samples" / S / "x.npz")


def test_legacy_map(root):
    m = L.map_legacy_path
    assert m(f"{P_SSD}/v2_foliage_max75_zshift/samples/splits.json") == root / "v2/subsets/foliage_max75_zshift/splits.json"
    assert m(f"{P_SSD}/v2_foliage_max75/samples/samples_index.parquet") == root / "v2/subsets/foliage_max75/samples_index.parquet"
    assert m(f"{P_SSD}/v2_all_stands_zshift/samples/probe_files.json") == root / "v2/subsets/all_stands_zshift/probe_files.json"
    assert m(f"{P_SSD}/v2_all_stands/samples/zarr/test/store.zarr") == root / "v2/subsets/all_stands/zarr/test/store.zarr"
    assert m(f"{P_SSD}/v2_all_stands/samples/zarr/test/store.zarr/points/xyz/c/0/0") == \
        root / "v2/subsets/all_stands/zarr/test/store.zarr/points/xyz/c/0/0"
    # payload of every legacy root lands in the shared base of its version
    for name in ("v2_all_stands", "v2_foliage_max75", "v2_all_stands_zshift", "v2_foliage_max75_zshift"):
        assert m(f"{P_SSD}/{name}/samples_rotated/{S}/{S}__c000_000__rot090.npz") == \
            root / "v2/samples_rotated" / S / f"{S}__c000_000__rot090.npz"
    assert m(f"{P_OLD}/new_all_stands/samples/{S}/{S}__c000_000.npz") == root / "v1/samples" / S / f"{S}__c000_000.npz"
    assert m(f"{P_SSD}/new_deciduous") == root / "v1/subsets/deciduous"
    # per-root kind indexes and records: verbatim history
    assert m(f"{P_SSD}/v2_foliage_max75/samples_rotated/samples_rotated_index.parquet") == \
        root / "v2/_internal/records/v2_foliage_max75/samples_rotated/samples_rotated_index.parquet"
    assert m(f"{P_SSD}/v2_all_stands/checks/v2_verify.json") == root / "v2/_internal/records/v2_all_stands/checks/v2_verify.json"
    for bad in (f"{P_SSD}/v2_all_stands/samples/zarr/holdout/store.zarr", f"{P_SSD}/v2_all_stands/other/x",
                f"{P_SSD}/v2_all_stands_zshiftX/samples/splits.json", f"{P_SSD}/validation/ecosense/x", "/tmp/x"):
        with pytest.raises(L.LayoutError):
            m(bad)
    assert not L.is_legacy_path(f"{P_SSD}/validation/ecosense/samples")
    assert L.is_legacy_path(f"{P_OLD}/new_foliage_max75/samples/splits.json")


def test_legacy_map_folders_are_consistent_with_their_children(root):
    """map(dir)/x == map(dir/x) for every legacy folder a reader may map and then list or glob."""
    m = L.map_legacy_path
    T = f"{S}__c000_000"
    folders = {   # legacy folder -> its children in the legacy layout
        f"{P_SSD}/v2_foliage_max75/samples/{S}": [f"{T}.npz", "_records.jsonl"],
        f"{P_SSD}/v2_all_stands/voxels_1m/{S}": [f"{S}.zarr", f"{S}_voxel_meta.json"],
        f"{P_SSD}/v2_all_stands/voxels_1m/{S}/{S}.zarr": ["zarr.json", "leaf_area_m2"],
        f"{P_OLD}/new_all_stands/filtered_pc/{S}": ["combined_points_classified_zmin1m.las"],
        f"{P_SSD}/v2_all_stands/samples_rotated/{S}": [f"{T}__rot090.npz"],
        f"{P_SSD}/v2_all_stands_zshift/samples_zshift_probe/{S}": [f"{T}__zshift+10m.npz"],
        f"{P_SSD}/v2_all_stands_zshift/samples/{S}": [f"{T}.npz"],           # a legacy symlink to the base stand
        f"{P_SSD}/v2_foliage_max75/samples/zarr": ["train", "val", "test"],
        f"{P_SSD}/v2_foliage_max75/samples/zarr/train": ["store.zarr"],
        f"{P_SSD}/v2_foliage_max75_zshift/checks": ["v2_verify.json"],        # a legacy symlink to the parent root
        f"{P_SSD}/v2_all_stands/logs": ["run.log"],
    }
    for d, kids in folders.items():
        md = m(d)
        for x in kids:
            assert m(f"{d}/{x}") == md / x, (d, x)
    # stand folders land in the shared base of the version, never in a records folder
    assert m(f"{P_SSD}/v2_foliage_max75/samples/{S}") == root / "v2/samples" / S
    assert m(f"{P_SSD}/v2_foliage_max75/voxels_1m/{S}") == root / "v2/voxels_1m" / S
    assert m(f"{P_SSD}/v2_foliage_max75/samples/zarr") == root / "v2/subsets/foliage_max75/zarr"
    # record paths through the z-shift roots' folder symlinks name the parent root's verbatim copies
    assert m(f"{P_SSD}/v2_foliage_max75_zshift/checks/v2_verify.json") == \
        root / "v2/_internal/records/v2_foliage_max75/checks/v2_verify.json"
    assert m(f"{P_SSD}/new_foliage_max75_zshift/samples_rotated/samples_rotated_index.parquet") == \
        root / "v1/_internal/records/new_foliage_max75/samples_rotated/samples_rotated_index.parquet"
    assert m(f"{P_SSD}/v2_all_stands_zshift/logs/run.log") == root / "v2/_internal/records/v2_all_stands_zshift/logs/run.log"
    assert m(f"{P_SSD}/v2_all_stands_zshift/samples_zshift/samples_zshift_index.parquet") == \
        root / "v2/_internal/records/v2_all_stands_zshift/samples_zshift/samples_zshift_index.parquet"
    # a whole kind folder would widen to the version union: still refused
    for bad in (f"{P_SSD}/v2_foliage_max75/samples", f"{P_SSD}/v2_foliage_max75/voxels_1m",
                f"{P_SSD}/v2_all_stands/samples_rotated", f"{P_SSD}/v2_all_stands/samples/zarr/holdout"):
        with pytest.raises(L.LayoutError):
            m(bad)


def test_cfg(root):
    new = {"dataset": {"version": "v2", "subset": "foliage_max75_zshift"}, "splits": {"output_file": "splits.json"}}
    assert L.splits_file_from_cfg(new) == root / "v2/subsets/foliage_max75_zshift/splits.json"
    probe = {**new, "splits": {"output_file": "probe_files.json"}}
    assert L.splits_file_from_cfg(probe) == root / "v2/subsets/foliage_max75_zshift/probe_files.json"
    old = {"output_root": f"{P_SSD}/v2_all_stands_zshift", "samples": {"output_subdir": "samples"},
           "splits": {"output_file": "splits.json"}}
    assert L.splits_file_from_cfg(old) == root / "v2/subsets/all_stands_zshift/splits.json"
    assert L.ref_from_cfg(old) == L.DatasetRef("v2", "all_stands_zshift")
    other = {"output_root": str(L.REPO / "experimental/x/data/v3"), "samples": {"output_subdir": "samples"},
             "splits": {"output_file": "splits.json"}}
    assert L.splits_file_from_cfg(other) == Path(other["output_root"]) / "samples/splits.json"
    assert not L.is_layout_cfg(other)
    with pytest.raises(L.LayoutError):
        L.ref_from_cfg(other)


def test_load_splits(root):
    ref = L.DatasetRef("v2", "foliage_max75_zshift")
    ref.subset_dir.mkdir(parents=True)
    rel = [f"samples/{S}/{S}__c000_002.npz", f"samples/{S}/{S}__c000_000.npz"]   # order is kept, never re-sorted
    ref.splits_file.write_text(json.dumps({"files": {"test": rel, "train": []}, "stands": {S: "test"}}))
    d = load_splits(ref.splits_file)
    assert d["files"]["test"] == [str(root / "v2" / e) for e in rel]
    assert d["stands"] == {S: "test"}
    # the legacy path of the same file reads the layout's file (never the legacy root)
    d2 = load_splits(f"{P_SSD}/v2_foliage_max75_zshift/samples/splits.json")
    assert d2 == d
    # legacy absolute entries inside a layout file are mapped into the version
    ref.splits_file.write_text(json.dumps({"files": {"test": [f"{P_SSD}/v2_foliage_max75/samples/{S}/{S}__c000_000.npz"]}}))
    assert load_splits(ref.splits_file)["files"]["test"] == [str(root / "v2/samples" / S / f"{S}__c000_000.npz")]
    # ... but not entries of another version
    ref.splits_file.write_text(json.dumps({"files": {"test": [f"{P_SSD}/new_all_stands/samples/{S}/x.npz"]}}))
    with pytest.raises(L.LayoutError):
        load_splits(ref.splits_file)
    # files outside the layout are returned as stored
    other = root.parent / "elsewhere.json"
    other.write_text(json.dumps({"files": {"test": ["/abs/x.npz"]}}))
    assert load_splits(other)["files"]["test"] == ["/abs/x.npz"]


def test_list_rules():
    a = ["samples_zshift/s/b.npz", "samples/s/a.npz", "samples_rotated/s/a.npz", "samples_thinned/s/a.npz"]
    assert L.code_point_sorted(a) == ["samples/s/a.npz", "samples_rotated/s/a.npz", "samples_thinned/s/a.npz",
                                      "samples_zshift/s/b.npz"]
    assert L.list_sha256(["a", "b"]) == L.list_sha256(iter(["a", "b"]))
    assert L.list_sha256(["a", "b"]) != L.list_sha256(["b", "a"])
