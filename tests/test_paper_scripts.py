"""The figure and table scripts (scripts/make_paper_v2*.py and their readers) on the synthetic layout.

Every test builds a small fake data root under tmp_path (ML_LIDAR_LAI_DATA_ROOT); nothing reads data/ or runs/.
    synthetic_data      dataset names and aliases, the ordered subset index, the stands index order, members only
    tab:returndist      the draw reads the subset's ordered index; a missing or unreadable npz is an error
    zshift_cap          counts from subset membership, label heights recounted from the shifted files
    --out-root          the make_paper_v2*.py summary tree, rebound in every module
    readers             make_table_dataset_subsets, plot_methods_overview.dataset_facts, make_table_stands_by_simplification
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_lidar_lai.data import layout as L

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import synthetic_data as SD  # noqa: E402

TALL = "stand_4trees_deciduous_dist4m_height25m_dens050_res16_foliage020"      # train, z-shifted
SHORT = "stand_4trees_deciduous_dist4m_height10m_dens000_foliage020"           # train
VAL = "stand_4trees_deciduous_dist4m_height25m_dens050_res16_foliage060"       # val, z-shifted
TEST = "stand_6trees_all_dist5m_height5m_dens000_foliage020"                   # test
FULL = "stand_4trees_deciduous_dist4m_height10m_dens000_foliage100"            # all_stands only
FM75 = {"train": [SHORT, TALL], "val": [VAL], "test": [TEST]}
COLS = ("c000_000", "c000_002")
SHIFT = 10


def _sample(path: Path, ctb: int, lai: float, *, z_top: float = 9.0) -> None:
    rng = np.random.default_rng(len(path.name))
    pts = np.c_[rng.uniform(0, 2, 200), rng.uniform(0, 2, 200), rng.uniform(1, z_top, 200)].astype(np.float32)
    prof = np.zeros(25, np.float32)
    prof[: max(ctb, 0) + 1] = lai / (max(ctb, 0) + 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, points_xyz=pts, prediction_origin_world=np.zeros(3), prediction_size_m=np.array([2.0, 2.0, 25.0]),
             prediction_size_z_m=np.float64(2.0), profile_partial_lai=prof, total_lai=np.float32(prof.sum()),
             canopy_top_bin=np.int64(ctb), points_n_returns=rng.integers(1, 6, 200).astype(np.uint8),
             points_return_number=np.ones(200, np.uint8))


def _subset(ref: L.DatasetRef, files: dict, stands: dict, index: pd.DataFrame, spec: dict,
            legacy: str | None) -> None:
    ref.subset_dir.mkdir(parents=True)
    ref.splits_file.write_text(json.dumps({"seed": 1337, "n_stands": sum(map(len, stands.values())),
                                           "stands": stands, "n_files_per_split": {k: len(v) for k, v in files.items()},
                                           "files": files}))
    index.to_parquet(ref.index_file, index=False)
    sj = {"version": ref.version, "subset": ref.subset, "spec": spec,
          "index": {"file": "samples_index.parquet", "order": "legacy", "n": len(index),
                    "sha256": L.list_sha256(index["sample_id"].tolist())}}
    if legacy:
        sj["legacy"] = {"root": legacy}
    ref.subset_json.write_text(json.dumps(sj))


@pytest.fixture()
def root(tmp_path, monkeypatch):
    """A fake data root: v2 with the subsets all_stands, foliage_max75 and foliage_max75_zshift."""
    r = tmp_path / "data"
    monkeypatch.setenv(L.DATA_ROOT_ENV, str(r))
    SD._json.cache_clear()
    v2 = L.DatasetRef("v2", root=r)
    stands = sorted([SHORT, TALL, VAL, TEST, FULL])
    ctb = {SHORT: 4, TALL: 11, VAL: 11, TEST: 2, FULL: 5}
    rows = []
    for s in stands:
        for i, c in enumerate(COLS):
            sid = f"{s}__{c}"
            _sample(v2.kind_dir("samples") / s / f"{sid}.npz", ctb[s] - i, 3.0 + i)
            rows.append({"stand_id": s, "sample_id": sid, "path": f"samples/{s}/{sid}.npz", "n_points": 200 + i,
                         "total_lai": 3.0 + i, "canopy_top_bin": ctb[s] - i, "augmentation": "none"})
    base_idx = pd.DataFrame(rows)
    base_idx.to_parquet(v2.kind_dir("samples") / "samples_index.parquet", index=False)
    v2.kind_dir("voxels_1m").mkdir(parents=True)
    pd.DataFrame({"stand_id": stands, "overall_lai": [1.0 + i for i in range(len(stands))],
                  "zarr_path": [f"voxels_1m/{s}/{s}.zarr" for s in stands]}).to_parquet(
        v2.kind_dir("voxels_1m") / "stands_index.parquet", index=False)
    # z-shift copies of the tall train/val stands (one per original footprint) and their derived copies
    zs = {"train": [], "val": []}
    for k, s in (("train", TALL), ("val", VAL)):
        for i, c in enumerate(COLS):
            stem = f"{s}__{c}__zshift+{SHIFT}m"
            _sample(v2.kind_dir("samples_zshift") / s / f"{stem}.npz", ctb[s] - i + SHIFT // 2, 3.0 + i, z_top=19.0)
            zs[k] += [f"samples_zshift/{s}/{stem}.npz", f"samples_zshift_rotated/{s}/{stem}__rot090.npz",
                      f"samples_zshift_thinned/{s}/{stem}__thin-10pct.npz"]
    # subsets; the stored index orders are not sorted (as in the existing subsets)
    fm_files = {k: [f"samples/{s}/{s}__{c}.npz" for s in v for c in COLS] for k, v in FM75.items()}
    fm_idx = base_idx[base_idx["stand_id"].isin([s for v in FM75.values() for s in v])].iloc[::-1].reset_index(drop=True)
    pack = {"prediction_size_z_m": 2}
    _subset(L.DatasetRef("v2", "foliage_max75", r), fm_files, FM75, fm_idx,
            {"subset": "foliage_max75", "pack": pack}, "v2_foliage_max75")
    z_files = {k: fm_files[k] + sorted(zs.get(k, [])) for k in fm_files}
    zspec = {"subset": "foliage_max75_zshift", "extends": "foliage_max75", "pack": pack,
             "zshift": {"min_height_m": 25, "shift_sets_m": {"25": [SHIFT]}, "stands": {"train": [TALL], "val": [VAL]}}}
    _subset(L.DatasetRef("v2", "foliage_max75_zshift", r), z_files, FM75, fm_idx, zspec, "v2_foliage_max75_zshift")
    all_st = {"train": [FULL, SHORT, TALL], "val": [VAL], "test": [TEST]}
    all_files = {k: [f"samples/{s}/{s}__{c}.npz" for s in v for c in COLS] for k, v in all_st.items()}
    _subset(L.DatasetRef("v2", "all_stands", r), all_files, all_st, base_idx.iloc[::-1].reset_index(drop=True),
            {"subset": "all_stands", "pack": pack}, "v2_all_stands")
    # the builder's record of an incremental build into a shared base: its work counters say 0
    rec = v2.records_dir / "v2_foliage_max75_zshift" / "build"
    rec.mkdir(parents=True)
    (rec / "manifest.json").write_text(json.dumps({"steps": {"shift": {"info": {"n_jobs": 0, "n_preexisting": 4}}}}))
    (v2.checks_dir).mkdir(parents=True)
    (v2.checks_dir / "v2_scans.json").write_text(json.dumps({"n_stands": len(stands), "stands": {}}))
    yield r
    SD._json.cache_clear()


# --- synthetic_data --------------------------------------------------------------------------------------------
def test_dataset_names_and_aliases(root):
    assert SD.dataset("v2/foliage_max75") == L.DatasetRef("v2", "foliage_max75", root)
    assert SD.dataset("v2_foliage_max75") == L.DatasetRef("v2", "foliage_max75", root)      # legacy alias
    assert SD.dataset("new_all_stands") == L.DatasetRef("v1", "all_stands", root)
    assert SD.label(SD.dataset("v1/foliage_max75")) == "new_foliage_max75"                 # label of the output folders
    assert SD.label(SD.dataset("v2/deciduous")) == "v2_deciduous"
    assert SD.name(SD.dataset("v2_all_stands_zshift")) == "v2/all_stands_zshift"
    for bad in ("foliage_max75", "v2_allstands_zshift", "V2/x", ""):
        with pytest.raises(SystemExit):
            SD.dataset(bad)
    assert SD.record("v2", "v2_scans.json") == root / "v2" / "checks" / "v2_scans.json"
    assert SD.rel(SD.REPO / "data" / "v2" / "x") == "data/v2/x"


def test_subset_index_keeps_and_checks_the_stored_order(root):
    ref = SD.dataset("v2/foliage_max75")
    idx = SD.subset_index(ref, columns=["stand_id", "total_lai"])
    assert list(idx.columns) == ["stand_id", "total_lai"]
    stored = pd.read_parquet(ref.index_file)
    assert SD.subset_index(ref)["sample_id"].tolist() == stored["sample_id"].tolist()   # not re-sorted
    stored.sort_values("sample_id").to_parquet(ref.index_file, index=False)             # a rebuilt index
    with pytest.raises(SystemExit, match="does not match"):
        SD.subset_index(ref)


def test_stands_index_rows_and_order(root):
    ref = SD.dataset("v2/foliage_max75")
    assert SD.stands_index(ref)["stand_id"].tolist() == sorted(s for v in FM75.values() for s in v)   # no record
    legacy = ref.records_dir / "v2_foliage_max75" / "voxels_1m"
    legacy.mkdir(parents=True)
    order = [VAL, TEST, TALL, SHORT]
    pd.DataFrame({"stand_id": order}).to_parquet(legacy / "stands_index.parquet", index=False)
    st = SD.stands_index(ref)
    assert st["stand_id"].tolist() == order                                  # the subset's own order
    assert st.set_index("stand_id")["overall_lai"].to_dict() == \
        pd.read_parquet(ref.kind_dir("voxels_1m") / "stands_index.parquet").set_index("stand_id").loc[order, "overall_lai"].to_dict()
    # the z-shift child reads its parent's voxels_1m record: the same order
    assert SD.stands_index(SD.dataset("v2/foliage_max75_zshift"))["stand_id"].tolist() == order
    pd.DataFrame({"stand_id": order + [FULL]}).to_parquet(legacy / "stands_index.parquet", index=False)
    with pytest.raises(SystemExit, match="legacy stands index"):
        SD.stands_index(ref)


def test_stand_dir_members_only(root):
    ref = SD.dataset("v2/foliage_max75")
    assert SD.stand_dir(ref, "samples", TALL) == root / "v2" / "samples" / TALL
    with pytest.raises(SystemExit):
        SD.stand_dir(ref, "samples", FULL)                                   # in the base, not in the subset


# --- tab:returndist --------------------------------------------------------------------------------------------
def test_returndist_reads_the_subset_index_and_fails_on_a_missing_npz(root):
    import random
    rd = importlib.import_module("make_table_return_distributions")
    ref = SD.dataset("v2/foliage_max75")
    rows = rd.synthetic_rows("v2/foliage_max75", 5, random.Random(2))
    want = pd.read_parquet(ref.index_file).sample(5, random_state=0)["total_lai"].astype(float).tolist()
    assert rows["lai"].tolist() == want                                      # the seeded draw on the stored order
    victim = root / "v2" / "samples" / TALL / f"{TALL}__c000_002.npz"
    victim.unlink()
    with pytest.raises(SystemExit, match="missing sample"):
        rd.synthetic_rows("v2/foliage_max75", 8, random.Random(2))
    victim.write_bytes(b"not an npz")
    with pytest.raises(Exception):
        rd.synthetic_rows("v2/foliage_max75", 8, random.Random(2))
    assert rd.return_stats(str(victim)) is None                              # the ECOSENSE side keeps its rule


# --- zshift_cap ------------------------------------------------------------------------------------------------
@pytest.fixture()
def P2(tmp_path):
    mod = importlib.import_module("make_paper_v2")
    yield mod
    mod.set_out_root(None)


def test_zshiftcap_counts_from_membership(root, tmp_path, P2):
    P2.set_out_root(tmp_path / "summary")
    saved = P2.ZSHIFT_SUBSET
    P2.cmd_zshiftcap(argparse.Namespace(workers=1))
    out = json.loads((tmp_path / "summary" / "zshift_cap" / "zshift_cap.json").read_text())
    assert out["zshift_record"] == str(root / "v2" / "subsets" / "foliage_max75_zshift" / "subset.json")
    assert out["min_height_m"] == 25 and out["shift_sets_m"] == {"25": [SHIFT]}
    assert out["tall_stands"] == {"train": 1, "val": 1}
    assert out["shifted_footprints"] == 4                  # membership, not the record's n_jobs = 0
    assert out["shifted_variants"] == 8
    assert out["samples_per_split"] == {"train": 4 + 6, "val": 2 + 6, "test": 2}
    # label heights: 4 train originals (SHORT 4, 3; TALL 11, 10) and the 2 shifted TALL ones (16, 15), 2 m bins
    lh = out["label_height_train_footprints"]
    assert lh[">=28m"] == {"source": [0, 4], "with_zshift": [2, 6]}
    assert lh[">=32m"] == {"source": [0, 4], "with_zshift": [1, 6]}
    assert lh[">=34m"] == {"source": [0, 4], "with_zshift": [0, 6]}
    assert out["cap_premise"]["all"]["n_footprints"] == 8 and out["cap_premise"]["train"]["n_footprints"] == 4
    assert P2.ZSHIFT_SUBSET == saved


def test_zshiftcap_refuses_a_membership_that_does_not_fit_the_spec(root, tmp_path, P2):
    ref = SD.dataset("v2/foliage_max75_zshift")
    sp = json.loads(ref.splits_file.read_text())
    sp["files"]["train"] = [e for e in sp["files"]["train"] if not e.endswith("c000_002__zshift+10m.npz")]
    ref.splits_file.write_text(json.dumps(sp))
    SD._json.cache_clear()
    P2.set_out_root(tmp_path / "summary")
    with pytest.raises(SystemExit, match="shifted copies"):
        P2.cmd_zshiftcap(argparse.Namespace(workers=1))


# --- --out-root --------------------------------------------------------------------------------------------------
def test_out_root_rebinds_every_module(root, tmp_path, P2):
    default = P2.DEFAULT_OUT
    assert P2.OUT == default and P2.TG_OUT == default / "trap_groups"
    mods = {n: importlib.import_module(n) for n in ("make_paper_v2_appendix", "make_paper_v2_docs",
                                                    "make_paper_v2_ecosense", "make_paper_v2_rmse",
                                                    "make_paper_v2_tables", "make_paper_v2_transects",
                                                    "make_paper_v2_cone")}
    out = tmp_path / "chk"
    P2.set_out_root(out)
    assert (P2.OUT, P2.TG_OUT, P2.SUMMARY_F) == (out, out / "trap_groups", out / "v2_foliage_max75_zshift")
    a = mods["make_paper_v2_appendix"]
    assert a.APP == out / "trap_groups" / "paper_appendix" and a.RETURN_DIR == out / "return_channels"
    assert len(a.GENS) == 1 and a.GENS[0].tg == out / "trap_groups" and a.GENS[0].rd == out / "return_channels"
    assert mods["make_paper_v2_docs"].OUTDIR == out / "v2_foliage_max75_zshift_paper"
    assert mods["make_paper_v2_docs"].CACHE == out / "methods_fig_cache"
    assert mods["make_paper_v2_ecosense"].PAPER == out / "trap_groups" / "paper"
    assert mods["make_paper_v2_rmse"].OUT == out / "main_text_rmse"
    assert mods["make_paper_v2_tables"].TAB_OUT == out / "trap_groups" / "paper_tables"
    assert mods["make_paper_v2_transects"].OUTDIR == out / "trap_groups" / "paper"
    c = mods["make_paper_v2_cone"]
    assert (c.OUT, c.STORED) == (out / "trap_groups_cone", out / "trap_groups" / "predictions_per_lt_date")
    assert P2.out_root_argv() == ["--out-root", str(out)]
    P2.set_out_root(None)
    assert a.APP == default / "trap_groups" / "paper_appendix" and P2.out_root_argv() == []
    with pytest.raises(SystemExit, match="inside the data root"):
        P2.set_out_root(root / "v2" / "x")
    assert P2.pop_out_root(["numbers", "--out-root", "X", "transfer"]) == ("X", ["numbers", "transfer"])
    assert P2.pop_out_root(["--out-root=Y"]) == ("Y", [])
    with pytest.raises(SystemExit):
        P2.pop_out_root(["--out-root"])


def test_out_root_on_the_command_line(root, tmp_path, P2, monkeypatch):
    """make_paper_v2.py zshiftcap --out-root DIR writes under DIR."""
    monkeypatch.setattr(sys, "argv", ["make_paper_v2.py", "zshiftcap", "--workers", "1",
                                      "--out-root", str(tmp_path / "cli")])
    assert P2.main() == 0
    assert (tmp_path / "cli" / "zshift_cap" / "zshift_cap.json").is_file()


# --- other readers -----------------------------------------------------------------------------------------------
def test_dataset_subsets_reads_the_subsets(root, monkeypatch):
    ds = importlib.import_module("make_table_dataset_subsets")
    monkeypatch.setattr(ds, "nearest_trees", lambda sample: ("beech", 1.0, "oak", 2.0))   # no growpy CSV
    r = ds.summarize("v2/all_stands", "Full stand set")
    assert (r["dataset"], r["n_stands"], r["n_samples"]) == ("v2/all_stands", 5, 10)
    assert r["max_sample_stand"] == pd.read_parquet(SD.dataset("v2/all_stands").index_file) \
        .pipe(lambda x: x.loc[x["total_lai"].idxmax(), "stand_id"])          # first maximum in the stored order
    t = ds.summarize("v2_foliage_max75", "adopted")
    assert t["n_stands"] == 4 and t["_ids"] == {s for v in FM75.values() for s in v}


def test_methods_overview_dataset_facts(root, monkeypatch):
    pmo = importlib.import_module("plot_methods_overview")
    f = pmo.dataset_facts("v2/foliage_max75_zshift")
    assert (f["n_stands"], f["n_train"], f["n_val"], f["n_test"]) == (4, 2, 1, 1)
    assert f["n_samples_augmented"] == 10 + 8 + 2 and f["n_test_samples"] == 2
    assert f["n_all_stands"] is None                       # no v1/all_stands in this root
    monkeypatch.setattr(pmo, "FULL_INVENTORY", "v2/all_stands")
    f = pmo.dataset_facts("v2/foliage_max75")
    assert (f["n_all_stands"], f["n_all_samples"]) == (5, 10)


def test_stand_inventory_reads_the_stands_of_the_subset(root):
    sim = importlib.import_module("make_table_stands_by_simplification")
    d = sim.parse("v2_foliage_max75")
    assert sorted(d["stand_id"]) == sorted(s for v in FM75.values() for s in v)
    assert FULL not in set(d["stand_id"])
