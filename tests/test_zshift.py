"""Tests for the label-consistent z-shift (``preprocessing/zshift.py``): the transform, the subset-level planner
and the version-level compute.

Pure numpy + tiny synthetic NPZ samples in ``tmp_path``. No real dataset is read and nothing outside ``tmp_path`` is
written. The subset CLI and the script are tested end to end in ``test_build_subset.py``.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from dl_lidar_lai.data.build import PublishExists
from dl_lidar_lai.preprocessing import zshift as zs
from dl_lidar_lai.preprocessing.rotate import rotate_directory
from dl_lidar_lai.preprocessing.thinning import thin_directory

REPO = Path(__file__).resolve().parents[1]
N_Z, DZ, MAX_H = 25, 2, 50


# --------------------------------------------------------------------------- #
# helpers                                                                     #
# --------------------------------------------------------------------------- #

def make_sample(stand: str, fp: str, *, top_bin: int, seed: int = 0, n_pts: int = 600) -> dict:
    """A sample shaped like ``samples.py`` output: 2 x 2 m footprint at the
    center of a 6 x 6 m context, leaf area in bins 1..top_bin, returns from
    1 m to the top of ``top_bin``, a few of them just below integer meters."""
    rng = np.random.default_rng(seed)
    prof = np.zeros(N_Z, dtype=np.float32)
    prof[1: top_bin + 1] = rng.uniform(0.1, 1.0, top_bin).astype(np.float32)
    top_z = DZ * (top_bin + 1)
    xy = rng.uniform(-2.0, 4.0, size=(n_pts, 2))
    z = rng.uniform(1.0, top_z - 1e-3, size=n_pts)
    pts = np.c_[xy, z].astype(np.float32)
    # float32 values one ulp below an integer meter inside the footprint: the
    # case where a naive float32 "z + d" rounds into the next bin.
    hazard = np.array([[0.5, 0.5, np.nextafter(np.float32(k), np.float32(0))]
                       for k in range(2, top_z, 2)], dtype=np.float32)
    pts = np.concatenate([pts, hazard])
    n = pts.shape[0]
    return {
        "points_xyz": pts,
        "points_n_returns": rng.integers(1, 4, n).astype(np.uint8),
        "points_return_number": np.ones(n, dtype=np.uint8),
        "context_origin_world": np.array([-2.0, -2.0, 0.0], dtype=np.float32),
        "context_size_m": np.array([6.0, 6.0, float(top_z)], dtype=np.float32),
        "prediction_origin_world": np.array([0.0, 0.0, 0.0], dtype=np.float32),
        "prediction_size_m": np.array([2.0, 2.0, float(top_z)], dtype=np.float32),
        "profile_partial_lai": prof,
        "total_lai": np.asarray(prof.sum(), dtype=np.float32),
        "n_points": np.asarray(n, dtype=np.int64),
        "canopy_top_bin": np.asarray(top_bin, dtype=np.int64),
        "max_height_m": np.asarray(MAX_H, dtype=np.int64),
        "prediction_size_z_m": np.asarray(DZ, dtype=np.int64),
        "stand_id": np.array(stand),
        "sample_id": np.array(f"{stand}__{fp}"),
        "augmentation": np.array("none"),
    }


def footprint_bin_counts(d: dict) -> np.ndarray:
    """Per-2 m-bin return counts in the half-open prediction footprint."""
    p, o, s = d["points_xyz"], d["prediction_origin_world"], d["prediction_size_m"]
    m = (p[:, 0] >= o[0]) & (p[:, 0] < o[0] + s[0]) & (p[:, 1] >= o[1]) & (p[:, 1] < o[1] + s[1])
    return np.bincount(np.floor(p[m, 2] / np.float32(DZ)).astype(int), minlength=N_Z)[:N_Z]


def load(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def save(path: Path, data: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)
    return path


# --------------------------------------------------------------------------- #
# the transform                                                               #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("d", [2, 4, 8, 14])
def test_points_and_labels_move_together(d: int):
    a = make_sample("st_height30m", "c000_000", top_bin=9, seed=d)
    b = zs.shift_sample_arrays(a, d)
    nb = d // DZ

    # label: shifted by d/2 bins, zero-filled below, total unchanged
    np.testing.assert_array_equal(b["profile_partial_lai"][nb:], a["profile_partial_lai"][: N_Z - nb])
    assert not b["profile_partial_lai"][:nb].any()
    assert float(b["total_lai"]) == float(a["total_lai"])
    assert int(b["canopy_top_bin"]) == int(a["canopy_top_bin"]) + nb

    # points: same xy, z + d, footprint per-bin counts shifted exactly like the label
    np.testing.assert_array_equal(b["points_xyz"][:, :2], a["points_xyz"][:, :2])
    np.testing.assert_allclose(b["points_xyz"][:, 2], a["points_xyz"][:, 2] + d, atol=2e-6)
    ca, cb = footprint_bin_counts(a), footprint_bin_counts(b)
    np.testing.assert_array_equal(cb[nb:], ca[: N_Z - nb])
    assert not cb[:nb].any()
    # every return keeps its meter (voxel) too
    np.testing.assert_array_equal(np.floor(b["points_xyz"][:, 2].astype(np.float64)),
                                  np.floor(a["points_xyz"][:, 2].astype(np.float64)) + d)

    # frame anchored at world z = 0: origins unchanged, z extents informational
    for k in ("prediction_origin_world", "context_origin_world"):
        np.testing.assert_array_equal(b[k], a[k])
    for k in ("prediction_size_m", "context_size_m"):
        assert float(b[k][2]) == float(a[k][2]) + d
        np.testing.assert_array_equal(b[k][:2], a[k][:2])

    # unchanged per-point channels and provenance
    np.testing.assert_array_equal(b["points_n_returns"], a["points_n_returns"])
    assert int(b["n_points"]) == int(a["n_points"])
    assert str(b["sample_id"]) == f"{a['sample_id']}__zshift+{d}m"
    assert str(b["augmentation"]) == f"zshift+{d}m"
    assert float(b[zs.ZSHIFT_KEY]) == d
    # the input dict is not modified
    assert zs.ZSHIFT_KEY not in a


def test_float32_boundary_values_keep_their_bin():
    z = np.array([np.nextafter(np.float32(4.0), np.float32(0))], dtype=np.float32)  # 3.9999998
    naive = z + np.float32(8)
    assert np.floor(naive[0] / 2) == 6          # the hazard: naive float32 add changes bin
    fixed = zs.shift_z_values(z, 8)
    assert np.floor(fixed[0] / 2) == 5          # nudged back into bin 1 + 4
    assert abs(float(fixed[0]) - (float(z[0]) + 8.0)) < 2e-6
    nan = zs.shift_z_values(np.array([np.nan, 1.5], dtype=np.float32), 2)
    assert np.isnan(nan[0]) and nan[1] == np.float32(3.5)


@pytest.mark.parametrize("bad", [1, 3, 5, 0, -2, 2.5, float("nan")])
def test_odd_zero_negative_or_fractional_shift_rejected(bad):
    a = make_sample("st_height30m", "c000_000", top_bin=5)
    with pytest.raises(ValueError):
        zs.shift_sample_arrays(a, bad)


def test_overflow_rejected():
    # leaf area in the top bin cannot move up at all
    a = make_sample("st_height30m", "c000_000", top_bin=5)
    a["profile_partial_lai"][N_Z - 1] = 0.3
    with pytest.raises(ValueError, match="overflow"):
        zs.shift_sample_arrays(a, 2)
    # top bin 20 + 5 bins = 25 > 24
    b = make_sample("st_height30m", "c000_000", top_bin=20)
    with pytest.raises(ValueError, match="overflow"):
        zs.shift_sample_arrays(b, 10)
    assert zs.shift_sample_arrays(b, 8)["canopy_top_bin"] == 24  # exactly fits
    # a return pushed to/above max_height_m is refused even if the label fits
    c = make_sample("st_height30m", "c000_000", top_bin=5)
    c["points_xyz"][0, 2] = 47.5
    with pytest.raises(ValueError, match="max_height_m"):
        zs.shift_sample_arrays(c, 4)


def test_double_shift_rejected():
    b = zs.shift_sample_arrays(make_sample("st_height30m", "c000_000", top_bin=5), 2)
    with pytest.raises(ValueError, match="already z-shifted"):
        zs.shift_sample_arrays(b, 2)


def test_shift_file_roundtrip_and_resume(tmp_path: Path):
    src = save(tmp_path / "in" / "st_height30m__c000_000.npz",
               make_sample("st_height30m", "c000_000", top_bin=7))
    out = tmp_path / "out" / zs.zshift_file_name(src.stem, 6)
    rec = zs.shift_file_list([(src, out, 6)])[0]
    assert rec["zshift_m"] == 6.0 and rec["canopy_top_bin"] == 10
    np.testing.assert_array_equal(load(out)["profile_partial_lai"],
                                  zs.shift_sample_arrays(load(src), 6)["profile_partial_lai"])
    digest = hashlib.sha1(out.read_bytes()).hexdigest()
    ino = out.stat().st_ino
    zs.shift_file_list([(src, out, 6)])                  # resume: kept as is
    assert hashlib.sha1(out.read_bytes()).hexdigest() == digest and out.stat().st_ino == ino
    # no in-place rewrite (base files are hard-linked): without resume an existing output is an error ...
    with pytest.raises(PublishExists):
        zs.shift_file_list([(src, out, 6)], resume=False)
    assert out.stat().st_ino == ino
    # ... and replace keeps the old file under another name
    zs.shift_file_list([(src, out, 6)], resume=False, replace=True)
    assert len(list(out.parent.glob(out.name + ".replaced-*"))) == 1
    # a truncated file (a killed writer) is reported, never rewritten
    bad = tmp_path / "out" / zs.zshift_file_name(src.stem, 8)
    bad.write_bytes(out.read_bytes()[:500])
    with pytest.raises(ValueError, match="does not open"):
        zs.shift_file_list([(src, bad, 8)])
    assert bad.stat().st_size == 500
    assert not [p for p in out.parent.iterdir() if ".tmp" in p.name]


def test_thinned_and_rotated_copies_keep_the_shift(tmp_path: Path):
    src = save(tmp_path / "samples" / "st" / "st_height30m__c000_000.npz",
               make_sample("st_height30m", "c000_000", top_bin=8))
    shifted_dir = tmp_path / "samples_zshift" / "st"
    zs.shift_file_list([(src, shifted_dir / zs.zshift_file_name(src.stem, 4), 4)])
    parent = load(next(shifted_dir.glob("*.npz")))
    thin_directory(shifted_dir, tmp_path / "thin" / "st", remove_percent_list=[10, 50], seed=1337)
    rotate_directory(shifted_dir, tmp_path / "rot" / "st", angles_deg=[90, 270])
    copies = sorted((tmp_path / "thin" / "st").glob("*.npz")) + sorted((tmp_path / "rot" / "st").glob("*.npz"))
    assert len(copies) == 4
    for p in copies:
        c = load(p)
        assert "__zshift+4m__" in p.name
        assert float(c[zs.ZSHIFT_KEY]) == 4.0
        np.testing.assert_array_equal(c["profile_partial_lai"], parent["profile_partial_lai"])
        assert int(c["canopy_top_bin"]) == int(parent["canopy_top_bin"])
        assert abs(float(c["prediction_origin_world"][2])) < 1e-6   # frame stays at z = 0
        zc = np.sort(c["points_xyz"][:, 2])
        if "rot" in p.name:   # yaw leaves every z exactly unchanged
            np.testing.assert_array_equal(zc, np.sort(parent["points_xyz"][:, 2]))
        else:                 # thinning keeps a subset of the shifted returns
            assert np.isin(zc, parent["points_xyz"][:, 2]).all()


def test_pick_delta_z_is_deterministic_and_covers_the_set():
    ds = [4, 6, 8, 10, 12, 14]
    picks = [zs.pick_delta_z(f"st__c{i:03d}_000", ds, seed=1337) for i in range(300)]
    assert picks == [zs.pick_delta_z(f"st__c{i:03d}_000", ds[::-1], seed=1337) for i in range(300)]
    assert set(picks) == set(ds)
    other = [zs.pick_delta_z(f"st__c{i:03d}_000", ds, seed=1337, salt="zshift-probe") for i in range(300)]
    assert other != picks


def test_shift_directory_cli_path(tmp_path: Path):
    for k in range(3):
        save(tmp_path / "in" / f"st_height30m__c00{k}_000.npz",
             make_sample("st_height30m", f"c00{k}_000", top_bin=6, seed=k))
    recs = zs.shift_directory(tmp_path / "in", tmp_path / "out", delta_z_list=[2, 4],
                              per_sample_random=True, seed=7)
    assert len(recs) == 3 and {r["zshift_m"] for r in recs} <= {2.0, 4.0}
    with pytest.raises(ValueError):
        zs.shift_directory(tmp_path / "in", tmp_path / "odd", delta_z_list=[5])


def test_augment_zshift_cli_fallbacks_are_valid_and_match_the_config():
    """dl-lidar-lai-augment-zshift falls back to configs/augment.yaml's values (even
    shifts, so every stand passes the whole-bin check)."""
    import yaml
    from dl_lidar_lai.cli import augment_zshift as cli

    for d in cli.DEFAULT_DELTA_Z_LIST:
        zs.validate_delta_z(d, DZ)
    z = yaml.safe_load((REPO / "configs" / "augment.yaml").read_text())["zshift"]
    assert [int(d) for d in z["delta_z_list"]] == cli.DEFAULT_DELTA_Z_LIST
    assert bool(z["per_sample_random"]) is cli.DEFAULT_PER_SAMPLE_RANDOM
    assert "label-invariant" not in (cli.__doc__ or "").lower()


# --------------------------------------------------------------------------- #
# subset-level planner and version-level compute                              #
# --------------------------------------------------------------------------- #

ZSPEC = {"min_height_m": 25, "shift_sets_m": {30: [2, 4, 6, 8], 25: [4, 6, 8, 10, 12, 14]},
         "probe_shifts_m": [10, 12, 14, 16], "seed": 1337, "salt": "zshift", "probe_salt": "zshift-probe",
         "stands": {"train": ["stand_a_height30m"], "val": ["stand_c_height25m"]}}
PARENT_STANDS = {"train": ["stand_a_height30m", "stand_b_height10m"], "val": ["stand_c_height25m"],
                 "test": ["stand_d_height10m"]}
HEIGHTS = {"stand_a_height30m": 30, "stand_b_height10m": 10, "stand_c_height25m": 25, "stand_d_height10m": 10}
FPS = ("c000_000", "c002_000")
TOPS = {"stand_a_height30m": 15, "stand_b_height10m": 5, "stand_c_height25m": 12, "stand_d_height10m": 5}
THIN, ANGLES = [10, 50], [90, 270]


def parent_files() -> dict[str, list[str]]:
    out = {}
    for split, stands in PARENT_STANDS.items():
        lst = []
        for st in stands:
            for fp in FPS:
                lst.append(f"samples/{st}/{st}__{fp}.npz")
                lst += [f"samples_thinned/{st}/{st}__{fp}__thin-{q:02d}pct.npz" for q in THIN]
        out[split] = sorted(lst)
    return out


def fake_base(vd: Path) -> None:
    for i, st in enumerate(sorted(HEIGHTS)):
        for k, fp in enumerate(FPS):
            save(vd / "samples" / st / f"{st}__{fp}.npz", make_sample(st, fp, top_bin=TOPS[st], seed=10 * i + k))


def test_planner_follows_the_legacy_rule():
    plan = zs.plan_zshift(ZSPEC, parent_stands=PARENT_STANDS, parent_files=parent_files(), heights=HEIGHTS,
                          bin_height_m=DZ)
    # train tall stands, then val, then the probe of the test stands; originals sorted; nothing for the short stand
    assert [(r.split, r.stand_id, r.kind) for r in plan] == (
        [("train", "stand_a_height30m", "train_val")] * 2 + [("val", "stand_c_height25m", "train_val")] * 2
        + [("test", "stand_d_height10m", "probe")] * 2)
    for r in plan:
        sets = ZSPEC["probe_shifts_m"] if r.kind == "probe" else ZSPEC["shift_sets_m"][r.height_m]
        salt = "zshift-probe" if r.kind == "probe" else "zshift"
        assert r.zshift_m == zs.pick_delta_z(r.sample_id, sets, seed=1337, salt=salt)
        assert r.source_path == f"samples/{r.stand_id}/{r.sample_id}.npz"
        kind = "samples_zshift_probe" if r.kind == "probe" else "samples_zshift"
        assert r.out_path == f"{kind}/{r.stand_id}/{r.sample_id}__zshift+{r.zshift_m}m.npz"
    # child lists: the parent list + the sorted new files; the test list unchanged
    pf = parent_files()
    lists = zs.child_lists(pf, plan, THIN, ANGLES)
    assert lists["test"] == pf["test"]
    for k in ("train", "val"):
        add = lists[k][len(pf[k]):]
        assert lists[k][: len(pf[k])] == pf[k] and add == sorted(add) and len(add) == 2 * (1 + len(THIN) + len(ANGLES))
    assert zs.probe_list(plan) == sorted(r.out_path for r in plan if r.kind == "probe")
    assert zs.read_plan_csv(zs.plan_csv_bytes(plan)) == plan


def test_child_lists_keep_the_parent_order_even_if_it_is_not_sorted():
    """Order is data: a z-shift child list is the parent list in its order plus the sorted additions (an unsorted
    parent keeps its order; the child never re-sorts it)."""
    plan = zs.plan_zshift(ZSPEC, parent_stands=PARENT_STANDS, parent_files=parent_files(), heights=HEIGHTS,
                          bin_height_m=DZ)
    pf = {k: v[::-1] for k, v in parent_files().items()}            # an unsorted parent order
    lists = zs.child_lists(pf, plan, THIN, ANGLES)
    for k in pf:
        assert lists[k][: len(pf[k])] == pf[k]


def test_planner_fails_on_a_stand_without_a_height():
    """The planner takes the stands table's nominal_height_m and fails on a stand without one (it never skips the
    stand or uses 0)."""
    for missing in ("stand_b_height10m", "stand_d_height10m"):
        heights = dict(HEIGHTS)
        heights[missing] = None
        with pytest.raises(zs.ZShiftPlanError, match="has no height"):
            zs.plan_zshift(ZSPEC, parent_stands=PARENT_STANDS, parent_files=parent_files(), heights=heights,
                           bin_height_m=DZ)
    heights = dict(HEIGHTS)
    del heights["stand_a_height30m"]
    with pytest.raises(zs.ZShiftPlanError, match="has no height"):
        zs.plan_zshift(ZSPEC, parent_stands=PARENT_STANDS, parent_files=parent_files(), heights=heights,
                       bin_height_m=DZ)


def test_planner_fails_on_a_missing_shift_set_a_wrong_stand_list_or_an_odd_shift():
    bad_sets = dict(ZSPEC, shift_sets_m={30: [2, 4]})
    with pytest.raises(zs.ZShiftPlanError, match="no shift set"):
        zs.plan_zshift(bad_sets, parent_stands=PARENT_STANDS, parent_files=parent_files(), heights=HEIGHTS,
                       bin_height_m=DZ)
    wrong = dict(ZSPEC, stands={"train": ["stand_a_height30m"], "val": []})
    with pytest.raises(zs.ZShiftPlanError, match="zshift.stands.val"):
        zs.plan_zshift(wrong, parent_stands=PARENT_STANDS, parent_files=parent_files(), heights=HEIGHTS,
                       bin_height_m=DZ)
    odd = dict(ZSPEC, probe_shifts_m=[3])
    with pytest.raises(zs.ZShiftPlanError, match="multiple"):
        zs.plan_zshift(odd, parent_stands=PARENT_STANDS, parent_files=parent_files(), heights=HEIGHTS,
                       bin_height_m=DZ)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_compute_writes_only_the_missing_files_and_matches_the_legacy_builder_bytes(tmp_path: Path):
    vd = tmp_path / "v"
    fake_base(vd)
    plan = zs.plan_zshift(ZSPEC, parent_stands=PARENT_STANDS, parent_files=parent_files(), heights=HEIGHTS,
                          bin_height_m=DZ)
    # one planned shifted file is already in the base (another subset planned the same name)
    r0 = plan[0]
    zs.shift_sample_npz(vd / r0.source_path, vd / r0.out_path, delta_z_m=r0.zshift_m)
    ino0 = (vd / r0.out_path).stat().st_ino
    res = zs.compute_zshift(vd, plan, thin_pcts=THIN, angles=ANGLES, seed=1337, bin_height_m=DZ, workers=1)
    n_all = sum(len(zs.plan_outputs(r, THIN, ANGLES)) for r in plan)
    assert (res["planned"], res["present"], res["missing"]) == (n_all, 1, n_all - 1)
    assert len(res["written"]) == n_all - 1 and (vd / r0.out_path).stat().st_ino == ino0
    # the directory route: shift_file_list, then thin/rotate_directory over the shifted stand folder
    leg = tmp_path / "legacy"
    for r in plan:
        kind = r.out_path.split("/")[0]
        zs.shift_file_list([(vd / r.source_path, leg / kind / r.stand_id / Path(r.out_path).name, r.zshift_m)])
    for st in {r.stand_id for r in plan if r.kind == "train_val"}:
        thin_directory(leg / "samples_zshift" / st, leg / "samples_zshift_thinned" / st, remove_percent_list=THIN,
                       seed=1337)
        rotate_directory(leg / "samples_zshift" / st, leg / "samples_zshift_rotated" / st, angles_deg=ANGLES)
    for r in plan:
        for rel in zs.plan_outputs(r, THIN, ANGLES):
            assert _sha(vd / rel) == _sha(leg / rel), rel
    for w in res["written"]:
        assert w["sha256"] == _sha(vd / w["path"]) and w["size"] == (vd / w["path"]).stat().st_size
    # a second compute writes nothing
    again = zs.compute_zshift(vd, plan, thin_pcts=THIN, angles=ANGLES, seed=1337, bin_height_m=DZ)
    assert again["missing"] == 0 and again["written"] == []
    # union index rows: the columns of the existing union indexes, version-relative paths
    rows = zs.union_index_rows(vd, plan, [w["path"] for w in res["written"]])
    assert set(rows) == {"samples_zshift", "samples_zshift_thinned", "samples_zshift_rotated", "samples_zshift_probe"}
    rec = rows["samples_zshift_thinned"][0]
    assert list(rec) == ["stand_id", "sample_id", "path", "augmentation", "zshift_m", "n_points", "total_lai",
                         "canopy_top_bin", "context_size_m", "prediction_size_m", "prediction_origin_world",
                         "variant", "height_m", "source_sample_id", "source_path"]
    assert not rec["path"].startswith("/") and rec["variant"] == "zshift_thinned"


def test_compute_refuses_a_planned_name_with_other_content(tmp_path: Path):
    vd = tmp_path / "v"
    fake_base(vd)
    plan = zs.plan_zshift(ZSPEC, parent_stands=PARENT_STANDS, parent_files=parent_files(), heights=HEIGHTS,
                          bin_height_m=DZ)
    r0 = plan[0]
    other = 4 if r0.zshift_m != 4 else 6       # a file under the planned name that carries another shift
    zs.shift_sample_npz(vd / r0.source_path, vd / r0.out_path, delta_z_m=other)
    with pytest.raises(ValueError, match="!= planned"):
        zs.compute_zshift(vd, plan, thin_pcts=THIN, angles=ANGLES, seed=1337, bin_height_m=DZ)
    (vd / r0.out_path).unlink()
    (vd / r0.out_path).write_bytes(b"PK\x03\x04 truncated")
    with pytest.raises(ValueError, match="does not open"):
        zs.compute_zshift(vd, plan, thin_pcts=THIN, angles=ANGLES, seed=1337, bin_height_m=DZ)
