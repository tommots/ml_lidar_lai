"""End-to-end tests of the subset builder (``dl-lidar-lai-subset``), the z-shift script and the guards of the
writing stage CLIs.

A tiny version ``vt`` (5 stands, 2 footprints each, real thinned and rotated copies) is made in ``tmp_path`` with a
scratch specs root; nothing outside ``tmp_path`` is written and no real data is read.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from dl_lidar_lai.cli import subset as SUB
from dl_lidar_lai.data import build as B
from dl_lidar_lai.data import layout as L
from dl_lidar_lai.data import specs as S
from dl_lidar_lai.preprocessing import zshift as zs
from dl_lidar_lai.preprocessing.rotate import rotate_directory
from dl_lidar_lai.preprocessing.thinning import thin_directory

N_Z, DZ, MAX_H = 25, 2, 50
STANDS = {  # stand -> (nominal height, foliage, n_conifers, canopy top bin)
    "stand_2trees_beech_dist5m_height30m_dens050_foliage050": (30, 50, 0, 14),
    "stand_2trees_beech_dist5m_height10m_dens050_foliage050": (10, 50, 0, 5),
    "stand_2trees_maple_dist5m_height25m_dens050_foliage020": (25, 20, 0, 12),
    "stand_6trees_all_dist5m_height10m_dens050_foliage060": (10, 60, 2, 5),
    "stand_6trees_all_dist5m_height5m_dens050_foliage100": (5, 100, 2, 3),
}
FPS = ("c000_000", "c002_000")
ZBLOCK = {"min_height_m": 25, "shift_sets_m": {25: [4, 6, 8, 10, 12, 14], 30: [2, 4, 6, 8]},
          "probe_shifts_m": [10, 12, 14, 16], "seed": 1337, "salt": "zshift", "probe_salt": "zshift-probe",
          "thin_remove_percent": [10, 20, 30, 40, 50], "rotate_angles_deg": [90, 180, 270],
          "variants": ["samples_zshift", "samples_zshift_thinned", "samples_zshift_rotated"]}


def make_sample(stand: str, fp: str, *, top_bin: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    prof = np.zeros(N_Z, dtype=np.float32)
    prof[1: top_bin + 1] = rng.uniform(0.1, 1.0, top_bin).astype(np.float32)
    top_z = DZ * (top_bin + 1)
    n = 200
    pts = np.c_[rng.uniform(-2.0, 4.0, size=(n, 2)), rng.uniform(1.0, top_z - 1e-3, size=n)].astype(np.float32)
    return {
        "points_xyz": pts, "points_n_returns": rng.integers(1, 4, n).astype(np.uint8),
        "points_return_number": np.ones(n, dtype=np.uint8),
        "context_origin_world": np.array([-2.0, -2.0, 0.0], dtype=np.float32),
        "context_size_m": np.array([6.0, 6.0, float(top_z)], dtype=np.float32),
        "prediction_origin_world": np.array([0.0, 0.0, 0.0], dtype=np.float32),
        "prediction_size_m": np.array([2.0, 2.0, float(top_z)], dtype=np.float32),
        "profile_partial_lai": prof, "total_lai": np.asarray(prof.sum(), dtype=np.float32),
        "n_points": np.asarray(n, dtype=np.int64), "canopy_top_bin": np.asarray(top_bin, dtype=np.int64),
        "max_height_m": np.asarray(MAX_H, dtype=np.int64), "prediction_size_z_m": np.asarray(DZ, dtype=np.int64),
        "stand_id": np.array(stand), "sample_id": np.array(f"{stand}__{fp}"), "augmentation": np.array("none"),
    }


def stand_row(st: str, h: int, fol: int, ncon: int, ctb: int) -> dict:
    parts = st.split("_")
    return {"stand_id": st, "family": "_".join(parts[:3]), "composition": parts[2],
            "species": "Silver fir;beech" if ncon else "beech", "n_trees": int(parts[1][0]), "n_conifers": ncon,
            "nominal_height_m": h, "min_distance_m": 5, "twig_density": 0.5, "res_token": "", "foliage_pct": fol,
            "canopy_top_m": float(DZ * (ctb + 1)), "generator_csv": f"{'_'.join(parts[:3])}.csv",
            "generator_csv_sha256": "0" * 64, "scan_run": "2026-10-20_00-00-00",
            "scan_dir": f"{st}/2026-10-20_00-00-00"}


@pytest.fixture()
def version(tmp_path: Path):
    """A built version 'vt' at tmp_path/data/vt with specs at tmp_path/specs (no subsets yet)."""
    root, specs = tmp_path / "data", tmp_path / "specs"
    vd = root / "vt"
    rows = [stand_row(st, *v) for st, v in sorted(STANDS.items())]
    recs = []
    for i, (st, (_h, _f, _n, ctb)) in enumerate(sorted(STANDS.items())):
        for k, fp in enumerate(FPS):
            p = vd / "samples" / st / f"{st}__{fp}.npz"
            B.publish_npz(p, make_sample(st, fp, top_bin=ctb, seed=10 * i + k))
            recs.append(zs.record_from_npz(p) | {"path": f"samples/{st}/{p.name}"})
        thin_directory(vd / "samples" / st, vd / "samples_thinned" / st, remove_percent_list=[10, 20, 30, 40, 50],
                       seed=1337)
        rotate_directory(vd / "samples" / st, vd / "samples_rotated" / st, angles_deg=[90, 180, 270])
    ix = pd.DataFrame(recs)[["stand_id", "sample_id", "path", "n_points", "total_lai", "canopy_top_bin",
                             "context_size_m", "prediction_size_m", "prediction_origin_world", "augmentation"]]
    ix.sort_values("path").to_parquet(vd / "samples" / "samples_index.parquet", index=False)
    (vd / "checks").mkdir(parents=True)
    sb = S.stands_csv_bytes(rows)
    (vd / "checks" / "stands.csv").write_bytes(sb)
    (specs / "vt").mkdir(parents=True)
    (specs / "vt" / "stands.csv").write_bytes(sb)
    shutil.copytree(L.REPO / "configs" / "env", tmp_path / "env")
    vr = B.version_records(vd)
    (vd / B.FILES_FILE).write_bytes(vr.files_bytes)
    vr = B.version_records(vd)
    (vd / B.RECORDS_FILE).write_bytes(vr.records_bytes)
    v2 = yaml.safe_load((L.REPO / "configs" / "datasets" / "v2.yaml").read_text())
    contract = v2["contract"]
    contract["env"]["pins"] = dict(B.running_env())
    spec = {"version": "vt", "label": "test version", "lifecycle": "built", "contract": contract,
            "kinds": ["samples", "samples_rotated", "samples_thinned", "samples_zshift", "samples_zshift_probe",
                      "samples_zshift_rotated", "samples_zshift_thinned"],
            "stands": {"file": "stands.csv", "n": len(rows), "sha256": hashlib.sha256(sb).hexdigest()},
            "integrity": B.integrity_pins(vr), "subsets": []}
    S.validate_version(spec)
    data = S.dump_yaml(spec, header="Version spec vt (test).").encode()
    (specs / "vt.yaml").write_bytes(data)
    vj = {"version": "vt", "spec_file": "configs/datasets/vt.yaml", "spec_sha256": hashlib.sha256(data).hexdigest(),
          "contract_sha256": S.contract_sha256(spec), "spec": spec, "subsets": {},
          "kinds": B.kinds_summary(vr.files_rows), "append_log": [{"event": "test fixture"}]}
    (vd / "VERSION.json").write_bytes(B.json_bytes(vj))
    return {"root": root, "specs": specs, "vd": vd, "rows": rows}


def run(*argv: str) -> int:
    return SUB.main(list(argv))


def common(v: dict) -> list[str]:
    return ["--version", "vt", "--root", str(v["root"]), "--specs-root", str(v["specs"]),
            "--log-dir", str(v["root"].parent / "logs")]


def draft_base(v: dict, name: str = "base") -> dict:
    assert run("draft", *common(v), "--subset", name, "--rule", "foliage_pct <= 75", "--label", "test base",
               "--ratios", "0.5,0.25,0.25", "--write") == 0
    return S.load_subset("vt", name, v["specs"], resolve=False)


def write_child(v: dict, parent: dict, name: str = "base_zshift") -> dict:
    a = parent["assignment"]
    z = dict(ZBLOCK)
    z["stands"] = S.zshift_selection({"subset": name, "assignment": a, "zshift": z}, v["rows"])
    z["probe_stands"] = list(a["test"])
    d = {"version": "vt", "subset": name, "label": "test child", "lifecycle": "draft", "extends": parent["subset"],
         "zshift": z}
    if "pack" in parent:                      # a child restates its parent's pack block
        d["pack"] = dict(parent["pack"])
    S.validate_subset(d)
    (v["specs"] / "vt" / f"{name}.yaml").write_text(S.dump_yaml(d, header=f"Subset spec vt/{name} (test)."))
    vp = v["specs"] / "vt.yaml"
    vs = yaml.safe_load(vp.read_text())
    vs["subsets"].append(name)
    vp.write_bytes(B.dump_spec_like(vp, vs))
    return d


# --------------------------------------------------------------------------- #
# base subset by rule                                                          #
# --------------------------------------------------------------------------- #
def test_build_a_new_base_subset_by_rule(version):
    v = version
    spec = draft_base(v)
    assert spec["lifecycle"] == "draft" and sorted(s for k in L.SPLITS for s in spec["assignment"][k]) == sorted(
        st for st, (_h, fol, _n, _c) in STANDS.items() if fol <= 75)
    assert run("build", *common(v), "--subset", "base") == 0
    ref = L.DatasetRef("vt", "base", v["root"])
    splits = json.loads(ref.splits_file.read_text())
    a = S.load_subset("vt", "base", v["specs"], resolve=False)
    assert a["lifecycle"] == "built"
    for k in L.SPLITS:
        lst = splits["files"][k]
        assert lst == sorted(lst) and len(set(lst)) == len(lst)
        assert {e.split("/")[1] for e in lst} == set(a["assignment"][k])
        assert len(lst) == len(a["assignment"][k]) * len(FPS) * 9      # 1 original + 5 thinned + 3 rotated
        assert all(not e.startswith("/") for e in lst)
    assert S.list_facts(splits["files"]) == a["lists"]["splits.json"]
    ix = pd.read_parquet(ref.index_file)
    assert ix.path.tolist() == sorted(ix.path) and set(ix.stand_id) == {s for k in L.SPLITS for s in a["assignment"][k]}
    vj = json.loads((v["vd"] / "VERSION.json").read_text())
    assert vj["subsets"]["base"]["lifecycle"] == "built" and vj["append_log"][-1]["subset"] == "base"
    assert vj["spec"]["subsets"] == ["base"] and vj["spec"]["integrity"] == S.load_version("vt", v["specs"])["integrity"]
    assert vj["spec_sha256"] == hashlib.sha256((v["specs"] / "vt.yaml").read_bytes()).hexdigest()
    assert B.verify_version_records(L.DatasetRef("vt", root=v["root"]), rehash=True) == []
    assert SUB.verify_subset(ref, v["specs"]).ok
    # a second build only verifies; a tampered list order is caught by verify
    assert SUB.build_subset(ref, v["specs"])["action"] == "verified"
    copy = v["root"].parent / "copy"
    shutil.copytree(ref.subset_dir, copy)
    os.chmod(copy / "splits.json", 0o644)                            # published read-only
    bad = json.loads((copy / "splits.json").read_text())
    bad["files"]["train"] = bad["files"]["train"][::-1]
    (copy / "splits.json").write_text(json.dumps(bad))
    rep = SUB.verify_subset(ref, v["specs"], subset_dir=copy)
    failed = {c["check"] for c in rep.checks if not c["ok"]}
    assert not rep.ok and {"list sha256", "lists"} <= failed
    # the stands block of splits.json must be the pinned assignment
    bad = json.loads((ref.splits_file).read_text())
    bad["stands"]["train"], bad["stands"]["test"] = bad["stands"]["test"], bad["stands"]["train"]
    (copy / "splits.json").write_text(json.dumps(bad))
    rep = SUB.verify_subset(ref, v["specs"], subset_dir=copy)
    assert [c["detail"] for c in rep.checks if not c["ok"]] == ["splits.json stands == the pinned assignment"]


def test_out_mode_writes_only_into_out(version, tmp_path: Path):
    v = version
    draft_base(v)
    before = {p: p.stat().st_mtime_ns for p in v["vd"].rglob("*")}
    out = tmp_path / "preview" / "base"
    assert run("build", *common(v), "--subset", "base", "--out", str(out)) == 0
    assert {p: p.stat().st_mtime_ns for p in v["vd"].rglob("*")} == before
    assert (out / "splits.json").is_file() and (out / "base.yaml").is_file()
    assert S.load_subset("vt", "base", v["specs"], resolve=False)["lifecycle"] == "draft"   # specs untouched
    assert run("build", *common(v), "--subset", "base", "--out", str(out)) == 3            # exists
    assert run("build", *common(v), "--subset", "base", "--out", str(v["root"] / "x")) == 3  # inside the root


# --------------------------------------------------------------------------- #
# z-shift child                                                               #
# --------------------------------------------------------------------------- #
def test_build_a_new_zshift_child_computes_the_missing_files_into_the_base(version, tmp_path: Path):
    v = version
    parent = draft_base(v)
    assert run("build", *common(v), "--subset", "base") == 0
    parent = S.load_subset("vt", "base", v["specs"], resolve=False)
    child = write_child(v, parent)
    assert child["zshift"]["stands"]["train"] + child["zshift"]["stands"]["val"]
    ref = L.DatasetRef("vt", "base_zshift", v["root"])
    # --out cannot compute into the base
    assert run("build", *common(v), "--subset", "base_zshift", "--out", str(tmp_path / "o")) == 3
    # one planned shifted file already exists (computed by another subset): it is kept, the rest is computed
    pref = L.DatasetRef("vt", "base", v["root"])
    plan = SUB.make_plan(SUB.load_ctx(ref, v["specs"]), json.loads(pref.splits_file.read_text()))
    r0 = next(r for r in plan if r.kind == "train_val")
    zs.shift_sample_npz(v["vd"] / r0.source_path, v["vd"] / r0.out_path, delta_z_m=r0.zshift_m)
    # ... unless it is not in checks/files.sha256 (written outside a build): then the build refuses to adopt it
    with pytest.raises(B.Refused, match="not in checks/files.sha256"):
        SUB.build_subset(ref, v["specs"])
    assert not ref.subset_dir.exists()
    (v["vd"] / r0.out_path).unlink()
    res = SUB.build_subset(ref, v["specs"], workers=1)
    n_out = sum(len(zs.plan_outputs(r, ZBLOCK["thin_remove_percent"], ZBLOCK["rotate_angles_deg"])) for r in plan)
    assert res["action"] == "built" and res["new_payload"] == n_out
    splits = json.loads(ref.splits_file.read_text())
    psplits = json.loads(pref.splits_file.read_text())
    S.check_child_lists(psplits["files"], splits["files"], ZBLOCK["variants"], "test")
    assert splits["files"]["test"] == psplits["files"]["test"]
    probe = json.loads(ref.probe_file.read_text())
    assert probe["files"]["test"] == sorted(r.out_path for r in plan if r.kind == "probe")
    assert ref.plan_file.read_bytes() == zs.plan_csv_bytes(plan)
    assert ref.index_file.read_bytes() == pref.index_file.read_bytes()
    assert SUB.verify_subset(ref, v["specs"]).ok and SUB.verify_subset(pref, v["specs"]).ok
    vref = L.DatasetRef("vt", root=v["root"])
    assert B.verify_version_records(vref, rehash=True) == []
    files = B.read_files(v["vd"] / B.FILES_FILE)
    assert all(p in files for r in plan for p in zs.plan_outputs(r, ZBLOCK["thin_remove_percent"],
                                                                  ZBLOCK["rotate_angles_deg"]))
    for k in ("samples_zshift", "samples_zshift_thinned", "samples_zshift_rotated", "samples_zshift_probe"):
        u = pd.read_parquet(v["vd"] / k / f"{k}_index.parquet")
        assert u.path.tolist() == sorted(u.path) and "split" not in u.columns
    vj = json.loads((v["vd"] / "VERSION.json").read_text())
    ev = vj["append_log"][-1]
    assert ev["subset"] == "base_zshift" and ev["added_payload"] == n_out and ev["env"]["drift"] == {}
    sj = json.loads(ref.subset_json.read_text())
    assert sj["build"]["zshift"]["fingerprint_basis"]["source"] == "vt/subsets/base"
    # a rebuild only verifies; the files and their inodes stay
    inos = {p: (v["vd"] / p).stat().st_ino for p in files}
    assert SUB.build_subset(ref, v["specs"])["action"] == "verified"
    assert {p: (v["vd"] / p).stat().st_ino for p in files} == inos
    # a second child with the same parameters plans the same names: everything is present, nothing is written
    write_child(v, parent | {"assignment": parent["assignment"]}, name="base_zshift_twin")
    res2 = SUB.build_subset(L.DatasetRef("vt", "base_zshift_twin", v["root"]), v["specs"])
    assert res2["zshift_files"]["missing"] == 0 and res2["new_payload"] == 0
    assert {p: (v["vd"] / p).stat().st_ino for p in files} == inos
    assert B.verify_version_records(vref, rehash=True) == []


def test_zshift_child_fails_on_a_stand_without_a_height(version):
    v = version
    parent = draft_base(v)
    assert run("build", *common(v), "--subset", "base") == 0
    parent = S.load_subset("vt", "base", v["specs"], resolve=False)
    write_child(v, parent)
    ref = L.DatasetRef("vt", "base_zshift", v["root"])
    c = SUB.load_ctx(ref, v["specs"])
    psplits = json.loads(L.DatasetRef("vt", "base", v["root"]).splits_file.read_text())
    assert SUB.make_plan(c, psplits)
    # a stand of the parent (here a test stand) without a height
    victim = parent["assignment"]["test"][0]
    c.rows = [dict(r, nominal_height_m=None) if r["stand_id"] == victim else r for r in c.rows]
    with pytest.raises(zs.ZShiftPlanError, match="has no height"):
        SUB.make_plan(c, psplits)
    assert not ref.subset_dir.exists()


# --------------------------------------------------------------------------- #
# guards                                                                      #
# --------------------------------------------------------------------------- #
def test_build_refuses_env_drift_a_busy_lock_and_a_frozen_version(version):
    v = version
    draft_base(v)
    ref = L.DatasetRef("vt", "base", v["root"])
    vjp = v["vd"] / "VERSION.json"
    vj = json.loads(vjp.read_text())
    vj["spec"]["contract"]["env"]["pins"]["zarr"] = "2.18.0"
    vjp.write_bytes(B.json_bytes(vj))
    with pytest.raises(B.Refused, match="differs from VERSION.json"):
        SUB.build_subset(ref, v["specs"])           # the spec file does not match VERSION.json (contract)
    vj["spec"]["contract"]["env"]["pins"]["zarr"] = B.running_env()["zarr"]
    vjp.write_bytes(B.json_bytes(vj))
    with B.version_lock(ref):
        with pytest.raises(B.LockBusy):
            SUB.build_subset(ref, v["specs"])
    assert not ref.subset_dir.exists()
    vj["spec"]["lifecycle"] = "frozen"
    vjp.write_bytes(B.json_bytes(vj))
    with pytest.raises(B.Refused):
        SUB.build_subset(ref, v["specs"])           # VERSION.json says frozen
    vp = v["specs"] / "vt.yaml"
    vs = yaml.safe_load(vp.read_text())
    vs["lifecycle"] = "frozen"
    vp.write_bytes(B.dump_spec_like(vp, vs))
    with pytest.raises((B.Refused, S.SpecError)):
        SUB.build_subset(ref, v["specs"])           # a frozen version holds frozen subsets only
    assert not ref.subset_dir.exists()


def test_build_refuses_env_drift(version, monkeypatch):
    v = version
    draft_base(v)
    ref = L.DatasetRef("vt", "base", v["root"])
    fake = dict(B.running_env(), numpy="1.26.0")
    monkeypatch.setattr(B, "running_env", lambda: fake)
    with pytest.raises(B.EnvDrift, match="numpy"):
        SUB.build_subset(ref, v["specs"])
    assert not ref.subset_dir.exists()
    pinned = json.loads((v["vd"] / "VERSION.json").read_text())["spec"]["contract"]["env"]["pins"]["numpy"]
    res = SUB.build_subset(ref, v["specs"], allow_env_drift=True)
    assert res["event"]["env"]["drift"] == {"numpy": [pinned, "1.26.0"]}
    assert json.loads((v["vd"] / "VERSION.json").read_text())["append_log"][-1]["env"]["allow_env_drift"] is True


def test_build_refuses_the_real_data_root_in_tests(tmp_path: Path):
    with pytest.raises(B.Refused, match="smoke/test"):
        B.check_writer(L.DatasetRef("v2", "x", Path(L.LEGACY_DATA_PREFIXES[0])))


def test_build_without_version_json_names_version_init_only_for_a_draft_version(version):
    """A version spec that is not a draft was initialized: a missing VERSION.json then means another data root (or a
    version-init that stopped before VERSION.json), never a version to initialize."""
    v = version
    draft_base(v)
    vjp = v["vd"] / "VERSION.json"
    os.chmod(vjp, 0o644)
    vjp.unlink()
    ref = L.DatasetRef("vt", "base", v["root"])
    with pytest.raises(B.BuildError, match="the version spec is built, not a draft: pass the data root"):
        SUB.build_subset(ref, v["specs"])
    vp = v["specs"] / "vt.yaml"
    vs = yaml.safe_load(vp.read_text())
    vs["lifecycle"] = "draft"
    vp.write_bytes(B.dump_spec_like(vp, vs))
    with pytest.raises(B.BuildError, match="is a draft: initialise the version first with dl-lidar-lai-subset "
                                           "version-init --version vt"):
        SUB.build_subset(ref, v["specs"])
    assert not ref.subset_dir.exists()


def _stage(module: str, argv: list[str], monkeypatch) -> int:
    import importlib

    mod = importlib.import_module(f"dl_lidar_lai.cli.{module}")
    monkeypatch.setattr(sys, "argv", [module, *argv])
    return mod.main()


@pytest.mark.parametrize("module", ["filter_ground", "voxelize", "make_samples", "augment_thin", "augment_rotate",
                                    "check_data", "make_splits"])
def test_stage_clis_refuse_legacy_roots_and_repo_data(module, tmp_path: Path, monkeypatch):
    base = {"seed": 1337, "mesh_root": str(tmp_path), "scan_root": str(tmp_path),
            "samples": {"output_subdir": "samples", "prediction_size_z": 2, "max_height_m": 50,
                        "context_size_xy": 6, "prediction_size_xy": 2, "stride_xy": 2},
            "splits": {"ratios": {"train": 0.7, "val": 0.15, "test": 0.15}},
            "thinning": {"enabled": True}, "rotate": {"enabled": True}, "voxelize": {}, "ground_filter": {}}
    for cfg, why in (({**base, "output_root": f"{L.LEGACY_DATA_PREFIXES[0]}/v2_all_stands"}, "legacy root"),
                     ({**base, "output_root": str(tmp_path / "exp")}, "dataset|smoke/test"),
                     ({**base, "dataset": {"version": "v2", "root": str(L.REPO / "data")}}, "smoke/test|layout"),
                     ({**base, "dataset": {"version": "v2", "root": L.LEGACY_DATA_PREFIXES[0]}},
                      "smoke/test|layout")):
        if module == "make_splits" and "output_root" in cfg and "exp" in cfg["output_root"]:
            continue                                   # make-splits serves data roots outside the layout
        p = tmp_path / "cfg.yaml"
        p.write_text(yaml.safe_dump(cfg))
        with pytest.raises(B.Refused, match=why):
            _stage(module, ["--config", str(p), "--log-dir", str(tmp_path / "logs")], monkeypatch)


def test_augment_thin_cli_on_the_layout(version, tmp_path: Path, monkeypatch):
    """A writing stage on a version root: explicit stands, no-clobber outputs, union index, version records."""
    v = version
    st = sorted(STANDS)[0]
    for f in sorted((v["vd"] / "samples_thinned" / st).glob("*.npz"))[:3]:
        f.unlink()                                         # three outputs to regenerate
    pin = B.read_files(v["vd"] / B.FILES_FILE)
    gone = sorted(p for p in pin if p.startswith(f"samples_thinned/{st}/") and not (v["vd"] / p).exists())
    assert len(gone) == 3
    cfg = {"seed": 1337, "dataset": {"version": "vt", "root": str(v["root"])}, "samples": {"output_subdir": "samples"},
           "thinning": {"enabled": True, "remove_percent_list": [10, 20, 30, 40, 50], "num_workers": 1}}
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(S, "SPECS_ROOT", v["specs"])
    inos = {f: f.stat().st_ino for f in (v["vd"] / "samples_thinned" / st).glob("*.npz")}
    rc = _stage("augment_thin", ["--config", str(p), "--log-dir", str(tmp_path / "logs"), "--stands", st], monkeypatch)
    assert rc == 0
    for rel in gone:                                       # regenerated byte-identically (seeded by file name)
        assert hashlib.sha256((v["vd"] / rel).read_bytes()).hexdigest() == pin[rel][1]
    assert {f: f.stat().st_ino for f in inos} == inos      # the others untouched
    u = pd.read_parquet(v["vd"] / "samples_thinned" / "samples_thinned_index.parquet")
    assert u.path.tolist() == sorted(u.path) and set(u.path) == {p for p in pin if p.startswith(f"samples_thinned/{st}/")}
    vj = json.loads((v["vd"] / "VERSION.json").read_text())
    assert vj["append_log"][-1]["event"] == "thin"
    assert B.verify_version_records(L.DatasetRef("vt", root=v["root"]), rehash=True) == []


# --------------------------------------------------------------------------- #
# scripts/make_zshift_dataset.py                                              #
# --------------------------------------------------------------------------- #
def _script():
    spec = importlib.util.spec_from_file_location("make_zshift_dataset", L.REPO / "scripts" / "make_zshift_dataset.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_script_plan_then_compute(version, tmp_path: Path):
    v = version
    parent = draft_base(v)
    assert run("build", *common(v), "--subset", "base") == 0
    write_child(v, S.load_subset("vt", "base", v["specs"], resolve=False))
    mod = _script()
    plan_csv = tmp_path / "plan.csv"
    args = ["--root", str(v["root"]), "--specs-root", str(v["specs"]), "--log-dir", str(tmp_path / "logs")]
    assert mod.main(["plan", "--version", "vt", "--subset", "base_zshift", "--out", str(plan_csv), *args]) == 0
    plan = zs.read_plan_csv(plan_csv)
    assert plan and all(not r.out_path.startswith("/") for r in plan)
    assert mod.main(["compute", "--version", "vt", "--plan", str(plan_csv), "--workers", "1", "--dry-run", *args]) == 0
    assert not (v["vd"] / "samples_zshift").exists()
    assert mod.main(["compute", "--version", "vt", "--plan", str(plan_csv), "--workers", "1", *args]) == 0
    assert all((v["vd"] / p).is_file() for r in plan for p in zs.plan_outputs(r, [10, 20, 30, 40, 50], [90, 180, 270]))
    assert B.verify_version_records(L.DatasetRef("vt", root=v["root"]), rehash=True) == []
    # the subset build afterwards finds every file present
    res = SUB.build_subset(L.DatasetRef("vt", "base_zshift", v["root"]), v["specs"])
    assert res["zshift_files"]["missing"] == 0
    # a plan into a data root is refused
    assert mod.main(["plan", "--version", "vt", "--subset", "base_zshift", "--out",
                     str(L.REPO / "data" / "plan.csv"), *args]) == 3
    assert parent


def test_build_pack_delegates_to_pack_zarr(version, tmp_path: Path):
    """--pack after build: dl-lidar-lai-pack-zarr packs the subset's stores in place (store_info.json
    against the lists, version records updated) and, after --out, into OUT/zarr."""
    v = version
    draft_base(v)
    out = tmp_path / "preview" / "base"
    assert run("build", *common(v), "--subset", "base", "--out", str(out), "--pack") == 0
    for k in L.SPLITS:
        info = S.validate_store_info(json.loads((out / "zarr" / k / "store_info.json").read_text()))
        assert info["list"]["sha256"] == L.list_sha256(json.loads((out / "splits.json").read_text())["files"][k])
    assert run("build", *common(v), "--subset", "base", "--pack") == 0
    ref = L.DatasetRef("vt", "base", v["root"])
    assert all(ref.store_info(k).is_file() for k in L.SPLITS)
    assert B.verify_version_records(L.DatasetRef("vt", root=v["root"]), rehash=True) == []
