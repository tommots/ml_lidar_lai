"""Cross-module integration of the synthetic data layout.

The subset builder, the pack / train / evaluate / Random-Forest CLIs and the version records, chained on the tiny
scratch version ``vt`` (tests/test_build_subset.py ``version`` fixture: 5 stands in tmp_path, a scratch specs root; no
real data is read, nothing outside tmp_path is written):

  draft (rule) -> build --pack (in place) -> z-shift child spec -> build (computes the missing z-shift copies into
  the base) -> pack-zarr in place and --out -> train 1 epoch from the zarr stores (CPU) -> evaluate --out-dir ->
  RF fit -> RF --score-only --out-dir -> version records, subset verify, append log.

``test_cross_package_chain_after_the_fixes`` chains further paths on the same fixture: ``subset draft --extends`` gives
the hand-written child; build --pack in place, the child's test store a hard-linked twin of the parent's;
``verify --stores``; training from the child; an identical re-run refused without touching the finished run; a config
whose dataset_definition pins differ from subset.json refused before its run folder exists; ``subset recover``
consistent; nothing a builder wrote is group/other writable.
``test_pack_in_place_refuses_a_legacy_output_root_by_its_own_guard`` covers pack-zarr's legacy-root guard on its own.

Two contracts of cli/subset.py:
  * ``build --pack --allow-env-drift`` passes --allow-env-drift on to pack-zarr (the pack step accepts the drift the
    build accepted);
  * ``verify`` of a subset whose spec is still a draft (e.g. a folder built with --out, verified against the specs
    root that still holds the draft) reports a failed check instead of raising KeyError.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import yaml

from ml_lidar_lai.cli import subset as SUB
from ml_lidar_lai.data import build as B
from ml_lidar_lai.data import layout as L
from ml_lidar_lai.data import specs as S
from test_build_subset import ZBLOCK, common, draft_base, run, version  # noqa: F401  (fixture)
from test_train_eval_helpers import run_cfg, write_cfg


def _child_dict(v: dict, parent: dict, name: str = "base_zshift") -> dict:
    """The hand-written z-shift child of ``parent`` (the zshift block of the test fixture), restating the parent's
    pack block: a child does not inherit it (specs.effective_subset), and pack-zarr refuses a subset without one."""
    a = parent["assignment"]
    z = dict(ZBLOCK)
    z["stands"] = S.zshift_selection({"subset": name, "assignment": a, "zshift": z}, v["rows"])
    z["probe_stands"] = list(a["test"])
    d = {"version": "vt", "subset": name, "label": "integration child", "lifecycle": "draft",
         "extends": parent["subset"], "zshift": z, "pack": dict(parent["pack"])}
    S.validate_subset(d)
    return d


def _child_with_pack(v: dict, parent: dict, name: str = "base_zshift") -> dict:
    """``_child_dict`` written into the specs root and listed in the version spec."""
    d = _child_dict(v, parent, name)
    (v["specs"] / "vt" / f"{name}.yaml").write_text(S.dump_yaml(d, header=f"Subset spec vt/{name} (test)."))
    vp = v["specs"] / "vt.yaml"
    vs = S.load_version("vt", v["specs"])
    vs["subsets"].append(name)
    B.write_spec_file(vp, B.dump_spec_like(vp, vs))
    return d


def _main(module, argv, monkeypatch) -> int:
    monkeypatch.setattr(sys, "argv", [module.__file__] + [str(a) for a in argv])
    return module.main()


def _files(d: Path) -> list[str]:
    return sorted(p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file())


# --------------------------------------------------------------------------------------------------------------------
# contracts of cli/subset.py
# --------------------------------------------------------------------------------------------------------------------
def test_build_pack_passes_allow_env_drift_on_to_pack_zarr(version, monkeypatch):
    v = version
    draft_base(v)
    seen: list[list[str]] = []

    def fake_run(cmd, check=False):
        seen.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert run("build", *common(v), "--subset", "base", "--pack", "--allow-env-drift") == 0
    assert len(seen) == 1 and "ml_lidar_lai.cli.pack_zarr" in seen[0]
    assert "--allow-env-drift" in seen[0]
    # without the flag, pack-zarr keeps its own guard (no --allow-env-drift)
    seen.clear()
    assert run("build", *common(v), "--subset", "base", "--pack") == 0       # built: verified, then packed
    assert len(seen) == 1 and "--allow-env-drift" not in seen[0]


def test_verify_against_a_draft_spec_fails_cleanly(version, tmp_path: Path):
    v = version
    draft_base(v)
    out = tmp_path / "preview" / "base"
    assert run("build", *common(v), "--subset", "base", "--out", str(out)) == 0
    ref = L.DatasetRef("vt", "base", v["root"])
    # the specs root still holds the draft: a failed check with the reason, no KeyError
    rep = SUB.verify_subset(ref, v["specs"], subset_dir=out)
    assert not rep.ok
    assert any("no list/index pins" in c["detail"] for c in rep.checks if not c["ok"])
    assert run("verify", *common(v), "--subset", "base", "--subset-dir", str(out)) == 1
    # the documented way: a specs root holding the built spec OUT/<subset>.yaml
    specs_out = tmp_path / "specs_out"
    shutil.copytree(v["specs"], specs_out)
    shutil.copyfile(out / "base.yaml", specs_out / "vt" / "base.yaml")
    assert SUB.verify_subset(ref, specs_out, subset_dir=out).ok


# --------------------------------------------------------------------------------------------------------------------
# the chain across packages
# --------------------------------------------------------------------------------------------------------------------
def test_cross_package_chain_on_a_scratch_version(version, tmp_path: Path, monkeypatch):
    from ml_lidar_lai.cli import baselines as rf_cli
    from ml_lidar_lai.cli import evaluate as ev_cli
    from ml_lidar_lai.cli import pack_zarr as pack_cli
    from ml_lidar_lai.cli import train as train_cli
    import ml_lidar_lai.utils.manifest as M

    v = version
    monkeypatch.setenv(L.DATA_ROOT_ENV, str(v["root"]))
    monkeypatch.setattr(M, "git_info", lambda repo: {"available": False, "repo": str(repo)})
    logs = ["--log-dir", tmp_path / "logs"]
    vref = L.DatasetRef("vt", root=v["root"])

    # a new base subset by rule, built and packed in place (--pack runs pack-zarr in a subprocess)
    draft_base(v)
    assert run("build", *common(v), "--subset", "base", "--pack") == 0
    base = L.DatasetRef("vt", "base", v["root"])
    parent = S.load_subset("vt", "base", v["specs"], resolve=False)
    assert parent["lifecycle"] == "built" and all(base.store_info(k).is_file() for k in L.SPLITS)

    # a z-shift child; its build computes every planned z-shift copy into the base
    _child_with_pack(v, parent)
    before = set(B.read_files(v["vd"] / B.FILES_FILE))
    res = SUB.build_subset(L.DatasetRef("vt", "base_zshift", v["root"]), v["specs"], workers=1)
    child = L.DatasetRef("vt", "base_zshift", v["root"])
    added = set(B.read_files(v["vd"] / B.FILES_FILE)) - before
    assert res["action"] == "built" and res["new_payload"] == len(added) > 0
    assert all(p.split("/")[0].startswith("samples_zshift") for p in added)

    # pack the child in place (version records updated) and as a verification copy (--out)
    pcfg = write_cfg({"dataset": {"version": "vt", "subset": "base_zshift", "root": str(v["root"])}},
                     tmp_path / "pack.yaml")
    assert _main(pack_cli, ["--config", pcfg, "--specs-root", v["specs"], "--workers", "2"] + logs, monkeypatch) == 0
    assert _main(pack_cli, ["--config", pcfg, "--out", tmp_path / "verify"] + logs, monkeypatch) == 0
    sj = json.loads(child.subset_json.read_text())
    for k in L.SPLITS:
        a = json.loads(child.store_info(k).read_text())
        b = json.loads((tmp_path / "verify" / k / "store_info.json").read_text())
        # in place, the child's test store is the hard-linked twin of the parent's (docs/DATA.md §7), the
        # verification copy is packed in full: they differ only in hardlinked_with
        assert a.pop("hardlinked_with") == ("subsets/base/zarr/test/store.zarr" if k == "test" else None)
        assert b.pop("hardlinked_with") is None
        assert a == b
        assert (a["list"]["n"], a["list"]["sha256"]) == (sj["lists"]["splits.json"][k]["n"],
                                                         sj["lists"]["splits.json"][k]["sha256"])
    assert B.verify_version_records(vref, rehash=True) == []
    assert SUB.verify_subset(base, v["specs"]).ok and SUB.verify_subset(child, v["specs"]).ok
    snapshot = _files(v["vd"])

    # train 1 epoch from the child's zarr stores, evaluate into --out-dir, RF fit and score-only
    cfg = run_cfg(child, tmp_path / "runs", name="vt_base_zshift_integration")
    cfgp = write_cfg(cfg, tmp_path / "train.yaml")
    assert _main(train_cli, ["--config", cfgp] + logs, monkeypatch) == 0
    rdir = tmp_path / "runs" / "vt_base_zshift_integration"
    man = json.loads((rdir / "run_manifest.json").read_text())
    ds = man["data"]["dataset"]
    assert (ds["version"], ds["subset"], ds["mode"]) == ("vt", "base_zshift", "dataset")
    assert man["data"]["zarr"]["stores"]["train"]["path"] == str(child.zarr_store("train"))
    assert ds["subset_spec"]["spec_sha256"] == sj["spec_sha256"]
    assert _main(ev_cli, ["--use-run-config", "--checkpoint", rdir / "best.pt", "--out-dir", tmp_path / "eval"]
                 + logs, monkeypatch) == 0
    rows = (tmp_path / "eval" / "predictions_total.csv").read_text().splitlines()[1:]
    test = json.loads(child.splits_file.read_text())["files"]["test"]
    assert [r.split(",")[1] for r in rows] == [Path(e).stem for e in test]
    assert not (rdir / "eval").exists()                                       # --out-dir: runs/<exp>/eval untouched
    assert _main(rf_cli, ["--config", cfgp] + logs, monkeypatch) == 0
    rf = rdir / "random_forest"
    assert (rf / "config_resolved.yaml").is_file() and (rf / "model.joblib").is_file()
    assert _main(rf_cli, ["--config", cfgp, "--score-only", "--n-jobs", "1", "--out-dir", tmp_path / "rf_score"]
                 + logs, monkeypatch) == 0
    for f in ("metrics.json", "predictions_total.csv"):
        assert (tmp_path / "rf_score" / f).read_bytes() == (rf / "eval" / f).read_bytes(), f
    x, y = np.load(rf / "eval" / "predictions_profile.npz"), np.load(tmp_path / "rf_score" / "predictions_profile.npz")
    assert sorted(x.files) == sorted(y.files) and all(np.array_equal(x[k], y[k]) for k in x.files)

    # the data root: unchanged by train / evaluate / RF; records and append log consistent
    assert _files(v["vd"]) == snapshot
    assert B.verify_version_records(vref, rehash=True) == []
    vj = json.loads((v["vd"] / "VERSION.json").read_text())
    events = [(e.get("event"), e.get("subset")) for e in vj["append_log"]]
    assert events[-4:] == [("subset built", "base"), ("subset packed", "base"), ("subset built", "base_zshift"),
                           ("subset packed", "base_zshift")]
    assert {k: e["lifecycle"] for k, e in vj["subsets"].items()} == {"base": "built", "base_zshift": "built"}
    assert vj["spec"]["integrity"] == S.load_version("vt", v["specs"])["integrity"]


# --------------------------------------------------------------------------------------------------------------------
# further paths across modules
# --------------------------------------------------------------------------------------------------------------------
RUN_FILES = ("best.pt", "last.pt", "history.json", "config_resolved.yaml", "run_manifest.json")


def _stat_run(rdir: Path) -> dict:
    return {n: (os.stat(rdir / n).st_ino, os.stat(rdir / n).st_size, os.stat(rdir / n).st_mtime_ns) for n in RUN_FILES}


def test_cross_package_chain_after_the_fixes(version, tmp_path: Path, monkeypatch):
    from ml_lidar_lai.cli import train as train_cli
    import ml_lidar_lai.utils.manifest as M

    v = version
    monkeypatch.setenv(L.DATA_ROOT_ENV, str(v["root"]))
    monkeypatch.delenv("ML_LIDAR_LAI_SPECS_ROOT", raising=False)       # specs.SPECS_ROOT_ENV
    monkeypatch.setattr(M, "git_info", lambda repo: {"available": False, "repo": str(repo)})
    logs = ["--log-dir", tmp_path / "logs"]
    vref = L.DatasetRef("vt", root=v["root"])
    draft_base(v)
    assert run("build", *common(v), "--subset", "base", "--pack") == 0
    base = L.DatasetRef("vt", "base", v["root"])
    parent = S.load_subset("vt", "base", v["specs"], resolve=False)

    # `draft --extends` writes the child that the chain test writes by hand (pack block restated, listed in the
    # version spec); seed, salts, thinning and rotation come from the version's stages
    z = ZBLOCK
    sets = ";".join(f"{h}:{','.join(str(d) for d in ds)}" for h, ds in z["shift_sets_m"].items())
    assert run("draft", *common(v), "--subset", "base_zshift", "--extends", "base", "--label", "integration child",
               "--min-height", str(z["min_height_m"]), "--shift-sets", sets,
               "--probe-shifts", ",".join(str(d) for d in z["probe_shifts_m"]), "--write") == 0
    drafted = yaml.safe_load((v["specs"] / "vt" / "base_zshift.yaml").read_text())
    assert drafted == _child_dict(v, parent)
    assert "base_zshift" in S.load_version("vt", v["specs"])["subsets"]

    # build --pack in place; the child's test store is the hard-linked twin of the parent's
    assert run("build", *common(v), "--subset", "base_zshift", "--pack") == 0
    child = L.DatasetRef("vt", "base_zshift", v["root"])
    ct, pt = child.zarr_store("test"), base.zarr_store("test")
    assert _files(ct) == _files(pt) and _files(ct)
    assert all(os.stat(ct / f).st_ino == os.stat(pt / f).st_ino for f in _files(ct))
    info = json.loads(child.store_info("test").read_text())
    assert info["hardlinked_with"] == "subsets/base/zarr/test/store.zarr"
    assert info["files"]["content_sha256"] == json.loads(base.store_info("test").read_text())["files"]["content_sha256"]
    for s in ("base", "base_zshift"):
        assert run("verify", *common(v), "--subset", s, "--stores") == 0

    # train from the child with the config pinning the subset's lists; an identical re-run is refused without touching
    # the finished run, and a config whose pins differ from subset.json is refused before its run folder exists
    sj = json.loads(child.subset_json.read_text())
    cfg = run_cfg(child, tmp_path / "runs", name="vt_base_zshift_round2")
    cfg["dataset_definition"] = {"version": "vt", "subset": "base_zshift", "subset_spec_sha256": sj["spec_sha256"],
                                 "lists": sj["lists"]}
    cfgp = write_cfg(cfg, tmp_path / "train.yaml")
    assert _main(train_cli, ["--config", cfgp] + logs, monkeypatch) == 0
    rdir = tmp_path / "runs" / "vt_base_zshift_round2"
    before = _stat_run(rdir)
    assert _main(train_cli, ["--config", cfgp] + logs, monkeypatch) == 2
    assert _stat_run(rdir) == before and not [p for p in rdir.iterdir() if ".replaced-" in p.name]
    bad = copy.deepcopy(cfg)
    bad["experiment"]["name"] = "vt_base_zshift_round2_wrongpins"
    bad["dataset_definition"]["lists"]["splits.json"]["train"]["n"] += 1
    assert _main(train_cli, ["--config", write_cfg(bad, tmp_path / "bad.yaml")] + logs, monkeypatch) == 2
    assert not (tmp_path / "runs" / "vt_base_zshift_round2_wrongpins").exists()

    # the version: consistent (no journal, no leftovers), records == tree, nothing a builder wrote group/other writable
    assert run("recover", "--version", "vt", "--root", str(v["root"]), "--specs-root", str(v["specs"]),
               "--log-dir", str(tmp_path / "logs")) == 0
    assert not B.journal_path(vref).exists() and B.find_leftovers(v["vd"]) == []
    assert B.verify_version_records(vref, rehash=True) == []
    written = [p for top in ("subsets", "samples_zshift", "samples_zshift_thinned", "samples_zshift_rotated",
                             "samples_zshift_probe") for p in [v["vd"] / top, *(v["vd"] / top).rglob("*")]
               if p.exists()] + [v["vd"] / B.FILES_FILE, v["vd"] / B.RECORDS_FILE, v["vd"] / "VERSION.json"]
    assert len(written) > 50
    assert [p for p in written if os.lstat(p).st_mode & 0o022] == []


def test_pack_in_place_refuses_a_legacy_output_root_by_its_own_guard(tmp_path: Path, monkeypatch):
    """The legacy-root guard of pack-zarr in place (``build.ref_for_writer``) on its own. The specs-root guard
    (check_specs_root under pytest) and build_session's VERSION.json check refuse a legacy output_root too, so here
    the legacy map's target, v2/foliage_max75, is a recorded scratch version with a scratch specs root: only the
    legacy guard can refuse, and the same subset named by dataset: packs."""
    from ml_lidar_lai.cli import pack_zarr as pack_cli
    import ml_lidar_lai.utils.manifest as M
    from test_train_eval_helpers import make_recorded_version

    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv(L.DATA_ROOT_ENV, str(data))
    monkeypatch.delenv("ML_LIDAR_LAI_SPECS_ROOT", raising=False)
    monkeypatch.setattr(M, "git_info", lambda repo: {"available": False, "repo": str(repo)})
    ref, specs = make_recorded_version(tmp_path, version="v2", subset="foliage_max75")
    cfg = run_cfg(ref, tmp_path / "runs")
    legacy = {k: v for k, v in cfg.items() if k != "dataset"}
    legacy["output_root"] = f"{L.LEGACY_DATA_PREFIXES[0]}/v2_foliage_max75"
    assert L.ref_from_cfg(legacy).subset_dir == ref.subset_dir          # the map's target is this scratch subset
    logs = tmp_path / "logs"
    before = _files(ref.version_dir)
    assert _main(pack_cli, ["--config", write_cfg(legacy, tmp_path / "legacy.yaml"), "--specs-root", specs,
                            "--log-dir", logs], monkeypatch) == 2
    assert _files(ref.version_dir) == before and not ref.zarr_dir.exists()
    assert "is a legacy root" in "".join(p.read_text() for p in logs.rglob("*.log"))
    assert _main(pack_cli, ["--config", write_cfg(cfg, tmp_path / "cfg.yaml"), "--specs-root", specs,
                            "--log-dir", logs], monkeypatch) == 0
    assert all(ref.store_info(k).is_file() for k in L.SPLITS)
