"""pack-zarr, train, evaluate and the Random-Forest CLI on the synthetic layout.

Every test writes into a pytest tmp dir only (ML_LIDAR_LAI_DATA_ROOT points there); no real data is read.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")
zarr = pytest.importorskip("zarr")

from ml_lidar_lai.data import layout as L  # noqa: E402
from ml_lidar_lai.data import specs as S  # noqa: E402
from ml_lidar_lai.data.pack_zarr import PackError, pack_split_to_zarr, pack_subset  # noqa: E402
from ml_lidar_lai.training.inputs import InputError, load_run_lists  # noqa: E402
from test_train_eval_helpers import make_dataset, run_cfg, write_cfg  # noqa: E402

P_SSD = L.LEGACY_DATA_PREFIXES[0]   # the data root the archived run configs record


@pytest.fixture()
def env(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv(L.DATA_ROOT_ENV, str(data))
    monkeypatch.setenv("GIT_OPTIONAL_LOCKS", "0")
    import ml_lidar_lai.utils.manifest as M
    monkeypatch.setattr(M, "git_info", lambda repo: {"available": False, "repo": str(repo)})
    return tmp_path


def _sha(p: Path) -> str:
    return S.file_sha256(p)


def _tree_state(d: Path) -> dict:
    return {str(p.relative_to(d)): (p.stat().st_size, _sha(p)) for p in sorted(d.rglob("*")) if p.is_file()}


def _run_main(module, argv: list[str], monkeypatch) -> int:
    monkeypatch.setattr(sys, "argv", [module.__file__] + argv)
    return module.main()


# --------------------------------------------------------------------------- #
# pack-zarr                                                                   #
# --------------------------------------------------------------------------- #

def test_pack_subset_out_writes_validated_store_info(env):
    ref = make_dataset(env / "data")
    done = pack_subset(ref, out=env / "verify", workers=2)
    assert list(done) == ["train", "val", "test"]                      # the list file's split order
    sj = json.loads(ref.subset_json.read_text())
    lists = json.loads(ref.splits_file.read_text())["files"]
    for split, r in done.items():
        assert r["store"] == env / "verify" / split / "store.zarr"
        info = S.validate_store_info(json.loads(r["store_info"].read_text()))
        assert info == r["info"]
        assert info["store"] == f"subsets/tiny/zarr/{split}/store.zarr"
        assert {"n": info["list"]["n"], "sha256": info["list"]["sha256"]} == sj["lists"]["splits.json"][split]
        assert info["spec_sha256"] == sj["spec_sha256"] and info["pack"] == sj["spec"]["pack"]
        assert info["files"]["content_sha256"] == S.store_content_sha256(S.store_files(r["store"]))
        assert info["release"] is None and info["hardlinked_with"] is None
        # rows in list order (identity = stand folder + file stem, as _path_identity derives it)
        g = zarr.open_group(str(r["store"]), mode="r")["metadata"]
        assert [str(x) for x in g["sample_id"][:]] == [Path(e).stem for e in lists[split]]
        # the same bytes as the plain packer on the same list (the per-subset wrapper changes no store byte)
        plain = pack_split_to_zarr([ref.resolve(e) for e in lists[split]], env / "plain" / split, n_z=25, num_workers=1)
        assert S.store_content_sha256(S.store_files(plain)) == info["files"]["content_sha256"]
    assert not list((env / "verify").rglob(".pack.partial-*"))
    assert not ref.zarr_dir.exists()                                   # nothing written into the subset folder


def test_pack_subset_refusals(env, monkeypatch):
    ref = make_dataset(env / "data")
    (env / "taken").mkdir()
    with pytest.raises(PackError, match="exists"):
        pack_subset(ref, out=env / "taken")
    with pytest.raises(PackError, match="inside the data root"):
        pack_subset(ref, out=env / "data" / "v7" / "verify")
    # the real data root is among the refused roots (checked on the pure guard: a test never aims a write at it)
    from ml_lidar_lai.data.pack_zarr import _data_roots, _under_any
    assert _under_any(Path(P_SSD) / "v2" / "verify_by_test", _data_roots(ref)) == os.path.realpath(P_SSD)
    with pytest.raises(PackError, match="records"):
        pack_subset(ref)                                               # in place needs the builder (lock + records)
    with pytest.raises(PackError, match="chunk_samples"):
        pack_subset(ref, out=env / "o1", chunk_samples=128)
    with pytest.raises(PackError, match="n_z"):
        pack_subset(ref, out=env / "o2", n_z=24)
    # a list that is not the one subset.json pins (re-sorted)
    d = json.loads(ref.splits_file.read_text())
    d["files"]["train"] = list(reversed(d["files"]["train"]))
    ref.splits_file.write_text(json.dumps(d))
    with pytest.raises(PackError, match="pins"):
        pack_subset(ref, out=env / "o3")
    assert not any((env / f"o{i}").exists() for i in (1, 2, 3))
    # frozen subset: never packed in place
    frozen = make_dataset(env / "data", version="v8", lifecycle="frozen", version_lifecycle="frozen")
    with pytest.raises(PackError, match="frozen"):
        pack_subset(frozen, lock_held=True)
    pack_subset(frozen, out=env / "frozen_copy", splits=["test"])     # a verification copy is fine
    # pack parameters the packer does not write: the store is checked against the subset spec and refused
    other = make_dataset(env / "data", version="v6")
    sj = json.loads(other.subset_json.read_text())
    sj["spec"]["pack"]["codec"]["clevel"] = 5
    other.subset_json.write_text(json.dumps(sj))
    with pytest.raises(PackError, match="pack parameters"):
        pack_subset(other, out=env / "o4", splits=["test"])
    assert not list((env / "o4").rglob("store.zarr")) and not list((env / "o4").rglob(".pack.partial-*"))


def test_pack_subset_in_place_never_overwrites_and_removes_only_its_temp(env):
    ref = make_dataset(env / "data")
    pack_subset(ref, splits=["train"], lock_held=True)
    train_state = _tree_state(ref.zarr_dir / "train")
    with pytest.raises(PackError, match="never overwritten"):
        pack_subset(ref, splits=["train"], lock_held=True)
    # a failing pack (an unreadable npz) removes only its own temporary folder
    bad = ref.resolve(json.loads(ref.splits_file.read_text())["files"]["val"][1])
    bad.write_bytes(b"not an npz")
    with pytest.raises(Exception):
        pack_subset(ref, splits=["val"], lock_held=True)
    assert not (ref.zarr_dir / "val" / "store.zarr").exists()
    assert not list(ref.zarr_dir.rglob(".pack.partial-*"))
    assert _tree_state(ref.zarr_dir / "train") == train_state
    # replace keeps the old store under a new name
    pack_subset(ref, splits=["train"], lock_held=True, replace=True)
    kept = sorted(p.name for p in (ref.zarr_dir / "train").iterdir())
    assert kept[:2] == ["store.zarr", "store.zarr.replaced-" + kept[1].split("replaced-")[1]]
    assert any(k.startswith("store_info.json.replaced-") for k in kept)


def test_pack_cli_out_copy_and_refused_flags(env, monkeypatch):
    from ml_lidar_lai.cli import pack_zarr as cli
    ref = make_dataset(env / "data")
    cfgp = write_cfg(run_cfg(ref, env / "runs"), env / "cfg.yaml")
    logs = ["--log-dir", str(env / "logs")]
    assert _run_main(cli, ["--config", str(cfgp), "--out", str(env / "v"), "--append"] + logs, monkeypatch) == 2
    assert _run_main(cli, ["--config", str(cfgp), "--out", str(env / "v"), "--splits", "test"] + logs,
                     monkeypatch) == 0
    assert sorted(p.name for p in (env / "v").iterdir()) == ["test"]
    assert (env / "v" / "test" / "store_info.json").is_file()
    assert _run_main(cli, ["--config", str(cfgp), "--out", str(env / "v")] + logs, monkeypatch) == 2   # --out exists
    assert not ref.zarr_dir.exists()


def test_pack_cli_in_place_records_the_stores_in_the_version(env, monkeypatch):
    """Without --out: build guards, version lock, env guard, then build.additive_update (records + pins + log)."""
    from ml_lidar_lai.cli import pack_zarr as cli
    from ml_lidar_lai.data import build as B
    from test_train_eval_helpers import make_recorded_version
    ref, specs = make_recorded_version(env)
    cfgp = write_cfg(run_cfg(ref, env / "runs"), env / "cfg.yaml")
    logs = ["--log-dir", str(env / "logs")]
    before = {p: (ref.version_dir / p).read_bytes() for p in (B.RECORDS_FILE, B.FILES_FILE)}
    # a legacy output_root is refused before anything is written
    legacy = {k: v for k, v in yaml.safe_load(cfgp.read_text()).items() if k != "dataset"}
    legacy["output_root"] = f"{P_SSD}/v2_foliage_max75"
    assert _run_main(cli, ["--config", str(write_cfg(legacy, env / "legacy.yaml"))] + logs, monkeypatch) == 2
    assert not (env / "data" / "v2").exists()                           # refused before any lock or folder
    # --subset-dir is for a verification copy only (never in place)
    assert _run_main(cli, ["--config", str(cfgp), "--specs-root", str(specs), "--subset-dir", str(ref.subset_dir)]
                     + logs, monkeypatch) == 2
    assert not ref.zarr_dir.exists()
    assert _run_main(cli, ["--config", str(cfgp), "--specs-root", str(specs)] + logs, monkeypatch) == 0
    recs = B.read_records(ref.version_dir / B.RECORDS_FILE)
    for split in L.SPLITS:
        rel = f"subsets/tiny/zarr/{split}/store_info.json"
        assert recs[rel][2] == "generated" and recs[rel][1] == _sha(ref.store_info(split))
        assert ref.zarr_store(split).is_dir()
    assert not any("store.zarr/" in p for p in recs)                   # chunk files are in neither file
    assert (ref.version_dir / B.FILES_FILE).read_bytes() == before[B.FILES_FILE]   # no new payload
    assert B.verify_version_records(ref) == []
    vj = json.loads(ref.version_json.read_text())
    ev = vj["append_log"][-1]
    assert ev["event"] == "subset packed" and ev["subset"] == "tiny" and sorted(ev["what"]) == sorted(L.SPLITS)
    spec = S.parse_version((specs / "vt.yaml").read_bytes())
    assert spec["integrity"] == vj["spec"]["integrity"] and vj["spec_sha256"] == _sha(specs / "vt.yaml")
    # a second pack is refused and changes nothing
    state = _tree_state(ref.version_dir)
    assert _run_main(cli, ["--config", str(cfgp), "--specs-root", str(specs)] + logs, monkeypatch) == 2
    assert {k: v for k, v in _tree_state(ref.version_dir).items() if k != ".lock"} == \
        {k: v for k, v in state.items() if k != ".lock"}


def test_pack_cli_subset_dir_of_an_out_build(env, monkeypatch):
    """A subset folder built with ml-lidar-lai-subset build --out D is packed from D into D/zarr."""
    import shutil
    from ml_lidar_lai.cli import pack_zarr as cli
    ref = make_dataset(env / "data")
    d = env / "built_out"
    d.mkdir()
    for f in ("subset.json", "splits.json"):
        shutil.copy2(ref.subset_dir / f, d / f)
    shutil.rmtree(ref.subset_dir)                                       # the subset is not in the data root
    cfgp = write_cfg(run_cfg(ref, env / "runs"), env / "cfg.yaml")
    logs = ["--log-dir", str(env / "logs")]
    assert _run_main(cli, ["--config", str(cfgp), "--out", str(d / "zarr"), "--subset-dir", str(d),
                           "--splits", "val"] + logs, monkeypatch) == 0
    info = json.loads((d / "zarr" / "val" / "store_info.json").read_text())
    assert info["list"]["sha256"] == json.loads((d / "subset.json").read_text())["lists"]["splits.json"]["val"]["sha256"]
    assert not ref.subset_dir.exists()


def _literal_root(tmp: Path) -> tuple[Path, Path]:
    """A data root outside the layout: <root>/samples/{splits.json, <stand>/*.npz}."""
    from test_train_eval_helpers import write_sample
    root = tmp / "exp_root"
    rng = np.random.default_rng(5)
    files = [str(write_sample(root / "samples" / "stand_x" / f"stand_x__c{i:03d}_000.npz", stand="stand_x",
                              sample_id=f"stand_x__c{i:03d}_000", rng=rng)) for i in range(4)]
    (root / "samples" / "splits.json").write_text(json.dumps({"files": {"train": files[:3], "test": files[3:]}}))
    cfg = {"output_root": str(root), "samples": {"output_subdir": "samples", "max_height_m": 50,
                                                 "prediction_size_z": 2},
           "splits": {"output_file": "splits.json"}}
    return root, write_cfg(cfg, tmp / "literal.yaml")


def test_pack_cli_literal_root_has_no_count_skip_and_no_write_through_links(env, monkeypatch):
    from ml_lidar_lai.cli import pack_zarr as cli
    root, cfgp = _literal_root(env)
    logs = ["--log-dir", str(env / "logs")]
    assert _run_main(cli, ["--config", str(cfgp), "--splits", "train"] + logs, monkeypatch) == 0
    store = root / "samples" / "zarr" / "train" / "store.zarr"
    before = _tree_state(store)
    # again, same list: an existing store is an error (never skipped by its count)
    assert _run_main(cli, ["--config", str(cfgp), "--splits", "train"] + logs, monkeypatch) == 1
    # a longer list: refused as well (never auto-appended)
    d = json.loads((root / "samples" / "splits.json").read_text())
    d["files"]["train"] = d["files"]["train"] + d["files"]["test"]
    (root / "samples" / "splits.json").write_text(json.dumps(d))
    assert _run_main(cli, ["--config", str(cfgp), "--splits", "train"] + logs, monkeypatch) == 1
    assert _tree_state(store) == before
    # a store that is a symlink: never written through, even with --append
    target = env / "elsewhere" / "store.zarr"
    target.parent.mkdir()
    os.rename(store, target)
    os.symlink(target, store)
    assert _run_main(cli, ["--config", str(cfgp), "--splits", "train", "--append"] + logs, monkeypatch) == 1
    assert _tree_state(target) == before
    # --overwrite re-packs only a real folder of its own, never one with hard-linked files
    os.unlink(store)
    os.rename(target, store)
    first = next(p for p in store.rglob("*") if p.is_file())
    os.link(first, env / "twin_of_a_chunk")
    assert _run_main(cli, ["--config", str(cfgp), "--splits", "train", "--overwrite"] + logs, monkeypatch) == 1
    assert _tree_state(store) == before
    os.unlink(env / "twin_of_a_chunk")
    assert _run_main(cli, ["--config", str(cfgp), "--splits", "train", "--overwrite"] + logs, monkeypatch) == 0
    # the data root itself is not a literal root
    cfg = yaml.safe_load(cfgp.read_text())
    cfg["output_root"] = str(env / "data" / "something")
    assert _run_main(cli, ["--config", str(write_cfg(cfg, env / "in_data.yaml"))] + logs, monkeypatch) == 2


# --------------------------------------------------------------------------- #
# lists through the resolver                                                  #
# --------------------------------------------------------------------------- #

def test_archived_config_reads_the_same_files_in_the_same_order_through_the_legacy_map(env):
    ref = make_dataset(env / "data", version="v2", subset="foliage_max75_zshift")
    new = run_cfg(ref, env / "runs")
    old = {k: v for k, v in new.items() if k != "dataset"}
    old["output_root"] = f"{P_SSD}/v2_foliage_max75_zshift"              # as runs/<exp>/config_resolved.yaml has it
    old["samples"] = dict(old["samples"], output_subdir="samples")
    a, b = load_run_lists(new), load_run_lists(old)
    assert (a.mode, b.mode) == ("dataset", "legacy")
    assert a.path == b.path == ref.splits_file
    for split in L.SPLITS:
        assert a.files(split) == b.files(split)
        assert all(p.startswith(str(env / "data" / "v2") + "/") for p in b.files(split))   # never the legacy root
        assert b.facts(split) == json.loads(ref.subset_json.read_text())["lists"]["splits.json"][split]
    literal = {"output_root": str(env / "elsewhere"), "samples": {"output_subdir": "samples"},
               "splits": {"output_file": "splits.json"}}
    (env / "elsewhere" / "samples").mkdir(parents=True)
    (env / "elsewhere" / "samples" / "splits.json").write_text(json.dumps({"files": {"test": ["/abs/x.npz"]}}))
    c = load_run_lists(literal)
    assert c.mode == "literal" and c.files("test") == ["/abs/x.npz"] and not c.is_layout


def test_load_run_config_does_not_reinclude_todays_configs(env):
    from ml_lidar_lai.utils.config import load_run_config
    run = env / "runs" / "old_run"
    run.mkdir(parents=True)
    (env / "configs").mkdir()
    (env / "configs" / "data.yaml").write_text("dataset: {version: v9, subset: other}\nnew_key: 1\n")
    archived = {"data_config": str(env / "configs" / "data.yaml"), "output_root": f"{P_SSD}/v2_foliage_max75_zshift",
                "seed": 1337, "_config_path": "/x/configs/generated/exp21/run.yaml"}
    (run / "config_resolved.yaml").write_text(yaml.safe_dump(archived, sort_keys=False))
    (run / "best.pt").write_bytes(b"")
    cfg, run_dir = load_run_config(run / "best.pt")
    assert run_dir == run.resolve()
    assert cfg == archived                     # no 'dataset' or 'new_key' from the current configs/data.yaml
    assert L.ref_from_cfg(cfg) == L.DatasetRef("v2", "foliage_max75_zshift")


# --------------------------------------------------------------------------- #
# train                                                                       #
# --------------------------------------------------------------------------- #

def test_train_checks_store_info_against_the_list(env):
    from ml_lidar_lai.training.train import train
    ref = make_dataset(env / "data")
    pack_subset(ref, splits=["train", "val"], lock_held=True)
    cfg = run_cfg(ref, env / "runs", name="bad_store")
    info_p = ref.store_info("train")
    info = json.loads(info_p.read_text())
    info["list"]["sha256"] = "f" * 64                                  # a store packed from another list
    os.chmod(info_p, 0o644)
    info_p.write_text(json.dumps(info))
    with pytest.raises(InputError, match="another list|packed from a list"):
        train(cfg)
    assert not (env / "runs" / "bad_store").exists()                   # refused before runs/<exp>/ is written
    info_p.unlink()
    with pytest.raises(InputError, match="missing"):
        train(cfg)
    # a list that differs from subset.json's pins is refused too (never re-sorted)
    d = json.loads(ref.splits_file.read_text())
    d["files"]["val"] = list(reversed(d["files"]["val"]))
    ref.splits_file.write_text(json.dumps(d))
    with pytest.raises(InputError, match="pins"):
        train(dict(cfg, data=dict(cfg["data"], storage="npz")))


def test_train_refuses_a_differing_config_resolved(env):
    from ml_lidar_lai.training.train import train
    ref = make_dataset(env / "data")
    cfg = run_cfg(ref, env / "runs", name="guard", storage="npz")
    train(cfg)
    exp = env / "runs" / "guard"
    first = (exp / "config_resolved.yaml").read_bytes()
    with pytest.raises(InputError, match="already holds"):            # the same config does not
        train(cfg)                                                      # train from scratch over a finished run
    other = dict(cfg, train=dict(cfg["train"], epochs=2))
    with pytest.raises(InputError, match="differs"):
        train(other)
    assert (exp / "config_resolved.yaml").read_bytes() == first
    train(other, resume_from=str(exp / "last.pt"))                      # a resume may change it ...
    kept = sorted(p.name for p in exp.glob("config_resolved.yaml.replaced-*"))
    assert len(kept) == 1 and (exp / kept[0]).read_bytes() == first    # ... and keeps the old one
    third = dict(cfg, seed=7)
    with pytest.raises(InputError):
        train(third)
    train(third, overwrite=True)
    assert yaml.safe_load((exp / "config_resolved.yaml").read_text())["seed"] == 7


def test_train_cli_overwrite_flag(env, monkeypatch):
    from ml_lidar_lai.cli import train as cli
    ref = make_dataset(env / "data")
    cfg = run_cfg(ref, env / "runs", name="cli", storage="npz")
    p1 = write_cfg(cfg, env / "a.yaml")
    p2 = write_cfg(dict(cfg, seed=9), env / "b.yaml")
    logs = ["--log-dir", str(env / "logs")]
    assert _run_main(cli, ["--config", str(p1)] + logs, monkeypatch) == 0
    assert _run_main(cli, ["--config", str(p2)] + logs, monkeypatch) == 2
    assert _run_main(cli, ["--config", str(p2), "--overwrite"] + logs, monkeypatch) == 0


def test_train_manifest_records_dataset_lists_and_stores(env):
    from ml_lidar_lai.training.train import train
    ref = make_dataset(env / "data")
    pack_subset(ref, splits=["train", "val"], lock_held=True)
    train(run_cfg(ref, env / "runs", name="man"))
    m = json.loads((env / "runs" / "man" / "run_manifest.json").read_text())
    ds = m["data"]["dataset"]
    sj = json.loads(ref.subset_json.read_text())
    assert (ds["version"], ds["subset"], ds["mode"]) == ("v7", "tiny", "dataset")
    assert ds["lists"] == sj["lists"]["splits.json"]
    assert ds["subset_spec"]["spec_sha256"] == sj["spec_sha256"]
    assert ds["version_spec"]["contract_sha256"] == "1" * 64
    assert ds["list_file"]["sha256"] == _sha(ref.splits_file)
    for split in ("train", "val"):
        info = json.loads(ref.store_info(split).read_text())
        assert ds["stores"][split]["content_sha256"] == info["files"]["content_sha256"]
        assert ds["stores"][split]["list_sha256"] == sj["lists"]["splits.json"][split]["sha256"]
        assert m["data"]["zarr"]["stores"][split]["path"] == str(ref.zarr_store(split))
    assert m["data"]["splits"]["splits_file"]["path"] == str(ref.splits_file)
    assert "### Dataset" in (env / "runs" / "man" / "run_manifest.md").read_text()


# --------------------------------------------------------------------------- #
# resume, checkpoints and the run record                                      #
# --------------------------------------------------------------------------- #

def _ckpt(p: Path) -> dict:
    return torch.load(p, map_location="cpu", weights_only=True)


def _js(obj) -> str:
    """JSON text for comparisons (NaN metrics compare equal as text)."""
    return json.dumps(obj, sort_keys=True)


def _fake_validation(monkeypatch, maes: list[float]) -> None:
    """The trainer's validation returns these total-LAI MAEs, one per epoch, so the best epoch is known."""
    import ml_lidar_lai.training.train as T
    seq = iter(maes)

    def fake(model, loader, device, *, n_z):
        m = float(next(seq))
        rs = {"mae": m, "rmse": m, "r2": 0.0, "bias": 0.0, "n": 1}
        return {"total": dict(rs), "profile_overall": dict(rs)}

    monkeypatch.setattr(T, "evaluate_loader", fake)


def test_resume_keeps_the_history_and_a_finished_checkpoint_keeps_its_record(env):
    from ml_lidar_lai.training.train import train
    ref = make_dataset(env / "data")
    cfg = run_cfg(ref, env / "runs", name="res", storage="npz")
    train(cfg)
    exp = env / "runs" / "res"
    first = json.loads((exp / "history.json").read_text())
    assert [e["epoch"] for e in first] == [1]
    assert _js(_ckpt(exp / "last.pt")["history"]) == _js(first)        # the checkpoint carries its history
    two = dict(cfg, train=dict(cfg["train"], epochs=2))
    train(two, resume_from=str(exp / "last.pt"))
    hist = json.loads((exp / "history.json").read_text())
    assert [e["epoch"] for e in hist] == [1, 2] and _js(hist[0]) == _js(first[0])
    assert [e["epoch"] for e in _ckpt(exp / "last.pt")["history"]] == [1, 2]
    m = json.loads((exp / "run_manifest.json").read_text())
    assert m["results"]["epochs_completed"] == 2 and m["results"]["history"]["epoch"] == 2
    assert m["training"]["sampling"] == {"kind": "uniform"}            # the sampler that ran
    # a checkpoint that already holds every epoch: nothing trains, the history and the record stay
    before = (exp / "history.json").read_bytes()
    best = _ckpt(exp / "best.pt")["state"]
    train(two, resume_from=str(exp / "last.pt"))
    assert (exp / "history.json").read_bytes() == before
    m = json.loads((exp / "run_manifest.json").read_text())
    assert m["status"] == "completed"
    assert m["results"]["epochs_completed"] == 2 and m["results"]["history"]["epoch"] == 2
    assert m["results"]["best_epoch"] == best["best_epoch"]
    assert m["results"]["best_val_total_mae"] == best["best_val"]
    assert _js(m["results"]["val_total"]) == _js(best["best_val_metrics"]["total"])


def test_resume_of_a_checkpoint_without_history_reads_history_json_up_to_its_epoch(env, caplog):
    from ml_lidar_lai.training.train import train
    ref = make_dataset(env / "data")
    cfg = run_cfg(ref, env / "runs", name="tmpl", storage="npz")
    train(cfg)
    tmpl = env / "runs" / "tmpl"
    ck = _ckpt(tmpl / "last.pt")
    del ck["history"]                                                   # a checkpoint without its history
    torch.save(ck, tmpl / "last.pt")
    entry1 = json.loads((tmpl / "history.json").read_text())[0]
    ahead = dict(entry1, epoch=2, train_loss=-1.0)                      # history.json one epoch ahead of last.pt
    for name, text in {"ahead": json.dumps([entry1, ahead]), "unreadable": "[{", "missing": None}.items():
        exp = env / "runs" / name
        shutil.copytree(tmpl, exp)
        if text is None:
            (exp / "history.json").unlink()
        else:
            (exp / "history.json").write_text(text)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="ml_lidar_lai.training.train"):
            train(dict(cfg, experiment=dict(cfg["experiment"], name=name), train=dict(cfg["train"], epochs=2)),
                  resume_from=str(exp / "last.pt"))
        hist = json.loads((exp / "history.json").read_text())
        if name == "ahead":                                             # cut to the checkpoint's epoch, then appended
            assert [e["epoch"] for e in hist] == [1, 2] and hist[1]["train_loss"] != -1.0
            assert _js(hist[0]) == _js(entry1)
        else:                                                           # a warning, and the history starts anew
            assert [e["epoch"] for e in hist] == [2], name
            assert any("history.json starts at epoch 2" in r.getMessage() for r in caplog.records), name


def test_history_json_is_replaced_atomically(env, monkeypatch):
    import ml_lidar_lai.training.train as T
    ref = make_dataset(env / "data")
    cfg = run_cfg(ref, env / "runs", name="atomic", storage="npz")
    exp = env / "runs" / "atomic"
    renames = []
    real_replace = os.replace

    def spy(src, dst, *a, **kw):
        renames.append((Path(src).name, Path(dst).name))
        return real_replace(src, dst, *a, **kw)

    monkeypatch.setattr(os, "replace", spy)
    T.train(dict(cfg, train=dict(cfg["train"], epochs=2)))
    assert renames.count(("history.json.tmp", "history.json")) == 2   # every epoch through a temporary file
    assert [e["epoch"] for e in json.loads((exp / "history.json").read_text())] == [1, 2]
    assert not list(exp.glob("*.tmp"))
    # a write stopped before the rename, or one that cannot be serialized, leaves the previous complete file
    before = (exp / "history.json").read_bytes()
    with pytest.raises(TypeError):
        T._write_json_atomic([{"epoch": 3, "x": object()}], exp / "history.json")

    def stopped(src, dst, *a, **kw):
        raise OSError("stopped before the rename")

    monkeypatch.setattr(os, "replace", stopped)
    with pytest.raises(OSError, match="stopped"):
        T._write_json_atomic([{"epoch": 3}], exp / "history.json")
    assert (exp / "history.json").read_bytes() == before


def test_best_pt_is_written_before_last_pt_and_a_resume_keeps_best_pt_s_record(env, monkeypatch):
    import ml_lidar_lai.training.train as T
    ref = make_dataset(env / "data")
    cfg = run_cfg(ref, env / "runs", name="order", storage="npz")
    exp = env / "runs" / "order"
    saved = []
    real_save = T._save_checkpoint

    def stop_at_last_pt_of_epoch_2(payload, path):
        saved.append((Path(path).name, payload["state"]["epoch"]))
        if saved[-1] == ("last.pt", 2):
            raise RuntimeError("stopped after best.pt of epoch 2")
        real_save(payload, path)

    monkeypatch.setattr(T, "_save_checkpoint", stop_at_last_pt_of_epoch_2)
    _fake_validation(monkeypatch, [1.0, 0.5])                          # both epochs improve
    two = dict(cfg, train=dict(cfg["train"], epochs=2))
    with pytest.raises(RuntimeError, match="stopped"):
        T.train(two)
    assert saved == [("best.pt", 1), ("last.pt", 1), ("best.pt", 2), ("last.pt", 2)]
    assert _ckpt(exp / "last.pt")["state"]["epoch"] == 1 and _ckpt(exp / "best.pt")["state"]["best_epoch"] == 2
    assert [e["epoch"] for e in json.loads((exp / "history.json").read_text())] == [1]   # follows last.pt
    monkeypatch.setattr(T, "_save_checkpoint", real_save)

    def record() -> tuple[dict, dict, dict]:
        return (_ckpt(exp / "best.pt")["state"], _ckpt(exp / "last.pt")["state"],
                json.loads((exp / "run_manifest.json").read_text())["results"])

    # the resume re-runs epoch 2, worse than best.pt's epoch 2: best.pt and the whole record keep that epoch
    _fake_validation(monkeypatch, [1.2])
    T.train(two, resume_from=str(exp / "last.pt"))
    best, last, res = record()
    assert best["best_epoch"] == last["best_epoch"] == res["best_epoch"] == 2
    assert best["best_val"] == last["best_val"] == res["best_val_total_mae"] == 0.5
    assert res["val_total"]["mae"] == 0.5
    # a last.pt that names a best epoch best.pt does not hold: the resume continues from best.pt's record
    ck = _ckpt(exp / "last.pt")
    ck["state"].update(best_val=0.1, best_epoch=2, best_val_metrics={"total": {"mae": 0.1}})
    torch.save(ck, exp / "last.pt")
    _fake_validation(monkeypatch, [0.3])
    T.train(dict(cfg, train=dict(cfg["train"], epochs=3)), resume_from=str(exp / "last.pt"))
    best, last, res = record()
    assert best["best_epoch"] == last["best_epoch"] == res["best_epoch"] == 3
    assert best["best_val"] == res["best_val_total_mae"] == 0.3
    # without a best.pt in the run folder the best epoch is chosen again from the resumed epochs
    os.remove(exp / "best.pt")
    _fake_validation(monkeypatch, [0.9])
    T.train(dict(cfg, train=dict(cfg["train"], epochs=4)), resume_from=str(exp / "last.pt"))
    best, last, res = record()
    assert best["best_epoch"] == last["best_epoch"] == res["best_epoch"] == 4 and best["best_val"] == 0.9
    # an unreadable best.pt as well: the next epoch replaces it, although worse than last.pt's record
    (exp / "best.pt").write_bytes(b"not a checkpoint")
    _fake_validation(monkeypatch, [0.95])
    T.train(dict(cfg, train=dict(cfg["train"], epochs=5)), resume_from=str(exp / "last.pt"))
    best, last, res = record()
    assert best["best_epoch"] == last["best_epoch"] == res["best_epoch"] == 5 and best["best_val"] == 0.95


def test_a_best_pt_without_best_epoch_gives_the_resume_its_epoch_only(env, monkeypatch, caplog):
    """A checkpoint state without best_epoch holds in best_val the best from before its own epoch, so best.pt's
    state does not hold the value of its weights: a resume takes the epoch from best.pt and keeps the checkpoint's
    best value."""
    import ml_lidar_lai.training.train as T
    ref = make_dataset(env / "data")
    cfg = run_cfg(ref, env / "runs", name="nobest", storage="npz")
    exp = env / "runs" / "nobest"
    _fake_validation(monkeypatch, [1.0, 0.5, 0.8])                     # epoch 2 is the best
    T.train(dict(cfg, train=dict(cfg["train"], epochs=3)))
    # the states of such checkpoints: best.pt (epoch 2) the best before epoch 2, last.pt (epoch 3) the best so far
    for name, epoch, best_val in (("best.pt", 2, 1.0), ("last.pt", 3, 0.5)):
        ck = _ckpt(exp / name)
        ck["state"] = {"epoch": epoch, "step": ck["state"]["step"], "best_val": best_val}
        del ck["history"]
        torch.save(ck, exp / name)
    best_pt = (exp / "best.pt").read_bytes()
    with caplog.at_level(logging.WARNING, logger="ml_lidar_lai.training.train"):
        T.train(dict(cfg, train=dict(cfg["train"], epochs=3)), resume_from=str(exp / "last.pt"))   # nothing to train
    assert not [r for r in caplog.records if "records best epoch" in r.getMessage()]
    res = json.loads((exp / "run_manifest.json").read_text())["results"]
    assert (res["best_epoch"], res["best_val_total_mae"], res["epochs_completed"]) == (2, 0.5, 3)
    _fake_validation(monkeypatch, [0.7])                               # worse than epoch 2, better than 1.0
    T.train(dict(cfg, train=dict(cfg["train"], epochs=4)), resume_from=str(exp / "last.pt"))
    assert (exp / "best.pt").read_bytes() == best_pt                   # not replaced by the worse epoch 4
    last = _ckpt(exp / "last.pt")["state"]
    res = json.loads((exp / "run_manifest.json").read_text())["results"]
    assert last["best_epoch"] == res["best_epoch"] == 2 and last["best_val"] == res["best_val_total_mae"] == 0.5
    assert [e["epoch"] for e in json.loads((exp / "history.json").read_text())] == [1, 2, 3, 4]


def test_git_dirty_files_keep_their_first_character(monkeypatch):
    import ml_lidar_lai.utils.manifest as M
    status = " M src/ml_lidar_lai/training/train.py\nM  configs/train.yaml\n?? new file.txt\nR  old.py -> new.py\n"
    paths = ["src/ml_lidar_lai/training/train.py", "configs/train.yaml", "new file.txt", "old.py -> new.py"]
    assert M._porcelain_paths(status) == paths
    out = {("rev-parse", "HEAD"): "abc123\n", ("rev-parse", "--short", "HEAD"): "abc\n",
           ("rev-parse", "--abbrev-ref", "HEAD"): "main\n", ("status", "--porcelain"): status,
           ("log", "-1", "--pretty=%s"): "subject\n",
           ("log", "-1", "--date=iso-strict", "--pretty=%cd"): "2026-01-01T00:00:00+00:00\n"}
    monkeypatch.setattr(M.subprocess, "check_output", lambda cmd, **kw: out[tuple(cmd[1:])].encode())
    g = M.git_info(Path("/nonexistent"))                               # no git call reaches a repository
    assert g["available"] and g["commit"] == "abc123" and g["branch"] == "main"
    assert g["dirty"] is True and g["dirty_files"] == paths
    out[("status", "--porcelain")] = ""
    g = M.git_info(Path("/nonexistent"))
    assert g["dirty"] is False and "dirty_files" not in g


def test_ddp_records_the_uniform_sampler_that_runs(env):
    import ml_lidar_lai.training.train as T
    import ml_lidar_lai.utils.manifest as M
    from torch.utils.data import DistributedSampler, WeightedRandomSampler
    ref = make_dataset(env / "data")
    inv = {"kind": "inverse_freq", "bins": [0.0, 1.0, 3.0, float("inf")], "power": 0.5, "min_weight": 0.2,
           "max_weight": 20.0}
    cfg = run_cfg(ref, env / "runs", name="ddp", storage="npz")
    cfg["train"] = dict(cfg["train"], sampling=inv)
    # the decision
    assert T._sampling_decision(cfg["train"], 1) == ("inverse_freq", {"kind": "inverse_freq"})
    kind, info = T._sampling_decision(cfg["train"], 2)
    assert kind == "uniform" and info["kind"] == "uniform" and info["configured"] == inv and "DDP" in info["reason"]
    assert T._sampling_decision({"sampling": {"kind": "uniform", "power": 0.5}}, 2) == ("uniform", {"kind": "uniform"})
    assert T._sampling_decision({}, 1) == ("uniform", {"kind": "uniform"})
    for world in (1, 2):
        with pytest.raises(ValueError, match="unknown train.sampling.kind"):
            T._sampling_decision({"sampling": {"kind": "inverse_frq"}}, world)
    # the loaders of rank 0 of 2, built and never iterated (no process group needed)
    _, splits, _ = T._resolve_inputs(cfg)
    rec: dict = {}
    train_loader, _ = T._build_loaders(cfg, splits, 25, rank=0, world=2, sampling_info_out=rec)
    assert isinstance(train_loader.sampler, DistributedSampler) and rec == info
    with pytest.raises(ValueError, match="unknown"):
        T._build_loaders(dict(cfg, train=dict(cfg["train"], sampling={"kind": "typo"})), splits, 25, rank=0, world=2)
    # the run manifest records the sampler that ran; its Markdown also names the configured kind
    man = M.build_manifest(cfg, exp_dir=env / "runs" / "ddp", splits=splits, n_z=25, model_info={},
                           sampling_info=rec, resume_from=None, started_at_utc="t", started_at_perf=0.0,
                           repo_root=env)
    assert man["training"]["sampling"] == info
    md = M.render_markdown(man)
    assert "| `sampling.kind` | uniform |" in md and "| `sampling.configured_kind` | inverse_freq |" in md
    # a single process builds the weighted sampler and records it under the configuration's key names
    rec1: dict = {}
    train_loader, _ = T._build_loaders(cfg, splits, 25, rank=0, world=1, sampling_info_out=rec1)
    assert isinstance(train_loader.sampler, WeightedRandomSampler)
    assert rec1["kind"] == "inverse_freq" and rec1["power"] == 0.5 and "weight_power" not in rec1
    assert sum(rec1["counts"]) == len(splits["files"]["train"])
    # an unknown kind is refused before runs/<exp>/ is written; a known one trains and is recorded
    with pytest.raises(ValueError, match="unknown"):
        T.train(dict(cfg, train=dict(cfg["train"], sampling={"kind": "typo"})))
    assert not (env / "runs" / "ddp").exists()
    T.train(cfg)
    m = json.loads((env / "runs" / "ddp" / "run_manifest.json").read_text())
    assert m["training"]["sampling"]["kind"] == "inverse_freq" and m["training"]["sampling"]["counts"] == rec1["counts"]


# --------------------------------------------------------------------------- #
# evaluate                                                                    #
# --------------------------------------------------------------------------- #

def test_evaluate_out_dir_overwrite_and_pinned_test_list(env, monkeypatch):
    from ml_lidar_lai.cli import evaluate as cli
    from ml_lidar_lai.training.train import train
    ref = make_dataset(env / "data")
    cfg = run_cfg(ref, env / "runs", name="ev", storage="npz")
    train(cfg)
    ckpt = env / "runs" / "ev" / "best.pt"
    logs = ["--log-dir", str(env / "logs")]
    assert _run_main(cli, ["--use-run-config", "--checkpoint", str(ckpt)] + logs, monkeypatch) == 0
    ev = env / "runs" / "ev" / "eval"
    state = _tree_state(ev)
    # the run's eval/ is not overwritten without --overwrite
    assert _run_main(cli, ["--use-run-config", "--checkpoint", str(ckpt)] + logs, monkeypatch) == 2
    assert _tree_state(ev) == state
    # --out-dir: same predictions elsewhere
    assert _run_main(cli, ["--use-run-config", "--checkpoint", str(ckpt), "--out-dir", str(env / "ev2")] + logs,
                     monkeypatch) == 0
    for f in ("metrics.json", "predictions_total.csv"):
        assert (env / "ev2" / f).read_bytes() == (ev / f).read_bytes()
    assert _run_main(cli, ["--use-run-config", "--checkpoint", str(ckpt), "--overwrite"] + logs, monkeypatch) == 0
    assert _run_main(cli, ["--use-run-config", "--checkpoint", str(ckpt), "--out-dir",
                           str(env / "data" / "x")] + logs, monkeypatch) == 2   # never into data/
    # a test list that is not the one subset.json pins
    d = json.loads(ref.splits_file.read_text())
    d["files"]["test"] = d["files"]["test"][1:]
    ref.splits_file.write_text(json.dumps(d))
    assert _run_main(cli, ["--use-run-config", "--checkpoint", str(ckpt), "--out-dir", str(env / "ev3")] + logs,
                     monkeypatch) == 2
    assert not (env / "ev3").exists()


# --------------------------------------------------------------------------- #
# Random Forest CLI                                                           #
# --------------------------------------------------------------------------- #

def test_rf_fit_archives_config_and_score_only_reproduces_its_eval(env, monkeypatch):
    from ml_lidar_lai.cli import baselines as cli
    ref = make_dataset(env / "data")
    cfgp = write_cfg(run_cfg(ref, env / "runs", name="rf"), env / "rf.yaml")
    logs = ["--log-dir", str(env / "logs")]
    assert _run_main(cli, ["--config", str(cfgp)] + logs, monkeypatch) == 0
    rf_dir = env / "runs" / "rf" / "random_forest"
    assert yaml.safe_load((rf_dir / "config_resolved.yaml").read_text())["dataset"]["subset"] == "tiny"
    model_sha = _sha(rf_dir / "model.joblib")
    assert _run_main(cli, ["--config", str(cfgp)] + logs, monkeypatch) == 2      # no refit over model.joblib
    assert _sha(rf_dir / "model.joblib") == model_sha
    assert _run_main(cli, ["--config", str(cfgp), "--score-only"] + logs, monkeypatch) == 2   # eval/ exists
    for nj in ("1", "2"):
        out = env / f"rf_score_{nj}"
        lg = env / f"logs_score_{nj}"
        assert _run_main(cli, ["--config", str(cfgp), "--score-only", "--out-dir", str(out), "--n-jobs", nj,
                               "--log-dir", str(lg)], monkeypatch) == 0
        assert f"(n_jobs={nj}, forests {nj}/{nj})" in (lg / "run.log").read_text()
        for f in ("metrics.json", "predictions_total.csv"):
            assert (out / f).read_bytes() == (rf_dir / "eval" / f).read_bytes(), (nj, f)
        a, b = np.load(out / "predictions_profile.npz"), np.load(rf_dir / "eval" / "predictions_profile.npz")
        assert sorted(a.files) == sorted(b.files) and all(np.array_equal(a[k], b[k]) for k in a.files)
    assert _run_main(cli, ["--config", str(cfgp), "--score-only", "--out-dir", str(env / "data" / "s")] + logs,
                     monkeypatch) == 2
    with pytest.raises(SystemExit):                                     # --model needs --score-only
        _run_main(cli, ["--config", str(cfgp), "--model", str(rf_dir / "model.joblib")] + logs, monkeypatch)
    # the test list must be the one subset.json pins (score-only and fit)
    d0 = ref.splits_file.read_text()
    d = json.loads(d0)
    d["files"]["test"] = list(reversed(d["files"]["test"]))
    ref.splits_file.write_text(json.dumps(d))
    assert _run_main(cli, ["--config", str(cfgp), "--score-only", "--out-dir", str(env / "rf_bad")] + logs,
                     monkeypatch) == 2
    assert _run_main(cli, ["--config", str(cfgp), "--out-dir", str(env / "rf_bad_fit")] + logs, monkeypatch) == 2
    assert not (env / "rf_bad").exists() and not (env / "rf_bad_fit").exists()
    ref.splits_file.write_text(d0)
    # --out-dir for a fit: a fresh folder, the run's own folder untouched
    assert _run_main(cli, ["--config", str(cfgp), "--out-dir", str(env / "refit"), "--n-jobs", "2"] + logs,
                     monkeypatch) == 0
    assert (env / "refit" / "eval" / "predictions_total.csv").read_bytes() == \
        (rf_dir / "eval" / "predictions_total.csv").read_bytes()          # n_jobs does not change a fit
    assert _sha(rf_dir / "model.joblib") == model_sha


# --------------------------------------------------------------------------- #
# logs                                                                        #
# --------------------------------------------------------------------------- #

def test_default_log_dir_is_outside_data(env, monkeypatch):
    from ml_lidar_lai.cli import _common
    assert _common.command_name("/x/bin/ml-lidar-lai-pack-zarr") == "pack-zarr"
    assert _common.command_name("/x/src/ml_lidar_lai/cli/ecosense_evaluate.py") == "ecosense-evaluate"
    assert _common.command_name("__main__.py") == "cli"
    assert _common.default_log_dir("/x/train.py") == _common.REPO / "logs" / "train"
    monkeypatch.setattr(_common, "REPO", env / "repo")
    args = type("A", (), {"log_dir": None, "cpu_limit": None, "config": None})()
    cfg = {"output_root": str(env / "data" / "v2_like"), "seed": 1}
    monkeypatch.setattr(sys, "argv", ["/x/bin/ml-lidar-lai-evaluate"])
    _common.bootstrap(args, cfg=cfg)
    import logging
    logging.getLogger("t").info("hello")
    assert (env / "repo" / "logs" / "evaluate" / "run.log").is_file()
    assert not (env / "data" / "v2_like").exists()                      # no log folder under <output_root>
