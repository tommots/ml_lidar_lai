"""End to end on CPU with a tiny scratch subset: pack -> train 1 epoch -> evaluate -> RF.

The subset is v2/foliage_max75_zshift in a tmp data root, so an archived-style config (legacy ``output_root``
data/v2_foliage_max75_zshift) resolves into it through the legacy name map: the archived and the dataset-named
config must give the same predictions from the same files in the same order.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("zarr")

from dl_lidar_lai.data import layout as L  # noqa: E402
from dl_lidar_lai.data.pack_zarr import pack_subset  # noqa: E402
from test_train_eval_helpers import make_dataset, run_cfg, write_cfg  # noqa: E402

P_SSD = L.LEGACY_DATA_PREFIXES[0]   # the data root the archived run configs record


def _main(module, argv, monkeypatch) -> int:
    monkeypatch.setattr(sys, "argv", [module.__file__] + argv)
    return module.main()


def test_npz_and_zarr_loaders_give_identical_samples_for_the_subset_lists(tmp_path, monkeypatch):
    """NPZ storage stays equivalent to zarr: same list order, same per-index RNG (on-the-fly aug on)."""
    from dl_lidar_lai.data.dataset import FeatureConfig, LAISampleDataset, OnTheFlyAug
    from dl_lidar_lai.data.zarr_dataset import LAISampleZarrDataset
    from dl_lidar_lai.training.inputs import load_run_lists, zarr_store_path

    monkeypatch.setenv(L.DATA_ROOT_ENV, str(tmp_path / "data"))
    ref = make_dataset(tmp_path / "data")
    pack_subset(ref, lock_held=True)
    cfg = run_cfg(ref, tmp_path / "runs")
    lists = load_run_lists(cfg)
    feat = FeatureConfig(use_number_of_returns=True, use_return_number=True, use_handcrafted=True)
    aug = OnTheFlyAug(random_yaw=True, thinning_enabled=True, thinning_keep_range=(0.5, 1.0),
                      jitter_enabled=True, jitter_sigma=0.01)
    for split in L.SPLITS:
        a = LAISampleDataset(lists.files(split), n_points_per_sample=256, features=feat, aug=aug, seed=1337)
        b = LAISampleZarrDataset(zarr_store_path(cfg, lists, split), n_points_per_sample=256, features=feat, aug=aug,
                                 seed=1337)
        assert len(a) == len(b) == len(lists.files(split))
        for i in range(len(a)):
            x, y = a[i], b[i]
            assert x["sample_id"] == y["sample_id"] == Path(lists.files(split)[i]).stem
            for k in ("xyz", "feats", "mask", "hand_feats", "profile", "total"):
                assert torch.equal(x[k], y[k]), (split, i, k)


def test_end_to_end_pack_train_evaluate_rf_on_cpu(tmp_path, monkeypatch):
    from dl_lidar_lai.cli import baselines as rf_cli
    from dl_lidar_lai.cli import evaluate as ev_cli
    from dl_lidar_lai.cli import pack_zarr as pack_cli
    from dl_lidar_lai.cli import train as train_cli
    import dl_lidar_lai.utils.manifest as M

    monkeypatch.setenv(L.DATA_ROOT_ENV, str(tmp_path / "data"))
    monkeypatch.setattr(M, "git_info", lambda repo: {"available": False, "repo": str(repo)})
    logs = ["--log-dir", str(tmp_path / "logs")]
    ref = make_dataset(tmp_path / "data", version="v2", subset="foliage_max75_zshift", per_stand=4)

    # 1. pack: the subset folder (as dl-lidar-lai-subset build --pack does, holding the version lock) ...
    done = pack_subset(ref, lock_held=True, workers=2)
    assert sorted(done) == ["test", "train", "val"]
    # ... and a verification copy through the CLI: the same bytes
    cfg = run_cfg(ref, tmp_path / "runs", name="v2_foliage_max75_zshift_e2e")
    cfgp = write_cfg(cfg, tmp_path / "train.yaml")
    assert _main(pack_cli, ["--config", str(cfgp), "--out", str(tmp_path / "verify")] + logs, monkeypatch) == 0
    for split in L.SPLITS:
        a = json.loads(ref.store_info(split).read_text())
        b = json.loads((tmp_path / "verify" / split / "store_info.json").read_text())
        assert a == b

    # 2. train one epoch from the zarr stores
    assert _main(train_cli, ["--config", str(cfgp)] + logs, monkeypatch) == 0
    run = tmp_path / "runs" / "v2_foliage_max75_zshift_e2e"
    for f in ("best.pt", "last.pt", "config_resolved.yaml", "history.json", "run_manifest.json"):
        assert (run / f).is_file(), f
    man = json.loads((run / "run_manifest.json").read_text())
    assert man["data"]["zarr"]["stores"]["train"]["path"] == str(ref.zarr_store("train"))
    assert man["data"]["dataset"]["stores"]["val"]["list_sha256"] == \
        json.loads(ref.subset_json.read_text())["lists"]["splits.json"]["val"]["sha256"]

    # 3. evaluate with the run's config (dataset: {version, subset})
    assert _main(ev_cli, ["--use-run-config", "--checkpoint", str(run / "best.pt")] + logs, monkeypatch) == 0
    pred_new = (run / "eval" / "predictions_total.csv").read_text().splitlines()
    test_rel = json.loads(ref.splits_file.read_text())["files"]["test"]
    assert [r.split(",")[1] for r in pred_new[1:]] == [Path(e).stem for e in test_rel]   # list order

    # 3b. the same checkpoint under an archived-style config (legacy output_root): the legacy map gives the same
    #     files in the same order, so the predictions are identical
    old = tmp_path / "runs" / "archived_like"
    old.mkdir()
    shutil.copy2(run / "best.pt", old / "best.pt")
    arch = yaml.safe_load((run / "config_resolved.yaml").read_text())
    arch.pop("dataset")
    arch["output_root"] = f"{P_SSD}/v2_foliage_max75_zshift"
    arch["samples"]["output_subdir"] = "samples"
    arch["experiment"]["name"] = "archived_like"
    (old / "config_resolved.yaml").write_text(yaml.safe_dump(arch, sort_keys=False))
    assert _main(ev_cli, ["--use-run-config", "--checkpoint", str(old / "best.pt"), "--out-dir",
                          str(tmp_path / "eval_archived")] + logs, monkeypatch) == 0
    assert (tmp_path / "eval_archived" / "predictions_total.csv").read_text().splitlines() == pred_new
    a = np.load(run / "eval" / "predictions_profile.npz")
    b = np.load(tmp_path / "eval_archived" / "predictions_profile.npz")
    assert all(np.array_equal(a[k], b[k]) for k in a.files)
    m1 = json.loads((run / "eval" / "metrics.json").read_text())
    m2 = json.loads((tmp_path / "eval_archived" / "metrics.json").read_text())
    assert m1 == m2 and m1["n_test_files"] == len(test_rel)

    # 4. Random Forest: fit (archives its config), then score-only into another folder: the same evaluation
    assert _main(rf_cli, ["--config", str(cfgp)] + logs, monkeypatch) == 0
    rf_dir = tmp_path / "runs" / "v2_foliage_max75_zshift_e2e" / "random_forest"
    assert (rf_dir / "config_resolved.yaml").is_file() and (rf_dir / "model.joblib").is_file()
    assert _main(rf_cli, ["--config", str(cfgp), "--score-only", "--n-jobs", "1",
                          "--out-dir", str(tmp_path / "rf_score")] + logs, monkeypatch) == 0
    for f in ("metrics.json", "predictions_total.csv"):
        assert (tmp_path / "rf_score" / f).read_bytes() == (rf_dir / "eval" / f).read_bytes(), f
    # the archived-style config scores the same test list too (the archived forests have no config of their own)
    arch_rf = write_cfg(dict(arch, baselines=cfg["baselines"]), tmp_path / "rf_archived.yaml")
    assert _main(rf_cli, ["--config", str(arch_rf), "--score-only", "--model", str(rf_dir / "model.joblib"),
                          "--out-dir", str(tmp_path / "rf_score_archived")] + logs, monkeypatch) == 0
    assert (tmp_path / "rf_score_archived" / "predictions_total.csv").read_bytes() == \
        (rf_dir / "eval" / "predictions_total.csv").read_bytes()
    # nothing was written into the data root apart from the packed stores
    written = sorted(str(p.relative_to(ref.subset_dir)) for p in ref.subset_dir.rglob("*")
                     if p.is_file() and "store.zarr" not in p.parts)
    assert written == ["splits.json", "subset.json"] + [f"zarr/{s}/store_info.json" for s in ("test", "train", "val")]
