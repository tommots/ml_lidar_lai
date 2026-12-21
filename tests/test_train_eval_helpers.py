"""Helpers (no tests): tiny synthetic datasets in the layout for tests/test_train_eval*.py.

``make_dataset`` writes data/<version>/ with VERSION.json, a few sample NPZs per stand (samples/ and, for the train
stands, samples_rotated/), and subsets/<subset>/{splits.json, subset.json}: the files train, evaluate, the RF CLI
and pack-zarr read. Lists are code-point sorted version-relative entries (the layout's list rule).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import yaml

from ml_lidar_lai.data import layout as L
from ml_lidar_lai.data import specs as S

N_Z = 25
PACK = {"chunk_samples": 256, "chunk_points": 1000000,
        "codec": {"name": "blosc", "cname": "zstd", "clevel": 3, "shuffle": "shuffle"},
        "string_codec": {"name": "zstd", "level": 0},
        "n_z": N_Z, "max_height_m": 50, "prediction_size_z_m": 2}
STANDS = {"train": ["stand_a", "stand_b"], "val": ["stand_c"], "test": ["stand_d", "stand_e"]}


def write_sample(path: Path, *, stand: str, sample_id: str, rng: np.random.Generator, n: int | None = None) -> Path:
    """A sample NPZ with the fields LAISampleDataset, pack-zarr and the Random Forest read (real dtypes)."""
    n = int(rng.integers(300, 900)) if n is None else n
    top = float(rng.uniform(8.0, 40.0))
    xyz = np.column_stack([rng.uniform(0, 6, n), rng.uniform(0, 6, n), rng.uniform(1.0, top, n)]).astype(np.float32)
    prof = np.zeros(N_Z, dtype=np.float32)
    k = max(1, int(top // 2))
    prof[:k] = rng.uniform(0.0, 0.6, k).astype(np.float32)
    nz = np.flatnonzero(prof > 1e-9)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        points_xyz=xyz,
        context_origin_world=np.array([0.0, 0.0, 0.0], np.float32),
        context_size_m=np.array([6.0, 6.0, 50.0], np.float32),
        prediction_origin_world=np.array([2.0, 2.0, 0.0], np.float32),
        prediction_size_m=np.array([2.0, 2.0, 50.0], np.float32),
        profile_partial_lai=prof,
        total_lai=np.float32(prof.sum()),
        n_points=np.int64(n),
        canopy_top_bin=np.int64(nz.max() if nz.size else -1),
        max_height_m=np.int64(50),
        prediction_size_z_m=np.int64(2),
        points_n_returns=rng.integers(1, 4, n).astype(np.uint8),
        points_return_number=rng.integers(1, 3, n).astype(np.uint8),
        stand_id=np.array(stand),
        sample_id=np.array(sample_id),
        augmentation=np.array("none"),
    )
    return path


def make_dataset(root: Path, *, version: str = "v7", subset: str = "tiny", per_stand: int = 3,
                 lifecycle: str = "built", version_lifecycle: str = "built", seed: int = 0,
                 stands: dict | None = None) -> L.DatasetRef:
    stands = stands or STANDS
    ref = L.DatasetRef(version, subset, root)
    rng = np.random.default_rng(seed)
    files: dict[str, list[str]] = {}
    for split in L.SPLITS:
        rel = []
        for st in stands[split]:
            for i in range(per_stand):
                sid = f"{st}__c{i:03d}_000"
                e = f"samples/{st}/{sid}.npz"
                write_sample(ref.resolve(e), stand=st, sample_id=sid, rng=rng)
                rel.append(e)
                if split == "train":
                    e2 = f"samples_rotated/{st}/{sid}__rot090.npz"
                    write_sample(ref.resolve(e2), stand=st, sample_id=f"{sid}__rot090", rng=rng)
                    rel.append(e2)
        files[split] = L.code_point_sorted(rel)
    ref.subset_dir.mkdir(parents=True, exist_ok=True)
    splits = {"seed": 1337, "ratios": {"train": 0.6, "val": 0.2, "test": 0.2},
              "n_stands": sum(len(v) for v in stands.values()),
              "stands": {s: k for k, v in stands.items() for s in v}, "files": files}
    ref.splits_file.write_text(json.dumps(splits, indent=2) + "\n")
    spec = {"version": version, "subset": subset, "label": "tiny test subset", "lifecycle": lifecycle,
            "pack": PACK}
    spec_bytes = yaml.safe_dump(spec, sort_keys=False).encode()
    sj = {"version": version, "subset": subset, "spec_file": f"configs/datasets/{version}/{subset}.yaml",
          "spec_sha256": hashlib.sha256(spec_bytes).hexdigest(), "spec": spec,
          "lists": {L.SPLITS_FILE: S.list_facts(files)}}
    ref.subset_json.write_text(json.dumps(sj, indent=2) + "\n")
    from ml_lidar_lai.data.pack_zarr import running_versions
    vj = {"version": version, "spec_file": f"configs/datasets/{version}.yaml", "spec_sha256": "0" * 64,
          "contract_sha256": "1" * 64,
          "spec": {"version": version, "lifecycle": version_lifecycle, "contract": {"env": {"pins": running_versions()}}},
          "subsets": {subset: {"spec_sha256": sj["spec_sha256"], "lifecycle": lifecycle}}, "append_log": []}
    ref.version_json.write_text(json.dumps(vj, indent=2) + "\n")
    return ref


def run_cfg(ref: L.DatasetRef, runs: Path, *, name: str = "exp", storage: str = "zarr") -> dict:
    """A minimal training / evaluation / RF config naming the dataset (feature-MLP: fast on CPU)."""
    return {
        "seed": 1337,
        "dataset": {"version": ref.version, "subset": ref.subset, "root": str(ref.root)},
        "splits": {"output_file": "splits.json"},
        "samples": {"context_size_xy": 6, "prediction_size_xy": 2, "prediction_size_z": 2, "stride_xy": 2,
                    "max_height_m": 50},
        "experiment": {"name": name, "output_dir": str(runs)},
        "data": {"storage": storage, "n_points_per_sample": 256, "point_sampling": "random",
                 "prewarm": {"enabled": storage == "zarr", "splits": ["train", "val"], "threads": 2},
                 "features": {"use_xyz": True, "use_number_of_returns": True, "use_return_number": True,
                              "use_handcrafted": True},
                 "on_the_fly": {"random_yaw": True,
                                "random_thinning": {"enabled": True, "keep_fraction_range": [0.5, 1.0]},
                                "random_jitter": {"enabled": True, "sigma": 0.01}}},
        "model": {"name": "feature_mlp", "hidden": [16], "head_activation": "softplus",
                  "head": {"name": "mlp", "hidden": [16]}},
        "loss": {"kind": "huber", "huber_delta": 0.2, "weight_profile": 1.0, "weight_total": 1.0},
        "train": {"epochs": 1, "batch_size": 2, "num_workers": 0, "pin_memory": False,
                  "optimizer": {"name": "adamw", "lr": 1.0e-3, "weight_decay": 0.0},
                  "scheduler": {"name": "cosine", "warmup_epochs": 0, "min_lr_factor": 0.01},
                  "amp": False, "grad_clip": 1.0, "ema": {"enabled": False}, "sampling": {"kind": "uniform"}},
        "hardware": {"devices": [0], "cpu_limit": 2},
        "eval": {"batch_size": 4, "point_sampling": "random", "out_subdir": "eval", "plots": {}},
        "baselines": {"random_forest": {"enabled": True, "n_estimators": 5, "min_samples_leaf": 1, "n_jobs": 1}},
    }


def write_cfg(cfg: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def make_recorded_version(tmp: Path, *, version: str = "vt", subset: str = "tiny") -> tuple[L.DatasetRef, Path]:
    """``make_dataset`` plus what a built version holds for ml_lidar_lai.data.build: a valid version spec (contract of
    configs/datasets/v2.yaml, env pins = the running env) in a scratch specs root, checks/files.sha256,
    checks/records.sha256 and their integrity pins in VERSION.json. Returns (ref, specs_root)."""
    from ml_lidar_lai.data import build as B

    ref = make_dataset(tmp / "data", version=version, subset=subset)
    vd = ref.version_dir
    (vd / "checks").mkdir(parents=True, exist_ok=True)
    vr = B.version_records(vd)
    (vd / B.FILES_FILE).write_bytes(vr.files_bytes)
    vr = B.version_records(vd)
    (vd / B.RECORDS_FILE).write_bytes(vr.records_bytes)
    contract = yaml.safe_load((L.REPO / "configs" / "datasets" / "v2.yaml").read_text())["contract"]
    contract["env"]["pins"] = dict(B.running_env())
    spec = {"version": version, "label": "test version", "lifecycle": "built", "contract": contract,
            "kinds": ["samples", "samples_rotated", "samples_thinned"],
            "stands": {"file": "stands.csv", "n": 5, "sha256": "a" * 64},
            "integrity": B.integrity_pins(vr), "subsets": [subset]}
    S.validate_version(spec)
    specs = tmp / "specs"
    specs.mkdir(parents=True, exist_ok=True)
    data = S.dump_yaml(spec, header=f"Version spec {version} (test).").encode()
    (specs / f"{version}.yaml").write_bytes(data)
    sj = json.loads(ref.subset_json.read_text())
    vj = {"version": version, "spec_file": f"configs/datasets/{version}.yaml",
          "spec_sha256": hashlib.sha256(data).hexdigest(), "contract_sha256": S.contract_sha256(spec), "spec": spec,
          "subsets": {subset: {"spec_sha256": sj["spec_sha256"], "lifecycle": "built"}},
          "kinds": B.kinds_summary(vr.files_rows), "append_log": [{"event": "test fixture"}]}
    os.remove(ref.version_json)
    ref.version_json.write_bytes(B.json_bytes(vj))
    vr = B.version_records(vd)       # VERSION.json is in neither file; re-check nothing else moved
    assert vr.records_bytes == (vd / B.RECORDS_FILE).read_bytes()
    return ref, specs
