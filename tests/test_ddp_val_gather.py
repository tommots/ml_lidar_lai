"""DDP validation metrics cover the full validation set (training/train.py).

``evaluate_loader`` all-gathers the per-rank shards of the validation loader
(``DistributedSampler(shuffle=False, drop_last=False)``) and restores the dataset
order, dropping the sampler's padding. Tested with real 2- and 3-process gloo groups
on the CPU and the sampler's own index layout, including a set size that needs padding.
"""
from __future__ import annotations

import os
import socket

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import DistributedSampler


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank: int, world: int, n: int, port: int, out_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        from ml_lidar_lai.training.train import _gather_val_arrays
        full_total = np.arange(n, dtype=np.float32) * 1.5
        full_prof = np.stack([np.arange(n) + k for k in range(4)], axis=1).astype(np.float32)
        idx = list(DistributedSampler(range(n), num_replicas=world, rank=rank,
                                      shuffle=False, drop_last=False))
        got_total, got_prof = _gather_val_arrays([full_total[idx], full_prof[idx]], n)
        np.save(os.path.join(out_dir, f"total_{rank}.npy"), got_total)
        np.save(os.path.join(out_dir, f"prof_{rank}.npy"), got_prof)
    finally:
        dist.destroy_process_group()


def _run(world: int, n: int, tmp_path) -> None:
    mp.spawn(_worker, args=(world, n, _free_port(), str(tmp_path)), nprocs=world, join=True)
    full_total = np.arange(n, dtype=np.float32) * 1.5
    full_prof = np.stack([np.arange(n) + k for k in range(4)], axis=1).astype(np.float32)
    for r in range(world):
        assert np.array_equal(np.load(tmp_path / f"total_{r}.npy"), full_total)
        assert np.array_equal(np.load(tmp_path / f"prof_{r}.npy"), full_prof)


def test_gather_two_ranks_even(tmp_path):
    _run(2, 10, tmp_path)


def test_gather_two_ranks_padded(tmp_path):      # 7 samples: the sampler pads one duplicate
    _run(2, 7, tmp_path)


def test_gather_three_ranks_padded(tmp_path):    # 11 samples on 3 ranks: one padding sample
    _run(3, 11, tmp_path)


def test_no_ddp_is_identity():
    from ml_lidar_lai.training.train import _gather_val_arrays
    a, b = np.arange(5.0), np.ones((5, 3))
    out = _gather_val_arrays([a, b], 5)
    assert out[0] is a and out[1] is b


if __name__ == "__main__":
    import pathlib
    import tempfile
    for w, n in ((2, 10), (2, 7), (3, 11)):
        with tempfile.TemporaryDirectory() as d:
            _run(w, n, pathlib.Path(d))
    test_no_ddp_is_identity()
    print("ok")
