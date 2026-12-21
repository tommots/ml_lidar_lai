"""Training loop with checkpoints, resume, AMP, and optional DDP.

Multi-GPU is run via PyTorch DistributedDataParallel (DDP). Launch with::

    CUDA_VISIBLE_DEVICES=0,1 \\
        torchrun --standalone --nproc_per_node=2 \\
            -m dl_lidar_lai.cli.train --config configs/train.yaml

``CUDA_VISIBLE_DEVICES`` selects the physical GPUs to expose (it must list
exactly ``nproc_per_node`` ids); torchrun assigns them to ranks. The
``hardware.devices`` config field is consulted only on the single-GPU
path and is ignored under torchrun. DataParallel is not supported.
"""
from __future__ import annotations

import json
import logging
import math
import os
import time
from copy import deepcopy
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR
from torch.utils.data import DataLoader, DistributedSampler, WeightedRandomSampler
from tqdm import tqdm

from ..data.dataset import FeatureConfig, LAISampleDataset, OnTheFlyAug, _collate, make_loader
from ..data.zarr_dataset import LAISampleZarrDataset, zarr_loader_worker_init, prewarm_zarr_store
from ..models import build_model, forward_model
from ..models.column_cap import column_cap_from_model_cfg, top_bin_min_returns_from_model_cfg
from ..models.column_cap import describe as describe_column_cap
from ..utils.config import dump_yaml
from ..utils.logging_utils import get_logger
from ..utils.manifest import update_run_manifest, write_run_manifest
from ..utils.resources import system_load_summary
from ..utils.seed import seed_all
from .inputs import (InputError, check_pinned, check_store_info, load_run_lists, provenance,
                     zarr_store_path)
from .losses import loss_from_config
from .metrics import regression_summary

_log = get_logger(__name__)


# --------------------------------------------------------------------------- #
# DDP helpers                                                                 #
# --------------------------------------------------------------------------- #

def _ddp_is_active() -> bool:
    return "RANK" in os.environ and "WORLD_SIZE" in os.environ


def _ddp_setup(cfg: dict | None = None) -> tuple[int, int, int]:
    """Init DDP from torchrun-provided env vars. Returns (rank, world, local_rank)."""
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    if not dist.is_available():
        raise RuntimeError("torch.distributed is not available")
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        backend = "nccl"
        # GPU-to-GPU P2P over PCIe is broken on this host (NCCL collectives
        # hang forever on the first all-reduce/barrier). Disabling P2P routes
        # transfers through host/shared memory, which is reliable and—on a
        # PCIe-only box with no NVLink—costs negligible bandwidth. Set as a
        # default only; an explicit NCCL_P2P_DISABLE in the env still wins.
        os.environ.setdefault("NCCL_P2P_DISABLE", "1")
    else:
        backend = "gloo"
    if not dist.is_initialized():
        # Bind this rank to its device so NCCL eagerly initializes the
        # communicator on the correct GPU. Without device_id, collectives
        # like barrier() must guess a device per rank ("devices used by this
        # process are currently unknown"), which can hang the rendezvous.
        # The default process-group timeout (10 min) is too short for cold-cache
        # Zarr prewarm on large stores; keep it configurable from config/env.
        ddp_timeout_min = 60.0
        if cfg is not None:
            ddp_cfg = cfg.get("hardware", {}) or {}
            ddp_timeout_min = float(ddp_cfg.get("ddp_timeout_minutes", ddp_timeout_min))
        ddp_timeout_min = float(os.environ.get("DLAI_DDP_TIMEOUT_MINUTES", ddp_timeout_min))
        init_kwargs: dict = {"backend": backend, "init_method": "env://"}
        init_kwargs["timeout"] = timedelta(minutes=max(1.0, ddp_timeout_min))
        if backend == "nccl":
            init_kwargs["device_id"] = torch.device(f"cuda:{local_rank}")
        dist.init_process_group(**init_kwargs)
    return rank, world, local_rank


def _ddp_cleanup() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def _is_main(rank: int) -> bool:
    return rank == 0


def _save_checkpoint(payload: dict, path: Path) -> None:
    """``torch.save`` into ``<path>.tmp``, then rename into place.

    A trainer stopped during the save (Ctrl-C / SIGTERM of a driver, OOM) leaves the
    previous complete checkpoint (or none) instead of a truncated one, so a later
    ``--resume`` from last.pt never fails on a half-written file.
    """
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _write_json_atomic(obj, path: Path) -> None:
    """Write ``obj`` as indented JSON into ``<path>.tmp``, then rename into place.

    As for the checkpoints, a trainer stopped during the write leaves the previous complete file.
    """
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


@dataclass
class TrainState:
    epoch: int = 0
    step: int = 0
    best_val: float = float("inf")
    # 1-based epoch that wrote best.pt and its validation metrics; 0 / None =
    # unknown (a checkpoint without these fields). A resume takes best_val,
    # best_epoch and best_val_metrics from the record of the run folder's
    # best.pt (``_reconcile_best``), so they describe the weights best.pt holds.
    best_epoch: int = 0
    best_val_metrics: Optional[dict] = None


def _best_record(path: Path) -> dict | None:
    """``best_val``, ``best_epoch`` and ``best_val_metrics`` as best.pt records them for its own weights.

    best.pt is written only for an improving epoch, so the epoch of its state is its best epoch. A state without
    ``best_epoch`` holds in ``best_val`` the best value from before that epoch, not the value of its own weights;
    its record then gives the epoch only (``best_val`` and ``best_val_metrics`` None). Returns None without a
    best.pt; an unreadable file raises.
    """
    if not path.is_file():
        return None
    st = torch.load(path, map_location="cpu", weights_only=True)["state"]
    if not st.get("best_epoch"):
        return {"best_val": None, "best_epoch": int(st["epoch"]), "best_val_metrics": None}
    return {"best_val": float(st["best_val"]),
            "best_epoch": int(st["best_epoch"]),
            "best_val_metrics": st.get("best_val_metrics")}


def _reconcile_best(state: TrainState, best_path: Path, *, log: bool = True) -> TrainState:
    """The resumed ``state`` with best_val / best_epoch / best_val_metrics taken from best.pt's own record.

    last.pt and best.pt are separate files, so a trainer stopped between their writes can leave a last.pt whose
    best epoch is not the one best.pt holds; best.pt's record is kept. A best.pt whose record gives the epoch only
    (``_best_record``) sets the best epoch, and the validation MAE and metrics stay the checkpoint's. Without a
    readable best.pt the best epoch is chosen again from the resumed epochs, so the first of them writes best.pt.
    """
    unreadable = None
    try:
        rec = _best_record(best_path)
    except Exception as exc:  # noqa: BLE001 - an unreadable best.pt is replaced by the next improving epoch
        rec, unreadable = None, exc
    if rec is not None and rec["best_val"] is None:
        rec = dict(rec, best_val=state.best_val, best_val_metrics=state.best_val_metrics)
    if rec is None:
        if log and (unreadable is not None or state.best_epoch > 0 or math.isfinite(state.best_val)):
            why = ("missing" if unreadable is None else
                   f"unreadable ({type(unreadable).__name__}: {(str(unreadable).splitlines() or [''])[0][:160]})")
            _log.warning("resume: %s is %s; the best epoch is chosen again from the resumed epochs", best_path, why)
        rec = {"best_val": float("inf"), "best_epoch": 0, "best_val_metrics": None}
    elif log and (not math.isclose(rec["best_val"], state.best_val, rel_tol=1e-6)
                  or (state.best_epoch > 0 and state.best_epoch != rec["best_epoch"])):
        _log.warning("resume: the checkpoint records best epoch %d (val MAE %.4f), %s holds epoch %d "
                     "(val MAE %.4f); the resumed run continues from best.pt's record",
                     state.best_epoch, state.best_val, best_path, rec["best_epoch"], rec["best_val"])
    state.best_val = rec["best_val"]
    state.best_epoch = rec["best_epoch"]
    state.best_val_metrics = rec["best_val_metrics"]
    return state


def _resume_history(ckpt: dict, ckpt_path: Path, exp_dir: Path) -> list[dict]:
    """The history entries up to the checkpoint's epoch, which the resumed run extends.

    A checkpoint carries its history list. For a checkpoint without one, the history.json next to it (else the
    one in the run folder) is read and cut to the checkpoint's epoch, since history.json can hold an epoch that
    the checkpoint does not. A missing or unreadable file starts an empty history, with a warning.
    """
    epoch = int(ckpt["state"]["epoch"])

    def _upto(entries: list) -> list[dict]:
        return [e for e in entries
                if isinstance(e, dict) and isinstance(e.get("epoch"), int) and e["epoch"] <= epoch]

    if isinstance(ckpt.get("history"), list):
        return _upto(ckpt["history"])
    path = next((p for p in (Path(ckpt_path).parent / "history.json", Path(exp_dir) / "history.json")
                 if p.is_file()), None)
    if path is None:
        _log.warning("resume: the checkpoint holds no history and no history.json lies next to it or in %s; "
                     "history.json starts at epoch %d", exp_dir, epoch + 1)
        return []
    try:
        entries = json.loads(path.read_text())
        if not isinstance(entries, list):
            raise ValueError(f"a {type(entries).__name__}, not a list of epochs")
    except (OSError, ValueError) as exc:
        _log.warning("resume: cannot read %s (%s); history.json starts at epoch %d", path, exc, epoch + 1)
        return []
    kept = _upto(entries)
    if len(kept) < len(entries):
        _log.info("resume: %d entries of %s after epoch %d are left out", len(entries) - len(kept), path, epoch)
    return kept


# --------------------------------------------------------------------------- #
# EMA shadow weights                                                          #
# --------------------------------------------------------------------------- #

class _EMA:
    """Exponential-moving-average copy of a model's parameters.

    Updated on the rank-local replica after each optimizer step. Because every
    rank holds an identical copy of the (DDP-synced) parameters, the EMA copies
    stay numerically identical across ranks without explicit broadcasting.
    Buffers (e.g. BatchNorm running stats) are copied verbatim from the live
    model at update time.
    """

    def __init__(self, model: nn.Module, decay: float):
        self.decay = float(decay)
        base = model.module if isinstance(model, DDP) else model
        self.shadow = deepcopy(base).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        base = model.module if isinstance(model, DDP) else model
        d = self.decay
        for sp, p in zip(self.shadow.parameters(), base.parameters()):
            sp.mul_(d).add_(p.detach(), alpha=1.0 - d)
        # Buffers (BN running stats etc.) are not averaged — copy verbatim.
        for sb, b in zip(self.shadow.buffers(), base.buffers()):
            sb.copy_(b)

    def state_dict(self) -> dict:
        return {"decay": self.decay, "shadow": self.shadow.state_dict()}

    def load_state_dict(self, sd: dict) -> None:
        self.decay = float(sd.get("decay", self.decay))
        self.shadow.load_state_dict(sd["shadow"], strict=True)


SAMPLING_KINDS: tuple[str, ...] = ("uniform", "inverse_freq")


def _sampling_decision(train_cfg: dict, world: int) -> tuple[str, dict]:
    """The training sampler that runs for ``train.sampling`` and its record for the run manifest.

    Returns ``(kind, info)``, ``kind`` being the sampler built: 'uniform' or 'inverse_freq'. The weighted sampler
    (``inverse_freq``) exists on the single-GPU path only. Under DDP (``world > 1``) the training loader draws
    uniformly with a ``DistributedSampler``, and ``info`` records kind 'uniform', the configured block
    (``configured``) and the ``reason``. An unknown kind raises ValueError on both paths.
    """
    block = dict(train_cfg.get("sampling") or {})
    kind = str(block.get("kind", "uniform")).lower()
    if kind not in SAMPLING_KINDS:
        raise ValueError(f"unknown train.sampling.kind={kind!r} (one of: {', '.join(SAMPLING_KINDS)})")
    if kind == "uniform":
        return "uniform", {"kind": "uniform"}
    if world > 1:
        return "uniform", {
            "kind": "uniform",
            "configured": block,
            "reason": (f"train.sampling.kind {kind!r} is not available under DDP (world size {world}); "
                       f"falling back to uniform DistributedSampler"),
        }
    return kind, {"kind": kind}


def _build_loaders(cfg: dict, splits: dict, n_z: int,
                   *, rank: int = 0, world: int = 1,
                   sampling_info_out: dict | None = None,
                   zarr_stores: dict | None = None):
    """Training and validation loaders. ``sampling_info_out`` receives the record of the training sampler that
    runs (``_sampling_decision``; for ``inverse_freq`` also its buckets, counts and weight parameters)."""
    data_cfg = cfg["data"]
    train_cfg = cfg["train"]
    sampling_kind, sampling_info = _sampling_decision(train_cfg, world)
    if sampling_info_out is not None:
        sampling_info_out.update(sampling_info)
    # Auto-enable the hand-crafted feature vector when the configured model
    # consumes it (feature_mlp or PointNet++ fuse_handcrafted), so a config
    # only sets the model knob. An explicit data.features.use_handcrafted:true
    # also turns it on.
    from ..models import model_needs_hand_feats
    use_handcrafted = (
        bool(data_cfg["features"].get("use_handcrafted", False))
        or model_needs_hand_feats(cfg["model"])
    )
    feat = FeatureConfig(
        use_xyz=bool(data_cfg["features"]["use_xyz"]),
        use_number_of_returns=bool(data_cfg["features"].get("use_number_of_returns", False)),
        use_return_number=bool(data_cfg["features"].get("use_return_number", False)),
        use_handcrafted=use_handcrafted,
        handcrafted_use_n_returns=bool(
            data_cfg["features"].get("handcrafted_use_n_returns", True)),
        # LAI cap: the loaders return 'top_bin' only when model.column_cap is on.
        top_bin_min_returns=top_bin_min_returns_from_model_cfg(cfg["model"]),
    )
    onthefly = data_cfg.get("on_the_fly", {})
    aug = OnTheFlyAug(
        random_yaw=bool(onthefly.get("random_yaw", False)),
        thinning_enabled=bool(onthefly.get("random_thinning", {}).get("enabled", False)),
        thinning_keep_range=tuple(onthefly.get("random_thinning", {}).get("keep_fraction_range", (0.5, 1.0))),
        jitter_enabled=bool(onthefly.get("random_jitter", {}).get("enabled", False)),
        jitter_sigma=float(onthefly.get("random_jitter", {}).get("sigma", 0.01)),
    )
    aug_eval = OnTheFlyAug()  # no augmentation at eval time

    n_workers = int(train_cfg["num_workers"])
    if world > 1:
        # Split workers across ranks so we never exceed cpu_limit globally.
        n_workers = max(1, n_workers // world)
    prefetch = data_cfg.get("prefetch_factor", None)
    prefetch_kw: dict = {}
    if n_workers > 0 and prefetch is not None and int(prefetch) > 0:
        prefetch_kw["prefetch_factor"] = int(prefetch)

    storage = str(data_cfg.get("storage", "npz")).lower()
    # Zarr-backed loaders run in 'forkserver' workers by default.
    #   - 'fork'        inherits the parent's blosc/numcodecs threadpool,
    #                   which under Zarr 3 + DDP intermittently aborts the
    #                   worker (SIGABRT, "terminate called ...") on shutdown.
    #   - 'spawn'       safe but pays a 30-40 s per-worker bootstrap that
    #                   desynchronizes ranks under DDP.
    #   - 'forkserver'  the parent's threadpools are *not* inherited (the
    #                   forkserver is a clean Python interpreter) yet new
    #                   workers come up in <1 s after the first one warms
    #                   the template. Best of both worlds for our setup.
    # Worker init pins blosc to 1 thread per worker to avoid CPU oversub.
    # Override with DLAI_LOADER_MP_CONTEXT={fork,spawn,forkserver}.
    if storage == "zarr" and n_workers > 0:
        import multiprocessing as _mp
        ctx_name = os.environ.get("DLAI_LOADER_MP_CONTEXT", "forkserver")
        prefetch_kw["multiprocessing_context"] = _mp.get_context(ctx_name)
        prefetch_kw["worker_init_fn"] = zarr_loader_worker_init
    if storage not in ("npz", "zarr"):
        raise ValueError(f"data.storage must be 'npz' or 'zarr', got {storage!r}")

    # Locate packed zarr stores: the subset's zarr/<split>/store.zarr through the dataset resolver
    # (training.inputs.zarr_store_path; train() passes them in, already checked against store_info.json).
    if storage == "zarr":
        if zarr_stores is None:
            zarr_root = (
                Path(cfg["output_root"])
                / cfg["samples"]["output_subdir"]
                / "zarr"
            )
            zarr_stores = {s: zarr_root / s / "store.zarr" for s in ("train", "val", "test")}
        zarr_stores = {k: Path(v) for k, v in zarr_stores.items()}
        missing = [s for s in ("train", "val") if not zarr_stores[s].exists()]
        if missing:
            raise FileNotFoundError(
                f"data.storage='zarr' but missing packed stores for split(s) {missing}: "
                f"{[str(zarr_stores[s]) for s in missing]}. Pack the subset first "
                f"(dl-lidar-lai-subset build --pack)."
            )
        _log.info("data.storage=zarr: reading from %s", {k: str(v) for k, v in zarr_stores.items()})
    else:
        zarr_stores = {}

    def _make_dataset(split_name: str, point_sampling: str, aug_obj: OnTheFlyAug):
        if storage == "zarr":
            return LAISampleZarrDataset(
                zarr_stores[split_name],
                n_points_per_sample=int(data_cfg["n_points_per_sample"]),
                point_sampling=point_sampling,
                features=feat, aug=aug_obj, seed=int(cfg.get("seed", 1337)),
            )
        return LAISampleDataset(
            splits["files"][split_name],
            n_points_per_sample=int(data_cfg["n_points_per_sample"]),
            point_sampling=point_sampling,
            features=feat, aug=aug_obj, seed=int(cfg.get("seed", 1337)),
        )

    if world > 1:
        ds_train = _make_dataset("train", str(data_cfg["point_sampling"]), aug)
        ds_val = _make_dataset("val", str(cfg["eval"]["point_sampling"]), aug_eval)
        sampler_t = DistributedSampler(ds_train, num_replicas=world, rank=rank, shuffle=True,
                                        seed=int(cfg.get("seed", 1337)), drop_last=True)
        sampler_v = DistributedSampler(ds_val, num_replicas=world, rank=rank, shuffle=False,
                                        drop_last=False)
        if "configured" in sampling_info and rank == 0:
            _log.warning("%s (recorded as kind 'uniform' in the run manifest)", sampling_info["reason"])
        train_loader = DataLoader(
            ds_train, batch_size=int(train_cfg["batch_size"]), sampler=sampler_t,
            num_workers=n_workers, pin_memory=bool(train_cfg.get("pin_memory", True)),
            persistent_workers=n_workers > 0, drop_last=True, collate_fn=_collate,
            **prefetch_kw,
        )
        val_loader = DataLoader(
            ds_val, batch_size=int(cfg["eval"]["batch_size"]), sampler=sampler_v,
            num_workers=n_workers, pin_memory=bool(train_cfg.get("pin_memory", True)),
            persistent_workers=n_workers > 0, drop_last=False, collate_fn=_collate,
            **prefetch_kw,
        )
        train_loader.sampler_obj = sampler_t  # type: ignore[attr-defined]
        return train_loader, val_loader

    # ---- single-GPU path ----------------------------------------------------
    sampling_cfg = (train_cfg.get("sampling") or {})

    def _maybe_weighted_sampler(ds):
        if sampling_kind == "uniform":
            return None, None
        sampler, info = _build_inverse_freq_sampler(
            ds, sampling_cfg=sampling_cfg, seed=int(cfg.get("seed", 1337)),
        )
        _log.info(
            "train sampler=inverse_freq | bins=%s | counts=%s | "
            "power=%.2f, min_w=%.3f, max_w=%.3f | %d draws/epoch",
            info["bins"], [int(c) for c in info["counts"]],
            info["power"], info["min_weight"], info["max_weight"],
            info["n_total_per_epoch"],
        )
        if sampling_info_out is not None:
            sampling_info_out.update({"kind": "inverse_freq", **info})
        return sampler, info

    if storage == "zarr":
        ds_train = _make_dataset("train", str(data_cfg["point_sampling"]), aug)
        ds_val = _make_dataset("val", str(cfg["eval"]["point_sampling"]), aug_eval)
        sampler_t, _ = _maybe_weighted_sampler(ds_train)
        train_loader = DataLoader(
            ds_train, batch_size=int(train_cfg["batch_size"]),
            shuffle=(sampler_t is None), sampler=sampler_t,
            num_workers=n_workers, pin_memory=bool(train_cfg.get("pin_memory", True)),
            persistent_workers=n_workers > 0, drop_last=True, collate_fn=_collate,
            **prefetch_kw,
        )
        val_loader = DataLoader(
            ds_val, batch_size=int(cfg["eval"]["batch_size"]), shuffle=False,
            num_workers=n_workers, pin_memory=bool(train_cfg.get("pin_memory", True)),
            persistent_workers=n_workers > 0, drop_last=False, collate_fn=_collate,
            **prefetch_kw,
        )
        return train_loader, val_loader

    # NPZ path
    if sampling_kind == "uniform":
        train_loader = make_loader(
            splits["files"]["train"],
            batch_size=int(train_cfg["batch_size"]),
            num_workers=n_workers,
            shuffle=True,
            pin_memory=bool(train_cfg.get("pin_memory", True)),
            n_points_per_sample=int(data_cfg["n_points_per_sample"]),
            point_sampling=str(data_cfg["point_sampling"]),
            features=feat, aug=aug, seed=int(cfg.get("seed", 1337)),
            prefetch_factor=prefetch_kw.get("prefetch_factor"),
        )
    else:
        # Build the dataset explicitly so we can read all GT totals once and
        # attach a WeightedRandomSampler. We bypass make_loader because it
        # always sets shuffle=True for training.
        ds_train = LAISampleDataset(
            splits["files"]["train"],
            n_points_per_sample=int(data_cfg["n_points_per_sample"]),
            point_sampling=str(data_cfg["point_sampling"]),
            features=feat, aug=aug, seed=int(cfg.get("seed", 1337)),
        )
        sampler_t, _ = _maybe_weighted_sampler(ds_train)
        train_loader = DataLoader(
            ds_train, batch_size=int(train_cfg["batch_size"]),
            shuffle=(sampler_t is None), sampler=sampler_t,
            num_workers=n_workers, pin_memory=bool(train_cfg.get("pin_memory", True)),
            persistent_workers=n_workers > 0, drop_last=True, collate_fn=_collate,
            **prefetch_kw,
        )
    val_loader = make_loader(
        splits["files"]["val"],
        batch_size=int(cfg["eval"]["batch_size"]),
        num_workers=n_workers,
        shuffle=False,
        pin_memory=bool(train_cfg.get("pin_memory", True)),
        n_points_per_sample=int(data_cfg["n_points_per_sample"]),
        point_sampling=str(cfg["eval"]["point_sampling"]),
        features=feat, aug=aug_eval, seed=int(cfg.get("seed", 1337)),
        prefetch_factor=prefetch_kw.get("prefetch_factor"),
    )
    return train_loader, val_loader


def _build_inverse_freq_sampler(ds, *, sampling_cfg: dict, seed: int,
                                rank: int = 0, world: int = 1):
    """Build a ``WeightedRandomSampler`` that oversamples rare LAI buckets.

    The training samples form a long-tailed distribution in total LAI; under
    uniform sampling the loader sees the low-LAI mode more often than the
    dense-canopy tail. This sampler gives each training sample the weight
    (1 / population of its LAI bucket) ** ``power`` (1.0 = full balance,
    0.5 = inverse square root, 0.0 = equal weights), normalized to a mean of 1.
    Empty buckets are skipped. The weights are clamped to
    [``min_weight``, ``max_weight``]: the lower bound keeps the most populated
    bucket from being starved, the upper bound keeps a handful of rare samples
    from dominating every batch.

    ``WeightedRandomSampler`` is not DDP-aware, so only the single-GPU path
    builds it (``_sampling_decision``); under DDP the training loader samples
    uniformly with a ``DistributedSampler``.
    """
    bins = list(sampling_cfg.get("bins") or [0.0, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, float("inf")])
    power = float(sampling_cfg.get("power", 1.0))
    min_weight = float(sampling_cfg.get("min_weight", 0.1))
    max_weight = float(sampling_cfg.get("max_weight", 50.0))
    num_samples = sampling_cfg.get("num_samples_per_epoch")

    totals = ds.get_all_totals()  # (N,) float32
    edges = np.asarray(bins, dtype=np.float64)
    # `np.digitize` with right=False puts x into bin i where edges[i-1] <= x < edges[i].
    bucket = np.clip(np.digitize(totals, edges[1:-1], right=False), 0, len(edges) - 2)
    counts = np.bincount(bucket, minlength=len(edges) - 1).astype(np.float64)
    # Weight per bucket = (1 / count)^power; empty buckets get 0 (no samples).
    with np.errstate(divide="ignore", invalid="ignore"):
        bucket_w = np.where(counts > 0, np.power(counts, -power), 0.0)
    # Normalize so that mean per-sample weight is ~1, then clamp.
    sample_w = bucket_w[bucket]
    sample_w = sample_w / max(sample_w.mean(), 1e-12)
    sample_w = np.clip(sample_w, min_weight, max_weight).astype(np.float64)

    n_total = int(num_samples) if num_samples else len(ds)
    g = torch.Generator()
    g.manual_seed(int(seed) + rank)
    return (
        WeightedRandomSampler(weights=torch.from_numpy(sample_w),
                              num_samples=n_total, replacement=True,
                              generator=g),
        {"bins": bins, "counts": counts.tolist(),
         "power": power, "min_weight": min_weight,
         "max_weight": max_weight, "n_total_per_epoch": n_total},
    )


def _make_scheduler(optimizer, cfg, steps_per_epoch: int, total_epochs: int):
    sch_cfg = cfg["train"]["scheduler"]
    name = sch_cfg.get("name", "cosine")
    warmup = int(sch_cfg.get("warmup_epochs", 0))
    min_factor = float(sch_cfg.get("min_lr_factor", 0.01))

    if name == "cosine":
        def fn(step: int) -> float:
            epoch = step / max(1, steps_per_epoch)
            if epoch < warmup:
                return epoch / max(1.0, warmup)
            progress = (epoch - warmup) / max(1.0, total_epochs - warmup)
            cos = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))
            return min_factor + (1.0 - min_factor) * cos
        return LambdaLR(optimizer, fn)
    if name == "constant":
        return LambdaLR(optimizer, lambda _s: 1.0)
    raise ValueError(f"unknown scheduler {name!r}")


def _resolve_n_z(cfg: dict) -> int:
    """Number of vertical bins per sample.

    Tall-column regime: n_z = max_height_m // prediction_size_z.
    """
    from ..utils.config import resolve_n_z
    return resolve_n_z(cfg)


RESOLVED_CONFIG = "config_resolved.yaml"


def _check_resolved_config(exp_dir: Path, cfg: dict, *, resume: bool, overwrite: bool) -> bool:
    """Refuse to replace a differing runs/<exp>/config_resolved.yaml unless resuming or ``overwrite``.

    Returns True when an existing file differs (the caller keeps it as ``config_resolved.yaml.replaced-<utc>``).
    The comparison is on the parsed YAML, so a re-run of the same config (a driver restart) passes.
    """
    import yaml

    p = exp_dir / RESOLVED_CONFIG
    if not p.is_file():
        return False
    old = yaml.safe_load(p.read_text())
    new = yaml.safe_load(yaml.safe_dump(dict(cfg), sort_keys=False))
    if old == new:
        return False
    if not (resume or overwrite):
        raise InputError(
            f"{p} exists and differs from this run's config: refusing to train over another run's record. "
            f"Pass --resume <last.pt> to continue that run, --overwrite to start it again (the old config is kept "
            f"as {RESOLVED_CONFIG}.replaced-<utc>), or choose another experiment.name."
        )
    return True


# Files that show a run already trained in runs/<exp>/: an identical config is no license to train from scratch
# over them (a rename replaces even a read-only best.pt).
RUN_FILES: tuple[str, ...] = ("best.pt", "last.pt", "history.json")


def _check_run_files(exp_dir: Path, *, resume: bool, overwrite: bool) -> list[Path]:
    """Refuse to start a training from scratch in a run folder that already holds a run (``RUN_FILES``) unless
    ``overwrite``; returns the files to keep as ``<name>.replaced-<utc>`` before training. A resume continues the
    run and keeps them."""
    present = [exp_dir / n for n in RUN_FILES if (exp_dir / n).exists()]
    if not present or resume:
        return []
    if not overwrite:
        raise InputError(
            f"{exp_dir} already holds {', '.join(p.name for p in present)}: refusing to train from scratch over that "
            f"run (also with the same config). Pass --resume <last.pt> to continue it, --overwrite to start it again "
            f"(the old files are kept as <name>.replaced-<utc>), or choose another experiment.name.")
    return present


def _keep_replaced(path: Path) -> Path:
    """Rename ``path`` to ``<name>.replaced-<utc>`` (never over an existing name)."""
    utc = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    dst = path.with_name(f"{path.name}.replaced-{utc}")
    i = 0
    while os.path.lexists(dst):          # two replacements within one second
        i += 1
        dst = path.with_name(f"{path.name}.replaced-{utc}-{i}")
    os.rename(path, dst)
    return dst


def _resolve_inputs(cfg: dict):
    """The run's lists and zarr stores through the dataset resolver, checked against subset.json and store_info.json.

    Returns ``(lists, splits, zarr_stores)``; ``zarr_stores`` is None unless data.storage is zarr.
    """
    lists = load_run_lists(cfg)
    splits = lists.data
    if not lists.files("train"):
        raise RuntimeError(f"No training files in {lists.path} \u2014 did you run make-splits?")
    if lists.is_layout:
        for s in ("train", "val"):
            if s in (splits.get("files") or {}):
                check_pinned(lists, s)
    storage = str((cfg.get("data") or {}).get("storage", "npz")).lower()
    zarr_stores = None
    if storage == "zarr":
        zarr_stores = {s: zarr_store_path(cfg, lists, s) for s in ("train", "val", "test")}
        if lists.is_layout:
            for s in ("train", "val"):
                if zarr_stores[s].exists():
                    info = check_store_info(lists, s, zarr_stores[s])
                    _log.info("store %s: store_info ok (n=%d, list sha256 %s, content %s)", zarr_stores[s],
                              info["n"], info["list"]["sha256"][:12], info["files"]["content_sha256"][:12])
        else:
            _log.warning("data root outside the dataset layout (%s): zarr stores are not checked against a list",
                         lists.path)
    return lists, splits, zarr_stores


def train(cfg: dict, *, resume_from: str | None = None, overwrite: bool = False) -> dict:
    seed_all(int(cfg.get("seed", 1337)))

    # ----- Performance switches (free speedups for fixed-shape PointNet++) ---
    if torch.cuda.is_available():
        if bool(cfg["train"].get("cudnn_benchmark", True)):
            torch.backends.cudnn.benchmark = True
        if bool(cfg["train"].get("tf32", True)):
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    # ----- DDP setup ---------------------------------------------------------
    if _ddp_is_active():
        rank, world, local_rank = _ddp_setup(cfg)
        is_main = _is_main(rank)
    else:
        rank, world, local_rank = 0, 1, 0
        is_main = True

    # An unknown train.sampling.kind is refused before anything is written into runs/<exp>/.
    _sampling_decision(cfg["train"], world)

    # Splits and stores through the dataset resolver, checked before anything is written into runs/<exp>/.
    lists, splits, zarr_stores = _resolve_inputs(cfg)

    exp_dir = Path(cfg["experiment"]["output_dir"]) / cfg["experiment"]["name"]
    replaced = _check_resolved_config(exp_dir, cfg, resume=bool(resume_from), overwrite=overwrite)
    aside = _check_run_files(exp_dir, resume=bool(resume_from), overwrite=overwrite)
    if is_main:
        exp_dir.mkdir(parents=True, exist_ok=True)
        for old in aside:
            _log.warning("--overwrite: the earlier run's %s is kept as %s", old.name, _keep_replaced(old))
        if replaced:
            kept = _keep_replaced(exp_dir / RESOLVED_CONFIG)
            _log.warning("config_resolved.yaml differed from this run's config (%s): kept as %s",
                         "resume" if resume_from else "--overwrite", kept)
        dump_yaml(cfg, exp_dir / RESOLVED_CONFIG)

    n_z = _resolve_n_z(cfg)

    # ----- Optional page-cache prewarm for Zarr stores -----------------------
    # On a cold OS page cache, the first epoch over a 100 GB Zarr store is
    # dominated by random small-file reads from NVMe (~5-10 s stalls every
    # few batches). Streaming the store(s) into the kernel's page cache up
    # front converts that into pure RAM bandwidth for the remainder of the
    # run. Cache is per-node, so under DDP only local rank 0 prewarms and
    # the other ranks wait at a barrier.
    data_cfg = cfg.get("data", {}) or {}
    storage = str(data_cfg.get("storage", "npz")).lower()
    prewarm_cfg = (data_cfg.get("prewarm") or {}) if storage == "zarr" else {}
    if bool(prewarm_cfg.get("enabled", False)):
        is_local_main = (local_rank == 0)
        if is_local_main:
            splits_to_warm = list(prewarm_cfg.get("splits") or ["train", "val"])
            threads = int(prewarm_cfg.get("threads", 16))
            for s in splits_to_warm:
                store = zarr_stores[s]
                if not store.exists():
                    _log.warning("prewarm: skipping missing store %s", store)
                    continue
                prewarm_zarr_store(store, threads=threads, log_fn=_log.info)
        if world > 1:
            torch.distributed.barrier()

    sampling_info: dict = {}
    train_loader, val_loader = _build_loaders(
        cfg, splits, n_z, rank=rank, world=world, sampling_info_out=sampling_info,
        zarr_stores=zarr_stores,
    )
    if is_main:
        _log.info("train batches=%d, val batches=%d (world=%d)", len(train_loader), len(val_loader), world)

    # ----- Device ------------------------------------------------------------
    if world > 1:
        device = torch.device(f"cuda:{local_rank}")
    else:
        devices = list(cfg["hardware"].get("devices", [0]))[:1]
        use_cuda = torch.cuda.is_available() and len(devices) >= 1
        device = torch.device(f"cuda:{devices[0]}") if use_cuda else torch.device("cpu")
        if not use_cuda and is_main:
            _log.warning("CUDA unavailable; running on CPU.")
        # Pin the current CUDA device so libraries that default to cuda:0
        # (NCCL, custom PointNet++ ops, cuBLAS workspaces) don't initialize
        # a stray context on device 0 when a different GPU is requested.
        if use_cuda:
            torch.cuda.set_device(device)

    # ----- Model -------------------------------------------------------------
    model = build_model(cfg["model"], n_z=n_z).to(device)
    # LAI cap (model.column_cap): attached by build_model and applied inside
    # forward_model, so the loss, validation and best.pt selection all see the
    # capped profile. It is archived with the rest of cfg in config_resolved.yaml.
    column_cap = column_cap_from_model_cfg(cfg["model"])
    if is_main and column_cap.enabled:
        _log.info("%s (model.column_cap)", describe_column_cap(column_cap))
    if world > 1:
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None,
                    output_device=local_rank if device.type == "cuda" else None,
                    find_unused_parameters=False)
    n_params = sum(p.numel() for p in model.parameters())
    if is_main:
        _log.info("model: %.2fM params on %s", n_params / 1e6, device)

    # ----- Reproducibility manifest (rank 0 only) ---------------------------
    manifest: dict | None = None
    if is_main:
        model_info = {
            "name": cfg["model"].get("name"),
            "in_channels": cfg["model"].get("in_channels"),
            "n_z": int(n_z),
            "n_parameters": int(n_params),
            "device": str(device),
            "compiled": bool(cfg["train"].get("compile", False)),
        }
        if column_cap.enabled:   # absent when off, so cap-less manifests keep their shape
            model_info["column_cap"] = column_cap.to_dict()
        try:
            manifest = write_run_manifest(
                cfg,
                exp_dir=exp_dir,
                splits=splits,
                n_z=n_z,
                model_info=model_info,
                resume_from=resume_from,
                sampling_info=sampling_info or None,
                dataset=provenance(cfg, lists, stores=zarr_stores),
                splits_path=lists.path,
                zarr_stores=zarr_stores,
            )
        except Exception as exc:  # noqa: BLE001
            _log.warning("failed to write run manifest: %s", exc)
            manifest = None

    # Optional torch.compile (requires PyTorch ≥ 2.1; falls back silently).
    if bool(cfg["train"].get("compile", False)) and device.type == "cuda":
        try:
            target = model.module if isinstance(model, DDP) else model
            compiled = torch.compile(target, mode="default", dynamic=False)
            if isinstance(model, DDP):
                model.module = compiled  # keep DDP wrapper, swap inner
            else:
                model = compiled
            if is_main:
                _log.info("torch.compile enabled (mode=default, dynamic=False)")
        except Exception as e:  # noqa: BLE001
            if is_main:
                _log.warning("torch.compile unavailable, running eager: %s", e)

    # Optional EMA shadow weights for smoother validation / best.pt selection.
    ema_cfg = cfg["train"].get("ema", {}) or {}
    ema: _EMA | None = None
    if bool(ema_cfg.get("enabled", False)):
        ema = _EMA(model, decay=float(ema_cfg.get("decay", 0.999)))
        if is_main:
            _log.info("EMA enabled (decay=%.4f); validation + best.pt use EMA weights", ema.decay)

    loss_fn = loss_from_config(cfg["loss"])
    # Optional deep-supervision weight for the PointNet++ fusion auxiliary head
    # (model.fuse_aux_head). 0 = off (default); the aux term is only added when
    # the model actually emits 'aux_*' outputs, so models without the aux head are unaffected.
    aux_weight = float(cfg["model"].get("fuse_aux_weight", 0.0))

    opt_cfg = cfg["train"]["optimizer"]
    optimizer = AdamW(
        model.parameters(),
        lr=float(opt_cfg["lr"]),
        weight_decay=float(opt_cfg.get("weight_decay", 0.0)),
    )
    scheduler = _make_scheduler(
        optimizer, cfg, steps_per_epoch=len(train_loader),
        total_epochs=int(cfg["train"]["epochs"]),
    )
    use_amp = bool(cfg["train"].get("amp", False)) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if str(cfg["train"].get("amp_dtype", "fp16")).lower() == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype is torch.float16)
    grad_clip = float(cfg["train"].get("grad_clip", 0.0))

    total_epochs = int(cfg["train"]["epochs"])
    state = TrainState()
    # One entry per epoch, kept by rank 0. A resume continues the history of its checkpoint.
    history: list[dict] = []
    if resume_from:
        ckpt = torch.load(resume_from, map_location=device, weights_only=True)
        m_target = model.module if isinstance(model, DDP) else model
        m_target.load_state_dict(ckpt["model"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if "scaler" in ckpt and scaler.is_enabled():
            scaler.load_state_dict(ckpt["scaler"])
        if ema is not None and ckpt.get("ema") is not None:
            ema.load_state_dict(ckpt["ema"])
        state = _reconcile_best(TrainState(**ckpt["state"]), exp_dir / "best.pt", log=is_main)
        if is_main:
            history = _resume_history(ckpt, Path(resume_from), exp_dir)
            _log.info("resumed from %s @ epoch %d (best epoch %d, best_val=%.4f; %d history entries kept)",
                      resume_from, state.epoch, state.best_epoch, state.best_val, len(history))
            if state.epoch >= total_epochs:
                _log.warning("resume: %s already holds %d epochs of train.epochs=%d; nothing left to train",
                             resume_from, state.epoch, total_epochs)

    epoch_times: list[float] = []  # for smoothed ETA
    train_start = time.perf_counter()
    # Epochs the run holds: the checkpoint's on a resume, then one more after every epoch.
    epochs_done = int(state.epoch)
    best_epoch = int(state.best_epoch)
    # Full validation metric set captured at the epoch that produced best.pt,
    # so the run manifest records exactly the metrics of the checkpoint used
    # downstream (not the last epoch).
    best_val_metrics: dict | None = state.best_val_metrics

    def _fmt_eta(seconds: float) -> str:
        seconds = max(0.0, float(seconds))
        h, rem = divmod(int(seconds), 3600)
        m, s = divmod(rem, 60)
        if h >= 24:
            d, h = divmod(h, 24)
            return f"{d}d{h:02d}h{m:02d}m"
        if h:
            return f"{h}h{m:02d}m{s:02d}s"
        if m:
            return f"{m}m{s:02d}s"
        return f"{s}s"

    for epoch in range(state.epoch, total_epochs):
        state.epoch = epoch
        # DistributedSampler needs the epoch for proper reshuffling.
        if world > 1 and hasattr(train_loader, "sampler_obj"):
            train_loader.sampler_obj.set_epoch(epoch)
        t0 = time.perf_counter()
        model.train()
        sum_loss = 0.0
        sum_lp = 0.0
        sum_lt = 0.0
        n_seen = 0
        # Per-epoch progress bar (only on rank 0 to avoid interleaved output).
        if is_main:
            pbar = tqdm(
                train_loader,
                total=len(train_loader),
                desc=f"epoch {epoch + 1:>3}/{total_epochs} train",
                leave=False,
                dynamic_ncols=True,
            )
            iterator = pbar
        else:
            pbar = None
            iterator = train_loader
        # Optional per-batch profiler. Set DLAI_PROFILE_STEPS=N to print
        # detailed timing for the first N batches of every epoch (rank 0 only).
        prof_steps = int(os.environ.get("DLAI_PROFILE_STEPS", "0"))
        prof_i = 0
        _t_iter_start = time.perf_counter() if prof_steps > 0 else 0.0
        for batch in iterator:
            if prof_steps > 0 and prof_i < prof_steps and is_main:
                torch.cuda.synchronize()
                _t_data = time.perf_counter()
            xyz = batch["xyz"].to(device, non_blocking=True)
            feats = batch["feats"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            hand_feats = batch.get("hand_feats")
            if hand_feats is not None and hand_feats.numel() > 0:
                hand_feats = hand_feats.to(device, non_blocking=True)
            else:
                hand_feats = None
            gt_profile = batch["profile"].to(device, non_blocking=True)
            gt_total = batch["total"].to(device, non_blocking=True)
            canopy_top_bin = batch.get("canopy_top_bin")
            if canopy_top_bin is not None:
                canopy_top_bin = canopy_top_bin.to(device, non_blocking=True)
            # LAI-cap input (present only when model.column_cap is on).
            top_bin = batch.get("top_bin")
            if top_bin is not None:
                top_bin = top_bin.to(device, non_blocking=True)
            if prof_steps > 0 and prof_i < prof_steps and is_main:
                torch.cuda.synchronize()
                _t_h2d = time.perf_counter()

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                out = forward_model(model, xyz, feats, mask, hand_feats, top_bin=top_bin)
                losses = loss_fn(out["profile"], out["total"], gt_profile, gt_total,
                                 canopy_top_bin=canopy_top_bin)
                loss = losses["loss"]
                if aux_weight > 0.0 and "aux_total" in out:
                    aux_losses = loss_fn(out["aux_profile"], out["aux_total"],
                                         gt_profile, gt_total, canopy_top_bin=canopy_top_bin)
                    loss = loss + aux_weight * aux_losses["loss"]
            if prof_steps > 0 and prof_i < prof_steps and is_main:
                torch.cuda.synchronize()
                _t_fwd = time.perf_counter()
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            scheduler.step()
            state.step += 1
            if ema is not None:
                ema.update(model)
            if prof_steps > 0 and prof_i < prof_steps and is_main:
                torch.cuda.synchronize()
                _t_bwd = time.perf_counter()

            bs = xyz.shape[0]
            sum_loss += float(loss.detach()) * bs
            sum_lp += float(losses["loss_profile"]) * bs
            sum_lt += float(losses["loss_total"]) * bs
            n_seen += bs
            if prof_steps > 0 and prof_i < prof_steps and is_main:
                torch.cuda.synchronize()
                _t_end = time.perf_counter()
                _log.info(
                    "[prof ep%d step%d] data_wait=%.3fs h2d=%.3fs fwd=%.3fs bwd+opt=%.3fs item+log=%.3fs total=%.3fs",
                    epoch + 1, prof_i,
                    _t_data - _t_iter_start,
                    _t_h2d - _t_data,
                    _t_fwd - _t_h2d,
                    _t_bwd - _t_fwd,
                    _t_end - _t_bwd,
                    _t_end - _t_iter_start,
                )
                prof_i += 1
                _t_iter_start = time.perf_counter()
            if pbar is not None:
                pbar.set_postfix(
                    loss=f"{sum_loss / max(1, n_seen):.4f}",
                    lr=f"{optimizer.param_groups[0]['lr']:.2e}",
                    refresh=False,
                )
        if pbar is not None:
            pbar.close()

        train_loss = sum_loss / max(1, n_seen)
        train_lp = sum_lp / max(1, n_seen)
        train_lt = sum_lt / max(1, n_seen)

        # ----- validation -----
        eval_model = ema.shadow if ema is not None else model
        val_metrics = evaluate_loader(eval_model, val_loader, device, n_z=n_z)
        val_loss = val_metrics["total"]["mae"]   # use total LAI MAE as primary

        # All-reduce val metric so all ranks agree on best.pt. Every rank already holds
        # the full-set MAE (evaluate_loader gathers the shards), so this average is a
        # safeguard; with equal shards it equals the former mean of the shard MAEs.
        if world > 1:
            t = torch.tensor([val_loss], device=device, dtype=torch.float32)
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            val_loss = float(t.item() / world)

        dt = time.perf_counter() - t0
        epoch_times.append(dt)
        # Smoothed ETA from the last up-to-5 epochs (more stable than a
        # single-epoch projection, less laggy than the all-time mean).
        recent = epoch_times[-5:]
        avg_recent = sum(recent) / len(recent)
        epochs_left = total_epochs - (epoch + 1)
        eta_recent_s = epochs_left * avg_recent
        elapsed_total = time.perf_counter() - train_start
        avg_all = elapsed_total / len(epoch_times)
        eta_all_s = epochs_left * avg_all
        lr = optimizer.param_groups[0]["lr"]
        if is_main:
            _log.info(
                "epoch %3d/%d | train_loss=%.4f (prof %.4f, tot %.4f) | val tot MAE=%.4f RMSE=%.4f R\u00b2=%.3f | lr=%.2e | %.1fs (avg5 %.1fs) | elapsed %s | ETA %s (%s @avg-all) | %s",
                epoch + 1, total_epochs,
                train_loss, train_lp, train_lt,
                val_metrics["total"]["mae"], val_metrics["total"]["rmse"], val_metrics["total"]["r2"],
                lr, dt, avg_recent,
                _fmt_eta(elapsed_total),
                _fmt_eta(eta_recent_s), _fmt_eta(eta_all_s),
                system_load_summary(),
            )
            history.append({
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_loss_profile": train_lp,
                "train_loss_total": train_lt,
                "val_total": val_metrics["total"],
                "val_profile_overall": val_metrics["profile_overall"],
                "lr": lr,
                "wall_s": dt,
            })

            improved = val_loss < state.best_val
            if improved:
                state.best_val = val_loss
                state.best_epoch = epoch + 1
                state.best_val_metrics = val_metrics
                best_epoch = epoch + 1
                # Record the full validation metric set for the checkpointed
                # epoch so the run manifest mirrors exactly what best.pt scores.
                best_val_metrics = val_metrics
            ckpt_payload = {
                "model": (model.module if isinstance(model, DDP) else model).state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if scaler.is_enabled() else None,
                "ema": ema.state_dict() if ema is not None else None,
                # best_val / best_epoch including this epoch, so a resume from
                # last.pt compares the later epochs with the true best so far
                # (otherwise a worse epoch after a resume could overwrite best.pt).
                "state": {"epoch": epoch + 1, "step": state.step,
                          "best_val": state.best_val,
                          "best_epoch": int(best_epoch),
                          "best_val_metrics": best_val_metrics},
                # The history up to this epoch; a resume from this checkpoint continues it.
                "history": list(history),
                "config": cfg,
            }
            # Write order: best.pt, last.pt, history.json. last.pt marks the epoch as done, and best.pt is never
            # behind it: a stop between the two leaves the new best.pt with the previous last.pt, and a resume
            # takes best.pt's record (_reconcile_best).
            if improved:
                # Save EMA weights as the primary 'model' in best.pt so that
                # downstream `dl-lidar-lai-evaluate` / inference pick them up
                # without needing to know about EMA.
                best_payload = dict(ckpt_payload)
                if ema is not None:
                    best_payload["model"] = ema.shadow.state_dict()
                _save_checkpoint(best_payload, exp_dir / "best.pt")
                _log.info("  \u21b3 new best val MAE=%.4f -> best.pt", val_loss)
            _save_checkpoint(ckpt_payload, exp_dir / "last.pt")
            _write_json_atomic(history, exp_dir / "history.json")
        epochs_done = epoch + 1

        # broadcast best_val so all ranks stay in sync
        if world > 1:
            t = torch.tensor([state.best_val], device=device, dtype=torch.float32)
            dist.broadcast(t, src=0)
            state.best_val = float(t.item())
        # Sync ranks at end of epoch
        if world > 1:
            dist.barrier()

    if is_main:
        _log.info("training complete. best val total-MAE=%.4f", state.best_val)
        try:
            results = {
                "best_val_total_mae": float(state.best_val),
                "best_epoch": int(best_epoch),
                "epochs_completed": int(epochs_done),
                "total_wall_s": round(time.perf_counter() - train_start, 2),
                "history": history[-1] if history else None,
                # Full metric set of the best (checkpointed) epoch so the
                # manifest captures R²(1:1)/MAE/RMSE/bias/pearson_r/fit_*
                # for the exact weights stored in best.pt.
                "val_total": (best_val_metrics or {}).get("total"),
                "val_profile_overall": (best_val_metrics or {}).get("profile_overall"),
            }
            update_run_manifest(
                manifest, exp_dir=exp_dir, status="completed", results=results,
            )
        except Exception as exc:  # noqa: BLE001
            _log.warning("failed to finalize run manifest: %s", exc)
    if world > 1:
        _ddp_cleanup()
    return {"best_val": state.best_val, "history_path": str(exp_dir / "history.json")}


def _gather_val_arrays(arrays: list[np.ndarray], n_total: int) -> list[np.ndarray]:
    """All-gather per-rank validation arrays and restore the dataset order.

    The validation loader uses ``DistributedSampler(shuffle=False, drop_last=False)``:
    the index list is padded at its end to a multiple of the world size and rank ``r``
    gets padded positions ``r, r + world, r + 2*world, ...``. Interleaving the gathered
    shards therefore rebuilds the padded order, and cutting it to ``n_total``
    (= ``len(dataset)``) drops the padding duplicates, so every rank computes the
    metrics over exactly the full validation set. Without DDP the arrays are returned
    unchanged.
    """
    if not (dist.is_available() and dist.is_initialized()):
        return arrays
    world = dist.get_world_size()
    if world == 1:
        return arrays
    gathered: list = [None] * world
    dist.all_gather_object(gathered, arrays)
    out = []
    for j in range(len(arrays)):
        parts = [g[j] for g in gathered]
        if len({len(p) for p in parts}) == 1:
            full = np.stack(parts, axis=1).reshape((-1,) + parts[0].shape[1:])[:n_total]
        else:  # not the expected sampler layout: keep every sample, order is irrelevant for the metrics
            _log.warning("validation shards differ in length %s; metrics on their concatenation",
                         [len(p) for p in parts])
            full = np.concatenate(parts)
        out.append(full)
    return out


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader, device, *, n_z: int) -> dict:
    """Run the model over a loader and return summary metrics for total + profile.

    DDP-aware: each rank evaluates its shard, then preds/gts are all-gathered onto
    every rank (``_gather_val_arrays``, padding of the sampler removed) before the
    metrics are computed, so every rank reports the metrics of the full set.
    """
    model.eval()
    pred_total: list[np.ndarray] = []
    gt_total: list[np.ndarray] = []
    pred_profile: list[np.ndarray] = []
    gt_profile: list[np.ndarray] = []
    for batch in loader:
        xyz = batch["xyz"].to(device, non_blocking=True)
        feats = batch["feats"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        hand_feats = batch.get("hand_feats")
        if hand_feats is not None and hand_feats.numel() > 0:
            hand_feats = hand_feats.to(device, non_blocking=True)
        else:
            hand_feats = None
        top_bin = batch.get("top_bin")
        if top_bin is not None:
            top_bin = top_bin.to(device, non_blocking=True)
        out = forward_model(model, xyz, feats, mask, hand_feats, top_bin=top_bin)
        pred_total.append(out["total"].detach().cpu().numpy())
        gt_total.append(batch["total"].numpy())
        pred_profile.append(out["profile"].detach().cpu().numpy())
        gt_profile.append(batch["profile"].numpy())
    yt_hat = np.concatenate(pred_total) if pred_total else np.zeros(0, dtype=np.float32)
    yt = np.concatenate(gt_total) if gt_total else np.zeros(0, dtype=np.float32)
    yp_hat = np.concatenate(pred_profile) if pred_profile else np.zeros((0, n_z), dtype=np.float32)
    yp = np.concatenate(gt_profile) if gt_profile else np.zeros((0, n_z), dtype=np.float32)
    yt_hat, yt, yp_hat, yp = _gather_val_arrays([yt_hat, yt, yp_hat, yp], len(loader.dataset))
    return {
        "total":            regression_summary(yt_hat, yt),
        "profile_overall":  regression_summary(yp_hat.ravel(), yp.ravel()),
    }
