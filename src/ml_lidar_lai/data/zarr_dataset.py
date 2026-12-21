"""Zarr-backed Dataset that mirrors the LAISampleDataset contract.

For training, we recommend packing the per-sample NPZ files into a single
Zarr store per split (see ``data/pack_zarr.py``), then using this dataset.
This avoids the file-system overhead of opening hundreds of thousands of
small files and gives ~constant random-access cost per sample.

Limitations:
    * Augmentations match LAISampleDataset 1:1 (yaw, thinning, jitter).
    * No per-sample augmentation field is consulted; the offline augmented
      samples must be packed *into* the Zarr store, the same way they are
      packed into the NPZ list.
    * The LAI-cap input ``top_bin`` (``FeatureConfig.top_bin_min_returns``) is
      computed per sample from the packed points exactly as in
      ``LAISampleDataset``; the stores hold no field for it.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

# Pin blosc to a single decompression thread *at import time*. With the
# default 8 threads, num_workers * 8 oversubscribes the CPU, and forked
# DataLoader workers that inherit a parent-initialized blosc threadpool
# crash with SIGABRT ("terminate called …") on worker shutdown under
# Zarr 3 + numcodecs. Doing this before the parent ever opens a zarr
# group keeps the threadpool single-threaded everywhere.
try:  # pragma: no cover - environment dependent
    from numcodecs import blosc as _blosc
    _blosc.set_nthreads(1)
except Exception:
    pass


def zarr_loader_worker_init(worker_id: int) -> None:
    """DataLoader worker_init_fn for Zarr-backed datasets.

    Forces blosc/numcodecs to single-threaded mode inside each worker so
    the inherited (parent-initialized) threadpool can be safely torn down
    when the worker exits, and clears any cached zarr handles on the
    dataset replica so the worker re-opens the store on first use.
    """
    try:
        from numcodecs import blosc as _b
        _b.set_nthreads(1)
    except Exception:
        pass
    info = torch.utils.data.get_worker_info()
    if info is not None and hasattr(info.dataset, "_handles"):
        info.dataset._handles = None


def prewarm_zarr_store(
    store_path: str | Path,
    *,
    threads: int = 16,
    log_fn=None,
) -> dict:
    """Pre-load every chunk file under ``store_path`` into the OS page cache.

    Zarr 3 writes one file per chunk; with a 100 GB packed store on cold
    NVMe, the first epoch is dominated by random ~64 KB reads (5-10 s
    stalls every few batches). Sequentially streaming the whole store
    into the kernel's page cache up front converts that into pure
    memory-copy throughput for the rest of training.

    The cache is per-node and shared across processes/ranks, so under
    DDP this only needs to run on the local rank 0 of each node.

    Returns a small stats dict with byte/file counts and elapsed seconds.
    """
    import os
    import time
    from concurrent.futures import ThreadPoolExecutor

    store_path = Path(store_path)
    if not store_path.exists():
        raise FileNotFoundError(store_path)

    paths: list[Path] = []
    total_bytes = 0
    for dirpath, _dirs, files in os.walk(store_path):
        for fn in files:
            p = Path(dirpath) / fn
            try:
                total_bytes += p.stat().st_size
            except OSError:
                continue
            paths.append(p)

    log = log_fn or (lambda msg: None)
    log(f"prewarm: {store_path} -> {len(paths)} files, {total_bytes / 1e9:.2f} GB")

    t0 = time.time()
    BUF = 1 << 20  # 1 MiB

    def _read_one(p: Path) -> int:
        try:
            n = 0
            with open(p, "rb", buffering=0) as fh:
                while True:
                    chunk = fh.read(BUF)
                    if not chunk:
                        break
                    n += len(chunk)
            return n
        except OSError:
            return 0

    threads = max(1, int(threads))
    if threads == 1:
        for p in paths:
            _read_one(p)
    else:
        with ThreadPoolExecutor(max_workers=threads) as ex:
            for _ in ex.map(_read_one, paths, chunksize=64):
                pass

    elapsed = time.time() - t0
    rate = (total_bytes / 1e9) / elapsed if elapsed > 0 else 0.0
    log(f"prewarm: done in {elapsed:.1f}s ({rate:.2f} GB/s)")
    return {
        "store": str(store_path),
        "files": len(paths),
        "bytes": int(total_bytes),
        "seconds": float(elapsed),
        "gb_per_s": float(rate),
    }


from .dataset import (
    FeatureConfig,
    OnTheFlyAug,
    _compute_handcrafted,
    _compute_top_bin,
    farthest_point_sample,
    normalize_to_footprint,
    random_sample_indices,
)
from ..preprocessing.rotate import rotate_points
from ..preprocessing.thinning import thin_points


@dataclass
class _ZarrHandles:
    md: object  # zarr.Group of the metadata; per-sample metadata
             # is served from the in-RAM arrays below.
    pts_xyz: object
    pts_n_returns: object | None
    pts_return_number: object | None
    # Pre-loaded numpy mirrors of the small per-sample metadata arrays.
    # Loading them once at worker startup eliminates ~9 cold zarr chunk
    # reads per __getitem__, which is the dominant cost under random/
    # weighted samplers (Zarr 3 stores one file per chunk).
    point_offsets: np.ndarray | None = None
    pred_origin:   np.ndarray | None = None
    pred_size:     np.ndarray | None = None
    ctx_size:      np.ndarray | None = None
    profile:       np.ndarray | None = None
    total:         np.ndarray | None = None
    stand_id:      np.ndarray | None = None
    sample_id:     np.ndarray | None = None
    canopy_top_bin: np.ndarray | None = None
    max_height_m:  float = 0.0


class LAISampleZarrDataset(Dataset):
    """Drop-in replacement for ``LAISampleDataset`` that reads from a Zarr store."""

    def __init__(
        self,
        store_path: str | Path,
        *,
        n_points_per_sample: int,
        point_sampling: str = "random",
        features: FeatureConfig | None = None,
        aug: OnTheFlyAug | None = None,
        seed: int = 1337,
    ):
        try:
            import zarr  # noqa: F401
        except ImportError as e:
            raise ImportError("zarr is required to use LAISampleZarrDataset") from e
        self.store_path = str(store_path)
        self.k = int(n_points_per_sample)
        if point_sampling not in ("random", "fps"):
            raise ValueError(f"unknown point_sampling: {point_sampling}")
        self.point_sampling = point_sampling
        self.features = features or FeatureConfig()
        self.aug = aug or OnTheFlyAug()
        self.base_seed = int(seed)
        self._handles: _ZarrHandles | None = None

        # Read a tiny bit of metadata up front (length).
        import zarr
        root = zarr.open_group(self.store_path, mode="r")
        self.n_samples = int(root["metadata"].attrs["n_samples"])
        self.n_z = int(root["metadata"].attrs["n_z"])
        self.has_n_returns = bool(root["metadata"].attrs.get("has_n_returns", False))
        self.has_return_number = bool(root["metadata"].attrs.get("has_return_number", False))

        if self.features.use_number_of_returns and not self.has_n_returns:
            raise RuntimeError(
                f"FeatureConfig.use_number_of_returns=True but the packed Zarr "
                f"store at {self.store_path} has no 'points/n_returns' array. "
                f"Re-pack the store from NPZs that contain 'points_n_returns', "
                f"or set data.features.use_number_of_returns: false."
            )
        if self.features.use_return_number and not self.has_return_number:
            raise RuntimeError(
                f"FeatureConfig.use_return_number=True but the packed Zarr "
                f"store at {self.store_path} has no 'points/return_number' "
                f"array. The store was likely built before dual-NOR support "
                f"was added; rebuild voxels with voxelize.store_return_number: "
                f"true and re-pack, or set data.features.use_return_number: false."
            )

    def _ensure_open(self):
        if self._handles is not None:
            return
        # Defensive: the parent-side import above already pinned this, but
        # forkserver/spawn workers re-import the module fresh and we want
        # to be certain a worker can never accidentally bring up an
        # 8-thread blosc pool.
        try:
            from numcodecs import blosc as _blosc
            _blosc.set_nthreads(1)
        except Exception:
            pass
        import zarr
        root = zarr.open_group(self.store_path, mode="r")
        md = root["metadata"]
        n = self.n_samples
        # Bulk-load every per-sample metadata column once. Total footprint
        # is well under 100 MB even for hundreds of thousands of samples.
        point_offsets = np.asarray(md["point_offsets"][: n + 1], dtype=np.int64)
        pred_origin = np.asarray(md["pred_origin"][:n], dtype=np.float32)
        pred_size   = np.asarray(md["pred_size"][:n],   dtype=np.float32)
        ctx_size    = np.asarray(md["ctx_size"][:n],    dtype=np.float32)
        profile     = np.asarray(md["profile"][:n],     dtype=np.float32)
        total       = np.asarray(md["total"][:n],       dtype=np.float32)
        stand_id    = np.asarray(md["stand_id"][:n])
        sample_id   = np.asarray(md["sample_id"][:n])
        if "canopy_top_bin" in md:
            canopy_top_bin = np.asarray(md["canopy_top_bin"][:n], dtype=np.int64)
        else:
            canopy_top_bin = np.full((n,), -1, dtype=np.int64)
        max_height_m = float(md.attrs.get("max_height_m", 0.0))
        pts_xyz = root["points/xyz"]
        pts_nret = root["points/n_returns"] if self.has_n_returns else None
        pts_rnum = root["points/return_number"] if self.has_return_number else None
        self._handles = _ZarrHandles(
            md=md, pts_xyz=pts_xyz,
            pts_n_returns=pts_nret, pts_return_number=pts_rnum,
            point_offsets=point_offsets,
            pred_origin=pred_origin, pred_size=pred_size, ctx_size=ctx_size,
            profile=profile, total=total,
            stand_id=stand_id, sample_id=sample_id,
            canopy_top_bin=canopy_top_bin,
            max_height_m=max_height_m,
        )

    def __len__(self) -> int:
        return self.n_samples

    def get_all_totals(self) -> np.ndarray:
        """Return GT total LAI for every sample (used by inverse-frequency
        sample weighting). Bulk-reads the packed Zarr column in O(N)."""
        import zarr
        root = zarr.open_group(self.store_path, mode="r")
        return np.asarray(root["metadata"]["total"][:], dtype=np.float32)

    def __getitem__(self, idx: int):
        self._ensure_open()
        h = self._handles
        s = int(h.point_offsets[idx]); e = int(h.point_offsets[idx + 1])
        xyz_world = h.pts_xyz[s:e].astype(np.float32) if e > s else np.zeros((0, 3), dtype=np.float32)
        n_returns = h.pts_n_returns[s:e].astype(np.int8) if (h.pts_n_returns is not None and e > s) else None
        return_number = h.pts_return_number[s:e].astype(np.int8) if (h.pts_return_number is not None and e > s) else None
        pred_origin = h.pred_origin[idx]
        pred_size   = h.pred_size[idx]
        ctx_size    = h.ctx_size[idx]
        profile     = h.profile[idx]
        total       = float(h.total[idx])
        stand_id    = str(h.stand_id[idx])
        sample_id   = str(h.sample_id[idx])
        canopy_top_bin = int(h.canopy_top_bin[idx])
        max_height_m = h.max_height_m
        if max_height_m <= 0:
            max_height_m = float(ctx_size[2])

        rng = np.random.default_rng((self.base_seed + idx) & 0xFFFFFFFF)
        if self.aug.thinning_enabled and xyz_world.shape[0] > 0:
            kf = float(rng.uniform(*self.aug.thinning_keep_range))
            extras: dict[str, np.ndarray] = {}
            if n_returns is not None:
                extras["n_returns"] = n_returns
            if return_number is not None:
                extras["return_number"] = return_number
            xyz_world, ex = thin_points(xyz_world, extras or None, keep_fraction=kf, rng=rng)
            if ex:
                n_returns = ex.get("n_returns", n_returns)
                return_number = ex.get("return_number", return_number)
        # LAI-cap input from all the sample's (possibly thinned) points, before the
        # yaw rotation and the subsample; None unless the cap is on (as in the NPZ
        # dataset).
        top_bin = _compute_top_bin(
            self.features, xyz_world, pred_origin, pred_size,
            profile.shape[0], max_height_m,
        )
        if self.aug.random_yaw and xyz_world.shape[0] > 0:
            ang = float(rng.uniform(0.0, 360.0))
            center = np.array([
                pred_origin[0] + 0.5 * pred_size[0],
                pred_origin[1] + 0.5 * pred_size[1],
                0.0,
            ], dtype=np.float64)
            xyz_world = rotate_points(xyz_world, ang, center=center)

        xyz = normalize_to_footprint(
            xyz_world, pred_origin_world=pred_origin,
            pred_size_m=pred_size, context_size_m=ctx_size,
            max_height_m=max_height_m if max_height_m > 0 else None,
        )
        if self.aug.jitter_enabled and xyz.shape[0] > 0:
            xyz = xyz + rng.normal(0.0, self.aug.jitter_sigma, size=xyz.shape).astype(np.float32)

        n = xyz.shape[0]
        k = self.k
        mask = np.zeros(k, dtype=np.float32)
        feats_dim = (
            (3 if self.features.use_xyz else 0)
            + (1 if self.features.use_number_of_returns else 0)
            + (1 if self.features.use_return_number else 0)
        )
        feats = np.zeros((k, feats_dim), dtype=np.float32)
        out_xyz = np.zeros((k, 3), dtype=np.float32)
        if n == 0:
            pass
        elif n >= k:
            sel = farthest_point_sample(xyz, k) if self.point_sampling == "fps" else random_sample_indices(n, k, rng)
            out_xyz[:] = xyz[sel]
            mask[:] = 1.0
            col = 0
            if self.features.use_xyz:
                feats[:, col:col + 3] = out_xyz; col += 3
            if self.features.use_number_of_returns and n_returns is not None:
                feats[:, col] = (n_returns[sel].astype(np.float32) / self.features.n_returns_max).clip(0, 1)
                col += 1
            if self.features.use_return_number and return_number is not None:
                feats[:, col] = (return_number[sel].astype(np.float32) / self.features.return_number_max).clip(0, 1)
                col += 1
        else:
            out_xyz[:n] = xyz
            mask[:n] = 1.0
            col = 0
            if self.features.use_xyz:
                feats[:n, col:col + 3] = xyz; col += 3
            if self.features.use_number_of_returns and n_returns is not None:
                feats[:n, col] = (n_returns.astype(np.float32) / self.features.n_returns_max).clip(0, 1)
                col += 1
            if self.features.use_return_number and return_number is not None:
                feats[:n, col] = (return_number.astype(np.float32) / self.features.return_number_max).clip(0, 1)
                col += 1

        hand_feats = _compute_handcrafted(
            self.features, xyz_world, n_returns, pred_origin, pred_size,
            profile.shape[0], max_height_m,
        )

        item = {
            "xyz":     torch.from_numpy(out_xyz),
            "feats":   torch.from_numpy(feats),
            "mask":    torch.from_numpy(mask),
            "hand_feats": torch.from_numpy(hand_feats),
            "profile": torch.from_numpy(profile),
            "total":   torch.tensor(total, dtype=torch.float32),
            "canopy_top_bin": torch.tensor(canopy_top_bin, dtype=torch.int64),
            "stand_id": stand_id, "sample_id": sample_id,
            "n_points_raw": n,
        }
        if top_bin is not None:
            item["top_bin"] = torch.tensor(top_bin, dtype=torch.int64)
        return item
