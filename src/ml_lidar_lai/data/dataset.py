"""LAI sample Dataset (loads the per-sample .npz files of the sample and augmentation stages).

Frame convention used as model input:
    * xyz coordinates are recentered into the **prediction-footprint frame**
      (origin at the prediction-footprint xy-center, z=0 at world z=0).
    * x and y are scaled by ``1 / context_size_xy`` so xy lives in
      roughly ``[-0.5, 0.5]``.
    * z is scaled by ``1 / max_height_m`` so z lives in roughly
      ``[0, 1]``. This decouples the vertical scale from the xy scale,
      which matters because the input column extends to ~50 m vertically
      while xy stays in ~6 m. Without it, PointNet++ ball-query radii
      become "xy-local but z-global" and the model loses vertical structure.
    * The optional 4th channel ``number_of_returns`` is min-max normalized
      into ``[0, 1]`` (max 7 for typical LAS spec). An additional optional
      channel ``return_number`` (the index of this return within its pulse)
      can be enabled the same way; both are independent and any subset can
      be requested via :class:`FeatureConfig`.

Each sample is point-subsampled to ``n_points_per_sample``:
    * ``random``  - uniform random subsampling (training)
    * ``fps``     - farthest-point sampling (deterministic, evaluation)

If the sample contains fewer points than ``n_points_per_sample`` the
remainder is **zero-padded** and a binary ``mask`` (1 = real, 0 = pad) is
returned so the model can ignore padded slots.

LAI cap input: when ``FeatureConfig.top_bin_min_returns`` is set, each sample
also carries ``top_bin`` (int64; -1 if none), the highest z-bin with at least
that many returns among all the sample's points inside the prediction footprint
(:func:`ml_lidar_lai.models.column_cap.column_top_bin`). It is computed before
the subsample, after on-the-fly thinning and before on-the-fly yaw rotation (the
label belongs to the unrotated footprint). Unset (default), the key is absent;
the other outputs do not depend on the setting.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence

import numpy as np

from ..utils.logging_utils import get_logger
from ..preprocessing.thinning import thin_points
from ..preprocessing.rotate import rotate_points

_log = get_logger(__name__)

try:
    import torch
    from torch.utils.data import Dataset, DataLoader
    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False
    Dataset = object  # type: ignore[misc, assignment]


# --------------------------------------------------------------------------- #
# point sampling                                                              #
# --------------------------------------------------------------------------- #

def random_sample_indices(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    if n >= k:
        return rng.choice(n, size=k, replace=False)
    # Repeat to reach k (will be combined with mask elsewhere); used only
    # as fallback when the caller does not want zero padding.
    return np.concatenate([np.arange(n), rng.choice(n, size=k - n, replace=True)])


def farthest_point_sample(xyz: np.ndarray, k: int) -> np.ndarray:
    """CPU FPS (vectorized over already-selected set). O(n*k)."""
    n = xyz.shape[0]
    if n <= k:
        return np.arange(n)
    selected = np.empty(k, dtype=np.int64)
    # Start from index 0 (deterministic). Could also pick centroid-furthest.
    selected[0] = 0
    dists = np.full(n, np.inf, dtype=np.float64)
    last = xyz[0]
    for i in range(1, k):
        d = np.sum((xyz - last) ** 2, axis=1)
        np.minimum(dists, d, out=dists)
        nxt = int(np.argmax(dists))
        selected[i] = nxt
        last = xyz[nxt]
    return selected


# --------------------------------------------------------------------------- #
# normalization                                                               #
# --------------------------------------------------------------------------- #

def normalize_to_footprint(
    xyz_world: np.ndarray,
    *,
    pred_origin_world: np.ndarray,
    pred_size_m: np.ndarray,
    context_size_m: np.ndarray,
    max_height_m: float | None = None,
) -> np.ndarray:
    """World coordinates -> normalized model frame.

    Frame:
      * xy origin = prediction-footprint xy-center
      * z origin  = world z = 0
      * xy unit length = ``context_size_xy`` [m]    (xy in ~[-0.5, 0.5])
      * z  unit length = ``max_height_m`` [m] if given, else ``context_size_xy``
        (z in ~[0, 1] when ``max_height_m`` is given).
    """
    pred_center_xy = pred_origin_world[:2] + 0.5 * pred_size_m[:2]
    scale_xy = float(context_size_m[0])
    scale_z = float(max_height_m) if max_height_m is not None else scale_xy
    out = np.empty_like(xyz_world, dtype=np.float32)
    out[:, 0] = (xyz_world[:, 0] - pred_center_xy[0]) / scale_xy
    out[:, 1] = (xyz_world[:, 1] - pred_center_xy[1]) / scale_xy
    out[:, 2] = xyz_world[:, 2] / scale_z
    return out


def _compute_handcrafted(
    features: "FeatureConfig",
    xyz_world: np.ndarray,
    n_returns: np.ndarray | None,
    pred_origin: np.ndarray,
    pred_size: np.ndarray,
    n_z: int,
    max_height_m: float,
) -> np.ndarray:
    """Return the hand-crafted feature vector for one sample (or an empty
    array when ``features.use_handcrafted`` is False). Shared by the NPZ and
    Zarr datasets. The z-bin geometry mirrors the GT profile: ``n_z`` bins of
    width ``max_height_m / n_z`` starting at world z=0.

    Imported lazily so importing this module never pulls in the (Torch-heavy)
    models package when the feature is unused.
    """
    if not getattr(features, "use_handcrafted", False):
        return np.zeros((0,), dtype=np.float32)
    from ..models.baselines import handcrafted_feature_vector
    dz = (float(max_height_m) / n_z) if (max_height_m and n_z) else 1.0
    return handcrafted_feature_vector(
        xyz_world, n_returns, pred_origin, pred_size, n_z, 0.0, dz,
        use_n_returns=getattr(features, "handcrafted_use_n_returns", True),
    )


def _compute_top_bin(
    features: "FeatureConfig",
    xyz_world: np.ndarray,
    pred_origin: np.ndarray,
    pred_size: np.ndarray,
    n_z: int,
    max_height_m: float,
) -> Optional[int]:
    """Column top bin for the LAI cap, or ``None`` when
    ``features.top_bin_min_returns`` is unset. Shared by the NPZ and Zarr
    datasets; same bin geometry as :func:`_compute_handcrafted` (``n_z`` bins of
    ``max_height_m / n_z`` from z = 0). Imported lazily, like the descriptor.
    """
    min_returns = getattr(features, "top_bin_min_returns", None)
    if min_returns is None:
        return None
    from ..models.column_cap import column_top_bin
    dz = (float(max_height_m) / n_z) if (max_height_m and n_z) else 1.0
    return column_top_bin(
        xyz_world, pred_origin, pred_size,
        n_z=n_z, dz=dz, min_returns=int(min_returns), z0=0.0,
    )


# --------------------------------------------------------------------------- #
# Dataset                                                                     #
# --------------------------------------------------------------------------- #

@dataclass
class FeatureConfig:
    use_xyz: bool = True
    use_number_of_returns: bool = False
    use_return_number: bool = False
    n_returns_max: float = 7.0
    return_number_max: float = 7.0
    # When True, each sample additionally carries the hand-crafted, per-sample
    # feature vector used by the Random-Forest baseline (height percentiles,
    # z-bin counts, entropy, multi-return fraction, ...). Computed in world
    # meters so it is independent of the xyz normalization, it is returned
    # under the ``hand_feats`` key and consumed by models that opt in
    # (``feature_mlp`` or PointNet++ with ``fuse_handcrafted: true``). Models
    # that ignore it are unaffected.
    use_handcrafted: bool = False
    # False drops the descriptor's frac_nreturns_gt1 element (width n_z+9
    # instead of n_z+10). Set by data.features.handcrafted_use_n_returns
    # (default True).
    handcrafted_use_n_returns: bool = True
    # LAI cap (models/column_cap.py): when set, each sample also carries
    # 'top_bin' = the highest z-bin with >= this many returns in the prediction
    # footprint column (-1 if none). Set from model.column_cap by the training /
    # evaluation / inference loaders (top_bin_min_returns_from_model_cfg); None
    # (default) skips it.
    top_bin_min_returns: Optional[int] = None


@dataclass
class OnTheFlyAug:
    random_yaw: bool = False
    thinning_enabled: bool = False
    thinning_keep_range: tuple[float, float] = (0.5, 1.0)
    jitter_enabled: bool = False
    jitter_sigma: float = 0.01


class LAISampleDataset(Dataset):
    """Loads sample .npz files lazily."""

    def __init__(
        self,
        files: Sequence[str],
        *,
        n_points_per_sample: int = 4096,
        point_sampling: str = "random",       # 'random' | 'fps'
        features: FeatureConfig | None = None,
        aug: OnTheFlyAug | None = None,
        seed: int = 1337,
    ):
        if not _HAS_TORCH:
            raise ImportError("PyTorch is required to use LAISampleDataset")
        self.files = list(files)
        self.k = int(n_points_per_sample)
        self.point_sampling = point_sampling
        self.features = features or FeatureConfig()
        self.aug = aug or OnTheFlyAug()
        self.base_seed = seed

    def __len__(self) -> int:
        return len(self.files)

    def get_all_totals(self) -> np.ndarray:
        """Return GT total LAI for every sample (used by inverse-frequency
        sample weighting). Reads only the ``total_lai`` scalar from each NPZ
        — slow for large splits; prefer the Zarr backend in that case."""
        out = np.zeros(len(self.files), dtype=np.float32)
        for i, p in enumerate(self.files):
            with np.load(p, allow_pickle=False) as d:
                out[i] = float(d["total_lai"])
        return out

    def __getitem__(self, idx: int):
        path = self.files[idx]
        # Per-sample RNG so workers stay reproducible (seed mixed with idx).
        rng = np.random.default_rng((self.base_seed + idx) & 0xFFFFFFFF)
        with np.load(path, allow_pickle=False) as d:
            xyz_world = d["points_xyz"].astype(np.float32)
            n_returns = d["points_n_returns"] if "points_n_returns" in d.files else None
            return_number = d["points_return_number"] if "points_return_number" in d.files else None
            if self.features.use_number_of_returns and n_returns is None:
                raise RuntimeError(
                    f"FeatureConfig.use_number_of_returns=True but sample {path} "
                    f"has no 'points_n_returns' array. Re-run preprocessing with "
                    f"voxelize.store_number_of_returns: true (and re-pack), or "
                    f"set data.features.use_number_of_returns: false."
                )
            if self.features.use_return_number and return_number is None:
                raise RuntimeError(
                    f"FeatureConfig.use_return_number=True but sample {path} "
                    f"has no 'points_return_number' array. Re-run preprocessing "
                    f"with voxelize.store_return_number: true (and re-pack), or "
                    f"set data.features.use_return_number: false."
                )
            pred_origin = d["prediction_origin_world"].astype(np.float32)
            pred_size = d["prediction_size_m"].astype(np.float32)
            ctx_size = d["context_size_m"].astype(np.float32)
            profile = d["profile_partial_lai"].astype(np.float32)
            total = float(d["total_lai"])
            stand_id = str(d["stand_id"])
            sample_id = str(d["sample_id"])
            canopy_top_bin = int(d["canopy_top_bin"]) if "canopy_top_bin" in d.files else -1
            max_height_m = float(d["max_height_m"]) if "max_height_m" in d.files else float(ctx_size[2])

        # ----- on-the-fly thinning -----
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

        # ----- LAI-cap input: column top bin from all (possibly thinned) points -----
        # Before the yaw rotation (the GT profile belongs to the unrotated
        # footprint) and before the subsample. None unless the cap is on.
        top_bin = _compute_top_bin(
            self.features, xyz_world, pred_origin, pred_size,
            profile.shape[0], max_height_m,
        )

        # ----- on-the-fly yaw rotation around the prediction-footprint center -----
        if self.aug.random_yaw and xyz_world.shape[0] > 0:
            ang = float(rng.uniform(0.0, 360.0))
            center = np.array([
                pred_origin[0] + 0.5 * pred_size[0],
                pred_origin[1] + 0.5 * pred_size[1],
                0.0,
            ], dtype=np.float64)
            xyz_world = rotate_points(xyz_world, ang, center=center)

        # ----- normalize -----
        xyz = normalize_to_footprint(
            xyz_world, pred_origin_world=pred_origin,
            pred_size_m=pred_size, context_size_m=ctx_size,
            max_height_m=max_height_m if max_height_m > 0 else None,
        )

        if self.aug.jitter_enabled and xyz.shape[0] > 0:
            xyz = xyz + rng.normal(0.0, self.aug.jitter_sigma, size=xyz.shape).astype(np.float32)

        # ----- subsample to k -----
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
            pass  # everything zero, mask zero
        elif n >= k:
            if self.point_sampling == "fps":
                sel = farthest_point_sample(xyz, k)
            else:
                sel = random_sample_indices(n, k, rng)
            out_xyz[:] = xyz[sel]
            mask[:] = 1.0
            col = 0
            if self.features.use_xyz:
                feats[:, col:col + 3] = out_xyz
                col += 3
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
                feats[:n, col:col + 3] = xyz
                col += 3
            if self.features.use_number_of_returns and n_returns is not None:
                feats[:n, col] = (n_returns.astype(np.float32) / self.features.n_returns_max).clip(0, 1)
                col += 1
            if self.features.use_return_number and return_number is not None:
                feats[:n, col] = (return_number.astype(np.float32) / self.features.return_number_max).clip(0, 1)
                col += 1

        # ----- optional hand-crafted (Random-Forest-style) feature vector -----
        # Computed from the (possibly augmented) world points so it stays
        # consistent with the point branch; in world meters, independent of the
        # xyz normalization applied above.
        hand_feats = _compute_handcrafted(
            self.features, xyz_world, n_returns, pred_origin, pred_size,
            profile.shape[0], max_height_m,
        )

        item = {
            "xyz":     torch.from_numpy(out_xyz),       # (k, 3)
            "feats":   torch.from_numpy(feats),         # (k, in_channels)
            "mask":    torch.from_numpy(mask),          # (k,)
            "hand_feats": torch.from_numpy(hand_feats), # (handcrafted_dim,) or (0,)
            "profile": torch.from_numpy(profile),       # (n_z,)
            "total":   torch.tensor(total, dtype=torch.float32),
            "canopy_top_bin": torch.tensor(canopy_top_bin, dtype=torch.int64),
            "stand_id": stand_id,
            "sample_id": sample_id,
            "n_points_raw": n,
        }
        if top_bin is not None:
            # Point-derived column top (LAI cap); canopy_top_bin above is label-derived.
            item["top_bin"] = torch.tensor(top_bin, dtype=torch.int64)
        return item


def make_loader(
    files: Sequence[str],
    *,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    pin_memory: bool = True,
    n_points_per_sample: int = 4096,
    point_sampling: str = "random",
    features: FeatureConfig | None = None,
    aug: OnTheFlyAug | None = None,
    seed: int = 1337,
    prefetch_factor: int | None = None,
):
    if not _HAS_TORCH:
        raise ImportError("PyTorch is required for make_loader")
    ds = LAISampleDataset(
        files,
        n_points_per_sample=n_points_per_sample,
        point_sampling=point_sampling,
        features=features,
        aug=aug,
        seed=seed,
    )
    extra: dict = {}
    if num_workers > 0 and prefetch_factor is not None and int(prefetch_factor) > 0:
        extra["prefetch_factor"] = int(prefetch_factor)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=shuffle,
        persistent_workers=num_workers > 0,
        collate_fn=_collate,
        **extra,
    )


def _collate(batch: list[dict]) -> dict:
    keys_tensor = ("xyz", "feats", "mask", "hand_feats", "profile", "total", "canopy_top_bin")
    out: dict = {}
    for k in keys_tensor:
        out[k] = torch.stack([b[k] for b in batch], dim=0)
    out["stand_id"] = [b["stand_id"] for b in batch]
    out["sample_id"] = [b["sample_id"] for b in batch]
    out["n_points_raw"] = torch.tensor([b["n_points_raw"] for b in batch], dtype=torch.int64)
    # LAI-cap input, present only when the dataset computes it (top_bin_min_returns).
    if "top_bin" in batch[0]:
        out["top_bin"] = torch.stack([b["top_bin"] for b in batch], dim=0)
    return out
