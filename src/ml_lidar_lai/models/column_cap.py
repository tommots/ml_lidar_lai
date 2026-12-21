"""LAI cap: no leaf area above the highest occupied height bin of a footprint column.

Every model predicts partial LAI per 2 m height bin of the 2 x 2 m prediction
footprint. Leaf area can only sit where the laser found something, so the LAI cap
forces every bin above the highest bin that holds returns in the footprint column
to zero. It removes the small amounts of LAI the models otherwise leak into empty
bins above the canopy.

Rule (one definition for synthetic and ECOSENSE samples; both store ``points_xyz``
in the sample frame, z above the sample's ground):

    top_bin = highest z-bin k, z in [z0 + k*dz, z0 + (k+1)*dz), that holds
              >= min_returns of all the sample's points (before the
              n_points_per_sample subsample) inside the half-open prediction
              footprint [x0, x0 + sx) x [y0, y0 + sy); -1 if no bin qualifies
    capped profile[k] = profile[k] * 1[k <= top_bin]      (top_bin = -1 -> all 0)

The footprint mask and the z binning are those of the hand-crafted descriptor
(:func:`ml_lidar_lai.models.baselines.handcrafted_feature_vector` and its
``_z_bin_counts``), so ``top_bin = max{k : count_z{k} >= min_returns}`` of the
Random Forest / Feature-MLP features. Like those count features, points below z0 or
above the column top are clamped into the lowest / highest bin.

How the cap reaches each model family
-------------------------------------
* Neural models (every encoder / head built by :func:`ml_lidar_lai.models.build_model`):
  ``build_model`` attaches the parsed ``model.column_cap`` block to the module
  (:func:`attach_column_cap`), the datasets return ``top_bin`` per sample when
  :class:`ml_lidar_lai.data.dataset.FeatureConfig.top_bin_min_returns` is set, and
  :func:`ml_lidar_lai.models.forward_model` applies :func:`apply_column_cap` right
  after the forward pass. The training loss, the validation, the synthetic test
  evaluation and the ECOSENSE inference therefore all see the capped
  profile, and total = sum(capped profile). (A head built with
  ``separate_total_head: true``, used by no run so far, keeps its own total, set to 0
  when ``top_bin == -1``, like the Random Forest.)
* Random Forest (:class:`ml_lidar_lai.models.baselines.RandomForestFeatureBaseline`):
  capped after prediction with :func:`cap_profile_np`; the total stays the
  total-forest prediction and is set to 0 when ``top_bin == -1``.

Configuration
-------------
    train configs          model.column_cap:                    {enabled, min_returns}
    Random-Forest configs  baselines.random_forest.column_cap:  {enabled, min_returns}

Absent or ``enabled: false`` is the identity: every model then produces its
uncapped predictions.

Inputs -> outputs
-----------------
    column_cap_from_cfg(block)                     {enabled, min_returns} | None -> ColumnCapConfig
    top_bin_min_returns_from_model_cfg(model_cfg)  model block -> int | None (dataset knob)
    column_top_bin(xyz, pred_origin, pred_size, n_z=, dz=, min_returns=)   -> int
    cap_profile_np(profile, top_bin)               (n_z,) or (B, n_z) array -> capped copy
    column_cap_mask(top_bin, n_z)                  (B,) tensor -> (B, n_z) bool, k <= top_bin
    apply_column_cap(out, top_bin, separate_total=) model output dict -> capped dict
    attach_column_cap(model, model_cfg)            sets model.column_cap (+ separate-total flag)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

import numpy as np
import torch
import torch.nn as nn

from .baselines import _z_bin_counts

_ALLOWED_KEYS = frozenset({"enabled", "min_returns"})


# --------------------------------------------------------------------------- #
# configuration                                                               #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class ColumnCapConfig:
    """Settings of the LAI cap (``{enabled, min_returns}`` config block)."""

    enabled: bool = False
    min_returns: int = 3

    def __post_init__(self) -> None:
        if int(self.min_returns) < 1:
            raise ValueError(f"column_cap.min_returns must be >= 1, got {self.min_returns}")

    def to_dict(self) -> dict[str, Any]:
        """Plain dict for YAML / JSON (``{enabled: bool, min_returns: int}``)."""
        return {"enabled": bool(self.enabled), "min_returns": int(self.min_returns)}

    def effective(self) -> tuple[bool, Optional[int]]:
        """What actually changes predictions: ``(enabled, min_returns or None)``."""
        return (bool(self.enabled), int(self.min_returns) if self.enabled else None)


def column_cap_from_cfg(block: Optional[Mapping[str, Any]]) -> ColumnCapConfig:
    """Parse a ``column_cap`` block. ``None`` (key absent) means disabled.

    Unknown keys raise, so a typo such as ``enable: true`` cannot silently leave the
    cap off.
    """
    if block is None:
        return ColumnCapConfig()
    if not isinstance(block, Mapping):
        raise TypeError(
            f"column_cap must be a mapping {{enabled: bool, min_returns: int}}, got {block!r}"
        )
    unknown = set(block) - _ALLOWED_KEYS
    if unknown:
        raise ValueError(
            f"unknown column_cap key(s) {sorted(unknown)}; allowed: {sorted(_ALLOWED_KEYS)}"
        )
    enabled = block.get("enabled", False)
    if not isinstance(enabled, (bool, np.bool_)):
        raise TypeError(f"column_cap.enabled must be true/false, got {enabled!r}")
    min_returns = block.get("min_returns", 3)
    if isinstance(min_returns, bool) or int(min_returns) != min_returns:
        raise TypeError(f"column_cap.min_returns must be an integer, got {min_returns!r}")
    return ColumnCapConfig(enabled=bool(enabled), min_returns=int(min_returns))


def column_cap_from_model_cfg(model_cfg: Optional[Mapping[str, Any]]) -> ColumnCapConfig:
    """The LAI cap of a train config's ``model:`` block (``model.column_cap``)."""
    return column_cap_from_cfg((model_cfg or {}).get("column_cap"))


def top_bin_min_returns_from_model_cfg(model_cfg: Optional[Mapping[str, Any]]) -> Optional[int]:
    """``min_returns`` when the model's cap is on, else ``None``.

    This is the value for ``FeatureConfig.top_bin_min_returns``: the datasets compute
    and return ``top_bin`` only when it is set, so a disabled cap costs nothing.
    """
    cap = column_cap_from_model_cfg(model_cfg)
    return int(cap.min_returns) if cap.enabled else None


# --------------------------------------------------------------------------- #
# top bin (numpy, per sample)                                                 #
# --------------------------------------------------------------------------- #

def column_top_bin(
    xyz: np.ndarray,
    pred_origin: np.ndarray,
    pred_size: np.ndarray,
    *,
    n_z: int,
    dz: float,
    min_returns: int = 3,
    z0: float = 0.0,
) -> int:
    """Highest z-bin holding ``>= min_returns`` points in the footprint column.

    ``xyz`` are all the sample's points (N, 3) in the sample frame (meters);
    ``pred_origin`` / ``pred_size`` the prediction footprint (only x, y are used).
    The footprint mask is half-open, ``[x0, x0 + sx) x [y0, y0 + sy)``, and the
    binning is :func:`ml_lidar_lai.models.baselines._z_bin_counts`, both exactly as
    in the hand-crafted descriptor. Returns -1 when no bin qualifies (no points in
    the footprint, or every bin below ``min_returns``).
    """
    if xyz.shape[0] == 0:
        return -1
    o = pred_origin
    sz = pred_size
    m = (
        (xyz[:, 0] >= o[0]) & (xyz[:, 0] < o[0] + sz[0])
        & (xyz[:, 1] >= o[1]) & (xyz[:, 1] < o[1] + sz[1])
    )
    z = xyz[m, 2]
    if z.size == 0:
        return -1
    counts = _z_bin_counts(z, int(n_z), z0, dz)
    ok = np.flatnonzero(counts >= int(min_returns))
    return int(ok[-1]) if ok.size else -1


def cap_profile_np(profile: np.ndarray, top_bin) -> np.ndarray:
    """Zero every bin above ``top_bin`` (numpy). Returns a new array.

    ``profile`` is ``(n_z,)`` with an int ``top_bin``, or ``(B, n_z)`` with a ``(B,)``
    array of top bins. ``top_bin = -1`` zeroes the whole profile.
    """
    prof = np.asarray(profile)
    tb = np.asarray(top_bin, dtype=np.int64)
    keep = np.arange(prof.shape[-1], dtype=np.int64) <= tb[..., None]
    return np.where(keep, prof, np.zeros((), dtype=prof.dtype)).astype(prof.dtype, copy=False)


# --------------------------------------------------------------------------- #
# neural models (torch, per batch)                                            #
# --------------------------------------------------------------------------- #

def column_cap_mask(top_bin: torch.Tensor, n_z: int) -> torch.Tensor:
    """``(B,)`` top bins -> ``(B, n_z)`` bool mask, True where bin k <= top_bin."""
    k = torch.arange(int(n_z), device=top_bin.device)
    return k.unsqueeze(0) <= top_bin.to(torch.long).unsqueeze(-1)


def apply_column_cap(
    out: Mapping[str, torch.Tensor],
    top_bin: torch.Tensor,
    *,
    separate_total: bool = False,
) -> dict[str, torch.Tensor]:
    """Cap a model's output dict; returns a new dict, ``out`` is not modified.

    For ``profile`` and, when present, the fusion auxiliary head's ``aux_profile``:
    bins above ``top_bin`` become 0 (``masked_fill``, so they also get zero gradient)
    and the matching total becomes the sum of the capped profile. A head that
    predicts its total separately (``separate_total_head: true``) keeps that total,
    set to 0 where ``top_bin == -1``, the rule of the Random Forest. Every other key
    passes through unchanged.
    """
    capped = dict(out)
    for prefix in ("", "aux_"):
        p_key, t_key = f"{prefix}profile", f"{prefix}total"
        prof = out.get(p_key)
        if prof is None:
            continue
        tb = top_bin.to(device=prof.device)
        if tb.dim() != 1 or tb.shape[0] != prof.shape[0]:
            raise ValueError(
                f"top_bin must have shape ({prof.shape[0]},) to cap {p_key} of shape "
                f"{tuple(prof.shape)}, got {tuple(tb.shape)}"
            )
        keep = column_cap_mask(tb, prof.shape[-1])
        prof_c = prof.masked_fill(~keep, 0.0)
        capped[p_key] = prof_c
        if separate_total and t_key in out:
            capped[t_key] = out[t_key].masked_fill(tb < 0, 0.0)
        else:
            capped[t_key] = prof_c.sum(dim=-1)
    return capped


def has_separate_total(model: nn.Module) -> bool:
    """True if any head of ``model`` predicts the total separately from the profile."""
    return any(bool(getattr(m, "separate_total_head", False)) for m in model.modules())


def attach_column_cap(model: nn.Module, model_cfg: Optional[Mapping[str, Any]]) -> nn.Module:
    """Attach the parsed ``model.column_cap`` block to a freshly built model.

    Plain attributes, not parameters or buffers, so ``state_dict`` and every
    checkpoint are unaffected. Read by :func:`ml_lidar_lai.models.forward_model`.
    """
    model.column_cap = column_cap_from_model_cfg(model_cfg)
    model.column_cap_separate_total = has_separate_total(model)
    return model


def describe(cap: ColumnCapConfig) -> str:
    """One-line log description of a cap setting."""
    if not cap.enabled:
        return "LAI cap off"
    return (f"LAI cap ON: no LAI above the highest 2 m bin with >= {cap.min_returns} "
            f"returns in the footprint column")


__all__ = [
    "ColumnCapConfig",
    "column_cap_from_cfg",
    "column_cap_from_model_cfg",
    "top_bin_min_returns_from_model_cfg",
    "column_top_bin",
    "cap_profile_np",
    "column_cap_mask",
    "apply_column_cap",
    "has_separate_total",
    "attach_column_cap",
    "describe",
]
