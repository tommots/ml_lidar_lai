"""Loss functions for the joint profile + total LAI regression.

Tall-column refactor: when canopy_top_mask is enabled, vertical bins
above the per-sample canopy top contribute with a small weight so the
model is not overwhelmed by the (mostly empty) high-altitude bins.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class CanopyTopMaskConfig:
    enabled: bool = False
    above_weight: float = 0.05
    eps: float = 1.0e-6  # bins with GT > eps count as canopy when computing top per batch


@dataclass
class LossConfig:
    kind: str = "huber"            # 'mse' | 'huber'
    huber_delta: float = 0.2
    weight_profile: float = 1.0
    weight_total: float = 1.0
    # Compute the elementwise loss in log1p-space (i.e. compare
    # log1p(pred) vs log1p(gt)) for the corresponding term. This counteracts
    # range collapse on long-tailed LAI distributions: a fixed absolute error
    # at high LAI gets a smaller weight, so the optimizer is no longer paid
    # to predict the per-batch mean.
    total_log_space: bool = False
    profile_log_space: bool = False
    canopy_top_mask: CanopyTopMaskConfig = field(default_factory=CanopyTopMaskConfig)


def _maybe_log1p(x: torch.Tensor, enabled: bool) -> torch.Tensor:
    if not enabled:
        return x
    # `softplus`-headed predictions are non-negative, but tiny negatives can
    # still appear under AMP. Clamp at 0 before log1p to keep the loss real.
    return torch.log1p(x.clamp_min(0.0))


class CombinedLAILoss(nn.Module):
    """``L = w_profile * loss(profile) + w_total * loss(total)``."""

    def __init__(self, cfg: LossConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.kind == "mse":
            self._elem = lambda a, b: F.mse_loss(a, b, reduction="none")
        elif cfg.kind == "huber":
            self._elem = lambda a, b: F.huber_loss(a, b, reduction="none", delta=cfg.huber_delta)
        else:
            raise ValueError(f"unknown loss kind {cfg.kind!r}")

    def forward(
        self,
        pred_profile: torch.Tensor,            # (B, n_z)
        pred_total: torch.Tensor,              # (B,)
        gt_profile: torch.Tensor,              # (B, n_z)
        gt_total: torch.Tensor,                # (B,)
        canopy_top_bin: torch.Tensor | None = None,  # (B,) int64; -1 = empty
    ) -> dict:
        per_bin = self._elem(
            _maybe_log1p(pred_profile, self.cfg.profile_log_space),
            _maybe_log1p(gt_profile,   self.cfg.profile_log_space),
        )  # (B, n_z)

        if self.cfg.canopy_top_mask.enabled:
            B, n_z = per_bin.shape
            device = per_bin.device
            if canopy_top_bin is None:
                gt_pos = gt_profile > self.cfg.canopy_top_mask.eps
                top = torch.where(
                    gt_pos.any(dim=1),
                    n_z - 1 - gt_pos.flip(dims=[1]).float().argmax(dim=1),
                    torch.full((B,), -1, device=device, dtype=torch.long),
                )
            else:
                top = canopy_top_bin.to(device=device, dtype=torch.long)
            zs = torch.arange(n_z, device=device).unsqueeze(0)         # (1, n_z)
            inside = zs <= top.unsqueeze(1)                            # (B, n_z)
            w = torch.where(
                inside,
                torch.ones((), device=device),
                torch.full((), float(self.cfg.canopy_top_mask.above_weight), device=device),
            )
            l_profile = (per_bin * w).sum() / w.sum().clamp_min(1.0)
        else:
            l_profile = per_bin.mean()

        l_total = self._elem(
            _maybe_log1p(pred_total, self.cfg.total_log_space),
            _maybe_log1p(gt_total,   self.cfg.total_log_space),
        ).mean()
        l = self.cfg.weight_profile * l_profile + self.cfg.weight_total * l_total
        return {"loss": l, "loss_profile": l_profile.detach(), "loss_total": l_total.detach()}


def loss_from_config(cfg_dict: dict) -> CombinedLAILoss:
    ct = cfg_dict.get("canopy_top_mask") or {}
    return CombinedLAILoss(LossConfig(
        kind=str(cfg_dict.get("kind", "huber")),
        huber_delta=float(cfg_dict.get("huber_delta", 0.2)),
        weight_profile=float(cfg_dict.get("weight_profile", 1.0)),
        weight_total=float(cfg_dict.get("weight_total", 1.0)),
        total_log_space=bool(cfg_dict.get("total_log_space", False)),
        profile_log_space=bool(cfg_dict.get("profile_log_space", False)),
        canopy_top_mask=CanopyTopMaskConfig(
            enabled=bool(ct.get("enabled", False)),
            above_weight=float(ct.get("above_weight", 0.05)),
            eps=float(ct.get("eps", 1.0e-6)),
        ),
    ))
