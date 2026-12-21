"""Hand-crafted-feature MLP (diagnostic transferability ablation).

This model deliberately **ignores the raw points** and predicts LAI purely
from the per-sample hand-crafted feature vector that the Random-Forest
baseline uses (height percentiles, z-bin counts, vertical entropy,
multi-return fraction, ...). It is the learned analogue of the Random Forest
and exists to answer one question:

    *Is the synthetic-to-real domain gap driven by the raw-point branch, or by
    the information content of the features themselves?*

If this MLP transfers to the real (ecosense) data as well as the Random Forest
while the point-cloud models do not, the gap is attributable to the raw-point
representation (the encoder latching onto synthetic-specific sampling cues),
not to missing information — which in turn motivates fusing the hand-crafted
features into the point models (PointNet++ ``fuse_handcrafted: true``).

Requires ``data.features.use_handcrafted: true`` so each batch carries the
``hand_feats`` tensor (the training pipeline auto-enables this when the model
is selected). Output signature matches every other model:
``forward(xyz, feats, mask, hand_feats) -> {'profile', 'total'}``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import torch
import torch.nn as nn

from .baselines import handcrafted_feature_dim
from .heads import build_head


@dataclass
class FeatureMLPConfig:
    n_z: int
    hidden: list[int] = field(default_factory=lambda: [256, 256, 128])
    in_dim: int | None = None              # defaults to handcrafted_feature_dim(n_z)
    head_cfg: dict | None = None
    head_activation: str = "softplus"
    separate_total_head: bool = False


class FeatureMLPLAI(nn.Module):
    """MLP over the hand-crafted feature vector (no point encoder)."""

    # Signals the training/eval forward helper to pass ``hand_feats``.
    wants_hand_feats = True

    def __init__(self, cfg: FeatureMLPConfig):
        super().__init__()
        self.cfg = cfg
        in_dim = int(cfg.in_dim) if cfg.in_dim else handcrafted_feature_dim(cfg.n_z)
        self.in_dim = in_dim
        # Input BatchNorm standardizes the wildly different feature scales
        # (point counts in the thousands vs. entropy ~O(1)).
        layers: list[nn.Module] = [nn.BatchNorm1d(in_dim)]
        c = in_dim
        for h in cfg.hidden:
            layers += [nn.Linear(c, h), nn.BatchNorm1d(h), nn.ReLU(inplace=True)]
            c = h
        self.trunk = nn.Sequential(*layers)

        head_cfg = dict(cfg.head_cfg or {"name": "mlp"})
        head_cfg.setdefault("activation", cfg.head_activation)
        head_cfg.setdefault("separate_total_head", cfg.separate_total_head)
        self.head = build_head(in_dim=c, n_z=cfg.n_z, head_cfg=head_cfg)

    def forward(
        self,
        xyz: torch.Tensor,
        feats: torch.Tensor,
        mask: torch.Tensor,
        hand_feats: torch.Tensor | None = None,
    ) -> dict:
        if hand_feats is None or hand_feats.shape[-1] != self.in_dim:
            raise RuntimeError(
                "feature_mlp requires the hand-crafted feature vector. Set "
                "data.features.use_handcrafted: true so each batch carries a "
                f"'hand_feats' tensor of width {self.in_dim}."
            )
        g = self.trunk(hand_feats)
        return self.head(g)


def build_feature_mlp(cfg_dict: dict, n_z: int) -> FeatureMLPLAI:
    cfg = FeatureMLPConfig(
        n_z=int(n_z),
        hidden=list(cfg_dict.get("hidden", [256, 256, 128])),
        in_dim=cfg_dict.get("in_dim"),
        head_cfg=cfg_dict.get("head"),
        head_activation=str(cfg_dict.get("head_activation", "softplus")),
        separate_total_head=bool(cfg_dict.get("separate_total_head", False)),
    )
    return FeatureMLPLAI(cfg)
