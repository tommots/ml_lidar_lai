"""3D-CNN baseline that operates directly on the voxelized 1 m occupancy
and point-count grid for the **context window** of each sample.

Why this model is interesting (docs/DESIGN.md \u00a76.2):
    The output of the model is a value PER z-bin. A 3-D CNN with a few
    blocks of (Conv3d, BN, ReLU) followed by an x/y average-pool over the
    prediction footprint and a 1\u00d71\u00d71 conv along z is the most natural
    architecture for that target shape - the head literally produces one
    scalar per z-bin. Implementation cost: ~150 LOC of stock PyTorch.

Input
-----
A dense float tensor of shape ``(B, C, Cx, Cy, Cz)`` where:
    * ``C`` = 2 by default (occupancy 0/1 + log1p(point_count))
    * ``Cx == Cy == context_size_xy / resolution`` (default 6)
    * ``Cz == context_size_z   / resolution`` (default 6)

No data loader of the package produces this tensor: the datasets return
``xyz/feats/mask`` only, so the model is registered as ``voxel3d_cnn`` but
cannot be trained with the current loaders (docs/DESIGN.md \u00a76.2,
docs/WORKFLOW.md \u00a78.2).

Output
------
``{'profile': (B, n_z), 'total': (B,)}`` - same contract as PointNet++.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from .heads import _activation


def _conv_block(c_in: int, c_out: int, k: int = 3, padding: int = 1, dropout: float = 0.0) -> nn.Module:
    layers: list[nn.Module] = [
        nn.Conv3d(c_in, c_out, kernel_size=k, padding=padding, bias=False),
        nn.BatchNorm3d(c_out),
        nn.ReLU(inplace=True),
    ]
    if dropout > 0:
        layers.append(nn.Dropout3d(dropout))
    return nn.Sequential(*layers)


class Voxel3DCNN(nn.Module):
    """Small 3D-CNN with a per-z-bin output head.

    Layout (defaults):
        in (B, C, 6, 6, 6)
        -> conv3d C\u219232  -> conv3d 32\u219264
        -> conv3d 64\u2192128 -> conv3d 128\u2192128
        -> AvgPool3d over xy only (preserve z)
        -> 1x1x1 Conv3d -> n_z scalars per z position
        -> select the central prediction footprint along z, sum -> (B, n_z)
    """

    def __init__(
        self,
        in_channels: int,
        n_z: int,
        context_size_xy: int,
        context_size_z: int,
        prediction_size_xy: int,
        prediction_size_z: int,
        channels: Sequence[int] = (32, 64, 128, 128),
        dropout: float = 0.0,
        head_activation: str = "softplus",
        separate_total_head: bool = False,
    ):
        super().__init__()
        self.context_size_xy = context_size_xy
        self.context_size_z = context_size_z
        self.prediction_size_xy = prediction_size_xy
        self.prediction_size_z = prediction_size_z
        self.n_z = n_z

        c = in_channels
        blocks: list[nn.Module] = []
        for c_out in channels:
            blocks.append(_conv_block(c, c_out, k=3, padding=1, dropout=dropout))
            c = c_out
        self.encoder = nn.Sequential(*blocks)

        # Crop+reduce: pool over the (xy) prediction footprint, then take the
        # bottom-aligned z slab of length prediction_size_z and project per bin.
        self.pred_proj = nn.Conv3d(c, 1, kernel_size=1)
        self.profile_act = _activation(head_activation)
        self.separate_total_head = separate_total_head
        if separate_total_head:
            self.total_proj = nn.Sequential(
                nn.AdaptiveAvgPool3d(1), nn.Flatten(),
                nn.Linear(c, c // 2), nn.ReLU(inplace=True),
                nn.Linear(c // 2, 1),
            )
            self.total_act = _activation(head_activation)

    def forward(self, vox: torch.Tensor) -> dict:
        """vox: (B, C, Cx, Cy, Cz)."""
        if vox.ndim != 5:
            raise ValueError(f"voxel input must be 5D, got shape {tuple(vox.shape)}")
        f = self.encoder(vox)                                  # (B, C', Cx, Cy, Cz)
        # Crop the central xy prediction footprint
        Cx = self.context_size_xy
        Cz = self.context_size_z
        Px = self.prediction_size_xy
        Pz = self.prediction_size_z
        pad_xy = (Cx - Px) // 2
        f_xy = f[:, :, pad_xy:pad_xy + Px, pad_xy:pad_xy + Px, :Pz]    # (B, C', Px, Px, Pz)
        # Pool over xy of the prediction footprint -> (B, C', 1, 1, Pz)
        pooled = f_xy.mean(dim=(2, 3), keepdim=True)
        # 1x1x1 conv -> 1 scalar per z -> (B, 1, 1, 1, Pz)
        out = self.pred_proj(pooled).view(vox.size(0), Pz)
        profile = self.profile_act(out)
        if self.separate_total_head:
            total = self.total_act(self.total_proj(f).squeeze(-1))
        else:
            total = profile.sum(dim=-1)
        return {"profile": profile, "total": total}


def build_voxel_cnn(cfg_dict: dict, n_z: int) -> Voxel3DCNN:
    return Voxel3DCNN(
        in_channels=int(cfg_dict.get("in_channels", 2)),
        n_z=int(n_z),
        context_size_xy=int(cfg_dict["context_size_xy"]),
        context_size_z=int(cfg_dict["context_size_z"]),
        prediction_size_xy=int(cfg_dict["prediction_size_xy"]),
        prediction_size_z=int(cfg_dict["prediction_size_z"]),
        channels=tuple(cfg_dict.get("channels", (32, 64, 128, 128))),
        dropout=float(cfg_dict.get("dropout", 0.0)),
        head_activation=str(cfg_dict.get("head_activation", "softplus")),
        separate_total_head=bool(cfg_dict.get("separate_total_head", False)),
    )
