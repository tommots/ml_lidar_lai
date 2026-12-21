"""PointNeXt-S - a faithful but compact implementation of the PointNeXt
encoder family (Qian et al., NeurIPS 2022) in pure PyTorch.

Differences vs. the original repo:
  * No compiled CUDA ops; we reuse the chunked ball-query and FPS from
    ``models.pointnet2`` (docs/DESIGN.md \u00a710).
  * Only the **encoder** is implemented (we keep the LAI head from
    ``heads.build_head``). PointNeXt's segmentation decoder is not needed
    for our regression task.
  * "InvResMLP" blocks: per-stage residual MLPs around grouped neighbor
    features, exactly as in the paper. The "S" (small) variant uses
    1 InvResMLP per stage and a width multiplier of 1.

This module is **interchangeable** with PointNet2LAI: same forward
signature ``model(xyz, feats, mask) -> {'profile', 'total'}``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import torch
import torch.nn as nn

from .heads import build_head
from .pointnet2 import (
    BALL_QUERY_CHUNK,
    ball_query,
    farthest_point_sample,
    gather_xyz,
    group_features,
)


# --------------------------------------------------------------------------- #
# building blocks                                                             #
# --------------------------------------------------------------------------- #


def _conv1d_bn_relu(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, 1, bias=False),
        nn.BatchNorm1d(c_out),
        nn.ReLU(inplace=True),
    )


def _conv2d_bn_relu(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class SetAbstractionPNX(nn.Module):
    """Down-sampling Set Abstraction with a stronger MLP (PointNeXt SA)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        npoint: int,
        radius: float,
        nsample: int,
    ):
        super().__init__()
        self.npoint = npoint
        self.radius = radius
        self.nsample = nsample
        # Per-point MLP: input is (relative xyz + grouped features) -> out_channels
        self.mlp = nn.Sequential(
            _conv2d_bn_relu(in_channels + 3, out_channels),
            _conv2d_bn_relu(out_channels, out_channels),
        )
        self.out_channels = out_channels

    def forward(self, xyz, feats, mask):
        B = xyz.shape[0]
        # FPS centroids
        idx = farthest_point_sample(xyz, self.npoint, mask=mask)
        new_xyz = gather_xyz(xyz, idx)
        # Neighbor index
        nb = ball_query(new_xyz, xyz, self.radius, self.nsample, mask=mask,
                        chunk_size=BALL_QUERY_CHUNK)
        grouped_xyz = group_features(xyz, nb) - new_xyz.unsqueeze(2)         # (B, S, K, 3)
        if feats is not None:
            grouped_feat = group_features(feats, nb)                          # (B, S, K, C)
            grouped = torch.cat([grouped_xyz, grouped_feat], dim=-1)
        else:
            grouped = grouped_xyz
        x = grouped.permute(0, 3, 1, 2).contiguous()                          # (B, C', S, K)
        x = self.mlp(x).max(dim=-1).values                                    # (B, out, S)
        new_feats = x.transpose(1, 2).contiguous()
        new_mask = torch.ones(B, self.npoint, device=xyz.device, dtype=xyz.dtype)
        return new_xyz, new_feats, new_mask


class InvResMLP(nn.Module):
    """Inverted-Residual MLP block (PointNeXt).

    For each centroid, gather its `nsample` neighbors at `radius` and apply
    ``[Conv2d(C, expand*C), Conv2d(expand*C, C)]`` along the neighbor
    dimension followed by max-pool, with a residual shortcut.
    """

    def __init__(self, channels: int, radius: float, nsample: int, expansion: int = 4):
        super().__init__()
        self.radius = radius
        self.nsample = nsample
        c = channels
        e = c * expansion
        self.mlp = nn.Sequential(
            _conv2d_bn_relu(c + 3, e),
            _conv2d_bn_relu(e, c),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, xyz, feats, mask):
        nb = ball_query(xyz, xyz, self.radius, self.nsample, mask=mask,
                        chunk_size=BALL_QUERY_CHUNK)
        grouped_xyz = group_features(xyz, nb) - xyz.unsqueeze(2)              # (B, N, K, 3)
        grouped_feat = group_features(feats, nb)                              # (B, N, K, C)
        grouped = torch.cat([grouped_xyz, grouped_feat], dim=-1)              # (B, N, K, C+3)
        x = grouped.permute(0, 3, 1, 2).contiguous()                          # (B, C+3, N, K)
        x = self.mlp(x).max(dim=-1).values                                    # (B, C, N)
        x = x.transpose(1, 2).contiguous()                                    # (B, N, C)
        out = self.act(feats + x)
        return out


# --------------------------------------------------------------------------- #
# whole model                                                                 #
# --------------------------------------------------------------------------- #


@dataclass
class PointNeXtConfig:
    in_channels: int
    n_z: int
    stages: list[dict] = field(default_factory=list)
    """Each stage dict: {npoint, radius, nsample, out_channels, n_blocks, block_radius, block_nsample}"""
    global_mlp: list[int] = field(default_factory=list)
    head: dict | None = None


class PointNeXtSLAI(nn.Module):
    def __init__(self, cfg: PointNeXtConfig):
        super().__init__()
        self.cfg = cfg
        # Optional first stem to lift in_channels -> stem_dim (use first stage's out_channels // 2)
        c = cfg.in_channels
        self.stages = nn.ModuleList()
        for st in cfg.stages:
            sa = SetAbstractionPNX(
                in_channels=c, out_channels=int(st["out_channels"]),
                npoint=int(st["npoint"]), radius=float(st["radius"]),
                nsample=int(st["nsample"]),
            )
            blocks = nn.ModuleList()
            for _ in range(int(st.get("n_blocks", 1))):
                blocks.append(InvResMLP(
                    channels=int(st["out_channels"]),
                    radius=float(st.get("block_radius", st["radius"])),
                    nsample=int(st.get("block_nsample", st["nsample"])),
                    expansion=int(st.get("expansion", 4)),
                ))
            self.stages.append(nn.ModuleDict({"sa": sa, "blocks": blocks}))
            c = int(st["out_channels"])

        gmlp = cfg.global_mlp or [c, c]
        layers: list[nn.Module] = []
        c_in = c
        for c_out in gmlp:
            layers += [nn.Linear(c_in, c_out), nn.BatchNorm1d(c_out), nn.ReLU(inplace=True)]
            c_in = c_out
        self.global_mlp = nn.Sequential(*layers)
        self.head = build_head(c_in, cfg.n_z, cfg.head)

    def forward(self, xyz: torch.Tensor, feats: torch.Tensor, mask: torch.Tensor) -> dict:
        cur_xyz, cur_feats, cur_mask = xyz, feats, mask
        for stage in self.stages:
            cur_xyz, cur_feats, cur_mask = stage["sa"](cur_xyz, cur_feats, cur_mask)
            for block in stage["blocks"]:
                cur_feats = block(cur_xyz, cur_feats, cur_mask)
        global_feat = cur_feats.max(dim=1).values                             # (B, C)
        global_feat = self.global_mlp(global_feat)
        return self.head(global_feat)


def build_pointnext(cfg_dict: dict, n_z: int) -> PointNeXtSLAI:
    cfg = PointNeXtConfig(
        in_channels=int(cfg_dict["in_channels"]),
        n_z=int(n_z),
        stages=list(cfg_dict["stages"]),
        global_mlp=list(cfg_dict.get("global_mlp", [])),
        head=dict(cfg_dict.get("head", {"name": "mlp"})),
    )
    return PointNeXtSLAI(cfg)
