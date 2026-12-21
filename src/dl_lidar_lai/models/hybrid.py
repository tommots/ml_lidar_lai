"""Hybrid model: PointNet++ encoder + per-z-slab pooling + 1-D head.

Idea (docs/DESIGN.md \u00a76.2):
    A pure point-cloud encoder is great at capturing local geometry but
    its global pool (max over all SA-output points) collapses *all*
    z-information into a single feature vector. The head then has to
    "untangle" the z-axis from this single vector. We instead keep the
    per-point feature tensor after the last SA stage, bin those points
    along z into n_z slabs, max-pool within each slab, and feed the
    resulting (B, n_z, C) tensor through a 1-D head (Conv1d-along-z).

This makes the inductive bias "the n-th output bin should depend mostly
on the points whose height falls into that bin" structurally explicit.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn

from .heads import _activation
from .pointnet2 import PointNet2Config, SetAbstraction


# --------------------------------------------------------------------------- #
# z-binned 1-D head                                                           #
# --------------------------------------------------------------------------- #


class Conv1dZHead(nn.Module):
    """Per-z-bin 1-D head.

    Input:  (B, n_z, C)
    Output: {'profile': (B, n_z), 'total': (B,)}.
    """

    def __init__(self, c_in: int, n_z: int, hidden=(128, 64), activation: str = "softplus",
                 separate_total_head: bool = False):
        super().__init__()
        layers: list[nn.Module] = []
        c = c_in
        for h in hidden:
            layers += [nn.Conv1d(c, h, 1), nn.BatchNorm1d(h), nn.ReLU(inplace=True)]
            c = h
        self.trunk = nn.Sequential(*layers)
        self.proj = nn.Conv1d(c, 1, 1)
        self.profile_act = _activation(activation)
        self.separate_total_head = separate_total_head
        if separate_total_head:
            self.total_head = nn.Sequential(
                nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                nn.Linear(c, c // 2), nn.ReLU(inplace=True),
                nn.Linear(c // 2, 1),
            )
            self.total_act = _activation(activation)

    def forward(self, x: torch.Tensor) -> dict:
        # x: (B, n_z, C)  -> (B, C, n_z)
        h = self.trunk(x.transpose(1, 2).contiguous())
        profile = self.profile_act(self.proj(h).squeeze(1))                    # (B, n_z)
        if self.separate_total_head:
            total = self.total_act(self.total_head(h).squeeze(-1))
        else:
            total = profile.sum(dim=-1)
        return {"profile": profile, "total": total}


# --------------------------------------------------------------------------- #
# Hybrid model                                                                #
# --------------------------------------------------------------------------- #


@dataclass
class HybridConfig:
    in_channels: int
    n_z: int
    sa_layers: list[dict] = field(default_factory=list)
    head_hidden: list[int] = field(default_factory=lambda: [128, 64])
    head_activation: str = "softplus"
    separate_total_head: bool = False
    z_min: float = 0.0
    z_max: float = 30.0


def _z_slab_pool(xyz: torch.Tensor, feats: torch.Tensor, mask: torch.Tensor,
                 n_z: int, z_min: float, z_max: float) -> torch.Tensor:
    """Bin points along z and max-pool features per slab.

    xyz:   (B, N, 3)
    feats: (B, N, C)
    mask:  (B, N) - 1 for real, 0 for padding
    -> (B, n_z, C)
    """
    B, N, C = feats.shape
    device = feats.device
    z = xyz[..., 2]
    bin_idx = ((z - z_min) / (z_max - z_min) * n_z).clamp(0, n_z - 1).long()   # (B, N)
    # Set padded points to bin -1 so we can ignore them via a very negative fill.
    bin_idx = torch.where(mask > 0, bin_idx, torch.full_like(bin_idx, -1))
    out = feats.new_full((B, n_z, C), float("-inf"))
    # scatter-max via a Python loop over slabs; n_z is small (~30) so this is cheap.
    for k in range(n_z):
        sel = (bin_idx == k).unsqueeze(-1)                                     # (B, N, 1)
        masked = torch.where(sel, feats, feats.new_full((), float("-inf")))
        out[:, k, :] = masked.max(dim=1).values
    out = torch.where(torch.isfinite(out), out, torch.zeros_like(out))
    return out


class HybridPN2Z(nn.Module):
    def __init__(self, cfg: HybridConfig):
        super().__init__()
        self.cfg = cfg
        # Re-use PN++ SA stages
        sa_modules: list[SetAbstraction] = []
        in_c = cfg.in_channels
        for layer in cfg.sa_layers:
            sa = SetAbstraction(
                in_channels=in_c,
                npoint=int(layer["npoint"]),
                radius=float(layer["radius"]),
                nsample=int(layer["nsample"]),
                mlp=list(layer["mlp"]),
            )
            sa_modules.append(sa)
            in_c = int(layer["mlp"][-1])
        self.sa_modules = nn.ModuleList(sa_modules)
        self.head = Conv1dZHead(
            c_in=in_c, n_z=cfg.n_z,
            hidden=tuple(cfg.head_hidden),
            activation=cfg.head_activation,
            separate_total_head=cfg.separate_total_head,
        )

    def forward(self, xyz: torch.Tensor, feats: torch.Tensor, mask: torch.Tensor) -> dict:
        cur_xyz, cur_feats, cur_mask = xyz, feats, mask
        for sa in self.sa_modules:
            cur_xyz, cur_feats, cur_mask = sa(cur_xyz, cur_feats, cur_mask)
        z_feats = _z_slab_pool(
            cur_xyz, cur_feats, cur_mask,
            n_z=self.cfg.n_z, z_min=self.cfg.z_min, z_max=self.cfg.z_max,
        )
        return self.head(z_feats)


def build_hybrid(cfg_dict: dict, n_z: int) -> HybridPN2Z:
    cfg = HybridConfig(
        in_channels=int(cfg_dict["in_channels"]),
        n_z=int(n_z),
        sa_layers=list(cfg_dict["sa_layers"]),
        head_hidden=list(cfg_dict.get("head_hidden", [128, 64])),
        head_activation=str(cfg_dict.get("head_activation", "softplus")),
        separate_total_head=bool(cfg_dict.get("separate_total_head", False)),
        z_min=float(cfg_dict.get("z_min", 0.0)),
        z_max=float(cfg_dict.get("z_max", 30.0)),
    )
    return HybridPN2Z(cfg)
