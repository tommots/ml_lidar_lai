"""Vanilla PointNet (Qi et al., 2017, *PointNet: Deep Learning on Point Sets
for 3D Classification and Segmentation*), implemented in pure PyTorch as a
**flat** (non-hierarchical) reference encoder for the LAI task.

Why this model is here
----------------------
PointNet++ (``models/pointnet2.py``) is the project default. Its key
ingredient is the *hierarchical* set-abstraction stack that captures local
neighborhoods at growing radii. Vanilla PointNet is the natural ablation:
it keeps the same per-point shared MLP + symmetric global pooling but
**removes the local hierarchy** entirely. Comparing the two isolates how
much the tall-column LAI profile benefits from local geometric context vs.
a single global descriptor.

Architecture (classification backbone, regression head)
-------------------------------------------------------
    input  (B, N, in_channels)               # xyz [+ return channels]
    -> optional input  T-Net (3x3 on xyz)
    -> shared MLP  feat_mlp1   (per-point, Conv1d 1x1)
    -> optional feature T-Net (k x k)
    -> shared MLP  feat_mlp2   (per-point, ... -> global_feat_dim)
    -> masked max-pool over points            # symmetric, permutation-invariant
    -> global MLP
    -> head (mlp | vertical_attention)        # -> {profile (B,n_z), total (B,)}

The model is **interchangeable** with PointNet2LAI: identical forward
signature ``model(xyz, feats, mask) -> {'profile', 'total'}`` and the same
non-negative profile / consistent-total contract.

Notes
-----
* Padded points are excluded from the global max-pool via the binary mask
  (set to ``-inf`` before the reduction), mirroring PointNet++.
* The feature T-Net is disabled by default. The original PointNet stabilizes
  the 64x64 feature transform with an orthogonality regularizer on the loss;
  that regularizer is not wired into this regression objective, so the
  feature transform is opt-in (``use_feature_tnet: true``) and the input
  3x3 transform — which needs no regularizer in practice — is on by default.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import torch
import torch.nn as nn

from .heads import build_head


# --------------------------------------------------------------------------- #
# helpers                                                                      #
# --------------------------------------------------------------------------- #


def _masked_global_max(feats: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Permutation-invariant masked max over the point dimension.

    feats: (B, N, C), mask: (B, N) with 1=valid, 0=pad -> (B, C).
    Padded points are set to the dtype minimum before the reduction; samples
    with no valid points fall back to zeros.
    """
    neg_inf = torch.finfo(feats.dtype).min
    valid = (mask > 0.5).unsqueeze(-1)                       # (B, N, 1)
    filled = feats.masked_fill(~valid, neg_inf)
    out = filled.max(dim=1).values                           # (B, C)
    return torch.where(torch.isfinite(out), out, torch.zeros_like(out))


def _shared_mlp(channels: Sequence[int], last_activation: bool = True) -> nn.Sequential:
    """Per-point shared MLP as a stack of (Conv1d 1x1, BN, ReLU).

    Operates on (B, C, N) tensors.
    """
    layers: list[nn.Module] = []
    for i in range(len(channels) - 1):
        layers += [
            nn.Conv1d(channels[i], channels[i + 1], 1, bias=False),
            nn.BatchNorm1d(channels[i + 1]),
        ]
        if last_activation or i < len(channels) - 2:
            layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class TNet(nn.Module):
    """Spatial / feature transformer network (T-Net).

    Predicts a ``k x k`` transformation matrix from the point set, applied to
    the per-point features. Initialized to the identity so it starts as a
    no-op and learns a small correction.
    """

    def __init__(self, k: int):
        super().__init__()
        self.k = k
        self.feat = _shared_mlp([k, 64, 128, 1024])
        self.fc = nn.Sequential(
            nn.Linear(1024, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True),
        )
        self.out = nn.Linear(256, k * k)
        # Identity initialization.
        nn.init.zeros_(self.out.weight)
        with torch.no_grad():
            self.out.bias.copy_(torch.eye(k).flatten())

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: (B, k, N)
        f = self.feat(x)                                     # (B, 1024, N)
        g = _masked_global_max(f.transpose(1, 2), mask)      # (B, 1024)
        g = self.fc(g)                                       # (B, 256)
        mat = self.out(g).view(-1, self.k, self.k)           # (B, k, k)
        return mat


# --------------------------------------------------------------------------- #
# whole model                                                                  #
# --------------------------------------------------------------------------- #


@dataclass
class PointNetConfig:
    in_channels: int
    n_z: int
    use_xyz: bool = True                  # whether the first 3 feature channels are xyz
    feat_mlp1: list[int] = field(default_factory=lambda: [64, 64])
    feat_mlp2: list[int] = field(default_factory=lambda: [64, 128, 1024])
    use_input_tnet: bool = True
    use_feature_tnet: bool = False
    global_mlp: list[int] = field(default_factory=lambda: [512, 256])
    head_activation: str = "softplus"
    separate_total_head: bool = False
    head_cfg: dict | None = None


class PointNetLAI(nn.Module):
    def __init__(self, cfg: PointNetConfig):
        super().__init__()
        self.cfg = cfg
        self.use_xyz = cfg.use_xyz

        # Input transform acts on the 3 geometric channels only.
        self.input_tnet = TNet(3) if (cfg.use_input_tnet and cfg.use_xyz) else None

        c_in = cfg.in_channels
        mlp1 = [c_in, *cfg.feat_mlp1]
        self.mlp1 = _shared_mlp(mlp1)
        emb_dim = cfg.feat_mlp1[-1]

        self.feature_tnet = TNet(emb_dim) if cfg.use_feature_tnet else None

        mlp2 = [emb_dim, *cfg.feat_mlp2]
        self.mlp2 = _shared_mlp(mlp2)
        global_feat_dim = cfg.feat_mlp2[-1]

        gmlp = cfg.global_mlp or [global_feat_dim // 2]
        layers: list[nn.Module] = []
        c = global_feat_dim
        for c_out in gmlp:
            layers += [nn.Linear(c, c_out), nn.BatchNorm1d(c_out), nn.ReLU(inplace=True)]
            c = c_out
        self.global_mlp = nn.Sequential(*layers)

        head_cfg = dict(cfg.head_cfg or {"name": "mlp"})
        head_cfg.setdefault("activation", cfg.head_activation)
        head_cfg.setdefault("separate_total_head", cfg.separate_total_head)
        self.head = build_head(in_dim=c, n_z=cfg.n_z, head_cfg=head_cfg)

    def forward(self, xyz: torch.Tensor, feats: torch.Tensor, mask: torch.Tensor) -> dict:
        """xyz: (B, N, 3); feats: (B, N, in_channels); mask: (B, N)."""
        x = feats
        # Apply the input transform to the geometric channels.
        if self.input_tnet is not None:
            xyz_in = feats[..., :3]                                   # (B, N, 3)
            mat = self.input_tnet(xyz_in.transpose(1, 2), mask)       # (B, 3, 3)
            xyz_t = torch.bmm(xyz_in, mat)                            # (B, N, 3)
            x = torch.cat([xyz_t, feats[..., 3:]], dim=-1) if feats.shape[-1] > 3 else xyz_t

        x = self.mlp1(x.transpose(1, 2))                             # (B, emb, N)

        if self.feature_tnet is not None:
            emb = x.transpose(1, 2)                                  # (B, N, emb)
            mat = self.feature_tnet(x, mask)                         # (B, emb, emb)
            emb = torch.bmm(emb, mat)                                # (B, N, emb)
            x = emb.transpose(1, 2)

        x = self.mlp2(x)                                             # (B, global, N)
        global_feat = _masked_global_max(x.transpose(1, 2), mask)   # (B, global)
        global_feat = self.global_mlp(global_feat)
        return self.head(global_feat)


def build_pointnet(cfg_dict: dict, n_z: int) -> PointNetLAI:
    cfg = PointNetConfig(
        in_channels=int(cfg_dict["in_channels"]),
        n_z=int(n_z),
        use_xyz=bool(cfg_dict.get("use_xyz", True)),
        feat_mlp1=list(cfg_dict.get("feat_mlp1", [64, 64])),
        feat_mlp2=list(cfg_dict.get("feat_mlp2", [64, 128, 1024])),
        use_input_tnet=bool(cfg_dict.get("use_input_tnet", True)),
        use_feature_tnet=bool(cfg_dict.get("use_feature_tnet", False)),
        global_mlp=list(cfg_dict.get("global_mlp", [512, 256])),
        head_activation=str(cfg_dict.get("head_activation", "softplus")),
        separate_total_head=bool(cfg_dict.get("separate_total_head", False)),
        head_cfg=cfg_dict.get("head"),
    )
    return PointNetLAI(cfg)
