"""KPConv (Thomas et al., ICCV 2019, *KPConv: Flexible and Deformable
Convolution for Point Clouds*) — a compact **rigid** KPConv encoder
implemented in pure PyTorch, with the same forward contract as the other
LAI encoders.

Why this model is here
----------------------
PointNet++ aggregates a local neighborhood with a shared MLP followed by a
max-pool — it learns *what* is in the neighborhood but not *where*. KPConv
instead places a small set of **kernel points** in the local ball and learns
a separate weight matrix per kernel point; the contribution of a neighbor is
spatially interpolated between kernel points. This gives a genuine
convolution over continuous 3-D space and is a strong, geometry-aware
counterpart to PointNet++ for the tall-column LAI profile.

Design choices (kept deliberately light so it runs without compiled CUDA)
-------------------------------------------------------------------------
* **Rigid** kernels only (no deformable offsets). Deformable KPConv adds an
  offset-prediction sub-network and a fitting/repulsion regularizer; it is
  not worth the engineering cost here and is documented as a non-goal.
* Neighborhoods reuse the chunked ball-query and FPS from
  ``models/pointnet2.py`` (docs/DESIGN.md §10) — no ``torch_cluster`` /
  ``MinkowskiEngine`` / native ops, so it reproduces on any RTX A6000 box.
* The downsampling schedule (``npoint`` / ``radius`` per stage) mirrors the
  PointNet++ SSG default so the two encoders see the same receptive fields
  and the comparison is about the *operator*, not the sampling.
* Kernel-point influence is the linear correlation
  ``h = max(0, 1 - ||p - q - x_k|| / sigma)`` from the paper.

The encoder is **interchangeable** with PointNet2LAI: identical forward
signature ``model(xyz, feats, mask) -> {'profile', 'total'}``.
"""
from __future__ import annotations

import math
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
# kernel points                                                                #
# --------------------------------------------------------------------------- #


def kernel_point_dispositions(n_points: int, radius: float) -> torch.Tensor:
    """Return ``(n_points, 3)`` rigid kernel-point positions in a ball.

    One point at the center and ``n_points - 1`` points spread on a sphere
    shell via the Fibonacci lattice (a deterministic, near-uniform
    distribution). The original KPConv solves a repulsive potential to place
    points; the Fibonacci shell is a close, dependency-free approximation
    that is adequate for the rigid kernel used here.
    """
    pts = [[0.0, 0.0, 0.0]]
    m = max(1, n_points - 1)
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(m):
        y = 1.0 - 2.0 * (i + 0.5) / m
        r = math.sqrt(max(0.0, 1.0 - y * y))
        theta = golden * i
        pts.append([math.cos(theta) * r, y, math.sin(theta) * r])
    kp = torch.tensor(pts[:n_points], dtype=torch.float32)
    return kp * radius


# --------------------------------------------------------------------------- #
# KPConv operator                                                              #
# --------------------------------------------------------------------------- #


class KPConv(nn.Module):
    """Rigid Kernel-Point Convolution.

    For each query point ``q`` with neighbors ``{p_i}`` (features ``{f_i}``)::

        f_out(q) = sum_k  W_k  ( sum_i  h(p_i - q, x_k) * f_i )

    where ``x_k`` are the kernel-point positions, ``W_k`` the per-kernel-point
    weight matrices, and ``h`` the linear correlation
    ``max(0, 1 - ||(p_i - q) - x_k|| / sigma)``.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n_kernel_points: int,
        radius: float,
        nsample: int,
        kp_radius_factor: float = 0.7,
        sigma_factor: float = 0.30,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.radius = radius
        self.nsample = nsample
        self.n_kernel_points = n_kernel_points
        # Kernel-point shell radius and influence sigma are expressed relative
        # to the (normalized) ball-query radius.
        self.sigma = max(float(radius) * float(sigma_factor), 1e-6)
        self.register_buffer(
            "kernel_points",
            kernel_point_dispositions(n_kernel_points, radius * kp_radius_factor),
            persistent=False,
        )
        # Per-kernel-point weight matrices: (K, C_in, C_out).
        self.weights = nn.Parameter(torch.empty(n_kernel_points, in_channels, out_channels))
        nn.init.kaiming_uniform_(self.weights, a=math.sqrt(5.0))

    def forward(
        self,
        query_xyz: torch.Tensor,      # (B, S, 3)
        support_xyz: torch.Tensor,    # (B, N, 3)
        support_feats: torch.Tensor,  # (B, N, C_in)
        neighbor_idx: torch.Tensor,   # (B, S, nsample) indices into support
    ) -> torch.Tensor:
        # Gather neighbor coordinates (relative to the query) and features.
        grouped_xyz = group_features(support_xyz, neighbor_idx)           # (B, S, K, 3)
        grouped_xyz = grouped_xyz - query_xyz.unsqueeze(2)
        grouped_feat = group_features(support_feats, neighbor_idx)        # (B, S, K, C_in)

        kp = self.kernel_points.to(grouped_xyz.dtype)                     # (P, 3)
        # Squared distance ||g - x_k||^2 = |g|^2 + |x_k|^2 - 2 g.x_k, avoiding
        # the (B, S, K, P, 3) intermediate.
        g_sq = grouped_xyz.pow(2).sum(-1, keepdim=True)                   # (B, S, K, 1)
        kp_sq = kp.pow(2).sum(-1)                                         # (P,)
        cross = torch.einsum("bskc,pc->bskp", grouped_xyz, kp)           # (B, S, K, P)
        dist2 = (g_sq + kp_sq.view(1, 1, 1, -1) - 2.0 * cross).clamp_min_(0.0)
        dist = dist2.sqrt()
        # Linear influence, zero beyond sigma.
        h = (1.0 - dist / self.sigma).clamp_min_(0.0)                     # (B, S, K, P)

        # Aggregate neighbors per kernel point, then apply per-kernel weights.
        kernel_feat = torch.einsum("bskp,bskc->bspc", h, grouped_feat)    # (B, S, P, C_in)
        out = torch.einsum("bspc,pcd->bsd", kernel_feat, self.weights)    # (B, S, C_out)
        return out


def _linear_bn_relu(c_in: int, c_out: int) -> nn.Sequential:
    """Pointwise (1x1) MLP block over (B, N, C) tensors."""
    return nn.Sequential(
        nn.Linear(c_in, c_out, bias=False),
        _BNReLU(c_out),
    )


class _BNReLU(nn.Module):
    """BatchNorm1d + ReLU over a (B, N, C) tensor (channels last)."""

    def __init__(self, c: int):
        super().__init__()
        self.bn = nn.BatchNorm1d(c)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, C) -> BN over C
        x = self.bn(x.transpose(1, 2)).transpose(1, 2)
        return self.relu(x)


# --------------------------------------------------------------------------- #
# blocks                                                                       #
# --------------------------------------------------------------------------- #


class KPConvStrided(nn.Module):
    """Down-sampling KPConv: FPS centroids + KPConv from support onto them."""

    def __init__(self, in_channels, out_channels, npoint, radius, nsample,
                 n_kernel_points, kp_radius_factor, sigma_factor):
        super().__init__()
        self.npoint = npoint
        self.radius = radius
        self.nsample = nsample
        self.kpconv = KPConv(in_channels, out_channels, n_kernel_points,
                             radius, nsample, kp_radius_factor, sigma_factor)
        self.bn_relu = _BNReLU(out_channels)
        self.out_channels = out_channels

    def forward(self, xyz, feats, mask):
        B = xyz.shape[0]
        idx = farthest_point_sample(xyz, self.npoint, mask=mask)
        new_xyz = gather_xyz(xyz, idx)
        nb = ball_query(new_xyz, xyz, self.radius, self.nsample, mask=mask,
                        chunk_size=BALL_QUERY_CHUNK)
        out = self.kpconv(new_xyz, xyz, feats, nb)
        out = self.bn_relu(out)
        new_mask = torch.ones(B, self.npoint, device=xyz.device, dtype=xyz.dtype)
        return new_xyz, out, new_mask


class KPResBlock(nn.Module):
    """Residual KPConv block at a fixed resolution (bottleneck design)."""

    def __init__(self, channels, radius, nsample, n_kernel_points,
                 kp_radius_factor, sigma_factor, bottleneck: int = 4):
        super().__init__()
        self.radius = radius
        self.nsample = nsample
        cb = max(channels // bottleneck, 8)
        self.unary_in = _linear_bn_relu(channels, cb)
        self.kpconv = KPConv(cb, cb, n_kernel_points, radius, nsample,
                             kp_radius_factor, sigma_factor)
        self.bn_relu = _BNReLU(cb)
        self.unary_out = nn.Sequential(
            nn.Linear(cb, channels, bias=False),
            _bn_only(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, xyz, feats, mask):
        nb = ball_query(xyz, xyz, self.radius, self.nsample, mask=mask,
                        chunk_size=BALL_QUERY_CHUNK)
        x = self.unary_in(feats)
        x = self.kpconv(xyz, xyz, x, nb)
        x = self.bn_relu(x)
        x = self.unary_out(x)
        return self.relu(feats + x)


class _bn_only(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.bn = nn.BatchNorm1d(c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(x.transpose(1, 2)).transpose(1, 2)


# --------------------------------------------------------------------------- #
# whole model                                                                  #
# --------------------------------------------------------------------------- #


@dataclass
class KPConvConfig:
    in_channels: int
    n_z: int
    stages: list[dict] = field(default_factory=list)
    """Each stage dict: {npoint, radius, nsample, out_channels, n_blocks}."""
    n_kernel_points: int = 15
    kp_radius_factor: float = 0.7
    sigma_factor: float = 0.30
    global_mlp: list[int] = field(default_factory=list)
    head: dict | None = None


class KPConvLAI(nn.Module):
    def __init__(self, cfg: KPConvConfig):
        super().__init__()
        self.cfg = cfg
        # Initial pointwise lift of the raw input channels to the first stage
        # width so the first KPConv operates on a learned embedding.
        first_dim = int(cfg.stages[0]["out_channels"])
        self.stem = _linear_bn_relu(cfg.in_channels, first_dim)
        c = first_dim

        self.stages = nn.ModuleList()
        for st in cfg.stages:
            sa = KPConvStrided(
                in_channels=c, out_channels=int(st["out_channels"]),
                npoint=int(st["npoint"]), radius=float(st["radius"]),
                nsample=int(st["nsample"]),
                n_kernel_points=cfg.n_kernel_points,
                kp_radius_factor=cfg.kp_radius_factor,
                sigma_factor=cfg.sigma_factor,
            )
            blocks = nn.ModuleList()
            for _ in range(int(st.get("n_blocks", 0))):
                blocks.append(KPResBlock(
                    channels=int(st["out_channels"]),
                    radius=float(st["radius"]), nsample=int(st["nsample"]),
                    n_kernel_points=cfg.n_kernel_points,
                    kp_radius_factor=cfg.kp_radius_factor,
                    sigma_factor=cfg.sigma_factor,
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
        cur_xyz, cur_mask = xyz, mask
        cur_feats = self.stem(feats)
        for stage in self.stages:
            cur_xyz, cur_feats, cur_mask = stage["sa"](cur_xyz, cur_feats, cur_mask)
            for block in stage["blocks"]:
                cur_feats = block(cur_xyz, cur_feats, cur_mask)
        global_feat = cur_feats.max(dim=1).values                          # (B, C)
        global_feat = self.global_mlp(global_feat)
        return self.head(global_feat)


def build_kpconv(cfg_dict: dict, n_z: int) -> KPConvLAI:
    cfg = KPConvConfig(
        in_channels=int(cfg_dict["in_channels"]),
        n_z=int(n_z),
        stages=list(cfg_dict["stages"]),
        n_kernel_points=int(cfg_dict.get("n_kernel_points", 15)),
        kp_radius_factor=float(cfg_dict.get("kp_radius_factor", 0.7)),
        sigma_factor=float(cfg_dict.get("sigma_factor", 0.30)),
        global_mlp=list(cfg_dict.get("global_mlp", [])),
        head=dict(cfg_dict.get("head", {"name": "mlp"})),
    )
    return KPConvLAI(cfg)
