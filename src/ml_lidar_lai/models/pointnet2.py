"""PointNet++ SSG, implemented from scratch in pure PyTorch.

Reference: Qi et al. 2017, *PointNet++: Deep Hierarchical Feature Learning
on Point Sets in a Metric Space*.

Differences from the original:
  * Pure-PyTorch ball query, **chunked over query points** (`BALL_QUERY_CHUNK`)
    so peak memory of the (B, S, N) distance matrix stays bounded
    irrespective of `npoint`. See docs/DESIGN.md \u00a710.
  * No compiled CUDA ops, no torch_geometric / torch_cluster dependency.
  * Outputs are **two** quantities per sample, see ``heads.py``:
        - ``profile``  \u2208 \u211d_{>=0} ^ {n_z}    \u2014 partial LAI per z-bin
        - ``total``    \u2208 \u211d                  \u2014 total LAI for the footprint
    By default ``total = sum(profile)`` to enforce consistency.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .heads import ProfileHead, build_head


# --------------------------------------------------------------------------- #
# basic ops                                                                   #
# --------------------------------------------------------------------------- #

# Maximum number of query points per ball-query chunk. The peak memory of
# the inner sqdist matrix is  (B * BALL_QUERY_CHUNK * N * 4) bytes.
# At B=192, N=2048, BALL_QUERY_CHUNK=1024 -> ~1.5 GB per layer (fp32) which
# easily fits an A6000 and removes most kernel-launch overhead of smaller
# chunks (e.g. 128). Lower this only if you OOM with very large batches.
BALL_QUERY_CHUNK = 1024


def _square_dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pairwise squared L2 distance.
    a: (B, N, 3), b: (B, M, 3) -> (B, N, M)."""
    return torch.cdist(a, b, p=2.0).pow_(2)


def farthest_point_sample(xyz: torch.Tensor, npoint: int, mask: torch.Tensor | None = None) -> torch.Tensor:
    """FPS on (B, N, 3) -> (B, npoint) long indices.

    ``mask`` (B, N) marks valid points (1) vs padded (0). Padded points
    are kept out of the distance argmax by setting their distance to -inf.
    """
    B, N, _ = xyz.shape
    device = xyz.device
    idx = torch.zeros(B, npoint, dtype=torch.long, device=device)
    dist = torch.full((B, N), float("inf"), device=device)
    if mask is not None:
        invalid = mask < 0.5
    else:
        invalid = None

    # Start point: choose first valid point per batch
    if mask is not None:
        first = mask.argmax(dim=1)  # first 1.0 in mask; if all zero -> 0
    else:
        first = torch.zeros(B, dtype=torch.long, device=device)
    last = first
    for i in range(npoint):
        idx[:, i] = last
        last_xyz = xyz[torch.arange(B, device=device), last].unsqueeze(1)  # (B,1,3)
        d = ((xyz - last_xyz) ** 2).sum(dim=-1)
        dist = torch.minimum(dist, d)
        if invalid is not None:
            dist_masked = dist.masked_fill(invalid, float("-inf"))
            last = dist_masked.argmax(dim=1)
        else:
            last = dist.argmax(dim=1)
    return idx


def gather_xyz(xyz: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """xyz: (B, N, C), idx: (B, K) -> (B, K, C)."""
    B, N, C = xyz.shape
    K = idx.shape[1]
    expanded = idx.unsqueeze(-1).expand(B, K, C)
    return torch.gather(xyz, 1, expanded)


def ball_query(
    new_xyz: torch.Tensor,         # (B, S, 3)
    xyz: torch.Tensor,             # (B, N, 3)
    radius: float,
    nsample: int,
    mask: torch.Tensor | None = None,   # (B, N): 1=valid, 0=pad
    chunk_size: int = BALL_QUERY_CHUNK,
) -> torch.Tensor:
    """Return (B, S, nsample) long indices into ``xyz`` for each query.

    Memory-bounded: queries are processed in chunks of ``chunk_size`` so the
    peak (B, chunk_size, N) sqdist matrix stays tractable even for large
    ``S`` and ``N``.

    Behavior matches the original PN++: if a query has fewer than
    ``nsample`` neighbors inside ``radius``, the closest in-radius point
    (or the closest point overall if none are in radius) is repeated.
    """
    B, S, _ = new_xyz.shape
    N = xyz.shape[1]
    device = xyz.device
    out = torch.empty(B, S, nsample, dtype=torch.long, device=device)

    if mask is not None:
        mask_b = (mask < 0.5).unsqueeze(1)  # (B, 1, N) True == invalid
    r2 = float(radius) * float(radius)

    for s0 in range(0, S, chunk_size):
        s1 = min(S, s0 + chunk_size)
        q = new_xyz[:, s0:s1, :]                              # (B, c, 3)
        sqdist = _square_dist(q, xyz)                         # (B, c, N)
        if mask is not None:
            sqdist = sqdist.masked_fill(mask_b, float("inf"))
        within = sqdist <= r2

        # Sort by distance so the closest comes first (deterministic truncation).
        sort_d, sort_idx = sqdist.sort(dim=-1)                # (B, c, N)
        sort_within = torch.gather(within, -1, sort_idx)
        sel_idx = sort_idx[..., :nsample].contiguous()        # (B, c, nsample)
        sel_within = sort_within[..., :nsample]

        first_in = sel_idx[..., :1].clone()
        none_in = ~sort_within.any(dim=-1, keepdim=True)
        first_in = torch.where(none_in, sort_idx[..., :1], first_in)
        sel_idx = torch.where(sel_within, sel_idx, first_in.expand_as(sel_idx))
        out[:, s0:s1, :] = sel_idx

    return out


def group_features(features: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """features: (B, N, C), idx: (B, S, K) -> (B, S, K, C)."""
    B, N, C = features.shape
    S, K = idx.shape[1], idx.shape[2]
    flat_idx = idx.reshape(B, S * K)
    grouped = gather_xyz(features, flat_idx)        # (B, S*K, C)
    return grouped.reshape(B, S, K, C)


# --------------------------------------------------------------------------- #
# Set-abstraction layer                                                       #
# --------------------------------------------------------------------------- #

class SetAbstraction(nn.Module):
    def __init__(
        self,
        in_channels: int,
        npoint: int,
        radius: float,
        nsample: int,
        mlp: Sequence[int],
    ):
        super().__init__()
        self.npoint = npoint
        self.radius = radius
        self.nsample = nsample
        layers: list[nn.Module] = []
        # Input to the per-point MLP: relative xyz (3) + grouped features (in_channels)
        c_in = in_channels + 3
        for c_out in mlp:
            layers += [nn.Conv2d(c_in, c_out, 1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]
            c_in = c_out
        self.mlp = nn.Sequential(*layers)
        self.out_channels = mlp[-1]

    def forward(
        self,
        xyz: torch.Tensor,                  # (B, N, 3)
        features: torch.Tensor | None,      # (B, N, C) or None
        mask: torch.Tensor | None = None,   # (B, N)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (new_xyz, new_features, new_mask).

        new_xyz: (B, npoint, 3), new_features: (B, npoint, mlp[-1]),
        new_mask: (B, npoint) — all 1 (FPS picks valid points only).
        """
        B = xyz.shape[0]
        # 1. FPS to choose centroids
        fps_idx = farthest_point_sample(xyz, self.npoint, mask=mask)
        new_xyz = gather_xyz(xyz, fps_idx)

        # 2. Ball query around each centroid
        nb_idx = ball_query(new_xyz, xyz, self.radius, self.nsample, mask=mask)

        # 3. Group + relative coords + features
        grouped_xyz = group_features(xyz, nb_idx)                  # (B, S, K, 3)
        grouped_xyz = grouped_xyz - new_xyz.unsqueeze(2)
        if features is not None:
            grouped_feat = group_features(features, nb_idx)        # (B, S, K, C)
            grouped = torch.cat([grouped_xyz, grouped_feat], dim=-1)
        else:
            grouped = grouped_xyz

        # 4. Per-point MLP via Conv2d (B, C, S, K), then max over K
        x = grouped.permute(0, 3, 1, 2).contiguous()               # (B, C', S, K)
        x = self.mlp(x)                                            # (B, mlp[-1], S, K)
        x = x.max(dim=-1).values                                   # (B, mlp[-1], S)
        new_features = x.transpose(1, 2).contiguous()              # (B, S, mlp[-1])
        new_mask = torch.ones(B, self.npoint, device=xyz.device, dtype=xyz.dtype)
        return new_xyz, new_features, new_mask


# --------------------------------------------------------------------------- #
# Whole model                                                                 #
# --------------------------------------------------------------------------- #

@dataclass
class PointNet2Config:
    in_channels: int                      # number of feature channels in input ``feats`` tensor
    n_z: int                              # number of vertical bins to predict
    sa_layers: list[dict]                 # list of {npoint, radius, nsample, mlp}
    global_mlp: list[int] = None          # MLP applied to global feature (max over remaining points)
    head_hidden: list[int] = None
    head_activation: str = "softplus"
    separate_total_head: bool = False
    head_cfg: dict | None = None          # {name, ...} forwarded to build_head; None = the default ProfileHead
    # Late fusion of the hand-crafted (Random-Forest-style) feature vector. When
    # enabled, the per-sample descriptor is encoded by a small MLP and
    # concatenated to the global point feature before the head — injecting a
    # domain-invariant prior to improve synthetic->real transferability.
    # Requires ``data.features.use_handcrafted: true`` (auto-enabled by the
    # training pipeline when this is set).
    fuse_handcrafted: bool = False
    handcrafted_dim: int = 0              # 0 -> handcrafted_feature_dim(n_z) = n_z + 10
    handcrafted_mlp: list[int] = None     # encoder widths for the hand-feat branch (default [64, 64])
    # --- optional fusion-rebalancing knobs (all off by default: plain late
    #     fusion when left at their defaults) ---------------------------------
    fuse_point_proj: int = 0              # >0: project the point global feature to this width before
                                          #     concatenation so the wide (~1024-d) point branch cannot
                                          #     drown out the hand-feature branch. 0 = keep full width.
    fuse_normalize: bool = False          # LayerNorm each branch before concat so neither dominates by magnitude.
    fuse_point_dropout: float = 0.0       # train-time probability of zeroing the *entire* point branch per
                                          #     sample (modality dropout), forcing the head to use hand features.
    fuse_aux_head: bool = False           # add an auxiliary head predicting LAI from the hand-feature branch
                                          #     alone (deep supervision); weighted by loss/model.fuse_aux_weight.


class PointNet2LAI(nn.Module):
    def __init__(self, cfg: PointNet2Config):
        super().__init__()
        self.cfg = cfg
        # SA stack
        self.sa_modules = nn.ModuleList()
        c = cfg.in_channels
        for sa in cfg.sa_layers:
            mod = SetAbstraction(
                in_channels=c,
                npoint=sa["npoint"],
                radius=sa["radius"],
                nsample=sa["nsample"],
                mlp=sa["mlp"],
            )
            self.sa_modules.append(mod)
            c = mod.out_channels
        # Global MLP after global pooling
        gmlp = cfg.global_mlp or [c, c, c]
        layers: list[nn.Module] = []
        c_in = c
        for c_out in gmlp:
            layers += [nn.Linear(c_in, c_out), nn.BatchNorm1d(c_out), nn.ReLU(inplace=True)]
            c_in = c_out
        self.global_mlp = nn.Sequential(*layers)
        global_dim = c_in
        # Optional hand-crafted feature fusion branch. A small BN-normalized
        # MLP encodes the per-sample descriptor; its output is concatenated to
        # the pooled global feature, widening the head input.
        self.wants_hand_feats = bool(cfg.fuse_handcrafted)
        if cfg.fuse_handcrafted:
            from .baselines import handcrafted_feature_dim
            hand_dim = int(cfg.handcrafted_dim) or handcrafted_feature_dim(cfg.n_z)
            self.hand_in_dim = hand_dim
            hmlp = cfg.handcrafted_mlp or [64, 64]
            hlayers: list[nn.Module] = [nn.BatchNorm1d(hand_dim)]
            hc = hand_dim
            for h_out in hmlp:
                hlayers += [nn.Linear(hc, h_out), nn.BatchNorm1d(h_out), nn.ReLU(inplace=True)]
                hc = h_out
            self.hand_mlp = nn.Sequential(*hlayers)
            # Optional rebalancing: project the (wide) point feature down so it
            # cannot dominate the narrow hand-feature branch by sheer width.
            if int(cfg.fuse_point_proj) > 0:
                self.point_proj = nn.Linear(global_dim, int(cfg.fuse_point_proj))
                point_out = int(cfg.fuse_point_proj)
            else:
                self.point_proj = None
                point_out = global_dim
            # Optional per-branch LayerNorm so neither branch dominates by magnitude.
            if cfg.fuse_normalize:
                self.point_norm = nn.LayerNorm(point_out)
                self.hand_norm = nn.LayerNorm(hc)
            else:
                self.point_norm = None
                self.hand_norm = None
            self.fuse_point_dropout = float(cfg.fuse_point_dropout)
            # Optional auxiliary head from the hand-feature branch only (deep
            # supervision); keeps its gradient strong so the fused head cannot
            # simply ignore the hand features.
            if cfg.fuse_aux_head:
                aux_cfg = dict(cfg.head_cfg or {"name": "mlp"})
                aux_cfg.setdefault("activation", cfg.head_activation)
                aux_cfg.setdefault("separate_total_head", cfg.separate_total_head)
                self.aux_head = build_head(in_dim=hc, n_z=cfg.n_z, head_cfg=aux_cfg)
            else:
                self.aux_head = None
            global_dim = point_out + hc
        else:
            self.hand_mlp = None
            self.hand_in_dim = 0
            self.point_proj = None
            self.point_norm = None
            self.hand_norm = None
            self.fuse_point_dropout = 0.0
            self.aux_head = None
        # Heads. If head_cfg provided, use the build_head registry (e.g.
        # vertical_attention); otherwise use the default ProfileHead.
        if cfg.head_cfg:
            head_cfg = dict(cfg.head_cfg)
            head_cfg.setdefault("activation", cfg.head_activation)
            head_cfg.setdefault("separate_total_head", cfg.separate_total_head)
            self.head = build_head(in_dim=global_dim, n_z=cfg.n_z, head_cfg=head_cfg)
        else:
            self.head = ProfileHead(
                in_dim=global_dim,
                n_z=cfg.n_z,
                hidden=cfg.head_hidden or [global_dim // 2],
                activation=cfg.head_activation,
                separate_total_head=cfg.separate_total_head,
            )

    def forward(self, xyz: torch.Tensor, feats: torch.Tensor, mask: torch.Tensor,
                hand_feats: torch.Tensor | None = None) -> dict:
        """xyz: (B, N, 3); feats: (B, N, in_channels); mask: (B, N).

        ``hand_feats`` (B, handcrafted_dim) is only consumed when the model was
        built with ``fuse_handcrafted: true``; otherwise it is ignored.
        """
        cur_xyz, cur_feat, cur_mask = xyz, feats, mask
        for sa in self.sa_modules:
            cur_xyz, cur_feat, cur_mask = sa(cur_xyz, cur_feat, cur_mask)

        # Global max-pool over remaining points
        global_feat = cur_feat.max(dim=1).values            # (B, C)
        global_feat = self.global_mlp(global_feat)
        if self.hand_mlp is not None:
            if hand_feats is None or hand_feats.shape[-1] != self.hand_in_dim:
                raise RuntimeError(
                    "fuse_handcrafted=True but no matching 'hand_feats' "
                    f"(expected width {self.hand_in_dim}). Set "
                    "data.features.use_handcrafted: true."
                )
            point_feat = global_feat
            if self.point_proj is not None:
                point_feat = self.point_proj(point_feat)
            hand_feat = self.hand_mlp(hand_feats)
            if self.point_norm is not None:
                point_feat = self.point_norm(point_feat)
                hand_feat = self.hand_norm(hand_feat)
            # Modality dropout: zero the whole point branch for a random subset
            # of samples at train time (no rescale; downstream BN/LN absorbs the
            # magnitude change) so the head learns to rely on the hand features.
            if self.training and self.fuse_point_dropout > 0.0:
                keep = (torch.rand(point_feat.shape[0], 1, device=point_feat.device)
                        >= self.fuse_point_dropout).to(point_feat.dtype)
                point_feat = point_feat * keep
            out = self.head(torch.cat([point_feat, hand_feat], dim=1))
            if self.aux_head is not None:
                aux = self.aux_head(hand_feat)
                out = {**out, "aux_profile": aux["profile"], "aux_total": aux["total"]}
            return out
        return self.head(global_feat)


# --------------------------------------------------------------------------- #
# factory                                                                     #
# --------------------------------------------------------------------------- #

def build_model(cfg_dict: dict, n_z: int) -> PointNet2LAI:
    name = str(cfg_dict.get("name", "pointnet2_ssg"))
    if name != "pointnet2_ssg":
        raise NotImplementedError(
            f"pointnet2.build_model received name={name!r}; use the top-level "
            "models.build_model() to dispatch alternative architectures."
        )
    cfg = PointNet2Config(
        in_channels=int(cfg_dict["in_channels"]),
        n_z=int(n_z),
        sa_layers=list(cfg_dict["sa_layers"]),
        global_mlp=list(cfg_dict.get("global_mlp", [])),
        head_hidden=list(cfg_dict.get("head_hidden", [])),
        head_activation=str(cfg_dict.get("head_activation", "softplus")),
        separate_total_head=bool(cfg_dict.get("separate_total_head", False)),
        head_cfg=cfg_dict.get("head"),
        fuse_handcrafted=bool(cfg_dict.get("fuse_handcrafted", False)),
        handcrafted_dim=int(cfg_dict.get("handcrafted_dim", 0)),
        handcrafted_mlp=list(cfg_dict.get("handcrafted_mlp", [])) or None,
        fuse_point_proj=int(cfg_dict.get("fuse_point_proj", 0)),
        fuse_normalize=bool(cfg_dict.get("fuse_normalize", False)),
        fuse_point_dropout=float(cfg_dict.get("fuse_point_dropout", 0.0)),
        fuse_aux_head=bool(cfg_dict.get("fuse_aux_head", False)),
    )
    return PointNet2LAI(cfg)
