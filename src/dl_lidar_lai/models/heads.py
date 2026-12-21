"""Output heads for the LAI prediction task.

Two heads are available:

* ``ProfileHead`` (``mlp``) - simple MLP trunk + linear projection to
  ``n_z`` bins followed by a non-negative activation. ``total`` is taken as
  ``sum(profile)`` for consistency, or predicted independently if
  ``separate_total_head=True``.

* ``VerticalAttentionHead`` (``vertical_attention``) - small 1-D
  Transformer over z-bins. The global feature is projected and used as
  the ``key/value`` source; per-bin queries are formed from sinusoidal
  height embeddings + a learned bin embedding. This expresses the
  inductive bias *"different z-bins should attend to different parts of
  the global feature"* directly.
"""
from __future__ import annotations

from typing import Sequence

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "softplus":
        return nn.Softplus(beta=1.0)
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "elu":
        return nn.ELU(inplace=True)
    if name == "linear":
        return nn.Identity()
    raise ValueError(f"unknown head activation {name!r}")


class ProfileHead(nn.Module):
    """MLP head producing the partial-LAI profile and total LAI.

    By default ``total = sum(profile)`` enforces consistency. With
    ``separate_total_head=True`` a small extra MLP predicts the total
    independently — the loss can then weigh the two branches separately.
    """

    def __init__(
        self,
        in_dim: int,
        n_z: int,
        hidden: Sequence[int] = (256,),
        activation: str = "softplus",
        separate_total_head: bool = False,
    ):
        super().__init__()
        self.n_z = n_z
        self.separate_total_head = separate_total_head

        layers: list[nn.Module] = []
        c = in_dim
        for h in hidden:
            layers += [nn.Linear(c, h), nn.BatchNorm1d(h), nn.ReLU(inplace=True)]
            c = h
        self.trunk = nn.Sequential(*layers)
        self.profile_layer = nn.Linear(c, n_z)
        self.profile_act = _activation(activation)

        if separate_total_head:
            self.total_layer = nn.Sequential(
                nn.Linear(c, max(64, c // 4)),
                nn.ReLU(inplace=True),
                nn.Linear(max(64, c // 4), 1),
            )
            self.total_act = _activation(activation)

    def forward(self, x: torch.Tensor) -> dict:
        h = self.trunk(x)
        profile = self.profile_act(self.profile_layer(h))           # (B, n_z), >=0
        if self.separate_total_head:
            total = self.total_act(self.total_layer(h)).squeeze(-1)  # (B,)
        else:
            total = profile.sum(dim=-1)                              # (B,)
        return {"profile": profile, "total": total}


# --------------------------------------------------------------------------- #
# Vertical attention head                                                     #
# --------------------------------------------------------------------------- #


def _sinusoidal_pos_emb(n_z: int, dim: int, device=None) -> torch.Tensor:
    """Standard transformer-style sinusoidal positional embedding."""
    pos = torch.arange(n_z, device=device, dtype=torch.float32).unsqueeze(1)        # (n_z, 1)
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=device, dtype=torch.float32) / max(1, half)
    )                                                                                # (half,)
    angles = pos * freqs.unsqueeze(0)                                                # (n_z, half)
    emb = torch.zeros(n_z, dim, device=device, dtype=torch.float32)
    emb[:, 0::2] = torch.sin(angles[:, : (dim - dim // 2)])
    emb[:, 1::2] = torch.cos(angles[:, : (dim // 2)])
    return emb


class VerticalAttentionHead(nn.Module):
    """1-D Transformer over the n_z output bins.

    The global feature is split into a sequence of ``n_kv`` tokens
    (a single token by default) which serve as the attention KV-source.
    Per-z-bin queries are formed from a learned bin embedding plus a
    sinusoidal height embedding so the head encodes vertical position
    explicitly. The output is projected to a scalar per bin and pushed
    through a non-negative activation.
    """

    def __init__(
        self,
        in_dim: int,
        n_z: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        ffn_mult: int = 2,
        dropout: float = 0.1,
        activation: str = "softplus",
        separate_total_head: bool = False,
    ):
        super().__init__()
        self.n_z = n_z
        self.d_model = d_model
        self.separate_total_head = separate_total_head
        self.proj_kv = nn.Linear(in_dim, d_model)
        self.bin_embed = nn.Embedding(n_z, d_model)
        self.register_buffer("pos_emb", _sinusoidal_pos_emb(n_z, d_model), persistent=False)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=d_model * ffn_mult,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.profile_proj = nn.Linear(d_model, 1)
        self.profile_act = _activation(activation)
        if separate_total_head:
            self.total_proj = nn.Sequential(
                nn.Linear(d_model, d_model), nn.GELU(),
                nn.Linear(d_model, 1),
            )
            self.total_act = _activation(activation)

    def forward(self, x: torch.Tensor) -> dict:
        # x: (B, in_dim)  -> KV token: (B, 1, d_model)
        B = x.shape[0]
        kv = self.proj_kv(x).unsqueeze(1)                                 # (B, 1, d)
        # Build queries: per-bin embedding + position
        bin_ids = torch.arange(self.n_z, device=x.device)
        q = self.bin_embed(bin_ids) + self.pos_emb.to(x.dtype)             # (n_z, d)
        q = q.unsqueeze(0).expand(B, -1, -1)                              # (B, n_z, d)
        # Concatenate KV token with per-bin queries; transformer is shared
        seq = torch.cat([kv, q], dim=1)                                   # (B, 1+n_z, d)
        seq = self.transformer(seq)
        bin_tokens = seq[:, 1:, :]                                        # (B, n_z, d)
        profile = self.profile_act(self.profile_proj(bin_tokens).squeeze(-1))  # (B, n_z)
        if self.separate_total_head:
            kv_token = seq[:, 0, :]
            total = self.total_act(self.total_proj(kv_token).squeeze(-1))
        else:
            total = profile.sum(dim=-1)
        return {"profile": profile, "total": total}


# --------------------------------------------------------------------------- #
# head factory                                                                #
# --------------------------------------------------------------------------- #


def build_head(in_dim: int, n_z: int, head_cfg: dict | None) -> nn.Module:
    """Build either an MLP head (default) or a vertical-attention head."""
    head_cfg = dict(head_cfg or {})
    name = str(head_cfg.pop("name", "mlp")).lower()
    activation = str(head_cfg.pop("activation", "softplus"))
    separate_total_head = bool(head_cfg.pop("separate_total_head", False))
    if name in ("mlp", "profile_head"):
        return ProfileHead(
            in_dim=in_dim, n_z=n_z,
            hidden=tuple(head_cfg.pop("hidden", (256,))),
            activation=activation,
            separate_total_head=separate_total_head,
        )
    if name in ("vertical_attention", "vattn", "transformer"):
        return VerticalAttentionHead(
            in_dim=in_dim, n_z=n_z,
            d_model=int(head_cfg.pop("d_model", 128)),
            n_heads=int(head_cfg.pop("n_heads", 4)),
            n_layers=int(head_cfg.pop("n_layers", 2)),
            ffn_mult=int(head_cfg.pop("ffn_mult", 2)),
            dropout=float(head_cfg.pop("dropout", 0.1)),
            activation=activation,
            separate_total_head=separate_total_head,
        )
    raise ValueError(f"unknown head name {name!r}")
