"""Model factory and re-exports.

Architectures supported via ``build_model(cfg, n_z)`` dispatch on ``cfg['name']``:

    pointnet2_ssg   - the pure-PyTorch PointNet++ baseline
    pointnet        - vanilla PointNet (flat, no local hierarchy) reference
    pointnext_s     - PointNeXt-S (InvResMLP encoder)
    kpconv          - rigid Kernel-Point Convolution encoder
    pn2_z_hybrid    - PointNet++ encoder + per-z-slab pooling + 1-D head
    voxel3d_cnn     - 3D-CNN on the voxelized 1 m occupancy/count grid
                      (requires ``data.input: voxel_grid``)
    feature_mlp     - MLP on the hand-crafted (Random-Forest-style) feature
                      vector only; diagnostic synth->real transfer ablation
                      (requires ``data.features.use_handcrafted: true``)

Heads are selected via ``cfg['head']`` (``mlp`` | ``vertical_attention``).

LAI cap (``cfg['column_cap']``, see :mod:`ml_lidar_lai.models.column_cap`):
``build_model`` attaches the parsed block to every model it builds and
``forward_model`` applies it right after the forward pass, so the training loss,
validation, test evaluation and ECOSENSE inference all see the capped profile.
Absent or ``enabled: false`` leaves every output untouched.
"""
from __future__ import annotations

from typing import Any

from .pointnet2 import PointNet2Config, PointNet2LAI
from .pointnet2 import build_model as _build_pointnet2


def build_model(cfg_dict: dict[str, Any], n_z: int):
    """Build the architecture named by ``cfg_dict['name']`` and attach its LAI cap.

    The cap (``cfg_dict['column_cap']``) is stored as plain attributes
    (``model.column_cap``, ``model.column_cap_separate_total``), so the state dict and
    every checkpoint are unaffected.
    """
    from .column_cap import attach_column_cap
    return attach_column_cap(_build_architecture(cfg_dict, n_z), cfg_dict)


def _build_architecture(cfg_dict: dict[str, Any], n_z: int):
    name = str(cfg_dict.get("name", "pointnet2_ssg")).lower()
    if name == "pointnet2_ssg":
        return _build_pointnet2(cfg_dict, n_z=n_z)
    if name == "pointnet":
        from .pointnet import build_pointnet
        return build_pointnet(cfg_dict, n_z=n_z)
    if name == "pointnext_s":
        from .pointnext import build_pointnext
        return build_pointnext(cfg_dict, n_z=n_z)
    if name == "kpconv":
        from .kpconv import build_kpconv
        return build_kpconv(cfg_dict, n_z=n_z)
    if name == "pn2_z_hybrid":
        from .hybrid import build_hybrid
        return build_hybrid(cfg_dict, n_z=n_z)
    if name == "voxel3d_cnn":
        from .voxel_cnn import build_voxel_cnn
        return build_voxel_cnn(cfg_dict, n_z=n_z)
    if name in ("feature_mlp", "mlp_features"):
        from .feature_mlp import build_feature_mlp
        return build_feature_mlp(cfg_dict, n_z=n_z)
    raise NotImplementedError(
        f"unknown model.name={name!r}. Available: pointnet2_ssg | pointnet | "
        "pointnext_s | kpconv | pn2_z_hybrid | voxel3d_cnn | feature_mlp "
        "(see docs/DESIGN.md \u00a76)."
    )


def model_needs_hand_feats(cfg_dict: dict[str, Any]) -> bool:
    """True if the configured model consumes the hand-crafted feature vector.

    Lets the training pipeline auto-enable ``data.features.use_handcrafted`` so
    a config only sets the model knob (``name: feature_mlp`` or PointNet++
    ``fuse_handcrafted: true``).
    """
    name = str(cfg_dict.get("name", "pointnet2_ssg")).lower()
    if name in ("feature_mlp", "mlp_features"):
        return True
    if name == "pointnet2_ssg" and bool(cfg_dict.get("fuse_handcrafted", False)):
        return True
    return False


def forward_model(model, xyz, feats, mask, hand_feats=None, top_bin=None):
    """Run a model's forward, passing ``hand_feats`` only to models that want
    it. Point models keep their 3-argument ``forward(xyz, feats, mask)``
    signature untouched; handles DDP-wrapped modules transparently.

    This is also the one place where the LAI cap is applied (every training,
    validation, evaluation and inference path calls it). When the model was
    built with ``column_cap.enabled: true``, ``top_bin`` (``(B,)`` int, the
    batch's ``'top_bin'``) is required and bins above it are zeroed, with
    total = sum of the capped profile (:func:`.column_cap.apply_column_cap`).
    With the cap absent or disabled the model output is returned unchanged
    and ``top_bin`` is ignored.
    """
    core = model.module if hasattr(model, "module") else model
    if getattr(core, "wants_hand_feats", False):
        out = model(xyz, feats, mask, hand_feats)
    else:
        out = model(xyz, feats, mask)
    cap = getattr(core, "column_cap", None)
    if cap is None or not cap.enabled:
        return out
    if top_bin is None:
        raise RuntimeError(
            "model.column_cap.enabled is true but no 'top_bin' was passed to "
            "forward_model. Build the dataset with FeatureConfig.top_bin_min_returns "
            "(see models.column_cap.top_bin_min_returns_from_model_cfg) and pass "
            "batch['top_bin']."
        )
    from .column_cap import apply_column_cap
    return apply_column_cap(
        out, top_bin,
        separate_total=bool(getattr(core, "column_cap_separate_total", False)),
    )


__all__ = [
    "PointNet2LAI",
    "PointNet2Config",
    "build_model",
    "model_needs_hand_feats",
    "forward_model",
]
