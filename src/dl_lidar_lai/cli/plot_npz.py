"""CLI: visualize a single NPZ file (input sample or prediction archive).

Two file kinds are auto-detected by the keys present:

* **Input sample NPZ** (written by ``preprocessing/samples.py``)
  Keys: ``points_xyz``, ``context_origin_world``, ``context_size_m``,
  ``prediction_origin_world``, ``prediction_size_m``,
  ``profile_partial_lai``, ``total_lai``, ``stand_id``, ``sample_id``,
  optionally ``points_n_returns``.

  Renders a 3-D scatter of the context point cloud, the context and
  prediction bounding boxes, plus a side panel with the ground-truth
  vertical profile and a metadata block.

* **Prediction NPZ** (written by ``training/evaluate.py``)
  Keys: ``pred``, ``gt``, ``stand_id``, ``sample_id`` (one row per test
  sample).

  Renders a GT-vs-prediction profile comparison for one selected sample
  (chosen by ``--sample-id`` or, by default, the worst MAE row) and –
  if the matching input NPZ is found under ``--samples-root`` – also
  the 3-D point cloud of that sample.

Usage::

    dl-lidar-lai-plot-npz --npz /abs/path/to/sample.npz
    dl-lidar-lai-plot-npz --npz /abs/path/to/predictions_profile.npz \\
                          --sample-id stand_xxx__c002_002_000 \\
                          --samples-root data/<version>/samples
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from ..utils.io import ensure_dir
from ..utils.logging_utils import get_logger, setup_logging

_log = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #

def _bbox_edges(origin: np.ndarray, size: np.ndarray) -> list[tuple]:
    """Return the 12 edges (each as a pair of 3-D points) of an AABB."""
    o = np.asarray(origin, dtype=float)
    s = np.asarray(size, dtype=float)
    # 8 corners
    c = np.array([
        o + s * np.array([dx, dy, dz])
        for dx in (0.0, 1.0) for dy in (0.0, 1.0) for dz in (0.0, 1.0)
    ])
    # corner index = (dx<<2)|(dy<<1)|dz
    idx = lambda dx, dy, dz: (dx << 2) | (dy << 1) | dz  # noqa: E731
    pairs = []
    for dy in (0, 1):
        for dz in (0, 1):
            pairs.append((c[idx(0, dy, dz)], c[idx(1, dy, dz)]))
    for dx in (0, 1):
        for dz in (0, 1):
            pairs.append((c[idx(dx, 0, dz)], c[idx(dx, 1, dz)]))
    for dx in (0, 1):
        for dy in (0, 1):
            pairs.append((c[idx(dx, dy, 0)], c[idx(dx, dy, 1)]))
    return pairs


def _draw_bbox(ax, origin, size, *, color: str, lw: float = 1.5,
               label: str | None = None, ls: str = "-") -> None:
    first = True
    for p, q in _bbox_edges(origin, size):
        ax.plot(
            [p[0], q[0]], [p[1], q[1]], [p[2], q[2]],
            color=color, lw=lw, ls=ls,
            label=label if first else None,
        )
        first = False


def _scalar(x):
    a = np.asarray(x)
    return a.item() if a.shape == () else a


# --------------------------------------------------------------------------- #
# Renderers                                                                   #
# --------------------------------------------------------------------------- #

def _render_input_sample(npz_path: Path, out_path: Path,
                         *, max_points: int = 60_000,
                         pred_overlay: np.ndarray | None = None,
                         pred_label: str = "pred profile") -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers 3d projection)

    f = np.load(npz_path, allow_pickle=True)

    xyz = np.asarray(f["points_xyz"], dtype=np.float32)
    n_ret = np.asarray(f["points_n_returns"]) if "points_n_returns" in f.files else None
    ctx_o = np.asarray(f["context_origin_world"], dtype=np.float32)
    ctx_s = np.asarray(f["context_size_m"], dtype=np.float32)
    pred_o = np.asarray(f["prediction_origin_world"], dtype=np.float32)
    pred_s = np.asarray(f["prediction_size_m"], dtype=np.float32)
    profile = np.asarray(f["profile_partial_lai"], dtype=np.float32)
    total_lai = float(_scalar(f["total_lai"]))
    n_points = int(_scalar(f["n_points"]))
    stand_id = str(_scalar(f["stand_id"]))
    sample_id = str(_scalar(f["sample_id"]))
    augmentation = str(_scalar(f["augmentation"])) if "augmentation" in f.files else "n/a"
    # Bin height for the GT profile. The profile has length
    # ``n_z = max_height_m // prediction_size_z_m`` and starts at world
    # z = 0 with bin width ``prediction_size_z_m``. This is not the same
    # as ``pred_size_m[2] / n_z``: the prediction box's z-extent
    # (``prediction_size_m[2]``) is clamped to the stand's actual voxel
    # grid and is generally < ``max_height_m``, so dividing by ``n_z``
    # under-counts the true bin height and squashes the bars downward.
    pred_z_m = (int(_scalar(f["prediction_size_z_m"]))
                if "prediction_size_z_m" in f.files else None)
    max_h_m = (int(_scalar(f["max_height_m"]))
               if "max_height_m" in f.files else None)

    # Subsample for fast rendering
    if xyz.shape[0] > max_points:
        rng = np.random.default_rng(0)
        sel = rng.choice(xyz.shape[0], size=max_points, replace=False)
        xyz_plot = xyz[sel]
        c_plot = (n_ret[sel] if n_ret is not None else xyz[sel, 2])
    else:
        xyz_plot = xyz
        c_plot = (n_ret if n_ret is not None else xyz[:, 2])

    color_label = "n_returns" if n_ret is not None else "z [m]"

    fig = plt.figure(figsize=(13, 6.5))
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    sc = ax3d.scatter(xyz_plot[:, 0], xyz_plot[:, 1], xyz_plot[:, 2],
                      c=c_plot, s=2, cmap="viridis", alpha=0.6, linewidths=0)
    cb = fig.colorbar(sc, ax=ax3d, shrink=0.6, pad=0.08)
    cb.set_label(color_label)
    _draw_bbox(ax3d, ctx_o, ctx_s, color="C0", lw=1.2,
               label=f"context {ctx_s[0]:g}×{ctx_s[1]:g}×{ctx_s[2]:g} m", ls="-")
    _draw_bbox(ax3d, pred_o, pred_s, color="C3", lw=2.0,
               label=f"prediction {pred_s[0]:g}×{pred_s[1]:g}×{pred_s[2]:g} m", ls="-")
    ax3d.set_xlabel("x [m]"); ax3d.set_ylabel("y [m]"); ax3d.set_zlabel("z [m]")
    ax3d.set_title("Context point cloud (world frame)")
    ax3d.legend(loc="upper left", fontsize=8)
    # Equal aspect by setting the cube to the context bbox
    cmin = ctx_o
    cmax = ctx_o + ctx_s
    ax3d.set_xlim(cmin[0], cmax[0])
    ax3d.set_ylim(cmin[1], cmax[1])
    ax3d.set_zlim(min(cmin[2], xyz[:, 2].min() if xyz.size else cmin[2]),
                  max(cmax[2], xyz[:, 2].max() if xyz.size else cmax[2]))

    # Profile + metadata panel
    ax = fig.add_subplot(1, 2, 2)
    n_z = int(profile.shape[0])
    if pred_z_m is not None and pred_z_m > 0:
        bin_h = float(pred_z_m)
        # The profile is anchored to world z = 0, not pred_o[2].
        z0 = 0.0
    else:
        # Fallback for NPZs without ``prediction_size_z_m``.
        bin_h = float(pred_s[2]) / n_z
        z0 = float(pred_o[2])
    z_centers = z0 + (np.arange(n_z) + 0.5) * bin_h
    ax.barh(z_centers, profile, height=bin_h * 0.85,
            color="C2", edgecolor="white", label="GT profile")
    if pred_overlay is not None and len(pred_overlay) == n_z:
        ax.plot(np.asarray(pred_overlay, dtype=float), z_centers,
                color="C3", marker="o", lw=1.5, label=pred_label)
    # Show the actual prediction-box z-extent (may be < n_z * bin_h when
    # the stand's voxel grid is shorter than ``max_height_m``).
    ax.axhline(float(pred_o[2]), color="k", lw=0.6, ls=":")
    ax.axhline(float(pred_o[2]) + float(pred_s[2]), color="k", lw=0.6, ls=":")
    profile_top = z0 + n_z * bin_h
    if abs(profile_top - (float(pred_o[2]) + float(pred_s[2]))) > 1e-6:
        # Mark the nominal profile top (max_height_m) too.
        ax.axhline(profile_top, color="C7", lw=0.6, ls="--")
    ax.set_xlabel("partial LAI per bin")
    ax.set_ylabel("world z [m]")
    ax.set_title(f"Vertical profile  (Δz={bin_h:g} m, n_z={n_z})")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)

    # Metadata textbox
    pred_total = float(np.sum(pred_overlay)) if pred_overlay is not None else None
    meta_lines = [
        f"file: {npz_path.name}",
        f"stand_id: {stand_id}",
        f"sample_id: {sample_id}",
        f"augmentation: {augmentation}",
        f"n_points (raw): {n_points:,}",
        f"context size: {ctx_s[0]:g} × {ctx_s[1]:g} × {ctx_s[2]:g} m",
        f"context origin (world): "
        f"({ctx_o[0]:.2f}, {ctx_o[1]:.2f}, {ctx_o[2]:.2f}) m",
        f"prediction size: {pred_s[0]:g} × {pred_s[1]:g} × {pred_s[2]:g} m",
        f"prediction origin (world): "
        f"({pred_o[0]:.2f}, {pred_o[1]:.2f}, {pred_o[2]:.2f}) m",
        f"GT total LAI: {total_lai:.4f}",
        f"GT profile: [{', '.join(f'{v:.4f}' for v in profile)}]",
    ]
    if pred_overlay is not None:
        meta_lines += [
            f"PRED total LAI: {pred_total:.4f}",
            f"PRED profile: [{', '.join(f'{v:.4f}' for v in pred_overlay)}]",
            f"|err| total: {abs(pred_total - total_lai):.4f}",
        ]
    fig.text(0.51, -0.02, "\n".join(meta_lines),
             ha="left", va="top", fontsize=8, family="monospace",
             bbox=dict(boxstyle="round,pad=0.4", fc="#f5f5f5", ec="#cccccc"))

    fig.suptitle(f"Sample NPZ: {sample_id}", fontsize=11)
    fig.tight_layout(rect=(0, 0.0, 1, 0.97))
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _render_prediction(npz_path: Path, out_path: Path,
                       *, sample_id: str | None,
                       samples_root: Path | None,
                       max_points: int = 60_000) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f = np.load(npz_path, allow_pickle=True)
    gt = np.asarray(f["gt"], dtype=np.float32)
    pred = np.asarray(f["pred"], dtype=np.float32)
    stand_ids = np.asarray(f["stand_id"]).astype(str)
    sample_ids = np.asarray(f["sample_id"]).astype(str)
    n = gt.shape[0]
    _log.info("prediction archive: %d samples, n_z=%d", n, gt.shape[1])

    # Pick a sample
    if sample_id is None:
        # default: worst MAE
        mae = np.abs(pred - gt).mean(axis=1)
        idx = int(np.argmax(mae))
        _log.info("no --sample-id given; defaulting to worst-MAE row "
                  "(idx=%d, sample_id=%s, MAE=%.4f)",
                  idx, sample_ids[idx], float(mae[idx]))
    else:
        matches = np.where(sample_ids == sample_id)[0]
        if matches.size == 0:
            raise SystemExit(
                f"sample_id {sample_id!r} not found in {npz_path}. "
                f"First few: {list(sample_ids[:5])}"
            )
        idx = int(matches[0])

    sid = sample_ids[idx]
    stand = stand_ids[idx]
    gt_v = gt[idx]
    pred_v = pred[idx]

    # If samples_root supplied, try to locate the matching input NPZ and
    # delegate to the richer input-sample renderer with pred overlaid.
    if samples_root is not None:
        candidates = [
            samples_root / stand / f"{sid}.npz",
            samples_root / f"{sid}.npz",
        ]
        # Also try variant subdirs (rotated, thinned, ...)
        for alt in samples_root.parent.glob(f"samples*/{stand}/{sid}.npz"):
            candidates.append(alt)
        match = next((p for p in candidates if p.is_file()), None)
        if match is not None:
            _log.info("found matching input sample: %s", match)
            return _render_input_sample(
                match, out_path,
                max_points=max_points,
                pred_overlay=pred_v,
                pred_label="pred profile",
            )
        _log.warning("no input NPZ found for %s under %s", sid, samples_root)

    # Fallback: bar plot only.
    n_z = gt_v.shape[0]
    z = np.arange(n_z) + 0.5
    fig, ax = plt.subplots(figsize=(7, 4.5))
    w = 0.4
    ax.bar(z - w / 2, gt_v,   width=w, color="C2", edgecolor="white", label="GT")
    ax.bar(z + w / 2, pred_v, width=w, color="C3", edgecolor="white", label="pred")
    ax.set_xticks(z); ax.set_xticklabels([f"bin {k}" for k in range(n_z)])
    ax.set_ylabel("partial LAI")
    ax.set_title(f"Profile GT vs pred — {sid}")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    meta = (
        f"file: {npz_path.name}\n"
        f"stand_id: {stand}\n"
        f"sample_id: {sid}\n"
        f"GT total: {float(gt_v.sum()):.4f}\n"
        f"PRED total: {float(pred_v.sum()):.4f}\n"
        f"MAE (profile): {float(np.abs(pred_v - gt_v).mean()):.4f}"
    )
    fig.text(1.01, 0.5, meta, ha="left", va="center",
             fontsize=8, family="monospace",
             bbox=dict(boxstyle="round,pad=0.4", fc="#f5f5f5", ec="#cccccc"))
    fig.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------- #
# CLI                                                                         #
# --------------------------------------------------------------------------- #

def _detect_kind(npz_path: Path) -> str:
    keys = set(np.load(npz_path, allow_pickle=True).files)
    if {"points_xyz", "context_origin_world", "prediction_origin_world"} <= keys:
        return "input"
    if {"gt", "pred", "sample_id"} <= keys:
        return "prediction"
    raise SystemExit(
        f"Cannot recognize NPZ at {npz_path}. Keys present: {sorted(keys)}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Visualize a sample NPZ (input or prediction archive).",
    )
    parser.add_argument("--npz", required=True, type=str,
                        help="Absolute path to the NPZ file.")
    parser.add_argument("--out", type=str, default=None,
                        help="Output PNG path. Default: alongside the NPZ, unless the NPZ lies under a data "
                             "root (then --out is required: nothing is written into data/).")
    parser.add_argument("--sample-id", type=str, default=None,
                        help="(prediction NPZ only) which sample_id to plot. "
                             "Defaults to the worst-MAE row.")
    parser.add_argument("--samples-root", type=str, default=None,
                        help="(prediction NPZ only) root containing per-stand "
                             "sample NPZs (e.g. data/all_stands/samples). If "
                             "given, the matching input sample is located and "
                             "its point cloud is rendered with the predicted "
                             "profile overlaid.")
    parser.add_argument("--max-points", type=int, default=60_000,
                        help="Max points to draw in 3-D scatter.")
    args = parser.parse_args()

    setup_logging(log_dir=None, log_file="run.log", level="INFO")

    npz_path = Path(args.npz)
    if not npz_path.is_file():
        _log.error("NPZ not found: %s", npz_path)
        return 2

    kind = _detect_kind(npz_path)
    _log.info("detected NPZ kind: %s", kind)

    from ..data import build as B

    if args.out is not None:
        out_path = Path(args.out)
    else:
        out_path = npz_path.with_suffix(".png")
    try:
        B.refuse_out_in_data(out_path)
    except B.Refused as e:
        _log.error("%s", e)
        return 2

    if kind == "input":
        out = _render_input_sample(npz_path, out_path,
                                   max_points=int(args.max_points))
    else:
        samples_root = Path(args.samples_root) if args.samples_root else None
        out = _render_prediction(npz_path, out_path,
                                 sample_id=args.sample_id,
                                 samples_root=samples_root,
                                 max_points=int(args.max_points))

    _log.info("wrote %s", out)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
