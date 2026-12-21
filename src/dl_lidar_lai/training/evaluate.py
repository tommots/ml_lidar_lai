"""Test-set evaluation: full metrics + plots + per-stand / per-density breakdowns."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from ..data.dataset import FeatureConfig, OnTheFlyAug, make_loader
from ..models import build_model, forward_model, model_needs_hand_feats
from ..models.column_cap import column_cap_from_model_cfg, top_bin_min_returns_from_model_cfg
from ..utils.config import resolve_n_z
from ..utils.io import ensure_dir
from ..utils.logging_utils import get_logger
from .inputs import check_pinned, guard_output_dir, load_run_lists, refuse_data_dir
from .metrics import per_bin_summary, regression_summary

_log = get_logger(__name__)


# --- shared plot style ---------------------------------------------------
# A single color mapping is used for every metric across all evaluation
# plots so the reader can identify a series at a glance regardless of which
# axis it sits on.
_C_MAE = "steelblue"   # bars / primary error magnitude
_C_BIAS = "C3"          # red marker — pred − true
_C_R2 = "C2"            # green marker — coefficient of determination


@torch.no_grad()
def collect_predictions(model: nn.Module, loader, device) -> dict:
    """Predict every batch of ``loader``. Shared by the synthetic test evaluation
    and the ECOSENSE inference (``validation.eval.run_inference``).

    The LAI cap is applied inside ``forward_model`` when the model has it on; the
    batch's ``top_bin`` is then also returned as ``rows['top_bin']`` (absent
    otherwise, so the cap-less output is unchanged).
    """
    model.eval()
    rows = {
        "stand_id": [], "sample_id": [],
        "n_points_raw": [],
        "pred_total": [], "gt_total": [],
        "pred_profile": [], "gt_profile": [],
    }
    top_bins: list[np.ndarray] = []
    for batch in tqdm(loader, desc="evaluate", unit="batch", dynamic_ncols=True):
        xyz = batch["xyz"].to(device, non_blocking=True)
        feats = batch["feats"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        hand_feats = batch.get("hand_feats")
        if hand_feats is not None and hand_feats.numel() > 0:
            hand_feats = hand_feats.to(device, non_blocking=True)
        else:
            hand_feats = None
        top_bin = batch.get("top_bin")
        if top_bin is not None:
            top_bins.append(top_bin.numpy())
            top_bin = top_bin.to(device, non_blocking=True)
        out = forward_model(model, xyz, feats, mask, hand_feats, top_bin=top_bin)
        rows["pred_total"].append(out["total"].cpu().numpy())
        rows["gt_total"].append(batch["total"].numpy())
        rows["pred_profile"].append(out["profile"].cpu().numpy())
        rows["gt_profile"].append(batch["profile"].numpy())
        rows["stand_id"].extend(batch["stand_id"])
        rows["sample_id"].extend(batch["sample_id"])
        rows["n_points_raw"].append(batch["n_points_raw"].numpy())
    rows["pred_total"] = np.concatenate(rows["pred_total"])
    rows["gt_total"] = np.concatenate(rows["gt_total"])
    rows["pred_profile"] = np.concatenate(rows["pred_profile"])
    rows["gt_profile"] = np.concatenate(rows["gt_profile"])
    rows["n_points_raw"] = np.concatenate(rows["n_points_raw"])
    if top_bins and sum(t.shape[0] for t in top_bins) == rows["gt_total"].shape[0]:
        rows["top_bin"] = np.concatenate(top_bins).astype(np.int64)
    return rows


def _safe_savefig(fig, path: Path, *, exp_name: str | None = None):
    if exp_name:
        # Figure-level header drawn above any existing suptitle/axes titles.
        # `bbox_inches="tight"` ensures it is not clipped from the saved PNG.
        fig.text(
            0.5, 1.005, exp_name,
            ha="center", va="bottom",
            fontsize=10, fontweight="bold",
            transform=fig.transFigure,
        )
    ensure_dir(path.parent)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)


def _resolve_plot_opts(cfg: dict, *, lai_bins: list | None = None) -> dict:
    """Merge ``cfg['eval']['plots']`` with derived defaults (bin height, LAI bins)."""
    opts = dict(cfg.get("eval", {}).get("plots", {}) or {})
    # Bin height priority: samples.prediction_size_z, else voxelize.resolution,
    # else 1 m.
    samples = cfg.get("samples", {}) if isinstance(cfg.get("samples", {}), dict) else {}
    voxelize = cfg.get("voxelize", {}) if isinstance(cfg.get("voxelize", {}), dict) else {}
    bin_h = samples.get("prediction_size_z", voxelize.get("resolution", 1.0))
    opts.setdefault("bin_height_m", float(bin_h))
    if lai_bins is not None:
        opts.setdefault("per_lai_range_bins", list(lai_bins))
    return opts


def _build_lai_bins(gt: np.ndarray,
                    *, low_edges: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0, 5.0),
                    high_step: float = 1.0) -> list[float]:
    """Return adaptive bin edges: coarse low end + 1-wide bins up to ``ceil(max gt)``.

    The fixed low edges keep the diagnostic plot comparable across runs for
    typical low-LAI samples; the high tail is split into ``high_step``-wide
    buckets so dense-canopy errors are not collapsed into a single ``[5, ∞)``
    bin. A trailing ``∞`` edge always closes the last bucket.
    """
    edges = list(low_edges)
    max_gt = float(np.nanmax(gt)) if gt.size else 0.0
    last = edges[-1]
    # Extend with `high_step`-wide bins until we cover the observed maximum.
    while last < max_gt:
        last += high_step
        edges.append(round(last, 6))
    edges.append(float("inf"))
    return edges


def make_plots(rows: dict, out_dir: Path, *, opts: dict | None = None,
               exp_name: str | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    opts = opts or {}
    out_dir = ensure_dir(out_dir)
    # Physical bin height (meters) of every z bin in the prediction column.
    # Equal to the base voxel resolution; identical across stands. The absolute
    # world-z origin of bin 0 varies per sample because prediction columns are
    # bottom-aligned to the *context* window which slides in z, so heights are
    # reported as "above the prediction-column floor" rather than world z.
    bin_height_m = float(opts.get("bin_height_m", 1.0))

    if opts.get("pred_vs_true", True):
        from .metrics import regression_summary as _rs
        fig, ax = plt.subplots(figsize=(5, 5))
        gt = rows["gt_total"]; pr = rows["pred_total"]
        ax.scatter(gt, pr, s=8, alpha=0.5)
        lim = max(gt.max(), pr.max())
        ax.plot([0, lim], [0, lim], "k--", lw=1, label="1:1")
        # Full metric set (matches the ecosense scatter calibration plot) via
        # the shared regression summary. Linear fit y_hat ~ slope*true+intercept.
        m = _rs(pr, gt)
        if np.isfinite(m["fit_slope"]):
            xs = np.linspace(0, lim, 50)
            ax.plot(xs, m["fit_slope"] * xs + m["fit_intercept"], "C3-", lw=1,
                    label=f"fit y={m['fit_slope']:.2f}x+{m['fit_intercept']:.2f}")
        # R² against 1:1 line penalizes bias; R²(fit) and Pearson r describe the
        # association after allowing a free slope/intercept. Both are shown so
        # the reader can tell calibration error from accuracy on the identity.
        def _f(v: float) -> str:
            return f"{v:.3f}" if np.isfinite(v) else "nan"
        text = (
            f"n={m['n']}\n"
            f"R\u00b2 (1:1) = {_f(m['r2'])}\n"
            f"R\u00b2 (fit) = {_f(m['fit_r2'])}\n"
            f"r (Pearson) = {_f(m['pearson_r'])}\n"
            f"fit slope = {_f(m['fit_slope'])}\n"
            f"fit intercept = {_f(m['fit_intercept'])}\n"
            f"MAE = {_f(m['mae'])}\n"
            f"RMSE = {_f(m['rmse'])}\n"
            f"bias = {m['bias']:+.3f}"
        )
        ax.text(0.03, 0.97, text, transform=ax.transAxes, ha="left", va="top",
                fontsize=8, family="monospace",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.85))
        ax.set_xlabel("True total LAI"); ax.set_ylabel("Predicted total LAI")
        ax.set_title("Total LAI: predicted vs. true")
        ax.legend(loc="lower right", fontsize=8)
        _safe_savefig(fig, out_dir / "pred_vs_true_total.png", exp_name=exp_name)

    if opts.get("residuals", True):
        fig, ax = plt.subplots(figsize=(6, 4))
        res = rows["pred_total"] - rows["gt_total"]
        ax.hist(res, bins=50, color="steelblue", edgecolor="white")
        ax.axvline(0, color="k", lw=1)
        ax.set_xlabel("Residual (pred − true)"); ax.set_ylabel("count")
        ax.set_title("Total LAI: residual distribution")
        _safe_savefig(fig, out_dir / "residuals_total.png", exp_name=exp_name)

    if opts.get("profile_overlay", True):
        # Mean profile (pred vs true) and a few individual examples.
        # z-axis is "height above prediction-column floor" in meters
        # (bin_height_m per bin; identical across stands).
        n_z = rows["gt_profile"].shape[1]
        z_centers = (np.arange(n_z) + 0.5) * bin_height_m
        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        axs[0].plot(rows["gt_profile"].mean(axis=0), z_centers, label="true (mean)", lw=2)
        axs[0].plot(rows["pred_profile"].mean(axis=0), z_centers, label="pred (mean)", lw=2, ls="--")
        axs[0].set_xlabel("partial LAI")
        axs[0].set_ylabel(f"height above ground [m]  (Δz={bin_height_m:g} m / bin)")
        axs[0].legend(); axs[0].set_title("Vertical profile: mean over test set")
        # Sample 5 random examples
        rng = np.random.default_rng(0)
        idx = rng.choice(rows["gt_profile"].shape[0], size=min(5, rows["gt_profile"].shape[0]), replace=False)
        for i in idx:
            axs[1].plot(rows["gt_profile"][i], z_centers, color="black", alpha=0.4)
            axs[1].plot(rows["pred_profile"][i], z_centers, color="C1", alpha=0.7, ls="--")
        axs[1].set_xlabel("partial LAI")
        axs[1].set_ylabel(f"height above ground [m]  (Δz={bin_height_m:g} m / bin)")
        axs[1].set_title("Vertical profile: 5 random samples (true=black, pred=orange)")
        _safe_savefig(fig, out_dir / "profile_overlay.png", exp_name=exp_name)

    if opts.get("error_vs_npoints", True):
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(rows["n_points_raw"], np.abs(rows["pred_total"] - rows["gt_total"]),
                   s=8, alpha=0.5)
        ax.set_xscale("log")
        ax.set_xlabel("# points in sample (raw)"); ax.set_ylabel("|pred − true|  (total LAI)")
        ax.set_title("Total LAI: absolute error vs. raw point count")
        _safe_savefig(fig, out_dir / "error_vs_npoints.png", exp_name=exp_name)

    if opts.get("error_per_stand", True):
        # Aggregate per stand: MAE bars (steelblue) sorted descending, with
        # bias markers (red) overlaid on the same axis so over- vs. under-
        # prediction is visible at a glance — colors match the per-LAI and
        # per-z-bin diagnostics.
        stands = np.array(rows["stand_id"])
        uniq = np.unique(stands)
        means = []
        biases_s = []
        for s in uniq:
            m = stands == s
            err = rows["pred_total"][m] - rows["gt_total"][m]
            means.append(float(np.mean(np.abs(err))))
            biases_s.append(float(np.mean(err)))
        order = np.argsort(means)[::-1]
        means_o = np.asarray(means)[order]
        biases_o = np.asarray(biases_s)[order]
        x = np.arange(len(uniq))
        fig, ax = plt.subplots(figsize=(max(6, len(uniq) * 0.3), 4))
        bars = ax.bar(x, means_o, color=_C_MAE, edgecolor="white", label="MAE")
        markers_bias, = ax.plot(
            x, biases_o, color=_C_BIAS, marker="o", lw=0,
            label="bias (pred − true)",
        )
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(uniq[order], rotation=90, fontsize=6)
        ax.set_ylabel("LAI error (total LAI)")
        ax.set_title("Stratified error vs. stand  (sorted by MAE, descending)")
        ax.legend(loc="upper right", fontsize=8)
        _safe_savefig(fig, out_dir / "error_per_stand.png", exp_name=exp_name)

    if opts.get("per_stand_calibration", True):
        # One scatter panel per stand: pred vs true with linear fit + 1:1
        # reference. Each panel is annotated with R\u00b2 against the 1:1 line and
        # against the linear fit (so calibration vs. accuracy can be told
        # apart) plus n / MAE.
        from .metrics import regression_summary as _rs
        stands = np.array(rows["stand_id"])
        uniq = np.unique(stands)
        ncols = min(4, len(uniq)) or 1
        nrows = int(np.ceil(len(uniq) / ncols))
        fig, axs = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.2 * nrows), squeeze=False)
        for k, s in enumerate(uniq):
            ax = axs[k // ncols][k % ncols]
            m = stands == s
            x = rows["gt_total"][m]; y = rows["pred_total"][m]
            ax.scatter(x, y, s=8, alpha=0.5)
            lim = max(x.max() if x.size else 1.0, y.max() if y.size else 1.0)
            ax.plot([0, lim], [0, lim], "k--", lw=0.8, label="1:1")
            st = _rs(y, x)
            if np.isfinite(st["fit_slope"]):
                xs = np.linspace(0, lim, 50)
                ax.plot(xs, st["fit_slope"] * xs + st["fit_intercept"], "C3-", lw=1,
                        label=f"y={st['fit_slope']:.2f}x+{st['fit_intercept']:.2f}")

            def _f2(v: float) -> str:
                return f"{v:.2f}" if np.isfinite(v) else "nan"
            ax.text(
                0.03, 0.97,
                (f"n={st['n']}\n"
                 f"R\u00b2(1:1)={_f2(st['r2'])}\n"
                 f"R\u00b2(fit)={_f2(st['fit_r2'])}\n"
                 f"r={_f2(st['pearson_r'])}\n"
                 f"MAE={_f2(st['mae'])}\n"
                 f"RMSE={_f2(st['rmse'])}\n"
                 f"bias={st['bias']:+.2f}" if x.size else "n=0"),
                transform=ax.transAxes, ha="left", va="top",
                fontsize=6, family="monospace",
                bbox=dict(boxstyle="round,pad=0.2", fc="white",
                          ec="0.7", alpha=0.85),
            )
            ax.set_title(str(s), fontsize=8)
            ax.tick_params(labelsize=7)
            ax.legend(fontsize=6, loc="lower right")
        # Hide any unused panels
        for k in range(len(uniq), nrows * ncols):
            axs[k // ncols][k % ncols].axis("off")
        fig.suptitle("Per-stand calibration: predicted vs. true total LAI", fontsize=10)
        fig.tight_layout()
        _safe_savefig(fig, out_dir / "per_stand_calibration.png", exp_name=exp_name)

    if opts.get("per_bin_r2_bar", True):
        # Per-z-bin profile diagnostic. Layout deliberately mirrors
        # `mae_per_lai_range` so the two stratified-error views are visually
        # comparable: MAE as steel-blue bars and bias as red markers, both on
        # the same LAI-units axis. Bars are placed at bin centers in meters
        # above the prediction-column floor with width == bin_height_m so the
        # physical extent of each z slab is visible.
        from .metrics import per_bin_summary as _pbs
        pbs = _pbs(rows["pred_profile"], rows["gt_profile"])
        n_z = len(pbs["mae"])
        z_edges = np.arange(n_z + 1) * bin_height_m
        z_centers = (np.arange(n_z) + 0.5) * bin_height_m
        mae_arr = np.asarray(pbs["mae"], dtype=float)
        bias_arr = np.asarray(pbs["bias"], dtype=float)

        fig, ax = plt.subplots(figsize=(max(6, n_z * 0.6), 4.2))
        bars_mae = ax.bar(
            z_centers, np.where(np.isfinite(mae_arr), mae_arr, 0.0),
            width=bin_height_m * 0.9, color=_C_MAE,
            edgecolor="white", label="MAE", align="center",
        )
        markers_bias, = ax.plot(
            z_centers, np.where(np.isfinite(bias_arr), bias_arr, np.nan),
            color=_C_BIAS, marker="o", lw=0, label="bias (pred − true)",
        )
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel(f"height above ground [m]  (Δz={bin_height_m:g} m / bin)")
        ax.set_ylabel("LAI error (partial LAI)")
        ax.set_xticks(z_edges)
        ax.set_xlim(z_edges[0], z_edges[-1])
        ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
        ax.set_title(
            f"Stratified error vs. height bin  ({n_z} bins × {bin_height_m:g} m "
            f"= {n_z * bin_height_m:g} m prediction column)"
        )
        _safe_savefig(fig, out_dir / "per_bin_r2_bar.png", exp_name=exp_name)

    if opts.get("mae_per_lai_range", True):
        # Bar chart of MAE per total-LAI bucket (with sample count overlay).
        # Mirrors the bins used in summary['total_per_lai_range'] so figure and
        # JSON stay in sync. Bin edges default to the adaptive layout built in
        # `_build_lai_bins` (1-wide buckets above 5 LAI) so the dense-canopy
        # tail is not collapsed into a single bucket.
        bins = list(opts.get("per_lai_range_bins")
                    or _build_lai_bins(rows["gt_total"]))
        gt = rows["gt_total"]; pred = rows["pred_total"]
        labels: list[str] = []
        maes: list[float] = []
        biases: list[float] = []
        counts: list[int] = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (gt >= lo) & (gt < hi)
            n = int(m.sum())
            if n == 0:
                continue
            labels.append(f"[{lo:g},{hi:g})" if np.isfinite(hi) else f"[{lo:g},∞)")
            err = pred[m] - gt[m]
            maes.append(float(np.mean(np.abs(err))))
            biases.append(float(np.mean(err)))
            counts.append(n)
        if labels:
            x = np.arange(len(labels))
            fig, ax = plt.subplots(figsize=(max(6, len(labels) * 1.0), 4.2))
            bars = ax.bar(x, maes, color=_C_MAE, edgecolor="white", label="MAE")
            # Bias as a marker on top of each bar (positive=over, negative=under)
            markers_bias, = ax.plot(
                x, biases, color=_C_BIAS, marker="o", lw=0,
                label="bias (pred − true)",
            )
            ax.axhline(0, color="k", lw=0.5)
            ax.set_xticks(x); ax.set_xticklabels(labels)
            ax.set_xlabel("True total LAI bucket")
            ax.set_ylabel("LAI error")
            ax.set_title("Stratified error vs. true LAI bucket  (range-collapse diagnostic)")
            # Annotate bars with sample count
            ymax = max(max(maes, default=0.0), max(biases, default=0.0))
            for xi, b, n in zip(x, bars, counts):
                ax.text(xi, b.get_height(), f"n={n}",
                        ha="center", va="bottom", fontsize=8)
            ax.set_ylim(min(0.0, min(biases, default=0.0)) * 1.05,
                        ymax * 1.18 if ymax > 0 else 1.0)
            ax.legend(loc="upper left")
            _safe_savefig(fig, out_dir / "mae_per_lai_range.png", exp_name=exp_name)


def eval_out_dir(cfg: dict, out_dir: str | Path | None = None) -> Path:
    """The evaluation folder: ``out_dir`` if given, else runs/<experiment.name>/<eval.out_subdir> (an absolute
    ``eval.out_subdir`` replaces the run folder, as pathlib joins it)."""
    if out_dir is not None:
        return Path(out_dir)
    return Path(cfg["experiment"]["output_dir"]) / cfg["experiment"]["name"] / cfg["eval"]["out_subdir"]


def evaluate(cfg: dict, *, checkpoint: str, out_dir: str | Path | None = None, overwrite: bool = False) -> dict:
    """Evaluate ``checkpoint`` on the test list of the config's dataset.

    The test list comes through the dataset resolver (``training.inputs``): data/<v>/subsets/<s>/splits.json (or
    probe_files.json) for ``dataset: {version, subset}``, the legacy name map for an archived config's
    ``output_root``. For both, the list is checked against the sha256 subset.json pins. An existing evaluation
    (metrics.json, predictions_*) in the output folder is refused unless ``overwrite``.
    """
    out_root = eval_out_dir(cfg, out_dir)
    refuse_data_dir(out_root, "evaluation folder")
    guard_output_dir(out_root, overwrite=overwrite, what="evaluation folder")

    # Splits
    lists = load_run_lists(cfg)
    splits_path = lists.path
    test_files = lists.files("test")
    if not test_files:
        raise RuntimeError(f"No test files in splits {splits_path}")
    if lists.is_layout:
        facts = check_pinned(lists, "test")
        _log.info("test list %s: n=%d sha256=%s (= subset.json)", splits_path, facts["n"], facts["sha256"])
    ensure_dir(out_root)

    # Loader
    feat = FeatureConfig(
        use_xyz=bool(cfg["data"]["features"]["use_xyz"]),
        use_number_of_returns=bool(cfg["data"]["features"].get("use_number_of_returns", False)),
        use_return_number=bool(cfg["data"]["features"].get("use_return_number", False)),
        use_handcrafted=(
            bool(cfg["data"]["features"].get("use_handcrafted", False))
            or model_needs_hand_feats(cfg["model"])
        ),
        handcrafted_use_n_returns=bool(
            cfg["data"]["features"].get("handcrafted_use_n_returns", True)),
        # LAI cap: 'top_bin' per sample only when model.column_cap is on.
        top_bin_min_returns=top_bin_min_returns_from_model_cfg(cfg["model"]),
    )
    loader = make_loader(
        test_files,
        batch_size=int(cfg["eval"]["batch_size"]),
        num_workers=int(cfg["train"]["num_workers"]),
        shuffle=False,
        pin_memory=True,
        n_points_per_sample=int(cfg["data"]["n_points_per_sample"]),
        point_sampling=str(cfg["eval"]["point_sampling"]),
        features=feat, aug=OnTheFlyAug(),
        seed=int(cfg.get("seed", 1337)),
    )

    devices = list(cfg["hardware"].get("devices", [0]))[:2]
    use_cuda = torch.cuda.is_available() and devices
    device = torch.device(f"cuda:{devices[0]}") if use_cuda else torch.device("cpu")
    if use_cuda:
        torch.cuda.set_device(device)

    n_z = resolve_n_z(cfg)
    model = build_model(cfg["model"], n_z=n_z).to(device)
    # weights_only=True is the safe default for our own checkpoints (only
    # plain tensors + a few primitives are pickled by `train.py`).
    ckpt = torch.load(checkpoint, map_location=device, weights_only=True)
    state_dict = ckpt["model"]
    # Strip `_orig_mod.` prefix added when the model was wrapped by torch.compile
    if any(k.startswith("_orig_mod.") for k in state_dict):
        state_dict = {
            (k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
            for k, v in state_dict.items()
        }
    model.load_state_dict(state_dict, strict=True)
    _log.info("loaded checkpoint %s", checkpoint)

    rows = collect_predictions(model, loader, device)

    # ----- metrics -----
    summary = {
        "total":   regression_summary(rows["pred_total"], rows["gt_total"]),
        "profile_overall": regression_summary(rows["pred_profile"].ravel(), rows["gt_profile"].ravel()),
        "profile_per_bin": per_bin_summary(rows["pred_profile"], rows["gt_profile"]),
        "n_test_files": len(test_files),
        "n_test_samples": int(rows["gt_total"].size),
    }
    cap = column_cap_from_model_cfg(cfg["model"])
    if cap.enabled:   # recorded only when on, so cap-less metrics.json files keep their keys
        summary["column_cap"] = cap.to_dict()

    # Per-LAI-range stratification (adaptive: 1-wide bins above 5 LAI to avoid
    # collapsing the dense-canopy tail into a single bucket).
    bins = _build_lai_bins(rows["gt_total"])
    per_range = {}
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (rows["gt_total"] >= lo) & (rows["gt_total"] < hi)
        if mask.any():
            per_range[f"[{lo:.1f},{hi:.1f})"] = regression_summary(rows["pred_total"][mask], rows["gt_total"][mask])
    summary["total_per_lai_range"] = per_range
    # Per-stand: regression summary + linear-calibration coefficients
    stands = np.array(rows["stand_id"])
    per_stand = {}
    for s in np.unique(stands):
        m = stands == s
        x = rows["gt_total"][m]; y = rows["pred_total"][m]
        entry = regression_summary(y, x)
        cal: dict = {"slope": None, "intercept": None, "r2": None, "n": int(m.sum())}
        if x.size >= 2 and float(np.std(x)) > 0:
            slope, intercept = np.polyfit(x, y, 1)
            ss_res = float(np.sum((y - (slope * x + intercept)) ** 2))
            ss_tot = float(np.sum((y - y.mean()) ** 2))
            cal.update(
                slope=float(slope), intercept=float(intercept),
                r2=float(1.0 - ss_res / ss_tot) if ss_tot > 0 else None,
            )
        entry["calibration"] = cal
        per_stand[s] = entry
    summary["total_per_stand"] = per_stand

    (out_root / "metrics.json").write_text(json.dumps(summary, indent=2, default=float))

    # Save per-sample CSV for inspection
    import pandas as pd
    df = pd.DataFrame({
        "stand_id": rows["stand_id"],
        "sample_id": rows["sample_id"],
        "n_points_raw": rows["n_points_raw"],
        "gt_total": rows["gt_total"],
        "pred_total": rows["pred_total"],
        "abs_err_total": np.abs(rows["pred_total"] - rows["gt_total"]),
    })
    df.to_csv(out_root / "predictions_total.csv", index=False)
    # With the LAI cap on, the per-sample column top bin is stored next to the
    # (capped) profiles so the cap can be checked from the bundle alone.
    extra = {"top_bin": rows["top_bin"]} if "top_bin" in rows else {}
    np.savez_compressed(
        out_root / "predictions_profile.npz",
        gt=rows["gt_profile"], pred=rows["pred_profile"],
        stand_id=np.array(rows["stand_id"]), sample_id=np.array(rows["sample_id"]),
        **extra,
    )

    make_plots(
        rows, out_root / "plots",
        opts=_resolve_plot_opts(cfg, lai_bins=bins),
        exp_name=str(cfg["experiment"]["name"]),
    )
    _log.info(
        "eval done: total MAE=%.4f RMSE=%.4f R²=%.3f bias=%+.4f | profile MAE=%.4f",
        summary["total"]["mae"], summary["total"]["rmse"], summary["total"]["r2"],
        summary["total"]["bias"], summary["profile_overall"]["mae"],
    )
    return summary
