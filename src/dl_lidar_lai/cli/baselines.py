"""CLI: train + evaluate the Random-Forest baseline on the synthetic data.

Usage::

    dl-lidar-lai-baselines --config configs/baselines.yaml

This mirrors the deep-learning train -> evaluate flow. The Random Forest is a
supervised reference fit on the synthetic train split; the fitted model and its
diagnostics are written to ``runs/<experiment.name>/random_forest/`` and the
held-out synthetic test split is then scored into an ``eval/`` sub-folder:

    random_forest/
        model.joblib            the fitted forests (re-used by the ecosense CLI)
        fit_summary.json        params, n_train, OOB R^2, feature importances
        feature_importance.png  importance bar chart (the "training" diagnostic)
        learning_curve.png      total-LAI error vs number of trees (RF "loss curve")
        learning_curve.npz      the same curve as arrays
        eval/
            metrics.json            regression summary + per-stand + per-z-bin
            predictions_total.csv   per-sample total LAI
            predictions_profile.npz per-sample partial LAI vector
            plots/                  same plot set as training/evaluate.py

The persisted ``model.joblib`` is loaded (not re-fit) by
``dl-lidar-lai-ecosense-evaluate --baseline random_forest`` to measure transfer
to the real ecosense data. A fit also archives the resolved config beside it
(``random_forest/config_resolved.yaml``).

Data: the train and test lists come from the dataset the config names
(``dataset: {version, subset}``) or, for an archived run config, from the name
map of its ``output_root`` into the layout (``training.inputs``), checked
against the list sha256 that subset.json pins. List order is kept: the
bootstrap rows of a fit depend on it.

Outputs are never overwritten silently:

    --out-dir DIR      fit: DIR replaces runs/<exp>/random_forest/;
                       --score-only: DIR replaces runs/<exp>/random_forest/eval/
    --overwrite        replace an existing model.joblib (fit) or evaluation
    --score-only       load model.joblib (``--model``, default the run's) and
                       score the test list only, no refit
    --n-jobs N         joblib threads of fit and scoring (clamped by
                       --cpu-limit / hardware.cpu_limit); a forest scores
                       bit-identically with 1 and 40 threads

LAI cap (``baselines.random_forest.column_cap: {enabled, min_returns}``, see
``models/column_cap.py``): applied after prediction to the test scoring and the
learning curve, and stored in ``model.joblib`` so the ECOSENSE evaluation of the
model applies it too. With the cap on, ``fit_summary.json`` (params) and
``eval/metrics.json`` record it and ``eval/predictions_profile.npz`` carries the
per-sample ``top_bin``; with it absent or off, none of these keys is written.

The label-free Beer-Lambert reference is *not* run here: it is a physics
baseline for the real (ecosense) data and lives in
``dl-lidar-lai-ecosense-evaluate --baseline beer_lambert``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from ..models.baselines import (
    RandomForestFeatureBaseline,
    score_baseline,
)
from ..models.column_cap import column_cap_from_cfg
from ..models.column_cap import describe as describe_column_cap
from ..data.layout import LayoutError
from ..training.evaluate import _resolve_plot_opts, make_plots
from ..training.inputs import InputError, check_pinned, guard_output_dir, load_run_lists, refuse_data_dir
from ..training.metrics import per_bin_summary, regression_summary
from ..utils.config import dump_yaml, resolve_n_z
from ..utils.io import ensure_dir
from ..utils.logging_utils import get_logger
from ..utils.resources import cap_thread_pools
from ._common import base_parser, bootstrap

_log = get_logger(__name__)


def _summarize(rows: dict, n_test_files: int) -> dict:
    summary = {
        "total":   regression_summary(rows["pred_total"], rows["gt_total"]),
        "profile_overall": regression_summary(rows["pred_profile"].ravel(), rows["gt_profile"].ravel()),
        "profile_per_bin": per_bin_summary(rows["pred_profile"], rows["gt_profile"]),
        "n_test_files": n_test_files,
        "n_test_samples": int(rows["gt_total"].size),
    }
    # Per-stand with calibration (mirror training/evaluate.py)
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
    return summary


def _persist(rows: dict, summary: dict, out_dir: Path, plot_opts: dict) -> None:
    ensure_dir(out_dir)
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, default=float))

    import pandas as pd
    pd.DataFrame({
        "stand_id": rows["stand_id"], "sample_id": rows["sample_id"],
        "n_points_raw": rows["n_points_raw"],
        "gt_total": rows["gt_total"], "pred_total": rows["pred_total"],
        "abs_err_total": np.abs(rows["pred_total"] - rows["gt_total"]),
    }).to_csv(out_dir / "predictions_total.csv", index=False)

    # With the LAI cap on, the per-sample column top bin rides along (as in
    # training/evaluate.py); absent otherwise.
    extra = {"top_bin": rows["top_bin"]} if "top_bin" in rows else {}
    np.savez_compressed(
        out_dir / "predictions_profile.npz",
        gt=rows["gt_profile"], pred=rows["pred_profile"],
        stand_id=np.array(rows["stand_id"]), sample_id=np.array(rows["sample_id"]),
        **extra,
    )
    make_plots(rows, out_dir / "plots", opts=plot_opts)


def _write_fit_summary(rf: RandomForestFeatureBaseline, out_dir: Path, *, n_train: int) -> None:
    """Persist the model hyper-parameters and feature importances (the RF analog
    of a training history / loss curve)."""
    imp = rf.feature_importances()
    names = [str(x) for x in imp["names"]]
    summary = {
        "model": "random_forest",
        "n_train_samples": int(n_train),
        # Out-of-bag R^2: bagging's built-in held-out estimate on the train
        # split (the random-forest analog of a validation score).
        "oob_r2_total": rf.oob_score_total(),
        # Full out-of-bag regression summary (R²(1:1)/MAE/RMSE/bias/pearson_r/
        # fit_slope/fit_intercept/fit_r2) so the RF "training" diagnostics are
        # directly comparable to the deep models' validation metrics.
        "oob_metrics_total": rf.oob_metrics_total(),
        "params": {
            "n_z": int(rf.n_z), "dz": float(rf.dz),
            "n_estimators": int(rf.n_estimators),
            "max_depth": rf.max_depth,
            "min_samples_leaf": int(rf.min_samples_leaf),
            "n_jobs": int(rf.n_jobs),
            "random_state": int(rf.random_state),
        },
        "feature_importance_total": dict(zip(names, imp["total"].tolist())),
        "feature_importance_profile": dict(zip(names, imp["profile"].tolist())),
    }
    cap = rf.column_cap_config
    if cap.enabled:
        # Recorded only when on, so cap-less fit summaries keep their keys. The
        # out-of-bag diagnostics above are of the raw total forest (no cap).
        summary["params"]["column_cap"] = cap.to_dict()
    (out_dir / "fit_summary.json").write_text(json.dumps(summary, indent=2, default=float))


def _plot_feature_importance(rf: RandomForestFeatureBaseline, out_path: Path) -> None:
    """Bar chart of the top feature importances for the total-LAI forest."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    imp = rf.feature_importances()
    names = np.asarray([str(x) for x in imp["names"]])
    vals = imp["total"]
    order = np.argsort(vals)[::-1][:20]
    fig, ax = plt.subplots(figsize=(8, max(3, 0.35 * len(order))))
    ax.barh(np.arange(len(order)), vals[order][::-1], color="#4c72b0")
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels(names[order][::-1], fontsize=8)
    ax.set_xlabel("feature importance (total-LAI forest)")
    ax.set_title("Random Forest feature importances (top 20)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _plot_learning_curve(curve: dict, out_path: Path, *, oob_r2: float | None = None) -> None:
    """Total-LAI MAE/RMSE vs number of trees (the RF analog of a loss curve)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k = curve["n_trees"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(k, curve["mae"], "-o", ms=3, color="#4c72b0", label="test MAE")
    ax.plot(k, curve["rmse"], "-o", ms=3, color="#dd8452", label="test RMSE")
    ax.set_xlabel("number of trees")
    ax.set_ylabel("total-LAI error")
    title = "Random Forest learning curve (error vs forest size)"
    if oob_r2 is not None:
        title += f"\nout-of-bag R² (train) = {oob_r2:.3f}"
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _rf_dir(cfg: dict) -> Path:
    return Path(cfg["experiment"]["output_dir"]) / cfg["experiment"]["name"] / "random_forest"


def _clamp_n_jobs(n_jobs: int, cpu_limit: int | None) -> int:
    # Cap joblib parallelism to the CPU budget (n_jobs=-1 would otherwise use
    # every physical core regardless of --cpu-limit / hardware.cpu_limit).
    n_jobs = int(n_jobs)
    if cpu_limit is not None and (n_jobs <= 0 or n_jobs > cpu_limit):
        n_jobs = cpu_limit
    return n_jobs


def _score_only(args, cfg: dict, lists, *, cpu_limit: int | None, ram_limit_gb: float | None) -> int:
    """Score a fitted forest on the test list (no refit), into --out-dir or runs/<exp>/random_forest/eval."""
    test_files = lists.files("test")
    if not test_files:
        _log.error("no test files in splits %s", lists.path); return 2
    if lists.is_layout:
        f = check_pinned(lists, "test")
        _log.info("test list %s: n=%d sha256=%s (= subset.json)", lists.path, f["n"], f["sha256"])
    model_path = Path(args.model) if args.model else _rf_dir(cfg) / "model.joblib"
    if not model_path.is_file():
        _log.error("--score-only: no model %s", model_path); return 2
    eval_dir = Path(args.out_dir) if args.out_dir else _rf_dir(cfg) / "eval"
    refuse_data_dir(eval_dir, "RF evaluation folder")
    guard_output_dir(eval_dir, overwrite=args.overwrite, what="RF evaluation folder")

    rf = RandomForestFeatureBaseline.load(model_path)
    n_jobs = _clamp_n_jobs(args.n_jobs if args.n_jobs is not None else rf.n_jobs, cpu_limit)
    rf.n_jobs = n_jobs
    rf.rf_total_.n_jobs = n_jobs
    rf.rf_profile_.n_jobs = n_jobs
    _log.info("RandomForest %s: scoring %d synthetic test samples (n_jobs=%d, forests %d/%d)", model_path,
              len(test_files), rf.n_jobs, rf.rf_total_.n_jobs, rf.rf_profile_.n_jobs)
    rows = score_baseline(rf, test_files, ram_limit_gb=ram_limit_gb)
    summary = _summarize(rows, n_test_files=len(test_files))
    if rf.column_cap_config.enabled:   # only when on: cap-less metrics keep their keys
        summary["column_cap"] = rf.column_cap_config.to_dict()
    _persist(rows, summary, eval_dir, _resolve_plot_opts(cfg))
    _log.info("RF eval: total MAE=%.3f R2=%.3f | profile MAE=%.3f -> %s",
              summary["total"]["mae"], summary["total"]["r2"],
              summary["profile_overall"]["mae"], eval_dir)
    return 0


def main() -> int:
    parser = base_parser("Train + evaluate the Random-Forest baseline on the synthetic data.")
    parser.add_argument("--score-only", action="store_true",
                        help="Load a fitted model.joblib and score the test list (no refit).")
    parser.add_argument("--model", default=None, type=str,
                        help="--score-only: the model.joblib (default runs/<exp>/random_forest/model.joblib).")
    parser.add_argument("--out-dir", default=None, type=str,
                        help="Fit: replaces runs/<exp>/random_forest/. --score-only: replaces "
                             "runs/<exp>/random_forest/eval/. Never inside data/.")
    parser.add_argument("--n-jobs", default=None, type=int,
                        help="joblib threads for fit and scoring (default baselines.random_forest.n_jobs, or the "
                             "model's for --score-only; clamped by --cpu-limit / hardware.cpu_limit).")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace an existing model.joblib (fit) or evaluation (metrics.json, predictions_*).")
    args = parser.parse_args()
    if args.model and not args.score_only:
        parser.error("--model needs --score-only")
    cfg = bootstrap(args)
    try:
        return _main(args, cfg)
    except (InputError, LayoutError) as e:
        _log.error("baselines: %s", e)
        return 2


def _main(args, cfg: dict) -> int:
    # --- locate splits (dataset resolver; checked against subset.json) ---
    lists = load_run_lists(cfg)
    splits_path = lists.path

    # Profile geometry must match the GT profile_partial_lai stored in the
    # samples: n_z = max_height_m // prediction_size_z bins, each of height
    # prediction_size_z meters, with bin 0 spanning world z in [0, dz).
    n_z = resolve_n_z(cfg)
    z0 = 0.0
    dz = float(cfg["samples"].get("prediction_size_z", 2))

    bcfg = cfg.get("baselines", {})

    # --- resource limits ---
    hw = cfg.get("hardware", {}) or {}
    cpu_limit = args.cpu_limit if args.cpu_limit is not None else hw.get("cpu_limit")
    if cpu_limit is not None:
        cpu_limit = int(cpu_limit)
        cap_thread_pools(cpu_limit)
    ram_limit_gb = hw.get("ram_limit_gb")
    if ram_limit_gb is not None:
        ram_limit_gb = float(ram_limit_gb)

    if args.score_only:
        return _score_only(args, cfg, lists, cpu_limit=cpu_limit, ram_limit_gb=ram_limit_gb)

    train_files = lists.files("train")
    test_files = lists.files("test")
    if not train_files:
        _log.error("no train files in splits %s", splits_path); return 2
    if not test_files:
        _log.error("no test files in splits %s", splits_path); return 2
    if lists.is_layout:
        for split in ("train", "test"):
            f = check_pinned(lists, split)
            _log.info("%s list %s: n=%d sha256=%s (= subset.json)", split, splits_path, f["n"], f["sha256"])

    rf_dir = Path(args.out_dir) if args.out_dir else _rf_dir(cfg)
    refuse_data_dir(rf_dir, "RF output folder")
    guard_output_dir(rf_dir, overwrite=args.overwrite, what="RF output folder",
                     names=("model.joblib", "fit_summary.json", "eval/metrics.json"))
    rf_dir = ensure_dir(rf_dir)
    plot_opts = _resolve_plot_opts(cfg)

    rf_cfg = bcfg.get("random_forest", {"enabled": True})
    if not bool(rf_cfg.get("enabled", True)):
        _log.info("random_forest disabled in config; nothing to do")
        return 0

    n_jobs = _clamp_n_jobs(args.n_jobs if args.n_jobs is not None else int(rf_cfg.get("n_jobs", -1)), cpu_limit)
    # LAI cap (baselines.random_forest.column_cap): applied after prediction,
    # persisted in model.joblib so the ECOSENSE evaluation of this
    # model applies the same cap. Absent / disabled = uncapped predictions.
    column_cap = column_cap_from_cfg(rf_cfg.get("column_cap"))
    rf = RandomForestFeatureBaseline(
        n_z=n_z, z0=z0, dz=dz,
        n_estimators=int(rf_cfg.get("n_estimators", 200)),
        max_depth=rf_cfg.get("max_depth", None),
        min_samples_leaf=int(rf_cfg.get("min_samples_leaf", 2)),
        n_jobs=n_jobs,
        random_state=int(cfg.get("seed", 1337)),
        # Mirrors data.features.handcrafted_use_n_returns for the deep models:
        # False drops frac_nreturns_gt1 from the descriptor (return-channel
        # ablation). Default True keeps it.
        use_n_returns=bool(rf_cfg.get("use_n_returns", True)),
        column_cap_enabled=column_cap.enabled,
        column_cap_min_returns=column_cap.min_returns,
    )
    if column_cap.enabled:
        _log.info("%s (baselines.random_forest.column_cap)", describe_column_cap(column_cap))

    # --- fit on the synthetic train split ---
    _log.info(
        "fitting RandomForest on %d train samples (cpu_limit=%s, ram_limit_gb=%s)",
        len(train_files), cpu_limit, ram_limit_gb,
    )
    rf.fit(train_files, ram_limit_gb=ram_limit_gb)

    # --- persist the fitted model + fit diagnostics (re-used by the ecosense CLI) ---
    model_path = rf_dir / "model.joblib"
    rf.save(model_path)
    # The resolved config beside the model: the record of the data and settings of this fit.
    dump_yaml(cfg, rf_dir / "config_resolved.yaml")
    _write_fit_summary(rf, rf_dir, n_train=len(train_files))
    _plot_feature_importance(rf, rf_dir / "feature_importance.png")
    oob = rf.oob_score_total()
    _log.info("saved fitted RandomForest -> %s (OOB R2=%s)",
              model_path, f"{oob:.3f}" if oob is not None else "n/a")

    # --- learning curve: total-LAI error vs number of trees (RF "loss curve") ---
    _log.info("RandomForest: building learning curve on %d test samples", len(test_files))
    curve = rf.tree_convergence_from_samples(test_files, ram_limit_gb=ram_limit_gb)
    np.savez(
        rf_dir / "learning_curve.npz",
        n_trees=curve["n_trees"], mae=curve["mae"], rmse=curve["rmse"],
    )
    _plot_learning_curve(curve, rf_dir / "learning_curve.png", oob_r2=oob)

    # --- evaluate on the held-out synthetic test split -> eval/ sub-folder ---
    eval_dir = ensure_dir(rf_dir / "eval")
    _log.info("RandomForest: scoring on %d synthetic test samples (n_jobs=%d)",
              len(test_files), rf.n_jobs)
    rows = score_baseline(rf, test_files, ram_limit_gb=ram_limit_gb)
    summary = _summarize(rows, n_test_files=len(test_files))
    if rf.column_cap_config.enabled:   # only when on: cap-less metrics keep their keys
        summary["column_cap"] = rf.column_cap_config.to_dict()
    _persist(rows, summary, eval_dir, plot_opts)
    _log.info("RF eval: total MAE=%.3f R2=%.3f | profile MAE=%.3f -> %s",
              summary["total"]["mae"], summary["total"]["r2"],
              summary["profile_overall"]["mae"], eval_dir)

    return 0


if __name__ == "__main__":
    sys.exit(main())
