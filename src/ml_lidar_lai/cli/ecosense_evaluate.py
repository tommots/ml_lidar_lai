"""CLI: evaluate a trained model (or a non-deep baseline) on the ecosense cubes.

Three mutually exclusive modes:

* ``--checkpoint``: load the resolved training config from the run directory,
  build a dataset over the (cut) ecosense samples and run Torch inference.
* ``--baseline random_forest``: load the supervised Random-Forest reference that
  ``ml-lidar-lai-baselines`` fitted on the synthetic train split with the
  baselines config given as ``--baselines-config`` (required in this mode) and
  predict on the same (cut) ecosense samples.
* ``--baseline beer_lambert``: apply the label-free Beer-Lambert gap-fraction
  inversion directly to the **uncut** ecosense samples. No training and no
  synthetic data are involved; if the uncut samples do not yet exist they are
  generated for the current config first.

All modes aggregate per (LT, date) and compare to LT_results.csv. Outputs land
under ``<run_dir>/<eval.out_subdir>`` (checkpoint),
``runs/<baselines_exp>/random_forest/<out_subdir>`` (Random Forest) or
``runs/<ecosense_baselines_exp>/beer_lambert/<out_subdir>`` (Beer-Lambert).

LAI cap (``models/column_cap.py``): a checkpoint brings its own
``model.column_cap`` (config_resolved.yaml of the run), a Random Forest the cap
stored in its ``model.joblib``; both are applied to the ECOSENSE samples with
the same rule as to the synthetic ones (z = height above the sample's ground).
When on, the summary's provenance records it.
"""
from __future__ import annotations

import sys
from pathlib import Path

from ..utils.config import dump_yaml, load_config, load_run_config, resolve_n_z
from ..utils.io import ensure_dir
from ..utils.logging_utils import get_logger
from ..utils.resources import stage_timer
from ..validation.ecosense import (
    _fmt_m,
    buffer_required_cells,
    samples_subdir_from_cfg,
    select_buffer_samples,
    spec_from_cfg,
)
from ..validation.eval import (
    aggregate_per_lt_date,
    calibrate_harmonized_slope,
    discover_sample_files,
    interpolate_ground_truth_to_model_dates,
    load_harmonized_dhp,
    load_lt_results,
    merge_with_ground_truth,
    run_baseline_inference,
    run_inference,
    summarize,
    summarize_longterm,
    write_longterm_outputs,
    write_outputs,
)
from ..validation.ground_cut import cut_subdir_name_from_cfg, cut_subdir_suffix_from_cfg
from ._common import base_parser, bootstrap

_log = get_logger(__name__)


def _as_date_str(v) -> str | None:
    """Normalize a YAML date/str to ``YYYY-MM-DD`` (or None if falsy)."""
    return str(v) if v else None


def _union_start(a, b) -> str | None:
    """Widest (earliest) start of two date bounds; None if either is unbounded."""
    a, b = _as_date_str(a), _as_date_str(b)
    if a is None or b is None:
        return None
    return min(a, b)


def _union_end(a, b) -> str | None:
    """Widest (latest) end of two date bounds; None if either is unbounded."""
    a, b = _as_date_str(a), _as_date_str(b)
    if a is None or b is None:
        return None
    return max(a, b)


def _resolve_exclude_dates(raw) -> dict:
    """Normalize the ``eval.exclude_dates`` config into per-series date sets.

    Accepts either a bare list (applied to every series) or a per-series map
    keyed by ``HDHP`` (harmonized long-term DHP), ``DHPLAI`` (short-term DHP) or
    ``LTLAI`` (litter trap); common aliases (``DHP``, ``LT``, ``litter``) are
    recognized. Returns ``{"HDHP": set, "DHPLAI": set, "LTLAI": set}``.
    """
    keys = ("HDHP", "DHPLAI", "LTLAI")
    out = {k: set() for k in keys}
    if not raw:
        return out
    alias = {
        "HDHP": "HDHP", "HDHPLAI": "HDHP", "LONGTERM": "HDHP",
        "DHP": "DHPLAI", "DHPLAI": "DHPLAI",
        "LT": "LTLAI", "LTLAI": "LTLAI", "LITTER": "LTLAI",
        "LITTERTRAP": "LTLAI", "LITTER_TRAP": "LTLAI",
    }
    if isinstance(raw, dict):
        for k, v in raw.items():
            key = alias.get(str(k).upper().replace("-", "_"))
            if key is None:
                _log.warning("exclude_dates: unknown series key %r (ignored)", k)
                continue
            out[key] |= {_as_date_str(d) for d in (v or []) if d}
    else:
        items = raw if isinstance(raw, (list, tuple)) else [raw]
        allset = {_as_date_str(d) for d in items if d}
        for k in keys:
            out[k] |= allset
    return out


def _filter_pld_dates(df, start, end):
    """Restrict a per-(LT, date) frame to ``[start, end]`` (YYYY-MM-DD strings)."""
    out = df
    if start:
        out = out[out["date"] >= str(start)]
    if end:
        out = out[out["date"] <= str(end)]
    return out.reset_index(drop=True)


def _run_longterm_track(*, lt_cfg, eco_lts, per_lt_date_full, gt_short,
                        exclude_hdhp=None):
    """Build the harmonized long-term DHP evaluation track.

    Preprocessing (done once here, before scoring): melt + per-(LT, period)
    woody-minimum subtraction (:func:`load_harmonized_dhp`), then the slope-only
    global calibration to the measured litter-trap LAI over the autumn/winter
    2024/25 overlap (:func:`calibrate_harmonized_slope`). The calibrated series
    is interpolated to the lidar flight dates inside the long ``date_range`` and
    paired with the model prediction. Returns a dict with ``merged_long``,
    ``hdhp_cal``, ``model_pld_long`` and the ``summary`` sub-block.
    """
    csv = lt_cfg.get("csv")
    if not csv:
        raise ValueError(
            "eval.longterm_dhp.enabled is true but no 'csv' path was provided"
        )
    period_splits = list(lt_cfg.get("period_splits") or [])
    id_col = str(lt_cfg.get("id_col", "ID"))
    hdhp = load_harmonized_dhp(
        csv, litter_traps=eco_lts, period_splits=period_splits,
        exclude_dates=exclude_hdhp, id_col=id_col,
        series_end=_as_date_str(lt_cfg.get("series_end")),
        incomplete_period_baseline=str(
            lt_cfg.get("incomplete_period_baseline", "own")
        ),
        woody_subtract=bool(lt_cfg.get("woody_subtract", True)),
    )

    cal_cfg = lt_cfg.get("calibration") or {}
    ov = cal_cfg.get("overlap") or {}
    hdhp_cal, cal_info = calibrate_harmonized_slope(
        hdhp, gt_short,
        overlap_start=_as_date_str(ov.get("start")),
        overlap_end=_as_date_str(ov.get("end")),
        target_col=str(cal_cfg.get("target", "LTLAI")),
    )

    ldr = lt_cfg.get("date_range") or {}
    long_pld = _filter_pld_dates(per_lt_date_full, ldr.get("start"), ldr.get("end"))

    interp_cfg = lt_cfg.get("ground_truth_interpolation") or {}
    interp_on = bool(interp_cfg.get("enabled", True))
    # Flights start 2024-04-30 while the harmonized DHP starts 2024-09-20
    # and ends 2026-05-12, so acquisitions genuinely fall outside the measured
    # span. Default to not extrapolating: those rows stay NaN and drop out of
    # the metrics rather than being scored against a held-flat endpoint.
    extrapolate = bool(interp_cfg.get("extrapolate", False))
    # Off by default: any campaign gap is accepted. Set to e.g. 60 to stop
    # interpolating across the leaf-off gaps that straddle green-up.
    max_gap = interp_cfg.get("max_gap_days")
    max_gap = float(max_gap) if max_gap is not None else None

    def _pair(value_col):
        gt = hdhp_cal[["lt", "date", value_col]]
        if interp_on:
            return interpolate_ground_truth_to_model_dates(
                long_pld, gt, cols=(value_col,), extrapolate=extrapolate,
                max_gap_days=max_gap,
            )
        return long_pld.merge(gt, on=["lt", "date"], how="inner")

    # Calibrated (HDHPLAI) and uncalibrated / min-subtracted-only (HDHP_sub)
    # pairings — the latter to assess the effect of the calibration.
    merged_long = _pair("HDHPLAI")
    merged_long_uncal = _pair("HDHP_sub")
    _log.info(
        "harmonized DHP: paired model with %d calibrated + %d uncalibrated "
        "(LT, date) acquisition(s)", len(merged_long), len(merged_long_uncal),
    )

    summary = summarize_longterm(merged_long, cal_info, value_col="HDHPLAI")
    summary["enabled"] = True
    summary["csv"] = str(csv)
    summary["date_range"] = {"start": ldr.get("start"), "end": ldr.get("end")}
    summary["period_splits"] = period_splits
    summary["series_end"] = _as_date_str(lt_cfg.get("series_end"))
    summary["incomplete_period_baseline"] = str(
        lt_cfg.get("incomplete_period_baseline", "own")
    )
    summary["woody_subtract"] = bool(lt_cfg.get("woody_subtract", True))
    summary["exclude_dates"] = sorted(exclude_hdhp) if exclude_hdhp else []
    summary["ground_truth_interpolation"] = interp_on
    summary["ground_truth_extrapolation"] = extrapolate
    summary["ground_truth_max_gap_days"] = max_gap
    summary["in_situ_span"] = {
        "start": str(hdhp_cal["date"].min()) if not hdhp_cal.empty else None,
        "end": str(hdhp_cal["date"].max()) if not hdhp_cal.empty else None,
    }
    summary["model_date_span"] = {
        "start": str(long_pld["date"].min()) if not long_pld.empty else None,
        "end": str(long_pld["date"].max()) if not long_pld.empty else None,
    }
    uncal = summarize_longterm(merged_long_uncal, cal_info, value_col="HDHP_sub")
    summary["uncalibrated"] = {
        "note": ("harmonized DHP after woody-minimum subtraction but BEFORE the "
                 "slope calibration; compare against the calibrated model_vs_HDHP "
                 "above to assess the calibration"),
        "model_vs_HDHP": uncal["model_vs_HDHP"],
        "per_lt": uncal["per_lt"],
    }
    return {
        "merged_long": merged_long,
        "merged_long_uncal": merged_long_uncal,
        "hdhp_cal": hdhp_cal,
        "model_pld_long": long_pld,
        "summary": summary,
    }


def _resolve_samples_dir(cfg: dict, source: str | None = None) -> tuple[Path, str]:
    """Return ``(samples_dir, label)`` for the chosen source ('raw' | 'cut').

    ``source`` overrides ``eval.source`` from the config; the Beer-Lambert
    baseline forces ``'raw'`` because it needs the uncut point cloud.
    """
    base = samples_subdir_from_cfg(cfg)
    out_root = Path(cfg["output_root"])
    src = str(source or (cfg.get("eval") or {}).get("source", "cut")).lower()
    if src == "raw":
        return out_root / base / "samples", "raw"
    return out_root / cut_subdir_name_from_cfg(base, cfg) / "samples", "cut"


def _has_samples(samples_dir: Path) -> bool:
    """True if ``samples_dir`` holds at least one per-cube sample NPZ."""
    return samples_dir.is_dir() and any(samples_dir.glob("*__c*_*.npz"))


def _resolved_run_config(checkpoint: Path) -> tuple[dict, Path]:
    """Locate the ``config_resolved.yaml`` next to a checkpoint and load it."""
    return load_run_config(checkpoint)


def _build_out_subdir_name(cfg: dict, source_label: str) -> str:
    sm = cfg["samples"]
    eco = cfg.get("ecosense") or {}
    name = (
        f"ecosense_validation_ext{_fmt_m(float(eco.get('cube_extent_m', 18.0)))}m"
        f"_cont{int(sm['context_size_xy'])}m"
        f"_pred{int(sm['prediction_size_xy'])}m"
        f"_stride{int(sm['stride_xy'])}m"
        f"_src{source_label}"
    )
    # The vertical frame of the samples. Without this a Beer-Lambert run on the
    # per-sample-DTM samples and one on the per-cube samples would land in the
    # same folder (source 'raw' carries no cut suffix) and silently overwrite
    # each other. The per-cube frame ('cube') adds no suffix.
    if str(sm.get("ground_reference", "cube")).lower() == "dtm":
        name += "_dtmz"
    # The ground-floor cut only applies to the 'cut' source; the uncut
    # (Beer-Lambert) source has no cut suffix. Reuse the same suffix the sample
    # folders use, so flat / plane-DTM / gridded cuts never collide.
    if source_label != "raw":
        name += cut_subdir_suffix_from_cfg(cfg)
    return name


def _evaluate_checkpoint(args, cfg, eco_eval, sample_files, src_label, samples_dir):
    """Torch path: load checkpoint + training config, run model inference."""
    ckpt = Path(args.checkpoint)
    if not ckpt.is_file():
        raise FileNotFoundError(f"checkpoint not found: {ckpt}")
    train_cfg, run_dir = _resolved_run_config(ckpt)
    # Merge: training config supplies model/data; ecosense config supplies
    # eval-only knobs. The training defaults are kept for fields like
    # ``data.features``, ``data.n_points_per_sample``, ``model.*``.
    merged = dict(train_cfg)
    merged_eval = dict(merged.get("eval", {}) or {})
    merged_eval.update(eco_eval)
    merged["eval"] = merged_eval
    if "train" in cfg:
        # Allow num_workers override from ecosense config.
        merged.setdefault("train", {}).update(cfg.get("train", {}))
    # Allow the ecosense config to override the GPU selection so an eval run
    # does not collide with a training job on the GPU used at training time.
    if "hardware" in cfg:
        merged.setdefault("hardware", {}).update(cfg.get("hardware") or {})

    out_subdir = eco_eval.get("out_subdir") or _build_out_subdir_name(cfg, src_label)
    out_dir = ensure_dir(run_dir / out_subdir)
    dump_yaml(cfg, out_dir / "ecosense_config_resolved.yaml")

    exp_name = str(merged.get("experiment", {}).get("name", "?"))
    per_sample = run_inference(
        sample_files=sample_files, cfg=merged,
        checkpoint=str(ckpt), device=args.device,
    )
    provenance = {
        "mode": "checkpoint",
        "checkpoint": str(ckpt),
        "run_dir": str(run_dir),
        "samples_dir": str(samples_dir),
        "source": src_label,
        "n_sample_files": int(len(sample_files)),
        "ground_truth_csv": str(eco_eval["ground_truth_csv"]),
        "exp_name": exp_name,
    }
    # The LAI cap comes with the run (model.column_cap in config_resolved.yaml) and
    # is applied by run_inference; recorded only when on, so cap-less summaries
    # keep their keys.
    from ..models.column_cap import column_cap_from_model_cfg
    cap = column_cap_from_model_cfg(merged.get("model"))
    if cap.enabled:
        provenance["column_cap"] = cap.to_dict()
    return per_sample, out_dir, exp_name, provenance


def _evaluate_beer_lambert(args, cfg, eco_eval, sample_files, src_label, samples_dir):
    """Beer-Lambert path: label-free gap-fraction inversion on the uncut
    ecosense samples.

    There is no training and no synthetic data: the only parameter is the
    optical constant ``G(theta)/cos(theta)``, read from the ecosense config
    ``baselines.beer_lambert`` block. Output is written under
    ``<output_dir>/<experiment_name>/beer_lambert/<out_subdir>``.
    """
    from ..models.baselines import BeerLambertBaseline
    from ..utils.resources import cap_thread_pools

    hw = cfg.get("hardware", {}) or {}
    cpu_limit = args.cpu_limit if args.cpu_limit is not None else hw.get("cpu_limit")
    if cpu_limit is not None:
        cpu_limit = int(cpu_limit)
        cap_thread_pools(cpu_limit)
    ram_limit_gb = hw.get("ram_limit_gb")
    ram_limit_gb = float(ram_limit_gb) if ram_limit_gb is not None else None

    # Profile geometry must match the ecosense samples.
    n_z = resolve_n_z(cfg)
    dz = float(cfg["samples"]["prediction_size_z"])

    bcfg = cfg.get("baselines", {}) or {}
    blcfg = bcfg.get("beer_lambert", {}) or {}
    g_const = float(blcfg.get("G_theta_over_cos_theta", 1.0))
    omega = float(blcfg.get("clumping_factor", 1.0))
    model = BeerLambertBaseline(
        n_z=n_z, z0=0.0, dz=dz,
        G_theta_over_cos_theta=g_const, clumping_factor=omega,
    )

    _log.info(
        "beer_lambert: inverting %d uncut ecosense sample(s) "
        "(G/cos=%.3f, clumping=%.3f, n_z=%d, dz=%.2f)",
        len(sample_files), g_const, omega, n_z, dz,
    )
    per_sample = run_baseline_inference(
        sample_files=sample_files, model=model, ram_limit_gb=ram_limit_gb,
    )

    base_exp = str(bcfg.get("experiment_name", "ecosense_baselines"))
    out_root = Path(bcfg.get("output_dir", "runs")) / base_exp / "beer_lambert"
    out_subdir = eco_eval.get("out_subdir") or _build_out_subdir_name(cfg, src_label)
    out_dir = ensure_dir(out_root / out_subdir)
    dump_yaml(cfg, out_dir / "ecosense_config_resolved.yaml")

    exp_name = f"{base_exp}/beer_lambert"
    provenance = {
        "mode": "baseline",
        "baseline": "beer_lambert",
        "G_theta_over_cos_theta": g_const,
        "clumping_factor": omega,
        "samples_dir": str(samples_dir),
        "source": src_label,
        "n_sample_files": int(len(sample_files)),
        "ground_truth_csv": str(eco_eval["ground_truth_csv"]),
        "exp_name": exp_name,
    }
    return per_sample, out_dir, exp_name, provenance


def _evaluate_random_forest(args, cfg, eco_eval, sample_files, src_label, samples_dir):
    """Random-Forest path: load the model fitted by ``ml-lidar-lai-baselines``
    on the synthetic train split and predict on the (cut) ecosense samples.

    The model is *not* re-fit here -- it is loaded from
    ``runs/<baselines_exp>/random_forest/model.joblib`` so the ecosense run
    measures transfer of the exact model whose synthetic-test scores live in
    that same folder. CPU/RAM limits come from the baselines config
    (``hardware`` block) and the ``--cpu-limit`` flag.
    """
    from ..models.baselines import RandomForestFeatureBaseline
    from ..models.column_cap import describe as describe_column_cap
    from ..utils.resources import cap_thread_pools

    bcfg = load_config(args.baselines_config)

    # Resource limits (mirrors cli/baselines.py).
    hw = bcfg.get("hardware", {}) or {}
    cpu_limit = args.cpu_limit if args.cpu_limit is not None else hw.get("cpu_limit")
    if cpu_limit is not None:
        cpu_limit = int(cpu_limit)
        cap_thread_pools(cpu_limit)
    ram_limit_gb = hw.get("ram_limit_gb")
    ram_limit_gb = float(ram_limit_gb) if ram_limit_gb is not None else None

    # Profile geometry must match the ecosense samples (same SampleSpec).
    n_z = resolve_n_z(cfg)
    dz = float(cfg["samples"]["prediction_size_z"])

    # Locate the model persisted by the synthetic baselines CLI.
    base_exp = str(bcfg.get("experiment", {}).get("name", "baselines"))
    rf_dir = Path(bcfg.get("experiment", {}).get("output_dir", "runs")) / base_exp / "random_forest"
    model_path = rf_dir / "model.joblib"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"fitted RandomForest not found at {model_path}. Run "
            f"`ml-lidar-lai-baselines --config {args.baselines_config}` first to "
            f"fit + persist the model on the synthetic train split."
        )
    model = RandomForestFeatureBaseline.load(model_path)
    if int(model.n_z) != n_z:
        _log.warning(
            "n_z mismatch: ecosense=%d vs persisted RandomForest=%d. The model "
            "was fit on a different profile geometry (prediction_size_z / "
            "max_height_m); predictions may be misaligned.",
            n_z, int(model.n_z),
        )
    # Re-apply the CPU budget to the loaded forests for inference.
    model.n_jobs = cpu_limit if cpu_limit is not None else model.n_jobs
    model.rf_total_.n_jobs = model.n_jobs
    model.rf_profile_.n_jobs = model.n_jobs
    # LAI cap: fixed when the forest was fitted and stored in model.joblib (a
    # model without a stored cap loads with it off). A column_cap block in the
    # baselines config must agree with it, so a capped and an uncapped evaluation
    # of the same model can never be mixed up in the same output folder.
    cap = _check_rf_column_cap(model, bcfg, model_path)
    _log.info("loaded RandomForest %s (n_z=%d, dz=%.2f); predicting on %d ecosense sample(s)",
              model_path, int(model.n_z), float(model.dz), len(sample_files))
    if cap.enabled:
        _log.info("%s (baselines.random_forest.column_cap, stored in model.joblib)",
                  describe_column_cap(cap))

    per_sample = run_baseline_inference(
        sample_files=sample_files, model=model, ram_limit_gb=ram_limit_gb,
    )

    out_subdir = eco_eval.get("out_subdir") or _build_out_subdir_name(cfg, src_label)
    out_dir = ensure_dir(rf_dir / out_subdir)
    dump_yaml(cfg, out_dir / "ecosense_config_resolved.yaml")

    exp_name = f"{base_exp}/random_forest"
    provenance = {
        "mode": "baseline",
        "baseline": "random_forest",
        "baselines_config": str(Path(args.baselines_config).resolve()),
        "model_path": str(model_path),
        "samples_dir": str(samples_dir),
        "source": src_label,
        "n_sample_files": int(len(sample_files)),
        "ground_truth_csv": str(eco_eval["ground_truth_csv"]),
        "exp_name": exp_name,
    }
    if cap.enabled:   # recorded only when on, so cap-less summaries keep their keys
        provenance["column_cap"] = cap.to_dict()
    return per_sample, out_dir, exp_name, provenance


def _check_rf_column_cap(model, bcfg: dict, model_path: Path):
    """Return the LAI cap stored in a loaded Random Forest; fail on a config mismatch.

    The cap of a Random Forest is set when it is fitted (``ml-lidar-lai-baselines``
    reads ``baselines.random_forest.column_cap`` and stores it in ``model.joblib``).
    When the baselines config given here carries a ``column_cap`` block too, its
    effective setting (on/off and, when on, ``min_returns``) must match the stored
    one; a block that is absent defers to the model.
    """
    from ..models.column_cap import column_cap_from_cfg
    stored = model.column_cap_config
    rf_block = ((bcfg.get("baselines") or {}).get("random_forest") or {})
    if "column_cap" in rf_block:
        wanted = column_cap_from_cfg(rf_block["column_cap"])
        if wanted.effective() != stored.effective():
            raise ValueError(
                f"baselines.random_forest.column_cap {wanted.to_dict()} does not match "
                f"the cap stored with the fitted Random Forest {model_path} "
                f"({stored.to_dict() if stored.enabled else 'off'}). The cap is fixed "
                f"when the forest is fitted: re-fit with ml-lidar-lai-baselines, or "
                f"evaluate with the config the model was fitted with."
            )
    return stored


def main() -> int:
    parser = base_parser("Evaluate a trained model or non-deep baseline on the ecosense real-world cubes.")
    parser.add_argument("--checkpoint", default=None, type=str,
                        help="Path to a trained model .pt (best.pt or last.pt). "
                             "Mutually exclusive with --baseline.")
    parser.add_argument("--device", default=None, type=str,
                        help="Override device (e.g. cuda:0, cpu). Checkpoint path only.")
    parser.add_argument("--baseline", default=None,
                        choices=["beer_lambert", "random_forest"],
                        help="Evaluate a non-deep baseline instead of a checkpoint. "
                             "'random_forest' loads the forest fitted with "
                             "--baselines-config; 'beer_lambert' is label-free "
                             "and runs directly on the uncut ecosense samples.")
    parser.add_argument("--baselines-config", default=None, type=str,
                        help="Baselines config the Random Forest was fitted with "
                             "(ml-lidar-lai-baselines); the forest is read from "
                             "runs/<experiment.name>/random_forest/model.joblib. "
                             "Required with --baseline random_forest, not used otherwise.")
    parser.add_argument("--buffer-radius", default=None, type=float,
                        help="Litter-trap crown buffer radius in meters. Every "
                             "2x2 m footprint whose square is touched by this "
                             "disk (LT centered) is averaged into the per-(LT, "
                             "date) model LAI. Overrides eval.buffer_radius_m "
                             "(default 5.3).")
    args = parser.parse_args()
    if args.baseline == "random_forest" and not args.baselines_config:
        parser.error("--baseline random_forest needs --baselines-config, the baselines "
                     "config the forest was fitted with")
    cfg = bootstrap(args)
    eco_eval = cfg.get("eval") or {}

    if (args.checkpoint is None) == (args.baseline is None):
        _log.error("provide exactly one of --checkpoint or --baseline")
        return 2

    # Beer-Lambert needs the uncut point cloud, so it forces the 'raw' source
    # regardless of eval.source; all other modes honor eval.source ('cut').
    forced_source = "raw" if args.baseline == "beer_lambert" else None
    samples_dir, src_label = _resolve_samples_dir(cfg, source=forced_source)

    # For Beer-Lambert, generate the uncut samples on demand if they are
    # missing so the baseline works for any current config without a separate
    # make-samples step.
    if args.baseline == "beer_lambert" and not _has_samples(samples_dir):
        from .ecosense_make_samples import build_samples
        _log.info("uncut ecosense samples not found at %s; building them now", samples_dir)
        rc = build_samples(cfg)
        if not _has_samples(samples_dir):
            _log.error("failed to build uncut ecosense samples (rc=%s) under %s", rc, samples_dir)
            return 2

    if not samples_dir.is_dir():
        _log.error("ecosense samples directory not found: %s", samples_dir)
        return 2

    eco_lts = list(eco_eval.get("litter_traps") or (cfg.get("ecosense") or {}).get("litter_traps") or [])
    dr = eco_eval.get("date_range") or {}
    # Optional harmonized long-term DHP track (its own, longer date range).
    lt_cfg = eco_eval.get("longterm_dhp") or {}
    lt_enabled = bool(lt_cfg.get("enabled", False))
    lt_dr = (lt_cfg.get("date_range") or {}) if lt_enabled else {}
    # Sample discovery must span both windows so the model is scored on every
    # flight in either the short-term (LT/short-DHP) or long-term (harmonized
    # DHP) range.
    disc_start = _union_start(dr.get("start"), lt_dr.get("start")) if lt_enabled else _as_date_str(dr.get("start"))
    disc_end = _union_end(dr.get("end"), lt_dr.get("end")) if lt_enabled else _as_date_str(dr.get("end"))
    sample_files = discover_sample_files(
        samples_dir,
        litter_traps=eco_lts,
        date_start=disc_start,
        date_end=disc_end,
    )
    if not sample_files:
        _log.error("no sample files match the LT/date filters under %s", samples_dir)
        return 2

    # ---- Crown-buffer footprint selection ---------------------------------
    # The LT represents an ~10 m diameter crown (radius `buffer_radius_m`,
    # default 5.3 m). Keep only the 2x2 m footprints whose square is touched by
    # that disk; this also enforces that the full spatial context is available
    # (it raises and stops if any touched footprint lacks a prediction).
    sm = cfg["samples"]
    eco = cfg.get("ecosense") or {}
    buffer_radius_m = (
        float(args.buffer_radius) if args.buffer_radius is not None
        else float(eco_eval.get("buffer_radius_m", 5.3))
    )
    spec = spec_from_cfg(cfg)
    try:
        sample_files = select_buffer_samples(
            sample_files, spec=spec, buffer_radius_m=buffer_radius_m,
        )
    except ValueError as e:
        _log.error("crown-buffer selection failed: %s", e)
        return 2
    if not sample_files:
        _log.error("no footprints fall inside the %.3f m crown buffer", buffer_radius_m)
        return 2

    _log.info("running %s on %d sample(s) from %s [src=%s, buffer_radius=%.3f m]",
              args.baseline or "checkpoint", len(sample_files), samples_dir,
              src_label, buffer_radius_m)

    with stage_timer("ecosense_evaluate"):
        if args.baseline == "beer_lambert":
            per_sample, out_dir, exp_name, provenance = _evaluate_beer_lambert(
                args, cfg, eco_eval, sample_files, src_label, samples_dir,
            )
        elif args.baseline == "random_forest":
            per_sample, out_dir, exp_name, provenance = _evaluate_random_forest(
                args, cfg, eco_eval, sample_files, src_label, samples_dir,
            )
        else:
            per_sample, out_dir, exp_name, provenance = _evaluate_checkpoint(
                args, cfg, eco_eval, sample_files, src_label, samples_dir,
            )

        per_lt_date_full = aggregate_per_lt_date(per_sample)

        # ---- Short-term track (litter trap + short-term DHP) --------------
        # Restricted to the short-term eval date range so the 2025 flights
        # discovered for the long-term track do not extrapolate the autumn-2024
        # LT/DHP series.
        exclude = _resolve_exclude_dates(eco_eval.get("exclude_dates"))
        short_pld = _filter_pld_dates(per_lt_date_full, dr.get("start"), dr.get("end"))
        gt = load_lt_results(
            eco_eval["ground_truth_csv"],
            litter_traps=eco_lts,
            date_start=_as_date_str(dr.get("start")),
            date_end=_as_date_str(dr.get("end")),
            dhp_offleaf=eco_eval.get("dhp_offleaf_subtract"),
            exclude_dates={"LTLAI": exclude["LTLAI"], "DHPLAI": exclude["DHPLAI"]},
        )
        interp_cfg = eco_eval.get("ground_truth_interpolation") or {}
        if bool(interp_cfg.get("enabled", False)):
            # The short-term LT/DHP record spans only 2024-09-20..2024-12-16
            # while the lidar record runs 2024-04-30..2026-06-23, so most
            # flights sit outside it. extrapolate=False leaves those NaN.
            _mg = interp_cfg.get("max_gap_days")
            merged_df = interpolate_ground_truth_to_model_dates(
                short_pld, gt,
                extrapolate=bool(interp_cfg.get("extrapolate", False)),
                max_gap_days=float(_mg) if _mg is not None else None,
            )
            n_scored = int(merged_df[["LTLAI", "DHPLAI"]].notna().any(axis=1).sum())
            _log.info(
                "ground-truth interpolation enabled: %d model (LT, date) "
                "acquisitions, %d of them inside the in-situ measured span "
                "and therefore scored",
                len(merged_df), n_scored,
            )
        else:
            merged_df = merge_with_ground_truth(short_pld, gt)
        if merged_df.empty:
            _log.warning(
                "no (LT, date) matches between predictions and ground truth — "
                "check date_range / litter_traps and that LT_results.csv covers "
                "the requested period",
            )
        summary = summarize(merged_df)
        summary["provenance"] = provenance
        summary["aggregation"] = {
            "method": "crown_buffer_footprints",
            "buffer_radius_m": float(buffer_radius_m),
            "cube_extent_m": float(spec.cube_extent_m),
            "prediction_size_xy_m": int(spec.prediction_size_xy),
            "context_size_xy_m": int(spec.context_size_xy),
            "stride_xy_m": int(spec.stride_xy),
            "n_footprints_per_cube": len(
                buffer_required_cells(spec, buffer_radius_m)
            ),
        }
        summary["ground_truth_options"] = {
            "interpolated_to_model_dates": bool(interp_cfg.get("enabled", False)),
            "dhp_offleaf_subtract": dict(eco_eval.get("dhp_offleaf_subtract") or {})
            or {"enabled": False},
            "exclude_dates": {k: sorted(v) for k, v in exclude.items() if v},
        }

        # ---- Long-term harmonized DHP track (optional) --------------------
        lt_track = None
        if lt_enabled:
            try:
                lt_track = _run_longterm_track(
                    lt_cfg=lt_cfg, eco_lts=eco_lts,
                    per_lt_date_full=per_lt_date_full, gt_short=gt,
                    exclude_hdhp=exclude["HDHP"],
                )
                summary["longterm_dhp"] = lt_track["summary"]
            except (FileNotFoundError, ValueError) as e:
                _log.error("harmonized long-term DHP track failed: %s", e)
                summary["longterm_dhp"] = {"enabled": True, "error": str(e)}
                lt_track = None
        else:
            summary["longterm_dhp"] = {"enabled": False}

        write_outputs(
            per_sample=per_sample, per_lt_date=short_pld,
            merged=merged_df, summary=summary, out_dir=out_dir,
            prediction_size_z=float(cfg["samples"]["prediction_size_z"]),
            exp_name=exp_name,
            gt=gt,
        )
        if lt_track is not None:
            write_longterm_outputs(
                merged_long=lt_track["merged_long"],
                merged_long_uncal=lt_track["merged_long_uncal"],
                hdhp_cal=lt_track["hdhp_cal"],
                gt_short=gt,
                model_pld_long=lt_track["model_pld_long"],
                out_dir=out_dir,
                calibration=lt_track["summary"].get("calibration"),
                date_start=_as_date_str(lt_dr.get("start")),
                date_end=_as_date_str(lt_dr.get("end")),
                exp_name=exp_name,
            )
    _log.info("ecosense validation complete -> %s", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
