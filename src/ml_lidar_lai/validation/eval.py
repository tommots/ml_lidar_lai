"""Evaluate a trained model on the ecosense real-world cubes and compare its
per-(LT, date) LAI prediction to in-situ litter-trap LAI (LTLAI) and
hemispherical-photo LAI (DHPLAI).

Aggregation rule
----------------
For one (LT, date) the input cube is 18 x 18 x 50 m and is tiled into a grid
of 2 x 2 m prediction footprints (each with a 6 x 6 m context window). The
litter trap is treated as the center of a circular crown projection of radius
``eval.buffer_radius_m`` (default 5.3 m — the LT represents an ~10 m diameter
crown at ~30 m height, i.e. a ~10 deg half-angle in the hemispherical photos;
see https://bg.copernicus.org/articles/23/1949/2026/bg-23-1949-2026.html). The
(LT, date) prediction is the **arithmetic mean over every footprint whose
2 x 2 m square is touched by that buffer disk** (see
:func:`ml_lidar_lai.validation.ecosense.buffer_required_cells`). The std-dev of
those footprints is reported alongside as an indication of within-cube
horizontal variability. The footprint selection is enforced *before* inference;
if any touched footprint lacks the full spatial context the run stops with an
error rather than averaging an incomplete set.

The vertical profile prediction is averaged the same way and stored too
(useful for diagnostics — no in-situ vertical profile is available for
comparison).
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from ..utils.io import ensure_dir
from ..utils.logging_utils import get_logger

_log = get_logger(__name__)


def _json_default(obj):
    """JSON fallback encoder for the summary payload.

    Handles the types that can leak into ``summary`` but are not natively
    JSON-serializable: ``datetime.date`` / ``datetime`` (e.g. an unquoted
    ``reference_date: 2024-12-16`` from the YAML config, which PyYAML parses as
    a ``datetime.date``) become ISO strings, numpy scalars become Python
    floats, and everything else falls back to ``float`` (numpy numeric types).
    """
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if isinstance(obj, np.generic):
        return obj.item()
    return float(obj)


# --------------------------------------------------------------------------- #
# Inputs                                                                       #
# --------------------------------------------------------------------------- #

def load_lt_results(
    csv_path: str | Path,
    *,
    plot_col: str = "plot",
    date_col: str = "date",
    dhp_col: str = "DHPLAI",
    lt_col: str = "LTLAI",
    litter_traps: Optional[Iterable[str]] = None,
    date_start: Optional[str] = None,
    date_end: Optional[str] = None,
    dhp_offleaf: Optional[dict] = None,
    exclude_dates: Optional[dict] = None,
) -> pd.DataFrame:
    """Read ``LT_results.csv`` and return a tidy filtered DataFrame.

    Columns: ``lt``, ``date`` (str YYYY-MM-DD), ``DHPLAI``, ``LTLAI``.

    ``dhp_offleaf`` (optional) enables the off-leaf DHP baseline subtraction.
    Near leaf-off, the hemispherical-photo LAI (DHPLAI) still reports a residual
    LAI > 0 (woody material / remaining leaves) although the working assumption
    is ~0 at the end of the growing season. When
    ``dhp_offleaf = {"enabled": True, "reference_date": "YYYY-MM-DD"}`` the per-LT
    minimum DHPLAI on ``reference_date`` is subtracted from every DHPLAI value of
    that LT and the result is clipped at 0. The subtraction is computed *before*
    the date/LT filters so the reference is available even when it falls outside
    the requested ``date_range``. The source CSV is never modified; only DHPLAI
    is affected (LTLAI is left untouched).

    ``exclude_dates`` (optional) is a ``{"LTLAI": [...], "DHPLAI": [...]}`` map of
    dates (``YYYY-MM-DD``) to drop from each series (e.g. a DHP campaign with
    faulty camera settings). The affected value is set to NaN *before* the
    off-leaf subtraction and the interpolation, so the excluded date cannot bias
    the reference minimum or the interpolated ground truth, while the *other*
    series on that same date is preserved.
    """
    df = pd.read_csv(csv_path)
    missing = {plot_col, date_col, dhp_col, lt_col} - set(df.columns)
    if missing:
        raise ValueError(
            f"{csv_path}: missing columns {sorted(missing)} (have {list(df.columns)})"
        )
    df = df.rename(columns={plot_col: "lt", date_col: "date",
                            dhp_col: "DHPLAI", lt_col: "LTLAI"})
    df["lt"] = df["lt"].astype(str).str.strip()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    # Per-series date exclusions (before off-leaf subtraction / interpolation).
    if exclude_dates:
        for col in ("LTLAI", "DHPLAI"):
            ex = {str(d) for d in (exclude_dates.get(col) or ())}
            if ex:
                n = int(df["date"].isin(ex).sum())
                df.loc[df["date"].isin(ex), col] = np.nan
                _log.info("%s: excluded %d value(s) on dates %s",
                          col, n, sorted(ex))
    # Off-leaf DHP baseline subtraction (before any filtering).
    if dhp_offleaf and bool(dhp_offleaf.get("enabled", False)):
        ref_raw = dhp_offleaf.get("reference_date")
        if ref_raw is None:
            raise ValueError(
                "dhp_offleaf.enabled is true but no reference_date was provided"
            )
        ref_date = pd.to_datetime(str(ref_raw)).strftime("%Y-%m-%d")
        ref_rows = df[df["date"] == ref_date]
        if ref_rows.empty:
            _log.warning(
                "dhp_offleaf: no rows on reference_date=%s; DHP unchanged", ref_date,
            )
        else:
            base = ref_rows.groupby("lt")["DHPLAI"].min()
            df["DHPLAI"] = (
                df["DHPLAI"] - df["lt"].map(base).fillna(0.0)
            ).clip(lower=0.0)
            _log.info(
                "dhp_offleaf: subtracted per-LT min DHP on %s from %d LT(s)",
                ref_date, int(base.notna().sum()),
            )
    if litter_traps is not None:
        df = df[df["lt"].isin(set(litter_traps))]
    if date_start is not None:
        df = df[df["date"] >= str(date_start)]
    if date_end is not None:
        df = df[df["date"] <= str(date_end)]
    return df.reset_index(drop=True)


def load_harmonized_dhp(
    csv_path: str | Path,
    *,
    litter_traps: Optional[Iterable[str]] = None,
    period_splits: Optional[Iterable[str]] = None,
    exclude_dates: Optional[Iterable[str]] = None,
    id_col: str = "ID",
    series_end: Optional[str] = None,
    incomplete_period_baseline: str = "own",
    woody_subtract: bool = True,
) -> pd.DataFrame:
    """Read the harmonized long-term DHP series and apply the per-(LT, period)
    woody-minimum subtraction.

    ``ECOSENSE_PAI_CORRECTED.csv`` is a *wide* table: one row per litter trap
    (``id_col``) and one column per DHP campaign date (header ``YYYYMMDD``). The
    values are a harmonized plant area index (leaves + woody parts). At the end
    of every growth period only the woody parts remain for the broadleaf
    evaluation traps, so — exactly as for the short-term DHP series — the
    per-(LT, period) minimum is subtracted to approximate a leaf-only LAI.

    Growth periods are delimited by ``period_splits`` (a list of ``YYYY-MM-DD``
    boundary dates): every campaign date strictly before the first split is
    period 0, dates in ``[split[0], split[1])`` are period 1, and so on. Each
    period must span one green-up **through the following leaf-off minimum**
    (e.g. period 24/25 = 2024-09-20 .. 2025-03-24, period 25/26 = 2025-04-11 ..
    2026-02-24).

    A **still-running season** has not reached its leaf-off minimum, so its own
    minimum is a mid-green-up reading rather than a woody baseline. Two ways to
    deal with that, and they are alternatives:

    ``series_end``
        Truncate the harmonized series at that campaign date, dropping the
        unfinished season entirely. Only the reference series is truncated —
        the model is still predicted and plotted on every flight.

    ``incomplete_period_baseline='previous'``
        Keep the unfinished season and subtract the previous period's per-trap
        woody minimum from it instead of its own. This rests on woody area
        changing very little from one year to the next, which is a reasonable
        approximation for mature broadleaf stands over a single year — it lets
        the trailing season be evaluated rather than discarded. ``'own'``
        (default) uses each period's own minimum.

    A warning is emitted whenever a period's minimum falls on that period's
    first campaign, which is the signature of a season whose leaf-off end was
    never observed.

    ``woody_subtract=False``
        Take the source as **already leaf-only** and subtract nothing. Use it
        when the woody correction was applied upstream, as in
        ``LAI_woody_corrected_*.csv``, where subtracting a per-period minimum
        here would remove the leaf signal a second time. ``woody_min`` is then
        0 for every row and ``HDHP_sub`` equals ``HDHP_raw``; the column set is
        unchanged, so the audit CSV and every downstream consumer keep their
        shape. ``period_splits``, ``series_end`` and
        ``incomplete_period_baseline`` still delimit and truncate the series,
        but no baseline is derived from them. Leave it at the default ``True``
        to reproduce results computed from a PAI source.

    Returns tidy columns: ``lt``, ``date`` (``YYYY-MM-DD``), ``HDHP_raw``
    (the melted PAI — leaves *and* wood), ``period`` (int), ``woody_min`` (the
    baseline actually subtracted, so a carried-forward one is auditable) and
    ``HDHP_sub`` (the leaf-only LAI: raw minus that baseline, clipped at 0).
    The source CSV is never modified.
    """
    if incomplete_period_baseline not in ("own", "previous"):
        raise ValueError(
            f"incomplete_period_baseline must be 'own' or 'previous' "
            f"(got {incomplete_period_baseline!r})"
        )
    df = pd.read_csv(csv_path)
    if id_col not in df.columns:
        raise ValueError(
            f"{csv_path}: missing id column {id_col!r} (have {list(df.columns)})"
        )
    date_cols = [c for c in df.columns if c != id_col]
    long = df.melt(id_vars=id_col, value_vars=date_cols,
                   var_name="date", value_name="HDHP_raw")
    long = long.rename(columns={id_col: "lt"})
    long["lt"] = long["lt"].astype(str).str.strip().str.upper()
    long["date"] = pd.to_datetime(long["date"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
    if litter_traps is not None:
        long = long[long["lt"].isin({str(t).upper() for t in litter_traps})]
    if exclude_dates:
        ex = {str(d) for d in exclude_dates}
        n0 = len(long)
        long = long[~long["date"].isin(ex)]
        _log.info("harmonized DHP: excluded %d row(s) on dates %s",
                  n0 - len(long), sorted(ex))
    long = long.dropna(subset=["HDHP_raw"]).reset_index(drop=True)
    # Truncate before assigning periods / minima, so a dropped incomplete
    # season cannot influence anything that is kept.
    if series_end is not None:
        n0 = len(long)
        dropped = sorted(set(long.loc[long["date"] > str(series_end), "date"]))
        long = long[long["date"] <= str(series_end)].reset_index(drop=True)
        if dropped:
            _log.info(
                "harmonized DHP: series_end=%s dropped %d value(s) on %d later "
                "campaign(s) %s — an unfinished season has no leaf-off minimum "
                "to subtract, so its LAI is not comparable",
                series_end, n0 - len(long), len(dropped), dropped,
            )
    splits = sorted(
        pd.to_datetime(str(s)).strftime("%Y-%m-%d") for s in (period_splits or [])
    )
    long["period"] = long["date"].map(lambda d: int(sum(d >= s for s in splits)))

    if not woody_subtract:
        # The source already carries leaf-only LAI, so there is no woody
        # residual left to remove and subtracting a per-period minimum would
        # cut into the leaves themselves. Everything below this point derives
        # or carries forward such a baseline, so it is all skipped.
        if incomplete_period_baseline != "own":
            _log.warning(
                "harmonized DHP: incomplete_period_baseline=%r is ignored "
                "because woody_subtract=false — no baseline is derived.",
                incomplete_period_baseline,
            )
        long["woody_min"] = 0.0
        long["HDHP_sub"] = long["HDHP_raw"].clip(lower=0.0)
        _log.info(
            "harmonized DHP: %d (LT, date) values across %d trap(s), %d "
            "period(s), %s .. %s; woody_subtract=false, the source is taken as "
            "leaf-only LAI and nothing is subtracted",
            len(long), long["lt"].nunique(), long["period"].nunique(),
            long["date"].min(), long["date"].max(),
        )
        return long.sort_values(["lt", "date"]).reset_index(drop=True)

    # Per-(trap, period) woody minimum, then optionally override the TRAILING
    # period — the only one that can still be running — with the previous
    # period's baseline.
    mins = long.groupby(["lt", "period"])["HDHP_raw"].min()
    baseline = mins.copy()
    periods = sorted(long["period"].unique())
    handled: set[int] = set()   # periods whose baseline was carried forward
    if incomplete_period_baseline == "previous" and len(periods) > 1:
        last, prev = periods[-1], periods[-2]
        carried, missing = [], []
        for lt in sorted(long.loc[long["period"] == last, "lt"].unique()):
            if (lt, prev) in mins.index:
                baseline[(lt, last)] = mins[(lt, prev)]
                carried.append((lt, float(mins[(lt, last)]), float(mins[(lt, prev)])))
            else:
                missing.append(lt)
        if carried:
            handled.add(last)
            deltas = [own - prv for _lt, own, prv in carried]
            _log.info(
                "harmonized DHP: period %d (%s .. %s) is treated as unfinished — "
                "its woody baseline is carried forward from period %d for %d "
                "trap(s). Own-minimum would have been %.2f higher on average "
                "(range %+.2f .. %+.2f), which is the green-up bias this avoids.",
                last, long.loc[long["period"] == last, "date"].min(),
                long.loc[long["period"] == last, "date"].max(), prev, len(carried),
                float(np.mean(deltas)), float(np.min(deltas)), float(np.max(deltas)),
            )
        if missing:
            _log.warning(
                "harmonized DHP: %d trap(s) in period %d have no period-%d "
                "measurement to carry forward, so they keep their own minimum: %s",
                len(missing), last, prev, missing,
            )
    elif incomplete_period_baseline == "previous":
        _log.warning(
            "harmonized DHP: incomplete_period_baseline='previous' but only one "
            "growth period is present — nothing to carry forward."
        )

    long["woody_min"] = pd.MultiIndex.from_arrays(
        [long["lt"], long["period"]]
    ).map(baseline)
    long["HDHP_sub"] = (long["HDHP_raw"] - long["woody_min"]).clip(lower=0.0)

    # Diagnostic: a period whose minimum sits on its first campaign never
    # reached its leaf-off end, so the subtracted "woody baseline" is really a
    # green-up reading and every value in that period is deflated.
    for period, grp in long.groupby("period"):
        if int(period) in handled:
            continue   # already dealt with by the carry-forward above
        first_date = grp["date"].min()
        n_lt = grp["lt"].nunique()
        at_first = sum(
            1 for _lt, g in grp.groupby("lt")
            if not g.empty and g.loc[g["HDHP_raw"].idxmin(), "date"] == first_date
        )
        if n_lt and at_first >= max(1, n_lt // 2):
            _log.warning(
                "harmonized DHP period %d (%s .. %s): the woody minimum falls on "
                "the FIRST campaign for %d/%d trap(s). This period looks like an "
                "unfinished season — its leaf-off end was never measured, so the "
                "subtracted baseline is a green-up value and HDHP_sub is "
                "deflated. Set longterm_dhp.incomplete_period_baseline: previous "
                "to carry the preceding season's baseline forward, or "
                "longterm_dhp.series_end to cut it off.",
                period, first_date, grp["date"].max(), at_first, n_lt,
            )
    _log.info(
        "harmonized DHP: %d (LT, date) values across %d trap(s), %d period(s), "
        "%s .. %s; per-(LT, period) woody minimum subtracted (PAI -> LAI)",
        len(long), long["lt"].nunique(), long["period"].nunique(),
        long["date"].min(), long["date"].max(),
    )
    return long.sort_values(["lt", "date"]).reset_index(drop=True)


def calibrate_harmonized_slope(
    hdhp_long: pd.DataFrame,
    lt_df: pd.DataFrame,
    *,
    overlap_start: Optional[str] = None,
    overlap_end: Optional[str] = None,
    target_col: str = "LTLAI",
) -> tuple[pd.DataFrame, dict]:
    """Slope-only (through-origin) global calibration of the harmonized DHP.

    The harmonization introduces a systematic *multiplicative* difference to
    the measured litter-trap LAI (the in-situ reference the DHP was derived
    from). A single global slope is fitted, pooled over all litter traps and
    every overlap date, with the intercept fixed at 0 — the additive offset is
    already removed by the per-(LT, period) woody-minimum subtraction in
    :func:`load_harmonized_dhp`, so only the scale needs correcting.

    The slope minimizes ``sum_i (target_i - slope * HDHP_sub_i)^2`` over the
    overlap window (default: the autumn/winter 2024/25 dates shared by both
    series), i.e. ``slope = sum(x*y) / sum(x*x)`` with ``x = HDHP_sub`` and
    ``y = target``.

    Returns ``(calibrated, info)`` where ``calibrated`` is ``hdhp_long`` with an
    added ``HDHPLAI`` column (``= slope * HDHP_sub``, clipped at 0) and ``info``
    records the slope, intercept, and the number of overlap points used.
    """
    ov = hdhp_long.merge(
        lt_df[["lt", "date", target_col]], on=["lt", "date"], how="inner",
    )
    if overlap_start is not None:
        ov = ov[ov["date"] >= str(overlap_start)]
    if overlap_end is not None:
        ov = ov[ov["date"] <= str(overlap_end)]
    ov = ov.dropna(subset=["HDHP_sub", target_col])
    x = ov["HDHP_sub"].to_numpy(dtype=float)
    y = ov[target_col].to_numpy(dtype=float)
    denom = float(np.sum(x * x))
    if x.size == 0 or denom <= 0.0:
        slope = 1.0
        _log.warning(
            "harmonized DHP calibration: no usable overlap points "
            "(target=%s, window=[%s, %s]); slope defaults to 1.0",
            target_col, overlap_start, overlap_end,
        )
    else:
        slope = float(np.sum(x * y) / denom)
    out = hdhp_long.copy()
    out["HDHPLAI"] = (slope * out["HDHP_sub"]).clip(lower=0.0)
    info = {
        "target": target_col,
        "slope": slope,
        "intercept": 0.0,
        "through_origin": True,
        "n_overlap_points": int(x.size),
        "overlap": {"start": overlap_start, "end": overlap_end},
    }
    _log.info(
        "harmonized DHP calibration: HDHPLAI = %.4f * HDHP_sub "
        "(through origin, vs %s, %d overlap point(s))",
        slope, target_col, int(x.size),
    )
    return out.sort_values(["lt", "date"]).reset_index(drop=True), info


def discover_sample_files(
    samples_root: Path,
    *,
    litter_traps: Optional[Iterable[str]] = None,
    date_start: Optional[str] = None,
    date_end: Optional[str] = None,
) -> list[str]:
    """Return all ecosense sample NPZ files matching the LT/date filter.

    The samples are expected to live at ``<samples_root>/<LT>_<date>__c*.npz``.
    """
    samples_root = Path(samples_root)
    if not samples_root.is_dir():
        raise FileNotFoundError(f"samples_root not found: {samples_root}")
    lts = set(litter_traps) if litter_traps is not None else None
    out: list[str] = []
    for f in sorted(samples_root.glob("*__c*_*.npz")):
        # Filename: <LT>_<YYYY-MM-DD>__c<ix>_<iy>.npz
        stem = f.stem
        try:
            stand_id = stem.split("__c")[0]
            lt, date = stand_id.split("_", 1)
        except ValueError:
            continue
        if lts is not None and lt not in lts:
            continue
        if date_start is not None and date < date_start:
            continue
        if date_end is not None and date > date_end:
            continue
        out.append(str(f))
    return out


# --------------------------------------------------------------------------- #
# Inference                                                                    #
# --------------------------------------------------------------------------- #

@dataclass
class _PerSampleRow:
    stand_id: str
    sample_id: str
    lt: str
    date: str
    n_points_raw: int
    pred_total: float
    pred_profile: np.ndarray


def _split_stand_id(stand_id: str) -> tuple[str, str]:
    """``LT11_2024-09-20`` -> (``LT11``, ``2024-09-20``)."""
    lt, date = stand_id.split("_", 1)
    return lt, date


def run_inference(
    *,
    sample_files: list[str],
    cfg: dict,
    checkpoint: str | Path,
    device: Optional[str] = None,
) -> pd.DataFrame:
    """Run the model on every ecosense sample, return a long DataFrame.

    Returns columns: ``stand_id, sample_id, lt, date, n_points_raw,
    pred_total`` and a ``pred_profile`` object column (np.ndarray per row).
    """
    import torch

    from ..data.dataset import FeatureConfig, OnTheFlyAug, make_loader
    from ..models import build_model, model_needs_hand_feats
    from ..models.column_cap import top_bin_min_returns_from_model_cfg
    from ..training.evaluate import collect_predictions
    from ..utils.config import resolve_n_z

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
        # LAI cap of the run (model.column_cap in its config_resolved.yaml): the
        # samples' top bins come from their points in the sample frame (z above
        # the sample's ground), exactly as for the synthetic data.
        top_bin_min_returns=top_bin_min_returns_from_model_cfg(cfg["model"]),
    )
    eval_cfg = cfg.get("eval", {}) or {}
    train_cfg = cfg.get("train", {}) or {}
    point_sampling = str(eval_cfg.get("point_sampling", "fps"))
    batch_size = int(eval_cfg.get("batch_size", 32))
    # Dataloader workers. Inference is dataloader-bound here, not GPU-bound:
    # each worker decompresses a ~150 k-point NPZ and subsamples it to
    # n_points_per_sample, and with the training default (8) the GPU measured
    # idle in ~14 of 20 one-second samples. `eval.num_workers` overrides it —
    # the training value is only a fallback, since training and inference have
    # completely different throughput profiles.
    nw = eval_cfg.get("num_workers")
    if nw is None:
        nw = train_cfg.get("num_workers", 4)
    if isinstance(nw, str) and nw.lower() == "auto":
        import os as _os
        from ..cli._pool import TOTAL_CPU_BUDGET  # local: avoids an import cycle
        nw = max(1, min(_os.cpu_count() or 8, TOTAL_CPU_BUDGET) - 2)
    num_workers = int(nw)
    _log.info("eval dataloader: batch_size=%d, num_workers=%d, sampling=%s",
              batch_size, num_workers, point_sampling)

    loader = make_loader(
        sample_files,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        pin_memory=True,
        n_points_per_sample=int(cfg["data"]["n_points_per_sample"]),
        point_sampling=point_sampling,
        features=feat,
        aug=OnTheFlyAug(),
        seed=int(cfg.get("seed", 1337)),
    )

    if device is None:
        devices = list((cfg.get("hardware") or {}).get("devices", [0]))[:1]
        use_cuda = torch.cuda.is_available() and devices
        device = f"cuda:{devices[0]}" if use_cuda else "cpu"
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)

    n_z = resolve_n_z(cfg)
    model = build_model(cfg["model"], n_z=n_z).to(dev)
    ckpt = torch.load(str(checkpoint), map_location=dev, weights_only=True)
    sd = ckpt["model"]
    if any(k.startswith("_orig_mod.") for k in sd):
        sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    _log.info("loaded checkpoint %s on %s (%d samples, n_z=%d)",
              checkpoint, dev, len(sample_files), n_z)

    rows = collect_predictions(model, loader, dev)

    df = pd.DataFrame({
        "stand_id": rows["stand_id"],
        "sample_id": rows["sample_id"],
        "n_points_raw": rows["n_points_raw"],
        "pred_total": rows["pred_total"],
    })
    df[["lt", "date"]] = df["stand_id"].apply(
        lambda s: pd.Series(_split_stand_id(s))
    )
    # Profile per sample stored as a list (object column) so it can ride
    # in the same DataFrame.
    df["pred_profile"] = list(rows["pred_profile"])
    return df


def run_baseline_inference(
    *,
    sample_files: list[str],
    model,
    ram_limit_gb: Optional[float] = None,
) -> pd.DataFrame:
    """Run a fitted non-deep baseline over the ecosense samples.

    Mirrors :func:`run_inference` but uses a baseline's ``predict_from_sample``
    (via ``score_baseline``) instead of a Torch forward pass, so the rest of
    the ecosense pipeline (aggregation, ground-truth merge, plots) is shared.
    Returns the same long DataFrame: ``stand_id, sample_id, lt, date,
    n_points_raw, pred_total`` plus a ``pred_profile`` object column.
    """
    from ..models.baselines import score_baseline

    rows = score_baseline(model, sample_files, ram_limit_gb=ram_limit_gb)
    df = pd.DataFrame({
        "stand_id": rows["stand_id"],
        "sample_id": rows["sample_id"],
        "n_points_raw": rows["n_points_raw"],
        "pred_total": rows["pred_total"],
    })
    df[["lt", "date"]] = df["stand_id"].apply(
        lambda s: pd.Series(_split_stand_id(s))
    )
    df["pred_profile"] = list(rows["pred_profile"])
    return df


# --------------------------------------------------------------------------- #
# Aggregation + comparison                                                     #
# --------------------------------------------------------------------------- #

def aggregate_per_lt_date(per_sample: pd.DataFrame) -> pd.DataFrame:
    """Mean (and std) total LAI over the buffer footprints per (LT, date).

    ``per_sample`` is expected to already be restricted to the footprints
    touched by the crown buffer (see
    :func:`ml_lidar_lai.validation.ecosense.select_buffer_samples`), so this
    simply averages whatever footprints remain for each cube.
    """
    grp = per_sample.groupby(["lt", "date"], sort=True)
    agg = grp["pred_total"].agg(mean="mean", std="std", count="count")
    agg = agg.rename(columns={
        "mean": "model_LAI", "std": "model_LAI_std", "count": "n_samples",
    })
    profiles = grp["pred_profile"].apply(
        lambda s: np.mean(np.stack(list(s), axis=0), axis=0)
    ).rename("model_profile")
    out = agg.join(profiles).reset_index()
    return out


def merge_with_ground_truth(
    per_lt_date: pd.DataFrame, gt: pd.DataFrame,
) -> pd.DataFrame:
    """Inner-join model predictions with LT_results.csv on (lt, date).

    Used for paired metrics (scatter, residuals, summary stats) where both
    sides must be present.
    """
    merged = per_lt_date.merge(
        gt[["lt", "date", "DHPLAI", "LTLAI"]],
        on=["lt", "date"], how="inner",
    )
    return merged.sort_values(["lt", "date"]).reset_index(drop=True)


def interpolate_ground_truth_to_model_dates(
    per_lt_date: pd.DataFrame, gt: pd.DataFrame,
    cols: Iterable[str] = ("LTLAI", "DHPLAI"),
    *,
    extrapolate: bool = False,
    max_gap_days: Optional[float] = None,
) -> pd.DataFrame:
    """Pair every model (LT, date) with *temporally interpolated* ground truth.

    Instead of requiring an exact (LT, date) match (as
    :func:`merge_with_ground_truth` does), each in-situ series named in ``cols``
    is linearly interpolated (over calendar time) to each UAV lidar acquisition
    date, so the model is scored on every flight rather than only on dates that
    happen to coincide with an in-situ campaign. ``cols`` defaults to the
    short-term ``LTLAI``/``DHPLAI`` pair; the harmonized long-term series
    passes ``cols=("HDHPLAI",)``.

    Interpolation uses ``numpy.interp`` per series, dropping NaNs first.

    ``extrapolate`` controls what happens outside a series' measured span:

    ``False`` (default)
        Acquisitions before the first / after the last in-situ measurement of
        that litter trap yield **NaN**, and therefore contribute no pair to the
        scatter plots or the metrics. This matters because the lidar record
        is longer than the in-situ record: flights start
        2024-04-30 while every in-situ series starts 2024-09-20, and the
        short-term LT/DHP series ends 2024-12-16. Holding an endpoint flat
        across those months would invent ground truth and silently inflate the
        sample count.

    ``True``
        The nearest endpoint is held constant
        (``numpy.interp``'s own convention) and a single available measurement
        is broadcast to every acquisition. Only sensible when the flights sit
        inside the in-situ window.

    ``max_gap_days`` additionally rejects interpolation across a long gap
    between two campaigns. When the two measurements bracketing an acquisition
    are more than this many days apart, the interpolated value is NaN instead
    of a straight line through them. Off by default (``None`` = any gap is
    accepted). The harmonized series has ~4-month gaps straddling green-up
    (2024-12-16 .. 2025-03-24), which is exactly where a linear reference is
    least defensible; ``max_gap_days: 60`` would leave those flights plotted
    but unscored. Acquisitions landing exactly on a campaign date are always
    kept — no interpolation is involved.

    A series with no data at all yields NaN either way.
    """
    cols = tuple(cols)
    if per_lt_date.empty:
        return per_lt_date.assign(**{c: np.nan for c in cols})
    g = gt.copy()
    g["_ord"] = pd.to_datetime(g["date"]).map(pd.Timestamp.toordinal)
    rows: list[dict] = []
    n_outside: dict[str, int] = {c: 0 for c in cols}
    n_wide_gap: dict[str, int] = {c: 0 for c in cols}
    for lt, sub in per_lt_date.groupby("lt"):
        g_lt = g[g["lt"] == lt].sort_values("_ord")
        series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for col in cols:
            valid = g_lt[["_ord", col]].dropna()
            series[col] = (valid["_ord"].to_numpy(dtype=float),
                           valid[col].to_numpy(dtype=float))
        for _, r in sub.iterrows():
            d_ord = float(pd.Timestamp(r["date"]).toordinal())
            row = r.to_dict()
            for col in cols:
                xs, ys = series[col]
                if xs.size == 0:
                    row[col] = np.nan
                elif not extrapolate and (xs.size == 1
                                          or d_ord < xs[0] or d_ord > xs[-1]):
                    # Outside this trap's measured span (or a lone measurement,
                    # which spans nothing): no interpolable ground truth.
                    row[col] = float(ys[0]) if (xs.size == 1 and d_ord == xs[0]) else np.nan
                    if np.isnan(row[col]):
                        n_outside[col] += 1
                elif xs.size == 1:
                    row[col] = float(ys[0])
                else:
                    value = float(np.interp(d_ord, xs, ys))
                    if (max_gap_days is not None
                            and xs[0] <= d_ord <= xs[-1]
                            and not np.any(xs == d_ord)):
                        # Width of the bracketing campaign interval. Landing
                        # exactly on a campaign needs no interpolation and is
                        # never rejected.
                        j = int(np.searchsorted(xs, d_ord))
                        if (xs[j] - xs[j - 1]) > float(max_gap_days):
                            value = np.nan
                            n_wide_gap[col] += 1
                    row[col] = value
            rows.append(row)
    merged = pd.DataFrame(rows)
    total = len(merged)
    for col, n in n_outside.items():
        if n:
            _log.info(
                "%s: %d/%d model (LT, date) row(s) fall outside the in-situ "
                "measured span and stay NaN (extrapolate=False) — they are "
                "plotted but excluded from the metrics", col, n, total,
            )
    for col, n in n_wide_gap.items():
        if n:
            _log.info(
                "%s: %d/%d model (LT, date) row(s) sit between campaigns more "
                "than %g days apart and stay NaN (max_gap_days) — they are "
                "plotted but excluded from the metrics",
                col, n, total, float(max_gap_days),
            )
    return merged.sort_values(["lt", "date"]).reset_index(drop=True)


def outer_merge_with_ground_truth(
    per_lt_date: pd.DataFrame, gt: pd.DataFrame,
) -> pd.DataFrame:
    """Outer-join model predictions with LT_results.csv on (lt, date).

    Used for the temporal plots so that *every* lidar acquisition and every
    in-situ measurement is visible — even on dates where only one source
    has data. Missing values appear as NaN.
    """
    cols_left = [c for c in per_lt_date.columns if c not in ("lt", "date")]
    merged = per_lt_date.merge(
        gt[["lt", "date", "DHPLAI", "LTLAI"]],
        on=["lt", "date"], how="outer",
    )
    # Ensure expected model columns exist even when no model row matched a
    # particular GT date.
    for c in ("model_LAI", "model_LAI_std", "n_samples"):
        if c not in merged.columns and c in cols_left:
            merged[c] = np.nan
    return merged.sort_values(["lt", "date"]).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Metrics                                                                      #
# --------------------------------------------------------------------------- #

def _metrics(pred: np.ndarray, ref: np.ndarray) -> dict:
    pred = np.asarray(pred, dtype=float); ref = np.asarray(ref, dtype=float)
    m = np.isfinite(pred) & np.isfinite(ref)
    pred = pred[m]; ref = ref[m]
    if pred.size == 0:
        return {"n": 0, "mae": None, "rmse": None, "bias": None,
                "r2": None, "fit_slope": None, "fit_intercept": None,
                "fit_r2": None, "pearson_r": None,
                "cal_slope": None, "cal_intercept": None,
                "mae_fit": None, "rmse_fit": None}
    err = pred - ref
    out: dict = {
        "n": int(pred.size),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "bias": float(np.mean(err)),
    }
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((ref - ref.mean()) ** 2)) if pred.size > 1 else 0.0
    out["r2"] = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else None
    out["pearson_r"] = float(np.corrcoef(pred, ref)[0, 1]) if pred.size > 1 and np.std(pred) > 0 and np.std(ref) > 0 else None
    if pred.size >= 2 and float(np.std(ref)) > 0:
        slope, intercept = np.polyfit(ref, pred, 1)
        ss_res_fit = float(np.sum((pred - (slope * ref + intercept)) ** 2))
        # Coefficient of determination of the OLS fit pred ~ a*ref + b is
        # measured against the variance of the *response* (pred), not of the
        # predictor (ref). Using ss_tot of ref produces meaningless (often
        # negative) values whenever pred and ref live on different scales.
        ss_tot_pred = float(np.sum((pred - pred.mean()) ** 2))
        out["fit_slope"] = float(slope)
        out["fit_intercept"] = float(intercept)
        out["fit_r2"] = (
            float(1.0 - ss_res_fit / ss_tot_pred) if ss_tot_pred > 0 else None
        )
    else:
        out["fit_slope"] = None
        out["fit_intercept"] = None
        out["fit_r2"] = None
    # Linear calibration of the prediction onto the reference: ref ~ c*pred + d,
    # applied to pred. This is the direction a deployed calibration uses, and is
    # not the inverse of the fit above (OLS coefficients do not invert). Gives the
    # calibrated error magnitudes; the calibrated R² is fit_r2 (direction-agnostic).
    # The same 2-parameter (slope + offset) calibration is applied to every method
    # including the Beer-Lambert baseline, which makes that baseline conservative.
    if pred.size >= 2 and float(np.std(pred)) > 0:
        cal_slope, cal_intercept = np.polyfit(pred, ref, 1)
        err_cal = (cal_slope * pred + cal_intercept) - ref
        out["cal_slope"] = float(cal_slope)
        out["cal_intercept"] = float(cal_intercept)
        out["mae_fit"] = float(np.mean(np.abs(err_cal)))
        out["rmse_fit"] = float(np.sqrt(np.mean(err_cal ** 2)))
    else:
        out["cal_slope"] = None
        out["cal_intercept"] = None
        out["mae_fit"] = None
        out["rmse_fit"] = None
    return out


def summarize(merged: pd.DataFrame) -> dict:
    """Overall + per-LT metrics for both reference series."""
    summary: dict = {
        "n_lt_date_pairs": int(len(merged)),
        "n_litter_traps": int(merged["lt"].nunique()),
        "date_range": {
            "start": merged["date"].min() if len(merged) else None,
            "end": merged["date"].max() if len(merged) else None,
        },
        "model_vs_LTLAI":  _metrics(merged["model_LAI"].values, merged["LTLAI"].values),
        "model_vs_DHPLAI": _metrics(merged["model_LAI"].values, merged["DHPLAI"].values),
        "DHPLAI_vs_LTLAI": _metrics(merged["DHPLAI"].values, merged["LTLAI"].values),
        "per_lt": {},
    }
    for lt, sub in merged.groupby("lt"):
        summary["per_lt"][str(lt)] = {
            "n": int(len(sub)),
            "model_vs_LTLAI":  _metrics(sub["model_LAI"].values, sub["LTLAI"].values),
            "model_vs_DHPLAI": _metrics(sub["model_LAI"].values, sub["DHPLAI"].values),
        }
    return summary


def summarize_longterm(merged: pd.DataFrame, calibration: dict,
                       *, value_col: str = "HDHPLAI") -> dict:
    """Overall + per-LT metrics of the model against a harmonized long-term DHP
    series, plus the calibration provenance.

    ``value_col`` selects which harmonized column to score against — the
    calibrated ``HDHPLAI`` or the uncalibrated (min-subtracted only)
    ``HDHP_sub`` used to assess the calibration.
    """
    summary: dict = {
        "n_lt_date_pairs": int(len(merged)),
        "n_litter_traps": int(merged["lt"].nunique()) if len(merged) else 0,
        "date_range": {
            "start": merged["date"].min() if len(merged) else None,
            "end": merged["date"].max() if len(merged) else None,
        },
        "calibration": calibration,
        "model_vs_HDHP": _metrics(
            merged["model_LAI"].values, merged[value_col].values,
        ) if len(merged) else _metrics(np.array([]), np.array([])),
        "per_lt": {},
    }
    for lt, sub in merged.groupby("lt"):
        summary["per_lt"][str(lt)] = {
            "n": int(len(sub)),
            "model_vs_HDHP": _metrics(sub["model_LAI"].values, sub[value_col].values),
        }
    return summary


# --------------------------------------------------------------------------- #
# Plots                                                                        #
# --------------------------------------------------------------------------- #

def _styled_savefig(fig, path: Path, *, exp_name: Optional[str] = None) -> None:
    if exp_name:
        fig.text(0.5, 1.005, exp_name, ha="center", va="bottom",
                 fontsize=10, fontweight="bold", transform=fig.transFigure)
    ensure_dir(path.parent)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)


_C_MODEL = "C0"   # model
_C_LT = "C1"      # litter-trap LAI
_C_DHP = "C2"     # hemispherical photo LAI (short-term)
_C_HDHP = "C3"    # harmonized long-term DHP LAI


def _calib_caption(calibration: Optional[dict]) -> Optional[str]:
    """Short human-readable label of the harmonized-DHP calibration factor
    (slope-only, y-direction scaling), or None when unavailable."""
    if not calibration:
        return None
    slope = calibration.get("slope")
    if slope is None:
        return None
    tgt = calibration.get("target")
    return (f"calibration: HDHPLAI = {float(slope):.3f} × HDHP_sub"
            + (f" (vs {tgt})" if tgt else ""))


_SHORTTERM_COLS = ("LTLAI", "DHPLAI")


def shortterm_window(merged: pd.DataFrame, *, pad_days: int = 7):
    """Date span actually covered by the SHORT-TERM references, padded.

    The model is predicted on every lidar acquisition (2024-04-30..2026-06-23 in
    the current config) while ``LTLAI``/``DHPLAI`` only exist for the leaf-fall
    season (~2024-09-20..2024-12-16). Plotting the full model record therefore
    squeezes the short-term comparison into a small slice of the axis. The
    short-term temporal figures clip to this window instead.

    Returns ``(lo, hi)`` as ``pd.Timestamp``, or ``None`` when no short-term
    reference value is present (then the caller leaves the axis alone).
    """
    dates = []
    for col in _SHORTTERM_COLS:
        if col not in merged.columns:
            continue
        sub = merged.loc[merged[col].notna(), "date"]
        if len(sub):
            dates.append(pd.to_datetime(sub))
    if not dates:
        return None
    alld = pd.concat(dates)
    pad = pd.Timedelta(days=pad_days)
    return alld.min() - pad, alld.max() + pad


def _clip_to_window(axs, merged: pd.DataFrame, window, cols) -> None:
    """Apply ``window`` to shared-x axes and rescale y to the data inside it."""
    if window is None:
        return
    lo, hi = window
    d = pd.to_datetime(merged["date"])
    inside = merged[(d >= lo) & (d <= hi)]
    vals = []
    for col in cols:
        if col in inside.columns:
            v = pd.to_numeric(inside[col], errors="coerce").dropna()
            if len(v):
                vals.append(v)
    for ax in np.ravel(np.asarray(axs, dtype=object)):
        ax.set_xlim(lo, hi)
    if vals:
        allv = pd.concat(vals)
        ymin, ymax = float(allv.min()), float(allv.max())
        margin = 0.05 * (ymax - ymin) if ymax > ymin else max(0.5, abs(ymax) * 0.05)
        for ax in np.ravel(np.asarray(axs, dtype=object)):
            ax.set_ylim(ymin - margin, ymax + margin)


def plot_temporal_per_lt(merged: pd.DataFrame, out_dir: Path,
                         *, exp_name: Optional[str] = None) -> None:
    """One panel per LT: time series of model / LT / DHP LAI.

    ``merged`` is expected to be the **outer** join (so that every lidar
    acquisition and every in-situ measurement is plotted, even on dates
    where only one source has data). NaNs are skipped per series.

    The model series is drawn as a plain line: the mean over the crown-buffer
    footprints, with **no error bar**. ``model_LAI_std`` is the *spatial* spread
    of predicted LAI across the ~100 footprints inside the buffer, not a
    prediction uncertainty, and an error-bar mark on a figure whose job is
    model-vs-ground-truth agreement reads as the latter. That spread is shown
    on its own in :func:`plot_buffer_spread_per_lt`.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lts = sorted(merged["lt"].unique())
    if not lts:
        return
    ncols = min(3, len(lts))
    nrows = int(np.ceil(len(lts) / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(5.0 * ncols, 3.4 * nrows),
                            sharex=True, sharey=True, squeeze=False)
    for k, lt in enumerate(lts):
        ax = axs[k // ncols][k % ncols]
        sub = merged[merged["lt"] == lt].sort_values("date")
        x_all = pd.to_datetime(sub["date"])

        # Model: keep rows where model_LAI is finite.
        if "model_LAI" in sub.columns:
            mm = sub["model_LAI"].notna().values
            if mm.any():
                ax.plot(x_all[mm], sub["model_LAI"].values[mm], "-o",
                        color=_C_MODEL, lw=1, ms=4,
                        label="model (mean over buffer footprints)")
        # LT / DHP: keep rows where each series is finite.
        for col, color, marker, label in (
            ("LTLAI",  _C_LT,  "s", "LTLAI (litter trap)"),
            ("DHPLAI", _C_DHP, "^", "DHPLAI (hemispherical)"),
        ):
            if col not in sub.columns:
                continue
            mm = sub[col].notna().values
            if not mm.any():
                continue
            ax.plot(x_all[mm], sub[col].values[mm], "-" + marker,
                    color=color, lw=1, ms=4, label=label)

        ax.set_title(str(lt), fontsize=10)
        ax.tick_params(axis="x", labelrotation=45, labelsize=7)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(alpha=0.3)
    # Clip to the short-term reference window (see :func:`shortterm_window`) —
    # the model runs over the full lidar record, LTLAI/DHPLAI only over the
    # leaf-fall season, and this figure is about their agreement.
    live = [axs[k // ncols][k % ncols] for k in range(len(lts))]
    _clip_to_window(live, merged, shortterm_window(merged),
                    ("model_LAI",) + _SHORTTERM_COLS)
    for k in range(len(lts), nrows * ncols):
        axs[k // ncols][k % ncols].axis("off")
    axs[0][0].legend(loc="upper right", fontsize=7)
    fig.supylabel("LAI"); fig.supxlabel("date")
    fig.suptitle("Temporal LAI: model vs. litter-trap vs. hemispherical photo",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _styled_savefig(fig, out_dir / "temporal_per_lt.png", exp_name=exp_name)


def plot_temporal_combined(merged: pd.DataFrame, out_dir: Path,
                           *, exp_name: Optional[str] = None) -> None:
    """All LTs on one canvas (3 panels: model / LT / DHP) for quick scan.

    Like :func:`plot_temporal_per_lt`, expects the **outer** join and skips
    NaNs per series so every available data point is shown, and draws the model
    mean without an error bar (see that function's note on ``model_LAI_std``).
    """
    import matplotlib.pyplot as plt
    if merged.empty:
        return
    fig, axs = plt.subplots(3, 1, figsize=(10, 9), sharex=True, sharey=True)
    titles = [
        ("model_LAI", _C_MODEL, "Model prediction"),
        ("LTLAI",     _C_LT,    "Litter-trap LAI"),
        ("DHPLAI",    _C_DHP,   "Hemispherical-photo LAI"),
    ]
    for ax, (col, color, label) in zip(axs, titles):
        if col not in merged.columns:
            ax.set_ylabel("LAI")
            ax.set_title(label, fontsize=10, color=color)
            ax.grid(alpha=0.3)
            continue
        for lt, sub in merged.groupby("lt"):
            sub = sub.sort_values("date")
            mm = sub[col].notna().values
            if not mm.any():
                continue
            x = pd.to_datetime(sub["date"]).values[mm]
            y = sub[col].values[mm]
            ax.plot(x, y, "-o", lw=0.8, ms=3, label=str(lt), alpha=0.8)
        ax.set_ylabel("LAI")
        ax.set_title(label, fontsize=10, color=color)
        ax.grid(alpha=0.3)
    _clip_to_window(axs, merged, shortterm_window(merged),
                    ("model_LAI",) + _SHORTTERM_COLS)
    axs[-1].set_xlabel("date")
    axs[0].legend(loc="upper right", fontsize=7, ncol=2)
    fig.suptitle("LAI time series across all litter traps", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _styled_savefig(fig, out_dir / "temporal_combined.png", exp_name=exp_name)


def plot_scatter(merged: pd.DataFrame, out_dir: Path,
                 *, exp_name: Optional[str] = None) -> None:
    """1:1 scatter plots of model vs. LTLAI and model vs. DHPLAI."""
    import matplotlib.pyplot as plt
    if merged.empty:
        return
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.8))
    for ax, ref_col, ref_color, ref_name in [
        (axs[0], "LTLAI", _C_LT, "Litter-trap LAI"),
        (axs[1], "DHPLAI", _C_DHP, "Hemispherical LAI"),
    ]:
        x = merged[ref_col].astype(float).values
        y = merged["model_LAI"].astype(float).values
        m = _metrics(y, x)
        for lt, sub in merged.groupby("lt"):
            ax.scatter(sub[ref_col], sub["model_LAI"], s=24, alpha=0.75, label=str(lt))
        lim = float(np.nanmax([x.max(), y.max(), 1.0])) * 1.05
        ax.plot([0, lim], [0, lim], "k--", lw=1, label="1:1")
        if m["fit_slope"] is not None:
            xs = np.linspace(0, lim, 50)
            ax.plot(xs, m["fit_slope"] * xs + m["fit_intercept"],
                    color="0.3", lw=1, ls="-",
                    label=f"fit y={m['fit_slope']:.2f}x+{m['fit_intercept']:.2f}")
        ax.set_xlabel(ref_name); ax.set_ylabel("Model LAI (mean over buffer footprints)")
        ax.set_title(f"Model vs {ref_name}")
        text = (f"n={m['n']}\n"
                f"MAE={m['mae']:.3f}\n"
                f"RMSE={m['rmse']:.3f}\n"
                f"bias={m['bias']:+.3f}\n"
                f"R²(1:1)={m['r2'] if m['r2'] is not None else float('nan'):.3f}\n"
                f"R²(fit)={m['fit_r2'] if m['fit_r2'] is not None else float('nan'):.3f}\n"
                f"r(Pearson)={m['pearson_r'] if m['pearson_r'] is not None else float('nan'):.3f}")
        ax.text(0.03, 0.97, text, transform=ax.transAxes, ha="left", va="top",
                fontsize=8, family="monospace",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.85))
        ax.legend(fontsize=6, loc="lower right", ncol=2)
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    fig.suptitle("Scatter calibration", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _styled_savefig(fig, out_dir / "scatter_calibration.png", exp_name=exp_name)


def plot_temporal_longterm_per_lt(
    model_pld: pd.DataFrame,
    hdhp_cal: pd.DataFrame,
    gt_short: pd.DataFrame,
    out_dir: Path,
    *,
    value_col: str = "HDHPLAI",
    series_label: str = "harmonized DHP LAI (long-term, calibrated)",
    fname: str = "temporal_longterm_per_lt.png",
    title: str = ("Long-term LAI: model vs. harmonized DHP vs. "
                  "litter-trap / short-term DHP"),
    calibration: Optional[dict] = None,
    date_start: Optional[str] = None,
    date_end: Optional[str] = None,
    exp_name: Optional[str] = None,
) -> None:
    """One panel per LT over the *long* evaluation window, comparing the model
    to the harmonized long-term DHP and — where they exist — the measured
    litter-trap LAI and the short-term DHP.

    Each series is drawn on its own native dates: the model on the lidar flight
    dates (mean over the crown-buffer footprints, no error bar — see
    :func:`plot_temporal_per_lt`), the harmonized DHP on its campaign dates,
    and the short-term LT/DHP on their in-situ dates.

    The **model series is always drawn in full** — the lidar record is longer
    than every in-situ record (flights from 2024-04-30; LT/short-DHP only
    2024-09-20..2024-12-16; harmonized DHP to 2026-05-12), and the point of
    this figure is to see the model's whole trajectory with the reference
    series covering whatever part of it they can. ``date_start`` / ``date_end``
    therefore clip only the ground-truth series; the x-axis spans everything
    actually drawn, so no model flight is ever hidden.

    ``value_col`` selects the harmonized column to draw — the calibrated
    ``HDHPLAI`` or the uncalibrated ``HDHP_sub`` (min-subtracted only), the
    latter used to visually assess the calibration.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def _clip(df):
        if df is None or df.empty:
            return df
        out = df
        if date_start:
            out = out[out["date"] >= str(date_start)]
        if date_end:
            out = out[out["date"] <= str(date_end)]
        return out

    # model_pld is deliberately not clipped — see the docstring.
    hdhp_cal = _clip(hdhp_cal)
    gt_short = _clip(gt_short)
    _drawn_x: list = []

    lts = sorted(
        set(model_pld["lt"]) | set(hdhp_cal["lt"])
        | (set(gt_short["lt"]) if gt_short is not None else set())
    )
    if not lts:
        return
    ncols = min(3, len(lts))
    nrows = int(np.ceil(len(lts) / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(5.0 * ncols, 3.4 * nrows),
                            sharex=True, sharey=True, squeeze=False)
    for k, lt in enumerate(lts):
        ax = axs[k // ncols][k % ncols]
        # Harmonized long-term DHP on its campaign dates.
        h = hdhp_cal[hdhp_cal["lt"] == lt].sort_values("date")
        if not h.empty:
            hx = pd.to_datetime(h["date"])
            ax.plot(hx, h[value_col].values, "-D",
                    color=_C_HDHP, lw=1.2, ms=4, label=series_label)
            _drawn_x.extend(hx.tolist())
        # Short-term in-situ references (autumn/winter 2024/25 only).
        if gt_short is not None:
            gs = gt_short[gt_short["lt"] == lt].sort_values("date")
            for col, color, marker, label in (
                ("LTLAI",  _C_LT,  "s", "LTLAI (litter trap)"),
                ("DHPLAI", _C_DHP, "^", "DHPLAI (short-term hemispherical)"),
            ):
                if col not in gs.columns:
                    continue
                mm = gs[col].notna().values
                if mm.any():
                    gx = pd.to_datetime(gs["date"]).values[mm]
                    ax.plot(gx, gs[col].values[mm], "-" + marker, color=color,
                            lw=1, ms=4, label=label)
                    _drawn_x.extend(pd.to_datetime(gx).tolist())
        # Model prediction on the lidar flight dates.
        m = model_pld[model_pld["lt"] == lt].sort_values("date")
        if not m.empty and "model_LAI" in m.columns:
            mm = m["model_LAI"].notna().values
            if mm.any():
                mx = pd.to_datetime(m["date"]).values[mm]
                ax.plot(mx, m["model_LAI"].values[mm], "-o",
                        color=_C_MODEL, lw=1, ms=4,
                        label="model (mean over buffer footprints)")
                _drawn_x.extend(pd.to_datetime(mx).tolist())
        ax.set_title(str(lt), fontsize=10)
        ax.tick_params(axis="x", labelrotation=45, labelsize=7)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(alpha=0.3)
    for k in range(len(lts), nrows * ncols):
        axs[k // ncols][k % ncols].axis("off")
    # Span everything actually drawn (the axes share x), so the full model
    # trajectory stays visible even where no reference series reaches.
    if _drawn_x:
        lo, hi = min(_drawn_x), max(_drawn_x)
        pad = (hi - lo) * 0.02 if hi > lo else pd.Timedelta(days=1)
        axs[0][0].set_xlim(lo - pad, hi + pad)
    axs[0][0].legend(loc="upper right", fontsize=7)
    fig.supylabel("LAI"); fig.supxlabel("date")
    caption = _calib_caption(calibration)
    fig.suptitle(f"{title}\n{caption}" if caption else title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _styled_savefig(fig, out_dir / fname, exp_name=exp_name)


# Marker per acquisition year (used when ``marker_by_year`` is enabled) so a
# systematic year-to-year switch is visible on the long-term scatter.
_YEAR_MARKERS = {2024: "o", 2025: "^", 2026: "s"}
_YEAR_MARKER_DEFAULT = "D"


def plot_scatter_longterm(merged: pd.DataFrame, out_dir: Path,
                          *, value_col: str = "HDHPLAI",
                          xlabel: str = "Harmonized long-term DHP LAI",
                          title: str = "Model vs harmonized long-term DHP",
                          fname: str = "scatter_longterm.png",
                          calibration: Optional[dict] = None,
                          marker_by_year: bool = False,
                          exp_name: Optional[str] = None) -> None:
    """1:1 scatter of model vs. a harmonized long-term DHP series (all flight
    dates). ``value_col`` selects the calibrated ``HDHPLAI`` or the uncalibrated
    ``HDHP_sub``.

    When ``marker_by_year`` is true each point's marker encodes its acquisition
    year (circle 2024, triangle 2025, square 2026) while color still encodes
    the litter trap, so a systematic year-to-year shift becomes visible."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    if merged.empty or value_col not in merged.columns:
        return
    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    x = merged[value_col].astype(float).values
    y = merged["model_LAI"].astype(float).values
    m = _metrics(y, x)
    can_mark_year = marker_by_year and "date" in merged.columns
    if can_mark_year:
        years = pd.to_datetime(merged["date"], errors="coerce").dt.year
        lts = [lt for lt, _ in merged.groupby("lt")]
        cmap = plt.get_cmap("tab10")
        color_of = {lt: cmap(i % 10) for i, lt in enumerate(lts)}
        for lt, sub in merged.assign(_year=years).groupby("lt"):
            for yr, ss in sub.groupby("_year", dropna=True):
                marker = _YEAR_MARKERS.get(int(yr), _YEAR_MARKER_DEFAULT)
                ax.scatter(ss[value_col], ss["model_LAI"], s=24, alpha=0.75,
                           color=color_of[lt], marker=marker, edgecolors="none")
    else:
        for lt, sub in merged.groupby("lt"):
            ax.scatter(sub[value_col], sub["model_LAI"], s=24, alpha=0.75,
                       label=str(lt))
    finite = np.isfinite(x) & np.isfinite(y)
    lim = float(np.nanmax([x[finite].max() if finite.any() else 1.0,
                           y[finite].max() if finite.any() else 1.0, 1.0])) * 1.05
    ax.plot([0, lim], [0, lim], "k--", lw=1, label="1:1")
    if m["fit_slope"] is not None:
        xs = np.linspace(0, lim, 50)
        ax.plot(xs, m["fit_slope"] * xs + m["fit_intercept"], color="0.3", lw=1,
                label=f"fit y={m['fit_slope']:.2f}x+{m['fit_intercept']:.2f}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Model LAI (mean over buffer footprints)")
    ax.set_title(title)
    lines = [f"n={m['n']}",
             f"MAE={m['mae']:.3f}",
             f"RMSE={m['rmse']:.3f}",
             f"bias={m['bias']:+.3f}",
             f"R²(1:1)={m['r2'] if m['r2'] is not None else float('nan'):.3f}",
             f"R²(fit)={m['fit_r2'] if m['fit_r2'] is not None else float('nan'):.3f}",
             f"r(Pearson)={m['pearson_r'] if m['pearson_r'] is not None else float('nan'):.3f}"]
    slope = (calibration or {}).get("slope")
    if slope is not None:
        lines.append(f"calib ×{float(slope):.3f}")
    ax.text(0.03, 0.97, "\n".join(lines), transform=ax.transAxes, ha="left",
            va="top", fontsize=8, family="monospace",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.85))
    if can_mark_year:
        # Color legend for litter traps + reference lines (lower right), and a
        # separate marker legend for the acquisition years (upper right).
        lt_handles = [Line2D([], [], marker="o", ls="", color=color_of[lt],
                             label=str(lt)) for lt in lts]
        ref_handles = list(ax.get_lines())
        lt_legend = ax.legend(handles=lt_handles + ref_handles, fontsize=6,
                              loc="lower right", ncol=2)
        years_present = sorted({int(v) for v in years.dropna().unique()})
        year_handles = [Line2D([], [], marker=_YEAR_MARKERS.get(v, _YEAR_MARKER_DEFAULT),
                               ls="", color="0.35", label=str(v))
                        for v in years_present]
        if year_handles:
            ax.legend(handles=year_handles, fontsize=6, loc="upper right",
                      title="year", title_fontsize=6)
            ax.add_artist(lt_legend)
    else:
        ax.legend(fontsize=6, loc="lower right", ncol=2)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _styled_savefig(fig, out_dir / fname, exp_name=exp_name)


def plot_residuals(merged: pd.DataFrame, out_dir: Path,
                   *, exp_name: Optional[str] = None) -> None:
    """Residual histograms (model − LTLAI, model − DHPLAI)."""
    import matplotlib.pyplot as plt
    if merged.empty:
        return
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, ref, color, name in [
        (axs[0], "LTLAI", _C_LT, "Litter-trap LAI"),
        (axs[1], "DHPLAI", _C_DHP, "Hemispherical LAI"),
    ]:
        res = (merged["model_LAI"] - merged[ref]).dropna().values
        ax.hist(res, bins=20, color=color, edgecolor="white", alpha=0.85)
        ax.axvline(0, color="k", lw=1)
        ax.set_xlabel(f"model − {ref}"); ax.set_ylabel("count")
        ax.set_title(f"Residuals vs {name}")
    fig.suptitle("Residual distributions", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _styled_savefig(fig, out_dir / "residuals.png", exp_name=exp_name)


def plot_buffer_spread_per_lt(per_sample: pd.DataFrame, out_dir: Path,
                              *, exp_name: Optional[str] = None) -> None:
    """Supplementary: within-buffer *spatial* spread of the predicted LAI.

    One panel per LT. For every (LT, date) cube this shows the distribution of
    ``pred_total`` across the individual 2 x 2 m prediction footprints that the
    crown buffer selects — median line, inter-quartile band, 10-90 percentile
    band, and the mean that the main temporal figures plot.

    This is deliberately a **separate** figure. The quantity is canopy
    heterogeneity inside the ~11 m buffer disk (gaps, stems, crown edges) with
    footprint-level model noise on top; it is *not* an uncertainty on the
    cube-mean LAI and carries no information about agreement with the
    litter-trap / hemispherical reference. Drawn as error bars next to the
    ground-truth series it would be read as the latter, so it lives here.

    Percentiles rather than +/- SD: the footprint LAI distribution is typically
    right-skewed (gaps pull the low tail), which an SD would misreport as
    symmetric. Spans the full lidar record present in ``per_sample``, including
    flights with no in-situ reference.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if per_sample.empty or "pred_total" not in per_sample.columns:
        return
    grp = per_sample.groupby(["lt", "date"], sort=True)["pred_total"]
    stats = grp.agg(
        mean="mean", median="median", count="count",
        p10=lambda s: float(np.nanpercentile(s.values, 10)),
        p25=lambda s: float(np.nanpercentile(s.values, 25)),
        p75=lambda s: float(np.nanpercentile(s.values, 75)),
        p90=lambda s: float(np.nanpercentile(s.values, 90)),
    ).reset_index()
    if stats.empty:
        return

    lts = sorted(stats["lt"].unique())
    ncols = min(3, len(lts))
    nrows = int(np.ceil(len(lts) / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(5.0 * ncols, 3.4 * nrows),
                            sharex=True, sharey=True, squeeze=False)
    for k, lt in enumerate(lts):
        ax = axs[k // ncols][k % ncols]
        sub = stats[stats["lt"] == lt].sort_values("date")
        x = pd.to_datetime(sub["date"])
        ax.fill_between(x, sub["p10"], sub["p90"], color=_C_MODEL, alpha=0.15,
                        lw=0, label="10-90th percentile of footprints")
        ax.fill_between(x, sub["p25"], sub["p75"], color=_C_MODEL, alpha=0.35,
                        lw=0, label="inter-quartile range")
        ax.plot(x, sub["median"], "-", color=_C_MODEL, lw=1.2,
                label="median footprint")
        ax.plot(x, sub["mean"], "--o", color="k", lw=0.9, ms=3,
                label="mean (plotted in the temporal figures)")
        ax.set_title(str(lt), fontsize=10)
        ax.tick_params(axis="x", labelrotation=45, labelsize=7)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(alpha=0.3)
    for k in range(len(lts), nrows * ncols):
        axs[k // ncols][k % ncols].axis("off")
    axs[0][0].legend(loc="upper right", fontsize=7)
    fig.supylabel("predicted total LAI per footprint"); fig.supxlabel("date")
    n_med = int(np.median(stats["count"].values))
    fig.suptitle(
        "Within-buffer spatial variability of the predicted LAI\n"
        f"(spread across the ~{n_med} 2 x 2 m footprints per cube — canopy "
        "heterogeneity, NOT a prediction uncertainty)",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _styled_savefig(fig, out_dir / "buffer_spread_per_lt.png",
                    exp_name=exp_name)


def plot_mean_profiles(merged: pd.DataFrame, out_dir: Path,
                       *, prediction_size_z: float = 2.0,
                       exp_name: Optional[str] = None) -> None:
    """Mean predicted vertical profile per LT (no GT to compare to)."""
    import matplotlib.pyplot as plt
    if merged.empty or "model_profile" not in merged.columns:
        return
    lts = sorted(merged["lt"].unique())
    profiles = {lt: np.mean(np.stack(list(merged[merged["lt"] == lt]["model_profile"]),
                                     axis=0), axis=0)
                for lt in lts}
    n_z = next(iter(profiles.values())).shape[0]
    z_centers = (np.arange(n_z) + 0.5) * float(prediction_size_z)
    fig, ax = plt.subplots(figsize=(6, 6))
    for lt, prof in profiles.items():
        ax.plot(prof, z_centers, lw=1.2, label=str(lt))
    ax.set_xlabel("partial LAI (mean over time)")
    ax.set_ylabel(f"height above prediction-column floor [m] (Δz={prediction_size_z:g})")
    ax.set_title("Mean predicted vertical profile per LT")
    ax.legend(fontsize=7, loc="upper right", ncol=2)
    ax.grid(alpha=0.3)
    _styled_savefig(fig, out_dir / "profile_per_lt.png", exp_name=exp_name)


# --------------------------------------------------------------------------- #
# Top-level driver                                                             #
# --------------------------------------------------------------------------- #

def write_outputs(
    *,
    per_sample: pd.DataFrame,
    per_lt_date: pd.DataFrame,
    merged: pd.DataFrame,
    summary: dict,
    out_dir: Path,
    prediction_size_z: float,
    exp_name: Optional[str] = None,
    gt: Optional[pd.DataFrame] = None,
) -> None:
    out_dir = ensure_dir(out_dir)
    # CSVs
    per_sample.drop(columns=["pred_profile"]).to_csv(
        out_dir / "predictions_per_sample.csv", index=False,
    )
    per_lt_date.drop(columns=["model_profile"]).to_csv(
        out_dir / "predictions_per_lt_date.csv", index=False,
    )
    merged.drop(columns=["model_profile"]).to_csv(
        out_dir / "predictions_vs_groundtruth.csv", index=False,
    )
    np.savez_compressed(
        out_dir / "predictions_profile.npz",
        lt=np.asarray(per_lt_date["lt"].values),
        date=np.asarray(per_lt_date["date"].values),
        model_profile=np.stack(list(per_lt_date["model_profile"]), axis=0),
    )
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=_json_default)
    )

    # Outer view for the temporal plots: every lidar acquisition and every
    # in-situ measurement is shown, even on dates where only one source has
    # data. Falls back to ``merged`` when no GT frame was passed in.
    if gt is not None:
        outer = outer_merge_with_ground_truth(per_lt_date, gt)
        outer_drop = [c for c in ("model_profile",) if c in outer.columns]
        outer.drop(columns=outer_drop).to_csv(
            out_dir / "predictions_vs_groundtruth_outer.csv", index=False,
        )
    else:
        outer = merged

    plots = ensure_dir(out_dir / "plots")
    plot_temporal_per_lt(outer, plots, exp_name=exp_name)
    plot_temporal_combined(outer, plots, exp_name=exp_name)
    plot_scatter(merged, plots, exp_name=exp_name)
    plot_residuals(merged, plots, exp_name=exp_name)
    plot_mean_profiles(merged, plots, prediction_size_z=prediction_size_z,
                       exp_name=exp_name)
    # Supplementary: the within-buffer spread, which the temporal figures
    # deliberately do not draw as error bars.
    plot_buffer_spread_per_lt(per_sample, plots, exp_name=exp_name)
    _log.info("ecosense validation outputs written to %s", out_dir)


def write_longterm_outputs(
    *,
    merged_long: pd.DataFrame,
    merged_long_uncal: Optional[pd.DataFrame],
    hdhp_cal: pd.DataFrame,
    gt_short: Optional[pd.DataFrame],
    model_pld_long: pd.DataFrame,
    out_dir: Path,
    calibration: Optional[dict] = None,
    date_start: Optional[str] = None,
    date_end: Optional[str] = None,
    exp_name: Optional[str] = None,
) -> None:
    """Persist the harmonized long-term DHP track: preprocessed ground truth,
    the model-vs-HDHP paired tables, and the temporal + scatter plots.

    **Plots are produced for the uncalibrated series only** — ``HDHP_sub``
    (woody-minimum subtraction only), passed as ``merged_long_uncal``. The
    slope-calibrated ``HDHPLAI`` fits the reference onto the short-term in-situ
    scale, so it is not used as a reference (docs/DATA.md §9.4); its paired
    table ``predictions_vs_harmonized_dhp.csv`` is written for provenance, but
    no figure is drawn from it.

    ``hdhp_cal`` is the full preprocessed harmonized series (raw / period /
    min-subtracted / calibrated) on its campaign dates; ``model_pld_long`` is
    the per-(LT, date) model aggregate over the long window used for the
    temporal plots.

    The long-term scatter is written twice: the plain per-litter-trap version
    and a ``*_by_year`` companion whose marker shape encodes the acquisition
    year, so a systematic year-to-year switch can be spotted.

    ``calibration`` is accepted (and recorded in ``summary.json`` by the
    caller) but captions no figure, since the only plotted series is the
    uncalibrated one.
    """
    out_dir = ensure_dir(out_dir)
    hdhp_cal.to_csv(out_dir / "harmonized_dhp_preprocessed.csv", index=False)
    drop = [c for c in ("model_profile",) if c in merged_long.columns]
    merged_long.drop(columns=drop).to_csv(
        out_dir / "predictions_vs_harmonized_dhp.csv", index=False,
    )
    plots = ensure_dir(out_dir / "plots")
    # The calibrated track (HDHPLAI = slope × HDHP_sub, slope fitted through
    # the origin against the short-term in-situ DHPLAI) is not plotted. Its
    # paired table is written for provenance; the temporal and scatter figures
    # are produced for the uncalibrated series only.
    if merged_long_uncal is not None:
        drop = [c for c in ("model_profile",) if c in merged_long_uncal.columns]
        merged_long_uncal.drop(columns=drop).to_csv(
            out_dir / "predictions_vs_harmonized_dhp_uncalibrated.csv", index=False,
        )
        plot_temporal_longterm_per_lt(
            model_pld_long, hdhp_cal, gt_short, plots,
            value_col="HDHP_sub",
            series_label="harmonized DHP LAI (long-term)",
            fname="temporal_longterm_uncalibrated_per_lt.png",
            date_start=date_start, date_end=date_end, exp_name=exp_name,
        )
        # The long-term DHP series is not expected to need calibration, so this
        # track is presented as the default one: its plots carry no
        # "uncalibrated" marking (only the filenames distinguish it).
        plot_scatter_longterm(
            merged_long_uncal, plots, value_col="HDHP_sub",
            fname="scatter_longterm_uncalibrated.png", exp_name=exp_name,
        )
        plot_scatter_longterm(
            merged_long_uncal, plots, value_col="HDHP_sub",
            title="Model vs harmonized long-term DHP (by year)",
            fname="scatter_longterm_uncalibrated_by_year.png",
            marker_by_year=True, exp_name=exp_name,
        )
    _log.info("ecosense long-term DHP outputs written to %s", out_dir)
