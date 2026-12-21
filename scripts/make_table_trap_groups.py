#!/usr/bin/env python
"""ECOSENSE transfer results by litter-trap group: all, deciduous, mixed/coniferous.

The ECOSENSE site has 24 litter traps with a DHP series: 15 under deciduous canopy
and 9 under mixed or coniferous canopy, whose conifer share and species vary from
trap to trap. This generator scores every method on the three groups and writes
the tables the paper cites. It changes no run bundle: the paper bundles under runs/
hold the 15 deciduous traps; the 9 mixed/coniferous traps are predicted into
runs/ecosense_mixed_conifer_traps/ by
scripts/run_ecosense_mixed_conifer_inference.py, with the evaluation CLI's own
functions (same checkpoints, buffer, samples, seeds).

References
----------
HDHP-LAI (main text). The deciduous rows are the paper's woody-corrected series
(`eval.longterm_dhp.csv`): per trap and season the leaf-off minimum is subtracted.
Under evergreen crowns that minimum still holds foliage, so the mixed/coniferous
rows of the same file carry plant area; they get the mean leaf-off minimum of the
15 deciduous traps of the same season instead. The minima come from
ECOSENSE_PAI_NEW.csv, the only export with the woody part still in, with the
pipeline's woody-minimum definition (load_harmonized_dhp(woody_subtract=True), the
config's period_splits, the 2025-06-18 exclusion, incomplete_period_baseline:
previous, so 2026 reuses 2025/26).
DHP-LAI (appendix). Deciduous traps: each trap's own value on
dhp_offleaf_subtract.reference_date subtracted, as in the pipeline; mixed/coniferous
traps: the mean of those 15 values.
LT-LAI (appendix). Deciduous traps only: needle litter is not converted to leaf
area, so at mixed/coniferous traps LT-LAI sees only the broadleaf part.

Scoring is the pipeline's, call for call (_filter_pld_dates ->
interpolate_ground_truth_to_model_dates -> validation.eval._metrics), and the
calibration of a group is fitted on that group. The deciduous group must reproduce
every paper bundle's summary.json to 1e-6 (relative) or nothing is written (for the
learned models this check is relaxed with --pld-dir, see below).

The field CSVs come from data/validation/ecosense/reference/, as byte copies of the
originals on the project share: two through configs/ecosense.yaml, ECOSENSE_PAI_NEW.csv as
RAW_PAI_OLD below.

Outputs (--out, default runs/summary/exp14_17/trap_groups/)
---------------------------------------------------
    all/, deciduous/, mixed_conifer/   results_long.csv, results_wide.csv in the
                                       schema of runs/summary/exp14_17/new_foliage_max75
                                       (summarize_results' own writers), pairs/
    paper_basis/                       the paper's basis in that schema: HDHP-LAI and
                                       DHP-LAI on all 24 traps, LT-LAI on the 15
                                       deciduous traps; point the existing generators'
                                       --results-dir here
    results_groups_long.csv            every score, group and raw metric, incl. the
                                       woody-offset variants (mean -/+ 1 SD, none)
    predictions_per_lt_date/<key>.csv  all 24 traps x 38 flights per method
    reference/                         woody offsets per trap and season, the HDHP and
                                       short-term references, trap descriptions
    table_leafoff_offsets.{csv,tex}    leaf-off minima per season vs leaf-on maxima
    table_gap_fraction_factor.{csv,tex}  gap-fraction baseline, adopted vs best factor
    gap_fraction_factor_curve.csv      R2(1:1), MAE, bias per factor and group
    plot_gap_geometry.csv, plot_gap_geometry_summary.json
                                       beam zenith angle and k per cylinder and flight
    per_trap_hdhp.csv, verification.json

Run with the project env:
    python scripts/make_table_trap_groups.py
(scripts/make_paper_v2.py trapgroups runs it for the second generation.)

Method registry
---------------
METHODS (tiers 1-4) is the paper's comparison and the only set this script scores.
Tier 5 (EXPERIMENTAL_METHODS: exp18, exp18b, exp18d = z-shift training data + LAI cap;
exp20, exp20b, exp20d = the same without the return channels;
exp21*, exp23*, exp22* = exp18*, exp20* and the all-stands variant on the v2 datasets
of the pulse10 re-scans, scripts/train_exp21.sh) is registered next to it for the
drivers that are asked for it, is never in METHODS and is scored by
scripts/score_exp18.py into runs/summary/exp18/ (v2: --series exp21, runs/summary/exp21/).

Other prediction series (--pld-dir)
-----------------------------------
With --pld-dir DIR every learned model (ckpt, rf) takes its per-(trap, date)
predictions from DIR/<key>.csv (lt, date, model_LAI, n_samples; all 24 traps, the
gap-fraction baseline's trap-date pairs) instead of the paper bundles and --pred-root,
e.g. the view-cone variant of runs/summary/exp14_17/trap_groups_cone/cone_predictions/.
The gap-fraction baseline is read as above. The outputs keep their names and
structure. The learned models' deviation from the paper bundles is printed and
recorded in verification.json instead of stopping the script; the gap-fraction
baseline and the rows of the paper's results_long that do not depend on the learned
ECOSENSE predictions must still reproduce. A learned model without DIR/<key>.csv stops
the script (--allow-missing skips it, for tests), and --out must not be the default:
    python scripts/make_table_trap_groups.py \
        --pld-dir runs/summary/exp14_17/trap_groups_cone/cone_predictions/cone20_cam1.0 \
        --out runs/summary/exp14_17/trap_groups_cone
2026-12-14: floats are written [htbp] instead of [H] (no part-empty pages; placeins keeps every float in its section).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO / "src", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import summarize_results as SR                                   # noqa: E402
from ml_lidar_lai.cli.ecosense_evaluate import (                  # noqa: E402
    _as_date_str, _filter_pld_dates, _resolve_exclude_dates,
)
from ml_lidar_lai.utils.config import load_config                 # noqa: E402
from ml_lidar_lai.validation.eval import (                        # noqa: E402
    _metrics, interpolate_ground_truth_to_model_dates, load_harmonized_dhp,
    load_lt_results,
)

ECOSENSE_CFG = REPO / "configs" / "ecosense.yaml"
REFERENCE_DIR = REPO / "data" / "validation" / "ecosense" / "reference"
RAW_PAI_OLD = REFERENCE_DIR / "ECOSENSE_PAI_NEW.csv"
ECO_SUBDIR = "ecosense_validation_ext26m_cont6m_pred2m_stride2m_srccut_dtmz_gridcut1m_res1m"
PLOT_GAP_BUNDLE = (REPO / "runs" / "ecosense_baselines" / "plot_gap"
                   / "ecosense_plotgap_r10.9m_G0.5_om0.85_al0.35")
PLOT_GAP_FACTOR = (1 - 0.35) / 0.85
DEFAULT_PRED = REPO / "runs" / "ecosense_mixed_conifer_traps"
DEFAULT_OUT = REPO / "runs" / "summary" / "exp14_17" / "trap_groups"
PAPER_SUMMARY_DIR = REPO / "runs" / "summary" / "exp14_17" / "new_foliage_max75"

GROUPS = ("all", "deciduous", "mixed_conifer")
GROUP_LABEL = {"all": "All", "deciduous": "Deciduous", "mixed_conifer": "Mixed/coniferous"}
SEASON = {0: "2024/25", 1: "2025/26", 2: "2026"}
# Leaf-off / leaf-on campaigns are picked from the data: leaf-off when the deciduous
# mean HDHP-LAI is below LEAF_OFF, leaf-on when above LEAF_ON times its maximum.
LEAF_OFF, LEAF_ON = 0.5, 0.8
FACTORS = np.round(np.arange(0.300, 2.0001, 0.005), 3)
WOODY_VARIANTS = {"mean - 1 SD": "_lo", "mean (primary)": "", "mean + 1 SD": "_hi",
                  "no offset": "_none"}
RAW_KEYS = ("n", "mae", "rmse", "bias", "r2", "pearson_r", "fit_slope", "fit_intercept",
            "fit_r2", "cal_slope", "cal_intercept", "mae_fit", "rmse_fit")
TARGETS = {"HDHP": ("HDHP_sub", ("longterm_dhp", "uncalibrated", "model_vs_HDHP")),
           "DHP": ("DHPLAI", ("model_vs_DHPLAI",)),
           "LT": ("LTLAI", ("model_vs_LTLAI",))}
# The paper's basis: HDHP-LAI and DHP-LAI on all traps, LT-LAI on the deciduous ones.
PAPER_BASIS = {"HDHP": "all", "DHP": "all", "LT": "deciduous"}
# Row order and model set of runs/summary/exp14_17/new_foliage_max75/results_long.csv.
TARGET_ORDER = ("DHP", "LT", "HDHP")
PAPER_SUMMARY_KEYS = ("plot_gap", "exp16", "exp16a", "exp16b", "exp16c", "exp16d", "exp16e",
                      "exp16f", "exp16g", "exp17", "exp17b", "exp17d")
TOL = 1e-6
log = logging.getLogger("trap_groups")


@dataclass(frozen=True)
class Method:
    """One compared method. Also the job registry of
    scripts/run_ecosense_mixed_conifer_inference.py, which predicts the 9 traps."""
    key: str           # results key, as in runs/summary/*/results_long.csv
    run: str           # run directory under runs/ ("" for the gap-fraction baseline)
    kind: str          # ckpt (GPU) | rf (CPU) | plot_gap (CPU)
    prefix: str        # dataset prefix for summarize_results.resolve_model
    tier: int          # 1 main text, 2 appendix, 3 ablation + all stands, 4 deciduous set,
                       # 5 experimental (EXPERIMENTAL_METHODS, never in METHODS)
    label: str
    rf_config: str = ""  # baselines config of a Random Forest, relative to the repo

    @property
    def bundle(self) -> Path:
        """The paper's ECOSENSE bundle, which holds the 15 deciduous traps."""
        if self.kind == "plot_gap":
            return PLOT_GAP_BUNDLE
        if self.kind == "rf":
            return REPO / "runs" / self.run / "random_forest" / ECO_SUBDIR
        return REPO / "runs" / self.run / ECO_SUBDIR

    @property
    def model_file(self) -> Path | None:
        if self.kind == "ckpt":
            return REPO / "runs" / self.run / "best.pt"
        if self.kind == "rf":
            return REPO / "runs" / self.run / "random_forest" / "model.joblib"
        return None


_F, _A, _D = "new_foliage_max75", "new_allstands", "new_deciduous"
_G = "configs/generated/exp14_17"
METHODS = [
    Method("plot_gap", "", "plot_gap", "", 1, "Gap fraction"),
    Method("exp16b", "new_foliage_max75_exp16b_baselines", "rf", _F, 1, "Random Forest",
           f"{_G}/new_foliage_max75_exp16b_baselines.yaml"),
    Method("exp16d", "new_foliage_max75_exp16d_feature_mlp", "ckpt", _F, 1, "Feature-MLP"),
    Method("exp16", "new_foliage_max75_exp16", "ckpt", _F, 1, "PointNet++"),
    Method("exp16c", "new_foliage_max75_exp16c_kpconv", "ckpt", _F, 1, "KPConv"),
    Method("exp16a", "new_foliage_max75_exp16a_pointnetsimple", "ckpt", _F, 2, "PointNet"),
    Method("exp16e", "new_foliage_max75_exp16e_pointnetpp_feature_mlp", "ckpt", _F, 2,
           "Fusion-A"),
    Method("exp16f", "new_foliage_max75_exp16f_pointnetpp_feature_mlp_optimized_fusion",
           "ckpt", _F, 2, "Fusion-B"),
    Method("exp16g", "new_foliage_max75_exp16g_pointnetpp_feature_mlp_optimized_fusion_2",
           "ckpt", _F, 2, "Fusion-C"),
    Method("exp17", "new_foliage_max75_exp17_noreturns", "ckpt", _F, 3,
           "PointNet++ (no returns)"),
    Method("exp17b", "new_foliage_max75_exp17b_baselines_noreturns", "rf", _F, 3,
           "Random Forest (no returns)", f"{_G}/new_foliage_max75_exp17b_baselines_noreturns.yaml"),
    Method("exp17d", "new_foliage_max75_exp17d_feature_mlp_noreturns", "ckpt", _F, 3,
           "Feature-MLP (no returns)"),
    Method("exp14", "new_allstands_exp14_pointnet2_return_number_number_of_returns", "ckpt", _A,
           3, "PointNet++ (all stands)"),
    Method("exp14b", "new_allstands_exp14b_baselines", "rf", _A, 3, "Random Forest (all stands)",
           f"{_G}/new_allstands_exp14b_baselines.yaml"),
    Method("exp14d", "new_allstands_exp14d_feature_mlp", "ckpt", _A, 3,
           "Feature-MLP (all stands)"),
    Method("exp15", "new_deciduous_exp15", "ckpt", _D, 4, "PointNet++ (deciduous stands)"),
    Method("exp15b", "new_deciduous_exp15b_baselines", "rf", _D, 4,
           "Random Forest (deciduous stands)", f"{_G}/new_deciduous_exp15b_baselines.yaml"),
    Method("exp15d", "new_deciduous_exp15d_feature_mlp", "ckpt", _D, 4,
           "Feature-MLP (deciduous stands)"),
]

# --------------------------------------------------------------------------- #
# Tier 5: experimental methods (z-shift training data + LAI cap, exp18*; the  #
# same without the return channels, exp20*)                                  #
# --------------------------------------------------------------------------- #
# Kept out of METHODS on purpose: every paper generator (this script's main(),
# write_ecosense_group_bundles.py,
# make_table_cone_vs_cylinder.py, run_ecosense_cone_experiment.sh, ...) iterates
# METHODS, so a tier-5 method can never reach a paper table or figure. Only drivers
# that are asked for it select from ALL_METHODS (--tiers 5 / --only <key> of
# run_ecosense_mixed_conifer_inference.py and run_ecosense_profile_inference.py;
# scripts/score_exp18.py, scripts/analyze_vertical_profiles.py). METHOD resolves
# every key, so a lookup by key works everywhere.
#
# A smoke test relocates the tier-5 runs (never a paper run) with three environment
# variables, read once at import so the runners' child processes see the same entries:
#   LAI_TIER5_RUNS_ROOT  directory that holds the tier-5 run folders (default: runs/)
#   LAI_TIER5_PREFIX     prefix of their run and config names (default ""; smoke: smoke_)
#   LAI_TIER5_CFG_DIR    directory of their Random-Forest configs, all families
#                        (default: configs/generated/exp18 for exp18b,
#                        configs/generated/exp20 for exp20b)
TIER_LABEL = {1: "main text", 2: "appendix", 3: "ablation + all stands", 4: "deciduous set",
              5: "z-shift + cap, experimental"}
DEFAULT_TIERS = (1, 2, 3, 4)
_Z = "new_foliage_max75_zshift"
_G18 = "configs/generated/exp18"
_G20 = "configs/generated/exp20"
# v2: the pulse10 re-scan datasets with the 45 m z-shift (scripts/build_v2_datasets.sh)
_V2F = "v2_foliage_max75_zshift"
_V2A = "v2_allstands_zshift"
_G21, _G22, _G23 = "configs/generated/exp21", "configs/generated/exp22", "configs/generated/exp23"


def experimental_methods(runs_root: str | None = None, prefix: str = "",
                         cfg_dir: str | None = None) -> list[Method]:
    """The tier-5 entries; ``runs_root`` / ``prefix`` / ``cfg_dir`` relocate them (smoke).

    Without ``runs_root`` a run is a directory under runs/, like every other entry; with
    it, ``run`` is absolute, which Method.bundle / Method.model_file resolve unchanged
    (``REPO / "runs" / <absolute>`` is the absolute path).

    exp18* = exp16* on the z-shift dataset with the LAI cap; exp20* = exp17* (exp16*
    without the return channels) with the same two changes, i.e. exp18* without the
    return channels (scripts/make_exp18_configs.py --returns off). The exp20 entries
    come after the exp18 ones, so every list or order over the exp18 keys is unchanged.
    """
    def run(name: str) -> str:
        return f"{prefix}{name}" if runs_root is None \
            else str(Path(runs_root).resolve() / f"{prefix}{name}")
    cfg = str(cfg_dir or _G18).rstrip("/")
    cfg20 = str(cfg_dir or _G20).rstrip("/")
    cfg21, cfg22, cfg23 = (str(cfg_dir or g).rstrip("/") for g in (_G21, _G22, _G23))
    return [
        Method("exp18b", run(f"{_Z}_exp18b_baselines"), "rf", _Z, 5,
               "Random Forest (z-shift + cap)", f"{cfg}/{prefix}{_Z}_exp18b_baselines.yaml"),
        Method("exp18d", run(f"{_Z}_exp18d_feature_mlp"), "ckpt", _Z, 5,
               "Feature-MLP (z-shift + cap)"),
        Method("exp18", run(f"{_Z}_exp18"), "ckpt", _Z, 5, "PointNet++ (z-shift + cap)"),
        Method("exp20b", run(f"{_Z}_exp20b_baselines_noreturns"), "rf", _Z, 5,
               "Random Forest (z-shift + cap, no returns)",
               f"{cfg20}/{prefix}{_Z}_exp20b_baselines_noreturns.yaml"),
        Method("exp20d", run(f"{_Z}_exp20d_feature_mlp_noreturns"), "ckpt", _Z, 5,
               "Feature-MLP (z-shift + cap, no returns)"),
        Method("exp20", run(f"{_Z}_exp20_noreturns"), "ckpt", _Z, 5,
               "PointNet++ (z-shift + cap, no returns)"),
        # v2 (scripts/train_exp21.sh): exp21* = exp18* and exp23* = exp20* on the v2 data
        # (pulse10 re-scans, 45 m z-shift), exp22* = exp21* on all stands. After the exp20
        # entries, so every list or order over the exp18 / exp20 keys is unchanged.
        Method("exp21b", run(f"{_V2F}_exp21b_baselines"), "rf", _V2F, 5,
               "Random Forest (v2 scans, z-shift + cap)",
               f"{cfg21}/{prefix}{_V2F}_exp21b_baselines.yaml"),
        Method("exp21d", run(f"{_V2F}_exp21d_feature_mlp"), "ckpt", _V2F, 5,
               "Feature-MLP (v2 scans, z-shift + cap)"),
        Method("exp21", run(f"{_V2F}_exp21"), "ckpt", _V2F, 5, "PointNet++ (v2 scans, z-shift + cap)"),
        Method("exp23b", run(f"{_V2F}_exp23b_baselines_noreturns"), "rf", _V2F, 5,
               "Random Forest (v2 scans, z-shift + cap, no returns)",
               f"{cfg23}/{prefix}{_V2F}_exp23b_baselines_noreturns.yaml"),
        Method("exp23d", run(f"{_V2F}_exp23d_feature_mlp_noreturns"), "ckpt", _V2F, 5,
               "Feature-MLP (v2 scans, z-shift + cap, no returns)"),
        Method("exp23", run(f"{_V2F}_exp23_noreturns"), "ckpt", _V2F, 5,
               "PointNet++ (v2 scans, z-shift + cap, no returns)"),
        Method("exp22b", run(f"{_V2A}_exp22b_baselines"), "rf", _V2A, 5,
               "Random Forest (v2 scans, all stands, z-shift + cap)",
               f"{cfg22}/{prefix}{_V2A}_exp22b_baselines.yaml"),
        Method("exp22d", run(f"{_V2A}_exp22d_feature_mlp"), "ckpt", _V2A, 5,
               "Feature-MLP (v2 scans, all stands, z-shift + cap)"),
        Method("exp22", run(f"{_V2A}_exp22"), "ckpt", _V2A, 5,
               "PointNet++ (v2 scans, all stands, z-shift + cap)"),
        # the appendix architectures of exp16 on the v2 data (after every other entry, so
        # no list or order over the other keys changes)
        Method("exp21a", run(f"{_V2F}_exp21a_pointnetsimple"), "ckpt", _V2F, 5,
               "PointNet (v2 scans, z-shift + cap)"),
        Method("exp21c", run(f"{_V2F}_exp21c_kpconv"), "ckpt", _V2F, 5,
               "KPConv (v2 scans, z-shift + cap)"),
        Method("exp21e", run(f"{_V2F}_exp21e_pointnetpp_feature_mlp"), "ckpt", _V2F, 5,
               "Fusion-A (v2 scans, z-shift + cap)"),
        Method("exp21f", run(f"{_V2F}_exp21f_pointnetpp_feature_mlp_optimized_fusion"), "ckpt",
               _V2F, 5, "Fusion-B (v2 scans, z-shift + cap)"),
        Method("exp21g", run(f"{_V2F}_exp21g_pointnetpp_feature_mlp_optimized_fusion_2"), "ckpt",
               _V2F, 5, "Fusion-C (v2 scans, z-shift + cap)"),
    ]


EXPERIMENTAL_METHODS = experimental_methods(
    os.environ.get("LAI_TIER5_RUNS_ROOT") or None, os.environ.get("LAI_TIER5_PREFIX", ""),
    os.environ.get("LAI_TIER5_CFG_DIR") or None)
ALL_METHODS = METHODS + EXPERIMENTAL_METHODS
METHOD = {m.key: m for m in ALL_METHODS}


def trap_groups(cfg: dict) -> dict[str, list[str]]:
    dec = [str(t).upper() for t in cfg["eval"]["litter_traps"]]
    every = [str(t).upper() for t in cfg["ecosense"]["litter_traps"]]
    con = [t for t in every if t not in dec]
    if (len(dec), len(con), len(every)) != (15, 9, 24):
        raise SystemExit(f"unexpected trap configuration: {len(dec)}/{len(con)}/{len(every)}")
    return {"all": every, "deciduous": dec, "mixed_conifer": con}


# --------------------------------------------------------------------------- #
# references                                                                  #
# --------------------------------------------------------------------------- #
def _lt(cfg):
    return cfg["eval"]["longterm_dhp"]


def deciduous_minima(cfg, dec, ex_hdhp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Leaf-off minimum per deciduous trap and season (leaf-on columns: see
    leaf_on_from_evaluated, which replaces them for the table)."""
    lt = _lt(cfg)
    leg = load_harmonized_dhp(
        RAW_PAI_OLD, litter_traps=dec, period_splits=lt.get("period_splits"),
        exclude_dates=ex_hdhp, id_col=str(lt.get("id_col", "ID")),
        series_end=_as_date_str(lt.get("series_end")),
        incomplete_period_baseline=str(lt.get("incomplete_period_baseline", "own")),
        woody_subtract=True)
    rows = []
    for (trap, period), sub in leg.groupby(["lt", "period"]):
        wm = float(sub["woody_min"].iloc[0])
        hit = sub[np.isclose(sub["HDHP_raw"], wm)]
        carried = hit.empty
        if carried:
            hit = leg[(leg["lt"] == trap) & (leg["period"] < period)
                      & np.isclose(leg["HDHP_raw"], wm)]
        if hit.empty:
            raise SystemExit(f"{trap} period {period}: minimum {wm} not in the series")
        src = hit.sort_values("date").iloc[-1 if carried else 0]
        mx = sub.loc[sub["HDHP_raw"].idxmax()]
        rows.append(dict(lt=trap, period=int(period), season=SEASON[int(period)],
                         woody_min=wm, min_date=src["date"], carried=bool(carried),
                         leaf_on_max=float(mx["HDHP_raw"]), max_date=mx["date"],
                         min_over_max=wm / float(mx["HDHP_raw"])))
    return pd.DataFrame(rows).sort_values(["period", "lt"]).reset_index(drop=True), leg


def season_table(minima: pd.DataFrame, probe: pd.DataFrame) -> pd.DataFrame:
    out = []
    for p, sub in minima.groupby("period"):
        dates = probe.loc[probe["period"] == p, "date"]
        carried = bool(sub["carried"].all())
        out.append(dict(
            period=int(p), season=SEASON[int(p)], first_campaign=dates.min(),
            last_campaign=dates.max(), n_traps=int(len(sub)), mean=sub["woody_min"].mean(),
            sd=sub["woody_min"].std(ddof=1), median=sub["woody_min"].median(),
            min=sub["woody_min"].min(), max=sub["woody_min"].max(),
            carried_from=SEASON[int(p) - 1] if carried else "",
            leaf_on_max_mean=np.nan if carried else sub["leaf_on_max"].mean(),
            leaf_on_max_min=np.nan if carried else sub["leaf_on_max"].min(),
            leaf_on_max_max=np.nan if carried else sub["leaf_on_max"].max(),
            ratio_mean=np.nan if carried else sub["min_over_max"].mean(),
            ratio_min=np.nan if carried else sub["min_over_max"].min(),
            ratio_max=np.nan if carried else sub["min_over_max"].max()))
    return pd.DataFrame(out)


def leaf_on_from_evaluated(minima: pd.DataFrame, hdhp: pd.DataFrame) -> pd.DataFrame:
    """Leaf-on maximum per deciduous trap and season from the series the paper evaluates.

    The deciduous rows of the evaluated HDHP-LAI file are woody-corrected upstream, so the
    season's maximum of HDHP_sub plus the trap's own leaf-off minimum is the plant area of
    that series, the same quantity as the minimum. The legacy export behind the minima is
    on an earlier processing scale and is not used for the maxima.
    """
    out = minima.copy()
    for i, r in out.iterrows():
        sub = hdhp[(hdhp["lt"] == r["lt"]) & (hdhp["period"] == r["period"])]
        if sub.empty:
            raise SystemExit(f"{r['lt']} period {r['period']}: no HDHP-LAI in the season")
        mx = sub.loc[sub["HDHP_sub"].idxmax()]
        out.at[i, "leaf_on_max"] = float(mx["HDHP_sub"]) + float(r["woody_min"])
        out.at[i, "max_date"] = mx["date"]
        out.at[i, "min_over_max"] = float(r["woody_min"]) / out.at[i, "leaf_on_max"]
    return out


def shortterm_row(st: dict) -> dict:
    """The short-term DHP-LAI offset as a row of table_leafoff_offsets.csv."""
    return dict(season=f"DHP {st['reference_date']}", first_campaign=st["reference_date"],
                last_campaign=st["reference_date"], n_traps=int(st["n"]), mean=st["mean"],
                sd=st["sd"], min=st["min"], max=st["max"])


def hdhp_reference(cfg, groups, ex_hdhp, seasons) -> pd.DataFrame:
    lt = _lt(cfg)
    if bool(lt.get("woody_subtract", True)):
        raise SystemExit("eval.longterm_dhp.woody_subtract is true; expected the leaf-only "
                         "HDHP source with the woody correction applied upstream")
    src = load_harmonized_dhp(
        lt["csv"], litter_traps=groups["all"], period_splits=lt.get("period_splits"),
        exclude_dates=ex_hdhp, id_col=str(lt.get("id_col", "ID")),
        series_end=_as_date_str(lt.get("series_end")), incomplete_period_baseline="own",
        woody_subtract=False)
    mean, sd = seasons.set_index("period")["mean"], seasons.set_index("period")["sd"]
    con = src["lt"].isin(groups["mixed_conifer"])
    src["group"] = np.where(con, "mixed_conifer", "deciduous")
    src["woody_offset"] = np.where(con, src["period"].map(mean), 0.0)
    raw = src["HDHP_raw"]
    src["HDHP_sub"] = (raw - src["woody_offset"]).clip(lower=0.0)
    src["HDHP_sub_lo"] = np.where(con, (raw - src["period"].map(mean - sd)).clip(lower=0.0),
                                  src["HDHP_sub"])
    src["HDHP_sub_hi"] = np.where(con, (raw - src["period"].map(mean + sd)).clip(lower=0.0),
                                  src["HDHP_sub"])
    src["HDHP_sub_none"] = np.where(con, raw.clip(lower=0.0), src["HDHP_sub"])
    if src["woody_offset"].isna().any():
        raise SystemExit("a mixed/coniferous row fell into a season without an offset")
    cols = ["lt", "group", "date", "period", "HDHP_raw", "woody_offset", "HDHP_sub",
            "HDHP_sub_lo", "HDHP_sub_hi", "HDHP_sub_none"]
    return src[cols].sort_values(["group", "lt", "date"]).reset_index(drop=True)


def shortterm_reference(cfg, groups, ex) -> tuple[pd.DataFrame, dict]:
    ev = cfg["eval"]
    dr = ev.get("date_range") or {}
    offleaf = dict(ev.get("dhp_offleaf_subtract") or {})
    if not offleaf.get("enabled"):
        raise SystemExit("eval.dhp_offleaf_subtract is off; expected the paper's DHP-LAI")
    ref_date = pd.Timestamp(str(offleaf["reference_date"])).strftime("%Y-%m-%d")
    exd = {"LTLAI": ex["LTLAI"], "DHPLAI": ex["DHPLAI"]}
    kw = dict(date_start=_as_date_str(dr.get("start")), date_end=_as_date_str(dr.get("end")),
              exclude_dates=exd)
    dec_gt = load_lt_results(ev["ground_truth_csv"], litter_traps=groups["deciduous"],
                             dhp_offleaf=offleaf, **kw)
    raw = load_lt_results(ev["ground_truth_csv"], litter_traps=groups["all"],
                          dhp_offleaf=None, **kw)
    full = load_lt_results(ev["ground_truth_csv"], litter_traps=groups["all"],
                           dhp_offleaf=None, exclude_dates=exd)
    own = full[full["date"] == ref_date].groupby("lt")["DHPLAI"].min()
    dec_off = own.reindex(groups["deciduous"])
    if dec_off.isna().any():
        raise SystemExit(f"no DHP-LAI on {ref_date} for {dec_off[dec_off.isna()].index.tolist()}")
    m, s = float(dec_off.mean()), float(dec_off.std(ddof=1))
    con = raw["lt"].isin(groups["mixed_conifer"])
    out = raw.rename(columns={"DHPLAI": "DHPLAI_raw", "LTLAI": "LTLAI_broadleaf"}).copy()
    out["group"] = np.where(con, "mixed_conifer", "deciduous")
    out["dhp_offset"] = np.where(con, m, out["lt"].map(own))
    dec_sub = dec_gt.set_index(["lt", "date"])["DHPLAI"]
    out["DHPLAI"] = np.where(con, (out["DHPLAI_raw"] - m).clip(lower=0.0),
                             [dec_sub.get((a, b), np.nan) for a, b in zip(out["lt"], out["date"])])
    for sfx, off in (("_lo", m - s), ("_hi", m + s), ("_none", 0.0)):
        out[f"DHPLAI{sfx}"] = np.where(con, (out["DHPLAI_raw"] - off).clip(lower=0.0),
                                       out["DHPLAI"])
    out["LTLAI"] = np.where(con, np.nan, out["LTLAI_broadleaf"])
    chk = (out.loc[~con, "DHPLAI_raw"] - out.loc[~con, "dhp_offset"]).clip(lower=0.0)
    if not np.allclose(chk.to_numpy(), out.loc[~con, "DHPLAI"].to_numpy(), atol=1e-12,
                       equal_nan=True):
        raise SystemExit("deciduous short-term DHP-LAI does not reproduce load_lt_results")
    info = dict(reference_date=ref_date, mean=m, sd=s, n=int(len(dec_off)),
                min=float(dec_off.min()), max=float(dec_off.max()))
    cols = ["lt", "group", "date", "DHPLAI_raw", "dhp_offset", "DHPLAI", "DHPLAI_lo",
            "DHPLAI_hi", "DHPLAI_none", "LTLAI", "LTLAI_broadleaf"]
    return out[cols].sort_values(["group", "lt", "date"]).reset_index(drop=True), info


def evidence(cfg, groups, ex_hdhp, minima) -> dict:
    """The 9 rows of the HDHP source carry no woody correction; minima fit the new file."""
    lt = _lt(cfg)
    kw = dict(litter_traps=groups["all"], period_splits=lt.get("period_splits"),
              exclude_dates=ex_hdhp, id_col=str(lt.get("id_col", "ID")), series_end=None,
              incomplete_period_baseline="own", woody_subtract=False)
    m = load_harmonized_dhp(RAW_PAI_OLD, **kw).merge(
        load_harmonized_dhp(lt["csv"], **kw), on=["lt", "date", "period"],
        suffixes=("_old", "_new"))
    m["d"] = m["HDHP_raw_new"] - m["HDHP_raw_old"]
    con = m["lt"].isin(groups["mixed_conifer"])
    y24 = (m["period"] == 0) & (m["date"] < "2025-01-01")
    c24, d24 = m.loc[con & y24, "d"], m.loc[~con & y24, "d"]
    imp = (m.loc[~con & y24].assign(o=lambda x: x["HDHP_raw_old"] - x["HDHP_raw_new"])
           .groupby("lt")["o"].median())
    leg = minima[minima["period"] == 0].set_index("lt")["woody_min"].reindex(imp.index)
    r = float(np.corrcoef(imp, leg)[0, 1])
    ev = {"mixed_conifer_2024_new_minus_old": float(c24.mean()),
          "deciduous_2024_new_minus_old": float(d24.mean()),
          "period0_implied_offsets_vs_minima_r": r,
          "period0_implied_minus_minima_mean": float((imp - leg).mean())}
    if not (abs(c24.mean()) < 0.15 and d24.mean() < -0.2 and r > 0.9):
        raise SystemExit(f"the HDHP source does not look as assumed: {ev}")
    return ev


def describe_traps(ref: pd.DataFrame, groups) -> pd.DataFrame:
    dec_mean = ref[ref["group"] == "deciduous"].groupby("date")["HDHP_sub"].mean()
    off = sorted(dec_mean[dec_mean < LEAF_OFF].index)
    on = sorted(dec_mean[dec_mean > LEAF_ON * dec_mean.max()].index)
    rows = []
    for trap, sub in ref.groupby("lt"):
        s = sub.set_index("date")
        w = float(s.loc[s.index.isin(off), "HDHP_sub"].median())
        su = float(s.loc[s.index.isin(on), "HDHP_sub"].median())
        share = w / su if su > 0 else np.nan
        rows.append(dict(lt=trap, group=s["group"].iloc[0], evergreen_share=share,
                         leaf_off_hdhp=w, leaf_on_hdhp=su,
                         canopy=("conifer-dominated" if share >= 0.6 else
                                 "mixed" if share >= 0.15 else "mostly broadleaf")))
    order = {k: i for i, k in enumerate(groups["deciduous"] + groups["mixed_conifer"])}
    return pd.DataFrame(rows).sort_values("lt", key=lambda c: c.map(order)).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# scoring                                                                     #
# --------------------------------------------------------------------------- #
def load_predictions(m: Method, groups, pred_root: Path,
                     pld_dir: Path | None = None) -> pd.DataFrame | None:
    keep = ["lt", "date", "model_LAI"] + (["pai_eff"] if m.kind == "plot_gap" else [])
    if pld_dir is not None and m.kind != "plot_gap":
        return load_pld_dir(m, groups, pld_dir, keep)
    dec = pd.read_csv(m.bundle / "predictions_per_lt_date.csv")[keep]
    if sorted(dec["lt"].unique()) != sorted(groups["deciduous"]):
        raise SystemExit(f"{m.key}: the paper bundle does not hold exactly the 15 deciduous traps")
    d = pred_root / m.key
    if not ((d / "done.json").is_file() and (d / "predictions_per_lt_date.csv").is_file()):
        raise SystemExit(f"{m.key}: no finished mixed/coniferous predictions in {d}")
    con = pd.read_csv(d / "predictions_per_lt_date.csv")[keep]
    if sorted(con["lt"].unique()) != sorted(groups["mixed_conifer"]):
        raise SystemExit(f"{m.key}: {d} does not hold exactly the 9 mixed/coniferous traps")
    both = pd.concat([dec, con], ignore_index=True)
    if both.duplicated(["lt", "date"]).any():
        raise SystemExit(f"{m.key}: duplicate (trap, date) predictions")
    return both.sort_values(["lt", "date"]).reset_index(drop=True)


def load_pld_dir(m: Method, groups, pld_dir: Path, keep: list[str]) -> pd.DataFrame:
    """A learned model's predictions for all 24 traps from DIR/<key>.csv (--pld-dir)."""
    f = pld_dir / f"{m.key}.csv"
    df = pd.read_csv(f)
    if set(keep) - set(df.columns):
        raise SystemExit(f"{m.key}: {f} lacks {sorted(set(keep) - set(df.columns))}")
    df = df[keep]
    if sorted(df["lt"].unique()) != sorted(groups["all"]):
        raise SystemExit(f"{m.key}: {f} does not hold exactly the 24 litter traps")
    if df.duplicated(["lt", "date"]).any():
        raise SystemExit(f"{m.key}: duplicate (trap, date) predictions in {f}")
    return df.sort_values(["lt", "date"]).reset_index(drop=True)


def _pair(pld, ref, cols, window, interp) -> pd.DataFrame:
    p = _filter_pld_dates(pld, window.get("start"), window.get("end"))
    mg = interp.get("max_gap_days")
    return interpolate_ground_truth_to_model_dates(
        p, ref[["lt", "date", *cols]], cols=cols,
        extrapolate=bool(interp.get("extrapolate", False)),
        max_gap_days=float(mg) if mg is not None else None)


def score_method(m, pld, groups, refs, cfg) -> tuple[list[dict], dict]:
    ev = cfg["eval"]
    lt = _lt(cfg)
    win_l, int_l = lt.get("date_range") or {}, lt.get("ground_truth_interpolation") or {}
    win_s, int_s = ev.get("date_range") or {}, ev.get("ground_truth_interpolation") or {}
    hd, st = refs["hdhp"], refs["dhp"]
    hd_cols = tuple(f"HDHP_sub{s}" for s in WOODY_VARIANTS.values())
    st_cols = tuple(f"DHPLAI{s}" for s in WOODY_VARIANTS.values())
    rows, pairs = [], {}
    for g in GROUPS:
        traps = groups[g]
        sub = pld[pld["lt"].isin(traps)]
        ph = _pair(sub, hd[hd["lt"].isin(traps)], hd_cols, win_l, int_l)
        ps = _pair(sub, st[st["lt"].isin(traps)], ("LTLAI",) + st_cols, win_s, int_s)
        for fr in (ph, ps):
            fr["trap_group"] = np.where(fr["lt"].isin(groups["deciduous"]), "deciduous",
                                        "mixed_conifer")
        pairs[(g, "HDHP")], pairs[(g, "DHP")] = ph, ps
        if g == "deciduous":
            pairs[(g, "LT")] = ps
        for variant, sfx in WOODY_VARIANTS.items():
            if sfx and g == "deciduous":
                continue
            for target, frame, col in (("HDHP", ph, f"HDHP_sub{sfx}"), ("DHP", ps, f"DHPLAI{sfx}")):
                rows.append(_row(m, g, target, variant, frame, col))
        if g == "deciduous":
            rows.append(_row(m, g, "LT", "mean (primary)", ps, "LTLAI"))
    return rows, pairs


def _row(m, g, target, variant, frame, col) -> dict:
    met = _metrics(frame["model_LAI"].to_numpy(), frame[col].to_numpy())
    ok = frame[["model_LAI", col]].notna().all(axis=1)
    return {"model": m.key, "trap_group": g, "target": target, "woody_variant": variant,
            "reference_column": col, "n_traps": int(frame.loc[ok, "lt"].nunique()),
            **{k: met.get(k) for k in RAW_KEYS}}


def verify(m: Method, rows: list[dict]) -> dict:
    s = json.loads((m.bundle / "summary.json").read_text())
    rep = {}
    for target, (_, path) in TARGETS.items():
        ref = s
        for k in path:
            ref = ref[k]
        mine = next(r for r in rows if r["trap_group"] == "deciduous" and r["target"] == target
                    and r["woody_variant"] == "mean (primary)")
        worst, bad = 0.0, []
        for k in RAW_KEYS:
            a, b = mine[k], ref.get(k)
            if k == "n":
                if int(a) != int(b):
                    bad.append(f"n {a} != {b}")
                continue
            if a is None or b is None:
                if (a is None) != (b is None):
                    bad.append(f"{k} {a} vs {b}")
                continue
            d = abs(float(a) - float(b)) / max(1.0, abs(float(b)))
            worst = max(worst, d)
            if d > TOL:
                bad.append(f"{k} {a:.9g} vs {b:.9g}")
        rep[target] = {"max_rel_dev": worst, "mismatches": bad}
    return rep


# --------------------------------------------------------------------------- #
# writers                                                                     #
# --------------------------------------------------------------------------- #
def write_results(rows_by_group: dict, resolved: dict, out: Path) -> None:
    """results_long / results_wide per group and for the paper basis.

    The paper basis mirrors runs/summary/exp14_17/new_foliage_max75/results_long.csv:
    the same models (plot_gap, exp16*, exp17*) and the same target order, so the
    existing generators that read that file (--results-dir) behave exactly as before.
    """
    sets = {g: {t: g for t in TARGET_ORDER} for g in GROUPS}
    sets["paper_basis"] = {t: PAPER_BASIS[t] for t in TARGET_ORDER}
    for name, pick in sets.items():
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        rows, models = [], []
        for key, res in resolved.items():
            if name == "paper_basis" and key not in PAPER_SUMMARY_KEYS:
                continue
            eco = []
            for target, g in pick.items():
                r = rows_by_group.get((key, g, target))
                if r is None:
                    continue
                rec = {"model": key, "arch": res["arch"], "group": res["group"],
                       "domain": "ecosense", "target": target}
                rec.update(SR._harmonise(r))
                eco.append(rec)
            if not eco:
                continue
            models.append(res)
            rows += res["syn_rows"] + eco
        SR.write_long_csv(rows, d / "results_long.csv")
        SR.write_wide_csv(rows, models, d / "results_wide.csv")


def factor_sweep(pairs_gap: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    curve, summ = [], []
    for g in GROUPS:
        ph = pairs_gap[(g, "HDHP")]
        ok = ph[["pai_eff", "HDHP_sub"]].notna().all(axis=1)
        x, y = ph.loc[ok, "pai_eff"].to_numpy(), ph.loc[ok, "HDHP_sub"].to_numpy()
        fit0 = _metrics(PLOT_GAP_FACTOR * x, y)["fit_r2"]
        for f in FACTORS:
            mt = _metrics(f * x, y)
            if abs(mt["fit_r2"] - fit0) > 1e-9:
                raise SystemExit("R2(fit) changed with the factor: check pai_eff")
            curve.append({"trap_group": g, "factor": f, "r2": mt["r2"], "mae": mt["mae"],
                          "bias": mt["bias"], "fit_r2": mt["fit_r2"]})
        c = pd.DataFrame([r for r in curve if r["trap_group"] == g])
        best = c.loc[c["r2"].idxmax()]
        now = _metrics(PLOT_GAP_FACTOR * x, y)
        f_ls = float(np.sum(x * y) / np.sum(x * x))      # least squares through the origin
        summ.append({"trap_group": g, "n": int(ok.sum()), "factor_adopted": PLOT_GAP_FACTOR,
                     "r2_adopted": now["r2"], "mae_adopted": now["mae"],
                     "bias_adopted": now["bias"], "factor_best": float(best["factor"]),
                     "r2_best": float(best["r2"]), "mae_best": float(best["mae"]),
                     "bias_best": float(best["bias"]), "factor_least_squares": f_ls,
                     "fit_r2": now["fit_r2"],
                     "omega_at_alpha_0.35": 0.65 / float(best["factor"]),
                     "alpha_at_omega_0.85": 1 - 0.85 * float(best["factor"])})
    return pd.DataFrame(curve), pd.DataFrame(summ)


def _f(x, d):
    return "--" if x is None or not np.isfinite(x) else (f"${x:.{d}f}$" if x < 0 else f"{x:.{d}f}")


def tex_factor_table(s: pd.DataFrame, fmlp: dict) -> str:
    rows = []
    for g in GROUPS:
        r = s.set_index("trap_group").loc[g]
        rows.append(f"{GROUP_LABEL[g]} & {int(r['n'])} & {r['factor_adopted']:.3f} & "
                    f"{_f(r['r2_adopted'], 3)} & {_f(r['bias_adopted'], 2)} & "
                    f"{r['factor_best']:.3f} & {_f(r['r2_best'], 3)} & {_f(r['bias_best'], 2)} & "
                    f"{_f(fmlp[g], 3)} \\\\")
    return "\n".join([
        r"\begin{table}[htbp]", r"\centering", r"\small",
        r"\caption{Uncalibrated gap-fraction baseline against HDHP-LAI for the adopted "
        r"correction factor $(1-\alpha)/\Omega$ and for the factor that maximizes "
        r"$R^2_{1:1}$ within each group of positions, searched from $0.300$ to $2.000$ in steps "
        r"of $0.005$. The best factor is fitted to the reference, so it is not available "
        r"before the evaluation. Bias is mean(prediction $-$ reference) in LAI units. The "
        r"calibrated $R^2_\text{fit}$ does not depend on the factor. The last column gives "
        r"the uncalibrated Feature-MLP for comparison.}",
        r"\label{tab:gapfactor}",
        r"% source: runs/summary/exp14_17/trap_groups/table_gap_fraction_factor.csv, "
        r"from scripts/make_table_trap_groups.py",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
        r"\begin{tabular}{lrccccccc}", r"\toprule",
        r" & & \multicolumn{3}{c}{Adopted ($\Omega=0.85$, $\alpha=0.35$)} & "
        r"\multicolumn{3}{c}{Best for the group} & Feature-MLP \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-9}",
        r"Positions & $n$ & $(1-\alpha)/\Omega$ & $R^2_{1:1}$ & Bias & "
        r"$(1-\alpha)/\Omega$ & $R^2_{1:1}$ & Bias & $R^2_{1:1}$ \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""])


def tex_leafoff_table(seasons: pd.DataFrame, st: dict) -> str:
    rows = []
    for _, r in seasons.iterrows():
        if r["carried_from"]:
            continue
        rows.append(f"HDHP, {r['season']} & {int(r['n_traps'])} & {r['mean']:.2f} & "
                    f"{r['sd']:.2f} & {r['min']:.2f}--{r['max']:.2f} & "
                    f"{r['leaf_on_max_mean']:.2f} & {r['leaf_on_max_min']:.2f}--"
                    f"{r['leaf_on_max_max']:.2f} & {100 * r['ratio_mean']:.0f} "
                    f"({100 * r['ratio_min']:.0f}--{100 * r['ratio_max']:.0f}) \\\\")
    rows.append(f"DHP, {st['reference_date']} & {st['n']} & {st['mean']:.2f} & {st['sd']:.2f} & "
                f"{st['min']:.2f}--{st['max']:.2f} & & & \\\\")
    return "\n".join([
        r"\begin{table}[htbp]", r"\centering", r"\small",
        r"\caption{Leaf-off minimum of the plant area index at the $15$ deciduous "
        r"positions per season, against the leaf-on maximum of the same season. The mean "
        r"minimum of a season is the woody offset subtracted from the plant area of the nine "
        r"mixed/coniferous positions; the 2026 season, which has not reached leaf-off, reuses "
        r"the 2025/26 value. The leaf-on maximum is the seasonal maximum of HDHP-LAI plus the "
        r"position's own minimum, so both are plant area of the evaluated series. The 2024/25 "
        r"series starts on 2024-09-20, after the seasonal peak, so its maxima understate the "
        r"peak. The short-term DHP-LAI is corrected with the value on its reference date "
        r"instead. Values in PAI units; the offset share is the minimum as a percentage of "
        r"the maximum of the same position.}",
        r"\label{tab:leafoff}",
        r"% source: runs/summary/exp14_17/trap_groups/table_leafoff_offsets.csv, "
        r"from scripts/make_table_trap_groups.py",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
        r"\begin{tabular}{lrcccccc}", r"\toprule",
        r" & & \multicolumn{3}{c}{Leaf-off minimum} & \multicolumn{2}{c}{Leaf-on maximum} & "
        r"Offset share (\%) \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-8}",
        r"Series, season & Positions & Mean & SD & Range & Mean & Range & Mean (range) \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""])


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred-root", default=str(DEFAULT_PRED),
                    help="finished predictions of the 9 mixed/coniferous traps per method")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--pld-dir", default=None,
                    help="DIR/<key>.csv (lt, date, model_LAI, n_samples) of every learned "
                         "model over all 24 traps, used instead of the paper bundles and "
                         "--pred-root; the gap-fraction baseline is read as without it")
    ap.add_argument("--allow-missing", action="store_true",
                    help="with --pld-dir: skip learned models without DIR/<key>.csv (tests)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    out, pred_root = Path(args.out), Path(args.pred_root)
    pld_dir = Path(args.pld_dir) if args.pld_dir else None
    methods, missing = list(METHODS), []
    if pld_dir is not None:
        if not pld_dir.is_dir():
            raise SystemExit(f"--pld-dir {pld_dir} is not a directory")
        if out.resolve() == DEFAULT_OUT.resolve():
            raise SystemExit(f"--pld-dir needs its own --out; refusing to overwrite {DEFAULT_OUT}")
        missing = [m.key for m in METHODS
                   if m.kind != "plot_gap" and not (pld_dir / f"{m.key}.csv").is_file()]
        if missing and not args.allow_missing:
            raise SystemExit(f"--pld-dir {pld_dir} has no <key>.csv for {len(missing)} learned "
                             f"model(s): {', '.join(missing)} (--allow-missing skips them)")
        if missing:
            print(f"--allow-missing: skipping {', '.join(missing)}")
        methods = [m for m in METHODS if m.key not in missing]
    # learned models whose predictions come from --pld-dir (none without it)
    pld_keys = {m.key for m in methods if m.kind != "plot_gap"} if pld_dir is not None else set()

    cfg = load_config(str(ECOSENSE_CFG))
    groups = trap_groups(cfg)
    ex = _resolve_exclude_dates(cfg["eval"].get("exclude_dates"))
    lt = _lt(cfg)
    minima, _ = deciduous_minima(cfg, groups["deciduous"], ex["HDHP"])
    probe = load_harmonized_dhp(
        lt["csv"], litter_traps=groups["deciduous"], period_splits=lt.get("period_splits"),
        exclude_dates=ex["HDHP"], id_col=str(lt.get("id_col", "ID")),
        series_end=_as_date_str(lt.get("series_end")), incomplete_period_baseline="own",
        woody_subtract=False)
    seasons = season_table(minima, probe)
    hdhp = hdhp_reference(cfg, groups, ex["HDHP"], seasons)
    st, st_info = shortterm_reference(cfg, groups, ex)
    traps = describe_traps(hdhp, groups)
    checks = evidence(cfg, groups, ex["HDHP"], minima)
    refs = {"hdhp": hdhp, "dhp": st}

    SR.ECO_GLOB = ECO_SUBDIR
    results, rows_by_group, all_pairs, resolved, verification, preds = [], {}, {}, {}, {}, {}
    for m in methods:
        pld = load_predictions(m, groups, pred_root, pld_dir)
        if m.key in pld_keys and not pld[["lt", "date"]].equals(preds["plot_gap"][["lt", "date"]]):
            raise SystemExit(f"{m.key}: {pld_dir / f'{m.key}.csv'} does not hold the gap-fraction "
                             f"baseline's {len(preds['plot_gap'])} (trap, date) pairs")
        preds[m.key] = pld
        rows, pairs = score_method(m, pld, groups, refs, cfg)
        results += rows
        all_pairs[m.key] = pairs
        for r in rows:
            if r["woody_variant"] == "mean (primary)":
                rows_by_group[(m.key, r["trap_group"], r["target"])] = r
        res = SR.resolve_model("plot_gap" if m.kind == "plot_gap" else m.key, m.prefix)
        if res is None:
            raise SystemExit(f"summarize_results cannot resolve {m.key}")
        res["syn_rows"] = [r for r in SR.collect_rows(res) if r["domain"] == "synthetic"]
        resolved[m.key] = res
        verification[m.key] = verify(m, rows)
    bad = {k: {t: v for t, v in rep.items() if v["mismatches"]} for k, rep in verification.items()}
    # With --pld-dir the learned models are recorded (verification.json), not gated.
    bad = {k: v for k, v in bad.items() if v and k not in pld_keys}
    if bad:
        print(json.dumps(bad, indent=2))
        raise SystemExit("the deciduous group does NOT reproduce the paper bundles; nothing written")

    out.mkdir(parents=True, exist_ok=True)
    (out / "reference").mkdir(exist_ok=True)
    (out / "predictions_per_lt_date").mkdir(exist_ok=True)
    minima.to_csv(out / "reference" / "woody_offsets_per_trap.csv", index=False,
                  float_format="%.6f")
    seasons.to_csv(out / "reference" / "woody_offsets_per_season.csv", index=False,
                   float_format="%.6f")
    hdhp.to_csv(out / "reference" / "reference_hdhp_long.csv", index=False, float_format="%.9g")
    st.to_csv(out / "reference" / "reference_dhp_shortterm.csv", index=False, float_format="%.9g")
    traps.to_csv(out / "reference" / "trap_groups.csv", index=False, float_format="%.4f")
    for key, pld in preds.items():
        pld.to_csv(out / "predictions_per_lt_date" / f"{key}.csv", index=False,
                   float_format="%.7g")
    # Beam geometry of the gap-fraction baseline over all 24 cylinders and 38 flights.
    geo_cols = ["lt", "date", "scan_zenith_deg", "k"]
    geo = pd.concat([pd.read_csv(PLOT_GAP_BUNDLE / "predictions_per_lt_date.csv")[geo_cols],
                     pd.read_csv(pred_root / "plot_gap" / "predictions_per_lt_date.csv")[geo_cols]],
                    ignore_index=True).sort_values(["lt", "date"])
    geo.to_csv(out / "plot_gap_geometry.csv", index=False, float_format="%.6f")
    geo_summary = {"n_plots": int(len(geo)), "n_traps": int(geo["lt"].nunique()),
                   "theta_min": float(geo["scan_zenith_deg"].min()),
                   "theta_max": float(geo["scan_zenith_deg"].max()),
                   "theta_mean": float(geo["scan_zenith_deg"].mean()),
                   "k_min": float(geo["k"].min()), "k_max": float(geo["k"].max()),
                   "k_mean": float(geo["k"].mean())}
    (out / "plot_gap_geometry_summary.json").write_text(json.dumps(geo_summary, indent=2))
    res_df = pd.DataFrame(results)
    res_df.to_csv(out / "results_groups_long.csv", index=False, float_format="%.6g")
    write_results(rows_by_group, resolved, out)
    for key, pairs in all_pairs.items():
        for (g, target), frame in pairs.items():
            d = out / g / "pairs"
            d.mkdir(parents=True, exist_ok=True)
            col = TARGETS[target][0]
            keep = ["lt", "date", "trap_group", "model_LAI", col] + \
                (["pai_eff"] if "pai_eff" in frame else [])
            frame[keep].dropna(subset=[col]).to_csv(d / f"{key}_{target}.csv", index=False,
                                                    float_format="%.7g")

    curve, summ = factor_sweep(all_pairs["plot_gap"])
    curve.to_csv(out / "gap_fraction_factor_curve.csv", index=False, float_format="%.6g")
    summ.to_csv(out / "table_gap_fraction_factor.csv", index=False, float_format="%.6g")
    fmlp = {g: (rows_by_group.get(("exp16d", g, "HDHP")) or {}).get("r2") for g in GROUPS}
    (out / "table_gap_fraction_factor.tex").write_text(tex_factor_table(summ, fmlp))
    # Offsets above are unchanged; only the leaf-on columns of the table are rebuilt from
    # the evaluated series, and the short-term DHP-LAI offset joins the CSV it is cited from.
    seasons = season_table(leaf_on_from_evaluated(minima, hdhp), probe)
    pd.concat([seasons, pd.DataFrame([shortterm_row(st_info)])], ignore_index=True) \
        .to_csv(out / "table_leafoff_offsets.csv", index=False, float_format="%.6f")
    (out / "table_leafoff_offsets.tex").write_text(tex_leafoff_table(seasons, st_info))

    pt = []
    for key, pairs in all_pairs.items():
        ph = pairs[("all", "HDHP")]
        ok = ph[["model_LAI", "HDHP_sub"]].notna().all(axis=1)
        for trap, s in ph[ok].groupby("lt"):
            e = s["model_LAI"] - s["HDHP_sub"]
            pt.append({"model": key, "lt": trap, "n": len(s), "mean_hdhp": s["HDHP_sub"].mean(),
                       "mean_pred": s["model_LAI"].mean(), "bias": e.mean(),
                       "mae": e.abs().mean()})
    pd.DataFrame(pt).merge(traps[["lt", "group", "canopy", "evergreen_share"]], on="lt") \
        .to_csv(out / "per_trap_hdhp.csv", index=False, float_format="%.6g")

    paper = pd.read_csv(PAPER_SUMMARY_DIR / "results_long.csv")
    if pld_dir is not None:      # models skipped by --allow-missing are not compared
        paper = paper[paper["model"].isin(list(resolved))]
    mine = pd.read_csv(out / "deciduous" / "results_long.csv")
    j = paper.merge(mine, on=["model", "domain", "target"], suffixes=("_p", "_m"))
    num = ["R2_1to1", "R2_fit", "MAE", "RMSE", "slope", "bias", "pearson", "n"]
    rel = pd.concat({c: (j[f"{c}_p"] - j[f"{c}_m"]).abs()
                     / j[f"{c}_p"].abs().clip(lower=1.0) for c in num}, axis=1).max(axis=1)
    # With --pld-dir the learned models' ECOSENSE rows are recorded, not gated.
    free = j["model"].isin(pld_keys) & (j["domain"] == "ecosense")
    dev = float(rel[~free].max())
    if len(j) != len(paper) or dev > TOL:
        raise SystemExit(f"deciduous results_long differs from the paper's ({len(j)}/{len(paper)} "
                         f"rows, max relative deviation {dev:.2e})")
    verification["_paper_results_long"] = {"rows": int((~free).sum()), "max_rel_dev": dev}
    verification["_reference_evidence"] = checks
    verification["_shortterm_offset"] = st_info
    if pld_dir is not None:
        verification["_pld_dir"] = {
            "dir": str(pld_dir.absolute()),
            "models": [m.key for m in methods if m.key in pld_keys],
            "skipped_missing": missing,
            "not_gated": "the learned models' deciduous scores against their paper bundles "
                         "(their entries above) and their ECOSENSE rows of the paper's "
                         "results_long (below); _paper_results_long holds the gated rows "
                         "(gap fraction, synthetic)",
            "learned_ecosense_rows": int(free.sum()),
            "learned_ecosense_max_rel_dev": float(rel[free].max()) if free.any() else None}
    (out / "verification.json").write_text(json.dumps(verification, indent=2, default=str))

    print("woody offset per season (15 deciduous traps):")
    print(seasons[["season", "n_traps", "mean", "sd", "min", "max", "leaf_on_max_mean",
                   "ratio_mean", "ratio_min", "ratio_max", "carried_from"]].round(3)
          .to_string(index=False))
    print("\ngap-fraction factor:")
    print(summ[["trap_group", "n", "r2_adopted", "bias_adopted", "factor_best", "r2_best",
                "bias_best", "factor_least_squares"]].round(4).to_string(index=False))
    if pld_dir is not None:
        print(f"\n--pld-dir {pld_dir}: deciduous group against the paper bundles, max relative "
              f"deviation per reference (recorded in verification.json, not gated):")
        for k in verification["_pld_dir"]["models"]:
            print(f"  {k:8s} " + "  ".join(f"{t} {v['max_rel_dev']:.1e} ({len(v['mismatches'])} "
                                          f"metrics > {TOL:.0e})"
                                          for t, v in verification[k].items()))
        gap = max(v["max_rel_dev"] for v in verification["plot_gap"].values())
        print(f"gap-fraction baseline reproduces its bundle (max rel. dev. {gap:.1e}) and the "
              f"paper's results_long outside the learned ECOSENSE rows ({int((~free).sum())} "
              f"rows, {dev:.1e}); wrote {out}")
        return 0
    worst = max(v["max_rel_dev"] for k, rep in verification.items() if not k.startswith("_")
                for v in rep.values())
    print(f"\ndeciduous group reproduces all {len(METHODS)} bundles (max rel. dev. {worst:.1e}) "
          f"and the paper's results_long ({len(j)} rows, {dev:.1e}); wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
