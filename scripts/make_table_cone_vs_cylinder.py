#!/usr/bin/env python
"""ECOSENSE transfer with the learned models in the DHP view cone vs the 10.9 m cylinder.

Stage E of scripts/run_ecosense_cone_experiment.sh. The paper scores every learned
model as the mean column total of the 109 prediction columns of the 10.9 m canopy
cylinder around a litter trap (runs/summary/exp14_17/trap_groups/). HDHP-LAI comes
from hemispherical photos evaluated within a 20 deg view zenith angle. The cone
variant (runs/summary/exp14_17/trap_groups_cone/, written by stages 1-3) evaluates
the learned models inside that cone instead: for every 2 m layer above the camera,
the mean partial LAI of the height bins inside the cone, summed over the layers.
The gap-fraction baseline has no vertical profile and keeps its cylinder value in
both variants; this script checks that its scores are identical before saying so.

This generator puts the two variants side by side so that one of them can be
chosen for the main text and the other moved to the appendix. It reads only the
scored outputs of scripts/make_table_trap_groups.py and the verification records of
stages 1-2, and changes nothing there.

Every reference is compared on the paper's basis (make_table_trap_groups.PAPER_BASIS):
HDHP-LAI (main text) and DHP-LAI on all 24 litter traps and per litter-trap group (all,
deciduous, mixed/coniferous), LT-LAI on the 15 deciduous litter traps only.

Inputs
------
    <cylinder>/results_groups_long.csv           every score per model, litter-trap
                                                 group and target; the rows with
                                                 woody_variant 'mean (primary)' are used
    <cylinder>/predictions_per_lt_date/<key>.csv one LAI per (trap, date), time series
    <cylinder>/all/pairs/plot_gap_HDHP.csv       HDHP-LAI at the flight dates
    <cylinder>/reference/trap_groups.csv         canopy class per trap
    <cylinder>/all/results_long.csv              model group (bar color)
    <cone>/results_groups_long.csv, <cone>/predictions_per_lt_date/<key>.csv
    <sensitivity-root>/<variant>/results_groups_long.csv   optional, one folder per
                                                 cone geometry (e.g. cone25_cam1.0), or
                                                 the main cone scored with the Random
                                                 Forest's other profile mode
                                                 (cone20_cam1.0_rfraw, cone20_cam1.0_rfscaled)
    reproduction check (a missing file, e.g. in an identity test root, is reported as
    'not available' and never fails the script):
    <profiles-root>/<key>/verify.json            Stage A (run_ecosense_profile_inference.py),
                                                 per pass (deciduous, mixed_conifer): the
                                                 re-run per-sample totals vs the paper's
    <profiles-root>/<key>/provenance.json        Stage A: the device
    <cone>/cone_predictions/identity_check.csv   Stage B (make_ecosense_cone_predictions.py):
                                                 the recomputed cylinder vs the paper's
                                                 series per (trap, date)

Outputs (--out, default <cone>/comparison/)
-------------------------------------------
    cone_vs_cylinder_long.csv          every model x target x trap group x metric:
                                       cylinder, cone, delta (= cone - cylinder), and
                                       which variant is better for the skill metrics
                                       ('equal' when |delta| <= REL_TOL x max(1, |cylinder|),
                                       REL_TOL = 1e-5, the precision of the scores)
    table_cone_vs_cylinder_hdhp.{tex,csv}  the five main methods against HDHP-LAI per
                                       litter-trap group: R2(1:1), R2(fit), MAE, MAE_fit,
                                       cylinder vs cone
    fig_cone_vs_cylinder_hdhp.{pdf,png}    the same as 2 x 2 bar panels
    table_cone_vs_cylinder_dhp.{tex,csv}, fig_cone_vs_cylinder_dhp.{pdf,png}
                                       the same against DHP-LAI (all, deciduous,
                                       mixed/coniferous)
    table_cone_vs_cylinder_lt.{tex,csv}, fig_cone_vs_cylinder_lt.{pdf,png}
                                       the same against LT-LAI (deciduous only; the
                                       absent groups are left out)
    fig_timeseries_cone_vs_cylinder_<trap>.{pdf,png}  the paper's time-series layout
                                       with a cylinder and a cone line per learned
                                       model, each calibrated with its own variant's
                                       pooled 24-trap calibration
    reproduction_check.{csv,md}        per learned model: Stage A per pass (samples,
                                       sample ids equal, max abs and rel deviation of the
                                       per-sample totals, max deviation of the trap-date
                                       means) and the device; Stage B (max |recomputed
                                       cylinder - paper's series|, trap-dates compared and
                                       unmatched); a flag: OK, CHECK or not available
    ranking_changes.md                 the reproduction check's summary first; then the
                                       rankings of the five main methods by R2(1:1)
                                       and R2(fit) per reference and trap group in both
                                       variants, every change, and the sensitivity
                                       summary when sensitivity folders exist
    sensitivity_summary.csv            R2(1:1), R2(fit), MAE, MAE_fit per variant,
                                       reference (HDHP, DHP, LT on the paper's basis) and
                                       trap group (only with sensitivity folders);
                                       rf_profile is raw/scaled for a Random Forest
                                       profile folder, empty for the others

Run with the project env (defaults shown):
    python scripts/make_table_cone_vs_cylinder.py \\
        --cylinder runs/summary/exp14_17/trap_groups \\
        --cone runs/summary/exp14_17/trap_groups_cone \\
        --sensitivity-root runs/summary/exp14_17/trap_groups_cone/sensitivity \\
        --profiles-root runs/ecosense_profiles \\
        --out runs/summary/exp14_17/trap_groups_cone/comparison
2026-12-14: floats are written [htbp] instead of [H] (no part-empty pages; placeins keeps every float in its section).
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import make_table_trap_groups as tg        # noqa: E402  (method registry, DEFAULT_OUT)
import plot_paper_figures as ppf           # noqa: E402  (palette, labels, fonts, _save)
import plot_transfer_r2_fullrange as tr2   # noqa: E402  (fit_column)

import matplotlib.dates as mdates          # noqa: E402  (after ppf pins the Agg backend)
import matplotlib.pyplot as plt            # noqa: E402
from matplotlib.legend_handler import HandlerTuple   # noqa: E402
from matplotlib.patches import Patch       # noqa: E402

CYLINDER_DIR = tg.DEFAULT_OUT                          # runs/summary/exp14_17/trap_groups
CONE_DIR = tg.DEFAULT_OUT.parent / "trap_groups_cone"
MAIN_TEXT = ["plot_gap", "exp16b", "exp16d", "exp16", "exp16c"]
TS_TRAPS = ["LT11", "LT12", "LT32", "LT42"]
PRIMARY = "mean (primary)"
GROUPS = ("all", "deciduous", "mixed_conifer")
GROUP_TEXT = {"all": "all 24 reference positions", "deciduous": "15 deciduous positions",
              "mixed_conifer": "9 mixed/coniferous positions"}
GROUP_TEX = {"all": r"all $24$ reference positions", "deciduous": r"$15$ deciduous positions",
             "mixed_conifer": r"$9$ mixed/coniferous positions"}
TARGET_ORDER = ("HDHP", "DHP", "LT")
TARGET_NAME = {"HDHP": "HDHP-LAI", "DHP": "DHP-LAI", "LT": "LT-LAI"}
# results_groups_long.csv column -> the paper's metric name (CSV names of results_long).
METRICS = {"n": "n", "r2": "R2_1to1", "fit_r2": "R2_fit", "mae": "MAE", "mae_fit": "MAE_fit",
           "rmse": "RMSE", "rmse_fit": "RMSE_fit", "fit_slope": "slope",
           "fit_intercept": "intercept", "bias": "bias", "pearson_r": "pearson_r",
           "cal_slope": "cal_slope", "cal_intercept": "cal_intercept"}
# Skill metrics with a direction: True = higher is better.
HIGHER_BETTER = {"R2_1to1": True, "R2_fit": True, "pearson_r": True, "MAE": False,
                 "MAE_fit": False, "RMSE": False, "RMSE_fit": False}
RANK_METRICS = [("R2_1to1", "R²(1:1), uncalibrated"), ("R2_fit", "R²(fit), calibrated")]
# The scores are written with 6 significant digits, so two variants that are equal in
# substance can differ in the last printed digit if a sum is taken in another order.
REL_TOL = 1e-5
# The paper's basis per reference (make_table_trap_groups.PAPER_BASIS: HDHP-LAI and
# DHP-LAI on all 24 traps, LT-LAI on the 15 deciduous ones): the groups compared.
REF_GROUPS = {t: GROUPS if tg.PAPER_BASIS[t] == "all" else (tg.PAPER_BASIS[t],)
              for t in TARGET_ORDER}

# Reproduction check. Stage A (scripts/run_ecosense_profile_inference.py) writes
# <profiles-root>/<key>/verify.json per pass, Stage B (scripts/make_ecosense_cone_
# predictions.py) <cone>/cone_predictions/identity_check.csv.
PROFILES_DIR = REPO / "runs" / "ecosense_profiles"
PASSES = ("deciduous", "mixed_conifer")      # Stage A's passes: 15 and 9 litter traps
LEARNED = [m.key for m in tg.METHODS if m.kind in ("ckpt", "rf")]
IDENTITY_TOL = 0.01      # LAI; Stage B's WARN_DEV for the recomputed cylinder
IDENTITY_COLS = ("model", "n_trap_dates_compared", "max_abs_dev", "n_only_recomputed",
                 "n_only_stored")
NA = "not available"
CHECK_MEANING = (
    "CHECK means that the model's re-run profiles do not reproduce the predictions the "
    "paper scored (other samples, unmatched trap-dates, or a recomputed cylinder more "
    f"than {IDENTITY_TOL:g} LAI from the paper's series), so its cylinder-to-cone "
    "differences may partly come from the re-run rather than from the view cone; read "
    "its cone scores only after that deviation is explained.")
# Sensitivity folders that score a cone with the Random Forest's other profile mode
# (make_ecosense_cone_predictions.py --rf-profile), e.g. cone20_cam1.0_rfraw.
RF_PROFILE_TEXT = {"raw": "Random Forest raw profile", "scaled": "Random Forest scaled profile"}
RF_PROFILE_NOTE = {"raw": "the profile forest as predicted",
                   "scaled": "each column's profile scaled to the total forest's prediction"}
SENS_COLS = ["variant", "half_angle_deg", "camera_m", "rf_profile", "main", "reference",
             "model", "label", "trap_group", "n", "R2_1to1", "R2_fit", "MAE", "MAE_fit"]

# Figure: the layout of scripts/plot_transfer_bars_groups.py (fig:transfer), with a
# cylinder and a cone bar side by side for every trap group.
TRAP_GROUPS = [("all", "All", ""), ("deciduous", "Deciduous", "///"),
               ("mixed_conifer", "Mixed/coniferous", "xxx")]
PANELS = [[("R2_1to1", "R²(1:1), uncalibrated"), ("R2_fit", "R²(fit), calibrated")],
          [("MAE", "MAE, uncalibrated"), ("MAE_fit", "MAE, calibrated")]]
ROW_LABELS = ["R²", "MAE [LAI]"]
BAR_W = 0.13          # one bar; a cylinder-cone pair is 2 * BAR_W wide
PAIR_GAP = 0.025      # between the pairs of one method
# The cone bars repeat the model-group hue one step darker (about 25 L* below the
# paper's tint), so the hue keeps the model group and the lightness the variant.
CONE_COLORS = {"gap-fraction baseline": "#a61c00", "raw-point encoder": "#3d85c6",
               "hand-crafted features": "#5e9a46", "fusion": "#8e7cc3"}
FALLBACK_GROUP = {"plot_gap": "gap-fraction baseline", "exp16b": "hand-crafted features",
                  "exp16d": "hand-crafted features", "exp16": "raw-point encoder",
                  "exp16c": "raw-point encoder", "exp16a": "raw-point encoder",
                  "exp16e": "fusion", "exp16f": "fusion", "exp16g": "fusion"}
FS_PAIR = ppf.FS_VALUE    # the "cylinder→cone" label above each pair
# --fig-groups basis (default): one litter-trap group per reference, the paper's basis
# (HDHP-LAI and DHP-LAI all 24 traps, LT-LAI the 15 deciduous ones); each bar carries
# its own value and the variants are keyed as light and dark gray. --fig-groups all3:
# every group of the basis, hatched, with "cylinder→cone" labels per pair.
BASIS_BAR_W = 0.32
VARIANT_GREY = {"cylinder": "#d9d9d9", "cone": "#7a7a7a"}


# --------------------------------------------------------------------------- #
# data                                                                        #
# --------------------------------------------------------------------------- #
def label(key: str) -> str:
    m = tg.METHOD.get(key)
    return m.label if m else ppf.MODEL_LABEL.get(key, key)


def parse_variant(name: str) -> tuple[float, float] | None:
    """'cone20_cam1.0' -> (20.0, 1.0); None for any other name."""
    hit = re.fullmatch(r"cone(\d+(?:\.\d+)?)_cam(\d+(?:\.\d+)?)", name)
    return (float(hit.group(1)), float(hit.group(2))) if hit else None


def parse_rf_variant(name: str) -> tuple[float, float, str] | None:
    """'cone20_cam1.0_rfraw' -> (20.0, 1.0, 'raw'): a cone scored with the Random Forest's
    other profile mode; None for any other name."""
    hit = re.fullmatch(r"(cone\d+(?:\.\d+)?_cam\d+(?:\.\d+)?)_rf(raw|scaled)", name)
    return (*parse_variant(hit.group(1)), hit.group(2)) if hit else None


def cone_geometry(name: str) -> tuple[float, float] | None:
    """(half-angle, camera height) of either kind of cone folder."""
    p, r = parse_variant(name), parse_rf_variant(name)
    return p if p else (r[:2] if r else None)


def variant_text(name: str, short: bool = False) -> str:
    p = parse_variant(name)
    if p is None:
        r = parse_rf_variant(name)
        if r is None:
            return name
        a, h, mode = r
        return (f"{a:g}°{'' if short else ' view cone'}, camera {h:.1f} m, "
                f"{RF_PROFILE_TEXT[mode]}")
    a, h = p
    return f"{a:g}°, {h:.1f} m" if short else f"{a:g}° view cone, camera {h:.1f} m"


def variant_order(name: str) -> tuple:
    """The cylinder, the cone geometries by half-angle and camera height, then the
    Random Forest profile folders, then any other folder."""
    p, r = parse_variant(name), parse_rf_variant(name)
    if name == "cylinder":
        return (-1, 0.0, 0.0, "", name)
    if p:
        return (0, p[0], p[1], "", name)
    if r:
        return (1, r[0], r[1], r[2], name)
    return (2, 0.0, 0.0, "", name)


def load_scores(d: Path) -> pd.DataFrame:
    f = d / "results_groups_long.csv"
    if not f.is_file():
        raise SystemExit(f"no scores in {d}: {f.name} is missing (run stage 3 first)")
    g = pd.read_csv(f)
    g = g[g["woody_variant"] == PRIMARY]
    missing = [c for c in ("model", "trap_group", "target", *METRICS) if c not in g]
    if missing:
        raise SystemExit(f"{f}: missing columns {missing}")
    g = g[["model", "trap_group", "target", *METRICS]].rename(columns=METRICS)
    dup = g.duplicated(["model", "trap_group", "target"])
    if dup.any():
        raise SystemExit(f"{f}: duplicate rows {g[dup].head().to_dict('records')}")
    return g.reset_index(drop=True)


def compare(cyl: pd.DataFrame, cone: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Every model x trap group x target x metric with cylinder, cone and delta."""
    keys = ["model", "trap_group", "target"]
    j = cyl.merge(cone, on=keys, how="outer", suffixes=("_cyl", "_cone"), indicator=True)
    info = {"only_cylinder": sorted(set(j.loc[j["_merge"] == "left_only", "model"])),
            "only_cone": sorted(set(j.loc[j["_merge"] == "right_only", "model"]))}
    j = j[j["_merge"] == "both"]
    order = {k: i for i, k in enumerate(m.key for m in tg.METHODS)}
    rows = []
    for _, r in j.iterrows():
        for name in METRICS.values():
            a, b = float(r[f"{name}_cyl"]), float(r[f"{name}_cone"])
            better = ""
            if name in HIGHER_BETTER and np.isfinite(a) and np.isfinite(b):
                # Within the precision of the scores (REL_TOL) the two are equal.
                if abs(b - a) <= REL_TOL * max(1.0, abs(a)):
                    better = "equal"
                else:
                    better = "cone" if (b > a) == HIGHER_BETTER[name] else "cylinder"
            elif name in HIGHER_BETTER and a == b:
                better = "equal"
            rows.append({"model": r["model"], "label": label(r["model"]),
                         "tier": getattr(tg.METHOD.get(r["model"]), "tier", np.nan),
                         "trap_group": r["trap_group"], "target": r["target"], "metric": name,
                         "cylinder": a, "cone": b, "delta": b - a, "better": better})
    out = pd.DataFrame(rows)
    out["_m"] = out["model"].map(order).fillna(len(order))
    out["_g"] = out["trap_group"].map({g: i for i, g in enumerate(GROUPS)})
    out["_t"] = out["target"].map({t: i for i, t in enumerate(TARGET_ORDER)})
    out["_k"] = out["metric"].map({k: i for i, k in enumerate(METRICS.values())})
    out = out.sort_values(["_m", "_t", "_g", "_k"]).drop(columns=["_m", "_g", "_t", "_k"])
    return out.reset_index(drop=True), info


def check_gap_identical(long: pd.DataFrame) -> float:
    """The gap fraction is not re-evaluated: its scores must agree in both variants."""
    g = long[long["model"] == "plot_gap"]
    if g.empty:
        raise SystemExit("the gap-fraction baseline is missing from one of the variants")
    dev = (g["delta"].abs() / g["cylinder"].abs().clip(lower=1.0)).max()
    if dev > REL_TOL:
        bad = g.loc[(g["delta"].abs() / g["cylinder"].abs().clip(lower=1.0)) > REL_TOL]
        raise SystemExit("the gap-fraction baseline differs between the variants, so the two "
                         "were not scored alike:\n" + bad.head(12).to_string(index=False))
    return float(dev)


def check_n(long: pd.DataFrame) -> None:
    n = long[long["metric"] == "n"]
    bad = n[n["cylinder"] != n["cone"]]
    if len(bad):
        raise SystemExit("sample counts differ between the variants:\n"
                         + bad.head(12).to_string(index=False))


def model_groups(cyl_dir: Path, keys) -> dict:
    """Model group (bar color) per key, as plot_transfer_bars_groups.py reads it."""
    f = cyl_dir / "all" / "results_long.csv"
    out = {}
    if f.is_file():
        long = pd.read_csv(f)
        long = long[long["domain"] == "ecosense"]
        out = long.drop_duplicates("model").set_index("model")["group"] \
            .replace(ppf.GROUP_REMAP).to_dict()
    groups = {}
    for k in keys:
        g = out.get(k, FALLBACK_GROUP.get(k))
        if g not in ppf.GROUP_COLORS:
            raise SystemExit(f"no model group for {k} (read {f})")
        groups[k] = g
    return groups


# --------------------------------------------------------------------------- #
# table                                                                       #
# --------------------------------------------------------------------------- #
def _num(x: float, d: int, bold: bool = False) -> str:
    if x is None or not np.isfinite(x):
        return "--"
    s = f"{x:.{d}f}"
    if x < 0:
        return f"$\\mathbf{{{s}}}$" if bold else f"${s}$"
    return f"\\textbf{{{s}}}" if bold else s


def _basis_tex(target: str, ns: dict[str, int]) -> str:
    """The caption sentence with the basis and n of an appendix reference. The HDHP-LAI
    table is the one already cited; it states n in its rows only and stays as it is."""
    if target == "HDHP" or not ns:
        return ""
    name, shown = TARGET_NAME[target], [g for g in REF_GROUPS[target] if g in ns]
    if len(REF_GROUPS[target]) > 1:
        where = r"all $24$ reference positions and each group of positions"
        n_text = [f"$n{{=}}{ns[g]}$ ({tg.GROUP_LABEL[g].lower()})" for g in shown]
        n_text = ", ".join(n_text[:-1]) + " and " + n_text[-1] if len(n_text) > 1 \
            else n_text[0]
    else:
        where = f"the {GROUP_TEX[shown[0]]} only" + (
            " (needle litter is not converted to leaf area)" if target == "LT" else "")
        n_text = f"$n{{=}}{ns[shown[0]]}$"
    return (rf"As in the paper, {name} is evaluated on {where}: {n_text} pairs of "
            rf"prediction and {name}. ")


def table(long: pd.DataFrame, keys: list[str], target: str, cone_label: str,
          src: dict) -> tuple[pd.DataFrame, str]:
    cols = ["R2_1to1", "R2_fit", "MAE", "MAE_fit"]
    sub = long[(long["target"] == target) & long["model"].isin(keys)]
    rows, tex_rows, n_of = [], [], {}
    for g in REF_GROUPS[target]:
        part = sub[sub["trap_group"] == g]
        if part.empty:
            continue
        ns = part.loc[part["metric"] == "n", "cylinder"].unique()
        if len(ns) != 1:
            raise SystemExit(f"{target}/{g}: the methods do not share one n: {ns}")
        n = int(ns[0])
        n_of[g] = n
        if tex_rows:
            tex_rows.append(r"\addlinespace")
        for i, k in enumerate(keys):
            r = part[part["model"] == k].set_index("metric")
            if r.empty:
                raise SystemExit(f"{label(k)} has no {target} score for the {g} group")
            rec = {"trap_group": g, "n": n, "model": k, "label": label(k)}
            cells = []
            for c in cols:
                a, b = float(r.at[c, "cylinder"]), float(r.at[c, "cone"])
                rec.update({f"{c}_cylinder": a, f"{c}_cone": b, f"{c}_delta": b - a})
                # Bold marks the better variant where the printed values differ.
                fa, fb = f"{a:.3f}", f"{b:.3f}"
                win = None if fa == fb else ("cone" if (b > a) == HIGHER_BETTER[c]
                                             else "cylinder")
                cells += [_num(a, 3, win == "cylinder"), _num(b, 3, win == "cone")]
            rows.append(rec)
            first = (f"{tg.GROUP_LABEL[g]} ($n{{=}}{n}$)" if i == 0 else "")
            tex_rows.append(f"{first} & {label(k)} & " + " & ".join(cells) + r" \\")
    p = cone_geometry(cone_label)
    angle, cam = (f"{p[0]:g}", f"{p[1]:.1f}") if p else ("?", "?")
    basis = _basis_tex(target, n_of)
    fitted_on = "" if target == "HDHP" else f"on {TARGET_NAME[target]} "
    caption = (
        rf"Transfer skill against {TARGET_NAME[target]} with the learned models evaluated "
        r"in the 10.9 m canopy cylinder, as in the main text, and inside the "
        rf"${angle}^\circ$ view cone of the hemispherical photographs, with the camera "
        rf"${cam}$ m above the terrain. {basis}Cylinder: the mean column total of the $109$ "
        r"prediction columns around a reference position. Cone: for every $2$ m layer above the "
        r"camera, the mean partial LAI of the height bins inside the cone, summed over the "
        r"layers. The gap-fraction baseline has no vertical profile and is identical in "
        r"both variants. $R^2_{1:1}$ and MAE are uncalibrated; $R^2_\text{fit}$ and "
        r"$\mathrm{MAE}_\text{fit}$ follow the two-parameter linear calibration, fitted "
        rf"{fitted_on}for each variant and group of positions. MAE in LAI units. Within each "
        r"pair the better value is in bold.")
    tex = "\n".join([
        r"\begin{table}[htbp]", r"\centering", r"\small",
        rf"\caption{{{caption}}}",
        rf"\label{{tab:cone-vs-cylinder-{target.lower()}}}",
        rf"% source: {src['csv']}, from scripts/make_table_cone_vs_cylinder.py "
        rf"(cylinder: {src['cylinder']}; cone: {src['cone']})",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
        r"\begin{tabular}{llcccccccc}", r"\toprule",
        r" & & \multicolumn{2}{c}{$R^2_{1:1}$} & \multicolumn{2}{c}{$R^2_\text{fit}$} & "
        r"\multicolumn{2}{c}{MAE} & \multicolumn{2}{c}{$\mathrm{MAE}_\text{fit}$} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
        r"Positions & Method & Cylinder & Cone & Cylinder & Cone & Cylinder & Cone & "
        r"Cylinder & Cone \\",
        r"\midrule", *tex_rows, r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""])
    return pd.DataFrame(rows), tex


# --------------------------------------------------------------------------- #
# figures                                                                     #
# --------------------------------------------------------------------------- #
def _pair_label(a: float, b: float) -> str:
    return f"{a:.2f}→{b:.2f}"


def bars_basis_panel(ax, long: pd.DataFrame, keys, groups: dict, metric: str, title: str,
                     show_x: bool, group: str) -> None:
    """One litter-trap group: a cylinder and a cone bar per learned model, each labeled
    with its value; the gap-fraction baseline keeps the cylinder and gets one bar."""
    x = np.arange(len(keys))
    for i, k in enumerate(keys):
        r = long[(long["model"] == k) & (long["trap_group"] == group)
                 & (long["metric"] == metric)]
        if r.empty:
            continue
        a, b = float(r["cylinder"].iloc[0]), float(r["cone"].iloc[0])
        grp = groups[k]
        if k == "plot_gap":
            bars = [(x[i], a, ppf.GROUP_COLORS[grp])]
        else:
            bars = [(x[i] - BASIS_BAR_W / 2, a, ppf.GROUP_COLORS[grp]),
                    (x[i] + BASIS_BAR_W / 2, b, CONE_COLORS[grp])]
        for xc, v, color in bars:
            ax.bar(xc, v, width=BASIS_BAR_W, color=color, edgecolor=ppf.EDGE, linewidth=0.6)
            ax.text(xc, v, f" {v:.2f} ", ha="center", va="bottom" if v >= 0 else "top",
                    rotation=90, fontsize=FS_PAIR)
    ax.axhline(0, color="#888888", lw=0.6)
    ax.set_xticks(x)
    if show_x:
        ax.set_xticklabels([ppf.MODEL_LABEL.get(k, label(k)) for k in keys], rotation=45,
                           ha="right", fontsize=ppf.FS_TICK)
    else:
        ax.set_xticklabels([])
    ax.set_xlim(-0.5, len(keys) - 0.5)
    ax.set_title(title, fontsize=ppf.FS_PANEL, fontweight="bold")
    ax.tick_params(axis="y", labelsize=ppf.FS_TICK)
    ax.grid(axis="y", ls=":", alpha=0.4)


def bars_panel(ax, long: pd.DataFrame, keys, groups: dict, metric: str, title: str,
               show_x: bool, trap_groups: list = TRAP_GROUPS) -> None:
    x = np.arange(len(keys))
    pair = 2 * BAR_W
    mid = (len(trap_groups) - 1) / 2          # the pairs of one method sit around its tick
    for j, (g, _, hatch) in enumerate(trap_groups):
        centre = x + (j - mid) * (pair + PAIR_GAP)
        for i, k in enumerate(keys):
            r = long[(long["model"] == k) & (long["trap_group"] == g)
                     & (long["metric"] == metric)]
            if r.empty:
                continue
            a, b = float(r["cylinder"].iloc[0]), float(r["cone"].iloc[0])
            grp = groups[k]
            # Cylinder: the paper's tint, hatched in the paper's edge color.
            ax.bar(centre[i] - BAR_W / 2, a, width=BAR_W, color=ppf.GROUP_COLORS[grp],
                   edgecolor=ppf.EDGE, linewidth=0.6, hatch=hatch)
            # Cone: one step darker. A hatch takes the edge color, so the dark bar is
            # drawn hatched in white without an outline, then outlined on top.
            ax.bar(centre[i] + BAR_W / 2, b, width=BAR_W, color=CONE_COLORS[grp],
                   edgecolor="white", linewidth=0.0, hatch=hatch)
            ax.bar(centre[i] + BAR_W / 2, b, width=BAR_W, fill=False,
                   edgecolor=ppf.EDGE, linewidth=0.6)
            hi, lo = max(a, b, 0.0), min(a, b, 0.0)
            up = hi >= -lo
            ax.text(centre[i], hi if up else lo, f" {_pair_label(a, b)} ", ha="center",
                    va="bottom" if up else "top", rotation=90, fontsize=FS_PAIR)
    ax.axhline(0, color="#888888", lw=0.6)
    ax.set_xticks(x)
    if show_x:
        ax.set_xticklabels([ppf.MODEL_LABEL.get(k, label(k)) for k in keys], rotation=45,
                           ha="right", fontsize=ppf.FS_TICK)
    else:
        ax.set_xticklabels([])
    ax.set_xlim(-0.5, len(keys) - 0.5)
    ax.set_title(title, fontsize=ppf.FS_PANEL, fontweight="bold")
    ax.tick_params(axis="y", labelsize=ppf.FS_TICK)
    ax.grid(axis="y", ls=":", alpha=0.4)


def bars_basis_figure(sub: pd.DataFrame, keys: list[str], groups: dict, cone_label: str,
                      out: Path, target: str) -> None:
    """The paper's basis group of one reference: light (cylinder) and dark (cone) bars."""
    g = tg.PAPER_BASIS[target]
    nrow = sub[(sub["trap_group"] == g) & (sub["metric"] == "n")]
    if nrow.empty:
        raise SystemExit(f"no {TARGET_NAME[target]} scores for {g}")
    n = int(nrow["cylinder"].iloc[0])
    fig, axes = plt.subplots(2, 2, figsize=(10, 8.6), sharex="col", squeeze=False)
    for r, row in enumerate(PANELS):
        for c, (metric, title) in enumerate(row):
            bars_basis_panel(axes[r, c], sub, keys, groups, metric, title, show_x=(r == 1),
                             group=g)
            if c == 0:
                axes[r, c].set_ylabel(ROW_LABELS[r], fontsize=ppf.FS_AXLABEL,
                                      fontweight="bold")
    fig.suptitle("Model performance on real ECOSENSE data: cylinder vs view cone",
                 fontsize=ppf.FS_SUPTITLE, fontweight="bold", y=0.99)
    fig.text(0.5, 0.955, f"against {TARGET_NAME[target]}, {GROUP_TEXT[g]} ($n={n}$). "
             f"The gap-fraction baseline has no vertical profile and keeps the cylinder.",
             ha="center", va="top", fontsize=ppf.FS_TICK)
    present = [p for p in ppf.GROUP_ORDER if p in set(groups[k] for k in keys)]
    h1 = [Patch(fc=ppf.GROUP_COLORS[p], ec=ppf.EDGE, lw=0.6) for p in present]
    h2 = [Patch(fc=VARIANT_GREY["cylinder"], ec=ppf.EDGE, lw=0.6),
          Patch(fc=VARIANT_GREY["cone"], ec=ppf.EDGE, lw=0.6)]
    l2 = ["10.9 m cylinder (main text)", f"{variant_text(cone_label)} (learned models)"]
    fig.legend(h1, present, loc="lower center", ncol=len(present), frameon=False,
               fontsize=ppf.FS_LEGEND, bbox_to_anchor=(0.5, 0.012))
    fig.legend(h2, l2, loc="lower center", ncol=2, frameon=False, fontsize=ppf.FS_LEGEND,
               bbox_to_anchor=(0.5, -0.028))
    fig.align_ylabels(axes[:, 0])
    renderer = fig.canvas.get_renderer()
    for _ in range(2):
        fig.tight_layout(rect=(0, 0.05, 1, 0.94))
        for ax in axes.ravel():
            tr2.fit_column([ax], renderer)
    for ax in axes.ravel():
        lo, hi = ax.get_ylim()
        for p in ax.patches:
            if not lo <= p.get_height() <= hi:
                raise SystemExit("a bar runs outside its panel")
    ppf._save(fig, str(out))


def bars_figure(long: pd.DataFrame, keys: list[str], groups: dict, cone_label: str,
                out: Path, target: str = "HDHP", fig_groups: str = "basis") -> None:
    """2 x 2 bar panels against one reference. fig_groups 'basis': the paper's basis group
    of the reference only; 'all3': the litter-trap groups of its basis (REF_GROUPS) that
    have scores, absent groups left out, not drawn empty."""
    sub = long[long["target"] == target]
    if fig_groups == "basis":
        return bars_basis_figure(sub, keys, groups, cone_label, out, target)
    shown = [tgr for tgr in TRAP_GROUPS if tgr[0] in REF_GROUPS[target]
             and ((sub["trap_group"] == tgr[0]) & (sub["metric"] == "n")).any()]
    if not shown:
        raise SystemExit(f"no {TARGET_NAME[target]} scores for a bar figure")
    ns = {g: int(sub.loc[(sub["trap_group"] == g) & (sub["metric"] == "n"),
                         "cylinder"].iloc[0]) for g, _, _ in shown}
    scope = ("by group of reference positions" if len(shown) > 1
             else f"on the {GROUP_TEXT[shown[0][0]]} only, as in the paper")
    with plt.rc_context({"hatch.linewidth": 0.6}):
        fig, axes = plt.subplots(2, 2, figsize=(10, 9.2), sharex="col", squeeze=False)
        for r, row in enumerate(PANELS):
            for c, (metric, title) in enumerate(row):
                bars_panel(axes[r, c], sub, keys, groups, metric, title, show_x=(r == 1),
                           trap_groups=shown)
                if c == 0:
                    axes[r, c].set_ylabel(ROW_LABELS[r], fontsize=ppf.FS_AXLABEL,
                                          fontweight="bold")
        fig.suptitle("Model performance on real ECOSENSE data: cylinder vs view cone",
                     fontsize=ppf.FS_SUPTITLE, fontweight="bold", y=0.99)
        fig.text(0.5, 0.955, f"against {TARGET_NAME[target]}, {scope}; labels: cylinder→cone. "
                 f"The gap-fraction baseline has no vertical profile and keeps the cylinder.",
                 ha="center", va="top", fontsize=ppf.FS_TICK)
        present = [g for g in ppf.GROUP_ORDER if g in set(groups[k] for k in keys)]
        h1 = [Patch(fc=ppf.GROUP_COLORS[g], ec=ppf.EDGE, lw=0.6) for g in present]
        h2 = [tuple(Patch(fc=ppf.GROUP_COLORS[g], ec=ppf.EDGE, lw=0.6) for g in present),
              tuple(Patch(fc=CONE_COLORS[g], ec=ppf.EDGE, lw=0.6) for g in present
                    if g != groups.get("plot_gap"))]   # the baseline keeps the cylinder
        l2 = ["10.9 m cylinder (main text)", f"{variant_text(cone_label)} (learned models)"]
        h3 = [Patch(fc="#e8e8e8", ec=ppf.EDGE, lw=0.6, hatch=h) for _, _, h in shown]
        l3 = [f"{name} ($n={ns[g]}$)" for g, name, _ in shown]
        fig.legend(h1, present, loc="lower center", ncol=len(present), frameon=False,
                   fontsize=ppf.FS_LEGEND, bbox_to_anchor=(0.5, 0.030))
        fig.legend(h2, l2, loc="lower center", ncol=2, frameon=False, fontsize=ppf.FS_LEGEND,
                   bbox_to_anchor=(0.5, -0.008), handler_map={tuple: HandlerTuple(ndivide=None)},
                   handlelength=4.0)
        fig.legend(h3, l3, loc="lower center", ncol=len(shown), frameon=False,
                   fontsize=ppf.FS_LEGEND, bbox_to_anchor=(0.5, -0.046), handleheight=1.4,
                   handlelength=2.4)
        fig.align_ylabels(axes[:, 0])
        renderer = fig.canvas.get_renderer()
        for _ in range(2):
            fig.tight_layout(rect=(0, 0.075, 1, 0.94))
            for ax in axes.ravel():
                tr2.fit_column([ax], renderer)
        for ax in axes.ravel():
            lo, hi = ax.get_ylim()
            for p in ax.patches:
                if not lo <= p.get_height() <= hi:
                    raise SystemExit("a bar runs outside its panel")
        ppf._save(fig, str(out))


def _calibration(scores: pd.DataFrame) -> dict:
    s = scores[(scores["trap_group"] == "all") & (scores["target"] == "HDHP")]
    return {m: (float(r["cal_slope"]), float(r["cal_intercept"]))
            for m, r in s.set_index("model").iterrows()}


def _series(d: Path, key: str) -> pd.DataFrame:
    f = d / "predictions_per_lt_date" / f"{key}.csv"
    if not f.is_file():
        raise SystemExit(f"missing {f}")
    s = pd.read_csv(f, usecols=["lt", "date", "model_LAI"])
    s["date"] = pd.to_datetime(s["date"])
    return s.sort_values(["lt", "date"]).reset_index(drop=True)


def timeseries_figures(cyl_dir: Path, cone_dir: Path, cyl: pd.DataFrame, cone: pd.DataFrame,
                       traps: list[str], ts_keys: list[str], groups: dict, cone_label: str,
                       out: Path) -> list[Path]:
    """The paper's per-trap time series (methods in rows, uncalibrated and calibrated in
    columns, HDHP-LAI markers joined by a thin line), one solid cylinder line and one
    dashed cone line per learned model, each calibrated with its own variant's pooled
    calibration (trap group 'all', HDHP-LAI)."""
    written = []
    # plot_ecosense_timeseries sets the paper's time-series rcParams when its module
    # body runs. It may already be imported, so it is reloaded inside the context,
    # which restores the previous rcParams afterwards.
    with plt.rc_context():
        import plot_ecosense_timeseries as pet     # noqa: E402  (METHODS, REFS, STATES)
        pet = importlib.reload(pet)
        style = {m["key"]: m for m in pet.METHODS}
        cal = {"cylinder": _calibration(cyl), "cone": _calibration(cone)}
        ref = pd.read_csv(cyl_dir / "all" / "pairs" / "plot_gap_HDHP.csv")[
            ["lt", "date", "HDHP_sub"]].dropna()
        ref["date"] = pd.to_datetime(ref["date"])
        canopy = pd.read_csv(cyl_dir / "reference" / "trap_groups.csv").set_index("lt")
        hd = next(r for r in pet.REFS if r[0] == "HDHP_sub")
        rows = []
        for k in ts_keys:
            st = style.get(k)
            color = st["color"] if st else CONE_COLORS[groups[k]]
            name = st["label"] if st else label(k)
            a = _series(cyl_dir, k)
            b = _series(cone_dir, k)
            j = a.merge(b, on=["lt", "date"], how="outer", suffixes=("_cyl", "_cone"),
                        indicator=True)
            if (j["_merge"] != "both").any():
                raise SystemExit(f"{k}: the two variants do not hold the same (trap, date) set")
            same = bool(np.allclose(j["model_LAI_cyl"], j["model_LAI_cone"], rtol=REL_TOL,
                                    atol=0.0))
            for v in ("cylinder", "cone"):
                if k not in cal[v]:
                    raise SystemExit(f"{k}: no pooled HDHP-LAI calibration in the {v} scores")
            rows.append(dict(key=k, color=color, name=name, data=j, same=same))
        lw = 1.6
        dash = (0, (3, 2))
        for trap in traps:
            if trap not in canopy.index:
                raise SystemExit(f"unknown litter trap {trap}")
            fig, axes = plt.subplots(len(rows), 2, figsize=(7.6, 2.15 * len(rows)),
                                     sharex=True, sharey=True, squeeze=False)
            for i, m in enumerate(rows):
                d = m["data"][m["data"]["lt"] == trap].sort_values("date")
                for jx, (apply_cal, state) in enumerate(pet.STATES):
                    ax = axes[i, jx]
                    ca, cb = cal["cylinder"][m["key"]]
                    oa, ob = cal["cone"][m["key"]]
                    yc = ca * d["model_LAI_cyl"] + cb if apply_cal else d["model_LAI_cyl"]
                    ax.plot(d["date"], yc, color=m["color"], lw=lw, zorder=4)
                    if not m["same"]:
                        yo = oa * d["model_LAI_cone"] + ob if apply_cal else d["model_LAI_cone"]
                        ax.plot(d["date"], yo, color=m["color"], lw=lw, ls=dash, zorder=5)
                    r = ref[ref["lt"] == trap].sort_values("date")
                    ax.plot(r["date"], r["HDHP_sub"], marker=hd[2], ls="-", ms=3.6,
                            color=hd[3], lw=0.9, mew=0.9, zorder=3)
                    ax.grid(True, color=pet.GRID, lw=0.5)
                    ax.set_axisbelow(True)
                    ax.spines[["top", "right"]].set_visible(False)
                    if jx == 0:
                        ax.set_ylabel(f"{m['name']}\nLAI", fontsize=10.8, color=m["color"])
                    if i == 0:
                        ax.set_title(state, fontsize=11.5, color=pet.INK)
            for ax in axes[-1]:
                ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
                for lab in ax.get_xticklabels():
                    lab.set_rotation(30)
                    lab.set_ha("right")
                ax.set_xlabel("acquisition date")
            h = [plt.Line2D([], [], color=hd[3], marker=hd[2], ms=3.6, lw=0.9),
                 plt.Line2D([], [], color=pet.INK2, lw=lw),
                 plt.Line2D([], [], color=pet.INK2, lw=lw, ls=dash)]
            fig.legend(h, ["HDHP-LAI", "10.9 m cylinder (main text)",
                           f"{variant_text(cone_label)} (learned models)"],
                       loc="lower center", ncol=3, fontsize=9.0, bbox_to_anchor=(0.5, -0.03))
            fig.text(0.5, -0.058, "calibrated: each line with its own variant's two-parameter "
                     "calibration, fitted on HDHP-LAI over all 24 reference positions",
                     ha="center", va="top", fontsize=8.5, color=pet.INK2)
            grp = "mixed/coniferous" if canopy.loc[trap, "group"] == "mixed_conifer" \
                else "deciduous"
            p = parse_variant(cone_label)
            cone_word = f"{p[0]:g}° cone" if p else cone_label
            fig.suptitle(f"{trap}: {canopy.loc[trap, 'canopy']} trap of the {grp} group, "
                         f"cylinder vs {cone_word}", fontsize=12.0, y=0.995)
            fig.align_ylabels(axes[:, 0])
            stem = out / f"fig_timeseries_cone_vs_cylinder_{trap}"
            for ext in ("pdf", "png"):
                fig.savefig(stem.with_suffix(f".{ext}"))
            plt.close(fig)
            written.append(stem)
            print(f"wrote {stem}.{{pdf,png}}")
    return written


# --------------------------------------------------------------------------- #
# rankings and sensitivity                                                    #
# --------------------------------------------------------------------------- #
def ranks(values: pd.Series) -> pd.Series:
    """Highest first; equal values share the best rank."""
    return values.rank(ascending=False, method="min").astype(int)


def ranking_section(long: pd.DataFrame, keys: list[str]
                    ) -> tuple[list[str], list[str], int, dict[str, tuple[int, int]]]:
    """Rankings per reference and litter-trap group of its basis (REF_GROUPS); also
    {reference: (rankings that change, rankings)}."""
    lines, summary, n_tables, per_ref = [], [], 0, {}
    for t in TARGET_ORDER:
        sub = long[(long["target"] == t) & long["model"].isin(keys)]
        if sub.empty:
            continue
        lines.append(f"## {TARGET_NAME[t]}\n")
        n_changed = n_rankings = 0
        for g in REF_GROUPS[t]:
            part = sub[sub["trap_group"] == g]
            if part.empty:
                continue
            n_tables += 1
            n_rankings += len(RANK_METRICS)
            n = part.loc[part["metric"] == "n", "cylinder"]
            lines.append(f"### {TARGET_NAME[t]}, {GROUP_TEXT[g]} (n = {int(n.iloc[0])})\n")
            cols, changes = {}, []
            for metric, title in RANK_METRICS:
                v = part[part["metric"] == metric].set_index("model").reindex(keys)
                if v[["cylinder", "cone"]].isna().any().any():
                    raise SystemExit(f"{t}/{g}/{metric}: a main method has no score")
                rc, ro = ranks(v["cylinder"]), ranks(v["cone"])
                cols[(metric, "cylinder")] = v["cylinder"].sort_values(ascending=False)
                cols[(metric, "cone")] = v["cone"].sort_values(ascending=False)
                moved = [f"{label(k)} {rc[k]} → {ro[k]}" for k in keys if rc[k] != ro[k]]
                top_c, top_o = v["cylinder"].idxmax(), v["cone"].idxmax()
                if moved:
                    n_changed += 1
                    changes.append(f"- {title}: " + ", ".join(moved)
                                   + (f" (**first place: {label(top_c)} → {label(top_o)}**)"
                                      if top_c != top_o else ""))
                    summary.append(f"- {TARGET_NAME[t]}, {GROUP_TEXT[g]}, {title}: "
                                   + ", ".join(moved)
                                   + (f"; **first place {label(top_c)} → {label(top_o)}**"
                                      if top_c != top_o else ""))
            head = ["Rank"] + [f"{title.split(',')[0]} {v}" for _, title in RANK_METRICS
                               for v in ("cylinder", "cone")]
            lines.append("| " + " | ".join(head) + " |")
            lines.append("|---:|" + "---|" * (len(head) - 1))
            for i in range(len(keys)):
                cells = [str(i + 1)]
                for metric, _ in RANK_METRICS:
                    for v in ("cylinder", "cone"):
                        s = cols[(metric, v)]
                        k = s.index[i]
                        cells.append(f"{label(k)} {s.iloc[i]:.3f}")
                lines.append("| " + " | ".join(cells) + " |")
            lines.append("")
            lines.append("Rank changes (cylinder → cone):" if changes
                         else "Rank changes (cylinder → cone): none.")
            lines += changes
            lines.append("")
        per_ref[t] = (n_changed, n_rankings)
    return lines, summary, n_tables, per_ref


def find_sensitivity(root: Path | None) -> dict[str, Path]:
    if root is None or not root.is_dir():
        return {}
    found = {d.name: d for d in root.iterdir()
             if d.is_dir() and (d / "results_groups_long.csv").is_file()}
    return dict(sorted(found.items(), key=lambda kv: variant_order(kv[0])))


def sensitivity(sens: dict[str, Path], cyl: pd.DataFrame, cone: pd.DataFrame, cone_label: str,
                keys: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Scores of every variant per reference (on its basis) and litter-trap group. The
    rows are grouped by reference; the HDHP-LAI block comes first."""
    variants = {"cylinder": cyl, cone_label: cone}
    for name, d in sens.items():
        if name in variants:            # the main cone's scores are --cone's
            continue
        variants[name] = load_scores(d)
    names = sorted(variants, key=variant_order)
    rows = []
    for t in TARGET_ORDER:
        for name in names:
            s = variants[name]
            s = s[(s["target"] == t) & s["model"].isin(keys)
                  & s["trap_group"].isin(REF_GROUPS[t])]
            p, rf = cone_geometry(name), parse_rf_variant(name)
            for _, r in s.iterrows():
                rows.append({"variant": name, "half_angle_deg": p[0] if p else np.nan,
                             "camera_m": p[1] if p else np.nan,
                             "rf_profile": rf[2] if rf else "", "main": name == cone_label,
                             "reference": t, "model": r["model"], "label": label(r["model"]),
                             "trap_group": r["trap_group"], "n": int(r["n"]),
                             "R2_1to1": r["R2_1to1"], "R2_fit": r["R2_fit"], "MAE": r["MAE"],
                             "MAE_fit": r["MAE_fit"]})
    df = pd.DataFrame(rows, columns=SENS_COLS)
    head = [("cylinder" if v == "cylinder" else variant_text(v, short=True))
            + (" (main)" if v == cone_label else "") for v in names]
    rf_text = ""
    for v in names:
        rf = parse_rf_variant(v)
        if rf:
            rf_text += (f"'{variant_text(v, short=True)}' ({v}) is the {rf[0]:g}° cone with "
                        f"the camera {rf[1]:.1f} m above the terrain, scored with the Random "
                        f"Forest's {rf[2]} profile ({RF_PROFILE_NOTE[rf[2]]}); the other "
                        "methods do not depend on it. ")
    lines = ["## Sensitivity of the cone to its geometry"
             + (" and the Random Forest profile" if rf_text else "") + "\n",
             f"Variants found: {', '.join(names)}. Columns are the cone's half-angle and the "
             "camera height above the terrain; the cylinder is the main text's evaluation. "
             + rf_text
             + "Each variant has its own calibration, fitted per reference and litter-trap "
             "group. References on the paper's basis: HDHP-LAI and DHP-LAI on all 24 litter "
             "traps and per group, LT-LAI on the 15 deciduous litter traps.\n"]
    for t in TARGET_ORDER:
        part = df[df["reference"] == t]
        if part.empty:
            lines.append(f"No {TARGET_NAME[t]} scores of the main methods in any variant.\n")
            continue
        for metric, title in RANK_METRICS:
            lines.append(f"### {TARGET_NAME[t]}: {title}\n")
            lines.append("| Litter traps | Method | " + " | ".join(head) + " |")
            lines.append("|---|---|" + "---:|" * len(head))
            for g in REF_GROUPS[t]:
                if not (part["trap_group"] == g).any():
                    continue
                for i, k in enumerate(keys):
                    cells = []
                    for v in names:
                        hit = part[(part["variant"] == v) & (part["model"] == k)
                                   & (part["trap_group"] == g)]
                        cells.append(f"{hit[metric].iloc[0]:.3f}" if len(hit) else "–")
                    first = GROUP_TEXT[g] if i == 0 else ""
                    lines.append(f"| {first} | {label(k)} | " + " | ".join(cells) + " |")
            lines.append("")
        missing = [v for v in names if part[part["variant"] == v].empty]
        if missing:
            lines.append(f"No {TARGET_NAME[t]} scores of the main methods in: "
                         f"{', '.join(missing)}.\n")
    return df, lines


# --------------------------------------------------------------------------- #
# reproduction check (stages 1 and 2)                                         #
# --------------------------------------------------------------------------- #
PASS_FIELDS = ("n_samples", "sample_ids_equal", "max_abs_dev", "max_rel_dev",
               "max_abs_dev_lt_date_mean")
REPRO_COLS = (["model", "label", "kind", "tier", "flag", "reason", "stage_a", "device",
               "gpu_name", "flights"]
              + [f"{p}_{f}" for p in PASSES for f in PASS_FIELDS]
              + ["stage_b", "identity_max_abs_dev", "identity_mean_abs_dev",
                 "identity_n_trap_dates_compared", "identity_n_unmatched",
                 "identity_n_only_recomputed", "identity_n_only_stored",
                 "identity_worst_trap_date", "verify_file", "identity_file", "stage_a_note",
                 "stage_b_note"])


def _read_json(path: Path) -> tuple[dict | None, str]:
    """(content, '') or (None, why it is not available)."""
    if not path.is_file():
        return None, f"no {path.name}"
    try:
        obj = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        return None, f"{path.name} unreadable ({type(exc).__name__})"
    return (obj, "") if isinstance(obj, dict) else (None, f"{path.name} is not a JSON object")


def _float(v) -> float | None:
    """A finite number, else None (JSON null, NaN, a missing key, a string)."""
    if isinstance(v, (bool, np.bool_)):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def _int(v) -> int | None:
    x = _float(v)
    return int(x) if x is not None and x == int(x) else None


def stage_a(root: Path | None, key: str) -> dict:
    """Stage A of one model: per pass the re-run per-sample totals vs the paper's stored
    totals (verify.json), and the device (provenance.json)."""
    rec = {"stage_a": NA, "device": None, "gpu_name": None, "flights": None,
           "verify_file": "", "stage_a_note": ""}
    rec.update({f"{p}_{f}": None for p in PASSES for f in PASS_FIELDS})
    if root is None:
        rec["stage_a_note"] = "no profiles root (--profiles-root none)"
        return rec
    d = root / key
    rec["verify_file"] = _rel(d / "verify.json")
    if not root.is_dir():
        rec["stage_a_note"] = f"no profiles root {_rel(root)}"
        return rec
    v, why = _read_json(d / "verify.json")
    if v is None:
        rec["stage_a_note"] = why
        return rec
    notes, dates = [], set()
    for p in PASSES:
        pv = v.get(p)
        if not isinstance(pv, dict):
            notes.append(f"verify.json has no {p} pass")
            continue
        rec["stage_a"] = "available"
        ids = pv.get("sample_ids_equal")
        rec[f"{p}_n_samples"] = _int(pv.get("n_samples"))
        rec[f"{p}_sample_ids_equal"] = bool(ids) if isinstance(ids, (bool, np.bool_)) else None
        for f in ("max_abs_dev", "max_rel_dev", "max_abs_dev_lt_date_mean"):
            rec[f"{p}_{f}"] = _float(pv.get(f))
        flt = pv.get("dates_filter")
        dates.update([str(flt)] if isinstance(flt, str) else
                     [str(x) for x in flt] if isinstance(flt, list) else [])
    if rec["stage_a"] != NA:
        rec["flights"] = " ".join(sorted(dates)) if dates else "all"
    prov, why = _read_json(d / "provenance.json")
    if prov is None:
        notes.append(why)
    else:
        rec["device"], rec["gpu_name"] = prov.get("device"), prov.get("gpu_name")
    rec["stage_a_note"] = "; ".join(notes)
    return rec


def identity_table(cone_dir: Path) -> tuple[pd.DataFrame | None, str, Path]:
    """Stage B's identity_check.csv indexed by model, or None and why it is not available."""
    f = cone_dir / "cone_predictions" / "identity_check.csv"
    if not f.is_file():
        return None, f"no {f.name}", f
    try:
        t = pd.read_csv(f, dtype={"model": str, "worst_lt": str, "worst_date": str})
    except (OSError, ValueError) as exc:          # pandas' parser errors are ValueErrors
        return None, f"{f.name} unreadable ({type(exc).__name__})", f
    missing = [c for c in IDENTITY_COLS if c not in t]
    if missing:
        return None, f"{f.name} lacks the columns {missing}", f
    return t.drop_duplicates("model", keep="last").set_index("model"), "", f


def stage_b(ident: pd.DataFrame | None, why: str, key: str) -> dict:
    """Stage B of one model: the recomputed cylinder vs the paper's series."""
    rec = {"stage_b": NA, "identity_max_abs_dev": None, "identity_mean_abs_dev": None,
           "identity_n_trap_dates_compared": None, "identity_n_unmatched": None,
           "identity_n_only_recomputed": None, "identity_n_only_stored": None,
           "identity_worst_trap_date": None, "stage_b_note": why}
    if ident is None:
        return rec
    if key not in ident.index:
        rec["stage_b_note"] = f"no {key} row in identity_check.csv"
        return rec
    r = ident.loc[key]
    only_rec, only_paper = _int(r["n_only_recomputed"]), _int(r["n_only_stored"])
    worst = " ".join(str(r[c]) for c in ("worst_lt", "worst_date")
                     if c in r.index and pd.notna(r[c]) and str(r[c]))
    rec.update(stage_b="available", identity_max_abs_dev=_float(r["max_abs_dev"]),
               identity_mean_abs_dev=_float(r.get("mean_abs_dev")),
               identity_n_trap_dates_compared=_int(r["n_trap_dates_compared"]),
               identity_n_unmatched=(only_rec + only_paper
                                     if only_rec is not None and only_paper is not None
                                     else None),
               identity_n_only_recomputed=only_rec, identity_n_only_stored=only_paper,
               identity_worst_trap_date=worst or None, stage_b_note="")
    if "stored_file" in r.index and "(missing)" in str(r["stored_file"]):
        rec["stage_b_note"] = f"the paper's series is missing: {r['stored_file']}"
    return rec


def repro_flag(rec: dict) -> tuple[str, str]:
    """CHECK if a check failed, OK if every check was available and passed, else
    'not available'; and the reason."""
    bad, unknown = [], []
    if rec["stage_a"] == NA:
        unknown.append(f"Stage A {NA} ({rec['stage_a_note'] or 'no data'})")
    else:
        for p in PASSES:
            ids = rec[f"{p}_sample_ids_equal"]
            if ids is False:
                bad.append(f"sample ids differ ({p})")
            elif ids is None:
                unknown.append(f"Stage A {p} sample ids {NA}")
    if rec["stage_b"] == NA:
        unknown.append(f"Stage B {NA} ({rec['stage_b_note'] or 'no data'})")
    else:
        um, dev = rec["identity_n_unmatched"], rec["identity_max_abs_dev"]
        if um is None:
            unknown.append(f"Stage B trap-date counts {NA}")
        elif um > 0:
            bad.append(f"{um} unmatched trap-date(s) ({rec['identity_n_only_recomputed']} "
                       f"only recomputed, {rec['identity_n_only_stored']} only in the "
                       f"paper's series)")
        if dev is not None and dev > IDENTITY_TOL:
            bad.append(f"identity max |dev| {dev:.3g} LAI > {IDENTITY_TOL:g}")
        elif dev is None and not um:
            unknown.append(f"Stage B deviation {NA}")
    return ("CHECK" if bad else NA if unknown else "OK"), "; ".join(bad + unknown)


def _cell(x, fmt: str = "{:.3g}") -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return NA
    if isinstance(x, (bool, np.bool_)):
        return "yes" if x else "no"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, (float, np.floating)):
        return fmt.format(x)
    return str(x)


def _worst(rec: dict, field: str) -> float | None:
    """The larger of the two passes' values (None if neither has one)."""
    vals = [rec[f"{p}_{field}"] for p in PASSES if rec[f"{p}_{field}"] is not None]
    return max(vals) if vals else None


def _device(rec: dict) -> str:
    if rec["device"] is None:
        return NA
    return f"{rec['device']} ({rec['gpu_name']})" if rec["gpu_name"] else str(rec["device"])


def reproduction_check(models: list[str], proot: Path | None, cone_dir: Path
                       ) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Per learned model: Stage A (verify.json, provenance.json), Stage B
    (identity_check.csv) and the flag. Returns the table, the lines of
    reproduction_check.md and the short summary for the top of ranking_changes.md.
    A missing file makes its part 'not available'; it never stops the script."""
    ident, why_b, ident_file = identity_table(cone_dir)
    recs = []
    for k in models:
        m = tg.METHOD[k]
        rec = {"model": k, "label": label(k), "kind": m.kind, "tier": m.tier}
        rec.update(stage_a(proot, k))
        rec.update(stage_b(ident, why_b, k))
        rec["flag"], rec["reason"] = repro_flag(rec)
        rec["identity_file"] = _rel(ident_file)
        recs.append(rec)
    df = pd.DataFrame(recs, columns=REPRO_COLS)

    src_a = (f"`{_rel(proot)}/<key>/verify.json`, `provenance.json`"
             + ("" if proot.is_dir() else " (no such folder)")) if proot else \
        "none (--profiles-root none)"
    src_b = f"`{_rel(ident_file)}`" + ("" if ident_file.is_file() else " (missing)")
    count = {f: sum(r["flag"] == f for r in recs) for f in ("OK", "CHECK", NA)}
    criteria = (f"**CHECK** if the sample ids of a pass differ from the paper's, a trap-date "
                f"has no counterpart (only recomputed, or only in the paper's series), or the "
                f"recomputed cylinder deviates from the paper's series by more than "
                f"{IDENTITY_TOL:g} LAI; **OK** if all of this was checked and passed; **{NA}** "
                f"if a file is missing (e.g. an identity test root) and nothing failed.")

    # short summary for the top of ranking_changes.md
    top = ["## Reproduction check\n"]
    if not recs:
        top += ["No learned model is compared, so there is nothing to check.\n"]
    else:
        top.append(f"{len(recs)} learned models: {count['OK']} OK, {count['CHECK']} CHECK, "
                   f"{count[NA]} {NA}. Stage A: {src_a}; Stage B: {src_b}. Details per "
                   f"pass: `reproduction_check.md`, `reproduction_check.csv`.\n")
        if all(r["stage_a"] == NA and r["stage_b"] == NA for r in recs):
            notes = [f"Stage {s}: " + ", ".join(sorted({r[f"stage_{s.lower()}_note"]
                                                        for r in recs}))
                     for s in ("A", "B")]
            top.append(f"Neither stage is available for any of them ({'; '.join(notes)}), "
                       f"as in an identity test root: the cone values are not checked "
                       f"against the paper's predictions here.\n")
        else:
            top += ["| Method | Flag | Stage A: sample ids; max abs dev per sample / of the "
                    "trap-date means [LAI]; device | Stage B: max abs dev [LAI]; trap-dates "
                    "compared / unmatched |", "|---|---|---|---|"]
            for r in recs:
                if r["stage_a"] == NA:
                    a = NA
                else:
                    ids = [r[f"{p}_sample_ids_equal"] for p in PASSES]
                    a = ("equal" if all(i is True for i in ids) else
                         "differ (" + ", ".join(p for p, i in zip(PASSES, ids) if i is False)
                         + ")" if any(i is False for i in ids) else f"{NA} for a pass")
                    a += (f"; {_cell(_worst(r, 'max_abs_dev'))} / "
                          f"{_cell(_worst(r, 'max_abs_dev_lt_date_mean'))}; {_device(r)}"
                          + ("" if r["flights"] == "all" else f"; flights {r['flights']} only"))
                b = NA if r["stage_b"] == NA else (
                    f"{_cell(r['identity_max_abs_dev'])}; "
                    f"{_cell(r['identity_n_trap_dates_compared'])} / "
                    f"{_cell(r['identity_n_unmatched'])}")
                top.append(f"| {r['label']} ({r['model']}) | {r['flag']} | {a} | {b} |")
            top.append("")
            why = {}                    # one line per reason, CHECK first
            for r in sorted((r for r in recs if r["flag"] != "OK"),
                            key=lambda r: r["flag"] != "CHECK"):
                why.setdefault((r["flag"], r["reason"]), []).append(f"{r['label']} ({r['model']})")
            if why:
                top += ["Why a model is not OK:",
                        *[f"- {f}: {reason}: {', '.join(ms)}" for (f, reason), ms in why.items()],
                        ""]
        top.append(f"{CHECK_MEANING}\n")

    # the full report
    md = ["# Reproduction check of the view-cone experiment\n",
          f"Written by `scripts/make_table_cone_vs_cylinder.py` on "
          f"{dt.date.today().isoformat()}. The cone values rest on per-sample profiles that "
          "Stage A predicted again; this check shows, per learned model, whether that re-run "
          "reproduces the predictions the paper scored.\n",
          f"- Stage A (`scripts/run_ecosense_profile_inference.py`): {src_a}, per pass "
          "(15 deciduous, 9 mixed/coniferous litter traps): the re-run per-sample totals "
          "(pred_total) against the paper's stored per-sample totals; the device from "
          "`provenance.json`.",
          f"- Stage B (`scripts/make_ecosense_cone_predictions.py`): {src_b}: the cylinder "
          "recomputed from the profiles (the mean of the 109 column totals) against the "
          "paper's series, per (trap, date).",
          f"- Flag: {criteria}",
          f"- {CHECK_MEANING}\n",
          "## Flags\n"]
    if not recs:
        md.append("No learned model is compared.\n")
        return df, md, top
    md += [f"{len(recs)} learned models: {count['OK']} OK, {count['CHECK']} CHECK, "
           f"{count[NA]} {NA}.\n",
           "| Method | Key | Flag | Reason |", "|---|---|---|---|"]
    md += [f"| {r['label']} | {r['model']} | {r['flag']} | {r['reason']} |" for r in recs]
    md += ["", "## Stage A: re-run per-sample totals vs the paper's (verify.json)\n",
           "| Method | Device | Flights | Pass | Samples | Sample ids equal | Max abs dev "
           "[LAI] | Max rel dev | Max abs dev of the trap-date means [LAI] |",
           "|---|---|---|---|---:|---|---:|---:|---:|"]
    for r in recs:
        if r["stage_a"] == NA:
            md.append(f"| {r['label']} | {NA}: {r['stage_a_note']} | | | | | | | |")
            continue
        for i, p in enumerate(PASSES):
            head = (f"| {r['label']} | {_device(r)} | {r['flights']} " if i == 0
                    else "| | | ")
            md.append(head + f"| {p} | {_cell(r[f'{p}_n_samples'])} | "
                      f"{_cell(r[f'{p}_sample_ids_equal'])} | {_cell(r[f'{p}_max_abs_dev'])} | "
                      f"{_cell(r[f'{p}_max_rel_dev'])} | "
                      f"{_cell(r[f'{p}_max_abs_dev_lt_date_mean'])} |")
    notes = [f"- {r['label']}: {r['stage_a_note']}" for r in recs
             if r["stage_a"] != NA and r["stage_a_note"]]
    md += ["", *(["Notes:", *notes, ""] if notes else []),
           "## Stage B: recomputed cylinder vs the paper's series (identity_check.csv)\n",
           "| Method | Max abs dev [LAI] | Mean abs dev [LAI] | Trap-dates compared | "
           "Unmatched | Only recomputed | Only in the paper's series | Worst trap-date |",
           "|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in recs:
        if r["stage_b"] == NA:
            md.append(f"| {r['label']} | {NA}: {r['stage_b_note']} | | | | | | |")
            continue
        md.append(f"| {r['label']} | {_cell(r['identity_max_abs_dev'])} | "
                  f"{_cell(r['identity_mean_abs_dev'])} | "
                  f"{_cell(r['identity_n_trap_dates_compared'])} | "
                  f"{_cell(r['identity_n_unmatched'])} | "
                  f"{_cell(r['identity_n_only_recomputed'])} | "
                  f"{_cell(r['identity_n_only_stored'])} | "
                  f"{_cell(r['identity_worst_trap_date'])} |")
    notes = [f"- {r['label']}: {r['stage_b_note']}" for r in recs
             if r["stage_b"] != NA and r["stage_b_note"]]
    md += ["", *(["Notes:", *notes, ""] if notes else [])]
    return df, md, top


# --------------------------------------------------------------------------- #
def _rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(REPO))
    except ValueError:
        return str(p.resolve())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cylinder", default=str(CYLINDER_DIR),
                    help="scored cylinder variant (the paper's), default %(default)s")
    ap.add_argument("--cone", default=str(CONE_DIR),
                    help="scored main cone variant (stage 3 output), default %(default)s")
    ap.add_argument("--cone-label", default="cone20_cam1.0",
                    help="name of the --cone variant, cone<half-angle>_cam<camera m>")
    ap.add_argument("--sensitivity-root", default=None,
                    help="folder with one scored sub-folder per cone geometry (and per "
                         "Random Forest profile mode, e.g. cone20_cam1.0_rfraw); default "
                         "<cone>/sensitivity, skipped when it does not exist; 'none' "
                         "switches it off")
    ap.add_argument("--profiles-root", default=str(PROFILES_DIR),
                    help="Stage A output with <key>/verify.json and provenance.json, read "
                         "for the reproduction check; default %(default)s; a missing folder "
                         "or file is reported as not available; 'none' skips Stage A")
    ap.add_argument("--out", default=None, help="default <cone>/comparison")
    ap.add_argument("--models", nargs="+", default=MAIN_TEXT,
                    help="methods of the table, figure and rankings (default: the five "
                         "main-text methods)")
    ap.add_argument("--fig-groups", choices=["basis", "all3"], default="basis",
                    help="bar figures: the paper's basis group of each reference only "
                         "(default), or every litter-trap group of the basis")
    ap.add_argument("--traps", nargs="+", default=TS_TRAPS,
                    help="litter traps of the time-series figures")
    ap.add_argument("--ts-models", nargs="+", default=None,
                    help="rows of the time-series figures; default the paper's "
                         "(plot_ecosense_timeseries.METHODS: gap fraction, Feature-MLP, "
                         "PointNet++)")
    args = ap.parse_args()

    cyl_dir, cone_dir = Path(args.cylinder), Path(args.cone)
    out = Path(args.out) if args.out else cone_dir / "comparison"
    sroot = None if (args.sensitivity_root or "").lower() == "none" else \
        Path(args.sensitivity_root) if args.sensitivity_root else cone_dir / "sensitivity"
    proot = None if args.profiles_root.lower() == "none" else Path(args.profiles_root)
    keys = [k for k in args.models]
    if args.ts_models is None:
        with plt.rc_context():          # importing it sets its rcParams; keep ours
            ts_keys = [m["key"] for m in importlib.import_module(
                "plot_ecosense_timeseries").METHODS]
    else:
        ts_keys = list(args.ts_models)

    cyl, cone = load_scores(cyl_dir), load_scores(cone_dir)
    long, info = compare(cyl, cone)
    if info["only_cylinder"] or info["only_cone"]:
        print(f"note: compared {long['model'].nunique()} methods; only in the cylinder: "
              f"{info['only_cylinder'] or '-'}; only in the cone: {info['only_cone'] or '-'}")
    missing = [k for k in set(keys) | set(ts_keys) if k not in set(long["model"])]
    if missing:
        raise SystemExit(f"methods not scored in both variants: {missing}")
    check_n(long)
    gap_dev = check_gap_identical(long)
    out.mkdir(parents=True, exist_ok=True)
    long.to_csv(out / "cone_vs_cylinder_long.csv", index=False, float_format="%.6g")
    groups = model_groups(cyl_dir, sorted(set(keys) | set(ts_keys)))

    # One table and bar figure per reference, each on the paper's basis (REF_GROUPS).
    tabs = {}
    for t in TARGET_ORDER:
        stem = f"cone_vs_cylinder_{t.lower()}"
        src = {"csv": _rel(out / f"table_{stem}.csv"),
               "cylinder": _rel(cyl_dir / "results_groups_long.csv"),
               "cone": _rel(cone_dir / "results_groups_long.csv")}
        tab, tex = table(long, keys, t, args.cone_label, src)
        if tab.empty:
            if t == "HDHP":
                raise SystemExit("no HDHP-LAI scores of the main methods in both variants")
            print(f"note: no {TARGET_NAME[t]} scores of the main methods; no table_{stem} "
                  f"or fig_{stem}")
            continue
        tab.to_csv(out / f"table_{stem}.csv", index=False, float_format="%.6g")
        (out / f"table_{stem}.tex").write_text(tex)
        print(f"wrote {out}/table_{stem}.{{tex,csv}}")
        bars_figure(long, keys, groups, args.cone_label, out / f"fig_{stem}", t,
                    fig_groups=args.fig_groups)
        tabs[t] = tab
    timeseries_figures(cyl_dir, cone_dir, cyl, cone, args.traps, ts_keys, groups,
                       args.cone_label, out)

    learned = [k for k in LEARNED if k in set(long["model"])]
    rep, rep_md, rep_top = reproduction_check(learned, proot, cone_dir)
    rep.to_csv(out / "reproduction_check.csv", index=False, float_format="%.6g")
    (out / "reproduction_check.md").write_text("\n".join(rep_md))
    print(f"wrote {out}/reproduction_check.{{csv,md}}")

    rank_lines, summary, n_tables, per_ref = ranking_section(long, keys)
    sens = find_sensitivity(sroot)
    md = [f"# Cone vs cylinder: rankings of the main methods on ECOSENSE\n",
          *rep_top,
          "## Setup\n",
          f"- Cylinder (main text): `{_rel(cyl_dir)}`",
          f"- Cone ({args.cone_label}, {variant_text(args.cone_label)}): `{_rel(cone_dir)}`",
          f"- Methods: {', '.join(label(k) for k in keys)}. The gap fraction has no vertical "
          f"profile and is identical in both variants (max. relative deviation "
          f"{gap_dev:.1e}); its rank can still change because the other methods move.",
          "- References on the paper's basis: HDHP-LAI (main text) and DHP-LAI on all 24 "
          "litter traps and per litter-trap group, LT-LAI on the 15 deciduous litter traps "
          "only.",
          "- Ranks: highest R²(1:1) (uncalibrated) and highest R²(fit) (calibrated) first; "
          "equal values share a rank. Each variant has its own calibration, fitted per "
          "reference and litter-trap group.",
          f"- Written by `scripts/make_table_cone_vs_cylinder.py` on "
          f"{dt.date.today().isoformat()}; all values in `cone_vs_cylinder_long.csv`.\n",
          "## Summary\n"]
    if summary:
        md.append(f"{len(summary)} of {2 * n_tables} rankings change "
                  f"({n_tables} target/litter-trap-group combinations x 2 metrics):\n")
        md += summary
    else:
        md.append(f"No ranking changes in any of the {2 * n_tables} rankings "
                  f"({n_tables} target/litter-trap-group combinations x 2 metrics).")
    md.append("")
    md.append("Changed rankings per reference: "
              + ", ".join(f"{TARGET_NAME[t]} {c} of {n}" for t, (c, n) in per_ref.items())
              + ".\n")
    md += rank_lines
    if sens:
        sdf, slines = sensitivity(sens, cyl, cone, args.cone_label, keys)
        sdf.to_csv(out / "sensitivity_summary.csv", index=False, float_format="%.6g")
        md += slines
        print(f"wrote {out}/sensitivity_summary.csv ({len(sens)} sensitivity folders)")
    else:
        md.append("## Sensitivity of the cone to its geometry\n")
        md.append(f"No sensitivity folders found in `{_rel(sroot) if sroot else 'none'}`.\n")
    (out / "ranking_changes.md").write_text("\n".join(md))
    print(f"wrote {out}/ranking_changes.md")

    skill = long[long["metric"].isin(list(HIGHER_BETTER))]
    print(f"\n{long['model'].nunique()} methods x targets x trap groups: "
          f"{len(long)} rows; max |delta| over all metrics {long['delta'].abs().max():.6g}, "
          f"over the skill metrics {skill['delta'].abs().max():.6g}; "
          f"{len(summary)} ranking change(s) among the main methods")
    flags = rep.groupby("flag", sort=False)["model"].apply(list).to_dict()
    print("reproduction check: " + ("; ".join(f"{f} {len(v)} ({' '.join(v)})"
                                              for f, v in flags.items()) or "no learned model"))
    tab = tabs["HDHP"]
    show = tab.set_index(["trap_group", "label"])[
        [c for c in tab.columns if c.endswith(("_cylinder", "_cone"))]]
    with pd.option_context("display.width", 200):
        print(show.round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
