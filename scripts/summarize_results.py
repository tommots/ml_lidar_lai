#!/usr/bin/env python
"""Cross-domain results summary for a list of models.

For each requested model it collects the LAI-task metrics from both
evaluation domains and writes tidy + wide CSVs and grouped-bar figures:

    * synthetic  test              (runs/<prefix>_<model>*/eval/metrics.json)
    * ecosense   real forest       (.../ecosense_validation_*/summary.json)
                                     — three references: short-term DHP-LAI,
                                       litter-trap LAI, and long-term
                                       (harmonized) DHP-LAI

Reported metrics (harmonized across domains):
    R²(1:1)  = r2        accuracy about the identity line  -> uncalibrated skill
    R²(fit)  = fit_r2    variance explained by the OLS best-fit line (≈ r²)
                         -> calibrated skill (what a linear calibration achieves)
    MAE, RMSE            error magnitude, uncalibrated (domain-native units)
    MAE_fit, RMSE_fit    error magnitude after a slope+offset linear calibration
                         (mae_fit / rmse_fit) -> the calibrated counterparts
    slope    = fit_slope OLS slope (1.0 = perfectly scaled)
    bias                 mean(pred - truth)

Calibrated vs. uncalibrated is the paper's core comparison: report models against
Beer-Lambert like-for-like (uncalibrated vs uncalibrated, calibrated vs
calibrated). The same 2-parameter (slope+offset) calibration is applied to every
method including Beer-Lambert, which makes that baseline deliberately
conservative.

Models are colored by architecture family:
    Beer-Lambert (physics) · raw-point encoder · Random Forest ·
    hand-feature model · fusion

Output: runs/summary/<dataset>/ (dataset = the synthetic training set the
models share, e.g. foliage_max75).

Run with the project env:
    python \
        scripts/summarize_results.py
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from pathlib import Path

import pandas as pd
from dl_lidar_lai.training.metrics import regression_summary

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    import yaml
except Exception:                                    # pragma: no cover
    yaml = None

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"

# --------------------------------------------------------------------------- #
# architecture-family palette                                                  #
# --------------------------------------------------------------------------- #
GROUP_COLORS = {
    "Beer-Lambert (physics)": "#dd7e6b",
    "raw-point encoder":      "#9fc5e8",
    "Random Forest":          "#ffe599",
    "hand-feature model":     "#b6d7a8",
    "fusion":                 "#d9c2f0",
}
GROUP_ORDER = list(GROUP_COLORS)
EDGE = "#444444"

# short architecture label per resolved model.name
ARCH_LABEL = {
    "pointnet2_ssg":       "PN++",
    "pointnet2_ssg+fuse":  "PN++ fuse",
    "pointnet":            "PointNet",
    "kpconv":              "KPConv",
    "pointnext_s":         "PointNeXt",
    "voxel3d_cnn":         "Voxel-CNN",
    "feature_mlp":         "Feat-MLP",
    "random_forest":       "RF",
    "plot_gap":            "GapFrac",
    "beer_lambert":        "BL",
}

# domains / targets shown as small-multiple columns
DOMAINS = [
    ("synthetic", "total",   "Synthetic — total LAI"),
    ("ecosense",  "DHP",     "Ecosense — vs DHP-LAI (short-term)"),
    ("ecosense",  "LT",      "Ecosense — vs litter-trap"),
    ("ecosense",  "HDHP",    "Ecosense — vs DHP-LAI (long-term, uncal.)"),
]

# (domain, target) pairs that results_wide.csv carries beyond the figure columns above. The
# synthetic profile has its calibrated errors (MAE_fit, RMSE_fit) in every eval bundle
# (profile_overall), but results_long.csv has no calibrated errors at all, so without this
# they would reach neither CSV (the profile stays out of the figures).
WIDE_EXTRA = [("synthetic", "profile")]

METRIC_KEYS =("R2_1to1", "R2_fit", "MAE", "RMSE", "MAE_fit", "RMSE_fit",
               "slope", "bias")


# --------------------------------------------------------------------------- #
# model resolution                                                            #
# --------------------------------------------------------------------------- #
def _first(paths):
    paths = sorted(paths)
    return paths[0] if paths else None


# Glob for the ecosense evaluation sub-directory inside a run bundle. A run can
# hold several (different buffer / ground-cut / data vintage); narrow this with
# --eco-glob so every model is compared on the same ecosense evaluation, e.g.
#   --eco-glob 'ecosense_validation_*dtmz*'   (the 2026 per-sample-DTM data)
# Beer-Lambert consumes raw returns, so its directory name differs from the
# models' (srcraw_dtmz vs. srccut_dtmz_gridcut1m_res1m) — the glob must match both.
ECO_GLOB = "ecosense_validation_*"


def resolve_model(key: str, prefix: str) -> dict | None:
    """Locate the run directory and per-domain result files for one model key."""
    key = key.strip()
    low = key.lower().replace("-", "_")

    # ---- plot-scale gap-fraction baseline (dataset-independent) ----------- #
    # The physics baseline used in the paper: one LAI per (litter trap, date)
    # from a single Beer-Lambert inversion over the 10.9 m crown-buffer disk,
    # then converted to true LAI with (1 - alpha)/omega. Written by
    # scripts/run_plot_gap_baseline.py; see configs/ecosense.yaml
    # `baselines.plot_gap` for the constants and their justification. The
    # layered per-footprint `beer_lambert` entry below is kept so that summaries
    # that include it stay reproducible.
    if low in ("plot_gap", "plotgap", "gap_fraction", "gapfrac"):
        return {
            "key": key, "arch": "plot_gap", "group": "Beer-Lambert (physics)",
            "synth": None,
            "eco":  _first(glob.glob(str(RUNS / "ecosense_baselines/plot_gap/*/summary.json"))),
        }

    # ---- Beer-Lambert physics baseline (dataset-independent) -------------- #
    if low in ("beer_lambert", "bl", "beerlambert"):
        return {
            "key": key, "arch": "beer_lambert", "group": "Beer-Lambert (physics)",
            "synth": None,
            "eco":  _first(glob.glob(str(RUNS / f"ecosense_baselines/beer_lambert/{ECO_GLOB}/summary.json"))),
        }

    # ---- everything else: a run dir under runs/<prefix>_<key>* ------------ #
    rundir = None
    for d in glob.glob(str(RUNS / f"{prefix}_{key}*")):
        if os.path.isdir(d) and re.fullmatch(rf"{re.escape(prefix)}_{re.escape(key)}(_.*)?", os.path.basename(d)):
            rundir = d
            break
    if rundir is None:
        return None

    # baselines directory → the random-forest sub-run
    is_rf = False
    if os.path.basename(rundir).endswith("_baselines") or os.path.isdir(os.path.join(rundir, "random_forest")):
        rf = os.path.join(rundir, "random_forest")
        if os.path.isdir(rf):
            rundir = rf
            is_rf = True

    arch, group = _infer_arch_group(rundir, is_rf)
    return {
        "key": key, "arch": arch, "group": group,
        "synth": os.path.join(rundir, "eval", "metrics.json"),
        "eco":  _first(glob.glob(os.path.join(rundir, ECO_GLOB, "summary.json"))),
    }


def _infer_arch_group(rundir: str, is_rf: bool) -> tuple[str, str]:
    if is_rf:
        return "random_forest", "Random Forest"
    cfg_path = os.path.join(rundir, "config_resolved.yaml")
    name, fused = "pointnet2_ssg", False
    if yaml is not None and os.path.exists(cfg_path):
        try:
            cfg = yaml.safe_load(open(cfg_path))
            m = cfg.get("model", {}) or {}
            name = str(m.get("name", name)).lower()
            fused = bool(m.get("fuse_handcrafted", False))
        except Exception:
            pass
    if name == "pointnet2_ssg" and fused:
        return "pointnet2_ssg+fuse", "fusion"
    if name == "pointnet2_ssg":
        return "pointnet2_ssg", "raw-point encoder"
    if name in ("pointnet", "kpconv", "pointnext_s", "voxel3d_cnn"):
        return name, "raw-point encoder"
    if name in ("feature_mlp", "mlp_features"):
        return "feature_mlp", "hand-feature model"
    return name, "raw-point encoder"


# --------------------------------------------------------------------------- #
# metric extraction                                                           #
# --------------------------------------------------------------------------- #
def _harmonise(d: dict) -> dict:
    """Map a raw metric dict to the common metric names (None if absent)."""
    if not d:
        return {k: None for k in METRIC_KEYS} | {"pearson": None, "n": None}
    g = lambda k: (float(d[k]) if isinstance(d.get(k), (int, float)) else None)
    return {
        "R2_1to1": g("r2"), "R2_fit": g("fit_r2"),
        "MAE": g("mae"), "RMSE": g("rmse"),
        # calibrated (slope+offset linear calibration) error magnitudes
        "MAE_fit": g("mae_fit"), "RMSE_fit": g("rmse_fit"),
        "slope": g("fit_slope"), "bias": g("bias"),
        "pearson": g("pearson_r"), "n": g("n"),
    }


def _load(path):
    return json.load(open(path)) if path and os.path.exists(path) else None


# --------------------------------------------------------------------------- #
# calibrated-metric backfill                                                  #
# --------------------------------------------------------------------------- #
# Some eval bundles have no ``mae_fit``/``rmse_fit`` (and some also lack
# ``fit_r2``). Run bundles are the immutable record of a run and are not
# rewritten, so the missing values are recomputed here, on the fly, from the
# predictions stored next to the summary. Metrics are a pure function of the
# predictions, so this is exact — it reproduces what re-running the evaluator
# would write. For a bundle that stores the values, they are used and this is
# a no-op.

def _predictions_for(json_path, domain, target):
    """(pred, ref) for one (domain, target) from a bundle's stored predictions."""
    if not json_path:
        return None
    d = os.path.dirname(json_path)
    try:
        if domain == "synthetic" and target == "total":
            p = os.path.join(d, "predictions_total.csv")
            if not os.path.exists(p):
                return None
            df = pd.read_csv(p)
            return df["pred_total"].to_numpy(float), df["gt_total"].to_numpy(float)
        if domain == "ecosense":
            # short-term references share one file; the long-term harmonized DHP
            # series (HDHP) has its own predictions file (model_LAI vs HDHPLAI).
            if target == "HDHP":
                # Uncalibrated long-term series (woody-minimum subtraction only,
                # HDHP_sub). The slope-calibrated HDHPLAI variant is deliberately
                # not used — see the note on emit("ecosense", "HDHP", ...) below.
                p = os.path.join(d, "predictions_vs_harmonized_dhp_uncalibrated.csv")
                col = "HDHP_sub"
            else:
                p = os.path.join(d, "predictions_vs_groundtruth.csv")
                col = {"DHP": "DHPLAI", "LT": "LTLAI"}.get(target)
            if not (col and os.path.exists(p)):
                return None
            df = pd.read_csv(p)
            if col not in df.columns or "model_LAI" not in df.columns:
                return None
            return df["model_LAI"].to_numpy(float), df[col].to_numpy(float)
    except Exception as exc:                                    # pragma: no cover
        print(f"    ! backfill failed for {domain}:{target}: {exc}")
    return None


def _backfill(rec, json_path, domain, target):
    wanted = {"R2_fit": "fit_r2", "MAE_fit": "mae_fit", "RMSE_fit": "rmse_fit"}
    if all(rec.get(k) is not None for k in wanted):
        return
    pr = _predictions_for(json_path, domain, target)
    if pr is None:
        return
    m = regression_summary(*pr)
    for dst, src in wanted.items():
        v = m.get(src)
        if rec.get(dst) is None and v is not None and np.isfinite(v):
            rec[dst] = float(v)


def collect_rows(model: dict) -> list[dict]:
    rows = []

    def emit(domain, target, raw, json_path=None):
        rec = {"model": model["key"], "arch": model["arch"], "group": model["group"],
               "domain": domain, "target": target}
        rec.update(_harmonise(raw))
        _backfill(rec, json_path, domain, target)
        rows.append(rec)

    # synthetic
    syn = _load(model["synth"])
    if syn is not None:
        emit("synthetic", "total", syn.get("total"), model["synth"])
        prof = syn.get("profile_overall") or syn.get("profile")
        if prof:
            emit("synthetic", "profile", prof, model["synth"])

    # ecosense (three ground-truth references: short-term DHP & litter-trap,
    # plus the long-term harmonized DHP series `model_vs_HDHP`). All three carry
    # both R²(1:1) and R²(fit); the calibrated errors are the same 2-parameter
    # slope+offset used for every method (in-sample, descriptive).
    #
    # HDHP uses the uncalibrated long-term reference — `longterm_dhp
    # .uncalibrated.model_vs_HDHP`, i.e. the harmonized DHP after the
    # woody-minimum subtraction but before the through-origin slope calibration
    # onto the short-term in-situ scale. Scoring against the slope-calibrated
    # `HDHPLAI` would fold a fit-to-in-situ into the reference itself, so it is
    # excluded from the results and the paper.
    eco = _load(model["eco"])
    if eco is not None:
        emit("ecosense", "DHP", eco.get("model_vs_DHPLAI"), model["eco"])
        emit("ecosense", "LT", eco.get("model_vs_LTLAI"), model["eco"])
        emit("ecosense", "HDHP",
             ((eco.get("longterm_dhp") or {}).get("uncalibrated") or {})
             .get("model_vs_HDHP"), model["eco"])

    return rows


# --------------------------------------------------------------------------- #
# palette CVD sanity check (node validator unavailable → minimal python check) #
# --------------------------------------------------------------------------- #
def _srgb_to_lab(hexc):
    r, g, b = (int(hexc[i:i + 2], 16) / 255 for i in (1, 3, 5))
    def lin(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = lin(r), lin(g), lin(b)
    x = r * 0.4124 + g * 0.3576 + b * 0.1805
    y = r * 0.2126 + g * 0.7152 + b * 0.0722
    z = r * 0.0193 + g * 0.1192 + b * 0.9505
    xn, yn, zn = 0.95047, 1.0, 1.08883
    def f(t):
        return t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116
    fx, fy, fz = f(x / xn), f(y / yn), f(z / zn)
    return (116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz))


def _deuter(hexc):
    """Crude deuteranopia simulation, then Lab — enough for a separation floor."""
    r, g, b = (int(hexc[i:i + 2], 16) / 255 for i in (1, 3, 5))
    R = 0.625 * r + 0.375 * g
    G = 0.7 * r + 0.3 * g
    B = 0.3 * g + 0.7 * b
    h = "#%02x%02x%02x" % tuple(int(max(0, min(1, c)) * 255) for c in (R, G, B))
    return _srgb_to_lab(h)


def check_palette(colors: list[str]) -> None:
    print("palette CVD separation (deuteranopia, CIE76 ΔE; floor ~12):")
    labs = [_deuter(c) for c in colors]
    ok = True
    for i in range(len(colors)):
        for j in range(i + 1, len(colors)):
            de = sum((a - b) ** 2 for a, b in zip(labs[i], labs[j])) ** 0.5
            if de < 12:
                ok = False
                print(f"  low ΔE={de:5.1f} between {colors[i]} & {colors[j]}")
    print("  -> all adjacent pairs pass" if ok else
          "  -> some pairs below floor; identity is ALSO carried by legend, "
          "x-axis labels and bar value labels (secondary encoding).")


# --------------------------------------------------------------------------- #
# figures                                                                     #
# --------------------------------------------------------------------------- #
def _panel(ax, models, rows_by_md, domain, target, metric, ref=None,
           share_lo=None, share_hi=None):
    xs, vals, cols, labs = [], [], [], []
    for i, m in enumerate(models):
        r = rows_by_md.get((m["key"], domain, target))
        v = r.get(metric) if r else None
        xs.append(i)
        vals.append(v if v is not None else np.nan)
        cols.append(GROUP_COLORS[m["group"]])
        labs.append(f"{m['key']}\n{ARCH_LABEL.get(m['arch'], m['arch'])}")
    vals = np.array(vals, dtype=float)
    ax.bar(xs, np.nan_to_num(vals, nan=0.0), color=cols, edgecolor=EDGE, lw=0.8,
           width=0.72)
    if ref is not None:
        ax.axhline(ref, color="#888", lw=1.0, ls="--", zorder=0)
    ax.axhline(0, color="#bbb", lw=0.6, zorder=0)
    ax.set_xticks(xs)
    ax.set_xticklabels(labs, fontsize=6.8, rotation=35, ha="right",
                       rotation_mode="anchor")
    ax.tick_params(axis="y", labelsize=7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    finite = vals[np.isfinite(vals)]
    if share_lo is not None:
        ax.set_ylim(share_lo, share_hi)
    else:
        # explicit per-panel limits so 0 and any reference line stay in view
        cand_lo = [0.0] + ([ref] if ref is not None else [])
        cand_hi = [0.0] + ([ref] if ref is not None else [])
        if finite.size:
            cand_lo.append(float(finite.min()))
            cand_hi.append(float(finite.max()))
        lo, hi = min(cand_lo), max(cand_hi)
        pad = 0.15 * (hi - lo if hi > lo else 1.0)
        ax.set_ylim(lo - pad, hi + pad)
    for x, v in zip(xs, vals):
        if not np.isfinite(v):
            ax.text(x, 0, "n/a", ha="center", va="bottom", fontsize=6,
                    color="#999", rotation=90)
            continue
        off = 0.02 * (ax.get_ylim()[1] - ax.get_ylim()[0])
        ax.text(x, v + (off if v >= 0 else -off), f"{v:.2f}", ha="center",
                va="bottom" if v >= 0 else "top", fontsize=6.2)


def _legend(fig, groups_present):
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=GROUP_COLORS[g], edgecolor=EDGE, label=g)
               for g in GROUP_ORDER if g in groups_present]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.005))


def make_metric_figure(models, rows_by_md, metrics, titles, refs, shares,
                       fig_title, outstem, pair_share=None):
    """``pair_share``: row-index tuples whose y-limits are synced *per column*.

    Used to put an uncalibrated metric row and its calibrated counterpart on the
    same scale within a domain, so the effect of the calibration is readable.
    Row-wide sharing (``shares``) cannot do this because the error units are
    domain-native and differ between columns.
    """
    nrow, ncol = len(metrics), len(DOMAINS)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.0 * nrow + 0.6),
                             squeeze=False)
    for ri, metric in enumerate(metrics):
        # optional shared y across the row (dimensionless metrics only)
        lo = hi = None
        if shares[ri]:
            allv = [rows_by_md[k].get(metric) for k in rows_by_md
                    if rows_by_md[k].get(metric) is not None]
            allv = [v for k, v in
                    [((m["key"], d, t), rows_by_md.get((m["key"], d, t), {}).get(metric))
                     for m in models for (d, t, _) in DOMAINS]
                    if v is not None]
            if allv:
                lo, hi = min(allv + [0.0]), max(allv + [0.0])
                pad = 0.12 * (hi - lo + 1e-6)
                lo, hi = lo - pad, hi + pad
        for ci, (domain, target, dtitle) in enumerate(DOMAINS):
            ax = axes[ri][ci]
            _panel(ax, models, rows_by_md, domain, target, metric,
                   ref=refs[ri], share_lo=lo, share_hi=hi)
            if ri == 0:
                ax.set_title(dtitle, fontsize=10, fontweight="bold")
            if ci == 0:
                ax.set_ylabel(titles[ri], fontsize=10, fontweight="bold")
    # put paired rows (e.g. MAE uncalibrated / MAE calibrated) on a common y per
    # column, so the calibration effect is directly comparable within a domain
    for pair in (pair_share or ()):
        for ci in range(ncol):
            lims = [axes[ri][ci].get_ylim() for ri in pair]
            lo, hi = min(l[0] for l in lims), max(l[1] for l in lims)
            for ri in pair:
                axes[ri][ci].set_ylim(lo, hi)
    fig.suptitle(fig_title, fontsize=14, fontweight="bold", y=0.995)
    groups_present = {m["group"] for m in models}
    _legend(fig, groups_present)
    fig.tight_layout(rect=(0, 0.04, 1, 0.98))
    for ext in ("png", "pdf"):
        fig.savefig(f"{outstem}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", outstem + ".png / .pdf")


# --------------------------------------------------------------------------- #
# CSV writers                                                                 #
# --------------------------------------------------------------------------- #
def write_long_csv(rows, path):
    import csv
    cols = ["model", "arch", "group", "domain", "target",
            "R2_1to1", "R2_fit", "MAE", "RMSE", "slope", "bias", "pearson", "n"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c) for c in cols})
    print("wrote", path)


def write_wide_csv(rows, models, path):
    """One row per model; columns = <domain>/<target>/<metric>."""
    import csv
    by = {(r["model"], r["domain"], r["target"]): r for r in rows}
    dt = [(d, t) for (d, t, _) in DOMAINS] + WIDE_EXTRA
    header = ["model", "arch", "group"]
    for d, t in dt:
        for mk in METRIC_KEYS:
            header.append(f"{d}:{t}:{mk}")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for m in models:
            row = [m["key"], m["arch"], m["group"]]
            for d, t in dt:
                r = by.get((m["key"], d, t))
                for mk in METRIC_KEYS:
                    v = r.get(mk) if r else None
                    row.append("" if v is None else round(v, 4))
            w.writerow(row)
    print("wrote", path)


# --------------------------------------------------------------------------- #
# main                                                                        #
# --------------------------------------------------------------------------- #
DEFAULT_MODELS = ["plot_gap", "exp10", "exp10a", "exp10b", "exp10c",
                  "exp10d", "exp10e", "exp10f", "exp10g"]


def main():
    global ECO_GLOB
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="foliage_max75",
                    help="synthetic training set shared by the models "
                         "(= run-dir prefix and output subfolder)")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS,
                    help="model keys to summarize")
    ap.add_argument("--outdir", default=str(RUNS / "summary"),
                    help="base output dir; results land in <outdir>/<dataset>/")
    ap.add_argument("--eco-glob", default=ECO_GLOB,
                    help="glob for the ecosense evaluation sub-dir inside each run "
                         "bundle; narrow it when a run holds several evaluations so "
                         "all models (and Beer-Lambert) are compared on the same one")
    args = ap.parse_args()
    ECO_GLOB = args.eco_glob

    outdir = Path(args.outdir) / args.dataset
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"dataset={args.dataset}  models={args.models}")
    models, all_rows = [], []
    for key in args.models:
        m = resolve_model(key, args.dataset)
        if m is None:
            print(f"  !! could not resolve model {key!r} — skipped")
            continue
        rows = collect_rows(m)
        found = sorted({(r["domain"], r["target"]) for r in rows})
        print(f"  {key:14s} [{m['group']:22s}] domains: {found}")
        models.append(m)
        all_rows.extend(rows)

    if not models:
        raise SystemExit("no models resolved")

    check_palette([GROUP_COLORS[g] for g in GROUP_ORDER
                   if g in {m['group'] for m in models}])

    rows_by_md = {(r["model"], r["domain"], r["target"]): r for r in all_rows}

    write_long_csv(all_rows, outdir / "results_long.csv")
    write_wide_csv(all_rows, models, outdir / "results_wide.csv")

    # figure 1 — skill: R²(1:1) and R²(fit), dimensionless → shared y per row
    make_metric_figure(
        models, rows_by_md,
        metrics=["R2_1to1", "R2_fit"],
        titles=["R²  (1:1 line)\n= accuracy", "R²  (OLS fit)\n= correlation"],
        refs=[None, None], shares=[False, True],
        fig_title=f"{args.dataset} — variance explained (R²): accuracy vs. correlation",
        outstem=str(outdir / "fig_r2"))

    # figure 2 — error magnitude, uncalibrated (1:1) vs. calibrated (linear fit).
    # Units are domain-native → no row sharing; instead each metric is paired with
    # its calibrated counterpart on a common y per column.
    make_metric_figure(
        models, rows_by_md,
        metrics=["MAE", "MAE_fit", "RMSE", "RMSE_fit"],
        titles=["MAE — uncalibrated\n(domain units)",
                "MAE — calibrated\n(domain units)",
                "RMSE — uncalibrated\n(domain units)",
                "RMSE — calibrated\n(domain units)"],
        refs=[None, None, None, None], shares=[False, False, False, False],
        pair_share=[(0, 1), (2, 3)],
        fig_title=(f"{args.dataset} — error magnitude, uncalibrated vs. calibrated "
                   f"(units differ per domain)"),
        outstem=str(outdir / "fig_error"))

    # figure 3 — calibration: slope (ref 1) and bias (ref 0)
    make_metric_figure(
        models, rows_by_md,
        metrics=["slope", "bias"],
        titles=["OLS slope\n(1 = well scaled)", "bias\nmean(pred − truth)"],
        refs=[1.0, 0.0], shares=[False, False],
        fig_title=f"{args.dataset} — calibration (slope → 1, bias → 0)",
        outstem=str(outdir / "fig_calibration"))

    print("\nDone. Outputs in", outdir)


if __name__ == "__main__":
    main()
