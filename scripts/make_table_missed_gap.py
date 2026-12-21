#!/usr/bin/env python
"""Missed-gap correction of Zeng et al. (2026) applied to the gap-fraction baseline.

The paper's gap-fraction baseline (scripts/run_plot_gap_baseline.py) follows Zeng et
al. (2026, RSE 344:115512) Eqs. 1-2 but does not apply their correction for canopy
gaps smaller than the laser footprint (Eqs. 3-15). This generator applies it to all
912 canopy cylinders (24 litter traps x 38 flights) and scores every variant exactly
as the paper scores the baseline, for the appendix (app:baseline-zeng).

Correction per cylinder (Zeng et al. 2026)
------------------------------------------
    F(lam; L, W) = (1 + L lam/W) exp(-L (1 + lam/W))                Eq. 3
    F_c(lam_f; L_c, W_c) = Gap_first,   L_c in [0, 9]                Eqs. 5, 8, 9
    F_l(R lam_f; L_l, W_l) = Gap - Gap_first                         Eqs. 6, 10
    R = 1 - N2/N1,  NPQI = N_>=2^2 / (N1 N2),  w = max(1 - NPQI, 0)  Eqs. 11, 13, 14
    Gap_c = Gap (F_m(0) / F_m(lam_f))^w,   F_m = F_c + F_l           Eqs. 4, 15
then PAI_eff = -ln(Gap_c)/k and LAI = (1 - alpha)/Omega PAI_eff, unchanged. F is
strictly decreasing in L, so each fit is a bracketed root (bisection). F(0) = e^-L is
the maximum of F, so F_m(0)/F_m(lam_f) >= 1: the correction can only lower LAI.

What the point cloud cannot supply, and how it is set here
----------------------------------------------------------
    lam_f  footprint diameter. Primary: 0.042 m, the equal-area diameter of the
           2.4 cm x 7.2 cm footprint reported for these flights at 60 m (Gassilloud
           et al. 2026). Bracket: 0.021 m, the beam divergence alone (0.2 x 0.6 mrad)
           times 60 m, as Zeng et al. derive their footprints.
    W_l    foliage element width. Zeng et al. tuned it against LAI-2200 to 0.10-0.12 m
           (their leaves measure 0.05 m). Primary: 0.11 m. Bracket: 0.05 m, a single
           beech leaf.
    W_c    crown width, 3.04 m (Zeng et al.). Immaterial at this footprint; the 6 m and
           10 m variants show it.
    Eq. 15 evaluated as printed, F_m(lam_f) = F_c(lam_f) + F_l(lam_f) ("printed"). The
           alternative reading at the threshold R lam_f to which L_l is fitted
           ("threshold": F_m = F_c(lam_f) + F_l(R lam_f) = Gap) gives a smaller change.

Inputs (read-only)
------------------
    configs/ecosense.yaml, data/validation/ecosense/cubes_littertraps_ext28 (LAS cubes)
    runs/ecosense_baselines/plot_gap/<bundle>/predictions_per_sample.csv and
    runs/ecosense_mixed_conifer_traps/plot_gap/predictions_per_sample.csv
        the baseline per cylinder: the extraction must reproduce N_total, N_ground,
        Gap and theta of every cylinder exactly
    runs/summary/exp14_17/trap_groups/reference/ and results_groups_long.csv
        the paper's references and baseline scores (scripts/make_table_trap_groups.py):
        the uncorrected variant must reproduce the baseline's rows

Outputs (--out, default runs/summary/exp14_17/trap_groups/missed_gap/)
---------------------------------------------------------------
    counts_per_plot.csv          return statistics per cylinder
    per_plot.csv                 w, R, NPQI, L_c, L_l, F_m(0)/F_m(lam_f), LAI per variant
    delta_by_season.csv          change in LAI per variant, trap group and season
    scores.csv                   metrics per variant, trap group and reference
    bias_by_season.csv           bias against HDHP-LAI per season, uncorrected and primary
    table_missed_gap.{csv,tex}   the appendix table
    wl_sweep.csv                 HDHP-LAI scores vs W_l (5-200 mm) for three footprints:
                                 Zeng et al. chose W_l by minimum error against their
                                 reference; here the error falls toward no correction
    summary.json                 the numbers the text quotes

Seasons by acquisition month: May-Sep (foliated; NPQI < 1 at every trap on every such
flight), Dec-Mar (leafless; NPQI >= 1 at every trap), the rest transition.

Run with the project env (~2 min; --reuse-counts skips the ~90 s cube pass):
    python scripts/make_table_missed_gap.py
(scripts/make_paper_v2_appendix.py missedgap runs it for the second generation.)

The uncalibrated errors print as MAE_{1:1} and RMSE_{1:1}, next to MAE_fit and RMSE_fit.
2026-12-14: floats are written [htbp] instead of [H] (no part-empty pages; placeins keeps every float in its section).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO / "src", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import make_table_trap_groups as MT                               # noqa: E402
from ml_lidar_lai.utils.config import load_config                 # noqa: E402
from ml_lidar_lai.validation.dtm import load_dtm_from_cfg, transform_xy  # noqa: E402
from ml_lidar_lai.validation.plot_gap_baseline import (            # noqa: E402
    make_plot_gap_baseline, select_plot,
)
from run_plot_gap_baseline import build_tasks                      # noqa: E402

CFG = REPO / "configs" / "ecosense.yaml"
TG = REPO / "runs" / "summary" / "exp14_17" / "trap_groups"
DEFAULT_OUT = TG / "missed_gap"
BASELINE_PER_SAMPLE = (MT.PLOT_GAP_BUNDLE / "predictions_per_sample.csv",
                       MT.DEFAULT_PRED / "plot_gap" / "predictions_per_sample.csv")
FACTOR = MT.PLOT_GAP_FACTOR                         # (1 - 0.35) / 0.85
G = 0.5
LC_MAX, LL_MAX = 9.0, 9.0                           # Zeng et al. Sect. 2.5 and Appendix A

LAM_REPORTED = np.sqrt(0.024 * 0.072)               # 0.0416 m, Gassilloud et al. 2026
LAM_DIVERGENCE = 60.0 * np.sqrt(0.2e-3 * 0.6e-3)    # 0.0208 m
LAM_1E2 = 60.0 * np.sqrt(0.34e-3 * 1.02e-3)          # 0.0353 m, divergence at 1/e2
WL_SWEEP = np.round(np.concatenate([np.arange(0.005, 0.05, 0.005),
                                    np.arange(0.05, 0.2001, 0.01)]), 4)
# name -> (lam_f [m], W_l [m], W_c [m], reading); "published" is the primary variant
VARIANTS = {
    "published": (LAM_REPORTED, 0.11, 3.04, "printed"),
    "published_threshold": (LAM_REPORTED, 0.11, 3.04, "threshold"),
    "divergence_footprint": (LAM_DIVERGENCE, 0.11, 3.04, "printed"),
    "divergence_footprint_threshold": (LAM_DIVERGENCE, 0.11, 3.04, "threshold"),
    "single_leaf": (LAM_REPORTED, 0.05, 3.04, "printed"),
    "single_leaf_threshold": (LAM_REPORTED, 0.05, 3.04, "threshold"),
    "shoot": (LAM_REPORTED, 0.03, 3.04, "printed"),
    "shoot_threshold": (LAM_REPORTED, 0.03, 3.04, "threshold"),
    "crown_6m": (LAM_REPORTED, 0.11, 6.0, "printed"),
    "crown_10m": (LAM_REPORTED, 0.11, 10.0, "printed"),
}
TABLE_ROWS = (("uncorrected", "Not applied"), ("published", "Reported footprint"),
              ("divergence_footprint", "Divergence-only footprint"),
              ("single_leaf", "Single-leaf element width"))
METRIC_KEYS = ("n", "n_traps", "r2", "mae", "rmse", "bias", "fit_r2", "mae_fit", "rmse_fit")
SEASON = {5: "May-Sep", 6: "May-Sep", 7: "May-Sep", 8: "May-Sep", 9: "May-Sep",
          12: "Dec-Mar", 1: "Dec-Mar", 2: "Dec-Mar", 3: "Dec-Mar"}

log = logging.getLogger("missed_gap")


# --------------------------------------------------------------------------- #
# return statistics per cylinder (the baseline's own plot selection)          #
# --------------------------------------------------------------------------- #
_W: dict = {}


def _init(cfg_path: str) -> None:
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    _W["dtm"], _W["dtm_crs"] = load_dtm_from_cfg(cfg)
    _W["cubes_crs"] = cfg["ecosense"].get("cubes_crs", "EPSG:25832")
    _W["model"] = make_plot_gap_baseline(cfg.get("baselines", {}) or {})


def _process(task: tuple) -> dict:
    """Counts of one cylinder, selected exactly as run_plot_gap_baseline._process_cube."""
    las_path, lt, date, cx, cy = task
    import laspy

    m = _W["model"]
    las = laspy.read(las_path)
    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    mask = select_plot(x, y, cx, cy, m.plot_radius_m)
    xs, ys = transform_xy(x[mask], y[mask], _W["cubes_crs"], _W["dtm_crs"])
    z = np.asarray(las.z, dtype=np.float64)[mask] - _W["dtm"].sample(xs, ys)
    if "scan_angle_rank" in las.point_format.dimension_names:
        sa = np.asarray(las.scan_angle_rank, dtype=np.float64)[mask]
    else:                                         # LAS 1.4: 0.006 deg steps
        sa = np.asarray(las.scan_angle, dtype=np.float64)[mask] * 0.006
    rn = np.asarray(las.return_number, dtype=np.int16)[mask]
    keep = np.isfinite(z)
    if m.max_height_m is not None:                # PlotGapBaseline.invert
        keep &= np.where(np.isfinite(z), z, np.inf) <= float(m.max_height_m)
    z, sa, rn = z[keep], sa[keep], rn[keep]
    ground = z < m.ground_threshold_m
    row = {"lt": lt, "date": date, "n_total": int(z.size), "n_ground": int(ground.sum()),
           "gap": float(ground.mean()), "theta_deg": float(np.mean(np.abs(sa))),
           "n_ground_first": int((ground & (rn == 1)).sum())}
    for k in range(1, 6):
        row[f"N{k}"] = int((rn == k).sum())
    row["N_ge2"] = int((rn >= 2).sum())
    return row


def extract_counts(workers: int) -> pd.DataFrame:
    cfg = yaml.safe_load(CFG.read_text())
    tasks = build_tasks(cfg, Path(cfg["ecosense"]["cubes_root"]), cfg["ecosense"]["litter_traps"])
    log.warning("reading %d cylinders (%d traps x %d flights)", len(tasks),
                len({t[1] for t in tasks}), len({t[2] for t in tasks}))
    t0 = time.perf_counter()
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(str(CFG),)) as ex:
        rows = list(ex.map(_process, tasks, chunksize=1))
    log.warning("  done in %.0f s", time.perf_counter() - t0)
    return pd.DataFrame(rows).sort_values(["lt", "date"]).reset_index(drop=True)


def check_counts(c: pd.DataFrame) -> dict:
    """N_total, N_ground, Gap and theta must equal the baseline's, cylinder for cylinder."""
    ref = pd.concat([pd.read_csv(p) for p in BASELINE_PER_SAMPLE], ignore_index=True)
    j = c.merge(ref[["lt", "date", "n_total", "n_ground", "gap_fraction", "scan_zenith_deg"]],
                on=["lt", "date"], how="outer", suffixes=("", "_ref"), indicator=True)
    if len(j) != 912 or (j["_merge"] != "both").any():
        raise SystemExit("cylinder sets differ from the baseline bundles")
    n_bad = int((j["n_total"] != j["n_total_ref"]).sum() + (j["n_ground"] != j["n_ground_ref"]).sum())
    d_gap = float(np.abs(j["gap"] - j["gap_fraction"]).max())
    d_theta = float(np.abs(j["theta_deg"] - j["scan_zenith_deg"]).max())
    if n_bad or d_gap > 1e-12 or d_theta > 1e-9:
        raise SystemExit(f"counts do not reproduce the baseline ({n_bad}, {d_gap:.1e}, {d_theta:.1e})")
    if ((c["N1"] + c["N_ge2"]) != c["n_total"]).any():
        raise SystemExit("return numbers do not add up to N_total")
    return {"cylinders": int(len(j)), "count_mismatches": n_bad, "max_abs_dgap": d_gap,
            "max_abs_dtheta_deg": d_theta}


# --------------------------------------------------------------------------- #
# the correction                                                              #
# --------------------------------------------------------------------------- #
def F(lam, L, W):
    """Cumulative gap fraction of gaps larger than lam (Zeng et al. 2026, Eq. 3)."""
    u = np.asarray(lam, float) / np.asarray(W, float)
    L = np.asarray(L, float)
    return (1.0 + L * u) * np.exp(-L * (1.0 + u))


def solve_L(target, lam, W, L_max, iters=200):
    """L in [0, L_max] with F(lam; L, W) = target; clamped to a bound if out of reach."""
    target = np.asarray(target, float)
    lo, hi = np.zeros_like(target), np.full_like(target, L_max)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        above = F(lam, mid, W) > target           # F decreasing in L: the root lies above mid
        lo, hi = np.where(above, mid, lo), np.where(above, hi, mid)
    L = np.where(target >= 1.0, 0.0, 0.5 * (lo + hi))
    return np.where(np.isfinite(target), L, np.nan)


def correct(c: pd.DataFrame, lam_f, W_l, W_c, reading) -> dict:
    gap = c["gap"].to_numpy(float)
    gap_first = (c["n_ground_first"] / c["N1"]).to_numpy(float)
    n1, n2, nge2 = (c[k].to_numpy(float) for k in ("N1", "N2", "N_ge2"))
    R = 1.0 - n2 / n1
    npqi = nge2 ** 2 / (n1 * n2)
    w = np.maximum(1.0 - npqi, 0.0)
    L_c = solve_L(gap_first, lam_f, W_c, LC_MAX)
    L_l = solve_L(np.maximum(gap - gap_first, 0.0), R * lam_f, W_l, LL_MAX)
    lam_l = lam_f if reading == "printed" else R * lam_f
    ratio = (np.exp(-L_c) + np.exp(-L_l)) / (F(lam_f, L_c, W_c) + F(lam_l, L_l, W_l))
    gap_c = gap * ratio ** w
    k = G / np.cos(np.radians(c["theta_deg"].to_numpy(float)))
    pai = -np.log(np.clip(gap_c, 1e-4, 1.0)) / k
    return {"gap_first": gap_first, "R": R, "NPQI": npqi, "w": w, "L_c": L_c, "L_l": L_l,
            "ratio": ratio, "pai_eff": pai, "lai": FACTOR * pai,
            "at_bound": bool(((L_c >= LC_MAX - 1e-9) | (L_l >= LL_MAX - 1e-9)).any())}


# --------------------------------------------------------------------------- #
# scoring: the paper's pairing (make_table_trap_groups.score_method)          #
# --------------------------------------------------------------------------- #
def score(c, lai, pai, groups, refs, cfg):
    pld = c[["lt", "date"]].copy()
    pld["model_LAI"], pld["pai_eff"] = lai, pai
    rows, pairs = MT.score_method(MT.METHOD["plot_gap"], pld, groups, refs, cfg)
    rows = [r for r in rows if r["woody_variant"] == "mean (primary)"]
    return rows, pairs


def check_scores(rows) -> float:
    paper = pd.read_csv(TG / "results_groups_long.csv")
    paper = paper[(paper["model"] == "plot_gap") & (paper["woody_variant"] == "mean (primary)")]
    worst = 0.0
    for r in rows:
        q = paper[(paper["trap_group"] == r["trap_group"]) & (paper["target"] == r["target"])]
        if len(q) != 1:
            raise SystemExit(f"no published baseline row for {r['trap_group']} {r['target']}")
        for k in MT.RAW_KEYS:
            a, b = float(r[k]), float(q[k].iloc[0])
            worst = max(worst, abs(a - b) / max(1.0, abs(b)))
    if worst > 1e-5:                               # results_groups_long stores %.6g
        raise SystemExit(f"uncorrected scores do not reproduce the baseline ({worst:.1e})")
    return worst


def season_of(dates: pd.Series) -> pd.Series:
    return dates.str[5:7].astype(int).map(SEASON).fillna("transition")


# --------------------------------------------------------------------------- #
def tex_table(t: pd.DataFrame, n_on: dict) -> str:
    """The appendix table; n_on holds the May-Sep counts (dates, cylinders per group)."""
    def f(v, d=2):
        s = f"{v:.{d}f}"
        return f"${s}$" if s.startswith("-") else s
    lines = []
    for _, r in t.iterrows():
        if r["variant"] == "uncorrected":
            cells = ["--"] * 4
        else:
            cells = [f"{100 * r['lam_f_m']:.1f}", f"{100 * r['W_l_m']:.0f}",
                     f(r["dlai_dec"]), f(r["dlai_con"])]
        cells += [f(r["r2"], 3), f(r["mae"]), f(r["bias"]), f(r["fit_r2"], 3), f(r["mae_fit"])]
        lines.append(f"{r['label']} & " + " & ".join(cells) + r" \\")
    body = "\n".join(lines)
    return rf"""\begin{{table}}[htbp]
\centering
\small
\caption{{Gap-fraction baseline against HDHP-LAI at ECOSENSE over all $24$ reference positions ($n=600$, $25$ dates), without and with the missed-gap correction of \citet{{Zeng2026}}, computed with a crown width of $3.04$\,m. With every input set the correction lowers the uncalibrated agreement and slightly raises the calibrated $R^2_\text{{fit}}$. $\lambda_f$ is the footprint diameter and $W_l$ the foliage element width. $\Delta$LAI is the mean change of the predicted LAI over the ${n_on['dates']}$ acquisitions from May to September at the $15$ deciduous (${n_on['deciduous']}$ canopy cylinders) and the $9$ mixed/coniferous positions (${n_on['mixed_conifer']}$ canopy cylinders), in LAI units. Bias is mean(prediction $-$ reference) in LAI units.}}
\label{{tab:missedgap}}
% source: runs/summary/exp14_17/trap_groups/missed_gap/table_missed_gap.csv, from scripts/make_table_missed_gap.py
\setlength{{\tabcolsep}}{{4pt}}
\resizebox{{\ifdim\width>\linewidth\linewidth\else\width\fi}}{{!}}{{%
\begin{{tabular}}{{lccccccccc}}
\toprule
 & & & \multicolumn{{2}}{{c}}{{$\Delta$LAI, May--September}} & \multicolumn{{3}}{{c}}{{Uncalibrated}} & \multicolumn{{2}}{{c}}{{Calibrated}} \\
\cmidrule(lr){{4-5}}\cmidrule(lr){{6-8}}\cmidrule(lr){{9-10}}
Correction & $\lambda_f$ (cm) & $W_l$ (cm) & Deciduous & Mixed/coniferous & $R^2_{{1:1}}$ & $\mathrm{{MAE}}_{{1:1}}$ & Bias & $R^2_\text{{fit}}$ & $\mathrm{{MAE}}_\text{{fit}}$ \\
\midrule
{body}
\bottomrule
\end{{tabular}}}}
\end{{table}}
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--reuse-counts", action="store_true",
                    help="read <out>/counts_per_plot.csv instead of the cubes")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    counts_csv = out / "counts_per_plot.csv"
    c = pd.read_csv(counts_csv) if args.reuse_counts else extract_counts(args.workers)
    c_check = check_counts(c)
    if not args.reuse_counts:
        c.to_csv(counts_csv, index=False, float_format="%.17g")
    c["season"] = season_of(c["date"])

    cfg = load_config(str(CFG))
    groups = MT.trap_groups(cfg)
    grp = {t: g for g in ("deciduous", "mixed_conifer") for t in groups[g]}
    c["group"] = c["lt"].map(grp)
    refs = {"hdhp": pd.read_csv(TG / "reference" / "reference_hdhp_long.csv"),
            "dhp": pd.read_csv(TG / "reference" / "reference_dhp_shortterm.csv")}

    k = G / np.cos(np.radians(c["theta_deg"]))
    pai0 = -np.log(np.clip(c["gap"], 1e-4, 1.0)) / k
    lai0 = FACTOR * pai0
    base = pd.read_csv(TG / "predictions_per_lt_date" / "plot_gap.csv")
    jb = c[["lt", "date"]].assign(lai0=lai0).merge(base, on=["lt", "date"], validate="one_to_one")
    d_lai0 = float(np.abs(jb["lai0"] - jb["model_LAI"]).max())
    if len(jb) != 912 or d_lai0 > 1e-5:              # predictions_per_lt_date stores %.7g
        raise SystemExit(f"uncorrected LAI does not reproduce the baseline ({d_lai0:.1e})")

    rows0, pairs0 = score(c, lai0.to_numpy(), pai0.to_numpy(), groups, refs, cfg)
    s_check = check_scores(rows0)

    scores = [{"variant": "uncorrected", **{k2: r[k2] for k2 in ("trap_group", "target")},
               **{m: r[m] for m in METRIC_KEYS}} for r in rows0]
    per_plot = c[["lt", "date", "group", "season", "gap", "theta_deg"]].copy()
    per_plot["lai_uncorrected"] = lai0
    deltas, results, any_bound = [], {}, False
    for name, (lam_f, W_l, W_c, reading) in VARIANTS.items():
        r = correct(c, lam_f, W_l, W_c, reading)
        any_bound |= r["at_bound"]
        results[name] = r
        if name == "published":
            for key in ("gap_first", "R", "NPQI", "w", "L_c", "L_l", "ratio"):
                per_plot[key] = r[key]
        per_plot[f"lai_{name}"] = r["lai"]
        rows, _ = score(c, r["lai"], r["pai_eff"], groups, refs, cfg)
        scores += [{"variant": name, "lam_f_m": lam_f, "W_l_m": W_l, "W_c_m": W_c,
                    "reading": reading, "trap_group": x["trap_group"], "target": x["target"],
                    **{m: x[m] for m in METRIC_KEYS}} for x in rows]
        dl = r["lai"] - lai0.to_numpy()
        for g in ("all", "deciduous", "mixed_conifer"):
            for s in ("May-Sep", "transition", "Dec-Mar"):
                sel = (c["season"] == s).to_numpy()
                if g != "all":
                    sel = sel & (c["group"] == g).to_numpy()
                deltas.append({"variant": name, "trap_group": g, "season": s,
                               "n_cylinders": int(sel.sum()),
                               "lai_uncorrected_mean": float(lai0[sel].mean()),
                               "dlai_mean": float(dl[sel].mean()),
                               "dlai_min": float(dl[sel].min()), "dlai_max": float(dl[sel].max()),
                               "dlai_rel_mean_pct": float(100 * (dl[sel] / lai0[sel]).mean()),
                               "w_mean": float(r["w"][sel].mean()),
                               "share_w_zero": float((r["w"][sel] == 0).mean())})
    if any_bound:
        log.warning("note: some L_c or L_l fit reached its bound")
    scores = pd.DataFrame(scores)
    deltas = pd.DataFrame(deltas)

    # bias against HDHP-LAI per season on the scored pairs, uncorrected and the table variants
    bias = []
    pair_sets = [("uncorrected", pairs0)]
    for v in ("published", "divergence_footprint", "single_leaf", "published_threshold",
              "divergence_footprint_threshold"):
        pair_sets.append((v, score(c, results[v]["lai"], results[v]["pai_eff"],
                                   groups, refs, cfg)[1]))
    for g in ("all", "deciduous", "mixed_conifer"):
        for label, pairs in pair_sets:
            ph = pairs[(g, "HDHP")].dropna(subset=["HDHP_sub", "model_LAI"]).copy()
            ph["season"] = season_of(ph["date"].astype(str))
            for s, q in ph.groupby("season"):
                e = q["model_LAI"] - q["HDHP_sub"]
                bias.append({"variant": label, "trap_group": g, "season": s, "n": len(q),
                             "n_dates": int(q["date"].nunique()), "bias": float(e.mean()),
                             "mae": float(e.abs().mean())})
    bias = pd.DataFrame(bias)

    # W_l sweep against HDHP-LAI, Eq. 15 as printed and at the threshold, W_c = 3.04 m
    sweep = []
    for lk, lam in (("divergence", LAM_DIVERGENCE), ("divergence_1e2", LAM_1E2),
                    ("reported", LAM_REPORTED)):
        for W_l in WL_SWEEP:
            for reading in ("printed", "threshold"):
                r = correct(c, lam, W_l, 3.04, reading)
                dl = r["lai"] - lai0.to_numpy()
                rows, _ = score(c, r["lai"], r["pai_eff"], groups, refs, cfg)
                for x in rows:
                    if x["target"] != "HDHP":
                        continue
                    g = x["trap_group"]
                    sel = np.ones(len(c), bool) if g == "all" else (c["group"] == g).to_numpy()
                    on_g = sel & (c["season"] == "May-Sep").to_numpy()
                    sweep.append({"footprint": lk, "lam_f_m": lam, "W_l_m": W_l,
                                  "reading": reading, "trap_group": g,
                                  **{m: x[m] for m in ("n", "r2", "mae", "rmse", "bias",
                                                       "fit_r2", "mae_fit")},
                                  "dlai_mean_all": float(dl[sel].mean()),
                                  "dlai_mean_may_sep": float(dl[on_g].mean())})
    sweep = pd.DataFrame(sweep)

    # appendix table: all 24 traps against HDHP-LAI, Eq. 15 as printed
    sc = scores[(scores["trap_group"] == "all") & (scores["target"] == "HDHP")].set_index("variant")
    dlm = deltas[deltas["season"] == "May-Sep"].set_index(["variant", "trap_group"])["dlai_mean"]
    trows = []
    for v, label in TABLE_ROWS:
        lam_f, W_l = (VARIANTS[v][0], VARIANTS[v][1]) if v in VARIANTS else (np.nan, np.nan)
        trows.append({"variant": v, "label": label, "lam_f_m": lam_f, "W_l_m": W_l,
                      "dlai_dec": dlm.get((v, "deciduous"), 0.0),
                      "dlai_con": dlm.get((v, "mixed_conifer"), 0.0),
                      "dlai_all": dlm.get((v, "all"), 0.0),
                      **{m: float(sc.loc[v, m]) for m in ("n", "r2", "mae", "bias", "fit_r2",
                                                          "mae_fit", "rmse_fit")}})
    table = pd.DataFrame(trows)

    def pick(v, g, t, m):
        return float(scores[(scores["variant"] == v) & (scores["trap_group"] == g)
                            & (scores["target"] == t)][m].iloc[0])

    on = c["season"] == "May-Sep"
    off = c["season"] == "Dec-Mar"
    tr = c["season"] == "transition"
    TABLE_KEYS = tuple(v for v, _ in TABLE_ROWS)
    rgl = pd.read_csv(TG / "results_groups_long.csv")
    fmlp = rgl[(rgl["model"] == "exp16d") & (rgl["trap_group"] == "deciduous")
               & (rgl["target"] == "HDHP") & (rgl["woody_variant"] == "mean (primary)")]
    npq = results["published"]["NPQI"]
    thr = deltas.set_index(["variant", "trap_group", "season"])["dlai_mean"]
    summary = {
        "lam_f_reported_m": LAM_REPORTED, "lam_f_divergence_m": LAM_DIVERGENCE,
        "n_cylinders": int(len(c)),
        "npqi_lt1_share_may_sep": float((npq[on.to_numpy()] < 1).mean()),
        "npqi_median_may_sep": float(np.median(npq[on.to_numpy()])),
        "w_mean_may_sep": float(results["published"]["w"][on.to_numpy()].mean()),
        "npqi_ge1_share_dec_mar": float((npq[off.to_numpy()] >= 1).mean()),
        "npqi_median_dec_mar": float(np.median(npq[off.to_numpy()])),
        "zeng_table3_w": {"RIEGL_200m": 0.042, "RIEGL_300m": 0.535, "Livox": 0.795},
        "threshold_over_printed_may_sep_all": float(thr[("published_threshold", "all", "May-Sep")]
                                                   / thr[("published", "all", "May-Sep")]),
        "max_abs_dlai_crown_6_10m_vs_3m": float(max(
            np.abs(results["crown_6m"]["lai"] - results["published"]["lai"]).max(),
            np.abs(results["crown_10m"]["lai"] - results["published"]["lai"]).max())),
        "hdhp_all": {v: {m: pick(v, "all", "HDHP", m) for m in ("n", "r2", "mae", "bias",
                                                               "fit_r2", "mae_fit")}
                     for v in ("uncorrected",) + tuple(VARIANTS)},
        "hdhp_r2_by_group": {g: {v: pick(v, g, "HDHP", "r2") for v in TABLE_KEYS}
                             for g in ("deciduous", "mixed_conifer")},
        "dhp_all_r2": {v: pick(v, "all", "DHP", "r2") for v in TABLE_KEYS},
        "lt_deciduous_r2": {v: pick(v, "deciduous", "LT", "r2") for v in TABLE_KEYS},
        "calibrated_fit_r2": {v: {"HDHP_all": pick(v, "all", "HDHP", "fit_r2"),
                                  "DHP_all": pick(v, "all", "DHP", "fit_r2"),
                                  "LT_deciduous": pick(v, "deciduous", "LT", "fit_r2"),
                                  "HDHP_deciduous": pick(v, "deciduous", "HDHP", "fit_r2"),
                                  "HDHP_deciduous_mae_fit": pick(v, "deciduous", "HDHP", "mae_fit")}
                              for v in TABLE_KEYS},
        "feature_mlp_hdhp_deciduous": {m: float(fmlp[m].iloc[0]) for m in ("fit_r2", "mae_fit")},
        "transition": {"n_cylinders": int(tr.sum()), "n_dates": int(c.loc[tr, "date"].nunique()),
                       "share_w_positive": float((results["published"]["w"][tr.to_numpy()] > 0).mean())},
        "n_dates": {s: int(c.loc[c["season"] == s, "date"].nunique())
                    for s in ("May-Sep", "Dec-Mar", "transition")},
        "checks": {**c_check, "max_abs_dlai0_vs_baseline": d_lai0,
                   "max_rel_dev_uncorrected_scores": s_check, "any_fit_at_bound": bool(any_bound)},
    }

    per_plot.to_csv(out / "per_plot.csv", index=False, float_format="%.7g")
    deltas.to_csv(out / "delta_by_season.csv", index=False, float_format="%.6g")
    scores.to_csv(out / "scores.csv", index=False, float_format="%.6g")
    bias.to_csv(out / "bias_by_season.csv", index=False, float_format="%.6g")
    sweep.to_csv(out / "wl_sweep.csv", index=False, float_format="%.6g")
    table.to_csv(out / "table_missed_gap.csv", index=False, float_format="%.6g")
    dl_on = deltas[(deltas["variant"] == "published") & (deltas["season"] == "May-Sep")] \
        .set_index("trap_group")["n_cylinders"]
    n_on = {"dates": summary["n_dates"]["May-Sep"], "deciduous": int(dl_on["deciduous"]),
            "mixed_conifer": int(dl_on["mixed_conifer"])}
    (out / "table_missed_gap.tex").write_text(tex_table(table, n_on))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    pd.set_option("display.width", 200)
    print(table.round(3).to_string(index=False))
    print(bias[bias["season"] == "May-Sep"].round(3).to_string(index=False))
    print(json.dumps({k2: summary[k2] for k2 in ("npqi_lt1_share_may_sep", "npqi_median_may_sep",
                                                 "w_mean_may_sep", "npqi_ge1_share_dec_mar",
                                                 "threshold_over_printed_may_sep_all",
                                                 "max_abs_dlai_crown_6_10m_vs_3m", "checks")},
                     indent=1))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
