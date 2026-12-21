#!/usr/bin/env python
"""Analyses behind the paper's Discussion (Results tab:season; Appendix tab:season-full, tab:gap-variants,
tab:reference-agreement, tab:evergreen, tab:profile-shape, tab:calibration-oos).

Every number is computed from the pairs and predictions the paper's result tables are built on, and the
scores that also appear in Table tab:hdhp-groups are checked against results_groups_long.csv.

season       R2_1to1, RMSE_1to1, bias, R2_fit and RMSE_fit per season against HDHP-LAI, with the calibration
             fitted within each season. The High-LAI and the Low-LAI season are the leaf-on and leaf-off dates
             of scripts/make_table_trap_groups.py (deciduous mean HDHP-LAI above 80 % of its maximum, below 0.5),
             the LAI transition seasons the dates in between (keys high, low, transition; season_dates.csv).
             Also the variance split of HDHP-LAI, the R2 of the date means, and the correlation in the
             High-LAI season with a 95 % interval from 2,000 bootstrap draws of the reference positions.
gapvariants  The gap-fraction baseline with four definitions of the gap fraction, over the 109 prediction
             columns of each canopy cylinder, with the adopted constants (Eq. eq:chain) and k per position
             and date.
references   Agreement of the field references with each other and with the methods per date on the 60
             litter-trap observations, and the woody offset per position between the two seasons.
evergreen    Share of the crown returns (above 15 m over the local ground) with a green-dominant camera
             color on two dates of the Low-LAI season, in the canopy cylinder and the 20 degree view cone,
             and the LAI in the Low-LAI over that in the High-LAI season of HDHP-LAI and the methods per position.
profiles     Vertical shape of the predicted profile on the dates of the High-LAI season against the height of the returns
             and a cumulative gap-fraction profile of the same point clouds, and on the 490 base columns of
             the synthetic test stands against the labels.
calibration  The linear calibration fitted on part of the observations and scored on the others, and the
             predictions scaled to the mean of the gap-fraction baseline, which uses no field data.

Inputs   runs/summary/exp21_23/trap_groups/{all,deciduous}/pairs/, results_groups_long.csv,
         plot_gap_geometry.csv, reference/; runs/summary/exp21_23/trap_groups_cone/all/pairs/;
         runs/ecosense_profiles/<key>/; runs/<run>/eval/predictions_profile.npz;
         runs/summary/exp21_23/discussion_checks/cache/column_return_counts.npz
         (scripts/make_table_column_return_counts.py); data/validation/ecosense/cubes_littertraps_ext28/;
         season: the samples_index of the synthetic training subsets v2/foliage_max75_zshift and
         v2/all_stands_zshift (data/v2/subsets/<subset>/samples_index.parquet, scripts/synthetic_data.py)
Outputs  runs/summary/exp21_23/discussion_checks/ (--outdir): one .csv and one .tex per table, and
         text_numbers.csv with the values the manuscript quotes

Run with the project env:
    python scripts/make_table_discussion_checks.py all

The uncalibrated errors print as MAE_{1:1} and RMSE_{1:1}, next to MAE_fit and RMSE_fit. Tables tab:season and
tab:season-full group their rows by season. The seasons are named High-LAI season, LAI transition seasons and Low-LAI
season, because conifers are never leaf-off and the periods are not the calendar seasons; Methods (Section sec:ecosense)
defines them, so the table captions only point there.
2026-12-14: floats are written [htbp] instead of [H] (no part-empty pages; placeins keeps every float in its section).
"""
from __future__ import annotations

import argparse
import json
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import synthetic_data as SD  # noqa: E402  the synthetic datasets, read through the layout resolver

GROUPS = REPO / "runs/summary/exp21_23/trap_groups"
CONE = REPO / "runs/summary/exp21_23/trap_groups_cone"
PROFILES = REPO / "runs/ecosense_profiles"
ECO = REPO / "data/validation/ecosense"
ECO_CFG = REPO / "configs/ecosense.yaml"      # cubes_root, cube_filename_template
SAMPLES = ECO / "samples_ext26m_cont6m_pred2m_stride2m_height50m_dtmz_gridcut1m_res1m"
OUT = REPO / "runs/summary/exp21_23/discussion_checks"

# The paper's model order.
LABEL = {"plot_gap": "Gap fraction", "exp21d": "Feature-MLP", "exp21b": "Random Forest", "exp21": "PointNet++",
         "exp21a": "PointNet", "exp21c": "KPConv", "exp21e": "Fusion-A", "exp21f": "Fusion-B", "exp21g": "Fusion-C"}
ABLATED = {"exp23d": "Feature-MLP", "exp23b": "Random Forest", "exp23": "PointNet++"}
FULLSET = {"exp22d": "Feature-MLP", "exp22b": "Random Forest", "exp22": "PointNet++"}
GROUP = {"plot_gap": "parametric baseline", "exp21d": "hand-crafted features", "exp21b": "hand-crafted features",
         "exp21": "raw-point encoder", "exp21a": "raw-point encoder", "exp21c": "raw-point encoder",
         "exp21e": "fused", "exp21f": "fused", "exp21g": "fused"}
RUNS = {"exp21d": "v2_foliage_max75_zshift_exp21d_feature_mlp",
        "exp21b": "v2_foliage_max75_zshift_exp21b_baselines/random_forest",
        "exp21": "v2_foliage_max75_zshift_exp21", "exp21a": "v2_foliage_max75_zshift_exp21a_pointnetsimple",
        "exp21c": "v2_foliage_max75_zshift_exp21c_kpconv"}
MAIN = ["plot_gap", "exp21d", "exp21"]
FIVE = ["plot_gap", "exp21d", "exp21b", "exp21", "exp21c"]
SEASONS = ("high", "transition", "low")
SEASON_LABEL = {"high": "High-LAI season", "transition": "LAI transition seasons", "low": "Low-LAI season"}
GROUP_ROWS = (("all", "All $24$ reference positions"), ("deciduous", "$15$ deciduous positions"),
              ("mixed_conifer", "$9$ mixed/coniferous positions"))
LOW_BELOW, HIGH_ABOVE = 0.5, 0.8          # LEAF_OFF, LEAF_ON of scripts/make_table_trap_groups.py
N_BOOT = 2000
K_PER_RETURN_GROUND_M = 1.8
ZC = 2.0 * np.arange(25) + 1.0
GREEN_DATES = ("2025-02-07", "2026-01-29")     # two dates of the Low-LAI season
CYL_M, CONE_DEG, CAMERA_M, CROWN_M = 10.9, 20.0, 1.0, 15.0

NUMBERS: list[dict] = []


def note(quantity: str, value: float, source: str, model: str = "", group: str = "") -> None:
    NUMBERS.append(dict(quantity=quantity, model=model, group=group, value=float(value), source=source))


def rnd(x: float, digits: int = 2) -> Decimal:
    """Rounded half up from the unrounded value, as scripts/make_table_two_decimals.py does."""
    q = Decimal(1).scaleb(-digits)
    return Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP)


def num(x: float, digits: int = 2) -> str:
    v = rnd(x, digits)
    return f"${v}$" if v < 0 else f"{v}"


def marked(values: list[float], lower_is_better: bool = True) -> list[str]:
    """Best value of a column in bold (ties at two decimals included), second best underlined."""
    r = [rnd(v) for v in values]
    order = sorted(set(r), reverse=not lower_is_better)
    out = []
    for v, x in zip(r, values):
        s = num(x)
        if v == order[0]:
            s = rf"\textbf{{\boldmath{s}}}" if v < 0 else rf"\textbf{{{s}}}"
        elif len(order) > 1 and v == order[1] and len(values) >= 3:
            s = rf"\underline{{{s}}}"
        out.append(s)
    return out


def pairs(key: str, target: str = "HDHP", root: Path = GROUPS, group: str = "all") -> pd.DataFrame:
    return pd.read_csv(root / group / "pairs" / f"{key}_{target}.csv")


def season_of() -> dict[str, str]:
    d = pairs("plot_gap")
    dec = d[d["trap_group"] == "deciduous"].groupby("date")["HDHP_sub"].mean()
    return {t: ("low" if v < LOW_BELOW else "high" if v > HIGH_ABOVE * dec.max() else "transition")
            for t, v in dec.items()}


def r(a, b) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def scores(p: np.ndarray, y: np.ndarray) -> dict:
    s = np.corrcoef(p, y)[0, 1] ** 2
    return dict(R2_1to1=1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum(), R2_fit=s,
                RMSE=np.sqrt(((p - y) ** 2).mean()), bias=(p - y).mean(), slope=np.polyfit(y, p, 1)[0])


def calibrated(p: np.ndarray, y: np.ndarray, fit_on=None) -> np.ndarray:
    m = np.ones(len(p), bool) if fit_on is None else fit_on
    b, a = np.polyfit(p[m], y[m], 1)
    return b * p + a


def write_tex(name: str, lines: list[str], outdir: Path) -> None:
    (outdir / name).write_text("\n".join(lines) + "\n", encoding="utf8")


# --------------------------------------------------------------------------- #
# season                                                                      #
# --------------------------------------------------------------------------- #
def season_rows(keys: dict[str, str], tag: str, seas: dict) -> list[dict]:
    """Scores per season. The calibration is fitted within each season, as Table tab:transfer-main fits it
    within each group of positions; rmse_calibration_all_dates only serves the check in cmd_season."""
    rows = []
    for key, lab in keys.items():
        d = pairs(key)
        d["season"] = d["date"].map(seas)
        for grp in ("all", "deciduous", "mixed_conifer"):
            g = d if grp == "all" else d[d["trap_group"] == grp]
            g = g.assign(cal_all=calibrated(g["model_LAI"].to_numpy(), g["HDHP_sub"].to_numpy()))
            for s, ss in g.groupby("season"):
                p, y = ss["model_LAI"].to_numpy(), ss["HDHP_sub"].to_numpy()
                sc = scores(p, y)
                rows.append(dict(key=key, model=lab, set=tag, group=grp, season=s, n=len(ss),
                                 mean_reference=y.mean(), mean_prediction=p.mean(), R2_1to1=sc["R2_1to1"],
                                 rmse=sc["RMSE"], bias=sc["bias"], R2_fit=sc["R2_fit"],
                                 rmse_fit=np.sqrt(((calibrated(p, y) - y) ** 2).mean()),
                                 rmse_calibration_all_dates=np.sqrt(((ss["cal_all"].to_numpy() - y) ** 2).mean())))
    return rows


def season_table_lines(t: pd.DataFrame, keys: list[str], caption: str, label: str, full: bool) -> list[str]:
    """One row group per season. The main-text table has the columns of tab:transfer-main; the appendix table,
    like tab:hdhp-groups, has no Group column, adds the bias and sets off the baseline row."""
    n_col = 6
    uncal = r"$R^2_{1:1}$ & $\mathrm{RMSE}_{1:1}$" + (" & Bias" if full else "")
    cal = r"$R^2_\text{fit}$ & $\mathrm{RMSE}_\text{fit}$"
    if full:
        head_cols = ["lccccc", r"    & \multicolumn{3}{c}{Uncalibrated} & \multicolumn{2}{c}{Calibrated} \\",
                     r"    \cmidrule(lr){2-4}\cmidrule(lr){5-6}", rf"    Model & {uncal} & {cal} \\"]
    else:
        head_cols = ["llcccc", r"    & & \multicolumn{2}{c}{Uncalibrated} & \multicolumn{2}{c}{Calibrated} \\",
                     r"    \cmidrule(lr){3-4}\cmidrule(lr){5-6}", rf"    Model & Group & {uncal} & {cal} \\"]
    head = [r"\begin{table}[htbp]", r"  \centering", r"  \small", f"  \\caption{{{caption}}}",
            "  % source: runs/summary/exp21_23/discussion_checks/season_long.csv (group all, set paper), from scripts/make_table_discussion_checks.py season",
            f"  \\label{{{label}}}", r"  \resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
            rf"  \begin{{tabular}}{{{head_cols[0]}}}", r"    \toprule", *head_cols[1:], r"    \midrule"]
    g = t[(t["group"] == "all") & (t["set"] == "paper")]
    body: list[str] = []
    for i, s in enumerate(SEASONS):
        x = g[g["season"] == s].set_index("key").loc[keys]
        if i:
            body.append(r"    \midrule")
        body.append(rf"    \multicolumn{{{n_col}}}{{l}}{{\emph{{{SEASON_LABEL[s]} ($n={int(x['n'].iloc[0])}$)}}}} \\")
        if full:
            body.append(r"    \addlinespace[2pt]")
        r11 = marked(x["R2_1to1"].tolist(), lower_is_better=False)
        e11 = marked(x["rmse"].tolist())
        rf_ = marked(x["R2_fit"].tolist(), lower_is_better=False)
        ef = marked(x["rmse_fit"].tolist())
        for j, k in enumerate(keys):
            first = LABEL[k] if full else f"{LABEL[k]} & {GROUP[k]}"
            mid = [r11[j], e11[j]] + ([num(x.loc[k, "bias"])] if full else []) + [rf_[j], ef[j]]
            body.append(f"    {first} & " + " & ".join(mid) + r" \\")
            if full and k == "plot_gap":
                body.append(r"    \softsep{6}")
    return head + body + [r"    \bottomrule", r"  \end{tabular}}", r"\end{table}"]


def cmd_season(outdir: Path) -> None:
    seas = season_of()
    rows = season_rows(LABEL, "paper", seas) + season_rows(ABLATED, "no return information", seas) \
        + season_rows(FULLSET, "full stand set", seas)
    t = pd.DataFrame(rows)
    t.to_csv(outdir / "season_long.csv", index=False)
    d_gap = pairs("plot_gap")
    dec = d_gap[d_gap["trap_group"] == "deciduous"].groupby("date")["HDHP_sub"].mean()
    pd.DataFrame(dict(date=dec.index, deciduous_mean_HDHP_LAI=dec.to_numpy(), season=[SEASON_LABEL[seas[x]] for x in dec.index])
                 ).to_csv(outdir / "season_dates.csv", index=False)
    src = "discussion_checks/season_long.csv"
    # Check: the seasons recompose the pooled RMSE of results_groups_long.csv.
    g = pd.read_csv(GROUPS / "results_groups_long.csv")
    g = g[(g["woody_variant"] == "mean (primary)") & (g["target"] == "HDHP")]
    for key in LABEL:
        for grp in ("all", "deciduous", "mixed_conifer"):
            x = t[(t["key"] == key) & (t["group"] == grp) & (t["set"] == "paper")]
            ref = g[(g["model"] == key) & (g["trap_group"] == grp)].iloc[0]
            for col, cmp_col in (("rmse", "rmse"), ("rmse_calibration_all_dates", "rmse_fit")):
                pooled = np.sqrt(((x[col] ** 2) * x["n"]).sum() / x["n"].sum())
                if abs(pooled - ref[cmp_col]) > 1e-3:
                    raise SystemExit(f"{key} {grp} {col}: {pooled} against {ref[cmp_col]}")
    write_tex("table_season.tex", season_table_lines(
        t, MAIN,
        r"Model performance on real data against HDHP-LAI by season (Section~\ref{sec:ecosense}), over all $24$ reference positions. Errors in LAI units, with the calibration fitted within each season. Appendix~\ref{app:season-full}, Table~\ref{tab:season-full}, gives all methods.",
        "tab:season", full=False), outdir)
    write_tex("table_season_full.tex", season_table_lines(
        t, list(LABEL),
        r"Model performance on real data against HDHP-LAI by season (Section~\ref{sec:ecosense}) for every method, over all $24$ reference positions. Errors and bias in LAI units, with the calibration fitted within each season.",
        "tab:season-full", full=True), outdir)

    # Variance split, date means, correlation in the High-LAI season with a position bootstrap.
    d0 = pairs("plot_gap")
    for grp, g0 in (("all", d0), ("deciduous", d0[d0["trap_group"] == "deciduous"]),
                    ("mixed_conifer", d0[d0["trap_group"] == "mixed_conifer"])):
        y = g0["HDHP_sub"]
        tot = ((y - y.mean()) ** 2).sum()
        between = ((g0.groupby("date")["HDHP_sub"].transform("mean") - y.mean()) ** 2).sum()
        note("share of the HDHP-LAI variance between dates", between / tot, "pairs plot_gap_HDHP", group=grp)
    rng = np.random.default_rng(20261104)
    lts = np.sort(d0["lt"].unique())
    rows2 = []
    on = [k for k, v in seas.items() if v == "high"]
    for key, lab in LABEL.items():
        d = pairs(key)
        dm = d.groupby("date")[["model_LAI", "HDHP_sub"]].mean()
        lo = d[d["date"].isin(on)]
        by = {k: v for k, v in lo.groupby("lt")}
        boot = []
        for _ in range(N_BOOT):
            g = pd.concat([by[x] for x in rng.choice(lts, len(lts))])
            boot.append(r(g["model_LAI"], g["HDHP_sub"]))
        rows2.append(dict(key=key, model=lab, r2_date_means=r(dm["model_LAI"], dm["HDHP_sub"]) ** 2,
                          r_high=r(lo["model_LAI"], lo["HDHP_sub"]), r_high_lo=np.percentile(boot, 2.5),
                          r_high_hi=np.percentile(boot, 97.5), n_high=len(lo)))
    pd.DataFrame(rows2).to_csv(outdir / "seasonal_and_high_lai_skill.csv", index=False)

    # Mean label LAI per foliation class of the two training sets, against the mean prediction in the High-LAI season.
    rows3 = []
    for name, ds, bins in (("capped", "v2/foliage_max75_zshift", (0, 5, 25, 50, 75)), ("full", "v2/all_stands_zshift", (0, 5, 25, 50, 75, 100))):
        x = SD.subset_index(SD.dataset(ds), columns=["stand_id", "total_lai"])
        x["foliation"] = x["stand_id"].str.extract(r"foliage(\d+)").astype(float)
        c = x.groupby(pd.cut(x["foliation"], bins), observed=True)["total_lai"].agg(["count", "mean", "median", "max"]).reset_index()
        c["foliation"] = c["foliation"].astype(str)
        rows3.append(c.assign(training_set=name))
    pd.concat(rows3).to_csv(outdir / "training_label_lai_by_foliation.csv", index=False)
    for k in ("exp21", "exp21a", "exp21c", "exp21d", "exp21b", "exp22", "exp22d", "exp22b"):
        x = t[(t["key"] == k) & (t["group"] == "all") & (t["season"] == "high")].iloc[0]
        note("mean prediction in the High-LAI season", x["mean_prediction"], src, model=k, group="all")
    note("mean HDHP-LAI in the High-LAI season", t[(t["key"] == "exp21") & (t["group"] == "all") & (t["season"] == "high")].iloc[0]["mean_reference"], src, group="all")
    # Validation partition (with the 25 m stands and their shifted copies): best epoch of each neural model.
    for k, run in RUNS.items():
        if k == "exp21b":
            continue
        h = json.loads((REPO / "runs" / run / "history.json").read_text())
        note("best validation R2_1to1, total LAI", max(e["val_total"]["r2"] for e in h), f"runs/{run}/history.json", model=k)

    # The RMSE difference between Feature-MLP and the baseline per season, bootstrapped over positions.
    a, b = pairs("exp21d"), pairs("plot_gap")
    m = a.merge(b, on=["lt", "date"], suffixes=("_a", "_b"))
    m["season"] = m["date"].map(seas)
    by = {k: v for k, v in m.groupby("lt")}
    for s in SEASONS:
        def diff(x):
            x = x[x["season"] == s]
            return np.sqrt(((x["model_LAI_a"] - x["HDHP_sub_a"]) ** 2).mean()) \
                - np.sqrt(((x["model_LAI_b"] - x["HDHP_sub_a"]) ** 2).mean())
        boot = [diff(pd.concat([by[x] for x in rng.choice(lts, len(lts))])) for _ in range(N_BOOT)]
        note(f"RMSE Feature-MLP minus gap fraction, {s}", diff(m), src, group="all")
        note(f"  95 % interval low, {s}", np.percentile(boot, 2.5), src, group="all")
        note(f"  95 % interval high, {s}", np.percentile(boot, 97.5), src, group="all")


# --------------------------------------------------------------------------- #
# gap-fraction variants                                                       #
# --------------------------------------------------------------------------- #
VARIANTS = (("all", "All returns (adopted)"), ("w", "Returns weighted by 1 / number of returns"),
            ("pulse", "Ground returns per pulse"), ("first", "First returns"))
FACTOR = (1 - 0.35) / 0.85


def gap_variant_frame() -> pd.DataFrame:
    z = np.load(OUT / "cache" / "column_return_counts.npz", allow_pickle=False)
    sid = z["sample_id"].astype(str)
    df = pd.DataFrame(dict(lt=[s[:4] for s in sid], date=[s[5:15] for s in sid], n_total=z["n_total"], n_g=z["n_g18"],
                           w_total=z["w_total"], w_g=z["w_g18"], f_total=z["f_total"], f_g=z["f_g18"]))
    g = df.groupby(["lt", "date"], as_index=False).sum(numeric_only=True)
    g = g.merge(pd.read_csv(GROUPS / "plot_gap_geometry.csv")[["lt", "date", "k"]], on=["lt", "date"])
    p = {"all": g["n_g"] / g["n_total"], "w": g["w_g"] / g["w_total"], "pulse": g["n_g"] / g["f_total"],
         "first": g["f_g"] / g["f_total"]}
    for k, v in p.items():
        g[f"P_{k}"] = v
        g[f"LAI_{k}"] = -np.log(np.clip(v, 1e-4, 1)) / g["k"] * FACTOR
    return g


def cmd_gapvariants(outdir: Path) -> None:
    g = gap_variant_frame()
    seas = season_of()
    m = pairs("plot_gap").merge(g, on=["lt", "date"])
    if abs(scores(m["LAI_all"].to_numpy(), m["HDHP_sub"].to_numpy())["R2_1to1"]
           - scores(m["model_LAI"].to_numpy(), m["HDHP_sub"].to_numpy())["R2_1to1"]) > 0.01:
        raise SystemExit("the column mosaic does not reproduce the disk baseline")
    m["season"] = m["date"].map(seas)
    rows = []
    for v, lab in VARIANTS:
        for grp in ("all", "deciduous", "mixed_conifer"):
            s = m if grp == "all" else m[m["trap_group"] == grp]
            x, y = s[f"LAI_{v}"].to_numpy(), s["HDHP_sub"].to_numpy()
            sc = scores(x, y)
            sc["RMSE_fit"] = np.sqrt(((calibrated(x, y) - y) ** 2).mean())
            for season in SEASONS:
                q = s[s["season"] == season]
                sc[f"bias_{season}"] = (q[f"LAI_{v}"] - q["HDHP_sub"]).mean()
                sc[f"P_{season}"] = q[f"P_{v}"].mean()
                sc[f"r_{season}"] = r(q[f"LAI_{v}"], q["HDHP_sub"])
            rows.append(dict(variant=v, label=lab, group=grp, n=len(s), **sc))
    t = pd.DataFrame(rows)
    t.to_csv(outdir / "gap_variants.csv", index=False)
    pd.DataFrame(m[["lt", "date", "trap_group", "season", "HDHP_sub", "LAI_all", "LAI_w", "LAI_pulse", "LAI_first"]]).to_csv(
        outdir / "gap_variants_pairs.csv", index=False)
    # Returns per pulse on the two ends of the season
    m["rpp"] = m["n_total"] / m["f_total"]
    for grp in ("deciduous", "mixed_conifer"):
        for season in SEASONS:
            q = m[(m["trap_group"] == grp) & (m["season"] == season)]
            note(f"returns per pulse, {season}", q["rpp"].mean(), "cache column_return_counts", group=grp)
            note(f"PAI_eff from all returns, {season}", (-np.log(q["P_all"]) / q["k"]).mean(), "cache", group=grp)
            note(f"PAI_eff from ground returns per pulse, {season}", (-np.log(q["P_pulse"]) / q["k"]).mean(), "cache", group=grp)
    lines = [r"\begin{table}[htbp]", r"  \centering", r"  \small",
             r"  \caption{Gap-fraction baseline against HDHP-LAI with four definitions of the gap fraction and the adopted constants. Computed over the $109$ prediction columns of each canopy cylinder, which changes the adopted form slightly from Table~\ref{tab:transfer-main}. Errors in LAI units.}",
             "  % source: runs/summary/exp21_23/discussion_checks/gap_variants.csv, from scripts/make_table_discussion_checks.py gapvariants; Feature-MLP from runs/summary/exp21_23/trap_groups/results_groups_long.csv",
             r"  \label{tab:gap-variants}", r"  \resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
             r"  \begin{tabular}{lcccccc}", r"    \toprule",
             r"    Gap fraction & $R^2_{1:1}$ & $\mathrm{RMSE}_{1:1}$ & Bias & Slope & $R^2_\text{fit}$ & $\mathrm{RMSE}_\text{fit}$ \\", r"    \midrule"]
    gr = pd.read_csv(GROUPS / "results_groups_long.csv")
    gr = gr[(gr["woody_variant"] == "mean (primary)") & (gr["target"] == "HDHP") & (gr["model"] == "exp21d")].set_index("trap_group")
    for i, (grp, title) in enumerate(GROUP_ROWS):
        if i:
            lines.append(r"    \midrule")
        lines.append(rf"    \multicolumn{{7}}{{l}}{{\emph{{{title}}}}} \\")
        for v, lab in VARIANTS:
            x = t[(t["variant"] == v) & (t["group"] == grp)].iloc[0]
            lines.append(f"    {lab} & {num(x['R2_1to1'])} & {num(x['RMSE'])} & {num(x['bias'])} & {num(x['slope'])} & {num(x['R2_fit'])} & {num(x['RMSE_fit'])} \\\\")
        f = gr.loc[grp]
        lines.append(rf"    \emph{{Feature-MLP}} & {num(f['r2'])} & {num(f['rmse'])} & {num(f['bias'])} & {num(f['fit_slope'])} & {num(f['fit_r2'])} & {num(f['rmse_fit'])} \\")
    write_tex("table_gap_variants.tex", lines + [r"    \bottomrule", r"  \end{tabular}}", r"\end{table}"], outdir)


# --------------------------------------------------------------------------- #
# field references                                                            #
# --------------------------------------------------------------------------- #
def cmd_references(outdir: Path) -> None:
    keys = ["plot_gap", "exp21d", "exp21b", "exp21", "exp21c"]
    lt = pairs("plot_gap", "LT", group="deciduous")[["lt", "date", "LTLAI"]]
    dhp = pd.read_csv(GROUPS / "all" / "pairs" / "plot_gap_DHP.csv")[["lt", "date", "DHPLAI"]]
    m = lt.merge(dhp, on=["lt", "date"])
    for k in keys:
        m = m.merge(pairs(k, "LT", group="deciduous")[["lt", "date", "model_LAI"]].rename(columns={"model_LAI": k}), on=["lt", "date"])
    if len(m) != 60:
        raise SystemExit(f"expected 60 litter-trap observations, got {len(m)}")
    rows = []
    for dt, s in m.groupby("date"):
        row = dict(date=dt, n=len(s), mean_LT=s["LTLAI"].mean(), mean_DHP=s["DHPLAI"].mean(), r_DHP=r(s["DHPLAI"], s["LTLAI"]))
        row |= {f"r_{k}": r(s[k], s["LTLAI"]) for k in keys}
        rows.append(row)
    y = m["LTLAI"].to_numpy()
    pooled = dict(date="all", n=len(m), mean_LT=y.mean(), mean_DHP=m["DHPLAI"].mean(), r_DHP=r(m["DHPLAI"], y))
    pooled |= {f"r_{k}": r(m[k], y) for k in keys}
    rows.append(pooled)
    t = pd.DataFrame(rows)
    t.to_csv(outdir / "reference_agreement_per_date.csv", index=False)
    sc = {"DHP": scores(m["DHPLAI"].to_numpy(), y)}
    sc |= {k: scores(m[k].to_numpy(), y) for k in keys}
    pd.DataFrame(sc).T.to_csv(outdir / "reference_agreement_scores.csv")
    for k, v in sc.items():
        note("against LT-LAI, R2_1to1", v["R2_1to1"], "reference_agreement_scores.csv", model=k)
        note("against LT-LAI, RMSE", v["RMSE"], "reference_agreement_scores.csv", model=k)
        note("against LT-LAI, R2_fit", v["R2_fit"], "reference_agreement_scores.csv", model=k)
    w = pd.read_csv(GROUPS / "reference" / "woody_offsets_per_trap.csv")
    p = w[w["period"].isin([0, 1])].pivot(index="lt", columns="season", values="woody_min")
    dif = p["2025/26"] - p["2024/25"]
    for name, val in (("woody offset, mean 2024/25", p["2024/25"].mean()), ("woody offset, mean 2025/26", p["2025/26"].mean()),
                      ("woody offset, positions with a higher value in 2025/26", (dif > 0).sum()),
                      ("woody offset, smallest rise", dif.min()), ("woody offset, largest rise", dif.max()),
                      ("woody offset, r between the seasons", r(p["2024/25"], p["2025/26"]))):
        note(name, val, "reference/woody_offsets_per_trap.csv", group="deciduous")
    head = [r"\begin{table}[htbp]", r"  \centering", r"  \small",
            r"  \caption{Correlation with LT-LAI between the $15$ deciduous positions on each of the $4$ dates of the litter-trap series, and over all $60$ observations.}",
            "  % source: runs/summary/exp21_23/discussion_checks/reference_agreement_per_date.csv, from scripts/make_table_discussion_checks.py references",
            r"  \label{tab:reference-agreement}", r"  \resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%", r"  \begin{tabular}{lcccccccc}", r"    \toprule",
            r"    & \multicolumn{2}{c}{Mean} & \multicolumn{6}{c}{Pearson $r$ with LT-LAI} \\", r"    \cmidrule(lr){2-3}\cmidrule(lr){4-9}",
            r"    Date & LT-LAI & DHP-LAI & DHP-LAI & Gap fraction & Feature-MLP & Random Forest & PointNet++ & KPConv \\", r"    \midrule"]
    body = []
    for _, x in t.iterrows():
        name = "All dates" if x["date"] == "all" else x["date"]
        if x["date"] == "all":
            body.append(r"    \midrule")
        body.append(f"    {name} & {num(x['mean_LT'])} & {num(x['mean_DHP'])} & {num(x['r_DHP'])} & " + " & ".join(num(x[f'r_{k}']) for k in keys) + r" \\")
    write_tex("table_reference_agreement.tex", head + body + [r"    \bottomrule", r"  \end{tabular}}", r"\end{table}"], outdir)


# --------------------------------------------------------------------------- #
# evergreen share                                                             #
# --------------------------------------------------------------------------- #
def cmd_evergreen(outdir: Path) -> None:
    import laspy
    from ml_lidar_lai.utils.config import load_config
    from ml_lidar_lai.validation.ecosense import cube_path
    eco_cfg = load_config(str(ECO_CFG))
    tg = pd.read_csv(GROUPS / "reference" / "trap_groups.csv").set_index("lt")
    idx = pd.read_csv(SAMPLES / "cubes_index.csv", usecols=["lt", "lt_easting", "lt_northing"], dtype={"lt": str}).drop_duplicates().set_index("lt")
    cache = outdir / "evergreen_share_per_date.csv"
    if cache.exists():
        g = pd.read_csv(cache)
    else:
        rows = []
        for lt in tg.index:
            for dt in GREEN_DATES:
                las = laspy.read(str(cube_path(eco_cfg, lt, dt)))
                x, y = las.x.scaled_array() - idx.loc[lt, "lt_easting"], las.y.scaled_array() - idx.loc[lt, "lt_northing"]
                rad = np.hypot(x, y)
                h = las.z.scaled_array() - np.percentile(las.z.scaled_array()[rad < 3.0], 1)
                rgb = np.column_stack([np.asarray(las.red), np.asarray(las.green), np.asarray(las.blue)]) >> 8
                has = ~(rgb == 0).all(axis=1)
                green = (rgb[:, 1] > rgb[:, 0]) & (rgb[:, 1] > rgb[:, 2])
                cyl = (rad <= CYL_M) & (h > CROWN_M) & has
                con = (rad <= np.minimum(CYL_M, np.tan(np.radians(CONE_DEG)) * (h - CAMERA_M))) & (h > CROWN_M) & has
                rows.append(dict(lt=lt, date=dt, green_cylinder=green[cyl].mean(), green_cone=green[con].mean(), n_cylinder=int(cyl.sum()), n_cone=int(con.sum())))
        g = pd.DataFrame(rows)
        g.to_csv(cache, index=False)
    share = g.groupby("lt")[["green_cylinder", "green_cone"]].mean()
    seas = season_of()
    def ratio(key, root=GROUPS, col="model_LAI"):
        d = pairs(key, root=root)
        d["season"] = d["date"].map(seas)
        a = d.groupby(["lt", "season"])[col].mean().unstack()
        return a["low"] / a["high"]
    t = share.join(tg[["group", "canopy"]])
    t["HDHP"] = ratio("plot_gap", col="HDHP_sub")
    for k in ("plot_gap", "exp21d", "exp21b", "exp21", "exp21c"):
        t[k] = ratio(k)
    for k in ("exp21d", "exp21b", "exp21", "exp21c"):
        t[f"{k}_cone"] = ratio(k, CONE)
    t.to_csv(outdir / "evergreen_share.csv")
    src = "discussion_checks/evergreen_share.csv"
    for grp, s in (("all 24", t), ("mixed/coniferous", t[t["group"] == "mixed_conifer"])):
        for k in ("HDHP", "plot_gap", "exp21d", "exp21b", "exp21", "exp21c"):
            note("r of low/high season with the evergreen share in the cylinder", r(t.loc[s.index, k], s["green_cylinder"]), src, model=k, group=grp)
        for k in ("exp21d", "exp21b", "exp21", "exp21c"):
            note("r of the cone low/high season with the evergreen share in the cone", r(t.loc[s.index, f"{k}_cone"], s["green_cone"]), src, model=k, group=grp)
        note("r of HDHP low/high season with the evergreen share in the cone", r(t.loc[s.index, "HDHP"], s["green_cone"]), src, group=grp)
    dec = t[t["group"] == "deciduous"]
    lines = [r"\begin{table}[htbp]", r"  \centering", r"  \small",
             r"  \caption{Evergreen share of the crown returns and ratio of the LAI in the Low-LAI season to the LAI in the High-LAI season, at the $9$ mixed/coniferous positions and on average at the $15$ deciduous positions. The view cone is the aggregation of Appendix~\ref{app:cone}.}",
             "  % source: runs/summary/exp21_23/discussion_checks/evergreen_share.csv, from scripts/make_table_discussion_checks.py evergreen",
             r"  \label{tab:evergreen}", r"  \resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%", r"  \begin{tabular}{lccccccccc}", r"    \toprule",
             r"    & \multicolumn{2}{c}{Evergreen share} & & \multicolumn{3}{c}{LAI ratio, cylinder} & \multicolumn{3}{c}{LAI ratio, view cone} \\",
             r"    \cmidrule(lr){2-3}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
             r"    Position & Cylinder & View cone & HDHP-LAI & Gap fraction & Feature-MLP & PointNet++ & Feature-MLP & Random Forest & PointNet++ \\", r"    \midrule"]
    for lt, x in t[t["group"] == "mixed_conifer"].sort_values("green_cone", ascending=False).iterrows():
        lines.append(f"    {lt} & {num(x['green_cylinder'])} & {num(x['green_cone'])} & {num(x['HDHP'])} & {num(x['plot_gap'])} & {num(x['exp21d'])} & {num(x['exp21'])} & {num(x['exp21d_cone'])} & {num(x['exp21b_cone'])} & {num(x['exp21_cone'])} \\\\")
    lines += [r"    \midrule", "    $15$ deciduous (mean) & " + " & ".join(num(dec[c].mean()) for c in ("green_cylinder", "green_cone", "HDHP", "plot_gap", "exp21d", "exp21", "exp21d_cone", "exp21b_cone", "exp21_cone")) + r" \\"]
    write_tex("table_evergreen.tex", lines + [r"    \bottomrule", r"  \end{tabular}}", r"\end{table}"], outdir)


# --------------------------------------------------------------------------- #
# vertical profile shape                                                      #
# --------------------------------------------------------------------------- #
def cmd_profiles(outdir: Path) -> None:
    z = np.load(OUT / "cache" / "column_return_counts.npz", allow_pickle=False)
    sid = z["sample_id"].astype(str)
    cnt, ntot = z["cnt_s_ng"].astype(np.float64), z["n_total"].astype(np.float64)
    lt = np.array([s[:4] for s in sid])
    date = np.array([s[5:15] for s in sid])
    tg = pd.read_csv(GROUPS / "reference" / "trap_groups.csv").set_index("lt")
    grp = np.array([tg.loc[x, "group"] for x in lt])
    seas = season_of()
    on = np.array([seas.get(x) == "high" for x in date])
    k_mean = float(pd.read_csv(GROUPS / "plot_gap_geometry.csv")["k"].mean())
    keys = ["exp21d", "exp21b", "exp21", "exp21a", "exp21c"]

    def load(key):
        out = {}
        for p in ("deciduous", "mixed_conifer"):
            with np.load(PROFILES / key / f"profiles_{p}.npz", allow_pickle=False) as d:
                out |= dict(zip(d["sample_id"].astype(str), d["profile"]))
        return np.vstack([out[s] for s in sid])
    prof = {k: load(k) for k in keys}

    def shape(p):
        return p / p.sum()

    def mh(mask):
        c = cnt[mask].sum(0)
        above = np.cumsum(c[::-1])[::-1]
        p = np.clip(1 - above / ntot[mask].sum(), 1e-6, 1)
        return FACTOR * (np.log(np.r_[p[1:], 1.0]) - np.log(p)) / k_mean

    rows = []
    for gname, gm in (("deciduous", grp == "deciduous"), ("mixed_conifer", grp == "mixed_conifer")):
        m = gm & on
        sref, sret = shape(mh(m)), shape(cnt[m].sum(0))
        cc = cnt[m]
        good = cc.sum(1) > 50
        cret = (cc[good] * ZC).sum(1) / cc[good].sum(1)

        def row(name, s, total=np.nan, r_col=np.nan):
            return dict(group=gname, model=name, total=total, centroid=(s * ZC).sum(), below10=s[:5].sum(), b10_20=s[5:10].sum(),
                        b20_28=s[10:14].sum(), above28=s[14:].sum(), d_returns=0.5 * np.abs(s - sret).sum(), d_gap=0.5 * np.abs(s - sref).sum(), r_columns=r_col)
        rows.append(row("Returns", sret))
        rows.append(row("Gap-fraction profile", sref, mh(m).sum()))
        for k in keys:
            p = prof[k][m]
            q = p[good]
            ok = q.sum(1) > 0.05
            cp = (q[ok] * ZC).sum(1) / q[ok].sum(1)
            rows.append(row(LABEL[k], shape(p.mean(0)), p.sum(1).mean(), r(cp, cret[ok])))
    t = pd.DataFrame(rows)
    t.to_csv(outdir / "profile_shape_real.csv", index=False)

    syn = []
    for k in keys:
        d = np.load(REPO / "runs" / RUNS[k] / "eval" / "predictions_profile.npz", allow_pickle=True)
        base = np.array(["__rot" not in s and "__thin" not in s for s in d["sample_id"].astype(str)])
        gt, pr = d["gt"][base], d["pred"][base]
        ok = (gt.sum(1) > 0.5) & (pr.sum(1) > 0.05)
        cg, cp = (gt[ok] * ZC).sum(1) / gt[ok].sum(1), (pr[ok] * ZC).sum(1) / pr[ok].sum(1)
        syn.append(dict(key=k, model=LABEL[k], n=int(ok.sum()), n_base=int(base.sum()), centroid_mae_m=np.abs(cg - cp).mean(), r_centroid=r(cg, cp),
                        r2_profile=1 - ((pr - gt) ** 2).sum() / ((gt - gt.mean()) ** 2).sum()))
    pd.DataFrame(syn).to_csv(outdir / "profile_shape_synthetic.csv", index=False)
    s = pd.DataFrame(syn).set_index("model")

    head = [r"\begin{table}[htbp]", r"  \centering", r"  \small",
            r"  \caption{Vertical shape of the predicted LAI profile on the $8$ dates of the High-LAI season and on the $490$ base columns of the synthetic test stands. The distance is half the summed absolute difference of the shares per height bin of two profiles, and $r$ the correlation between the prediction columns of the mean height of the profile with that of the returns.}",
            "  % source: runs/summary/exp21_23/discussion_checks/profile_shape_real.csv and profile_shape_synthetic.csv, from scripts/make_table_discussion_checks.py profiles",
            r"  \label{tab:profile-shape}", r"  \resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
            r"  \begin{tabular}{lcccccccccc}", r"    \toprule",
            r"    & \multicolumn{4}{c}{Share per height (m)} & Mean & \multicolumn{2}{c}{Distance to} & Columns & \multicolumn{2}{c}{Synthetic stands} \\",
            r"    \cmidrule(lr){2-5}\cmidrule(lr){7-8}\cmidrule(lr){10-11}",
            r"    & $<10$ & $10$--$20$ & $20$--$28$ & $\geq 28$ & height (m) & returns & gap fraction & $r$ & mean height MAE (m) & $R^2_{1:1}$ \\", r"    \midrule"]
    body = []
    for i, (gname, title) in enumerate(GROUP_ROWS[1:]):
        if i:
            body.append(r"    \midrule")
        body.append(rf"    \multicolumn{{11}}{{l}}{{\emph{{{title}}}}} \\")
        for _, x in t[t["group"] == gname].iterrows():
            m = x["model"]
            d_ret = "" if m == "Returns" else num(x["d_returns"])
            d_gap = "" if m == "Gap-fraction profile" else num(x["d_gap"])
            rc = num(x["r_columns"]) if np.isfinite(x["r_columns"]) else ""
            sy = (f"{num(s.loc[m, 'centroid_mae_m'])} & {num(s.loc[m, 'r2_profile'])}" if m in s.index and i == 0 else " & ")
            body.append(f"    {m} & {num(x['below10'])} & {num(x['b10_20'])} & {num(x['b20_28'])} & {num(x['above28'])} & {num(x['centroid'], 1)} & {d_ret} & {d_gap} & {rc} & {sy} \\\\")
    write_tex("table_profile_shape.tex", head + body + [r"    \bottomrule", r"  \end{tabular}}", r"\end{table}"], outdir)


# --------------------------------------------------------------------------- #
# calibration out of sample                                                   #
# --------------------------------------------------------------------------- #
def cmd_calibration(outdir: Path) -> None:
    seas = season_of()
    rng = np.random.default_rng(20261104)
    rows = []
    gap_mean = pairs("plot_gap")["model_LAI"].mean()
    for key in FIVE:
        d = pairs(key)
        x, y = d["model_LAI"].to_numpy(), d["HDHP_sub"].to_numpy()
        lts, dts = d["lt"].to_numpy(), d["date"].to_numpy()
        ul, ud = np.unique(lts), np.unique(dts)
        on = np.array([t for t in ud if seas[t] == "high"])
        off = np.array([t for t in ud if seas[t] == "low"])

        def add(scheme, r2, rmse, lo=np.nan, hi=np.nan):
            rows.append(dict(key=key, model=LABEL[key], scheme=scheme, R2_1to1=r2, RMSE=rmse, R2_p10=lo, R2_p90=hi))
        s = scores(calibrated(x, y), y)
        add("in-sample", s["R2_1to1"], s["RMSE"])
        for scheme, ids, uniq in (("leave one position out", lts, ul), ("leave one date out", dts, ud)):
            p = np.zeros(len(x))
            for u in uniq:
                m = ids == u
                p[m] = calibrated(x, y, ~m)[m]
            s = scores(p, y)
            add(scheme, s["R2_1to1"], s["RMSE"])
        for scheme, n_pos, draw in (
                ("5 positions, 1 High-LAI and 1 Low-LAI date", 5, lambda: [rng.choice(on), rng.choice(off)]),
                ("10 positions, 1 High-LAI and 1 Low-LAI date", 10, lambda: [rng.choice(on), rng.choice(off)]),
                ("5 positions, 2 High-LAI and 2 Low-LAI dates", 5, lambda: list(rng.choice(on, 2, replace=False)) + list(rng.choice(off, 2, replace=False)))):
            v = []
            for _ in range(N_BOOT):
                sp, sd = rng.choice(ul, n_pos, replace=False), draw()
                tr = np.isin(lts, sp) & np.isin(dts, sd)
                te = ~np.isin(lts, sp) & ~np.isin(dts, sd)
                q = scores(calibrated(x, y, tr)[te], y[te])
                v.append((q["R2_1to1"], q["RMSE"]))
            v = np.array(v)
            add(scheme, np.median(v[:, 0]), np.median(v[:, 1]), np.percentile(v[:, 0], 10), np.percentile(v[:, 0], 90))
        first = dts < "2025-04-01"
        s = scores(calibrated(x, y, first)[~first], y[~first])
        add("fitted on 2024/25, scored on the later dates", s["R2_1to1"], s["RMSE"])
        s = scores(calibrated(x, y, ~first)[first], y[first])
        add("fitted on the later dates, scored on 2024/25", s["R2_1to1"], s["RMSE"])
        if key != "plot_gap":
            s = scores(x * gap_mean / x.mean(), y)
            add("scaled to the mean of the gap-fraction baseline", s["R2_1to1"], s["RMSE"])
            for fac in (0.69, 0.845, 1.0):
                s = scores(x * gap_mean / FACTOR * fac / x.mean(), y)
                note(f"scaled to the gap-fraction mean at factor {fac}, R2_1to1", s["R2_1to1"], "calibration_oos.csv", model=key)
    t = pd.DataFrame(rows)
    t.to_csv(outdir / "calibration_oos.csv", index=False)
    schemes = list(dict.fromkeys(t["scheme"]))
    lines = [r"\begin{table}[htbp]", r"  \centering", r"  \small",
             r"  \caption{Linear calibration against HDHP-LAI fitted on part of the observations and scored about the $1{:}1$ line on the others, over all $24$ reference positions. For the random subsets, the calibration is fitted on the chosen positions and dates and scored on all other positions and dates, and the table gives the median of $2{,}000$ draws. The last row uses no field data, and rescales each model by one factor to the mean of the gap-fraction baseline over all positions and dates.}",
             "  % source: runs/summary/exp21_23/discussion_checks/calibration_oos.csv, from scripts/make_table_discussion_checks.py calibration",
             r"  \label{tab:calibration-oos}", r"  \resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%", r"  \begin{tabular}{lccccc}", r"    \toprule",
             r"    Calibration & Gap fraction & Feature-MLP & Random Forest & PointNet++ & KPConv \\", r"    \midrule", r"    \multicolumn{6}{l}{\emph{$R^2_{1:1}$}} \\"]
    names = {"in-sample": "All observations (in-sample, $R^2_\\text{fit}$)", "leave one position out": "Leave one position out", "leave one date out": "Leave one date out"}
    for metric in ("R2_1to1", "RMSE"):
        if metric == "RMSE":
            lines += [r"    \midrule", r"    \multicolumn{6}{l}{\emph{$\mathrm{RMSE}_{1:1}$ (LAI units)}} \\"]
        for sc in schemes:
            cells = []
            for k in FIVE:
                x = t[(t["key"] == k) & (t["scheme"] == sc)]
                cells.append(num(x[metric].iloc[0]) if len(x) else "--")
            label = names.get(sc, sc[0].upper() + sc[1:])
            if metric == "RMSE" and sc == "in-sample":
                label = r"All observations (in-sample, $\mathrm{RMSE}_\text{fit}$)"
            lines.append(f"    {label} & " + " & ".join(cells) + r" \\")
    write_tex("table_calibration_oos.tex", lines + [r"    \bottomrule", r"  \end{tabular}}", r"\end{table}"], outdir)


COMMANDS = {"season": cmd_season, "gapvariants": cmd_gapvariants, "references": cmd_references, "evergreen": cmd_evergreen,
            "profiles": cmd_profiles, "calibration": cmd_calibration}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=[*COMMANDS, "all"])
    ap.add_argument("--outdir", default=str(OUT))
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for name, fn in COMMANDS.items():
        if args.what in (name, "all"):
            fn(outdir)
            print("done:", name, flush=True)
    if NUMBERS:
        path = outdir / "text_numbers.csv"
        new = pd.DataFrame(NUMBERS)
        if path.exists() and args.what != "all":
            old = pd.read_csv(path).fillna("")
            old = old[~old["quantity"].isin(new["quantity"])]
            new = pd.concat([old, new], ignore_index=True)
        new.to_csv(path, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
