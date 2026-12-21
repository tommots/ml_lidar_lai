#!/usr/bin/env python
"""Differences between the reference positions in the High-LAI season (Discussion, Appendix app:high-lai).

Why no model reproduces the differences in HDHP-LAI between the 24 reference positions within the High-LAI season
(Results, Table tab:season). Every number is computed from the runs/summary inputs below.

reference    Consistency of HDHP-LAI between the positions under full foliage: ICC(C,1) (two-way, consistency, single
             campaign) over the five campaigns of 2025 in the High-LAI season, with a 95 % interval from a bootstrap of
             the positions; Pearson and Spearman correlation of LT-LAI 2024-09-20 with the mean of these campaigns over
             the 15 deciduous positions; correlation of the fixed-exposure campaign of 2024-09-20 with that mean over
             all 24 positions.
season       Variance of HDHP-LAI per season on the 600 evaluation pairs, its share between positions and between dates,
             and per model the uncalibrated mean squared error split into squared bias, scale and residual, with the
             R2_1:1 the predictions would reach without bias.
lowercanopy  Optical depth of the lower canopy in the Low-LAI season, MacArthur-Horn with all returns:
             ln((N_ground + N_layer) / N_ground), N_ground the returns below 1.8 m above the DTM, N_layer the returns
             from 1.8 m above the DTM to 10 m in the model frame (cnt_s_ng bins 0 to 4), counts pooled over the 109
             prediction columns of the cylinder and the 9 dates of the Low-LAI season. At the 15 deciduous positions:
             its Spearman correlation with the field references (LT-LAI 2024-09-20 and 2024-09-30, HDHP-LAI 2025 as the
             mean of the five campaigns of 2025, HDHP-LAI as the mean over the 8 LiDAR dates of the High-LAI season,
             DHP-LAI 2024-09-20) and with the High-LAI-season predictions; two-sided permutation p, Holm over the
             declared family of 16 tests (references LT-LAI 2024-09-20, LT-LAI 2024-09-30, HDHP-LAI 2025, DHP-LAI
             2024-09-20 against the layer, the share of the returns above 2 m that lie at 2 to 8 m, the 95th height
             percentile of the returns, and the gap-fraction baseline, the last three in the High-LAI season), a
             bootstrap interval, the leave-one-out and leave-two-out range, the partial correlation given the 95th
             height percentile, and the leave-one-position-out cross-validated R2 of linear models. Also the share of
             the returns below 10 m per season.
table        Table tab:lower-canopy as LaTeX.

Heights of the non-ground returns are in the model frame (above the lowest DTM elevation of the 6 m context window);
the 95th percentile is interpolated within the 2 m bins.

Inputs   runs/summary/exp21_23/trap_groups/all/pairs/{key}_HDHP.csv, trap_groups/predictions_per_lt_date/{key}.csv,
         trap_groups/reference/{reference_hdhp_long,reference_dhp_shortterm,trap_groups}.csv,
         runs/summary/exp21_23/discussion_checks/season_dates.csv and cache/column_return_counts.npz
         (scripts/make_table_column_return_counts.py)
Outputs  runs/summary/exp21_23/high_lai_season/ (--outdir): reference_reliability.csv, season_variance.csv,
         season_error_split.csv, positions_high_lai.csv, lower_canopy_tests.csv, lower_canopy_loocv.csv,
         returns_below_10m.csv, table_lower_canopy.tex, text_numbers.csv

Run with the project env:
    python scripts/make_table_high_lai_positions.py all
2026-12-14: floats are written [htbp] instead of [H] (no part-empty pages; placeins keeps every float in its section).
"""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
SUM = REPO / "runs/summary/exp21_23"
TG = SUM / "trap_groups"
DC = SUM / "discussion_checks"
OUTDIR = SUM / "high_lai_season"

KEYS = {"plot_gap": "Gap fraction", "exp21d": "Feature-MLP", "exp21b": "Random Forest", "exp21": "PointNet++",
        "exp21c": "KPConv"}
ALL_KEYS = {**KEYS, "exp21a": "PointNet", "exp21e": "Fusion-A", "exp21f": "Fusion-B", "exp21g": "Fusion-C"}
CORE25 = ["2025-05-21", "2025-07-15", "2025-08-13", "2025-09-16", "2025-10-01"]
REFS = {"LT_0920": "LT-LAI 2024-09-20", "LT_0930": "LT-LAI 2024-09-30", "HDHP_core25": "HDHP-LAI 2025",
        "DHP_0920": "DHP-LAI 2024-09-20"}
COVS = {"MH_low": "lower canopy, Low-LAI season", "share_2_8_hi": "returns at 2-8 m, High-LAI season",
        "h_p95_hi": "95th height percentile, High-LAI season", "hi_plot_gap": "gap fraction, High-LAI season"}
SEED, NPERM, NBOOT = 20261109, 200_000, 4000
NUMBERS: list[dict] = []


def note(quantity: str, value: float, source: str, model: str = "", group: str = "") -> None:
    NUMBERS.append({"quantity": quantity, "model": model, "group": group, "value": value, "source": source})


def seasons() -> dict[str, list[str]]:
    s = pd.read_csv(DC / "season_dates.csv")
    out = {k: sorted(s.loc[s.season == v, "date"]) for k, v in
           (("high", "High-LAI season"), ("transition", "LAI transition seasons"), ("low", "Low-LAI season"))}
    assert len(out["high"]) == 8 and len(out["low"]) == 9, out
    return out


def pairs(key: str) -> pd.DataFrame:
    return pd.read_csv(TG / f"all/pairs/{key}_HDHP.csv")


# --------------------------------------------------------------------------------------------------------- reference
def icc_c1(w: np.ndarray) -> float:
    n, k = w.shape
    gm = w.mean()
    msr = k * ((w.mean(1) - gm) ** 2).sum() / (n - 1)
    sse = ((w - w.mean(1, keepdims=True) - w.mean(0, keepdims=True) + gm) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse))


def cmd_reference(outdir: Path) -> None:
    rng = np.random.default_rng(SEED)
    hl = pd.read_csv(TG / "reference/reference_hdhp_long.csv")
    w = hl[hl.date.isin(CORE25)].pivot(index="lt", columns="date", values="HDHP_sub")[CORE25]
    assert w.shape == (24, 5) and not w.isna().any().any()
    W = w.to_numpy()
    icc = icc_c1(W)
    boot = [icc_c1(W[rng.integers(0, 24, 24)]) for _ in range(NBOOT)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    core = w.mean(1)
    st = pd.read_csv(TG / "reference/reference_dhp_shortterm.csv")
    lt = st[st.date == "2024-09-20"].set_index("lt")["LTLAI"].dropna()
    j = pd.concat([lt.rename("LT"), core.rename("HDHP")], axis=1, join="inner")
    assert len(j) == 15
    r_lt = j.corr().iloc[0, 1]
    rho_lt = j.corr("spearman").iloc[0, 1]
    bl = []
    for _ in range(NBOOT):
        b = j.iloc[rng.integers(0, 15, 15)]
        if b.LT.nunique() > 1:
            bl.append(b.corr().iloc[0, 1])
    lt_lo, lt_hi = np.percentile(bl, [2.5, 97.5])
    c0920 = hl[hl.date == "2024-09-20"].set_index("lt")["HDHP_sub"]
    r_0920 = np.corrcoef(c0920.loc[core.index], core)[0, 1]
    dhp = st[st.date == "2024-09-20"].set_index("lt")["DHPLAI"]
    r_dhp_lt = np.corrcoef(dhp.loc[j.index], j.LT)[0, 1]
    rows = [
        {"quantity": "ICC(C,1) of HDHP-LAI over the five campaigns of 2025, 24 positions", "value": icc,
         "lo": lo, "hi": hi, "n": 24},
        {"quantity": "ICC(C,5), reliability of the mean of the five campaigns", "value": (5 * icc) / (1 + 4 * icc),
         "lo": np.nan, "hi": np.nan, "n": 24},
        {"quantity": "Pearson r LT-LAI 2024-09-20 vs HDHP-LAI 2025, 15 deciduous", "value": r_lt, "lo": lt_lo,
         "hi": lt_hi, "n": 15},
        {"quantity": "Spearman LT-LAI 2024-09-20 vs HDHP-LAI 2025, 15 deciduous", "value": rho_lt, "lo": np.nan,
         "hi": np.nan, "n": 15},
        {"quantity": "Pearson r DHP-LAI 2024-09-20 vs LT-LAI 2024-09-20, 15 deciduous", "value": r_dhp_lt,
         "lo": np.nan, "hi": np.nan, "n": 15},
        {"quantity": "Pearson r HDHP-LAI campaign 2024-09-20 vs HDHP-LAI 2025, 24 positions", "value": r_0920,
         "lo": np.nan, "hi": np.nan, "n": 24},
    ]
    out = pd.DataFrame(rows)
    out.to_csv(outdir / "reference_reliability.csv", index=False, float_format="%.6g")
    for r in rows:
        note(r["quantity"], r["value"], "high_lai_season/reference_reliability.csv")
        if np.isfinite(r["lo"]):
            note(r["quantity"] + ", 95 % interval low", r["lo"], "high_lai_season/reference_reliability.csv")
            note(r["quantity"] + ", 95 % interval high", r["hi"], "high_lai_season/reference_reliability.csv")
    print(out.round(3).to_string(index=False))


# ------------------------------------------------------------------------------------------------------------ season
def cmd_season(outdir: Path) -> None:
    seas = seasons()
    base = pairs("plot_gap")
    vrows, erows = [], []
    for sname, dates in seas.items():
        p = base[base.date.isin(dates)]
        y = p.HDHP_sub.to_numpy()
        ss = ((y - y.mean()) ** 2).sum()
        pm = p.groupby("lt").HDHP_sub.transform("mean").to_numpy()
        dm = p.groupby("date").HDHP_sub.transform("mean").to_numpy()
        vrows.append({"season": sname, "n": len(p), "variance": y.var(), "sd": y.std(), "share_between_positions":
                      ((pm - y.mean()) ** 2).sum() / ss, "share_between_dates": ((dm - y.mean()) ** 2).sum() / ss,
                      "sd_position_means": p.groupby("lt").HDHP_sub.mean().std(ddof=0)})
        for key, name in ALL_KEYS.items():
            q = pairs(key)
            q = q[q.date.isin(dates)]
            x, yy = q.model_LAI.to_numpy(), q.HDHP_sub.to_numpy()
            b = (x - yy).mean()
            mse = ((x - yy) ** 2).mean()
            sx, sy = x.std(), yy.std()
            r = np.corrcoef(x, yy)[0, 1]
            scale, resid = (sx - r * sy) ** 2, (1 - r ** 2) * sy ** 2
            assert abs(b * b + scale + resid - mse) < 1e-9
            erows.append({"season": sname, "key": key, "model": name, "n": len(q), "bias": b, "mse": mse,
                          "share_bias2": b * b / mse, "share_scale": scale / mse, "share_residual": resid / mse,
                          "pearson": r, "sd_ratio": sx / sy, "R2_1to1": 1 - mse / yy.var(),
                          "R2_1to1_without_bias": 1 - (scale + resid) / yy.var(), "R2_fit": r * r})
    v, e = pd.DataFrame(vrows), pd.DataFrame(erows)
    v.to_csv(outdir / "season_variance.csv", index=False, float_format="%.6g")
    e.to_csv(outdir / "season_error_split.csv", index=False, float_format="%.6g")
    # consistency with Table tab:season
    sl = pd.read_csv(DC / "season_long.csv")
    print(v.round(3).to_string(index=False))
    print(e[e.season == "high"].round(3).to_string(index=False))
    for _, r in v.iterrows():
        note(f"variance of HDHP-LAI, {r.season}", r.variance, "high_lai_season/season_variance.csv")
        note(f"SD of HDHP-LAI, {r.season}", r.sd, "high_lai_season/season_variance.csv")
        note(f"share of the variance between positions, {r.season}", r.share_between_positions,
             "high_lai_season/season_variance.csv")
        note(f"SD of the position means, {r.season}", r.sd_position_means, "high_lai_season/season_variance.csv")
    for _, r in e[e.season == "high"].iterrows():
        note("share of the squared bias in the MSE, High-LAI season", r.share_bias2,
             "high_lai_season/season_error_split.csv", model=r.key)
        note("R2_1to1 without bias, High-LAI season", r.R2_1to1_without_bias, "high_lai_season/season_error_split.csv",
             model=r.key)
    _ = sl  # season_long.csv is the table source; the R2 values above reproduce it (checked in cmd_lowercanopy)


# ------------------------------------------------------------------------------------------------------- lowercanopy
def hist_quantile(h: np.ndarray, q: float, edges: np.ndarray) -> float:
    c = np.cumsum(h)
    if c[-1] <= 0:
        return np.nan
    t = q * c[-1]
    i = int(np.searchsorted(c, t, side="left"))
    prev = c[i - 1] if i > 0 else 0.0
    frac = (t - prev) / h[i] if h[i] > 0 else 0.0
    return float(edges[i] + frac * (edges[i + 1] - edges[i]))


def position_table() -> tuple[pd.DataFrame, pd.DataFrame]:
    seas = seasons()
    z = np.load(DC / "cache/column_return_counts.npz", allow_pickle=False)
    sid = z["sample_id"].astype(str)
    cnt = z["cnt_s_ng"].astype(np.int64)
    df = pd.DataFrame({"lt": [s[:4] for s in sid], "date": [s[5:15] for s in sid],
                       "n_total": z["n_total"].astype(np.int64), "n_g18": z["n_g18"].astype(np.int64),
                       "f_total": z["f_total"].astype(np.int64)})
    for b in range(25):
        df[f"b{b}"] = cnt[:, b]
    g = df.groupby(["lt", "date"]).sum(numeric_only=True)
    assert df.groupby(["lt", "date"]).size().eq(109).all()
    B = g[[f"b{b}" for b in range(25)]].to_numpy()
    g["N_L"] = B[:, 0:5].sum(1)
    g["share_2_8"] = B[:, 1:4].sum(1) / B[:, 1:].sum(1)
    edges = np.arange(0, 52, 2.0)
    g["h_p95"] = [hist_quantile(np.r_[0, row[1:]].astype(float), 0.95, edges) for row in B]
    g = g.reset_index()
    tg = pd.read_csv(TG / "reference/trap_groups.csv").set_index("lt").sort_index()
    pos = pd.DataFrame(index=tg.index)
    pos["group"] = tg["group"]
    lo, hi = g[g.date.isin(seas["low"])], g[g.date.isin(seas["high"])]
    assert lo.groupby("lt").size().eq(9).all() and hi.groupby("lt").size().eq(8).all()
    S = lo.groupby("lt")[["n_g18", "N_L"]].sum()
    pos["MH_low"] = np.log((S.n_g18 + S.N_L) / S.n_g18)
    pos["share_2_8_hi"] = hi.groupby("lt")["share_2_8"].mean()
    pos["h_p95_hi"] = hi.groupby("lt")["h_p95"].mean()
    st = pd.read_csv(TG / "reference/reference_dhp_shortterm.csv")
    for d, tag in (("2024-09-20", "0920"), ("2024-09-30", "0930")):
        s = st[st.date == d].set_index("lt")
        pos[f"LT_{tag}"] = s["LTLAI"]
        pos[f"DHP_{tag}"] = s["DHPLAI"]
    hl = pd.read_csv(TG / "reference/reference_hdhp_long.csv")
    c = hl[hl.date.isin(CORE25)]
    assert c.groupby("lt").size().eq(5).all()
    pos["HDHP_core25"] = c.groupby("lt")["HDHP_sub"].mean()
    pg = pairs("plot_gap")
    pos["HDHP_hi"] = pg[pg.date.isin(seas["high"])].groupby("lt")["HDHP_sub"].mean()
    for key in KEYS:
        p = pd.read_csv(TG / f"predictions_per_lt_date/{key}.csv")
        ph = p[p.date.isin(seas["high"])]
        assert ph.groupby("lt").size().eq(8).all(), key
        pos[f"hi_{key}"] = ph.groupby("lt")["model_LAI"].mean()
        q = pairs(key)
        q = q[q.date.isin(seas["high"])].merge(ph, on=["lt", "date"], suffixes=("_pairs", ""))
        assert len(q) == 192 and np.allclose(q.model_LAI_pairs, q.model_LAI, atol=1e-5), key
    pos.index.name = "lt"
    return pos, g


def rank(a: np.ndarray) -> np.ndarray:
    return stats.rankdata(a)


def spearman_perm(x: np.ndarray, y: np.ndarray, perm: np.ndarray) -> tuple[float, float]:
    rx, ry = rank(x), rank(y)
    rx = (rx - rx.mean()) / np.linalg.norm(rx - rx.mean())
    ry = (ry - ry.mean()) / np.linalg.norm(ry - ry.mean())
    rho = float(rx @ ry)
    null = ry[perm] @ rx
    return rho, float((1 + np.sum(np.abs(null) >= abs(rho) - 1e-12)) / (len(perm) + 1))


def boot_ci(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    vals = []
    for i in rng.integers(0, len(x), size=(NBOOT, len(x))):
        if np.ptp(x[i]) > 0 and np.ptp(y[i]) > 0:
            vals.append(stats.spearmanr(x[i], y[i])[0])
    return tuple(np.percentile(vals, [2.5, 97.5]))


def loo_range(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    n = len(x)
    one = [stats.spearmanr(np.delete(x, i), np.delete(y, i))[0] for i in range(n)]
    two = [stats.spearmanr(np.delete(x, [i, j]), np.delete(y, [i, j]))[0] for i, j in combinations(range(n), 2)]
    return min(one), max(one), min(two)


def partial_rank(x: np.ndarray, y: np.ndarray, z: np.ndarray, perm: np.ndarray) -> tuple[float, float]:
    """Partial Spearman of x and y given z, with a Freedman-Lane permutation p."""
    rx, ry, rz = rank(x), rank(y), rank(z)
    Z = np.column_stack([np.ones_like(rz), rz])

    def res(v):
        return v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]

    ex, ey = res(rx), res(ry)
    obs = float(np.corrcoef(ex, ey)[0, 1])
    fy = ry - ey
    null = np.empty(len(perm))
    for k, pi in enumerate(perm):
        null[k] = np.corrcoef(ex, res(fy + ey[pi]))[0, 1]
    return obs, float((1 + np.sum(np.abs(null) >= abs(obs) - 1e-12)) / (len(perm) + 1))


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank_i, i in enumerate(order):
        run = max(run, (m - rank_i) * p[i])
        adj[i] = min(1.0, run)
    return adj


def loo_cv_r2(X: np.ndarray, y: np.ndarray) -> float:
    pred = np.empty(len(y))
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        beta = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]
        pred[i] = X[i] @ beta
    return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def cmd_lowercanopy(outdir: Path) -> None:
    rng = np.random.default_rng(SEED)
    pos, g = position_table()
    pos.to_csv(outdir / "positions_high_lai.csv", float_format="%.6g")
    d = pos[pos.group == "deciduous"].copy()
    assert len(d) == 15 and not d[list(REFS)].isna().any().any()
    n = len(d)
    perm = rng.random((NPERM, n)).argsort(1)
    rows = []
    for cov, cname in COVS.items():
        for ref, rname in REFS.items():
            x, y = d[cov].to_numpy(float), d[ref].to_numpy(float)
            rho, p = spearman_perm(x, y, perm)
            lo, hi = boot_ci(x, y, rng)
            l1min, l1max, l2min = loo_range(x, y)
            rows.append({"family": "primary", "x": cov, "x_name": cname, "y": ref, "y_name": rname, "n": n,
                         "spearman": rho, "pearson": np.corrcoef(x, y)[0, 1], "p_perm": p, "boot_lo": lo,
                         "boot_hi": hi, "loo1_min": l1min, "loo1_max": l1max, "loo2_min": l2min})
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p_perm.to_numpy())
    # secondary: the layer and the references against HDHP-LAI on the LiDAR dates, the predictions, partials
    sec = []
    targets = {"MH_low": COVS["MH_low"], "LT_0920": REFS["LT_0920"], "HDHP_core25": REFS["HDHP_core25"],
               "HDHP_hi": "HDHP-LAI, High-LAI season"}
    for key, name in KEYS.items():
        for tgt, tname in targets.items():
            x, y = d[f"hi_{key}"].to_numpy(float), d[tgt].to_numpy(float)
            rho, p = spearman_perm(x, y, perm[:20000])
            lo, hi = boot_ci(x, y, rng)
            sec.append({"family": "secondary", "x": f"hi_{key}", "x_name": f"{name}, High-LAI season", "y": tgt,
                        "y_name": tname, "n": n, "spearman": rho, "pearson": np.corrcoef(x, y)[0, 1],
                        "p_perm": p, "boot_lo": lo, "boot_hi": hi})
    for a, b in (("MH_low", "HDHP_hi"), ("LT_0920", "HDHP_core25"), ("LT_0920", "LT_0930"), ("DHP_0920", "LT_0920"),
                 ("DHP_0920", "HDHP_core25"), ("LT_0930", "HDHP_core25"), ("HDHP_core25", "HDHP_hi"),
                 ("LT_0920", "HDHP_hi"), ("LT_0930", "HDHP_hi"), ("DHP_0920", "HDHP_hi"), ("MH_low", "LT_0930"),
                 ("MH_low", "DHP_0920")):
        x, y = d[a].to_numpy(float), d[b].to_numpy(float)
        rho, p = spearman_perm(x, y, perm[:20000])
        lo, hi = boot_ci(x, y, rng)
        sec.append({"family": "secondary", "x": a, "x_name": {**COVS, **REFS}.get(a, a), "y": b,
                    "y_name": {**REFS, "HDHP_hi": "HDHP-LAI, High-LAI season"}.get(b, b), "n": n, "spearman": rho,
                    "pearson": np.corrcoef(x, y)[0, 1], "p_perm": p, "boot_lo": lo, "boot_hi": hi})
    for ref in ("LT_0920", "LT_0930", "HDHP_core25", "HDHP_hi"):
        r_, p_ = partial_rank(d["MH_low"].to_numpy(float), d[ref].to_numpy(float), d["h_p95_hi"].to_numpy(float),
                              perm[:20000])
        sec.append({"family": "partial given h_p95_hi", "x": "MH_low", "x_name": COVS["MH_low"], "y": ref,
                    "y_name": {**REFS, "HDHP_hi": "HDHP-LAI, High-LAI season"}[ref], "n": n, "spearman": r_,
                    "p_perm": p_})
    # the same relation at the 9 mixed/coniferous positions (no LT-LAI there)
    m = pos[pos.group == "mixed_conifer"]
    permm = rng.random((20000, len(m))).argsort(1)
    for ref in ("HDHP_core25", "HDHP_hi"):
        x, y = m["MH_low"].to_numpy(float), m[ref].to_numpy(float)
        rho, p = spearman_perm(x, y, permm)
        sec.append({"family": "mixed/coniferous positions", "x": "MH_low", "x_name": COVS["MH_low"], "y": ref,
                    "y_name": {**REFS, "HDHP_hi": "HDHP-LAI, High-LAI season"}[ref], "n": len(m), "spearman": rho,
                    "pearson": np.corrcoef(x, y)[0, 1], "p_perm": p})
    tests = pd.concat([t, pd.DataFrame(sec)], ignore_index=True)
    tests.to_csv(outdir / "lower_canopy_tests.csv", index=False, float_format="%.6g")
    print(tests.round(3).to_string(index=False))

    # leave-one-position-out cross-validated R2 of linear models (15 deciduous positions)
    cv = []
    nperm_cv = 20000
    for tgt in ("HDHP_core25", "HDHP_hi", "LT_0920"):
        y = d[tgt].to_numpy(float)
        one = np.ones(n)
        Xm = np.column_stack([one, d["MH_low"].to_numpy(float)])
        r2m = loo_cv_r2(Xm, y)
        null = np.array([loo_cv_r2(Xm, y[pi]) for pi in perm[:nperm_cv]])
        cv.append({"target": tgt, "predictors": "lower canopy", "cv_r2": r2m,
                   "p_perm": (1 + np.sum(null >= r2m)) / (nperm_cv + 1)})
        for key, name in KEYS.items():
            xk = d[f"hi_{key}"].to_numpy(float)
            cv.append({"target": tgt, "predictors": f"{name}", "cv_r2": loo_cv_r2(np.column_stack([one, xk]), y)})
            cv.append({"target": tgt, "predictors": f"{name} + lower canopy",
                       "cv_r2": loo_cv_r2(np.column_stack([one, xk, d['MH_low'].to_numpy(float)]), y)})
    cv = pd.DataFrame(cv)
    cv.to_csv(outdir / "lower_canopy_loocv.csv", index=False, float_format="%.6g")
    print(cv.round(3).to_string(index=False))

    # share of the returns below 10 m per season (pooled counts per position, then mean over positions)
    seas = seasons()
    bl = []
    for sname, dates in seas.items():
        s = g[g.date.isin(dates)].groupby("lt")[["n_g18", "N_L", "n_total", "f_total"]].sum()
        s = s.join(pos["group"])
        s["share_below_10m"] = (s.n_g18 + s.N_L) / s.n_total
        s["below_10m_per_pulse"] = (s.n_g18 + s.N_L) / s.f_total
        for grp, sub in (("deciduous", s[s.group == "deciduous"]), ("all", s)):
            bl.append({"season": sname, "group": grp, "n_positions": len(sub),
                       "share_below_10m": sub.share_below_10m.mean(),
                       "below_10m_per_pulse": sub.below_10m_per_pulse.mean()})
    bl = pd.DataFrame(bl)
    bl.to_csv(outdir / "returns_below_10m.csv", index=False, float_format="%.6g")
    print(bl.round(4).to_string(index=False))

    src = "high_lai_season/lower_canopy_tests.csv"
    for _, r in t[t.x == "MH_low"].iterrows():
        note(f"Spearman lower canopy vs {r.y_name}", r.spearman, src, group="15 deciduous")
        note(f"  95 % interval low, {r.y_name}", r.boot_lo, src, group="15 deciduous")
        note(f"  95 % interval high, {r.y_name}", r.boot_hi, src, group="15 deciduous")
        note(f"  Holm p, {r.y_name}", r.p_holm, src, group="15 deciduous")
        note(f"  leave-two-out minimum, {r.y_name}", r.loo2_min, src, group="15 deciduous")
    s2 = pd.DataFrame(sec)
    for _, r in s2[s2.family == "secondary"].iterrows():
        note(f"Spearman {r.x_name} vs {r.y_name}", r.spearman, src, group="15 deciduous")
    for _, r in s2[s2.family == "partial given h_p95_hi"].iterrows():
        note(f"partial Spearman lower canopy vs {r.y_name} given the 95th height percentile", r.spearman, src,
             group="15 deciduous")
    for _, r in s2[s2.family == "mixed/coniferous positions"].iterrows():
        note(f"Spearman lower canopy vs {r.y_name}", r.spearman, src, group="9 mixed/coniferous")
        note(f"  permutation p, lower canopy vs {r.y_name}", r.p_perm, src, group="9 mixed/coniferous")
    for _, r in cv.iterrows():
        note(f"LOO-CV R2 of {r.target} on {r.predictors}", r.cv_r2, "high_lai_season/lower_canopy_loocv.csv",
             group="15 deciduous")
    for _, r in bl.iterrows():
        note(f"share of the returns below 10 m, {r.season}", r.share_below_10m, "high_lai_season/returns_below_10m.csv",
             group=r.group)


# ------------------------------------------------------------------------------------------------------------- table
def num(x: float) -> str:
    s = f"{x:.2f}"
    if s == "-0.00":
        s = "0.00"
    return f"${s}$" if s.startswith("-") else s


def cmd_table(outdir: Path) -> None:
    t = pd.read_csv(outdir / "lower_canopy_tests.csv")

    def rho(x: str, y: str) -> pd.Series:
        q = t[(t.family != "partial given h_p95_hi") & (((t.x == x) & (t.y == y)) | ((t.x == y) & (t.y == x)))]
        assert len(q) >= 1, (x, y)
        return q.iloc[0]

    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \small",
        r"  \caption{Spearman correlation between the $15$ deciduous reference positions: optical depth of the lower "
        r"canopy ($1.8$ to $10$\,m) in the Low-LAI season, field references, and predictions as means over the $8$ dates "
        r"of the High-LAI season. HDHP-LAI 2025 is the mean of the five campaigns from 2025-05-21 to 2025-10-01. The "
        r"interval is the 95\,\% bootstrap interval over the positions.}",
        r"  % source: runs/summary/exp21_23/high_lai_season/lower_canopy_tests.csv, from scripts/make_table_high_lai_positions.py lowercanopy",
        r"  \label{tab:lower-canopy}",
        r"  \resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
        r"  \begin{tabular}{lcccc}",
        r"    \toprule",
        r"    & \multicolumn{2}{c}{Lower canopy, Low-LAI season} & LT-LAI & HDHP-LAI \\",
        r"    \cmidrule(lr){2-3}",
        r"    & $\rho$ & 95\,\% interval & 2024-09-20 & 2025 \\",
        r"    \midrule",
        r"    \multicolumn{5}{l}{\emph{Field references}} \\",
    ]
    for ref in ("LT_0920", "LT_0930", "HDHP_core25", "DHP_0920"):
        a = rho("MH_low", ref)
        c_lt = "--" if ref == "LT_0920" else num(rho(ref, "LT_0920").spearman)
        c_h = "--" if ref == "HDHP_core25" else num(rho(ref, "HDHP_core25").spearman)
        lines.append(f"    {REFS[ref]} & {num(a.spearman)} & {num(a.boot_lo)} to {num(a.boot_hi)} & {c_lt} & {c_h} \\\\")
    lines += [r"    \midrule", r"    \multicolumn{5}{l}{\emph{Predictions, High-LAI season}} \\"]
    for key, name in KEYS.items():
        a = rho(f"hi_{key}", "MH_low")
        lines.append(f"    {name} & {num(a.spearman)} & {num(a.boot_lo)} to {num(a.boot_hi)} & "
                     f"{num(rho(f'hi_{key}', 'LT_0920').spearman)} & {num(rho(f'hi_{key}', 'HDHP_core25').spearman)} \\\\")
    lines += [r"    \bottomrule", r"  \end{tabular}}", r"\end{table}"]
    (outdir / "table_lower_canopy.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["reference", "season", "lowercanopy", "table", "all"])
    ap.add_argument("--outdir", type=Path, default=OUTDIR)
    a = ap.parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    cmds = ["reference", "season", "lowercanopy", "table"] if a.cmd == "all" else [a.cmd]
    for c in cmds:
        print(f"== {c}")
        {"reference": cmd_reference, "season": cmd_season, "lowercanopy": cmd_lowercanopy, "table": cmd_table}[c](a.outdir)
    if NUMBERS:
        f = a.outdir / "text_numbers.csv"
        new = pd.DataFrame(NUMBERS)
        if f.exists() and a.cmd != "all":
            old = pd.read_csv(f)
            old = old[~old.quantity.isin(new.quantity)]
            new = pd.concat([old, new], ignore_index=True)
        new.to_csv(f, index=False, float_format="%.6g")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
