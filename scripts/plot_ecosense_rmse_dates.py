#!/usr/bin/env python
"""RMSE over the 24 ECOSENSE reference positions on each LiDAR acquisition date (paper float fig:rmse-dates).

The appendix figure shows the error of each method as a time series over the record, averaged over all reference
positions on each date.

For every method and LiDAR date with HDHP-LAI (25 dates), the RMSE is taken over the 24 reference positions:
    uncalibrated  RMSE_1:1 = sqrt(mean over positions of (prediction - HDHP-LAI)^2)
    calibrated    RMSE_fit, with the paper's calibration: one OLS fit of HDHP-LAI on the prediction per method, over
                  all 24 positions and all 25 dates (as in fig:eco-timeseries), applied on every date (not refitted)
Layout: one row, uncalibrated and calibrated columns, the gap-fraction baseline, the Feature-MLP and PointNet++ in
their paper colors (scripts/plot_ecosense_timeseries.py METHODS, rebound to the second model generation as in
scripts/make_paper_v2_ecosense.py). Drawn at the printed text width of 16 cm with the paper's font sizes.

Both panels show the standard deviation of HDHP-LAI between the 24 reference positions on each date, as a dashed
reference line. It is the population SD (denominator n = 24), which
equals the RMSE of predicting the mean HDHP-LAI of the date at every position. An RMSE below the line therefore means
that a method is more accurate on that date than this date mean; an RMSE at or above it means that it is not, where
the error can include a mean error of the date (bias) that the date mean does not have, so it does not by itself say
how well the method orders the reference positions. rmse_per_date.csv holds the SD and the ratios RMSE / SD,
text_numbers.csv their ranges. The reference line is drawn above the method lines, so it stays visible where it
meets them.

Inputs   runs/summary/exp21_23/trap_groups/all/pairs/<key>_HDHP.csv        (24 positions x 25 dates)
         runs/summary/exp21_23/discussion_checks/season_dates.csv            (deciduous mean HDHP-LAI per date)
Outputs  runs/summary/exp21_23/trap_groups/paper_rmse_dates/
             fig_ecosense_rmse_dates_hdhp.{pdf,png}   fig:rmse-dates
             rmse_per_date.csv                        per method and date: n, RMSE_1:1, RMSE_fit, bias, the date's
                                                      deciduous mean HDHP-LAI and season name, the SD of HDHP-LAI
                                                      between the reference positions (sd_between_positions) and
                                                      the ratios rmse_1to1 / SD and rmse_fit / SD
             text_numbers.csv                         the ranges quoted in the manuscript

Run with the project env from the repo root:
    python scripts/plot_ecosense_rmse_dates.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
GROUPS_DIR = REPO / "runs" / "summary" / "exp21_23" / "trap_groups"
SEASON_DATES = REPO / "runs" / "summary" / "exp21_23" / "discussion_checks" / "season_dates.csv"

# The three main-text methods in the paper's order and colors (plot_ecosense_timeseries.METHODS, second generation).
METHODS = [
    dict(key="plot_gap", label="Gap-fraction baseline", color="#c1553f"),
    dict(key="exp21d", label="Feature-MLP", color="#4f8a4a"),
    dict(key="exp21", label="PointNet++", color="#3a6ea5"),
]
STATES = [("rmse_1to1", r"$\mathrm{RMSE}_{1:1}$ (uncalibrated)"), ("rmse_fit", r"$\mathrm{RMSE}_\mathrm{fit}$ (calibrated)")]
# Reference line: SD of HDHP-LAI between the 24 reference positions on each date.
SD_LINE = dict(color="#6e6e6e", ls=(0, (4, 2)), lw=1.2, label="SD of HDHP-LAI between reference positions")
GRID, INK, INK2 = "#dddddd", "#1a1a1a", "#555555"
CM = 1 / 2.54

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5,
    "axes.edgecolor": "#666666", "axes.linewidth": 0.8, "axes.labelcolor": INK,
    "axes.titlesize": 10, "axes.labelsize": 9.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False, "figure.dpi": 130,
})


def per_date(groups_dir: Path) -> pd.DataFrame:
    seas = pd.read_csv(SEASON_DATES).set_index("date")
    rows, refs = [], []
    for m in METHODS:
        d = pd.read_csv(groups_dir / "all" / "pairs" / f"{m['key']}_HDHP.csv")
        assert len(d) == 600 and d["lt"].nunique() == 24 and d["date"].nunique() == 25, m["key"]
        refs.append(d.set_index(["lt", "date"])["HDHP_sub"].sort_index())
        slope, offset = np.polyfit(d["model_LAI"], d["HDHP_sub"], 1)     # one calibration over all 600 pairs
        d["cal"] = slope * d["model_LAI"] + offset
        for date, g in d.groupby("date"):
            e, ef = g["model_LAI"] - g["HDHP_sub"], g["cal"] - g["HDHP_sub"]
            rows.append(dict(date=date, key=m["key"], model=m["label"], n=len(g),
                             rmse_1to1=float(np.sqrt((e ** 2).mean())), rmse_fit=float(np.sqrt((ef ** 2).mean())),
                             bias=float(e.mean()), calibration_slope=slope, calibration_offset=offset,
                             deciduous_mean_HDHP=float(seas.loc[date, "deciduous_mean_HDHP_LAI"]),
                             season=seas.loc[date, "season"],
                             # population SD of the reference between the 24 positions on this date,
                             # the RMSE of predicting the date mean at every position
                             sd_between_positions=float(g["HDHP_sub"].std(ddof=0))))
    for r in refs[1:]:                     # every method is scored against the same HDHP-LAI pairs
        assert r.index.equals(refs[0].index) and np.allclose(r.to_numpy(), refs[0].to_numpy())
    t = pd.DataFrame(rows)
    assert (t["n"] == 24).all()
    t["ratio_1to1"] = t["rmse_1to1"] / t["sd_between_positions"]
    t["ratio_fit"] = t["rmse_fit"] / t["sd_between_positions"]
    return t


def numbers(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in METHODS:
        x = t[t["key"] == m["key"]]
        for col in ("rmse_1to1", "rmse_fit"):
            lo, hi = x.loc[x[col].idxmin()], x.loc[x[col].idxmax()]
            rows.append(dict(model=m["label"], metric=col, minimum=lo[col], date_of_minimum=lo["date"],
                             deciduous_mean_at_minimum=lo["deciduous_mean_HDHP"], maximum=hi[col],
                             date_of_maximum=hi["date"], deciduous_mean_at_maximum=hi["deciduous_mean_HDHP"]))
            for season, xs in x.groupby("season"):
                rows.append(dict(model=m["label"], metric=f"{col}, range on the dates of the {season}",
                                 minimum=xs[col].min(), maximum=xs[col].max()))
    trained = t[t["key"] != "plot_gap"]
    rows.append(dict(model="Feature-MLP and PointNet++", metric="rmse_fit", minimum=trained["rmse_fit"].min(),
                     maximum=trained["rmse_fit"].max()))
    # the SD of HDHP-LAI between the reference positions (one value per date) and the ratios RMSE / SD
    sd = t.drop_duplicates("date")
    lo, hi = sd.loc[sd["sd_between_positions"].idxmin()], sd.loc[sd["sd_between_positions"].idxmax()]
    rows.append(dict(model="HDHP-LAI", metric="sd_between_positions", minimum=lo["sd_between_positions"],
                     date_of_minimum=lo["date"], deciduous_mean_at_minimum=lo["deciduous_mean_HDHP"],
                     maximum=hi["sd_between_positions"], date_of_maximum=hi["date"],
                     deciduous_mean_at_maximum=hi["deciduous_mean_HDHP"]))
    for season, xs in sd.groupby("season"):
        rows.append(dict(model="HDHP-LAI", metric=f"sd_between_positions, range on the dates of the {season}",
                         minimum=xs["sd_between_positions"].min(), maximum=xs["sd_between_positions"].max()))
    for col in ("ratio_1to1", "ratio_fit"):
        for m in METHODS:
            for season, xs in t[t["key"] == m["key"]].groupby("season"):
                rows.append(dict(model=m["label"], metric=f"{col}, range on the dates of the {season}",
                                 minimum=xs[col].min(), maximum=xs[col].max()))
        for label, sub in (("all three methods", t), ("Feature-MLP and PointNet++", trained)):
            for season, xs in sub.groupby("season"):
                rows.append(dict(model=label, metric=f"{col}, range on the dates of the {season}",
                                 minimum=xs[col].min(), maximum=xs[col].max()))
    return pd.DataFrame(rows)


def figure(t: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16 * CM, 6.9 * CM), sharex=True)
    sd = t.drop_duplicates("date").assign(date=lambda v: pd.to_datetime(v["date"])).sort_values("date")
    for ax, (col, title) in zip(axes, STATES):
        for m in METHODS:
            x = t[t["key"] == m["key"]].assign(date=lambda v: pd.to_datetime(v["date"])).sort_values("date")
            ax.plot(x["date"], x[col], color=m["color"], lw=1.4, marker="o", ms=2.6, label=m["label"], zorder=3)
        ax.plot(sd["date"], sd["sd_between_positions"], zorder=4, **SD_LINE)     # above the methods
        ax.set_ylim(0, None)
        ax.grid(True, color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(title, color=INK)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 5, 9)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        for lab in ax.get_xticklabels():
            lab.set_rotation(30)
            lab.set_ha("right")
        ax.set_xlabel("acquisition date")
    axes[0].set_ylabel("RMSE (LAI units)")     # the SD line is the RMSE of the date mean (caption)
    handles, labels = axes[0].get_legend_handles_labels()
    # two legend rows, the methods above the reference line, so the figure keeps the 16 cm text width
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.legend(handles[:len(METHODS)], labels[:len(METHODS)], loc="lower center", ncol=len(METHODS), fontsize=8.5,
               bbox_to_anchor=(0.5, 0.075))
    fig.legend(handles[len(METHODS):], labels[len(METHODS):], loc="lower center", ncol=1, fontsize=8.5,
               bbox_to_anchor=(0.5, 0.0), handlelength=2.6)
    for ext in ("pdf", "png"):
        # no creation date in the PDF, so a rerun can be compared byte for byte
        fig.savefig(out.with_suffix(f".{ext}"), bbox_inches="tight", dpi=300 if ext == "png" else None,
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--groups-dir", type=Path, default=GROUPS_DIR)
    ap.add_argument("--outdir", type=Path, default=GROUPS_DIR / "paper_rmse_dates")
    a = ap.parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    t = per_date(a.groups_dir)
    t.to_csv(a.outdir / "rmse_per_date.csv", index=False)
    numbers(t).to_csv(a.outdir / "text_numbers.csv", index=False)
    figure(t, a.outdir / "fig_ecosense_rmse_dates_hdhp")
    print(f"wrote {a.outdir}/fig_ecosense_rmse_dates_hdhp.{{pdf,png}}, rmse_per_date.csv, text_numbers.csv")


if __name__ == "__main__":
    main()
