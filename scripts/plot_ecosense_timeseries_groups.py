#!/usr/bin/env python
"""ECOSENSE time series against HDHP-LAI over the 24-trap network.

This generator draws the fig_ecosense_timeseries_hdhp_<trap> figure from the 24-trap data, with the two-parameter calibration
fitted over all 24 traps and all dates, so the calibrated series shown for a trap is not
fitted to that trap. HDHP-LAI is drawn, as there, at the flight dates it is interpolated to.
scripts/make_paper_v2_ecosense.py draws fig:eco-timeseries for the second model generation.

Layout (--layout):
    row   (default)  one row: uncalibrated (1:1) and calibrated (fit)
          columns, every method in the same panel in its color (pet.METHODS)
    grid  pet.fig_timeseries_trap: methods in rows, the same two columns
With --layout row and several --traps, one more figure stacks the traps in rows
(fig_ecosense_timeseries_groups_hdhp_<trap>_<trap>..., the paper's fig:eco-timeseries), with
the litter-trap group marked as in fig_ecosense_scatter_groups_hdhp: tree symbol in every
panel, group name in the row label.

Default traps: LT11, the trap with the highest peak HDHP-LAI of all 24, and LT12, a
conifer-dominated trap of the mixed/coniferous group (evergreen share 1.0 in
runs/summary/exp14_17/trap_groups/reference/trap_groups.csv).

Inputs
------
    runs/summary/exp14_17/trap_groups/predictions_per_lt_date/<key>.csv  all flights
    runs/summary/exp14_17/trap_groups/all/pairs/<key>_HDHP.csv           HDHP-LAI at flights
    runs/summary/exp14_17/trap_groups/reference/trap_groups.csv          canopy class
    (--groups-dir replaces runs/summary/exp14_17/trap_groups, e.g. by the view-cone
    variant runs/summary/exp14_17/trap_groups_cone)

Outputs  runs/summary/exp14_17/trap_groups/paper/fig_ecosense_timeseries_groups_hdhp_<trap>.{pdf,png}
         (--outdir, default <groups-dir>/paper)

Run with the project env:
    python \
        scripts/plot_ecosense_timeseries_groups.py --traps LT11 LT12
"""
from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import plot_ecosense_timeseries as pet    # noqa: E402  (METHODS, fig_timeseries_trap, ...)

GROUPS_DIR = REPO / "runs" / "summary" / "exp14_17" / "trap_groups"
COL = "HDHP_sub"


def fig_timeseries_trap_row(series: dict, calib: dict, trap: str, trap_label: str,
                            ref_col: str, out: Path) -> None:
    """One trap in one row: calibration state (columns), every method in each panel.

    Same series, colors, reference markers, column titles and font sizes as
    pet.fig_timeseries_trap; only the methods share a panel instead of a row each.
    """
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0), sharex=True, sharey=True)
    for j, (apply_cal, state) in enumerate(pet.STATES):
        ax = axes[j]
        for m in pet.METHODS:
            d = series[m["key"]]
            d = d[d["lt"] == trap].sort_values("date").dropna(subset=["model_LAI"])
            vals = d["model_LAI"].to_numpy()
            if apply_cal:
                a, b = calib[m["key"]]
                vals = a * vals + b
            ax.plot(d["date"], vals, color=m["color"], lw=1.6, zorder=4, label=m["label"])
        d = series[pet.METHODS[0]["key"]]
        r = d[d["lt"] == trap].sort_values("date").dropna(subset=[ref_col])
        for col, lab, mk, c in pet.REFS:
            if col == ref_col:
                ax.plot(r["date"], r[col], mk, ms=3.6, color=c, lw=0.9, ls="-", mfc=c,
                        mew=0.9, label=lab, zorder=5)
        ax.grid(True, color=pet.GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(state, fontsize=11.5, color=pet.INK)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        for lab in ax.get_xticklabels():
            lab.set_rotation(30)
            lab.set_ha("right")
        ax.set_xlabel("acquisition date")
    axes[0].set_ylabel("LAI", fontsize=10.8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=9.5,
               bbox_to_anchor=(0.5, -0.21))
    # Wrapped so a long trap label cannot widen the tight bounding box: every trap's
    # figure then prints at the same scale.
    fig.suptitle(textwrap.fill(f"{trap}: {trap_label}", 58), fontsize=12.8, y=1.0,
                 va="bottom")
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"))
    plt.close(fig)
    print(f"wrote {out}.{{pdf,png}}")


def fig_timeseries_traps_stacked(series: dict, calib: dict, traps: list[str],
                                 groups_of: dict, ref_col: str, out: Path) -> None:
    """Several traps in one figure: a row per trap, the two calibration states in columns,
    every method in each panel. Each row carries the litter-trap group as in
    fig_ecosense_scatter_groups_hdhp: the tree symbol in every panel and the group name in
    the row label."""
    import plot_ecosense_scatter_groups as psg    # draw_icon, ICON, GROUP_ROWS

    group_name = dict(psg.GROUP_ROWS)
    fig, axes = plt.subplots(len(traps), 2, figsize=(7.6, 2.55 * len(traps) + 0.4),
                             sharex=True, sharey=True, squeeze=False)
    for i, trap in enumerate(traps):
        for j, (apply_cal, state) in enumerate(pet.STATES):
            ax = axes[i, j]
            for m in pet.METHODS:
                d = series[m["key"]]
                d = d[d["lt"] == trap].sort_values("date").dropna(subset=["model_LAI"])
                vals = d["model_LAI"].to_numpy()
                if apply_cal:
                    a, b = calib[m["key"]]
                    vals = a * vals + b
                ax.plot(d["date"], vals, color=m["color"], lw=1.6, zorder=4, label=m["label"])
            d = series[pet.METHODS[0]["key"]]
            r = d[d["lt"] == trap].sort_values("date").dropna(subset=[ref_col])
            for col, lab, mk, c in pet.REFS:
                if col == ref_col:
                    ax.plot(r["date"], r[col], mk, ms=3.6, color=c, lw=0.9, ls="-", mfc=c,
                            mew=0.9, label=lab, zorder=5)
            ax.grid(True, color=pet.GRID, lw=0.5)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            psg.draw_icon(ax, psg.ICON[groups_of[trap]])
            if i == 0:
                ax.set_title(state, fontsize=11.5, color=pet.INK)
            if j == 0:
                ax.set_ylabel(f"{group_name[groups_of[trap]]}: {trap}\nLAI", fontsize=10.8)
    for ax in axes[-1]:
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        for lab in ax.get_xticklabels():
            lab.set_rotation(30)
            lab.set_ha("right")
        ax.set_xlabel("acquisition date")
    fig.align_ylabels(axes[:, 0])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=9.5,
               bbox_to_anchor=(0.5, -0.02))
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"))
    plt.close(fig)
    print(f"wrote {out}.{{pdf,png}}")


def main() -> None:
    global GROUPS_DIR
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traps", nargs="+", default=["LT11", "LT12"])
    ap.add_argument("--groups-dir", default=str(GROUPS_DIR),
                    help="output of scripts/make_table_trap_groups.py to read")
    ap.add_argument("--outdir", default=None, help="default: <groups-dir>/paper")
    ap.add_argument("--layout", choices=["row", "grid"], default="row",
                    help="row: one row, methods by color (default); grid: methods in rows")
    args = ap.parse_args()
    GROUPS_DIR = Path(args.groups_dir)
    outdir = Path(args.outdir) if args.outdir else GROUPS_DIR / "paper"
    outdir.mkdir(parents=True, exist_ok=True)

    # pet.fig_timeseries_trap reads the reference markers from pet.REFS at call time.
    pet.REFS = [r for r in pet.REFS if r[0] == COL]
    series, paired = {}, {}
    for m in pet.METHODS:
        k = m["key"]
        pld = pd.read_csv(GROUPS_DIR / "predictions_per_lt_date" / f"{k}.csv")
        pr = pd.read_csv(GROUPS_DIR / "all" / "pairs" / f"{k}_HDHP.csv")
        s = pld[["lt", "date", "model_LAI"]].merge(pr[["lt", "date", COL]],
                                                   on=["lt", "date"], how="left")
        s["date"] = pd.to_datetime(s["date"])
        series[k] = s.sort_values(["lt", "date"]).reset_index(drop=True)
        paired[k] = pr
        print(f"  {m['label']:24s} {s['date'].nunique()} flights x {s['lt'].nunique()} traps, "
              f"{pr[COL].notna().sum()} paired HDHP-LAI values")
    calib = pet.calibration(paired, COL)
    print("  calibration over all 24 traps: " +
          ", ".join(f"{k} y={a:.3f}x{b:+.3f}" for k, (a, b) in calib.items()))

    peak = next(iter(paired.values())).groupby("lt")[COL].max()
    canopy = pd.read_csv(GROUPS_DIR / "reference" / "trap_groups.csv").set_index("lt")
    for trap in args.traps:
        if trap == peak.idxmax():
            lab = f"highest peak HDHP-LAI ({peak[trap]:.1f})"
        else:
            c = canopy.loc[trap, "canopy"]
            grp = "mixed/coniferous" if canopy.loc[trap, "group"] == "mixed_conifer" \
                else "deciduous"
            lab = f"{c} trap of the {grp} group (peak HDHP-LAI {peak[trap]:.1f})"
        draw = fig_timeseries_trap_row if args.layout == "row" else pet.fig_timeseries_trap
        draw(series, calib, trap, lab, COL, outdir / f"fig_ecosense_timeseries_groups_hdhp_{trap}")
    if args.layout == "row" and len(args.traps) > 1:
        groups_of = {t: canopy.loc[t, "group"] for t in args.traps}
        fig_timeseries_traps_stacked(
            series, calib, args.traps, groups_of, COL,
            outdir / f"fig_ecosense_timeseries_groups_hdhp_{'_'.join(args.traps)}")


if __name__ == "__main__":
    main()
