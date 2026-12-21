#!/usr/bin/env python
"""Figure: the HDHP-LAI series of the 24 ECOSENSE reference positions (appendix, fig:hdhp-series).

One panel per reference position: the 15 deciduous positions fill the first three rows, the 9
mixed/coniferous positions the last two, each group in position order (LT11, LT13, ...), and the
key takes the free last cell. Each panel draws HDHP-LAI exactly as the paper evaluates it
(HDHP_sub: at the deciduous positions woody-corrected upstream with each position's own leaf-off
minimum of the season, at the mixed/coniferous positions minus the mean of the deciduous minima
of the season; the 2026 campaigns keep the 2025/26 values) on its DHP campaigns, joined by
straight lines, which is the linear interpolation that pairs it with the LiDAR acquisition
dates. Ticks in the strip below zero mark the LiDAR acquisition dates that are paired with it
(between the first and last campaign, no extrapolation), so the panels hold the reference of all
n = 600 evaluation pairs. Canopy-group colors as in fig:ecosense-site and the group figures.

Checks (the script stops if one fails)
--------------------------------------
    - 24 positions, 15 deciduous and 9 mixed/coniferous, as in trap_groups.csv
    - every drawn value is finite and inside the value axis, so nothing is clipped
    - the evaluation pairs (<groups-dir>/all/pairs/<key>_HDHP.csv) are exactly the LiDAR dates
      inside each position's campaign span, and their HDHP_sub equals the linear interpolation
      of the drawn series to the precision the CSV stores (relative 1e-6), so the lines drawn
      are the evaluated reference

Inputs
------
    <groups-dir>/reference/reference_hdhp_long.csv   HDHP-LAI per position and DHP campaign
    <groups-dir>/reference/trap_groups.csv           canopy group and order of the positions
    <groups-dir>/predictions_per_lt_date/<key>.csv   the LiDAR acquisition dates (all 38)
    <groups-dir>/all/pairs/<key>_HDHP.csv            the evaluation pairs (position, date)
    configs/ecosense.yaml                            eval.exclude_dates (recorded only)
    <groups-dir> defaults to runs/summary/exp21_23/trap_groups and <key> to plot_gap, the
    gap-fraction baseline, which is predicted on every flight and position.

The evaluated source (eval.longterm_dhp.csv, LAI_woody_corrected_20260909.csv) holds no
2025-06-18 campaign; eval.exclude_dates.HDHP drops that date only from the separate export
that the woody minima come from. The source holds 2026-05-12 at the mixed/coniferous positions only.

Outputs  (--outdir, default <groups-dir>/hdhp_series/)
------------------------------------------------------
    fig_hdhp_series.pdf / .png       the figure, 6.3 in (16 cm) wide, so type prints at size
    fig_hdhp_series_numbers.json     campaigns, LiDAR dates, pairs, the interpolation check,
                                     woody offsets, per-position extremes and the group ranges
                                     of the appendix text

Reads the summary CSVs and the config only.

Run with the project env:
    python scripts/plot_hdhp_series.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO / "src", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import plot_grove_meshes as G                  # noqa: E402  (FIG_W, INK, MUTED, FS_MARK, FS_ROW)
from dl_lidar_lai.cli.ecosense_evaluate import _resolve_exclude_dates  # noqa: E402

import matplotlib                              # noqa: E402
matplotlib.use("Agg")
import matplotlib.dates as mdates              # noqa: E402
import matplotlib.pyplot as plt                # noqa: E402
from matplotlib.lines import Line2D            # noqa: E402

GROUPS_DIR = REPO / "runs" / "summary" / "exp21_23" / "trap_groups"
ECOSENSE_CFG = REPO / "configs" / "ecosense.yaml"
COL = "HDHP_sub"
GROUPS = ("deciduous", "mixed_conifer")
N_POSITIONS = {"deciduous": 15, "mixed_conifer": 9}
SEASON = {0: "2024/25", 1: "2025/26", 2: "2026"}
# Canopy-group colors of the paper's group figures (plot_ecosense_scatter_grid.GROUP_COLOR,
# plot_ecosense_site.GROUP_COLOR). On white they pass the dataviz palette checks: CVD
# separation (OKLab dE x100) 24.7 protan and 31.7 deutan, contrast 4.4 and 3.2.
GROUP_COLOR = {"deciduous": "#2a78d6", "mixed_conifer": "#eb6834"}
GROUP_LABEL = {"deciduous": "Deciduous", "mixed_conifer": "Mixed/coniferous"}
AXIS, GRID, RUG_COLOR = "#7a7a7a", "#e4e4e4", "#8f8f8f"

# Layout (inches) on the 16 cm text block: five columns, the deciduous rows and the
# mixed/coniferous rows set apart by GAP_GROUP.
NCOL = 5
LEFT, RIGHT, TOP, BOTTOM = 0.40, 0.03, 0.03, 0.19
GAP_X, GAP_Y, GAP_GROUP = 0.10, 0.08, 0.20
PANEL_H = 0.78
# Value axis: one scale for all panels. The strip below zero holds the LiDAR-date ticks.
Y_TICKS = (0, 5, 10)
Y_LIM = (-1.55, 10.6)
RUG = (-1.40, -0.75)
X_LIM = (pd.Timestamp("2024-09-01"), pd.Timestamp("2026-06-01"))
LINE_W, MARKER_SIZE = 0.85, 2.6
# Position ID, set below the top gridline in regular weight, as the IDs of fig:ecosense-site.
FS_ID, ID_Y = 6.9, 0.925
# The pairs CSV stores 7 significant digits, so the check is relative.
REL_TOL = 1e-6


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--groups-dir", type=Path, default=GROUPS_DIR,
                    help="trap_groups output of scripts/make_table_trap_groups.py")
    ap.add_argument("--key", default="plot_gap",
                    help="method whose prediction dates and HDHP pairs define the LiDAR dates")
    ap.add_argument("--config", type=Path, default=ECOSENSE_CFG)
    ap.add_argument("--outdir", type=Path, default=None,
                    help="default: <groups-dir>/hdhp_series")
    return ap.parse_args()


def _rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(REPO))
    except ValueError:
        return str(p)


def _days(dates) -> np.ndarray:
    return pd.to_datetime(pd.Series(dates)).to_numpy("datetime64[D]").astype(float)


def load(gd: Path, key: str):
    ref = pd.read_csv(gd / "reference" / "reference_hdhp_long.csv", parse_dates=["date"])
    groups = pd.read_csv(gd / "reference" / "trap_groups.csv")
    order = {g: groups.loc[groups["group"] == g, "lt"].tolist() for g in GROUPS}
    if {g: len(v) for g, v in order.items()} != N_POSITIONS:
        raise SystemExit(f"expected {N_POSITIONS} positions per group, got "
                         f"{ {g: len(v) for g, v in order.items()} }")
    ref_groups = ref.groupby("lt")["group"].first().to_dict()
    if ref_groups != {lt: g for g in GROUPS for lt in order[g]}:
        raise SystemExit("the HDHP reference and trap_groups.csv disagree on the positions")
    v = ref[COL].to_numpy()
    if not np.isfinite(v).all() or v.min() < Y_LIM[0] or v.max() > Y_LIM[1]:
        raise SystemExit(f"HDHP-LAI outside the value axis {Y_LIM} or not finite")
    flights = sorted(pd.to_datetime(pd.read_csv(gd / "predictions_per_lt_date" / f"{key}.csv")
                                    ["date"]).unique())
    pairs = pd.read_csv(gd / "all" / "pairs" / f"{key}_HDHP.csv", parse_dates=["date"])
    return ref, order, flights, pairs


def check_pairs(ref: pd.DataFrame, flights: list, pairs: pd.DataFrame) -> tuple[dict, float]:
    """Evaluated LiDAR dates per position; stop unless the pairs are the drawn interpolation."""
    evaluated, worst = {}, 0.0
    for lt, s in ref.sort_values("date").groupby("lt"):
        inside = [f for f in flights if s["date"].iloc[0] <= f <= s["date"].iloc[-1]]
        p = pairs[pairs["lt"] == lt].sort_values("date")
        if list(p["date"]) != inside:
            raise SystemExit(f"{lt}: the evaluation pairs are not the LiDAR dates inside the series")
        got = p[COL].to_numpy()
        dev = np.abs(np.interp(_days(p["date"]), _days(s["date"]), s[COL].to_numpy()) - got)
        if not np.isfinite(dev).all():
            raise SystemExit(f"{lt}: NaN in the evaluation pairs or the drawn series")
        worst = max(worst, float(np.max(dev / np.maximum(1.0, np.abs(got)))))
        evaluated[lt] = inside
    if worst > REL_TOL:
        raise SystemExit(f"the pairs deviate from the linear interpolation by {worst:.3g} (relative)")
    if len(pairs) != sum(len(v) for v in evaluated.values()):
        raise SystemExit("the pairs file holds rows outside the reference positions")
    return evaluated, worst


def _style(ax, show_x: bool, show_y: bool) -> None:
    ax.set_xlim(*X_LIM)
    ax.set_ylim(*Y_LIM)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.5)
        ax.spines[side].set_color(AXIS)
    ax.spines["left"].set_bounds(Y_TICKS[0], Y_TICKS[-1])
    ax.set_yticks(Y_TICKS)
    ax.yaxis.grid(True, color=GRID, lw=0.45)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=(4, 7, 10)))
    ax.tick_params(which="both", direction="out", color=AXIS, width=0.5, pad=1.6,
                   labelsize=G.FS_MARK, labelcolor=G.MUTED)
    ax.tick_params(which="major", length=2.6)
    ax.tick_params(which="minor", length=1.5)
    ax.tick_params(labelbottom=show_x, labelleft=show_y)


def draw(ref, order, evaluated, out: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    rows = {g: -(-len(order[g]) // NCOL) for g in GROUPS}
    n_rows = sum(rows.values())
    panel_w = (G.FIG_W - LEFT - RIGHT - (NCOL - 1) * GAP_X) / NCOL
    fig_h = TOP + n_rows * PANEL_H + (n_rows - len(GROUPS)) * GAP_Y + GAP_GROUP + BOTTOM
    fig = plt.figure(figsize=(G.FIG_W, fig_h))

    def cell(r: int, c: int) -> list[float]:
        y_top = TOP + r * (PANEL_H + GAP_Y) + (GAP_GROUP - GAP_Y) * (r >= rows[GROUPS[0]])
        return [(LEFT + c * (panel_w + GAP_X)) / G.FIG_W,
                1 - (y_top + PANEL_H) / fig_h, panel_w / G.FIG_W, PANEL_H / fig_h]

    row0 = {GROUPS[0]: 0, GROUPS[1]: rows[GROUPS[0]]}
    pos = {lt: (row0[g] + i // NCOL, i % NCOL) for g in GROUPS for i, lt in enumerate(order[g])}
    lowest = {c: max(r for r, cc in pos.values() if cc == c) for c in range(NCOL)}
    for g in GROUPS:
        color = GROUP_COLOR[g]
        for lt in order[g]:
            r, c = pos[lt]
            ax = fig.add_axes(cell(r, c))
            s = ref[ref["lt"] == lt].sort_values("date")
            ax.vlines(evaluated[lt], *RUG, color=RUG_COLOR, lw=0.55, zorder=2)
            # One series per panel: no white ring, which would cut the dense autumn campaigns.
            ax.plot(s["date"], s[COL], color=color, lw=LINE_W, marker="^", ms=MARKER_SIZE,
                    mfc=color, mec=color, mew=0, solid_joinstyle="round",
                    solid_capstyle="round", zorder=3)
            ax.text(0.045, ID_Y, lt, transform=ax.transAxes, ha="left", va="top",
                    fontsize=FS_ID, color=G.INK)
            _style(ax, show_x=r == lowest[c], show_y=c == 0)

    # Key in the first free cell after the last position.
    free = len(order[GROUPS[1]])
    key_ax = fig.add_axes(cell(row0[GROUPS[1]] + free // NCOL, free % NCOL))
    key_ax.axis("off")
    handles = [Line2D([], [], color=GROUP_COLOR[g], lw=LINE_W, marker="^", ms=MARKER_SIZE + 0.4,
                      mfc=GROUP_COLOR[g], mec=GROUP_COLOR[g], mew=0) for g in GROUPS]
    handles.append(Line2D([], [], ls="none", marker="|", ms=3.6, mew=0.55, color=RUG_COLOR))
    labels = [GROUP_LABEL[g] for g in GROUPS] + ["LiDAR acquisition\n(evaluated)"]
    key_ax.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.0, 0.0), frameon=False,
                  fontsize=G.FS_MARK, labelcolor=G.INK, handlelength=1.5,
                  handletextpad=0.5, borderaxespad=0.0, labelspacing=0.6)

    y_mid = 1 - (TOP + (fig_h - TOP - BOTTOM) / 2) / fig_h
    fig.text(0.09 / G.FIG_W, y_mid, "HDHP-LAI", rotation=90, ha="left", va="center",
             fontsize=G.FS_ROW, color=G.INK)

    out.mkdir(parents=True, exist_ok=True)
    # Fixed canvas (no tight bbox): the PDF is exactly the 16 cm text block wide.
    fig.savefig(out / "fig_hdhp_series.pdf", metadata={"CreationDate": None})
    fig.savefig(out / "fig_hdhp_series.png", dpi=300)
    plt.close(fig)


def numbers(ref, order, flights, evaluated, worst, pairs, excluded, inputs: dict) -> dict:
    rows = []
    for g in GROUPS:
        for lt in order[g]:
            s = ref[ref["lt"] == lt].sort_values("date").reset_index(drop=True)
            lo, hi = s[COL].idxmin(), s[COL].idxmax()
            season_min = s.groupby("period")[COL].min()
            rows.append(dict(lt=lt, group=g, n_campaigns=len(s),
                             first=f"{s['date'].iloc[0]:%Y-%m-%d}",
                             last=f"{s['date'].iloc[-1]:%Y-%m-%d}",
                             min=round(float(s.at[lo, COL]), 4), min_date=f"{s.at[lo, 'date']:%Y-%m-%d}",
                             max=round(float(s.at[hi, COL]), 4), max_date=f"{s.at[hi, 'date']:%Y-%m-%d}",
                             season_min={SEASON[int(k)]: round(float(v), 4)
                                         for k, v in season_min.items()}))
    per = pd.DataFrame(rows)

    def extreme(sub: pd.DataFrame, col: str) -> dict:
        a, b = sub.loc[sub[col].idxmin()], sub.loc[sub[col].idxmax()]
        return {"lowest": {"lt": a["lt"], col: a[col]}, "highest": {"lt": b["lt"], col: b[col]}}

    dec, con = per[per["group"] == "deciduous"], per[per["group"] == "mixed_conifer"]
    dates = sorted({d for v in evaluated.values() for d in v})
    campaigns = {g: sorted(ref.loc[ref["group"] == g, "date"].dt.strftime("%Y-%m-%d").unique())
                 for g in GROUPS}
    # Offset subtracted in this file: 0 at the deciduous positions, whose own minima were
    # subtracted upstream, and the seasonal mean of the deciduous minima at the others.
    offsets = {g: {SEASON[int(k)]: sorted(round(float(x), 6) for x in v.unique())
                   for k, v in ref[ref["group"] == g].groupby("period")["woody_offset"]}
               for g in GROUPS}
    return {
        "inputs": inputs,
        "positions": {g: len(order[g]) for g in GROUPS},
        "campaigns": {g: {"n": len(v), "first": v[0], "last": v[-1], "dates": v}
                      for g, v in campaigns.items()},
        "campaigns_excluded_by_config": excluded,
        "woody_offset_in_reference_file": offsets,
        "lidar_dates": {"n": len(flights), "first": f"{flights[0]:%Y-%m-%d}",
                        "last": f"{flights[-1]:%Y-%m-%d}"},
        "evaluated_lidar_dates": {"n": len(dates), "same_at_every_position":
                                  all(v == dates for v in evaluated.values()),
                                  "first": f"{dates[0]:%Y-%m-%d}", "last": f"{dates[-1]:%Y-%m-%d}",
                                  "dates": [f"{d:%Y-%m-%d}" for d in dates]},
        "pairs": {"n": int(len(pairs)),
                  "max_relative_deviation_from_linear_interpolation": worst},
        "deciduous": {"maximum": extreme(dec, "max"),
                      "maximum_years": sorted({d[:4] for d in dec["max_date"]}),
                      "largest_minimum_of_a_completed_season": max(
                          v for m in dec["season_min"] for k, v in m.items() if k != SEASON[2])},
        "mixed_conifer": {"minimum": extreme(con, "min"),
                          "minima_sorted": sorted(zip(con["min"], con["lt"]))},
        "per_position": per.to_dict(orient="records"),
    }


def main() -> None:
    args = parse()
    gd = args.groups_dir.resolve()
    out = (args.outdir or gd / "hdhp_series").resolve()
    ref, order, flights, pairs = load(gd, args.key)
    evaluated, worst = check_pairs(ref, flights, pairs)
    cfg = yaml.safe_load(args.config.read_text())
    excluded = {k: sorted(str(d) for d in v)
                for k, v in _resolve_exclude_dates(cfg["eval"].get("exclude_dates")).items()}
    inputs = {"reference": _rel(gd / "reference" / "reference_hdhp_long.csv"),
              "trap_groups": _rel(gd / "reference" / "trap_groups.csv"),
              "pairs": _rel(gd / "all" / "pairs" / f"{args.key}_HDHP.csv"),
              "flights": _rel(gd / "predictions_per_lt_date" / f"{args.key}.csv"),
              "config": _rel(args.config)}
    nums = numbers(ref, order, flights, evaluated, worst, pairs, excluded, inputs)
    draw(ref, order, evaluated, out)
    (out / "fig_hdhp_series_numbers.json").write_text(json.dumps(nums, indent=2, default=str))
    print(f"wrote {out / 'fig_hdhp_series.pdf'} (+ .png, _numbers.json): {len(pairs)} pairs on "
          f"{nums['evaluated_lidar_dates']['n']} LiDAR dates, relative interpolation deviation "
          f"{worst:.2g}")


if __name__ == "__main__":
    main()
