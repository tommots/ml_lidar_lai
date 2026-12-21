#!/usr/bin/env python
"""Ecosense transfer figures: LAI time series and reference scatters.

Builds the two paper figures that show how a small set of selected methods track
the real forest over the full 2024--2026 acquisition record, against all three
in-situ references.

Inputs (per selected method, from its ecosense evaluation bundle)
----------------------------------------------------------------
    predictions_vs_groundtruth_outer.csv        lt, date, model_LAI, LTLAI, DHPLAI
    predictions_vs_harmonized_dhp_uncalibrated.csv   lt, date, model_LAI, HDHP_sub

The outer table is used for the time series so every flight is drawn, including
dates where no in-situ measurement exists. ``HDHP_sub`` is the harmonized
long-term DHP series after the woody-minimum subtraction but before the
slope calibration onto the short-term scale; scoring against the calibrated
series would fold a fit-to-in-situ into the reference itself.

Outputs (runs/summary/<dataset>_paper/)
---------------------------------------
    fig_ecosense_timeseries.{pdf,png}   one row per method, mean over litter
                                        traps with an inter-trap spread band,
                                        model against all three references
    fig_ecosense_scatter.{pdf,png}      methods (rows) x references (columns),
                                        1:1 line, OLS fit, metrics panel
    table_ecosense_selected.{csv,tex}   the metrics printed in the scatter panels

Run with the project env:
    python \
        scripts/plot_ecosense_timeseries.py --dataset new_foliage_max75
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"

# Methods drawn, in order. `bundle` is a glob relative to runs/ that resolves to
# the ecosense evaluation directory. Keep the group colors consistent with
# scripts/summarize_results.py so the paper's figures share one visual language.
METHODS = [
    dict(key="plot_gap", label="Gap-fraction baseline",
         sub="physics, uncalibrated constants",
         color="#c1553f",
         bundle="ecosense_baselines/plot_gap/*"),
    dict(key="exp16d", label="Feature-MLP",
         sub="best uncalibrated transfer",
         color="#4f8a4a",
         bundle="{ds}_exp16d_feature_mlp/ecosense_validation_*dtmz*"),
    dict(key="exp16", label="PointNet++",
         sub="best calibrated transfer",
         color="#3a6ea5",
         bundle="{ds}_exp16/ecosense_validation_*dtmz*"),
]

# Display name per reference column. Nothing but the name: "short-term",
# "long-term" and "litter trap" are dropped everywhere they appeared, because the
# three abbreviations are defined once in the Methods and repeating a gloss in
# every heading and legend is noise. The bracket is reserved for the sample count.
REF_NAME = {
    "LTLAI": "LT-LAI",
    "DHPLAI": "DHP-LAI",
    "HDHP_sub": "HDHP-LAI",
}


def _scatter_title(col: str, fallback: str, n: int | None) -> str:
    """Scatter column heading: the reference name and its sample count.

    n is a property of the reference, not of the method, so it is constant down a
    column and is stated once in the heading instead of in every panel's box.
    """
    name = REF_NAME.get(col, fallback)
    return name if n is None else f"{name} (n = {n})"


# (data column, display name, marker, color); the first element is the CSV column
# and must not be renamed. The time-series legend carries no n: a panel shows one
# litter trap, so the pooled counts used in the scatter headings would be wrong
# there.
REFS = [
    ("LTLAI", REF_NAME["LTLAI"], "o", "#222222"),
    ("DHPLAI", REF_NAME["DHPLAI"], "s", "#7d5ba6"),
    ("HDHP_sub", REF_NAME["HDHP_sub"], "^", "#b8860b"),
]

GRID = "#dddddd"
INK = "#1a1a1a"
INK2 = "#555555"

# Time-series columns, as (apply the calibration?, column title). The title names
# the metric the column corresponds to, matching the results tables and the
# scatter panels, so one vocabulary runs through every artifact. Keeping the flag
# separate from the title means the label can be reworded without touching the
# logic that decides whether the calibration is applied.
STATES = [(False, "1:1 (uncalibrated model)"), (True, "fit (calibrated model)")]

# Scatter panels: one shared scale across all nine, with these labeled ticks.
# AXIS_MAX sits a little past the last tick because the largest value in the data
# is 15.77 LAI (PointNet++ against the long-term reference), so stopping at 15
# would silently clip real points. fig_scatter asserts nothing is clipped.
SCATTER_TICKS = [0, 5, 10, 15, 20]
SCATTER_MAX = 21.0

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8,
    "axes.edgecolor": "#666666", "axes.linewidth": 0.8,
    "axes.labelcolor": INK, "axes.titlesize": 9,
    "xtick.color": INK2, "ytick.color": INK2,
    "legend.frameon": False, "figure.dpi": 130,
    "savefig.bbox": "tight",
})


# --------------------------------------------------------------------------- #
# data                                                                        #
# --------------------------------------------------------------------------- #
def _resolve(bundle: str, dataset: str) -> Path:
    hits = sorted(glob.glob(str(RUNS / bundle.format(ds=dataset))))
    if not hits:
        raise SystemExit(f"no ecosense bundle matched runs/{bundle.format(ds=dataset)}")
    return Path(hits[0])


def load_method(m: dict, dataset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (series, paired) for one method.

    ``series`` is the outer join, used for the time series so every flight is
    drawn even on dates with no in-situ measurement. ``paired`` is the
    interpolated inner join that ``validation.eval`` scores, so the scatter
    panels report exactly the numbers in the summary tables (n = 60 short-term
    pairs, not the 45 dates on which an in-situ campaign happened to coincide
    with a flight).
    """
    d = _resolve(m["bundle"], dataset)
    paired = pd.read_csv(d / "predictions_vs_groundtruth.csv")
    lp = d / "predictions_vs_harmonized_dhp_uncalibrated.csv"
    if lp.exists():
        lng = pd.read_csv(lp)[["lt", "date", "HDHP_sub"]]
        paired = paired.merge(lng, on=["lt", "date"], how="outer")
    paired["date"] = pd.to_datetime(paired["date"])

    short = pd.read_csv(d / "predictions_vs_groundtruth_outer.csv")
    keep = ["lt", "date", "model_LAI"] + [c for c in ("LTLAI", "DHPLAI") if c in short]
    short = short[keep]
    lp = d / "predictions_vs_harmonized_dhp_uncalibrated.csv"
    if lp.exists():
        lng = pd.read_csv(lp)[["lt", "date", "HDHP_sub"]]
        short = short.merge(lng, on=["lt", "date"], how="outer")
    short["date"] = pd.to_datetime(short["date"])
    short["method"] = m["key"]
    return (short.sort_values(["lt", "date"]).reset_index(drop=True),
            paired.sort_values(["lt", "date"]).reset_index(drop=True))


def _metrics(pred: np.ndarray, ref: np.ndarray) -> dict:
    """Uncalibrated and calibrated skill, matching validation.eval._metrics."""
    ok = np.isfinite(pred) & np.isfinite(ref)
    pred, ref = pred[ok], ref[ok]
    if pred.size < 3:
        return {}
    err = pred - ref
    ss_tot = np.sum((ref - ref.mean()) ** 2)
    cal_s, cal_i = np.polyfit(pred, ref, 1)
    cal = cal_s * pred + cal_i
    fit_s, _ = np.polyfit(ref, pred, 1)
    return {
        "n": int(pred.size),
        "R2_1to1": 1 - np.sum(err ** 2) / ss_tot,
        "R2_fit": 1 - np.sum((cal - ref) ** 2) / ss_tot,
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAE_fit": float(np.mean(np.abs(cal - ref))),
        "bias": float(err.mean()),
        "slope": float(fit_s),
    }


# --------------------------------------------------------------------------- #
# figure 1 — time series                                                      #
# --------------------------------------------------------------------------- #
def calibration(paired: dict, ref_col: str) -> dict:
    """Per-method 2-parameter calibration (ref ~ a*pred + b) fitted on ``ref_col``.

    This is the same slope-and-offset correction ``validation.eval`` applies when
    it reports the calibrated metrics, fitted globally over every (trap, date)
    pair rather than per trap, so the calibrated series shown for an individual
    trap is not fitted to that trap.
    """
    out = {}
    for key, df in paired.items():
        s_ = df.dropna(subset=[ref_col, "model_LAI"])
        if len(s_) < 3:
            out[key] = (1.0, 0.0)
            continue
        a, b = np.polyfit(s_["model_LAI"].to_numpy(), s_[ref_col].to_numpy(), 1)
        out[key] = (float(a), float(b))
    return out


def pick_traps(paired: dict) -> list[tuple[str, str]]:
    """Lowest, median and highest litter trap by peak litter-trap LAI.

    Litter-trap LAI accumulates over the leaf-fall season, so a trap's maximum is
    its seasonal total, i.e. the stand LAI it represents. Selection uses the first
    method's table; all methods share the same reference values.
    """
    df = next(iter(paired.values()))
    peak = df.groupby("lt")["LTLAI"].max().dropna().sort_values()
    idx = [0, len(peak) // 2, len(peak) - 1]
    labels = ["lowest", "median", "highest"]
    return [(peak.index[i], f"{lab} peak litter-trap LAI ({peak.iloc[i]:.1f})")
            for i, lab in zip(idx, labels)]


def fig_timeseries_trap(series: dict, calib: dict, trap: str, trap_label: str,
                        ref_col: str, out: Path) -> None:
    """One trap: methods (rows) x calibration state (columns)."""
    fig, axes = plt.subplots(len(METHODS), 2, figsize=(7.6, 2.15 * len(METHODS)),
                             sharex=True, sharey=True)
    axes = np.atleast_2d(axes)

    for i, m in enumerate(METHODS):
        df = series[m["key"]]
        d = df[df["lt"] == trap].sort_values("date")
        a, b = calib[m["key"]]
        for j, (apply_cal, state) in enumerate(STATES):
            ax = axes[i, j]
            mod = d.dropna(subset=["model_LAI"])
            vals = mod["model_LAI"].to_numpy()
            if apply_cal:
                vals = a * vals + b
            ax.plot(mod["date"], vals, color=m["color"], lw=1.6, zorder=4,
                    label=f"{m['label']} ({state})")

            for col, lab, mk, c in REFS:
                if col not in d:
                    continue
                r = d.dropna(subset=[col])
                if r.empty:
                    continue
                ax.plot(r["date"], r[col], mk, ms=3.6, color=c, lw=0.9,
                        ls="-" if col == "HDHP_sub" else "none",
                        mfc="white" if col != "HDHP_sub" else c,
                        mew=0.9, label=lab, zorder=3)

            ax.grid(True, color=GRID, lw=0.5)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            if j == 0:
                # Method name lives in the y-label, not inside the axes: the model
                # line fills the upper-left corner in the over-predicting panels.
                ax.set_ylabel(f"{m['label']}\nLAI", fontsize=10.8, color=m["color"])
            if i == 0:
                ax.set_title(state, fontsize=11.5, color=INK)

    for ax in axes[-1]:
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        for lab in ax.get_xticklabels():
            lab.set_rotation(30)
            lab.set_ha("right")
        ax.set_xlabel("acquisition date")

    # Legend carries the reference series only. Each row's model is identified by
    # its y-label and color, so naming one method here would be misleading.
    handles, labels = axes[0, 0].get_legend_handles_labels()
    ref_labels = {lab for _, lab, _, _ in REFS}
    h2 = [h for h, l in zip(handles, labels) if l in ref_labels]
    l2 = [l for l in labels if l in ref_labels]
    h2.append(plt.Line2D([], [], color=INK2, lw=1.6))
    l2.append("model prediction (row color)")
    fig.legend(h2, l2, loc="lower center", ncol=4, fontsize=9.5,
               bbox_to_anchor=(0.5, -0.03))
    fig.suptitle(f"{trap}: {trap_label}", fontsize=12.8, y=0.995)
    fig.align_ylabels(axes[:, 0])
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"))
    plt.close(fig)
    print(f"wrote {out}.{{pdf,png}}")


def fig_scatter(data: dict, out: Path, table_out: Path) -> None:
    """Methods (rows) x references (columns), each panel square with a true 1:1 line.

    All nine panels share one scale, identical on both axes and with the same
    ticks, and the aspect is locked to equal, so the dashed identity line is at 45
    degrees everywhere and panel positions are directly comparable. Per-panel
    limits would keep every panel full but make the panels incomparable, since a
    point half-way up the PointNet++ panel and one half-way up the gap-fraction
    panel stand for very different LAI values.

    The metric box sits lower-right, where every panel is empty because all fits
    have positive slope, on an opaque background so the grid does not read through
    it. Its numbers are grouped by calibration state rather than leaving the reader
    to infer that an unsubscripted RMSE or MAE means the uncalibrated one.
    """
    fig, axes = plt.subplots(len(METHODS), len(REFS),
                             figsize=(7.2, 2.45 * len(METHODS)))
    axes = np.atleast_2d(axes)
    rows = []
    worst = 0.0
    boxes = []

    for i, m in enumerate(METHODS):
        df = data[m["key"]]
        for j, (col, lab, mk, c) in enumerate(REFS):
            ax = axes[i, j]
            if col not in df:
                ax.set_axis_off()
                continue
            s_ = df.dropna(subset=[col, "model_LAI"])
            x, y = s_[col].to_numpy(), s_["model_LAI"].to_numpy()
            mt = _metrics(y, x)
            if mt:
                rows.append(dict(method=m["label"], reference=lab, **mt))

            if x.size:
                worst = max(worst, float(np.nanmax(x)), float(np.nanmax(y)))
            ax.plot([0, SCATTER_MAX], [0, SCATTER_MAX], ls="--", lw=0.9,
                    color="#888888", zorder=1)
            ax.scatter(x, y, s=11, color=m["color"], alpha=0.75, lw=0.4,
                       edgecolor="white", zorder=3)
            if mt:
                # The drawn line is the OLS fit of prediction on reference,
                # pred = a*ref + b. That is not the calibration, which runs the
                # other way (ref ~ c*pred + d); the two are not inverses.
                fs, fi = np.polyfit(x, y, 1)
                xr = np.linspace(float(x.min()), float(x.max()), 10)
                ax.plot(xr, fs * xr + fi, color=m["color"], lw=1.2, zorder=2)
                # The box sits in the lower-right triangle, below the 1:1
                # line. Anchored bottom-right at (x1, y0), its top-left corner
                # is (x1 - w, y0 + h) in axes fraction, so it clears the
                # diagonal only while w + h < x1 - y0. The font size and the
                # y_fit subscript, which replaces a wider "fit:" prefix, are
                # what buy that margin. 6.9 pt with pad 0.20 leaves 0.022 of
                # clearance; 7.2 pt crosses the line, so this is close to the
                # largest legible setting the panel allows.
                # The two calibration states are set bold to read as headings
                # over the metrics beneath them.
                _t = ax.text(0.972, 0.030,
                        f"$\\mathbf{{uncalibrated}}$\n"
                        f"$R^2_{{1:1}}$ = {mt['R2_1to1']:.2f}\n"
                        f"MAE = {mt['MAE']:.2f}\n"
                        f"$\\mathbf{{calibrated}}$\n"
                        f"$R^2_{{fit}}$ = {mt['R2_fit']:.2f}\n"
                        f"$y_{{fit}} = {fs:.2f}\\,x {fi:+.2f}$",
                        transform=ax.transAxes, va="bottom", ha="right",
                        fontsize=6.9, color=INK, linespacing=1.20, zorder=5,
                        bbox=dict(boxstyle="round,pad=0.20", facecolor="white",
                                  edgecolor="#c8c8c8", linewidth=0.6, alpha=0.95))
                boxes.append((ax, _t))
            # one shared scale, identical on both axes -> 1:1 really is 45 deg
            ax.set_xlim(0, SCATTER_MAX)
            ax.set_ylim(0, SCATTER_MAX)
            ax.set_xticks(SCATTER_TICKS)
            ax.set_yticks(SCATTER_TICKS)
            ax.set_aspect("equal", adjustable="box")
            ax.grid(True, color=GRID, lw=0.5)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            if i == 0:
                ax.set_title(_scatter_title(col, lab, mt.get("n") if mt else None),
                             fontsize=10.8, color=INK)
            if i == len(METHODS) - 1:
                ax.set_xlabel("in-situ LAI")
            if j == 0:
                ax.set_ylabel(f"{m['label']}\npredicted LAI", fontsize=10.3,
                              color=m["color"])

    if worst > SCATTER_MAX:
        raise SystemExit(
            f"SCATTER_MAX={SCATTER_MAX} would clip data: largest plotted value is "
            f"{worst:.2f}. Raise it (and SCATTER_TICKS if needed) rather than "
            f"letting points fall outside the panel.")
    print(f"scatter: largest plotted value {worst:.2f} <= {SCATTER_MAX}, nothing clipped")

    fig.tight_layout()

    # The metric box is meant to sit clear of the 1:1 line. Measure the drawn
    # extent rather than trusting the font size, so a later change to the text,
    # the font or the padding cannot push it over the diagonal silently. This
    # must run after tight_layout: the text is a fixed point size, so resizing
    # the axes changes its extent in axes fraction. In that frame the diagonal
    # is y = x, so the box clears it when its top-left corner has y1 < x0.
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    margins, over = [], []
    for ax_, t_ in boxes:
        # Measure the drawn patch, not the text: the rounded box extends beyond
        # the glyphs by its padding, and it is the patch the reader sees touch
        # the diagonal. Text.get_window_extent ignores the bbox, so a check on the
        # text would report the same margin at every padding.
        patch = t_.get_bbox_patch()
        art = patch if patch is not None else t_
        bb = art.get_window_extent(rend).transformed(ax_.transAxes.inverted())
        margins.append(bb.x0 - bb.y1)
        if bb.y1 >= bb.x0:
            over.append(f"top-left ({bb.x0:.2f}, {bb.y1:.2f})")
    if over:
        raise SystemExit(
            f"metric box crosses the 1:1 line in {len(over)} panel(s): "
            + "; ".join(over) + ". Shrink the font, the padding or the text.")
    print(f"scatter: metric boxes clear the 1:1 line, tightest margin "
          f"{min(margins):.3f} in axes fraction")

    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"))
    plt.close(fig)
    print(f"wrote {out}.{{pdf,png}}")

    t = pd.DataFrame(rows)
    t.to_csv(table_out.with_suffix(".csv"), index=False)
    cols = ["method", "reference", "n", "R2_1to1", "R2_fit", "MAE", "MAE_fit", "slope", "bias"]
    t[cols].to_latex(table_out.with_suffix(".tex"), index=False, float_format="%.3f",
                     caption=("Transfer skill of the three selected methods against each "
                              "ecosense reference. $R^2_{1:1}$ is uncalibrated; $R^2_{fit}$ "
                              "and MAE$_{fit}$ follow the same 2-parameter linear "
                              "calibration applied to every method."),
                     label="tab:ecosense_selected")
    print(f"wrote {table_out}.{{csv,tex}}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="new_foliage_max75",
                    help="run-dir prefix shared by the trained models")
    ap.add_argument("--outdir", default=None,
                    help="default: runs/summary/<dataset>_paper/")
    ap.add_argument("--calibrate-on", default="HDHP_sub",
                    choices=["HDHP_sub", "LTLAI", "DHPLAI"],
                    help="reference the 2-parameter calibration is fitted on for the "
                         "time-series figures; HDHP_sub is the default because it is the "
                         "only reference spanning the whole acquisition record")
    args = ap.parse_args()

    outdir = Path(args.outdir) if args.outdir else RUNS / "summary" / f"{args.dataset}_paper"
    outdir.mkdir(parents=True, exist_ok=True)

    series, paired = {}, {}
    for m in METHODS:
        series[m["key"]], paired[m["key"]] = load_method(m, args.dataset)
        n_lt = paired[m["key"]]["LTLAI"].notna().sum() if "LTLAI" in paired[m["key"]] else 0
        print(f"  {m['label']:24s} {series[m['key']]['date'].nunique()} flight dates, "
              f"{n_lt} paired litter-trap values")

    calib = calibration(paired, args.calibrate_on)
    print(f"  calibration fitted on {args.calibrate_on}: " +
          ", ".join(f"{k} y={a:.3f}x{b:+.3f}" for k, (a, b) in calib.items()))
    for trap, lab in pick_traps(paired):
        fig_timeseries_trap(series, calib, trap, lab, args.calibrate_on,
                            outdir / f"fig_ecosense_timeseries_{trap}")
    fig_scatter(paired, outdir / "fig_ecosense_scatter",
                outdir / "table_ecosense_selected")
    print(f"Done. Outputs in {outdir}")


if __name__ == "__main__":
    main()
