#!/usr/bin/env python
"""Return-channel ablation as paired bar plots, plus the numbers as one table.

The return-channel ablation asks whether the LiDAR return channels should be kept. The answer
is a per-model comparison of two otherwise identical runs, so the natural figure
is a pair of bars per model: the exp16 run that reads the return channels, and
the exp17 run with all return information removed (both per-point channels and
the hand-crafted descriptor's multi-return fraction).

The pair is drawn in one hue per method group, matching every other figure in the
paper, with the no-return run in a lightened tint of the same hue immediately
beside its counterpart. Reading a pair left to right is then the ablation, and
reading across pairs is the method group, with no delta column to decode.

Layout, following the paper's two-column convention:

                      uncalibrated          calibrated
    synthetic total   R2(1:1) / MAE         R2(fit) / MAE_fit
    DHP-LAI                 ...                   ...
    LT-LAI                  ...                   ...
    HDHP-LAI                ...                   ...

R2 and MAE go to separate figures so each keeps two columns, exactly as
fig_transfer_r2 and fig_transfer_mae do.

Inputs
------
    runs/summary/<results-dir>/results_long.csv    R2_1to1, R2_fit, MAE, n
    runs/summary/<results-dir>/results_wide.csv    <domain>:<target>:MAE_fit

Outputs  (runs/summary/<dataset>_paper/)
----------------------------------------
    fig_return_channels_r2.{pdf,png}
    fig_return_channels_mae.{pdf,png}
    table_return_channels_full.{csv,tex}    the same numbers, grouped, for the
                                            appendix

It imports the palette, font scale and model labels from
scripts/plot_paper_figures.py so the bars match the rest of the paper, and only
reads the result summaries.

Run with the project env:
    python scripts/plot_return_channels.py \
        --results-dir runs/summary/exp14_17/new_foliage_max75 \
        --outdir runs/summary/exp14_17/new_foliage_max75_paper

The uncalibrated errors print as MAE_{1:1} and RMSE_{1:1}, next to MAE_fit and RMSE_fit.
2026-12-14: floats are written [htbp] instead of [H] (no part-empty pages; placeins keeps every float in its section).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
sys.path.insert(0, str(Path(__file__).resolve().parent))

import plot_paper_figures as ppf  # noqa: E402  (palette, fonts, RESIZE guard)

import matplotlib.pyplot as plt  # noqa: E402  (after ppf pins the Agg backend)
from matplotlib.patches import Patch  # noqa: E402

# (with-returns run, without-returns run, label, method group). Only these three
# models were retrained without return information, one per representation.
PAIRS = [
    ("exp16", "exp17", "PointNet++", "raw-point encoder"),
    ("exp16b", "exp17b", "Random Forest", "hand-crafted features"),
    ("exp16d", "exp17d", "Feature-MLP", "hand-crafted features"),
]
# Row order of tab:returnchannels, the paper's model order.
# PAIRS keeps its order, because the bars and scripts/make_paper_v2_appendix.py rely on it.
TABLE_ORDER = ["Feature-MLP", "Random Forest", "PointNet++"]

# (domain, target, row label). Synthetic first, then the three field references
# in the order the other transfer figures use.
TARGETS = [
    ("synthetic", "total", "Synthetic total LAI"),
    ("ecosense", "DHP", "DHP-LAI"),
    ("ecosense", "LT", "LT-LAI"),
    ("ecosense", "HDHP", "HDHP-LAI"),
]

COLS_R2 = [("R2_1to1", "R²(1:1), uncalibrated"), ("R2_fit", "R²(fit), calibrated")]
COLS_MAE = [("MAE", "MAE, uncalibrated"), ("MAE_fit", "MAE, calibrated")]

# Never write a brace glob such as results_{long,wide}.csv inside a \texttt: in
# text mode under OT1, \{ and \} come from the math-symbol font, for which there is
# no typewriter shape, so LaTeX warns "Font shape `OMS/cmtt/m/n' undefined" and
# silently substitutes. Name both files instead, as the paper's other captions do.

TINT = 0.58   # how far the no-return bar is blended toward white
CLIP = -1.05  # same floor the other R2(1:1) panels use


def _lighten(hex_color: str, f: float = TINT) -> tuple[float, float, float]:
    """Blend a hex color toward white, keeping the hue that names the group."""
    h = hex_color.lstrip("#")
    rgb = tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return tuple(c + (1.0 - c) * f for c in rgb)


def load(results_dir: Path) -> pd.DataFrame:
    """Tidy frame: one row per (model, domain, target) with all four metrics."""
    long = pd.read_csv(results_dir / "results_long.csv")
    wide = pd.read_csv(results_dir / "results_wide.csv").set_index("model")
    keep = {r for p in PAIRS for r in p[:2]}
    d = long[long.model.isin(keep)].copy()

    def mae_fit(row):
        col = f"{row.domain}:{row.target}:MAE_fit"
        return wide.at[row.model, col] if col in wide.columns else np.nan

    d["MAE_fit"] = d.apply(mae_fit, axis=1)
    return d


def _cell(d: pd.DataFrame, model: str, domain: str, target: str, metric: str):
    m = d[(d.model == model) & (d.domain == domain) & (d.target == target)]
    return float(m[metric].iloc[0]) if len(m) else np.nan


def _paired_panel(ax, d, domain, target, metric, title, show_xticklabels):
    """Two bars per model: with return channels, then without.

    Mirrors plot_paper_figures._bar_panel in clipping, label offset and headroom,
    so a panel here is visually interchangeable with one there.
    """
    x = np.arange(len(PAIRS))
    w = 0.38
    vals_with = [_cell(d, a, domain, target, metric) for a, _, _, _ in PAIRS]
    vals_without = [_cell(d, b, domain, target, metric) for _, b, _, _ in PAIRS]
    clip = (lambda v: np.clip(v, CLIP, None)) if metric == "R2_1to1" else (lambda v: v)
    pw, pn = clip(np.array(vals_with)), clip(np.array(vals_without))

    for i, (_, _, _, grp) in enumerate(PAIRS):
        base = ppf.GROUP_COLORS[grp]
        ax.bar(x[i] - w / 2, pw[i], w, color=base,
               edgecolor=ppf.EDGE, linewidth=0.6)
        ax.bar(x[i] + w / 2, pn[i], w, color=_lighten(base),
               edgecolor=ppf.EDGE, linewidth=0.6)

    allp = np.concatenate([pw, pn])
    span_raw = (max(allp.max(), 0.0) - min(allp.min(), 0.0)) or 1.0
    off = 0.015 * span_raw
    for xi, v, pv in list(zip(x - w / 2, vals_with, pw)) + \
                     list(zip(x + w / 2, vals_without, pn)):
        ax.text(xi, pv + (off if pv >= 0 else -off), f"{v:.2f}",
                ha="center", va="bottom" if pv >= 0 else "top",
                fontsize=ppf.FS_VALUE, rotation=90)

    longest = max(len(f"{v:.2f}") for v in list(vals_with) + list(vals_without))
    lo, hi = min(allp.min(), 0.0), max(allp.max(), 0.0)
    span = (hi - lo) or 1.0
    pad = (0.06 + 0.052 * longest) * span
    ax.set_ylim(lo - (pad if (allp < 0).any() else 0.02 * span), hi + pad)

    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, _, lab, _ in PAIRS] if show_xticklabels else [],
                       rotation=45, ha="right", fontsize=ppf.FS_TICK)
    ax.set_title(title, fontsize=ppf.FS_PANEL, fontweight="bold")
    ax.axhline(0, color="#888888", lw=0.6)
    ax.tick_params(axis="y", labelsize=ppf.FS_TICK)
    ax.grid(axis="y", ls=":", alpha=0.4)


def _legend(fig) -> None:
    """One legend entry per bar style, each named directly.

    Two method groups, each drawn with and without the return channels, give
    four bar styles, and each entry names one of them ("raw-point encoder with
    return channels", ...). A factored legend of two group colors plus a gray
    with/without pair would leave the reader to combine the two.
    The entries form a 2 x 2 grid: one row per group, with the run that has the
    channels in the left column and the run without them in the right, the
    order in which the bars of a pair stand. The legend hangs below the axes
    area, so a second row cannot run into the model names however tall the
    figure is.
    """
    groups = [g for g in ppf.GROUP_ORDER if g in {p[3] for p in PAIRS}]
    handles, labels = [], []
    # matplotlib fills a multi-column legend column by column, so every "with"
    # entry is listed before every "without" entry.
    for state, tinted in (("with", False), ("without", True)):
        for g in groups:
            base = ppf.GROUP_COLORS[g]
            handles.append(Patch(fc=_lighten(base) if tinted else base, ec=ppf.EDGE))
            labels.append(f"{g} {state} return channels")
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               fontsize=ppf.FS_LEGEND, bbox_to_anchor=(0.5, 0.025))


def figure(d, outdir: Path, stem: str, suptitle: str, cols, figsize=(10, 12)):
    fig, axes = plt.subplots(len(TARGETS), len(cols), figsize=figsize,
                             sharex="col", squeeze=False)
    for r, (domain, target, rlabel) in enumerate(TARGETS):
        n = d[(d.domain == domain) & (d.target == target)]["n"].dropna().unique()
        lab = f"{rlabel} (n = {int(n[0])})" if len(n) == 1 else rlabel
        for c, (metric, ctitle) in enumerate(cols):
            _paired_panel(axes[r, c], d, domain, target, metric,
                          ctitle if r == 0 else "",
                          show_xticklabels=(r == len(TARGETS) - 1))
            if c == 0:
                axes[r, c].set_ylabel(lab, fontsize=ppf.FS_AXLABEL,
                                      fontweight="bold")

    _legend(fig)
    fig.suptitle(suptitle, fontsize=ppf.FS_SUPTITLE, fontweight="bold", y=0.99)
    # The synthetic row's y ticks are "0.0" to "1.0" while the three ECOSENSE rows
    # run to "-1.5", so matplotlib parks the top row's label one character closer
    # to its axis than the rest. Align the column so all four labels share an x.
    fig.align_ylabels(axes[:, 0])
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    ppf._save(fig, str(outdir / stem))


def write_table(d, outdir: Path) -> None:
    """The same numbers, grouped by target then model, for the appendix."""
    recs = []
    pairs = sorted(PAIRS, key=lambda p: TABLE_ORDER.index(p[2]))
    for domain, target, rlabel in TARGETS:
        for a, b, lab, grp in pairs:
            for run, returns in ((a, "with"), (b, "without")):
                recs.append({
                    "Target": rlabel, "Model": lab, "Group": grp,
                    "Returns": returns,
                    **{m: _cell(d, run, domain, target, m)
                       for m in ("R2_1to1", "R2_fit", "MAE", "MAE_fit")}})
    df = pd.DataFrame(recs)
    df.to_csv(outdir / "table_return_channels_full.csv", index=False)

    def block(sub, indent="    "):
        out = []
        for lab in TABLE_ORDER:
            for _, r in sub[sub.Model == lab].iterrows():
                vals = " & ".join(f"{r[m]:.3f}" for m in
                                  ("R2_1to1", "R2_fit", "MAE", "MAE_fit"))
                out.append(f"{indent}{r.Model:<13} & {r.Returns:<7} & {vals} \\\\")
            out.append(f"{indent}\\addlinespace")
        return "\n".join(out[:-1])

    syn = block(df[df.Target == "Synthetic total LAI"])
    ref_rows = []
    for _, _, rlabel in TARGETS[1:]:
        ref_rows.append(f"    \\multicolumn{{6}}{{l}}{{\\emph{{{rlabel}}}}} \\\\")
        ref_rows.append(block(df[df.Target == rlabel], indent="    "))
        ref_rows.append("    \\addlinespace")
    refs = "\n".join(ref_rows[:-1])

    head = (r"Model & Returns & $R^2_{1:1}$ & $R^2_\text{fit}$ & $\mathrm{MAE}_{1:1}$ & "
            r"$\mathrm{MAE}_\text{fit}$ \\")
    # The caption is the manuscript's. It does not point to the figures
    # fig:returnchannels-r2 / -mae, which are not in the paper; this table
    # holds all their values.
    tex = rf"""\begin{{table}}[htbp]
  \centering
  \small
  \caption{{Return-channel ablation: coefficient of determination and error on synthetic stands in (a), transfer
    against the three ECOSENSE references in (b). \emph{{Without}} drops both per-point return
    channels and the descriptor's multi-return fraction and is otherwise identical to
    \emph{{with}}. All values are total LAI; errors are in LAI units and the $\text{{fit}}$
    subscript marks the calibrated value.}}
  \label{{tab:returnchannels}}

  \begin{{subtable}}{{\linewidth}}
    \centering
    \small
    \caption{{Synthetic test stands.}}
    \label{{tab:returnchannels-syn}}
    {ppf_resize()}
  \begin{{tabular}}{{llcccc}}
    \toprule
    {head}
    \midrule
{syn}
    \bottomrule
  \end{{tabular}}}}
  \end{{subtable}}

  \vspace{{0.4em}}

  \begin{{subtable}}{{\linewidth}}
    \centering
    \small
    \caption{{Transfer to ECOSENSE, against each field reference.}}
    \label{{tab:returnchannels-eco}}
    {ppf_resize()}
  \begin{{tabular}}{{llcccc}}
    \toprule
    {head}
    \midrule
{refs}
    \bottomrule
  \end{{tabular}}}}
  \end{{subtable}}
\end{{table}}
"""
    (outdir / "table_return_channels_full.tex").write_text(tex)
    print(f"wrote {outdir}/table_return_channels_full.{{csv,tex}}")


def ppf_resize() -> str:
    return r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%"


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="new_foliage_max75")
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    resdir = Path(args.results_dir) if args.results_dir \
        else RUNS / "summary" / args.dataset
    outdir = Path(args.outdir) if args.outdir \
        else RUNS / "summary" / f"{args.dataset}_paper"
    outdir.mkdir(parents=True, exist_ok=True)

    d = load(resdir)
    missing = [(m, dom, t, k) for m in {r for p in PAIRS for r in p[:2]}
               for dom, t, _ in TARGETS
               for k in ("R2_1to1", "R2_fit", "MAE", "MAE_fit")
               if not np.isfinite(_cell(d, m, dom, t, k))]
    if missing:
        raise SystemExit("missing metrics: " + "; ".join(map(str, missing[:8])))

    figure(d, outdir, "fig_return_channels_r2",
           "Return-channel ablation: coefficient of determination", COLS_R2)
    figure(d, outdir, "fig_return_channels_mae",
           "Return-channel ablation: error", COLS_MAE)
    write_table(d, outdir)
    print("Done. Outputs in", outdir)


if __name__ == "__main__":
    main()
