#!/usr/bin/env python
"""ECOSENSE transfer bars against HDHP-LAI with three litter-trap groups per method.

Figure fig:transfer for the 24-trap network. Layout:

                    uncalibrated            calibrated
    agreement       R2(1:1)                 R2(fit)
    error           MAE                     MAE_fit

Each method gets three bars in its model-group color: all 24 traps (plain fill, the
paper's main values), the 15 deciduous traps (hatched //) and the 9 mixed/coniferous
traps (hatched xx). The calibrated values of a group come from the calibration fitted
on that group (scripts/make_table_trap_groups.py). Every bar is drawn to its full
value, which is printed at its end; the y range of each panel is solved from the
rendered label extents, as in plot_transfer_r2_fullrange.py.

Inputs
------
    runs/summary/exp14_17/trap_groups/<group>/results_long.csv   R2_1to1, R2_fit, MAE, n
    runs/summary/exp14_17/trap_groups/<group>/results_wide.csv   ecosense:<ref>:MAE_fit
    (--groups-dir replaces runs/summary/exp14_17/trap_groups, e.g. by the view-cone
    variant runs/summary/exp14_17/trap_groups_cone)

Outputs (--outdir, default <groups-dir>/paper/, i.e. runs/summary/exp14_17/trap_groups/paper/)
-----------------------------------------------------------------------------------------------
    fig_transfer_bars_groups_<ref>.{pdf,png}

Run with the project env:
    python \
        scripts/plot_transfer_bars_groups.py --reference HDHP
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import plot_paper_figures as ppf          # noqa: E402  (palette, labels, fonts, _save)
import plot_transfer_r2_fullrange as tr2  # noqa: E402  (fit_column)

import matplotlib.pyplot as plt           # noqa: E402  (after ppf pins the Agg backend)
from matplotlib.patches import Patch      # noqa: E402

GROUPS_DIR = REPO / "runs" / "summary" / "exp14_17" / "trap_groups"
MAIN_TEXT = ["plot_gap", "exp16b", "exp16d", "exp16", "exp16c"]
# (directory, legend name, hatch). "All" is the paper's main value, so it is the
# plain bar; the two subgroups are told apart by their hatch, not by their color,
# because the color already carries the model group.
TRAP_GROUPS = [("all", "All", ""), ("deciduous", "Deciduous", "///"),
               ("mixed_conifer", "Mixed/coniferous", "xxx")]
REF_NAME = {"HDHP": "HDHP-LAI", "DHP": "DHP-LAI"}
PANELS = [[("R2_1to1", "R²(1:1), uncalibrated"), ("R2_fit", "R²(fit), calibrated")],
          [("MAE", "MAE, uncalibrated"), ("MAE_fit", "MAE, calibrated")]]
ROW_LABELS = ["R²", "MAE [LAI]"]
# Bar values at the paper's shared size (ppf.FS_VALUE, 9 pt): included at \linewidth they
# print at 5.7 pt, as in the other bar figures and next to the 5.6 pt metric boxes of
# the scatter figure.
FS_VALUE = ppf.FS_VALUE
WIDTH = 0.27


def load(ref: str, keys: list[str]) -> tuple[pd.DataFrame, dict]:
    frames, ns = [], {}
    for d, name, _ in TRAP_GROUPS:
        long = pd.read_csv(GROUPS_DIR / d / "results_long.csv")
        long = long[(long.domain == "ecosense") & (long.target == ref)
                    & long.model.isin(keys)].copy()
        if long.empty:
            raise SystemExit(f"no {ref} rows for the {name} group")
        wide = pd.read_csv(GROUPS_DIR / d / "results_wide.csv").set_index("model")
        long["MAE_fit"] = [wide.at[m, f"ecosense:{ref}:MAE_fit"] for m in long.model]
        long["trap_group"] = d
        n = long["n"].dropna().unique()
        if len(n) != 1:
            raise SystemExit(f"methods disagree on n in the {name} group: {n}")
        ns[d] = int(n[0])
        frames.append(long)
    df = pd.concat(frames, ignore_index=True)
    df["group"] = df["group"].replace(ppf.GROUP_REMAP)
    return df, ns


def panel(ax, df: pd.DataFrame, keys: list[str], metric: str, title: str,
          show_x: bool) -> None:
    x = np.arange(len(keys))
    for i, (d, _, hatch) in enumerate(TRAP_GROUPS):
        sub = df[df.trap_group == d].set_index("model").loc[keys]
        vals = sub[metric].to_numpy(dtype=float)
        pos = x + (i - 1) * WIDTH
        colors = [ppf.GROUP_COLORS.get(g, "#cccccc") for g in sub["group"]]
        ax.bar(pos, vals, width=WIDTH, color=colors, edgecolor=ppf.EDGE, linewidth=0.6,
               hatch=hatch)
        for p, v in zip(pos, vals):
            ax.text(p, v, f" {v:.2f} ", ha="center", va="bottom" if v >= 0 else "top",
                    rotation=90, fontsize=FS_VALUE)
    ax.axhline(0, color="#888888", lw=0.6)
    ax.set_xticks(x)
    if show_x:
        ax.set_xticklabels([ppf.MODEL_LABEL.get(k, k) for k in keys], rotation=45,
                           ha="right", fontsize=ppf.FS_TICK)
    else:
        ax.set_xticklabels([])
    ax.set_title(title, fontsize=ppf.FS_PANEL, fontweight="bold")
    ax.tick_params(axis="y", labelsize=ppf.FS_TICK)
    ax.grid(axis="y", ls=":", alpha=0.4)


def figure(df: pd.DataFrame, ns: dict, keys: list[str], ref: str, out: Path) -> None:
    plt.rcParams["hatch.linewidth"] = 0.6
    fig, axes = plt.subplots(2, 2, figsize=(10, 8.4), sharex="col", squeeze=False)
    for r, row in enumerate(PANELS):
        for c, (metric, title) in enumerate(row):
            panel(axes[r, c], df, keys, metric, title, show_x=(r == 1))
            if c == 0:
                axes[r, c].set_ylabel(ROW_LABELS[r], fontsize=ppf.FS_AXLABEL,
                                      fontweight="bold")
    fig.suptitle("Model performance on real ECOSENSE data", fontsize=ppf.FS_SUPTITLE,
                 fontweight="bold", y=0.99)
    fig.text(0.5, 0.952, f"against {REF_NAME[ref]}, by group of reference positions", ha="center",
             va="top", fontsize=ppf.FS_PANEL)
    # Two legend rows: the model-group colors, then the trap-group fills with their n.
    groups = [g for g in ppf.GROUP_ORDER if g in set(df.group)]
    h1 = [Patch(fc=ppf.GROUP_COLORS[g], ec=ppf.EDGE, lw=0.6) for g in groups]
    h2 = [Patch(fc="#e8e8e8", ec=ppf.EDGE, lw=0.6, hatch=h) for _, _, h in TRAP_GROUPS]
    l2 = [f"{name} ($n={ns[d]}$)" for d, name, _ in TRAP_GROUPS]
    fig.legend(h1, groups, loc="lower center", ncol=len(groups), frameon=False,
               fontsize=ppf.FS_LEGEND, bbox_to_anchor=(0.5, 0.005))
    fig.legend(h2, l2, loc="lower center", ncol=3, frameon=False, fontsize=ppf.FS_LEGEND,
               bbox_to_anchor=(0.5, -0.035), handleheight=1.4, handlelength=2.4)
    fig.align_ylabels(axes[:, 0])
    renderer = fig.canvas.get_renderer()
    for _ in range(2):
        fig.tight_layout(rect=(0, 0.045, 1, 0.94))
        for ax in axes.ravel():
            tr2.fit_column([ax], renderer)
    # Every bar must be drawn to its value: nothing clips a bar here, but check.
    for ax in axes.ravel():
        lo, hi = ax.get_ylim()
        for p in ax.patches:
            if not lo <= p.get_height() <= hi:
                raise SystemExit("a bar runs outside its panel")
    ppf._save(fig, str(out))


def main() -> None:
    global GROUPS_DIR
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", default="HDHP", choices=list(REF_NAME))
    ap.add_argument("--groups-dir", default=str(GROUPS_DIR),
                    help="output of scripts/make_table_trap_groups.py to read")
    ap.add_argument("--outdir", default=None, help="default: <groups-dir>/paper")
    ap.add_argument("--models", nargs="+", default=MAIN_TEXT)
    args = ap.parse_args()
    GROUPS_DIR = Path(args.groups_dir)
    outdir = Path(args.outdir) if args.outdir else GROUPS_DIR / "paper"
    outdir.mkdir(parents=True, exist_ok=True)
    df, ns = load(args.reference, args.models)
    keys = [k for k in ppf.MODEL_ORDER if k in args.models]
    print(df.pivot_table(index="model", columns="trap_group",
                         values=["R2_1to1", "R2_fit", "MAE", "MAE_fit"]).round(3)
          .loc[keys].to_string())
    figure(df, ns, keys, args.reference,
           outdir / f"fig_transfer_bars_groups_{args.reference.lower()}")


if __name__ == "__main__":
    main()
