#!/usr/bin/env python
"""Gap-fraction baseline against HDHP-LAI as a function of (1 - alpha)/Omega, per trap group.

Appendix figure for tab:gapfactor. The baseline's LAI is (1 - alpha)/Omega times the
effective PAI of its inversion, so its uncalibrated scores depend on the constants
only through that factor, and its calibrated scores not at all. Each line sweeps the
factor for one litter-trap group; the dot marks the best factor of the group, the
vertical line the adopted 0.765 (Omega = 0.85, alpha = 0.35).

Input   runs/summary/exp14_17/trap_groups/gap_fraction_factor_curve.csv and
        table_gap_fraction_factor.csv (scripts/make_table_trap_groups.py)
        (--groups-dir replaces runs/summary/exp14_17/trap_groups, e.g. by the view-cone
        variant runs/summary/exp14_17/trap_groups_cone)
Output  runs/summary/exp14_17/trap_groups/paper/fig_gap_fraction_factor.{pdf,png}
        (--outdir, default <groups-dir>/paper)

Run with the project env:
    python scripts/plot_gap_fraction_factor.py

The uncalibrated errors print as MAE_{1:1} and RMSE_{1:1}, next to MAE_fit and RMSE_fit.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import plot_paper_figures as ppf          # noqa: E402  (fonts, _save; pins Agg)

import matplotlib.pyplot as plt           # noqa: E402

GROUPS_DIR = REPO / "runs" / "summary" / "exp14_17" / "trap_groups"
# All traps is the paper's main value: ink, solid. The two subgroups take the first
# two slots of the validated categorical palette (blue, orange).
STYLE = {"all": ("All", "#1a1a1a", "-"), "deciduous": ("Deciduous", "#2a78d6", "-"),
         "mixed_conifer": ("Mixed/coniferous", "#eb6834", "-")}
PANELS = [("r2", r"$\mathbf{R^2_{1:1}}$, uncalibrated", "r2_best"),
          ("mae", r"$\mathbf{MAE_{1:1}}$ [LAI], uncalibrated", None),
          ("bias", "Bias [LAI], uncalibrated", "bias_best")]


def main() -> None:
    global GROUPS_DIR
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups-dir", default=str(GROUPS_DIR),
                    help="output of scripts/make_table_trap_groups.py to read")
    ap.add_argument("--outdir", default=None, help="default: <groups-dir>/paper")
    args = ap.parse_args()
    GROUPS_DIR = Path(args.groups_dir)
    cur = pd.read_csv(GROUPS_DIR / "gap_fraction_factor_curve.csv")
    summ = pd.read_csv(GROUPS_DIR / "table_gap_fraction_factor.csv").set_index("trap_group")
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
    for g, (name, color, ls) in STYLE.items():
        c, s = cur[cur.trap_group == g], summ.loc[g]
        for ax, (metric, _, best) in zip(axes, PANELS):
            ax.plot(c["factor"], c[metric], color=color, lw=2.0, ls=ls,
                    label=f"{name} ($n={int(s['n'])}$), best {s['factor_best']:.3f}")
            yb = s[best] if best else c.loc[(c["factor"] - s["factor_best"]).abs().idxmin(),
                                             metric]
            ax.plot([s["factor_best"]], [yb], "o", ms=6, color=color, mec="white", mew=1.4,
                    zorder=4)
    for ax, (metric, title, _) in zip(axes, PANELS):
        ax.axvline(ppf.np.float64(0.65 / 0.85), color="#555555", lw=0.9, ls=(0, (4, 3)),
                   zorder=1)
        ax.set_title(title, fontsize=ppf.FS_PANEL - 1, fontweight="bold")
        ax.set_xlabel("(1 − α) / Ω", fontsize=ppf.FS_TICK)
        ax.tick_params(labelsize=ppf.FS_TICK - 1)
        ax.grid(True, color="#e1e0d9", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(0.3, 2.0)
    axes[0].set_ylim(-1.0, 1.0)
    axes[1].set_ylim(0, 4.0)
    axes[2].axhline(0, color="#888888", lw=0.7)
    axes[2].set_ylim(-3.0, 6.0)
    h, lab = axes[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color="#555555", lw=0.9, ls=(0, (4, 3))))
    lab.append("adopted 0.765 ($\\Omega=0.85$, $\\alpha=0.35$)")
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=ppf.FS_LEGEND - 2,
               bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    outdir = Path(args.outdir) if args.outdir else GROUPS_DIR / "paper"
    outdir.mkdir(parents=True, exist_ok=True)
    ppf._save(fig, str(outdir / "fig_gap_fraction_factor"))


if __name__ == "__main__":
    main()
