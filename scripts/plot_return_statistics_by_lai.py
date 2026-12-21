#!/usr/bin/env python
"""Return statistics of the synthetic and the real point clouds by LAI (paper: fig:return-statistics).

The returns per pulse, the ground returns per pulse and the shares of pulses with one, two and four or five
returns, per LAI bin, for the interior prediction columns of the synthetic stands (rescans with the 10 ns pulse)
and the 15 deciduous ECOSENSE positions. Synthetic columns are binned by their label LAI and the real ones by
the HDHP-LAI of their position-date, as in Appendix app:vls.

Input   runs/summary/vls/returns_per_pulse_by_lai.csv (scripts/make_table_vls_checks.py)
Output  runs/summary/exp21_23/discussion_checks/fig_return_statistics_by_lai.{pdf,png} and
        fig_return_statistics_by_lai_numbers.csv (--outdir)

Run with the project env:
    python scripts/plot_return_statistics_by_lai.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "runs/summary/vls/returns_per_pulse_by_lai.csv"
OUT = REPO / "runs/summary/exp21_23/discussion_checks"
BINS = ["0–1", "1–2", "2–4", "4–6", "6–8", "8–12"]
C_ECO, C_SYN = "#2a78d6", "#3a3a3a"            # as in scripts/plot_point_density.py
INK = "#222222"
WIDTH_IN = 16.0 / 2.54                         # included at \linewidth, so that the fonts print as set


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outdir", default=str(OUT))
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(SRC)
    d["share_nr45"] = d["share_nr4"] + d["share_nr5"]
    sets = {"Synthetic stands": ("synthetic rescan", C_SYN), "Real data": ("ECOSENSE deciduous", C_ECO)}
    panels = [("rpp", "Returns per pulse", "", False), ("ground_rpp", "Ground returns per pulse", "", True),
              ("share_nr1", "Pulses with 1 return", "Share of pulses", False), ("share_nr2", "Pulses with 2 returns", "Share of pulses", False),
              ("share_nr45", "Pulses with 4 or 5 returns", "Share of pulses", True)]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": "#888888", "axes.linewidth": 0.6,
                         "xtick.color": "#555555", "ytick.color": "#555555", "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH_IN, 3.9), constrained_layout=True)
    x = np.arange(len(BINS))
    rows = []
    for ax, (col, title, ylabel, log), letter in zip(axes.flat, panels, "abcde"):
        for name, (key, c) in sets.items():
            s = d[d["set"] == key].set_index("bin").reindex(BINS)
            ax.plot(x, s[col], "-o", color=c, ms=3.2, lw=1.2, clip_on=False, label=name)
            rows += [dict(panel=letter, quantity=col, set=name, bin=b, value=v) for b, v in s[col].items()]
        ax.set_title(f"({letter}) {title}", loc="left", fontsize=8.5, color=INK)
        ax.set_xticks(x, BINS, fontsize=7.5)
        ax.tick_params(length=2, width=0.5)
        ax.set_xlabel("LAI", fontsize=8.5)
        ax.set_ylabel(ylabel, fontsize=8.5)
        if log:
            ax.set_yscale("log")
            ticks = [t for t in (0.01, 0.03, 0.1, 0.3, 1.0) if s[col].min() * 0.5 <= t <= d[col].max() * 3]
            ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
            ax.minorticks_off()
        else:
            ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e4e4e4", lw=0.5)
        ax.set_axisbelow(True)
    axes.flat[5].axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[5].legend(handles, labels, loc="center left", frameon=False, fontsize=8.5)
    for ext in ("pdf", "png"):
        fig.savefig(outdir / f"fig_return_statistics_by_lai.{ext}", dpi=300)
    pd.DataFrame(rows).to_csv(outdir / "fig_return_statistics_by_lai_numbers.csv", index=False)
    print("wrote", outdir / "fig_return_statistics_by_lai.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
