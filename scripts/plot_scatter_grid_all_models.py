#!/usr/bin/env python
"""fig:eco-scatter-grid for all nine methods, as a figure in three parts at one panel size.

The appendix figure holds the scatter plots of all models. Nine rows of the grid do not fit one
page at a legible panel size, so the figure is drawn in parts that LaTeX sets as one figure
(\\ContinuedFloat). The panels fill the text width, and at that size three rows fit a page with
a caption. The parts follow the order of tab:hdhp-groups:

    part 1   the gap-fraction baseline and the two feature-based models (plot_gap, exp21d, exp21b)
    part 2   the three raw-point encoders (exp21, exp21a, exp21c)
    part 3   the three fusion configurations (exp21e-g)

All parts are drawn by scripts/plot_ecosense_scatter_grid.py with the second generation's keys
and groups directory, as in scripts/make_paper_v2_ecosense.py. The generator fits the figure
height to the rows, so the parts come out at one size; the script checks that their panels do.
Each part is drawn in its own process, because the generators set matplotlib rcParams while
they draw.

Inputs   runs/summary/exp21_23/trap_groups/<group>/pairs/<key>_HDHP.csv, results_groups_long.csv
Outputs  runs/summary/exp21_23/trap_groups/paper_scatter_grid_all/
             fig_ecosense_scatter_grid_hdhp_all_{1,2,3}.{pdf,png}   parts 1-3
             layout.json                                            figure and panel sizes

Run with the project env:
    python scripts/plot_scatter_grid_all_models.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import make_paper_v2 as P2  # noqa: E402

TG = P2.TG_OUT
OUT = TG / "paper_scatter_grid_all"
PARTS = {1: ["plot_gap", "exp21d", "exp21b"],
         2: ["exp21", "exp21a", "exp21c"],
         3: ["exp21e", "exp21f", "exp21g"]}
LAYOUT = OUT / "layout.json"


def draw(part: int) -> None:
    import matplotlib.figure as mfig
    P2.extend_ppf()                     # labels of the second generation, before the generator
    import plot_ecosense_scatter_grid as gen
    import make_paper_v2_ecosense as E
    gen.GROUPS_DIR = TG
    gen.METHODS = PARTS[part]
    E.check_labels([gen.ppf.MODEL_LABEL[k] for k in gen.METHODS])
    layout = json.loads(LAYOUT.read_text()) if LAYOUT.exists() else {}
    savefig = mfig.Figure.savefig

    def measuring_savefig(self, *args, **kwargs):
        if str(part) not in layout or layout[str(part)].get("fig_in") != list(self.get_size_inches()):
            self.canvas.draw()          # applies the equal aspect of the panels
            w, h = self.get_size_inches()
            pos = [ax.get_position() for ax in self.axes]
            bottoms = sorted({round(p.y0, 6) for p in pos}, reverse=True)
            layout[str(part)] = {"fig_in": [float(w), float(h)],
                                 "panel_in": [pos[0].width * w, pos[0].height * h],
                                 "pitch_in": (bottoms[0] - bottoms[1]) * h,
                                 "methods": PARTS[part]}
        return savefig(self, *args, **kwargs)

    mfig.Figure.savefig = measuring_savefig
    E.run_main(gen, ["--groups-dir", str(TG), "--outdir", str(OUT)])
    mfig.Figure.savefig = savefig
    stem = OUT / "fig_ecosense_scatter_grid_hdhp"
    for ext in ("pdf", "png"):
        stem.with_suffix(f".{ext}").replace(OUT / f"fig_ecosense_scatter_grid_hdhp_all_{part}.{ext}")
    LAYOUT.write_text(json.dumps(layout, indent=1))
    print(f"part {part}: figure {layout[str(part)]['fig_in']} in, panel "
          f"{[round(x, 4) for x in layout[str(part)]['panel_in']]} in")


def main() -> int:
    if len(sys.argv) == 2:
        draw(int(sys.argv[1]))
        return 0
    OUT.mkdir(parents=True, exist_ok=True)
    LAYOUT.unlink(missing_ok=True)
    for part in PARTS:                  # one process per part (rcParams)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), str(part)], check=True,
                       cwd=REPO)
    layout = json.loads(LAYOUT.read_text())
    panels = {p: layout[str(p)]["panel_in"] for p in PARTS}
    first = panels[min(PARTS)]
    if any(abs(a - b) > 0.01 for p in panels.values() for a, b in zip(first, p)):
        raise SystemExit(f"panel sizes differ between the parts: {panels} in")
    print(f"panels match: {panels} in")
    return 0


if __name__ == "__main__":
    sys.exit(main())
