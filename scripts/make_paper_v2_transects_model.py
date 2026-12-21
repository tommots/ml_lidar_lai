#!/usr/bin/env python
"""fig:eco-transects for another trained model than PointNet++, beside the PointNet++ version.

The paper's transect figure shows the Feature-MLP (exp21d). scripts/make_paper_v2_transects.py
renders PointNet++ (exp21) into runs/summary/exp21_23/trap_groups/paper/. This script calls its
render() with
another model and a separate output directory, so that the two versions never share a file name.
It then prints the statistics of the Results paragraph on the transects for both models, each
computed by make_paper_v2_transects.paragraph_stats as that paragraph's source comment defines it.

Inputs   as scripts/make_paper_v2_transects.py, for the chosen model:
             runs/ecosense_profiles/<model>/profiles_{deciduous,mixed_conifer}.npz
             runs/summary/exp21_23/trap_groups/predictions_per_lt_date/<model>.csv
             runs/summary/exp21_23/trap_groups/all/pairs/<model>_HDHP.csv
         and, for the side-by-side statistics, the PointNet++ CSV written by that script:
             runs/summary/exp21_23/trap_groups/paper/fig_ecosense_transects_hdhp_LT11_LT21.csv
Outputs  runs/summary/exp21_23/trap_groups/paper_transects_<model>/
             fig_ecosense_transects_hdhp_LT11_LT21_<model>.{pdf,png,csv}
         The LAI voxels are drawn in the paper's voxel color map, the LAI viewer's Fading green as
         seen on white (scripts/plot_lai_colormap.py, the one voxel map across the paper);
         --cmap greens draws the generator's white-to-green scale into files with the suffix
         _greens, --cmap viridis a viridis scale with white at zero (suffix _viridis).

Run with the project env from the repo root:
    python scripts/make_paper_v2_transects_model.py --model exp21d
    (add --stats-only to print the statistics from the CSV already written)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import make_paper_v2 as P2                 # noqa: E402
import make_paper_v2_transects as T        # noqa: E402  (render, paragraph_stats, NAME)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="exp21d",
                    help="second-generation model key (default exp21d, the Feature-MLP)")
    ap.add_argument("--stats-only", action="store_true",
                    help="print the paragraph statistics from the CSV already written")
    ap.add_argument("--cmap", choices=["fading", "greens", "viridis"], default="fading",
                    help="LAI colors: the paper's voxel map, the LAI viewer's Fading green as seen "
                         "on white (default, plot_lai_colormap.py); the "
                         "generator's white-to-green scale (files "
                         "get the suffix _greens); or viridis with the lowest of its 512 steps "
                         "(LAI below vmax/512) white, so that empty voxels stay white (suffix "
                         "_viridis)")
    P2.add_out_root(ap)
    args = ap.parse_args()
    P2.set_out_root(args.out_root)
    if args.model not in P2.LABEL or args.model == T.MODEL:
        raise SystemExit(f"--model must be a second-generation key other than {T.MODEL}: "
                         f"{sorted(k for k in P2.LABEL if k != T.MODEL)}")

    out = P2.TG_OUT / f"paper_transects_{args.model}"
    stem = f"{T.NAME}_{args.model}" + {"fading": "", "greens": "_greens", "viridis": "_viridis"}[args.cmap]
    if args.cmap == "fading" and not args.stats_only:
        import plot_ecosense_transects as pt        # render() draws with its module CMAP
        import plot_lai_colormap as LC
        LC.check()
        pt.CMAP = LC.seen_cmap()                    # its norm runs from 0 to vmax: position LAI / vmax
    if args.cmap == "viridis" and not args.stats_only:
        import numpy as np
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
        import plot_ecosense_transects as pt        # render() draws with its module CMAP
        lut = plt.get_cmap("viridis")(np.linspace(0.0, 1.0, 512))
        lut[0] = (1.0, 1.0, 1.0, 1.0)
        pt.CMAP = ListedColormap(lut, name="viridis_white_zero")
    if not args.stats_only:
        T.render(model=args.model, outdir=out)
        for ext in ("pdf", "png", "csv"):
            (out / f"{T.NAME}.{ext}").replace(out / f"{stem}.{ext}")
        print(f"renamed to {out / stem}.{{pdf,png,csv}}")

    model, base = T.paragraph_stats(out / f"{stem}.csv"), T.paragraph_stats(T.OUTDIR / f"{T.NAME}.csv")

    def fmt(v) -> str:
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    heads = (f"{P2.LABEL[args.model]} ({args.model})", f"{P2.LABEL[T.MODEL]} ({T.MODEL})")
    w = max(map(len, model))
    w2 = max(len(heads[0]), *(len(fmt(v)) for v in model.values())) + 3
    print(f"\nParagraph on the transects, calibrated\n{'':{w}}  {heads[0]:<{w2}}{heads[1]}")
    for name, v in model.items():
        print(f"{name:{w}}  {fmt(v):<{w2}}{fmt(base[name])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
