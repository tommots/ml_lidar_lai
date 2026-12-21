#!/usr/bin/env python
"""The paper's LAI voxel color map: "Fading green" of the Canopy LAI Explorer on its white canvas.

The paper uses one LAI voxel color map: the viewer's Fading green as its bright mode shows it, on
white. fig:lai-viewer shows the viewer itself. This module is the one definition the figure
generators take the map from (plot_methods_overview_panels.py for fig:overview,
make_paper_v2_transects_model.py for fig:eco-transects).

Fading green, as viewer/web/js/colormaps.js (fade_greens) and viewstate.js (scaleFor) compute it
    position  t = LAI / vmax, clamped to 0..1; vmax is the figure's color maximum
    color    the white_greens table read at t^FADE_GAMMA (0.6), so low values are greener than
              in white_greens itself; white at zero, dark green at the top. white_greens is the
              recipe of plot_ecosense_transects.CMAP at 256 steps; the viewer's table equals it
              to the 8-bit step (--check)
    opacity   fade_alpha(t) = 1 - (1 - min(1, t / FADE_END))^3 with FADE_END = 0.5: an empty voxel
              vanishes, and voxels from half the color maximum up are opaque
    seen      the color blended with the white canvas by that opacity: what a voxel or a cell looks
              like on white, and what the viewer's legend draws
3D renders draw every voxel as its own box with opacity VOX_OPACITY x fade_alpha(t), where
VOX_OPACITY is the viewer's default voxel opacity (viewer/web/js/state.js voxOpacity). 2D heatmaps
and color bars use the seen colors, which are opaque.

Outputs  runs/summary/lai_colormap/fading_green.{pdf,png}: the seen ramp, the table colors and
         the opacity over the position t

Run with the project env (no GPU, seconds):
    python scripts/plot_lai_colormap.py
    (--check only compares the table with the viewer's and stops on a difference)
"""
from __future__ import annotations

import argparse
import functools
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

OUT = REPO / "runs" / "summary" / "lai_colormap"
VIEWER_MAPS = REPO / "viewer" / "web" / "js" / "colormaps.js"

N = 256                 # entries of a table, as in the viewer
FADE_GAMMA = 0.6        # colormaps.js FADE_GAMMA
FADE_END = 0.5          # colormaps.js FADE_END: position from which a voxel is opaque
VOX_OPACITY = 0.85      # state.js voxOpacity: the viewer's default opacity of the voxel material
CANVAS = np.array([1.0, 1.0, 1.0])     # the light canvas the seen colors blend with


@functools.lru_cache(maxsize=None)
def white_greens() -> np.ndarray:
    """(256, 3) sRGB in 0..1: the recipe of plot_ecosense_transects.CMAP (white, then matplotlib's
    Greens from 0.15 to 1) at 256 steps, rounded to 8 bits. That module is not imported: importing
    it imports plot_ecosense_timeseries, which sets matplotlib's rcParams for the whole process
    (savefig.bbox "tight", tick colors), which would change fig:overview's canvas."""
    import matplotlib
    from matplotlib.colors import LinearSegmentedColormap
    greens = matplotlib.colormaps["Greens"]
    cmap = LinearSegmentedColormap.from_list(
        "white_greens", ["#ffffff"] + [greens(v) for v in np.linspace(0.15, 1, 7)])
    return np.round(cmap(np.linspace(0.0, 1.0, N))[:, :3] * 255) / 255


def _sample(table: np.ndarray, x) -> np.ndarray:
    """colormaps.js sample(): clamp to 0..1 (NaN to 0), linear between neighboring entries."""
    x = np.clip(np.nan_to_num(np.asarray(x, float), nan=0.0), 0.0, 1.0) * (N - 1)
    i = np.minimum(N - 2, np.floor(x).astype(int))
    f = (x - i)[..., None]
    return table[i] * (1.0 - f) + table[i + 1] * f


@functools.lru_cache(maxsize=None)
def _fade_table() -> np.ndarray:
    """colormaps.js table('fade_greens'): white_greens read at (i / 255)^FADE_GAMMA."""
    return _sample(white_greens(), (np.arange(N) / (N - 1)) ** FADE_GAMMA)


def position(lai, vmax: float) -> np.ndarray:
    """viewstate.js scaleFor at(): LAI over the color maximum, clamped to 0..1."""
    return np.clip(np.nan_to_num(np.asarray(lai, float) / vmax, nan=0.0), 0.0, 1.0)


def colour(t) -> np.ndarray:
    """Table color at position t, sRGB 0..1 (..., 3)."""
    return _sample(_fade_table(), t)


def fade_alpha(t) -> np.ndarray:
    """colormaps.js fadeAlpha(): cubic ease-out from 0 at t = 0 to 1 at FADE_END."""
    u = np.clip(np.nan_to_num(np.asarray(t, float), nan=0.0) / FADE_END, 0.0, 1.0)
    return 1.0 - (1.0 - u) ** 3


def seen(t) -> np.ndarray:
    """colormaps.js seen(): the color blended with the white canvas by fade_alpha (..., 3)."""
    a = fade_alpha(t)[..., None]
    return CANVAS * (1.0 - a) + colour(t) * a


def seen_cmap(lo: float = 0.0, hi: float = 1.0, name: str = "fading_green"):
    """Matplotlib colormap of the seen colors from position lo to hi, for 2D heatmaps and color
    bars. A figure whose color bar runs from vmin to vmax uses seen_cmap(vmin / vmax, 1)."""
    from matplotlib.colors import ListedColormap
    t = np.linspace(lo, hi, 1024)
    return ListedColormap(np.c_[seen(t), np.ones(len(t))], name=name)


def voxel_rgba(lai, vmax: float) -> np.ndarray:
    """(n, 4) uint8 RGBA of 3D voxels: table color, opacity VOX_OPACITY x fade_alpha."""
    t = position(lai, vmax)
    rgba = np.c_[colour(t), VOX_OPACITY * fade_alpha(t)]
    return np.round(rgba * 255).astype(np.uint8)


def viewer_table(name: str = "white_greens") -> np.ndarray:
    """A color table of the viewer (colormaps.js TABLES), (256, 3) sRGB in 0..1."""
    js = VIEWER_MAPS.read_text()
    m = re.search(rf"\b{name}:\s*'([0-9a-f]+)'", js)
    if not m:
        raise SystemExit(f"{VIEWER_MAPS}: no table {name!r}")
    h = m.group(1)
    return np.array([int(h[i:i + 2], 16) for i in range(0, len(h), 2)], float).reshape(-1, 3) / 255


def check() -> None:
    """Stop unless white_greens equals the viewer's table and the constants equal the viewer's."""
    d = np.abs(viewer_table() - white_greens()).max() * 255
    js = VIEWER_MAPS.read_text()
    consts = {"FADE_GAMMA": FADE_GAMMA, "FADE_END": FADE_END}
    for k, v in consts.items():
        m = re.search(rf"const {k} = ([0-9.]+);", js)
        if not m or float(m.group(1)) != v:
            raise SystemExit(f"{k}: viewer {m.group(1) if m else 'missing'}, here {v}")
    st = (REPO / "viewer" / "web" / "js" / "state.js").read_text()
    m = re.search(r"voxOpacity:\s*([0-9.]+)", st)
    if not m or float(m.group(1)) != VOX_OPACITY:
        raise SystemExit(f"voxOpacity: viewer {m.group(1) if m else 'missing'}, here {VOX_OPACITY}")
    if d > 0.5:
        raise SystemExit(f"white_greens differs from the viewer's table by {d:.1f} of 255")
    print(f"white_greens = the viewer's table (largest difference {d:.1f} of 255); "
          f"FADE_GAMMA {FADE_GAMMA}, FADE_END {FADE_END}, voxel opacity {VOX_OPACITY} as in the viewer")


def swatch() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.linspace(0, 1, 512)
    fig, axes = plt.subplots(3, 1, figsize=(6.0, 2.6), dpi=200,
                             gridspec_kw=dict(height_ratios=[1, 1, 1.6], hspace=0.9))
    for ax, img, title in ((axes[0], seen(t), "seen on white (2D heatmaps, colour bars, legends)"),
                           (axes[1], colour(t), "table colour (3D voxels, before their opacity)")):
        ax.imshow(img[None], aspect="auto", extent=(0, 1, 0, 1))
        ax.set_yticks([])
        ax.set_title(title, fontsize=7, loc="left")
        ax.tick_params(labelsize=6)
    axes[2].plot(t, fade_alpha(t), color="#1d6b2f", lw=1.2, label="fade_alpha (seen)")
    axes[2].plot(t, VOX_OPACITY * fade_alpha(t), color="#9ed08a", lw=1.2, ls="--",
                 label=f"x {VOX_OPACITY} (3D voxels)")
    axes[2].set_xlabel("position t = LAI / colour maximum", fontsize=7)
    axes[2].set_ylabel("opacity", fontsize=7)
    axes[2].set_ylim(0, 1.05)
    axes[2].tick_params(labelsize=6)
    axes[2].legend(fontsize=6, frameon=False, loc="lower right")
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fading_green.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {OUT / 'fading_green'}.{{pdf,png}}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="compare with the viewer only")
    args = ap.parse_args()
    check()
    if not args.check:
        swatch()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
