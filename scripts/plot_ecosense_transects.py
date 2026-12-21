#!/usr/bin/env python
"""Point clouds and vertical LAI transects at a deciduous and a mixed litter trap.

The paper's fig:eco-transects. Each litter trap fills a block of two rows, and the
columns hold one flight each, by default leaf-on, leaf fall and leaf-off:

    upper row  the UAV LiDAR returns of the 2 m-deep west-east slab through the trap,
               seen from the south, in the true color of the Zenmuse L2 camera
    lower row  one model's vertical LAI profile in the 11 footprint columns of the same
               slab: partial LAI per 2 m height bin, calibrated

Every panel keeps a 1:1 data aspect (1 m across = 1 m up), at the largest size that fits
the page (panel_size). The distance axis is labeled at -10, 0 and 10 m on the transect
row of each trap only; light vertical lines in the point-cloud panels mark the 2 m column
borders. The points are colored by camera RGB or, with --point-color height, by height
above ground. The column totals are not drawn; they are in the CSV. The litter-trap group is
marked as in fig_ecosense_scatter_groups_hdhp and fig_ecosense_timeseries_groups_hdhp:
tree symbol in every panel, group name in the block label.

Defaults: LT11 (deciduous, the highest peak HDHP-LAI of the 24 traps) and LT21 (canopy
class mixed, evergreen share 0.51: beech crowns in the east of its cylinder and a 43 m
conifer in the west), PointNet++ (exp16), and one flight per season of one year, in order,
summer 2025 to spring 2026,
so that both transitions are caught midway (spring 2025 has no flight between 2025-04-04,
still bare, and 2025-05-14, in full leaf):
    2025-08-07  summer, leaf-on.
    2025-11-04  autumn, leaf fall: a DHP campaign day; orange leaves left on the crowns,
                LT11 at 27 % of its summer HDHP-LAI and PointNet++ at 28 %. It is the next
                flight after 2025-10-14, whose crowns are only yellowing (HDHP-LAI 80 %,
                PointNet++ 90 %, so its transect looks like summer).
    2026-02-25  winter, leaf-off: one day after the DHP campaign of 2026-02-24.
    2026-04-17  spring, leaf-out: fresh crowns with stems still showing; LT11 at 55 % of
                its summer HDHP-LAI (interpolated between 2026-04-02 and 2026-04-28),
                PointNet++ at 54 %. 2026-04-09 is still almost bare, 2026-04-24 almost
                in full leaf.

Slab. Footprint row iy = 5 of the 11 x 11 sample lattice: y in [-1, 1) m about the
trap, and the 11 footprint squares [-11 + 2 ix, -9 + 2 ix) for ix = 0..10 along x
(validation/ecosense.py; x east and y north of the trap position, which the pipeline
computes in ecosense.cubes_crs, EPSG:25832; the LAS headers declare EPSG:32632, about
0.1 mm apart at the site). The slab is one footprint deep, so every drawn cell is one
2 m x 2 m x 2 m voxel.

Frame. Heights are those of the model input. Profile bin k of a footprint spans
[2k, 2k + 2) m above its ground reference g, the lowest DTM value of its 6 m x 6 m
context window (sample_ground_z_world). A return is drawn at Z - g of the footprint it
falls in, so a return and the voxel it lies in share one frame. Every return of the slab
is drawn, the near-ground returns that the model input's ground cut removes included.

Calibration. The paper's two-parameter calibration, HDHP-LAI ~ a V + b, fitted on
HDHP-LAI over all 24 traps and all flights (plot_ecosense_timeseries.calibration on
all/pairs/<key>_HDHP.csv, the calibration of fig:eco-timeseries), is defined for the
cylinder value V, the mean of the 109 column totals. Every voxel of a trap and flight is
scaled by f = (a V + b) / V, so the profile keeps its shape and the 109 calibrated
column totals average to the calibrated cylinder value (the LAI viewer's rule,
viewer/FORMAT.md). A Random Forest's profile forest is first
rescaled per column to its total forest (the view-cone stage's rule,
scripts/make_ecosense_cone_predictions.py).

Inputs
------
    data/validation/ecosense/cubes_littertraps_ext28/clipped_cubes_<date>/<LT>_cube.laz  (configs/ecosense.yaml)
    data/validation/ecosense/samples_..._gridcut1m_res1m/samples_index.csv
        g per footprint (sample_ground_z_world; the identity columns and g of this
        index are valid, its n_points are not)
    data/validation/ecosense/samples_..._gridcut1m_res1m/cubes_index.csv
        trap position (lt_easting, lt_northing)
    runs/ecosense_profiles/<key>/profiles_{deciduous,mixed_conifer}.npz
        per-footprint profile and total (scripts/run_ecosense_profile_inference.py)
    runs/summary/exp14_17/trap_groups/
        predictions_per_lt_date/<key>.csv   the paper's cylinder value, checked against
                                            the mean of the 109 footprint totals
        all/pairs/<key>_HDHP.csv            calibration, HDHP-LAI at the flight date
        reference/trap_groups.csv           litter-trap group

Outputs  runs/summary/exp14_17/trap_groups/paper/ (--outdir)
    fig_ecosense_transects_hdhp_<LT>_<LT>.{pdf,png}
    fig_ecosense_transects_hdhp_<LT>_<LT>.csv   one row per drawn column: total and
        the 25 bins (calibrated), the uncalibrated total, f, V, the calibrated cylinder
        value and HDHP-LAI, and of the column's returns their count, 99.5th height
        percentile and the share above 15 m with a green-dominant camera color

Run with the project env:
    python scripts/plot_ecosense_transects.py
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import plot_ecosense_timeseries as pet       # noqa: E402  (calibration, INK, rcParams)
import plot_ecosense_scatter_groups as psg   # noqa: E402  (draw_icon, ICON, GROUP_ROWS)
from make_table_trap_groups import METHOD    # noqa: E402  (model labels and kinds)

import matplotlib.pyplot as plt              # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.transforms import Bbox       # noqa: E402

ECO = REPO / "data" / "validation" / "ecosense"
ECO_CFG = REPO / "configs" / "ecosense.yaml"      # cubes_root, cube_filename_template
SAMPLES = ECO / "samples_ext26m_cont6m_pred2m_stride2m_height50m_dtmz_gridcut1m_res1m"
PROFILES = REPO / "runs" / "ecosense_profiles"
GROUPS_DIR = REPO / "runs" / "summary" / "exp14_17" / "trap_groups"
REF_COL = "HDHP_sub"


@lru_cache(maxsize=1)
def _eco_cfg() -> dict:
    from ml_lidar_lai.utils.config import load_config
    return load_config(str(ECO_CFG))

# Sample lattice of configs/ecosense.yaml: 11 x 11 footprints of 2 m tiling [-11, 11)
# about the trap, 25 height bins of 2 m, 109 footprints touching the 10.9 m disk.
N_FP, FP_M, DZ_M, NZ = 11, 2.0, 2.0, 25
HALF = N_FP * FP_M / 2
N_CYLINDER = 109
# Transect per trap: LT11 through the trap, west to east; LT21 east to west, 2 m south of
# the trap (row iy = 4, y in [-3, -1) m; the section of the LAI viewer), through the beech
# crowns in the east and the 43 m conifer in the west (crown centered near x -5.5, y -1.7 m;
# its stem is not in the field inventory, which maps no stem west of x -3 m here). East to
# west puts the conifer on the right and leaves the upper-left corner, where the group
# symbol sits, to the lower beech crowns.
DEFAULT_SLABS = ("LT11:we:5", "LT21:ew:4")
SID_RE = re.compile(r"^(LT\d{2})_(\d{4}-\d{2}-\d{2})__c(\d{3})_(\d{3})$")  # c<ix>_<iy>

# One hue from white at zero, so an empty voxel reads as empty: Greens starts off-white.
CMAP = LinearSegmentedColormap.from_list(
    "white_greens", ["#ffffff"] + [plt.get_cmap("Greens")(v) for v in np.linspace(0.15, 1, 7)])
NO_COLOR = (0.62, 0.62, 0.62)                # returns without camera color (rgb 0, 0, 0)
GRID_LINE = "#e4e4e4"
POINT_SIZE = 0.03                            # points^2, at the printed panel size
GREEN_ABOVE_M = 15.0                         # crown returns for the CSV's green share
TICK_FS = 7.0                                # tick labels
YMAX_PAD = 0.5                               # m between the highest return and the axis top
# The group symbol covers about the first 6.5 m and the top 6.6 m of a panel (its card is
# 0.24 in deep at ~27 m per inch); the axis top keeps ICON_CLEAR_M above every return
# under it, so the symbol hides no points.
ICON_U_MAX, ICON_CLEAR_M = -4.5, 7.0


# --------------------------------------------------------------------------- #
# data                                                                        #
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def samples_index() -> pd.DataFrame:
    return pd.read_csv(SAMPLES / "samples_index.csv",
                       usecols=["lt", "date", "ix", "iy", "sample_ground_z_world"],
                       dtype={"lt": str, "date": str}, float_precision="round_trip")


AXES = ("we", "ew", "sn", "ns")


@dataclass(frozen=True)
class Slab:
    """One line of the 11 x 11 footprint lattice, one footprint (2 m) deep, drawn from the
    first to the second compass point of ``axis`` ('we', 'ew': a row, footprints ix = 0..10
    at iy = index; 'sn', 'ns': a column, iy = 0..10 at ix = index). It is seen from the side
    that puts that direction left to right: 'we' from the south, 'ew' from the north, 'sn'
    from the east, 'ns' from the west."""
    axis: str
    index: int

    @property
    def along(self) -> int:
        """Position of the lattice coordinate along the transect in (ix, iy)."""
        return 0 if self.axis in ("we", "ew") else 1

    @property
    def sign(self) -> int:
        """+1 when the transect runs toward growing x or y (east, north), -1 otherwise."""
        return 1 if self.axis in ("we", "sn") else -1

    @property
    def band(self) -> tuple[float, float]:
        """Extent across the transect, m from the trap."""
        a = -HALF + FP_M * self.index
        return a, a + FP_M

    def __str__(self) -> str:
        lo, hi = self.band
        what = ("row iy", "y") if self.along == 0 else ("column ix", "x")
        return f"{self.axis} {what[0]} = {self.index} ({what[1]} in [{lo:g}, {hi:g}) m)"


def parse_slab(spec: str) -> tuple[str, Slab]:
    """'LT22:ns:6' -> ('LT22', Slab('ns', 6))."""
    lt, axis, index = spec.split(":")
    if axis not in AXES or not 0 <= int(index) < N_FP:
        raise ValueError(f"bad slab {spec!r}: expected LT:{'|'.join(AXES)}:0..{N_FP - 1}")
    return lt, Slab(axis, int(index))


def footprint_ground(lt: str, date: str, slab: Slab) -> np.ndarray:
    """g of the slab's 11 footprints in transect order, world Z."""
    along, across = ("ix", "iy") if slab.along == 0 else ("iy", "ix")
    s = samples_index()
    s = s[(s["lt"] == lt) & (s["date"] == date) & (s[across] == slab.index)].sort_values(along)
    if s[along].tolist() != list(range(N_FP)):
        raise ValueError(f"{lt} {date}: {slab} is not complete in the index")
    return s["sample_ground_z_world"].to_numpy(np.float64)[::slab.sign]


def trap_origin(lt: str) -> tuple[float, float]:
    c = pd.read_csv(SAMPLES / "cubes_index.csv", usecols=["lt", "lt_easting", "lt_northing"],
                    dtype={"lt": str}, float_precision="round_trip")
    c = c[c["lt"] == lt].drop_duplicates()
    if len(c) != 1:
        raise ValueError(f"{lt}: {len(c)} distinct trap positions in the cubes index")
    return float(c["lt_easting"].iloc[0]), float(c["lt_northing"].iloc[0])


def slab_points(lt: str, date: str, slab: Slab, g: np.ndarray) -> dict:
    """Returns of the slab: u (m along the transect from the trap), height above their
    footprint's g, rgb in [0, 1], and depth (distance from the viewer, larger = farther)."""
    import laspy
    from ml_lidar_lai.validation.ecosense import cube_path
    las = laspy.read(str(cube_path(_eco_cfg(), lt, date)))
    E, N = trap_origin(lt)
    x = las.x.scaled_array() - E
    y = las.y.scaled_array() - N
    # u runs along the transect, v across it. Depth grows away from the viewer, who stands
    # on the side that puts the transect left to right: 'we' sees north as far, 'ew' south,
    # 'sn' west, 'ns' east.
    a, v = (x, y) if slab.along == 0 else (y, x)
    u = slab.sign * a
    depth = (slab.sign if slab.along == 0 else -slab.sign) * v
    lo, hi = slab.band
    m = (v >= lo) & (v < hi) & (u >= -HALF) & (u < HALF)
    u, depth, Z = u[m], depth[m], las.z.scaled_array()[m]
    h = Z - g[np.floor((u + HALF) / FP_M).astype(int)]
    # The model input keeps [0, 50] m above g; nothing of the slab is expected outside.
    keep = (h >= 0.0) & (h <= NZ * DZ_M)
    rgb = np.column_stack([np.asarray(las.red)[m], np.asarray(las.green)[m],
                           np.asarray(las.blue)[m]]) >> 8   # 8-bit color stored as v << 8
    rgb = rgb.astype(np.float64) / 255.0
    rgb[(rgb == 0).all(axis=1)] = NO_COLOR
    return {"u": u[keep], "h": h[keep], "rgb": rgb[keep], "depth": depth[keep],
            "n": int(m.sum()), "n_outside": int((~keep).sum())}


def model_slab(key: str, lt: str, date: str, group: str, slab: Slab) -> dict:
    """Uncalibrated profile [11, 25] and total [11] of the slab's footprints, and the
    cylinder value V, the mean of the 109 footprint totals."""
    with np.load(PROFILES / key / f"profiles_{group}.npz", allow_pickle=False) as z:
        m = (z["lt"] == lt) & (z["date"] == date)
        sid = z["sample_id"][m].astype(str)
        total = z["pred_total"][m].astype(np.float64)
        prof = z["profile"][m].astype(np.float64)
    if len(sid) != N_CYLINDER:
        raise ValueError(f"{key} {lt} {date}: {len(sid)} footprints, expected {N_CYLINDER}")
    ij = np.array([[int(SID_RE.match(s).group(3)), int(SID_RE.match(s).group(4))]
                   for s in sid])
    if METHOD[key].kind == "rf":
        psum = prof.sum(axis=1)
        prof = prof * np.divide(total, psum, out=np.zeros_like(total), where=psum > 0)[:, None]
    else:
        dev = float(np.abs(prof.sum(axis=1) - total).max())
        if dev > 1e-3:
            raise ValueError(f"{key} {lt} {date}: profile sum differs from total by {dev:g}")
    along, across = slab.along, 1 - slab.along
    sel = np.flatnonzero(ij[:, across] == slab.index)
    sel = sel[np.argsort(ij[sel, along])]
    if ij[sel, along].tolist() != list(range(N_FP)):
        raise ValueError(f"{key} {lt} {date}: {slab} is not complete")
    sel = sel[::slab.sign]                                     # transect order
    return {"profile": prof[sel], "total": total[sel], "V": float(total.mean()),
            "ij": ij[sel]}


def paper_cylinder_value(key: str, lt: str, date: str) -> float:
    d = pd.read_csv(GROUPS_DIR / "predictions_per_lt_date" / f"{key}.csv",
                    dtype={"lt": str, "date": str})
    v = d.loc[(d["lt"] == lt) & (d["date"] == date), "model_LAI"]
    if len(v) != 1:
        raise ValueError(f"{key} {lt} {date}: {len(v)} cylinder values")
    return float(v.iloc[0])


# --------------------------------------------------------------------------- #
# figure                                                                      #
# --------------------------------------------------------------------------- #
BORDERS = np.arange(-HALF, HALF + 1e-9, FP_M)     # the 12 column borders, -11..11 m
X_TICKS = (-10, 0, 10)
# Layout in inches, at the size the figure is printed. Every panel keeps a 1:1 data aspect
# (1 m across = 1 m up) and is as large as fits PAGE_W_IN x PAGE_H_IN: the text width, and
# the height a one-page float leaves beside its caption (247 mm of text height less a
# five-line 11 pt caption of about 81 pt, and 4 pt in reserve). With few flights the figure
# is narrower than the text width; the script prints the \includegraphics width to use.
PAGE_W_IN, PAGE_H_IN = 6.3, 8.54
# BOTTOM_IN holds the distance labels of the last row and, centered below them, the axis
# title and the horizontal color scale (CBAR_FRAC of the width of the columns).
LEFT_IN, RIGHT_IN, TOP_IN, BOTTOM_IN = 0.60, 0.08, 0.36, 0.76
CBAR_H_IN, CBAR_FRAC = 0.07, 0.5
# WGAP_IN: wide enough that the "10" and "-10" labels of neighboring panels stay apart.
WGAP_IN, HGAP_IN, BLOCK_GAP_IN = 0.17, 0.06, 0.27
RGB_GAMMA = 0.6          # --point-color rgb_bright: rgb ** gamma lifts the dark canopy tones
ICON_PANEL_IN = 2.0      # psg.draw_icon is laid out in axes fractions of a ~2 in panel
# Height ramp for --point-color height: dark at the ground, light at the crown top, kept
# clear of the greens of the LAI scale.
HEIGHT_CMAP = LinearSegmentedColormap.from_list(
    "height", [plt.get_cmap("plasma")(v) for v in np.linspace(0.0, 0.85, 8)])


def _frame(ax, ymax: float, distance_axis: bool) -> None:
    """distance_axis: label -10, 0, 10 m (transect row); False: no distance axis."""
    ax.set_xlim(-HALF, HALF)
    ax.set_ylim(0.0, ymax)
    ax.set_aspect("equal")
    ax.set_xticks(X_TICKS if distance_axis else [])
    ax.set_yticks(np.arange(0, ymax + 1e-9, 10))
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2.5, labelsize=TICK_FS)


def draw_points(ax, p: dict, ymax: float, color_by: str) -> None:
    for xb in BORDERS:                       # the 2 m column borders of the transect
        ax.axvline(xb, color=GRID_LINE, lw=0.4, zorder=0)
    o = np.argsort(-p["depth"])              # farthest first: the near returns on top
    if color_by == "height":
        c = HEIGHT_CMAP(np.clip(p["h"][o] / ymax, 0, 1))
    else:
        c = p["rgb"][o] ** (RGB_GAMMA if color_by == "rgb_bright" else 1.0)
    ax.scatter(p["u"][o], p["h"][o], c=c, s=POINT_SIZE, lw=0, marker="o", rasterized=True,
               zorder=2)
    _frame(ax, ymax, distance_axis=False)


def draw_transect(ax, prof: np.ndarray, norm: Normalize, ymax: float):
    z_edges = np.arange(0.0, NZ * DZ_M + 1e-9, DZ_M)
    mesh = ax.pcolormesh(BORDERS, z_edges, prof.T, cmap=CMAP, norm=norm,
                         edgecolors="white", linewidth=0.35, zorder=2)
    _frame(ax, ymax, distance_axis=True)
    return mesh


def group_icon(fig, ax, kinds: list[str]):
    """psg.draw_icon in the upper-left corner of ``ax`` at the size it has in a square
    ICON_PANEL_IN panel: the icon is laid out in axes fractions, so drawn into a narrow
    panel it would be squeezed. It goes into an invisible square axes whose upper-left
    corner is the panel's; that axes is returned, since it reaches past the panel and must
    stay out of the saved bounding box (content_bbox)."""
    fw, fh = fig.get_size_inches()
    pos = ax.get_position()
    inset = fig.add_axes([pos.x0, pos.y1 - ICON_PANEL_IN / fh, ICON_PANEL_IN / fw,
                          ICON_PANEL_IN / fh], zorder=ax.get_zorder() + 1)
    inset.set_axis_off()
    psg.draw_icon(inset, kinds)
    return inset


def content_bbox(fig, skip: list) -> Bbox:
    """Bounding box (in) of every axes but ``skip`` and of the figure texts, padded.
    bbox_inches='tight' would take in the whole of every visible axes, icon insets too."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = [a.get_tightbbox(r) for a in fig.axes if a not in skip]
    boxes += [t.get_window_extent(r) for t in fig.texts]
    return Bbox.union(boxes).transformed(fig.dpi_scale_trans.inverted()).padded(0.04)


def panel_size(n_cols: int, ymaxes: list[float]) -> tuple[float, float, float]:
    """Panel width and figure width and height (in). Every panel keeps the 1:1 data aspect
    and one width; the panels of a trap are as tall as its own height axis (ymaxes, one per
    trap), so a low canopy does not cost the page height that a tall one needs."""
    aspect = sum(ymaxes) / (2 * HALF)                  # summed over the traps' row pairs
    n_traps = len(ymaxes)
    fixed_w = LEFT_IN + RIGHT_IN + (n_cols - 1) * WGAP_IN
    fixed_h = TOP_IN + BOTTOM_IN + n_traps * HGAP_IN + (n_traps - 1) * BLOCK_GAP_IN
    w = min((PAGE_W_IN - fixed_w) / n_cols, (PAGE_H_IN - fixed_h) / (2 * aspect))
    return w, fixed_w + n_cols * w, fixed_h + 2 * aspect * w


def figure(panels: dict, traps: list[str], dates: list[str], date_labels: list[str],
           groups_of: dict, slabs: dict, ymaxes: dict, vmax: float, color_by: str,
           out: Path) -> None:
    group_name = dict(psg.GROUP_ROWS)
    w, fig_w, fig_h = panel_size(len(dates), [ymaxes[lt] for lt in traps])
    fig = plt.figure(figsize=(fig_w, fig_h))

    def axes_at(x_in: float, y_in: float, h_in: float):
        return fig.add_axes([x_in / fig_w, y_in / fig_h, w / fig_w, h_in / fig_h])

    norm = Normalize(0.0, vmax)
    insets = []
    y_top = fig_h - TOP_IN                       # top edge of the next block (in)
    for b, lt in enumerate(traps):
        ymax = ymaxes[lt]
        h = w * ymax / (2 * HALF)
        y_pc = y_top - h
        y_tr = y_pc - HGAP_IN - h
        y_top = y_tr - BLOCK_GAP_IN
        axes_pc, axes_tr = [], []
        for j, date in enumerate(dates):
            x = LEFT_IN + j * (w + WGAP_IN)
            ax_pc, ax_tr = axes_at(x, y_pc, h), axes_at(x, y_tr, h)
            p = panels[(lt, date)]
            draw_points(ax_pc, p["points"], ymax, color_by)
            mesh = draw_transect(ax_tr, p["profile_cal"], norm, ymax)
            for ax in (ax_pc, ax_tr):
                insets.append(group_icon(fig, ax, psg.ICON[groups_of[lt]]))
            if j > 0:                                # the height axis is shared: label it once
                ax_pc.tick_params(labelleft=False)
                ax_tr.tick_params(labelleft=False)
            if b == 0:
                ax_pc.set_title(f"{date_labels[j]}\n{date}", fontsize=9, color=pet.INK,
                                pad=5, linespacing=1.15)
            axes_pc.append(ax_pc)
            axes_tr.append(ax_tr)
        # One two-line label per trap, centered on its two rows: the group and trap above the
        # height-axis title, as in the y labels of fig_ecosense_timeseries_groups_hdhp.
        top, bot = axes_pc[0].get_position(), axes_tr[0].get_position()
        yc = (top.y1 + bot.y0) / 2
        fig.text((LEFT_IN - 0.36) / fig_w, yc,
                 f"{group_name[groups_of[lt]]}: {lt}\nheight (m)", rotation=90,
                 ha="center", va="center", fontsize=9, linespacing=1.25, color=pet.INK)
    # Bottom band, below the distance labels of the last row and centered under all columns:
    # the axis title, and below it one horizontal color scale. The direction of each trap's
    # transect is given in the caption.
    first, last = axes_tr[0].get_position(), axes_tr[-1].get_position()
    xc, span = (first.x0 + last.x1) / 2, last.x1 - first.x0
    fig.text(xc, (BOTTOM_IN - 0.20) / fig_h, "distance from the reference position (m)",
             ha="center", va="top", fontsize=8.5, color=pet.INK)
    y_bar = BOTTOM_IN - 0.46                                   # bottom edge of the bar (in)
    cax = fig.add_axes([xc - CBAR_FRAC * span / 2, y_bar / fig_h, CBAR_FRAC * span,
                        CBAR_H_IN / fig_h])
    cb = fig.colorbar(mesh, cax=cax, orientation="horizontal")
    # One line; the model and its calibration state are named in the caption.
    cb.set_label("partial LAI per height bin", fontsize=7.5, color=pet.INK, labelpad=2)
    cb.set_ticks(np.arange(0, vmax + 1e-9, 1))
    cb.ax.tick_params(labelsize=TICK_FS, length=2.5, pad=1.5)
    cb.outline.set_linewidth(0.6)
    box = content_bbox(fig, skip=insets)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300,   # dpi: raster of the point clouds
                    bbox_inches=box)
    plt.close(fig)
    print(f"  panels {w:.2f} in wide at 1:1, saved {box.width:.2f} x {box.height:.2f} in: "
          f"include at width={box.width / PAGE_W_IN:.2f}\\linewidth to print at this size")
    print(f"wrote {out}.{{pdf,png}}")


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traps", nargs="+", default=["LT11", "LT21"])
    ap.add_argument("--dates", nargs="+",
                    default=["2025-08-07", "2025-11-04", "2026-02-25", "2026-04-17"],
                    help="the flights, one per column")
    ap.add_argument("--date-labels", nargs="+",
                    default=["Summer", "Autumn", "Winter", "Spring"],
                    help="column titles, one per flight (the date is added below)")
    ap.add_argument("--point-color", choices=["rgb", "rgb_bright", "height"],
                    default="rgb_bright",
                    help="color of the returns: camera RGB, camera RGB lifted by a gamma of "
                         f"{RGB_GAMMA:g}, or height above ground")
    ap.add_argument("--model", default="exp16", help="method key of the transects")
    ap.add_argument("--slab", nargs="+", default=list(DEFAULT_SLABS),
                    help="per trap LT:we|ew:iy (a row, west to east or east to west) or "
                         "LT:sn|ns:ix (a column, south to north or north to south) of the "
                         "11 x 11 lattice; 5 passes through the trap")
    ap.add_argument("--ymax", type=float, default=None,
                    help="top of the height axis (m) for every trap; default per trap, its "
                         "highest return rounded up to a full height bin")
    ap.add_argument("--vmax", type=float, default=None,
                    help="top of the color scale; default the largest drawn voxel, rounded up")
    ap.add_argument("--groups-dir", default=str(GROUPS_DIR),
                    help="output of scripts/make_table_trap_groups.py to read")
    ap.add_argument("--outdir", default=None, help="default: <groups-dir>/paper")
    args = ap.parse_args()
    if len(args.date_labels) != len(args.dates):
        ap.error("--date-labels needs one title per flight of --dates")
    slabs = dict(parse_slab(s) for s in args.slab)
    missing = [lt for lt in args.traps if lt not in slabs]
    if missing:
        ap.error(f"--slab has no transect for {', '.join(missing)}")
    groups_dir = Path(args.groups_dir)
    outdir = Path(args.outdir) if args.outdir else groups_dir / "paper"
    outdir.mkdir(parents=True, exist_ok=True)
    key, label = args.model, METHOD[args.model].label

    pairs = pd.read_csv(groups_dir / "all" / "pairs" / f"{key}_HDHP.csv",
                        dtype={"lt": str, "date": str})
    a, b = pet.calibration({key: pairs}, REF_COL)[key]
    print(f"  {label}: calibration over all 24 traps HDHP-LAI = {a:.4f} V {b:+.4f} "
          f"(n = {int(pairs[[REF_COL, 'model_LAI']].dropna().shape[0])})")
    canopy = pd.read_csv(groups_dir / "reference" / "trap_groups.csv").set_index("lt")
    groups_of = {lt: str(canopy.loc[lt, "group"]) for lt in args.traps}

    panels, rows = {}, []
    for lt in args.traps:
        slab = slabs[lt]
        print(f"  {lt}: {slab}")
        for date in args.dates:
            g = footprint_ground(lt, date, slab)
            ms = model_slab(key, lt, date, groups_of[lt], slab)
            V = ms["V"]
            v_paper = paper_cylinder_value(key, lt, date)
            if abs(v_paper - V) > 1e-3:
                raise ValueError(f"{key} {lt} {date}: cylinder value {v_paper} != mean of "
                                 f"the footprint totals {V}")
            hd = pairs.loc[(pairs["lt"] == lt) & (pairs["date"] == date), REF_COL]
            hdhp = float(hd.iloc[0]) if len(hd) == 1 else math.nan
            V_cal = a * V + b
            f = V_cal / V if V > 0 and V_cal > 0 else 0.0
            prof_cal, tot_cal = ms["profile"] * f, ms["total"] * f
            pts = slab_points(lt, date, slab, g)
            print(f"  {lt} {date}: V = {V:.3f}, calibrated {V_cal:.3f} (f = {f:.4f}), "
                  f"HDHP-LAI {hdhp:.3f}; slab returns {pts['n']:,} "
                  f"({pts['n_outside']} outside [0, 50] m), highest {pts['h'].max():.1f} m")
            panels[(lt, date)] = {"points": pts, "profile_cal": prof_cal}
            # Per column, the returns the text describes: their count, the crown top
            # (99.5th height percentile) and the share above GREEN_ABOVE_M whose camera
            # color is green-dominant (G > R and G > B), the leaf-off mark of evergreen crowns.
            col = np.floor((pts["u"] + HALF) / FP_M).astype(int)
            rgb = pts["rgb"]
            green = (rgb[:, 1] > rgb[:, 0]) & (rgb[:, 1] > rgb[:, 2])
            for k, (ix, iy) in enumerate(ms["ij"]):
                c = col == k
                up = c & (pts["h"] > GREEN_ABOVE_M)
                rows.append({"lt": lt, "group": groups_of[lt], "date": date, "model": key,
                             "slab_axis": slab.axis, "slab_index": slab.index,
                             "ix": int(ix), "iy": int(iy),
                             "along_m": -HALF + FP_M * (k + 0.5),
                             "ground_z_world": g[k],
                             "column_total_uncal": ms["total"][k],
                             "column_total_cal": tot_cal[k],
                             "f": f, "cylinder_uncal": V, "cylinder_cal": V_cal,
                             "cal_slope": a, "cal_intercept": b, "HDHP_LAI": hdhp,
                             "n_returns": int(c.sum()),
                             "height_p995_m": float(np.percentile(pts["h"][c], 99.5)),
                             f"green_share_above_{GREEN_ABOVE_M:g}m":
                                 float(green[up].mean()) if up.any() else math.nan,
                             **{f"bin{z:02d}_cal": prof_cal[k, z] for z in range(NZ)}})

    # Height axis per trap: --ymax for all, or the trap's highest return rounded up to the
    # next full height bin (at least YMAX_PAD above it, and ICON_CLEAR_M above the returns
    # under the group symbol). No return may lie above it.
    ymaxes = {}
    for lt in args.traps:
        pts_all = [panels[(lt, d)]["points"] for d in args.dates]
        top = max(p["h"].max() for p in pts_all)
        top_left = max(p["h"][p["u"] < ICON_U_MAX].max(initial=0.0) for p in pts_all)
        need = max(top + YMAX_PAD, top_left + ICON_CLEAR_M)
        ymaxes[lt] = (args.ymax if args.ymax is not None
                      else DZ_M * math.ceil(need / DZ_M))
        if top > ymaxes[lt]:
            raise ValueError(f"{lt}: a return at {top:.1f} m lies above --ymax {ymaxes[lt]:g}")
        hidden = max(panels[(lt, d)]["profile_cal"][:, int(round(ymaxes[lt] / DZ_M)):]
                     .sum(axis=1).max() for d in args.dates)
        print(f"  {lt}: height axis 0 to {ymaxes[lt]:g} m (highest return {top:.1f} m, "
              f"{top_left:.1f} m under the group symbol); column LAI above it <= {hidden:.4f}")

    vmax_data = max(p["profile_cal"].max() for p in panels.values())
    vmax = args.vmax if args.vmax is not None else math.ceil(vmax_data)
    if vmax_data > vmax:
        raise ValueError(f"a voxel of {vmax_data:.2f} LAI lies above --vmax {vmax:g}")
    print(f"  largest voxel {vmax_data:.3f}, color scale 0 to {vmax:g}")
    name = f"fig_ecosense_transects_hdhp_{'_'.join(args.traps)}"
    pd.DataFrame(rows).to_csv(outdir / f"{name}.csv", index=False, float_format="%.6g")
    print(f"wrote {outdir / name}.csv")
    figure(panels, args.traps, args.dates, args.date_labels, groups_of, slabs, ymaxes,
           vmax, args.point_color, outdir / name)


if __name__ == "__main__":
    main()
