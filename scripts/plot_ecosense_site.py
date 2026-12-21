#!/usr/bin/env python
"""Figure: the ECOSENSE site, its UAV LiDAR extent, the reference positions and the two field instruments.

Panels
------
(a) Location of the ECOSENSE forest in Europe. Natural Earth 1:50m country
    polygons with Germany shaded and Baden-Wuerttemberg (Natural Earth 1:10m
    admin-1) shaded darker, in ETRS89-LAEA Europe (EPSG:3035).
(b) The site on the LGL-BW DOP20 aerial orthophoto (20 cm, read from the
    state's open WMS; lightened with a gamma tone curve and faded outside the
    extent, so the caption's source note says "modified", as dl-de/by-2-0
    requires) in ETRS89 / UTM 32N (EPSG:25832): the extent of the UAV
    LiDAR point cloud of one date (both flights merged; default 2024-09-20, the
    date of the covered-area statistics in Methods) and the 24 reference
    positions, each drawn as its canopy cylinder (eval.buffer_radius_m, 10.9 m)
    at true scale and colored by canopy group (deciduous / mixed/coniferous,
    the colors of the paper's group figures). pyproj transforms the extent from
    the CRS of the LAS headers (EPSG:32632, WGS 84 / UTM 32N) and the positions
    from their lon/lat into the map frame.
(c) Photograph of the litter trap at one position (default LT64).
(d) The hemispherical photograph (DHP) taken over that trap on the LiDAR date.

Extent definition
-----------------
The extent is the set of 1 m cells holding at least one return, on the grid of
scripts/make_table_ecosense_acquisition.py (same origin, same cell), so its
area is the covered area quoted in Methods (17.18 ha for 2024-09-20). For
drawing, the cell mask is closed, hole-filled and opened with a disk of
--smooth-m radius, and its outer boundary is simplified (Douglas-Peucker,
--simplify-m). The numbers file reports the drawn outline's area beside the
raw one.

Inputs
------
    configs/ecosense.yaml          ecosense.coordinates_csv (WGS84 lon/lat of the
                                   24 positions), eval.buffer_radius_m
    runs/summary/exp21_23/trap_groups/reference/trap_groups.csv
                                   canopy group per position (deciduous / mixed_conifer)
    <laz-dir>/*.laz | *.las        the flights of one date (default: the
                                   make_table_ecosense_acquisition.py date dir)
    <dhp-root>/<YYYYMMDD>/<LT>_<YYYYMMDD>.JPG
                                   the DHP of the position on the date
    --trap-photo                   photograph of the litter trap
    Natural Earth GeoJSON (v5.1.2) and the DOP20 WMS, downloaded once into cache/

Outputs  (<outdir>/, default runs/summary/ecosense_site/)
-------------------------------------------------------
    fig_ecosense_site.pdf / .png
    fig_ecosense_site_numbers.json  areas, positions (EPSG:25832), groups, the
                                    WMS request, DHP circle, photo crop
    coverage_<date>.npz             1 m return-count raster of the date (cache;
                                    --rebuild-coverage recomputes it)
    cache/                          Natural Earth features and the orthophoto

Reads the point clouds, photographs and the WMS only; writes nothing next to them.

Run with the project env:
    python scripts/plot_ecosense_site.py
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import contourpy
import laspy
import numpy as np
import pandas as pd
import pyproj
import yaml
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_table_ecosense_acquisition as ACQ  # noqa: E402  (DEFAULT_DATE_DIR: the covered-area date)
import plot_grove_meshes as G                  # noqa: E402  (FIG_W, IMG_DPI, INK, MUTED, font sizes)
from ml_lidar_lai.utils import upstream as U  # noqa: E402

import matplotlib                              # noqa: E402
matplotlib.use("Agg")
import matplotlib.patheffects as pe            # noqa: E402
import matplotlib.pyplot as plt                # noqa: E402
from matplotlib.lines import Line2D            # noqa: E402
from matplotlib.patches import Circle, PathPatch, Rectangle  # noqa: E402
from matplotlib.path import Path as MPath      # noqa: E402

OUTDIR = REPO / "runs" / "summary" / "ecosense_site"
CONFIG = REPO / "configs" / "ecosense.yaml"
GROUPS_CSV = REPO / "runs" / "summary" / "exp21_23" / "trap_groups" / "reference" / "trap_groups.csv"
ACQ_STATS = REPO / "runs" / "summary" / "ecosense_acquisition"
DHP_ROOT = U.get("ecosense_dhp")              # the hemispherical photos (upstream location ecosense_dhp)

CRS_LONLAT, CRS_MAP, CRS_EUROPE = "EPSG:4326", "EPSG:25832", "EPSG:3035"

WMS_URL = "https://owsproxy.lgl-bw.de/owsproxy/ows/WMS_LGL-BW_ATKIS_DOP_20_C"
WMS_LAYER = "IMAGES_DOP_20_RGB"
DOP_LICENSE = "Datenlizenz Deutschland - Namensnennung - Version 2.0 (dl-de/by-2-0)"
# dl-de/by-2-0 asks for the provider with the year of retrieval, the license with a link to its
# text, the dataset, and a note when the data were changed (here: resampled, tone curve, faded
# outside the LiDAR extent). The caption carries the same note.
DOP_ATTRIBUTION = ("Orthophoto (DOP20, modified): LGL-BW ({year}), dl-de/by-2-0 "
                   "(www.govdata.de/dl-de/by-2-0), www.lgl-bw.de")

NE_BASE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson"
NE_COUNTRIES = f"{NE_BASE}/ne_50m_admin_0_countries.geojson"
NE_ADMIN1 = f"{NE_BASE}/ne_10m_admin_1_states_provinces.geojson"

# Canopy-group colors of the paper's group figures (plot_ecosense_scatter_grid.GROUP_COLOR,
# plot_gap_fraction_factor.STYLE).
GROUP_COLOR = {"deciduous": "#2a78d6", "mixed_conifer": "#eb6834"}
GROUP_LABEL = {"deciduous": "Deciduous", "mixed_conifer": "Mixed/coniferous"}

# Layout (inches): a 2 x 2 grid on the 16 cm text block. PAD keeps the outer frame lines
# whole inside the page box.
GAP_X, GAP_Y, TITLE_H = 0.16, 0.20, 0.22
FRAME, FRAME_LW = "#cfcfcf", 0.5
PAD = FRAME_LW / 2 / 72
CELL = (G.FIG_W - GAP_X - 2 * PAD) / 2

# (a) Europe
SEA, LAND, DE_FILL, BW_FILL, BORDER = "#ffffff", "#e2e2e2", "#c3c3c3", "#8d8d8d", "#ffffff"
# ETRS89-LAEA window of (a): center (m) and width (m); the height follows the panel.
EUROPE_CENTRE = (4.28e6, 3.02e6)
EUROPE_WIDTH = 1.8e6

# (b) site map
ORTHO_GAMMA = 0.75           # tone curve of the orthophoto: the closed canopy prints near-black
OUTSIDE_FADE = 0.58          # blend of the area outside the LiDAR extent towards white
SCALEBAR_M = 100.0           # drawn as two 50 m segments, the nominal spacing of the positions
FS_SMALL = G.FS_MARK         # position IDs, legend, scale bar, place names


# --------------------------------------------------------------------------- inputs
def positions(cfg: dict) -> pd.DataFrame:
    """The reference positions in EPSG:25832 with their canopy group."""
    e = cfg["ecosense"]
    df = pd.read_csv(e["coordinates_csv"])
    df = df.rename(columns={e["coordinates_csv_name_col"]: "lt",
                            e["coordinates_csv_lon_col"]: "lon",
                            e["coordinates_csv_lat_col"]: "lat"})[["lt", "lon", "lat"]]
    tr = pyproj.Transformer.from_crs(e["coordinates_csv_crs"], CRS_MAP, always_xy=True)
    df["x"], df["y"] = tr.transform(df["lon"].to_numpy(), df["lat"].to_numpy())
    groups = pd.read_csv(GROUPS_CSV)[["lt", "group"]]
    df = df.merge(groups, on="lt", how="left", validate="one_to_one")
    if df["group"].isna().any():
        raise SystemExit(f"positions without a canopy group: {df.loc[df['group'].isna(), 'lt'].tolist()}")
    return df.sort_values("lt").reset_index(drop=True)


def coverage(laz_dir: Path, cell: float, cache: Path, rebuild: bool) -> dict:
    """Return-count raster of one date on the grid of make_table_ecosense_acquisition.py."""
    if cache.exists() and not rebuild:
        z = np.load(cache, allow_pickle=False)
        return {k: z[k] for k in z.files}
    files = sorted(list(laz_dir.glob("*.laz")) + list(laz_dir.glob("*.las")))
    if not files:
        raise SystemExit(f"no .laz/.las files in {laz_dir}")
    mins, maxs, crs = [], [], set()
    for f in files:
        with laspy.open(f) as r:
            mins.append(r.header.mins[:2]); maxs.append(r.header.maxs[:2])
            c = r.header.parse_crs()
            crs.add(f"EPSG:{c.to_epsg()}" if c is not None else "")
    if len(crs) != 1 or "" in crs:
        raise SystemExit(f"flights carry different or no CRS: {crs}")
    x0, y0 = np.min(mins, axis=0)
    x1, y1 = np.max(maxs, axis=0)
    nx = int(np.ceil((x1 - x0) / cell)) + 1
    ny = int(np.ceil((y1 - y0) / cell)) + 1
    count = np.zeros(nx * ny, np.int64)
    for f in files:
        with laspy.open(f) as r:
            for pts in r.chunk_iterator(20_000_000):
                ix = ((np.asarray(pts.x) - x0) / cell).astype(np.int64)
                iy = ((np.asarray(pts.y) - y0) / cell).astype(np.int64)
                count += np.bincount(iy * nx + ix, minlength=nx * ny)
        print(f"  [coverage] {f.name}: done")
    out = {"count": count.reshape(ny, nx).astype(np.uint32), "x0": np.float64(x0),
           "y0": np.float64(y0), "cell": np.float64(cell), "crs": np.str_(crs.pop()),
           "files": np.array([f.name for f in files]), "laz_dir": np.str_(str(laz_dir))}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    return out


def _disk(r: int) -> np.ndarray:
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def _douglas_peucker(p: np.ndarray, tol: float) -> np.ndarray:
    keep = np.zeros(len(p), bool)
    keep[[0, -1]] = True
    stack = [(0, len(p) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        sx, sy = p[j] - p[i]
        q = p[i + 1:j] - p[i]
        length = np.hypot(sx, sy)
        d = np.abs(sx * q[:, 1] - sy * q[:, 0]) / length if length > 0 else np.hypot(q[:, 0], q[:, 1])
        k = int(np.argmax(d))
        if d[k] > tol:
            keep[i + 1 + k] = True
            stack += [(i, i + 1 + k), (i + 1 + k, j)]
    return p[keep]


def _shoelace(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def extent_outline(cov: dict, smooth_m: float, simplify_m: float) -> tuple[np.ndarray, dict]:
    """Outer boundary of the covered cells, in EPSG:25832, plus the raw and drawn areas."""
    occ = cov["count"] > 0
    cell = float(cov["cell"])
    r = max(1, int(round(smooth_m / cell)))
    m = np.pad(occ, r + 2)
    m = ndimage.binary_closing(m, structure=_disk(r))
    m = ndimage.binary_fill_holes(m)
    m = ndimage.binary_opening(m, structure=_disk(r))
    lab, n = ndimage.label(m)
    if n == 0:
        raise SystemExit("coverage raster is empty")
    m = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    ny, nx = m.shape
    off = r + 2
    xs = float(cov["x0"]) + (np.arange(nx) - off + 0.5) * cell
    ys = float(cov["y0"]) + (np.arange(ny) - off + 0.5) * cell
    lines = contourpy.contour_generator(xs, ys, m.astype(float)).lines(0.5)
    ring = max(lines, key=len)
    ring = _douglas_peucker(ring[:-1] if np.allclose(ring[0], ring[-1]) else ring, simplify_m)
    tr = pyproj.Transformer.from_crs(str(cov["crs"]), CRS_MAP, always_xy=True)
    ring = np.column_stack(tr.transform(ring[:, 0], ring[:, 1]))
    areas = {"covered_area_ha_raw": float(occ.sum()) * cell * cell / 1e4,
             "outline_area_ha": _shoelace(ring) / 1e4,
             "smooth_m": smooth_m, "simplify_m": simplify_m, "n_vertices": int(len(ring))}
    return ring, areas


def _download(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"  [download] {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "ml_lidar_lai figure script"})
        with urllib.request.urlopen(req, timeout=300) as r:
            data = r.read()
        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(dest)
    return dest


def natural_earth(cache: Path) -> tuple[list, dict, dict]:
    """Country features (1:50m), and the features of Germany and Baden-Wuerttemberg."""
    countries = json.loads(_download(NE_COUNTRIES, cache / "ne_50m_admin_0_countries.geojson").read_text())
    feats = countries["features"]
    germany = next(f for f in feats if f["properties"].get("ADM0_A3") == "DEU")
    bw_file = cache / "ne_10m_admin_1_DE-BW.geojson"
    if not bw_file.exists():
        tmp = _download(NE_ADMIN1, cache / "ne_10m_admin_1_states_provinces.geojson")
        admin1 = json.loads(tmp.read_text())
        bw = next(f for f in admin1["features"] if f["properties"].get("iso_3166_2") == "DE-BW")
        bw_file.write_text(json.dumps(bw))
        tmp.unlink()        # 40 MB; only the one state is kept
    return feats, germany, json.loads(bw_file.read_text())


def orthophoto(window: tuple, res: float, cache: Path) -> tuple[np.ndarray, dict]:
    """DOP20 RGB of the window (EPSG:25832) from the LGL-BW WMS, cached as PNG + JSON."""
    x0, y0, x1, y1 = window
    w, h = int(round((x1 - x0) / res)), int(round((y1 - y0) / res))
    stem = cache / f"dop20_{x0:.0f}_{y0:.0f}_{x1:.0f}_{y1:.0f}_{res * 100:.0f}cm"
    png, meta_file = stem.with_suffix(".png"), stem.with_suffix(".json")
    if not png.exists():
        q = {"SERVICE": "WMS", "VERSION": "1.3.0", "REQUEST": "GetMap", "LAYERS": WMS_LAYER,
             "STYLES": "", "CRS": CRS_MAP, "BBOX": f"{x0},{y0},{x1},{y1}",
             "WIDTH": str(w), "HEIGHT": str(h), "FORMAT": "image/png"}
        url = f"{WMS_URL}?{urllib.parse.urlencode(q)}"
        print(f"  [wms] {w} x {h} px")
        with urllib.request.urlopen(url, timeout=600) as r:
            data = r.read()
        img = Image.open(io.BytesIO(data))
        if img.size != (w, h):
            raise SystemExit(f"WMS returned {img.size}, expected {(w, h)}: {data[:300]!r}")
        cache.mkdir(parents=True, exist_ok=True)
        img.convert("RGB").save(png)
        meta_file.write_text(json.dumps({
            "url": url, "layer": WMS_LAYER, "crs": CRS_MAP, "bbox": [x0, y0, x1, y1], "res_m": res,
            "size_px": [w, h], "retrieved": dt.date.today().isoformat(), "license": DOP_LICENSE,
            "attribution": f"LGL-BW ({dt.date.today().year}) {DOP_LICENSE}, www.lgl-bw.de"}, indent=2))
    return np.asarray(Image.open(png).convert("RGB")), json.loads(meta_file.read_text())


def dhp_disk(path: Path) -> tuple[Image.Image, dict]:
    """The DHP cropped to its image circle, outside the circle white."""
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    # The frame outside the image circle is black (max channel <= 2 after a 9 px blur); the lens'
    # vignetted rim band is 3-10, so a level of 4 keeps the whole circle including that band.
    lit = ndimage.uniform_filter(np.asarray(img).max(axis=2).astype(np.float32), 9) > 4
    lab, _ = ndimage.label(lit)
    lit = ndimage.binary_fill_holes(lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1))
    yy, xx = np.nonzero(lit)
    cx, cy = (xx.min() + xx.max()) / 2, (yy.min() + yy.max()) / 2
    # Circle fit (Kasa) to the outermost lit pixel of 720 azimuths. Azimuths where dark
    # crowns reach the horizon end inside the circle, so points well inside the fit are
    # dropped and the fit repeated.
    for it in range(4):
        k = ((np.arctan2(yy - cy, xx - cx) + np.pi) / (2 * np.pi) * 720).astype(int) % 720
        rad = np.hypot(yy - cy, xx - cx)
        order = np.lexsort((rad, k))         # by azimuth bin, then radius
        outer = order[np.r_[k[order][1:] != k[order][:-1], True]]   # last of each bin: outermost
        px, py = xx[outer].astype(float), yy[outer].astype(float)
        if it > 0:
            res = np.hypot(px - cx, py - cy) - r
            ok = res > -3 * 1.4826 * np.median(np.abs(res - np.median(res)))
            px, py = px[ok], py[ok]
        A = np.column_stack([2 * px, 2 * py, np.ones_like(px)])
        sol = np.linalg.lstsq(A, px ** 2 + py ** 2, rcond=None)[0]
        cx, cy = sol[0], sol[1]
        r = float(np.sqrt(sol[2] + cx ** 2 + cy ** 2))
    ci, cj, s = int(round(cx)), int(round(cy)), int(round(r))
    box = (ci - s, cj - s, ci + s, cj + s)
    if box[0] < 0 or box[1] < 0 or box[2] > img.size[0] or box[3] > img.size[1]:
        # sun flare lights the black frame and inflates the fit (e.g. LT11 on 2024-09-20)
        raise SystemExit(f"{path.name}: fitted image circle {box} leaves the frame {img.size}; "
                         "choose a photograph without sun flare")
    crop = img.crop(box)
    n = crop.size[0]
    ss = 4                                   # anti-aliased circular alpha
    mask = Image.new("L", (n * ss, n * ss), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, n * ss - 1, n * ss - 1), fill=255)
    disk = Image.new("RGB", (n, n), (255, 255, 255))
    disk.paste(crop, mask=mask.resize((n, n), Image.LANCZOS))
    when = Image.open(path).getexif().get_ifd(0x8769).get(36867)   # DateTimeOriginal
    return disk, {"file": str(path), "size_px": list(img.size), "circle_center_px": [cx, cy],
                  "circle_radius_px": r, "datetime": when}


def trap_photo(path: Path) -> tuple[Image.Image, dict]:
    """Square crop of the trap photograph, bottom-aligned so the whole trap stays in."""
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = img.size
    s = min(w, h)
    box = ((w - s) // 2, h - s, (w - s) // 2 + s, h) if h >= w else ((w - s) // 2, 0, (w - s) // 2 + s, s)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return img.crop(box), {"file": str(path), "sha256": sha, "size_px": [w, h], "crop_px": list(box)}


def _fit(img: Image.Image, w_in: float, h_in: float) -> np.ndarray:
    """Resample to the printed size at the house raster resolution."""
    return np.asarray(img.resize((int(round(w_in * G.IMG_DPI)), int(round(h_in * G.IMG_DPI))),
                                 Image.LANCZOS))


# --------------------------------------------------------------------------- drawing
def _geom_path(geom: dict, tr: pyproj.Transformer) -> MPath:
    polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    verts, codes = [], []
    for poly in polys:
        for ring in poly:
            ring = np.asarray(ring, float)
            x, y = tr.transform(ring[:, 0], ring[:, 1])
            verts += list(zip(x, y)) + [(0.0, 0.0)]
            codes += [MPath.MOVETO] + [MPath.LINETO] * (len(ring) - 1) + [MPath.CLOSEPOLY]
    return MPath(verts, codes)


def _in_window(geom: dict, lon=(-40.0, 60.0), lat=(25.0, 75.0)) -> bool:
    polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    for poly in polys:
        ring = np.asarray(poly[0], float)
        if (ring[:, 0].max() >= lon[0] and ring[:, 0].min() <= lon[1]
                and ring[:, 1].max() >= lat[0] and ring[:, 1].min() <= lat[1]):
            return True
    return False


def _halo(lw: float = 1.6, color: str = "white"):
    return [pe.withStroke(linewidth=lw, foreground=color)]


def _frame(ax) -> None:
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(FRAME); s.set_linewidth(FRAME_LW)


def draw_europe(ax, feats, germany, bw, site_lonlat, w_in, h_in) -> None:
    tr = pyproj.Transformer.from_crs(CRS_LONLAT, CRS_EUROPE, always_xy=True)
    ax.set_facecolor(SEA)
    for f in feats:
        g = f["geometry"]
        if g is None or not _in_window(g) or f is germany:
            continue
        ax.add_patch(PathPatch(_geom_path(g, tr), fc=LAND, ec=BORDER, lw=0.35, zorder=1))
    ax.add_patch(PathPatch(_geom_path(germany["geometry"], tr), fc=DE_FILL, ec=BORDER, lw=0.35, zorder=2))
    ax.add_patch(PathPatch(_geom_path(bw["geometry"], tr), fc=BW_FILL, ec=BORDER, lw=0.35, zorder=3))
    cx, cy = EUROPE_CENTRE
    width = EUROPE_WIDTH
    height = width * h_in / w_in
    ax.set_xlim(cx - width / 2, cx + width / 2)
    ax.set_ylim(cy - height / 2, cy + height / 2)
    ax.set_aspect("equal")
    sx, sy = tr.transform(*site_lonlat)
    ax.plot(sx, sy, "o", ms=5.5, mfc=G.INK, mec="white", mew=0.9, zorder=6)
    ax.annotate("ECOSENSE", (sx, sy), xytext=(-7, -1.5), textcoords="offset points", ha="right",
                va="center", fontsize=FS_SMALL, color=G.INK, fontweight="bold", zorder=6,
                path_effects=_halo(2.0))
    gx, gy = tr.transform(10.3, 51.6)
    ax.text(gx, gy, "Germany", ha="center", va="center", fontsize=FS_SMALL, color=G.INK,
            zorder=5, path_effects=_halo(1.6, DE_FILL))
    ax.annotate("Baden-W\u00fcrttemberg", xy=tr.transform(9.2, 48.55), xytext=tr.transform(11.6, 46.55),
                ha="left", va="top", fontsize=FS_SMALL, color=G.INK, zorder=6,
                path_effects=_halo(1.6, LAND),
                arrowprops=dict(arrowstyle="-", lw=0.5, color=G.INK, shrinkA=1, shrinkB=0))
    _frame(ax)


def draw_site(ax, rgb, window, ring, pos, cyl_r, north_deg, photo_lt) -> None:
    x0, y0, x1, y1 = window
    h, w = rgb.shape[:2]
    # fade everything outside the LiDAR extent towards white
    mask = Image.new("L", (w, h), 0)
    px = [((x - x0) / (x1 - x0) * w, (y1 - y) / (y1 - y0) * h) for x, y in ring]
    ImageDraw.Draw(mask).polygon(px, fill=255)
    inside = (np.asarray(mask) > 127)[..., None]
    img = (rgb.astype(np.float32) / 255.0) ** ORTHO_GAMMA
    img = np.where(inside, img, img * (1 - OUTSIDE_FADE) + OUTSIDE_FADE)
    size = ax.get_window_extent().transformed(ax.figure.dpi_scale_trans.inverted())
    img = _fit(Image.fromarray((img * 255).round().astype(np.uint8)), size.width, size.height)
    ax.imshow(img, extent=(x0, x1, y0, y1), origin="upper", interpolation="none", zorder=0)
    ax.add_patch(PathPatch(MPath(np.vstack([ring, ring[:1]]), closed=True), fc="none",
                           ec=G.INK, lw=0.9, zorder=2))
    for _, p in pos.iterrows():
        col = GROUP_COLOR[p["group"]]
        ax.add_patch(Circle((p["x"], p["y"]), cyl_r, fc=col, ec="white", lw=0.7, alpha=0.95, zorder=4))
        ax.text(p["x"], p["y"] + cyl_r + 2.5, p["lt"], ha="center", va="bottom", fontsize=FS_SMALL,
                color="white", zorder=5, path_effects=_halo(1.3, "#1a1a1a"))
    p = pos.set_index("lt").loc[photo_lt]
    ax.text(p["x"] + cyl_r + 4.0, p["y"], "c, d", ha="left", va="center", fontsize=FS_SMALL,
            fontweight="bold", color="white", zorder=5, path_effects=_halo(1.4, "#1a1a1a"))
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal")
    _frame(ax)

    # Corners: north arrow (true north) top left, legend top right, scale bar bottom left,
    # extent label bottom right; all four lie outside the LiDAR extent.
    bx, by = x0 + 0.05 * (x1 - x0), y0 + 0.05 * (y1 - y0)
    bh = 0.009 * (y1 - y0)
    for i, fc in enumerate((G.INK, "white")):
        ax.add_patch(Rectangle((bx + i * SCALEBAR_M / 2, by), SCALEBAR_M / 2, bh, fc=fc, ec=G.INK,
                               lw=0.4, zorder=6))
    ax.text(bx + SCALEBAR_M / 2, by + 0.02 * (y1 - y0), f"{SCALEBAR_M:.0f} m", ha="center",
            va="bottom", fontsize=FS_SMALL, color=G.INK, zorder=6, path_effects=_halo(1.6))
    L = 0.075 * (y1 - y0)
    nx_, ny_ = x0 + 0.06 * (x1 - x0), y1 - 0.07 * (y1 - y0) - L
    dx, dy = L * np.sin(np.radians(north_deg)), L * np.cos(np.radians(north_deg))
    ax.annotate("", xy=(nx_ + dx, ny_ + dy), xytext=(nx_, ny_), zorder=6,
                arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", lw=0.9,
                                color=G.INK, shrinkA=0, shrinkB=0))
    ax.text(nx_ + dx * 1.18, ny_ + dy * 1.18, "N", ha="center", va="bottom", fontsize=FS_SMALL,
            color=G.INK, fontweight="bold", zorder=6, path_effects=_halo(1.6))

    ax.text(x1 - 0.012 * (x1 - x0), y0 + 0.012 * (y1 - y0), "UAV LiDAR\nextent", ha="right",
            va="bottom", fontsize=FS_SMALL, color=G.INK, linespacing=1.0, zorder=6,
            path_effects=_halo(1.6))
    # legend discs at the printed size of the map discs (10.9 m radius)
    size = ax.get_window_extent().transformed(ax.figure.dpi_scale_trans.inverted())
    ms = 2 * cyl_r / (x1 - x0) * size.width * 72
    handles = [Line2D([], [], ls="none", marker="o", ms=ms, mfc=GROUP_COLOR[g], mec="white", mew=0.7,
                      label=GROUP_LABEL[g]) for g in ("deciduous", "mixed_conifer")]
    leg = ax.legend(handles=handles, loc="upper right", fontsize=FS_SMALL, frameon=True,
                    framealpha=0.9, borderpad=0.3, handlelength=1.2, handletextpad=0.4,
                    labelspacing=0.45, borderaxespad=0.12)
    leg.get_frame().set_linewidth(0)
    leg.set_zorder(7)
    for t in leg.get_texts():
        t.set_color(G.INK)


def jpeg_images(pdf: Path, qfactor: float = 0.15) -> None:
    """Re-encode the raster images of a PDF as high-quality JPEG with Ghostscript.

    matplotlib embeds images losslessly, which puts the four photographic panels
    at ~14 MB; text, outlines and markers pass through as vectors. QFactor 0.15
    with 1x1 chroma sampling is Acrobat Distiller's "Maximum" JPEG quality.
    """
    gs = shutil.which("gs")
    if gs is None:
        print("  [pdf] ghostscript not found; the images stay lossless")
        return
    tmp = pdf.with_name(pdf.stem + ".gs.pdf")
    dct = f"<< /QFactor {qfactor} /Blend 1 /HSamples [1 1 1 1] /VSamples [1 1 1 1] >>"
    subprocess.run([gs, "-q", "-dNOPAUSE", "-dBATCH", "-dSAFER", "-sDEVICE=pdfwrite",
                    "-dCompatibilityLevel=1.6", "-dAutoFilterColorImages=false",
                    "-dColorImageFilter=/DCTEncode", "-dDownsampleColorImages=false",
                    "-dEmbedAllFonts=true", "-dSubsetFonts=true", f"-sOutputFile={tmp}",
                    "-c", f"<< /ColorImageDict {dct} /ColorACSImageDict {dct} >> setdistillerparams",
                    "-f", str(pdf)], check=True)
    tmp.replace(pdf)


def compose(args, data: dict) -> Path:
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    h1 = CELL
    fig_h = TITLE_H + h1 + GAP_Y + TITLE_H + CELL + 0.02
    fig = plt.figure(figsize=(G.FIG_W, fig_h))

    def axes(x, y_top, w, h):
        return fig.add_axes([x / G.FIG_W, 1 - (y_top + h) / fig_h, w / G.FIG_W, h / fig_h])

    def title(x, y_top, s):
        fig.text(x / G.FIG_W, 1 - y_top / fig_h, s, ha="left", va="top", fontsize=G.FS_TITLE,
                 fontweight="bold", color=G.INK)

    xs = (PAD, PAD + CELL + GAP_X)
    r1 = TITLE_H
    r2 = TITLE_H + h1 + GAP_Y + TITLE_H

    title(xs[0], r1 - TITLE_H + 0.02, "(a) Location of the study area")
    draw_europe(axes(xs[0], r1, CELL, h1), data["ne"][0], data["ne"][1], data["ne"][2],
                data["site_lonlat"], CELL, h1)

    title(xs[1], r1 - TITLE_H + 0.02, "(b) UAV LiDAR extent and reference positions")
    draw_site(axes(xs[1], r1, CELL, h1), data["dop"], data["window"], data["ring"], data["pos"],
              data["cyl_r"], data["north_deg"], args.position)

    title(xs[0], r2 - TITLE_H + 0.02, f"(c) Litter trap at {args.position}")
    ax = axes(xs[0], r2, CELL, CELL)
    ax.imshow(_fit(data["trap"], CELL, CELL), interpolation="none")
    _frame(ax)

    title(xs[1], r2 - TITLE_H + 0.02, f"(d) Hemispherical photograph at {args.position}")
    ax = axes(xs[1], r2, CELL, CELL)
    ax.imshow(_fit(data["dhp"], CELL, CELL), interpolation="none")
    ax.axis("off")

    stem = args.outdir / "fig_ecosense_site"
    fig.savefig(f"{stem}.pdf", dpi=G.IMG_DPI)
    fig.savefig(f"{stem}.png", dpi=300)
    plt.close(fig)
    jpeg_images(Path(f"{stem}.pdf"))
    print(f"[compose] {stem}.pdf / .png  ({G.FIG_W:.2f} x {fig_h:.2f} in)")
    return stem


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--laz-dir", type=Path, default=ACQ.DEFAULT_DATE_DIR,
                    help="flights of the date whose extent is drawn (default: the acquisition-stats date)")
    ap.add_argument("--position", default="LT64", help="position of the photographs (c, d)")
    ap.add_argument("--dhp-root", type=Path, default=DHP_ROOT)
    ap.add_argument("--dhp-date", default=None, help="YYYYMMDD of the DHP (default: the LiDAR date)")
    ap.add_argument("--trap-photo", type=Path, default=OUTDIR / "inputs" / "litter_trap_LT64.jpg")
    ap.add_argument("--cell", type=float, default=1.0, help="coverage grid cell (m), as for the covered area")
    ap.add_argument("--smooth-m", type=float, default=8.0, help="morphological smoothing radius of the outline (m)")
    ap.add_argument("--simplify-m", type=float, default=3.0, help="Douglas-Peucker tolerance of the outline (m)")
    ap.add_argument("--margin-m", type=float, default=22.0, help="map margin around the extent (m)")
    ap.add_argument("--dop-res", type=float, default=0.2, help="orthophoto resolution requested from the WMS (m)")
    ap.add_argument("--rebuild-coverage", action="store_true")
    ap.add_argument("--coverage-only", action="store_true", help="build the coverage cache and stop")
    ap.add_argument("--outdir", type=Path, default=OUTDIR)
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    cache = args.outdir / "cache"
    date = args.laz_dir.name                                   # e.g. 2024_09_20
    cov = coverage(args.laz_dir, args.cell, args.outdir / f"coverage_{date}.npz", args.rebuild_coverage)
    ring, areas = extent_outline(cov, args.smooth_m, args.simplify_m)
    stats_file = ACQ_STATS / f"acquisition_stats_{date}.json"
    if stats_file.exists():
        merged = next(s for s in json.loads(stats_file.read_text())["stats"] if s["cloud"] == "merged")
        areas["acquisition_stats_area_ha"] = merged["area_ha"]
    print(f"[extent] raw {areas['covered_area_ha_raw']:.4f} ha, drawn outline "
          f"{areas['outline_area_ha']:.4f} ha, acquisition stats "
          f"{areas.get('acquisition_stats_area_ha', float('nan')):.4f} ha")
    if args.coverage_only:
        return

    cfg = yaml.safe_load(CONFIG.read_text())
    pos = positions(cfg)
    cyl_r = float(cfg["eval"]["buffer_radius_m"])

    # map window: the extent plus a margin, squared to the panel
    lo, hi = ring.min(axis=0), ring.max(axis=0)
    c = (lo + hi) / 2
    half = max(hi - lo) / 2 + args.margin_m
    window = (float(np.floor(c[0] - half)), float(np.floor(c[1] - half)),
              float(np.floor(c[0] - half) + 2 * np.ceil(half)), float(np.floor(c[1] - half) + 2 * np.ceil(half)))
    dop, dop_meta = orthophoto(window, args.dop_res, cache)
    dop_meta["attribution"] = DOP_ATTRIBUTION.format(year=dop_meta["retrieved"][:4])
    dop_meta["modifications"] = (f"resampled to {G.IMG_DPI} dpi at print size, tone curve gamma "
                                 f"{ORTHO_GAMMA}, faded {OUTSIDE_FADE:.0%} towards white outside the "
                                 "LiDAR extent")

    to_ll = pyproj.Transformer.from_crs(CRS_MAP, CRS_LONLAT, always_xy=True)
    site_lonlat = to_ll.transform(float(pos["x"].mean()), float(pos["y"].mean()))
    # true north as seen in the map grid: the direction of a short meridian step, clockwise
    # from grid north (pyproj's meridian_convergence has the opposite sign convention)
    to_map = pyproj.Transformer.from_crs(CRS_LONLAT, CRS_MAP, always_xy=True)
    (ax_, ay_), (bx_, by_) = (to_map.transform(site_lonlat[0], site_lonlat[1] + d) for d in (0.0, 0.01))
    north_deg = float(np.degrees(np.arctan2(bx_ - ax_, by_ - ay_)))

    dhp_date = args.dhp_date or date.replace("_", "")
    dhp_img, dhp_meta = dhp_disk(args.dhp_root / dhp_date / f"{args.position}_{dhp_date}.JPG")
    trap_img, trap_meta = trap_photo(args.trap_photo)
    data = {"ne": natural_earth(cache), "site_lonlat": site_lonlat, "dop": dop, "window": window,
            "ring": ring, "pos": pos, "cyl_r": cyl_r,
            "north_deg": north_deg, "dhp": dhp_img, "trap": trap_img}
    stem = compose(args, data)

    numbers = {
        "date": date, "laz_dir": str(cov["laz_dir"]), "laz_files": [str(f) for f in cov["files"]],
        "laz_crs": str(cov["crs"]), "coverage_cell_m": float(cov["cell"]), **areas,
        "map_window_epsg25832": window, "true_north_from_grid_north_deg": north_deg,
        "site_centre_lonlat": list(site_lonlat), "cylinder_radius_m": cyl_r,
        "n_positions": int(len(pos)),
        "n_per_group": {g: int((pos["group"] == g).sum()) for g in GROUP_COLOR},
        "positions": pos[["lt", "group", "lon", "lat", "x", "y"]].round(6).to_dict("records"),
        "photo_position": args.position, "dop": dop_meta, "dhp": dhp_meta, "trap_photo": trap_meta,
        "natural_earth": {"countries": NE_COUNTRIES, "admin1": NE_ADMIN1},
    }
    Path(f"{stem}_numbers.json").write_text(json.dumps(numbers, indent=2, default=str))
    print(f"[numbers] {stem}_numbers.json")


if __name__ == "__main__":
    main()
