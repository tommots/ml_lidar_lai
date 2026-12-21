#!/usr/bin/env python
"""Illustrated Methods overview figure — the pipeline drawn from the real data.

This is a figure in which every data stage is *rendered from the artifact it describes*, so the
reader sees what a synthetic stand, a simulated acquisition, a column sample
and a predicted LAI volume actually look like. Only the method-group panel is
symbolic — the models are the one genuinely abstract stage of the pipeline.

Panels
------
    a  The Grove / growpy stand mesh          rendered from forest_combined.obj
    b  UAV + Zenmuse L2 acquisition geometry  the same mesh, to scale, + a glyph
    c  HELIOS++ simulated point cloud         rendered from the filtered LAS
    d  Voxel labels and the column sample     the 1 m zarr, ground-zeroed and
                                              aggregated to the 2 m labels
    e  The four method groups                 schematic
    f  Predicted vertical LAI, every model    runs/<exp>/ + one inference pass

Panels a, b and c share one stand, so the mesh, the acquisition geometry and
the simulated cloud are the same scene at three stages of the pipeline.

The featured stand is chosen by a rule, not by eye: it is the only six-species
composition (beech, oak, birch, maple, silver fir, Scots pine) that sits in the
**test** split at the 10 m height and 5 m spacing that read most clearly as a
forest, so every species appears and the predictions are genuinely held out.
Its foliation is 20 %, which is the price of that constraint: no denser
six-species stand is held out. The real column is one ECOSENSE trap/date cube.

The mesh is drawn in full
-------------------------
All 176 M triangles of the stand are rendered. Decimating the foliage makes the
canopy read as a point cloud rather than a surface, which is the one thing this
panel exists to show. The stems are 44 % of the triangles and are completely
occluded from outside, but they are kept so the figure is the mesh, not a
subset of it. Cost: ~5 min to extract once, ~30 GB RAM and ~4 GB VRAM to draw.

Panel b is to scale
-------------------
The acquisition panel uses a **parallel projection** and imshow'd in world
meters, so the 60 m flight altitude, the 13.68 m line spacing and the stand
itself share one scale and can be measured off the figure. Only the UAV glyph
is oversized, deliberately — at true scale it would be three pixels.

Changed 2026-12-10: the panel headings a) to e) are bold (a trial, kept the same day),
and the label under the third render reads "LAI labels" instead of "LAI ground truth labels".

Three stages, so that iterating on the layout does not cost a mesh render
-------------------------------------------------------------------------
``--stage cache``    parses the (multi-GB) stand mesh, reads the LAS and zarr,
                     collects every model's stored predictions and runs one
                     model over one real cube. Writes ``methods_fig_cache/``.
                     Skipped automatically when the cache exists; force with
                     ``--rebuild-cache``.
``--stage render``   re-renders the 3D panels, then composes. ``--only`` picks
                     a subset (``mesh``, ``wide``, ``cloud``, ``sample``,
                     ``volumes``) so a camera tweak on one panel does not
                     redraw 176 M triangles twice.
``--stage compose``  redraws the figure from the cached panel PNGs alone. No
                     GPU, no mesh load, ~10 s. This is the right stage for
                     every layout, caption, color, legend or panel-f change,
                     which is most of them.
Default is ``both``.

Roughly, per iteration: compose ~10 s and no GPU; cloud/sample/volumes ~1-11 s
each; mesh or wide ~35-105 s each, ~30 GB RAM and a GPU. Only the last two need
planning before a run.

Outputs  (runs/summary/<label>_paper/; <label> is synthetic_data.label() of --dataset, e.g. new_foliage_max75)
----------------------------------------
    fig_methods_overview.{pdf,png}
    methods_fig_cache/            intermediate arrays and panel renders

Sources for the annotated constants
-----------------------------------
    stand counts and the split    data/<version>/subsets/<subset>/splits.json; --dataset names the
                                    subset <version>/<subset> (scripts/synthetic_data.py; an alias
                                    name such as new_foliage_max75 is accepted); the stand cloud,
                                    voxels and samples come from the version's base folders
    16,384 points per sample      configs/data.yaml   (data.n_points_per_sample)
    6 m context / 2 m footprint   configs/samples.yaml (context_size_xy,
    / 2 m stride                    prediction_size_xy, stride_xy)
    25 x 2 m height bins          configs/samples.yaml (max_height_m 50,
                                    prediction_size_z 2)
    60 m AGL / 13.68 m spacing    the VLS settings of the synthetic acquisition (tab:vls)
    / 5 m/s / non-repetitive
    model labels and groups       scripts/plot_paper_figures.py (MODEL_LABEL,
                                    GROUP_REMAP) — kept identical on purpose

Writes into the paper output folder only; run bundles and data/ are read.

Run with the project env:
    python scripts/plot_methods_overview.py --dataset v1/foliage_max75 --gpu 1
"""
from __future__ import annotations

import argparse
import glob
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
sys.path.insert(0, str(REPO / "scripts"))
import synthetic_data as SD  # noqa: E402  the synthetic datasets, read through the layout resolver

# --------------------------------------------------------------------------
# What the figure shows.  Every entry here is a *choice of exemplar*, not a
# result: swapping them changes which stand/trap is drawn, never the science.
# --------------------------------------------------------------------------
STAND = "stand_6trees_all_dist5m_height10m_dens000_foliage020"
# The prediction panel uses a different stand from the generation panel, and a
# taller one, so its profile is comparable with the ~28 m ECOSENSE column beside
# it. It must be held out: this is the tallest stand in the test split (22 m
# canopy). No 5-tree stand taller than 18 m is held out, so this one has 4.
PRED_STAND = "stand_4trees_deciduous_dist4m_height20m_dens050_res16_foliage060"

# The exemplar column is chosen for spread first, then height. Returns must
# reach every part of the 6 m context window, or the panel shows a window that
# looks half empty: c004_002 puts at least 7.6 % of its returns in each of the
# nine 2 m cells and carries 372k of them, against 205k and a completely empty
# corner for the tallest column. Both 6-bin columns of this stand sit on its
# edge and have that empty corner, so 5 bins (10 m of voxels) is the most height
# available without giving up the coverage.
SAMPLE_COL = "c004_002"
ECO_LT, ECO_DATE = "LT62", "2024-09-20"   # full canopy, has field ground truth
VOLUME_MODEL = "PointNet++"      # the one model drawn as a 3D volume in panel f

# Model registry. Labels and groups are copied from plot_paper_figures.py so the
# figure and the results tables name the same things; the Random Forest and the
# Feature-MLP share a group because they consume the same hand-crafted vector.
MODELS = [
    ("Random Forest", "hand-crafted features",
     "new_foliage_max75_exp16b_baselines/random_forest"),
    ("Feature-MLP", "hand-crafted features",
     "new_foliage_max75_exp16d_feature_mlp"),
    ("PointNet", "raw-point encoders", "new_foliage_max75_exp16a_pointnetsimple"),
    ("PointNet++", "raw-point encoders", "new_foliage_max75_exp16"),
    ("KPConv", "raw-point encoders", "new_foliage_max75_exp16c_kpconv"),
]
# Fusion is reported only in the paper's appendix, so it is not in the figure.
# A cache can still carry the three fusion models; compose drops every group
# listed here.
EXCLUDED_GROUPS = {"fusion"}
# PointNet is likewise reported only in the appendix, as a control without local
# neighborhoods. It stays in the registry so the cache keeps it; compose drops
# every label listed here.
EXCLUDED_MODELS = {"PointNet"}
# The gap-fraction retrieval is untrained, has no synthetic score and returns a
# plot-level total with no vertical profile, so it joins the totals only.
PHYSICS_LABEL = "Gap fraction"
# Rows of the totals panel below the gap fraction, the paper's model order; the
# prediction cache keeps the order of MODELS.
BAR_ORDER = ["Feature-MLP", "Random Forest", "PointNet++", "PointNet", "KPConv"]
PHYSICS_GLOB = "runs/ecosense_baselines/plot_gap/*/predictions_vs_groundtruth.csv"

# Sampling geometry (configs/samples.yaml, configs/data.yaml)
CONTEXT_M, PRED_M, PRED_Z, MAX_H = 6.0, 2.0, 2.0, 50
N_Z = MAX_H // int(PRED_Z)
K_POINTS = "16,384"
# Acquisition (the VLS settings of the synthetic data, tab:vls)
FLIGHT_AGL, LINE_SPACING, SPEED = 60, 13.68, 5
# ECOSENSE aggregation buffer: 20 deg half-angle at the trap (configs/ecosense.yaml)
BUFFER_R = 10.9
# Shared height scale for the two input clouds in the prediction panel.
CLOUD_CLIM = (0.0, 30.0)
# Color map of every height-colored cloud, and the height scale of panel a's
# cloud, which its color key above the render shows. fig:mesh-to-point-cloud
# (plot_mesh_to_point_cloud.py) colors its clouds with the same two.
CLOUD_CMAP = "viridis"
STAND_CLOUD_CLIM = (0, 18)
# Voxel size the figure shows. The zarr is written at 1 m, which is a storage
# resolution: the labels the model is trained on are the 2 m aggregate of it
# (preprocessing/samples.py sums 2 x 2 cells in xy and pairs of 1 m slices in
# z). The figure therefore draws the aggregate, so every voxel in it -- panel
# a's labels, panel b's column, panel d's predictions -- is the same 2 m cell.
VOX_M = 2.0
# Leaf area below this world z is not in the labels. Stage 1 drops returns
# with z < 1 m, so sample extraction zeroes the label there too rather than
# ask the model for leaf area its input cannot see (preprocessing/samples.py,
# "zero out leaf areas below the ground-filter cutoff"). The cached zarr is
# the raw grid and still carries that slice, so the figure has to drop it or
# it draws label mass that no sample ever contained.
# Source: configs/preprocess.yaml ground_filter.z_min, pulled through
# configs/samples.yaml zero_profile_below_z_min_m: from_preprocess.
GROUND_ZMIN_M = 1.0
# color range for the 1 m ground-truth voxels; fixed so a sparse stand does
# not autoscale itself into near-total transparency
# One LAI color scale for every voxel in the figure. At VOX_M the labels and the
# predicted volumes are the same kind of cell, so one scale is correct; with the
# labels on (0.06, 1.6) and a color bar of the volumes' (0.05, 3.0), the bar would
# misread panel a by about 2x.
LAI_CLIM = (0.05, 3.0)

# Face categories carried by the OBJ material names
CAT_LEAF, CAT_TWIG, CAT_STEM, CAT_FRUIT = 0, 1, 2, 3

# Palette — model-group colors match plot_paper_figures.py
C_HAND, C_POINT, C_FUSE, C_PHYS = "#b6d7a8", "#9fc5e8", "#d9c2f0", "#dd7e6b"
GROUP_COLOR = {"hand-crafted features": "#3f6b32", "raw-point encoders": "#2b5f8f",
               "fusion": "#6b4f96", "gap-fraction baseline": "#a8442c"}
GROUP_FILL = {"hand-crafted features": C_HAND, "raw-point encoders": C_POINT,
              "fusion": C_FUSE, "gap-fraction baseline": C_PHYS}
C_SYNTH, C_REAL = "#ffe599", "#c9daf8"
C_CONTEXT, C_FOOTPRINT, C_RETURNS = "#1f5fa0", "#c1440e", "#7d8b98"
INK, MUTED = "#333333", "#777777"
# One place for every type size. The figure goes into the paper at full page
# width, so nothing here may drop below ~6.5 pt: at that size a printed axis
# tick is already at the edge of legibility.
FS_PANEL, FS_TITLE = 11.0, 8.8      # panel letter, panel title
FS_CAP, FS_BAND = 7.4, 7.6          # caption lines, inter-row band text
FS_AXIS, FS_TICK = 7.2, 6.6         # axis labels, tick labels
FS_LEGEND, FS_KEY = 7.0, 7.2        # legends, panel-d key
FS_BOX, FS_SUB = 7.6, 6.6           # method-group name, submodel list
FS_VALUE, FS_NAME = 6.6, 7.4        # bar value labels, model names
# FS_NAME must not fall below FS_LEGEND: the model names in the totals panel
# sit beside a key drawn at FS_LEGEND, and a smaller name reads as a footnote
def _lai_cmap():
    """Very light gray to green, with no yellow, and fully opaque throughout.

    Not one entry of this table may be transparent. VTK interpolates alpha
    across the lookup table, so a single transparent entry at the bottom bleeds
    partial alpha into every cell near the low end of the range, and because the
    volume is thresholded exactly at that low end those are precisely the cells
    that get it. The result would be cubes with see-through faces that let the
    reader look inside the canopy.

    Emptiness is expressed by the threshold, not by alpha: a cell with no leaf
    area is not drawn at all, which is as transparent as a cell can be.
    """
    from matplotlib.colors import LinearSegmentedColormap
    import numpy as _np
    stops = ["#eef4ea", "#dbeed2", "#9ed08a", "#4e9b4a", "#1d6b2f", "#0d3d1b"]
    cm = LinearSegmentedColormap.from_list("WhiteGreen", stops, N=256)
    rgba = cm(_np.linspace(0, 1, 256))
    rgba[:, 3] = 1.0
    return LinearSegmentedColormap.from_list("WhiteGreenA", rgba, N=256)


LAI_CMAP = _lai_cmap()

# Photograph of the UAV used for the acquisition (an M300 with the L2
# mounted), supplied by the authors. DJI's own product renders are copyrighted and
# cannot go into a journal figure, so this must be a picture whose rights the
# authors hold. If the file is absent the drawn glyph is used instead and the figure still
# builds.
UAV_PHOTO = REPO / "assets" / "m300_l2.png"

# Shared camera for panels a and c (unit direction, distance in meters)
CAM_DIR = np.array([0.62, -0.70, 0.30])
CAM_DIST = 62.0
# Panel b: parallel projection, half-height of the viewport in meters. 36 m
# puts the 60 m flight line comfortably inside a 72 m tall view.
WIDE_HALF_H = 36.0
# The sample panel's camera. Hoisted out of render_sample because compose()
# draws a world-axis triad over that render and has to project the axes with
# the same camera: move the view here and the triad follows it.
SAMPLE_CAM_DIR = np.array([0.62, -0.70, 0.35])
SAMPLE_CAM_DIST, SAMPLE_CAM_ZOOM = 52.0, 1.80

# Shared zoom for the three panel-a/b renders. They already share the camera,
# the ground disc and the canvas size, so displaying them at equal width
# puts them at equal SCALE; the zoom just removes the dead margin around each.
PANEL_ZOOM = 1.68

# GPU used for both VTK/EGL rendering and the single inference pass. Set from
# --gpu; module-level so the render helpers can reach it.
GPU = 1


# ==========================================================================
# cache stage
# ==========================================================================
def _awk() -> str:
    for cand in ("mawk", "gawk", "awk"):
        if shutil.which(cand):
            return cand
    raise RuntimeError("no awk found (need mawk, gawk or awk) for OBJ parsing")


def build_mesh_cache(obj: Path, out: Path) -> None:
    """Stream the stand OBJ and cache *every* triangle, tagged by category.

    The mesh is far too large to load with a normal OBJ reader (this stand:
    8.9 GB, 123 M vertices, 176 M triangles) but it is extremely regular —
    vertex lines are ``v x y z`` and faces are ``f i j k`` with no texture or
    normal indices — so two streaming awk passes suffice and neither holds the
    file in memory. Faces are split into one file per category on the way out,
    which removes the need to carry a category column through the parse.

    Costs, measured on this stand: ~3.5 min, ~8 GB of scratch text (deleted
    here), ~20 GB RSS during the parse, 3.6 GB of cache.
    """
    awk = _awk()
    # scratch lands beside the cache, not in /tmp: this step writes ~8 GB of
    # text, and if the process is killed the finally-block never runs, so the
    # leftovers need to be somewhere the next run can obviously find and clear.
    tmp = Path(tempfile.mkdtemp(prefix="objcache_", dir=str(out.parent)))
    print(f"  [mesh] scratch: {tmp}")
    try:
        faces_awk = r"""
function cat(m){
  if (m ~ /Leaves$/) return 0
  if (m ~ /Twigs$/)  return 1
  if (m ~ /Fruits$/) return 3
  if (m ~ /bark$/)   return 2
  return 4
}
$1=="usemtl" { c = cat($2); next }
$1=="f" { print $2, $3, $4 > (OUT "/f_" c ".txt") }
"""
        (tmp / "faces.awk").write_text(faces_awk)
        print(f"  [mesh] streaming {obj.name} ({obj.stat().st_size/1e9:.1f} GB)")
        subprocess.run([awk, "-v", f"OUT={tmp}", "-f", str(tmp / "faces.awk"),
                        str(obj)], check=True)
        with open(tmp / "v.txt", "w") as fh:
            subprocess.run([awk, '$1=="v"{print $2, $3, $4}', str(obj)],
                           stdout=fh, check=True)

        import pandas as pd
        xyz = pd.read_csv(tmp / "v.txt", sep=" ", header=None,
                          dtype=np.float32).to_numpy(np.float32)
        tris, cats = [], []
        for c in (CAT_LEAF, CAT_TWIG, CAT_STEM, CAT_FRUIT):
            f = tmp / f"f_{c}.txt"
            if not f.exists():
                continue
            t = pd.read_csv(f, sep=" ", header=None, dtype=np.int32).to_numpy(np.int32)
            t -= 1                                  # OBJ indices are 1-based
            tris.append(t)
            cats.append(np.full(len(t), c, np.int8))
        tri = np.concatenate(tris)
        cat = np.concatenate(cats)
        del tris, cats
        assert tri.min() >= 0 and tri.max() < len(xyz), "face references a missing vertex"
        np.savez(out, xyz=xyz, tri=tri, cat=cat)
        print(f"  [mesh] cached {len(xyz):,} verts / {len(tri):,} tris -> {out.name}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def resolve_mesh(meta: dict) -> Path:
    """Locate the stand's OBJ, tolerating a stale ``mesh_path`` in the metadata.

    The meshes are a shared upstream artifact: every stand lives once under
    ``.../ml_data/done/<stand>/``, and the subset datasets only reference it.
    Some subset voxel metadata records an extra subset directory that was never
    created (``done/foliage_max75/<stand>/...``), so the recorded path can point
    nowhere while the mesh is present. Try the recorded path, then the same
    stand directly under ``done/``, then a bounded search.
    """
    recorded = Path(meta["mesh_path"])
    if recorded.exists():
        return recorded
    parts = recorded.parts
    if "done" in parts:
        root = Path(*parts[:parts.index("done") + 1])
        direct = root / STAND / recorded.name
        if direct.exists():
            return direct
        hits = sorted(root.glob(f"*/{STAND}/{recorded.name}"))
        if hits:
            return hits[0]
    raise FileNotFoundError(
        f"stand mesh not found for {STAND}; metadata records {recorded}, "
        f"which does not exist and has no sibling under the mesh root")


def build_stand_cache(dataset: str, cache: Path) -> None:
    """Point cloud, voxel labels and the featured column sample."""
    import laspy
    import zarr

    data = SD.dataset(dataset)
    vox_dir = SD.stand_dir(data, "voxels_1m", STAND)
    meta = json.loads((vox_dir / f"{STAND}_voxel_meta.json").read_text())

    las = laspy.read(SD.stand_dir(data, "filtered_pc", STAND) /
                     "combined_points_classified_zmin1m.las")
    np.savez(cache / "pc.npz",
             xyz=np.c_[las.x, las.y, las.z].astype(np.float32),
             rn=np.asarray(las.return_number, np.uint8),
             nr=np.asarray(las.number_of_returns, np.uint8))
    print(f"  [stand] {len(las.x):,} simulated returns")

    z = zarr.open(str(vox_dir / f"{STAND}.zarr"), mode="r")
    np.savez(cache / "voxels.npz", leaf_area=z["leaf_area_m2"][:],
             origin=np.array(meta["origin"], np.float64),
             resolution=float(meta["resolution"]),
             overall_lai=float(meta["overall_lai"]))
    print(f"  [stand] voxel grid {tuple(meta['shape'])}, LAI {meta['overall_lai']:.2f}")

    s = np.load(SD.stand_dir(data, "samples", STAND) / f"{STAND}__{SAMPLE_COL}.npz")
    np.savez(cache / "sample.npz", points=s["points_xyz"],
             context_origin=s["context_origin_world"],
             pred_origin=s["prediction_origin_world"],
             profile=s["profile_partial_lai"], total=float(s["total_lai"]))


def _base_mask(sample_ids: np.ndarray) -> np.ndarray:
    """Un-augmented samples only (the offline rot/thin variants ride along)."""
    return np.array(["__thin" not in s and "__rot" not in s for s in sample_ids])


def build_pred_cache(dataset: str, cache: Path, device: str | None = None) -> None:
    """Every model's prediction for both domains, plus one 3D volume each.

    Three different artifacts are needed and only one of them has to be
    recomputed:

    * synthetic, per model — ``runs/<exp>/eval/predictions_profile.npz`` holds a
      profile per sample; restrict to the featured stand's un-augmented columns.
    * real, per model — ``ecosense_validation_*/predictions_profile.npz`` holds
      the profile already aggregated per trap/date, which is exactly the curve
      panel f draws. No inference needed.
    * real, per *column* — not stored anywhere (the ECOSENSE bundle keeps only
      per-sample totals), so the one model drawn as a 3D volume is re-run over
      that cube's samples with its own ``best.pt`` and resolved config, through
      the same code path ``ecosense_evaluate`` uses.
    """
    import pandas as pd
    import yaml

    # the prediction stand's own returns: the volume panel draws the cloud its
    # prediction was made from, which is not the generation panel's stand
    import laspy
    data = SD.dataset(dataset)
    las = laspy.read(SD.stand_dir(data, "filtered_pc", PRED_STAND) /
                     "combined_points_classified_zmin1m.las")
    np.savez(cache / "pc_pred.npz",
             xyz=np.c_[las.x, las.y, las.z].astype(np.float32))
    print(f"  [pred] {len(las.x):,} returns for {PRED_STAND}")

    syn_prof, syn_tot, real_prof, real_tot, gt_prof = {}, {}, {}, {}, None
    syn_origin = None
    for label, group, rel in MODELS:
        run = RUNS / rel
        d = np.load(run / "eval" / "predictions_profile.npz", allow_pickle=True)
        sid, st = d["sample_id"].astype(str), d["stand_id"].astype(str)
        m = (st == PRED_STAND) & _base_mask(sid)
        if not m.any():
            raise RuntimeError(f"{label}: no held-out samples for {PRED_STAND}")
        syn_prof[label] = d["pred"][m].mean(0)
        syn_tot[label] = float(d["pred"][m].sum(1).mean())
        if gt_prof is None:
            gt_prof = d["gt"][m].mean(0)
            gt_total = float(d["gt"][m].sum(1).mean())
            syn_origin = np.array(
                [np.load(SD.stand_dir(data, "samples", PRED_STAND) / f"{i}.npz")
                 ["prediction_origin_world"][:2] for i in sid[m]], np.float32)
            syn_volume = d["pred"][m]

        eco = next(run.glob("ecosense_validation_*/predictions_profile.npz"))
        e = np.load(eco, allow_pickle=True)
        sel = (e["lt"].astype(str) == ECO_LT) & (e["date"].astype(str) == ECO_DATE)
        if sel.sum() != 1:
            raise RuntimeError(f"{label}: {sel.sum()} rows for {ECO_LT} {ECO_DATE}")
        real_prof[label] = e["model_profile"][sel][0]
        real_tot[label] = float(e["model_profile"][sel].sum())
        print(f"  [pred] {label:14s} synthetic {syn_tot[label]:6.2f} | "
              f"real {real_tot[label]:6.2f}")

    order = [m[0] for m in MODELS]
    np.savez(cache / "pred_models.npz",
             labels=np.array(order), groups=np.array([m[1] for m in MODELS]),
             syn_profile=np.stack([syn_prof[k] for k in order]),
             syn_total=np.array([syn_tot[k] for k in order]),
             real_profile=np.stack([real_prof[k] for k in order]),
             real_total=np.array([real_tot[k] for k in order]),
             gt_profile=gt_prof, gt_total=gt_total)
    np.savez(cache / "pred_syn_volume.npz", pred=syn_volume, origin=syn_origin)

    # untrained physics retrieval: real domain, plot total, no profile
    phys = sorted(glob.glob(str(REPO / PHYSICS_GLOB)))
    phys_total = None
    if phys:
        g = pd.read_csv(phys[0])
        row = g[(g["lt"] == ECO_LT) & (g["date"] == ECO_DATE)]
        if len(row):
            phys_total = float(row.iloc[0]["model_LAI"])
    print(f"  [pred] {PHYSICS_LABEL:14s} synthetic      - | real {phys_total:6.2f}")

    # ---- the one real cube drawn as a 3D volume ----
    sys.path.insert(0, str(REPO / "src"))
    from ml_lidar_lai.validation.eval import run_inference

    vol_rel = dict((l, r) for l, _, r in MODELS)[VOLUME_MODEL]
    run = RUNS / vol_rel
    eco_dir = next(run.glob("ecosense_validation_*"))
    eco_cfg = yaml.safe_load((eco_dir / "ecosense_config_resolved.yaml").read_text())
    samp = _eco_samples_dir(eco_cfg)
    files = sorted(glob.glob(str(samp / f"{ECO_LT}_{ECO_DATE}__*.npz")))
    if not files:
        raise FileNotFoundError(f"no ECOSENSE samples for {ECO_LT} {ECO_DATE} under {samp}")

    cfg = yaml.safe_load((run / "config_resolved.yaml").read_text())
    # batch 32 peaks near 18 GB of VRAM in PointNet++'s ball-query sort; 8 keeps
    # the pass under ~6 GB so it can share a GPU with someone else's job.
    cfg.setdefault("eval", {})["batch_size"] = 8
    cfg["eval"]["num_workers"] = 8
    df = run_inference(sample_files=files, cfg=cfg, checkpoint=str(run / "best.pt"),
                       device=device)
    meta = [np.load(samp / f"{s}.npz") for s in df["sample_id"]]
    np.savez(cache / "pred_real_volume.npz",
             profile=np.stack(df["pred_profile"].to_numpy()).astype(np.float32),
             origin=np.array([m_["prediction_origin_world"][:2] for m_ in meta], np.float32),
             ground_z=np.array([float(m_["sample_ground_z_world"]) for m_ in meta], np.float32))
    print(f"  [pred] {VOLUME_MODEL} volume: {len(files)} columns of {ECO_LT} {ECO_DATE}")

    # the real cube's returns, in the trap-local frame the samples use
    import laspy
    cube = (Path(eco_cfg["ecosense"]["cubes_root"]) /
            f"clipped_cubes_{ECO_DATE.replace('-', '_')}" /
            eco_cfg["ecosense"]["cube_filename_template"].format(lt=ECO_LT))
    las = laspy.read(cube)
    P = np.c_[np.asarray(las.x) - float(meta[0]["lt_easting"]),
              np.asarray(las.y) - float(meta[0]["lt_northing"]),
              np.asarray(las.z)].astype(np.float32)
    np.savez(cache / "pc_real.npz", xyz=P)

    gt = pd.read_csv(eco_dir / "predictions_vs_groundtruth.csv")
    row = gt[(gt["lt"] == ECO_LT) & (gt["date"] == ECO_DATE)]
    ref = {}
    if len(row):
        for k in ("LTLAI", "DHPLAI"):
            v = row.iloc[0].get(k)
            if v is not None and np.isfinite(v):
                ref[k] = float(v)
    if phys_total is not None:
        ref["physics_total"] = phys_total
    (cache / "field_reference.json").write_text(json.dumps(ref, indent=2))
    print(f"  [pred] field reference {ECO_LT} {ECO_DATE}: {ref}")


def _eco_samples_dir(eco_cfg: dict) -> Path:
    root = Path(eco_cfg["output_root"])
    if not root.is_dir():   # recorded on another machine: the ECOSENSE folder of configs/ecosense.yaml here
        import yaml

        root = REPO / yaml.safe_load((REPO / "configs" / "ecosense.yaml").read_text())["output_root"]
    cands = sorted(root.glob("samples_*/samples"))
    if not cands:
        raise FileNotFoundError(f"no ECOSENSE samples directory under {root}")
    for c in cands:                      # prefer the ground-cut set the runs use
        if "gridcut" in c.parent.name:
            return c
    return cands[0]


# the full synthetic inventory of panels a and b (dataset v1/all_stands); a generator of another version
# overrides dataset_facts (scripts/make_paper_v2_docs.py --full-inventory)
FULL_INVENTORY = "v1/all_stands"


def dataset_facts(dataset: str) -> dict:
    """Stand counts and the split, straight from splits.json."""
    sp = SD.splits(SD.dataset(dataset))
    st = sp["stands"]
    allf = [f for v in sp["files"].values() for f in v]
    base = [f for f in allf if "__thin" not in f and "__rot" not in f]
    n_files = sp["n_files_per_split"]
    # The foliation-limited dataset is a SUBSET of a larger synthetic inventory,
    # and the two describe different stages: everything up to and including the
    # column sampling (panels a-d) happens over the whole inventory, and only
    # the training set (panel e) is restricted to the foliation subset.
    n_all, n_all_samples = None, None
    full = SD.dataset(FULL_INVENTORY)
    if full.splits_file.exists():
        fsp = SD.splits(full)
        n_all = int(fsp["n_stands"])
        n_all_samples = int(sum(fsp["n_files_per_split"].values()))
    return dict(n_stands=int(sp["n_stands"]), n_all_stands=n_all,
                n_all_samples=n_all_samples,
                n_train=len(st["train"]), n_val=len(st.get("val", [])),
                n_test=len(st["test"]),
                # base = distinct column locations; the total is 9x larger
                # because of the offline rotation/thinning variants
                n_samples=len(base), n_samples_augmented=len(allf),
                n_test_samples=int(n_files["test"]))


def ecosense_counts() -> tuple[int, int]:
    """(scored stand observations, column samples) carrying a field reference.

    The figure calls these "stands" on both sides, matching its own
    "Stand LAI = mean LAI of all stand column samples": a stand here is one
    aggregation unit, a synthetic stand or one ECOSENSE trap on one date.

    not every acquisition. The site was flown on 38 dates over 15 traps, so the
    prediction bundle holds 570 trap-dates, but 195 of those have no field
    measurement of any kind: the litter traps and the paired photographs cover
    60 trap-dates each, and the harmonized DHP series, the longest of the three,
    covers 375. Reporting 570 beside a prediction-versus-reference panel counts
    acquisitions the comparison never scored, so the count is taken over the
    HDHP series, which is the largest set with a reference.
    """
    import pandas as pd
    rel = dict((lab, r) for lab, _, r in MODELS)[VOLUME_MODEL]
    base = sorted((RUNS / rel).glob("ecosense_validation_*"))
    if not base:
        return (0, 0)
    d = base[0]
    per = d / "predictions_per_lt_date.csv"
    ref = d / "predictions_vs_harmonized_dhp_uncalibrated.csv"
    if not (per.exists() and ref.exists()):
        return (0, 0)
    p_df = pd.read_csv(per)
    r_df = pd.read_csv(ref)
    keep = r_df.loc[r_df["HDHP_sub"].notna(), ["lt", "date"]]
    m = p_df.merge(keep, on=["lt", "date"], how="inner")
    return (int(len(m)), int(m["n_samples"].sum()))


# ==========================================================================
# 3D renders
# ==========================================================================
def _plotter(size):
    """Off-screen plotter pinned to the chosen GPU.

    VTK reaches the GPU through EGL here (``vtkEGLRenderWindow``) and defaults
    to EGL device 0. The ``VTK_DEFAULT_EGL_DEVICE_INDEX`` environment variable
    is silently ignored by this build, so the index is set on the render window
    itself, before the context is created.
    """
    import pyvista as pv
    pv.OFF_SCREEN = True
    p = pv.Plotter(off_screen=True, window_size=size)
    rw = p.ren_win
    if hasattr(rw, "SetDeviceIndex"):
        try:
            rw.SetDeviceIndex(int(GPU))
        except Exception:                # software fallback: not worth failing on
            pass
    p.set_background("white")
    return p


def _shoot(p, path, focal, dirv, dist, zoom=1.0, parallel=None):
    dirv = np.asarray(dirv, float)
    dirv = dirv / np.linalg.norm(dirv)
    p.camera.focal_point = tuple(focal)
    p.camera.position = tuple(np.asarray(focal, float) + dirv * dist)
    p.camera.up = (0, 0, 1)
    if parallel is not None:
        p.camera.enable_parallel_projection()
        p.camera.parallel_scale = float(parallel)
    else:
        p.camera.zoom(zoom)
    p.enable_anti_aliasing("ssaa")
    p.screenshot(str(path), transparent_background=True)


def _ground(center, size, z=0.0):
    import pyvista as pv
    return pv.Plane(center=(center[0], center[1], z), direction=(0, 0, 1),
                    i_size=size, j_size=size)


def _add_mesh_actors(p, xyz, tri, cat):
    """Add the stand mesh, one actor per material category, back to front."""
    import pyvista as pv
    col = {CAT_STEM: "#6b563c", CAT_TWIG: "#5d4a30",
           CAT_FRUIT: "#7d6440", CAT_LEAF: "#4c7a35"}
    for c in (CAT_STEM, CAT_TWIG, CAT_FRUIT, CAT_LEAF):
        m = cat == c
        if not m.any():
            continue
        t = tri[m]
        faces = np.empty((len(t), 4), np.int32)
        faces[:, 0] = 3
        faces[:, 1:] = t
        p.add_mesh(pv.PolyData(xyz, faces.ravel()), color=col[c],
                   ambient=0.30, diffuse=0.80, specular=0.02)
        del t, faces


def render_mesh(cache: Path, out: Path, size=(1400, 1350)) -> None:
    d = np.load(cache / "mesh_cache.npz")
    xyz, tri, cat = d["xyz"], d["tri"], d["cat"]
    p = _plotter(size)
    ctr = xyz.mean(0)
    p.add_mesh(_ground(ctr, 23), color="#e9e3d5", ambient=0.65, diffuse=0.35)
    _add_mesh_actors(p, xyz, tri, cat)
    _shoot(p, out, (ctr[0], ctr[1], 8.0), CAM_DIR, CAM_DIST, zoom=PANEL_ZOOM)


def render_stand_wide(cache: Path, out: Path, size=(1400, 1500)) -> dict:
    """Panel b's backdrop: the same mesh under a *parallel* projection.

    Returns the world extent the image covers, so the composer can imshow it in
    meters and place the UAV, the flight lines and the 60 m dimension at true
    scale. A parallel projection is what makes that possible — under
    perspective, a meter near the camera and a meter at the stand are different
    numbers of pixels and nothing could be measured off the panel.
    """
    d = np.load(cache / "mesh_cache.npz")
    xyz, tri, cat = d["xyz"], d["tri"], d["cat"]
    p = _plotter(size)
    ctr = xyz.mean(0)
    # a generous flat ground: the synthetic stands sit on a flat plane, and the
    # 60 m altitude in panel b is referenced to exactly this surface
    p.add_mesh(_ground(ctr, 70), color="#e9e3d5", ambient=0.68, diffuse=0.32)
    _add_mesh_actors(p, xyz, tri, cat)
    # horizontal view direction: no vertical foreshortening, so heights measure
    dirv = np.array([0.62, -0.78, 0.0])
    focal = (ctr[0], ctr[1], WIDE_HALF_H * 0.52)
    _shoot(p, out, focal, dirv, 160.0, parallel=WIDE_HALF_H * 0.52)
    aspect = size[0] / size[1]
    half_h = WIDE_HALF_H * 0.52
    return dict(z0=focal[2] - half_h, z1=focal[2] + half_h,
                x0=-half_h * aspect, x1=half_h * aspect)


def render_cloud(cache: Path, out: Path, size=(1500, 1400)) -> None:
    import pyvista as pv
    d = np.load(cache / "pc.npz")
    P = d["xyz"]
    p = _plotter(size)
    ctr = P.mean(0)
    # the ground surface itself: the returns below 1 m were cut by the ground
    # filter, so without the plane the cloud floats over nothing
    p.add_mesh(_ground(ctr, 23), color="#e9e3d5", ambient=0.65, diffuse=0.35)
    cl = pv.PolyData(P)
    cl["z"] = P[:, 2]
    p.add_mesh(cl, scalars="z", cmap=CLOUD_CMAP, clim=STAND_CLOUD_CLIM, point_size=1.4,
               show_scalar_bar=False)
    _shoot(p, out, (ctr[0], ctr[1], 8.0), CAM_DIR, CAM_DIST, zoom=PANEL_ZOOM)


def _agg_voxels(a, k):
    """Sum k x k x k blocks of the 1 m grid. Leaf area is conserved exactly.

    The tail is zero-padded rather than trimmed, so a stand whose grid is not
    a multiple of k keeps all of its leaf area instead of silently dropping
    the top slice. Blocks start at index 0, which is what aligns them with the
    sampling grid: sample extraction also strides from the stand's minimum
    voxel, and the z bins are anchored at world z = 0 (the zarr origin's z).
    """
    if k <= 1:
        return a
    b = np.pad(a, [(0, (-s) % k) for s in a.shape], mode="constant")
    nx, ny, nz = [s // k for s in b.shape]
    return b.reshape(nx, k, ny, k, nz, k).sum(axis=(1, 3, 5))


def _label_voxels(cache: Path):
    """The stand's leaf area as the labels see it: ground-zeroed, at VOX_M.

    Returns (leaf_area, origin, res). Verified against the pipeline: for the
    featured column this reproduces the stored ``profile_partial_lai`` of
    that sample exactly, bin for bin.
    """
    v = np.load(cache / "voxels.npz")
    la, org, res = v["leaf_area"], v["origin"], float(v["resolution"])
    k_zero = int(np.floor((GROUND_ZMIN_M - float(org[2])) / res))
    if k_zero > 0:
        la = la.copy()
        la[:, :, :k_zero] = 0.0
    return _agg_voxels(la, int(round(VOX_M / res))), org, VOX_M


def _stand_voxel_grid(cache: Path):
    """The stand's voxel grid at VOX_M, carrying partial LAI per cell.

    Read at the zarr's 1 m and aggregated to VOX_M here -- see that constant
    for why the figure shows the aggregate rather than the stored grid.

    Leaf area is stored per cell in m^2; a cell's footprint is res x res, so
    partial LAI is the ratio of the two. At VOX_M a cell of this grid is
    exactly one entry of the profile the model predicts for that column.
    """
    import pyvista as pv
    la, org, res = _label_voxels(cache)
    nx, ny, nz = la.shape
    g = pv.ImageData(dimensions=(nx + 1, ny + 1, nz + 1),
                     spacing=(res, res, res),
                     origin=(float(org[0]), float(org[1]), 0.0))
    g.cell_data["lai"] = (la / (res * res)).ravel(order="F")
    return g, res


def render_gt_voxels(cache: Path, out: Path, size=(1400, 1350)) -> None:
    """Left half of the co-alignment panel: the exact LAI label, voxelized."""
    import pyvista as pv
    g, res = _stand_voxel_grid(cache)
    # threshold above the near-empty cells: drawn at the very light end they
    # look like hollow shells bridging the canopy rather than like low LAI
    occ = g.threshold(LAI_CLIM[0], scalars="lai")
    p = _plotter(size)
    ctr = np.array(occ.center)
    p.add_mesh(_ground((ctr[0], ctr[1]), 23), color="#e9e3d5",
               ambient=0.65, diffuse=0.35)
    p.add_mesh(occ, scalars="lai", cmap=LAI_CMAP, clim=LAI_CLIM,
               show_scalar_bar=False, show_edges=True, edge_color="#54633f",
               line_width=0.8)
    _shoot(p, out, (ctr[0], ctr[1], 8.0), CAM_DIR, CAM_DIST, zoom=PANEL_ZOOM)


def render_cloud_grid(cache: Path, out: Path, size=(1400, 1350)) -> None:
    """The returns inside the full VOX_M grid the labels are defined on.

    Drawing only the occupied cells would show a ragged shell and hide what the
    grid actually is. The grid drawn here is the stand's z-projected footprint, every
    column of it filled from the ground to the tallest occupied cell, so the
    reader sees the regular lattice the labels are defined on and the cloud
    sitting inside it.
    """
    import pyvista as pv
    d = np.load(cache / "pc.npz")
    P = d["xyz"]
    g, res = _stand_voxel_grid(cache)
    nx, ny, nz = [n - 1 for n in g.dimensions]
    lai = np.asarray(g.cell_data["lai"], dtype=float).reshape((nx, ny, nz), order="F")

    # columns that hold any leaf area at all: the footprint of the stand
    col = (lai > 0.01).any(axis=2)
    ztop = int(np.argwhere((lai > 0.01).any(axis=(0, 1))).max()) + 1
    full = np.full((nx, ny, nz), np.nan, dtype=float)
    full[col[:, :, None] & (np.arange(nz)[None, None, :] < ztop)] = 1.0

    grid = pv.ImageData(dimensions=g.dimensions, spacing=g.spacing, origin=g.origin)
    grid.cell_data["on"] = full.ravel(order="F")
    lattice = grid.threshold(0.5, scalars="on")

    p = _plotter(size)
    ctr = np.array(lattice.center)
    p.add_mesh(_ground((ctr[0], ctr[1]), 23), color="#e9e3d5",
               ambient=0.65, diffuse=0.35)
    p.add_mesh(lattice, style="wireframe", color="#6d7f93", line_width=2.6,
               opacity=0.75, show_scalar_bar=False)
    cl = pv.PolyData(P)
    cl["z"] = P[:, 2]
    p.add_mesh(cl, scalars="z", cmap=CLOUD_CMAP, clim=STAND_CLOUD_CLIM, point_size=2.6,
               show_scalar_bar=False)
    _shoot(p, out, (ctr[0], ctr[1], 8.0), CAM_DIR, CAM_DIST, zoom=PANEL_ZOOM)


def render_sample(cache: Path, out: Path, size=(1200, 1450)) -> None:
    """The column sample: context window, prediction footprint, voxel labels.

    At VOX_M the 2 m prediction footprint is exactly one voxel wide, so the
    labels inside it draw as a single stack of cubes -- one cube per entry of
    the profile the model predicts for this column.
    """
    import pyvista as pv
    s = np.load(cache / "sample.npz")
    la, org, res = _label_voxels(cache)
    co, po = s["context_origin"], s["pred_origin"]
    # the prediction origin is a whole number of VOX_M steps from the grid
    # origin (ip0 = ic0 + pad_xy, both even), so these indices are exact
    ix = int(round((po[0] - org[0]) / res))
    iy = int(round((po[1] - org[1]) / res))
    npred = max(1, int(round(PRED_M / res)))
    sub = la[ix:ix + npred, iy:iy + npred, :]
    nz = la.shape[2]
    ztop = nz * res                      # meters, not a cell count

    p = _plotter(size)
    p.add_mesh(_ground((co[0] + 3, co[1] + 3), 8.5), color="#eae4d6",
               ambient=0.65, diffuse=0.35)
    # the context returns carry a panel-b legend entry, so they have to be
    # visible: bigger and more opaque than a background scatter
    p.add_mesh(pv.PolyData(s["points"]), color=C_RETURNS, point_size=3.0,
               opacity=0.85, show_scalar_bar=False)
    g = pv.ImageData(dimensions=(npred + 1, npred + 1, nz + 1),
                     spacing=(res, res, res), origin=(po[0], po[1], 0.0))
    # Raw leaf area on its own auto scale, deliberately -- do not "fix" this
    # onto LAI_CLIM to match panels a and d. This panel shows the sampling
    # geometry (what a context window, a footprint and a labeled column are),
    # not LAI magnitudes, and it carries no color bar of its own. On the
    # shared 0-3 ramp the featured column is genuinely pale (0.045-1.063
    # partial LAI, i.e. 0.09-0.34 of the ramp), so the cells wash out and
    # the structure the panel exists to show stops reading.
    #
    # The emptiness cut is a density, so it scales with the cell volume: at
    # 1 m it dropped cells under 0.01 m^2, and a VOX_M cell is (VOX_M)^3 times
    # the volume. Leaving it at 0.01 would keep near-empty cells that the 1 m
    # version discarded, and the column would gain a hollow shell.
    g.cell_data["leaf_area"] = sub.ravel(order="F")
    p.add_mesh(g.threshold(0.01 * (res / 1.0) ** 3, scalars="leaf_area"),
               scalars="leaf_area",
               cmap=LAI_CMAP, show_scalar_bar=False, show_edges=True,
               edge_color="#54633f", line_width=0.8)
    # Line widths are applied before the SSAA downsampling (~2.3x) and the
    # render is shrunk another ~3.7x into its panel: 7-8 printed at ~0.5 pt,
    # 46-50 at ~1.3 pt (too heavy); 34-37 prints at ~0.9 pt, beside 1.4 pt
    # legend lines.
    p.add_mesh(pv.Box(bounds=(co[0], co[0] + CONTEXT_M, co[1], co[1] + CONTEXT_M, 0, ztop)),
               style="wireframe", color=C_CONTEXT, line_width=34.0)
    p.add_mesh(pv.Box(bounds=(po[0], po[0] + PRED_M, po[1], po[1] + PRED_M, 0, ztop)),
               style="wireframe", color=C_FOOTPRINT, line_width=37.0)
    # at zoom 1.2 the column fills only ~64 % of the canvas in each
    # direction, so the panel shows a small picture inside a big white box
    _shoot(p, out, (co[0] + 3, co[1] + 3, ztop * 0.46), SAMPLE_CAM_DIR,
           SAMPLE_CAM_DIST, zoom=SAMPLE_CAM_ZOOM)


def _lai_volume(org_xy, prof, z0, pred_m=PRED_M, pred_z=PRED_Z):
    """Regular ImageData over the column origins; cell value = partial LAI."""
    import pyvista as pv
    x0, y0 = org_xy[:, 0].min(), org_xy[:, 1].min()
    nx = int(round((org_xy[:, 0].max() - x0) / pred_m)) + 1
    ny = int(round((org_xy[:, 1].max() - y0) / pred_m)) + 1
    nz = prof.shape[1]
    vals = np.full((nx, ny, nz), np.nan, np.float32)
    for k in range(len(org_xy)):
        i = int(round((org_xy[k, 0] - x0) / pred_m))
        j = int(round((org_xy[k, 1] - y0) / pred_m))
        vals[i, j, :] = prof[k]
    g = pv.ImageData(dimensions=(nx + 1, ny + 1, nz + 1),
                     spacing=(pred_m, pred_m, pred_z), origin=(x0, y0, z0))
    g.cell_data["lai"] = vals.ravel(order="F")
    return g


def canopy_cap(prof, z0, q=0.99):
    """Height (world z) below which fraction ``q`` of the column LAI sits."""
    mean = np.asarray(prof).mean(0)
    tot = mean.sum()
    if tot <= 0:
        return z0 + prof.shape[1] * PRED_Z
    nz = np.nonzero(np.cumsum(mean) >= q * tot)[0]
    k = int(nz[0]) + 1 if nz.size else prof.shape[1]
    return z0 + k * PRED_Z


def _mask_cells(g, z_cap=None, disc_radius=None):
    """Blank cells outside the canopy cap or the buffer disc.

    clip_box and extract_cells both cut the grid, and a cut hexahedron is
    rendered as triangles, which draws facets on the ECOSENSE disc. Setting a
    cell's value to NaN and letting threshold drop it instead
    leaves every surviving cell a whole cube, so the volume reads as voxels at
    every angle while still being a disc rather than a box.
    """
    v = np.asarray(g.cell_data["lai"], dtype=float).copy()
    cc = g.cell_centers().points
    if z_cap is not None:
        v[cc[:, 2] > z_cap] = np.nan
    if disc_radius is not None:
        b = np.array(g.bounds).reshape(3, 2)
        cx, cy = b[0].mean(), b[1].mean()
        v[np.hypot(cc[:, 0] - cx, cc[:, 1] - cy) > disc_radius] = np.nan
    g.cell_data["lai"] = v
    return g


def render_cloud_only(points, out, cam_ext, z0=0.0, z_cap=None, disc_radius=None,
                      size=(1200, 1350), zoom=1.10):
    """The returns a prediction was made from, framed exactly like its volume.

    Shares the camera and the disc clip with render_volume so the pair reads as
    one operation: this cloud goes in, that voxel column comes out.
    """
    import pyvista as pv
    P = np.asarray(points)
    if z_cap is not None:
        P = P[P[:, 2] <= z_cap]
    cx, cy = P[:, 0].mean(), P[:, 1].mean()
    if disc_radius is not None:
        P = P[np.hypot(P[:, 0] - cx, P[:, 1] - cy) <= disc_radius]
    p = _plotter(size)
    cl = pv.PolyData(P)
    cl["z"] = P[:, 2] - z0
    p.add_mesh(cl, scalars="z", cmap=CLOUD_CMAP, clim=CLOUD_CLIM,
               point_size=1.6, show_scalar_bar=False)
    ctr = P.mean(0)
    _shoot(p, out, (ctr[0], ctr[1], P[:, 2].min() + np.ptp(P[:, 2]) * 0.40),
           (0.60, -0.68, 0.40), float(cam_ext) * 2.3, zoom=zoom)


def render_volume(org, prof, z0, points, out, clim, cam_ext, z_cap=None,
                  disc_radius=None, size=(1200, 1350), zoom=1.10):
    """One predicted-LAI volume.

    ``cam_ext`` is the world size the camera is framed for, and is deliberately
    the same for every volume in the figure: distance is otherwise proportional
    to each volume's own extent, which silently renders a 20 m synthetic stand
    at 2.5x the voxel size of a 50 m real cube and invites the reader to compare
    two different scales. ``z_cap`` drops the near-empty bins above the canopy,
    which would otherwise stretch the real volume to 50 m.
    """
    import pyvista as pv
    g = _mask_cells(_lai_volume(org, prof, z0), z_cap=z_cap,
                    disc_radius=disc_radius)
    vol = g.threshold(clim[0], scalars="lai")
    p = _plotter(size)
    if points is not None and len(points):
        # Clip the context cloud to the predicted volume. The real cube is
        # 28 x 28 m while its prediction grid is 22 x 22 m, so the unclipped
        # cloud is the widest thing in the scene and it, not the voxels, ends
        # up setting the framing — and then runs off the edge of the canvas.
        b = np.array(vol.bounds).reshape(3, 2)
        keep = ((points[:, 0] >= b[0, 0]) & (points[:, 0] <= b[0, 1]) &
                (points[:, 1] >= b[1, 0]) & (points[:, 1] <= b[1, 1]))
        if z_cap is not None:
            keep &= points[:, 2] <= z_cap
        if disc_radius is not None:
            keep &= np.hypot(points[:, 0] - np.mean(b[0]),
                             points[:, 1] - np.mean(b[1])) <= disc_radius
        points = points[keep]
        p.add_mesh(pv.PolyData(points), color="#9aa5ae", point_size=1.0,
                   opacity=0.30, show_scalar_bar=False)
    p.add_mesh(vol, scalars="lai", cmap=LAI_CMAP, clim=clim, show_scalar_bar=False,
               show_edges=True, edge_color="#54633f", line_width=0.8, opacity=1.0)
    b = np.array(vol.bounds).reshape(3, 2)
    ctr = b.mean(1)
    _shoot(p, out, (ctr[0], ctr[1], b[2, 0] + (b[2, 1] - b[2, 0]) * 0.40),
           (0.60, -0.68, 0.40), float(cam_ext) * 2.3, zoom=zoom)


# Which 3D renders exist, and what each costs. Panels a and b are the only
# expensive ones: they draw all 176 M triangles, so each needs ~30 GB of RAM,
# a GPU and tens of seconds. Everything else is a second or two. Keeping them
# separately selectable is what makes iterating on the figure cheap — most
# edits are layout or text and need no render at all.
RENDER_KEYS = ("mesh", "wide", "cloud", "gtvox", "cloudgrid", "sample", "volumes")


def render_all(cache: Path, only: set[str] | None = None) -> None:
    """Render the 3D panels. ``only`` selects a subset of RENDER_KEYS."""
    todo = set(RENDER_KEYS) if not only else set(only)
    unknown = todo - set(RENDER_KEYS)
    if unknown:
        raise SystemExit(f"unknown render key(s) {sorted(unknown)}; "
                         f"choose from {list(RENDER_KEYS)}")

    if "mesh" in todo:
        print("  [render] full mesh (panel a) — expensive")
        render_mesh(cache, cache / "p_mesh.png")
    if "wide" in todo:
        print("  [render] full mesh, parallel projection (panel b) — expensive")
        extent = render_stand_wide(cache, cache / "p_wide.png")
        (cache / "wide_extent.json").write_text(json.dumps(extent, indent=2))
    if "cloud" in todo:
        print("  [render] cloud")
        render_cloud(cache, cache / "p_cloud.png")
    if "gtvox" in todo:
        print("  [render] voxelized LAI ground truth")
        render_gt_voxels(cache, cache / "p_gtvox.png")
    if "cloudgrid" in todo:
        print("  [render] point cloud on the same voxel grid")
        render_cloud_grid(cache, cache / "p_cloudgrid.png")
    if "sample" in todo:
        print("  [render] sample (panel d)")
        render_sample(cache, cache / "p_sample.png")
    if "volumes" in todo:
        clim = LAI_CLIM
        sv = np.load(cache / "pred_syn_volume.npz")
        rv = np.load(cache / "pred_real_volume.npz")
        rz0 = float(rv["ground_z"].mean())
        caps = (canopy_cap(sv["pred"], 0.0), canopy_cap(rv["profile"], rz0))
        # One camera scale for both, so a 2 m voxel is the same size in each.
        # It has to be the bounding-box diagonal, not the longest side: the view
        # is oblique, so a 22 x 22 x 28 m cube presents ~42 m to the camera and
        # framing it for 28 m silently crops it against the render window.
        def _diag(org, prof, z0, cap):
            v = _mask_cells(_lai_volume(org, prof, z0), z_cap=cap).threshold(
                clim[0], scalars="lai")
            b = np.array(v.bounds).reshape(3, 2)
            return float(np.linalg.norm(b[:, 1] - b[:, 0]))
        cam_ext = max(_diag(sv["origin"], sv["pred"], 0.0, caps[0]),
                      _diag(rv["origin"], rv["profile"], rz0, caps[1]))
        print(f"  [render] volumes (panel f): shared camera extent {cam_ext:.1f} m "
              f"(max bounding diagonal), canopy caps "
              f"{caps[0] - 0.0:.0f} m / {caps[1] - rz0:.0f} m above ground")
        syn_pc = np.load(cache / "pc_pred.npz")["xyz"]
        real_pc = np.load(cache / "pc_real.npz")["xyz"]
        render_volume(sv["origin"], sv["pred"], 0.0, syn_pc,
                      cache / "p_vol_syn.png", clim, cam_ext, z_cap=caps[0],
                      size=(1050, 1400))
        render_volume(rv["origin"], rv["profile"], rz0, real_pc,
                      cache / "p_vol_real.png", clim, cam_ext, z_cap=caps[1],
                      disc_radius=BUFFER_R, size=(1050, 1400))
        # the input side of each pair, same camera and same clip
        render_cloud_only(syn_pc, cache / "p_pc_syn.png", cam_ext, z_cap=caps[0],
                          size=(1050, 1400))
        render_cloud_only(real_pc, cache / "p_pc_real.png", cam_ext, z0=rz0,
                          z_cap=caps[1], disc_radius=BUFFER_R, size=(1050, 1400))
        np.save(cache / "clim.npy", np.array(clim))

    missing = [n for n in ("p_mesh.png", "p_wide.png", "p_cloud.png", "p_sample.png",
                           "p_gtvox.png", "p_cloudgrid.png",
                           "p_pc_syn.png", "p_pc_real.png",
                           "p_vol_syn.png", "p_vol_real.png", "clim.npy",
                           "wide_extent.json")
               if not (cache / n).exists()]
    if missing:
        raise SystemExit(f"cannot compose: {missing} not in the cache. Run without "
                         f"--only (or with the matching key) at least once.")


# ==========================================================================
# composition
# ==========================================================================
def compose(cache: Path, outdir: Path, dataset: str) -> None:
    """The pipeline as five framed panels joined by equal arrows.

    No letters and no background fills: a thin frame delimits each panel and a
    plain heading names it. Generation, voxelization and labeling share one
    frame, because they are one operation on one stand at one scale; the rest
    follow as a serpentine so every connector is the same length.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.image import imread
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

    facts = dataset_facts(dataset)
    M = dict(np.load(cache / "pred_models.npz", allow_pickle=True))
    keep = np.array([str(g) not in EXCLUDED_GROUPS and str(lab) not in EXCLUDED_MODELS
                     for g, lab in zip(M["groups"], M["labels"])])
    for k in ("labels", "groups", "syn_profile", "syn_total",
              "real_profile", "real_total"):
        M[k] = M[k][keep]
    clim = tuple(np.load(cache / "clim.npy"))
    ref = json.loads((cache / "field_reference.json").read_text())

    FW, FH = 7.20, 9.45
    fig = plt.figure(figsize=(FW, FH), dpi=300)
    fig.patch.set_facecolor("white")

    GAP = 0.030
    # a horizontal gap has to be wider than a vertical one to look the same:
    # the figure is taller than it is wide, so equal fractions are unequal mm
    GAP_H = GAP * FH / FW
    PAD = 0.009                    # inner margin between a frame and its content
    ASPECT = FW / FH
    IMG_AR = 1350 / 1400

    def img_h(w):
        return w * IMG_AR * ASPECT

    def frame(rect):
        fig.add_artist(FancyBboxPatch(
            (rect[0], rect[1]), rect[2], rect[3],
            boxstyle="round,pad=0.003,rounding_size=0.008",
            transform=fig.transFigure, fc="none", ec="#c2c2c2", lw=0.8,
            zorder=-5))

    def ax_in(rect):
        a = fig.add_axes(rect)
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
        a.set_facecolor("none")
        return a

    def show(a, png):
        a.imshow(imread(png))

    def title(x, y, txt, ha="left"):
        # panel headings a) to e) in bold (2026-12-10)
        fig.text(x, y, txt, fontsize=FS_TITLE, ha=ha, va="top", color=INK, fontweight="bold")

    def small(x, y, txt, ha="center"):
        fig.text(x, y, txt, fontsize=FS_CAP, ha=ha, va="center", color=MUTED)

    def arrow(x0, y0, x1, y1, lw=1.3):
        fig.patches.append(FancyArrowPatch(
            (x0, y0), (x1, y1), transform=fig.transFigure, arrowstyle="-|>",
            mutation_scale=12, lw=lw, color="#8a8a8a", zorder=6))

    def note(x, y, txt, ha="left"):
        fig.text(x, y, txt, fontsize=FS_CAP, ha=ha, va="center", color=INK)

    LM, RM = 0.030, 0.970
    FULL = RM - LM

    n_all_stands = facts["n_all_stands"] or facts["n_stands"]
    n_all_samples = facts["n_all_samples"] or facts["n_samples_augmented"]

    # ============ panel 1: generation, voxelization and labeling ========= #
    W = 0.248
    HI = img_h(W)
    P1_H = PAD + 0.019 + 0.021 + HI + 0.030 + PAD
    P1_TOP = 0.988
    P1 = [LM, P1_TOP - P1_H, FULL, P1_H]
    frame(P1)
    title(LM + PAD, P1_TOP - PAD,
          "a) Synthetic point cloud generation and voxelization "
          "with mesh-derived LAI labels")

    inner = (FULL - 2 * PAD - 3 * W) / 2
    x1 = LM + PAD
    x2 = x1 + W + inner
    x3 = x2 + W + inner
    y_img = P1[1] + PAD + 0.026
    ax_mesh = ax_in([x1, y_img, W, HI]); show(ax_mesh, cache / "p_mesh.png")
    ax_pc = ax_in([x2, y_img, W, HI]); show(ax_pc, cache / "p_cloudgrid.png")
    ax_gt = ax_in([x3, y_img, W, HI]); show(ax_gt, cache / "p_gtvox.png")
    y_sub = P1[1] + PAD + 0.014
    # two lines: the full sentence does not fit the width of one render, and on
    # one line it runs under the neighboring caption
    small(x1 + W / 2, y_sub,
          f"LiDAR simulations (HELIOS++) on {n_all_stands}")
    small(x1 + W / 2, y_sub - 0.014, "synthetic forest stands (The Grove)")
    small(x2 + W / 2, y_sub, "synthetic point clouds,")
    small(x2 + W / 2, y_sub - 0.014, f"{VOX_M:.0f}\u2009m-voxelized")
    small(x3 + W / 2, y_sub, "LAI labels,")
    small(x3 + W / 2, y_sub - 0.014, f"{VOX_M:.0f}\u2009m-voxelized")

    # The UAV sits low over the canopy and its rays are short: at 60 m to scale
    # the aircraft would be off the panel and the space between would be empty.
    # The dimension is therefore explicitly not to scale, and says so in the caption.
    uav_w = 0.062
    uav_x = x1 + W * 0.50 - uav_w / 2
    uav_y = y_img + HI * 0.80
    ax_uav = ax_in([uav_x, uav_y, uav_w, 0.034])
    if UAV_PHOTO.exists():
        ax_uav.imshow(imread(str(UAV_PHOTO)))
    ax_uav.set_axis_off()
    fig.text(uav_x + uav_w + 0.004, uav_y + 0.017, "L2 on DJI M300",
             fontsize=FS_KEY, ha="left", va="center", color=INK)
    rng = np.random.default_rng(5)
    cx = uav_x + uav_w * 0.44
    for t in np.linspace(-1.0, 1.0, 15) + 0.06 * rng.standard_normal(15):
        fig.add_artist(Line2D([cx, cx + t * W * 0.20], [uav_y, y_img + HI * 0.63],
                              color="#c98a2e", lw=0.35, alpha=0.45, zorder=2,
                              transform=fig.transFigure))
    y_ground = y_img + HI * 0.30
    xd = x1 + 0.008
    fig.patches.append(FancyArrowPatch(
        (xd, y_ground), (xd, uav_y + 0.002), transform=fig.transFigure,
        arrowstyle="<->", mutation_scale=6, lw=0.8, color=MUTED, zorder=6))
    fig.text(xd + 0.006, (y_ground + uav_y) / 2, f"{FLIGHT_AGL}\u2009m",
             fontsize=FS_KEY, ha="left", va="center", color=MUTED)

    # generation -> voxelization is a step; voxels and labels are two views of
    # the same grid, so they are joined by a plus rather than by an arrow
    ymid = y_img + HI / 2
    arrow(x1 + W + 0.003, ymid, x2 - 0.003, ymid, lw=1.0)
    fig.text((x2 + W + x3) / 2, ymid, "+", fontsize=13, ha="center",
             va="center", color="#8a8a8a")

    # the LAI key belongs to the labels render, so it sits directly above it
    cbw = W * 0.74
    cbx = x3 + (W - cbw) / 2
    _colorbar(fig, [cbx, y_img + HI + 0.002, cbw, 0.007], LAI_CMAP, clim, "",
              ticks=[clim[0], 1.0, 2.0, 3.0], ticklabels=["0", "1", "2", "3"],
              horizontal=True)
    fig.text(x3 + W / 2, y_img + HI + 0.012,
             "Partial LAI per voxel", fontsize=FS_CAP,
             ha="center", va="bottom", color=INK)
    # and the height key belongs to the point-cloud render, side by side with it
    _colorbar(fig, [x2 + (W - cbw) / 2, y_img + HI + 0.002, cbw, 0.007], CLOUD_CMAP,
              STAND_CLOUD_CLIM, "", ticks=[0, 5, 10, 15], horizontal=True)
    fig.text(x2 + W / 2, y_img + HI + 0.012, "Height [m]", fontsize=FS_CAP,
             ha="center", va="bottom", color=INK)

    # ============ panels 2 and 3: samples and methods ===================== #
    R2_TOP = P1[1] - GAP
    H2 = 0.172
    W_D = 0.430
    W_B = FULL - W_D - GAP_H
    P2 = [LM, R2_TOP - H2, W_B, H2]                       # samples, left
    xc = LM + W_B + GAP_H
    P3 = [xc, R2_TOP - H2, W_D, H2]                       # methods, right
    frame(P2); frame(P3)

    title(P2[0] + PAD, R2_TOP - PAD,
          f"b) {n_all_samples:,} synthetic column samples, "   # ", " not " over ": fits in bold
          f"{n_all_stands} stands")
    c_top = R2_TOP - PAD - 0.017
    # the LAI key lives in panel 1, beside the render it explains, so the
    # sample gets the whole height of this panel and the key sits beside it
    ax_s = ax_in([P2[0] + PAD, P2[1] + PAD, 0.158, c_top - P2[1] - PAD])
    show(ax_s, cache / "p_sample.png")
    _axis_triad(ax_s, SAMPLE_CAM_DIR)
    _sample_legend(fig, P2[0] + PAD + 0.176,
                   (c_top + P2[1] + PAD) / 2 + 0.040)

    title(P3[0] + PAD, R2_TOP - PAD, "c) Model groups and training")
    ax_m = ax_in([P3[0] + PAD, P3[1] + PAD, W_D - 2 * PAD, c_top - P3[1] - PAD])
    _draw_methods(ax_m)

    arrow(P2[0] + W_B / 2, P1[1] - 0.004, P2[0] + W_B / 2, R2_TOP + 0.004)
    arrow(P2[0] + W_B + 0.004, P2[1] + H2 / 2, P3[0] - 0.004, P3[1] + H2 / 2)

    # ============ panel 4: predictions ==================================== #
    R3_TOP = P3[1] - GAP
    H3 = 0.256
    P4 = [LM, R3_TOP - H3, FULL, H3]
    frame(P4)
    title(P4[0] + PAD, R3_TOP - PAD,
          "d) Predicted voxel LAI and vertical profile for synthetic and real data")

    # c -> d leaves the methods panel at its center; d -> e is aligned with
    # a -> b instead, at the center of the samples panel
    X_FLOW = P3[0] + W_D / 2
    X_LEFT = P2[0] + W_B / 2
    arrow(X_FLOW, P3[1] - 0.004, X_FLOW, R3_TOP + 0.004)

    e_top = R3_TOP - PAD - 0.022
    # the group key sits at the foot of the panel, so the profile axes have to
    # clear it and their own x label, or the two print on top of each other
    y_e = P4[1] + 0.010 + 0.015 + 0.024
    h_e = e_top - 0.036 - y_e
    n_plots, n_eco = ecosense_counts()

    # Both domains are laid out the same way: the cloud that went in, the
    # voxel column that came out, then the profile. The synthetic stand is 22 m
    # and the ECOSENSE column 28 m, so neither needs a stacked layout, and the
    # two sides read as one comparison.
    w_pc, w_vol, w_prof = 0.126, 0.138, 0.124
    G1, G2 = 0.010, 0.042          # cloud->voxel, and voxel->profile
    COL = w_pc + G1 + w_vol + G2 + w_prof
    xs = P4[0] + PAD
    xr = xs + COL + 0.040

    for x0, dom, pc, vol, prof, gt, sub in (
            (xs, "synthetic test data", "p_pc_syn.png", "p_vol_syn.png",
             M["syn_profile"], M["gt_profile"],
             f"{facts['n_test']} stands, {facts['n_test_samples']:,} column samples"),
            (xr, "real ECOSENSE data", "p_pc_real.png", "p_vol_real.png",
             M["real_profile"], None,
             f"{n_plots} stands, {n_eco:,} column samples")):
        fig.text(x0 + COL / 2, e_top, dom, fontsize=FS_TITLE, ha="center",
                 va="top", color=INK)
        small(x0 + COL / 2, e_top - 0.026, sub)
        a_pc = ax_in([x0, y_e, w_pc, h_e]); show(a_pc, cache / pc)
        a_vol = ax_in([x0 + w_pc + G1, y_e, w_vol, h_e]); show(a_vol, cache / vol)
        arrow(x0 + w_pc + 0.0005, y_e + h_e / 2, x0 + w_pc + G1 - 0.0015,
              y_e + h_e / 2, lw=1.0)
        # G2 is wider than G1 on purpose: the profile carries a rotated y label
        # that otherwise prints on top of the voxel column beside it
        _profile_ax(fig, [x0 + w_pc + G1 + w_vol + G2, y_e + 0.004, w_prof,
                          h_e - 0.004],
                    M["labels"], M["groups"], prof, gt)

    handles = [Line2D([], [], color=GROUP_COLOR[g], lw=1.4, label=g)
               for g in dict.fromkeys(str(x) for x in M["groups"])]
    handles.append(Patch(fc="#b7cfa6", ec="none",
                         label="true profile (synthetic data only)"))
    fig.legend(handles=handles, fontsize=FS_LEGEND, frameon=False, ncol=4,
               loc="center", bbox_to_anchor=(0.5, P4[1] + 0.010),
               handlelength=1.8, columnspacing=1.6, handletextpad=0.6)

    # ============ panel 5: totals ========================================= #
    R4_TOP = P4[1] - GAP
    H4 = R4_TOP - 0.012
    P5 = [LM, R4_TOP - H4, FULL, H4]
    frame(P5)
    title(P5[0] + PAD, R4_TOP - PAD,
          "e) Predicted stand LAI and comparison to reference labels")
    arrow(X_LEFT, P4[1] - 0.004, X_LEFT, R4_TOP + 0.004)
    note(X_LEFT + 0.013, (P4[1] + R4_TOP) / 2,
         "Stand LAI = mean LAI of all stand column samples")

    y_t = P5[1] + 0.030
    h_t = R4_TOP - PAD - 0.036 - y_t
    _totals_ax(fig, [0.148, y_t, 0.318, h_t], [0.570, y_t, 0.386, h_t], M, ref)

    stem = outdir / "fig_methods_overview"
    for ext in ("pdf", "png"):
        fig.savefig(f"{stem}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    print("wrote", f"{stem}.{{pdf,png}}")


def _colorbar(fig, rect, cmap, clim, label, ticks=None, ticklabels=None,
              horizontal=False):
    import matplotlib as mpl
    cax = fig.add_axes(rect)
    # cmap may be a name or an already-built Colormap: LAI_CMAP is constructed
    # in this module because it needs an alpha ramp, so it is not in the registry
    cm = mpl.colormaps[cmap] if isinstance(cmap, str) else cmap
    orient = "horizontal" if horizontal else "vertical"
    cb = mpl.colorbar.ColorbarBase(
        cax, cmap=cm, norm=mpl.colors.Normalize(*clim), orientation=orient)
    cb.outline.set_linewidth(0.4)
    if ticks is not None:
        cb.set_ticks(ticks)
    if ticklabels is not None:
        cb.set_ticklabels(ticklabels)
    cax.tick_params(labelsize=FS_TICK, length=2.2, width=0.5, pad=1.6)
    if horizontal:
        cax.set_xlabel(label, fontsize=FS_AXIS, labelpad=2.0)
    else:
        cax.set_ylabel(label, fontsize=FS_AXIS, labelpad=2.8)


# Every model is drawn as a plain solid line in its group's color. Dash
# patterns per submodel would raise a "what is the dashed line?" question
# that the figure never answers, and this panel is
# about the shape of the output, not about telling Fusion-B from Fusion-C.


def _profile_ax(fig, rect, labels, groups, profiles, gt):
    """Mean vertical profile for every model, colored by group."""
    ax = fig.add_axes(rect)
    z = (np.arange(profiles.shape[1]) + 0.5) * PRED_Z

    def mass_top(series, q=0.99):
        """Height below which fraction ``q`` of the profile's mass sits."""
        tot = series.sum()
        if tot <= 0:
            return z[-1]
        nz = np.nonzero(np.cumsum(series) >= q * tot)[0]
        return z[nz[0]] + PRED_Z if nz.size else z[-1]

    # Scale on the ensemble mean, not on the worst model. Taking the max over
    # models lets a single long tail set the axis: in the synthetic panel seven
    # of eight models hold 99.5 % of their mass below 19 m, but the Feature-MLP
    # needs 41 m, and the whole axis then devotes half its height to a tail that
    # carries about one percent of the LAI. Any curve actually cut by this is
    # counted below and said out loud, so the trim never hides a disagreement.
    zmax = mass_top(profiles.mean(0))
    if gt is not None:
        ax.fill_betweenx(z, 0, gt, color="#b7cfa6", alpha=0.85, lw=0, zorder=1)
        nzg = np.nonzero(gt > 0.001)[0]
        if nzg.size:
            zmax = max(zmax, z[nzg[-1]] + PRED_Z)

    for lab, grp, prof in zip(labels, groups, profiles):
        ax.plot(prof, z, color=GROUP_COLOR[str(grp)], lw=1.1, alpha=0.85,
                zorder=3, solid_capstyle="round")
    ax.set_ylim(0, zmax)
    ax.set_xlim(0, None)
    ax.tick_params(labelsize=FS_TICK, length=2.2, width=0.5, pad=1.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(0.6)
    ax.set_xlabel("Partial LAI", fontsize=FS_AXIS, labelpad=2.0)
    ax.set_ylabel("height [m]", fontsize=FS_AXIS, labelpad=2.4)


def _totals_ax(fig, rect_syn, rect_real, M, ref):
    """One row per model; predicted total LAI in each domain against truth.

    This is where the gap-fraction retrieval appears: it is untrained, has no
    synthetic score and returns a plot total with no profile, so it can sit in
    the totals but in neither the profile plot nor the 3D volumes.
    """
    labels = [str(x) for x in M["labels"]]
    groups = [str(x) for x in M["groups"]]
    idx = sorted(range(len(labels)), key=lambda i: BAR_ORDER.index(labels[i]))
    rows = [PHYSICS_LABEL] + [labels[i] for i in idx]
    grows = ["gap-fraction baseline"] + [groups[i] for i in idx]
    y = np.arange(len(rows))[::-1]

    syn = [np.nan] + [M["syn_total"][i] for i in idx]
    real = [ref.get("physics_total", np.nan)] + [M["real_total"][i] for i in idx]

    for rect, vals, truth, _title in (
            (rect_syn, syn, [("true (mesh)", float(M["gt_total"]), "#2f6b33")], ""),
            # ordered by value so the legend reads left-to-right in the same
            # order the two reference lines appear on the axis
            (rect_real, real,
             [("hemispherical photo", ref.get("DHPLAI"), "#8a6d1f"),
              ("litter trap", ref.get("LTLAI"), "#2f6b33")], "")):
        ax = fig.add_axes(rect)
        for yy, val, g in zip(y, vals, grows):
            if not np.isfinite(val):
                # the gap fraction is a physics retrieval, so there is nothing
                # to fit on synthetic stands: it is not scored there at all
                ax.text(0.02, yy, "not applied (not trainable)", fontsize=FS_VALUE,
                        va="center", ha="left", color=MUTED, style="italic",
                        transform=ax.get_yaxis_transform())
                continue
            # no value label: the axis and the bar length already carry it, and
            # this figure is about the method, not about reporting the numbers
            ax.barh(yy, val, height=0.80, color=GROUP_FILL[g], edgecolor="#5d5d5d",
                    lw=0.5, zorder=2)
        # Reference values can sit within 1.5 LAI of each other, so their labels
        # go in a legend. It is anchored above the axes rather than inside it:
        # placed inside, it covers the very bars it is there to be compared with.
        from matplotlib.lines import Line2D
        ref_handles = []
        for name, tv, col in truth:
            if tv is None or not np.isfinite(tv):
                continue
            ax.axvline(tv, color=col, lw=1.0, ls="--", zorder=3)
            ref_handles.append(Line2D([], [], color=col, lw=1.0, ls="--",
                                      label=name))
        if ref_handles:
            ax.legend(handles=ref_handles, fontsize=FS_LEGEND, frameon=False,
                      loc="lower right", bbox_to_anchor=(1.0, 1.005), ncol=2,
                      handlelength=1.6, borderpad=0.0, labelspacing=0.25,
                      columnspacing=1.4, handletextpad=0.5)
        ax.set_yticks(y)
        ax.set_ylim(-0.7, len(rows) - 0.1)
        ax.set_xlim(0, max([v for v in vals if np.isfinite(v)]) * 1.12)
        ax.tick_params(labelsize=FS_TICK, length=2.2, width=0.5, pad=1.6)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_linewidth(0.6)
        ax.set_xlabel("total LAI", fontsize=FS_AXIS, labelpad=2.0)
        if rect is rect_syn:
            ax.set_yticklabels(rows, fontsize=FS_NAME)
        else:
            ax.set_yticklabels([])


def _draw_uav(ax, wide, png):
    """Panel b: the stand mesh to scale, with the acquisition drawn on top.

    ``wide`` is the world extent the parallel-projection render covers, so the
    axes are meters and the 60 m altitude, the 13.68 m line spacing and the
    stand are all measurable against each other. Only the UAV glyph breaks
    scale, deliberately — a real M300 would be a few pixels across.
    """
    from matplotlib.image import imread
    from matplotlib.patches import Polygon

    img = imread(png)
    ax.imshow(img, extent=[wide["x0"], wide["x1"], wide["z0"], wide["z1"]],
              aspect="auto", zorder=1, interpolation="antialiased")
    x0, x1 = wide["x0"], wide["x1"]
    ax.set_xlim(x0, x1)
    ax.set_ylim(-1.5, FLIGHT_AGL * 1.16)

    # the flat ground the synthetic stands sit on, and the datum for "60 m"
    ax.plot([x0, x1], [0, 0], color="#8d8474", lw=0.9, zorder=4)

    # The flown line carrying the UAV, plus its neighbor one swath to the left
    # at the true 13.68 m spacing. Only the left neighbor is drawn: the mirror
    # image on the right would sit directly above the "Zenmuse L2" label and read
    # as a stray mark, while the left one lines up with the 60 m dimension arrow.
    cx = 0.0
    for off in (-1, 0):
        x = cx + off * LINE_SPACING
        col = "#2f5fa0" if off == 0 else "#7fa3cb"
        ax.plot([x - 2.6, x + 2.6], [FLIGHT_AGL, FLIGHT_AGL], color=col,
                lw=1.5 if off == 0 else 1.0, alpha=1.0 if off == 0 else 0.8,
                zorder=5, solid_capstyle="round")

    # non-repetitive pattern: rays at irregular angles, stopped at the canopy
    rng = np.random.default_rng(5)
    ang = np.linspace(-0.40, 0.40, 30) + 0.028 * rng.standard_normal(30)
    z_top = 18.0
    for a_ in ang:
        ax.plot([cx, cx + np.tan(a_) * (FLIGHT_AGL - z_top)],
                [FLIGHT_AGL - 1.5, z_top], color="#c98a2e", lw=0.35,
                alpha=0.45, zorder=2)

    # UAV glyph: oversized on purpose, and labeled as such in the caption
    s = 3.4                              # glyph half-width, meters of drawing
    ax.add_patch(Polygon([[cx - s, FLIGHT_AGL + 0.6], [cx + s, FLIGHT_AGL + 0.6],
                          [cx + s * 0.65, FLIGHT_AGL + 3.0],
                          [cx - s * 0.65, FLIGHT_AGL + 3.0]],
                         closed=True, fc="#40464d", ec="none", zorder=8))
    for dx in (-s * 1.7, s * 1.7):
        ax.plot([cx + dx * 0.55, cx + dx], [FLIGHT_AGL + 2.4, FLIGHT_AGL + 3.9],
                color="#40464d", lw=0.8, zorder=8)
        ax.plot([cx + dx - s * 0.48, cx + dx + s * 0.48],
                [FLIGHT_AGL + 3.9, FLIGHT_AGL + 3.9], color="#5a6169", lw=0.9,
                zorder=8, solid_capstyle="round")
    ax.add_patch(Polygon([[cx - s * 0.36, FLIGHT_AGL + 0.6],
                          [cx + s * 0.36, FLIGHT_AGL + 0.6],
                          [cx + s * 0.24, FLIGHT_AGL - 1.4],
                          [cx - s * 0.24, FLIGHT_AGL - 1.4]],
                         closed=True, fc="#c98a2e", ec="none", zorder=9))
    ax.text(cx + s * 1.9, FLIGHT_AGL - 2.2, "Zenmuse L2", fontsize=FS_KEY,
            va="center", ha="left", color=INK, zorder=9)

    # the 60 m stand-off, measured from the flat ground to the sensor
    xd = x0 + (x1 - x0) * 0.075
    ax.annotate("", xy=(xd, FLIGHT_AGL), xytext=(xd, 0.0),
                arrowprops=dict(arrowstyle="<->", lw=0.6, color=MUTED), zorder=6)
    ax.text(xd + (x1 - x0) * 0.022, FLIGHT_AGL * 0.5,
            f"{FLIGHT_AGL} m\nabove\nground", fontsize=FS_KEY, va="center",
            ha="left", color=MUTED, linespacing=1.4)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])


def _draw_methods(ax):
    """Three group glyphs: the two trained groups and the gap-fraction baseline."""
    from matplotlib.patches import Circle, FancyBboxPatch

    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_facecolor("none")
    rng = np.random.default_rng(3)
    # three boxes share the panel height; every offset inside a box is a
    # fraction of its height
    BOX_H, BOX_GAP = 0.25, 0.075
    ys = [1.0 - 0.05 - BOX_H - i * (BOX_H + BOX_GAP) for i in range(3)]
    rows = [("Hand-crafted features", "Random Forest · Feature-MLP", C_HAND, ys[0]),
            ("Raw-point encoders", "PointNet++ · KPConv", C_POINT, ys[1]),
            ("Beer–Lambert gap fraction",
             "state-of-the-art comparison, no training", C_PHYS, ys[2])]
    for name, sub, col, y in rows:
        ax.add_patch(FancyBboxPatch((0.005, y), 0.990, BOX_H,
                                    boxstyle="round,pad=0.004,rounding_size=0.03",
                                    fc=col, ec="#5d5d5d", lw=0.55, zorder=2))
        # text starts right after the glyph column, which leaves the sub-labels
        # the full remaining width of the box
        ax.text(0.225, y + 0.73 * BOX_H, name, fontsize=FS_BOX, va="center", zorder=4, color=INK)
        ax.text(0.225, y + 0.244 * BOX_H, sub, fontsize=FS_SUB, va="center", zorder=4, color="#454545")

    def feature_glyph(x, y, w, h, scale=1.0):
        """A feature vector feeding a decision split."""
        for i in range(6):
            ax.add_patch(FancyBboxPatch((x + i * w / 6.4, y + h * 0.60),
                                        w / 9.5, h * 0.30, boxstyle="square,pad=0",
                                        fc="#3f6b32", ec="none", zorder=5))
        for tx in (0.26, 0.74):
            ax.plot([x + w * 0.5, x + w * tx], [y + h * 0.52, y + h * 0.08],
                    color="#3f6b32", lw=0.6 * scale, zorder=5)

    def points_glyph(x, y, w, h, n=28, scale=1.0):
        """A point set with nested set-abstraction radii."""
        pts = rng.random((n, 2)) * [w * 0.94, h * 0.94] + [x, y]
        ax.scatter(pts[:, 0], pts[:, 1], s=1.3 * scale ** 2, color="#2b5f8f",
                   zorder=6, linewidths=0)
        for rr in (0.024 * scale, 0.043 * scale):
            ax.add_patch(Circle((x + w * 0.45, y + h * 0.5), rr, fc="none",
                                ec="#2b5f8f", lw=0.55 * scale, zorder=5))

    gx, gw = 0.035, 0.130
    gy, gh = 0.215 * BOX_H, 0.566 * BOX_H          # glyph offset and height in a box
    feature_glyph(gx, ys[0] + gy, gw, gh)
    points_glyph(gx, ys[1] + gy, gw, gh)

    # gap fraction: rays attenuating downward through a canopy slab
    x, y, w, h = gx, ys[2] + gy, gw, gh
    ax.add_patch(FancyBboxPatch((x, y + h * 0.32), w, h * 0.36,
                                boxstyle="square,pad=0", fc="#efc9bf", ec="none", zorder=3))
    for i in range(5):
        xi = x + w * (0.10 + i * 0.20)
        ax.plot([xi, xi], [y + h * 0.98, y + h * 0.02], color="#a8442c",
                lw=0.95 - i * 0.15, alpha=1.0 - i * 0.14, zorder=5)


def _screen_axes(dirv, up=(0.0, 0.0, 1.0)):
    """Screen-space directions of the world x, y and z axes under ``dirv``.

    ``dirv`` is the unit vector from the focal point toward the camera, the
    convention ``_shoot`` takes. Returns (3, 2) of (right, up) components with
    the foreshortening kept, so a triad drawn from them lies at exactly the
    angles of the rendered box edges rather than at three tidy fixed ones.
    """
    d = np.asarray(dirv, float)
    d = d / np.linalg.norm(d)
    fwd = -d                                   # camera -> focal point
    right = np.cross(fwd, up)
    right = right / np.linalg.norm(right)
    s_up = np.cross(right, fwd)
    s_up = s_up / np.linalg.norm(s_up)
    return np.array([[float(np.dot(e, right)), float(np.dot(e, s_up))]
                     for e in np.eye(3)])


def _axis_triad(ax, dirv, origin=(50.0, 1216.0), length=120.0, gap=50.0):
    """A small world-axis triad over the imshow'd sample render.

    Drawn in the render's own pixel coordinates: imshow holds the image at
    equal aspect, so a vector there keeps its slope on the page whatever size
    the axes ends up. The default ``origin`` is the ground plane's left-hand
    corner, so the x and y arms run along the two plane edges that meet there
    and the triad reads as anchored to the scene rather than floating over it.
    ``length`` is what it is because the y arm points straight at the context
    box's near vertical edge: any longer and the y label collides with it.

    These are tuned to this canvas (1200 x 1450), this camera and this
    featured stand -- change any of them and re-check the numbers against the
    render, which is what ``--stage compose`` is cheap for.

    One neutral color for all three arms, deliberately. Blue, red and green
    are already spent on the context box, the prediction footprint and the
    voxel labels, so an r/g/b triad would read as a fourth data series.
    """
    from matplotlib.patches import FancyArrowPatch
    ox, oy = origin
    for (sx, sy), name in zip(_screen_axes(dirv), ("x", "y", "z")):
        # imshow rows run downward, so a screen-up component is -y in data
        tx, ty = ox + sx * length, oy - sy * length
        ax.add_patch(FancyArrowPatch(
            (ox, oy), (tx, ty), arrowstyle="-|>", mutation_scale=3.5, lw=0.9,
            color=INK, shrinkA=0, shrinkB=0, zorder=6, clip_on=False))
        # step the label off the tip along the unit direction. Scaling the arm
        # length instead would hand z the widest gap and x the narrowest, since
        # the foreshortening differs per axis and the eye reads that as sloppy
        n = float(np.hypot(sx, sy))
        ax.text(tx + gap * sx / n, ty - gap * sy / n, f"${name}$",
                fontsize=FS_KEY, color=INK, ha="center", va="center",
                zorder=6, clip_on=False)


def _sample_legend(fig, x, y):
    """Key for panel d.

    Each entry's symbol matches how the thing is actually drawn in the render:
    the context window and the prediction footprint are wireframe boxes, so
    they get a line; the returns are points, so they get a dot; only the voxel
    label is a filled solid.

    The context entry says "max. height", and the wording is load-bearing.
    ``max_height_m`` (50 m) is a cap, not the height of a synthetic sample:
    samples.py clamps the column with ``k_grid1 = min(nz_grid, k_grid1)``
    where nz_grid is the stand's own grid top, so stored context heights on
    v1/foliage_max75 run 6-31 m and never reach 50. The boxes here are drawn
    to that grid top (12 m for the featured column), so a bare "x 50 m" would
    contradict the render by 4x; "with 50 m max. height" does not.

    The prediction entry pairs the 2 m column with the 2 m bins because those
    two together are the prediction: 25 stacked 2 x 2 x 2 m cells, one per
    entry of the profile.

    The returns entry names the 6 x 6 m context because that is the extent the
    points are drawn from -- the cloud in this render is the whole context
    column, not the 2 x 2 m prediction column inside it.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    # The two geometry entries wrap. On one line they overrun the 1.88 in text
    # budget here (the widest is 1.65 in wrapped), and they still overrun it at
    # 6 pt, which is below anything else in the figure. Re-measure if the
    # wording changes: the budget is RM minus this key's x, less the legend's
    # handlelength + handletextpad.
    handles = [
        Line2D([], [], color=C_CONTEXT, lw=1.4,
               label=f"{CONTEXT_M:.0f} m \u00d7 {CONTEXT_M:.0f} m point cloud context\n"
                     f"with {MAX_H:.0f} m max. height"),
        Line2D([], [], color=C_FOOTPRINT, lw=1.4,
               label=f"{PRED_M:.0f} m \u00d7 {PRED_M:.0f} m LAI prediction column\n"
                     f"with {PRED_Z:.0f} m height bins"),
        Patch(fc="#6aa84f", ec="none",
              label=f"{VOX_M:.0f} m partial voxel LAI labels"),
        Line2D([], [], color=C_RETURNS, marker="o", ls="none", ms=3.4,
               label=f"returns inside {CONTEXT_M:.0f} m \u00d7 {CONTEXT_M:.0f} m context"),
    ]
    fig.legend(handles=handles, fontsize=FS_KEY, frameon=False, loc="upper left",
               bbox_to_anchor=(x, y), handlelength=1.3, labelspacing=0.62,
               handletextpad=0.5, borderpad=0.0)


# ==========================================================================
def main():
    global GPU
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="v1/foliage_max75",
                    help="synthetic subset <version>/<subset> or a legacy name (default: %(default)s)")
    ap.add_argument("--stage", choices=("cache", "render", "compose", "both"),
                    default="both",
                    help="'compose' redraws the figure from the cached panel PNGs: "
                         "no GPU, no mesh load, ~10 s. Use it for every layout, "
                         "caption, colour or panel-f change")
    ap.add_argument("--only", default=None,
                    help="comma-separated 3D panels to re-render, e.g. 'sample' or "
                         f"'cloud,volumes'. Choices: {', '.join(RENDER_KEYS)}. "
                         "'mesh' and 'wide' are the expensive ones (full 176 M "
                         "triangles); the rest take seconds")
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--gpu", type=int, default=1,
                    help="GPU used for BOTH the VTK/EGL renders and the single "
                         "inference pass. The run's config points at whichever "
                         "GPU it trained on, which is usually somebody else's now")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()
    GPU = args.gpu

    outdir = Path(args.outdir) if args.outdir else RUNS / "summary" / f"{SD.label(SD.dataset(args.dataset))}_paper"
    outdir.mkdir(parents=True, exist_ok=True)
    cache = outdir / "methods_fig_cache"
    cache.mkdir(exist_ok=True)

    if args.stage in ("cache", "both"):
        meta = json.loads((SD.stand_dir(SD.dataset(args.dataset), "voxels_1m", STAND) /
                           f"{STAND}_voxel_meta.json").read_text())
        if args.rebuild_cache or not (cache / "mesh_cache.npz").exists():
            build_mesh_cache(resolve_mesh(meta), cache / "mesh_cache.npz")
        else:
            print("  [mesh] cache present, skipping OBJ parse")
        if args.rebuild_cache or not (cache / "pc.npz").exists():
            build_stand_cache(args.dataset, cache)
        if args.rebuild_cache or not (cache / "pred_models.npz").exists():
            build_pred_cache(args.dataset, cache, device=f"cuda:{GPU}")

    if args.stage in ("render", "both"):
        render_all(cache, only={k.strip() for k in args.only.split(",")} if args.only else None)
    if args.stage in ("render", "both", "compose"):
        compose(cache, outdir, args.dataset)


if __name__ == "__main__":
    main()
