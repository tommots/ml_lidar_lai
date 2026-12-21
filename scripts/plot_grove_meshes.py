#!/usr/bin/env python
"""The Grove tree and stand meshes, rendered from the meshes that were scanned.

Methods figure for the synthetic training data (fig:grove-meshes): a whole tree and
a close-up of its leaves for several species, the stand with and without light
competition, and its defoliation levels.

Panels
------
    a    the stand at 100, 60 and 20 % foliation,            STAND_FULL and its
         side view and top view                              _060 / _020 OBJs
    then one species per column:
    b    the six trees of that stand (light competition)     per-tree OBJs of
                                                             STAND_FULL
    c    the same six species, each grown alone              solitary trees,
                                                             grown here
    d    close-up of the foliage of each tree in c          the OBJs of c

Changed 2026-12-09: row c no longer marks where the close-ups of row d are cut
(the white squares; a co-author comment found they add little).

Every panel shows the six-species composition at 10 m target height, 5 m
spacing and twig density 0.5, so the trees of row b are the trees of the stand
in panel a. All meshes carry growpy's minor mesh simplification, the one
the stands were virtually scanned with.

The featured family is chosen by rule, not by eye: it is the only composition
that holds all six species, and dens050 is the one twig density for which the
per-tree OBJs of the fully foliated stand are on disk (the other stands keep
only forest_combined.obj).

The solitary trees (row c)
--------------------------
No mesh of a tree grown without neighbors exists, so ``--stage grow`` grows the
six trees of STAND_FULL once more with growpy + The Grove, each tree in a run of
its own. growpy couples the trees of a stand only through
``calculate_shade_together`` (growpy/src/growpy/core/forest.py), which it skips
when a run holds a single tree, so each solitary tree differs from its stand
counterpart by the light competition alone: same species preset, twig density
0.5, target height 10 m, number of growth cycles, random seed 42 and smoothing.
The growpy config replicates the one the stand was built with (growpy commit
d40fcd4af: branch resolution 32; bark, twig wood and fruit kept at 0.2; leaves
at the per-species ratios of LEAF_RATIO), in the per-species schema of the
growpy version that grows the solitary trees. That version decimates very large
trunks chunk-wise, which changes stem triangle counts against the stand trees,
not crown form. The solitary trees are an illustration only and are not part
of any dataset. ~15 min on CPU, ~6 GB RAM per tree, ~10 GB of OBJ.

Stages
------
    --stage grow      the solitary trees (CPU)              -> cache/solitary/
    --stage render    Blender Cycles renders of every panel -> cache/renders/
                      (bpy of the growpy env, one GPU, see --gpu)
    --stage compose   the figure from the cached renders    -> fig_grove_meshes.*
    --stage all       grow (if missing), render, compose

Outputs  (runs/summary/grove_meshes/)
-------------------------------------
    fig_grove_meshes.{pdf,png}
    tree_facts.csv               height and crown extent of every rendered tree
    cache/                       solitary meshes, render jobs and panel renders

Reads the stand meshes and writes nothing outside OUT (runs/summary/grove_meshes/).

Run with the project env:
    python scripts/plot_grove_meshes.py --stage all --gpu 1
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tomllib
from pathlib import Path

import numpy as np

from ml_lidar_lai.utils import upstream as U

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "runs" / "summary" / "grove_meshes"
CACHE = OUT / "cache"

# --------------------------------------------------------------------------
# Upstream locations (read-only; set as growpy and growpy_python, src/ml_lidar_lai/utils/upstream.py)
# --------------------------------------------------------------------------
GROWPY = U.get("growpy")
MESH_ROOT = GROWPY / "data" / "output" / "ml_data" / "done"
GROWPY_PY = U.get("growpy_python")
RENDER_SCRIPT = REPO / "scripts" / "plot_grove_meshes_render.py"

# --------------------------------------------------------------------------
# What the figure shows
# --------------------------------------------------------------------------
FAMILY = "stand_6trees_all_dist5m_height10m_dens050"
STAND_FULL = f"{FAMILY}_foliage100"
FOLIATION = (100, 60, 20)            # panel a, left to right
STAND_CSV = MESH_ROOT / STAND_FULL / "stand_6trees.csv"

# growpy species name -> (folder key, common name, Latin name). The Latin names
# are the ones growpy's lookup table assigns (growpy/src/growpy/config/
# tree_asset_lookup.csv); the birch twig is paper birch and the fir twig a
# Pacific silver fir, which the caption has to say.
SPECIES = {
    "Selected European beech": ("selected_european_beech", "European beech", "Fagus sylvatica"),
    "Selected European oak":   ("selected_european_oak", "English oak", "Quercus robur"),
    "Selected Paper birch":    ("selected_paper_birch", "Paper birch", "Betula papyrifera"),
    "Selected Sycamore maple": ("selected_sycamore_maple", "Sycamore maple", "Acer pseudoplatanus"),
    "Selected Scots pine":     ("selected_scots_pine", "Scots pine", "Pinus sylvestris"),
    "Selected Silver fir":     ("selected_silver_fir", "Silver fir", "Abies alba"),
}
# Column order of the species block (rows b-d): broadleaves, then conifers.
SPECIES_ORDER = ["Selected European beech", "Selected European oak",
                 "Selected Paper birch", "Selected Sycamore maple",
                 "Selected Scots pine", "Selected Silver fir"]

# Stand-time leaf simplification ratios (growpy commit d40fcd4af,
# [helios.simplification.leaf_per_species]); bark, twig wood and fruit were 0.2.
LEAF_RATIO = {
    "selected_european_beech": 0.2, "selected_european_oak": 0.4,
    "selected_paper_birch": 0.2, "selected_scots_pine": 0.3,
    "selected_silver_fir": 0.4, "selected_sycamore_maple": 1.0,
}
WOODY_RATIO = 0.2
BRANCH_RESOLUTION = 32

# --------------------------------------------------------------------------
# How it is drawn. Display choices only: The Grove's leaf textures cannot be
# used (the scanned OBJs carry no UV coordinates), so every material is a flat
# color. Greens differ by species so the crowns can be told apart in the
# stand panels; the paper birch keeps its white bark.
# --------------------------------------------------------------------------
PALETTE = {
    "leaf": {"selected_european_beech": "#5b8a35", "selected_european_oak": "#47742e",
             "selected_paper_birch": "#86a540", "selected_sycamore_maple": "#679b3a",
             "selected_scots_pine": "#5e7d50", "selected_silver_fir": "#2f5c3a"},
    "bark": {"selected_european_beech": "#8c8b83", "selected_european_oak": "#5f5447",
             "selected_paper_birch": "#d8d3c6", "selected_sycamore_maple": "#7a6f60",
             "selected_scots_pine": "#8b5d40", "selected_silver_fir": "#7e7b73"},
    "twig": "#6b5a45",
    "fruit": "#7a5c3a",
}
# Sun from the upper left of every view, a pale sky for the fill light.
LIGHT = {"sky": "#d9e2ee", "sky_strength": 0.85, "sun_strength": 3.0,
         "sun_angle_deg": 4.0, "sun_dir": (-0.55, -0.6, 0.85)}


def view_dir(az_deg: float, el_deg: float) -> list[float]:
    """Unit vector from the target towards an orthographic camera.

    az 0 puts the camera due south (-y) of the target looking north; negative az
    swings it west. Elevation is above the horizon.
    """
    az, el = np.radians(az_deg), np.radians(el_deg)
    return [float(np.sin(az) * np.cos(el)), float(-np.cos(az) * np.cos(el)), float(np.sin(el))]


# Rows b and c: one tree, near-horizontal so heights read off the shared scale.
TREE_EL_DEG = 8.0
TREE_CAM = dict(dir=view_dir(0, TREE_EL_DEG), ortho_scale=12.5, res=(1100, 1100), z_center=5.8)
# Row d: a crown-margin twig cluster seen from above, where the leaf blades
# face the camera. Whole leaves and twigs whose center lies within CROP_R of the
# crop center are kept; the branch is cut at that sphere. One radius and one
# frame for every species, so leaf sizes compare across the row.
CROP_R = 0.30                                     # m
CROP_BAND, CROP_LATERAL = (0.55, 0.80), 0.8      # x tree height; m off the center line
LEAF_CAM = dict(dir=view_dir(0, 60), ortho_scale=0.75, res=(900, 900))
# Panel a: the whole stand, oblique from the south-west so the back row
# shows between the front-row crowns, and from straight above, the scanner's
# view, with the sun near the zenith so cast shadows stay under the crowns.
STAND_EL_DEG = 24.0
STAND_CAM = dict(dir=view_dir(-30, STAND_EL_DEG), ortho_scale=19.0, res=(1400, 1050),
                 target=(0.0, 0.0, 4.6))
TOP_CAM = dict(dir=[0.0, -1e-3, 1.0], ortho_scale=22.0, res=(1100, 880),
               target=(0.0, 0.0, 5.0))
TOP_SUN = (-0.12, -0.18, 1.0)
GROUND = dict(z=0.0, size=80.0)
GRID_RES = 0.1                                   # m, crown-projection cells
SAMPLES = dict(tree=192, leaf=256, stand=160, top=128)   # adaptive, then denoised


def stand_trees() -> list[dict]:
    """The six trees of the featured stand, from the growpy input CSV."""
    import pandas as pd
    df = pd.read_csv(STAND_CSV)
    rows = []
    for r in df.itertuples():
        key, common, latin = SPECIES[r.species]
        rows.append(dict(fid=int(r.fid), species=r.species, key=key,
                         common=common, latin=latin, x=float(r.x), y=float(r.y),
                         height=float(r.height)))
    return rows


def stand_tree_obj(stand: str, key: str, fid: int) -> Path:
    return MESH_ROOT / stand / key / f"tree_{fid:04d}" / f"{key}_tree_{fid:04d}_helios.obj"


def solitary_tree_obj(key: str, fid: int) -> Path:
    return (CACHE / "solitary" / f"tree_{fid:04d}" / key / f"tree_{fid:04d}"
            / f"{key}_tree_{fid:04d}_helios.obj")


# ==========================================================================
# grow stage
# ==========================================================================
def _growpy_config(path: Path) -> None:
    """Write the growpy config of the stand, in the current growpy schema.

    Starts from growpy's own growpy.toml, so every key the current code reads is
    present, and replaces the two things that differ from the stand-time config:
    the branch resolution and the simplification block. The result is parsed
    back and checked, so a format change upstream fails loudly here instead of
    silently growing different trees.
    """
    text = (GROWPY / "src" / "growpy" / "growpy.toml").read_text()
    block = ["[helios.simplification]", "enabled = true",
             f"bark = {WOODY_RATIO}", f"wood = {WOODY_RATIO}", "leaf = 0.5",
             f"fruit = {WOODY_RATIO}", ""]
    for sp, leaf in LEAF_RATIO.items():
        block += [f"[helios.simplification.per_species.{sp}]", f"leaf = {leaf}", ""]
    start = text.index("[helios.simplification]")
    end = text.index("# Quality Presets")
    text = text[:start] + "\n".join(block) + "\n" + text[end:]
    m = re.search(r"(\[quality\.ultra\][^\[]*?resolution\s*=\s*)\d+", text)
    text = text[:m.start()] + m.group(1) + str(BRANCH_RESOLUTION) + text[m.end():]
    # one tree per run: no scene XML, no combined OBJ (it would duplicate the tree)
    text = re.sub(r"(?m)^helios_scene\s*=.*$", "helios_scene = false", text)
    text = re.sub(r"(?m)^combined_obj\s*=.*$", "combined_obj = false", text)
    path.write_text(text)

    cfg = tomllib.loads(text)
    simp = cfg["helios"]["simplification"]
    assert cfg["quality"]["ultra"]["resolution"] == BRANCH_RESOLUTION
    assert cfg["forest"]["quality"] == "ultra"
    assert cfg["export"]["mode"] == "helios"
    assert cfg["general"]["random_seed"] == 42
    assert cfg["forest"]["longevity_mode"] is True
    assert (simp["bark"], simp["wood"], simp["fruit"]) == (WOODY_RATIO,) * 3
    assert {k: v["leaf"] for k, v in simp["per_species"].items()} == LEAF_RATIO
    assert all(set(v) == {"leaf"} for v in simp["per_species"].values())


def stage_grow(force: bool = False) -> None:
    trees = stand_trees()
    todo = [t for t in trees if force or not solitary_tree_obj(t["key"], t["fid"]).exists()]
    if not todo:
        print("[grow] all solitary trees present")
        return
    sol = CACHE / "solitary"
    sol.mkdir(parents=True, exist_ok=True)
    cfg = sol / "growpy_stand_config.toml"
    _growpy_config(cfg)
    # every species preset must still carry the stand's twig density (dens050)
    for key in {t["key"] for t in todo}:
        p = GROWPY / "data" / "assets" / "presets" / f"{key}.seed.json"
        dens = json.loads(p.read_text())["twig_density"]
        assert dens == 0.5, f"{p.name}: twig_density {dens}, the stand used 0.5"

    env = dict(os.environ,
               PYTHONPATH=f"{GROWPY / 'src'}:{GROWPY / 'src' / 'the_grove_22' / 'modules'}",
               GROWPY_CONFIG=str(cfg))
    procs = []
    (sol / "inputs").mkdir(exist_ok=True)
    for t in todo:
        out = sol / f"tree_{t['fid']:04d}"
        out.mkdir(exist_ok=True)
        # outside the output folder: growpy copies the CSV into it, and a copy
        # onto itself kills the run before it has opened its log
        csv = sol / "inputs" / f"tree_{t['fid']:04d}.csv"
        csv.write_text("fid,species,x,y,dbh,height,z\n"
                       f"{t['fid']},{t['species']},0,0,0.0,{t['height']:g},0\n")
        log = open(sol / "inputs" / f"tree_{t['fid']:04d}_stdout.log", "w")
        cmd = [str(GROWPY_PY), "src/growpy/cli/generate_forest.py", str(csv),
               "--output-dir", str(out)]
        print(f"[grow] {t['common']} (fid {t['fid']}) -> {out}")
        procs.append((t, subprocess.Popen(cmd, cwd=GROWPY, env=env, stdout=log,
                                          stderr=subprocess.STDOUT), log))
    failed = []
    for t, p, log in procs:
        p.wait()
        log.close()
        if p.returncode != 0 or not solitary_tree_obj(t["key"], t["fid"]).exists():
            failed.append(f"{t['common']} (exit {p.returncode})")
    if failed:
        raise RuntimeError(f"growpy failed for {failed}; see cache/solitary/inputs/*_stdout.log "
                           "and the forest_generation_*.log in each tree folder")
    print("[grow] done")


# ==========================================================================
# render stage
# ==========================================================================
def _shot(name, visible, cam, samples, preview, **extra):
    cam = dict(cam)
    if preview:
        cam["res"] = [max(64, r // 3) for r in cam["res"]]
        samples = max(16, samples // 8)
    return dict(name=name, visible=visible, camera=cam, samples=samples, **extra)


def render_jobs(preview: bool = False) -> list[dict]:
    trees = stand_trees()
    rdir = CACHE / ("renders_preview" if preview else "renders")
    tid = {t["fid"]: f"t{t['fid']:02d}" for t in trees}
    common = dict(out_dir=str(rdir), palette=PALETTE, light=LIGHT, ground=GROUND,
                  grid_res=GRID_RES)
    stand_view = [f"tree{t['fid']}" for t in trees] + ["ground"]
    jobs = []

    def tree_cam(t):
        return {**{k: v for k, v in TREE_CAM.items() if k != "z_center"},
                "target": (t["x"], t["y"], TREE_CAM["z_center"])}

    # 1) the jointly grown stand, one object per tree: panels a and b
    meshes = [dict(name=f"tree{t['fid']}", path=str(stand_tree_obj(STAND_FULL, t["key"], t["fid"])),
                   offset=(t["x"], t["y"], 0.0), tree_xy={tid[t["fid"]]: (t["x"], t["y"])})
              for t in trees]
    shots = [_shot(f"tree_{t['key']}", [f"tree{t['fid']}", "ground"], tree_cam(t),
                   SAMPLES["tree"], preview) for t in trees]
    shots.append(_shot("stand_joint_f100", stand_view, STAND_CAM, SAMPLES["stand"], preview))
    shots.append(_shot("top_joint_f100", stand_view, TOP_CAM, SAMPLES["top"], preview,
                       sun_dir=TOP_SUN))
    jobs.append(dict(common, scene="joint", meshes=meshes, shots=shots))

    # 2) the same six trees, each grown alone, placed at the stand positions:
    #    panels c and d (the close-ups are cut from these trees)
    meshes = [dict(name=f"tree{t['fid']}", path=str(solitary_tree_obj(t["key"], t["fid"])),
                   offset=(t["x"], t["y"], 0.0), tree_xy={tid[t["fid"]]: (t["x"], t["y"])})
              for t in trees]
    crops, shots = [], []
    for t in trees:
        shots.append(_shot(f"tree_solitary_{t['key']}", [f"tree{t['fid']}", "ground"],
                           tree_cam(t), SAMPLES["tree"], preview))
        crops.append(dict(name=f"crop_solitary_{t['key']}", mesh=f"tree{t['fid']}",
                          tree=tid[t["fid"]], radius=CROP_R, base_xy=(t["x"], t["y"]),
                          view_dir=[0.0, -1.0], band=CROP_BAND, lateral=CROP_LATERAL))
        shots.append(_shot(f"leaf_solitary_{t['key']}", [f"crop_solitary_{t['key']}"],
                           dict(LEAF_CAM, target=(0, 0, 0)), SAMPLES["leaf"], preview,
                           crop=f"crop_solitary_{t['key']}"))
    jobs.append(dict(common, scene="solitary", meshes=meshes, crops=crops, shots=shots))

    # 3) the jointly grown stand after leaf detachment (combined OBJs only)
    xy = {tid[t["fid"]]: (t["x"], t["y"]) for t in trees}
    for f in FOLIATION:
        if f == 100:
            continue
        stand = f"{FAMILY}_foliage{f:03d}"
        meshes = [dict(name="stand", path=str(MESH_ROOT / stand / "forest_combined.obj"),
                       offset=(0.0, 0.0, 0.0), tree_xy=xy)]
        shots = [_shot(f"stand_joint_f{f:03d}", ["stand", "ground"], STAND_CAM,
                       SAMPLES["stand"], preview),
                 _shot(f"top_joint_f{f:03d}", ["stand", "ground"], TOP_CAM,
                       SAMPLES["top"], preview, sun_dir=TOP_SUN)]
        jobs.append(dict(common, scene=f"joint_f{f:03d}", meshes=meshes, shots=shots))
    return jobs


def stage_render(gpu: int, preview: bool = False, only: set[str] | None = None) -> None:
    jobs = render_jobs(preview)
    jdir = CACHE / "jobs"
    jdir.mkdir(parents=True, exist_ok=True)
    # PCI order, so --gpu means the card nvidia-smi shows under that index
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu))
    for job in jobs:
        if only and job["scene"] not in only:
            continue
        missing = [m["path"] for m in job["meshes"] if not Path(m["path"]).exists()]
        if missing:
            raise FileNotFoundError(f"scene {job['scene']}: missing {missing}"
                                    + (" (run --stage grow)" if job["scene"] == "solitary" else ""))
        jp = jdir / f"{job['scene']}{'_preview' if preview else ''}.json"
        jp.write_text(json.dumps(job, indent=1))
        print(f"[render] scene {job['scene']} on GPU {gpu}", flush=True)
        subprocess.run([str(GROWPY_PY), "-I", str(RENDER_SCRIPT), "--", str(jp)],
                       env=env, check=True)


# ==========================================================================
# compose stage
# ==========================================================================
FIG_W = 6.3                    # in: the 16 cm text block, so type prints at size
IMG_DPI = 300                  # renders are resampled to this at their printed size (journal color standard)
INK, MUTED = "#222222", "#666666"
FS_HEAD, FS_TITLE, FS_NAME, FS_LATIN, FS_BAR = 8.5, 8.0, 7.3, 7.0, 6.8
FS_ROW, FS_ROW_SUB = 7.3, 6.8         # row names in the label column
SCALE_TREE_M, SCALE_LEAF_M, SCALE_STAND_M = 5.0, 0.10, 5.0
# Tree numbers: 1-6 in table column order, drawn on the stand panels of these
# foliation levels (at the tree top in the side view, at the stem in the top view)
# and above the species names in the table header.
MARK_FOLIATION = (100,)
STAND_W_MAX = 1.65             # in, width of one stand panel
MARK_LIFT_M = 0.5              # side view: the number sits this far above the crown top
FS_MARK = 6.6
MARK_R_IN = 0.063              # in, radius of the number circles
SHADOW_FLOOR = 0.18            # shadow alpha below this is sky-occlusion haze
SHADOW_FADE = 0.08             # shadows fade out over this share of the panel


def _load(path: Path) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGBA")).astype(np.float32) / 255.0


def _window(images, pad=8, thr=0.5):
    """Shared pixel window (x0, y0, x1, y1) holding the geometry drawn in ``images``.

    One window per group of renders that share a camera scale, so cropping keeps
    the scale shared and a single scale bar stays valid for the whole group.
    Shadow-catcher pixels (black) do not count: a cast shadow may run off the
    frame, where _flatten fades it out.
    """
    boxes = []
    for im in images:
        lum = im[..., :3] @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        ys, xs = np.nonzero((im[..., 3] > thr) & (lum > 0.015))
        boxes.append((xs.min(), ys.min(), xs.max(), ys.max()))
    b = np.array(boxes)
    h, w = images[0].shape[:2]
    return (max(0, b[:, 0].min() - pad), max(0, b[:, 1].min() - pad),
            min(w, b[:, 2].max() + pad + 1), min(h, b[:, 3].max() + pad + 1))


def _flatten(im: np.ndarray, win, width_in: float) -> tuple[np.ndarray, float]:
    """Crop to ``win``, flatten onto white, resample to IMG_DPI at ``width_in``.

    The shadow catcher writes black pixels whose alpha is the shadow density, and
    besides the cast shadows it records the faint occlusion of the sky by the
    crowns over the whole ground plane. Flattened as is, that haze turns every
    panel into a gray rectangle with a hard edge. So, for shadow pixels only
    (near-black), alpha below SHADOW_FLOOR is dropped and the rest is faded out
    towards the panel border. Geometry pixels are left untouched.

    Returns the image and the resample factor (display px per render px).
    """
    from PIL import Image
    x0, y0, x1, y1 = win
    c = im[y0:y1, x0:x1].copy()
    a = c[..., 3]
    lum = c[..., :3] @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    w_sh = np.clip(1.0 - lum / 0.04, 0.0, 1.0) * (a < 0.999)
    h, w = a.shape
    yy, xx = np.mgrid[0:h, 0:w]
    edge = np.minimum.reduce([xx, w - 1 - xx, yy, h - 1 - yy]).astype(np.float32)
    fade = np.clip(edge / (SHADOW_FADE * min(h, w)), 0.0, 1.0)
    a_sh = np.clip((a - SHADOW_FLOOR) / (1.0 - SHADOW_FLOOR), 0.0, 1.0) * fade
    c[..., 3] = a * (1.0 - w_sh) + a_sh * w_sh
    rgb = c[..., :3] * c[..., 3:4] + (1.0 - c[..., 3:4])
    w_px = max(1, int(round(width_in * IMG_DPI)))
    f = w_px / (x1 - x0)
    h_px = max(1, int(round((y1 - y0) * f)))
    pil = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
    return np.asarray(pil.resize((w_px, h_px), Image.LANCZOS)), f


def _project(p, cam) -> tuple[float, float]:
    """Render pixel (x, y) of world point ``p`` for one of the ortho cameras."""
    d = np.asarray(cam["dir"], float)
    d /= np.linalg.norm(d)
    fwd = -d
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    w, h = cam["res"]
    s = h / cam["ortho_scale"]
    q = np.asarray(p, float) - np.asarray(cam["target"], float)
    return w / 2 + (q @ right) * s, h / 2 - (q @ up) * s


def _facts_table(metas: dict, trees: list[dict]) -> "pd.DataFrame":
    import pandas as pd
    by_tid = {f"t{t['fid']:02d}": t for t in trees}
    rows = []
    for scene, meta in metas.items():
        for mesh, per_tree in meta["facts"].items():
            for tid, r in per_tree.items():
                t = by_tid[tid]
                u = np.array([t["x"], t["y"]]) / np.hypot(t["x"], t["y"])
                off = np.array(r["leaf_centroid_offset_m"])
                rows.append(dict(scene=scene, tree=tid, species=t["common"],
                                 x_m=t["x"], y_m=t["y"], height_m=r["height_m"],
                                 crown_base_m=r["crown_base_m"],
                                 crown_x_min_m=r["crown_x_m"][0], crown_x_max_m=r["crown_x_m"][1],
                                 crown_y_min_m=r["crown_y_m"][0], crown_y_max_m=r["crown_y_m"][1],
                                 leaf_centroid_dx_m=off[0], leaf_centroid_dy_m=off[1],
                                 leaf_centroid_outward_m=float(off @ u),
                                 leaf_area_m2=r["leaf_area_m2"],
                                 leaf_faces=r["faces"]["leaf"], twig_faces=r["faces"]["twig"],
                                 bark_faces=r["faces"]["bark"], fruit_faces=r["faces"]["fruit"]))
    return pd.DataFrame(rows)


def stage_compose(preview: bool = False) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Circle, PathPatch
    from matplotlib.textpath import TextPath
    from matplotlib.transforms import Affine2D

    rdir = CACHE / ("renders_preview" if preview else "renders")
    trees = stand_trees()
    scenes = ["joint", "solitary"] + [f"joint_f{f:03d}" for f in FOLIATION if f != 100]
    metas = {s: json.loads((rdir / f"meta_{s}.json").read_text()) for s in scenes}
    cams = {m["file"][:-4]: m for meta in metas.values() for m in meta["shots"]}

    facts = _facts_table(metas, trees)
    facts.to_csv(OUT / f"tree_facts{'_preview' if preview else ''}.csv", index=False,
                 float_format="%.4f")

    order = sorted(trees, key=lambda t: SPECIES_ORDER.index(t["species"]))
    stand_keys = [f"stand_joint_f{f:03d}" for f in FOLIATION]
    top_keys = [f"top_joint_f{f:03d}" for f in FOLIATION]
    tree_keys = [f"tree_{t['key']}" for t in order]
    alone_keys = [f"tree_solitary_{t['key']}" for t in order]
    leaf_keys = [f"leaf_solitary_{t['key']}" for t in order]
    # only the renders the figure uses: a scene's metadata can list shots whose
    # files are not on disk
    img = {k: _load(rdir / f"{k}.png")
           for k in stand_keys + top_keys + tree_keys + alone_keys + leaf_keys}

    # ---- layout, in inches from the top-left corner --------------------------
    # One label column on the left serves both blocks: the row names and the
    # scale bars of the species table sit in it, so the images keep the width.
    label_w, gap, st_gap = 0.88, 0.03, 0.06
    col_w = (FIG_W - label_w - 5 * gap) / 6
    # the stand panels a little under the full width, centered, so the figure and its
    # caption keep a margin on the page (check_manuscript.py: float-tall)
    st_w = min((FIG_W - label_w - 2 * st_gap) / 3, STAND_W_MAX)
    st_x0 = label_w + (FIG_W - label_w - 3 * st_w - 2 * st_gap) / 2
    # one window per group of renders that share a camera scale (rows b and c
    # share one, so the 5 m bar holds for both)
    w_stand = _window([img[k] for k in stand_keys], pad=10)
    w_top = _window([img[k] for k in top_keys], pad=10)
    w_tree = _window([img[k] for k in tree_keys + alone_keys], pad=10)
    w_leaf = _window([img[k] for k in leaf_keys], pad=6, thr=0.02)
    asp = lambda w: (w[3] - w[1]) / (w[2] - w[0])
    # where each tree stands: its stem in the top view, and in the side view just
    # above its crown, over the leaf-area centroid at the tree's height (the
    # crowns lean, so a point over the stem would float beside a leaning crown);
    # the same camera for a-c
    fact = {tid: r for per_tree in metas["joint"]["facts"].values()
            for tid, r in per_tree.items()}
    side_cam, top_cam = cams[stand_keys[0]], cams[top_keys[0]]
    marks_side = []
    for t in order:
        r = fact[f"t{t['fid']:02d}"]
        dx, dy = r["leaf_centroid_offset_m"]
        marks_side.append(_project((t["x"] + dx, t["y"] + dy, r["height_m"] + MARK_LIFT_M),
                                   side_cam))
    marks_top = [_project((t["x"], t["y"], 0.0), top_cam) for t in order]
    # widen the side-view window upwards until the markers on the tallest tops fit
    mark_r_px = 0.075 * (w_stand[2] - w_stand[0]) / st_w
    top_needed = int(min(y for _, y in marks_side) - mark_r_px - 4)
    w_stand = (w_stand[0], max(0, min(w_stand[1], top_needed)), w_stand[2], w_stand[3])
    h_side, h_top = st_w * asp(w_stand), st_w * asp(w_top)
    h_tree, h_leaf = col_w * asp(w_tree), col_w * asp(w_leaf)
    head_h, ctitle_h, colhead_h, sep = 0.20, 0.18, 0.46, 0.06
    y = 0.02
    rows = {}
    rows["head_stand"] = y; y += head_h
    rows["ctitle"] = y; y += ctitle_h
    rows["side"] = y; y += h_side + 0.02
    rows["top"] = y; y += h_top + 0.07
    rows["rule"] = y; y += 0.08
    rows["head_trees"] = y; y += head_h
    rows["colhead"] = y; y += colhead_h
    rows["in_stand"] = y; y += h_tree + sep
    rows["alone"] = y; y += h_tree + sep
    rows["foliage"] = y; y += h_leaf
    fig_h = y + 0.04

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(FIG_W, fig_h))
    page = fig.add_axes([0, 0, 1, 1])               # inch-space overlay for rules/bands
    page.set_xlim(0, FIG_W)
    page.set_ylim(fig_h, 0)
    page.set_axis_off()

    def axes(x, y_top, w, h):
        ax = fig.add_axes([x / FIG_W, 1 - (y_top + h) / fig_h, w / FIG_W, h / fig_h])
        ax.set_axis_off()
        return ax


    def shrink_to(t, max_w_in):
        """Reduce a text's size until it is at most max_w_in wide."""
        r = fig.canvas.get_renderer()
        while t.get_window_extent(r).width / fig.dpi > max_w_in and t.get_fontsize() > 5.5:
            t.set_fontsize(t.get_fontsize() - 0.1)
        return t

    def shrink_group(texts, max_w_in):
        """One size for a group of texts: the size its widest member needs."""
        size = min(shrink_to(t, max_w_in).get_fontsize() for t in texts)
        for t in texts:
            t.set_fontsize(size)
        return size

    def text(x, y_top, s, **kw):
        return page.text(x, y_top, s, **kw)

    def hline(y_, x0=0.0, x1=FIG_W, **kw):
        page.plot([x0, x1], [y_, y_], solid_capstyle="butt", **kw)

    def fit(ax, im):
        ax.set_xlim(-0.5, im.shape[1] - 0.5)
        ax.set_ylim(im.shape[0] - 0.5, -0.5)

    label_lines = []                 # the row names, sized as one group at the end

    marks = []                       # tree numbers, drawn last on the top layer

    def mark(x_in, y_in, k):
        """Tree number k in a white circle centered on (x_in, y_in), page inches."""
        marks.append((x_in, y_in, k))

    def draw_marks(ax):
        """A text box centers the line, descent included, so a digit sits high in its
        circle. Each digit is drawn as its glyph outline instead, its ink centered."""
        fp = FontProperties(family="DejaVu Sans", weight="bold")
        for x_in, y_in, k in marks:
            ax.add_patch(Circle((x_in, y_in), MARK_R_IN, fc="white", ec=INK, lw=0.6,
                                zorder=5))
            glyph = TextPath((0, 0), str(k), size=FS_MARK, prop=fp)     # in points
            b = glyph.get_extents()
            to_page = (Affine2D().translate(-(b.x0 + b.x1) / 2, -(b.y0 + b.y1) / 2)
                       .scale(1 / 72, -1 / 72).translate(x_in, y_in))  # page y runs down
            ax.add_patch(PathPatch(to_page.transform_path(glyph), fc=INK, ec="none",
                                   zorder=6))

    def row_label(y_top, lines, h):
        """Row name in the label column: the bold first line, then the name below it."""
        text(0.0, y_top + 0.04, lines[0], fontsize=FS_ROW, color=INK, va="top",
             fontweight="bold")
        for k, ln in enumerate(lines[1:]):
            label_lines.append(text(0.0, y_top + 0.04 + (k + 1) * 0.135, ln,
                                    fontsize=FS_ROW_SUB, color=INK, va="top"))

    def vbar(y_ground, n_in, label):
        """Vertical bar at the right of the label column, rising n_in from y_ground."""
        xb = label_w - 0.07
        hline(y_ground, xb - 0.03, xb + 0.03, color=INK, lw=0.8)
        hline(y_ground - n_in, xb - 0.03, xb + 0.03, color=INK, lw=0.8)
        page.plot([xb, xb], [y_ground, y_ground - n_in], color=INK, lw=1.0,
                  solid_capstyle="butt")
        text(xb - 0.07, y_ground - n_in / 2, label, rotation=90, ha="center", va="center",
             fontsize=FS_BAR, color=INK)

    # ---- (a) the stand at three foliation levels -------------------------------
    text(0.0, rows["head_stand"] + 0.02, "(a) Stand of six jointly grown trees (one per species) "
         "at three different foliation levels", fontsize=FS_HEAD, color=INK, va="top",
         fontweight="bold")
    for j, (sk, tk) in enumerate(zip(stand_keys, top_keys)):
        x = st_x0 + j * (st_w + st_gap)
        text(x + st_w / 2, rows["ctitle"] + 0.03, f"{FOLIATION[j]}% foliation",
             fontsize=FS_TITLE, color=INK, va="top", ha="center")
        si, fs = _flatten(img[sk], w_stand, st_w)
        ax = axes(x, rows["side"], st_w, h_side)
        ax.imshow(si, interpolation="none")
        fit(ax, si)
        if FOLIATION[j] in MARK_FOLIATION:
            sx, sy = si.shape[1] / st_w, si.shape[0] / h_side    # display px per inch
            for k, (mx, my) in enumerate(marks_side, 1):
                mark(x + (mx - w_stand[0]) * fs / sx, rows["side"] + (my - w_stand[1]) * fs / sy, k)
        ti_, fti = _flatten(img[tk], w_top, st_w)
        ax = axes(x, rows["top"], st_w, h_top)
        ax.imshow(ti_, interpolation="none")
        fit(ax, ti_)
        if FOLIATION[j] in MARK_FOLIATION:
            sx, sy = ti_.shape[1] / st_w, ti_.shape[0] / h_top
            for k, (mx, my) in enumerate(marks_top, 1):
                mark(x + (mx - w_top[0]) * fti / sx, rows["top"] + (my - w_top[1]) * fti / sy, k)
        if j == 0:
            px_per_in = si.shape[1] / st_w
            # side view: a height, so at the oblique view's vertical scale
            s_side = cams[sk]["res"][1] / cams[sk]["ortho_scale"]
            vbar(rows["side"] + h_side - 0.10,
                 SCALE_STAND_M * s_side * np.cos(np.radians(STAND_EL_DEG)) * fs / px_per_in,
                 f"{SCALE_STAND_M:g} m")
            # top view: a ground distance, true to scale straight from above
            s_top = cams[tk]["res"][1] / cams[tk]["ortho_scale"]
            n_in = SCALE_STAND_M * s_top * fti / px_per_in
            vbar(rows["top"] + (h_top + n_in) / 2, n_in, f"{SCALE_STAND_M:g} m")
    row_label(rows["side"], ["Side view"], h_side)
    row_label(rows["top"], ["Top view"], h_top)

    # ---- the block divider ----------------------------------------------------
    hline(rows["rule"], color=MUTED, lw=0.6)

    # ---- (b)-(d) the trees of the stand, one species per column ------------------
    # laid out like the stand block: plain column titles and row names, no band or rules
    text(0.0, rows["head_trees"] + 0.02, "The six trees of this stand",
         fontsize=FS_HEAD, color=INK, va="top", fontweight="bold")
    row_label(rows["in_stand"], ["(b)", "In the stand,", "with light", "competition"], h_tree)
    row_label(rows["alone"], ["(c)", "Grown alone,", "without light", "competition"], h_tree)
    row_label(rows["foliage"], ["(d)", "Foliage of (c),", "close-up"], h_leaf)

    s_tree = cams[tree_keys[0]]["res"][1] / cams[tree_keys[0]]["ortho_scale"]
    s_leaf = cams[leaf_keys[0]]["res"][1] / cams[leaf_keys[0]]["ortho_scale"]
    names, latins = [], []
    for i, t in enumerate(order):
        x = label_w + i * (col_w + gap)
        mark(x + col_w / 2, rows["colhead"] + 0.095, i + 1)
        names.append(text(x + col_w / 2, rows["colhead"] + 0.185, t["common"], ha="center",
                          va="top", fontsize=FS_NAME, color=INK))
        latins.append(text(x + col_w / 2, rows["colhead"] + 0.32, t["latin"], ha="center",
                           va="top", fontsize=FS_LATIN, color=MUTED, style="italic"))
        for row, keys in (("in_stand", tree_keys), ("alone", alone_keys)):
            k = keys[i]
            ti, ft = _flatten(img[k], w_tree, col_w)
            ax = axes(x, rows[row], col_w, h_tree)
            ax.imshow(ti, interpolation="none")
            fit(ax, ti)
            if i == 0:
                # 5 m up from the ground under the stem, at the 8 deg view's vertical scale
                _, gy = _project((t["x"], t["y"], 0.0), cams[k])
                px_per_in = ti.shape[1] / col_w
                vbar(rows[row] + (gy - w_tree[1]) * ft / px_per_in,
                     SCALE_TREE_M * s_tree * np.cos(np.radians(TREE_EL_DEG)) * ft / px_per_in,
                     f"{SCALE_TREE_M:g} m")
        li, fl = _flatten(img[leaf_keys[i]], w_leaf, col_w)
        ax = axes(x, rows["foliage"], col_w, h_leaf)
        ax.imshow(li, interpolation="none")
        fit(ax, li)
        if i == 0:
            # the close-ups look down at 60 deg: the bar holds across the view
            n_in = SCALE_LEAF_M * s_leaf * fl / (li.shape[1] / col_w)
            vbar(rows["foliage"] + h_leaf - 0.22, n_in, f"{SCALE_LEAF_M * 100:g} cm")

    # names may use the gap beside their column; row names stop short of the scale bars
    sizes = (shrink_group(names, col_w + gap), shrink_group(latins, col_w + gap),
             shrink_group(label_lines, label_w - 0.20))
    print("[compose] type sizes (species, Latin, row names): "
          + ", ".join(f"{v:.1f} pt" for v in sizes))

    top = fig.add_axes([0, 0, 1, 1])
    top.set_xlim(0, FIG_W)
    top.set_ylim(fig_h, 0)
    top.set_axis_off()
    draw_marks(top)

    stem = OUT / f"fig_grove_meshes{'_preview' if preview else ''}"
    fig.savefig(f"{stem}.pdf", dpi=IMG_DPI)
    fig.savefig(f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"[compose] {stem}.pdf / .png  ({FIG_W:.2f} x {fig_h:.2f} in)")


# ==========================================================================
# CLI
# ==========================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", choices=["grow", "render", "compose", "all"], default="all")
    ap.add_argument("--gpu", type=int, default=1,
                    help="the ONE GPU the Cycles renders may use (CUDA index)")
    ap.add_argument("--force-grow", action="store_true",
                    help="regrow the solitary trees even if their OBJs exist")
    ap.add_argument("--preview", action="store_true",
                    help="render at 1/3 resolution and 1/8 samples into cache/renders_preview/")
    ap.add_argument("--only", nargs="+", default=None,
                    help="render only these scenes (joint, solitary, joint_f060, joint_f020)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage != "compose":
        U.require("growpy", "growpy_python")   # compose reads only the renders of the cache
    if args.stage in ("grow", "all"):
        stage_grow(force=args.force_grow)
    if args.stage in ("render", "all"):
        stage_render(args.gpu, preview=args.preview,
                     only=set(args.only) if args.only else None)
    if args.stage in ("compose", "all"):
        stage_compose(preview=args.preview)


if __name__ == "__main__":
    main()
