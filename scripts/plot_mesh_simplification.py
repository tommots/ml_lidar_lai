#!/usr/bin/env python
"""Mesh simplification of The Grove trees, plant part by plant part.

Methods figure for the mesh-simplification paragraph, fig:mesh-simplification: all six
species, stem and branches, twig wood and leaf, original and at both settings of
tab:meshsettings (fig_mesh_simplification_all.*). The script also draws a two-species
figure, fig_mesh_simplification.*, which is not in the paper. Fruits, which only oak
and Scots pine carry, are counted in facts.json but not drawn.

What is shown
-------------
The trees are those of the six-species composition of fig:grove-meshes at 5 m
target height (STAND), simplified with the minor reduction it was scanned with;
in its meshes every trunk is decimated, as growpy decimates every trunk.
growpy simplifies four plant parts,
each with its own ratio (app:meshes): "bark" (stem and branches, one mesh per tree
that growpy calls the trunk), "wood" (the woody twigs), "leaf" and "fruit". Twig wood, leaves and fruits
belong to a few twig prototypes per species, which growpy simplifies once and
then copies thousands of times; the trunk is built and decimated per tree. The
major reduction (taller stands, never with Scots pine or silver fir) also builds
the trunk at 16 instead of 32 vertices around the base.

Where the originals come from
-----------------------------
growpy keeps no unsimplified mesh, so both are rebuilt with growpy's own code
(scripts/plot_mesh_simplification_growpy.py, growpy env):
    --stage protos  reads each prototype from the twig asset the stand used (the
                    materials of its OBJ name the files) and simplifies it with
                    growpy's simplify_prototype at both settings. The simplified
                    counts must equal the counts growpy logged: the minor ones in
                    STAND's log, the major ones in MAJOR_STAND's (beech, oak,
                    birch, maple; no major stand holds Scots pine or silver fir).
    --stage grow    grows STAND once more (generate_forest, seed 42, the
                    stand-time config of plot_grove_meshes._growpy_config) with
                    growpy's OBJ export replaced by a function that keeps each
                    trunk before decimation, and decimates it as the export does
                    (growpy's _decimate_mesh): at 32 vertices with the minor bark
                    ratio and at 16 vertices with the major one. The regrown
                    trunks must match the log's counts, and the decimated ones the
                    stand's OBJ face for face (--stage detail checks it).
The major reduction is never applied to this stand; it is shown on its trees for
comparison, the twig models exactly as the major stands carry them.

The panels (--stage detail), each chosen by rule: see the constants under "What
the figures show". Bark and twig-wood windows keep every face that reaches into
them, since a decimated face can be longer than the window.

Stages
------
    --stage protos    twig prototypes at both settings (growpy env)   -> cache/protos_*.npz
    --stage grow      the stand's trunks, original and decimated      -> cache/trunks_res*/
                      (growpy env, CPU, ~4 min)
    --stage detail    checks, panel meshes in their view frames,     -> cache/panels/,
                      every number the captions quote                    facts.json
    --stage render    Blender Cycles renders (growpy env bpy, one    -> cache/renders/
                      GPU, see --gpu)
    --stage compose   both figures                                    -> fig_*.{pdf,png}
    --stage all       all five

Outputs  (runs/summary/mesh_simplification/)
---------------------------------------------
    fig_mesh_simplification_all.{pdf,png}   fig:mesh-simplification: six species, both settings
    fig_mesh_simplification.{pdf,png}       beech and silver fir at the minor setting (not in the paper)
    facts.json            ratios, per-part totals of each stand tree (faces and
                          area, each twig model as often as it is copied), trunk
                          checks, panel windows and the faces of every panel
    cache/                prototypes, trunks, growpy configs, panel meshes, renders

Reads the meshes, their logs and growpy, and writes nothing outside OUT
(runs/summary/mesh_simplification/).

Run with the project env:
    python \\
        scripts/plot_mesh_simplification.py --stage all --gpu 1
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import plot_grove_meshes as G  # noqa: E402  stand, species, palette, light, stand-time config
import plot_mesh_to_point_cloud as MP  # noqa: E402  OBJ reader, leaf components, compose helpers

OUT = REPO / "runs" / "summary" / "mesh_simplification"
CACHE = OUT / "cache"

# --------------------------------------------------------------------------
# Upstream locations (read-only)
# --------------------------------------------------------------------------
MESH_ROOT = G.MESH_ROOT
GROWPY, GROWPY_PY = G.GROWPY, G.GROWPY_PY
TWIG_ROOT = GROWPY / "data" / "assets" / "twigs"
GROWPY_SCRIPT = REPO / "scripts" / "plot_mesh_simplification_growpy.py"

# --------------------------------------------------------------------------
# What the figures show
# --------------------------------------------------------------------------
# The six-species composition of fig:grove-meshes at 5 m target height: the figures
# show growpy's workflow, which decimates every trunk at its ratio, and this stand's
# meshes hold every trunk decimated (stage_detail checks it). The other mesh figures
# show the 10 m stand.
STAND = "stand_6trees_all_dist5m_height5m_dens050_foliage100"
MAJOR_STAND = "stand_4trees_deciduous_dist4m_height20m_dens050_res16_foliage100"
SETTINGS = ("minor", "major")
RESOLUTION = {"minor": G.BRANCH_RESOLUTION, "major": 16}   # vertices around the tree base
# Minor: the stand-time ratios (growpy 1b4ad5a1d, [helios.simplification]; leaves
# per species). Major: the ratios growpy logged per species for the major stands
# ("Simplification [<species>]: ..."), and for Scots pine and silver fir, which no
# major stand holds, the configured ones (growpy.toml, per_species). stage_protos
# checks both against those sources.
RATIOS = {
    "minor": {k: {"bark": G.WOODY_RATIO, "wood": G.WOODY_RATIO, "leaf": G.LEAF_RATIO[k],
                  "fruit": G.WOODY_RATIO} for k in G.LEAF_RATIO},
    "major": {
        "selected_european_beech": {"bark": 0.05, "wood": 0.05, "leaf": 0.15, "fruit": 0.05},
        "selected_european_oak": {"bark": 0.1, "wood": 0.05, "leaf": 0.25, "fruit": 0.05},
        "selected_paper_birch": {"bark": 0.1, "wood": 0.1, "leaf": 0.06, "fruit": 0.05},
        "selected_sycamore_maple": {"bark": 0.1, "wood": 0.04, "leaf": 0.9, "fruit": 0.05},
        "selected_scots_pine": {"bark": 0.2, "wood": 0.05, "leaf": 0.15, "fruit": 0.05},
        "selected_silver_fir": {"bark": 0.1, "wood": 0.05, "leaf": 0.2, "fruit": 0.05},
    },
}
KEYS = [G.SPECIES[s][0] for s in G.SPECIES_ORDER]
MAIN_KEYS = ["selected_european_beech", "selected_silver_fir"]   # the two most common at ECOSENSE
STATES = ("o",) + SETTINGS                # original, then the two settings
PART_CODE = {"leaf": 0, "wood": 1, "bark": 2, "fruit": 3}

# The panels, each chosen by rule (all lengths in m):
#   leaf   the leaf of median area in the twig model that carries the most leaf
#          area in the stand tree, seen face-on, its long axis horizontal
#   wood   that twig model's woody twig over WOOD_LEN from its base, where it
#          joins the branch, seen from the side
#   bark   stem and branches in a BARK_W x BARK_H window centered on the stem
#          axis at breast height, seen from the south like fig:grove-meshes (b)
BREAST_HEIGHT = 1.3
BARK_W, BARK_H = 0.40, 0.25
WOOD_LEN, WOOD_H = 0.03, 0.015
MARGIN = 0.06                             # share of a leaf frame left free around it
LEAF_ASPECT = 1.6                         # width / height of the leaf panels
BARK_FRONT = 0.01                         # geometry kept up to this far in front of the stem


def _gen_log(stand: str) -> Path:
    hits = sorted((MESH_ROOT / stand).glob("forest_generation_*.log"))
    assert len(hits) == 1, f"{stand}: expected one generation log, found {hits}"
    return hits[0]


def _num(s: str) -> int:
    return int(s.replace(",", ""))


def stand_trees(stand: str) -> dict:
    """Each species' tree in a stand: fid, position and target height (growpy input CSV)."""
    import pandas as pd
    df = pd.read_csv(MESH_ROOT / stand / "stand_6trees.csv")
    return {G.SPECIES[r.species][0]: dict(fid=int(r.fid), x=float(r.x), y=float(r.y),
                                          height=float(r.height)) for r in df.itertuples()}


def _tag(stand: str) -> str:
    return "h" + re.search(r"height(\d+)m", stand).group(1)


def _logged(stand: str) -> dict:
    """Per species in a stand's generation log: prototype counts (vertices, faces),
    trunk faces before and after decimation, and the logged ratios, if any."""
    text = _gen_log(stand).read_text(errors="replace")
    out = {}
    for m in re.finditer(r"Start export (\w+) tree_(\d+):(.*?)Export complete \1 tree_\2", text,
                         re.S):
        key, block = m.group(1), m.group(3)
        rec = out.setdefault(key, dict(trees=[]))
        rec["protos"] = sorted({(int(v), int(f)) for v, f in
                                re.findall(r"Twig proto \d+: (\d+) verts, (\d+) faces", block)})
        dec = re.search(r"Trunk decimated: ([\d,]+) -> ([\d,]+) faces", block)
        whole = re.search(r"Trunk: [\d,]+ verts, ([\d,]+) faces \(direct streaming\)", block)
        rec["trees"].append(dict(tree=m.group(2),
                                 faces=_num(dec.group(1)) if dec else _num(whole.group(1)),
                                 faces_decimated=_num(dec.group(2)) if dec else None))
    for key, ratios in re.findall(r"Simplification \[(\w+)\]: ([a-z0-9=. ]+)", text):
        out[key]["ratios"] = {k: float(v) for k, v in (kv.split("=") for kv in ratios.split())}
    return out


def _twig_files(stand: str) -> dict[str, list[Path]]:
    """The twig assets each species of a stand was built from, named by the
    materials of its OBJ (tNN_<asset stem>:<material>)."""
    stems = set(re.findall(r"^newmtl t\d\d_(\w+?):", (MESH_ROOT / stand / "forest_combined.mtl")
                           .read_text(), re.M))
    files = {}
    for key in KEYS:
        mine = sorted(s for s in stems if s.startswith(key + "_foliage"))
        assert mine, f"{key}: no twig material in {stand}"
        files[key] = []
        for s in mine:
            # the asset folders are not named after the species key
            hits = sorted(TWIG_ROOT.glob(f"*/{s}_skeletal.usda"))
            assert len(hits) == 1, f"{s}: twig assets {hits}"
            files[key].append(hits[0])
    return files


def _growpy_env(**extra) -> dict:
    env = dict(os.environ, PYTHONPATH=f"{GROWPY / 'src'}:{GROWPY / 'src' / 'the_grove_22' / 'modules'}",
               **extra)
    if "GROWPY_CONFIG" not in extra:
        env.pop("GROWPY_CONFIG", None)
    return env


# ==========================================================================
# protos stage
# ==========================================================================
def stage_protos(force: bool = False) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    files = _twig_files(STAND)
    minor, major = _logged(STAND), _logged(MAJOR_STAND)
    # the major ratios above are the ones growpy logged, and those it was configured
    # with for the two species no major stand holds
    cfg = tomllib.loads((GROWPY / "src" / "growpy" / "growpy.toml").read_text())
    simp = cfg["helios"]["simplification"]
    for key in KEYS:
        conf = {"bark": simp["bark"], "wood": simp["wood"], "leaf": simp["leaf"],
                "fruit": simp["fruit"], **simp["per_species"].get(key, {})}
        assert conf == RATIOS["major"][key], f"{key}: growpy.toml {conf}"
        if key in major:
            assert major[key]["ratios"] == RATIOS["major"][key], f"{key}: {major[key]['ratios']}"
    for key in KEYS:
        out = CACHE / f"protos_{key}.npz"
        if force or not out.exists():
            spec = CACHE / f"protos_{key}.json"
            spec.write_text(json.dumps(dict(files=[str(p) for p in files[key]],
                                            ratios={s: RATIOS[s][key] for s in SETTINGS})))
            subprocess.run([str(GROWPY_PY), str(GROWPY_SCRIPT), "protos", str(spec), str(out)],
                           cwd=GROWPY, env=_growpy_env(), check=True)
        P = np.load(out)
        for s, logged in (("minor", minor), ("major", major)):
            if key not in logged:
                continue
            got = sorted({(len(P[f"p{k}_{s}_v"]), len(P[f"p{k}_{s}_f"]))
                          for k in range(int(P["n_protos"]))})
            assert got == logged[key]["protos"], f"{key} {s}: {got} != log {logged[key]['protos']}"
            print(f"[protos] {key} {s}: {len(got)} prototypes match the log of "
                  f"{STAND if s == 'minor' else MAJOR_STAND}")


# ==========================================================================
# grow stage
# ==========================================================================
def _grow_config(path: Path, resolution: int) -> None:
    """The stand-time growpy config (plot_grove_meshes._growpy_config, which checks
    it), at the given branch resolution."""
    G._growpy_config(path)
    text = path.read_text()
    m = re.search(r"(\[quality\.ultra\][^\[]*?resolution\s*=\s*)\d+", text)
    text = text[:m.start()] + m.group(1) + str(resolution) + text[m.end():]
    path.write_text(text)
    assert tomllib.loads(text)["quality"]["ultra"]["resolution"] == resolution


def trunk_npz(setting: str, key: str, fid: int) -> Path:
    return (CACHE / f"trunks_{_tag(STAND)}_res{RESOLUTION[setting]}"
            / f"{key}_tree_{fid:04d}.npz")


def stage_grow(force: bool = False) -> None:
    trees = stand_trees(STAND)
    gdir = CACHE / "grow"
    gdir.mkdir(parents=True, exist_ok=True)
    # outside the output folders: growpy copies the CSV into its output folder
    csv = gdir / f"stand_6trees_{_tag(STAND)}.csv"
    shutil.copy2(MESH_ROOT / STAND / "stand_6trees.csv", csv)
    procs = []
    for s in SETTINGS:
        if not force and all(trunk_npz(s, k, t["fid"]).exists() for k, t in trees.items()):
            print(f"[grow] {s}: all trunks present")
            continue
        out = trunk_npz(s, KEYS[0], trees[KEYS[0]]["fid"]).parent
        if out.exists():
            shutil.rmtree(out)
        cfg = gdir / f"growpy_config_res{RESOLUTION[s]}.toml"
        _grow_config(cfg, RESOLUTION[s])
        spec = gdir / f"trunks_{s}.json"
        spec.write_text(json.dumps(dict(bark={k: RATIOS[s][k]["bark"] for k in KEYS})))
        log = open(gdir / f"grow_{_tag(STAND)}_{s}_stdout.log", "w")
        print(f"[grow] {s}: the stand at {RESOLUTION[s]} vertices -> {out}", flush=True)
        procs.append((s, subprocess.Popen(
            [str(GROWPY_PY), str(GROWPY_SCRIPT), "trunks", str(spec), str(csv), str(out)],
            cwd=GROWPY, env=_growpy_env(GROWPY_CONFIG=str(cfg)), stdout=log,
            stderr=subprocess.STDOUT), log))
    failed = []
    for s, p, log in procs:
        p.wait()
        log.close()
        if p.returncode != 0 or not all(trunk_npz(s, k, t["fid"]).exists() for k, t in trees.items()):
            failed.append(f"{s} (exit {p.returncode})")
    if failed:
        raise RuntimeError(f"growpy failed for {failed}; see cache/grow/grow_*_stdout.log")
    print("[grow] done")


# ==========================================================================
# detail stage
# ==========================================================================
def _info_materials(stand: str) -> dict:
    """Faces and area of every material of a stand OBJ, from growpy's report on it
    (forest_combined_info.txt, MATERIAL BREAKDOWN): {(tree, asset, material): (faces, m2)}."""
    text = (MESH_ROOT / stand / "forest_combined_info.txt").read_text()
    return {(t, s, m): (_num(f), float(a)) for t, s, m, f, a in re.findall(
        r"^(t\d\d)_(\w+?):(\w+)\s+\w+\s+([\d,]+)\s+([\d.]+)$", text, re.M)}


def _proto(P, k: int, state: str):
    return P[f"p{k}_{state}_v"], P[f"p{k}_{state}_f"], P[f"p{k}_{state}_c"]


def _cut_points(V, F, h):
    """Where the plane z = h cuts the triangle edges (xy)."""
    z = V[F, 2]
    T = V[F[(z.min(1) < h) & (z.max(1) > h)]]
    pts = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        za, zb = T[:, a, 2], T[:, b, 2]
        m = (za - h) * (zb - h) < 0
        t = (h - za[m]) / (zb[m] - za[m])
        pts.append(T[m, a, :2] + t[:, None] * (T[m, b, :2] - T[m, a, :2]))
    return np.vstack(pts)


def stem_axis(V, F, h: float, h0: float = 0.3, step: float = 0.1):
    """Center and radius of the stem at height h. At h0 the stem's cross-section is
    the ring nearest the tree's base axis; above, it is tracked step by step, each
    ring searched near the previous one, so branch sections do not pull it away.
    Where the stem forks below h (its ring shrinks by more than a third from one
    step to the next), the last ring below the fork is returned, with its height."""
    c, r, at = np.zeros(2), 0.4, h0
    for hh in np.r_[np.arange(h0, h, step), h]:
        P = _cut_points(V, F, hh)
        P = P[np.hypot(*(P - c).T) < 1.5 * r]
        cc, rr = c, r
        for _ in range(5):
            d = np.hypot(*(P - cc).T)
            rr = float(np.median(d))
            ring = P[np.abs(d - rr) < 0.3 * rr]
            cc = ring.mean(0)
        if hh > h0 and rr < 0.67 * r:
            return c, r, at
        c, r, at = cc, rr, float(hh)
    return c, r, at


def _transform(V, origin, axes):
    """Vertices in a panel frame: rows of ``axes`` are the panel's X (right), Y (up)
    and Z (towards the camera) in model coordinates."""
    return (V - origin) @ np.asarray(axes).T


def _keep(V, F, part, mask):
    """The faces in ``mask``, re-indexed, with their plant-part code."""
    used, inv = np.unique(F[mask].ravel(), return_inverse=True)
    return dict(v=V[used].astype(np.float32), f=inv.reshape(-1, 3).astype(np.int32),
                part=np.full(int(mask.sum()), PART_CODE[part], np.int8))


def _leaf_panel(P, k, key):
    """The leaf at the area-weighted median of prototype k (half its leaf area is
    in smaller leaves), face-on: X along its long axis from where it is attached
    (the end nearest the twig wood) to its tip, Z its upper side."""
    out, facts = {}, {}
    comps = {}
    for s in STATES:
        V, F, c = _proto(P, k, s)
        inv, A, cen = MP.leaf_components(V, F[c == "leaf"])
        comps[s] = (V, F[c == "leaf"], inv, A, cen)
    V, Fl, inv, A, cen = comps["o"]
    o = np.argsort(A, kind="stable")
    j = int(o[np.searchsorted(np.cumsum(A[o]), A.sum() / 2)])
    pts = V[np.unique(Fl[inv == j])]
    mu = pts.mean(0)
    ax = np.linalg.svd(pts - mu)[2]
    Vo, Fo, co = _proto(P, k, "o")
    wood = Vo[np.unique(Fo[co == "wood"])]
    base = pts[np.argmin(np.min(np.linalg.norm(pts[:, None] - wood[None, ::7], axis=2), 1))]
    if (base - mu) @ ax[0] > 0:
        ax[0] = -ax[0]
    if ax[2][2] < 0:                       # upper side towards the camera
        ax[1], ax[2] = -ax[1], -ax[2]
    if np.dot(np.cross(ax[0], ax[1]), ax[2]) < 0:
        ax[1] = -ax[1]
    p = _transform(pts, mu, ax)
    lo, hi = p[:, :2].min(0), p[:, :2].max(0)
    win = _frame(lo, hi, aspect=LEAF_ASPECT)
    for s in STATES:
        Vs, Fs, invs, As, cens = comps[s]
        jj, dev = _match(pts, cen[j], comps[s])
        assert dev < 5e-3, f"{key} {s}: no simplified leaf matches ({dev * 1000:.1f} mm)"
        facts[s] = dict(faces=int((invs == jj).sum()), area_cm2=float(As[jj] * 1e4),
                        match_mm=dev * 1000)
        out[s] = _keep(_transform(Vs, mu, ax), Fs, "leaf", invs == jj)
    facts.update(length_cm=float((hi - lo)[0] * 100), width_cm=float((hi - lo)[1] * 100),
                 leaves_in_prototype=len(A))
    return out, win, facts


def _match(pts, centre, comp):
    """The leaf of a simplified mesh that is the original leaf with vertices ``pts``:
    of the leaves centered within 1 cm of it, the one whose vertices lie closest to
    the original's (median distance, also returned). Centers alone mix up the
    needles of a pine fascicle."""
    from scipy.spatial import cKDTree
    V, F, inv, A, cen = comp
    tree = cKDTree(pts)
    cand = np.nonzero(np.linalg.norm(cen - centre, axis=1) < 0.01)[0]
    dev = [float(np.median(tree.query(V[np.unique(F[inv == c])])[0])) for c in cand]
    i = int(np.argmin(dev))
    return int(cand[i]), dev[i]


def _frame(lo, hi, aspect=None):
    """A window (x0, y0, x1, y1) around [lo, hi] with MARGIN, optionally widened to
    an aspect (width / height)."""
    c, half = (lo + hi) / 2, (hi - lo) / 2 * (1 + 2 * MARGIN)
    if aspect:
        half = np.array([max(half[0], half[1] * aspect), max(half[1], half[0] / aspect)])
    return [float(c[0] - half[0]), float(c[1] - half[1]), float(c[0] + half[0]),
            float(c[1] + half[1])]


SIDE = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])   # X = x, Y = z, camera at -y


def _wood_panel(P, k):
    """The woody twig of prototype k from its base (the model's origin, where it
    joins the branch) over WOOD_LEN, from the side."""
    out, facts = {}, {}
    Vo, Fo, co = _proto(P, k, "o")
    wv = Vo[np.unique(Fo[co == "wood"])]
    yc = float(np.median(wv[wv[:, 0] < WOOD_LEN, 2]))
    for s in STATES:
        V, F, c = _proto(P, k, s)
        W = _transform(V, np.zeros(3), SIDE)
        T = W[F]
        # every face reaching into the window: a decimated face can be longer than it
        m = (c == "wood") & (T[..., 0].max(1) > -0.005) & (T[..., 0].min(1) < WOOD_LEN + 0.005)
        out[s] = _keep(W, F, "wood", m)
        facts[s] = dict(faces=int((c == "wood").sum()),
                        area_cm2=float(MP.tri_area(V, F[c == "wood"]).sum() * 1e4))
    win = [-0.0015, yc - WOOD_H / 2, WOOD_LEN - 0.0015, yc + WOOD_H / 2]
    return out, win, facts


def _bark_panel(trunks, c, r, h):
    """Stem and branches in the BARK_W x BARK_H window centered on the stem (center
    c, radius r) at height h, seen from the south. Branches in front of the stem
    would hide it, so geometry more than BARK_FRONT in front of its surface is cut
    away; behind the axis, geometry up to BARK_W / 2 is kept."""
    out = {}
    origin = np.array([c[0], c[1], h])
    for s, (V, F) in trunks.items():
        W = _transform(V, origin, SIDE)
        T = W[F]
        lo, hi = T.min(1), T.max(1)
        # every face reaching into the window (a decimated face can be longer than
        # the window), unless it lies wholly in front of the cut
        m = ((hi[:, 0] > -BARK_W / 2) & (lo[:, 0] < BARK_W / 2) & (hi[:, 1] > -BARK_H / 2)
             & (lo[:, 1] < BARK_H / 2) & (hi[:, 2] > -BARK_W / 2) & (lo[:, 2] < r + BARK_FRONT))
        out[s] = _keep(W, F, "bark", m)
    return out, [-BARK_W / 2, -BARK_H / 2, BARK_W / 2, BARK_H / 2]


@functools.lru_cache(maxsize=1)
def _stand_barks(stand: str) -> dict:
    """Each tree's bark group of a combined stand OBJ (whose faces index the vertices
    of all trees): {group: (vertices, faces re-indexed)}, read in one pass."""
    vl, fl, cur = [], {}, None
    with open(MESH_ROOT / stand / "forest_combined.obj", "rb") as f:
        for ln in f:
            c = ln[:2]
            if c == b"v ":
                vl.append(ln[2:])
            elif ln.startswith(b"usemtl "):
                cur = ln[7:].strip().decode()
            elif c == b"f " and cur.endswith("_bark"):
                fl.setdefault(cur, []).append(ln[2:])
    out = {}
    for g, lines in fl.items():
        F = np.fromstring(b" ".join(lines), sep=" ", dtype=np.int64).reshape(-1, 3) - 1
        used, inv = np.unique(F.ravel(), return_inverse=True)
        out[g] = (np.fromstring(b" ".join(vl[i] for i in used), sep=" ").reshape(-1, 3),
                  inv.reshape(-1, 3))
    return out


def _check_scanned_trunk(stand, key, fid, V, F):
    """The trunk as scanned is the one in the stand's OBJ, face for face: the per-tree
    OBJ where it survives, else the tree's bark group of the combined OBJ. The
    combined OBJ places the tree at its stand position, the regrown trunk is local."""
    from scipy.spatial import cKDTree
    obj = G.stand_tree_obj(stand, key, fid)
    if obj.exists():
        Vs, Fs, gid, groups = MP.read_obj(obj)
        Fb = Fs[np.isin(gid, [i for i, g in enumerate(groups) if g.endswith("_bark")])]
    else:
        Vs, Fb = _stand_barks(stand)[f"t{fid:02d}_bark"]
        t = stand_trees(stand)[key]
        Vs = Vs - [t["x"], t["y"], 0.0]
    assert len(Fb) == len(F), f"{key}: {len(F)} trunk faces, scanned {len(Fb)}"
    mine, ref = np.sort(V[F], axis=1).reshape(len(F), 9), np.sort(Vs[Fb], axis=1).reshape(len(F), 9)
    d, _ = cKDTree(ref).query(mine)
    assert d.max() < 3e-6, f"{key}: trunk deviates from the scanned OBJ by {d.max():.1e} m"
    return float(d.max())


def stage_detail() -> None:
    PDIR = CACHE / "panels"
    PDIR.mkdir(parents=True, exist_ok=True)
    trees = stand_trees(STAND)
    mats = _info_materials(STAND)
    logged = _logged(STAND)
    facts = dict(stand=STAND, major_stand=MAJOR_STAND, ratios=RATIOS, resolution=RESOLUTION,
                 species={})
    windows = {}

    def save(name, meshes, win):
        for s, d in meshes.items():
            np.savez_compressed(PDIR / f"{name}_{s}.npz", **d)
        windows[name] = win

    for key in KEYS:
        fid = trees[key]["fid"]
        tid = f"t{fid:02d}"
        P = np.load(CACHE / f"protos_{key}.npz")
        n = int(P["n_protos"])
        stems = [Path(str(P[f"p{k}_file"])).name.replace("_skeletal.usda", "") for k in range(n)]

        # ---- twig prototypes: copies in the stand tree and per-part totals ------
        protos, tree = [], {p: {s: dict(faces=0, area_m2=0.0) for s in STATES}
                            for p in ("leaf", "wood", "fruit")}
        leaf_rows = []                        # (faces o, faces minor, copies) per leaf
        for k in range(n):
            mk = {mat: fa for (t, st, mat), fa in mats.items() if t == tid and st == stems[k]}
            by_part = {"leaf": "Leaves", "wood": "Twigs", "fruit": "Fruits"}
            rec = dict(asset=stems[k], parts={})
            copies = None
            for part, suffix in by_part.items():
                hit = [fa for mat, fa in mk.items() if mat.endswith(suffix)]
                per = {}
                for s in STATES:
                    V, F, c = _proto(P, k, s)
                    per[s] = dict(faces=int((c == part).sum()),
                                  area_cm2=float(MP.tri_area(V, F[c == part]).sum() * 1e4))
                if not per["o"]["faces"]:
                    continue
                assert len(hit) == 1, f"{key} {stems[k]} {part}: materials {list(mk)}"
                q, rem = divmod(hit[0][0], per["minor"]["faces"])
                assert rem == 0 and (copies is None or q == copies), (key, stems[k], part, hit)
                copies = q
                rec["parts"][part] = per
                for s in STATES:
                    tree[part][s]["faces"] += copies * per[s]["faces"]
                    tree[part][s]["area_m2"] += copies * per[s]["area_cm2"] / 1e4
                # the stand's own report agrees with the rebuilt prototypes
                assert abs(hit[0][1] - copies * per["minor"]["area_cm2"] / 1e4) < 1e-3 * hit[0][1]
            rec["copies"] = copies
            rec["leaf_area_in_tree_m2"] = copies * rec["parts"]["leaf"]["minor"]["area_cm2"] / 1e4
            protos.append(rec)
            for s in STATES:
                V, F, c = _proto(P, k, s)
                inv = MP.leaf_components(V, F[c == "leaf"])[0]
                leaf_rows += [(s, nf, copies) for nf in np.bincount(inv)]

        def wmedian(rows, s):
            v = np.array([r[1] for r in rows if r[0] == s])
            w = np.array([r[2] for r in rows if r[0] == s])
            o = np.argsort(v, kind="stable")
            cw = np.cumsum(w[o])
            return float(v[o][np.searchsorted(cw, cw[-1] / 2)])

        # ---- the trunk: regrown original, as scanned, and at the major setting -------
        dm = np.load(trunk_npz("minor", key, fid))
        dM = np.load(trunk_npz("major", key, fid))
        log = [t for t in logged[key]["trees"] if int(t["tree"]) == fid][0]
        assert len(dm["f"]) == log["faces"], f"{key}: regrown trunk {len(dm['f'])} != log {log['faces']}"
        # the figures show growpy's workflow, in which every trunk is decimated
        assert log["faces_decimated"] == len(dm["df"]), \
            f"{key}: the trunk of {STAND} is not the decimated one ({log['faces_decimated']})"
        dev = _check_scanned_trunk(STAND, key, fid, dm["dv"], dm["df"])
        trunks = {"o": (dm["v"], dm["f"]), "minor": (dm["dv"], dm["df"]),
                  "major": (dM["dv"], dM["df"])}
        bark = {s: dict(faces=int(len(F)), area_m2=float(MP.tri_area(V, F).sum()))
                for s, (V, F) in trunks.items()}
        bark["major_built"] = dict(faces=int(len(dM["f"])),
                                   area_m2=float(MP.tri_area(dM["v"], dM["f"]).sum()))
        print(f"[detail] {key}: trunk {bark['o']['faces']:,} -> scanned "
              f"{bark['minor']['faces']:,} "
              f"(identical to the scanned OBJ within {dev:.1e} m), major "
              f"{bark['major_built']['faces']:,} -> {bark['major']['faces']:,}", flush=True)

        # ---- the panels -------------------------------------------------------------
        kd = int(np.argmax([r["leaf_area_in_tree_m2"] for r in protos]))
        pf = dict(twig_model=stems[kd])
        meshes, win, pf["leaf"] = _leaf_panel(P, kd, key)
        save(f"{key}_leaf", meshes, win)
        meshes, win, pf["wood"] = _wood_panel(P, kd)
        save(f"{key}_wood", meshes, win)
        c, r, at = stem_axis(dm["v"], dm["f"], BREAST_HEIGHT)
        meshes, win = _bark_panel(trunks, c, r, BREAST_HEIGHT)
        pf["bark"] = dict(stem_xy=c.tolist(), stem_radius_cm=r * 100, axis_from_height_m=at,
                          **{s: dict(faces_in_window=int(len(meshes[s]["f"]))) for s in STATES})
        save(f"{key}_bark", meshes, win)

        facts["species"][key] = dict(
            tree=tid, prototypes=protos, tree_parts=tree,
            leaves=dict(n=int(sum(r[2] for r in leaf_rows if r[0] == "o")),
                        faces_per_leaf_median={s: wmedian(leaf_rows, s) for s in STATES}),
            bark=dict(**bark, scanned_obj_max_dev_m=dev),
            panels=pf)
        print(f"[detail] {key}: leaf {pf['leaf']['o']['faces']} -> {pf['leaf']['minor']['faces']} "
              f"-> {pf['leaf']['major']['faces']} faces; twig wood "
              f"{pf['wood']['o']['faces']} -> {pf['wood']['minor']['faces']} -> "
              f"{pf['wood']['major']['faces']}; stem r = {r * 100:.1f} cm at {at:.1f} m", flush=True)
    facts["windows"] = windows
    (OUT / "facts.json").write_text(json.dumps(facts, indent=1))
    print(f"[detail] {OUT / 'facts.json'}")


# ==========================================================================
# render stage
# ==========================================================================
RENDER_SCRIPT = REPO / "scripts" / "plot_mesh_simplification_render.py"
PANEL_IN = dict(main=1.32, appendix=0.88)  # printed panel width per figure, in
RENDER_PPI = 1000                         # render pixels per printed inch
WIRE_PX = 6.0                             # triangle edges, render pixels: 0.43 pt in print, as fig:mesh-to-point-cloud
WIRE_SHADE = 0.25                         # edge color: the part's color at this share, linear RGB
FACE_LUMINANCE = 0.25                     # faces lightened to at least this relative luminance
SUN = (-0.45, 0.55, 1.0)                  # towards the sun: upper left of every panel
PANEL_SAMPLES = 128


def _lin(hexcol: str) -> np.ndarray:
    return MP._to_linear(np.array([int(hexcol[i:i + 2], 16) / 255 for i in (1, 3, 5)]))


def _hex(lin: np.ndarray) -> str:
    srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)
    return "#" + "".join(f"{int(round(v * 255)):02x}" for v in srgb)


def _wire_hex(key: str) -> dict:
    """Edge color per plant part: a darker shade of the part's own palette color."""
    P = G.PALETTE
    shade = lambda c: _hex(_lin(c) * WIRE_SHADE)
    return dict(leaf=shade(P["leaf"][key]), twig=shade(P["twig"]), bark=shade(P["bark"][key]),
                fruit=shade(P["fruit"]))


def _oklab(lin: np.ndarray) -> np.ndarray:
    """Linear sRGB to OKLab (Ottosson 2020)."""
    lms = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                    [0.2119034982, 0.6806995451, 0.1073969566],
                    [0.0883024619, 0.2817188376, 0.6299787005]]) @ lin
    return np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                     [1.9779984951, -2.4285922050, 0.4505937099],
                     [0.0259040371, 0.7827717662, -0.8086757660]]) @ np.cbrt(lms)


def _oklab_inv(lab: np.ndarray) -> np.ndarray:
    lms = (np.array([[1.0, 0.3963377774, 0.2158037573],
                     [1.0, -0.1055613458, -0.0638541728],
                     [1.0, -0.0894841775, -1.2914855480]]) @ lab) ** 3
    return np.clip(np.array([[4.0767416621, -3.3077115913, 0.2309699292],
                             [-1.2684380046, 2.6097574011, -0.3413193965],
                             [-0.0041960863, -0.7034186147, 1.7076147010]]) @ lms, 0.0, 1.0)


def _face_palette() -> dict:
    """The palette of fig:grove-meshes, each color raised in OKLab lightness, hue
    and chroma kept, until it reaches FACE_LUMINANCE, so the dark edges read on the
    fir needles and the twig wood too; colors already that light are kept."""
    Y = np.array([0.2126, 0.7152, 0.0722])

    def lighten(c):
        lab = _oklab(_lin(c))
        if _lin(c) @ Y >= FACE_LUMINANCE:
            return c
        lo, hi = lab[0], 1.0
        for _ in range(40):                  # bisect the lightness
            mid = (lo + hi) / 2
            if _oklab_inv(np.r_[mid, lab[1:]]) @ Y < FACE_LUMINANCE:
                lo = mid
            else:
                hi = mid
        return _hex(_oklab_inv(np.r_[hi, lab[1:]]))
    return {k: ({s: lighten(c) for s, c in v.items()} if isinstance(v, dict) else lighten(v))
            for k, v in G.PALETTE.items()}


def panel_names(figure: str) -> list[tuple[str, str, str]]:
    """(species key, part, state) of every panel a figure shows."""
    if figure == "main":
        return [(k, p, s) for k in MAIN_KEYS for p in ("leaf", "wood", "bark") for s in ("o", "minor")]
    return [(k, p, s) for k in KEYS for p in GROUPS for s in STATES]


def render_jobs(preview: bool = False) -> list[dict]:
    facts = json.loads((OUT / "facts.json").read_text())
    rdir = CACHE / ("renders_preview" if preview else "renders")
    meshes, shots = {}, []
    for figure in ("main", "appendix"):
        for key, part, s in panel_names(figure):
            name = f"{key}_{part}_{s}"
            meshes[name] = dict(name=name, path=str(CACHE / "panels" / f"{name}.npz"), species=key,
                                wire_px=WIRE_PX / (3 if preview else 1), wire_hex=_wire_hex(key))
            x0, y0, x1, y1 = facts["windows"][f"{key}_{part}"]
            w_px = int(round(PANEL_IN[figure] * RENDER_PPI / (3 if preview else 1)))
            cam = dict(dir=[0.0, -1e-3, 1.0], target=[(x0 + x1) / 2, (y0 + y1) / 2, 0.0],
                       ortho_scale=y1 - y0, distance=2.0,
                       res=[w_px, int(round(w_px * (y1 - y0) / (x1 - x0)))])
            shots.append(dict(name=f"{figure}_{name}", visible=[name], camera=cam, sun_dir=SUN,
                              samples=max(16, PANEL_SAMPLES // (8 if preview else 1))))
    return [dict(scene="panels", out_dir=str(rdir), palette=_face_palette(), light=G.LIGHT,
                 meshes=list(meshes.values()), shots=shots)]


def stage_render(gpu: int, preview: bool = False) -> None:
    jdir = CACHE / "jobs"
    jdir.mkdir(parents=True, exist_ok=True)
    # PCI order, so --gpu means the card nvidia-smi shows under that index
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu))
    for job in render_jobs(preview):
        jp = jdir / f"{job['scene']}{'_preview' if preview else ''}.json"
        jp.write_text(json.dumps(job, indent=1))
        print(f"[render] scene {job['scene']}: {len(job['shots'])} shots on GPU {gpu}", flush=True)
        subprocess.run([str(GROWPY_PY), "-I", str(RENDER_SCRIPT), "--", str(jp)], env=env,
                       check=True)


# ==========================================================================
# compose stage
# ==========================================================================
STATE_NAME = {"o": "Original", "minor": "Minor", "major": "Major"}
PART_NAME = {"leaf": ["Leaf"], "wood": ["Twig wood"], "bark": ["Stem and", "branches"]}
GROUPS = ("bark", "wood", "leaf")         # the appendix's row groups


def _faces(facts, key, part, s) -> int:
    sp = facts["species"][key]
    return sp["bark"][s]["faces"] if part == "bark" else sp["panels"][part][s]["faces"]


def _fmt(n: int, part: str = "") -> str:
    """Face counts; a whole trunk's always in millions."""
    return f"{n / 1e6:.2f}\u2009M" if part == "bark" else f"{n:,}"


def _subtitle(facts, key, part, s, unit="") -> str:
    """Faces of what a panel shows: the leaf, the twig model's wood, the whole trunk;
    with the share of the original."""
    n, n0 = _faces(facts, key, part, s), _faces(facts, key, part, "o")
    if s == "o":
        return f"{_fmt(n, part)}{unit}"
    return f"{_fmt(n, part)}{unit} ({100 * n / n0:.0f}%)"


def _nice(limit_m: float) -> float:
    """The longest 1, 2 or 5 x 10^k meters not above limit_m."""
    e = 10.0 ** np.floor(np.log10(limit_m))
    return max(v * e for v in (1, 2, 5) if v * e <= limit_m)


def _bar_label(m: float) -> str:
    return f"{m * 100:g}\u2009cm" if m >= 0.01 else f"{m * 1000:g}\u2009mm"


class _Page:
    """Inch-space drawing on a figure, y running down, as in the other mesh figures."""

    def __init__(self, fig_h: float):
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
        self.h = fig_h
        self.fig = plt.figure(figsize=(G.FIG_W, fig_h))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, G.FIG_W)
        self.ax.set_ylim(fig_h, 0)
        self.ax.set_axis_off()
        self.ax.set_zorder(10)               # text, bars and frames over the images

    def text(self, x, y, s, **kw):
        kw.setdefault("color", G.INK)
        return self.ax.text(x, y, s, **kw)

    def image(self, x, y, w, path):
        """A render, flattened onto white at the print resolution, framed like the
        column panels of fig:mesh-to-point-cloud; returns its height."""
        from matplotlib.patches import Rectangle
        im = G._load(path)
        flat, _ = MP._flat(im, (0, 0, im.shape[1], im.shape[0]), w)
        h = w * im.shape[0] / im.shape[1]
        ax = self.fig.add_axes([x / G.FIG_W, 1 - (y + h) / self.h, w / G.FIG_W, h / self.h])
        ax.set_axis_off()
        ax.imshow(flat, interpolation="none")
        ax.set_xlim(-0.5, flat.shape[1] - 0.5)
        ax.set_ylim(flat.shape[0] - 0.5, -0.5)
        self.ax.add_patch(Rectangle((x, y), w, h, fill=False, lw=0.5, ec=MP.RULE))
        return h

    def arrow(self, x0, x1, y):
        from matplotlib.patches import FancyArrowPatch
        self.ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=8,
                                          lw=0.8, color=G.MUTED, shrinkA=0, shrinkB=0))

    def vbar(self, x, y_bottom, n_in, label):
        """Vertical bar with end ticks rising n_in from y_bottom, label to its left."""
        kw = dict(color=G.INK, lw=0.8, solid_capstyle="butt")
        self.ax.plot([x - 0.03, x + 0.03], [y_bottom] * 2, **kw)
        self.ax.plot([x - 0.03, x + 0.03], [y_bottom - n_in] * 2, **kw)
        self.ax.plot([x, x], [y_bottom, y_bottom - n_in], color=G.INK, lw=1.0,
                     solid_capstyle="butt")
        self.text(x - 0.07, y_bottom - n_in / 2, label, rotation=90, ha="center", va="center",
                  fontsize=G.FS_BAR)

    def hbar_inline(self, x_right, y, n_in, label):
        """Horizontal bar with end ticks ending at x_right, label to its left."""
        kw = dict(color=G.INK, lw=0.8, solid_capstyle="butt")
        for xx in (x_right - n_in, x_right):
            self.ax.plot([xx, xx], [y - 0.03, y + 0.03], **kw)
        self.ax.plot([x_right - n_in, x_right], [y, y], color=G.INK, lw=1.0, solid_capstyle="butt")
        self.text(x_right - n_in - 0.04, y, label, ha="right", va="center", fontsize=G.FS_BAR)

    def save(self, stem: Path):
        import matplotlib.pyplot as plt
        self.fig.savefig(f"{stem}.pdf", dpi=G.IMG_DPI)
        self.fig.savefig(f"{stem}.png", dpi=300)
        plt.close(self.fig)
        print(f"[compose] {stem}.pdf / .png  ({G.FIG_W:.2f} x {self.h:.2f} in)")


def _render(rdir, figure, key, part, s) -> Path:
    return rdir / f"{figure}_{key}_{part}_{s}.png"


def _species_head(page, x, w, y, key):
    """Common and Latin name over a column, as in fig:grove-meshes; returns both."""
    common, latin = next(v[1:] for v in G.SPECIES.values() if v[0] == key)
    return (page.text(x + w / 2, y, common, ha="center", va="top", fontsize=G.FS_NAME),
            page.text(x + w / 2, y + 0.135, latin, ha="center", va="top", fontsize=G.FS_LATIN,
                      color=G.MUTED, style="italic"))


def _shrink_group(page, texts, max_w_in):
    """One size for a group of texts: the size their widest member needs to fit
    max_w_in (fig:grove-meshes sizes its species names the same way)."""
    r = page.fig.canvas.get_renderer()
    size = min(t.get_fontsize() for t in texts)
    while size > 5.5 and max(t.get_window_extent(r).width / page.fig.dpi for t in texts) > max_w_in:
        size -= 0.1
        for t in texts:
            t.set_fontsize(size)
    return size


def compose_main(facts, rdir, stem):
    """fig:mesh-simplification: beech and silver fir, original and as scanned."""
    label_w, arrow_w, block_gap = 0.74, 0.22, 0.36
    pw = (G.FIG_W - label_w - 2 * arrow_w - block_gap) / 4
    win = facts["windows"]
    asp = {p: (lambda w: (w[3] - w[1]) / (w[2] - w[0]))(win[f"{MAIN_KEYS[0]}_{p}"])
           for p in ("leaf", "wood", "bark")}
    head_h, coltitle_h, sub_h, sep = 0.30, 0.19, 0.17, 0.09
    rows, y = {}, 0.02
    rows["head"] = y; y += head_h
    rows["coltitle"] = y; y += coltitle_h
    for p in ("leaf", "wood", "bark"):
        rows[p] = y
        y += pw * asp[p] + sub_h + sep
    page = _Page(y - sep + 0.02)
    xs = {}
    for b, key in enumerate(MAIN_KEYS):
        x0 = label_w + b * (2 * pw + arrow_w + block_gap)
        xs[key] = (x0, x0 + pw + arrow_w)
        _species_head(page, x0, 2 * pw + arrow_w, rows["head"], key)
        for x, t in zip(xs[key], ("Original", "As scanned")):
            page.text(x + pw / 2, rows["coltitle"] + 0.03, t, ha="center", va="top",
                      fontsize=G.FS_BAR, color=G.MUTED)
    for i, p in enumerate(("leaf", "wood", "bark")):
        y = rows[p]
        page.text(0.0, y + 0.03, f"({'abc'[i]})", fontsize=G.FS_ROW, va="top", fontweight="bold")
        for k, ln in enumerate(PART_NAME[p]):
            page.text(0.0, y + 0.03 + (k + 1) * 0.135, ln, fontsize=G.FS_ROW_SUB, va="top")
        for b, key in enumerate(MAIN_KEYS):
            h = 0.0
            for x, s in zip(xs[key], ("o", "minor")):
                h = page.image(x, y, pw, _render(rdir, "main", key, p, s))
                page.text(x + pw / 2, y + h + 0.035, _subtitle(facts, key, p, s, " faces"),
                          ha="center", va="top", fontsize=G.FS_BAR, color=G.MUTED)
            page.arrow(xs[key][0] + pw + 0.04, xs[key][1] - 0.04, y + h / 2)
            w = win[f"{key}_{p}"]
            in_per_m = pw / (w[2] - w[0])
            # one bar per row where both species share a frame, else one per species
            if b == 0 or p == "leaf":
                m = _nice(0.45 * (w[3] - w[1]))
                xb = label_w - 0.08 if b == 0 else xs[key][0] - 0.10
                page.vbar(xb, y + h - 0.02, m * in_per_m, _bar_label(m))
    page.save(stem)


def compose_appendix(facts, rdir, stem):
    """fig:mesh-simplification-all: six species, every plant part, both settings."""
    label_w, gap = 0.80, 0.04
    pw = (G.FIG_W - label_w - 5 * gap) / 6
    win = facts["windows"]
    asp = {p: (lambda w: (w[3] - w[1]) / (w[2] - w[0]))(win[f"{KEYS[0]}_{p}"]) for p in GROUPS}
    head_h, sub_h, bar_h, group_sep = 0.29, 0.115, 0.13, 0.06
    y = 0.02
    rows = dict(head=y)
    y += head_h
    for p in GROUPS:
        for s in STATES:
            rows[(p, s)] = y
            y += pw * asp[p] + sub_h
        if p == "leaf":                       # the leaves' own scale bars
            rows["leaf_bars"] = y
            y += bar_h
        y += group_sep
    page = _Page(y - group_sep + 0.01)
    xs = [label_w + i * (pw + gap) for i in range(6)]
    heads = [_species_head(page, xs[i], pw, rows["head"], key) for i, key in enumerate(KEYS)]
    # names may use the gap beside their column, as in fig:grove-meshes
    for j in range(2):
        _shrink_group(page, [h[j] for h in heads], pw + gap)

    def group_label(p, y0, y1):
        page.text(0.0, (y0 + y1) / 2, " ".join(PART_NAME[p]), rotation=90, ha="left",
                  va="center", fontsize=G.FS_ROW, fontweight="bold")

    def common_bar(p, key, y, h):
        """One frame for all species of a group: one vertical bar at the left."""
        w = win[f"{key}_{p}"]
        m = _nice(0.45 * (w[3] - w[1]))
        page.vbar(label_w - 0.08, y + h - 0.02, m * pw / (w[2] - w[0]), _bar_label(m))

    for p in GROUPS:
        h = pw * asp[p]
        group_label(p, rows[(p, "o")], rows[(p, "major")] + h)
        for s in STATES:
            y = rows[(p, s)]
            page.text(0.20, y + h / 2, STATE_NAME[s], va="center", fontsize=G.FS_ROW_SUB)
            for i, key in enumerate(KEYS):
                page.image(xs[i], y, pw, _render(rdir, "appendix", key, p, s))
                page.text(xs[i] + pw / 2, y + h + 0.02, _subtitle(facts, key, p, s),
                          ha="center", va="top", fontsize=G.FS_BAR - 0.8, color=G.MUTED)
            if p in ("bark", "wood") and s == "o":
                common_bar(p, KEYS[0], y, h)
        if p == "leaf":
            # each species' leaf at its own scale, the same in all three rows: its bar
            # under the column, label to the left
            for i, key in enumerate(KEYS):
                w = win[f"{key}_leaf"]
                m = _nice(0.3 * (w[2] - w[0]))
                n_in = m * pw / (w[2] - w[0])
                page.hbar_inline(xs[i] + pw / 2 + 0.17, rows["leaf_bars"] + 0.06, n_in,
                                 _bar_label(m))
    page.save(stem)


def stage_compose(preview: bool = False) -> None:
    import matplotlib
    matplotlib.use("Agg")
    facts = json.loads((OUT / "facts.json").read_text())
    rdir = CACHE / ("renders_preview" if preview else "renders")
    tag = "_preview" if preview else ""
    compose_main(facts, rdir, OUT / f"fig_mesh_simplification{tag}")
    compose_appendix(facts, rdir, OUT / f"fig_mesh_simplification_all{tag}")


# ==========================================================================
# CLI
# ==========================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", choices=["protos", "grow", "detail", "render", "compose", "all"],
                    default="all")
    ap.add_argument("--gpu", type=int, default=1,
                    help="the ONE GPU the Cycles renders may use (index in PCI order)")
    ap.add_argument("--preview", action="store_true",
                    help="render at 1/3 resolution and 1/8 samples into cache/renders_preview/")
    ap.add_argument("--force", action="store_true",
                    help="rebuild the prototypes and regrow the trunks even if cached")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage in ("protos", "all"):
        stage_protos(force=args.force)
    if args.stage in ("grow", "all"):
        stage_grow(force=args.force)
    if args.stage in ("detail", "all"):
        stage_detail()
    if args.stage in ("render", "all"):
        stage_render(args.gpu, preview=args.preview)
    if args.stage in ("compose", "all"):
        stage_compose(preview=args.preview)


if __name__ == "__main__":
    main()
