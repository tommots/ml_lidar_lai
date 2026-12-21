#!/usr/bin/env python
"""From The Grove mesh to the synthetic point cloud: the mesh as scanned and its returns.

Methods figure for the synthetic point clouds (fig:mesh-to-point-cloud): the stand
mesh as scanned and the point cloud HELIOS++ recorded from it. The comparison of
original and simplified mesh is fig:mesh-simplification
(scripts/plot_mesh_simplification.py).

Panels
------
    a  the stand mesh as it was scanned, i.e. simplified     STAND forest_combined.obj
    b  its HELIOS++ point cloud, the same view                STAND pulse10 scan
    then a column of the beech crown top, seen from above:
    c  the mesh as scanned                                    STAND forest_combined.obj
    d  the returns HELIOS++ recorded in the column, over c    STAND pulse10 scan

The original column (below) is not drawn. It is rebuilt, because
facts.json reports the returns' distance to it and the column's original faces,
and leaf_pairs.csv is the source of the paper's beech-blade sentence.

STAND is the six-species stand of fig:grove-meshes at 60 % foliation, one of the
51 stands of the paper's training data (foliation <= 75 %). The column is chosen
by rule, not by eye: COLUMN_SIDE wide, centered over the stem of the beech (the
dominant species of the ECOSENSE forest), from the highest leaf in it down by
COLUMN_DEPTH. Within the top meter every return is a first return, because the
dead zone of the 10 ns pulse is about 1.1 m (app:vls).

The original column (not drawn)
-------------------------------
growpy keeps no unsimplified mesh. It does not need to be regrown, though: growpy
writes a tree as its trunk (stem and branches) plus rigid copies of a few twig
prototypes, and it simplifies each prototype once, before copying it
(growpy/src/growpy/io/obj_export.py, convert_tree_to_obj_direct). So:
    1. --stage protos reads each beech prototype from The Grove's twig asset and
       simplifies it with growpy's own functions and the stand-time ratios
       (plot_grove_meshes.LEAF_RATIO / WOODY_RATIO; scripts/
       plot_mesh_to_point_cloud_protos.py, growpy env). The simplified vertex and
       face counts must equal the ones growpy logged when it built the stand.
    2. --stage detail splits the beech of the fully foliated stand, the only stand
       whose per-tree OBJs are on disk, into its trunk and its 37,433 twig copies, and
       fits each copy's rotation and translation to its simplified prototype
       (largest residual must stay below the 1e-6 m rounding of the OBJ).
       Placing the original prototype at the same transforms gives the original
       mesh. The beech trunk of this stand is at full resolution (growpy did not
       decimate trunks above 5 million faces when it built the stand), so it is
       the same in the original and the simplified column.
    3. The 60 % stand was made from the fully foliated one by deleting whole
       leaves (mesh_foliage_degree.py of the mesh pipeline); its file is an
       ordered subset of the fully foliated one, so a simplified leaf survives if
       its vertices are still there. Each simplified leaf maps to one original
       leaf (area-weighted centroids within a few mm, the next leaf >= 3 cm
       away), and an original leaf is kept with its simplified leaf.
The simplified column built this way must match the 60 % OBJ face for face.

Stages
------
    --stage protos    the beech twig prototypes (growpy env)   -> cache/protos_*.npz
    --stage detail    instances, leaf survival, the column and  -> cache/*.npz,
                      the stand points; all facts                  facts.json, *.csv
    --stage render    Blender Cycles renders (growpy env bpy,   -> cache/renders/
                      one GPU, see --gpu)
    --stage compose   the figure                                -> fig_mesh_to_point_cloud.*
    --stage all       all four

Outputs  (runs/summary/mesh_to_point_cloud/)
--------------------------------------------
    fig_mesh_to_point_cloud.{pdf,png}
    facts.json            every number the caption or the text may quote
    leaf_pairs.csv        each beech leaf before and after simplification
    cache/                prototypes, column meshes and points, render jobs, renders

Reads the meshes, the scans and growpy, and writes nothing outside OUT
(runs/summary/mesh_to_point_cloud/).

Run with the project env:
    python \\
        scripts/plot_mesh_to_point_cloud.py --stage all --gpu 1
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import plot_grove_meshes as G  # noqa: E402  palette, light, ratios and compose helpers
from ml_lidar_lai.utils import upstream as U  # noqa: E402
import plot_methods_overview as MO  # noqa: E402  color map and height scale of its clouds

OUT = REPO / "runs" / "summary" / "mesh_to_point_cloud"
CACHE = OUT / "cache"

# --------------------------------------------------------------------------
# Upstream locations (read-only)
# --------------------------------------------------------------------------
MESH_ROOT = G.MESH_ROOT
SCAN_ROOT = U.get("helios") / "example_notebooks" / "output" / "ml_data" / "spacing_13_68m_pulse10"
GROWPY, GROWPY_PY = G.GROWPY, G.GROWPY_PY
PROTO_SCRIPT = REPO / "scripts" / "plot_mesh_to_point_cloud_protos.py"
RENDER_SCRIPT = REPO / "scripts" / "plot_mesh_to_point_cloud_render.py"

# --------------------------------------------------------------------------
# What the figure shows
# --------------------------------------------------------------------------
STAND = f"{G.FAMILY}_foliage060"
FULL = G.STAND_FULL                       # its fully foliated parent (per-tree OBJs)
SPECIES = "Selected European beech"
KEY = G.SPECIES[SPECIES][0]
COLUMN_SIDE = 0.30                        # m
COLUMN_DEPTH = 1.0                        # m below the highest leaf in the column
COLUMN_MARGIN = 0.10                      # m of geometry beyond the frame, so leaves run out of it
STAND_BOX = (-11.0, 11.0, -9.0, 9.0)      # m, x0 x1 y0 y1: returns shown in b
LEAF, TWIG, BARK = 0, 1, 2                # plant part per face of the column meshes

# Height color of the returns (b, d): the color map and height scale of the
# point cloud in fig:overview (a), a stand of the same family and height, so the
# paper's point clouds are colored alike
HEIGHT_CMAP, HEIGHT_CLIM = MO.CLOUD_CMAP, MO.STAND_CLOUD_CLIM
STAND_EL_DEG = 30.0
STAND_CAM = dict(dir=G.view_dir(-30, STAND_EL_DEG), ortho_scale=17.5, res=(1700, 1250),
                 target=(0.0, 0.0, 4.4))
COLUMN_RES = 1500                         # px, square top view of the column
WIRE = dict(px=3.3, hex={"leaf": "#2c4a1a", "twig": "#2b2118", "bark": "#3e3d39"})
FADE = 0.38                               # (d): the render of (c), in gray, at this share of its contrast
AO_MIX = 0.4                              # ambient-occlusion darkening of the points in (b)
POINT_R = dict(stand=0.009, column=0.0021)   # m
RULE = "#cfcfcf"                          # frame of the column panels
SAMPLES = dict(stand=160, points=128, column=192)
TOP_SUN = G.TOP_SUN


def _stand_trees():
    import pandas as pd
    df = pd.read_csv(MESH_ROOT / STAND / "stand_6trees.csv")
    return {int(r.fid): (r.species, float(r.x), float(r.y)) for r in df.itertuples()}


def _tree():
    """(fid, (x, y)) of the detail tree in the stand."""
    hits = [(fid, (x, y)) for fid, (sp, x, y) in _stand_trees().items() if sp == SPECIES]
    assert len(hits) == 1
    return hits[0]


def _scan_las(stand: str) -> Path:
    hits = sorted((SCAN_ROOT / stand).glob("*/combined/combined_points_classified.las"))
    assert len(hits) == 1, f"{stand}: expected one scan, found {hits}"
    return hits[0]


def _gen_log(stand: str) -> Path:
    hits = sorted((MESH_ROOT / stand).glob("forest_generation_*.log"))
    assert len(hits) == 1, f"{stand}: expected one generation log, found {hits}"
    return hits[0]


def _ramp(z: np.ndarray) -> np.ndarray:
    """sRGB (N, 3) in [0, 1] of the height color map, as VTK draws it in fig:overview."""
    import matplotlib
    lo, hi = HEIGHT_CLIM
    t = np.clip((np.asarray(z, float) - lo) / (hi - lo), 0.0, 1.0)
    return matplotlib.colormaps[HEIGHT_CMAP](t)[:, :3]


def _to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


# ==========================================================================
# protos stage
# ==========================================================================
def _logged_protos(stand: str, key: str) -> dict:
    """Simplified prototype counts and trunk handling growpy logged for one tree."""
    text = _gen_log(stand).read_text(errors="replace")
    m = re.search(rf"Start export {key} tree_\d+:(.*?)Export complete {key}", text, re.S)
    assert m, f"no export block for {key} in {_gen_log(stand)}"
    block = m.group(1)
    protos = {int(k): (int(v), int(f)) for k, v, f in
              re.findall(r"Twig proto (\d+): (\d+) verts, (\d+) faces", block)}
    trunk = re.search(r"Trunk: ([\d,]+) verts, ([\d,]+) faces", block)
    inst = re.search(r"OBJ direct: \S+ \(([\d,]+) trunk \+ ([\d,]+) twig faces, ([\d,]+) instances",
                     block)
    num = lambda s: int(s.replace(",", ""))
    return dict(protos=protos, trunk_verts=num(trunk.group(1)), trunk_faces=num(trunk.group(2)),
                trunk_full_resolution="skipping Blender decimation" in block,
                twig_faces=num(inst.group(2)), instances=num(inst.group(3)))


def stage_protos(force: bool = False) -> None:
    out = CACHE / f"protos_{KEY}.npz"
    CACHE.mkdir(parents=True, exist_ok=True)
    if force or not out.exists():
        ratios = {"bark": G.WOODY_RATIO, "wood": G.WOODY_RATIO, "leaf": G.LEAF_RATIO[KEY],
                  "fruit": G.WOODY_RATIO}
        rp = CACHE / f"ratios_{KEY}.json"
        rp.write_text(json.dumps(ratios))
        env = dict(os.environ, PYTHONPATH=f"{GROWPY / 'src'}:{GROWPY / 'src' / 'the_grove_22' / 'modules'}")
        env.pop("GROWPY_CONFIG", None)
        print(f"[protos] {SPECIES} at {ratios}", flush=True)
        subprocess.run([str(GROWPY_PY), str(PROTO_SCRIPT), SPECIES, str(rp), str(out)],
                       cwd=GROWPY, env=env, check=True)
    P = np.load(out)
    logged = _logged_protos(FULL, KEY)["protos"]
    got = {k: (len(P[f"p{k}_sv"]), len(P[f"p{k}_sf"])) for k in range(int(P["n_protos"]))}
    assert got == logged, f"simplified prototypes {got} differ from the stand log {logged}"
    print(f"[protos] {len(got)} prototypes match the stand's generation log: {got}")


# ==========================================================================
# detail stage
# ==========================================================================
def read_obj(path: Path):
    """Vertices, triangles (0-based), group id per face and group names of an OBJ."""
    data = path.read_bytes()
    vl, fl, groups, gstart = [], [], [], []
    for ln in data.split(b"\n"):
        c = ln[:2]
        if c == b"v ":
            vl.append(ln[2:])
        elif c == b"f ":
            fl.append(ln[2:])
        elif ln.startswith(b"usemtl "):
            groups.append(ln[7:].strip().decode())
            gstart.append(len(fl))
    del data
    V = np.fromstring(b" ".join(vl), sep=" ").reshape(-1, 3)
    F = np.fromstring(b" ".join(fl), sep=" ", dtype=np.int64).reshape(-1, 3) - 1
    gid = np.zeros(len(F), np.int32)
    for k, s in enumerate(gstart):
        gid[s:] = k
    return V, F, gid, groups


def read_combined_tree(path: Path, prefix: str):
    """The part of a combined stand OBJ that belongs to one tree (material prefix
    tNN_): growpy writes all vertices first, then the faces tree by tree."""
    groups, gstart, fl = [], [], []
    with open(path, "rb") as f:
        for ln in f:
            if ln[:2] == b"v ":
                continue
            if ln.startswith(b"usemtl "):
                name = ln[7:].strip().decode()
                if not name.startswith(prefix):
                    if groups:
                        break
                    continue
                groups.append(name)
                gstart.append(len(fl))
            elif ln[:2] == b"f " and groups:
                fl.append(ln[2:])
    F = np.fromstring(b" ".join(fl), sep=" ", dtype=np.int64).reshape(-1, 3) - 1
    gid = np.zeros(len(F), np.int32)
    for k, s in enumerate(gstart):
        gid[s:] = k
    used = int(F.max()) + 1
    assert int(F.min()) == 0, "the tree is not the first in the combined OBJ"
    with open(path, "rb") as f:
        vl = [ln[2:] for ln in itertools.islice((ln for ln in f if ln[:2] == b"v "), used)]
    V = np.fromstring(b" ".join(vl), sep=" ").reshape(-1, 3)
    return V, F, gid, groups


def count_faces(path: Path) -> int:
    n, tail = 0, b""
    with open(path, "rb") as f:
        while chunk := f.read(1 << 26):
            buf = tail + chunk
            n += buf.count(b"\nf ")
            tail = buf[-2:]                  # a "\nf " split across two reads counts once
    return n


def kabsch(P, Q):
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, qc - R @ pc


def leaf_components(V, F):
    """Leaf id per face and area-weighted centroid per leaf (a leaf is one
    connected sheet of faces, as mesh_foliage_degree.py counts them)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(V)
    r = np.concatenate([F[:, 0], F[:, 1], F[:, 2]])
    c = np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    _, lab = connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)),
                                  directed=False)
    _, inv = np.unique(lab[F[:, 0]], return_inverse=True)
    a = tri_area(V, F)
    fc = V[F].mean(1)
    A = np.bincount(inv, weights=a)
    C = np.stack([np.bincount(inv, weights=a * fc[:, i]) for i in range(3)], 1) / A[:, None]
    return inv, A, C


def tri_area(V, F):
    return 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)


def point_triangle_distance(p, a, b, c):
    """Distance of each point to the nearest of the triangles (a, b, c), brute force
    (Ericson, Real-Time Collision Detection, 5.1.5)."""
    p = p[:, None, :]
    a, b, c = a[None], b[None], c[None]
    ab, ac = b - a, c - a
    ap, bp, cp = p - a, p - b, p - c
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    safe = lambda x: np.where(x == 0, 1e-30, x)
    den = safe(va + vb + vc)
    q = a + ab * (vb / den)[..., None] + ac * (vc / den)[..., None]
    for mask, val in (
            ((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0),
             b + (c - b) * ((d4 - d3) / safe((d4 - d3) + (d5 - d6)))[..., None]),
            ((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + ac * (d2 / safe(d2 - d6))[..., None]),
            ((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + ab * (d1 / safe(d1 - d3))[..., None]),
            ((d6 >= 0) & (d5 <= d6), np.broadcast_to(c, q.shape)),
            ((d3 >= 0) & (d4 <= d3), np.broadcast_to(b, q.shape)),
            ((d1 <= 0) & (d2 <= 0), np.broadcast_to(a, q.shape))):
        q = np.where(mask[..., None], val, q)
    return np.linalg.norm(p - q, axis=-1).min(1)


def _proto_tables(P):
    """Per prototype: original and simplified wood/leaf faces, leaf ids and the
    simplified -> original leaf match."""
    T = {}
    for k in range(int(P["n_protos"])):
        d = {}
        for s in ("o", "s"):
            V, F, C = P[f"p{k}_{s}v"], P[f"p{k}_{s}f"], P[f"p{k}_{s}c"]
            lm = C == "leaf"
            linv, A, cen = leaf_components(V, F[lm])
            d[s] = dict(V=V, Fw=F[~lm], Fl=F[lm], linv=linv, A=A, cen=cen,
                        faces=len(F), leaf_faces=int(lm.sum()))
        dist = np.linalg.norm(d["s"]["cen"][:, None] - d["o"]["cen"][None], axis=2)
        match = dist.argmin(1)
        assert len(set(match.tolist())) == len(match) == len(d["o"]["A"]), f"proto {k}: leaf match"
        srt = np.sort(dist, 1)
        d["match"] = match
        d["match_mm"] = float(srt[:, 0].max() * 1000)
        d["next_mm"] = float((srt[:, 1].min() if srt.shape[1] > 1 else np.inf) * 1000)
        T[k] = d
    return T


def _leaf_pairs(P, T, rng):
    """Faces, area and surface deviation of every leaf before and after simplification."""
    def sample(V, F, n):
        tri = V[F]
        a = tri_area(V, F)
        idx = rng.choice(len(F), n, p=a / a.sum())
        r1, r2 = rng.random(n), rng.random(n)
        s = np.sqrt(r1)[:, None]
        t = tri[idx]
        return t[:, 0] * (1 - s) + t[:, 1] * (s * (1 - r2[:, None])) + t[:, 2] * (s * r2[:, None])
    rows = []
    for k, d in T.items():
        o, s = d["o"], d["s"]
        for j in range(len(s["A"])):
            fo, fs = o["Fl"][o["linv"] == d["match"][j]], s["Fl"][s["linv"] == j]
            po = np.vstack([sample(o["V"], fo, 3000), o["V"][np.unique(fo)]])
            ps = np.vstack([sample(s["V"], fs, 3000), s["V"][np.unique(fs)]])
            d_os = point_triangle_distance(po, *(s["V"][fs[:, i]] for i in range(3)))
            d_so = point_triangle_distance(ps, *(o["V"][fo[:, i]] for i in range(3)))
            rows.append(dict(proto=k, twig=str(P[f"p{k}_key"]), leaf=j,
                             faces_original=len(fo), faces_simplified=len(fs),
                             area_original_cm2=o["A"][d["match"][j]] * 1e4,
                             area_simplified_cm2=s["A"][j] * 1e4,
                             length_cm=float(np.ptp(o["V"][np.unique(fo)], 0).max() * 100),
                             max_dev_original_to_simplified_mm=float(d_os.max() * 1000),
                             max_dev_simplified_to_original_mm=float(d_so.max() * 1000),
                             p95_dev_mm=float(np.percentile(np.r_[d_os, d_so], 95) * 1000)))
    return rows


def stage_detail() -> None:
    import laspy
    import pandas as pd
    from scipy.spatial import cKDTree

    CACHE.mkdir(parents=True, exist_ok=True)
    fid, (tx, ty) = _tree()
    tid = f"t{fid:02d}"
    off = np.array([tx, ty, 0.0])
    P = np.load(CACHE / f"protos_{KEY}.npz")
    T = _proto_tables(P)
    log = _logged_protos(FULL, KEY)
    # the original column takes its stem and branches from the scanned mesh, which
    # is only right where growpy left the trunk undecimated
    assert log["trunk_full_resolution"], f"{KEY}: trunk was decimated, its original is unknown"
    facts = dict(stand=STAND, full_stand=FULL, species=SPECIES, tree=tid, stem_xy=[tx, ty])

    # ---- 1. the fully foliated tree: trunk + rigid copies of the prototypes ------
    obj = MESH_ROOT / FULL / KEY / f"tree_{fid:04d}" / f"{KEY}_tree_{fid:04d}_helios.obj"
    V, F, gid, groups = read_obj(obj)
    bark_g = [i for i, g in enumerate(groups) if g == f"{tid}_bark"]
    n_trunk_v = int(F[np.isin(gid, bark_g)].max()) + 1
    assert n_trunk_v == log["trunk_verts"], (n_trunk_v, log["trunk_verts"])
    inst, lo = {}, n_trunk_v
    for k in sorted(T):
        stem = Path(str(P[f"p{k}_file"])).stem.replace("_skeletal", "").replace("_static", "")
        gk = [i for i, g in enumerate(groups) if g.split(":")[0] == f"{tid}_{stem}"]
        nf = int(np.isin(gid, gk).sum())
        fpi, nv = T[k]["s"]["faces"], len(T[k]["s"]["V"])
        assert nf % fpi == 0, f"proto {k}: {nf} faces, {fpi} per copy"
        n = nf // fpi
        Q = V[lo:lo + n * nv].reshape(n, nv, 3)
        Rs, ts, worst = np.empty((n, 3, 3)), np.empty((n, 3)), 0.0
        for i in range(n):
            Rs[i], ts[i] = kabsch(T[k]["s"]["V"], Q[i])
            worst = max(worst, float(np.abs(T[k]["s"]["V"] @ Rs[i].T + ts[i] - Q[i]).max()))
        assert worst < 2e-6, f"proto {k}: a copy is not a rigid copy ({worst:.2e} m)"
        inst[k] = dict(lo=lo, n=n, R=Rs, t=ts + off)
        print(f"[detail] proto {k}: {n} copies, largest residual {worst:.1e} m", flush=True)
        lo += n * nv
    assert lo == len(V) and sum(v["n"] for v in inst.values()) == log["instances"]
    V100 = V
    del F, gid

    # ---- 2. which simplified leaves survive in the 60 % stand -----------------------
    V60, F60, gid60, groups60 = read_combined_tree(MESH_ROOT / STAND / "forest_combined.obj",
                                                   f"{tid}_")
    kd = cKDTree(V60)
    surv, kept, total = {}, 0, 0
    for k, d in T.items():
        s = d["s"]
        nv = len(s["V"])
        lv = [np.unique(s["Fl"][s["linv"] == j]) for j in range(len(s["A"]))]
        rep = np.array([v[0] for v in lv])
        q = V100[inst[k]["lo"] + np.arange(inst[k]["n"])[:, None] * nv + rep[None]] + off
        dist, _ = kd.query(q.reshape(-1, 3), distance_upper_bound=5e-6)
        surv[k] = np.isfinite(dist).reshape(inst[k]["n"], len(rep))
        kept += int(surv[k].sum())
        total += surv[k].size
    facts["leaves_kept_share_f060"] = kept / total
    print(f"[detail] {kept:,} of {total:,} beech leaves survive at 60 % "
          f"({kept / total:.3f})", flush=True)

    # ---- 3. the column ---------------------------------------------------------
    h = COLUMN_SIDE / 2
    leaf_g = [i for i, g in enumerate(groups60) if g.endswith("Leaves")]
    lf60 = F60[np.isin(gid60, leaf_g)]
    near = np.all(np.abs(V60[lf60].mean(1)[:, :2] - [tx, ty]) <= h, axis=1)
    z_top = float(V60[lf60[near]].reshape(-1, 3)[:, 2].max())
    zlo, zhi = z_top - COLUMN_DEPTH, z_top + 0.01
    lo3 = np.array([tx - h, ty - h, zlo])
    hi3 = np.array([tx + h, ty + h, zhi])
    m3 = np.array([COLUMN_MARGIN, COLUMN_MARGIN, 0.0])

    def inside(p, margin=False):
        e = m3 if margin else 0.0
        return np.all((p >= lo3 - e) & (p <= hi3 + e), axis=-1)

    meshes = {s: dict(v=[], f=[], part=[], col=[]) for s in ("o", "s")}

    def add(s, Vx, Fx, part, in_col):
        mm = meshes[s]
        base = sum(len(x) for x in mm["v"])
        used, inv = np.unique(Fx.ravel(), return_inverse=True)
        mm["v"].append(Vx[used])
        mm["f"].append(inv.reshape(-1, 3) + base)
        mm["part"].append(np.full(len(Fx), part, np.int32))
        mm["col"].append(np.broadcast_to(in_col, (len(Fx),)).copy())

    column_leaves = []
    for k, d in T.items():
        I = inst[k]
        cand = np.nonzero(np.all((I["t"] >= lo3 - 0.6) & (I["t"] <= hi3 + 0.6), axis=1))[0]
        for i in cand:
            scen = d["s"]["cen"] @ I["R"][i].T + I["t"][i]
            for s in ("o", "s"):
                Vx = d[s]["V"] @ I["R"][i].T + I["t"][i]
                fw = d[s]["Fw"]
                c = Vx[fw].mean(1)
                keep = inside(c, margin=True)
                if keep.any():
                    add(s, Vx, fw[keep], TWIG, inside(c[keep]))
                for j in range(len(scen)):
                    if not surv[k][i, j] or not inside(scen[j], margin=True):
                        continue
                    lid = j if s == "s" else d["match"][j]
                    add(s, Vx, d[s]["Fl"][d[s]["linv"] == lid], LEAF, bool(inside(scen[j])))
                    if s == "s" and inside(scen[j]):
                        column_leaves.append((len(d["o"]["Fl"][d["o"]["linv"] == d["match"][j]]),
                                              len(d["s"]["Fl"][d["s"]["linv"] == j])))
    bark = F60[np.isin(gid60, [i for i, g in enumerate(groups60) if g == f"{tid}_bark"])]
    bc = V60[bark].mean(1)
    kb = inside(bc, margin=True)
    for s in ("o", "s"):
        add(s, V60, bark[kb], BARK, inside(bc[kb]))
    cache = {}
    for s in ("o", "s"):
        mm = meshes[s]
        cache[f"{s}_v"] = np.vstack(mm["v"]).astype(np.float32)
        cache[f"{s}_f"] = np.vstack(mm["f"]).astype(np.int32)
        cache[f"{s}_part"] = np.concatenate(mm["part"])
        cache[f"{s}_incol"] = np.concatenate(mm["col"])

    # check: the simplified column is the 60 % mesh, face for face
    sv, sf = cache["s_v"], cache["s_f"]
    ref = []
    for gi, g in enumerate(groups60):
        Fg = F60[gid60 == gi]
        c = V60[Fg].mean(1)
        if g.endswith("Leaves"):
            linv, _, cen = leaf_components(V60, Fg)
            ok = inside(cen, margin=True)[linv]
        else:
            ok = inside(c, margin=True)
        ref.append(V60[Fg[ok]].reshape(-1, 3))
    ref = np.vstack(ref)
    mine = sv[sf].reshape(-1, 3)
    assert len(ref) == len(mine), f"simplified column {len(mine) // 3} faces, 60 % OBJ {len(ref) // 3}"
    dd, _ = cKDTree(ref).query(mine)
    assert dd.max() < 2e-6, f"simplified column deviates from the 60 % OBJ by {dd.max():.2e} m"
    print(f"[detail] column: {len(sf):,} simplified faces, identical to the 60 % OBJ", flush=True)

    # the returns in the column, and all returns of the stand for panel b
    las = laspy.read(_scan_las(STAND))
    x, y, z = np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)
    rn = np.asarray(las.return_number)
    fidp = np.asarray(las.class_fid)
    inc = (np.abs(x - tx) <= h) & (np.abs(y - ty) <= h) & (z >= zlo) & (z <= zhi)
    pts = np.stack([x[inc], y[inc], z[inc]], 1)
    assert set(np.unique(fidp[inc]).tolist()) <= {fid}, "returns of another tree in the column"
    np.savez_compressed(CACHE / "column.npz", **cache, pts=pts.astype(np.float32),
                        pts_rgb=_to_linear(_ramp(pts[:, 2])).astype(np.float32),
                        rn=rn[inc], nr=np.asarray(las.number_of_returns)[inc],
                        box=np.r_[lo3, hi3], z_top=z_top)
    np.savez_compressed(CACHE / "column_points.npz", xyz=pts.astype(np.float32),
                        rgb=_to_linear(_ramp(pts[:, 2])).astype(np.float32))
    for s in ("o", "s"):
        np.savez_compressed(CACHE / f"column_{s}.npz",
                            **{f"{s}_{k}": cache[f"{s}_{k}"] for k in ("v", "f", "part")})
    # distance of the returns to the simplified and to the original mesh
    dist = {}
    for s in ("o", "s"):
        Vx, Fx = cache[f"{s}_v"].astype(float), cache[f"{s}_f"]
        dist[s] = np.concatenate([point_triangle_distance(
            pts[i:i + 64], Vx[Fx[:, 0]], Vx[Fx[:, 1]], Vx[Fx[:, 2]]) for i in range(0, len(pts), 64)])
    xb, x1, yb, y1 = STAND_BOX
    inb = (x >= xb) & (x <= x1) & (y >= yb) & (y <= y1)
    # b shows what the models get: the returns the ground filter keeps, as the
    # cloud of fig:overview (a) does (configs/preprocess.yaml ground_filter.z_min)
    shown = inb & (z >= MO.GROUND_ZMIN_M)
    sp = np.stack([x[shown], y[shown], z[shown]], 1)
    np.savez_compressed(CACHE / "stand_points.npz", xyz=sp.astype(np.float32),
                        rgb=_to_linear(_ramp(sp[:, 2])).astype(np.float32))

    # ---- 4. facts -------------------------------------------------------------
    pairs = pd.DataFrame(_leaf_pairs(P, T, np.random.default_rng(0)))
    # every leaf of the tree, i.e. each prototype leaf as often as it is copied, and
    # the leaves the 60 % stand kept
    pairs["copies"] = [inst[r.proto]["n"] for r in pairs.itertuples()]
    pairs["copies_f060"] = [int(surv[r.proto][:, r.leaf].sum()) for r in pairs.itertuples()]
    pairs.to_csv(OUT / "leaf_pairs.csv", index=False, float_format="%.4f")
    orig_twig = sum(inst[k]["n"] * T[k]["o"]["faces"] for k in T)
    simp_twig = sum(inst[k]["n"] * T[k]["s"]["faces"] for k in T)
    assert simp_twig == log["twig_faces"]

    def wmedian(v, w):
        o = np.argsort(v)
        cw = np.cumsum(np.asarray(w)[o])
        return float(np.asarray(v)[o][np.searchsorted(cw, cw[-1] / 2)])

    cl = np.array(column_leaves)
    col = lambda s, part=None: int((cache[f"{s}_incol"] & ((cache[f"{s}_part"] == part)
                                                            if part is not None else True)).sum())
    facts.update(
        prototypes={str(P[f"p{k}_key"]): dict(
            faces_original=T[k]["o"]["faces"], faces_simplified=T[k]["s"]["faces"],
            leaf_faces_original=T[k]["o"]["leaf_faces"], leaf_faces_simplified=T[k]["s"]["leaf_faces"],
            leaves=len(T[k]["s"]["A"]), copies=inst[k]["n"],
            leaf_area_ratio=float(T[k]["s"]["A"].sum() / T[k]["o"]["A"].sum()),
            leaf_match_max_mm=T[k]["match_mm"], next_leaf_min_mm=T[k]["next_mm"]) for k in T},
        tree=dict(trunk_faces=log["trunk_faces"], trunk_full_resolution=log["trunk_full_resolution"],
                  twig_copies=log["instances"], twig_faces_original=orig_twig,
                  twig_faces_simplified=simp_twig,
                  faces_original=log["trunk_faces"] + orig_twig,
                  faces_simplified=log["trunk_faces"] + simp_twig),
        leaves=dict(n_pairs=len(pairs),
                    faces_per_leaf_original_median=float(pairs.faces_original.median()),
                    faces_per_leaf_original_range=[int(pairs.faces_original.min()), int(pairs.faces_original.max())],
                    faces_per_leaf_simplified_median=float(pairs.faces_simplified.median()),
                    faces_per_leaf_simplified_range=[int(pairs.faces_simplified.min()), int(pairs.faces_simplified.max())],
                    area_ratio_range=[float((pairs.area_simplified_cm2 / pairs.area_original_cm2).min()),
                                      float((pairs.area_simplified_cm2 / pairs.area_original_cm2).max())],
                    p95_dev_mm_median=float(pairs.p95_dev_mm.median()),
                    tree_leaves=int(pairs.copies.sum()),
                    tree_faces_per_leaf_original_median=wmedian(pairs.faces_original, pairs.copies),
                    tree_faces_per_leaf_simplified_median=wmedian(pairs.faces_simplified, pairs.copies),
                    tree_leaf_area_ratio=float((pairs.area_simplified_cm2 * pairs.copies).sum()
                                               / (pairs.area_original_cm2 * pairs.copies).sum()),
                    f060_faces_per_leaf_original_median=wmedian(pairs.faces_original, pairs.copies_f060),
                    f060_faces_per_leaf_simplified_median=wmedian(pairs.faces_simplified, pairs.copies_f060)),
        column=dict(side_m=COLUMN_SIDE, depth_m=COLUMN_DEPTH, z_top_m=z_top, box=[*lo3, *hi3],
                    faces_original=col("o"), faces_simplified=col("s"),
                    leaf_faces_original=col("o", LEAF), leaf_faces_simplified=col("s", LEAF),
                    wood_faces_original=col("o", TWIG), wood_faces_simplified=col("s", TWIG),
                    bark_faces=col("s", BARK), leaves=len(cl),
                    faces_per_leaf_original_median=float(np.median(cl[:, 0])),
                    faces_per_leaf_simplified_median=float(np.median(cl[:, 1])),
                    returns=int(len(pts)), return_numbers={int(k): int(v) for k, v in
                                                           zip(*np.unique(rn[inc], return_counts=True))},
                    returns_per_m2=float(len(pts) / COLUMN_SIDE ** 2),
                    return_to_simplified_mm_median=float(np.median(dist["s"]) * 1000),
                    return_to_simplified_mm_p90=float(np.percentile(dist["s"], 90) * 1000),
                    return_to_original_mm_median=float(np.median(dist["o"]) * 1000)),
        stand_points=dict(box=list(STAND_BOX), returns=int(inb.sum()),
                          first_returns=int((inb & (rn == 1)).sum()),
                          z_min_shown_m=MO.GROUND_ZMIN_M, returns_shown=int(shown.sum()),
                          ground_returns=int((inb & (fidp == 0)).sum()),
                          vegetation_returns=int((inb & (fidp > 0)).sum())),
        stand_mesh=dict(faces=count_faces(MESH_ROOT / STAND / "forest_combined.obj"),
                        bytes=(MESH_ROOT / STAND / "forest_combined.obj").stat().st_size),
        scan=str(_scan_las(STAND)))
    (OUT / "facts.json").write_text(json.dumps(facts, indent=1))
    print(json.dumps({k: facts[k] for k in ("tree", "leaves", "column", "stand_points",
                                            "stand_mesh")}, indent=1))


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
    rdir = CACHE / ("renders_preview" if preview else "renders")
    c = np.load(CACHE / "column.npz")
    box = c["box"]
    center = [(box[0] + box[3]) / 2, (box[1] + box[4]) / 2, (box[2] + box[5]) / 2]
    col_cam = dict(dir=[0.0, -1e-3, 1.0], ortho_scale=COLUMN_SIDE,
                   res=(COLUMN_RES, COLUMN_RES), target=center)
    common = dict(out_dir=str(rdir), palette=G.PALETTE, light=G.LIGHT)
    wire_px = WIRE["px"] / (3 if preview else 1)
    jobs = [
        dict(common, scene="stand_mesh", ground=G.GROUND,
             objs=[dict(name="stand", path=str(MESH_ROOT / STAND / "forest_combined.obj"))],
             shots=[_shot("stand_mesh", ["stand", "ground"], STAND_CAM, SAMPLES["stand"],
                          preview)]),
        dict(common, scene="stand_points",
             points=[dict(name="points", path=str(CACHE / "stand_points.npz"),
                          radius=POINT_R["stand"], ao_distance=0.6, ao_mix=AO_MIX)],
             shots=[_shot("stand_points", ["points"], STAND_CAM, SAMPLES["points"], preview)]),
        dict(common, scene="column",
             npz=[dict(name="simplified", path=str(CACHE / "column_s.npz"), prefix="s",
                       species=KEY, style="wire", wire_px=wire_px, wire_hex=WIRE["hex"]),
                  ],
             points=[dict(name="returns", path=str(CACHE / "column_points.npz"),
                          radius=POINT_R["column"])],
             shots=[_shot("column_simplified", ["simplified"], col_cam, SAMPLES["column"],
                          preview, sun_dir=TOP_SUN),
                    _shot("column_returns", ["returns"], col_cam, 16, preview, denoise=False)]),
    ]
    return jobs


def stage_render(gpu: int, preview: bool = False, only: set[str] | None = None) -> None:
    jdir = CACHE / "jobs"
    jdir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu))
    for job in render_jobs(preview):
        if only and job["scene"] not in only:
            continue
        jp = jdir / f"{job['scene']}{'_preview' if preview else ''}.json"
        jp.write_text(json.dumps(job, indent=1))
        print(f"[render] scene {job['scene']} on GPU {gpu}", flush=True)
        subprocess.run([str(GROWPY_PY), "-I", str(RENDER_SCRIPT), "--", str(jp)],
                       env=env, check=True)


# ==========================================================================
# compose stage
# ==========================================================================
def _flat(im: np.ndarray, win, width_in: float) -> tuple[np.ndarray, float]:
    """Crop to ``win``, composite onto white, resample to G.IMG_DPI at ``width_in``.
    For renders without a shadow catcher; G._flatten would take dark twig edges
    and dark points for shadow haze."""
    from PIL import Image
    x0, y0, x1, y1 = win
    c = im[y0:y1, x0:x1]
    rgb = c[..., :3] * c[..., 3:4] + (1.0 - c[..., 3:4])
    w_px = max(1, int(round(width_in * G.IMG_DPI)))
    f = w_px / (x1 - x0)
    h_px = max(1, int(round((y1 - y0) * f)))
    pil = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
    return np.asarray(pil.resize((w_px, h_px), Image.LANCZOS)), f


def _over(base: np.ndarray, layer: np.ndarray) -> np.ndarray:
    """Composite an RGBA render (float, straight alpha) over an RGB uint8 image of
    another size, resampling the layer to it."""
    from PIL import Image
    pil = Image.fromarray((np.clip(layer, 0, 1) * 255).astype(np.uint8), "RGBA")
    lay = np.asarray(pil.resize(base.shape[1::-1], Image.LANCZOS)).astype(np.float32) / 255
    a = lay[..., 3:4]
    return np.clip(base / 255 * (1 - a) + lay[..., :3] * a, 0, 1).__mul__(255).astype(np.uint8)


def stage_compose(preview: bool = False) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, Rectangle

    rdir = CACHE / ("renders_preview" if preview else "renders")
    facts = json.loads((OUT / "facts.json").read_text())
    metas = {s: json.loads((rdir / f"meta_{s}.json").read_text())
             for s in ("stand_mesh", "stand_points", "column")}
    cams = {m["file"][:-4]: m for meta in metas.values() for m in meta["shots"]}
    img = {k: G._load(rdir / f"{k}.png") for k in cams}
    c = facts["column"]

    # ---- layout, inches from the top-left corner ----------------------------------
    # a narrow left column for the scale bars, arrows between the panels, the
    # height color bar at the right of row 1 (it serves b and d); the column
    # panels of row 2 stand under a and b, as wide as they are
    bar_w, arrow_w, cbar_w = 0.30, 0.30, 0.50
    st_w = (G.FIG_W - bar_w - arrow_w - cbar_w) / 2
    col_w = st_w
    w_st = G._window([img["stand_mesh"], img["stand_points"]], pad=10)
    st_h = st_w * (w_st[3] - w_st[1]) / (w_st[2] - w_st[0])
    head_h, sep = 0.19, 0.12
    y = 0.02
    rows = dict(head1=y)
    y += head_h
    rows["stand"] = y
    y += st_h + sep
    rows["group2"] = y
    y += head_h + 0.02
    rows["head2"] = y
    y += head_h
    rows["column"] = y
    y += col_w
    fig_h = y + 0.03

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(G.FIG_W, fig_h))
    page = fig.add_axes([0, 0, 1, 1])
    page.set_xlim(0, G.FIG_W)
    page.set_ylim(fig_h, 0)
    page.set_axis_off()
    page.set_zorder(10)                  # headings, labels and bars over the images

    def axes(x, y_top, w, h_):
        ax = fig.add_axes([x / G.FIG_W, 1 - (y_top + h_) / fig_h, w / G.FIG_W, h_ / fig_h])
        ax.set_axis_off()
        return ax

    def show(ax, im):
        ax.imshow(im, interpolation="none")
        ax.set_xlim(-0.5, im.shape[1] - 0.5)
        ax.set_ylim(im.shape[0] - 0.5, -0.5)

    def text(x, y_top, s, **kw):
        return page.text(x, y_top, s, **kw)

    def arrow(x0, x1, y_):
        page.add_patch(FancyArrowPatch((x0, y_), (x1, y_), arrowstyle="-|>", mutation_scale=9,
                                       lw=0.9, color=G.MUTED, shrinkA=0, shrinkB=0))

    def vbar(x, y_ground, n_in, label):
        """Vertical bar with end ticks rising n_in from y_ground, label to its left."""
        page.plot([x - 0.03, x + 0.03], [y_ground, y_ground], color=G.INK, lw=0.8)
        page.plot([x - 0.03, x + 0.03], [y_ground - n_in] * 2, color=G.INK, lw=0.8)
        page.plot([x, x], [y_ground, y_ground - n_in], color=G.INK, lw=1.0,
                  solid_capstyle="butt")
        text(x - 0.07, y_ground - n_in / 2, label, rotation=90, ha="center", va="center",
             fontsize=G.FS_BAR, color=G.INK)

    # ---- row 1: the stand, mesh and point cloud from one camera --------------------
    xs = [bar_w, bar_w + st_w + arrow_w]
    heads = ["(a) Stand mesh as scanned", "(b) Point cloud of (a)"]
    # where the column of row 2 lies: its top, seen by the same camera
    top = [(c["box"][0] + c["box"][3]) / 2, (c["box"][1] + c["box"][4]) / 2, c["z_top_m"]]
    for j, key in enumerate(("stand_mesh", "stand_points")):
        text(xs[j], rows["head1"] + 0.02, heads[j], fontsize=G.FS_TITLE, color=G.INK,
             va="top", fontweight="bold")
        flat = G._flatten if key == "stand_mesh" else _flat     # shadow catcher only in a
        im, f = flat(img[key], w_st, st_w)
        ax = axes(xs[j], rows["stand"], st_w, st_h)
        show(ax, im)
        px, py = G._project(top, cams[key])
        mx, my = (px - w_st[0]) * f, (py - w_st[1]) * f
        hs = 0.04 * G.IMG_DPI                            # a marker, not to scale
        sq = ax.add_patch(Rectangle((mx - hs, my - hs), 2 * hs, 2 * hs, fill=False, lw=0.7,
                                    ec="white"))
        sq.set_path_effects([pe.Stroke(linewidth=1.7, foreground=G.INK), pe.Normal()])
        ax.text(mx - hs - 0.03 * G.IMG_DPI, my, "c, d", fontsize=G.FS_BAR, color=G.INK,
                va="center", ha="right", fontweight="bold",
                path_effects=[pe.withStroke(linewidth=2.0, foreground="white")])
        if j == 0:
            # a height, so at the oblique view's vertical scale
            s = cams[key]["res"][1] / cams[key]["ortho_scale"]
            n_in = 5.0 * s * np.cos(np.radians(STAND_EL_DEG)) * f / G.IMG_DPI
            vbar(bar_w - 0.09, rows["stand"] + st_h - 0.10, n_in, "5 m")
    arrow(bar_w + st_w + 0.05, bar_w + st_w + arrow_w - 0.05, rows["stand"] + st_h / 2)
    cb_h = st_h * 0.55
    cax = fig.add_axes([(G.FIG_W - cbar_w + 0.10) / G.FIG_W,
                        1 - (rows["stand"] + 0.20 + cb_h) / fig_h,
                        0.07 / G.FIG_W, cb_h / fig_h])
    # the key of fig:overview (a): its color map, height scale, ticks and label
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=matplotlib.colormaps[HEIGHT_CMAP],
                                            norm=plt.Normalize(*HEIGHT_CLIM)),
                      cax=cax, ticks=[0, 5, 10, 15])
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=G.FS_BAR, width=0.5, length=2, pad=1.5, colors=G.INK)
    text(G.FIG_W - cbar_w + 0.135, rows["stand"] + 0.15, "Height [m]", fontsize=G.FS_BAR,
         color=G.INK, ha="center", va="bottom")

    # ---- row 2: the column, from above ----------------------------------------------
    side = f"{COLUMN_SIDE * 100:.0f}\u2009cm"
    text(bar_w, rows["group2"] + 0.03,
         f"Top of the beech crown (square in a and b), {side} \u00d7 {side}, seen from above",
         fontsize=G.FS_TITLE, color=G.INK, va="top")
    keys = ["column_simplified", "column_simplified"]
    # no count line under the titles: the caption gives the faces and the returns
    heads = ["(c) Mesh as scanned", "(d) Point cloud of (c)"]
    for j, key in enumerate(keys):
        x = bar_w + j * (col_w + arrow_w)
        text(x, rows["head2"] + 0.02, heads[j], fontsize=G.FS_TITLE, color=G.INK, va="top",
             fontweight="bold")
        full = (0, 0, img[key].shape[1], img[key].shape[0])
        im, _ = _flat(img[key], full, col_w)
        if j == 1:
            # (c) in gray and faded, so the colored returns stand out on it
            grey = im.astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], np.float32)
            im = np.repeat((255 - (255 - grey) * FADE)[..., None], 3, 2).astype(np.uint8)
            im = _over(im, img["column_returns"])
        ax = axes(x, rows["column"], col_w, col_w)
        show(ax, im)
        page.add_patch(Rectangle((x, rows["column"]), col_w, col_w, fill=False, lw=0.5,
                                 ec=RULE))
        if j == 0:
            arrow(x + col_w + 0.05, x + col_w + arrow_w - 0.05, rows["column"] + col_w / 2)
    vbar(bar_w - 0.09, rows["column"] + col_w - 0.05, col_w * 0.10 / COLUMN_SIDE, "10 cm")

    stem = OUT / f"fig_mesh_to_point_cloud{'_preview' if preview else ''}"
    fig.savefig(f"{stem}.pdf", dpi=G.IMG_DPI)
    fig.savefig(f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"[compose] {stem}.pdf / .png  ({G.FIG_W:.2f} x {fig_h:.2f} in)")


# ==========================================================================
# CLI
# ==========================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", choices=["protos", "detail", "render", "compose", "all"],
                    default="all")
    ap.add_argument("--gpu", type=int, default=1,
                    help="the ONE GPU the Cycles renders may use (index in PCI order)")
    ap.add_argument("--force-protos", action="store_true",
                    help="rebuild the prototypes even if their cache exists")
    ap.add_argument("--preview", action="store_true",
                    help="render at 1/3 resolution and 1/8 samples into cache/renders_preview/")
    ap.add_argument("--only", nargs="+", default=None,
                    help="render only these scenes (stand_mesh, stand_points, column)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage != "compose":
        U.require("growpy", "growpy_python", "helios")   # compose reads only the cache
    if args.stage in ("protos", "all"):
        stage_protos(force=args.force_protos)
    if args.stage in ("detail", "all"):
        stage_detail()
    if args.stage in ("render", "all"):
        stage_render(args.gpu, preview=args.preview, only=set(args.only) if args.only else None)
    if args.stage in ("compose", "all"):
        stage_compose(preview=args.preview)


if __name__ == "__main__":
    main()
