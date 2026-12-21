"""Blender side of plot_grove_meshes.py: import stand meshes, render the shots.

Runs under the growpy env, whose ``bpy`` (Blender 5.0 as a module) is the only
Cycles in reach; plot_grove_meshes.py --stage render starts it with
CUDA_VISIBLE_DEVICES set to the one GPU it may use, so Cycles cannot see any
other card. Not meant to be run by hand:

    <growpy env>/bin/python -I \\
        scripts/plot_grove_meshes_render.py -- <job.json>

One job is one scene: a list of OBJ meshes, each placed at an offset, and a list
of shots (camera + which trees are visible). The OBJs are imported unchanged, in
their own z-up meters; only the materials are replaced by a flat palette.

Per-tree facts (height, crown extent, one-sided leaf area, triangle counts) are
measured on the imported geometry and written next to the renders, so every
number the caption gives comes from the meshes that are drawn.
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

CAT_LEAF, CAT_TWIG, CAT_BARK, CAT_FRUIT = "leaf", "twig", "bark", "fruit"
TREE_RE = re.compile(r"^(t\d\d)_")
SPECIES_RE = re.compile(r"^t\d\d_(selected_[a-z_]+?)_foliage")


def category(mat_name: str) -> str:
    base = mat_name.split(".")[0]          # Blender appends .001 to duplicates
    if base.endswith("Leaves"):
        return CAT_LEAF
    if base.endswith("Twigs"):
        return CAT_TWIG
    if base.endswith("Fruits"):
        return CAT_FRUIT
    if base.endswith("bark"):
        return CAT_BARK
    raise ValueError(f"unknown material category: {mat_name}")


# --------------------------------------------------------------------------
# Cycles on the one visible GPU
# --------------------------------------------------------------------------
def setup_device(scene) -> str:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    chosen = None
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
        except TypeError:
            continue
        prefs.refresh_devices()
        gpus = [d for d in prefs.devices if d.type == kind]
        if gpus:
            chosen = kind
            break
    if chosen is None:
        raise RuntimeError("no CUDA/OptiX device visible; refusing to render on the CPU")
    for d in prefs.devices:
        d.use = d.type == chosen
    used = [d.name for d in prefs.devices if d.use]
    if len(used) != 1:
        raise RuntimeError(f"expected exactly one visible GPU, Cycles sees {used}")
    scene.cycles.device = "GPU"
    print(f"[render] Cycles on {chosen}: {used[0]}", flush=True)
    return chosen


def setup_render(scene, denoiser: str) -> None:
    scene.render.engine = "CYCLES"
    c = scene.cycles
    c.use_adaptive_sampling = True
    c.adaptive_threshold = 0.01
    c.use_denoising = True
    c.denoiser = "OPTIX" if denoiser == "OPTIX" else "OPENIMAGEDENOISE"
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces = 8, 3, 2
    c.transmission_bounces, c.transparent_max_bounces = 4, 8
    c.caustics_reflective = c.caustics_refractive = False
    c.sample_clamp_indirect = 8.0
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    # Standard keeps the palette's colors as specified; the default AgX would
    # desaturate the greens the species are told apart by.
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"


# --------------------------------------------------------------------------
# materials
# --------------------------------------------------------------------------
def _srgb_to_linear(hexcol: str) -> tuple[float, float, float, float]:
    h = hexcol.lstrip("#")
    rgb = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return (*lin, 1.0)


def make_material(name: str, hexcol: str, kind: str):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    col = _srgb_to_linear(hexcol)
    bsdf.inputs["Base Color"].default_value = col
    bsdf.inputs["Roughness"].default_value = 0.55 if kind == CAT_LEAF else 0.85
    bsdf.inputs["Specular IOR Level"].default_value = 0.25 if kind == CAT_LEAF else 0.15
    if kind == CAT_LEAF:
        # leaves are single-sided sheets; a share of translucency lets light
        # through a crown the way real foliage does, so the shaded interior is
        # not rendered black
        tr = nt.nodes.new("ShaderNodeBsdfTranslucent")
        tr.inputs["Color"].default_value = tuple(min(1.0, 0.9 * c) for c in col[:3]) + (1.0,)
        mix = nt.nodes.new("ShaderNodeMixShader")
        mix.inputs["Fac"].default_value = 0.3
        nt.links.new(bsdf.outputs["BSDF"], mix.inputs[1])
        nt.links.new(tr.outputs["BSDF"], mix.inputs[2])
        nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    else:
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m


class Palette:
    def __init__(self, spec: dict):
        self.spec = spec
        self.cache = {}

    def get(self, cat: str, species: str):
        key = (cat, species if cat in (CAT_LEAF, CAT_BARK) else "*")
        if key not in self.cache:
            if cat == CAT_LEAF:
                col = self.spec["leaf"][species]
            elif cat == CAT_BARK:
                col = self.spec["bark"][species]
            else:
                col = self.spec[cat]
            self.cache[key] = make_material(f"pal_{cat}_{key[1]}", col, cat)
        return self.cache[key]


# --------------------------------------------------------------------------
# meshes
# --------------------------------------------------------------------------
def import_obj(path: str, offset) -> bpy.types.Object:
    before = set(bpy.data.objects)
    t0 = time.time()
    bpy.ops.wm.obj_import(filepath=path, forward_axis="Y", up_axis="Z",
                          validate_meshes=False, use_split_objects=False,
                          use_split_groups=False)
    new = [o for o in bpy.data.objects if o not in before]
    assert len(new) == 1, f"{path}: expected one object, got {len(new)}"
    ob = new[0]
    ob.location = Vector(offset)
    print(f"[render] imported {Path(path).name}: {len(ob.data.polygons):,} faces "
          f"in {time.time() - t0:.1f}s", flush=True)
    return ob


def slot_table(ob) -> list[tuple[str, str, str]]:
    """(tree id, species key, category) for every material slot of ``ob``."""
    names = [s.material.name if s.material else "" for s in ob.material_slots]
    species_of = {}
    for n in names:
        mt, ms = TREE_RE.match(n), SPECIES_RE.match(n)
        if mt and ms:
            species_of[mt.group(1)] = ms.group(1)
    table = []
    for n in names:
        tid = TREE_RE.match(n).group(1)
        table.append((tid, species_of[tid], category(n)))
    return table


def assign_palette(ob, pal: Palette) -> list[tuple[str, str, str]]:
    table = slot_table(ob)
    for slot, (tid, sp, cat) in zip(ob.material_slots, table):
        slot.material = pal.get(cat, sp)
    return table


def mesh_arrays(ob):
    me = ob.data
    nv, nf = len(me.vertices), len(me.polygons)
    co = np.empty(nv * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3) + np.asarray(ob.location, np.float32)
    tot = np.empty(nf, np.int32)
    me.polygons.foreach_get("loop_total", tot)
    assert (tot == 3).all(), "non-triangle face in a Grove mesh"
    tri = np.empty(nf * 3, np.int32)
    me.loops.foreach_get("vertex_index", tri)
    mi = np.empty(nf, np.int32)
    me.polygons.foreach_get("material_index", mi)
    return co, tri.reshape(-1, 3), mi


def new_mesh_object(name, co, tri, mi, materials, collection):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(co))
    me.vertices.foreach_set("co", co.astype(np.float32).ravel())
    me.loops.add(tri.size)
    me.loops.foreach_set("vertex_index", tri.astype(np.int32).ravel())
    me.polygons.add(len(tri))
    me.polygons.foreach_set("loop_start", np.arange(0, tri.size, 3, dtype=np.int32))
    me.polygons.foreach_set("material_index", mi.astype(np.int32))
    for m in materials:
        me.materials.append(m)
    me.update(calc_edges=True)
    ob = bpy.data.objects.new(name, me)
    collection.objects.link(ob)
    return ob


# --------------------------------------------------------------------------
# facts
# --------------------------------------------------------------------------
def tree_facts(ob, table, offsets_by_tree, grid_res=None):
    """Height, crown extent, leaf area and counts of every tree in ``ob``."""
    co, tri, mi = mesh_arrays(ob)
    slot_tree = np.array([t[0] for t in table])
    slot_cat = np.array([t[2] for t in table])
    face_tree, face_cat = slot_tree[mi], slot_cat[mi]
    out, grids = {}, {}
    for tid in sorted(set(slot_tree)):
        m = face_tree == tid
        v = co[np.unique(tri[m])]
        lm = m & (face_cat == CAT_LEAF)
        p0, p1, p2 = co[tri[lm, 0]], co[tri[lm, 1]], co[tri[lm, 2]]
        area = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
        cen = (p0 + p1 + p2) / 3.0
        x0, y0 = offsets_by_tree.get(tid, (0.0, 0.0))
        rec = dict(
            height_m=float(v[:, 2].max()),
            z_min_m=float(v[:, 2].min()),
            crown_base_m=float(np.percentile(cen[:, 2], 1)) if len(cen) else None,
            crown_x_m=[float(cen[:, 0].min() - x0), float(cen[:, 0].max() - x0)],
            crown_y_m=[float(cen[:, 1].min() - y0), float(cen[:, 1].max() - y0)],
            leaf_centroid_offset_m=[float(np.average(cen[:, 0], weights=area) - x0),
                                    float(np.average(cen[:, 1], weights=area) - y0)],
            leaf_area_m2=float(area.sum()),
            faces={c: int((m & (face_cat == c)).sum())
                   for c in (CAT_LEAF, CAT_TWIG, CAT_BARK, CAT_FRUIT)},
        )
        if grid_res:
            # the xy cells holding any leaf of this tree, for crown projections
            ix = np.floor(cen[:, 0] / grid_res).astype(np.int64) + 50_000
            iy = np.floor(cen[:, 1] / grid_res).astype(np.int64) + 50_000
            key = np.unique(ix * 100_000 + iy)
            grids[tid] = np.stack([key // 100_000 - 50_000, key % 100_000 - 50_000], 1)
        out[tid] = rec
    return out, grids


# --------------------------------------------------------------------------
# close-up crop: whole leaves and twigs inside a sphere, branches cut at it
# --------------------------------------------------------------------------
def crop(ob, table, tid, center, radius, pal, collection, name):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    co, tri, mi = mesh_arrays(ob)
    slot_tree = np.array([t[0] for t in table])
    slot_cat = np.array([t[2] for t in table])
    c = np.asarray(center, np.float32)
    cen = co[tri].mean(1)
    d = np.linalg.norm(cen - c, axis=1)
    near = (slot_tree[mi] == tid) & (d < 2.0 * radius)
    f = np.nonzero(near)[0]
    t = tri[f]
    cats = slot_cat[mi[f]]
    # components over the vertices of the nearby faces
    uv, inv = np.unique(t.ravel(), return_inverse=True)
    t_loc = inv.reshape(-1, 3)
    rows = np.concatenate([t_loc[:, 0], t_loc[:, 1], t_loc[:, 2]])
    cols = np.concatenate([t_loc[:, 1], t_loc[:, 2], t_loc[:, 0]])
    g = coo_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(len(uv),) * 2)
    _, lab = connected_components(g, directed=False)
    flab = lab[t_loc[:, 0]]
    # a component is kept whole if its center lies inside the sphere; the
    # branch skeleton (bark) is one huge component, so it is cut at the sphere
    ncomp = lab.max() + 1
    csum = np.zeros((ncomp, 3))
    np.add.at(csum, flab, cen[f])
    ccount = np.bincount(flab, minlength=ncomp)
    ccen = csum / np.maximum(ccount, 1)[:, None]
    keep_comp = np.linalg.norm(ccen - c, axis=1) < radius
    keep = np.where(cats == CAT_BARK, d[f] < radius, keep_comp[flab])
    t = t_loc[keep]
    used, inv2 = np.unique(t.ravel(), return_inverse=True)
    co_new = co[uv[used]]
    tri_new = inv2.reshape(-1, 3)
    mats, mi_new = [], []
    key_to_slot = {}
    for s in mi[f][keep]:
        tid_s, sp, cat = table[s]
        k = (cat, sp)
        if k not in key_to_slot:
            key_to_slot[k] = len(mats)
            mats.append(pal.get(cat, sp))
        mi_new.append(key_to_slot[k])
    obc = new_mesh_object(name, co_new, tri_new, np.array(mi_new), mats, collection)
    n_leaf = int((cats[keep] == CAT_LEAF).sum())
    print(f"[render] crop {name}: {len(tri_new):,} faces ({n_leaf:,} leaf)", flush=True)
    lo, hi = co_new.min(0), co_new.max(0)
    return obc, dict(center=[float(x) for x in c], radius_m=float(radius),
                     bbox_center=[float(x) for x in (lo + hi) / 2],
                     bbox_size=[float(x) for x in hi - lo],
                     faces=int(len(tri_new)), leaf_faces=n_leaf)


def auto_focus(ob, table, tid, base_xy, view_dir, band, lateral):
    """The outermost leaf, seen from the camera, in a height band of the crown."""
    co, tri, mi = mesh_arrays(ob)
    slot_tree = np.array([t[0] for t in table])
    slot_cat = np.array([t[2] for t in table])
    m = (slot_tree[mi] == tid)
    h = co[np.unique(tri[m])][:, 2].max()
    lm = m & (slot_cat[mi] == CAT_LEAF)
    cen = co[tri[lm]].mean(1)
    dv = np.array([view_dir[0], view_dir[1], 0.0])
    dv /= np.linalg.norm(dv)
    side = np.array([-dv[1], dv[0], 0.0])
    rel = cen - np.array([base_xy[0], base_xy[1], 0.0])
    sel = ((cen[:, 2] > band[0] * h) & (cen[:, 2] < band[1] * h)
           & (np.abs(rel @ side) < lateral))
    i = np.argmax(np.where(sel, rel @ dv, -np.inf))
    return cen[i]


# --------------------------------------------------------------------------
# scene dressing and shots
# --------------------------------------------------------------------------
def add_world(scene, spec):
    w = bpy.data.worlds.new("world")
    w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = _srgb_to_linear(spec.get("sky", "#c9d6e8"))
    bg.inputs["Strength"].default_value = spec.get("sky_strength", 1.0)
    scene.world = w


def add_sun(scene, spec):
    sun = bpy.data.lights.new("sun", "SUN")
    sun.energy = spec.get("sun_strength", 3.0)
    sun.angle = math.radians(spec.get("sun_angle_deg", 4.0))
    ob = bpy.data.objects.new("sun", sun)
    scene.collection.objects.link(ob)
    aim_sun(ob, spec.get("sun_dir", (-0.5, -0.6, 0.8)))
    return ob


def add_ground(scene, z, size):
    bpy.ops.mesh.primitive_plane_add(size=size, location=(0, 0, z))
    g = bpy.context.active_object
    g.name = "ground"
    g.is_shadow_catcher = True
    return g


def camera(scene, spec):
    cam = bpy.data.cameras.new("cam")
    ob = bpy.data.objects.new("cam", cam)
    scene.collection.objects.link(ob)
    scene.camera = ob
    tgt = Vector(spec["target"])
    d = Vector(spec["dir"]).normalized()
    ob.location = tgt + d * spec.get("distance", 200.0)
    ob.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
    cam.type = "ORTHO"
    cam.ortho_scale = spec["ortho_scale"]
    cam.sensor_fit = "VERTICAL"
    cam.clip_start, cam.clip_end = 0.01, 1000.0
    scene.render.resolution_x, scene.render.resolution_y = spec["res"]
    scene.render.resolution_percentage = 100
    return ob


def aim_sun(sun_ob, d):
    d = Vector(d).normalized()                    # towards the sun
    sun_ob.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()


def shoot(scene, shot, objects, out_dir, sun_ob, light):
    for name, ob in objects.items():
        ob.hide_render = name not in shot["visible"]
    aim_sun(sun_ob, shot.get("sun_dir", light.get("sun_dir", (-0.5, -0.6, 0.8))))
    if scene.camera is not None:
        cam_ob = scene.camera
        bpy.data.objects.remove(cam_ob, do_unlink=True)
    camera(scene, shot["camera"])
    scene.cycles.samples = shot.get("samples", 256)
    path = Path(out_dir) / f"{shot['name']}.png"
    scene.render.filepath = str(path)
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    print(f"[render] {path.name}: {time.time() - t0:.1f}s", flush=True)
    meta = dict(shot["camera"], file=path.name)
    return meta


def main(job_path: str) -> None:
    job = json.loads(Path(job_path).read_text())
    out_dir = Path(job["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    denoiser = setup_device(scene)           # after the reset, which clears it
    setup_render(scene, denoiser)
    add_world(scene, job["light"])
    sun_ob = add_sun(scene, job["light"])
    pal = Palette(job["palette"])

    objects, tables, facts = {}, {}, {}
    for m in job["meshes"]:
        ob = import_obj(m["path"], m.get("offset", (0, 0, 0)))
        tables[m["name"]] = assign_palette(ob, pal)
        objects[m["name"]] = ob
        offs = {tid: tuple(xy) for tid, xy in m.get("tree_xy", {}).items()}
        f, grids = tree_facts(ob, tables[m["name"]], offs, job.get("grid_res"))
        facts[m["name"]] = f
        if grids:
            np.savez_compressed(out_dir / f"crowngrid_{job['scene']}_{m['name']}.npz",
                                **grids, res=job["grid_res"])
    if job.get("ground") is not None:
        objects["ground"] = add_ground(scene, job["ground"]["z"], job["ground"]["size"])

    crops = {}
    for cspec in job.get("crops", []):
        src = objects[cspec["mesh"]]
        center = cspec.get("center")
        if center is None:
            f = auto_focus(src, tables[cspec["mesh"]], cspec["tree"], cspec["base_xy"],
                           cspec["view_dir"], cspec["band"], cspec["lateral"])
            dv = np.array(cspec["view_dir"][:2] + [0.0])
            center = f - 0.5 * cspec["radius"] * dv / np.linalg.norm(dv)
        obc, info = crop(src, tables[cspec["mesh"]], cspec["tree"], center, cspec["radius"],
                         pal, scene.collection, cspec["name"])
        objects[cspec["name"]] = obc
        crops[cspec["name"]] = info

    metas = []
    for shot in job["shots"]:
        shot = dict(shot)
        if "crop" in shot:                       # camera centered on its crop
            info = crops[shot["crop"]]
            shot["camera"] = dict(shot["camera"], target=info["bbox_center"])
        metas.append(shoot(scene, shot, objects, out_dir, sun_ob, job["light"]))
    (out_dir / f"meta_{job['scene']}.json").write_text(json.dumps(
        dict(scene=job["scene"], facts=facts, crops=crops, shots=metas), indent=1))
    print("[render] scene done", flush=True)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1])
