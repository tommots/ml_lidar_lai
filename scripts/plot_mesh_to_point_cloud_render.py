"""Blender side of plot_mesh_to_point_cloud.py: render the stand mesh, its points and the column.

Runs under the growpy env, whose ``bpy`` (Blender 5.0 as a module) is the only
Cycles in reach; plot_mesh_to_point_cloud.py --stage render starts it with
CUDA_VISIBLE_DEVICES set to the one GPU it may use. Not meant to be run by hand:

    <growpy env>/bin/python -I \\
        scripts/plot_mesh_to_point_cloud_render.py -- <job.json>

One job is one scene. Its objects come from three kinds of source:
    obj      an OBJ imported unchanged, materials replaced by the flat palette of
             fig:grove-meshes (plot_grove_meshes_render.py, which this reuses)
    npz      a mesh cut out by the driver (vertices, faces, plant part per face),
             drawn plain or with its triangle edges ("wire")
    points   returns as spheres of one radius, in the color the driver gives
             each point, unlit (emission), optionally darkened by ambient
             occlusion so the depth of the cloud reads
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_grove_meshes_render as R  # noqa: E402

PARTS = (R.CAT_LEAF, R.CAT_TWIG, R.CAT_BARK)        # part index 0, 1, 2 of the npz meshes


def _nodes(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    return m, nt, nt.nodes.new("ShaderNodeOutputMaterial")


def surface_material(name, hexcol, kind, wire=None):
    """The palette material of plot_grove_meshes_render.make_material, with the
    option of drawing every triangle edge (wire = {"px": width, "hex": color}).
    The edge width is in render pixels, so it is the same in every panel."""
    m, nt, out = _nodes(name)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    col = R._srgb_to_linear(hexcol)
    bsdf.inputs["Roughness"].default_value = 0.55 if kind == R.CAT_LEAF else 0.85
    bsdf.inputs["Specular IOR Level"].default_value = 0.25 if kind == R.CAT_LEAF else 0.15
    if wire:
        wf = nt.nodes.new("ShaderNodeWireframe")
        wf.use_pixel_size = True
        wf.inputs["Size"].default_value = wire["px"]
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.inputs[6].default_value = col
        mix.inputs[7].default_value = R._srgb_to_linear(wire["hex"])
        nt.links.new(wf.outputs["Fac"], mix.inputs[0])
        nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = col
    if kind == R.CAT_LEAF:
        tr = nt.nodes.new("ShaderNodeBsdfTranslucent")
        tr.inputs["Color"].default_value = tuple(min(1.0, 0.9 * c) for c in col[:3]) + (1.0,)
        sh = nt.nodes.new("ShaderNodeMixShader")
        sh.inputs["Fac"].default_value = 0.3
        nt.links.new(bsdf.outputs["BSDF"], sh.inputs[1])
        nt.links.new(tr.outputs["BSDF"], sh.inputs[2])
        nt.links.new(sh.outputs["Shader"], out.inputs["Surface"])
    else:
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m


def point_material(name, ao_distance=None, ao_mix=0.6):
    """Unlit points in their attribute color "col", so the color is the one the
    driver assigned; ambient occlusion, if asked for, darkens points inside the
    cloud for depth."""
    m, nt, out = _nodes(name)
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = "col"
    em = nt.nodes.new("ShaderNodeEmission")
    if ao_distance:
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.inputs["Distance"].default_value = ao_distance
        mul = nt.nodes.new("ShaderNodeMix")
        mul.data_type = "RGBA"
        mul.blend_type = "MULTIPLY"
        mul.inputs[0].default_value = ao_mix
        nt.links.new(at.outputs["Color"], mul.inputs[6])
        nt.links.new(ao.outputs["AO"], mul.inputs[7])
        nt.links.new(mul.outputs[2], em.inputs["Color"])
    else:
        nt.links.new(at.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return m


def points_object(name, xyz, rgb, radius, material, collection):
    """A vertex-only mesh turned into spheres by Geometry Nodes (Mesh to Points);
    Blender 5.0 cannot size a PointCloud data-block from Python."""
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(xyz))
    me.vertices.foreach_set("co", xyz.astype(np.float32).ravel())
    a = me.attributes.new("col", "FLOAT_COLOR", "POINT")
    rgba = np.concatenate([rgb.astype(np.float32), np.ones((len(xyz), 1), np.float32)], 1)
    a.data.foreach_set("color", rgba.ravel())
    ob = bpy.data.objects.new(name, me)
    collection.objects.link(ob)
    ng = bpy.data.node_groups.new(f"{name}_m2p", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gi, go = ng.nodes.new("NodeGroupInput"), ng.nodes.new("NodeGroupOutput")
    m2p = ng.nodes.new("GeometryNodeMeshToPoints")
    m2p.inputs["Radius"].default_value = radius
    sm = ng.nodes.new("GeometryNodeSetMaterial")
    sm.inputs["Material"].default_value = material
    ng.links.new(gi.outputs[0], m2p.inputs["Mesh"])
    ng.links.new(m2p.outputs["Points"], sm.inputs["Geometry"])
    ng.links.new(sm.outputs["Geometry"], go.inputs[0])
    ob.modifiers.new("points", "NODES").node_group = ng
    print(f"[render] points {name}: {len(xyz):,} at radius {radius * 1000:g} mm", flush=True)
    return ob


def npz_mesh(name, spec, palette, collection):
    d = np.load(spec["path"])
    pre = spec["prefix"]
    co, tri, part = d[f"{pre}_v"], d[f"{pre}_f"], d[f"{pre}_part"]
    sp = spec["species"]
    mats = []
    for cat in PARTS:
        hexcol = palette["twig"] if cat == R.CAT_TWIG else palette[cat][sp]
        wire = None
        if spec["style"] == "wire":
            wire = dict(px=spec["wire_px"], hex=spec["wire_hex"][cat])
        mats.append(surface_material(f"{name}_{cat}", hexcol, cat, wire))
    ob = R.new_mesh_object(name, co, tri, part, mats, collection)
    print(f"[render] mesh {name}: {len(tri):,} faces ({spec['style']})", flush=True)
    return ob


def main(job_path: str) -> None:
    job = json.loads(Path(job_path).read_text())
    out_dir = Path(job["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    denoiser = R.setup_device(scene)
    R.setup_render(scene, denoiser)
    R.add_world(scene, job["light"])
    sun_ob = R.add_sun(scene, job["light"])
    pal = R.Palette(job["palette"])

    objects = {}
    for spec in job.get("objs", []):
        ob = R.import_obj(spec["path"], spec.get("offset", (0, 0, 0)))
        R.assign_palette(ob, pal)
        objects[spec["name"]] = ob
    for spec in job.get("npz", []):
        objects[spec["name"]] = npz_mesh(spec["name"], spec, job["palette"], scene.collection)
    for spec in job.get("points", []):
        d = np.load(spec["path"])
        mat = point_material(f"{spec['name']}_mat", spec.get("ao_distance"),
                             spec.get("ao_mix", 0.6))
        objects[spec["name"]] = points_object(spec["name"], d["xyz"], d["rgb"],
                                              spec["radius"], mat, scene.collection)
    if job.get("ground") is not None:
        objects["ground"] = R.add_ground(scene, job["ground"]["z"], job["ground"]["size"])

    metas = []
    for shot in job["shots"]:
        scene.cycles.use_denoising = shot.get("denoise", True)
        metas.append(R.shoot(scene, shot, objects, out_dir, sun_ob, job["light"]))
    (out_dir / f"meta_{job['scene']}.json").write_text(json.dumps(
        dict(scene=job["scene"], shots=metas), indent=1))
    print("[render] scene done", flush=True)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1])
