"""Blender side of plot_mesh_simplification.py: render the plant parts in their panels.

Runs under the growpy env, whose ``bpy`` (Blender 5.0 as a module) is the only
Cycles in reach; plot_mesh_simplification.py --stage render starts it with
CUDA_VISIBLE_DEVICES set to the one GPU it may use. Not meant to be run by hand:

    <growpy env>/bin/python -I \\
        scripts/plot_mesh_simplification_render.py -- <job.json>

One job is one scene. Each object is a panel mesh cut out by the driver
(vertices in the panel's frame: X right, Y up, Z towards the camera; faces;
plant part per face, 0 leaf, 1 twig wood, 2 bark, 3 fruit), drawn in the flat
palette of fig:grove-meshes with every triangle edge, as in the column of
fig:mesh-to-point-cloud (plot_mesh_to_point_cloud_render.surface_material).
Each shot shows one object.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_grove_meshes_render as R  # noqa: E402
import plot_mesh_to_point_cloud_render as MR  # noqa: E402

PARTS = (R.CAT_LEAF, R.CAT_TWIG, R.CAT_BARK, R.CAT_FRUIT)   # part code 0..3


def panel_mesh(spec, palette, collection):
    d = np.load(spec["path"])
    sp = spec["species"]
    mats = []
    for cat in PARTS:
        hexcol = palette[cat][sp] if cat in (R.CAT_LEAF, R.CAT_BARK) else palette[cat]
        # fruit and twig wood are drawn like the stand OBJs' twig and fruit materials
        kind = R.CAT_TWIG if cat == R.CAT_FRUIT else cat
        mats.append(MR.surface_material(f"{spec['name']}_{cat}", hexcol, kind,
                                        dict(px=spec["wire_px"], hex=spec["wire_hex"][cat])))
    ob = R.new_mesh_object(spec["name"], d["v"], d["f"], d["part"], mats, collection)
    print(f"[render] mesh {spec['name']}: {len(d['f']):,} faces", flush=True)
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
    objects = {spec["name"]: panel_mesh(spec, job["palette"], scene.collection)
               for spec in job["meshes"]}
    metas = [R.shoot(scene, shot, objects, out_dir, sun_ob, job["light"]) for shot in job["shots"]]
    (out_dir / f"meta_{job['scene']}.json").write_text(json.dumps(
        dict(scene=job["scene"], shots=metas), indent=1))
    print("[render] scene done", flush=True)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1])
