"""growpy side of plot_mesh_to_point_cloud.py: one species' twig prototypes, original and simplified.

growpy builds a tree's foliage by instancing a few twig prototypes, each a mesh
of twig wood and leaves read from The Grove's twig assets (USD), and it
simplifies each prototype once, before instancing (growpy/src/growpy/io/
obj_export.py, convert_tree_to_obj_direct). This script repeats exactly that
read and that simplification with growpy's own functions, so the original
prototype is the one the simplification started from. Needs growpy's modules
and Blender's bpy (the decimation), so it runs under the growpy env; not meant
to be run by hand:

    PYTHONPATH=<growpy>/src:<growpy>/src/the_grove_22/modules \\
    <growpy env>/bin/python \\
        scripts/plot_mesh_to_point_cloud_protos.py <species> <ratios.json> <out.npz>

<ratios.json> holds growpy's simplification ratios, {"bark": .., "wood": ..,
"leaf": .., "fruit": ..}. Per prototype k, <out.npz> stores the original and the
simplified mesh (p{k}_ov / _of / _oc and p{k}_sv / _sf / _sc: vertices, faces,
plant part per face, as growpy's classify_material names it), the twig type key
and the USD file.
"""
from __future__ import annotations

import json
import sys

import numpy as np
from growpy import get_config
from growpy.io.mesh_simplify import classify_material, simplify_prototype
from growpy.io.obj_export import _read_face_material_names, _read_twig_mesh
from growpy.io.tree_export import get_twig_usd_map_for_species


def main(species: str, ratios_path: str, out: str) -> None:
    ratios = json.loads(open(ratios_path).read())
    # the call of growpy/cli/generate_forest.py, the same in the stand-time growpy and in the version used here
    usd = get_twig_usd_map_for_species(species, get_config(), prefer_skeletal=True,
                                       prefer_static=False)
    arrs = {}
    # growpy numbers the prototypes in the sorted order of the twig type keys
    for k, key in enumerate(sorted(usd)):
        path = usd[key]
        v, f, uv, fm = _read_twig_mesh(path)
        names = _read_face_material_names(path)
        sv, sf, _, sfm = simplify_prototype(v.copy(), f.copy(), uv, fm, names, ratios)
        arrs[f"p{k}_ov"], arrs[f"p{k}_of"] = v, f
        arrs[f"p{k}_oc"] = np.array([classify_material(names[i]) for i in fm])
        arrs[f"p{k}_sv"], arrs[f"p{k}_sf"] = sv, sf
        arrs[f"p{k}_sc"] = np.array([classify_material(names[i]) for i in sfm])
        arrs[f"p{k}_key"], arrs[f"p{k}_file"] = np.array(key), np.array(str(path))
        print(f"[protos] {k} {key}: {path.name}: {len(v)} v / {len(f)} f -> "
              f"{len(sv)} v / {len(sf)} f", flush=True)
    arrs["n_protos"] = np.array(len(usd))
    np.savez_compressed(out, **arrs)


if __name__ == "__main__":
    main(*sys.argv[1:4])
