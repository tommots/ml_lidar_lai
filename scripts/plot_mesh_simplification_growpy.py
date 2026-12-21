"""growpy side of plot_mesh_simplification.py: plant parts before and after simplification.

Two jobs, both done with growpy's own functions, so they run under the growpy
env (growpy's modules and Blender's bpy, which does the decimation). Not meant
to be run by hand:

    PYTHONPATH=<growpy>/src:<growpy>/src/the_grove_22/modules \\
    <growpy env>/bin/python \\
        scripts/plot_mesh_simplification_growpy.py protos <spec.json> <out.npz>
    GROWPY_CONFIG=<config.toml> PYTHONPATH=... \\
    <growpy env>/bin/python \\
        scripts/plot_mesh_simplification_growpy.py trunks <spec.json> <stand.csv> <out_dir>

protos
    One species' twig prototypes, each a mesh of twig wood, leaves and, for oak
    and Scots pine, fruits. They are read from the twig assets the stand was
    built with (<spec.json> "files", named by the materials of its OBJ, because
    the twig mapping of the growpy version used here picks other maple variants
    than the stand build did) and
    simplified with every ratio set of <spec.json> "ratios" by growpy's
    simplify_prototype, the call of convert_tree_to_obj_direct. Per prototype k,
    <out.npz> stores the original (p{k}_o_v / _f / _c: vertices, faces, plant
    part per face as growpy's classify_material names it) and each simplified
    version (p{k}_<set>_v / _f / _c).

trunks
    The stand of <stand.csv> grown once more by growpy's generate_forest with
    the config in GROWPY_CONFIG. growpy's OBJ export is replaced by a function
    that saves each tree's stem-and-branch mesh (growpy's "trunk", built by The
    Grove) before decimation, then decimates it as the export does: growpy's
    _decimate_mesh at <spec.json> "bark"[species], which decimates trunks above
    10 million faces in height sections. No OBJ is written.
    <out_dir>/<species>_tree_<id>.npz holds v, f (original) and dv, df.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def protos(spec_path: str, out: str) -> None:
    from growpy.io.mesh_simplify import classify_material, simplify_prototype
    from growpy.io.obj_export import _read_face_material_names, _read_twig_mesh

    spec = json.loads(Path(spec_path).read_text())
    arrs = {}
    for k, path in enumerate(spec["files"]):
        path = Path(path)
        v, f, uv, fm = _read_twig_mesh(path)
        names = _read_face_material_names(path)
        arrs[f"p{k}_o_v"], arrs[f"p{k}_o_f"] = v, f
        arrs[f"p{k}_o_c"] = np.array([classify_material(names[i]) for i in fm])
        arrs[f"p{k}_file"] = np.array(str(path))
        for name, ratios in spec["ratios"].items():
            sv, sf, _, sfm = simplify_prototype(v.copy(), f.copy(), uv, fm, names, ratios)
            arrs[f"p{k}_{name}_v"], arrs[f"p{k}_{name}_f"] = sv, sf
            arrs[f"p{k}_{name}_c"] = np.array([classify_material(names[i]) for i in sfm])
            print(f"[protos] {k} {path.name} {name}: {len(v)} v / {len(f)} f -> "
                  f"{len(sv)} v / {len(sf)} f", flush=True)
    arrs["n_protos"] = np.array(len(spec["files"]))
    np.savez_compressed(out, **arrs)


def trunks(spec_path: str, csv: str, out_dir: str) -> None:
    import growpy.io.obj_export as OE

    spec = json.loads(Path(spec_path).read_text())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def save_trunk(model, twig_placements, twig_usd_map, output_dir, species_name, tree_id,
                   **_):
        sp = species_name.replace(" ", "_").replace("-", "_").lower()
        # the arrays of convert_tree_to_obj_direct, built as it builds them
        V = np.array(model.get_points_flat(), dtype=np.float64).reshape(-1, 3)
        flat = []
        for f in model.faces:
            flat.extend(f)
        F = np.array(flat, dtype=np.int64).reshape(-1, 3)
        del flat
        ratio = spec["bark"][sp]
        dv, df = OE._decimate_mesh(V, F, ratio)
        print(f"[trunks] {sp} tree_{tree_id}: {len(F):,} -> {len(df):,} faces (ratio {ratio})",
              flush=True)
        np.savez(out / f"{sp}_tree_{tree_id}.npz", v=V, f=F, dv=dv, df=df)
        return None

    # generate_forest imports the exporter from its module at call time
    OE.convert_tree_to_obj_direct = save_trunk
    from growpy.cli import generate_forest
    sys.argv = ["generate_forest.py", csv, "--output-dir", str(out / "growpy")]
    generate_forest.main()


if __name__ == "__main__":
    {"protos": protos, "trunks": trunks}[sys.argv[1]](*sys.argv[2:])
