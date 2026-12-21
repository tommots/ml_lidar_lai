# Foliation levels of the synthetic stand meshes

The synthetic stands exist at several foliation levels, the leaf density of a stand relative to its full mesh. This
folder holds the script that makes them. `mesh_foliage_degree.py` reads a stand mesh exported by growpy (an OBJ file)
and writes one copy per requested level, which keeps a random share of the stand's leaves. The tree meshes are not
included, because the licence of The Grove does not permit their distribution.

| File | Content |
|---|---|
| `mesh_foliage_degree.py` | Foliation levels of a stand mesh by random removal of whole leaves |

## 1. Method

- **Leaves.** Single leaves are found by connected-component analysis: within the materials whose name contains
  "Leaves", faces that share a vertex belong to the same leaf.
- **Selection.** For a level of p percent, the script shuffles all leaves of the stand with a random generator seeded
  with seed + p and keeps the first round(n × p / 100) of them. Every leaf of the stand has the same chance to stay,
  whatever its tree, height or crown position. Stems, branches and the woody twigs are kept unchanged.
- **Output.** Each level is written beside the input folder, `.../stand_X_foliage100/` → `.../stand_X_foliage025/`,
  with a log `foliage_reduction_<time>.log` that records the input, the levels and the seed.

## 2. Use

```bash
python foliation/mesh_foliage_degree.py <stand>/forest_combined.obj --percentages 20 60 --seed 42
python foliation/mesh_foliage_degree.py --batch <output root> --percentages 25 50 75 --workers 8
```

Batch mode processes every `*_foliage100/forest_combined.obj` below the output root. The script needs numpy and
psutil, both part of `environment.yml`.

## 3. The stands of the study

All foliation levels of the study were made with seed 42, in 24 runs that produced the 51 stands below full foliation.
The levels of each composition type are listed in the stand inventory of the paper.
