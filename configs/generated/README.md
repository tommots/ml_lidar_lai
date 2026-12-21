# Generated run configurations

This folder holds the run configurations of the model series (docs/EXPERIMENTS.md §3) and the build
configurations of the v2 base datasets. Every file is written by a script; none is edited by hand.

A run configuration is named after its run: the file `<run>.yaml` sets `experiment.name: <run>`, and the run is
trained into `runs/<run>/`. Other scripts find the files by name: the Random-Forest configurations of the method
registry (`Method.rf_config` in `scripts/make_table_trap_groups.py`), the ECOSENSE evaluation of the Random Forests
(`scripts/run_ecosense_evaluations.py`), the source configurations of `scripts/make_exp18_configs.py` and
`scripts/make_paper_v2_docs.py`. File names and `experiment.name` therefore stay fixed.

## 1. Contents

| Folder | Contents | Written by |
|---|---|---|
| `exp14_17/` | series exp14, exp15, exp16, exp17 | no generator in `scripts/`; read by `scripts/make_exp18_configs.py` as the sources of exp18 to exp23 |
| `exp18/` | series exp18 | `scripts/make_exp18_configs.py` |
| `exp20/` | series exp20 | `scripts/make_exp18_configs.py --returns off` |
| `exp21/` | series exp21 | `scripts/make_exp18_configs.py --series v2`, all eight models |
| `exp23/` | series exp23 | `scripts/make_exp18_configs.py --series v2 --returns off` |
| `exp22/` | series exp22 | `scripts/make_exp18_configs.py --series v2 --dataset all_stands` |
| `v2/` | `v2_foliage_max75.yaml`, `v2_all_stands.yaml`: build configurations of the v2 base datasets | `scripts/v2_datasets.py` |

The driver `scripts/train_exp21.sh` rewrites the configurations of the selected series at every start
(docs/EXPERIMENTS.md §5). Before a training on one GPU or an evaluation it writes a copy with `hardware.devices: [0]` next to the configuration,
`<run>.train_1gpu.yaml` or `<run>.eval_1gpu.yaml`: the single-process path of the trainer and the evaluator uses
the first entry of `hardware.devices`, and the driver exposes one GPU through `CUDA_VISIBLE_DEVICES`.

## 2. Training data

A run configuration names its training data in one of two forms, which resolve to the same files:

- `dataset: {version, subset}`, with `dataset.root` only for a data root other than the default; the form the
  generators write;
- an `output_root` folder name such as `data/new_foliage_max75` or `data/v2_foliage_max75_zshift`; the form of
  the archived `runs/<run>/config_resolved.yaml`. The training, evaluation and Random-Forest CLIs map it through
  the read-only name map (`LEGACY_ROOTS` in `dl_lidar_lai.data.layout`) to its subset, here `v1/foliage_max75`
  and `v2/foliage_max75_zshift`.

docs/DATA.md §8 describes the resolution, docs/DATA.md §8.4 the name map. The record of what a run was trained
with is its `runs/<run>/config_resolved.yaml`, written by the trainer, not the file in this folder.

## 3. The v2 build configurations

`v2/v2_foliage_max75.yaml` and `v2/v2_all_stands.yaml` hold the stands, the upstream roots, the stage settings
(ground filter, voxelization, samples, splits, thinning, rotation) and the dataset definition of the two v2 base
datasets. The subset specifications in `configs/datasets/v2/` define the data (docs/DATA.md §3);
`scripts/v2_datasets.py configs` checks that the two files agree with them and does not rewrite them (`--force` is
refused).
