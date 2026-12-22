# ml_lidar_lai

Estimation of the Leaf Area Index (LAI) of forest stands from UAV LiDAR (DJI Matrice 300 with a DJI Zenmuse L2),
with models trained on synthetic data.

The code accompanies the study "Synthetic-to-real machine learning enables retrieval of forest leaf area index from
UAV LiDAR" ([arXiv:2612.35271](https://arxiv.org/abs/2612.35271)). Its data, trained models and results are published
on FreiData: [doi:10.60493/14ecd-63209](https://doi.org/10.60493/14ecd-63209) (§4).

For every 2 m x 2 m prediction footprint a model returns

- the **vertical LAI profile**: the partial LAI (m² one-sided leaf area per m² ground) of each 2 m height bin, 25 bins
  from 0 to 50 m above ground (`configs/samples.yaml`), and
- the **total LAI**: the sum of the profile.

Field measurements give no leaf area per height bin, so the training data are synthetic. Procedurally grown tree
meshes (The Grove, exported by the [growpy](https://github.com/XRFutureForests/growpy) wrapper) are scanned with the
HELIOS++ virtual laser scanner in the flight and sensor configuration of the real acquisitions, and the leaf area of
the meshes gives an exact label for every height bin. The repository compares three families of methods on the same
data:

- regression on a hand-crafted feature vector of the point cloud (Random Forest, Feature-MLP);
- deep encoders of the raw point cloud (PointNet, PointNet++, KPConv) and fusions of PointNet++ with the hand-crafted
  features;
- a label-free gap-fraction (Beer-Lambert) baseline.

Transfer to real acquisitions is evaluated on the ECOSENSE forest: absolute LAI against field references at 24
positions on repeated flight dates.

## 1. Repository layout

```text
ml_lidar_lai/
├── pyproject.toml          package metadata and console scripts
├── environment.yml         conda environment ml_lidar_lai
├── configs/
│   ├── data.yaml           synthetic data: data version, stand selection, file names
│   ├── preprocess.yaml     ground filter and 1 m voxelization
│   ├── samples.yaml        training samples and split ratios
│   ├── augment.yaml        z-shift, thinning and rotation
│   ├── train.yaml          model, loss, training, evaluation
│   ├── baselines.yaml      Random-Forest baseline
│   ├── ecosense.yaml       ECOSENSE evaluation
│   ├── datasets/           specifications of the synthetic data versions and subsets
│   ├── env/                environment locks pinned by the version specifications
│   └── generated/          generated run configurations of the model series (own README)
├── docs/                   documentation (§6)
├── foliation/              foliation levels of the synthetic stand meshes by random removal of whole leaves (own README)
├── heliospp/               HELIOS++ scan setup of the synthetic stands: version, patch, scanner, scripts, image (own README)
├── scripts/                experiment drivers, summaries, figure and table generators
├── src/ml_lidar_lai/
│   ├── cli/                console-script entry points
│   ├── preprocessing/      ground filter, voxelization, samples, z-shift, thinning, rotation
│   ├── splits/             stand-level train/validation/test split
│   ├── data/               datasets (NPZ and Zarr), data layout, specifications, subset builder, restore
│   ├── models/             point encoders, output heads, LAI cap, Random-Forest and Beer-Lambert baselines
│   ├── training/           losses, metrics, training and evaluation loops
│   ├── validation/         ECOSENSE evaluation, DTM access, plot-scale gap-fraction baseline
│   └── utils/              configuration, I/O, logging, run manifests, seeding, resource limits, upstream locations
├── tests/                  test suite
├── viewer/                 LAI canopy viewer, a web viewer of point clouds and predicted LAI (own README)
├── assets/                 a UAV photo for the methods figure (not distributed; the figure is drawn without it)
└── LICENSE                 MIT licence of the code (heliospp/ holds files under the HELIOS++ licences)
```

Three folders are written at run time; `data/` and `runs/` are not tracked, and log files are ignored:

| Folder | Contents |
|---|---|
| `data/` | the synthetic data versions `data/v1/` and `data/v2/` (docs/DATA.md §2) and the real data under `data/validation/` |
| `runs/` | one bundle per run, `runs/<experiment.name>/`, and the evaluation summaries under `runs/summary/` (docs/EXPERIMENTS.md §7) |
| `logs/` | per-command logs, `logs/<command>/` |

The upstream inputs, the growpy meshes and the HELIOS++ scans, are not part of the repository; `foliation/` holds the
script that made the foliation levels of the meshes, and `heliospp/` the setup the scans were made with. Their roots
are recorded in the version specification `configs/datasets/<version>.yaml` (docs/DATA.md §3).

## 2. Installation

```bash
conda env create -f environment.yml
conda activate ml_lidar_lai
pip install -e .
```

The run records in `configs/generated/`, `configs/datasets/` and in the published data name the package and its commands `dl_lidar_lai` and `dl-lidar-lai-*`. The small package `src/dl_lidar_lai/` maps the module that the published Random Forest models refer to onto `ml_lidar_lai`, so they load.

The environment provides Python 3.11, PyTorch with CUDA 12.1 and the scientific Python stack (NumPy, SciPy, pandas,
scikit-learn, Zarr, laspy with LAZ support, trimesh, pyproj, Matplotlib). The point operations (farthest-point
sampling, ball query, grouping) are implemented in PyTorch; no compiled point-cloud extension is needed.

`pytest` from the repository root runs the test suite in `tests/`. The viewer's tests in `viewer/tests/` need
prepared viewer data and are run separately.

## 3. Quick start

The commands below train and evaluate one model on a built subset of the synthetic data. Run them from the
repository root.

```bash
# check a built subset of the synthetic data (reads the data, writes only a log)
ml-lidar-lai-subset verify --version v2 --subset foliage_max75_zshift

# train the study's PointNet++ (configs/train.yaml: subset v2/foliage_max75_zshift, GPU 0)
ml-lidar-lai-train --config configs/train.yaml

# train on two GPUs (torchrun assigns the visible GPUs to the ranks)
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
    -m ml_lidar_lai.cli.train --config configs/train.yaml

# evaluate the best checkpoint on the synthetic test split
ml-lidar-lai-evaluate --config configs/train.yaml --checkpoint runs/<experiment.name>/best.pt

# fit and score the Random-Forest baseline on the same subset
ml-lidar-lai-baselines --config configs/baselines.yaml

# ECOSENSE evaluation: cut the samples once (inputs: docs/DATA.md §9.3), then evaluate the checkpoint
ml-lidar-lai-ecosense-make-samples --config configs/ecosense.yaml
ml-lidar-lai-ecosense-cut-ground   --config configs/ecosense.yaml
ml-lidar-lai-ecosense-evaluate     --config configs/ecosense.yaml --checkpoint runs/<experiment.name>/best.pt
```

Other starting points:

| Starting point | Steps |
|---|---|
| The upstream meshes and scans | Create a data version (docs/DATA.md §5.2), run the stages (docs/WORKFLOW.md §2 to §6), draft and build a subset (docs/DATA.md §5.3, §5.4), then train as above. |
| The published data of the study | Restore the derived files, evaluate the trained models and rebuild the tables and figures (§4). |
| Another stand selection or z-shift recipe on an existing version | Draft and build a new subset (docs/DATA.md §5.3, §5.4). |

`scripts/run_pipeline.sh` runs the stages, the subset build, training, the baseline and the evaluation in one call
(docs/WORKFLOW.md §1.5). The model series of the study are trained by the drivers in docs/EXPERIMENTS.md §5.

## 4. Reproducing the study from the published data

The published data ([doi:10.60493/14ecd-63209](https://doi.org/10.60493/14ecd-63209)) hold the inputs that cannot be
regenerated, the records that every derived file is regenerated and checked against, and the trained models. They come
as tar archives, one or more per part; `SHA256SUMS.txt` holds their checksums and `FILES.tsv.gz` lists every file with
its checksum. Unpack all archives into the repository root, so that `data/` and `runs/` sit next to `configs/`; the
paths of the configurations are relative to it.

| Part | Content | Size |
|---|---|---|
| `data/v2/` | the synthetic originals (`filtered_pc/`, `voxels_1m/`, `samples/`) and the records: `VERSION.json`, `checks/` (with the content fingerprints of the derived files), `_internal/`, the subset folders without stores, the index files of every kind folder | 22.3 GB |
| `data/validation/ecosense/` | the 912 LiDAR cubes (LAZ), the DTM, the position coordinates, the reference series and the records of the two sample folders (with their content fingerprints) | 42.7 GB |
| `runs/` | the 14 run bundles of the study (11 networks with `best.pt`, 3 Random Forests with `model.joblib`, each with its configuration and evaluations), the ECOSENSE profiles and predictions at all 24 positions, the baseline bundles and the summary `runs/summary/exp21_23/` | 6.1 GB |

The tree meshes are not included: the licence of The Grove does not permit their distribution. The raw HELIOS++
output is not included either; the scans enter the data as the ground-filtered point clouds (`filtered_pc/`) and
the samples cut from them. The outputs that need these inputs are listed in docs/EXPERIMENTS.md §9.7. The derived
sample copies, the training stores and the ECOSENSE samples are left out and regenerated below.

1. **Environment.** The installation of §2 serves on any platform. Each regenerated file is checked against the
   records: by its bytes, or, where another platform writes other bytes or other last bits, by its content
   (docs/DATA.md §6). On Linux x86-64 the pinned environment reproduces the files byte for byte (docs/DATA.md §3.5):
   ```bash
   conda create --name ml_lidar_lai --file configs/env/dl_lidar_lai.linux-64.explicit.txt
   conda activate ml_lidar_lai
   pip install -r <(grep -v '^dl-lidar-lai==' configs/env/dl_lidar_lai.pip.txt)
   pip install -e .
   ```
2. **Synthetic sample copies** (docs/DATA.md §6): the rotated, thinned and z-shifted copies, 88,203 files and
   121 GB, regenerated in 23 min with 16 workers on a 64-core server.
   ```bash
   ml-lidar-lai-subset restore --version v2                        # dry run: missing files, problems
   ml-lidar-lai-subset restore --version v2 --apply --workers 8
   ml-lidar-lai-subset verify  --version v2 --subset foliage_max75_zshift
   ```
3. **Training stores** (docs/DATA.md §7): all splits of the training subset (99 GB), or only its test split for
   the evaluation (6.5 GB). The models of exp22 use the subset `all_stands_zshift` (124 GB, test split 10.7 GB).
   ```bash
   ml-lidar-lai-subset build --version v2 --subset foliage_max75_zshift --pack
   ml-lidar-lai-pack-zarr --config configs/train.yaml --splits test            # test split only
   ```
4. **ECOSENSE samples** (docs/WORKFLOW.md §13.10): the uncut and the ground-cut samples, 222,528 files and 577 GB,
   about 20 s per cube and folder for each worker. The evaluation reads the cut samples (`--folders cut`, 266 GB);
   the uncut samples serve only the column return counts, whose result is part of `runs/summary/exp21_23/`.
   ```bash
   ml-lidar-lai-ecosense-restore --config configs/ecosense.yaml                # dry run
   ml-lidar-lai-ecosense-restore --config configs/ecosense.yaml --apply --workers 8 [--folders cut]
   ```
5. **Evaluation of the published models.** `--out-dir` keeps the published evaluation and writes a new one next to
   it. `--use-run-config` rebuilds each network from its `config_resolved.yaml`; `--config configs/train.yaml`
   replaces its `hardware` block (GPU 0) and its `eval` block, which equals that of every run of the study
   (docs/WORKFLOW.md §11.2).
   ```bash
   ml-lidar-lai-evaluate --use-run-config --config configs/train.yaml --checkpoint runs/<run>/best.pt --out-dir <dir>
   ml-lidar-lai-baselines --config configs/generated/exp21/v2_foliage_max75_zshift_exp21b_baselines.yaml \
       --score-only --out-dir <dir>
   ```
   The ECOSENSE evaluations of the networks, the Random Forests and the gap-fraction baseline, and the profiles and
   predictions at all 24 positions, are rerun with the scripts of docs/EXPERIMENTS.md §6 (`--force` replaces the
   published results in the bundles: run them on a copy of a bundle to compare). `scripts/compare_results.py`
   compares a new evaluation with the published one, every number within a tolerance:
   ```bash
   python scripts/compare_results.py runs/<run>/eval <dir>          # exit code 0: every file equal
   ```
6. **Tables and figures.** `scripts/make_paper_v2*.py` in the order of docs/EXPERIMENTS.md §8; `--out-root DIR`
   writes a new summary tree. Its source lines name DIR, which `--replace` maps back before the comparison; figures
   are reported, not compared (a PDF carries its creation date):
   ```bash
   python scripts/compare_results.py runs/summary/exp21_23 DIR --replace DIR=runs/summary/exp21_23
   ```
7. **Training (optional).** `configs/train.yaml` and `configs/baselines.yaml` are the configurations of the
   study's PointNet++ and Random Forest; the run configurations of all models are in `configs/generated/`
   (docs/EXPERIMENTS.md §5). The 11 networks took 70 h on two GPUs.

The space for the evaluation route is about 475 GB: the published data, the synthetic copies, the test stores and
the cut ECOSENSE samples.

## 5. CLI reference

`pip install -e .` installs one console script per stage.

| Command | Purpose |
|---|---|
| `ml-lidar-lai-check-data` | Check the pairing of mesh and scan folders per stand. |
| `ml-lidar-lai-filter-ground` | Remove the returns below the integer height `ground_filter.z_min` from each scan. |
| `ml-lidar-lai-voxelize` | Build the 1 m base voxel grid of every stand: mesh leaf area and the points per voxel. |
| `ml-lidar-lai-make-samples` | Cut training samples: a 6 m x 6 m context column around each 2 m x 2 m prediction footprint. |
| `ml-lidar-lai-augment-zshift` | Write label-consistent z-shifted copies of every stand into `--out`, outside the data root. The z-shift training data are built by `ml-lidar-lai-subset build` (docs/WORKFLOW.md §6.1). |
| `ml-lidar-lai-augment-thin` | Write randomly thinned copies of the samples. |
| `ml-lidar-lai-augment-rotate` | Write copies rotated about the vertical axis by 90°, 180° and 270°. |
| `ml-lidar-lai-make-splits` | Split the samples of a data root outside `data/` by stand; the synthetic subsets under `data/` are split by `ml-lidar-lai-subset`. |
| `ml-lidar-lai-subset` | Create, build, verify and restore the synthetic data versions and subsets (subcommands below). |
| `ml-lidar-lai-pack-zarr` | Pack the samples of each split into one chunked, compressed Zarr store. |
| `ml-lidar-lai-train` | Train a model, on one GPU or with DDP under `torchrun`; `--resume <checkpoint>`, `--overwrite`. |
| `ml-lidar-lai-evaluate` | Evaluate a checkpoint on the test split: metrics, predictions, plots. `--use-run-config` builds the model from the run's `config_resolved.yaml`; `--out-dir` writes outside the run bundle. |
| `ml-lidar-lai-baselines` | Fit the Random-Forest baseline on the training split and score the test split; `--score-only` rescores a fitted model. |
| `ml-lidar-lai-plot-loss` | Plot the training and validation loss curves of a run (`--run` or `--history`). |
| `ml-lidar-lai-plot-samples` | Render the points, the leaf-area voxels and the mesh fragment of given samples for quality control. |
| `ml-lidar-lai-plot-npz` | Render one sample file or one prediction archive. |
| `ml-lidar-lai-ecosense-make-samples` | ECOSENSE: cut samples from the point-cloud cubes around the reference positions. |
| `ml-lidar-lai-ecosense-cut-ground` | ECOSENSE: remove the ground layer from the samples. |
| `ml-lidar-lai-ecosense-plot-cubes` | ECOSENSE: render the cubes from several views. |
| `ml-lidar-lai-ecosense-evaluate` | ECOSENSE: predict with a checkpoint (`--checkpoint`) or a baseline (`--baseline beer_lambert` or `random_forest`) and score against the field references. |
| `ml-lidar-lai-ecosense-restore` | ECOSENSE: regenerate the missing uncut and cut samples from the cubes, each checked against the folder's `files.sha256`; `--record` writes the lists of complete folders. |

Every command except `ml-lidar-lai-subset`, `ml-lidar-lai-plot-loss` and `ml-lidar-lai-plot-npz` takes `--config`,
`--cpu-limit N` (caps the BLAS and OpenMP thread pools) and `--log-dir DIR` (default `logs/<command>/`, never inside
`data/`). `ml-lidar-lai-subset` takes `--log-dir` (default `logs/subset/`); the two plot commands take neither.
The writing stages of the synthetic pipeline (check-data, filter-ground, voxelize, make-samples, augment-thin,
augment-rotate) also take `--stands` (comma-separated ids or `@FILE`), `--allow-env-drift` and `--specs-root`.
The stages are described in docs/WORKFLOW.md, the ECOSENSE commands in docs/WORKFLOW.md §13.

### `ml-lidar-lai-subset` subcommands

| Subcommand | Purpose |
|---|---|
| `version-init --version V` | Create a new data version `data/<V>/` from its draft specification `configs/datasets/<V>.yaml` and set its lifecycle to `built`. |
| `version-unfreeze --version V [--apply --reason TEXT]` | Move a frozen version to the lifecycle `built`, so that new subsets can be added. A dry run without `--apply`. |
| `draft --version V --subset S --label TEXT --rule RULE (--write \| --spec-out FILE)` | Write a draft specification of a base subset, with its split assignment computed from the rule. |
| `draft --version V --subset S --label TEXT --extends P --min-height H --shift-sets SPEC --probe-shifts D (--write \| --spec-out FILE)` | Write a draft specification of a z-shift subset of the parent `P`. |
| `build --version V --subset S [--pack] [--out DIR] [--dry-run]` | Build a draft subset: its lists, index and, for a z-shift subset, the z-shifted copies; `--pack` also packs the Zarr stores. A built or frozen subset is only verified. |
| `verify --version V --subset S [--stores] [--no-files]` | Check a built subset against its specification, read-only; `--stores` also re-hashes the Zarr stores. Exits 1 on a failed check. |
| `recover --version V [--remove-temps]` | Report what an interrupted build left behind; `--remove-temps` removes the temporary files of dead builders. |
| `restore --version V [--apply] [--check-present N\|all]` | Regenerate the derived sample files (rotated, thinned, z-shifted) that the version's file list holds and the tree lacks; each file is published only with its listed sha256. A dry run without `--apply`. |

Every subcommand takes `--root DIR` (the data root; default `$ML_LIDAR_LAI_DATA_ROOT`, else `data/`),
`--specs-root DIR` (default `$ML_LIDAR_LAI_SPECS_ROOT`, else `configs/datasets/`) and `--report FILE` (the JSON
result). docs/DATA.md describes the layout, the specifications and the lifecycle of the data.

## 6. Documentation

| Document | Contents |
|---|---|
| [docs/DATA.md](docs/DATA.md) | Synthetic data versions and subsets (layout, specifications, integrity, building, restoring a published copy, training stores, data root) and the real ECOSENSE data. |
| [docs/WORKFLOW.md](docs/WORKFLOW.md) | The pipeline stage by stage, from the raw-input check to training, evaluation, diagnostics and the ECOSENSE evaluation, with the commands and configuration keys of each stage. |
| [docs/DESIGN.md](docs/DESIGN.md) | Objective and targets, preprocessing, loss, splits, models, baselines, evaluation metrics, transfer to real data, and the reasons for the implementation choices. |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | The model series, their drivers, the evaluation summaries and the generators of the figures and tables. |
| [viewer/README.md](viewer/README.md) | The LAI canopy viewer; its data format in [viewer/FORMAT.md](viewer/FORMAT.md). |
| [configs/generated/README.md](configs/generated/README.md) | The generated run configurations. |
