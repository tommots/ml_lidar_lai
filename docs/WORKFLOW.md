# Workflow

This document describes how to run the pipeline, from the raw meshes and simulated scans to a trained model
evaluated on the synthetic test split and on the real ECOSENSE data: for each stage its purpose, command,
configuration keys, outputs and resume behavior.

Related documents:

| Document | Content |
|---|---|
| `docs/DATA.md` | Layout of `data/<v>/`, version and subset specifications, integrity rules, building and restoring datasets, store format, dataset resolution; the real ECOSENSE data |
| `docs/DESIGN.md` | Why each step works the way it does: targets, preprocessing, loss, splits, models, baselines, metrics |
| `docs/EXPERIMENTS.md` | The model series, their run configs and drivers, result summaries and paper figures |

Pipeline overview (`<v>` is a data version, `<s>` a subset, `<exp>` a run name):

| § | Stage | Command | Config | Writes |
|---|---|---|---|---|
| 2 | Raw-input check | `ml-lidar-lai-check-data` | `configs/data.yaml` | `data/<v>/checks/paired_stands.json` |
| 3 | Ground filter | `ml-lidar-lai-filter-ground` | `configs/preprocess.yaml` | `data/<v>/filtered_pc/` |
| 4 | Base voxelization | `ml-lidar-lai-voxelize` | `configs/preprocess.yaml` | `data/<v>/voxels_1m/` |
| 5 | Training samples | `ml-lidar-lai-make-samples` | `configs/samples.yaml` | `data/<v>/samples/` |
| 6.1 | z-shift | `ml-lidar-lai-subset build` of a z-shift subset | `configs/datasets/<v>/<s>.yaml` | `data/<v>/samples_zshift*/` |
| 6.2 | Thinning | `ml-lidar-lai-augment-thin` | `configs/augment.yaml` | `data/<v>/samples_thinned/` |
| 6.3 | Rotation | `ml-lidar-lai-augment-rotate` | `configs/augment.yaml` | `data/<v>/samples_rotated/` |
| 7 | Subset lists | `ml-lidar-lai-subset build` | `configs/datasets/<v>/<s>.yaml` | `data/<v>/subsets/<s>/` |
| 8 | Training | `ml-lidar-lai-train` | `configs/train.yaml` | `runs/<exp>/` |
| 9 | Training stores | `ml-lidar-lai-subset build --pack`, `ml-lidar-lai-pack-zarr` | subset spec, training config | `data/<v>/subsets/<s>/zarr/` |
| 10 | Random Forest baseline | `ml-lidar-lai-baselines` | `configs/baselines.yaml` | `runs/<exp>/random_forest/` |
| 11 | Evaluation | `ml-lidar-lai-evaluate` | training config or the run's archived config | `runs/<exp>/eval/` |
| 12 | Diagnostics | `ml-lidar-lai-plot-loss`, `-plot-samples`, `-plot-npz` | as given | PNG files |
| 13 | ECOSENSE evaluation | `ml-lidar-lai-ecosense-*` | `configs/ecosense.yaml` | `data/validation/ecosense/`, `runs/<exp>/ecosense_validation_*/` |

The stages run in the order 2, 3, 4, 5, 6.2, 6.3, then the subset build (7, which computes the z-shift copies
of a z-shift subset, 6.1, and packs the stores, 9), then 8, 10, 11 and 13.

---

## 1. Environment and conventions

### 1.1 Environment

Installation of the `ml_lidar_lai` conda environment and the `ml-lidar-lai-*` console scripts is described in
`README.md` §2. The bytes of the sample and store files depend on library versions: every command that writes into
`data/<v>/` compares the running versions with the pins of the version spec and stops on a difference unless
`--allow-env-drift` is given. The pins and the recipe for the pinned environment are in `docs/DATA.md` §3.5.

### 1.2 Configuration files

| File | Used by | Blocks |
|---|---|---|
| `configs/data.yaml` | every synthetic stage (included by the others) | `mesh_root`, `scan_root`, `dataset`, file names, stand list, `logging` |
| `configs/preprocess.yaml` | `filter-ground`, `voxelize` | `ground_filter`, `voxelize` |
| `configs/samples.yaml` | `make-samples`, `make-splits` | `samples`, `splits` |
| `configs/augment.yaml` | `augment-zshift`, `augment-thin`, `augment-rotate` | `zshift`, `thinning`, `rotate` |
| `configs/train.yaml` | `train`, `evaluate`, `pack-zarr` | `experiment`, `data`, `model`, `loss`, `train`, `hardware`, `eval` |
| `configs/baselines.yaml` | `baselines` | `experiment`, `hardware`, `baselines.random_forest`, `eval` |

The ECOSENSE config is described in §13, the dataset specs in
`configs/datasets/` in `docs/DATA.md` §3, and the generated run configs in `configs/generated/` in
`docs/EXPERIMENTS.md`.

A config includes other YAML files through the keys `base_config`, `data_config`, `preprocess_config` and
`samples_config`. They are merged recursively in that order, and the including file wins on every key it sets.
An include path is resolved relative to the including file, else relative to the working directory. Run every
command from the repository root: the includes in `configs/*.yaml` and `experiment.output_dir: runs` are
relative to it.

### 1.3 Dataset and contract

A synthetic config names its data as `dataset: {version, subset[, root]}` (resolution of the data root:
`docs/DATA.md` §8). The stages of §2 to §6.3 need `dataset.version`; training, evaluation and the baselines also
need `dataset.subset`, for example:

```yaml
dataset:
  version: v2
  subset: foliage_max75
```

`configs/data.yaml` sets `dataset.version: scratch`, a version name without a spec. A stage writes only into an
initialized version (`data/<v>/VERSION.json`); a new version, including a scratch version for trials, is
initialized with `ml-lidar-lai-subset version-init` (`docs/DATA.md` §5.2, §5.8).

The writing stages take their settings from the version contract (`contract.stages` and `contract.upstream` of
`configs/datasets/<v>.yaml`). A contract key that the config leaves out is filled in from the contract; a key
whose value differs from the contract is refused before anything is written, because a different setting defines
a different version. The tables below mark the contract keys as pinned; their values in `configs/` equal the
contracts of `v1` and `v2`. `check-data`, `filter-ground` and `voxelize` also read `mesh_root` and `scan_root`.
`configs/data.yaml` leaves them out, so they are the version's `contract.upstream` values; a config that sets
them must set those values (a moved root is recorded in the version spec, `docs/DATA.md` §3.2).

### 1.4 Command-line conventions

Flags shared by the stage, training and evaluation commands:

| Flag | Meaning |
|---|---|
| `--config`, `-c` | the YAML config |
| `--log-dir DIR` | folder of `run.log` (default `logs/<command>/` in the repository, never under `data/`) |
| `--cpu-limit N` | cap the BLAS and OpenMP thread pools |

Flags of the writing stages (`check-data`, `filter-ground`, `voxelize`, `make-samples`, `augment-thin`,
`augment-rotate`):

| Flag | Meaning |
|---|---|
| `--stands LIST` | comma-separated stand IDs, or `@FILE` with one ID per line. Default: the config's `stands` or `include_stands`, else every stand of the version's stands table (`configs/datasets/<v>/stands.csv`). `exclude_stands` removes IDs from the list. |
| `--allow-env-drift` | write although the environment differs from the version pins (§1.1) |
| `--specs-root DIR` | the specs folder whose version spec receives the updated integrity pins (default `$ML_LIDAR_LAI_SPECS_ROOT`, else `configs/datasets`) |

Behavior shared by the writing stages:

- **Add-only.** A stage adds files and never rewrites one that exists (`docs/DATA.md` §4). `overwrite: true` in a
  stage block is refused; a changed setting is a new version.
- **Resume.** Outputs that exist are skipped, so re-running the same command resumes an interrupted run. After
  the run the stage updates the version records (`checks/files.sha256`, `checks/records.sha256`, the append log
  of `VERSION.json`, the integrity pins of the version spec).
- **Parallelism.** Per-stand work runs in a process pool sized by the stage's `num_workers` (`auto` or an
  integer); the CPU budget is described in `docs/DESIGN.md` §10.
- **Logs.** Each command appends to `run.log` in its log folder (for example `logs/voxelize/`,
  `logs/make_samples/`, `logs/train/`). Lists of failed stands (`failures.json`) and problem reports go into the
  same folder.

### 1.5 End-to-end driver

`scripts/run_pipeline.sh` runs the pipeline with the configs of §1.2: `check-data`, `filter-ground`, `voxelize`,
`make-samples`, `augment-thin`, `augment-rotate`, then `ml-lidar-lai-subset build` of a draft subset (`verify` of
a built one), `train`, `baselines` and `evaluate`, and optionally the ECOSENSE chain (§13).
The stages write into the version that their configs name (`dataset.version` of `configs/data.yaml`, §1.3).
The script reads the subset and the run folder from `configs/train.yaml`, which must name
`dataset: {version, subset}` (as must `configs/baselines.yaml`), and refuses to start when
`runs/<experiment.name>/` exists, unless `OVERWRITE=1`.

| Variable | Default | Meaning |
|---|---|---|
| `DATA_VERSION`, `DATA_SUBSET` | `dataset.version`, `dataset.subset` of `configs/train.yaml` | the subset to build or verify |
| `PACK` | `1` | pack the zarr stores in the subset build |
| `OVERWRITE` | `0` | `1` passes `--overwrite` to training, baselines and evaluation |
| `NPROC` | `1` | GPUs; above 1 the training runs under `torchrun` |
| `CUDA_DEVICES` | `0,1` | `CUDA_VISIBLE_DEVICES` of a `torchrun` training |
| `RUN_ECOSENSE` | `0` | `1` runs the ECOSENSE stages after the evaluation |
| `CFG_ECO` | `configs/ecosense.yaml` | the ECOSENSE config |
| `PY` | the `ml_lidar_lai` environment's interpreter, else `python` | interpreter of the Python steps (config reading, subset build) |

The drivers of the model series are described in `docs/EXPERIMENTS.md`.

---

## 2. Raw-input check

Confirms, by file name only, that every stand of the stand list has its mesh and exactly one combined point cloud
in its pinned scan run. The meshes are not opened: they are multi-GB OBJ files, and the scans are simulated from
the same meshes in the same coordinate frame (`docs/DESIGN.md` §2).

```bash
ml-lidar-lai-check-data --config configs/data.yaml
```

Inputs per stand: `<mesh_root>/<stand>/<mesh_filename>` (the MTL file beside it is optional) and one file
matching `points_glob` under `<scan_root>/<scan_dir>/`, where `scan_dir` is the stand's column in the version's
stands table.

| Key (`configs/data.yaml`) | Value |
|---|---|
| `mesh_root`, `scan_root` | not set: the version's `contract.upstream` roots (§1.3); a value set must equal them |
| `mesh_filename` | `forest_combined.obj` |
| `mtl_filename` | `forest_combined.mtl` |
| `points_glob` | `**/combined/combined_points_classified.la[sz]` |

Outputs:

- `logs/check_data/discovery_problems.json`: unpaired stands and missing files. The command exits with code 1 when
  the list is not empty.
- `data/<v>/checks/paired_stands.json`: `stand_id`, `mesh_path` and `points_path` of every paired stand, merged
  per stand, so a run for some stands keeps the entries of the others. `--no-record` checks without writing into
  the version (required for a frozen version, `docs/DATA.md` §4).

---

## 3. Ground filter

Removes every return below `z_min` (keeps `z >= z_min`; the synthetic ground is at z = 0). The sample stage zeroes
the leaf area below the same height (§5), so input and label describe the same column (`docs/DESIGN.md` §3).

```bash
ml-lidar-lai-filter-ground --config configs/preprocess.yaml
```

| Key (`ground_filter`) | Value | Pinned | Meaning |
|---|---|---|---|
| `enabled` | `true` | | `false` skips the stage |
| `z_min` | `1` | yes | cut height in meters; a positive integer (whole 1 m voxels), other values are rejected |
| `suffix` | `_zmin{z_min:d}m` | yes | appended to the input file stem |
| `overwrite` | `false` | | `true` is refused |

Outputs:

- `data/<v>/filtered_pc/<stand>/combined_points_classified_zmin1m.las`: the input name with the suffix.
- `data/<v>/filtered_pc/ground_filter_stats.json`: point counts per output file, merged per file.

An existing filtered file is skipped. The command exits with code 1 when a stand fails.

---

## 4. Base voxelization

Builds, once per stand, a 1 m voxel grid with the absolute one-sided leaf area per voxel (from the mesh triangles
classified as leaf), the number of returns per voxel and the returns themselves in voxel order. Samples of any
geometry are cut from it (§5). Leaf area is stored in m², not as LAI, because LAI is not additive across xy
(`docs/DESIGN.md` §1, §3).

```bash
ml-lidar-lai-voxelize --config configs/preprocess.yaml
```

| Key (`voxelize`) | Value | Pinned | Meaning |
|---|---|---|---|
| `resolution` | `1.0` | yes | voxel edge length in meters |
| `zarr_chunk_xy`, `zarr_chunk_z` | `32`, `32` | yes | chunk shape of the grids |
| `zarr_compressor` | `blosc` | yes | `blosc`, `zstd` or `none` |
| `leaf_identification.use_helios_classification` | `true` | yes | classify triangles by the first digit of the HELIOS++ class (1 leaf, 2 wood) |
| `leaf_identification.leaf_keywords`, `.wood_keywords` | `leaves, leaf, foliage, needle`; `twig, bark, branch, wood, stem, trunk, fruit` | yes | material-name keywords |
| `leaves_double_sided` | `false` | yes | set `true` only for meshes that export both leaf sides |
| `mesh_face_chunk` | `200000` | yes | faces streamed per batch (memory bound) |
| `pc_use_filtered` | `true` | yes | read the filtered LAS of §3 (a missing file is an error) |
| `store_point_xyz` | `true` | yes | store the returns |
| `store_number_of_returns`, `store_return_number` | `true`, `true` | yes | store the two LAS return fields |
| `validate` | `true` | yes | check each finished store |
| `num_workers` | `auto` | | parallel stands |
| `max_workers` | `8` | | upper bound on parallel stands (a mesh and its grids need several GB) |
| `overwrite` | `false` | | `true` is refused |

The stage also reads `ground_filter.z_min` and `ground_filter.suffix` to locate the filtered files.

Outputs per stand, in `data/<v>/voxels_1m/<stand>/`:

| Path | Content |
|---|---|
| `<stand>.zarr/leaf_area_m2` | `float32 [nx, ny, nz]`, leaf area per voxel in m² |
| `<stand>.zarr/point_count` | `uint32 [nx, ny, nz]`, returns per voxel |
| `<stand>.zarr/points_xyz` | `float32 [N, 3]`, returns in voxel order |
| `<stand>.zarr/point_offsets` | `uint64 [nx*ny*nz + 1]`, start of each voxel's returns in `points_xyz` |
| `<stand>.zarr/points_n_returns` | `uint8 [N]`, LAS `number_of_returns` |
| `<stand>.zarr/points_return_number` | `uint8 [N]`, LAS `return_number` |
| `<stand>.zarr` attributes | `stand_id`, `origin`, `resolution`, `shape`, `leaves_double_sided`, `total_leaf_area_m2`, `has_number_of_returns`, `has_return_number` |
| `<stand>_voxel_meta.json` | build metadata and the validation result |

The union index `data/<v>/voxels_1m/stands_index.{parquet,csv}` holds one row per stand. Validation problems go
to `logs/voxelize/voxel_validation_problems.json` and failed stands to `logs/voxelize/failures.json`; either one
makes the command exit with code 1.

A stand whose store exists is skipped; its sidecar is reused, and a validation recorded there as passed is not
repeated.

---

## 5. Training samples

Cuts the training samples from the voxel grids. A sample is a full column: the returns inside a context window of
`context_size_xy` × `context_size_xy` m from z = 0 to `max_height_m`. Its label is the vertical LAI profile of
the central prediction footprint (`prediction_size_xy` × `prediction_size_xy` m) in
`n_z = max_height_m / prediction_size_z` height bins (z-bins); bin k spans world z from `k · prediction_size_z`
to `(k + 1) · prediction_size_z`. Total LAI is the sum of the profile. Windows step by `stride_xy` in x, then in
y, starting at the stand's minimum voxel; a window that does not fit inside the grid is skipped. There is no
stride in z.

```bash
ml-lidar-lai-make-samples --config configs/samples.yaml
```

| Key (`samples`) | Value | Pinned | Meaning |
|---|---|---|---|
| `context_size_xy` | `6` | yes | input window in meters |
| `prediction_size_xy` | `2` | yes | prediction footprint in meters |
| `prediction_size_z` | `2` | yes | height-bin size in meters |
| `stride_xy` | `2` | yes | window step in meters |
| `max_height_m` | `50` | yes | column height, so `n_z = 25` |
| `min_points_per_sample` | `100` | yes | a sample with fewer returns in its context column is dropped (an empty column always) |
| `drop_if_no_leaf_in_context` | `false` | yes | `true` also drops columns without leaf area |
| `zero_profile_below_z_min_m` | `from_preprocess` | yes | leaf area below this world height is set to zero; `from_preprocess` uses `ground_filter.z_min` |
| `format` | `npz` | yes | sample file format |
| `per_stand_subdir` | `true` | yes | one folder per stand (`false` is refused) |
| `metadata_file` | `samples_index.parquet` | | name of the union index |
| `resume` | `true` | | skip samples that exist |
| `num_workers` | `auto` | | parallel stands |

All sizes are integer meters. The prediction footprint must not exceed the context window, their difference must
be even (a centered footprint), and `max_height_m` must be divisible by `prediction_size_z`.

Outputs:

- `data/<v>/samples/<stand>/<stand>__c<III>_<JJJ>.npz`: one file per sample; `III` and `JJJ` are the x and y voxel
  indices of the context window's corner.
- `data/<v>/samples/<stand>/_records.jsonl`: the index rows of the stand.
- `data/<v>/samples/samples_index.{parquet,csv}`: the union index of the version, sorted by path, with the
  columns `stand_id`, `sample_id`, `path`, `n_points`, `total_lai`, `canopy_top_bin`, `context_size_m`,
  `prediction_size_m`, `prediction_origin_world`, `augmentation`.
- `logs/make_samples/failures.json`: failed stands (exit code 1).

Contents of a sample file:

| Key | Type | Content |
|---|---|---|
| `points_xyz` | `float32 [N, 3]` | returns of the context column, world coordinates in meters |
| `points_n_returns`, `points_return_number` | `uint8 [N]` | LAS return fields (present when the voxel store has them) |
| `context_origin_world`, `context_size_m` | `float32 [3]` | context box (the z size is the extent of the stand's grid) |
| `prediction_origin_world`, `prediction_size_m` | `float32 [3]` | prediction footprint box |
| `profile_partial_lai` | `float32 [n_z]` | label: partial LAI per height bin |
| `total_lai` | `float32` | sum of the profile |
| `canopy_top_bin` | `int64` | highest bin with leaf area, `-1` if none |
| `n_points` | `int64` | number of returns |
| `max_height_m`, `prediction_size_z_m` | `int64` | column height and bin size |
| `stand_id`, `sample_id` | `str` | stand and sample identifiers |
| `augmentation` | `str` | `none` for an original; the variant tag otherwise (§6) |

With `resume: true` the samples on disk are skipped (from `_records.jsonl` and the file headers); a sample file
that does not open is reported, not regenerated. A stand without a voxel store stops the command with exit code 2.

---

## 6. Augmentation

Three offline variants enlarge the training data. Thinning and rotation copy the originals of the stand list into
the version's base folders; they run before a subset that lists them is built (§7). The z-shifted copies belong to
a z-shift subset and are computed by its build. Every copy keeps the `stand_id` of its stand, so it falls into the
split of that stand, and records its variant as a suffix of `sample_id` and in `augmentation`. Rationale:
`docs/DESIGN.md` §3. The loader-time augmentations of the trainer are described in §8.2.

### 6.1 z-shift

A label-consistent z-shift moves the returns and the label profile up by the same Δz, a positive multiple of the
bin height; total LAI is unchanged. A shifted file carries `augmentation: zshift+<D>m` and the key
`augmentation_zshift_m` (D in meters), which its thinned and rotated copies keep. The transform, its checks and
its rationale are in `docs/DESIGN.md` §3.4.

**z-shift subset (training data).** The shifted training data belong to a z-shift subset, a spec with
`extends: <parent>` and a `zshift` block (keys: `docs/DATA.md` §3.4). It is drafted with
`ml-lidar-lai-subset draft --extends <parent>` and built with `ml-lidar-lai-subset build`, which plans one shift per
footprint of the tall train and val stands, computes the shifted copies with their thinned and rotated copies and
the probe copies of the test stands into the `samples_zshift*` kinds, and writes the subset folder
(`docs/DATA.md` §5.4). `scripts/build_zshift_dataset.sh` runs this build for one subset (`docs/DATA.md` §5.9):

```bash
bash scripts/build_zshift_dataset.sh --dry-run                    # print the builder's plan, write nothing
DATA_SUBSET=<z-shift subset> bash scripts/build_zshift_dataset.sh
```

**Shift of every stand.** `ml-lidar-lai-augment-zshift` shifts every stand folder of a version, the test stands
included, so its output is not training data. It reads `data/<v>/samples/` and writes only into `--out`, a folder
outside every data root:

```bash
ml-lidar-lai-augment-zshift --config configs/augment.yaml --out <folder>
```

| Key (`zshift`) | Value | Meaning |
|---|---|---|
| `enabled` | `false` | `true` runs the stage |
| `delta_z_list` | `[2, 4, 6, 8]` | shifts in meters (multiples of `samples.prediction_size_z`, else exit code 2) |
| `per_sample_random` | `true` | one shift per sample, drawn from `seed` and the sample ID; `false` writes one copy per shift |
| `resume` | `true` | keep outputs that exist |
| `num_workers` | `auto` | parallel stands |

Outputs: `<folder>/samples_zshift_cli/<stand>/<sample>__zshift+<D>m.npz`,
`<folder>/samples_zshift_cli/samples_zshift_index.parquet`, and `failures.json` there when a stand fails.

### 6.2 Thinning

Removes a random share of the returns of each original sample, to cover lower acquisition densities. The label is
unchanged, because LAI does not depend on the point density.

```bash
ml-lidar-lai-augment-thin --config configs/augment.yaml
```

| Key | Value | Pinned | Meaning |
|---|---|---|---|
| `thinning.enabled` | `true` | | `false` (the default when absent) skips the stage |
| `thinning.remove_percent_list` | `[10, 20, 30, 40, 50]` | yes | one copy per percentage of removed returns |
| `seed` | `1337` | yes | thinning seed |
| `thinning.resume` | `true` | | keep outputs that exist |
| `thinning.num_workers` | `auto` | | parallel stands |

Each copy keeps a random (100 − PP) % of the returns (at least one), drawn with a generator seeded by `seed`, the
input file name and PP, so a file does not depend on the subset or on the order of the run. The inputs are the
originals that `data/<v>/samples/samples_index.parquet` lists for the stand list.

Outputs: `data/<v>/samples_thinned/<stand>/<sample>__thin-<PP>pct.npz` (tag `thin-<PP>pct`), the union index
`data/<v>/samples_thinned/samples_thinned_index.parquet`, and `logs/augment_thin/failures.json` for failed stands.
An output that exists and opens is kept; one that does not open is reported.

### 6.3 Rotation

Rotates each original sample about the vertical axis (yaw only, because pitch and roll would break the
gravity-aligned z axis), around the centroid of its returns; the context and footprint boxes are rotated with
them. The profile is unchanged; right angles map the square footprint onto itself.

```bash
ml-lidar-lai-augment-rotate --config configs/augment.yaml
```

| Key (`rotate`) | Value | Pinned | Meaning |
|---|---|---|---|
| `enabled` | `true` | | `false` (the default when absent) skips the stage |
| `angles_deg` | `[90, 180, 270]` | yes | one copy per angle |
| `resume` | `true` | | keep outputs that exist |
| `num_workers` | `auto` | | parallel stands |

Outputs: `data/<v>/samples_rotated/<stand>/<sample>__rot<AAA>.npz` (tag `rot<AAA>`), the union index
`data/<v>/samples_rotated/samples_rotated_index.parquet`, and `logs/augment_rotate/failures.json` for failed
stands.

---

## 7. Subsets and splits

A run trains on one subset of a version. Its lists are `data/<v>/subsets/<s>/splits.json`: `files.train`,
`files.val` and `files.test` hold version-relative paths (`samples/<stand>/<sample>.npz`, ...) in a fixed order,
next to `stands`, `seed`, `ratios` and `n_files_per_split`. The subset spec `configs/datasets/<v>/<s>.yaml` is the
authority; `ml-lidar-lai-subset build` writes the lists, the subset index and `subset.json` from it, and
`ml-lidar-lai-subset verify` checks a built subset (`docs/DATA.md` §3, §5):

```bash
ml-lidar-lai-subset build  --version <v> --subset <s> --pack
ml-lidar-lai-subset verify --version <v> --subset <s>
```

- The build lists only files that exist in the base folders: run §3 to §6.3 for the subset's stands first.
- The split is made per stand and pinned in the spec when it is drafted (`docs/DATA.md` §5.3; rationale:
  `docs/DESIGN.md` §5), so every variant of a footprint is in the split of its stand.
- A base subset lists every footprint with its five thinned and three rotated copies, the test split included
  (`docs/DATA.md` §2.4). A z-shift subset adds the shifted copies to train and val (§6.1).
- The list order is part of the data (`docs/DATA.md` §2.3).

**Data roots outside the layout.** `ml-lidar-lai-make-splits` writes a stand-level split for a sample folder
outside `data/`. It refuses a config that names `dataset.version`, so the config sets `output_root` (and
`dataset: null` when it includes `configs/data.yaml`):

```bash
ml-lidar-lai-make-splits --config <config with output_root>
```

It reads `stand_id` from every NPZ under the folders of `splits.variant_subdirs` and writes
`<output_root>/<samples.output_subdir>/<splits.output_file>`.

| Key (`configs/samples.yaml`) | Value | Meaning |
|---|---|---|
| `splits.ratios` | `train 0.70`, `val 0.15`, `test 0.15` | split shares by stand |
| `splits.resume` | `true` | stands of an existing list keep their split; a stand missing from it is an error |
| `splits.variant_subdirs` | `samples`, `samples_thinned`, `samples_rotated` | folders whose files are listed |
| `splits.output_file` | `splits.json` | list file name |
| `seed` | `1337` | shuffle seed |

---

## 8. Training

### 8.1 Inputs

The trainer reads the lists of the subset that the config names (`dataset: {version, subset}`; an archived run
config with an `output_root` is resolved as described in `docs/DATA.md` §8). Before it writes anything it checks
the train and val lists against the counts and sha256 that `subset.json` pins and, with `data.storage: zarr`, each
store against its `store_info.json` (§9). A mismatch stops the command with exit code 2.

### 8.2 Configuration

`configs/train.yaml` is the configuration of the study's PointNet++ (exp21, `docs/EXPERIMENTS.md` §3): PointNet++
with the vertical-attention head and the LAI cap, trained on the subset `v2/foliage_max75_zshift`; the commented
blocks below the `model` block hold the other architectures. The run configs of the model series are
in `configs/generated/` (`docs/EXPERIMENTS.md`). Architectures: `docs/DESIGN.md` §6; loss: `docs/DESIGN.md` §4.

| Key | `configs/train.yaml` | Meaning |
|---|---|---|
| `experiment.name`, `experiment.output_dir` | `pointnet2_v2_foliage_max75_zshift`, `runs` | the run folder `runs/<name>/` |
| `dataset` | `version: v2`, `subset: foliage_max75_zshift` | the training data (`docs/DATA.md` §8.2) |
| `data.storage` | `zarr` | `npz` (the listed files) or `zarr` (the packed stores, §9) |
| `data.n_points_per_sample` | `16384` | returns per sample after subsampling |
| `data.point_sampling` | `random` | `random` or `fps`; the random draws of a sample (subsample and on-the-fly augmentations) are seeded by `seed` and its list position, so they are the same in every epoch |
| `data.prefetch_factor` | `4` | batches prefetched per loader worker |
| `data.prewarm` | `enabled: true`, `splits: [train, val]`, `threads: 16` | read the zarr stores into the page cache before the first epoch |
| `data.features.use_xyz`, `.use_number_of_returns`, `.use_return_number` | `true`, `true`, `true` | per-point input channels (the return fields divided by 7) |
| `data.features.use_handcrafted` | `false` | hand-crafted descriptor; enabled automatically for `feature_mlp` and `fuse_handcrafted: true` |
| `data.features.handcrafted_use_n_returns` | absent (`true`) | include the multi-return fraction in the descriptor |
| `data.on_the_fly` | `random_yaw: false`, `random_thinning: {enabled: false, keep_fraction_range: [0.4, 1.0]}`, `random_jitter: {enabled: false, sigma: 0.02}` | loader-time augmentations of the training split; off, as in the run configs of the model series, whose lists hold the rotated, thinned and z-shifted copies (`docs/DESIGN.md` §3) |
| `model.name` | `pointnet2_ssg` | `pointnet2_ssg`, `pointnet`, `kpconv`, `feature_mlp`, `pointnext_s`, `pn2_z_hybrid` |
| `model.in_channels` | `5` | equals `3·use_xyz + use_number_of_returns + use_return_number` |
| `model.fuse_handcrafted` | `false` | `true`: PointNet++ with the hand-crafted branch (the fusions exp21e to exp21g) |
| `model.head.name` | `vertical_attention` | `mlp` or `vertical_attention` |
| `model.column_cap` | `enabled: true`, `min_returns: 3` | LAI cap (`docs/DESIGN.md` §6.4) |
| `loss` | `huber`, `huber_delta: 0.2`, `weight_profile: 5.0`, `weight_total: 2.0`, `total_log_space: true`, `canopy_top_mask` | `docs/DESIGN.md` §4 |
| `train.epochs` | `40` | |
| `train.batch_size` | `32` | per GPU |
| `train.num_workers` | `8` | loader workers; under DDP divided by the number of GPUs |
| `train.optimizer.lr`, `.weight_decay` | `5.0e-4`, `1.0e-4` | AdamW |
| `train.scheduler` | `cosine`, `warmup_epochs: 5`, `min_lr_factor: 0.01` | `cosine` or `constant` |
| `train.amp`, `train.amp_dtype` | `true`, `bf16` | mixed precision, `bf16` or `fp16` |
| `train.grad_clip` | `5.0` | gradient-norm clip |
| `train.ema` | `enabled: true`, `decay: 0.999` | exponential moving average of the weights; validation and `best.pt` use it |
| `train.sampling` | `kind: uniform`; for `inverse_freq` the total-LAI `bins`, `power: 0.5`, `min_weight: 0.2`, `max_weight: 20.0` | `uniform` shuffles the training list every epoch; `inverse_freq` (single GPU only) weights the samples by total-LAI bucket (`docs/DESIGN.md` §5); another kind is refused before the run folder is written |
| `train.cudnn_benchmark`, `train.tf32`, `train.compile` | `true`, `true`, `false` | performance switches |
| `hardware.devices` | `[0]` | GPU of the single-GPU path (the first entry); the CPU when CUDA is unavailable |
| `hardware.ddp_timeout_minutes` | `60` | process-group timeout under DDP |
| `eval.batch_size`, `eval.point_sampling` | `32`, `random` | validation and test loaders |

The model `voxel3d_cnn` is in the model registry, but no loader produces its voxel-grid input.

### 8.3 Single GPU and multi-GPU

```bash
# Single GPU: hardware.devices[0], or the CPU when CUDA is unavailable
ml-lidar-lai-train --config configs/train.yaml

# Several GPUs with torchrun and DistributedDataParallel
CUDA_VISIBLE_DEVICES=0,1 \
  torchrun --standalone --nproc_per_node=2 \
           -m ml_lidar_lai.cli.train --config configs/train.yaml
```

Under `torchrun`:

- `CUDA_VISIBLE_DEVICES` selects the physical GPUs and lists exactly `nproc_per_node` IDs; each rank uses
  `cuda:<LOCAL_RANK>`. `hardware.devices` is not used.
- `train.batch_size` is per rank, so the effective batch is `batch_size × nproc_per_node`; `train.num_workers` is
  divided by the number of ranks.
- The weighted sampler is not available: with `train.sampling.kind: inverse_freq` the trainer logs a warning,
  draws uniformly with a `DistributedSampler` and records the sampler that ran in `run_manifest.json`
  `training.sampling`: kind `uniform`, the configured block as `configured` and the `reason` (rows
  `sampling.configured_kind` and `sampling.reason` of `run_manifest.md`).
- Validation metrics are computed over the full validation list on every rank; rank 0 writes the run folder.
- With `data.prewarm` enabled, local rank 0 reads the stores into the page cache while the other ranks wait.

| Environment variable | Default | Meaning |
|---|---|---|
| `DLAI_DDP_TIMEOUT_MINUTES` | `hardware.ddp_timeout_minutes` | process-group timeout |
| `NCCL_P2P_DISABLE` | set to `1` by the trainer unless already set | NCCL transfers through host memory |
| `DLAI_LOADER_MP_CONTEXT` | `forkserver` | start method of the zarr loader workers (`fork`, `spawn`, `forkserver`) |
| `DLAI_PROFILE_STEPS` | `0` | log per-batch timings for the first N batches of each epoch (rank 0) |

### 8.4 Resume and overwrite

The trainer refuses a run folder that holds `best.pt`, `last.pt` or `history.json`, or a `config_resolved.yaml`
that differs from the config (compared as parsed YAML):

```bash
# Continue a run from its last checkpoint
ml-lidar-lai-train --config configs/train.yaml --resume runs/<exp>/last.pt

# Train from scratch into a used run folder
ml-lidar-lai-train --config configs/train.yaml --overwrite
```

- `--resume` (or `train.resume` in the config) restores the model, optimizer, scheduler, AMP scaler, EMA weights
  and epoch counter, and trains the epochs after the checkpoint's epoch. A differing `config_resolved.yaml` is
  renamed to `config_resolved.yaml.replaced-<utc>`.
- On a resume, `history.json` keeps the epochs up to the checkpoint's epoch and gets the new ones appended. The
  kept entries come from the checkpoint; for a checkpoint without a history, from the `history.json` next to it
  (else the run folder's), cut to the checkpoint's epoch. Without a readable file the history starts at the next
  epoch, with a warning. The best epoch, with its validation MAE and metrics, comes from the run folder's
  `best.pt` (a `best.pt` whose training state has no `best_epoch` gives the epoch only; the MAE and metrics then
  stay the checkpoint's); without a readable `best.pt` the resumed epochs choose it again. A checkpoint that
  already holds `train.epochs` epochs trains nothing and keeps its history and best epoch.
- `run_manifest.json` and `run_manifest.md` are written anew at a resumed start, and `run.resume_from` names the
  checkpoint. Their command, start time, git and environment records and durations describe the resumed segment;
  `epochs_completed` and the best epoch cover the whole run.
- `--overwrite` renames `best.pt`, `last.pt`, `history.json` and a differing `config_resolved.yaml` to
  `<name>.replaced-<utc>` and trains from scratch.
- A stopped trainer leaves complete files: the write order and the renames are described in
  `docs/DESIGN.md` §10.3.

### 8.5 Run bundle

| File in `runs/<exp>/` | Content |
|---|---|
| `config_resolved.yaml` | the merged config of the run; read by `--use-run-config` (§11.2) and the ECOSENSE evaluation (§13) |
| `run_manifest.json`, `run_manifest.md` | command, seed, start and end time, DDP setup, software environment, git state, config sources and snapshot, data inventory (lists, samples, stores, dataset provenance), model, results of the best epoch; `status` is `running` until the training completes |
| `history.json` | one entry per epoch: `epoch`, `train_loss` with its profile and total terms, `val_total` and `val_profile_overall` metrics, `lr`, `wall_s` |
| `last.pt` | after every epoch: model, optimizer, scheduler, scaler, EMA weights, training state (epoch, step, best epoch with its validation MAE and metrics), the history up to the epoch, config |
| `best.pt` | the keys of `last.pt`, from the epoch with the lowest validation total-LAI MAE; with EMA enabled its `model` holds the EMA weights |
| `eval/` | the evaluation (§11) |

---

## 9. Training stores

A training store packs the listed NPZ files of one split into a single Zarr store with faster random access
(`docs/DESIGN.md` §10). Both backends read the same lists in the same order and give the same per-sample
randomness. Store layout and the `store_info.json` sidecar: `docs/DATA.md` §7.

The stores of a subset are usually packed by the subset build (`ml-lidar-lai-subset build --pack`, §7). The packer
also runs on its own, with a config that names `dataset: {version, subset}` (for example the training config):

```bash
ml-lidar-lai-pack-zarr --config <config>                       # data/<v>/subsets/<s>/zarr/<split>/
ml-lidar-lai-pack-zarr --config <config> --out <new folder>    # a verification copy outside data/
```

In place, it writes `data/<v>/subsets/<s>/zarr/<split>/store.zarr` with `store_info.json` beside it, under the
version lock and the environment check, and records the new files in the version records. An existing store is
refused, and a frozen version is not packed in place (`docs/DATA.md` §4).

| Flag | Default | Meaning |
|---|---|---|
| `--splits` | every non-empty split | splits to pack |
| `--out DIR` | | write a copy into DIR (a new folder outside every data root) |
| `--subset-dir DIR` | | with `--out`: read the subset folder built by `ml-lidar-lai-subset build --out DIR` |
| `--specs-root DIR` | `$ML_LIDAR_LAI_SPECS_ROOT`, else `configs/datasets` | specs folder whose version spec receives the new integrity pins |
| `--chunk-samples N` | the subset's `pack.chunk_samples` | samples per chunk; must equal the spec's value |
| `--workers N` | `8` | reader threads per chunk (at most 16) |
| `--allow-env-drift` | | pack although the environment differs from the version pins |

The pack parameters come from the subset spec's `pack` block (`docs/DATA.md` §7).

For a data root outside the layout (an `output_root` config) the store goes to
`<output_root>/<samples.output_subdir>/zarr/<split>/store.zarr`, the chunk default is 256, and the flags
`--append`, `--overwrite`, `--drop-stand STAND_ID` and `--drop-augmentation TAG` are available.

With `data.storage: zarr` the trainer reads the train and val stores; a missing store is an error.

---

## 10. Baselines

The baselines are described in `docs/DESIGN.md` §7.

- **Random Forest** on the hand-crafted descriptor, fitted and scored on the synthetic data with
  `ml-lidar-lai-baselines` (below).
- **Feature-MLP**, the learned regressor on the same descriptor, is a model of the trainer (`model.name:
  feature_mlp`, a commented block in `configs/train.yaml`) and is trained and evaluated like every other model
  (§8, §11).
- **Gap fraction**, the label-free Beer-Lambert inversion, needs no training and is scored on the ECOSENSE data
  (§13.7).

```bash
ml-lidar-lai-baselines --config configs/baselines.yaml
```

The command fits two forests (total LAI and profile) on the train list of the configured subset, checked against
`subset.json`, and scores the test list. A forest has no epoch loop, so the val list is not used.

| Key (`configs/baselines.yaml`) | Value | Meaning |
|---|---|---|
| `experiment.name`, `experiment.output_dir` | `random_forest_v2_foliage_max75_zshift`, `runs` | output folder `runs/<name>/random_forest/` |
| `dataset` | `version: v2`, `subset: foliage_max75_zshift` | the training data (`docs/DATA.md` §8.2) |
| `baselines.random_forest.enabled` | `true` | `false` skips the fit |
| `baselines.random_forest.n_estimators` | `300` | trees per forest |
| `baselines.random_forest.max_depth` | `null` | grow until pure |
| `baselines.random_forest.min_samples_leaf` | `2` | |
| `baselines.random_forest.n_jobs` | `-1` | joblib threads (all cores), limited by the CPU limit |
| `baselines.random_forest.use_n_returns` | absent (`true`) | include the multi-return fraction in the descriptor |
| `baselines.random_forest.column_cap` | `enabled: true`, `min_returns: 3` | LAI cap applied after prediction and stored with the model (`docs/DESIGN.md` §6.4) |
| `hardware.cpu_limit` | `40` | thread limit; `--cpu-limit` overrides it |
| `hardware.ram_limit_gb` | `400` | memory level that triggers a warning |
| `seed` | `1337` | random state of the forests |
| `eval.plots` | all `true` | plot switches as in §11.3 |

Outputs in `runs/<exp>/random_forest/`:

| File | Content |
|---|---|
| `model.joblib` | the fitted forests; loaded, not refitted, by the real-data evaluations |
| `config_resolved.yaml` | the merged config of the fit |
| `fit_summary.json` | parameters, number of training samples, out-of-bag metrics of the total forest, feature importances |
| `feature_importance.png` | the 20 most important features of the total forest |
| `learning_curve.png`, `learning_curve.npz` | total-LAI MAE and RMSE on the test list against the number of trees |
| `eval/` | `metrics.json`, `predictions_total.csv`, `predictions_profile.npz`, `plots/` as in §11.3 |

The out-of-bag score resamples rows, not stands, and samples of one stand are strongly correlated, so it measures
the fit, not the generalization; the score of the stand-disjoint test split is in `eval/`.

| Flag | Meaning |
|---|---|
| `--overwrite` | replace an existing `model.joblib` or evaluation |
| `--score-only` | score a fitted model on the test list without refitting |
| `--model FILE` | with `--score-only`: the model (default `runs/<exp>/random_forest/model.joblib`) |
| `--out-dir DIR` | fit: replaces `runs/<exp>/random_forest/`; `--score-only`: replaces its `eval/` (never inside `data/`) |
| `--n-jobs N` | joblib threads of fit and scoring, limited by the CPU limit |

---

## 11. Evaluation

### 11.1 Command

```bash
ml-lidar-lai-evaluate --config configs/train.yaml --checkpoint runs/<exp>/best.pt
```

The evaluator scores the test list of the configured subset, checked against `subset.json`. It reads the NPZ files
of the list whatever `data.storage` says, subsamples `data.n_points_per_sample` returns per sample with
`eval.point_sampling` (deterministic, seeded by the list position), applies no augmentation, and runs on
`hardware.devices[0]` with `eval.batch_size` and `train.num_workers`.

The output folder is `runs/<experiment.name>/<eval.out_subdir>` (`eval`), or `--out-dir DIR` (never inside
`data/`). A folder that holds `metrics.json`, `predictions_total.csv` or `predictions_profile.npz` is refused
unless `--overwrite`, which replaces the files.

### 11.2 Evaluating with the run's config

A checkpoint has to be rebuilt with the architecture and features it was trained with. `--use-run-config` takes
the model and data configuration from `config_resolved.yaml` next to the checkpoint; `--config` is then optional
and, when given, overrides only the blocks `eval`, `train` and `hardware` (key by key), for example to choose
another GPU:

```bash
ml-lidar-lai-evaluate --use-run-config --checkpoint runs/<exp>/best.pt
ml-lidar-lai-evaluate --use-run-config --config configs/train.yaml --checkpoint runs/<exp>/best.pt
```

Without it, a config that describes another architecture or feature set than the checkpoint fails when the weights
are loaded.

### 11.3 Outputs

| File in `runs/<exp>/eval/` | Content |
|---|---|
| `metrics.json` | `total`, `profile_overall`, `profile_per_bin` (per height bin), `total_per_lai_range`, `total_per_stand` (with a linear fit of prediction on truth), `n_test_files`, `n_test_samples`; `column_cap` when the cap is on |
| `predictions_total.csv` | one row per test file: `stand_id`, `sample_id`, `n_points_raw`, `gt_total`, `pred_total`, `abs_err_total` |
| `predictions_profile.npz` | `gt`, `pred` (`[n, n_z]`), `stand_id`, `sample_id`; `top_bin` when the cap is on |
| `plots/` | figures selected by `eval.plots` (below) |

Each regression summary holds `mae`, `rmse`, `r2`, `bias`, `pearson_r`, `fit_slope`, `fit_intercept`, `fit_r2`,
`cal_slope`, `cal_intercept`, `mae_fit`, `rmse_fit` and `n`; their definitions are in `docs/DESIGN.md` §8. The test
list holds every footprint with its thinned and rotated copies (§7); the originals are the rows whose `sample_id`
has no `__thin-` or `__rot` suffix.

| Switch (`eval.plots`) | File |
|---|---|
| `pred_vs_true` | `pred_vs_true_total.png` |
| `residuals` | `residuals_total.png` |
| `profile_overlay` | `profile_overlay.png` |
| `error_vs_npoints` | `error_vs_npoints.png` |
| `error_per_stand` | `error_per_stand.png` |
| `per_stand_calibration` | `per_stand_calibration.png` (one scatter per stand with linear fit and 1:1 line) |
| `per_bin_r2_bar` | `per_bin_r2_bar.png` (R² and MAE per height bin) |
| `mae_per_lai_range` | `mae_per_lai_range.png` (MAE per total-LAI range; edges from `per_lai_range_bins`) |

Every switch defaults to `true`. The evaluation of a checkpoint on the real data is described in
§13; cross-run summaries in `docs/EXPERIMENTS.md`.

### 11.4 Probe set

A z-shift subset also holds `probe_files.json`: one shifted copy of every test footprint, listed under
`files.test` and part of no split. A config with `splits.output_file: probe_files.json` makes the evaluator score
it (checked against `subset.json` like the test list); give it another `eval.out_subdir` or `--out-dir`. The model
series score the probe set with `scripts/score_exp18.py probe-eval` (`docs/EXPERIMENTS.md`).

---

## 12. Diagnostics

### 12.1 Loss curves

```bash
ml-lidar-lai-plot-loss --run runs/<exp>
ml-lidar-lai-plot-loss --history runs/<exp>/history.json --out <folder>
```

Writes `loss_curves.png` into the run folder (or `--out`): the training loss with its profile and total terms, the
validation total and profile MAE with the validation total R² on a second axis, the learning-rate schedule (log
scale), and the wall time per epoch with its cumulative sum.

### 12.2 Sample renders

```bash
ml-lidar-lai-plot-samples --config <config> \
    --samples data/v2/samples/<stand>/<sample>.npz [...] \
    --out <folder>
```

Writes two 3-D figures per sample into `--out` (a folder outside every data root), both in the sample's own frame:
`<stand>__<sample>.png` with the returns and the leaf-area voxels of the context box, and
`<stand>__<sample>__mesh.png` with the leaf triangles of the mesh and the same voxels. Both draw the context box
(blue) and the prediction footprint (red). The config provides the mesh file names, the leaf identification and
`dataset.version` (voxels from `data/<v>/voxels_1m/`), and `mesh_root` unless the version's contract gives it.

| Flag | Default | Meaning |
|---|---|---|
| `--max-points` | `4096` | returns drawn |
| `--max-triangles` | `60000` | mesh triangles drawn per figure |
| `--no-mesh` | | skip the mesh figure (meshes not available) |

### 12.3 Single NPZ files

```bash
ml-lidar-lai-plot-npz --npz data/v2/samples/<stand>/<sample>.npz --out <file.png>
ml-lidar-lai-plot-npz --npz runs/<exp>/eval/predictions_profile.npz --samples-root data/v2/samples
```

The file type is detected from its keys. A sample file is drawn as a 3-D scatter with its context and footprint
boxes, its label profile and its metadata. A prediction file (`predictions_profile.npz`) is drawn as the predicted
against the true profile of one sample, by default the one with the largest MAE (`--sample-id` selects another);
with `--samples-root` the matching sample file is found under `<samples-root>/<stand>/` or a sibling `samples*`
folder, and its returns are drawn too. The PNG goes next to the input file, or to `--out`, which is required for an
input under a data root. `--max-points` (default 60000) limits the returns drawn.

## 13. ECOSENSE evaluation

The trained models are evaluated on the real ECOSENSE data (inputs and reference series: docs/DATA.md §9; reasons
and assumptions: docs/DESIGN.md §9). One configuration, `configs/ecosense.yaml`, drives four stages:

```bash
ml-lidar-lai-ecosense-make-samples --config configs/ecosense.yaml     # §13.2, once per sample geometry
ml-lidar-lai-ecosense-cut-ground   --config configs/ecosense.yaml     # §13.3
ml-lidar-lai-ecosense-plot-cubes   --config configs/ecosense.yaml     # §13.4, optional
ml-lidar-lai-ecosense-evaluate     --config configs/ecosense.yaml --checkpoint runs/<exp>/best.pt   # §13.5, per model
```

A copy that holds the cubes but not the samples completes them with `ml-lidar-lai-ecosense-restore` (§13.10).

### 13.1 Conventions

- Every stage takes `--config`, `--log-dir` and `--cpu-limit`; the log goes to
  `logs/<command>/<logging.log_file>` unless `--log-dir` is given. With `resume: true` the sample and cut stages
  skip outputs that already exist. Samples are written below `output_root` (`data/validation/ecosense/`),
  evaluation outputs below `runs/`.
- The samples are NPZ files with the schema of the synthetic samples (§5), so the training dataset class reads
  them unchanged; the label fields hold zeros. The sample geometry (`samples.context_size_xy` 6 m,
  `prediction_size_xy` 2 m, `prediction_size_z` 2 m, `stride_xy` 2 m, `max_height_m` 50 m, hence 25 height bins)
  must equal the geometry the model was trained with. The evaluation does not check this; the Random Forest path
  only warns when the number of height bins differs.
- Every sample stores both LAS return fields, `points_n_returns` (from `number_of_returns`) and
  `points_return_number` (from `return_number`). The training configuration of the model selects the channels it
  uses (`data.features.use_number_of_returns`, `data.features.use_return_number`); a sample that lacks a requested
  field raises a `RuntimeError` when it is loaded.
- A checkpoint applies the LAI cap of its run (`model.column_cap` in `config_resolved.yaml`), a Random Forest the
  cap stored in its `model.joblib`, with the same rule as on synthetic samples (docs/DESIGN.md §6.4); the height z
  is measured from the sample's own z origin. When the cap is on, `summary.json` records it under
  `provenance.column_cap`.

### 13.2 Samples

For every cube of `ecosense.litter_traps` and `ecosense.date_range` (null: every date found):

1. **Clip.** The central `ecosense.cube_extent_m` = 26 m square is kept and centered on the position. With a 6 m
   context window and a 2 m stride, the windows start at −13, −11, …, +7 m, so the 2 × 2 m prediction footprints
   are centered at −10, −8, …, +10 m and one footprint is centered on the position. The full 28 m extent would
   shift this lattice by 1 m. Each cube yields 11 × 11 = 121 windows.
2. **Vertical frame** (`samples.ground_reference: dtm`). Each sample gets its own origin: z = 0 is the lowest DTM
   elevation inside the sample's 6 × 6 m context window. Points below that origin or more than
   `samples.max_height_m` above it are dropped. Kept points are not re-referenced to the terrain directly beneath
   them, so the terrain shape inside a window is preserved. The DTM relief inside a context window has a median of
   0.88 m and a maximum of 2.73 m over the 2,616 windows of the evaluation buffers at the 24 positions; inside a
   10.9 m buffer it reaches 5.9 m (LT14). A single origin per cube would carry that relief into the heights.
   Source: `runs/summary/ecosense_terrain/all_traps/` (`scripts/make_table_trap_relief.py`). With
   `ground_reference: cube`, z = 0 is the lowest return of the cube.
3. **Filter.** Windows with fewer than `samples.min_points_per_sample` (100) points are skipped.

Outputs below `output_root`, in a folder named from the geometry and the vertical frame (`samples.output_subdir`
overrides the name):

| Path in `samples_ext26m_cont6m_pred2m_stride2m_height50m_dtmz/` | Content |
|---|---|
| `samples/<LT>_<YYYY-MM-DD>__c<ix>_<iy>.npz` | one sample; `ix`, `iy` are three-digit grid indices |
| `cubes/<LT>_<YYYY-MM-DD>.npz` | the clipped cube in the position-local frame (z above the lowest DTM elevation of the cube); read only by the plot stage |
| `samples_index.{parquet,csv}`, `cubes_index.{parquet,csv}` | manifests |
| `failures.json` | written only when a cube fails |

The complete set holds 912 cubes and 110,352 samples (912 × 121). Besides the keys of a synthetic sample, each NPZ
carries `lt`, `date`, `ix`, `iy`, `lt_easting`, `lt_northing`, `cube_min_z_world`, `sample_ground_z_world` (the
world elevation of the sample's z = 0), `ground_reference` and `ground_cut_m`. `stand_id` is `<LT>_<YYYY-MM-DD>`.
The window origins (`context_origin_world`, `prediction_origin_world`) are given in the position-local frame; world
coordinates are the local coordinates plus (`lt_easting`, `lt_northing`, `sample_ground_z_world`). The stage runs in
a process pool (`samples.num_workers`) and loads the DTM once per worker.

### 13.3 Ground cut

The configured cut is a stepped floor that follows the terrain. Each sample's context window is divided into square
cells of `ground_cut.cut_floor_xy_resolution_m` (1 m); in each cell, points lower than the highest DTM elevation of
the cell plus `ground_cut.cut_floor_m` (1 m) are dropped. Taking the cell maximum removes all terrain inside the cell
and cuts at most the cell's own relief too deep on its downhill side. The 1 m floor equals the synthetic ground
filter (§3). This mode requires samples built with `ground_reference: dtm`, and `context_size_xy` must be an integer
multiple of the cell size.

| `dtm.enabled` | `cut_floor_xy_resolution_m` | Rule | Folder suffix |
|---|---|---|---|
| true | set | stepped floor per cell, as above (configured) | `_gridcut1m_res1m` |
| true | null | keep points with z_world − DTM(x, y) ≥ `cut_floor_m`, per point | `_dtmcut1m` |
| false | ignored | keep points at least `cut_floor_m` above the lowest point of the cube | `_cut<N>m` |

The output is a sibling folder, `samples_ext26m_cont6m_pred2m_stride2m_height50m_dtmz_gridcut1m_res1m/`, with
`samples/`, `cubes/` and copies of the two index CSVs. The copied `samples_index.csv` describes the uncut samples:
its `n_points` column counts the points before the cut, while each cut NPZ stores its own count. Every cut NPZ
records `ground_cut_m` and `ground_cut_mode`. The cube files have no context window and are cut with the per-point
rule. The stage runs in a process pool (`ground_cut.num_workers`).

The DTM is read with rasterio when it is installed, otherwise with Pillow and the GeoTIFF georeferencing tags
(north-up, single-band rasters only), and sampled by nearest neighbor. `dtm.nodata` decides what happens where the
DTM has no value (`error` aborts, `drop` removes the points, `keep` keeps them); `dtm.max_nodata_frac` limits the
share of points without a DTM value in one file for the per-point rule. The DTM has valid elevations in every context
window of the 24 positions, and the configured `error` policy turns a gap into an error.

### 13.4 Diagnostics

`ml-lidar-lai-ecosense-plot-cubes` draws one four-panel figure per cube (top view, two side views, vertical
point-density histogram) to `<sample folder>/plots_cubes/<LT>_<YYYY-MM-DD>.png`. `plot_cubes.source` selects the cut
(`cut`) or uncut (`raw`) cubes; `plot_cubes.litter_traps` (null: `ecosense.litter_traps`) and `plot_cubes.dates`
(`YYYY-MM-DD`, null: all) filter them; `skip_existing: true` keeps figures that already exist.

```bash
python scripts/check_ecosense_dtm_ground_cut.py --config configs/ecosense.yaml --out-dir <dir>
```

checks the per-point DTM rule on the uncut cubes of `eval.litter_traps`: per position and date it counts the residual
ground (points less than `--ground-band`, 0.5 m, above the DTM that survive the cut) and the over-cut (points at or
above the cut floor that are removed), compares both with a flat cut at `--flat-floor` (4 m), and draws side views
with the DTM and both cut surfaces for `--profile-cubes`. Without `--out-dir` it writes to
`<output_root>/dtm_ground_cut_check/`.

### 13.5 Evaluating a checkpoint

```bash
ml-lidar-lai-ecosense-evaluate --config configs/ecosense.yaml \
    --checkpoint runs/<exp>/best.pt [--device cuda:0] [--buffer-radius R]
```

1. **Samples.** The cut samples (`eval.source: cut`) of `eval.litter_traps` on every date inside `eval.date_range`
   or `eval.longterm_dhp.date_range` (both 2024-04-30 to 2026-06-23).
2. **Crown buffer.** Per cube, every footprint whose 2 × 2 m square touches the disk of radius
   `eval.buffer_radius_m` (10.9 m) around the position is selected: 109 footprints. The radius corresponds to a 20°
   view zenith angle at a canopy height of about 30 m (30 m × tan 20° = 10.9 m), the angle used for the litter-trap
   and hemispherical-photo comparison of Lotz et al. (2026). `--buffer-radius` overrides the configured radius. The
   run stops when a required footprint has no sample or lies outside the footprint grid of the cube, so no position
   is scored on an incomplete buffer.
3. **Inference.** The model is rebuilt from the `config_resolved.yaml` next to the checkpoint. The `eval` block of
   the ECOSENSE configuration overrides the run's `eval` keys (`batch_size` 32, `num_workers` 24,
   `point_sampling: random`); every sample is subsampled to the run's `data.n_points_per_sample`. The
   `hardware.devices` list of the ECOSENSE configuration replaces the run's (its first entry is used); `--device`
   takes precedence over both.
4. **Aggregation.** The LAI of a position and date (`model_LAI`) is the arithmetic mean of the total LAI of the 109
   footprints; `model_LAI_std` is their standard deviation, which describes canopy heterogeneity inside the buffer
   and is not an uncertainty of the mean. The profile is averaged the same way; no field reference for the profile
   exists.
5. **Scoring.** The aggregated predictions are paired with the reference series (docs/DATA.md §9.4) and scored with
   the metrics and the calibration of docs/DESIGN.md §8.1 and §8.2, over the pairs where prediction and reference are
   both finite.

The outputs go to
`runs/<exp>/ecosense_validation_ext26m_cont6m_pred2m_stride2m_srccut_dtmz_gridcut1m_res1m/` (`eval.out_subdir`
overrides the name):

| File | Content |
|---|---|
| `ecosense_config_resolved.yaml` | the ECOSENSE configuration used |
| `predictions_per_sample.csv` | one row per footprint |
| `predictions_per_lt_date.csv` | `model_LAI`, `model_LAI_std`, `n_samples` per position and date inside `eval.date_range` |
| `predictions_profile.npz` | mean profile per position and date |
| `predictions_vs_groundtruth.csv`, `predictions_vs_groundtruth_outer.csv` | predictions paired with LT-LAI and DHP-LAI; the outer table also keeps campaigns without a flight |
| `harmonized_dhp_preprocessed.csv` | HDHP series per position and campaign: `HDHP_raw`, `period`, `woody_min`, `HDHP_sub`, `HDHPLAI` |
| `predictions_vs_harmonized_dhp_uncalibrated.csv` | predictions paired with HDHP-LAI (`HDHP_sub`) |
| `predictions_vs_harmonized_dhp.csv` | predictions paired with the slope-calibrated series `HDHPLAI` |
| `summary.json` | `model_vs_LTLAI`, `model_vs_DHPLAI`, `DHPLAI_vs_LTLAI` and `per_lt`; `longterm_dhp`; `provenance`, `aggregation`, `ground_truth_options` |
| `plots/` | `temporal_per_lt.png`, `temporal_combined.png`, `scatter_calibration.png`, `residuals.png`, `profile_per_lt.png`, `buffer_spread_per_lt.png` (spread of the footprint LAI inside the buffer), `temporal_longterm_uncalibrated_per_lt.png`, `scatter_longterm_uncalibrated.png`, `scatter_longterm_uncalibrated_by_year.png` |

At the 15 deciduous positions a model is scored on 60 pairs against LT-LAI and DHP-LAI (4 flights inside the
short-term campaigns) and on 375 pairs against HDHP-LAI (25 flights inside the HDHP campaigns), for example in
`runs/v2_foliage_max75_zshift_exp21d_feature_mlp/ecosense_validation_ext26m_cont6m_pred2m_stride2m_srccut_dtmz_gridcut1m_res1m/summary.json`.
Flights outside the campaign span of a position are predicted and plotted but not scored.

`scripts/run_ecosense_evaluations.py` runs this command for a list of runs and Random Forests (docs/EXPERIMENTS.md
§6), and `RUN_ECOSENSE=1 bash scripts/run_pipeline.sh` appends the four stages to the synthetic pipeline (§1.5).

### 13.6 Random Forest

```bash
ml-lidar-lai-ecosense-evaluate --config configs/ecosense.yaml \
    --baseline random_forest --baselines-config <baselines config>
```

The forest fitted on the synthetic training split by `ml-lidar-lai-baselines` (§10) is loaded from
`runs/<experiment.name>/random_forest/model.joblib`, where `experiment.name` comes from the baselines configuration
that `--baselines-config` names. The option has no default and is required with `--baseline random_forest` (the
configurations of the model series are under `configs/generated/`, for example
`configs/generated/exp21/v2_foliage_max75_zshift_exp21b_baselines.yaml`). The forest is not refitted, so the
ECOSENSE scores describe the same model as its synthetic test scores. It predicts on the same cut samples and crown
buffer as a checkpoint (§13.5), with the hand-crafted features computed from all points of each sample
(docs/DESIGN.md §7.1). The LAI cap is the one stored with the forest; a `baselines.random_forest.column_cap` block in
the given baselines configuration has to agree with it, otherwise the run stops. `hardware.cpu_limit` of the
baselines configuration, or `--cpu-limit`, sets the number of threads. The outputs have the layout of §13.5 and go to
`runs/<experiment.name>/random_forest/ecosense_validation_ext26m_cont6m_pred2m_stride2m_srccut_dtmz_gridcut1m_res1m/`.

`--baseline beer_lambert` runs the footprint-level inversion of docs/DESIGN.md §7.3 on the uncut samples.

### 13.7 Gap-fraction baseline

```bash
python scripts/run_plot_gap_baseline.py --workers 8 --score
python scripts/run_plot_gap_baseline.py --plots-only [<bundle dir>]
```

The label-free plot-scale inversion of docs/DESIGN.md §7.2, one LAI per position and date. The constants are
configured in `baselines.plot_gap` of `configs/ecosense.yaml`; `--omega`, `--alpha`, `--G` and `--plot-radius`
override them for sensitivity runs. By default the script processes `eval.litter_traps`; `--all-traps` processes
every position found under `--cubes-root` (default `ecosense.cubes_root`), and `--limit N` only the first N plots.
The bundle goes to `runs/ecosense_baselines/plot_gap/ecosense_plotgap_r10.9m_G0.5_om0.85_al0.35/` (from
`baselines.output_dir`, `baselines.experiment_name` and the constants; `--out-name` overrides the last part). It
holds `predictions_per_sample.csv` (one row per plot, with gap fraction, θ, k, PAI_eff, PAI, terrain relief and
slope), `predictions_per_lt_date.csv` and `summary.json` with the parameters and terrain diagnostics. With `--score`
the references are paired exactly as in §13.5 and the bundle gains the paired CSVs, the long-term files, the metrics
in `summary.json` and the figures of §13.5 without `profile_per_lt.png` and `buffer_spread_per_lt.png`.
`--plots-only` re-scores and redraws an existing bundle from its `predictions_per_lt_date.csv` without reading the
cubes. `scripts/make_table_missed_gap.py` quantifies the effect of the missed-gap correction that the baseline
does not apply.

### 13.8 Scoring all 24 positions

The bundles of §13.5 to §13.7 cover the 15 deciduous positions. The 9 mixed/coniferous positions are predicted by
`scripts/run_ecosense_mixed_conifer_inference.py` (same samples, buffer and aggregation) and scored with the
references of docs/DATA.md §9.5 by `scripts/make_table_trap_groups.py`, over all 24 positions and per group
(deciduous, mixed/coniferous), with the calibration fitted per group. These and the other ECOSENSE scoring scripts are
listed in docs/EXPERIMENTS.md §6.

### 13.9 Configuration keys

| Key | Value in `configs/ecosense.yaml` | Meaning |
|---|---|---|
| `output_root` | `data/validation/ecosense` | root of the sample folders |
| `ecosense.cubes_root`, `cube_filename_template` | docs/DATA.md §9.3 | LAZ cubes |
| `ecosense.coordinates_csv`, `coordinates_csv_crs`, `coordinates_csv_{name,lon,lat}_col`, `cubes_crs` | docs/DATA.md §9.3 | position coordinates and their reprojection |
| `ecosense.cube_extent_m` | 26.0 | usable extent of a cube (§13.2) |
| `ecosense.max_height_m` | 50 | informational, not read; the sample height is `samples.max_height_m` |
| `ecosense.litter_traps` | 24 positions | positions to extract |
| `ecosense.date_range` | null, null | dates to extract (inclusive) |
| `ecosense.store_number_of_returns`, `store_return_number` | true | store the LAS return fields |
| `samples.context_size_xy`, `prediction_size_xy`, `prediction_size_z`, `stride_xy`, `max_height_m` | 6, 2, 2, 2, 50 | sample geometry (§13.1) |
| `samples.min_points_per_sample` | 100 | skip sparser windows |
| `samples.ground_reference` | `dtm` | vertical frame (§13.2): `dtm` or `cube` |
| `samples.output_subdir` | null | sample folder name (null: from the geometry) |
| `samples.resume`, `samples.num_workers` | true, `auto` | resume and process pool |
| `dtm.enabled`, `path`, `crs` | true, docs/DATA.md §9.3, null | terrain model |
| `dtm.nodata`, `max_nodata_frac` | `error`, 0.01 | handling of DTM gaps (§13.3) |
| `ground_cut.cut_floor_m` | 1.0 | cut height above the terrain (§13.3) |
| `ground_cut.cut_floor_xy_resolution_m` | 1.0 | cell size of the stepped floor (null: per-point rule) |
| `ground_cut.resume`, `num_workers` | true, `auto` | resume and process pool |
| `plot_cubes.source`, `output_subdir`, `max_points_plotted`, `litter_traps`, `dates`, `num_workers`, `skip_existing` | `cut`, `plots_cubes`, 50000, null, null, `auto`, true | cube figures (§13.4) |
| `eval.source` | `cut` | sample folder evaluated (`cut` or `raw`) |
| `eval.ground_truth_csv` | docs/DATA.md §9.3 | LT-LAI and DHP-LAI |
| `eval.out_subdir` | null | output folder name (null: from the geometry and the cut) |
| `eval.exclude_dates` | `HDHP: [2025-06-18]` | dates removed per series (docs/DATA.md §9.4) |
| `eval.buffer_radius_m` | 10.9 | crown-buffer radius (§13.5) |
| `eval.litter_traps` | 15 deciduous positions | positions evaluated |
| `eval.date_range` | 2024-04-30 to 2026-06-23 | flights evaluated, short-term track |
| `eval.ground_truth_interpolation` | true, false, null | docs/DATA.md §9.4 |
| `eval.dhp_offleaf_subtract` | true, 2024-12-16 | docs/DATA.md §9.4 |
| `eval.longterm_dhp.*` | docs/DATA.md §9.4 | HDHP-LAI track |
| `eval.batch_size`, `num_workers`, `point_sampling` | 32, 24, `random` | inference loader (`num_workers: auto` = min(CPUs, 40) − 2) |
| `baselines.output_dir`, `experiment_name` | `runs`, `ecosense_baselines` | root of the baseline bundles |
| `baselines.beer_lambert.*` | docs/DESIGN.md §7.3 | footprint-level inversion |
| `baselines.plot_gap.*` | §13.7 | gap-fraction baseline |
| `hardware.devices` | `[0]` | GPU for checkpoint inference (first entry, relative to `CUDA_VISIBLE_DEVICES`) |

### 13.10 Restoring the samples

```bash
ml-lidar-lai-ecosense-restore --config configs/ecosense.yaml                      # dry run: missing files, problems
ml-lidar-lai-ecosense-restore --config configs/ecosense.yaml --check-present 20   # read-only: 20 present files per folder
ml-lidar-lai-ecosense-restore --config configs/ecosense.yaml --apply --workers 8  # restore every missing file
ml-lidar-lai-ecosense-restore --config configs/ecosense.yaml --apply --folders cut   # the cut samples only
ml-lidar-lai-ecosense-restore --config configs/ecosense.yaml --record             # once, on complete folders
ml-lidar-lai-ecosense-restore --config configs/ecosense.yaml --record-content     # once, on complete folders
```

The command regenerates the files of the two sample folders (§13.2, §13.3) that the folder's `files.sha256`
lists and the folder lacks. Each folder carries four records, written once from the complete folder: `files.sha256`
(every file below `samples/` and `cubes/`: path, size, sha256, in the format of docs/DATA.md §4.1), `records.sha256`
(the other files of the folder: the indexes and `env.json`) and `env.json` (the versions of the environment that
wrote the files), by `--record`; and `content.jsonl.gz` (the content fingerprint of every payload file, docs/DATA.md
§6) by `--record-content`.

- **Recipe.** Cube by cube, with the stage functions themselves: the uncut files of the cube are written into a
  temporary folder (`--tmp-dir`, default the system's), and the cut files are cut from them with the configured
  cutters. A cut file whose uncut input is present is cut from that file without reading the cube. With
  `--folders cut` the uncut files exist only in the temporary folder, so a copy can hold the cut samples alone.
- **Inputs.** The cubes are found through `ecosense.cubes_root` and `ecosense.cube_filename_template`
  (`{lt}_cube.laz`; LAS cubes with the same points give the same samples). The position coordinates and the DTM come
  from the configuration (docs/DATA.md §9.3).
- **Check.** A file is published if its bytes have the listed size and sha256, or, when they differ (another
  platform), if its arrays match its fingerprint in `content.jsonl.gz`: the levels `bytes`, `content` and
  `equivalent` of docs/DATA.md §6; `--exact` accepts only `bytes`. The result counts the files per level. Anything
  else stops that cube, nothing is published under that name, and the exit code is 2. The command never overwrites, deletes or touches a
  present file and never writes a record; a re-run resumes. One restore runs at a time per `output_root`
  (`.ecosense-restore.lock`).
- **Refusals.** A missing cube file, a position missing from the coordinates, a missing DTM or a folder without
  `files.sha256` is reported in the dry run (exit code 3) and refuses `--apply` before anything is written.
- **Time and space.** One cube takes about 20 s per worker for each of the two folders; the 912 cubes fill
  311 GB (uncut) and 266 GB (cut).
