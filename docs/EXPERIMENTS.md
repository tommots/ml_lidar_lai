# Experiments

This document describes the model series of the study and the scripts around them: the generated run
configurations, the drivers that train and evaluate a series, the evaluation summaries under `runs/summary/`, and
the generators of the figures and tables. The pipeline stages these scripts call are documented in
docs/WORKFLOW.md (the ECOSENSE evaluation in docs/WORKFLOW.md §13), the synthetic and the real data in docs/DATA.md.

All scripts run from the repository root in the `dl_lidar_lai` environment; `$PY` in the commands below is its
Python interpreter. The drivers default to that interpreter and accept another one through `PY`.

## 1. Overview

A model series trains a fixed set of models on one synthetic subset with one configuration recipe. The series fall
into two generations, by the data version they are trained on (docs/DATA.md §1):

| Generation | Data version | Scans | Series |
|---|---|---|---|
| 1 | v1 | HELIOS++ default detector of the Zenmuse L2 model (4 ns pulse, 1 ns echo window) | exp14 to exp18, exp20 |
| 2 | v2 | the same stands and meshes, scanned with a 10 ns pulse and a 2.5 ns echo window | exp21, exp22, exp23 |

The manuscript reports generation 2: exp21 (all eight models), exp23 (exp21 without the LiDAR return channels) and
exp22 (exp21 trained on all stands). `scripts/make_paper_v2*.py` collect their results under
`runs/summary/exp21_23/` (§7, §8). The generation-1 runs supply the configurations the generation-2 series are
derived from, and the drivers score every generation-2 model next to its generation-1 counterpart (§5.1).

## 2. Names

### 2.1 Runs

A run is named by `experiment.name`, which is also its folder `runs/<run>/`. The name is
`<prefix>_<series><letter><suffix>`. The prefix names the training data:

| Prefix | Training subset |
|---|---|
| `new_allstands` | `v1/all_stands` |
| `new_deciduous` | `v1/deciduous` |
| `new_foliage_max75` | `v1/foliage_max75` |
| `new_foliage_max75_zshift` | `v1/foliage_max75_zshift` |
| `v2_foliage_max75_zshift` | `v2/foliage_max75_zshift` |
| `v2_allstands_zshift` | `v2/all_stands_zshift` |

The letter and the suffix name the model:

| Letter | Run-name suffix | Model |
|---|---|---|
| (none) | (none) | PointNet++ |
| `a` | `_pointnetsimple` | PointNet |
| `b` | `_baselines` | Random Forest |
| `c` | `_kpconv` | KPConv |
| `d` | `_feature_mlp` | Feature-MLP |
| `e` | `_pointnetpp_feature_mlp` | Fusion-A |
| `f` | `_pointnetpp_feature_mlp_optimized_fusion` | Fusion-B |
| `g` | `_pointnetpp_feature_mlp_optimized_fusion_2` | Fusion-C |

Runs without the return channels end in `_noreturns` (`v2_foliage_max75_zshift_exp23d_feature_mlp_noreturns`).
The PointNet++ runs on `v1/all_stands` carry the suffix `_pointnet2_return_number_number_of_returns`
(`new_allstands_exp14_pointnet2_return_number_number_of_returns`).

### 2.2 Model keys

The summaries, the method registry and the drivers name a model by its key, the series with the letter: `exp21` is
the PointNet++ of exp21, `exp21d` its Feature-MLP. `plot_gap` is the plot-scale gap-fraction baseline
(docs/DESIGN.md §7.2). The registry of compared methods is `Method` in `scripts/make_table_trap_groups.py`: each
entry has its key, run folder, kind (checkpoint, Random Forest, gap fraction), label and tier. Tiers 1 to 4 form
the generation-1 comparison (`METHODS`, the set that `make_table_trap_groups.py` and the scripts built on it score by
default); tier 5 holds exp18, exp20, exp21, exp22 and exp23 and is selected only on request (`--tiers 5`,
`--only <key>`). `scripts/make_paper_v2.py` replaces `METHODS` with the generation-2 registry for the manuscript
outputs (§8).

### 2.3 Run bundles

A deep-model run holds `best.pt`, `last.pt`, `history.json`, `config_resolved.yaml`, `run_manifest.json`, the
synthetic test evaluation `eval/` and one `ecosense_validation_*/` folder per evaluated ECOSENSE sample set. A
Random-Forest run holds the same under `random_forest/`, with `model.joblib` and `fit_summary.json` in place of the
checkpoints. `config_resolved.yaml` is the record of what a run was trained with (docs/WORKFLOW.md §8, §11). In the
run manifests of the deep models of the series, `training.sampling` holds the configured block
(`kind: inverse_freq`); the sampler that ran is described in docs/DESIGN.md §5.

## 3. Model series

| Series | Training subset | Models | Recipe | Configurations | Run bundles |
|---|---|---|---|---|---|
| exp14, exp15, exp16 | `v1/all_stands`, `v1/deciduous`, `v1/foliage_max75` | exp14, exp15: PointNet++, Random Forest, Feature-MLP; exp16: all eight | loader-side augmentation off | `exp14_17/` | all |
| exp17 | `v1/foliage_max75` | PointNet++, Random Forest, Feature-MLP | exp16 without the return channels | `exp14_17/` | all |
| exp18 | `v1/foliage_max75_zshift` | PointNet++, Random Forest, Feature-MLP | exp16 on the z-shift subset, with the LAI cap | `exp18/` | all |
| exp20 | `v1/foliage_max75_zshift` | PointNet++, Random Forest, Feature-MLP | exp17 on the z-shift subset, with the LAI cap | `exp20/` | PointNet++, Feature-MLP |
| exp21 | `v2/foliage_max75_zshift` | all eight | exp16 on the v2 z-shift subset, with the LAI cap | `exp21/` | all |
| exp23 | `v2/foliage_max75_zshift` | PointNet++, Random Forest, Feature-MLP | exp17 on the v2 z-shift subset, with the LAI cap | `exp23/` | all |
| exp22 | `v2/all_stands_zshift` | PointNet++, Random Forest, Feature-MLP | exp14 on the v2 all-stands z-shift subset, with the LAI cap | `exp22/` | all |

"All eight" are PointNet++, PointNet, KPConv, Random Forest, Feature-MLP and Fusion-A, -B, -C. The configuration
folders are under `configs/generated/`. The terms of the recipe column:

- **On-the-fly augmentation**: `data.on_the_fly` with `random_yaw: true`, `random_thinning.enabled: true` and
  `random_jitter.enabled: true`. Every series from exp14 on sets all three off; the offline rotated and thinned
  copies of the samples (docs/WORKFLOW.md §6.2, §6.3) are part of every training subset.
- **Without the return channels**: `data.features.use_number_of_returns`, `data.features.use_return_number` and
  `data.features.handcrafted_use_n_returns` are false; the Random Forest sets `baselines.random_forest.use_n_returns`
  to false.
- **z-shift subset**: the parent subset plus label-consistent z-shifted copies of the footprints of its tallest
  training and validation stands; its test list is the parent's (docs/WORKFLOW.md §6.1, docs/DATA.md §3).
- **LAI cap**: `model.column_cap: {enabled: true, min_returns: 3}`, for the Random Forest
  `baselines.random_forest.column_cap` (docs/DESIGN.md §6.4).

The three fusion models are PointNet++ with `model.fuse_handcrafted: true`. Fusion-A concatenates the encoded
hand-crafted features with the point feature. Fusion-B and Fusion-C also project the point feature to 128 channels,
normalize both branches, drop the point branch during training and add an auxiliary head on the hand-crafted branch
(`fuse_point_proj`, `fuse_normalize`, `fuse_point_dropout`, `fuse_aux_head`, `fuse_aux_weight`); they differ in the
dropout probability and the auxiliary loss weight.

The scripts that compare series call the series a configuration is derived from its **sibling** and a second
comparison series its **peer**: for exp21 and exp23 the same models on the v1 z-shift subset, for exp20 the same
models with the return channels.

| Series | Sibling | Peer |
|---|---|---|
| exp18 | exp16 | |
| exp20 | exp17 | exp18 |
| exp21 | exp16 | exp18 |
| exp23 | exp17 | exp20 |
| exp22 | exp14 | |

## 4. Configuration generators

The configurations of exp18 to exp23 in `configs/generated/` are written by `scripts/make_exp18_configs.py`. It
copies the archived `config_resolved.yaml` of a source run, changes the keys of its recipe and checks the result;
the Random-Forest configurations start from the generated Random-Forest configuration of the source series. The
folder `exp14_17/` holds the configurations of exp14 to exp17; no generator in `scripts/` writes it. `--list` prints the plan
without writing; `make_exp18_configs.py --list` also prints the difference of every configuration from its source,
and the generator stops if a key outside its recipe differs.

| Script | Output folders | Source runs |
|---|---|---|
| `scripts/make_exp18_configs.py` | `exp18/`, `exp20/` (`--series v1`), `exp21/`, `exp23/`, `exp22/` (`--series v2`) | the exp16, exp17 and exp14 runs; the Random-Forest configurations in `exp14_17/` |

Without their source runs, the first two generators run only with `--list`. Options of
`scripts/make_exp18_configs.py`:

| Option | Effect |
|---|---|
| `--series v1\|v2` | the data version (default `v1`) |
| `--dataset foliage_max75\|all_stands` | the parent subset of the z-shift subset (default `foliage_max75`) |
| `--returns on\|off` | `off`: the sources without the return channels (exp20, exp23) |
| `--models ARCH ...` | `pointnetpp`, `pointnet`, `rf`, `kpconv`, `feature_mlp`, `fusion_a`, `fusion_b`, `fusion_c` (default `pointnetpp rf feature_mlp`) |
| `--subset S` | another z-shift subset of the version; its runs are named `<version>_<S>_<key><suffix>` |
| `--out-dir DIR` | default `configs/generated/<series>/` |
| `--data-root DIR` | written to `dataset.root` (default: none, the data root of docs/DATA.md §8) |
| `--eval-gpu N` | written to `hardware.devices` |
| `--keys` | print one line per planned run for the drivers; writes nothing |
| `--name-prefix`, `--epochs`, `--rf-trees`, `--runs-dir` | overrides of the smoke runs |

`--series v1 --dataset all_stands` names a series exp19 on a subset `v1/all_stands_zshift`; neither the subset nor
configurations or runs of exp19 exist. configs/generated/README.md describes the folder.

## 5. Drivers

The drivers run every step of a series: training, the synthetic test evaluation, the ECOSENSE inference, the
scores and the diagnostics. `scripts/train_exp21.sh` writes the configurations of the
selected keys at every start, skips finished work, logs every step and holds a lock so that one driver runs at a time.
A finished training (`run_manifest.json` complete), a scored Random Forest, an evaluation (`eval/metrics.json`) and
the ECOSENSE outputs of a run are skipped; `FORCE=1` redoes them and passes `--overwrite` to the CLIs. An
interrupted deep training resumes from its `last.pt` (docs/WORKFLOW.md §8.4); the driver first copies its
`history.json` to `history.before_resume_<utc>.json`. Ctrl-C or `kill <driver pid>` sends SIGTERM to the process
group of the running step; the same command resumes.

### 5.1 Generation 2: `scripts/train_v2.sh` and `scripts/train_exp21.sh`

`scripts/train_exp21.sh` is the driver of one generation-2 series. One start takes the keys of either exp21 and
exp23 (on `v2/foliage_max75_zshift`) or exp22 (on `v2/all_stands_zshift`). Without `ONLY` it runs exp21d, exp21
and exp21b; every other key runs only when `ONLY` names it.

```bash
bash scripts/train_exp21.sh --dry-run                       # plan, configuration diffs, global-batch check
bash scripts/train_exp21.sh                                 # exp21d, exp21, exp21b
ONLY="exp21a exp21c exp21e exp21f exp21g" bash scripts/train_exp21.sh
ONLY="exp23d exp23 exp23b" bash scripts/train_exp21.sh
ONLY="exp22d exp22 exp22b" bash scripts/train_exp21.sh
bash scripts/status_exp21.sh --watch                        # read-only status of the running driver
```

The training subset must be built and packed (`dl-lidar-lai-subset verify` passes, docs/DATA.md §5, §7); the train
and eval stages stop with a message otherwise. The stages run in this order (`STAGES`, default
`train eval ecosense score diag`):

| Stage | Steps | Outputs |
|---|---|---|
| `train` | the deep models with DDP under `torchrun` on `TRAIN_GPUS`, then the Random Forests on the CPU (`dl-lidar-lai-baselines` fits and scores the synthetic test split) | `runs/<run>/` |
| `eval` | the deep models on the synthetic test split; every model, its sibling and its peer on the probe set of the subset (z-shifted copies of the test footprints, `scripts/score_exp18.py probe-eval`); the synthetic and probe summary (`score_exp18.py --parts synthetic probe`) | `runs/<run>/eval/`, `runs/zshift_probe_v2/<key>/` (exp22: `runs/zshift_probe_v2_all/`), `runs/summary/<series>/` |
| `ecosense` | the three runners of §6: the positions of `eval.litter_traps`, the other positions, the per-sample profiles at all positions | `runs/<run>/ecosense_validation_*/`, `runs/ecosense_mixed_conifer_traps/<key>/`, `runs/ecosense_profiles/<key>/` |
| `score` | `scripts/score_exp18.py --series <series>` | `runs/summary/exp21/` or `runs/summary/exp22/` |
| `diag` | `scripts/analyze_vertical_profiles.py --series <series>` | `runs/summary/<series>/vertical/` |

Environment variables of `scripts/train_exp21.sh`:

| Variable | Default | Effect |
|---|---|---|
| `ONLY`, `SKIP` | | keys or run names to run or to leave out |
| `STAGES` | `train eval ecosense score diag` | the stages to run |
| `TRAIN_GPUS` | `1,2` | physical GPUs of the training |
| `EVAL_GPU` | `2` | physical GPU of the evaluation and inference |
| `ALLOW_WORLD_MISMATCH` | `0` | `1`: train although the number of GPUs differs from the source run, which changes the global batch; on one GPU the generated configurations' `train.sampling.kind: inverse_freq` also turns on the weighted sampler (docs/DESIGN.md §5) |
| `DATA_SUBSET` | `foliage_max75_zshift` (exp22: `all_stands_zshift`) | another z-shift subset of v2; it trains new runs (§4) and runs only the stages `train` and `eval` |
| `EVAL_OUT` | | an absolute folder: re-evaluate the synthetic test split there, never in `runs/` (`STAGES=eval` only) |
| `FORCE` | `0` | redo finished steps |
| `WAIT` | `0` | `1`: wait for the lock of a running driver instead of stopping |
| `STOP_ON_ERROR` | `0` | `1`: stop at the first failure |
| `QUIET` | `0` | `1`: write the step output to the step logs only, not to the console |
| `ECOSENSE_CONFIG` | `configs/ecosense.yaml` | the benchmark configuration |

`--smoke` rehearses the stages outside `runs/` and `data/`, with one epoch and ten trees by default
(`SMOKE_ROOT`, `SMOKE_EPOCHS`, `SMOKE_RF_TREES`), on the scratch data root `SMOKE_DATA_ROOT` that
`bash scripts/build_v2_datasets.sh --smoke` prepares. The logs are in `runs/_logs/exp21/`:
`train_exp21_<time>.log` (linked as `train_exp21_latest.log`), one log per step, `_summary.log` and `cli/` with the
logs of the CLIs.

`scripts/train_v2.sh` puts every key of the three series in one queue: first all trainings, deep models first, then
all evaluations on one GPU. Each step is a call of `scripts/train_exp21.sh`, so finished work is skipped in the same
way. Without `ONLY` it runs every key in the order exp23d, exp23, exp23b, exp22d, exp22, exp22b, exp21d, exp21,
exp21b, exp21a, exp21c, exp21e, exp21f, exp21g.

```bash
bash scripts/train_v2.sh --dry-run                    # the plan of every series
bash scripts/train_v2.sh                              # everything that is missing
ONLY="exp23 exp22" bash scripts/train_v2.sh           # train both, then evaluate both
PHASES=eval ONLY=exp23 bash scripts/train_v2.sh       # evaluate a trained model
```

Its variables are `ONLY`, `SKIP`, `PHASES` (default `train eval`), `TRAIN_GPUS` (default `2,3`), `EVAL_GPU`
(default `2`), `EVAL_STAGES` (default `eval ecosense score diag`), `FORCE` (requires `ONLY`), `WAIT`,
`STOP_ON_ERROR` and `VERBOSE`; it passes `QUIET`, `ALLOW_WORLD_MISMATCH`, `ECOSENSE_CONFIG` and `PY` to the
driver. Its log is `runs/_logs/exp21/train_v2_<time>.log` (linked as `train_v2_latest.log`).
`scripts/status_exp21.sh` also shows this queue.

### 5.2 Single runs

A single run outside a series is trained and evaluated with the stage CLIs (docs/WORKFLOW.md §8 to §11) or with
`scripts/run_pipeline.sh` (docs/WORKFLOW.md §1.5).

## 6. ECOSENSE inference and scoring

The ECOSENSE data (docs/DATA.md §9) have 24 reference positions; `eval.litter_traps` in
`configs/ecosense.yaml` lists the 15 deciduous ones, `ecosense.litter_traps` all 24. The drivers of §5 call the
first three scripts below; the others serve the scoring and the analyses.

| Script | Purpose | Output |
|---|---|---|
| `scripts/run_ecosense_evaluations.py` | Runs `dl-lidar-lai-ecosense-evaluate` for the checkpoints of `--runs`, the Random Forests of the baselines configurations of `--rf-configs` (default none) and the Beer-Lambert baseline (docs/WORKFLOW.md §13.6) on the positions of `eval.litter_traps`, one subprocess per job on one GPU (`--gpu`). `--runs` is required and may be given without names; a call without it stops with a usage error. Runs that do not exist and baselines configurations that cannot be loaded are reported as MISSING, evaluations with a `summary.json` as DONE (`--force` redoes them); `--skip-beer-lambert` leaves out the Beer-Lambert job, `--dry-run` lists the jobs. | `runs/<run>/ecosense_validation_*/`, `runs/<experiment.name>/random_forest/ecosense_validation_*/`, `runs/ecosense_baselines/beer_lambert/` |
| `scripts/run_ecosense_mixed_conifer_inference.py` | Predicts the methods of the registry (`--tiers`, default 1 to 4; `--only`) at the positions not in `eval.litter_traps`, on all flight dates, and stores the predictions (`--dry-run`). `scripts/run_ecosense_mixed_conifer_inference.sh` starts it detached. | `runs/ecosense_mixed_conifer_traps/<key>/` |
| `scripts/run_ecosense_profile_inference.py` | Stores the per-sample vertical profiles of the learned models of the registry (`--tiers`, default 1 to 3) at all 24 positions and flight dates (`--gpus`, `--dry-run`). `scripts/run_ecosense_profile_inference.sh` starts it detached. | `runs/ecosense_profiles/<key>/` |
| `scripts/run_plot_gap_baseline.py` | The plot-scale gap-fraction baseline: one LAI per position and date from the cubes. | `runs/ecosense_baselines/plot_gap/<name>/` |
| `scripts/make_table_trap_groups.py` | Scores every method of the registry against HDHP-LAI, DHP-LAI and LT-LAI over all positions and per group (deciduous, mixed/coniferous), uncalibrated and calibrated; `--pld-dir` scores other per-position predictions. | `runs/summary/exp14_17/trap_groups/` (`--out`) |
| `scripts/write_ecosense_group_bundles.py` | Adds one complete evaluation per group of positions (`deciduous/`, `mixed_coniferous/`, `all/`) to each ECOSENSE bundle. | inside the bundles |
| `scripts/make_ecosense_cone_predictions.py` | One prediction per position and date inside the 20° view cone of the hemispherical photographs instead of the 10.9 m canopy cylinder, from the per-sample profiles. | `<root>/cone_predictions/` (`--out`) |
| `scripts/run_ecosense_cone_experiment.sh` | The view-cone evaluation of the generation-1 registry in five stages: profiles, cone predictions, scores, figures, comparison. | `runs/summary/exp14_17/trap_groups_cone/` (`--root`) |
| `scripts/check_ecosense_dtm_ground_cut.py` | Checks the ground cut against the DTM: residual ground and removed understory per position and date. | `--out-dir` |

## 7. Evaluation summaries

`runs/summary/` holds the cross-run summaries.

| Folder | Contents | Written by |
|---|---|---|
| `exp21_23/` | the results of exp21, exp22 and exp23 reported in the manuscript (table below) | `scripts/make_paper_v2*.py` and the generators of §9 |
| `exp21/`, `exp22/` | each model of the series next to its sibling, its peer and the gap fraction: HDHP-LAI over all positions and per group (`ecosense_hdhp.csv`, differences in `ecosense_hdhp_delta.csv`), DHP-LAI and LT-LAI (`appendix_ecosense_*.csv`), synthetic test and probe set, `verification.json`; vertical diagnostics in `vertical/` | `scripts/score_exp18.py`, `scripts/analyze_vertical_profiles.py` (stages `score`, `diag`) |
| `exp18/` | the same for exp18 and exp20 | the same scripts with their default series `exp18` |
| `exp14_17/` | the summaries of exp14 to exp17: `new_foliage_max75*/`, `trap_groups/`, `trap_groups_cone/`, `return_channels/`, `training_set_selection/`, `calibration_form/` | `scripts/summarize_results.py` and the generators of §6 and §9 with their defaults |
| `vls/`, `point_density/`, `compute/` | checks of the virtual laser scanning, point densities, computing environment | `make_table_vls_checks.py`, `plot_point_density.py`, `make_table_compute.py` |
| `ecosense_site/`, `ecosense_acquisition/`, `ecosense_terrain/` | ECOSENSE site figure, acquisition statistics, terrain relief | `plot_ecosense_site.py`, `make_table_ecosense_acquisition.py`, `make_table_trap_relief.py` |
| `grove_meshes/`, `mesh_simplification/`, `mesh_to_point_cloud/`, `lai_colormap/` | figures of the synthetic data generation and the LAI color map | the generators of §9.1 |
| `new_foliage_max75_paper/` | workflow schematic, panel cache of the exp16 methods overview, thinning reach | `plot_methods_overview.py`, `make_table_thinning_reach.py` |

`verification.json` of `score_exp18.py` checks the sibling and gap-fraction rows against
`runs/summary/exp14_17/trap_groups/results_groups_long.csv`.

`runs/summary/exp21_23/`:

| Path | Contents | Written by |
|---|---|---|
| `v2_foliage_max75_zshift/`, `v2_allstands_zshift/` | synthetic and ECOSENSE metrics per model (`results_long.csv`, `results_wide.csv`) | `make_paper_v2.py summary` (`scripts/summarize_results.py`) |
| `trap_groups/` | ECOSENSE scores per group of positions (`all/`, `deciduous/`, `mixed_conifer/` with `pairs/`, `results_groups_long.csv`), all positions in the layout of `results_long.csv` (`paper_basis/`), references, predictions per position and date, gap-fraction factor and leaf-off tables, `verification.json` | `make_paper_v2.py trapgroups` |
| `trap_groups/paper/` | ECOSENSE transfer figures: bars, scatters, time series, transects, gap-fraction factor | `make_paper_v2_ecosense.py`, `make_paper_v2_transects.py`, `plot_gap_fraction_factor.py` |
| `trap_groups/paper_tables/` | synthetic and transfer result tables | `make_paper_v2_tables.py` |
| `trap_groups/paper_appendix/` | return-channel ablation, training-set selection, every method against HDHP-LAI per group, appendix text numbers | `make_paper_v2_appendix.py`, `make_table_hdhp_groups.py` |
| `trap_groups/missed_gap/` | missed-gap correction of the gap fraction | `make_paper_v2_appendix.py missedgap` |
| `trap_groups/paper_rmse_dates/`, `paper_scatter_grid_all/`, `paper_scatter_seasons/`, `paper_transects_<model>/`, `hdhp_series/`, `leafoff_relation/` | single figures and tables | the generators of §9 |
| `trap_groups_cone/` | view-cone evaluation | `make_paper_v2_cone.py` |
| `zshift_cap/` | height shift of the training subset and share of the label LAI above the LAI cap | `make_paper_v2.py zshiftcap` |
| `return_channels/` | return distributions, synthetic and real, at matched LAI | `make_paper_v2_appendix.py returndist` |
| `stands/` | leaf area of the stand sets (`dataset_subsets/`) and stand inventories | `make_paper_v2_appendix.py datasets`, `make_table_stands_by_simplification.py` |
| `v2_foliage_max75_zshift_paper/` | feature importance, architecture and vertical-attention schematics, model configuration table, methods overview; `synthetic_scatter/` | `make_paper_v2_docs.py`, `plot_synthetic_scatter.py` |
| `v2_foliage_max75_zshift_paper_nofusion_nopointnet/` | synthetic bar figure | `make_paper_v2_tables.py` |
| `methods_fig_cache/` | panel cache of the methods overview | `make_paper_v2_docs.py overview` |
| `main_text_rmse/`, `main_text_three/` | main-text figures with RMSE, and with the gap fraction, Feature-MLP and PointNet++ only; the numbers quoted in the text (`text_numbers.csv`) | `make_paper_v2_rmse.py`, `plot_main_text_three_methods.py` |
| `bar_plot_tables/` | main-text result tables | `make_table_bar_plots.py` |
| `discussion_checks/`, `high_lai_season/` | analyses of the Discussion | `make_table_discussion_checks.py`, `make_table_high_lai_positions.py`, `make_table_high_lai_saturation.py` |
| `two_decimals/` | log of the rounding of the manuscript tables | `make_table_two_decimals.py` |

The summary scripts:

| Script | Purpose |
|---|---|
| `scripts/summarize_results.py` | Collects the synthetic and ECOSENSE metrics of a list of models into `results_long.csv`, `results_wide.csv` and bar figures under `<outdir>/<dataset>/`. Pass `--dataset` (the run prefix), `--models` (keys) and `--outdir`; the defaults name runs that are not in `runs/`. `--eco-glob` selects the ECOSENSE sample set. |
| `scripts/score_exp18.py` | `score` and `probe-eval` of a tier-5 series (`--series exp18\|exp21\|exp22`), see the table above. |
| `scripts/analyze_vertical_profiles.py` | Vertical diagnostics of the ECOSENSE profiles: LAI above 28 m and 30 m, LAI against the return centroid, LAI above the cap, synthetic error by height band. |

## 8. Building the manuscript outputs

The wrappers `scripts/make_paper_v2*.py` build the generation-2 versions of the manuscript's results. Each imports the
generator of a float, rebinds its model keys to the generation-2 keys in the same role, its inputs and its outputs,
and calls its `main()`. The generators themselves keep their generation-1 defaults; the wrappers rebind every
generation-1 name and read only generation-2 runs, `runs/summary/exp21_23/` and the v2 data. Every subcommand takes
`--out-root DIR`, the summary tree to read from and write to (default `runs/summary/exp21_23/`).

| Wrapper | Subcommands or steps | Builds |
|---|---|---|
| `make_paper_v2.py` | `summary`, `trapgroups`, `zshiftcap` | the synthetic summaries, the ECOSENSE scores per group, the z-shift and cap statistics |
| `make_paper_v2_tables.py` | (none) | synthetic and transfer tables, the synthetic bar figure |
| `make_paper_v2_ecosense.py` | `transfer`, `scatter-groups`, `scatter-references`, `scatter-grid`, `timeseries`, `numbers` (default: all) | ECOSENSE transfer figures; `numbers` prints their values |
| `make_paper_v2_rmse.py` | `synthetic`, `transfer`, `scatter`, `numbers` (default: all) | main-text figures with RMSE, `text_numbers.csv` |
| `plot_main_text_three_methods.py` | `synthetic`, `transfer`, `numbers` (default: all) | main-text figures with three methods, `text_numbers.csv` |
| `make_paper_v2_appendix.py` | `returnchannels`, `subset`, `returndist`, `missedgap`, `numbers`, `datasets`, `all` | appendix floats and the numbers of the appendix text |
| `make_paper_v2_docs.py` | `featimp`, `arch`, `attention`, `modelconfigs`, `cpu` (the four), `overview` | model documentation floats and the methods overview |
| `make_paper_v2_cone.py` | `cone`, `score`, `compare`, `all` | view-cone evaluation |
| `make_paper_v2_transects.py` | `--stats-only` | transect figure of PointNet++ and the statistics of its paragraph |
| `make_paper_v2_transects_model.py` | `--model KEY`, `--stats-only`, `--cmap` | transect figure of another model (default `exp21d`) |

The outputs depend on each other in this order:

```bash
$PY scripts/make_paper_v2.py summary
$PY scripts/make_paper_v2.py trapgroups
$PY scripts/make_paper_v2.py zshiftcap
$PY scripts/make_paper_v2_tables.py
$PY scripts/make_paper_v2_ecosense.py
$PY scripts/make_paper_v2_rmse.py
$PY scripts/plot_main_text_three_methods.py
$PY scripts/make_paper_v2_appendix.py all
$PY scripts/make_paper_v2_docs.py cpu
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<gpu> \
    $PY scripts/make_paper_v2_docs.py overview --gpu-bus <pci bus id>
$PY scripts/make_paper_v2_cone.py all
$PY scripts/make_paper_v2_transects.py
$PY scripts/make_paper_v2_transects_model.py --model exp21d
```

`trapgroups` reads the ECOSENSE bundles, `runs/ecosense_mixed_conifer_traps/` and the gap-fraction bundles;
`make_paper_v2_cone.py` and the transect figures read `runs/ecosense_profiles/`. `overview` renders the stand mesh
with Blender in the growpy environment and the point clouds with VTK on the one visible GPU, whose PCI bus id
`--gpu-bus` checks; `overview --stage compose` redraws the figure from its cache without a GPU. `modelconfigs`
(and with it `cpu`) also checks the numbers of its table against `tables/model_configs.tex` of the manuscript sources
(`--manuscript DIR`, default `papers/manuscript`) and prints the result; without that file it prints a note, skips
the check and writes the same outputs. `missedgap` and `make_table_column_return_counts.py` read the ECOSENSE DTM
configured in `configs/ecosense.yaml`.

The generators that write into `runs/summary/exp21_23/` themselves run after the wrappers:

```bash
$PY scripts/make_table_column_return_counts.py           # cache of make_table_discussion_checks.py
$PY scripts/make_table_discussion_checks.py all
$PY scripts/make_table_high_lai_positions.py all
$PY scripts/make_table_high_lai_saturation.py all        # stage infer uses a GPU (--gpu, --gpu-bus)
$PY scripts/make_table_hdhp_groups.py
$PY scripts/make_table_bar_plots.py
$PY scripts/plot_scatter_grid_all_models.py
$PY scripts/plot_synthetic_scatter.py
$PY scripts/plot_ecosense_rmse_dates.py
$PY scripts/plot_hdhp_series.py
$PY scripts/plot_gap_fraction_factor.py --groups-dir runs/summary/exp21_23/trap_groups
$PY scripts/make_table_leafoff_offset_relation.py
$PY scripts/plot_return_statistics_by_lai.py
$PY scripts/make_table_two_decimals.py --manuscript <manuscript dir>
```

`make_table_high_lai_positions.py` and `plot_ecosense_rmse_dates.py` read the
season dates of `make_table_discussion_checks.py`; `make_table_high_lai_saturation.py` reads the synthetic counts
of `plot_point_density.py`; `plot_return_statistics_by_lai.py` reads `runs/summary/vls/` of
`make_table_vls_checks.py`; `make_table_bar_plots.py` reads the cone comparison of `make_paper_v2_cone.py`.
`make_table_two_decimals.py` runs last: it edits the LaTeX tables of a manuscript clone in place; `--dry-run`
checks and reports without writing.

Except for the methods overview, the generators of §9.1 do not depend on a trained model and run on their own.

## 9. Figure and table generators

The generators read the run bundles and the summaries of §7 and write under `runs/summary/`. A default that
names a generation-1 run or `runs/summary/exp14_17/` is the generation-1 version of the output; the wrappers of §8
build the generation-2 version. All paths below are relative to `runs/summary/`.

### 9.1 Synthetic data and study site

| Script | Produces | Default output |
|---|---|---|
| `plot_grove_meshes.py` | The Grove tree and stand meshes at three foliation levels, per species (`--stage grow\|render\|compose\|all`, `--gpu`) | `grove_meshes/` |
| `plot_mesh_simplification.py` | mesh simplification per plant part for six species at both settings, `facts.json` (`--stage protos\|grow\|detail\|render\|compose\|all`) | `mesh_simplification/` |
| `make_table_mesh_leaf_area.py` | leaf area kept by the simplification, per species and setting, from `facts.json` | `mesh_simplification/` |
| `plot_mesh_to_point_cloud.py` | stand mesh, its HELIOS++ point cloud and a crown column (`--stage protos\|detail\|render\|compose\|all`) | `mesh_to_point_cloud/` |
| `make_table_stands.py` | stand inventory and subset summary of v1 | `stands/` |
| `make_table_stands_by_simplification.py` | stand inventory with one row per composition and simplification setting (`--dataset`) | `stands/` |
| `make_table_dataset_subsets.py` | leaf area of the full stand set against the training set; stand LAI with and without the foliation cap | `stands/dataset_subsets/` |
| `make_table_thinning_reach.py` | share of samples per thinning level that fall below the fixed point count of a sample (`--dataset`, default `v1/foliage_max75`) | `<archived name>_paper/` (docs/DATA.md §8.4), here `new_foliage_max75_paper/` |
| `make_table_vls_checks.py` | scanner and flight settings, dead zone between consecutive returns of a pulse, returns per pulse by LAI, synthetic and real (`--settings-only`, `--recount`) | `vls/` |
| `plot_point_density.py` | point density of the synthetic and the ECOSENSE footprints | `point_density/` |
| `make_table_compute.py` | hardware, scan runs and training records of the study; runs only on the machine that ran them | `compute/` |
| `plot_ecosense_site.py` | the ECOSENSE site: location, LiDAR extent on the orthophoto, reference positions, field instruments | `ecosense_site/` |
| `make_table_ecosense_acquisition.py` | covered area and point density of one acquisition date (`--date-dir`) | `ecosense_acquisition/` |
| `make_table_trap_relief.py` | terrain relief of the DTM within the canopy cylinder of each position | `ecosense_terrain/` |
| `plot_lai_colormap.py` | the LAI voxel color map shared by the figures and the viewer (`--check` compares it with the viewer's) | `lai_colormap/` |
| `plot_methods_overview.py` | methods overview drawn from the data: stand mesh, acquisition, point cloud, voxel labels, models, predicted LAI (`--stage cache\|render\|compose\|both`) | `<dataset>_paper/` |
| `plot_methods_overview_groups.py` | the methods overview with the ECOSENSE counts of all 24 positions, composed from the cache | `exp14_17/trap_groups/paper/` |

`plot_methods_overview_panels.py` provides the stand, view and render functions that `make_paper_v2_docs.py overview`
binds into `plot_methods_overview.py`. The scripts ending in `_render.py`, `_growpy.py` and `_protos.py` are started
by the figure scripts above in the growpy environment (Blender as a Python module) and are not run by hand.

### 9.2 Results on synthetic stands

| Script | Produces | Default output |
|---|---|---|
| `plot_paper_figures.py` | synthetic and transfer R² and error figures by model group, tables of both; also the shared model order, labels and palette of the other generators | `<dataset>_paper/` |
| `plot_synthetic_bars.py` | synthetic bar figure of total LAI: R²(1:1), R²(fit), MAE, MAE_fit | `<dataset>_paper/` |
| `plot_synthetic_scatter.py` | predicted against label LAI on the synthetic test split for every trained model, total LAI and height bins | `exp21_23/v2_foliage_max75_zshift_paper/synthetic_scatter/` |
| `make_table_appendix_results.py` | synthetic table of total LAI and profile in six metrics; transfer RMSE table | `<dataset>_paper/` |
| `make_table_error_metrics.py` | MAE and MAE_fit of the synthetic and the transfer results | `<dataset>_paper/` |
| `make_table_indomain_base_only.py` | synthetic metrics on the original footprints only, without their rotated and thinned copies | `<dataset>_paper/` |

### 9.3 Transfer to ECOSENSE

| Script | Produces | Default output |
|---|---|---|
| `plot_transfer_bars_groups.py` | transfer bars against one reference, with all positions and each group per method | `<groups-dir>/paper/` |
| `plot_transfer_r2_fullrange.py` | transfer R² figure with the uncalibrated values drawn to their full range | `<dataset>_paper/` |
| `plot_ecosense_scatter_groups.py` | prediction against reference by group of positions (`--layout groups`) or by reference (`--layout references`) | `<groups-dir>/paper/` |
| `plot_ecosense_scatter_grid.py` | scatter grid of the main methods against HDHP-LAI, by group | `<groups-dir>/paper/` |
| `plot_scatter_grid_all_models.py` | the scatter grid for all nine methods, in three parts | `exp21_23/trap_groups/paper_scatter_grid_all/` |
| `plot_ecosense_timeseries.py` | time series and scatters against the three references from the bundles; also the method colors and labels of the ECOSENSE figures | `<dataset>_paper/` |
| `plot_ecosense_timeseries_groups.py` | time series against HDHP-LAI at chosen positions (`--traps`), calibrated over all positions (`--layout row\|grid`) | `<groups-dir>/paper/` |
| `plot_ecosense_rmse_dates.py` | RMSE over the positions on each acquisition date | `exp21_23/trap_groups/paper_rmse_dates/` |
| `plot_ecosense_transects.py` | point clouds and vertical LAI transects at two positions on several dates | `<groups-dir>/paper/` |
| `plot_hdhp_series.py` | the HDHP-LAI series of the 24 positions with the paired LiDAR dates | `exp21_23/trap_groups/hdhp_series/` |
| `make_table_hdhp_groups.py` | every method against HDHP-LAI over all positions and per group, in all metrics | `exp21_23/trap_groups/paper_appendix/` |
| `make_table_bar_plots.py` | main-text tables of the synthetic and the transfer results and of the view-cone comparison | `exp21_23/bar_plot_tables/` |
| `make_table_cone_vs_cylinder.py` | the view cone against the canopy cylinder for every model, with the sensitivity cones | `<cone root>/comparison/` |

`<groups-dir>` is `exp14_17/trap_groups/` by default (`--groups-dir`).

### 9.4 Ablations and the gap-fraction baseline

| Script | Produces | Default output |
|---|---|---|
| `plot_return_channels.py` | return-channel ablation as paired bars, and its table | `<dataset>_paper/` |
| `plot_return_channels_fullrange.py` | the ablation R² figure with the uncalibrated values to their full range | `<dataset>_paper/` |
| `plot_return_channels_reference.py` | the ablation figures with chosen references (`--references`) | `<dataset>_paper/` |
| `make_table_return_distributions.py` | return-channel distributions, synthetic and real, at matched LAI (`--dataset`) | `exp14_17/return_channels/` |
| `make_table_training_set_selection.py` | training on all stands against the foliation-limited subset, three models | `exp14_17/training_set_selection/` |
| `make_table_training_set_selection_reference.py` | the training-set selection against one reference, and the full table | `exp14_17/training_set_selection/` |
| `make_table_training_set_selection_groups.py` | the training-set selection tables over all 24 positions | `exp14_17/trap_groups/paper/` |
| `plot_gap_fraction_factor.py` | gap fraction against HDHP-LAI as a function of (1 − α)/Ω, per group | `<groups-dir>/paper/` |
| `make_table_missed_gap.py` | the missed-gap correction of Zeng et al. (2026) applied to the gap fraction | `exp14_17/trap_groups/missed_gap/` |
| `make_table_leafoff_offset_relation.py` | leaf-off minimum against leaf-on maximum of the deciduous positions, per season | `exp21_23/trap_groups/leafoff_relation/` |

### 9.5 Analyses of the Discussion

| Script | Subcommands | Default output |
|---|---|---|
| `make_table_discussion_checks.py` | `season`, `gapvariants`, `references`, `evergreen`, `profiles`, `calibration`, `all`: skill per season, gap-fraction variants, agreement of the references, evergreen share, profile shape, out-of-sample calibration | `exp21_23/discussion_checks/` |
| `make_table_column_return_counts.py` | return counts of every ECOSENSE prediction column with the ground returns kept (cache) | `exp21_23/discussion_checks/cache/` |
| `plot_return_statistics_by_lai.py` | returns per pulse and ground returns per pulse by LAI, synthetic and real | `exp21_23/discussion_checks/` |
| `make_table_high_lai_positions.py` | `reference`, `season`, `lowercanopy`, `table`, `all`: differences between the positions in the High-LAI season | `exp21_23/high_lai_season/` |
| `make_table_high_lai_saturation.py` | `columns`, `infer`, `units`, `ceiling`, `table`, `all`: saturation of the LiDAR signal at high LAI on the synthetic stands | `exp21_23/high_lai_season/saturation/` |

### 9.6 Model documentation

| Script | Produces | Default output |
|---|---|---|
| `plot_feature_importance.py` | Random-Forest feature importances of both heads, figure and table (`--experiment`) | `<dataset>_paper/` |
| `plot_model_architectures.py` | architecture schematics of the three model groups, with the hyperparameters of the resolved configurations (`--exp-family`) | `<dataset>_paper/` |
| `plot_vertical_attention.py` | schematic of the vertical-attention output head (`--exp-family`) | `<dataset>_paper/` |
| `make_table_model_configs.py` | model configuration table with parameter counts from the run manifests (`--exp-family`) | `<dataset>_paper/` |

### 9.7 Outputs that need inputs outside the published data

The published data (README.md §4) hold neither the tree meshes nor the raw HELIOS++ output. The generators below
read them, or other inputs that are not published, so their figures, tables and numbers cannot be rebuilt from the
published data. Every other generator of this section runs on it.

| Output | Generator | Input outside the published data |
|---|---|---|
| The Grove tree and stand meshes | `plot_grove_meshes.py` | the meshes, growpy and Blender |
| Mesh simplification per plant part, the leaf area kept, the mesh settings | `plot_mesh_simplification.py`, `make_table_mesh_leaf_area.py` | the meshes and the growpy configuration |
| Stand mesh, point cloud and crown column | `plot_mesh_to_point_cloud.py` | a stand mesh and its HELIOS++ scan |
| Methods overview | `make_paper_v2_docs.py overview` (`plot_methods_overview.py`) | the stand mesh of the first two panels |
| Scanner and flight settings, dead zone, returns per pulse by LAI, and the return statistics figure | `make_table_vls_checks.py`, `plot_return_statistics_by_lai.py` | the HELIOS++ scanner and platform files, the scan reports and the scans |
| Point density of the synthetic and the ECOSENSE footprints | `plot_point_density.py` | the HELIOS++ scans of every stand |
| Saturation of the LiDAR signal at high LAI | `make_table_high_lai_saturation.py` | the column counts of the HELIOS++ scans |
| Stand inventory and leaf area of the stand sets | `make_table_stands.py`, `make_table_dataset_subsets.py` | the growpy stand layouts (tree positions per composition) |
| Computing environment | `make_table_compute.py` | the hardware and job records of the machine that ran the study |
| The ECOSENSE site | `plot_ecosense_site.py` | the orthophoto and the photographs of the positions and field instruments |
| Covered area and point density of one acquisition date | `make_table_ecosense_acquisition.py` | the merged flight point clouds of that date |

These generators find the inputs outside the repository through five locations (`src/dl_lidar_lai/utils/upstream.py`):
`growpy` (the growpy repository), `growpy_python` (the interpreter of its environment), `helios` (the HELIOS++ tree
and its scan output), `ecosense_flights` (the folder of the flight dates) and `ecosense_dhp` (the hemispherical
photos). Each is set by the environment variable `DL_LIDAR_LAI_<NAME>`, for example `DL_LIDAR_LAI_GROWPY`, or by
`upstream.<name>` in the untracked file `configs/local.yaml`; a generator that needs an unset one stops and names it.

## 10. Utilities

| Script | Purpose |
|---|---|
| `scripts/synthetic_data.py` | Read-only access of the generators to the synthetic datasets, named `<version>/<subset>`; also accepts the archived root names as aliases (docs/DATA.md §8.4). |
| `scripts/check_manuscript.py` | Checks the LaTeX sources of a manuscript clone for the errors and warnings of a LaTeX build and for the house style of the manuscript, without compiling (`--manuscript DIR`). |
| `scripts/build_references.py` | Builds `references.bib` from a Zotero BibTeX export and remaps the citation keys of the manuscript (`--export`, `--manuscript`, `--dry-run`). |
| `scripts/compare_results.py` | Compares a reproduced result folder with the published one: CSV, JSON and NPZ files number by number within `--rtol`, `--atol`, text exactly, figures reported only; `--replace OLD=NEW` maps the reproduced folder's own paths (README.md §4). Exit code 1 when a file differs or is in one folder only. |
| `scripts/make_table_two_decimals.py` | Rounds the performance values of the manuscript tables to two decimals and marks the best values (§8). |

The dataset scripts `scripts/build_v2_datasets.sh`, `scripts/build_zshift_dataset.sh`, `scripts/v2_datasets.py`
and `scripts/make_zshift_dataset.py` are described in docs/DATA.md §5.9.
