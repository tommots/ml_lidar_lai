# Data

This document covers how the synthetic training data are organized, specified, checked, built and restored (§1 to §8), and the real ECOSENSE data the models are evaluated on (§9). The stages that produce and use the files are described in `docs/WORKFLOW.md`. The reasons behind the sample design are given in `docs/DESIGN.md`.

## 1. Overview

The synthetic data are organized in versions and subsets.

* A **version** (`data/<v>/`) holds all derived data of one set of upstream inputs (meshes and virtual laser
  scans), one set of stage settings and one pinned software environment. It keeps one copy of every file, in one
  folder per kind (§2.2).
* A **subset** (`data/<v>/subsets/<s>/`) selects stands of a version, assigns each stand to `train`, `val` or
  `test`, and lists the files of each split in a fixed order. A subset references the version's files and does not
  copy them. The optional training stores (§7) are the only duplicated data.
* The **specs** in `configs/datasets/` (tracked in git) define every version and subset (§3). `data/` is not
  tracked. It holds the generated files and the records that tie them to the specs (§4).

Files are only added, never rewritten or deleted (§4.5). Other stage settings, other scans or other stands make a
new version. Another stand selection, split or file list makes a new subset.

This design does three things. Every file and every ordered list is pinned by a sha256, so a run can check that it
reads exactly the data it names. The split is assigned per stand and pinned in the spec, so augmented copies of a
footprint never cross splits. All subsets of a version share one copy of each file.

Two versions exist. They contain the same 73 stands (the same meshes and the same stands table except for the scan
runs), the same stage settings and the same environment pins. They differ in the virtual laser scans, and so in
every derived file.

| Version | Scan setting (HELIOS++ detector) | Kinds stored | Subsets | Model series (`docs/EXPERIMENTS.md`) |
|---|---|---|---|---|
| `v1` | `helios_l2_default`: 4 ns pulse, 1 ns window | `filtered_pc`, `voxels_1m`, `samples`. The derived copies are listed in the regeneration oracle (§4.3). | 4, frozen | exp14 to exp18, exp20 |
| `v2` | `pulse10`: 10 ns pulse, 2.5 ns window | all nine kinds | 4, built | exp21 to exp23 |

## 2. Layout

### 2.1 Version folder

```text
data/<v>/
├── VERSION.json                    version spec copy, hashes, file counts, append log (§4.1)
├── checks/                         version records (§4.1)
│   ├── stands.csv                  copy of configs/datasets/<v>/stands.csv
│   ├── files.sha256                size and sha256 of every payload file
│   ├── records.sha256              size, sha256 and class of every other record
│   ├── paired_stands.json          mesh and point-cloud file of each stand (ml-lidar-lai-check-data)
│   ├── discovery_problems.json     pairing problems of the version's stands (an empty list)
│   ├── v2_scans.json               v2: the scan run of each stand
│   └── regeneration_oracle.tsv.gz  v1: the files the version does not store (§4.3)
├── filtered_pc/ ... samples_zshift_thinned/   one folder per kind (§2.2)
├── subsets/<s>/                    one folder per subset (§2.3)
├── _internal/records/<name>/       build records of the subset folders that archived run configs name (§8.4)
├── .lock                           builder lock (§4.5)
└── .build-journal.json             only during a build, or after an interrupted one (§5.6)
```

List entries and index paths are POSIX paths relative to `data/<v>/`, for example
`samples/<stand>/<stand>__c010_012.npz`.

### 2.2 Kind folders

Each kind folder holds one sub-folder per stand plus an index of its files: `<kind>_index.parquet`, or
`stands_index.parquet` in `voxels_1m/` and `ground_filter_stats.json` in `filtered_pc/`. Footprint ids are
`<stand>__c<III>_<JJJ>`, where `III` and `JJJ` are the x and y voxel indices of the context window's corner. A
derived file name carries its recipe: `__rot<AAA>` is the yaw angle in degrees, `__thin-<PP>pct` the percentage of
points removed, and `__zshift+<D>m` the vertical shift in meters.

| Kind | Per-stand files | Written by | v1 files (GB) | v2 files (GB) |
|---|---|---|---|---|
| `filtered_pc` | `combined_points_classified_zmin1m.las` | `ml-lidar-lai-filter-ground` | 73 (11.1) | 73 (8.7) |
| `voxels_1m` | `<stand>.zarr`, `<stand>_voxel_meta.json` | `ml-lidar-lai-voxelize` | 1,189 (1.9) | 1,132 (1.5) |
| `samples` | `<footprint>.npz`, `_records.jsonl` | `ml-lidar-lai-make-samples` | 7,573 (15.0) | 7,573 (11.7) |
| `samples_rotated` | `<footprint>__rot<AAA>.npz` | `ml-lidar-lai-augment-rotate` | not stored | 22,719 (35.7) |
| `samples_thinned` | `<footprint>__thin-<PP>pct.npz` | `ml-lidar-lai-augment-thin` | not stored | 37,865 (45.3) |
| `samples_zshift` | `<footprint>__zshift+<D>m.npz` | z-shift subset build (§5.4) | not stored | 2,891 (4.8) |
| `samples_zshift_rotated` | `<footprint>__zshift+<D>m__rot<AAA>.npz` | z-shift subset build | not stored | 8,673 (14.5) |
| `samples_zshift_thinned` | `<footprint>__zshift+<D>m__thin-<PP>pct.npz` | z-shift subset build | not stored | 14,455 (18.5) |
| `samples_zshift_probe` | `<footprint>__zshift+<D>m.npz` | z-shift subset build | not stored | 1,600 (2.3) |

Counts are payload files as listed in `VERSION.json` `kinds`. A voxel store counts all files inside the
`*.zarr` folder. GB means 10^9 bytes. `samples` holds the original footprints. Every other `samples*` kind holds
copies derived from them. The content of the files is described in `docs/WORKFLOW.md` §3 to §6.

### 2.3 Subset folder

| File | Content |
|---|---|
| `subset.json` | Copy of the subset spec with its list and index pins and build facts. A z-shift subset also records its parent's spec hash and list pins. |
| `splits.json` | `files`: per split, the ordered list of version-relative entries. Also the seed, ratios and stands of the assignment. |
| `samples_index.parquet`, `samples_index.csv` | One row per original footprint of the subset's stands (stand, sample id, path, point count, total LAI, canopy-top bin, geometry). |
| `probe_files.json` | z-shift subsets: the probe list (§5.4), under `files.test`. |
| `zshift_plan.csv` | z-shift subsets: one row per planned shifted copy (§5.4). |
| `zarr/<split>/store.zarr`, `zarr/<split>/store_info.json` | Optional training store of a split and its sidecar (§7). |

List order is part of the dataset: the per-sample randomness of training and evaluation is seeded by the position
in the list, so lists are never re-sorted. A base subset's lists are sorted by Python code point. A z-shift
subset's lists are its parent's lists with the sorted additions appended (§5.4).

### 2.4 Subsets

| Version | Subset | Lifecycle | Selection | Stands train/val/test | Files train/val/test | Use |
|---|---|---|---|---|---|---|
| `v1` | `all_stands` | frozen | `True` (73 stands) | 51/11/11 | 47,718/10,449/9,990 | exp14 |
| `v1` | `deciduous` | frozen | `n_conifers == 0` (47 stands) | 33/7/7 | 38,673/7,209/10,692 | exp15 |
| `v1` | `foliage_max75` | frozen | `foliage_pct <= 75` (51 stands) | 36/8/7 | 37,566/6,903/4,410 | exp16, exp17 |
| `v1` | `foliage_max75_zshift` | frozen | z-shift child of `foliage_max75` | 36/8/7 | 54,387/11,448/4,410 | exp18, exp20 |
| `v2` | `all_stands` | built | `True` (73 stands) | 51/11/11 | 47,718/10,449/9,990 | parent of `all_stands_zshift` |
| `v2` | `foliage_max75` | built | `foliage_pct <= 75` (51 stands) | 36/8/7 | 37,566/6,903/4,410 | parent of `foliage_max75_zshift` |
| `v2` | `all_stands_zshift` | built | z-shift child of `all_stands` | 51/11/11 | 69,408/14,778/9,990 | exp22 |
| `v2` | `foliage_max75_zshift` | built | z-shift child of `foliage_max75` | 36/8/7 | 54,387/11,448/4,410 | exp21, exp23 |

Every split of a base subset lists each original footprint with its five thinned and three rotated copies (nine
entries per footprint). The test lists are included in this rule. For example, the 4,410 test entries of
`foliage_max75` are 490 footprints. A z-shift subset uses its parent's test list unchanged. The z-shift
parameters (§3.4) are:

| Subset | Shifted stands train/val | Shift sets (m, even steps) | Probe shifts (m) | Probe files |
|---|---|---|---|---|
| `v1/foliage_max75_zshift` | 7/2 | 25 m stands: 4 to 14; 30 m stands: 2 to 8 | 10 to 16 | 490 |
| `v2/all_stands_zshift` | 9/2 | 25 m stands: 4 to 20; 30 m stands: 2 to 14 | 10 to 18 | 1,110 |
| `v2/foliage_max75_zshift` | 7/2 | 25 m stands: 4 to 20; 30 m stands: 2 to 14 | 10 to 24 | 490 |

All three use `min_height_m: 25`. The `v1` subsets have no training stores, and their rotated, thinned and z-shift
entries are not stored (§5.7). The `v2` stores are listed in §7.

## 3. Specifications

The specs in git are the authority over the data. A folder under `data/` is a generated copy, and every builder
checks it against its spec.

### 3.1 Specs root

```text
configs/datasets/
├── <v>.yaml                         version spec (§3.2)
└── <v>/
    ├── stands.csv                   stands table (§3.3)
    ├── <s>.yaml                     subset spec (§3.4)
    ├── <s>.index_order.txt.gz       stored row order of the subset's index (index.order: legacy)
    └── regeneration_oracle.tsv.gz   v1: copy of the regeneration oracle (§4.3)
configs/env/
├── ml_lidar_lai.linux-64.explicit.txt   conda explicit lock (§3.5)
└── ml_lidar_lai.pip.txt                 pip lock
```

The loaders are strict: an unknown or missing key is an error, never a default.

### 3.2 Version spec

| Key | Content |
|---|---|
| `version`, `label` | Name (lower-case letters, digits, `_`) and description. |
| `lifecycle` | `draft`, `built` or `frozen` (§4.4). |
| `contract.upstream` | `mesh_root` (one folder per stand with `forest_combined.obj`), `scan_root` (one folder per stand with its scan runs), the growpy repository, the `scan_setting` (`setting`, `pulse_ns`, `window_ns`), the source of the scan runs and the HELIOS++ build. |
| `contract.stages` | The stage settings that fix the bytes of every file: `seed`, `ground_filter`, `voxelize`, `samples`, `thinning`, `rotate`, `zshift` (salts). |
| `contract.env` | The conda and pip lock files with their sha256 and the pinned versions of `python`, `numpy`, `zlib`, `zarr`, `numcodecs`, `laspy`, `pandas` and `pyarrow`. |
| `kinds` | The kind folders listed for the version (`VERSION.json` `kinds` counts the files present). |
| `stands` | `file: stands.csv`, the row count `n` and the `sha256` of the stands table. |
| `integrity` | The pins of the checks files and, in `v1`, of the regeneration oracle (§4.2). Absent in a draft; `version-init` writes them (§5.2). |
| `subsets` | The subset names, in build order. Names are only appended. |
| `legacy_roots` | The names under which archived run configs address the subsets (§8.4). |
| `note` | Free text. |

The contract is immutable: a stage whose config differs from it is refused (§5.2). `VERSION.json` records
`contract_sha256`, the hash of the contract without its location and annotation fields: `env.lock_file`,
`env.pip_lock_file`, `upstream.mesh_root`, `upstream.scan_root`, `upstream.growpy.repo` and every key named
`note`. These fields say where a pinned input lies, not what it contains. They can be edited, for example to point
`mesh_root` at another mount, and the spec still describes the same data. A builder compares the spec file with
the spec copy in `VERSION.json`. The comparison ignores these fields, appended subset names and the `files_*` and
`records_*` integrity pins. Any other difference is refused before the first write.

### 3.3 Stands table

`configs/datasets/<v>/stands.csv` has one row per stand, sorted by `stand_id`. Its header is fixed:

| Column | Content |
|---|---|
| `stand_id` | Stand folder name. |
| `family`, `composition` | `stand_<N>trees_<composition>` prefix of the id, and its composition token (`beech`, `maple`, `beechmaple`, `deciduous`, `mixed`, `all`). |
| `species` | `;`-joined species of the generator input. |
| `n_trees`, `n_conifers` | Trees per stand, and trees of a conifer species. |
| `nominal_height_m`, `min_distance_m`, `twig_density`, `res_token`, `foliage_pct` | Generator parameters encoded in the id. |
| `canopy_top_m` | Top of the highest voxel with leaf area. |
| `generator_csv`, `generator_csv_sha256` | Generator input file in the stand's mesh folder, and its hash. |
| `scan_run`, `scan_dir` | Scan run of the stand, and its folder relative to `contract.upstream.scan_root`. |

The table fixes the stand set of a version: its sha256 is pinned in the version spec, so more stands make a new
version.

### 3.4 Subset specs

Every subset spec has `version`, `subset`, `label` and `lifecycle`. A built or frozen subset also has `lists`, the
`n` and `sha256` of each split of `splits.json` (and of `probe_files.json`), and `index`, the order, `n` and
`sha256` of its index rows. The optional `pack` block holds the store parameters (§7). The optional `legacy_root`
names the subset as archived run configs address it (§8.4). The optional `note` is free text.

**Rule subsets** state their stands:

| Key | Content |
|---|---|
| `rule` | An expression over the stands table, for example `foliage_pct <= 75`, `n_conifers == 0` or `True`. Allowed: column names, literals, comparisons, `and`/`or`/`not`, and `in` with literal lists or tuples. A missing column or an empty value is an error. |
| `assignment` | `seed`, `ratios` and the sorted stand ids of `train`, `val` and `test`. It must hold exactly the stands the rule selects. |
| `variants` | The kinds whose files are listed: `samples`, `samples_thinned`, `samples_rotated`. |

The assignment is drawn when the spec is drafted (§5.3) and then pinned. The split rule is described in
`docs/WORKFLOW.md` §7 and its rationale in `docs/DESIGN.md` §5.

**Z-shift subsets** extend a built rule subset; a z-shift subset cannot itself be extended. They inherit the
parent's rule, assignment, variants and test list and do not restate them. They add a `zshift` block:

| Key | Content |
|---|---|
| `extends` | The parent subset. |
| `zshift.min_height_m` | Train and val stands with `nominal_height_m` at or above this value are shifted. |
| `zshift.shift_sets_m` | Candidate shifts (m) per nominal stand height. Each shifted stand's height needs a set. |
| `zshift.probe_shifts_m` | Candidate shifts (m) of the probe set. |
| `zshift.seed`, `zshift.salt`, `zshift.probe_salt` | Seed and salts of the shift draws. The seed equals the version's stage seed. |
| `zshift.thin_remove_percent`, `zshift.rotate_angles_deg` | Thinning and rotation of the shifted copies. They equal the version's `thinning` and `rotate` stages. |
| `zshift.variants` | `samples_zshift`, `samples_zshift_thinned`, `samples_zshift_rotated`: the parent's variants, mirrored. |
| `zshift.stands`, `zshift.probe_stands` | The shifted train and val stands (from the rule above), and the parent's test stands. |

A z-shift subset restates its parent's `pack` block. Every shift is a positive multiple of the 2 m profile bin.
§5.4 describes the plan these parameters produce. `docs/WORKFLOW.md` §6.1 describes how a sample is shifted.

**Index order.** `index.order: canonical` means the rows of the version's `samples/samples_index.parquet` filtered
to the subset's stands. `index.order: legacy` means the stored order in `<s>.index_order.txt.gz`. A new rule
subset gets the canonical order, and a z-shift subset takes its parent's order. All current subsets use a stored
order.

### 3.5 Environment locks

The bytes of NPZ files depend on `numpy` and `zlib`, and those of Zarr stores on `zarr` and `numcodecs`. A regenerated
file matches its listed sha256 only in the pinned environment. `contract.env` names the locks in `configs/env/` and
pins their sha256. To rebuild that environment:

```bash
conda create --name ml_lidar_lai --file configs/env/dl_lidar_lai.linux-64.explicit.txt
conda activate ml_lidar_lai
pip install -r <(grep -v '^dl-lidar-lai==' configs/env/dl_lidar_lai.pip.txt)
pip install -e .
```

The pip lock lists the project itself (`ml-lidar-lai==0.1.0`), which is installed in editable mode instead. Every
stage run, subset build, pack and restore compares the running versions with the pins of `VERSION.json` and
refuses a difference unless `--allow-env-drift` is given. The drift is then recorded in the append log. A restore
of a version with a content record (§6) records the drift without refusing it, because it checks every file by its
bytes or its content.

The locks are for Linux x86-64 and reproduce every derived file byte for byte, whatever the CPU's vector extensions:
synthetic and ECOSENSE files regenerated with numpy's AVX-512 and AVX2 code paths disabled (`NPY_DISABLE_CPU_FEATURES`)
and MKL limited to AVX2 or SSE4.2 matched their sha256. On another operating system, or with other package versions,
a regenerated file can have other bytes (another zlib) or other last bits (other floating-point routines); the
restore then accepts it by its content (§6).

## 4. Integrity and lifecycle

### 4.1 Records

`VERSION.json` holds `version`, `spec_file`, `spec_sha256` (the hash of the spec file as last written by a
builder), `contract_sha256` (§3.2), `spec` (a copy of the version spec), `subsets` (per subset: its spec hash and
lifecycle), `kinds` (files and bytes per kind) and `append_log`. The append log gets one event per
initialization, stage run, subset build, pack, restore or unfreeze. Each event records the time, the tool, the
added payload, the replaced records with their previous and new sha256, the new pins and the environment.

Every regular file of `data/<v>/` is in exactly one of the two checks files, except a few files that neither
lists:

| Record | Lists |
|---|---|
| `checks/files.sha256` | Payload: every NPZ file, every filtered LAS file and every file inside a voxel `*.zarr` folder. Header `path size sha256`. |
| `checks/records.sha256` | Every other file: specs copies, lists, indexes, plans, `store_info.json`, per-stand metadata, the checks files, `_internal/`. Header `path size sha256 class`. |
| neither | `VERSION.json`, `checks/records.sha256` itself, `.lock`, `.build-journal.json`, and the files inside subset stores (covered by `store_info.json`, §7). |

Rows are tab-separated, sorted by Python code point, and each row ends with a newline. Before it writes, every
build checks that both files equal the tree: records by sha256, payload by size.

### 4.2 Pins

| Pin | Where | Rule |
|---|---|---|
| `integrity.files_sha256`, `files_n` | version spec, `VERSION.json` | sha256 and row count of `checks/files.sha256` |
| `integrity.records_sha256`, `records_n` | version spec, `VERSION.json` | sha256 and row count of `checks/records.sha256` |
| `integrity.regeneration_oracle` | v1 version spec | `file`, `n`, `sha256` of the oracle (§4.3). It never changes. |
| `lists.<file>.<split>` | subset spec, `subset.json` | `n` and sha256 of the UTF-8 entries joined by `\n`, in list order, without a trailing newline |
| `index` | subset spec, `subset.json` | `n` and sha256 of the index's sample ids, same rule |
| `files.content_sha256` | `store_info.json` | sha256 over path, size and sha256 of every store file (§7) |

A build updates the `files_*` and `records_*` pins in the version spec and in `VERSION.json`, and writes the list
and index pins into the subset spec. After a build, the changed spec files in `configs/datasets/` belong in a
commit.

### 4.3 Regeneration oracle

`v1` stores only its original kinds. Its rotated, thinned and z-shift copies (82,440 files) are listed in
`checks/regeneration_oracle.tsv.gz` (a copy is in `configs/datasets/v1/`) and not in `checks/files.sha256`. One row
per file gives the path, kind, stand and sample ids, augmentation, size and, where known, `n_points`, `zshift_m`,
`total_lai` and `canopy_top_bin`. The oracle has no sha256. A regenerated file is recorded only if its size and
these header facts match its row. Otherwise the stage or build stops before it records anything (§5.6). A version
without an oracle (`v2`) lists every derived file in `checks/files.sha256` and can be restored by sha256 (§6).

### 4.4 Lifecycle

| State | Version | Subset |
|---|---|---|
| `draft` | A version spec that `version-init` has not initialized: no `integrity`, no subsets, no `VERSION.json`. | A spec written by `draft`. No list or index pins. `build` turns it into a built subset. |
| `built` | Accepts new files: stage outputs, new subsets, new stores. | Lists and index pinned. Immutable: `build` only verifies it, and a change needs a new name. A split without a store can still be packed. |
| `frozen` | Accepts only files listed in its regeneration oracle. Holds only frozen subsets. Never packed in place. | Immutable record of the runs that used it. Entries listed in the regeneration oracle may be absent. A store is added only for a split without one, once every entry of that split exists. |

A version's lifecycle changes only through two commands, which write it into the version spec and `VERSION.json`
and record the change in the append log: `version-init` moves a draft to `built` (§5.2), and `version-unfreeze`
moves a frozen version to `built` (§5.7). No command sets `frozen`. `v1` is built and holds four frozen subsets.
`v2` is built and holds four built subsets.

### 4.5 Add-only contract and permissions

* **No rewrite.** A file that exists in `data/<v>/` is never rewritten or deleted, in any version or lifecycle. A
  builder publishes a new file through a temporary file in the target folder, fsync, and a hard link to the final
  name, which fails if the name exists. Folders such as voxel stores are published with a no-replace rename. The
  records a build updates (`VERSION.json`, the checks files, the kind indexes, JSON records such as
  `paired_stands.json`) are replaced whole by an atomic rename, and the append log keeps their previous sha256.
  Payload that a build did not write or plan is refused, never adopted.
* **Guards.** A stage CLI needs `dataset.version` in its config (§8.2) and refuses a config that names an
  `output_root` of an archived run. Every writer refuses a frozen version (except oracle files), a version whose spec
  file disagrees with `VERSION.json` (§3.2), the journal of another build, leftovers of a killed builder, and records
  that do not match the tree. Smoke and test runs are refused in the repository data root and in the specs in git
  (§8.3).
* **Lock.** Every writer holds `data/<v>/.lock` (flock). It does not wait: a second builder of the same version is
  refused at once.
* **Permissions.** Published files are read-only (0444). New folders get 0755, keeping a setgid bit inherited from
  the parent, so the folders of `data/v1` and `data/v2` are 2755. A version without owner write permission on its
  folders is sealed: every writer refuses it before the first write, and `ml-lidar-lai-subset` exits with code 3.

### 4.6 Checking a copy by hand

The checks files can be verified without the package. Run this inside `data/<v>/`:

```bash
tail -n +2 checks/files.sha256   | awk -F'\t' '{print $3"  "$1}' | sha256sum -c --quiet
tail -n +2 checks/records.sha256 | awk -F'\t' '{print $3"  "$1}' | sha256sum -c --quiet
```

Add `--ignore-missing` for a copy without its derived files (§6). This command recomputes the sha256 of a list
(compare it with the spec's `lists` pin):

```bash
python -c "import json,hashlib,sys; f=json.load(open(sys.argv[1]))['files'][sys.argv[2]]; \
print(len(f), hashlib.sha256('\n'.join(f).encode()).hexdigest())" subsets/<s>/splits.json test
```

## 5. Building

### 5.1 The subset tool

`ml-lidar-lai-subset` creates versions and builds, verifies, recovers and restores their data.

| Subcommand | Purpose |
|---|---|
| `version-init` | Create a new version from its draft spec (§5.2). |
| `draft` | Write a draft subset spec: a rule subset (`--rule`, §5.3) or a z-shift subset (`--extends`, §5.4). |
| `build` | Build a draft subset: lists, index, `subset.json`. With `--pack`, also its training stores. Only verifies a built or frozen subset. |
| `verify` | Read-only check of a built subset (§5.3). |
| `recover` | Report and clear what an interrupted build left (§5.6). |
| `version-unfreeze` | Move a frozen version to `built` (§5.7). |
| `restore` | Regenerate the derived files a copy leaves out (§6). |

Every subcommand takes `--version`. `build`, `verify` and `draft` also need `--subset`. The shared options are
`--root` (data root, §8.1), `--specs-root` (specs root, §8.1), `--log-dir` (default `logs/subset/`, one
`<subcommand>.log`, never under `data/`) and `--report FILE` (the JSON result, never under `data/`).

| Exit code | Meaning |
|---|---|
| 0 | Done, or the check passed. |
| 1 | A check failed: `verify`, the verification inside `build`, `recover` (not consistent) or `restore --check-present`. |
| 2 | Error: invalid spec, layout or build error, or I/O error. |
| 3 | Refused by a guard, with nothing written. Also returned by `version-unfreeze` when it finds a blocker, and by a dry run of `restore` that finds a problem or a blocker. |

### 5.2 A new version and its base folders

1. Write the draft version spec `configs/datasets/<v>.yaml` (`lifecycle: draft`, no `integrity`, `subsets: []`)
   and the stands table `configs/datasets/<v>/stands.csv`, and pin the table's sha256 and row count under
   `stands`.
2. Create the version. It requires `data/<v>/` to be absent or empty. It writes `checks/stands.csv`, an empty
   `checks/files.sha256` and the `checks/records.sha256` of these two files, then the spec's integrity pins
   together with `lifecycle: built`, and last `VERSION.json`, whose first append-log event `version initialised`
   records the change from `draft` to `built`:

   ```bash
   ml-lidar-lai-subset version-init --version <v>
   ```

   If it stops before `VERSION.json` exists, the folder holds no payload and a second run is refused. Remove the
   folder; if the spec file already holds the `integrity` block, delete the block and set `lifecycle` back to
   `draft`; then run it again.
3. Fill the base folders with the stage CLIs. Each one runs with `dataset: {version: <v>}` in its config:

| Output | Command | Config | Contract settings applied | Described in |
|---|---|---|---|---|
| `checks/paired_stands.json` | `ml-lidar-lai-check-data` | `configs/data.yaml` | `mesh_root`, `scan_root` | `docs/WORKFLOW.md` §2 |
| `filtered_pc/` | `ml-lidar-lai-filter-ground` | `configs/preprocess.yaml` | `ground_filter`, roots | `docs/WORKFLOW.md` §3 |
| `voxels_1m/` | `ml-lidar-lai-voxelize` | `configs/preprocess.yaml` | `voxelize`, `ground_filter`, roots | `docs/WORKFLOW.md` §4 |
| `samples/` | `ml-lidar-lai-make-samples` | `configs/samples.yaml` | `samples`, `ground_filter` | `docs/WORKFLOW.md` §5 |
| `samples_thinned/` | `ml-lidar-lai-augment-thin` (`thinning.enabled: true`) | `configs/augment.yaml` | `thinning`, `seed` | `docs/WORKFLOW.md` §6.2 |
| `samples_rotated/` | `ml-lidar-lai-augment-rotate` (`rotate.enabled: true`) | `configs/augment.yaml` | `rotate` | `docs/WORKFLOW.md` §6.3 |
| `samples_zshift*/` | `ml-lidar-lai-subset build` of a z-shift subset | subset spec | `zshift` | §5.4, `docs/WORKFLOW.md` §6.1 |

A stage writes only into an initialized version and takes its settings, `mesh_root` and `scan_root` from the
version contract (`docs/WORKFLOW.md` §1.3; the shared options `--stands`, `--allow-env-drift` and `--specs-root`:
`docs/WORKFLOW.md` §1.4). The scan run of each stand comes from the `scan_dir` column of the stands table. Each run
holds the version lock, updates the version records and appends an event to `VERSION.json`. A finished stand is
skipped, so an interrupted stage resumes when it is run again.
`ml-lidar-lai-augment-zshift` writes only into a new folder outside every data root (`--out`). It is not used to
fill a version.

### 5.3 A rule subset

```bash
ml-lidar-lai-subset draft  --version <v> --subset <s> --rule 'foliage_pct <= 75' --label '<text>' --write
ml-lidar-lai-subset build  --version <v> --subset <s> --dry-run
ml-lidar-lai-subset build  --version <v> --subset <s> --pack
ml-lidar-lai-subset verify --version <v> --subset <s> --stores
```

* `draft` selects the stands with the rule and draws the assignment: the sorted ids are shuffled with
  `random.Random(--seed)` (default 1337) and split by `--ratios` (default `0.7,0.15,0.15`). `--variants` (default
  `samples,samples_thinned,samples_rotated`) and `--note` are optional. The pack block is filled with the default
  store parameters (§7). `--write` writes the spec into the specs root, refuses an existing spec file and appends
  the name to the version spec's `subsets`. `--spec-out FILE` writes it elsewhere. To build such a spec, place it
  at `<specs root>/<v>/<s>.yaml` and append the name to the version spec's `subsets`.
* `build` lists, for each split, the code-point-sorted files of the subset's stands in the listed variant kinds.
  Every listed file must already be in the version base. A planned entry that is an absent file of the
  regeneration oracle stops the build before it writes anything. The error names the kinds, the stands and the
  stage that regenerates them. The build then writes the subset folder, updates the version records and, last,
  the spec files: the subset spec becomes `built` with its list and index pins (§4.2). `--dry-run` prints the
  plan only. `--workers N` (default 1) parallelizes the z-shift computation. `--pack` packs the stores afterwards
  (§7).
* `verify` is read-only. It checks the spec copies in `subset.json` and `VERSION.json` against the spec files, the
  rule against the pinned assignment, every list (count, sha256, version-relative entries, the list rule reproduced,
  every entry present or, in a frozen subset, listed in the regeneration oracle), the index order, and for z-shift
  subsets the plan (recomputed byte for byte), the probe list and the build fingerprint. It also checks the existing
  `store_info.json` sidecars against the lists. `--stores` also re-hashes every store file. `--no-files` skips the
  existence check of the entries. `--subset-dir DIR` verifies a folder built with `--out` (§5.5).

### 5.4 A z-shift subset

A z-shift subset adds, for every original footprint of the tall train and val stands of its parent, one
vertically shifted copy with its thinned and rotated copies. It also defines a probe set of shifted test
footprints. The transform is described in `docs/WORKFLOW.md` §6.1 and its rationale and caveats in
`docs/DESIGN.md` §3.4.

```bash
ml-lidar-lai-subset draft --version <v> --subset <s>_zshift --extends <s> --label '<text>' \
    --min-height 25 --shift-sets '25:4,6,8;30:2,4,6' --probe-shifts 10,12 --write
ml-lidar-lai-subset build --version <v> --subset <s>_zshift --pack
```

* `draft --extends` needs `--min-height`, `--shift-sets` (`'H:d1,d2;H2:...'`, shifts in meters per nominal stand
  height) and `--probe-shifts`. The parent must be built. The seed, salts, thinning percentages and rotation
  angles come from the version's stages. The variants mirror the parent's. The shifted stands are the parent's
  train and val stands with `nominal_height_m >= --min-height`, and the probe stands are its test stands. The
  parent's pack block is restated in the child's spec.
* **Plan.** Each original footprint of a shifted stand gets one shift, drawn from the set of its stand height.
  Each original footprint of a test stand gets one probe shift, drawn from `probe_shifts_m`. Each draw depends only
  on the seed, the salt (`salt` or `probe_salt`) and the footprint id, so a re-run picks the same shifts. A stand
  without a height or a shifted height without a shift set is an error. `zshift_plan.csv` records the plan with
  the columns `split`, `stand_id`, `height_m`, `sample_id`, `zshift_m`, `kind` (`train_val` or `probe`),
  `source_path` and `out_path`.
* **Files.** The build computes the planned files that the version base does not hold yet into the
  `samples_zshift*` kinds, then writes the subset folder. The delta is part of each file name, so subsets that plan
  the same name share the file. A planned file listed in the regeneration oracle must match its row (§4.3). Its
  train and val lists are the parent's lists with the new files of that split appended in sorted order. Its test
  list is the parent's.
* **Probe set.** `probe_files.json` lists the shifted test footprints (`samples_zshift_probe/`). They are in no
  split and serve as a diagnostic of the tall-canopy range. A run evaluates them with
  `splits.output_file: probe_files.json` (§8.2).

The plan of a subset can be inspected without a build:

```bash
python scripts/make_zshift_dataset.py plan --version v2 --subset foliage_max75_zshift --out <plan.csv>
python scripts/make_zshift_dataset.py plan --version v2 --subset foliage_max75_zshift --check   # exit 1 if it differs from zshift_plan.csv
```

### 5.5 Rehearsal with `--out`

`build --out DIR` writes the subset folder into `DIR`, a new folder outside every data root, and only reads the
version. The built spec goes to `DIR/<s>.yaml`, and the spec files in git are not touched. To check the result,
copy `configs/datasets` to a scratch folder, place `DIR/<s>.yaml` there as `<v>/<s>.yaml` (for a z-shift subset
with a stored index order, also `DIR/<s>.index_order.txt.gz`) and run:

```bash
ml-lidar-lai-subset verify --version <v> --subset <s> --subset-dir DIR --specs-root <scratch copy>
```

A z-shift subset whose planned files are not all in the base cannot be built with `--out`.

### 5.6 Interrupted and failed builds

Every in-place writer (stage CLI, `subset build`, in-place pack, `restore`, `version-unfreeze`) runs in a build
session. Before it writes anything, it checks for leftovers of a killed builder, a journal of another build and
records that do not match the tree, and refuses if it finds one. While it runs it keeps the journal
`data/<v>/.build-journal.json`. Builds roll forward only: run the same command again and it resumes. Its own
temporary files are removed and its published outputs adopted. There is no rollback.

```bash
ml-lidar-lai-subset recover --version <v>                  # journal, leftovers, record problems, unrecorded files
ml-lidar-lai-subset recover --version <v> --remove-temps   # also remove temporary files of dead builders
```

`recover` lists unrecorded files and never deletes them. It removes the journal once the records equal the tree
and then reports `consistent`.

**Oracle mismatch.** A regenerated file that differs from its oracle row stops the stage or build with
`differ from the regeneration oracle`. The file is already published at that point, and nothing is recorded yet.
The version then holds published but unrecorded files and the build's journal, and every other build is refused
until both are cleared. A re-run produces the same bytes, so first find the cause. The oracle describes the bytes
of the original code and environment, so a changed environment or changed code is the likely one. Clearing the
files is a manual step:

1. Run `ml-lidar-lai-subset recover --version <v>`. It prints the journal (`key`, `cmd`, `started`) and every
   unrecorded file.
2. Select only the files that are planned outputs of the failed build. These are files of the kind and stands
   named in `cmd`, or files of the z-shift plan for `subset build`. Each must also have a modification time later
   than `started` and a link count of 1 (`stat -c '%y %h %n' <file>`). Leave every other file alone.
3. Remove exactly those files (`rm -f <file>`; they are 0444 files in 0755 folders).
4. Run `recover` again. It reports `consistent` and removes the journal.

### 5.7 Frozen versions and the derived copies of v1

```bash
ml-lidar-lai-subset version-unfreeze --version <v>                          # dry run: what it would write, blockers
ml-lidar-lai-subset version-unfreeze --version <v> --apply --reason '<text>'
```

`version-unfreeze` moves a frozen version to `built`. It writes no payload and no checks file, and the integrity pins
stay. It first rewrites `VERSION.json` (lifecycle, `spec_sha256` and an append-log event with the time, the reason,
the previous lifecycle and who ran it), then only the `lifecycle:` line of `configs/datasets/<v>.yaml`. A rewrite that
would change more than that line is refused. An apply that stopped between the two writes is finished by running the
same command again. Until then every writer refuses the version. The version's subsets stay frozen.

`v1` stores only its original kinds (§4.3). Its derived copies are regenerated as follows:

* Rotated and thinned copies: `ml-lidar-lai-augment-rotate` and `ml-lidar-lai-augment-thin` with
  `dataset: {version: v1}` and `--stands` for the stands needed.
* Shifted copies with their thinned, rotated and probe copies: build a new z-shift subset with the same `zshift`
  block as `v1/foliage_max75_zshift`. It plans the same file names. Its parent's rotated and thinned copies must
  exist first.

Each regenerated file must match its oracle row. Once every entry of a frozen subset's split exists, the split can
be packed (§7).

### 5.8 A scratch version

A scratch version tests other stage settings or stands without touching `v1` or `v2`. `configs/data.yaml` names
`dataset.version: scratch`, which has no spec in git.

1. `export ML_LIDAR_LAI_DATA_ROOT=<scratch>/data ML_LIDAR_LAI_SPECS_ROOT=<scratch>/specs`, both outside the
   repository's `data/` and `configs/datasets/`.
2. Copy `configs/datasets/v2.yaml` to `$ML_LIDAR_LAI_SPECS_ROOT/scratch.yaml`. Set `version: scratch`, a new
   `label`, `lifecycle: draft` and `subsets: []`, and delete `integrity` and `legacy_roots`.
   `contract.upstream.mesh_root` and `scan_root` are the roots the stages read (a stage config that sets them
   must set the same values). Settings
   changed under `contract.stages` must also be changed, or left unset, in the stage configs.
3. Write `$ML_LIDAR_LAI_SPECS_ROOT/scratch/stands.csv` with the header of `configs/datasets/v2/stands.csv`, one
   row per stand, sorted by `stand_id`. Pin its `sha256` and row count `n` under `stands:` in the spec.
4. Run `ml-lidar-lai-subset version-init --version scratch`, then the stages (§5.2) and subset builds.

### 5.9 Driver scripts

| Script | Purpose |
|---|---|
| `scripts/build_v2_datasets.sh` | Verify every built `v2` subset and build every draft one, in the order of the version spec. Options `--dry-run`, `--smoke`. Environment variables `SUBSETS`, `ZSHIFT` (0 skips z-shift subsets), `PACK` (default 1), `OUT`. Logs to `logs/v2_datasets/`. |
| `scripts/build_zshift_dataset.sh` | Verify or build one z-shift subset: `DATA_VERSION` (default `v2`), `DATA_SUBSET` (default `foliage_max75_zshift`), `PACK` (default 1), `OUT` (a rehearsal folder, §5.5), `PY`, `--dry-run`, `--smoke`. Logs to `LOG_DIR` (default `logs/build_zshift/`): `build_zshift_<UTC time>.log` and `build_zshift_latest.log`. |
| `scripts/make_zshift_dataset.py` | `plan`: the plan of a z-shift subset, written to `--out` or compared with its `zshift_plan.csv` (`--check`); writes nothing under `data/`. `compute`: computes the files of an explicit plan CSV into the version base under the version lock. `ml-lidar-lai-subset build` runs both steps. |
| `scripts/v2_datasets.py` | Read-only checks of `v2`: `show` (stands per split and scan run of each stand), `scans` (the scans of a subset are complete), `configs` (the build configurations in `configs/generated/v2/` agree with the specs), `verify` (runs `ml-lidar-lai-subset verify`), `done` (the subset is built from its current spec). |

With `--smoke`, the two shell scripts run on a scratch copy given by `SMOKE_DATA_ROOT` and `SMOKE_SPECS_ROOT`
(§8.3). Ctrl-C or `kill <driver pid>` stops the builder's process group; running the same command again resumes.

## 6. Restoring a published copy

A published copy of a version can leave out the derived sample files and the training stores, which hold most of
the bytes. For `v2`, the originals take 22.0 GB of the 143.0 GB of payload (§2.2), and the stores take another
284.6 GB (§7). Such a copy contains:

* the originals: `filtered_pc/`, `voxels_1m/`, `samples/`;
* every record: `VERSION.json`, `checks/` (including `files.sha256`, which lists the left-out files, and
  `content.jsonl.gz`, their fingerprints), the `subsets/` folders without `zarr/`, and the index files of every
  kind folder;
* optionally `_internal/`. A copy without it keeps its rows in `records.sha256` and still verifies.

The derived files are regenerated from the originals with the package, on any platform; the pinned environment
(§3.5) reproduces them byte for byte:

```bash
ml-lidar-lai-subset restore --version v2 --root <copy>/data                      # dry run: missing, problems
ml-lidar-lai-subset restore --version v2 --root <copy>/data --check-present 20   # read-only sample check
ml-lidar-lai-subset restore --version v2 --root <copy>/data --apply --workers 16
ml-lidar-lai-subset verify  --version v2 --subset <s> --root <copy>/data         # each subset
ml-lidar-lai-subset build   --version v2 --subset <s> --root <copy>/data --pack  # stores of a built subset
```

* **What is restored.** The files of `samples_rotated`, `samples_thinned`, `samples_zshift`, `samples_zshift_probe`,
  `samples_zshift_rotated` and `samples_zshift_thinned` that `checks/files.sha256` lists and the tree lacks. The
  recipe comes from the file name and the version contract. A shifted file must be named by the `zshift_plan.csv`
  of a z-shift subset, and a shifted copy is regenerated before its thinned and rotated copies. Originals are
  never restored. The thinning seed of each file comes from the version's stage seed. The NPZ writer produces
  deterministic bytes, so equal arrays give equal files.
* **Acceptance.** A regenerated file is published if its bytes have the listed size and sha256 (level `bytes`), or,
  when they differ, if its arrays match its fingerprint in `checks/content.jsonl.gz` (`ml_lidar_lai.data.content`):
  level `content` for the same arrays in other compressed bytes, level `equivalent` for the same names, dtypes,
  shapes and integer and string arrays with every float value, minimum, maximum and weighted sum within a relative
  2^-20 of the recorded one (about eight float32 rounding steps). This bounds the changes a regeneration on another
  platform can bring; it does not bound each single coordinate. `--exact` accepts only `bytes`. Anything else
  stops that stand, and nothing is published under that name. A re-run resumes. The command never overwrites,
  deletes or touches a present file. It adds the event `restore` to `VERSION.json` with the counts per level. A
  file accepted by its content is recorded with its new size and sha256 in `checks/files.sha256`;
  `checks/restored_by_content.tsv` keeps its listed and new size and sha256, its level and its largest relative
  deviation, and the integrity block of the version spec in the specs root follows the new pins. With only `bytes`
  the checks files stay unchanged.
* **Content record.** `ml-lidar-lai-subset record-content --version V` writes `checks/content.jsonl.gz` once, from
  the complete version: one line per listed derived file with its size, sha256, content hash and per array the
  dtype, shape and the exact hash, the values or the statistics (v2: 88,203 files). A copy without it restores
  only byte-identical files.
* **Refusals.** A sealed version, another build's journal, and records that do not match the tree beyond the
  restorable files. Without a content record (or with `--exact`), each call, the dry run included, also refuses an
  environment that differs from the pins unless `--allow-env-drift` is given (§3.5).
* **Options.** `--dry-run` (the default) or `--apply`. `--workers N` (default 1). `--check-present N|all` (read-only:
  regenerate N random present files per kind, or all of them, in memory and check them as a restore does).
  `--sample-seed S` (default 0) seeds that choice. `--exact` (bytes only).
* **Afterwards.** `verify` compares the copy with the specs in `configs/datasets/`. A copy of another state of the
  version needs the matching specs (`--specs-root`). Pack a rule subset before its z-shift subset, so that the
  z-shift subset's test store becomes a hard-linked twin of the parent's (§7).

`v1` lists its derived copies only in the regeneration oracle, not in `checks/files.sha256`, so `restore` does not
apply to it (§5.7).

## 7. Training stores

A training store packs the NPZ files of one split, in list order, into a single Zarr store with a CSR-style point
layout. Training reads it by random access (`data.storage: zarr`). `data.storage: npz` reads the same lists from
the NPZ files in the same order. The choice of backend is explained in `docs/DESIGN.md` §10.

* **Location.** `data/<v>/subsets/<s>/zarr/<split>/store.zarr`, with `store_info.json` beside it.
* **Parameters.** The subset spec's `pack` block: `chunk_samples: 256`, `chunk_points: 1000000`, Blosc `zstd`
  level 3 with byte shuffle, string arrays `zstd` level 0, and the profile geometry `n_z: 25`, `max_height_m: 50`,
  `prediction_size_z_m: 2`. The pack parameters are part of the subset. `draft` writes these values and takes the
  profile geometry from the version's samples stage.
* **Sidecar.** `store_info.json` records the version, subset and split, the list it packs (`n`, sha256), the
  subset spec hash, the pack parameters, the store attributes and the store's file count, bytes and
  `content_sha256`. The trainer checks every store against its sidecar and the subset's list (same version, subset
  and split, same list sha256, same sample count). It also checks every list it reads against the pins in
  `subset.json`.
* **Twin stores.** A z-shift subset's test list equals its parent's. When the parent's test store exists with the
  same list and pack block, the child's test store is made of hard links to it and takes no extra space.
* **Immutability.** An existing store is never replaced or appended to. A frozen version is never packed in place. A
  frozen subset gets a store only for a split without one, once every entry of that split exists.
* **Records.** `store_info.json` is a record in `checks/records.sha256`. The files inside a store are in neither
  checks file. They are covered by `content_sha256` and re-hashed by `verify --stores`.

Packing runs through `ml-lidar-lai-subset build --pack` (a newly built subset, or a built one without a `zarr/`
folder) or through `ml-lidar-lai-pack-zarr --config <config with dataset: {version, subset}>`. Both hold the version
lock and record the new sidecars. `ml-lidar-lai-pack-zarr --out DIR` writes a verification copy into a new folder
outside every data root. The packer options are described in `docs/WORKFLOW.md` §9.

| Subset | Stores | GB |
|---|---|---|
| `v2/foliage_max75` | train, val, test | 52.4, 9.1, 6.5 |
| `v2/foliage_max75_zshift` | train, val, test (twin of the parent's) | 77.1, 15.4, (6.5) |
| `v2/all_stands_zshift` | train, val, test | 93.8, 19.7, 10.7 |
| `v2/all_stands` | test (twin of the child's) | (10.7) |

Sizes are the `files.bytes` of each `store_info.json`. Values in parentheses are hard-linked twins and count once.
The `v1` subsets have no stores.

## 8. Data root and dataset resolution

### 8.1 Roots

| Root | Resolution order |
|---|---|
| Data root | `dataset.root` in the config (`--root` for `ml-lidar-lai-subset`), else `$ML_LIDAR_LAI_DATA_ROOT`, else `<repo>/data` |
| Specs root | `--specs-root`, else `$ML_LIDAR_LAI_SPECS_ROOT`, else `<repo>/configs/datasets` |

A version is `<data root>/<v>/`, and its spec is `<specs root>/<v>.yaml`. A data root and its specs root belong
together: a builder checks that the spec files agree with `VERSION.json`.

### 8.2 Dataset in a config

A config names its data as

```yaml
dataset:
  version: v2
  subset: foliage_max75_zshift   # training, evaluation and baselines; stage CLIs need only the version
  # root: <data root>            # optional, see §8.1
```

The stage configs include `configs/data.yaml` (`data_config`), which sets `dataset.version: scratch` (§5.8). A
training, evaluation or baseline run reads `data/<v>/subsets/<s>/splits.json`, or `probe_files.json` when
`splits.output_file: probe_files.json`, and the stores in `zarr/<split>/`. Entries are resolved against
`data/<v>/`. A config may also carry `dataset_definition.lists` (list pins) and
`dataset_definition.subset_spec_sha256`. The run checks them against the data it resolved, so that a different
data root cannot pass with other data. A config without `dataset` and with an `output_root` outside the layout
keeps its literal paths, and its lists are not checked. `ml-lidar-lai-make-splits` serves such folders and refuses
the layout (`docs/WORKFLOW.md` §7).

### 8.3 Smoke and test runs

A run with `ML_LIDAR_LAI_SMOKE=1` (or `true`, `yes`), and any run under pytest, is a smoke run. A smoke run refuses
to write into the repository data root and into the specs in git. Point it at scratch copies with
`ML_LIDAR_LAI_DATA_ROOT` and `ML_LIDAR_LAI_SPECS_ROOT`. The driver scripts' `--smoke` mode exports these variables
from `SMOKE_DATA_ROOT` and `SMOKE_SPECS_ROOT`.

### 8.4 Archived run configs

The archived configs in `runs/<exp>/config_resolved.yaml` and in `configs/generated/` name their data by an
`output_root` folder name. The loaders map these names, read-only, to a version and subset
(`ml_lidar_lai.data.layout.map_legacy_path`). Lists, indexes and stores map into the subset folder, per-stand files
into the version's kind folders, and other record files into `_internal/records/<name>/`. Writers refuse these
names.

| Name in archived configs | Version / subset | Run name prefix |
|---|---|---|
| `new_all_stands` | `v1/all_stands` | `new_allstands_` |
| `new_deciduous` | `v1/deciduous` | `new_deciduous_` |
| `new_foliage_max75` | `v1/foliage_max75` | `new_foliage_max75_` |
| `new_foliage_max75_zshift` | `v1/foliage_max75_zshift` | `new_foliage_max75_zshift_` |
| `v2_all_stands` | `v2/all_stands` | none |
| `v2_foliage_max75` | `v2/foliage_max75` | none |
| `v2_all_stands_zshift` | `v2/all_stands_zshift` | `v2_allstands_zshift_` |
| `v2_foliage_max75_zshift` | `v2/foliage_max75_zshift` | `v2_foliage_max75_zshift_` |

## 9. Real data (ECOSENSE)

The models are evaluated on real UAV LiDAR of the ECOSENSE forest (docs/DESIGN.md §9). The data live in
`data/validation/ecosense/`, are read-only inputs of the evaluation stages (docs/WORKFLOW.md §13) and are not
versioned like the synthetic data.

### 9.1 Site and acquisition

The ECOSENSE forest is a research site of the University of Freiburg near Ettenheim (site MID015). The stand is
mixed and dominated by European beech; Douglas fir, Norway spruce and silver fir are among the other species.

The UAV LiDAR was acquired with a DJI Zenmuse L2 on a DJI Matrice 300 at 60 m above ground, with a non-repetitive
scan pattern, parallel flight lines 13.68 m apart and 5 m/s flight speed, on 38 dates between 2024-04-30 and
2026-06-23. Each date consists of two flights over adjoining areas, flown back to back with identical settings; they
are merged before the cubes are clipped (upstream of this repository).

### 9.2 Reference positions

Field references are taken at 24 reference positions with the IDs `LT11` to `LT14`, `LT21` to `LT24`, …, `LT61` to
`LT64`. At each position a litter trap collected the leaf fall, and a hemispherical photograph was taken over the
trap at every emptying. The measurement protocol is described in Lotz et al. (2026), *Biogeosciences* 23,
1949–1963, doi:10.5194/bg-23-1949-2026.

| Group | Positions |
|---|---|
| deciduous (15) | LT11, LT13, LT14, LT23, LT24, LT33, LT34, LT41, LT44, LT51, LT52, LT53, LT61, LT62, LT63 |
| mixed/coniferous (9) | LT12, LT21, LT22, LT31, LT32, LT42, LT43, LT54, LT64 |

`ecosense.litter_traps` in `configs/ecosense.yaml` lists all 24 positions (sample extraction), `eval.litter_traps`
the 15 deciduous positions (evaluation). The 9 mixed/coniferous positions are scored by the scripts of
docs/WORKFLOW.md §13.8 with the references of §9.5.

### 9.3 Input files

| Input | Configuration keys | Content |
|---|---|---|
| LiDAR cubes | `ecosense.cubes_root` (`data/validation/ecosense/cubes_littertraps_ext28`), `ecosense.cube_filename_template` (`{lt}_cube.laz`) | `clipped_cubes_YYYY_MM_DD/<LT>_cube.laz`, 38 dates × 24 positions = 912 LAZ files (LASzip-compressed LAS 1.2, point format 3, with `return_number`, `number_of_returns`, `scan_angle_rank`). Each is a 28 × 28 m horizontal clip centered on one position, with the full height range and absolute elevations (no vertical clip, no ground normalization). The date is parsed from the folder name. |
| Position coordinates | `ecosense.coordinates_csv` (`data/validation/ecosense/positions/coordinates_LT.csv`), `coordinates_csv_crs` (`EPSG:4326`), `coordinates_csv_{name,lon,lat}_col` (`Name`, `Longitude`, `Latitude`) | trap centers in WGS 84 longitude/latitude, reprojected with pyproj to `ecosense.cubes_crs` (`EPSG:25832`). The height columns of the file are not used. |
| Digital terrain model | `dtm.path` (`data/validation/ecosense/dtm/DTM_MID015_c0.1_transformed_interpolated.tif`), `dtm.crs` (null: read from the GeoTIFF) | 0.1 m GeoTIFF DTM of the site |
| LT-LAI, DHP-LAI | `eval.ground_truth_csv` (`data/validation/ecosense/reference/LT_results.csv`) | long table with columns `plot`, `date`, `DHPLAI`, `LTLAI`; 24 positions × 8 campaigns from 2024-09-20 to 2024-12-16 |
| HDHP-LAI | `eval.longterm_dhp.csv` (`data/validation/ecosense/reference/LAI_woody_corrected_20260909.csv`), `eval.longterm_dhp.id_col` (`ID`) | wide table, one row per position (lowercase IDs, upper-cased when read) and one column per campaign (`YYYYMMDD`); 23 campaigns from 2024-09-20 to 2026-05-12. Leaf-only LAI at the deciduous positions (the woody part is removed upstream), plant area at the mixed/coniferous positions. |
| Harmonized PAI | read by `scripts/make_table_trap_groups.py` | `data/validation/ecosense/reference/ECOSENSE_PAI_NEW.csv`, the same campaigns as plant area index with the woody part included; used only for the mixed/coniferous offsets (§9.5) |

The reference CSVs, the coordinates and the DTM are read-only copies; `SHA256SUMS` in each of `reference/`,
`positions/` and `dtm/` holds their checksums (`sha256sum -c SHA256SUMS`). The paths in `configs/ecosense.yaml` are
relative to the repository root.

The cubes are read with laspy and its `lazrs` backend. LAZ compression is lossless: a cube decompressed to LAS (e.g.
`laszip`, `pdal translate`) holds the same points, and a `cube_filename_template` that names `.las` files gives the
same samples.

The sample folders are derived from the cubes, the coordinates and the DTM. A copy can therefore hold the cubes, the
coordinates, the DTM, the reference CSVs and the records of the two sample folders
(`files.sha256`, `records.sha256`, `env.json` and the indexes) without the samples, and restore them with
`ml-lidar-lai-ecosense-restore` (docs/WORKFLOW.md §13.10).

The headers of the cubes and the DTM declare EPSG:32632 (WGS 84 / UTM 32N). The configuration treats the cubes
as EPSG:25832 (ETRS89 / UTM 32N, `ecosense.cubes_crs`), and the stored samples carry the positions in it
(`lt_easting`, `lt_northing`, docs/WORKFLOW.md §13.2). pyproj's default transformation takes the two datums as
identical, so the two projections of a position differ by about 0.1 mm at the site. For DTM lookups, cube
coordinates are transformed from `ecosense.cubes_crs` to the DTM CRS in the same way. A data or code publication
states EPSG:32632, the CRS the files declare.

### 9.4 Reference series

The evaluation prepares each reference series before it pairs it with the predictions.

**LT-LAI and DHP-LAI** (short-term track, from `eval.ground_truth_csv`):

1. `eval.exclude_dates` removes the listed campaign dates from one series before any derived quantity is computed;
   keys `HDHP`, `DHPLAI`, `LTLAI` (aliases `HDHPLAI`, `longterm`, `DHP`, `LT`, `litter`), or a plain list for all
   three series. The configuration excludes the HDHP campaign of 2025-06-18 (faulty camera settings); the
   configured HDHP file holds no value for that date, and the exclusion also applies to the PAI file of §9.5.
2. `eval.dhp_offleaf_subtract` (`enabled: true`, `reference_date: 2024-12-16`) subtracts each position's DHP-LAI on
   the reference date from all its DHP-LAI values (clipped at 0), so that the leaf-off DHP-LAI is zero. LT-LAI is
   not changed.
3. The series are restricted to `eval.litter_traps` and `eval.date_range`.
4. `eval.ground_truth_interpolation` (`enabled: true`, `extrapolate: false`, `max_gap_days: null`) interpolates each
   position's series linearly in calendar time to the flight dates. Flights before the first or after the last
   campaign of a position get no reference; `max_gap_days` would leave flights between campaigns further apart than
   that number of days unscored. With `enabled: false`, predictions and references are joined on identical dates.

**HDHP-LAI** (long-term track, `eval.longterm_dhp.enabled: true`):

1. The wide table is read; `eval.exclude_dates.HDHP` and `series_end` (null: no truncation) are applied.
2. `woody_subtract: false` takes the values as leaf-only LAI and subtracts nothing, so `HDHP_sub` equals `HDHP_raw`
   (clipped at 0) and `woody_min` is 0. `period_splits` (2025-04-01, 2026-03-15) assign each campaign to a growth
   period (`period`). With `woody_subtract: true` the loader subtracts each position's minimum per growth period
   instead, and `incomplete_period_baseline: previous` reuses the previous period's minimum for a period that has not
   reached its leaf-off minimum; §9.5 uses this to derive the offsets of the mixed/coniferous positions.
3. The series is interpolated to the flight dates inside `eval.longterm_dhp.date_range`, with its own
   `ground_truth_interpolation` block (same keys and meaning as above).
4. The predictions are scored against `HDHP_sub`: `longterm_dhp.uncalibrated.model_vs_HDHP` and
   `longterm_dhp.uncalibrated.per_lt` in `summary.json`, and the long-term figures. This is the HDHP-LAI score that
   `scripts/summarize_results.py` collects.
5. In addition, a slope through the origin rescales the series onto the short-term references: `HDHPLAI` = s ×
   `HDHP_sub`, with s fitted against `calibration.target` (`DHPLAI`) over `calibration.overlap` (2024-09-20 to
   2024-12-18), pooled over all evaluated positions. Its scores are `longterm_dhp.model_vs_HDHP` and
   `longterm_dhp.per_lt`, its fit is `longterm_dhp.calibration`, and its pairs are
   `predictions_vs_harmonized_dhp.csv`; no figure uses it.

### 9.5 References at the mixed/coniferous positions

The references at the 9 mixed/coniferous positions differ from those of §9.4:

- **HDHP-LAI.** The HDHP file carries plant area at these positions, because the leaf-off minimum under evergreen
  crowns still contains foliage. The season's mean leaf-off minimum of the 15 deciduous positions is subtracted
  instead: 0.34 for 2024/25 and 0.58 for 2025/26, reused for the 2026 campaigns. The minima come from
  `ECOSENSE_PAI_NEW.csv` with `woody_subtract: true` (§9.4). Source:
  `runs/summary/exp21_23/trap_groups/table_leafoff_offsets.csv`.
- **DHP-LAI.** The mean of the 15 deciduous offsets on 2024-12-16 (0.54) is subtracted, in place of the position's
  own value. Source: the same table.
- **LT-LAI.** Not scored, because needle litter is not converted to leaf area.
