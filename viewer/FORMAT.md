# LAI canopy viewer: data contract (format_version 1)

This file is the contract between the Python side of the viewer (sources, catalog, server,
export) and the browser viewer (`web/`). `lai_viewer/fmt.py` writes and reads the binary part;
everything else is JSON as described here. The `provenance` blocks are informational: the
browser viewer does not show them.

## 1. Cache layout

```
<cache>/                          viewer/cache/ by default (LAI_VIEWER_CACHE or --cache); not tracked
  items/<item_id>/
    manifest.json                 written last: its presence marks the item as ready
    points_000.bin ...            point chunks in random point order (§2.6)
    grids.bin                     float32 footprint grids (§2.6)
  items/.<item_id>.part-<pid>/    an item being written (never listed as an item)
  items/.<item_id>.old-<pid>/     a replaced item while its rebuild moves into place
  static/ecosense/<LT>.npz        date-invariant DTM geometry of one litter trap
  static/ecosense/<LT>.json       its metadata, written last (lai_viewer/ecosense_static.py)
```

Item ids use only `[A-Za-z0-9_.-]`, never start with a dot, and have at most 200 characters:

| Id | Item |
|---|---|
| `syn-v2-<stand_id>` | a synthetic test stand of the v2 scans (10 ns pulse) |
| `eco-<LT>-<YYYY-MM-DD>` | an ECOSENSE reference position on one LiDAR acquisition date |
| `demo-<name>` | procedural test data (listed only when the demo source is named: `--sources demo` or `LAI_VIEWER_SOURCES=demo`) |

The `v2` of a synthetic id is the data version of the stand's scans (`data/v2/`).

## 2. manifest.json

`fmt.ItemWriter` writes these keys (a source does not set them): `format_version`, `item_id`,
`points` and `grids` (§2.6), `size_bytes` (bytes of the point chunks and the grids file) and
`created` (unless the source sets it). A source must provide `kind`, `label` and `grid`; the
other keys are optional:

| Key | Type | Meaning |
|---|---|---|
| `kind` | str | `synthetic`, `ecosense` or `demo` |
| `label` | str | full name |
| `short_label` | str | compact name |
| `subtitle` | str | one line of context |
| `description` | str | plain text for the info panel |
| `frame` | obj | `{name, units: "m", z_up: true, description, origin_world, crs}`; viewer coordinates = world coordinates − `origin_world`. Synthetic: `origin_world` and `crs` are null (a local stand frame). ECOSENSE: `origin_world` = [easting, northing, DTM elevation at the trap], `crs` = `"EPSG:25832"`, plus `crs_note` and `vertical_note` |
| `bounds` | obj | `{min: [x, y, z], max: [x, y, z]}` of everything drawable; on ECOSENSE including the empty tops of the 50 m profile columns. The viewer frames the camera on the points and the canopy instead |
| `grid` | obj | `fmt.GridSpec.meta()`: `x0, y0, nx, ny, cell, nz, dz, ground`, optionally `raster_z` (§2.3b) |
| `mask` | str | name of a grid array `[ny, nx]`: 1 = footprint with predictions, 0 = none |
| `layers` | list | the profile layers (§2.1) |
| `default_layer` | str | the layer shown first (§2.1) |
| `compare_default` | str or null | the layer of the left half of the compare view (§2.1) |
| `values` | obj | per-item values (§2.2) |
| `markers` | list | §2.3 |
| `terrain` | obj | ECOSENSE: the terrain surface (§2.3b) |
| `extra_grids` | list | synthetic: finer voxel sources (§2.4) |
| `info` | list | `[[label, value], ...]`: rows of the info panel (strings) |
| `provenance` | obj | generator, git commit, input files, checks, notes |

`grid.ground` is `{"mode": "constant", "z": <float>}` (synthetic: z = 0) or
`{"mode": "per_cell", "array": "<grid array [ny, nx]>"}` (ECOSENSE: `ground`, the footprint's
lowest DTM elevation in its 6 m × 6 m context window, relative to the trap). Bin k of cell
(ix, iy) spans [g + k·dz, g + (k + 1)·dz) with g the cell's ground.

### 2.1 Layers

One entry per profile source (the LAI label or a model), all on the item's grid:

```json
{"id": "exp21", "kind": "model",
 "label": "PointNet++", "short": "PointNet++",
 "group": "raw-point encoder", "group_label": "Raw-point encoders",
 "tier": 1, "tier_label": "",
 "series": "exp21_23", "series_label": "The paper's models", "counterpart": null,
 "color": "#3a6ea5",
 "training_dataset": "v2_foliage_max75", "returns": true,
 "profile": "profile:exp21",
 "total": "total:exp21",
 "mean_total": 3.81,
 "item_value": 3.81,
 "held_out": null,
 "calibration": {"slope": "...", "intercept": "...", "target": "HDHP-LAI", "n": 600,
                 "description": "...", "source": "..."},
 "notes": "Trained only on synthetic stands: ...",
 "provenance": {"profiles": "runs/ecosense_profiles/exp21/profiles_deciduous.npz", "...": "..."}}
```

| Key | Meaning |
|---|---|
| `id` | layer id: a model key of `lai_viewer/registry.py`, or `truth` |
| `kind` | `model` or `truth` |
| `label`, `short` | display names |
| `group`, `group_label` | model group (`registry.GROUPS`): gap-fraction baseline, hand-crafted features, raw-point encoder, fusion |
| `tier`, `tier_label` | the model's place in the paper: 1 main text, 2 appendix, 3 side experiment. The badge `tier_label` is empty for every tier (the paper has no tiers) |
| `series`, `series_label` | the model series (§3); `""` for layers that belong to every series |
| `counterpart` | the model of the same role in another series (below); null for every model of the registry |
| `color` | `#rrggbb` |
| `training_dataset` | the training-dataset key of `registry.DATASETS` whose test split decides where the model is listed |
| `returns` | whether the model uses the LiDAR return channels |
| `profile` | grid array `[ny, nx, nz]`: partial LAI per height bin |
| `total` | grid array `[ny, nx]`: total LAI per footprint (what the total LAI layer shows) |
| `profile_raw` | Random Forests only: grid array of the unscaled profile forest |
| `mean_total` | mean of `total` over the mask cells |
| `item_value` | ECOSENSE: the cylinder value of the model's series summary (below) |
| `held_out` | synthetic: true (the stand is in the model's test split); ECOSENSE: null |
| `stats` | synthetic: `{bias, mae, rmse, r2_1to1, n, description}` of the footprint totals against the LAI label, over the original test footprints of this stand (not the metrics of the paper); the viewer computes the bias and MAE of its table from the grids |
| `calibration` | ECOSENSE: §2.3b |
| `notes` | plain text: training data, height shift and LAI cap, return channels, how the total relates to the profile |
| `provenance` | input files and checks |

For neural models `total` is the sum of the profile (to float rounding). Random Forests predict
the total and the profile with two separate forests: `total` is the total forest, and `profile` is
the profile forest rescaled per footprint so that its sum equals `total` (all zeros where the
unscaled profile sums to 0). The viewer derives the error layers (model − label) itself.

The synthetic truth layer has `id: "truth"`, `kind: "truth"`, `label: "LAI label"`, `profile:
"profile:truth"`, `total: "total:truth"`, `mean_total`, `notes` and `provenance`, and no series.

**Series.** Every model layer names its series (`registry.SERIES`, in display order; series and
tier are independent). The registry holds one series:

| `series` | `series_label` | Models | ECOSENSE values | Synthetic values |
|---|---|---|---|---|
| `exp21_23` | The paper's models | exp21, exp21b, exp21c, exp21d (tier 1); exp21a, exp21e–g (tier 2); exp23, exp23b, exp23d (tier 3, without return information); exp22, exp22b, exp22d (tier 3, trained on the full stand set) | `runs/summary/exp21_23/trap_groups/` | `runs/v2_foliage_max75_zshift_*`, `runs/v2_allstands_zshift_*` |

The synthetic values are the run's `eval/` folder (Random Forests: `random_forest/eval/`).

`counterpart` names the model of the same role in another series. When the shown series changes,
the viewer carries the shown layer into the new series: the layer itself when it belongs there,
else its counterpart, else the first layer of the new series (manifest order) that names the
same counterpart; a calibrated display layer `cal:<id>` follows its base layer. With one series,
no model names a counterpart (null). The LAI label, the field references and the gap fraction
belong to every series. Layers are in registry order.

`training_dataset` is the key of the test split: the exp21 and exp23 layers carry
`v2_foliage_max75`, the exp22 layers `v2_all_stands`. Their z-shift training data have the same
test split; `provenance.training_data` names the z-shift subset folder
(`data/v2/subsets/foliage_max75_zshift`, `data/v2/subsets/all_stands_zshift`), and a synthetic
manifest's `provenance.inputs.splits` also lists that subset's `splits.json`.

A synthetic manifest's `provenance.inputs` names the files of the dataset resolver
(`dl_lidar_lai.data.layout`; `docs/DATA.md` §8): the subsets' `data/<version>/subsets/<subset>/splits.json`
and the version's base files `data/<version>/filtered_pc/<stand>/combined_points_classified_zmin1m.las`,
`data/<version>/samples/<stand>` (also the truth layer's `provenance.samples`),
`data/<version>/voxels_1m/<stand>/<stand>.zarr` and `data/<version>/voxels_1m/stands_index.csv`.
Paths are relative to the repository, or absolute when `DL_LIDAR_LAI_DATA_ROOT` puts the data
elsewhere.

`default_layer` is the Feature-MLP of the item's models: exp21d, else exp22d (the test stands of
the full stand set). Without one, a synthetic stand takes the PointNet++ (exp21, else exp22), else
its first neural model, else `truth`; an ECOSENSE item takes its first layer. `compare_default` is
`truth` on synthetic stands and the PointNet++ on ECOSENSE (exp21, else exp22; null without one).
The viewer maps both to the shown series through `counterpart`.

`item_value` (ECOSENSE) is the model's value for the reference position and date: the column
`model_LAI` of `predictions_per_lt_date/<key>.csv` in the summary of the model's series. The source
checks it against the mean of the footprint totals (tolerance 1e-3).

### 2.2 Values (per-item scalars)

ECOSENSE:

```json
{"cylinder": {"radius_m": 10.9, "n_footprints": 109, "note": "..."},
 "references": [{"key": "HDHP", "label": "HDHP-LAI", "value": 4.12, "interpolated": true,
                 "main_text": true, "description": "...", "source": "..."},
                {"key": "DHP", "...": "..."}, {"key": "LT", "...": "..."}],
 "baselines":  [{"key": "plot_gap", "label": "Gap fraction", "value": 3.20, "color": "#c1553f",
                 "pai_eff": 2.95, "calibration": {"...": "..."}, "description": "...",
                 "source": "..."}],
 "date_info":  {"period": "2025/26", "month_class": "May-Sep", "deciduous_mean_hdhp": 4.3,
                "note": "..."}}
```

`value` is null when the reference has no value on that date; `interpolated` is then null too,
and false only on a campaign date of that reference. `main_text` is true for HDHP-LAI. The gap
fraction carries a `calibration` of the same shape as the layer calibration (§2.3b), so calibrated
models can be compared with the calibrated gap fraction. `date_info` describes the date (`period`
of the HDHP-LAI series, `month_class`, the mean HDHP-LAI of the deciduous positions). Synthetic
items have `"references": []` and `"baselines": []`.

### 2.3 Markers

```json
{"type": "tree",   "x": 2.0, "y": -2.0, "label": "oak", "fid": 2}
{"type": "trap",   "x": 0.0, "y": 0.0, "z": 0.0, "label": "LT11 litter trap"}
{"type": "circle", "x": 0.0, "y": 0.0, "z": 0.0, "r": 10.9, "label": "canopy cylinder (radius 10.9 m)"}
```

Synthetic stands carry one `tree` marker per grown tree (stem position, species); ECOSENSE items a
`trap` and a `circle` marker.

### 2.3b Geometry and calibration extras

- `grid.raster_z`: name of a grid array `[ny, nx]` with the z of each total LAI cell (ECOSENSE:
  the mean terrain of the footprint). Default: the cell's ground.
- `terrain`: `{"label": "Terrain", "grid": {"x0", "y0", "nx", "ny", "cell"}, "array": "<grid
  array [ny, nx]>"}`: terrain heights at the grid nodes (x0 + i·cell, y0 + j·cell), drawn as a
  surface (ECOSENSE: 45 × 45 nodes at 0.5 m).
- Layer `profile_raw` (Random Forests): the unscaled output of the profile forest.
- Layer `calibration` (ECOSENSE): `{"slope", "intercept", "target": "HDHP-LAI", "n",
  "description", "source"}`. Calibrated cylinder value = slope · `item_value` + intercept: the
  in-sample ordinary least squares fit over all `n` trap-dates, from the `results_groups_long.csv`
  of the model's series (row `trap_group=all`, `target=HDHP`, `woody_variant=mean (primary)`;
  `source` names the file). It is defined for the cylinder value only. The viewer derives the
  display layer `cal:<id>` by scaling the whole layer (every footprint and bin) by
  f = (slope · V + intercept) / V with V = `item_value`, and f = 0 when the calibrated value is
  ≤ 0, so the profile keeps its shape and the mean of the footprint totals equals the calibrated
  cylinder value. Calibrated values are shown only in their own labeled rows and lines, never
  mixed with uncalibrated ones in one comparison.
- Point attribute `rgb`: (0, 0, 0) means "no color" and is drawn in a neutral gray.

### 2.4 Extra grids

```json
[{"id": "truth_1m", "label": "LAI label (1 m voxels)", "description": "...",
  "grid": {"x0": ..., "y0": ..., "nx": ..., "ny": ..., "cell": 1.0, "nz": ..., "dz": 1.0, "ground": {...}},
  "profile": "profile1m:truth"}]
```

Finer voxel sources with their own grid, shown as an extra partial LAI source (synthetic: the LAI
label on the stand's 1 m voxel grid).

### 2.5 Point attributes

| Name | Kind | Items | Meaning |
|---|---|---|---|
| `height` | scalar 0–50 m | all | height above ground (synthetic: z of the stand frame; ECOSENSE: Z − DTM, clipped to 0–50 m) |
| `material` | category: 1 leaf, 2 woody parts and fruits | synthetic | the plant part hit (LAS `class_material`) |
| `tree` | category 1..n | synthetic | the tree (LAS `class_fid`); the category names carry the species |
| `species` | category | synthetic | species code → name (LAS `class_species`) |
| `return_number` | category | all | |
| `number_of_returns` | category | all | |
| `amplitude` | scalar | synthetic | log10 of the HELIOS++ amplitude, stretched over the stand's 1st–99th percentile |
| `intensity` | scalar | ECOSENSE | LAS intensity, stretched over the 1st–99th percentile of the point cloud |
| `rgb` | rgb | ECOSENSE | true color of the camera |
| `ground` | flag: 0 kept, 1 removed | ECOSENSE | removed by the ground removal of the model input |

The viewer offers every attribute of the manifest; an unknown name falls back to its `kind`.

### 2.6 Points and grids blocks

`points` (written by `ItemWriter.write_points`):

```json
{"count": 2651057, "order": "shuffled", "seed": 123,
 "position": {"encoding": "uint16", "min": [x, y, z], "scale": [sx, sy, sz], "max": [x, y, z]},
 "attributes": [{"name": "height", "label": "Height above ground", "kind": "scalar", "components": 1,
                 "dtype": "uint8", "value_range": [0.0, 50.0], "unit": "m", "description": "..."}],
 "chunks": [{"file": "points_000.bin", "count": 1000000, "bytes": 14000000,
             "offsets": {"position": 0, "height": 6000000, "rgb": 7000000, "...": "..."}}]}
```

The points are shuffled once (seeded) before they are written, so every prefix of the point list
is a uniform random subsample and the viewer can stop loading at any point budget. A chunk holds
at most 1,000,000 points in planar sections, each starting at a 4-byte aligned offset: `position`
as little-endian uint16 `[n, 3]` (xyz = min + q · scale), then each attribute as uint8 `[n, c]` (c = 3 for
`rgb`, else 1). Attribute kinds: `category` and `flag` (integer codes with names in `categories`,
optional `colors`), `scalar` (0–255, linear in `value_range`), `rgb`. A copy with fewer points
(export, preview) adds `full_count`, the number of points before the cut.

`grids`: `{"file": "grids.bin", "bytes": N, "arrays": {name: {"offset", "shape", "dtype":
"float32"}}}`. All arrays are little-endian float32 in C order at 4-byte aligned offsets: profiles
`[ny, nx, nz]`, rasters `[ny, nx]`; NaN = no value. Cell (ix, iy) spans
[x0 + ix·cell, x0 + (ix + 1)·cell) × [y0 + iy·cell, y0 + (iy + 1)·cell). Array names: `mask`,
`profile:<id>`, `total:<id>`, `profile_raw:<id>`; synthetic also `profile:truth`, `total:truth`
and `profile1m:truth`; ECOSENSE also `ground`, `raster_z` and `terrain`.

## 3. Catalog

`GET api/catalog` in server mode, `catalog.json` in static mode.

```json
{"version": 1, "mode": "server", "title": "LAI canopy viewer",
 "groups": [{"key": "eco-deciduous", "label": "ECOSENSE · deciduous positions (15)", "kind": "ecosense",
             "description": "...", "citations": [{"role": "Point clouds", "text": "...", "doi": "10..."}]}],
 "items": [{"id": "eco-LT11-2025-08-07", "kind": "ecosense", "group": "eco-deciduous",
            "label": "ECOSENSE · LT11 · 2025-08-07", "short_label": "LT11 · 2025-08-07",
            "subtitle": "...", "tags": ["..."], "search": "...", "sort_key": ["LT11", "2025-08-07"],
            "est_seconds": 6.2, "est_bytes": 40000000,
            "meta": {"trap": "LT11", "date": "2025-08-07", "canopy_group": "deciduous", "...": "...",
                     "model_keys": ["exp21d", "exp21b", "...", "exp22"],
                     "series_models": {"exp21_23": ["exp21d", "exp21b", "...", "exp22"]}},
            "status": "ready", "size_bytes": 48211234, "created": "2026-11-19T17:30:00",
            "missing_models": []}],
 "series": [{"key": "exp21_23", "label": "The paper's models", "short": "paper",
             "description": "...", "default": true, "models": ["exp21d", "exp21b", "...", "exp22"]}],
 "models": {"exp21": {"label": "PointNet++", "short": "PointNet++", "group": "raw-point encoder",
                      "group_label": "Raw-point encoders", "tier": 1, "tier_label": "", "color": "#3a6ea5",
                      "kind": "ckpt", "training_dataset": "v2_foliage_max75", "series": "exp21_23",
                      "series_label": "The paper's models", "counterpart": null},
            "plot_gap": {"label": "Gap fraction", "kind": "plot_gap", "series": "", "...": "..."}}}
```

| Key | Meaning |
|---|---|
| `version`, `mode`, `title` | catalog version 1; `server` or `static`; the page title |
| `groups` | the groups that hold at least one listed item, in source order: `syn-<training-dataset key>` (e.g. `syn-v2_foliage_max75`), `eco-deciduous`, `eco-mixed_conifer`, `demo` |
| `items` | the catalog entries of `sources/base.py`, plus status, size, creation time and `missing_models` |
| `series` | the listed model series with at least one model, in display order |
| `models` | registry metadata of every listed model and the gap fraction |
| `warnings` | server mode only, when a source could not be loaded or listed |
| `generated` | `export` only: the time of the export |
| `default_item`, `preview` | public exports only (below) |
| `data_base` | the full version only: where its data sets lie (below) |

- `groups[].citations` (optional): the data references of a group, `[{"role", "text", "doi"}]`.
  The viewer shows one row per entry in the info panel of every item of the group: `role` as the
  label, `text` and `doi:<doi>` as a link to `https://doi.org/<doi>`. A DOI that does not match
  `10.<4–9 digits>/<suffix>` is dropped; `"pending"` is shown as "DOI coming soon". The two
  ECOSENSE groups carry the citations of `sources/ecosense.py` `CITATIONS` (the point clouds; the
  field LAI methods and the data of autumn 2024). The citations are not part of the manifests, so
  a changed DOI needs a server restart or a new static export, not a new preparation.
- `series[]`: `{key, label, short, description, default, models}`. Exactly one entry has
  `"default": true` (`exp21_23`, the registry's one series). `models` lists the series' learned
  models in registry order, catalog-wide. The gap fraction (`models.plot_gap.series` is `""`), the
  LAI label and the field references belong to every series.
- `models[key]`: `{label, short, group, group_label, tier, tier_label, color, kind,
  training_dataset, series, series_label, counterpart}` as in the manifest layers (§2.1); `kind`
  is `ckpt`, `rf` or `plot_gap`.
- `meta.model_keys`: the model layer ids a fresh preparation writes, in registry order (ECOSENSE:
  the same list for every item). `meta.series_models`: `{series: [keys]}` of those, in display
  order, only series with at least one model. A synthetic item belongs to the series its
  `series_models` names: the test stands of the training set hold exp21* and exp23*, those of
  the full stand set exp22*. Every ECOSENSE item holds every listed series. Further `meta` keys:
  synthetic `stand_id`, `scan` (the data version, `v2`), `test_datasets`, `split_roles`,
  `overall_lai`, `n_points` and the stand parameters; ECOSENSE `trap`, `date`, `canopy_group`,
  `canopy`, `evergreen_share`, `has_hdhp`, `has_dhp`, `has_lt`, `hdhp_lai`, `period`,
  `month_class`.
- `missing_models`: for an item the cache holds (status `ready`), the ids of `meta.model_keys` its
  manifest has no layer for, in that order; `[]` = up to date; null = not in the cache. A
  non-empty list marks a stale item; `prepare --stale` (or `prepare --force <id>`) rebuilds it. A
  static export carries the field as computed from the exporting cache.

`status` is `ready` (prepared in the cache) or `missing`; the viewer opens only `ready` items and
prepares nothing (`python -m lai_viewer prepare` builds items). Stale is not a status: a stale
item is `ready` with a non-empty `missing_models`. Static mode lists only `ready` items.

The public preview (§6) adds two keys: `default_item`, the item a page without a link opens (else
`defaultItem` of `web/js/operator.js`, else the first ready item), and `preview`:

- `max_points`: `N` or `{"synthetic": N, "ecosense": M}`, the cap on the points per item; the
  Points group says that at most that many points are selectable;
- `ecosense_dates_total`: the number of ECOSENSE dates of the full data; the date panel says how
  many of them the preview holds;
- `paper: {"title", "doi"}` and `data_doi`: the Help's "Preview version" section says what the
  preview holds and asks to cite the paper and the data, and the Help's data references show the
  paper's DOI. A DOI is `10.<digits>/<suffix>` (shown as a link) or `"pending"` (shown as "DOI
  coming soon"); `data_doi: null` leaves the data out;
- `version`: `"preview"`, or `"full"` for the full version, which shows no preview badge, no
  date-panel note and "not available here" instead of "not in this preview"; its Help section is
  headed "About this viewer";
- `privacy` (optional): a note the Help shows in that section, after "Privacy:".

The full version also sets `data_base`, an https URL ending with `/`: the viewer then loads every
item's files from `<data_base>cache/items/<id>/…` instead of from beside the page. It is taken
from the catalog only (never from the link) and ignored unless it is such a URL. The data host
must answer the page's origin with CORS for GET and HEAD.

Catalogs and manifests without the series keys are read with the series table of
`web/js/series_fallback.js`.

## 4. Server API (server mode only)

| Method | Path | Body and answer |
|---|---|---|
| GET, HEAD | `api/catalog` | the catalog (§3); `?refresh=1` lists the sources again |
| GET, HEAD | `catalog.json` | the same live catalog (mode `server`); the viewer asks for `catalog.json` first, so one URL works in both modes |
| GET, HEAD | `cache/items/<id>/<file>` | the files of ready items, and only those their manifest lists |
| GET, HEAD | `/`, `index.html`, `js/...`, `css/...` | the viewer (`web/`) |

API answers are JSON with `Cache-Control: no-store`; files carry `Cache-Control: no-cache` and an
ETag `"<size>-<mtime_ns>"`, so a revalidation answers 304. JSON and other text is gzipped when the
client accepts it. Errors are JSON `{"error": "..."}`. Every path is percent-decoded once and then
checked: `.` and `..` segments, backslashes, empty segments, NUL and control characters are
refused, hidden names are never served, and the resolved file must lie inside `web/` or inside the
item's cache folder. On a loopback bind, requests must name a loopback host (a guard against DNS
rebinding; `--allow-host` adds names). The server only reads: every route answers GET and HEAD
(other methods 405, with `Allow: GET, HEAD`), and a request body is read away unused.

## 5. Static export

`python -m lai_viewer export --out DIR [IDS_OR_GLOBS...] [--max-points N] [--title T] [--force]
[--ready-only]` writes:

```
DIR/index.html, DIR/js/, DIR/css/    a copy of web/
DIR/catalog.json                     the catalog (§3): mode "static", only the
                                     exported items and their groups, plus "generated"
DIR/cache/items/<id>/                the items, points cut to --max-points with fmt.copy_item
DIR/README.txt                       hosting notes
DIR/.lai_export.json                 the files and items this export wrote
```

Without ids, every prepared item is exported. Selected items that are not prepared are an error
that lists them (`--ready-only` skips them). A non-empty DIR is refused unless `--force`, which
first removes exactly the files of the previous export listed in its `.lai_export.json`. DIR may
not overlap the cache or `web/`. All URLs are relative, so DIR works on any static web server and
under a sub-path.

## 6. Public preview

`python -m lai_viewer preview --out DIR [--prepare] [--force] [--dry-run]` writes a static export
for a public repository (`lai_viewer/preview.py`). It holds the items selected by `PreviewSpec`
(README.md §5); `--prepare` first prepares those that are not ready, and `--dry-run` only prints
the selection and the expected size. Compared with §5:

- **Points:** at most `PreviewSpec.max_points[kind]` points per item, a uniform subsample.
  ECOSENSE points are first cut to the mask cells (the prediction columns), the only points the
  viewer draws; `full_count` is the count after that cut.
- **Manifests:** without `provenance`, `source` and `created` (at every level); `frame` keeps only
  `units`, `z_up`, `crs` and `description`, and a frame shifted to a reference position (with an
  `origin_world`) gets `crs: "local"`; layer `counterpart` is null and `stats.description` is
  dropped; `values` loses `date_info`, `cylinder.note`, `cylinder.n_footprints`, the references
  without a value and `references[].main_text`; `points.seed`, the attribute and extra-grid
  descriptions and `markers[].fid` are dropped, as are the info rows named in
  `PreviewSpec.drop_info_rows`. The subtitle of a synthetic stand and the "Points" info row of an
  ECOSENSE item name the capped count ("1.0 of 4.9 M points").
- **Catalog:** items keep only `id, kind, group, label, short_label, subtitle, tags, search,
  status, size_bytes, meta, missing_models`; `meta` keeps only `trap, date, canopy_group,
  has_hdhp, model_keys, series_models` (ECOSENSE) or `split_roles, model_keys, series_models`
  (synthetic); models lose `kind` and get `counterpart: null`; the ECOSENSE groups lose their
  descriptions and gain a third citation, "Field LAI (HDHP-LAI series to 2026)", the paper with
  `PreviewSpec.paper_doi`. The catalog adds `default_item` and `preview` (§3).
- **Ids:** model, series, training-set, group and synthetic item ids are renamed to plain names
  (`preview.id_map`: model labels such as `feature-mlp`, the default series `paper`, training sets
  such as `training-set`, synthetic items such as
  `syn-beech-oak-birch-maple-4m-20m-twig50-fol60-major`); ECOSENSE item ids stay. References with a
  prefix (`profile:<id>`) and the keys of `grids.arrays` follow.
- **Web files:** JavaScript, CSS and HTML lose their comments (`textclean.py`; the tokens of every
  JavaScript file must stay the same), `js/lib/` is copied unchanged and checked against its
  `VENDOR.json` hashes, and the files of `viewer/preview/web/` replace their namesakes
  (`js/operator.js` without commands for a local server, `js/series_fallback.js` with one series
  and no fallback data).
- **Repository files:** the files of `viewer/preview/repo/` go to the top of DIR, the text files
  with their `{{…}}` placeholders filled (`N_STANDS`, `N_POSITIONS`, `N_DATES`, `N_DATES_TOTAL`,
  `DATES`, `POINT_CAP`, `REFERENCES`, `PAPER_TITLE`, `PAPER_DOI`, `CITATION`, `ATTRIBUTION`,
  `DATA_LICENSE`, `DATA_LICENSE_NAME`, `DATA_LICENSE_URL`, `DATA_LICENSE_EXCEPTION`; an unknown
  placeholder is an error), plus an empty `.nojekyll`. The export record `.lai_export.json` is
  added to `.git/info/exclude` once DIR is a git working copy.
- **Checks:** a leak scan of every text file and file name (`preview.LEAKS` and the personal
  pattern file; `js/lib/` and `.git/` are not read), the size limits of `PreviewSpec`, the DOI
  format of `paper_doi` and `data_doi`, and the agreement of each item's `meta.model_keys` with the
  model layers of its prepared manifest. Any failure stops the export.
