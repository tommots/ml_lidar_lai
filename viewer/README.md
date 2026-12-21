# LAI canopy viewer

An interactive 3D web viewer for the point clouds of the project and for the leaf area index (LAI)
that the models predict from them. It shows one data set at a time, either a synthetic test stand
or an ECOSENSE reference position on one LiDAR acquisition date, together with the predicted
vertical LAI profile and total LAI of every 2 m × 2 m prediction column.

The viewer has two parts:

- `lai_viewer/`, a Python package that prepares data sets into a cache, serves them with a
  local HTTP server (standard library only), and writes static exports;
- `web/`, the browser viewer: plain ES modules without a build step, with three.js 0.160.0
  vendored in `web/js/lib/three/` (MIT license, file hashes in `VENDOR.json`).

The viewer reads `data/` and `runs/` read-only and writes only to its cache. The data contract
between the two parts is [FORMAT.md](FORMAT.md).

## 1. What the viewer shows

### 1.1 Data sets

| Kind | Item id | Items | Point cloud | Layers and values |
|---|---|---|---|---|
| Synthetic stand | `syn-v2-<stand_id>` | 18: the test stands of the training set (7 of 51 stands) and of the full stand set (11 of 73 stands) | the whole stand, from the filtered LAS of `data/v2/filtered_pc/` (returns at z ≥ 1 m), 0.2–4.9 M points | LAI label, every model whose test split holds the stand, error (model − label), raw Random Forest profile, LAI label on 1 m voxels |
| ECOSENSE | `eco-<LT>-<YYYY-MM-DD>` | 912: 24 reference positions × 38 LiDAR acquisition dates | the raw returns of the 22 m × 22 m square around the litter trap (about 2–5 M points); drawn are those in the 109 prediction columns of the canopy cylinder | 14 models, uncalibrated and calibrated, the gap fraction, and the field references HDHP-LAI, DHP-LAI and LT-LAI |

A synthetic stand lists only the models whose test split holds it: the 7 test stands of the
training set show the 11 models trained on it, the 11 test stands of the full stand set the 3
models trained on that set. A model that trained or validated on a stand has no test prediction
there, so it is not listed; a note in the Models panel says how many models are not shown and
why. The ECOSENSE data are described in `docs/DATA.md` §9.

### 1.2 Layers and panels

The chips at the top left of the 3D view switch the three layers on and off; all three are on
when a data set opens. The sidebar groups of the same names hold their options.

- **Points:** the LiDAR returns, colored by height or by an attribute: plant part, tree, species,
  return number, number of returns and amplitude (synthetic); RGB color, intensity, return
  number, number of returns and ground removal (ECOSENSE). The **Points drawn** slider limits the
  number of points (3 M by default, 1 M on touch devices).
- **Partial LAI:** one voxel per prediction column and 2 m height bin, from a model, the LAI
  label, an error layer, the raw Random Forest profile or the 1 m label voxels. **Hide voxels
  below** starts at 0, so only voxels without LAI are hidden.
- **Total LAI:** one cell per prediction column on the ground, from the partial LAI source by
  default (**Follow the partial LAI source**). On synthetic stands it is drawn over the points,
  because the crowns reach down to the ground; on ECOSENSE it lies on the terrain under the
  crowns.
- **Helpers:** column grid, markers (trees, litter trap), canopy cylinder and terrain (ECOSENSE),
  axes with a scale bar.

Partial and total LAI use the **Fading green** color map by default: the white-to-green scale of
the paper's transect figure, read at position^0.6 so that small values are already green. Each
voxel and cell also becomes more transparent as its value falls (a cubic ease-out from zero
opacity at zero LAI to full opacity at half of the color scale), so near-empty voxels fade into
the background. Fading voxels are drawn back to front. **Viridis** is the alternative map; error
layers use a diverging blue–white–red map.

The right panel holds:

- the **profile chart**: the mean vertical LAI profile over the prediction columns, one line per
  model; a click on a column in the 3D view shows that column's profile, and Esc returns to the
  mean;
- the **Total LAI** table: the mean total LAI of each model; on synthetic stands with the LAI label
  and the bias and mean absolute error of each model against it; on ECOSENSE uncalibrated and
  calibrated, beside the gap fraction and the field references on that date;
- **About:** the stand parameters, or the reference position, date and acquisition with the data
  references of the point clouds and the field LAI (links to doi.org).

Three panels at the top left of the 3D view, below the layer chips, fold to a chip:

- **Transect:** two-knob sliders for E, N and H (synthetic stands: x, y and z) keep a range of
  prediction columns, rows and height bins. Height bins are counted above each footprint's ground,
  so on ECOSENSE a one-bin slice follows the terrain. A knob at its outer limit leaves that side
  open. The chart and the Total LAI table always cover all columns.
- **Views:** standard views from the east, west, north or south (synthetic stands: +x, −x, +y,
  −y), from above or below, and isometric from the front (the start view) or the back, fitted to
  the transect.
- **Layers:** the layer chips described above.

The **Compare** button in the top bar shows two layers side by side with one camera. The address
bar always holds a link to the current view (data set, model series, layers, color maps,
transect, camera); defaults are left out of the link. The sun/moon button switches between the
light theme (default) and the dark theme; the choice is stored per browser.

| Control | Action |
|---|---|
| left-drag, one finger | rotate |
| right-drag, Shift + drag, two fingers | pan |
| mouse wheel, pinch | zoom |
| click on a column | its profile in the chart |
| E, N (x, y) of the axis symbol, bottom left | turn the view by 180° about the vertical |
| z of the axis symbol | look from below or from above |
| arrow keys, Shift + arrow keys, + and −, Home | pan, rotate, zoom, reset the view |
| `?`, Esc, `[` and `]` | help, back to the mean profile, previous and next acquisition date |
| arrow keys, PageUp / PageDown, Home / End on a transect knob | one step, a tenth of the axis, to the limit |

A page without a data set in its link opens ECOSENSE LT11 on 2024-09-20 (`defaultItem` in
`web/js/operator.js`; a static export names its own in the catalog). If that data set is neither
prepared nor preparable, the page opens the first prepared ECOSENSE data set.

### 1.3 Values and their sources

The viewer shows stored artifacts only; it computes no new predictions.

- **Synthetic predictions** are the stored test-split predictions of each run
  (`runs/<run>/eval/predictions_profile.npz` and `predictions_total.csv`; Random Forests:
  `runs/<run>/random_forest/eval/`). The evaluation bundles also hold 8 rotated and thinned
  copies of every footprint; the viewer uses only the original footprints. The bias and mean
  absolute error of the Total LAI table are therefore computed over the original footprints of
  one stand and are not the metrics of the paper.
- **The LAI label** comes from the original sample files (`profile_partial_lai`), the 1 m label
  voxels from the stand's voxel store (`leaf_area_m2`); the source checks that the 1 m voxels,
  summed to the 2 m lattice, reproduce the label.
- **ECOSENSE predictions** are the per-footprint profiles of `runs/ecosense_profiles/<key>/`. A
  model's value for a reference position and date (its cylinder value) is the mean total LAI of
  the 109 prediction columns; it is read from `predictions_per_lt_date/<key>.csv` of the model's
  series summary (`runs/summary/exp21_23/trap_groups/` for the paper's models) and checked
  against the mean of the footprint totals. The field references and the gap fraction come from
  the same summary.
- **Calibrated values** (ECOSENSE only) use the in-sample ordinary least squares fit of HDHP-LAI
  on the cylinder value over all 600 observations, from the summary's `results_groups_long.csv`.
  The calibrated layers scale every footprint and bin by one factor per data set, so the profile
  keeps its shape and the mean of the calibrated totals equals the calibrated cylinder value.
  Synthetic stands have no calibrated values.
- **Random Forests** predict the total and the profile with two separate forests. The total LAI
  layer shows the total forest; the partial LAI layer shows the profile forest rescaled to that
  total in every column; the raw profile is available as its own source.
- **Height bins on ECOSENSE** follow the models' frame: bin k of a footprint spans
  [g + 2k, g + 2k + 2) m above the footprint's ground g, the lowest DTM elevation in its
  6 m × 6 m context window, so bin 0 can start below the visible terrain. Heights are relative to
  the ground at the litter trap, not above sea level.
- **Points on ECOSENSE** are drawn only inside the 109 prediction columns: the points the
  hand-crafted features use. PointNet++ also reads a 2 m margin around each column (its 6 m × 6 m
  context window), which is not drawn.

### 1.4 Model series

The viewer lists the paper's models, series `exp21_23` (14 models: Feature-MLP, Random Forest,
PointNet++, PointNet, KPConv, Fusion-A to Fusion-C, and the side experiments without return
information and trained on the full stand set), named by their model names, and the gap fraction.
The series is defined in the registry (`lai_viewer/registry.py` `SERIES`). The browser viewer
shows the models of one series at a time and offers a **Model series** switch when the catalog
lists two or more; with one series it shows no switch and names no series. A missing evaluation,
cylinder value or calibration row of a model fails the preparation. On ECOSENSE, a model without
a complete profile run (`done.json`) is not listed. The model series are described in
`docs/EXPERIMENTS.md`.

## 2. Quick start

The viewer runs with the project's conda environment `dl_lidar_lai` (installation: repository
`README.md` §2), from this folder:

```bash
cd viewer
./serve.sh                       # python -m lai_viewer serve; options are passed through
```

Then open <http://localhost:8766>. The server binds to `127.0.0.1` and has no authentication. To
reach it from another machine, forward the port (`ssh -L 8766:localhost:8766 <host>`); use
`--host` only on a trusted network.

The viewer shows the data sets prepared in the cache and prepares nothing itself: `prepare`
(§3) builds them, `prepare '*'` every data set that is not prepared yet. The data picker marks
the others as not available.

## 3. Command line

`PY` stands for the Python interpreter of the `dl_lidar_lai` environment. Run the commands from
`viewer/`.

```bash
$PY -m lai_viewer serve   [--host 127.0.0.1] [--port 8766] [--open] [--allow-host NAME] [--quiet | --verbose]
$PY -m lai_viewer list    [--kind KIND] [--status ready|missing|stale] [--json]
$PY -m lai_viewer prepare IDS_OR_GLOBS... [--force]
$PY -m lai_viewer prepare --stale [IDS_OR_GLOBS...]
$PY -m lai_viewer status  [--json]
$PY -m lai_viewer export  --out DIR [IDS_OR_GLOBS...] [--max-points N] [--title T] [--force] [--ready-only]
$PY -m lai_viewer preview --out DIR [--full] [--prepare] [--force] [--dry-run]
```

Every command also takes `--cache DIR` (default `viewer/cache/`) and `--sources KINDS` (a comma
list of `synthetic`, `ecosense` and `demo`; default `synthetic,ecosense`). Patterns are `fnmatch`
globs over item ids; quote them in the shell. Examples:

```bash
$PY -m lai_viewer status                          # cache summary
$PY -m lai_viewer list --status ready             # prepared data sets
$PY -m lai_viewer prepare 'syn-*'                 # every synthetic stand
$PY -m lai_viewer prepare 'eco-LT11-2025-*'       # one reference position, every date of 2025
$PY -m lai_viewer prepare 'eco-*-2025-08-07'      # one date, all 24 reference positions
$PY -m lai_viewer prepare '*'                     # every data set that is not prepared yet
```

| `serve` option | Meaning |
|---|---|
| `--host` | address to bind (default `127.0.0.1`); a non-loopback address prints a warning |
| `--port` | port (default 8766; 0 = any free port) |
| `--open` | open the viewer in a web browser |
| `--allow-host NAME` | an extra Host name that a loopback-bound server accepts, e.g. behind a proxy; `*` disables the check |
| `--quiet`, `--verbose` | log errors only, or every request |

Exit codes: 0 success, 1 an item failed, 2 usage error (unknown ids, nothing to do, a refused
export), 130 interrupted, 143 terminated (SIGTERM).

| Environment variable | Effect |
|---|---|
| `LAI_VIEWER_CACHE` | cache directory (default `viewer/cache/`) |
| `LAI_VIEWER_SOURCES` | source kinds, as `--sources`; the demo source is listed only when named |
| `DL_LIDAR_LAI_DATA_ROOT` | data root of the synthetic stands (`docs/DATA.md` §8); the ECOSENSE data are always read from `data/validation/` |

### 3.1 Cache

The cache holds one folder per prepared data set (FORMAT.md §1). An ECOSENSE data set takes about
44 MB, so all 912 take about 40 GB; the 18 synthetic stands take about 0.4 GB together. Prepare
the data sets you need. Everything in `cache/items/` can be deleted and prepared again.

ECOSENSE heights and the ground flag use the DTM of `configs/ecosense.yaml` (`dtm.path`), which
lies on a network mount. The date-invariant geometry of each litter trap is cached in
`cache/static/ecosense/` (24 traps, about 8 MB), so preparing a data set does not read the DTM.
If that folder is deleted, rebuild it while the DTM is readable:

```bash
$PY -c "from lai_viewer.ecosense_static import build_all; from lai_viewer.config import DEFAULT_CACHE; build_all(DEFAULT_CACHE)"
```

### 3.2 Stale data sets

A prepared data set is stale when its manifest lacks models that a fresh preparation would write,
because they were added to the registry or became available after it was prepared.
`list --status stale` lists these data sets with the missing models, `status` counts them, and
`prepare --stale [IDS_OR_GLOBS]` rebuilds exactly those. In the viewer, a stale data set shows a
notice; on the local server, the notice names the command that rebuilds it.

The registry and the sources' item lists are read once per process. After new runs are evaluated
or scored, restart the server, then run `prepare --stale`. Stale detection compares model ids
only: after a change of the registry's texts (labels, colors, notes) or a re-evaluation of a run,
prepare the affected data sets again with `prepare --force`.

## 4. Static export

```bash
$PY -m lai_viewer export --out <dir> 'syn-v2-*' 'eco-LT11-2025-08-07' --max-points 1000000
```

`export` writes a self-contained static folder: the viewer, `catalog.json`, the chosen data sets
with their points cut to a uniform subsample of at most `--max-points` points (13–14 bytes per
point), and `README.txt` with hosting notes (FORMAT.md §5). Only prepared data sets can be
exported; `--ready-only` skips the others instead of failing. Host the folder on any static web
server. All URLs are relative and three.js is part of the folder, so the page makes no
third-party requests. Opening `index.html` from the disk does not work, because browsers block
module scripts on `file://` URLs; serve the folder instead (e.g. `python3 -m http.server`). The
folder contains project data: check with the data owners before publishing it.

## 5. Public preview

```bash
$PY -m lai_viewer preview --out <dir> --dry-run                       # selection and expected size
$PY -m lai_viewer preview --out <working copy of the public repository> --prepare --force
$PY -m lai_viewer preview --full --out <working copy of the full version's repository> \
    --data-out <folder for the data host> --force                     # the full version
```

`preview` writes the public preview: a static export for a public repository that accompanies the
paper. The preview is always exported from this folder, so every change is made here and exported
again. What it holds is set in `PreviewSpec` (`lai_viewer/preview.py`). `PREVIEW` is the preview;
`FULL` (`--full`) is the full version, with the same stands, every ECOSENSE date
(`ecosense_dates = None`), every point (`max_points` None) and a size limit of 60 GB. Its page
goes to `--out` (for GitHub Pages, at most 1 GB) and its data sets to `--data-out`, for the data
host named by `data_base`; each folder gets its own export record. `version = "full"` removes the
preview's badge and notes, `privacy_note` adds a privacy note to the Help and the README, and
`repo_template = "repo_full"` takes the repository files from `preview/repo_full/`. The preview's fields:

| Field | Value |
|---|---|
| `synthetic_test_sets` | `v2_foliage_max75`: the 7 test stands of the training set |
| `ecosense_dates` | 2025-08-07, 2025-11-04, 2026-02-25 and 2026-04-17 (the dates of the paper's transect figure), at all 24 reference positions |
| `max_points` | 1,000,000 points per synthetic stand and 500,000 per ECOSENSE data set; ECOSENSE points are first cut to the prediction columns |
| `default_item` | `eco-LT11-2025-08-07`, the data set a page without a link opens |
| `drop_info_rows` | `Position` (the exact coordinates of the reference positions) |
| `paper_title`, `paper_doi`, `data_doi` | the paper and the data to cite; `DOI_PENDING` until a DOI exists |
| `data_license`, `ecosense_points_license` | `CC BY 4.0` |
| `size_limit_bytes`, `file_limit_bytes` | 1 GB per site and 50 MB per file |

The export removes everything the public site does not need (provenance, file paths, run names,
unread fields), renames internal ids to plain names, strips the comments of the web files, puts
the files of `preview/web/` in place of their namesakes, and writes the repository files of
`preview/repo/` (`README.md` and `LICENSE-DATA` with their placeholders filled, `LICENSE`, MIT for
the code) and `.nojekyll`. FORMAT.md §6 lists the exact changes. The export then

- scans every text file and file name for the patterns of `preview.LEAKS` (paths, internal names,
  history notes, tool names, e-mail addresses, keys, commit hashes, open-task markers), plus the
  patterns of a local file `~/.config/dl_lidar_lai/leak_patterns.txt` (one regular expression per
  line, kept outside the repository; `allow: <text>` exempts an exact phrase), and fails on any hit;
- fails if the site would exceed the size limit (estimated from the catalog before writing,
  measured after) or a file the file limit;
- fails before writing if a data set's catalog entry lists other models than its prepared data
  hold, e.g. while a source's model outputs are being recomputed.

While `paper_doi` or `data_doi` is `DOI_PENDING`, the Help, About, `README.md` and `LICENSE-DATA`
say "DOI coming soon" and the export warns. Set the DOIs in `PreviewSpec` and export again; the
export refuses a value that is not a DOI, and `data_doi = None` leaves the data out of the
citation.

A `--force` export into the same folder first removes exactly the files the previous export wrote
(listed in its record `.lai_export.json`); `.git` and other files stay. Once the folder is a git
working copy, the export adds its record to `.git/info/exclude`; after `git init`, export once
more before the first commit. In the preview, the test hook `window.__lai` exists only with
`?debug` in the address.

## 6. Tests

```bash
cd viewer
$PY tests/test_server.py                      # catalog, prepared items, HTTP server, path safety, export, CLI (demo data)
$PY tests/test_preview.py                     # comment removal, preview and full selection, model guard, preview build, DOI texts, leak scan
$PY tests/test_data_layout.py                 # dataset resolver, data root, stands index of the synthetic source
$PY tests/test_synthetic.py --cache <dir>     # every synthetic stand against the splits, LAS files, sample files, voxel stores and evaluation bundles
$PY tests/test_ecosense.py  --cache <dir>     # ECOSENSE data sets against the summaries, profiles, model-input samples and the DTM
```

Every file also runs under pytest (`$PY -m pytest -q tests/<file>`).

| Test file | Tests | Data |
|---|---|---|
| `test_server.py` | 15 | the demo source only; files under `$LAI_VIEWER_TEST_DIR` (default: a new temporary folder) |
| `test_preview.py` | 8 | two prepared data sets of the default cache (`syn-v2-stand_4trees_deciduous_dist4m_height20m_dens050_res16_foliage060`, `eco-LT11-2025-08-07`); output under `$LAI_VIEWER_TEST_DIR` |
| `test_data_layout.py` | 5 | `data/v2` (read-only) and a temporary data root |
| `test_synthetic.py` | 2 (many checks) | `data/`, `runs/` (read-only); scratch cache `--cache` or `$LAI_VIEWER_TEST_CACHE`; `--stands REGEX`, `--reuse` |
| `test_ecosense.py` | 14 (many checks) | `data/`, `runs/` (read-only) and the DTM, which builds the trap geometry of a new scratch cache (the DTM window check is skipped when the DTM is unreadable); scratch cache `--cache` or `$LAI_VIEWER_TEST_CACHE`; `--reuse` |

`test_ecosense.py` compares the trap origins bit for bit with the stored trap geometry
(`geometry_meta.json`). Seed a new scratch cache with the default cache's trap geometry first
(`cp -r cache/static <dir>/static`): trap geometry built anew puts the trap eastings one floating-point
step (6 × 10⁻¹¹ m) away, and that check fails.

## 7. Files

```
lai_viewer/            Python package
  __main__.py          command line
  config.py            paths and the prediction geometry
  registry.py          models: labels, groups, tiers, series, colors, run folders
  catalog.py           catalog of the sources' items with their cache status
  fmt.py               binary cache format: writer, readers, copy for export
  sources/             item sources: synthetic.py, ecosense.py, demo.py (procedural test data,
                       listed only when named, e.g. --sources demo)
  synthetic_meta.py    stand names, species and tree layout
  ecosense_static.py   per-trap DTM geometry cache
  server.py            the HTTP server (it only reads)
  export.py            static export
  preview.py           public preview (PreviewSpec, scrub, id renaming, leak scan)
  textclean.py         comment removal for JavaScript, CSS and HTML
web/                   browser viewer (ES modules; three.js in web/js/lib/three/)
preview/               the public preview's replacement web files (web/) and repository files (repo/)
tests/                 test scripts (§6)
serve.sh               starts the server with the project's interpreter
FORMAT.md              data contract between the Python side and the browser viewer
cache/                 generated: items/, static/ (not tracked)
```

## 8. Limits

- Rendering speed depends on the GPU and the number of points drawn. If orbiting stutters, lower
  **Points drawn**.
- The values shown are the stored artifacts at the time of preparation. After a re-evaluation,
  prepare the data sets again with `prepare --force`; after new models are added, restart the
  server and run `prepare --stale` (§3.2).
- ECOSENSE values of the paper's models come from `runs/summary/exp21_23/trap_groups/`, synthetic
  values from the runs' `eval/` folders (`runs/v2_foliage_max75_zshift_*`,
  `runs/v2_allstands_zshift_*`). The viewer reads these CSV and NPZ files, not the paper's tables.
