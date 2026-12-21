# HELIOS++ scan setup of the synthetic stands

The 73 synthetic stands were scanned with HELIOS++ in a model of the DJI Zenmuse L2 on a DJI Matrice 300, as
flown over the ECOSENSE forest: 60 m above ground, 5 m/s, parallel flight lines 13.68 m apart, non-repetitive scan
pattern centred on nadir. This folder holds what is needed to repeat those scans: the HELIOS++ version and its
changes, the scanner definition, the scan scripts and the recipe of the Docker image. The tree meshes are not
included, because the licence of The Grove does not permit their distribution. The point clouds the scans produced
are part of the published data, processed into `data/v2/filtered_pc/` (README.md §4 of the repository).

| File | Content |
|---|---|
| `helios_patch.diff` | The changes to HELIOS++ against upstream commit `6fca32ff` (5 files, §1) |
| `build_image.sh` | Fetches HELIOS++ at `6fca32ff`, applies the patch, adds the files below and builds the image (§2) |
| `scanner_custom.xml` | The scanner of all scans: HELIOS++'s L2 model with the changes of §4 |
| `fwf_channel0.json` | The full-waveform settings that the hook gives to channel 0 (§6) |
| `scripts/batch_scan.py` | The scan script: scene, survey, run, leg merge, clipping, classified LAS (§3, §7) |
| `scripts/run_batch_scan.sh` | Docker and tmux wrapper of `batch_scan.py` |
| `scripts/sitecustomize.py` | Hook that sets the full-waveform settings of channel 0 (§6) |
| `records/scans_73_stands.csv` | Per stand: scan run, mesh size, simulated points, points in the clip box, wall time, peak memory |
| `records/dead_zone_scans.csv`, `dead_zone_trial.csv` | Dead zone of the scans and of the pulse-length trial (§5) |
| `records/returns_per_pulse_by_lai.csv` | Returns per pulse by LAI, synthetic against ECOSENSE (§5) |
| `COPYING`, `COPYING.LESSER` | The licences of HELIOS++ (§8) |

## 1. HELIOS++ version

Upstream HELIOS++ (`https://github.com/3dgeo-heidelberg/helios`), commit
`6fca32ff261ac961ae02761727bca4f6fb75cc98` of 18 March 2026 (`git describe`: `v3.0.0a0-130-g6fca32ff`), a
development version of HELIOS++ 3.0, plus `helios_patch.diff`:

| File | Change | Effect on the simulation |
|---|---|---|
| `python/helios/data/platforms.xml` | scanner mount of the platform `copter_linearpath` rotated by −90° about x instead of 175° | the scan pattern of the L2 model is centred on nadir, as on the real flights |
| `CMakeLists.txt` | Boost.System no longer requested as a component (header-only since Boost 1.69, the compiled library removed in Boost 1.89) | none, build only |
| `pyproject.toml` | `[tool.scikit-build.cmake] minimum-version = "3.18"` replaced by `version = ">=3.18"` | none, build only |
| `python/helios/helios_python.cpp` | three pybind11 exception translations removed (an import error together with matplotlib) | none |
| `.dockerignore` | simulation output and the host build tree kept out of the image | none |

The commit can be fetched by its hash; it is on no upstream branch or tag.

## 2. Docker image

```bash
heliospp/build_image.sh /path/to/new/helios-tree            # image name helios-bench
```

The script fetches `6fca32ff`, applies the patch, copies `scanner_custom.xml` and the two scan scripts into the
tree, and builds the image with the upstream `Dockerfile` and `environment-dev.yml`, both unchanged at
`6fca32ff`. The tree then equals the scanned one in every HELIOS++ source, build and data file the scans used, and
`scanner_custom.xml` is the definition of the 73 scans. The image is not byte-identical to the image of the scans: its base image (`quay.io/jupyter/base-notebook:latest`) and its conda packages resolve to their
current versions, and its version string differs. The image of the scans ran Python 3.13.14, Boost 1.90.0, GDAL
3.13.2, Armadillo 15.4.2, pybind11 3.0.3, GCC 16.1.0 and laspy 2.7.0. Its version strings were
`helios.__version__` = `3.0.0a1.dev137+g5053105b8.d20260731`, and in the LAS headers
`HELIOS++V3.0.0a1.dev137+g505310`.

## 3. Running a scan

Each stand ran in its own container, one at a time, with `batch_scan.py` from the tree (bind mount) and HELIOS++
as installed in the image:

```bash
docker run --rm --no-healthcheck --entrypoint /opt/conda/bin/python \
  --cpus=40 --memory=<cap>g --memory-swap=<cap>g --user "$(id -u):$(id -g)" -w <tree> \
  -e HOME=/tmp -e PYTHONUNBUFFERED=1 -e MPLBACKEND=Agg -e MPLCONFIGDIR=/tmp/mplconfig \
  -e PYTHONPATH=<folder of sitecustomize.py> \
  -e PENTEST_FWF="$(cat heliospp/fwf_channel0.json)" \
  -v <tree>:<tree> -v <meshes>:<meshes>:ro helios-bench \
  <tree>/scripts/batch_scan.py --obj <meshes>/<stand>/forest_combined.obj \
  --helios-dir <tree> --output-dir <out> --threads 40 --timeout-min 150
```

- `--helios-dir` is a folder with `scanner_custom.xml` and HELIOS++'s `data/` (the tree after `build_image.sh`).
  `batch_scan.py` reads `<helios-dir>/scanner_custom.xml` and the ground plane
  `<helios-dir>/data/sceneparts/basic/groundplane/groundplane.obj`.
- `<cap>` was the stand's peak memory in an earlier scan × 1.10 + 4 GB (`records/scans_73_stands.csv`). Memory,
  not time, limited the mesh size: the peak was 32 to 58 times the OBJ file size (39 to 485 GB), the wall time 207
  to 2,130 s per stand with 40 threads.
- `scripts/run_batch_scan.sh` runs the same in one long-lived container inside tmux (`MESH_DIR` names the mesh
  folder); `batch_scan.py --root <folder>` or `HELIOS_MESH_ROOT` searches a folder for `forest_combined.obj`.
- The output of each stand is `<out>/<stand>/<run>/`, with `combined/combined_points_classified.las`, the
  trajectory and `scan_report/metrics.json`. The data pipeline of the repository reads this layout
  (`docs/WORKFLOW.md` §2).

## 4. Scanner, platform and survey

Changes of `scanner_custom.xml` against the shipped `dji-zenmuse-l2-non-repetitive`
(`python/helios/data/scanners_als.xml` at `6fca32ff`):

| Attribute | Shipped | Used | Reason |
|---|---|---|---|
| `id` | `dji-zenmuse-l2-non-repetitive` | `dji-zenmuse-l2-non-repetitive_custom` | |
| `beamDivergence_rad` | 0.0027 | 0.00034 | DJI gives 0.2 × 0.6 mrad (FWHM); 0.34 mrad is the 1/e² value of the minor axis |
| `pulseFreqs_Hz` | 240000 | 40000 | per channel: 6 channels × 40 kHz = 240 kHz, the pulse rate of the L2 |
| `pulseLength_ns` | 4 | 10 | matched to the dead zone of the real L2 (§5) |
| `maxNOR` | not set | 5 | the L2 records up to 5 returns |
| `FWFSettings winSize_ns` | not set | 2.5 | the 1:4 ratio of window to pulse of the shipped setting |

Unchanged: the Risley optics with the shipped rotor frequencies, prism angles and refractive indices, the six
channels and their beam vectors, wavelength 905 nm, `accuracy_m` 0.02, `rangeMin_m` 2, `beamSampleQuality` 3, and
the FWF bin size of 0.25 ns.

- **Platform.** `copter_linearpath` with the −90° mount of the patched `platforms.xml`, read through
  `helios.platform_from_name`. Off-nadir angles of the simulated returns, computed from the trajectory, have means
  of 20.1° and 20.3° and a maximum of 37.4° in two stands; the LAS scan angles of 16 real L2 point clouds span
  −36° to 36° (1st to 99th percentile). HELIOS++ writes `scan_angle` = 0 for every return.
- **Survey.** Built in Python (`batch_scan.py`, step 2): 7 parallel lines of 80 m (x from −40 m to 40 m,
  alternating direction, y = −40.00 to 42.08 m), 13.68 m apart, 60 m above the ground plane, at 5 m/s, as 14 legs
  with `pulse_frequency=40_000`; the scanner is on during the 13.68 m connecting segments as well. All other leg
  settings are the Python defaults; the trajectory interval is 0.01 s.
- **Execution.** `helios.ExecutionSettings(num_threads=40, kdt_geom_num_threads=40)`, otherwise the defaults;
  LAS output with the default scale (0.0001 m), one file per leg.
- **Scene.** One `forest_combined.obj` per stand (0.67 to 13.16 GB), loaded with `helios.ScenePart.from_obj`
  (up axis z), and the HELIOS++ ground plane scaled to 80 m × 80 m at z = 0. Materials from the HELIOS++ spectral
  library: `deciduous` for broadleaf leaves, `conifer` for needles, `wood` for bark and twigs.
  `helios_classification` = 10 × material (1 leaf, 2 wood) + tree number; the ground plane is class 0.

## 5. Pulse length and dead zone

DJI does not publish the pulse width or the multi-target separation of the L2. The pulse length was matched on the
**dead zone** instead: the 1st percentile of the distance between consecutive returns of the same pulse.

| Point clouds | Dead zone (1st percentile) | Separations < 1 m |
|---|---|---|
| Real L2, ECOSENSE (16 clouds, leaf-on and leaf-off) | 1.13 m (per cloud 1.12–1.19 m) | 0.4 % |
| HELIOS++, shipped 4 ns pulse and 1 ns window (73 stands) | 0.36–0.41 m | 19–30 % |
| Trial, two 30 m stands, 8 ns / 2 ns | 0.87–0.90 m | 2.0–2.3 % |
| Trial, 10 ns / 2.5 ns | 1.11–1.13 m | 0.4–0.5 % |
| Trial, 12 ns / 3 ns | 1.32–1.35 m | 0.05–0.06 % |
| HELIOS++, 10 ns / 2.5 ns (the 73 scans) | 1.05–1.24 m | 0.2–0.7 % |

10 ns is the only value of the 8/10/12 ns grid within the real range. At matched LAI, the returns per pulse lie
between 12 % below and 6 % above the real L2 with 10 ns, against 15 to 28 % above it with the shipped settings
(`records/returns_per_pulse_by_lai.csv`, column `rpp_ratio_to_ecosense`).

## 6. Full-waveform settings of channel 0

`helios.Survey.run()` applies `Survey.full_waveform_settings` through `Scanner::applySettingsFWF`, which sets
device 0 only, and replaces that channel's settings from the scanner XML. Without a value, channel 0 would run with
a 1 ns window while channels 1–5 use the 2.5 ns of the XML. The hook `scripts/sitecustomize.py`, loaded through
`PYTHONPATH` with `PENTEST_FWF` set to `fwf_channel0.json`, sets beam sample quality 3, window 2.5 ns and bin
0.25 ns before every run. Without the hook, pass
`full_waveform_settings=helios.FullWaveformSettings(beam_sample_quality=3, win_size=2.5 * units.ns, bin_size=0.25 * units.ns)`
to `helios.Survey`. With these settings, channels 0 to 5 give 1.104 to 1.106 returns per beam. The default per-leg
beam divergence of `Survey.add_leg` (0.003 rad) does not reach channel 0, which keeps the 0.34 mrad of the XML.

## 7. Post-processing in `batch_scan.py`

- **Merge.** The per-leg LAS files become `combined/combined_points.las`, the per-leg trajectories
  `combined_trajectory.txt`.
- **Clipping.** Points are kept within |x| ≤ 40 m, |y| ≤ 40 m and z ≤ 40 m, which removes about 7,000 of the 17 to
  25 million points of a stand.
- **Classes.** The classification is decoded into material (class // 10) and tree (class % 10), the species comes
  from the stand's tree CSV, and the three are written as extra bytes `class_material`, `class_fid` and
  `class_species` to `combined_points_classified.las`, which keeps HELIOS++'s `echo_width`, `fullwaveIndex`,
  `hitObjectId` and `heliosAmplitude`.
- **Report.** `scan_report/metrics.json` records the parameters, point counts, wall time and peak memory.

The scripts here differ from the ones that ran only in the default mesh folder (now `HELIOS_MESH_ROOT` for
`batch_scan.py`, `MESH_DIR` for `run_batch_scan.sh`; the scans named each mesh with `--obj`) and in comments. The
SHA-256 values of the files that ran are `69fd4abbf87b1655dc235070c2199df6cc574e8a7da421c819abbc723ea2638d`
(`batch_scan.py`), `a14005bc99c77180ab1e94eb6672c36d9c3e3c032cbdd58c0b949e1dbfe0db0e` (`sitecustomize.py`) and
`bb476b989c0570ecdf8da58d693b2d7a94bfa27a4cb920bdbc22e8ee193aa00c` (`scanner_custom.xml`, unchanged here).

## 8. Licences

`helios_patch.diff` and `scanner_custom.xml` are derived from HELIOS++ and, like HELIOS++, licensed under the GNU
GPL-3.0-or-later and the GNU LGPL-3.0-or-later (`COPYING`, `COPYING.LESSER`). The other files of this folder are
under the MIT licence of the repository (`LICENSE`).
