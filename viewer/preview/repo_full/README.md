# LAI canopy viewer

An interactive 3D viewer of UAV LiDAR point clouds and of the leaf area index (LAI) that machine
learning models predict from them: the vertical LAI profile (the partial LAI of each 2 m height
bin) and the total LAI of every 2 m × 2 m prediction column. It accompanies the paper
*{{PAPER_TITLE}}* ({{PAPER_DOI}}).

## What the viewer shows

- **Synthetic stands:** {{N_STANDS}} test stands, with their LAI labels from the leaf meshes and the
  predictions of the models that were not trained on them.
- **ECOSENSE forest:** all {{N_POSITIONS}} reference positions on all {{N_DATES}} LiDAR acquisition
  dates, with the model predictions and {{REFERENCES}}.
- **Points:** {{POINT_CAP}}.

The Help in the viewer explains the data, the layers and the controls.

## Where the data lie

This repository holds the viewer and its catalog (`catalog.json`). The data sets are served from
<{{DATA_BASE}}>, one folder per data set under `cache/items/`. The data host answers this site
only, so a copy of the page elsewhere cannot load them.

## Citation and license

{{CITATION}}

- **Code:** MIT license (`LICENSE`).
- **Data** (`catalog.json` and the data sets): {{DATA_LICENSE}} (`LICENSE-DATA`).

## Privacy

{{PRIVACY}}

## Data and software

- ECOSENSE point clouds: Gassilloud, Koch & Goeritz (2026),
  <https://doi.org/10.64898/2026.09.16.751970>
- Field LAI: the methods and the data of autumn 2024 (DHP-LAI, LT-LAI), Lotz et al. (2026),
  <https://doi.org/10.5194/bg-23-1949-2026>; the HDHP-LAI series to 2026, the paper above
- Synthetic stands: The Grove (van Keulen, 2025), growpy (Sperlich & Jaksztat, 2026) and HELIOS++
  (Winiwarter et al., 2022)
- three.js r160 (MIT license), included in `js/lib/three/`

## Feedback

Questions and suggestions are welcome as GitHub issues.
