"""Paths and constants of the LAI viewer.

The viewer lives in ``<repo>/viewer/`` and reads the project's
``data/`` and ``runs/`` strictly read-only. Its only writes go to the cache
(default ``<viewer>/cache/``; override with ``LAI_VIEWER_CACHE`` or ``--cache``).

The synthetic stands are read through the project's dataset resolver
(``dl_lidar_lai.data.layout.DatasetRef``: ``data/<version>/`` base folders and
``data/<version>/subsets/<subset>/``) under ``SYNTHETIC_DATA``: the repository's ``data/``, or
``$DL_LIDAR_LAI_DATA_ROOT`` when set (the resolver's override, e.g. a scratch root). The
ECOSENSE data stay under ``DATA`` (``data/validation/``).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from dl_lidar_lai.data.layout import DATA_ROOT_ENV


def _repo_root(start: Path) -> Path:
    """The project root: the nearest folder above ``start`` with the project's pyproject.toml."""
    for p in start.parents:
        if (p / "pyproject.toml").is_file() and (p / "src" / "dl_lidar_lai").is_dir():
            return p
    return start.parent


PKG_DIR = Path(__file__).resolve().parent             # .../viewer/lai_viewer
VIEWER_DIR = PKG_DIR.parent                            # .../viewer
REPO = _repo_root(VIEWER_DIR)                          # .../dl_lidar_lai
DATA = REPO / "data"
SYNTHETIC_DATA = Path(os.environ.get(DATA_ROOT_ENV) or DATA)    # root of data/<version>/ (synthetic)
RUNS = REPO / "runs"
WEB_DIR = VIEWER_DIR / "web"
DEFAULT_CACHE = Path(os.environ.get("LAI_VIEWER_CACHE", VIEWER_DIR / "cache"))
PYTHON = Path(sys.executable)                          # the interpreter that runs the viewer

# Prediction geometry shared by every model of the project (configs/samples.yaml,
# configs/ecosense.yaml): 2 m footprints, 2 m height bins, 25 bins over 0-50 m.
CELL_M = 2.0
DZ_M = 2.0
NZ = 25
