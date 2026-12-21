"""Read-only access of the paper scripts to the synthetic datasets (data/<version>/, docs/DATA.md).

A dataset is named ``<version>/<subset>``, e.g. ``v2/foliage_max75``: the subset folder
data/<version>/subsets/<subset>/ (splits.json, samples_index.parquet, subset.json, ...) over the version's shared
base (data/<version>/samples/, voxels_1m/, filtered_pc/, checks/, ...). The eight alias names of
ml_lidar_lai.data.layout.LEGACY_ROOTS (``v2_foliage_max75``, ``new_all_stands``, ...) are accepted for the subsets
they name, so that commands such as ``--dataset v2_foliage_max75`` work; an alias reads
data/<version>/subsets/<subset>/. Run prefixes (runs/v2_foliage_max75_zshift_exp21*) name runs, not datasets.

Every path comes from ml_lidar_lai.data.layout.DatasetRef. The data root is $ML_LIDAR_LAI_DATA_ROOT if set, else
data/ of the repo this scripts/ folder belongs to (REPO/data, so a copy of the repository reads its own data/).

    dataset(name)        DatasetRef of '<version>/<subset>' or of an alias name
    name(ref)            '<version>/<subset>'
    label(ref)           the alias name of the subset if it has one, else '<version>_<subset>': the name of
                         output folders (runs/summary/<label>_paper/)
    splits(ref)          the subset's splits.json as stored (version-relative entries, in list order)
    subset_json(ref)     the subset's subset.json (spec and build facts)
    subset_stands(ref)   the subset's stands, sorted
    subset_index(ref)    the subset's samples_index in its stored row order, checked
                         against subset.json: row count and the sha256 of the sample-id order
    stands_index(ref)    the rows of the version's voxels_1m/stands_index.parquet for the subset's stands
    stand_dir(ref, kind, stand)  data/<version>/<kind>/<stand>/ of a stand of the subset (others are refused)
    record(version, file)        data/<version>/checks/<file> (version-level records: v2_scans.json, ...)
    rel(path)            the path relative to REPO (provenance strings), else the path as given

Nothing here writes.
"""
from __future__ import annotations

import functools
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ml_lidar_lai.data import layout as L

REPO = Path(__file__).resolve().parents[1]
STANDS_INDEX = "stands_index.parquet"
_LEGACY_NAME = {vs: n for n, vs in L.LEGACY_ROOTS.items()}


def data_root() -> Path:
    """$ML_LIDAR_LAI_DATA_ROOT if set, else REPO/data."""
    v = os.environ.get(L.DATA_ROOT_ENV)
    return Path(v) if v else REPO / "data"


def dataset(name: str) -> L.DatasetRef:
    """DatasetRef of '<version>/<subset>' or of an alias name (LEGACY_ROOTS)."""
    if not isinstance(name, str) or not name:
        raise SystemExit(f"dataset {name!r}: expected <version>/<subset>")
    if "/" in name:
        version, _, subset = name.partition("/")
    elif name in L.LEGACY_ROOTS:
        version, subset = L.LEGACY_ROOTS[name]
    else:
        raise SystemExit(f"dataset {name!r}: expected <version>/<subset> (e.g. v2/foliage_max75) or a legacy "
                         f"name ({', '.join(L.LEGACY_ROOTS)})")
    try:
        return L.DatasetRef(version, subset, data_root())
    except L.LayoutError as e:
        raise SystemExit(f"dataset {name!r}: {e}") from None


def name(ref: L.DatasetRef) -> str:
    return f"{ref.version}/{ref.subset}"


def label(ref: L.DatasetRef) -> str:
    return _LEGACY_NAME.get((ref.version, ref.subset), f"{ref.version}_{ref.subset}")


def rel(path: str | os.PathLike) -> str:
    """The path relative to REPO (symlinks not resolved, as the layout addresses data by name), else as given."""
    p = Path(path)
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


@functools.lru_cache(maxsize=None)
def _json(path: str) -> dict:
    return json.loads(Path(path).read_text())


def splits(ref: L.DatasetRef) -> dict:
    """splits.json of the subset as stored (cached; do not modify the returned dict)."""
    return _json(os.fspath(ref.splits_file))


def subset_json(ref: L.DatasetRef) -> dict:
    return _json(os.fspath(ref.subset_json))


def subset_stands(ref: L.DatasetRef) -> list[str]:
    return sorted({s for v in splits(ref)["stands"].values() for s in v})


def subset_index(ref: L.DatasetRef, columns: list[str] | None = None) -> pd.DataFrame:
    """The subset's samples_index.parquet in its stored row order, checked against subset.json.

    Order-dependent readers (the seeded draw of tab:returndist, first-maximum lookups, row-ordered outputs) rely on
    this order, so a re-sorted or rebuilt index is refused rather than read.
    """
    cols = None if columns is None else list(dict.fromkeys([*columns, "sample_id"]))
    idx = pd.read_parquet(ref.index_file, columns=cols)
    facts = subset_json(ref)["index"]
    ids = idx["sample_id"].tolist()
    if len(ids) != facts["n"] or L.list_sha256(ids) != facts["sha256"]:
        raise SystemExit(f"{rel(ref.index_file)}: {len(ids)} rows whose sample-id order does not match "
                         f"{rel(ref.subset_json)} (n={facts['n']}, sha256 {facts['sha256'][:12]})")
    return idx if columns is None else idx[list(columns)]


def _legacy_stand_order(ref: L.DatasetRef) -> list[str] | None:
    """Row order of the stands index of a subset with an alias name (subset.json legacy.root), read through
    layout.map_legacy_path."""
    root = (subset_json(ref).get("legacy") or {}).get("root")
    if not root:
        return None
    p = L.map_legacy_path(f"{L.LEGACY_DATA_PREFIXES[0]}/{root}/voxels_1m/{STANDS_INDEX}", root=ref.root)
    if not p.is_file():
        print(f"note: {rel(p)} is missing; the stands of {name(ref)} follow the base index order",
              file=sys.stderr)
        return None
    return pd.read_parquet(p, columns=["stand_id"])["stand_id"].tolist()


def stands_index(ref: L.DatasetRef) -> pd.DataFrame:
    """The version's voxels_1m/stands_index.parquet, the rows of the subset's stands.

    The values are the base rows. For a subset with an alias name the row order is that of its stands index under
    the alias (_legacy_stand_order), so that row-ordered outputs reproduce; any other subset keeps the base order
    (stand_id).
    """
    base = pd.read_parquet(ref.kind_dir("voxels_1m") / STANDS_INDEX)
    want = subset_stands(ref)
    missing = sorted(set(want) - set(base["stand_id"]))
    if missing:
        raise SystemExit(f"{rel(ref.kind_dir('voxels_1m') / STANDS_INDEX)} lacks {len(missing)} stand(s) of "
                         f"{name(ref)}, e.g. {missing[0]}")
    rows = base[base["stand_id"].isin(want)]
    order = _legacy_stand_order(ref)
    if order is not None:
        if sorted(order) != want or len(set(order)) != len(order):
            raise SystemExit(f"{name(ref)}: the legacy stands index does not list the subset's {len(want)} stands")
        pos = {s: i for i, s in enumerate(order)}
        rows = rows.iloc[np.argsort([pos[s] for s in rows["stand_id"]], kind="stable")]
    return rows.reset_index(drop=True)


def stand_dir(ref: L.DatasetRef, kind: str, stand: str) -> Path:
    """data/<version>/<kind>/<stand>/ of a stand of the subset; a stand outside the subset is refused."""
    if stand not in set(subset_stands(ref)):
        raise SystemExit(f"{stand} is not a stand of {name(ref)}")
    return ref.kind_dir(kind) / stand


def record(version: str, file: str) -> Path:
    """data/<version>/checks/<file>: a version-level record (v2_scans.json, paired_stands.json, stands.csv)."""
    return L.DatasetRef(version, root=data_root()).checks_dir / file
