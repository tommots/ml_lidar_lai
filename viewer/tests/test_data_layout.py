"""Tests of the viewer on the synthetic data layout (``data/<version>/`` base folders and
``data/<version>/subsets/<subset>/``, read through ``dl_lidar_lai.data.layout``).

  registry    every training-dataset key and z-shift dataset is a ``DatasetRef`` under
              ``config.SYNTHETIC_DATA`` with its display name; (version, subset) is the one the
              legacy name map (``layout.LEGACY_ROOTS``) gives the key's legacy data-folder name
  legacy map  the files the synthetic source reads (splits, LAS, voxel store, original samples, z-shift
              training data) are exactly the images under ``layout.map_legacy_path`` (the name map of
              the archived run configs) of the legacy data-folder paths; the stands index is the
              version's (base) index, whose overall_lai / total_leaf_area_m2 / ground_area_m2 equal
              the per-folder copies under data/<v>/_internal/records/ for every stand (real data, read
              only)
  data root   DL_LIDAR_LAI_DATA_ROOT redirects the synthetic source (and only it) to another root: on a
              fake tree it lists the test stand of the subset's splits.json with the base stands index's
              overall_lai, ignores a legacy-style folder and a subset-level stands index there, and skips
              the missing dataset with a warning (no fall-back to the repository's data/)
  no legacy   no viewer module names a legacy data folder (data/new_*, data/v2_*) as a path

Run from ``viewer``:
    $PY -m pytest -q tests/test_data_layout.py
    $PY tests/test_data_layout.py
"""
from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

VIEWER = Path(__file__).resolve().parents[1]
if str(VIEWER) not in sys.path:
    sys.path.insert(0, str(VIEWER))

from dl_lidar_lai.data import layout as L  # noqa: E402
from lai_viewer import config, registry  # noqa: E402
from lai_viewer.sources import synthetic as syn  # noqa: E402

# the legacy data-folder name (a ``layout.LEGACY_ROOTS`` key) of each training-dataset key and of
# its z-shift training data
OLD_DATA = {"v2_foliage_max75": "v2_foliage_max75", "v2_all_stands": "v2_all_stands"}
OLD_ZSHIFT = {"v2_foliage_max75": "v2_foliage_max75_zshift", "v2_all_stands": "v2_all_stands_zshift"}
NAMES = {"v2_foliage_max75": "training set (51 stands, foliation ≤ 75 %)",
         "v2_all_stands": "full stand set (73 stands, including the fully foliated ones)"}
STAND = "stand_4trees_deciduous_dist4m_height15m_dens050_foliage060"
LEGACY = L.LEGACY_DATA_PREFIXES[0]


def _old(name: str, *parts: str) -> str:
    return "/".join((LEGACY, name) + parts)


def _map(path: str) -> Path:
    return L.map_legacy_path(path, root=config.SYNTHETIC_DATA)


def test_registry_refs() -> None:
    assert list(registry.DATASETS) == list(NAMES)
    for key, (ref, name) in registry.DATASETS.items():
        assert isinstance(ref, L.DatasetRef) and name == NAMES[key], key
        assert ref.root == config.SYNTHETIC_DATA, (key, ref.root)
        assert (ref.version, ref.subset) == L.LEGACY_ROOTS[OLD_DATA[key]], key
    assert set(registry.ZSHIFT_DATA) == set(OLD_ZSHIFT)
    for key, ref in registry.ZSHIFT_DATA.items():
        assert isinstance(ref, L.DatasetRef) and ref.root == config.SYNTHETIC_DATA
        assert (ref.version, ref.subset) == L.LEGACY_ROOTS[OLD_ZSHIFT[key]], key
        assert ref.version == registry.DATASETS[key][0].version
    zs = [m for m in registry.MODELS if m.training_data is not None]
    assert zs and all(m.training_data is registry.ZSHIFT_DATA[m.dataset] for m in zs)
    if config.SYNTHETIC_DATA == config.REPO / "data":
        assert registry.ZSHIFT_DATA["v2_foliage_max75"].subset_dir == (
            config.REPO / "data" / "v2" / "subsets" / "foliage_max75_zshift")


def test_paths_follow_the_legacy_map() -> None:
    for key, (ref, _) in registry.DATASETS.items():
        old = OLD_DATA[key]
        assert _map(_old(old, "samples", "splits.json")) == ref.splits_file, key
        assert _map(_old(old)) == ref.subset_dir, key
        assert _map(_old(old, "filtered_pc", STAND, syn.LAS_NAME)) == syn.las_path(STAND, key), key
        assert _map(_old(old, "voxels_1m", STAND, f"{STAND}.zarr")) == syn.voxel_zarr_path(key, STAND), key
        assert _map(_old(old, "samples", STAND)) == syn.samples_dir(key, STAND), key
        npz = f"{STAND}__c000_000.npz"
        assert _map(_old(old, "samples", STAND, npz)) == syn.samples_dir(key, STAND) / npz, key
        # the stands index: the version's index, not the verbatim per-root copy of the name map
        assert syn._stands_index_path(key) == ref.kind_dir("voxels_1m") / syn.STANDS_INDEX
        assert _map(_old(old, "voxels_1m", syn.STANDS_INDEX)) == (
            ref.records_dir / old / "voxels_1m" / syn.STANDS_INDEX), key
    for key, ref in registry.ZSHIFT_DATA.items():
        assert _map(_old(OLD_ZSHIFT[key])) == ref.subset_dir, key
        assert _map(_old(OLD_ZSHIFT[key], "samples", "splits.json")) == ref.splits_file, key


def _rows(path: Path) -> dict[str, dict]:
    with open(path, newline="") as fh:
        return {r["stand_id"]: r for r in csv.DictReader(fh)}


def test_stands_index_values_equal_the_legacy_copies() -> None:
    """Real data (read only): the base index has every stand of each per-folder copy under the
    records, with the same text in the three columns the viewer reads (catalog overall_lai, the
    'Whole-stand LAI' row)."""
    n = 0
    for key, (ref, _) in registry.DATASETS.items():
        base = _rows(syn._stands_index_path(key))
        copy = _rows(ref.records_dir / OLD_DATA[key] / "voxels_1m" / syn.STANDS_INDEX)
        split = json.loads(ref.splits_file.read_text())["stands"]
        assert set(copy) <= set(base) and {s for v in split.values() for s in v} <= set(copy), key
        for stand, row in copy.items():
            for col in ("overall_lai", "total_leaf_area_m2", "ground_area_m2"):
                assert base[stand][col] == row[col], (key, stand, col)
                n += 1
    assert n == 3 * (51 + 73), n


def _fake_tree(root: Path) -> None:
    sub = root / "v2" / "subsets" / "foliage_max75"
    sub.mkdir(parents=True)
    (sub / "splits.json").write_text(json.dumps(
        {"n_stands": 51, "stands": {"train": [], "val": [], "test": [STAND]}, "files": {}}))
    vox = root / "v2" / "voxels_1m"
    vox.mkdir(parents=True)
    with open(vox / "stands_index.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["stand_id", "overall_lai", "total_leaf_area_m2", "ground_area_m2"])
        w.writerow([STAND, "1.25", "500.0", "400.0"])
    # decoys the source must not read: a subset-level stands index and a legacy-style data folder
    (sub / "stands_index.csv").write_text("stand_id,overall_lai\n" + STAND + ",9.0\n")
    old = root / "v2_foliage_max75" / "samples"
    old.mkdir(parents=True)
    (old / "splits.json").write_text(json.dumps(
        {"n_stands": 51, "stands": {"train": [], "val": [], "test": ["stand_6trees_all_dist5m_height5m_dens000_foliage020"]}}))


def test_data_root_env(tmp_path: Path | None = None) -> None:
    root = Path(tmp_path or tempfile.mkdtemp(prefix="lai_viewer_layout_")) / "data_root"
    _fake_tree(root)
    code = ("import json\n"
            "from lai_viewer import config, registry\n"
            "from lai_viewer.sources.synthetic import SyntheticSource\n"
            "s = SyntheticSource()\n"
            "items = s.list_items()\n"
            "print(json.dumps({'root': str(config.SYNTHETIC_DATA), 'data': str(config.DATA),\n"
            "                  'roots': sorted({str(r.root) for r, _ in registry.DATASETS.values()}),\n"
            "                  'items': [[e['id'], e['group'], e['meta']['overall_lai'],\n"
            "                             e['meta'].get('error', '')] for e in items],\n"
            "                  'groups': [g['key'] for g in s.groups()]}))\n")
    env = dict(os.environ, DL_LIDAR_LAI_DATA_ROOT=str(root), LAI_VIEWER_SOURCES="synthetic")
    r = subprocess.run([sys.executable, "-c", code], cwd=VIEWER, env=env, capture_output=True,
                       text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["root"] == str(root) and out["roots"] == [str(root)], out
    assert out["data"] == str(config.REPO / "data"), out          # ECOSENSE stays under the repo
    assert [i[:3] for i in out["items"]] == [[f"syn-v2-{STAND}", "syn-v2_foliage_max75", 1.25]], out
    assert out["items"][0][3].startswith("point cloud not readable"), out
    assert out["groups"] == ["syn-v2_foliage_max75"], out
    assert "synthetic dataset v2_all_stands skipped" in r.stderr, r.stderr[-2000:]


def test_no_legacy_data_paths_in_the_viewer() -> None:
    pat = re.compile(r"data/(?:" + "|".join(map(re.escape, L.LEGACY_ROOTS)) + r")\b|"
                     r"DATA\s*/\s*[\"'](?:" + "|".join(map(re.escape, L.LEGACY_ROOTS)) + r")[\"']")
    hits = [f"{f.relative_to(VIEWER)}:{i}" for f in sorted((VIEWER / "lai_viewer").rglob("*.py"))
            for i, line in enumerate(f.read_text().splitlines(), 1) if pat.search(line)]
    assert not hits, hits


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"FAIL {name}: {type(e).__name__}: {e}")
    sys.exit(1 if failed else 0)
