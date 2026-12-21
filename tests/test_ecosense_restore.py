"""Tests of ``ml-lidar-lai-ecosense-restore`` (``validation.ecosense_restore``): the ECOSENSE sample files that a
folder's files.sha256 lists and the folder lacks are regenerated from the cubes, each published only with its listed
sha256.

The fixture writes four small LAS cubes (two positions, two dates, 10 m extent, random points with return fields),
runs the two stage commands (make-samples, cut-ground; flat ground cut, vertical frame of the cube) and records both
folders. Each test works on its own copy in ``tmp_path``; no real data is read.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

laspy = pytest.importorskip("laspy")

from ml_lidar_lai.data import build as B  # noqa: E402
from ml_lidar_lai.data import content as C  # noqa: E402
from ml_lidar_lai.validation import ecosense_restore as R  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
LTS = {"LT11": (400000.0, 5350000.0), "LT12": (400100.0, 5350000.0)}
DATES = ("2024_04_30", "2025_08_07")


def _write_cube(path: Path, center: tuple[float, float], seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = 20000
    h = laspy.LasHeader(point_format=3, version="1.2")
    h.scales = np.array([0.001, 0.001, 0.001])
    h.offsets = np.array([center[0], center[1], 0.0])
    las = laspy.LasData(h)
    las.x = center[0] + rng.uniform(-6, 6, n)
    las.y = center[1] + rng.uniform(-6, 6, n)
    las.z = 200.0 + rng.uniform(0, 25, n)
    nret = rng.integers(1, 4, n).astype(np.uint8)
    las.number_of_returns = nret
    las.return_number = np.minimum(rng.integers(1, 4, n), nret).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    las.write(path)


def _config(root: Path, cubes_root: Path, template: str = "{lt}_cube.las") -> Path:
    cfg = yaml.safe_load((REPO / "configs" / "ecosense.yaml").read_text())
    coords = root / "coordinates.csv"
    coords.write_text("Name,Longitude,Latitude\n" + "".join(f"{k},{e},{n}\n" for k, (e, n) in LTS.items()))
    cfg["output_root"] = str(root / "out")
    cfg["ecosense"].update(cubes_root=str(cubes_root), cube_filename_template=template, litter_traps=sorted(LTS),
                           coordinates_csv=str(coords), coordinates_csv_crs="EPSG:25832", cubes_crs="EPSG:25832",
                           cube_extent_m=10.0, date_range={"start": None, "end": None})
    cfg["samples"].update(ground_reference="cube", num_workers=1, output_subdir=None)
    cfg["dtm"]["enabled"] = False
    cfg["ground_cut"].update(cut_floor_m=1.0, cut_floor_xy_resolution_m=None, num_workers=1)
    p = root / "ecosense.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return p


def _cli(module: str, *args: str) -> int:
    import importlib

    mod = importlib.import_module(f"ml_lidar_lai.cli.{module}")
    old = sys.argv
    sys.argv = [module, *args]
    try:
        return int(mod.main() or 0)
    finally:
        sys.argv = old


def _load(cfg_path: Path) -> dict:
    from ml_lidar_lai.utils.config import load_config

    return load_config(cfg_path)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("eco")
    for i, d in enumerate(DATES):
        for j, (lt, c) in enumerate(sorted(LTS.items())):
            _write_cube(root / "cubes" / f"clipped_cubes_{d}" / f"{lt}_cube.las", c, seed=10 * i + j)
    cfg_path = _config(root, root / "cubes")
    logs = ["--log-dir", str(root / "logs")]
    assert _cli("ecosense_make_samples", "--config", str(cfg_path), *logs) == 0
    assert _cli("ecosense_cut_ground", "--config", str(cfg_path), *logs) == 0
    assert _cli("ecosense_restore", "--config", str(cfg_path), "--record", *logs) == 0
    return root


@pytest.fixture()
def copy(built, tmp_path):
    root = tmp_path / "eco"
    shutil.copytree(built, root, symlinks=True)
    cfg_path = _config(root, root / "cubes")
    cfg = _load(cfg_path)
    paths = R.folder_paths(cfg)
    return {"root": root, "cfg_path": cfg_path, "cfg": cfg, "u": paths["uncut"], "c": paths["cut"]}


def _lists(v):
    return {k: B.read_files(v[k] / R.FILES_NAME) for k in ("u", "c")}


def _all_match(v) -> bool:
    for k, listed in _lists(v).items():
        for rel, (size, sha) in listed.items():
            p = v[k] / rel
            if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != sha:
                return False
    return True


def _pick(v, key: str, prefix: str, n: int) -> list[str]:
    return sorted(r for r in _lists(v)[key] if r.startswith(prefix))[:n]


# --------------------------------------------------------------------------- #
def test_record_writes_the_three_records_once(copy):
    v = copy
    for f in (v["u"], v["c"]):
        assert all((f / n).is_file() for n in (R.FILES_NAME, R.RECORDS_NAME, R.ENV_NAME))
        listed = B.read_files(f / R.FILES_NAME)
        assert set(listed) == set(R.scan_payload(f)) and any(r.startswith("cubes/") for r in listed)
        assert R.ENV_NAME in B.read_files(f / R.RECORDS_NAME)
    with pytest.raises(B.Refused, match="written once"):
        R.record(v["cfg"])


def test_round_trip_restores_every_missing_file_with_its_listed_sha256(copy):
    v = copy
    lu, lc = _pick(v, "u", "samples/LT11_2024-04-30", 4), _pick(v, "c", "samples/LT12_2025-08-07", 3)
    gone_u = lu + ["cubes/LT11_2024-04-30.npz"]
    gone_c = lu[:2] + lc + ["cubes/LT12_2025-08-07.npz"]     # two cut files lose their uncut input as well
    keep = v["u"] / _pick(v, "u", "samples/LT12_2024-04-30", 1)[0]
    st0 = (os.stat(keep).st_ino, os.stat(keep).st_mtime_ns)
    for r in gone_u:
        (v["u"] / r).unlink()
    for r in gone_c:
        (v["c"] / r).unlink()
    dry = R.restore(v["cfg"])
    assert dry["per_folder"]["uncut"]["missing"] == len(gone_u) and dry["per_folder"]["cut"]["missing"] == len(gone_c)
    assert dry["cubes_to_read"] == 1 and not dry["problems"]       # LT12's cut files come from present uncut ones
    res = R.restore(v["cfg"], apply=True, workers=2)
    assert res["restored"] == len(gone_u) + len(gone_c)
    assert _all_match(v)
    assert (os.stat(keep).st_ino, os.stat(keep).st_mtime_ns) == st0
    assert R.restore(v["cfg"], apply=True)["restored"] == 0
    assert not any(n for n in os.listdir(v["u"] / "samples") if ".tmp." in n)


def test_cut_only_restore_leaves_the_uncut_file_absent(copy):
    v = copy
    rel = _pick(v, "u", "samples/LT11_2025-08-07", 1)[0]
    (v["u"] / rel).unlink()
    (v["c"] / rel).unlink()
    res = R.restore(v["cfg"], folders=("cut",), apply=True)
    assert res["restored"] == 1 and (v["c"] / rel).is_file() and not (v["u"] / rel).exists()
    assert R.restore(v["cfg"], apply=True)["restored"] == 1
    assert _all_match(v)


def test_a_changed_cube_publishes_nothing_and_a_rerun_resumes(copy):
    v = copy
    rel = _pick(v, "u", "samples/LT11_2025-08-07", 1)[0]
    (v["u"] / rel).unlink()
    (v["c"] / rel).unlink()
    cube = v["root"] / "cubes" / "clipped_cubes_2025_08_07" / "LT11_cube.las"
    original = cube.read_bytes()
    las = laspy.read(cube)
    las.z = las.z + 0.05
    las.write(cube)
    with pytest.raises(R.RestoreError, match="cube"):
        R.restore(v["cfg"], apply=True)
    assert not (v["u"] / rel).exists() and not (v["c"] / rel).exists()
    assert _cli("ecosense_restore", "--config", str(v["cfg_path"]), "--apply", "--log-dir", str(v["root"] / "logs")) == 2
    cube.write_bytes(original)
    assert R.restore(v["cfg"], apply=True)["restored"] == 2
    assert _all_match(v)


def test_refusals_write_nothing(copy):
    v = copy
    rel = _pick(v, "u", "samples/LT12_2024-04-30", 1)[0]
    (v["u"] / rel).unlink()
    cube = v["root"] / "cubes" / "clipped_cubes_2024_04_30" / "LT12_cube.las"
    hold = v["root"] / "held.las"
    cube.rename(hold)
    dry = R.restore(v["cfg"])
    assert any("no cube file" in p for p in dry["problems"])
    with pytest.raises(B.Refused, match="nothing was written"):
        R.restore(v["cfg"], apply=True)
    assert _cli("ecosense_restore", "--config", str(v["cfg_path"]), "--log-dir", str(v["root"] / "logs")) == 3
    assert not (v["u"] / rel).exists()
    hold.rename(cube)
    (v["u"] / R.FILES_NAME).rename(v["root"] / "held.sha256")
    assert any("not recorded" in p for p in R.restore(v["cfg"])["problems"])
    with pytest.raises(B.Refused):
        R.restore(v["cfg"], apply=True)


def test_check_present_is_read_only_and_finds_every_file_identical(copy):
    v = copy
    snap = {p: (p.stat().st_ino, p.stat().st_mtime_ns) for f in (v["u"], v["c"]) for p in f.rglob("*") if p.is_file()}
    res = R.restore(v["cfg"], check_present="all", workers=2)
    n = sum(len(x) for x in _lists(v).values())
    cp = res["check_present"]
    assert (cp["checked"], cp["accepted"], cp["bytes"], cp["content"], cp["equivalent"], cp["n_failures"]) == \
        (n, n, n, 0, 0, 0)
    assert {p: (p.stat().st_ino, p.stat().st_mtime_ns) for f in (v["u"], v["c"]) for p in f.rglob("*")
            if p.is_file()} == snap
    assert R.restore(v["cfg"], check_present=2, sample_seed=1)["check_present"]["checked"] == 4


def test_laz_cubes_restore_the_same_bytes(copy):
    v = copy
    laz_root = v["root"] / "cubes_laz"
    for src in (v["root"] / "cubes").rglob("*.las"):
        out = laz_root / src.parent.name / src.name.replace(".las", ".laz")
        out.parent.mkdir(parents=True, exist_ok=True)
        laspy.read(src).write(out, do_compress=True)
    cfg = _load(_config(v["root"], laz_root, "{lt}_cube.laz"))
    gone = _pick(v, "u", "samples/LT12_2025-08-07", 3) + ["cubes/LT12_2025-08-07.npz"]
    for r in gone:
        (v["u"] / r).unlink()
        (v["c"] / r).unlink()
    assert R.restore(cfg, apply=True)["restored"] == 2 * len(gone)
    assert _all_match(v)


# --------------------------------------------------------------------------- #
# content acceptance (another operating system: other compressed bytes, other last bits)
# --------------------------------------------------------------------------- #
def _writer(monkeypatch, *, noise: bool):
    """np.savez_compressed replaced as another platform could write: uncompressed members (other bytes, the same
    arrays), and with ``noise`` the point coordinates moved by one float32 rounding step on every 5th point."""
    savez = np.savez

    def write(path, **arrays):
        if noise and "points_xyz" in arrays:
            x = np.array(arrays["points_xyz"], copy=True)
            x[::5] = np.nextafter(x[::5], np.float32(np.inf))
            arrays = {**arrays, "points_xyz": x}
        savez(path, **arrays)

    monkeypatch.setattr(np, "savez_compressed", write)


def _remove_some(v):
    gone = _pick(v, "u", "samples/LT11_2024-04-30", 3) + ["cubes/LT11_2024-04-30.npz"]
    for r in gone:
        (v["u"] / r).unlink()
        (v["c"] / r).unlink()
    return gone


def test_record_content_lists_every_file_once(copy):
    v = copy
    res = R.record_content(v["cfg"], workers=2)
    for key, f in (("uncut", v["u"]), ("cut", v["c"])):
        rows = C.read_record(f / R.CONTENT_NAME)
        assert set(rows) == set(B.read_files(f / R.FILES_NAME)) and res[key]["files"] == len(rows)
        assert R.CONTENT_NAME not in R.scan_records(f)
    with pytest.raises(B.Refused, match="written once"):
        R.record_content(v["cfg"])


@pytest.mark.parametrize("noise,level", [(False, "content"), (True, "equivalent")])
def test_other_bytes_are_accepted_by_their_content(copy, monkeypatch, noise, level):
    v = copy
    R.record_content(v["cfg"], workers=1)
    gone = _remove_some(v)
    _writer(monkeypatch, noise=noise)
    with pytest.raises(R.RestoreError, match="differ"):
        R.restore(v["cfg"], apply=True, exact=True)
    assert not any((v["u"] / r).exists() for r in gone)
    res = R.restore(v["cfg"], apply=True)
    assert res["restored"] == 2 * len(gone) and res["levels"][level] == 2 * len(gone)
    assert res["levels"]["bytes"] == 0 and res["levels"]["max_rel_dev"] <= C.RTOL
    cp = R.restore(v["cfg"], check_present=2, sample_seed=3)["check_present"]
    assert cp["n_failures"] == 0 and cp["accepted"] == cp["checked"] == 4


def test_without_a_content_record_other_bytes_are_refused(copy, monkeypatch):
    v = copy
    gone = _remove_some(v)
    _writer(monkeypatch, noise=False)
    with pytest.raises(R.RestoreError, match="content.jsonl.gz"):
        R.restore(v["cfg"], apply=True)
    assert not any((v["u"] / r).exists() for r in gone)


def test_a_changed_cube_is_rejected_by_its_content(copy):
    v = copy
    R.record_content(v["cfg"], workers=1)
    rel = _pick(v, "u", "samples/LT11_2025-08-07", 1)[0]
    (v["u"] / rel).unlink()
    cube = v["root"] / "cubes" / "clipped_cubes_2025_08_07" / "LT11_cube.las"
    las = laspy.read(cube)
    las.z = las.z + 0.05
    las.write(cube)
    with pytest.raises(R.RestoreError, match="differ from the content record"):
        R.restore(v["cfg"], apply=True)
    assert not (v["u"] / rel).exists()
