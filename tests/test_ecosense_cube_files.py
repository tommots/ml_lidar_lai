"""The ECOSENSE cube files are found through ``ecosense.cubes_root`` and ``ecosense.cube_filename_template`` only:
with a LAS and a LAZ copy of each cube in the same date folder, every reader takes the one the template names, once.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from dl_lidar_lai.validation import ecosense as E

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture()
def both_formats(tmp_path):
    root = tmp_path / "cubes"
    for d in ("clipped_cubes_2024_04_30", "clipped_cubes_2025_08_07"):
        for lt in ("LT11", "LT12"):
            for ext in ("las", "laz"):
                p = root / d / f"{lt}_cube.{ext}"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"")
    coords = tmp_path / "coordinates.csv"
    coords.write_text("Name,Longitude,Latitude\nLT11,400000.0,5350000.0\nLT12,400100.0,5350000.0\n")
    return root, coords


def test_the_template_defaults_to_laz_and_the_config_overrides_it():
    assert E.cube_template({}) == E.cube_template({"ecosense": {}}) == "{lt}_cube.laz"
    cfg = {"ecosense": {"cubes_root": "/c", "cube_filename_template": "{lt}_cube.las"}}
    assert E.cube_template(cfg) == "{lt}_cube.las"
    assert E.cube_path(cfg, "LT11", "2024-04-30") == Path("/c/clipped_cubes_2024_04_30/LT11_cube.las")


@pytest.mark.parametrize("ext", ["laz", "las"])
def test_discovery_takes_only_the_templates_files(both_formats, ext):
    root, _ = both_formats
    found = E.discover_cubes(root, litter_traps=["LT11", "LT12"], cube_filename_template=f"{{lt}}_cube.{ext}")
    assert len(found) == 4 and {c.path.suffix for c in found} == {f".{ext}"}


@pytest.mark.parametrize("ext", ["laz", "las"])
def test_the_gap_fraction_baseline_reads_each_cube_once(both_formats, ext, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    import run_plot_gap_baseline as G

    root, coords = both_formats
    cfg = {"ecosense": {"cubes_root": str(root), "cube_filename_template": f"{{lt}}_cube.{ext}",
                        "coordinates_csv": str(coords), "coordinates_csv_crs": "EPSG:25832",
                        "cubes_crs": "EPSG:25832"}}
    tasks = G.build_tasks(cfg, root, None)
    assert len(tasks) == 4 and {Path(t[0]).suffix for t in tasks} == {f".{ext}"}
    assert [(t[1], t[2]) for t in tasks] == [("LT11", "2024-04-30"), ("LT12", "2024-04-30"),
                                             ("LT11", "2025-08-07"), ("LT12", "2025-08-07")]
    assert len(G.build_tasks(cfg, root, ["LT12"])) == 2
    sys.modules.pop("run_plot_gap_baseline", None)
