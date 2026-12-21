"""Tests of dl_lidar_lai.utils.upstream: locations outside the repository, from the environment or configs/local.yaml."""
from __future__ import annotations

from pathlib import Path

import pytest

from dl_lidar_lai.utils import upstream as U


@pytest.fixture
def local(tmp_path, monkeypatch):
    f = tmp_path / "local.yaml"
    monkeypatch.setattr(U, "LOCAL_FILE", f)
    monkeypatch.setattr(U, "REPO", tmp_path)
    for n in U.NAMES:
        monkeypatch.delenv(U.env_var(n), raising=False)
    U._local.cache_clear()
    yield f
    U._local.cache_clear()


def test_unset_is_a_placeholder_and_require_names_both_settings(local):
    assert not U.is_set("growpy")
    assert "DL_LIDAR_LAI_GROWPY" in str(U.get("growpy"))
    with pytest.raises(SystemExit, match="DL_LIDAR_LAI_GROWPY.*upstream.growpy"):
        U.require("growpy")
    with pytest.raises(KeyError):
        U.get("nope")


def test_local_file_and_environment(local, tmp_path, monkeypatch):
    g, h = tmp_path / "g", tmp_path / "h"
    g.mkdir()
    local.write_text(f"upstream:\n  growpy: {g}\n  helios: {h}\n")
    U._local.cache_clear()
    assert U.get("growpy") == g
    U.require("growpy")
    with pytest.raises(SystemExit, match="does not exist"):
        U.require("helios")
    monkeypatch.setenv("DL_LIDAR_LAI_HELIOS", str(g))   # the environment wins over the file
    assert U.get("helios") == Path(g)
    U.require("helios")
