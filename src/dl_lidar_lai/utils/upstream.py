"""Locations outside the repository that only a few scripts read.

These are the growpy and HELIOS++ trees, upstream of the synthetic data and not published, and the ECOSENSE flight
and photo archives behind the paper's site figure and acquisition table. No pipeline stage, restore, training or
evaluation reads any of them.

Each location is set by the environment variable ``DL_LIDAR_LAI_<NAME>`` (for example ``DL_LIDAR_LAI_GROWPY``) or
by the key ``upstream.<name>`` of the untracked file ``configs/local.yaml``:

    upstream:
      growpy: /path/to/growpy
      helios: /path/to/helios

Nothing else gives a default. An unset location is returned as a placeholder path, so that a module still imports,
and ``require`` stops a script with a message that names both settings.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
LOCAL_FILE = REPO / "configs" / "local.yaml"

NAMES: dict[str, str] = {
    "growpy": "the growpy repository (meshes, stand layouts, The Grove settings)",
    "growpy_python": "the Python interpreter of the growpy environment (Blender bpy)",
    "helios": "the HELIOS++ source tree and its scan output",
    "ecosense_flights": "the folder of the ECOSENSE flight dates (one <yyyy_mm_dd>/ folder of LAZ tiles per date)",
    "ecosense_dhp": "the hemispherical photos of the ECOSENSE reference positions",
}


def env_var(name: str) -> str:
    return f"DL_LIDAR_LAI_{name.upper()}"


@lru_cache(maxsize=1)
def _local() -> dict:
    if not LOCAL_FILE.is_file():
        return {}
    import yaml

    data = yaml.safe_load(LOCAL_FILE.read_text()) or {}
    up = data.get("upstream") if isinstance(data, dict) else None
    return up if isinstance(up, dict) else {}


def _placeholder(name: str) -> Path:
    return Path(f"<{name} unset: {env_var(name)} or upstream.{name} in configs/local.yaml>")


def is_set(name: str) -> bool:
    return bool(os.environ.get(env_var(name)) or _local().get(name))


def get(name: str) -> Path:
    """The location ``name`` (one of NAMES), or a placeholder path if it is not set."""
    if name not in NAMES:
        raise KeyError(f"unknown upstream location {name!r} (known: {', '.join(NAMES)})")
    v = os.environ.get(env_var(name)) or _local().get(name)
    return Path(str(v)).expanduser() if v else _placeholder(name)


def require(*names: str) -> None:
    """Stop with a message naming the settings if one of ``names`` is unset or does not exist."""
    probs = []
    for n in names:
        p = get(n)
        if not is_set(n):
            probs.append(f"{n} ({NAMES[n]}) is not set: export {env_var(n)}=<path>, or set upstream.{n} in "
                         f"{LOCAL_FILE.relative_to(REPO)}")
        elif not p.exists():
            probs.append(f"{n} = {p} does not exist")
    if probs:
        raise SystemExit("this script reads locations outside the repository that are not published:\n  "
                         + "\n  ".join(probs))
