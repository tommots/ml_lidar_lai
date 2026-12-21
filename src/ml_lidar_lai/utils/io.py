"""Filesystem / dataset discovery helpers."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

from .logging_utils import get_logger

_log = get_logger(__name__)


@dataclass(frozen=True)
class StandPair:
    """Mesh + scan paths for one synthetic stand."""
    stand_id: str
    mesh_dir: Path
    scan_dir: Path
    mesh_path: Path           # forest_combined.obj
    mtl_path: Path | None     # forest_combined.mtl (may be missing)
    points_path: Path         # combined_points_classified.{las,laz}


def list_stand_dirs(root: Path) -> list[Path]:
    return sorted(p for p in Path(root).iterdir() if p.is_dir())


def discover_stands(
    mesh_root: str | Path,
    scan_root: str | Path,
    mesh_filename: str = "forest_combined.obj",
    mtl_filename: str = "forest_combined.mtl",
    points_glob: str = "**/combined/combined_points_classified.la[sz]",
    include: Iterable[str] | None = None,
    exclude: Iterable[str] | None = None,
    pinned_scan_dirs: Mapping[str, str] | None = None,
) -> tuple[list[StandPair], list[str]]:
    """Return paired ``(stands, problems)``.

    A stand is paired only if both the mesh and a unique combined point
    cloud file exist. Otherwise it is reported in ``problems``.

    ``pinned_scan_dirs`` (the version's stands table, column ``scan_dir``,
    relative to ``scan_root``): the scan run of each stand is that folder, and
    it must hold exactly one file matching ``points_glob`` (the scan-run pinning
    of scripts/v2_datasets.py). Without it, the stand's folder under
    ``scan_root`` is searched and, among several runs, the newest file by mtime
    is taken (logged as a warning).
    """
    mesh_root = Path(mesh_root)
    scan_root = Path(scan_root)
    if not mesh_root.is_dir():
        raise FileNotFoundError(f"mesh_root not found: {mesh_root}")
    if not scan_root.is_dir():
        raise FileNotFoundError(f"scan_root not found: {scan_root}")

    incl = set(include) if include else None
    excl = set(exclude) if exclude else set()
    if pinned_scan_dirs is not None:
        return _discover_pinned(mesh_root, scan_root, pinned_scan_dirs, mesh_filename, mtl_filename, points_glob,
                                sorted(incl) if incl is not None else sorted(pinned_scan_dirs), excl)

    mesh_dirs = {p.name: p for p in list_stand_dirs(mesh_root)}
    scan_dirs = {p.name: p for p in list_stand_dirs(scan_root)}

    pairs: list[StandPair] = []
    problems: list[str] = []
    for stand_id in sorted(mesh_dirs.keys() | scan_dirs.keys()):
        if incl is not None and stand_id not in incl:
            continue
        if stand_id in excl:
            continue
        if stand_id not in mesh_dirs:
            problems.append(f"{stand_id}: missing mesh sub-folder")
            continue
        if stand_id not in scan_dirs:
            problems.append(f"{stand_id}: missing scan sub-folder")
            continue

        m_dir = mesh_dirs[stand_id]
        s_dir = scan_dirs[stand_id]
        mesh_path = m_dir / mesh_filename
        mtl_path = m_dir / mtl_filename

        if not mesh_path.exists():
            problems.append(f"{stand_id}: missing {mesh_filename}")
            continue

        # The classified combined point cloud may live under a timestamp dir.
        candidates = sorted(s_dir.glob(points_glob))
        if not candidates:
            problems.append(f"{stand_id}: no '{points_glob}' under {s_dir}")
            continue
        # Prefer the most recently modified (in case of multiple sim runs).
        points_path = max(candidates, key=lambda p: p.stat().st_mtime)
        if len(candidates) > 1:
            _log.warning("%s: %d scan runs, taking the newest %s (pin the run: stands.csv scan_dir)",
                         stand_id, len(candidates), points_path)

        pairs.append(
            StandPair(
                stand_id=stand_id,
                mesh_dir=m_dir,
                scan_dir=s_dir,
                mesh_path=mesh_path,
                mtl_path=mtl_path if mtl_path.exists() else None,
                points_path=points_path,
            )
        )

    return pairs, problems


def _discover_pinned(mesh_root: Path, scan_root: Path, pinned: Mapping[str, str], mesh_filename: str,
                     mtl_filename: str, points_glob: str, stands: list[str], excl: set[str]
                     ) -> tuple[list[StandPair], list[str]]:
    pairs: list[StandPair] = []
    problems: list[str] = []
    for stand_id in stands:
        if stand_id in excl:
            continue
        rel = pinned.get(stand_id)
        if not rel:
            problems.append(f"{stand_id}: no pinned scan run (stands.csv scan_dir)")
            continue
        m_dir, s_dir = mesh_root / stand_id, scan_root / rel
        mesh_path, mtl_path = m_dir / mesh_filename, m_dir / mtl_filename
        if not mesh_path.exists():
            problems.append(f"{stand_id}: missing {mesh_path}")
            continue
        candidates = sorted(s_dir.glob(points_glob))
        if len(candidates) != 1:
            problems.append(f"{stand_id}: {len(candidates)} files '{points_glob}' under the pinned run {s_dir}")
            continue
        pairs.append(StandPair(stand_id=stand_id, mesh_dir=m_dir, scan_dir=s_dir, mesh_path=mesh_path,
                               mtl_path=mtl_path if mtl_path.exists() else None, points_path=candidates[0]))
    return pairs, problems


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
