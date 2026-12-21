"""Binary cache format of the LAI viewer (``FORMAT_VERSION`` 1).

One prepared item (a synthetic stand or an ECOSENSE trap cylinder on one date)
is one directory under ``<cache>/items/<item_id>/``::

    manifest.json        written last; its presence marks the item as ready
    points_000.bin ...   point chunks, random point order
    grids.bin            float32 footprint grids (profiles, totals, ground, mask)

Points
------
The points are shuffled once (seeded) before they are written, so every prefix
of the point list is a uniform random subsample. The viewer loads chunk after
chunk and can stop at any point budget; with a static web host no HTTP range
requests are needed.

Each chunk file holds ``n`` points in planar sections, every section starting
at a 4-byte aligned offset (listed in the manifest)::

    position   uint16 [n, 3]   interleaved x, y, z;  xyz = min + q * scale
    <attr 1>   uint8  [n, c]   c = 1, or 3 for kind 'rgb'
    <attr 2>   ...

Attribute kinds:
    'category'  integer codes with names in ``categories`` (e.g. leaf / wood)
    'flag'      0 / 1 with names in ``categories``
    'scalar'    0..255, linear in ``value_range`` (physical units ``unit``)
    'rgb'       three uint8 channels, true color

Grids
-----
All footprint arrays share one grid: ``nx`` x ``ny`` cells of ``cell`` meters,
cell (ix, iy) spanning [x0 + ix*cell, x0 + (ix+1)*cell) x [y0 + iy*cell, ...),
and ``nz`` height bins of ``dz`` meters. Arrays are C-ordered float32:
profiles ``[ny, nx, nz]``, rasters ``[ny, nx]``. NaN = no value for that cell.
Bin k of cell (ix, iy) spans [g + k*dz, g + (k+1)*dz) where g is the cell's
ground height (``grid.ground``: one constant, or a per-cell raster).

The manifest (JSON) carries everything else: frame, bounds, grid definition,
the layer list with provenance, reference values and markers. See
``ItemWriter.finish`` for the top-level keys.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

FORMAT_VERSION = 1
POINTS_PER_CHUNK = 1_000_000
QMAX = 65535
MANIFEST = "manifest.json"
GRIDS_FILE = "grids.bin"
ATTR_KINDS = ("category", "flag", "scalar", "rgb")


def _align4(n: int) -> int:
    return (n + 3) & ~3


def _jsonable(obj: Any) -> Any:
    """Convert numpy scalars / arrays / paths into plain JSON types (NaN -> None)."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not np.isfinite(v) else v
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


@dataclass
class PointAttribute:
    """One per-point attribute; ``values`` is uint8 ``[N]`` (or ``[N, 3]`` for 'rgb')."""

    name: str                      # machine name, e.g. 'material'
    label: str                     # UI label, e.g. 'Leaf / wood'
    kind: str                      # one of ATTR_KINDS
    values: np.ndarray
    categories: dict[int, str] | None = None     # 'category' / 'flag': code -> name
    colors: dict[int, str] | None = None         # optional code -> '#rrggbb'
    value_range: tuple[float, float] | None = None   # 'scalar': physical range of 0..255
    unit: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        if self.kind not in ATTR_KINDS:
            raise ValueError(f"{self.name}: kind {self.kind!r} not in {ATTR_KINDS}")
        v = np.asarray(self.values)
        if v.dtype != np.uint8:
            raise TypeError(f"{self.name}: values must be uint8, got {v.dtype}")
        want = 2 if self.kind == "rgb" else 1
        if v.ndim != want or (self.kind == "rgb" and v.shape[1] != 3):
            raise ValueError(f"{self.name}: bad shape {v.shape} for kind {self.kind}")
        if self.kind in ("category", "flag") and not self.categories:
            raise ValueError(f"{self.name}: kind {self.kind} needs categories")
        if self.kind == "scalar" and self.value_range is None:
            raise ValueError(f"{self.name}: kind scalar needs value_range")
        self.values = np.ascontiguousarray(v)

    @property
    def components(self) -> int:
        return 3 if self.kind == "rgb" else 1

    def meta(self) -> dict:
        d = {"name": self.name, "label": self.label, "kind": self.kind,
             "components": self.components, "dtype": "uint8"}
        if self.categories is not None:
            d["categories"] = {str(int(k)): v for k, v in self.categories.items()}
        if self.colors is not None:
            d["colors"] = {str(int(k)): v for k, v in self.colors.items()}
        if self.value_range is not None:
            d["value_range"] = [float(self.value_range[0]), float(self.value_range[1])]
        if self.unit:
            d["unit"] = self.unit
        if self.description:
            d["description"] = self.description
        return d


def scalar_to_uint8(values: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Map ``values`` linearly from [lo, hi] onto 0..255 (clipped); NaN -> 0."""
    v = np.asarray(values, dtype=np.float64)
    span = hi - lo if hi > lo else 1.0
    q = np.round((v - lo) / span * 255.0)
    q = np.where(np.isfinite(q), q, 0.0)
    return np.clip(q, 0, 255).astype(np.uint8)


@dataclass
class GridSpec:
    """Footprint grid shared by every profile and raster array of an item."""

    x0: float
    y0: float
    nx: int
    ny: int
    cell: float = 2.0
    nz: int = 25
    dz: float = 2.0
    ground: dict = field(default_factory=lambda: {"mode": "constant", "z": 0.0})
    # ground modes: {"mode": "constant", "z": float}
    #               {"mode": "per_cell", "array": "<grid array name [ny, nx]>"}

    def meta(self) -> dict:
        return {"x0": float(self.x0), "y0": float(self.y0), "nx": int(self.nx),
                "ny": int(self.ny), "cell": float(self.cell), "nz": int(self.nz),
                "dz": float(self.dz), "ground": _jsonable(self.ground)}


class ItemWriter:
    """Write one item atomically.

    Usage::

        with ItemWriter(cache_root, item_id) as w:
            w.write_points(xyz, attributes, seed=...)
            w.add_grid("profile:exp21", arr)          # float32 [ny, nx, nz]
            w.finish(manifest_fields)                 # writes manifest.json last

    Everything is written into ``items/.<item_id>.part-<pid>`` and renamed to
    ``items/<item_id>`` only after ``finish``. On an exception the partial
    directory is removed and an existing ready item is left untouched.
    """

    def __init__(self, cache_root: str | Path, item_id: str,
                 points_per_chunk: int = POINTS_PER_CHUNK) -> None:
        if not item_id or "/" in item_id or item_id.startswith("."):
            raise ValueError(f"bad item id {item_id!r}")
        self.items_root = Path(cache_root) / "items"
        self.item_id = item_id
        self.final_dir = self.items_root / item_id
        self.tmp_dir = self.items_root / f".{item_id}.part-{os.getpid()}"
        self.points_per_chunk = int(points_per_chunk)
        self._points_meta: dict | None = None
        self._grids: dict[str, np.ndarray] = {}
        self._finished = False

    # -- context manager --------------------------------------------------
    def __enter__(self) -> "ItemWriter":
        self.items_root.mkdir(parents=True, exist_ok=True)
        if self.tmp_dir.exists():
            shutil.rmtree(self.tmp_dir)
        self.tmp_dir.mkdir()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None or not self._finished:
            shutil.rmtree(self.tmp_dir, ignore_errors=True)

    # -- points -----------------------------------------------------------
    def write_points(self, xyz: np.ndarray, attributes: list[PointAttribute],
                     seed: int = 0) -> dict:
        """Shuffle, quantise and write the points; returns the points manifest block."""
        xyz = np.asarray(xyz, dtype=np.float64)
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError(f"xyz must be [N, 3], got {xyz.shape}")
        n = xyz.shape[0]
        if not np.all(np.isfinite(xyz)):
            raise ValueError("xyz contains non-finite values")
        for a in attributes:
            if a.values.shape[0] != n:
                raise ValueError(f"attribute {a.name}: {a.values.shape[0]} values for {n} points")
        names = [a.name for a in attributes]
        if len(set(names)) != len(names) or "position" in names:
            raise ValueError(f"attribute names must be unique and not 'position': {names}")

        lo = xyz.min(axis=0) if n else np.zeros(3)
        hi = xyz.max(axis=0) if n else np.ones(3)
        scale = np.maximum((hi - lo) / QMAX, 1e-9)
        order = np.random.default_rng(seed).permutation(n)

        chunks = []
        for ci, start in enumerate(range(0, max(n, 1), self.points_per_chunk)):
            idx = order[start:start + self.points_per_chunk]
            m = int(idx.size)
            if m == 0:
                break
            q = np.clip(np.round((xyz[idx] - lo) / scale), 0, QMAX).astype("<u2")
            sections = {}
            buf = bytearray()
            sections["position"] = len(buf)
            buf += q.tobytes(order="C")
            for a in attributes:
                buf += b"\0" * (_align4(len(buf)) - len(buf))
                sections[a.name] = len(buf)
                buf += a.values[idx].tobytes(order="C")
            buf += b"\0" * (_align4(len(buf)) - len(buf))
            fname = f"points_{ci:03d}.bin"
            (self.tmp_dir / fname).write_bytes(bytes(buf))
            chunks.append({"file": fname, "count": m, "bytes": len(buf), "offsets": sections})

        self._points_meta = {
            "count": int(n),
            "order": "shuffled",
            "seed": int(seed),
            "position": {"encoding": "uint16", "min": lo.tolist(), "scale": scale.tolist(),
                         "max": hi.tolist()},
            "attributes": [a.meta() for a in attributes],
            "chunks": chunks,
        }
        return self._points_meta

    # -- grids ------------------------------------------------------------
    def add_grid(self, name: str, array: np.ndarray) -> None:
        """Register one float32 grid array (profile [ny, nx, nz] or raster [ny, nx])."""
        if name in self._grids:
            raise ValueError(f"grid {name!r} added twice")
        self._grids[name] = np.ascontiguousarray(np.asarray(array, dtype="<f4"))

    def _write_grids(self) -> dict:
        buf = bytearray()
        arrays = {}
        for name, arr in self._grids.items():
            buf += b"\0" * (_align4(len(buf)) - len(buf))
            arrays[name] = {"offset": len(buf), "shape": list(arr.shape), "dtype": "float32"}
            buf += arr.tobytes(order="C")
        (self.tmp_dir / GRIDS_FILE).write_bytes(bytes(buf))
        return {"file": GRIDS_FILE, "bytes": len(buf), "arrays": arrays}

    # -- finish -----------------------------------------------------------
    def finish(self, manifest: dict) -> Path:
        """Write grids + manifest.json and move the item into place.

        ``manifest`` must contain at least ``kind``, ``label`` and ``grid``
        (a ``GridSpec`` or its dict). Expected top-level keys (all optional
        except those three): subtitle, description, frame, bounds, layers,
        values, markers, info, provenance. ``points`` and ``grids`` are filled in here.
        """
        for key in ("kind", "label", "grid"):
            if key not in manifest:
                raise ValueError(f"manifest needs {key!r}")
        if self._points_meta is None:
            raise RuntimeError("write_points() was not called")
        m = dict(manifest)
        if isinstance(m["grid"], GridSpec):
            m["grid"] = m["grid"].meta()
        m["format_version"] = FORMAT_VERSION
        m["item_id"] = self.item_id
        m["points"] = self._points_meta
        m["grids"] = self._write_grids()
        m.setdefault("created", time.strftime("%Y-%m-%dT%H:%M:%S"))
        files = [c["file"] for c in self._points_meta["chunks"]] + [GRIDS_FILE]
        m["size_bytes"] = int(sum((self.tmp_dir / f).stat().st_size for f in files))
        missing = [layer.get(k) for layer in m.get("layers", [])
                   for k in ("profile", "total") if layer.get(k) and layer.get(k) not in self._grids]
        if missing:
            raise ValueError(f"layers reference unknown grid arrays: {missing}")
        text = json.dumps(_jsonable(m), indent=1, allow_nan=False)
        (self.tmp_dir / MANIFEST).write_text(text)

        if self.final_dir.exists():
            trash = self.items_root / f".{self.item_id}.old-{os.getpid()}"
            self.final_dir.rename(trash)
            self.tmp_dir.rename(self.final_dir)
            shutil.rmtree(trash, ignore_errors=True)
        else:
            self.tmp_dir.rename(self.final_dir)
        self._finished = True
        return self.final_dir


# ---------------------------------------------------------------------------
# Reading (tests, export)
# ---------------------------------------------------------------------------
def read_manifest(item_dir: str | Path) -> dict | None:
    p = Path(item_dir) / MANIFEST
    if not p.is_file():
        return None
    try:
        m = json.loads(p.read_text())
    except (OSError, ValueError):
        return None
    return m if m.get("format_version") == FORMAT_VERSION else None


def read_points(item_dir: str | Path, max_points: int | None = None) -> tuple[np.ndarray, dict]:
    """Return (xyz float64 [n, 3], {attr name: uint8 array}) in stored (shuffled) order."""
    item_dir = Path(item_dir)
    m = read_manifest(item_dir)
    if m is None:
        raise FileNotFoundError(f"no ready item in {item_dir}")
    pm = m["points"]
    lo = np.asarray(pm["position"]["min"])
    sc = np.asarray(pm["position"]["scale"])
    xyz_parts, attr_parts = [], {a["name"]: [] for a in pm["attributes"]}
    left = pm["count"] if max_points is None else min(int(max_points), pm["count"])
    for ch in pm["chunks"]:
        if left <= 0:
            break
        raw = (item_dir / ch["file"]).read_bytes()
        n = ch["count"]
        take = min(n, left)
        q = np.frombuffer(raw, dtype="<u2", count=n * 3, offset=ch["offsets"]["position"]).reshape(n, 3)
        xyz_parts.append(lo + q[:take].astype(np.float64) * sc)
        for a in pm["attributes"]:
            c = a["components"]
            v = np.frombuffer(raw, dtype=np.uint8, count=n * c, offset=ch["offsets"][a["name"]])
            v = v.reshape(n, c) if c > 1 else v
            attr_parts[a["name"]].append(v[:take])
        left -= take
    xyz = np.concatenate(xyz_parts) if xyz_parts else np.zeros((0, 3))
    attrs = {k: (np.concatenate(v) if v else np.zeros(0, np.uint8)) for k, v in attr_parts.items()}
    return xyz, attrs


def copy_item(src_dir: str | Path, dst_dir: str | Path, max_points: int | None = None) -> dict:
    """Copy a ready item, keeping only the first ``max_points`` points.

    The stored order is already random, so the kept prefix is a uniform
    subsample. Chunks past the budget are dropped and the last kept chunk is
    rewritten with its sections cut to the remaining count. Returns the new
    manifest. ``dst_dir`` must not exist yet.
    """
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    m = read_manifest(src_dir)
    if m is None:
        raise FileNotFoundError(f"no ready item in {src_dir}")
    dst_dir.mkdir(parents=True, exist_ok=False)
    pm = m["points"]
    budget = pm["count"] if max_points is None else max(0, min(int(max_points), pm["count"]))
    chunks, left = [], budget
    for ch in pm["chunks"]:
        if left <= 0:
            break
        n = ch["count"]
        if left >= n:
            shutil.copyfile(src_dir / ch["file"], dst_dir / ch["file"])
            chunks.append(dict(ch))
            left -= n
            continue
        raw = (src_dir / ch["file"]).read_bytes()
        buf, offsets = bytearray(), {}
        offsets["position"] = 0
        start = ch["offsets"]["position"]
        buf += raw[start:start + left * 6]
        for a in pm["attributes"]:
            buf += b"\0" * (_align4(len(buf)) - len(buf))
            offsets[a["name"]] = len(buf)
            start = ch["offsets"][a["name"]]
            buf += raw[start:start + left * a["components"]]
        buf += b"\0" * (_align4(len(buf)) - len(buf))
        (dst_dir / ch["file"]).write_bytes(bytes(buf))
        chunks.append({"file": ch["file"], "count": left, "bytes": len(buf), "offsets": offsets})
        left = 0
    shutil.copyfile(src_dir / m["grids"]["file"], dst_dir / m["grids"]["file"])
    new = dict(m)
    new["points"] = dict(pm, count=budget, chunks=chunks)
    if budget < pm["count"]:
        new["points"]["full_count"] = pm["count"]
    files = [c["file"] for c in chunks] + [m["grids"]["file"]]
    new["size_bytes"] = int(sum((dst_dir / f).stat().st_size for f in files))
    (dst_dir / MANIFEST).write_text(json.dumps(_jsonable(new), indent=1, allow_nan=False))
    return new


def read_grids(item_dir: str | Path) -> dict[str, np.ndarray]:
    item_dir = Path(item_dir)
    m = read_manifest(item_dir)
    if m is None:
        raise FileNotFoundError(f"no ready item in {item_dir}")
    raw = (item_dir / m["grids"]["file"]).read_bytes()
    out = {}
    for name, a in m["grids"]["arrays"].items():
        count = int(np.prod(a["shape"])) if a["shape"] else 1
        out[name] = np.frombuffer(raw, dtype="<f4", count=count, offset=a["offset"]).reshape(a["shape"])
    return out
