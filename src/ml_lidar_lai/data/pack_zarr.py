"""Pack per-sample NPZ files into one Zarr group per split.

Streaming + chunked: at most ``chunk_samples`` samples are held in RAM at
any time, so this scales to all 70 stands × ~1000 samples without blowing
up host memory. NPZ reads inside each chunk are parallelized with a small
thread pool (I/O bound, GIL is released by zlib + numpy). The single Zarr
writer runs in the parent thread.

The on-disk layout is::

    <out_root>/<split>/store.zarr/
        metadata/
            stand_id        (N,)   string
            sample_id       (N,)   string
            pred_origin     (N, 3) float32
            pred_size       (N, 3) float32
            ctx_origin      (N, 3) float32
            ctx_size        (N, 3) float32
            profile         (N, n_z) float32
            total           (N,)   float32
            augmentation    (N,)   string
            point_offsets   (N+1,) int64       # CSR row pointer
        points/
            xyz             (TotalPoints, 3) float32
            n_returns       (TotalPoints,)   int8     # optional, LAS number_of_returns
            return_number   (TotalPoints,)   int8     # optional, LAS return_number
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

# Fixed string width on disk. Stand/sample/augmentation IDs in this project
# are well under this; using a fixed width avoids a pre-pass to compute it.
_STR_WIDTH = 128


def _open_zarr(path: Path):
    try:
        import zarr  # noqa: F401
    except ImportError as e:  # pragma: no cover - clear error
        raise ImportError(
            "zarr is required for the Zarr storage backend; install with `pip install zarr`."
        ) from e
    import zarr
    return zarr


@dataclass
class _SampleData:
    pred_origin: np.ndarray   # (3,)
    pred_size: np.ndarray     # (3,)
    ctx_origin: np.ndarray    # (3,)
    ctx_size: np.ndarray      # (3,)
    profile: np.ndarray       # (n_z,)
    total: float
    canopy_top_bin: int
    max_height_m: int
    stand_id: str
    sample_id: str
    augmentation: str
    xyz: np.ndarray                 # (k, 3) float32
    n_returns: np.ndarray | None    # (k,) int8 or None
    return_number: np.ndarray | None  # (k,) int8 or None


def _read_one(path: Path, n_z: int) -> _SampleData:
    with np.load(path, allow_pickle=False) as d:
        prof_i = d["profile_partial_lai"].astype(np.float32)
        if prof_i.size != n_z:
            raise ValueError(
                f"profile size mismatch in {path}: got {prof_i.size}, expected {n_z}"
            )
        return _SampleData(
            pred_origin=d["prediction_origin_world"].astype(np.float32),
            pred_size=d["prediction_size_m"].astype(np.float32),
            ctx_origin=d["context_origin_world"].astype(np.float32),
            ctx_size=d["context_size_m"].astype(np.float32),
            profile=prof_i,
            total=float(d["total_lai"]),
            canopy_top_bin=int(d["canopy_top_bin"]) if "canopy_top_bin" in d.files else -1,
            max_height_m=int(d["max_height_m"]) if "max_height_m" in d.files else 0,
            stand_id=str(d["stand_id"]),
            sample_id=str(d["sample_id"]),
            augmentation=str(d["augmentation"]) if "augmentation" in d.files else "",
            xyz=d["points_xyz"].astype(np.float32, copy=False),
            n_returns=(
                d["points_n_returns"].astype(np.int8, copy=False)
                if "points_n_returns" in d.files else None
            ),
            return_number=(
                d["points_return_number"].astype(np.int8, copy=False)
                if "points_return_number" in d.files else None
            ),
        )


def _batched(seq, n: int):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def _path_identity(p: Path) -> tuple[str, str]:
    """Return ``(stand_id, sample_id)`` derived from the NPZ file path.

    Layout produced by ``ml-lidar-lai-make-samples`` is
    ``<samples_root>/<stand_id>/<sample_id>.npz``. Used to filter
    already-packed samples in append mode without having to open NPZs.
    """
    return (p.parent.name, p.stem)


def _existing_identities(store_path: Path) -> set[tuple[str, str]]:
    """Read ``(stand_id, sample_id)`` pairs already present in a store."""
    import zarr
    root = zarr.open_group(str(store_path), mode="r")
    md = root["metadata"]
    n = int(md.attrs.get("n_samples", 0))
    if n == 0:
        return set()
    stands = md["stand_id"][:n]
    samples = md["sample_id"][:n]
    return {(str(s), str(x)) for s, x in zip(stands, samples)}


def pack_split_to_zarr(
    sample_paths: Iterable[Path],
    out_dir: Path,
    *,
    n_z: int,
    chunk_samples: int = 256,
    compressor: str = "blosc",
    num_workers: int = 8,
    append: bool = False,
) -> Path:
    """Convert a list of NPZ packed-sample files into a single Zarr group.

    Returns the path to ``out_dir/store.zarr``.

    Memory: at most ``chunk_samples`` decoded samples are held at once.
    For the typical setup (4096 pts × 12 B per sample) that's a few MB
    per chunk. ``num_workers`` threads are used to read+decompress NPZs
    in parallel within each chunk.

    If ``append=True`` and a store already exists at the target path, only
    NPZs whose ``(stand_id, sample_id)`` pair is not already present are
    appended. Existing data is left untouched. The point storage and
    metadata arrays grow in place; the ``point_offsets`` row pointer is
    rebuilt at the end. This makes it cheap to add new stands or new
    augmentations without re-packing anything that was already packed.
    """
    sample_paths = [Path(p) for p in sample_paths]
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    store_path = out_dir / "store.zarr"

    zarr = _open_zarr(store_path)
    if compressor == "blosc":
        from zarr.codecs import BloscCodec
        comp = BloscCodec(cname="zstd", clevel=3, shuffle="shuffle")
    else:
        comp = None

    str_dtype = f"<U{_STR_WIDTH}"
    point_chunk = 1_000_000  # ~12 MB per xyz chunk

    # ----- open or create store -----
    is_append = append and store_path.exists()
    if is_append:
        root = zarr.open_group(str(store_path), mode="r+")
        md = root["metadata"]
        pts_grp = root["points"]
        existing_n_z = int(md.attrs.get("n_z", n_z))
        if existing_n_z != int(n_z):
            raise ValueError(
                f"append: existing store has n_z={existing_n_z}, requested n_z={n_z}"
            )
        n_existing = int(md.attrs.get("n_samples", 0))
        has_n_returns = bool(md.attrs.get("has_n_returns", False))
        has_return_number = bool(md.attrs.get("has_return_number", False))
        # Bootstrap the offsets list from existing point_offsets (length n+1).
        if "point_offsets" in md:
            offsets = md["point_offsets"][: n_existing + 1].astype(np.int64).tolist()
            del md["point_offsets"]
        else:  # store without usable point_offsets; reset
            offsets = [0]
        xyz_arr = pts_grp["xyz"]
        nret_arr = pts_grp["n_returns"] if "n_returns" in pts_grp else None
        rnum_arr = pts_grp["return_number"] if "return_number" in pts_grp else None

        # Filter out NPZs already in the store (by (stand_id, sample_id)).
        already = _existing_identities(store_path)
        before = len(sample_paths)
        sample_paths = [p for p in sample_paths if _path_identity(p) not in already]
        skipped = before - len(sample_paths)
        if skipped:
            print(f"[pack-zarr] append: skipping {skipped} already-packed samples; "
                  f"adding {len(sample_paths)} new")
        if not sample_paths:
            # Nothing to add; rewrite point_offsets and update attrs only.
            md.create_array("point_offsets", data=np.asarray(offsets, dtype=np.int64),
                            chunks=(chunk_samples + 1,), compressors=comp)
            md.attrs["n_samples"] = int(n_existing)
            return store_path
    else:
        # Fresh write (overwrites any stale tree under store_path).
        root = zarr.open_group(str(store_path), mode="w")
        md = root.create_group("metadata")
        md.create_array("pred_origin",  shape=(0, 3),    chunks=(chunk_samples, 3),    dtype=np.float32, compressors=comp)
        md.create_array("pred_size",    shape=(0, 3),    chunks=(chunk_samples, 3),    dtype=np.float32, compressors=comp)
        md.create_array("ctx_origin",   shape=(0, 3),    chunks=(chunk_samples, 3),    dtype=np.float32, compressors=comp)
        md.create_array("ctx_size",     shape=(0, 3),    chunks=(chunk_samples, 3),    dtype=np.float32, compressors=comp)
        md.create_array("profile",      shape=(0, n_z),  chunks=(chunk_samples, n_z),  dtype=np.float32, compressors=comp)
        md.create_array("total",        shape=(0,),      chunks=(chunk_samples,),      dtype=np.float32, compressors=comp)
        md.create_array("canopy_top_bin", shape=(0,),    chunks=(chunk_samples,),      dtype=np.int64,   compressors=comp)
        md.create_array("stand_id",     shape=(0,),      chunks=(chunk_samples,),      dtype=str_dtype)
        md.create_array("sample_id",    shape=(0,),      chunks=(chunk_samples,),      dtype=str_dtype)
        md.create_array("augmentation", shape=(0,),      chunks=(chunk_samples,),      dtype=str_dtype)
        pts_grp = root.create_group("points")
        xyz_arr = pts_grp.create_array("xyz", shape=(0, 3), chunks=(point_chunk, 3),
                                       dtype=np.float32, compressors=comp)
        nret_arr = None  # created lazily on first sample that has it
        rnum_arr = None
        offsets = [0]
        has_n_returns = True
        has_return_number = True
        n_existing = 0

    n_added = 0
    n_workers = max(1, min(int(num_workers), 16))
    with ThreadPoolExecutor(max_workers=n_workers) as tp:
        for batch_paths in _batched(sample_paths, chunk_samples):
            results = list(tp.map(lambda p: _read_one(p, n_z), batch_paths))

            md["pred_origin"].append(np.stack([r.pred_origin for r in results]))
            md["pred_size"].append(np.stack([r.pred_size     for r in results]))
            md["ctx_origin"].append(np.stack([r.ctx_origin   for r in results]))
            md["ctx_size"].append(np.stack([r.ctx_size       for r in results]))
            md["profile"].append(np.stack([r.profile         for r in results]))
            md["total"].append(np.asarray([r.total           for r in results], dtype=np.float32))
            if "canopy_top_bin" not in md:
                md.create_array("canopy_top_bin", shape=(0,), chunks=(chunk_samples,),
                                dtype=np.int64, compressors=comp)
            md["canopy_top_bin"].append(np.asarray([r.canopy_top_bin for r in results], dtype=np.int64))
            md["stand_id"].append(np.asarray([r.stand_id        for r in results], dtype=str_dtype))
            md["sample_id"].append(np.asarray([r.sample_id      for r in results], dtype=str_dtype))
            md["augmentation"].append(np.asarray([r.augmentation for r in results], dtype=str_dtype))

            xyz_concat = (
                np.concatenate([r.xyz for r in results], axis=0)
                if results else np.zeros((0, 3), dtype=np.float32)
            )
            xyz_arr.append(xyz_concat)

            if has_n_returns:
                if any(r.n_returns is None for r in results):
                    has_n_returns = False
                else:
                    nret_concat = np.concatenate([r.n_returns for r in results], axis=0)
                    if nret_arr is None:
                        nret_arr = pts_grp.create_array(
                            "n_returns", shape=(0,), chunks=(point_chunk,),
                            dtype=np.int8, compressors=comp,
                        )
                    nret_arr.append(nret_concat)

            if has_return_number:
                if any(r.return_number is None for r in results):
                    has_return_number = False
                else:
                    rnum_concat = np.concatenate([r.return_number for r in results], axis=0)
                    if rnum_arr is None:
                        rnum_arr = pts_grp.create_array(
                            "return_number", shape=(0,), chunks=(point_chunk,),
                            dtype=np.int8, compressors=comp,
                        )
                    rnum_arr.append(rnum_concat)

            running = offsets[-1]
            for r in results:
                running += int(r.xyz.shape[0])
                offsets.append(running)

            n_added += len(results)
            del results, xyz_concat

    md.create_array("point_offsets", data=np.asarray(offsets, dtype=np.int64),
                    chunks=(chunk_samples + 1,), compressors=comp)
    md.attrs["n_z"] = int(n_z)
    md.attrs["n_samples"] = int(n_existing + n_added)
    md.attrs["has_n_returns"] = bool(has_n_returns)
    md.attrs["has_return_number"] = bool(has_return_number)
    # Tall-column metadata: read from first sample if available.
    if n_added > 0:
        try:
            with np.load(sample_paths[0], allow_pickle=False) as _d0:
                if "max_height_m" in _d0.files:
                    md.attrs["max_height_m"] = int(_d0["max_height_m"])
                if "prediction_size_z_m" in _d0.files:
                    md.attrs["prediction_size_z_m"] = int(_d0["prediction_size_z_m"])
        except Exception:
            pass
    return store_path


def drop_from_zarr(
    store_path: Path,
    *,
    drop_stand_ids: Iterable[str] = (),
    drop_augmentations: Iterable[str] = (),
    chunk_samples: int = 256,
    compressor: str = "blosc",
) -> tuple[Path, int]:
    """Rewrite a packed store, removing samples that match the given filters.

    Returns ``(store_path, n_dropped)``. The store is rebuilt next to the
    original (``<store>.tmp``) and atomically swapped in. This is the
    intended way to "exchange parts" of the data (e.g. replace one
    rotation augmentation by a re-generated version): drop the old
    samples here, then append the new ones with ``pack_split_to_zarr(
    ..., append=True)``.

    Cost: linear in the number of *kept* samples, since point xyz/n_returns
    must be re-emitted into a fresh contiguous layout. There is no way to
    delete rows from a Zarr array in place. For a few-percent change in
    contents this is still much cheaper than re-decoding all NPZs.
    """
    import shutil
    store_path = Path(store_path)
    if not store_path.exists():
        raise FileNotFoundError(store_path)

    drop_stands = set(drop_stand_ids)
    drop_augs = set(drop_augmentations)
    if not drop_stands and not drop_augs:
        return store_path, 0

    zarr = _open_zarr(store_path)
    if compressor == "blosc":
        from zarr.codecs import BloscCodec
        comp = BloscCodec(cname="zstd", clevel=3, shuffle="shuffle")
    else:
        comp = None
    str_dtype = f"<U{_STR_WIDTH}"
    point_chunk = 1_000_000

    src = zarr.open_group(str(store_path), mode="r")
    src_md = src["metadata"]
    n_src = int(src_md.attrs["n_samples"])
    n_z = int(src_md.attrs["n_z"])
    has_n_returns = bool(src_md.attrs.get("has_n_returns", False))
    has_return_number = bool(src_md.attrs.get("has_return_number", False))

    stand_ids = src_md["stand_id"][:n_src]
    augs = src_md["augmentation"][:n_src]
    keep = np.array(
        [(str(s) not in drop_stands) and (str(a) not in drop_augs)
         for s, a in zip(stand_ids, augs)],
        dtype=bool,
    )
    n_keep = int(keep.sum())
    n_drop = int(n_src - n_keep)
    if n_drop == 0:
        return store_path, 0

    src_offsets = src_md["point_offsets"][: n_src + 1].astype(np.int64)
    src_xyz = src["points/xyz"]
    src_nret = src["points/n_returns"] if "n_returns" in src["points"] else None
    src_rnum = src["points/return_number"] if "return_number" in src["points"] else None

    tmp_path = store_path.with_suffix(store_path.suffix + ".tmp")
    if tmp_path.exists():
        shutil.rmtree(tmp_path)
    dst = zarr.open_group(str(tmp_path), mode="w")
    dst_md = dst.create_group("metadata")
    for name, shape, chunks, dt in [
        ("pred_origin", (0, 3), (chunk_samples, 3), np.float32),
        ("pred_size",   (0, 3), (chunk_samples, 3), np.float32),
        ("ctx_origin",  (0, 3), (chunk_samples, 3), np.float32),
        ("ctx_size",    (0, 3), (chunk_samples, 3), np.float32),
        ("profile",     (0, n_z), (chunk_samples, n_z), np.float32),
        ("total",       (0,),  (chunk_samples,), np.float32),
        ("canopy_top_bin", (0,), (chunk_samples,), np.int64),
        ("stand_id",    (0,),  (chunk_samples,), str_dtype),
        ("sample_id",   (0,),  (chunk_samples,), str_dtype),
        ("augmentation",(0,),  (chunk_samples,), str_dtype),
    ]:
        dst_md.create_array(name, shape=shape, chunks=chunks, dtype=dt, compressors=comp)
    dst_pts = dst.create_group("points")
    dst_xyz = dst_pts.create_array("xyz", shape=(0, 3), chunks=(point_chunk, 3),
                                   dtype=np.float32, compressors=comp)
    dst_nret = None
    if src_nret is not None and has_n_returns:
        dst_nret = dst_pts.create_array("n_returns", shape=(0,), chunks=(point_chunk,),
                                        dtype=np.int8, compressors=comp)
    dst_rnum = None
    if src_rnum is not None and has_return_number:
        dst_rnum = dst_pts.create_array("return_number", shape=(0,), chunks=(point_chunk,),
                                        dtype=np.int8, compressors=comp)

    keep_idx = np.flatnonzero(keep)
    offsets = [0]
    for s0 in range(0, len(keep_idx), chunk_samples):
        sel = keep_idx[s0:s0 + chunk_samples]
        names_md = ["pred_origin", "pred_size", "ctx_origin", "ctx_size",
                    "profile", "total", "stand_id", "sample_id", "augmentation"]
        if "canopy_top_bin" in src_md:
            names_md.insert(6, "canopy_top_bin")
        for name in names_md:
            dst_md[name].append(src_md[name].get_orthogonal_selection(sel))
        for i in sel:
            a, b = int(src_offsets[i]), int(src_offsets[i + 1])
            xyz_block = src_xyz[a:b]
            dst_xyz.append(xyz_block)
            if dst_nret is not None:
                dst_nret.append(src_nret[a:b])
            if dst_rnum is not None:
                dst_rnum.append(src_rnum[a:b])
            offsets.append(offsets[-1] + (b - a))

    dst_md.create_array("point_offsets", data=np.asarray(offsets, dtype=np.int64),
                        chunks=(chunk_samples + 1,), compressors=comp)
    dst_md.attrs["n_z"] = int(n_z)
    dst_md.attrs["n_samples"] = int(n_keep)
    dst_md.attrs["has_n_returns"] = bool(dst_nret is not None)
    dst_md.attrs["has_return_number"] = bool(dst_rnum is not None)
    for k in ("max_height_m", "prediction_size_z_m"):
        if k in src_md.attrs:
            dst_md.attrs[k] = src_md.attrs[k]

    # Atomic swap.
    backup = store_path.with_suffix(store_path.suffix + ".bak")
    if backup.exists():
        shutil.rmtree(backup)
    store_path.rename(backup)
    tmp_path.rename(store_path)
    shutil.rmtree(backup)
    return store_path, n_drop


# --------------------------------------------------------------------------- #
# Per-subset packing                                                          #
# --------------------------------------------------------------------------- #
# A subset's stores live in data/<v>/subsets/<s>/zarr/<split>/store.zarr with a store_info.json sidecar beside each
# (ml_lidar_lai.data.specs.validate_store_info; content hash: specs.store_files + specs.store_content_sha256). The
# list of a split is the subset's splits.json, in list order; the pack parameters are the subset spec's ``pack`` block
# (subset.json) and are checked against the store that was written. A store is never overwritten, appended to,
# skipped by count, or deleted outside the temporary folder this code created:
#   * ``out=DIR`` (verification): DIR must not exist and must lie outside every data root; it receives
#     DIR/<split>/store.zarr and DIR/<split>/store_info.json (same names as in the subset folder);
#   * ``out=None`` (the subset folder itself): only for a caller that holds data/<v>/.lock and records the new
#     store_info.json files in the version records (ml-lidar-lai-pack-zarr without --out does both through
#     ml_lidar_lai.data.build), never for a frozen version; an existing store is refused. ``replace=True``
#     keeps it as ``<name>.replaced-<utc>``: the caller must then also account for the renamed old store, whose files
#     the version records rule classifies as records (the pack-zarr CLI does not offer it). A frozen subset of a
#     built version (the subsets of v1) may get a new store for a split that has none yet, once every entry of that
#     split's list exists (its missing copies regenerated); an existing store of a frozen subset is never replaced.
#   * ``subset_dir=DIR`` reads subset.json and splits.json from DIR (a subset folder built with
#     ``ml-lidar-lai-subset build --out DIR``) instead of data/<v>/subsets/<s>/; the entries still resolve against
#     data/<v>/. Only with ``out``.
import json as _json
import logging as _logging
import os as _os
import shutil as _shutil

_plog = _logging.getLogger(__name__)

# Arrays whose zarr.json fix the pack parameters.
_PACK_PARAM_ARRAYS = ("metadata/profile", "metadata/stand_id", "metadata/point_offsets", "points/xyz")
# Packages that fix the bytes of a store; compared with VERSION.json contract.env.pins.
PACK_ENV_PINS: tuple[str, ...] = ("numpy", "zlib", "zarr", "numcodecs")
_PARTIAL_PREFIX = ".pack.partial-"


class PackError(RuntimeError):
    """A pack request that would break the subset contract (never silently repaired)."""


def store_attrs(store: Path) -> dict:
    """The metadata attributes of a store, in the order zarr.json holds them (store_info.json ``attrs``)."""
    return _json.loads((Path(store) / "metadata" / "zarr.json").read_text())["attributes"]


def store_pack_params(store: Path) -> dict:
    """The pack block of a written store, read from its zarr.json files."""
    a = {k: _json.loads((Path(store) / k / "zarr.json").read_text()) for k in _PACK_PARAM_ARRAYS}
    attrs = store_attrs(store)
    codec = a["metadata/profile"]["codecs"][1]
    sc = a["metadata/stand_id"]["codecs"][1]
    chunk = lambda k: a[k]["chunk_grid"]["configuration"]["chunk_shape"][0]  # noqa: E731
    p = {"chunk_samples": chunk("metadata/profile"),
         "chunk_points": chunk("points/xyz"),
         "codec": {"name": codec["name"], "cname": codec["configuration"]["cname"],
                   "clevel": codec["configuration"]["clevel"], "shuffle": codec["configuration"]["shuffle"]},
         "string_codec": {"name": sc["name"], "level": sc["configuration"]["level"]},
         "n_z": attrs["n_z"], "max_height_m": attrs["max_height_m"],
         "prediction_size_z_m": attrs["prediction_size_z_m"]}
    if chunk("metadata/point_offsets") != p["chunk_samples"] + 1 or chunk("metadata/stand_id") != p["chunk_samples"]:
        raise PackError(f"{store}: chunking differs from chunk_samples {p['chunk_samples']}")
    return p


def running_versions() -> dict[str, str]:
    import zlib

    import numcodecs
    import zarr
    return {"numpy": np.__version__, "zlib": zlib.ZLIB_RUNTIME_VERSION, "zarr": zarr.__version__,
            "numcodecs": numcodecs.__version__}


def env_drift(ref, keys: tuple[str, ...] = PACK_ENV_PINS) -> list[str]:
    """Differences between the running packages and the version's pins (VERSION.json contract.env.pins)."""
    vj = Path(ref.version_json)
    if not vj.is_file():
        return [f"{vj}: missing, so no environment pins to compare with"]
    pins = (((_json.loads(vj.read_text()).get("spec") or {}).get("contract") or {}).get("env") or {}).get("pins") or {}
    run = running_versions()
    return [f"{k}: running {run[k]}, {ref.version} pins {pins.get(k)}" for k in keys if pins.get(k) != run[k]]


def make_store_info(ref, split: str, rel_entries: list[str], store: Path, *, spec_sha256: str,
                    pack: dict, hardlinked_with: str | None = None) -> dict:
    """The validated store_info.json document of a store packed from ``rel_entries`` (the split list, in order)."""
    from . import layout as L
    from . import specs as S

    attrs = store_attrs(store)
    n = int(attrs["n_samples"])
    if n != len(rel_entries):
        raise PackError(f"{store}: n_samples {n} != {len(rel_entries)} list entries")
    files = S.store_files(store)
    info = {
        "version": ref.version, "subset": ref.subset, "split": split,
        "store": f"subsets/{ref.subset}/zarr/{split}/{L.STORE_NAME}", "n": n,
        "list": {"file": f"subsets/{ref.subset}/{L.SPLITS_FILE}", "split": split, "n": len(rel_entries),
                 "sha256": L.list_sha256(rel_entries)},
        "spec_sha256": spec_sha256,
        "pack": pack,
        "attrs": attrs,
        "files": {"n": len(files), "bytes": sum(s for _, s, _ in files),
                  "content_sha256": S.store_content_sha256(files)},
        "release": None,
        "hardlinked_with": hardlinked_with,
    }
    return S.validate_store_info(info, where=f"{ref.version}/subsets/{ref.subset}/zarr/{split}/{L.STORE_INFO}")


def _rename_noreplace(src: Path, dst: Path) -> None:
    """rename(2) that fails with EEXIST instead of replacing ``dst`` (renameat2 RENAME_NOREPLACE)."""
    import ctypes
    import ctypes.util
    import errno

    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
        fn = libc.renameat2
    except (OSError, AttributeError):
        fn = None
    if fn is not None:
        r = fn(-100, _os.fsencode(str(src)), -100, _os.fsencode(str(dst)), 1)   # AT_FDCWD, RENAME_NOREPLACE
        if r == 0:
            return
        e = ctypes.get_errno()
        if e not in (errno.EINVAL, errno.ENOSYS):
            raise OSError(e, _os.strerror(e), str(dst))
    if _os.path.lexists(dst):
        raise FileExistsError(errno.EEXIST, "exists", str(dst))
    _os.rename(src, dst)


def _write_noclobber(path: Path, data: bytes) -> None:
    """Publish a new file: tmp in the target folder, fsync, os.link(tmp, path), unlink tmp (EEXIST is an error).
    The file is read-only (0444, like every published file of the layout)."""
    tmp = path.with_name(f".{path.name}.tmp-{_os.getpid()}")
    with open(tmp, "xb") as f:
        f.write(data)
        f.flush()
        _os.fchmod(f.fileno(), 0o444)
        _os.fsync(f.fileno())
    try:
        _os.link(tmp, path)
    finally:
        _os.unlink(tmp)


def _under_any(path: Path, bases: list[str]) -> str | None:
    real = _os.path.realpath(_os.path.abspath(str(path)))
    for b in bases:
        if real == b or real.startswith(b.rstrip(_os.sep) + _os.sep):
            return b
    return None


def _data_roots(ref) -> list[str]:
    from . import layout as L
    roots = {_os.path.realpath(L.REPO / "data"), _os.path.realpath(L.data_root()), _os.path.realpath(ref.root)}
    roots.update(_os.path.realpath(p) for p in L.LEGACY_DATA_PREFIXES)
    return sorted(roots)


def _subset_record(ref, subset_dir=None) -> dict:
    from . import layout as L
    p = Path(subset_dir) / L.SUBSET_JSON if subset_dir is not None else Path(ref.subset_json)
    if not p.is_file():
        raise PackError(f"{p}: missing (pack-zarr packs the lists a built subset pins)")
    d = _json.loads(p.read_text())
    if (d.get("version"), d.get("subset")) != (ref.version, ref.subset):
        raise PackError(f"{p}: names {d.get('version')}/{d.get('subset')}")
    for k in ("spec_sha256", "spec", "lists"):
        if k not in d:
            raise PackError(f"{p}: no {k!r}")
    if not isinstance(d["spec"].get("pack"), dict):
        raise PackError(f"{p}: the subset spec has no 'pack' block (the pack parameters are part of the subset)")
    return d


def _twin_test_store(ref, record: dict, split: str, rel: list[str]):
    """(store, 'subsets/<parent>/zarr/test/store.zarr', content_sha256) of the parent's test store when a z-shift
    child packs its test split in place and that store holds the same list with the same pack block (docs/DATA.md
    §7: the z-shift test store is a hard-linked twin of the parent's); else None (packed in full)."""
    from . import layout as L
    from . import specs as S

    parent = (record.get("parent") or {}).get("subset")
    if split != "test" or not parent:
        return None
    pref = L.DatasetRef(ref.version, parent, ref.root)
    info_p, store = pref.store_info("test"), pref.zarr_store("test")
    if not (info_p.is_file() and store.is_dir()):
        return None
    pinfo = S.validate_store_info(_json.loads(info_p.read_text()), where=str(info_p))
    if (pinfo["list"]["n"], pinfo["list"]["sha256"]) != (len(rel), L.list_sha256(rel)) \
            or pinfo["pack"] != record["spec"]["pack"]:
        return None
    return store, f"subsets/{parent}/zarr/test/{L.STORE_NAME}", pinfo["files"]["content_sha256"]


def _link_tree(src: Path, dst: Path) -> None:
    """Hard-link every regular file of the store ``src`` into the new folder ``dst`` (same relative paths)."""
    import stat as _stat

    _os.mkdir(dst)
    for dp, dns, fns in _os.walk(src, followlinks=False):
        rel = Path(dp).relative_to(src)
        for n in dns:
            if not _stat.S_ISDIR(_os.lstat(Path(dp) / n).st_mode):
                raise PackError(f"{Path(dp) / n}: not a folder (a store holds no symlinks)")
            _os.mkdir(dst / rel / n)
        for n in fns:
            if not _stat.S_ISREG(_os.lstat(Path(dp) / n).st_mode):
                raise PackError(f"{Path(dp) / n}: not a regular file")
            _os.link(Path(dp) / n, dst / rel / n)


def _replace_aside(paths: list[Path]) -> None:
    import time
    utc = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    for p in paths:
        if _os.path.lexists(p):
            dst, i = p.with_name(f"{p.name}.replaced-{utc}"), 0
            while _os.path.lexists(dst):     # two replacements within one second
                i += 1
                dst = p.with_name(f"{p.name}.replaced-{utc}-{i}")
            _rename_noreplace(p, dst)


def pack_subset(ref, splits=None, *, out=None, lock_held: bool = False, workers: int = 8,
                chunk_samples: int | None = None, n_z: int | None = None, replace: bool = False,
                allow_env_drift: bool = False, subset_dir=None, log=None,
                progress: dict | None = None) -> dict[str, dict]:
    """Pack the splits of a subset (``ref``: layout.DatasetRef with a subset) into zarr stores + store_info.json.

    ``splits``: the splits to pack (default: every non-empty split of splits.json, in its order). Returns
    {split: {"store": Path, "store_info": Path, "info": dict}}. See the block comment above for ``out``,
    ``lock_held`` and ``replace``. The environment is compared with the version's pins: a drift is refused for the
    subset folder (unless ``allow_env_drift``) and reported for ``out``. ``progress``: a dict that receives each
    split as soon as its store and store_info.json are published (so a caller can record the finished splits when a
    later one fails). Published stores are read-only (files 0444, folders 0755).
    """
    from . import layout as L
    from . import specs as S

    say = log or _plog.info
    if ref.subset is None:
        raise PackError(f"{ref.version}: pack-zarr packs a subset (dataset.subset is missing)")
    if subset_dir is not None and out is None:
        raise PackError("subset_dir (a subset folder built elsewhere) is packed only into out=<new folder>")
    record = _subset_record(ref, subset_dir)
    splits_file = Path(subset_dir) / L.SPLITS_FILE if subset_dir is not None else Path(ref.splits_file)
    spec = record["spec"]
    pack_spec = spec["pack"]
    if chunk_samples is not None and int(chunk_samples) != int(pack_spec["chunk_samples"]):
        raise PackError(f"--chunk-samples {chunk_samples} != the subset's pack.chunk_samples {pack_spec['chunk_samples']}")
    if n_z is not None and int(n_z) != int(pack_spec["n_z"]):
        raise PackError(f"the config's n_z {n_z} != the subset's pack.n_z {pack_spec['n_z']}")
    if int(pack_spec["chunk_points"]) != 1_000_000:
        raise PackError(f"pack.chunk_points {pack_spec['chunk_points']}: this packer writes 1000000-point chunks")

    drift = env_drift(ref)
    if out is None:
        if not lock_held:
            raise PackError(
                f"packing into {ref.zarr_dir} adds files to {ref.version}: it runs under data/{ref.version}/.lock and "
                f"its store_info.json files are recorded in checks/records.sha256 (ml-lidar-lai-pack-zarr without --out, "
                f"or ml-lidar-lai-subset build --pack, do both); use out=<new folder> for a verification copy")
        vj = Path(ref.version_json)
        v_life = ((_json.loads(vj.read_text()).get("spec") or {}).get("lifecycle")) if vj.is_file() else None
        if v_life == "frozen":
            raise PackError(f"{ref.version}/{ref.subset}: frozen (version {v_life}, subset {spec.get('lifecycle')}); "
                            f"a frozen version is never packed in place")
        if spec.get("lifecycle") == "frozen" and replace:
            raise PackError(f"{ref.version}/{ref.subset}: a frozen subset's store is never replaced (it gets new "
                            "stores only, for splits without one)")
        if drift and not allow_env_drift:
            raise PackError("environment drift against VERSION.json (store bytes depend on it): " + "; ".join(drift)
                            + " (allow_env_drift / --allow-env-drift to proceed, recorded in the log)")
        base_dir = Path(ref.zarr_dir)
    else:
        out = Path(out)
        hit = _under_any(out, _data_roots(ref))
        if hit:
            raise PackError(f"--out {out}: inside the data root {hit}; a verification pack goes to a scratch folder")
        if _os.path.lexists(out):
            raise PackError(f"--out {out}: exists (a verification pack writes a new folder)")
        base_dir = out
    for d in drift:
        say(f"pack-zarr: environment drift: {d}")

    lists = L.read_list_file(splits_file, ref=ref)
    files_by_split = lists.get("files") or {}
    pinned = (record["lists"].get(L.SPLITS_FILE) or {})
    targets = list(splits) if splits else [k for k, v in files_by_split.items() if v]
    rel_by_split: dict[str, list[str]] = {}
    for split in targets:
        if split not in L.SPLITS:
            raise PackError(f"unknown split {split!r}")
        files = files_by_split.get(split) or []
        if not files:
            raise PackError(f"{splits_file}: split {split!r} is empty")
        rel = [ref.relativize(p) for p in files]
        got = {"n": len(rel), "sha256": L.list_sha256(rel)}
        want = pinned.get(split)
        if not isinstance(want, dict) or {"n": want.get("n"), "sha256": want.get("sha256")} != got:
            raise PackError(f"{splits_file}: {split} list n={got['n']} sha256={got['sha256'][:12]} is not the "
                            f"list subset.json pins ({want})")
        rel_by_split[split] = rel
        target = base_dir / split
        if out is None and spec.get("lifecycle") == "frozen":
            gone = [e for e in rel if not Path(ref.resolve(e)).is_file()]
            if gone:
                raise PackError(f"{ref.version}/{ref.subset} {split}: {len(gone)} of {len(rel)} list entries are not "
                                f"in the base, e.g. {gone[0]} (deleted copies of the regeneration oracle: "
                                "regenerate them first); a frozen subset gets a new store only when every entry exists")
        if out is None:
            stale = sorted(p.name for p in target.glob(f"{_PARTIAL_PREFIX}*")) if target.is_dir() else []
            if stale:
                raise PackError(f"{target}: leftover partial pack(s) {stale} of an interrupted run; inspect and remove")
            existing = [p for p in (target / L.STORE_NAME, target / L.STORE_INFO) if _os.path.lexists(p)]
            if existing and not replace:
                raise PackError(f"{existing[0]}: exists; a store is never overwritten (a changed subset needs a new "
                                f"name; --out <folder> packs a verification copy)")
            if existing:
                old = target / L.STORE_INFO
                old_info = _json.loads(old.read_text()) if old.is_file() else {}
                if old_info.get("hardlinked_with") or old_info.get("migrated_from"):
                    raise PackError(f"{old}: a migrated or hard-linked store is never replaced")

    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.mkdir()   # FileExistsError if it appeared meanwhile
    result: dict[str, dict] = progress if progress is not None else {}
    for split in targets:
        rel = rel_by_split[split]
        abs_files = [str(ref.resolve(e)) for e in rel]
        target = base_dir / split
        from .build import make_dirs

        make_dirs(target)
        partial = target / f"{_PARTIAL_PREFIX}{_os.getpid()}"
        partial.mkdir()
        try:
            say(f"pack-zarr: {ref.version}/{ref.subset} {split}: {len(abs_files)} samples -> {target}")
            twin = _twin_test_store(ref, record, split, rel) if out is None else None
            store_tmp = partial / "store.zarr"
            if twin is not None:
                _link_tree(twin[0], store_tmp)
                say(f"pack-zarr: {split}: hard-linked twin of {twin[1]} (the parent's test list and pack block)")
            else:
                pack_split_to_zarr(abs_files, partial, n_z=int(pack_spec["n_z"]),
                                   chunk_samples=int(pack_spec["chunk_samples"]), num_workers=workers)
            got_pack = store_pack_params(store_tmp)
            if got_pack != dict(pack_spec):
                raise PackError(f"{split}: the written store has pack parameters {got_pack}, the subset pins {pack_spec}")
            info = make_store_info(ref, split, rel, store_tmp, spec_sha256=record["spec_sha256"], pack=got_pack,
                                   hardlinked_with=twin[1] if twin is not None else None)
            if twin is not None and info["files"]["content_sha256"] != twin[2]:
                raise PackError(f"{split}: the twin's content sha256 differs from {twin[1]}'s store_info.json")
            if out is None and replace:
                _replace_aside([target / L.STORE_NAME, target / L.STORE_INFO])
            _rename_noreplace(store_tmp, target / L.STORE_NAME)
            partial.rmdir()
        except BaseException:
            _shutil.rmtree(partial, ignore_errors=True)   # only the temporary folder this call created
            raise
        from .build import seal_tree

        seal_tree(target / L.STORE_NAME)
        info_path = target / L.STORE_INFO
        _write_noclobber(info_path, (_json.dumps(info, indent=2) + "\n").encode())
        say(f"pack-zarr: {split}: n={info['n']} files={info['files']['n']} content_sha256={info['files']['content_sha256']}")
        result[split] = {"store": target / L.STORE_NAME, "store_info": info_path, "info": info}
    return result
