"""Content fingerprints of NPZ sample files: the check that accepts a regenerated file by its arrays, not its bytes.

A regenerated sample file matches its listed sha256 only where the compression library and the floating-point
routines equal those of the machine that wrote it. On another operating system the arrays can be the same while the
bytes differ (another zlib), or the coordinates can differ in their last bits (other math routines). The fingerprint
of a file, recorded once from the stored file, lets a restore accept such a file without the original:

* ``content``: sha256 over every array (name, dtype, shape, raw C-order bytes, in name order); equal content gives
  equal value whatever the compressed bytes are;
* per array: dtype and shape; for an integer, boolean or string array the sha256 of its bytes (it must match
  exactly); for a float array with at most ``SMALL`` elements its values; for a larger float array, per column of
  its last axis, the minimum, the maximum and three weighted sums ``sum(w_k[i] * x[i])`` with their bounds
  ``sum(|w_k[i] * x[i]|)`` (``w_0 = 1``; ``w_1``, ``w_2`` in [-1, 1) from a fixed integer hash of the element
  index, so a reordering of the points changes them).

``compare`` gives one of three levels (a restore checks the bytes first: level ``bytes``):

* ``content``: the content hash matches (only the compressed bytes differ);
* ``equivalent``: names, dtypes, shapes and every non-float array match exactly, and every float value, minimum,
  maximum and weighted sum lies within ``RTOL`` of the recorded one (relative to the value, or for a sum to its
  bound). ``RTOL = 2**-20`` admits about eight float32 rounding steps per element and rejects any change beyond the
  last bits. It does not bound every single coordinate: one point moved by a few centimetres among
  tens of thousands stays within the sums' tolerance. The changes a regeneration can bring (another
  compression library, other rounding, another random draw, another point count) change many values, the
  point count or an integer array, and are rejected;
* ``differs``: anything else; the file is not accepted.

The record is one JSON object per line, ``{"path", "size", "sha256", "content", "arrays"}``, sorted by path and
gzip-compressed without a timestamp (equal records give equal bytes).
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

SMALL = 64                       # float arrays up to this size are recorded by value
RTOL = 2.0 ** -20                # relative tolerance of an equivalent float (about 8 float32 rounding steps)
N_WEIGHTS = 2                    # pseudo-random weighted sums per column, besides the plain sum
CONTENT_NAME = "content.jsonl.gz"
LEVELS = ("bytes", "content", "equivalent")      # the accepted levels, strictest first


def _splitmix64(x: np.ndarray) -> np.ndarray:
    """The splitmix64 finalizer on uint64 (wrapping integer arithmetic: the same on every platform)."""
    with np.errstate(over="ignore"):
        x = (x + np.uint64(0x9E3779B97F4A7C15)).astype(np.uint64)
        x = ((x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)).astype(np.uint64)
        x = ((x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)).astype(np.uint64)
        return x ^ (x >> np.uint64(31))


def weights(n: int, k: int) -> np.ndarray:
    """Weights in [-1, 1) of elements 0..n-1 for sum k (k >= 1), from the element index only."""
    idx = np.arange(n, dtype=np.uint64) + np.uint64(k) * np.uint64(0x100000000)
    u = (_splitmix64(idx) >> np.uint64(11)).astype(np.float64) * (2.0 ** -53)
    return 2.0 * u - 1.0


def _is_float(a: np.ndarray) -> bool:
    return a.dtype.kind in "fc"


def _sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def content_sha256(arrays: Mapping[str, np.ndarray]) -> str:
    """sha256 over the arrays in name order: name, dtype, shape and raw C-order bytes."""
    h = hashlib.sha256()
    for name in sorted(arrays):
        a = np.asarray(arrays[name])
        h.update(json.dumps([name, a.dtype.str, list(a.shape)]).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def _columns(a: np.ndarray) -> np.ndarray:
    """A float array as (n, columns): the last axis of a 2-D array is its columns, anything else one column."""
    a = np.asarray(a, dtype=np.float64)
    return a.reshape(len(a), -1) if a.ndim == 2 else a.reshape(-1, 1)


def column_stats(a: np.ndarray) -> list[list[float]]:
    """Per column: [min, max, s_0, b_0, s_1, b_1, ...] (NaN-free arrays; NaN entries are counted out)."""
    cols = _columns(a)
    n = cols.shape[0]
    ws = [np.ones(n)] + [weights(n, k) for k in range(1, N_WEIGHTS + 1)]
    out = []
    for c in cols.T:
        ok = np.isfinite(c)
        v = c[ok]
        row = [float(v.min()) if v.size else 0.0, float(v.max()) if v.size else 0.0]
        for w in ws:
            p = w[ok] * v
            row += [float(p.sum()), float(np.abs(p).sum())]
        row.append(int((~ok).sum()))
        out.append(row)
    return out


def fingerprint(arrays: Mapping[str, Any]) -> dict:
    """The fingerprint of the arrays of one file (see the module docstring)."""
    arrs = {k: np.asarray(v) for k, v in arrays.items()}
    spec: dict[str, dict] = {}
    for name in sorted(arrs):
        a = arrs[name]
        d: dict[str, Any] = {"dtype": a.dtype.str, "shape": list(a.shape)}
        if not _is_float(a):
            d["sha256"] = _sha(a)
        elif a.size <= SMALL:
            d["values"] = [None if not np.isfinite(x) else float(x) for x in a.astype(np.float64).ravel()]
        else:
            d["sha256"] = _sha(a)
            d["stats"] = column_stats(a)
        spec[name] = d
    return {"content": content_sha256(arrs), "arrays": spec}


def load_npz(data: bytes | str | os.PathLike) -> dict[str, np.ndarray]:
    """The arrays of an NPZ file, from its bytes or its path (no pickles)."""
    src = io.BytesIO(data) if isinstance(data, (bytes, bytearray)) else data
    with np.load(src, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _rel_dev(new: float, old: float, scale: float) -> float:
    if new == old:
        return 0.0
    return abs(new - old) / scale if scale > 0 else float("inf")


def compare(arrays: Mapping[str, Any], fp: Mapping) -> tuple[str, float, list[str]]:
    """(level, largest relative deviation, reasons) of ``arrays`` against the fingerprint ``fp``."""
    arrs = {k: np.asarray(v) for k, v in arrays.items()}
    if content_sha256(arrs) == fp["content"]:
        return "content", 0.0, []
    spec = fp["arrays"]
    reasons: list[str] = []
    if set(arrs) != set(spec):
        return "differs", float("inf"), [f"arrays {sorted(set(arrs) ^ set(spec))} added or missing"]
    worst = 0.0
    for name, d in spec.items():
        a = arrs[name]
        if a.dtype.str != d["dtype"] or list(a.shape) != d["shape"]:
            reasons.append(f"{name}: {a.dtype.str}{list(a.shape)} instead of {d['dtype']}{d['shape']}")
            continue
        if "values" in d:
            new = [None if not np.isfinite(x) else float(x) for x in a.astype(np.float64).ravel()]
            for x, y in zip(new, d["values"]):
                if (x is None) != (y is None):
                    reasons.append(f"{name}: a non-finite value moved")
                    break
                if x is not None:
                    worst = max(worst, _rel_dev(x, y, max(abs(x), abs(y))))
            continue
        if "stats" not in d:
            if _sha(a) != d["sha256"]:
                reasons.append(f"{name}: {a.dtype.str} values differ")
            continue
        if _sha(a) == d["sha256"]:
            continue
        for ci, (got, want) in enumerate(zip(column_stats(a), d["stats"])):
            if got[-1] != want[-1]:
                reasons.append(f"{name}[:, {ci}]: {got[-1]} non-finite values instead of {want[-1]}")
                continue
            span = max(abs(want[0]), abs(want[1]), abs(got[0]), abs(got[1]))
            worst = max(worst, _rel_dev(got[0], want[0], span), _rel_dev(got[1], want[1], span))
            for j in range(2, len(want) - 1, 2):
                bound = max(want[j + 1], got[j + 1])
                worst = max(worst, _rel_dev(got[j], want[j], bound))
    if reasons:
        return "differs", float("inf"), reasons
    if worst > RTOL:
        return "differs", worst, [f"largest relative deviation {worst:.3g} > {RTOL:.3g}"]
    return "equivalent", worst, []


ROW_KEYS = ("path", "size", "sha256", "content", "arrays")


def record_bytes(rows: Iterable[Mapping]) -> bytes:
    """The gzip-compressed JSON lines of ``rows`` (sorted by path, keys in ``ROW_KEYS`` order with ``path`` first,
    no timestamp: equal rows give equal bytes)."""
    body = "".join(json.dumps({k: r[k] for k in ROW_KEYS}, separators=(",", ":")) + "\n"
                   for r in sorted(rows, key=lambda r: r["path"])).encode()
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0, compresslevel=9) as gz:
        gz.write(body)
    return buf.getvalue()


_PREFIX = '{"path":"'


def read_record(path: str | os.PathLike, only: Iterable[str] | None = None) -> dict[str, dict]:
    """path -> row of a content record; with ``only`` just the rows of those paths (the others are not parsed)."""
    want = None if only is None else set(only)
    out: dict[str, dict] = {}
    if want is not None and not want:
        return out
    with gzip.open(Path(path), "rt") as fh:
        for line in fh:
            if want is not None and line.startswith(_PREFIX):
                if line[len(_PREFIX):line.index('"', len(_PREFIX))] not in want:
                    continue
            r = json.loads(line)
            if want is None or r["path"] in want:
                out[r["path"]] = r
    return out


def fingerprint_file(root: str | os.PathLike, rel: str, listed: tuple[int, str] | None = None) -> dict:
    """The record row of ``root/rel``; with ``listed`` (size, sha256) the file must have those bytes."""
    data = (Path(root) / rel).read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if listed is not None and (len(data) != int(listed[0]) or sha != listed[1]):
        raise ValueError(f"{rel}: {len(data)} bytes, sha256 {sha[:16]}, not the listed {listed[0]}, {listed[1][:16]}")
    return {"path": rel, "size": len(data), "sha256": sha, **fingerprint(load_npz(data))}
