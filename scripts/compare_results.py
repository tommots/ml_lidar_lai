#!/usr/bin/env python
"""Compare a reproduced result tree with the published one: every file of both, numbers within a tolerance.

    python scripts/compare_results.py <published> <reproduced> [--rtol 1e-6] [--atol 1e-9] [--report FILE]
                                      [--include GLOB ...] [--exclude GLOB ...] [--replace OLD=NEW ...]

<published> and <reproduced> are two folders of the same layout, e.g. a run's eval/ folder and the --out-dir of a
re-evaluation, a run bundle and its copy evaluated again, or runs/summary/exp21_23/ and the --out-root tree of the
make_paper_v2*.py wrappers (README.md §4). A reproduced tree names its own folder in source lines and path columns;
``--replace OLD=NEW`` rewrites such strings in the reproduced text files before they are compared (e.g.
``--replace <out-root>=runs/summary/exp21_23``). Every file path found in either folder is compared:

    identical      the bytes are equal
    equal          .csv, .csv.gz, .json, .npz: the same columns, keys, arrays and shapes; every number within
                   |a - b| <= atol + rtol * |b|, every other value equal (NaN equals NaN)
    differs        anything else for those types and for text (.tex, .txt, .md, .yaml); the first difference is shown
    binary         another file type whose bytes differ (figures: a PDF carries its creation date); not compared
    only in one    present in one folder only

Exit code 0 when no file differs and none is only in one folder, 1 otherwise. The report (--report, JSON) lists
every file with its result and, for numbers, the largest absolute and relative deviation.
"""
from __future__ import annotations

import argparse
import fnmatch
import gzip
import io
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TEXT = (".tex", ".txt", ".md", ".yaml", ".yml", ".tsv", ".log")


def _files(root: Path, include: list[str], exclude: list[str]) -> set[str]:
    out = set()
    for p in root.rglob("*"):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            if (not include or any(fnmatch.fnmatch(rel, g) for g in include)) and \
                    not any(fnmatch.fnmatch(rel, g) for g in exclude):
                out.add(rel)
    return out


class Cmp:
    """Numeric comparison with a running maximum of the deviations."""

    def __init__(self, rtol: float, atol: float):
        self.rtol, self.atol = rtol, atol
        self.max_abs, self.max_rel, self.n = 0.0, 0.0, 0

    def arrays(self, a: np.ndarray, b: np.ndarray) -> bool:
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape:
            return False
        if a.dtype.kind in "biuf" and b.dtype.kind in "biuf":
            a64, b64 = a.astype(np.float64), b.astype(np.float64)
            nan = np.isnan(a64) | np.isnan(b64)
            if not np.array_equal(np.isnan(a64), np.isnan(b64)):
                return False
            d = np.abs(a64 - b64)[~nan]
            ref = np.abs(b64)[~nan]
            if d.size:
                self.n += d.size
                self.max_abs = max(self.max_abs, float(d.max()))
                with np.errstate(divide="ignore", invalid="ignore"):
                    r = np.where(ref > 0, d / ref, np.where(d > 0, np.inf, 0.0))
                self.max_rel = max(self.max_rel, float(r.max()))
            return bool(np.all(d <= self.atol + self.rtol * ref))
        return np.array_equal(a.astype(str), b.astype(str))

    def values(self, a, b) -> bool:
        if isinstance(a, bool) or isinstance(b, bool):
            return a == b
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            if math.isnan(a) or math.isnan(b):
                return math.isnan(a) and math.isnan(b)
            return self.arrays(np.array([a]), np.array([b]))
        if isinstance(a, dict) and isinstance(b, dict):
            return a.keys() == b.keys() and all(self.values(a[k], b[k]) for k in a)
        if isinstance(a, list) and isinstance(b, list):
            return len(a) == len(b) and all(self.values(x, y) for x, y in zip(a, b))
        return a == b


class _Buf:
    """File contents in memory, with the reads compare_file needs."""

    def __init__(self, data: bytes, name: str):
        self.data, self.name = data, name

    def read_bytes(self) -> bytes:
        return self.data

    def read_text(self) -> str:
        return self.data.decode(errors="replace")


def _read_csv(p) -> pd.DataFrame:
    data = p.read_bytes()
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    return pd.read_csv(io.BytesIO(data), low_memory=False)


def _text_like(name: str) -> bool:
    return name.endswith((".csv", ".json", *TEXT)) or name.endswith(".csv.gz")


def compare_file(a: Path, b: Path, rtol: float, atol: float, replace: list[tuple[str, str]] | None = None) -> dict:
    """The result of one file pair (``a`` reproduced, ``b`` published)."""
    name = b.name.lower()
    da, db = a.read_bytes(), b.read_bytes()
    if replace and _text_like(name):
        gz = name.endswith(".gz")
        t = (gzip.decompress(da) if gz else da).decode(errors="surrogateescape")
        for old, new in replace:
            t = t.replace(old, new)
        da = t.encode(errors="surrogateescape")
        if gz:
            db = gzip.decompress(db)
            name = name[:-3]
    if da == db:
        return {"result": "identical"}
    a, b = _Buf(da, a.name), _Buf(db, b.name)
    c = Cmp(rtol, atol)
    try:
        if name.endswith((".csv", ".csv.gz")):
            x, y = _read_csv(a), _read_csv(b)
            if list(x.columns) != list(y.columns) or x.shape != y.shape:
                return {"result": "differs", "detail": f"columns or shape: {list(x.columns)[:6]} {x.shape} vs "
                                                       f"{list(y.columns)[:6]} {y.shape}"}
            for col in y.columns:
                if not c.arrays(x[col].to_numpy(), y[col].to_numpy()):
                    return {"result": "differs", "detail": f"column {col!r}", **_dev(c)}
            return {"result": "equal", **_dev(c)}
        if name.endswith(".json"):
            ok = c.values(json.loads(a.read_text()), json.loads(b.read_text()))
            return {"result": "equal" if ok else "differs", **_dev(c)}
        if name.endswith(".npz"):
            with np.load(io.BytesIO(a.read_bytes()), allow_pickle=False) as za, \
                    np.load(io.BytesIO(b.read_bytes()), allow_pickle=False) as zb:
                if set(za.files) != set(zb.files):
                    return {"result": "differs", "detail": f"arrays {sorted(set(za.files) ^ set(zb.files))}"}
                for k in zb.files:
                    if not c.arrays(za[k], zb[k]):
                        return {"result": "differs", "detail": f"array {k!r}", **_dev(c)}
            return {"result": "equal", **_dev(c)}
        if name.endswith(TEXT) or name.endswith(".gz") and name[:-3].endswith(TEXT):
            ta, tb = a.read_bytes(), b.read_bytes()
            if ta[:2] == b"\x1f\x8b":
                ta = gzip.decompress(ta)
            if tb[:2] == b"\x1f\x8b":
                tb = gzip.decompress(tb)
            la, lb = ta.decode(errors="replace").splitlines(), tb.decode(errors="replace").splitlines()
            for i, (u, v) in enumerate(zip(la, lb)):
                if u != v:
                    return {"result": "differs", "detail": f"line {i + 1}: {u[:120]!r} vs {v[:120]!r}"}
            return {"result": "differs", "detail": f"{len(la)} vs {len(lb)} lines"}
    except (ValueError, OSError, json.JSONDecodeError, pd.errors.ParserError) as e:
        return {"result": "differs", "detail": f"unreadable: {type(e).__name__}: {e}"}
    return {"result": "binary"}


def _dev(c: Cmp) -> dict:
    return {"max_abs_dev": c.max_abs, "max_rel_dev": c.max_rel, "numbers": c.n}


def compare(published: Path, reproduced: Path, *, rtol: float = 1e-6, atol: float = 1e-9,
            include: list[str] | None = None, exclude: list[str] | None = None,
            replace: list[tuple[str, str]] | None = None) -> dict:
    fa = _files(reproduced, include or [], exclude or [])
    fb = _files(published, include or [], exclude or [])
    files: dict[str, dict] = {}
    for rel in sorted(fa | fb):
        if rel not in fb:
            files[rel] = {"result": "only in reproduced"}
        elif rel not in fa:
            files[rel] = {"result": "only in published"}
        else:
            files[rel] = compare_file(reproduced / rel, published / rel, rtol, atol, replace)
    counts: dict[str, int] = {}
    for r in files.values():
        counts[r["result"]] = counts.get(r["result"], 0) + 1
    return {"published": str(published), "reproduced": str(reproduced), "rtol": rtol, "atol": atol,
            "counts": counts, "files": files,
            "max_rel_dev": max((r.get("max_rel_dev", 0.0) for r in files.values()), default=0.0)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("published", type=Path)
    ap.add_argument("reproduced", type=Path)
    ap.add_argument("--rtol", type=float, default=1e-6)
    ap.add_argument("--atol", type=float, default=1e-9)
    ap.add_argument("--include", nargs="*", default=[], help="compare only paths matching these globs")
    ap.add_argument("--exclude", nargs="*", default=[], help="skip paths matching these globs")
    ap.add_argument("--replace", nargs="*", default=[], metavar="OLD=NEW",
                    help="rewrite OLD to NEW in the reproduced text files before comparing (e.g. its folder name)")
    ap.add_argument("--report", type=Path, default=None)
    a = ap.parse_args()
    repl = [tuple(r.split("=", 1)) for r in a.replace]
    if any(len(r) != 2 or not r[0] for r in repl):
        ap.error("--replace takes OLD=NEW")
    res = compare(a.published, a.reproduced, rtol=a.rtol, atol=a.atol, include=a.include, exclude=a.exclude,
                  replace=repl)
    bad = {k: v for k, v in res["files"].items() if v["result"] in ("differs", "only in published",
                                                                     "only in reproduced")}
    print(f"{len(res['files'])} file(s): " + ", ".join(f"{n} {k}" for k, n in sorted(res["counts"].items()))
          + f"; largest relative deviation of the numbers {res['max_rel_dev']:.3g}")
    for rel, r in sorted(bad.items())[:40]:
        print(f"  {r['result']:18s} {rel}" + (f"  ({r['detail']})" if r.get("detail") else ""))
    if len(bad) > 40:
        print(f"  ... {len(bad) - 40} more")
    if a.report:
        a.report.write_text(json.dumps(res, indent=1) + "\n")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
