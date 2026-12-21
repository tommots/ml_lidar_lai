"""Static export of the LAI canopy viewer (FORMAT.md §5).

Inputs:  ready items of the cache, chosen by ids or fnmatch patterns over catalog ids
         (default: every ready item), and the viewer files in ``web/``.
Outputs: a self-contained folder for any static web host:

    DIR/index.html, DIR/js/, DIR/css/ ...   copy of the web/ tree
    DIR/catalog.json                        catalog (FORMAT.md §3), mode 'static', only the
                                            exported items and their groups
    DIR/cache/items/<id>/                   the items, points cut to ``max_points`` (fmt.copy_item:
                                            the stored order is random, so the kept prefix is a
                                            uniform subsample)
    DIR/README.txt                          hosting notes
    DIR/.lai_export.json                    what this export wrote (a later --force export
                                            removes exactly those files first)

Selected items that are not prepared are an error that lists them: the export never prepares
anything implicitly (``ready_only`` skips them instead). A non-empty DIR is refused unless
``force``; DIR may not overlap the cache or web/.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from . import fmt
from .catalog import ITEM_ID_RE, TITLE, Catalog
from .config import DEFAULT_CACHE, WEB_DIR

RECORD = ".lai_export.json"
SKIP_NAMES = ("__pycache__",)
SKIP_SUFFIXES = ("~", ".swp", ".swo", ".tmp", ".orig", ".rej")


class ExportError(Exception):
    """The export cannot be made as asked (message says why and what to do)."""


@dataclass
class ExportResult:
    out_dir: Path
    items: list[dict]                       # {id, label, points, full_points, bytes}
    web_files: list[str]
    total_bytes: int
    warnings: list[str] = field(default_factory=list)


def _overlaps(a: Path, b: Path) -> bool:
    a, b = a.resolve(), b.resolve()
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def _select(catalog: Catalog, patterns: Sequence[str], ready_only: bool) -> tuple[list[str], list[str]]:
    """Item ids to export, and warnings."""
    warnings = []
    if patterns:
        ids, unmatched = catalog.match(patterns)
        if unmatched:
            raise ExportError("no catalog item matches " + ", ".join(repr(p) for p in unmatched))
    else:
        ids = [i for i in catalog.ids() if catalog.is_ready(i)]
        if not ids:
            raise ExportError(f"the cache {catalog.cache.root} holds no prepared item; "
                              "prepare items first (python -m lai_viewer prepare ...)")
    missing = [i for i in ids if not catalog.is_ready(i)]
    if missing and not ready_only:
        shown = ", ".join(missing[:20]) + (f" ... (+{len(missing) - 20} more)" if len(missing) > 20 else "")
        raise ExportError(f"{len(missing)} of {len(ids)} selected items are not prepared: {shown}\n"
                          "prepare them first (python -m lai_viewer prepare <ids or patterns>), "
                          "or pass --ready-only to export only the prepared ones")
    if missing:
        warnings.append(f"skipped {len(missing)} item(s) that are not prepared")
    ids = [i for i in ids if i not in missing]
    if not ids:
        raise ExportError("none of the selected items is prepared")
    return ids, warnings


def _check_out_dir(out: Path, cache_root: Path, web_dir: Path, force: bool) -> None:
    if out.exists() and not out.is_dir():
        raise ExportError(f"{out} exists and is not a directory")
    for other, what in ((cache_root, "the cache"), (web_dir, "the web/ folder")):
        if _overlaps(out, other):
            raise ExportError(f"{out} overlaps {what} ({other}); choose another --out")
    if out.is_dir() and any(out.iterdir()) and not force:
        raise ExportError(f"{out} is not empty; pass --force to export into it "
                          "(files of a previous export there are replaced)")


def _inside_strict(path: Path, root: Path) -> bool:
    """``path`` (not followed if it is a symlink) lies strictly inside ``root``."""
    norm = Path(os.path.normpath(path))
    return norm != root and norm.is_relative_to(root) and norm.parent.resolve().is_relative_to(root.resolve())


def _remove_previous(out: Path) -> list[str]:
    """Remove exactly what a previous export into ``out`` wrote (listed in its record)."""
    try:
        old = json.loads((out / RECORD).read_text())
    except (OSError, ValueError):
        return []
    if not isinstance(old, dict):
        return []
    out = Path(os.path.normpath(out.absolute()))
    removed, parents = [], set()
    for rel in old.get("files", []):
        p = out / str(rel)
        if isinstance(rel, str) and _inside_strict(p, out) and (p.is_file() or p.is_symlink()):
            p.unlink()
            removed.append(rel)
            parents.add(Path(os.path.normpath(p)).parent)
    for iid in old.get("items", []):
        d = out / "cache" / "items" / str(iid)
        if (isinstance(iid, str) and ITEM_ID_RE.fullmatch(iid) and d.is_dir() and not d.is_symlink()
                and d.resolve().is_relative_to(out.resolve())):
            shutil.rmtree(d)
            removed.append(f"cache/items/{iid}/")
            parents.add(d.parent)
    # drop the directories this left empty (never ``out`` itself)
    for d in sorted(parents, key=lambda q: -len(q.parts)):
        while d != out and d.is_relative_to(out) and d.is_dir() and not any(d.iterdir()):
            d.rmdir()
            d = d.parent
    return removed


def _copy_web(web_dir: Path, out: Path) -> tuple[list[str], list[str]]:
    """Copy the web/ tree (no hidden, editor or cache files); returns (files, warnings)."""
    copied, warnings = [], []
    web_real = web_dir.resolve()
    for root, dirs, files in os.walk(web_dir, followlinks=False):
        rel_root = Path(root).relative_to(web_dir)
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in SKIP_NAMES
                         and not (rel_root == Path(".") and d == "cache"))
        for name in sorted(files):
            rel = rel_root / name
            if name.startswith(".") or name.endswith(SKIP_SUFFIXES) or rel == Path("catalog.json"):
                continue
            src = Path(root) / name
            if not src.resolve().is_relative_to(web_real):
                warnings.append(f"web/{rel} points outside web/; not copied")
                continue
            dst = out / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            copied.append(rel.as_posix())
    return copied, warnings


def _readme(title: str, items: list[dict], max_points: int | None) -> str:
    rows = "\n".join(f"  {it['id']:<34} {it['points']:>11,} of {it['full_points']:>11,} points"
                     f"  {it['bytes'] / 1e6:8.1f} MB  {it['label']}" for it in items)
    cut = (f"Points were cut to at most {max_points:,} per item (a uniform random subsample)."
           if max_points else "Points were copied in full.")
    return f"""{title} — static export
{'=' * (len(title) + 16)}
Written {time.strftime('%Y-%m-%d %H:%M')} by `python -m lai_viewer export` (viewer/ of the
dl_lidar_lai project).

Contents
  index.html, js/, css/   the viewer (plain ES modules, no build step)
  catalog.json            the list of items (static mode: viewing only, nothing is prepared)
  cache/items/<id>/       one folder per item: manifest.json, points_*.bin, grids.bin
  README.txt              this file

Hosting
  * Copy the whole folder to any static web host: GitHub Pages, GitLab Pages, Netlify, an
    institute web server, an S3 bucket ... No server code, database or build step is needed.
  * All URLs are relative, so the folder also works under a sub-path
    (https://example.org/some/path/).
  * three.js r160 is part of the folder (js/lib/three/, MIT licence): no CDN request.
  * Browsers block module scripts and fetch() on file:// URLs, so double-clicking index.html
    does not work. To look at the export locally, serve the folder, e.g.
        python3 -m http.server 8000 --directory <this folder>
    and open http://localhost:8000/.
  * The host must send .js as text/javascript (module scripts need a JavaScript MIME type);
    .bin is binary (application/octet-stream). Compression (gzip/brotli) of .json helps.
  * The folder contains project data (point clouds and model predictions). Check with the data
    owners before publishing it.

Items
  {cut}
{rows}
"""


def export_static(out_dir: str | Path, patterns: Sequence[str] = (),
                  cache_root: str | Path = DEFAULT_CACHE, *, max_points: int | None = None,
                  title: str = TITLE, force: bool = False, ready_only: bool = False,
                  catalog: Catalog | None = None, web_dir: str | Path = WEB_DIR) -> ExportResult:
    """Write the static export (see the module docstring); raises ExportError."""
    out, web_dir, cache_root = Path(out_dir), Path(web_dir), Path(cache_root)
    if max_points is not None and max_points < 1:
        raise ExportError("--max-points must be at least 1")
    catalog = catalog if catalog is not None else Catalog(cache_root)
    ids, warnings = _select(catalog, patterns, ready_only)
    _check_out_dir(out, catalog.cache.root, web_dir, force)
    if not (web_dir / "index.html").is_file():
        warnings.append(f"{web_dir / 'index.html'} does not exist: the export has no viewer page yet")

    out.mkdir(parents=True, exist_ok=True)
    if force:
        _remove_previous(out)
    web_files, web_warnings = _copy_web(web_dir, out)
    warnings += web_warnings

    items, sizes = [], {}
    for iid in ids:
        dst = out / "cache" / "items" / iid
        if dst.exists():
            shutil.rmtree(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        m = fmt.copy_item(catalog.cache.item_dir(iid), dst, max_points=max_points)
        pts = m["points"]
        sizes[iid] = int(m["size_bytes"])
        items.append({"id": iid, "label": (catalog.entry(iid) or {}).get("label", iid),
                      "points": int(pts["count"]), "full_points": int(pts.get("full_count", pts["count"])),
                      "bytes": sizes[iid] + (dst / fmt.MANIFEST).stat().st_size})

    cat = catalog.build("static", item_ids=ids, title=title)
    for entry in cat["items"]:
        entry["size_bytes"] = sizes.get(entry["id"], entry.get("size_bytes"))
    cat["generated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    (out / "catalog.json").write_text(json.dumps(cat, ensure_ascii=False, separators=(",", ":"),
                                                 allow_nan=False), encoding="utf-8")
    (out / "README.txt").write_text(_readme(title, items, max_points), encoding="utf-8")
    written = sorted(set(web_files) | {"catalog.json", "README.txt"})
    (out / RECORD).write_text(json.dumps({"generated": cat["generated"], "files": written,
                                          "items": ids}, indent=1), encoding="utf-8")
    total = sum((out / f).stat().st_size for f in written) + sum(it["bytes"] for it in items)
    return ExportResult(out_dir=out, items=items, web_files=web_files, total_bytes=total,
                        warnings=warnings)
