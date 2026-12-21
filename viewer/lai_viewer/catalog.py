"""Catalog of the LAI canopy viewer: the sources' items with their cache status.

Inputs
------
    the item sources (``lai_viewer.sources``, restricted by ``kinds`` or LAI_VIEWER_SOURCES),
    the cache: ``<cache>/items/<id>/manifest.json`` present and readable = item ready (else
    missing; ``python -m lai_viewer prepare`` builds items, the viewer prepares nothing).

Outputs
-------
    ``Catalog.build()``   the catalog dict of FORMAT.md §3 (``GET api/catalog`` in server mode,
                          ``catalog.json`` of a static export)
    ``Catalog.match()``   catalog ids selected by ids or fnmatch patterns (CLI ``prepare``/``export``)
    ``Catalog.stale()``   prepared items whose manifest lacks models a fresh prepare would write
                          (CLI ``list --status stale``, ``prepare --stale``)
    ``Catalog.summary()`` the cache summary of ``python -m lai_viewer status``
    ``CacheIndex``        ready items and the files their manifests list (the server serves only those)

The sources' item lists are read once and kept in memory (``Source.list_items`` reads index
files only). Item status is recomputed on every call with one ``stat`` of each existing item's
manifest; a manifest is parsed again only when that file changes. Hidden entries of ``items/``
(``fmt.ItemWriter``'s in-progress ``.<id>.part-<pid>`` and leftover ``.<id>.old-<pid>``) are never
items. An item is stale when its entry's ``meta.model_keys`` (the model layers a fresh prepare
writes) names layers its cached manifest lacks (``missing_models``), e.g. an item prepared before
a model was added to the registry.
"""
from __future__ import annotations

import fnmatch
import importlib
import os
import re
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from . import fmt
from .registry import catalog_models, catalog_series
from .sources import SOURCE_MODULES, all_sources
from .sources.base import Source

TITLE = "LAI canopy viewer"      # the paper's name (Results: "interactive LAI canopy viewer")
CATALOG_VERSION = 1
# FORMAT.md §1: item ids use only [A-Za-z0-9_.-]; never a leading dot (hidden = in progress).
ITEM_ID_RE = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,199}")
PARTIAL_RE = re.compile(r"\.(?P<id>.+)\.(?P<what>part|old)-(?P<pid>\d+)")
_MODELS = fmt._jsonable(catalog_models())
_SERIES = fmt._jsonable(catalog_series())


def parse_kinds(value: str | Sequence[str] | None) -> list[str] | None:
    """'synthetic,ecosense' -> ['synthetic', 'ecosense']; None or '' -> None (all sources)."""
    if value is None:
        return None
    parts = value.split(",") if isinstance(value, str) else list(value)
    kinds = [p.strip() for p in parts if p and p.strip()]
    return kinds or None


def load_sources(kinds: list[str] | None = None) -> tuple[list[Source], list[str]]:
    """Instantiate the item sources; returns ``(sources, warnings)``.

    Normally this is ``sources.all_sources``. When that raises (a source module that does not
    import, e.g. while it is being written), every source module is tried on its own and the
    broken ones are skipped with a warning, so one broken source does not take the viewer down.
    """
    try:
        return all_sources(kinds=kinds), []
    except Exception as exc:  # noqa: BLE001 - reported, then retried per module
        first = f"{type(exc).__name__}: {exc}"
    if kinds is None:
        kinds = parse_kinds(os.environ.get("LAI_VIEWER_SOURCES"))
    sources: list[Source] = []
    warnings: list[str] = []
    for kind, module, cls in SOURCE_MODULES:
        if kinds is not None and kind not in kinds:
            continue
        if kinds is None and kind == "demo":     # listed only when named, as in all_sources
            continue
        try:
            sources.append(getattr(importlib.import_module(module), cls)())
        except ModuleNotFoundError as exc:
            if exc.name != module:
                warnings.append(f"source {kind!r} skipped: {type(exc).__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"source {kind!r} skipped: {type(exc).__name__}: {exc}")
    if not warnings:
        warnings.append(f"loading the sources failed once ({first}); loaded them one by one")
    return sources, warnings


def item_status(ready: bool) -> str:
    """FORMAT.md §3 status: 'ready' (prepared in the cache) or 'missing'."""
    return "ready" if ready else "missing"


def _safe_name(name: Any) -> bool:
    """A plain file name inside an item directory (manifest entries are checked before serving)."""
    return (isinstance(name, str) and 0 < len(name) <= 255 and "/" not in name
            and "\\" not in name and "\0" not in name and not name.startswith("."))


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CachedItem:
    """A ready item of the cache: what the catalog and the server need of its manifest."""

    item_id: str
    size_bytes: int | None
    created: str | None
    files: frozenset[str]            # manifest.json, the point chunks and the grids file
    point_count: int | None = None
    layer_ids: tuple[str, ...] = ()  # ids of the manifest's layers (truth and models)


class CacheIndex:
    """Stat-based, thread-safe view of ``<cache>/items``.

    ``get`` costs one ``stat`` of the item's manifest; the manifest is parsed again only when
    its (inode, size, mtime) changes, e.g. after ``prepare --force`` replaced the item.
    """

    def __init__(self, cache_root: str | Path) -> None:
        self.root = Path(cache_root)
        self.items_root = self.root / "items"
        self._items_str = str(self.items_root)
        self._memo: dict[str, tuple[tuple[int, int, int], CachedItem | None]] = {}
        self._lock = threading.Lock()

    def item_dir(self, item_id: str) -> Path:
        return self.items_root / item_id

    def get(self, item_id: str) -> CachedItem | None:
        """The ready item, or None (not prepared, in progress, unreadable or another format)."""
        if not ITEM_ID_RE.fullmatch(item_id):
            return None
        try:
            st = os.stat(os.path.join(self._items_str, item_id, fmt.MANIFEST))
        except OSError:
            with self._lock:
                self._memo.pop(item_id, None)
            return None
        key = (st.st_ino, st.st_size, st.st_mtime_ns)
        with self._lock:
            hit = self._memo.get(item_id)
        if hit is not None and hit[0] == key:
            return hit[1]
        item = self._load(item_id)
        with self._lock:
            self._memo[item_id] = (key, item)
        return item

    def _load(self, item_id: str) -> CachedItem | None:
        m = fmt.read_manifest(self.items_root / item_id)
        if m is None or m.get("item_id", item_id) != item_id:
            return None
        try:
            points, grids = m.get("points") or {}, m.get("grids") or {}
            files = {fmt.MANIFEST, grids.get("file")}
            files.update(c.get("file") for c in points.get("chunks", []))
            size, count, created = m.get("size_bytes"), points.get("count"), m.get("created")
        except (AttributeError, TypeError):      # a manifest of an unexpected shape: not ready
            return None
        layers = m.get("layers")
        layer_ids = tuple(la["id"] for la in (layers if isinstance(layers, list) else [])
                          if isinstance(la, dict) and isinstance(la.get("id"), str))
        return CachedItem(item_id=item_id,
                          size_bytes=int(size) if isinstance(size, (int, float)) else None,
                          created=created if isinstance(created, str) else None,
                          files=frozenset(f for f in files if _safe_name(f)),
                          point_count=int(count) if isinstance(count, (int, float)) else None,
                          layer_ids=layer_ids)

    def present(self) -> set[str]:
        """Names of the visible directories in items/ (one scandir; candidates for ``get``)."""
        try:
            with os.scandir(self.items_root) as it:
                return {e.name for e in it if not e.name.startswith(".") and e.is_dir()}
        except OSError:
            return set()

    def ready_items(self) -> dict[str, CachedItem]:
        """Every ready item of the cache (also those no current source lists)."""
        out: dict[str, CachedItem] = {}
        for name in sorted(self.present()):
            item = self.get(name)
            if item is not None:
                out[name] = item
        return out

    def partials(self) -> list[dict]:
        """In-progress or leftover directories (``.<id>.part-<pid>``, ``.<id>.old-<pid>``)."""
        out = []
        try:
            entries = list(os.scandir(self.items_root))
        except OSError:
            return out
        for e in entries:
            m = PARTIAL_RE.fullmatch(e.name)
            if m is None or not e.is_dir(follow_symlinks=False):
                continue
            pid = int(m["pid"])
            out.append({"name": e.name, "item_id": m["id"], "kind": m["what"], "pid": pid,
                        "alive": _pid_alive(pid), "bytes": _dir_bytes(Path(e.path))})
        return sorted(out, key=lambda d: d["name"])

    def remove_stale_partials(self) -> list[str]:
        """Delete partial directories whose writing process is gone; returns their names.

        A ``.part-<pid>`` directory of a dead process can never be finished (ItemWriter only
        renames its own one), and ``.old-<pid>`` directories are leftovers of a replaced item.
        """
        removed = []
        for p in self.partials():
            if not p["alive"]:
                shutil.rmtree(self.items_root / p["name"], ignore_errors=True)
                removed.append(p["name"])
        return removed


def missing_models(entry: dict, cached: CachedItem | None) -> list[str] | None:
    """FORMAT.md §3 ``missing_models``: the ids of the entry's ``meta.model_keys`` (the model
    layers a fresh prepare writes) that the cached manifest lacks, in that order; [] when it has
    them all (or the source lists no model keys); None when the cache does not hold the item."""
    if cached is None:
        return None
    meta = entry.get("meta")
    keys = meta.get("model_keys") if isinstance(meta, dict) else None
    have = set(cached.layer_ids)
    return [k for k in keys if k not in have] if isinstance(keys, list) else []


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:          # exists, owned by someone else
        return True
    return True


def _dir_bytes(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------
@dataclass
class _Listing:
    sources: list[Source]
    entries: list[dict]
    owner: dict[str, Source]
    by_id: dict[str, dict]
    groups: list[dict]               # every group of every source, in source order
    warnings: list[str]


class Catalog:
    """Catalog entries of all sources plus their cache status (FORMAT.md §3).

    ``sources`` (instances) or ``kinds`` select the sources; by default every available source
    (``LAI_VIEWER_SOURCES`` restricts them).
    """

    def __init__(self, cache_root: str | Path, sources: list[Source] | None = None,
                 kinds: list[str] | None = None) -> None:
        self.cache = CacheIndex(cache_root)
        self._given_sources = sources
        self._kinds = kinds
        self._listing: _Listing | None = None
        self._lock = threading.Lock()

    # -- source lists (read once) ------------------------------------------
    def _load(self) -> _Listing:
        with self._lock:
            if self._listing is None:
                self._listing = self._list_sources()
            return self._listing

    def refresh(self) -> None:
        """Forget the source lists; the next call lists the sources again."""
        with self._lock:
            self._listing = None

    def _list_sources(self) -> _Listing:
        if self._given_sources is not None:
            sources, warnings = list(self._given_sources), []
        else:
            sources, warnings = load_sources(self._kinds)
        entries: list[dict] = []
        owner: dict[str, Source] = {}
        groups: list[dict] = []
        for src in sources:
            try:
                # plain JSON types once (numpy scalars, NaN -> None); build() then only adds status
                items = fmt._jsonable(list(src.list_items()))
                src_groups = fmt._jsonable([dict(g) for g in src.groups()])
            except Exception as exc:  # noqa: BLE001 - one broken source must not hide the others
                warnings.append(f"source {src.kind!r} could not list its items: "
                                f"{type(exc).__name__}: {exc}")
                continue
            for e in items:
                iid = e.get("id") if isinstance(e, dict) else None
                if not isinstance(iid, str) or not ITEM_ID_RE.fullmatch(iid):
                    warnings.append(f"source {src.kind!r}: entry with a bad id {iid!r} skipped")
                    continue
                if iid in owner:
                    warnings.append(f"source {src.kind!r}: duplicate id {iid!r} skipped")
                    continue
                owner[iid] = src
                entries.append(e)
            groups.extend(src_groups)
        return _Listing(sources, entries, owner, {e["id"]: e for e in entries}, groups, warnings)

    @property
    def sources(self) -> list[Source]:
        return self._load().sources

    @property
    def warnings(self) -> list[str]:
        return list(self._load().warnings)

    def entries(self) -> list[dict]:
        """The sources' catalog entries (without status), in catalog order."""
        return self._load().entries

    def ids(self) -> list[str]:
        return [e["id"] for e in self._load().entries]

    def entry(self, item_id: str) -> dict | None:
        return self._load().by_id.get(item_id)

    def has(self, item_id: str) -> bool:
        return item_id in self._load().owner

    def source_of(self, item_id: str) -> Source:
        return self._load().owner[item_id]

    def match(self, patterns: Sequence[str]) -> tuple[list[str], list[str]]:
        """Catalog ids matching any id or fnmatch pattern (catalog order), and the patterns
        that matched nothing."""
        ids = self.ids()
        chosen: set[str] = set()
        unmatched = []
        for pat in patterns:
            hits = [i for i in ids if fnmatch.fnmatchcase(i, pat)]
            if not hits:
                unmatched.append(pat)
            chosen.update(hits)
        return [i for i in ids if i in chosen], unmatched

    # -- status ------------------------------------------------------------
    def is_ready(self, item_id: str) -> bool:
        return self.cache.get(item_id) is not None

    def stale(self, item_ids: Sequence[str] | None = None) -> dict[str, list[str]]:
        """{item id: missing model ids} of the prepared items (all, or ``item_ids``) whose
        manifest lacks models a fresh prepare would write, in catalog order."""
        wanted = None if item_ids is None else set(item_ids)
        out = {}
        for e in self._load().entries:
            if wanted is not None and e["id"] not in wanted:
                continue
            missing = missing_models(e, self.cache.get(e["id"]))
            if missing:
                out[e["id"]] = missing
        return out

    def build(self, mode: str = "server", item_ids: Sequence[str] | None = None,
              title: str = TITLE) -> dict:
        """The catalog of FORMAT.md §3.

        ``mode`` 'server': every item with its status; 'static': only ready items (and only
        ``item_ids`` when given). The result shares nested objects (meta, tags, models) with the
        in-memory listing: treat it as read-only.
        """
        if mode not in ("server", "static"):
            raise ValueError(f"mode must be 'server' or 'static', not {mode!r}")
        lst = self._load()
        server = mode == "server"
        wanted = None if item_ids is None else set(item_ids)
        present = self.cache.present()
        items, used_groups = [], set()
        for e in lst.entries:
            if wanted is not None and e["id"] not in wanted:
                continue
            cached = self.cache.get(e["id"]) if e["id"] in present else None
            status = item_status(cached is not None)
            if not server and status != "ready":
                continue
            items.append(dict(e, status=status,
                              size_bytes=cached.size_bytes if cached else None,
                              created=cached.created if cached else None,
                              missing_models=missing_models(e, cached)))
            used_groups.add(e.get("group"))
        seen: set[str] = set()
        groups = []
        for g in lst.groups:
            if g.get("key") in used_groups and g.get("key") not in seen:
                seen.add(g["key"])
                groups.append(g)
        out = {"version": CATALOG_VERSION, "mode": mode, "title": str(title), "groups": groups,
               "items": items, "series": _SERIES, "models": _MODELS}
        if lst.warnings and server:
            out["warnings"] = list(lst.warnings)
        return out

    def summary(self) -> dict:
        """Cache summary: ready (and stale) items per kind, sizes, partial directories."""
        lst = self._load()
        ready = self.cache.ready_items()
        kinds: dict[str, dict] = {}
        stale = []
        for e in lst.entries:
            k = kinds.setdefault(str(e.get("kind", "?")),
                                 {"items": 0, "ready": 0, "stale": 0, "size_bytes": 0})
            k["items"] += 1
            item = ready.get(e["id"])
            if item is not None:
                k["ready"] += 1
                k["size_bytes"] += item.size_bytes or 0
                if missing_models(e, item):
                    k["stale"] += 1
                    stale.append(e["id"])
        listed = set(lst.owner)
        disk = sum(_dir_bytes(self.cache.items_root / i) for i in ready)
        partials = self.cache.partials()
        return {
            "cache": str(self.cache.root),
            "items": len(lst.entries),
            "ready": sum(1 for i in ready if i in listed),
            "stale": len(stale),
            "stale_items": stale,
            "kinds": kinds,
            "ready_not_in_catalog": sorted(i for i in ready if i not in listed),
            "ready_bytes": disk,
            "partials": partials,
            "partial_bytes": sum(p["bytes"] for p in partials),
            "warnings": list(lst.warnings),
        }
