"""Interface every item source implements (synthetic stands, ECOSENSE cylinders, demo).

A source lists the items it can prepare (cheaply, from indexes on disk; it must
not read point clouds for that) and prepares one item into the cache through
``fmt.ItemWriter``. The catalog adds the cache status to the entries.

Catalog entry (``list_items``) — a plain JSON-able dict:

    id            str   unique, filesystem- and URL-safe, e.g. 'syn-v2-<stand_id>',
                        'eco-LT11-2024-04-30'
    kind          str   the source kind ('synthetic' | 'ecosense' | 'demo')
    group         str   key of one of ``groups()``
    label         str   full readable name
    short_label   str   compact name for narrow UI elements
    subtitle      str   one line of context (split, canopy group, ...)
    tags          list[str]   small badges, e.g. ['test split', 'LAI 4.3']
    search        str   lower-case text the UI filters on
    sort_key      list  ordering within the group
    est_seconds   float rough preparation time
    est_bytes     int   rough cache size
    meta          dict  kind-specific fields (ecosense: trap, date, canopy_group,
                        has_hdhp ...; synthetic: stand_id, datasets, overall_lai ...).
                        Optional for every kind: model_keys, the model layer ids a fresh
                        prepare writes (the catalog reports those a cached manifest lacks
                        as ``missing_models``: a stale item), and series_models,
                        {series: [keys]} of them (``registry.series_models``)

Progress callback: ``progress(fraction: float in [0, 1], message: str)``.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable

Progress = Callable[[float, str], None]


def no_progress(fraction: float, message: str) -> None:  # noqa: ARG001
    return None


class Source(ABC):
    kind: str = ""

    @abstractmethod
    def groups(self) -> list[dict]:
        """[{'key', 'label', 'kind', 'description'}] in display order."""

    @abstractmethod
    def list_items(self) -> list[dict]:
        """Catalog entries (see module docstring); must be fast (no point-cloud reads)."""

    @abstractmethod
    def prepare(self, item_id: str, cache_root: Path, progress: Progress = no_progress) -> Path:
        """Build the item into ``cache_root/items/<item_id>`` and return that directory."""

    def owns(self, item_id: str) -> bool:
        return any(e["id"] == item_id for e in self.list_items())
