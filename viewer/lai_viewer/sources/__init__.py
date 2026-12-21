"""Item sources. Each source module defines one ``Source`` subclass (see base.py)."""
from __future__ import annotations

import importlib
import os

from .base import Source

# (kind, module, class) in catalog order
SOURCE_MODULES = [
    ("synthetic", "lai_viewer.sources.synthetic", "SyntheticSource"),
    ("ecosense", "lai_viewer.sources.ecosense", "EcosenseSource"),
    ("demo", "lai_viewer.sources.demo", "DemoSource"),
]


def all_sources(include_demo: bool = False, kinds: list[str] | None = None) -> list[Source]:
    """Instantiate the available sources (a missing module is skipped).

    ``kinds`` (or the environment variable ``LAI_VIEWER_SOURCES``, a comma list
    such as ``demo`` or ``synthetic,ecosense``) restricts the sources. Without it, every source
    except the demo. The demo is procedural test data for tests/test_server.py, so it is listed
    only when ``kinds`` (or the variable) names it, or with ``include_demo``; by default the
    viewer, ``prepare`` and ``export`` do not list it.
    """
    if kinds is None and os.environ.get("LAI_VIEWER_SOURCES"):
        kinds = [k.strip() for k in os.environ["LAI_VIEWER_SOURCES"].split(",") if k.strip()]
    out: list[Source] = []
    for kind, mod, cls in SOURCE_MODULES:
        if kinds is not None and kind not in kinds:
            continue
        if kinds is None and kind == "demo" and not include_demo:
            continue
        try:
            m = importlib.import_module(mod)
        except ModuleNotFoundError as e:
            if e.name == mod:
                continue
            raise
        out.append(getattr(m, cls)())
    return out


def source_for(item_id: str, sources: list[Source] | None = None) -> Source:
    """The source whose catalog lists ``item_id`` (KeyError if none)."""
    for s in sources if sources is not None else all_sources():
        if s.owns(item_id):
            return s
    raise KeyError(f"unknown item {item_id!r}")
