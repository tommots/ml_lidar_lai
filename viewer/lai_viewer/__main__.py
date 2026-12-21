"""Command line of the LAI canopy viewer: ``python -m lai_viewer <command>``.

Run from ``viewer/`` with the interpreter of the project's conda environment (``$PY``):

    $PY -m lai_viewer serve [--host 127.0.0.1] [--port 8766] [--open]
                            [--allow-host NAME] [--quiet | --verbose]
    $PY -m lai_viewer list [--kind synthetic|ecosense|demo] [--status ready|missing|stale] [--json]
    $PY -m lai_viewer prepare IDS_OR_GLOBS... [--force]
    $PY -m lai_viewer prepare --stale [IDS_OR_GLOBS...]
    $PY -m lai_viewer export --out DIR [IDS_OR_GLOBS...] [--max-points N] [--title T] [--force]
                             [--ready-only]
    $PY -m lai_viewer preview --out DIR [--full --data-out DIR] [--prepare] [--force] [--dry-run]
    $PY -m lai_viewer status [--json]

Every command takes ``--cache DIR`` (default: viewer/cache, or
LAI_VIEWER_CACHE) and ``--sources KINDS`` (comma list, e.g. ``demo``; default: synthetic and
ecosense, or LAI_VIEWER_SOURCES; the demo test data only when named). Patterns are fnmatch globs over catalog ids, e.g. 'eco-LT11-2025-*' or
'syn-*'; quote them in the shell.

The viewer shows prepared items only and prepares nothing itself: ``prepare`` builds them into the
cache (``prepare '*'`` every item that is not prepared yet).

Stale items are prepared items whose manifest lacks models a fresh prepare would write (models
added to the registry, or whose inputs appeared, after the item was prepared): ``list --status
stale`` lists them, ``prepare --stale`` rebuilds exactly those (all of them, or the stale ones
among IDS_OR_GLOBS; when none is stale it says so and exits with 0).

Exit codes: 0 ok, 1 an item failed, 2 usage error (unknown ids, nothing to do, bad export),
130 interrupted, 143 terminated (SIGTERM).
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path

from .catalog import TITLE, Catalog, parse_kinds
from .config import DEFAULT_CACHE


class _Terminated(BaseException):
    """SIGTERM: unwind so fmt.ItemWriter removes its partial directory."""


def _raise_terminated(signum, frame) -> None:  # noqa: ARG001
    raise _Terminated()


def _fmt_bytes(n: float | None) -> str:
    if n is None:
        return "-"
    for unit, div in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if n >= div:
            return f"{n / div:.1f} {unit}"
    return f"{int(n)} B"


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------
class _Reporter:
    """Progress output of ``prepare``: one line per step of each item."""

    def __init__(self) -> None:
        self.stream = sys.stdout
        self._last: tuple[str, float] = ("", -1.0)

    def _text(self, line: str) -> None:
        print(line, file=self.stream, flush=True)

    def callback(self, i: int, n: int, item_id: str):  # noqa: ARG002 - one callback per item
        def progress(fraction: float, message: str) -> None:
            try:
                f = min(1.0, max(0.0, float(fraction)))
            except (TypeError, ValueError):
                f = 0.0
            message = str(message)
            last_msg, last_f = self._last
            if message != last_msg or f - last_f >= 0.1 or f >= 1.0:
                self._last = (message, f)
                self._text(f"   {f:4.0%}  {message}")
        return progress

    def start(self, i: int, n: int, item_id: str) -> None:
        self._last = ("", -1.0)
        self._text(f"[{i + 1}/{n}] {item_id}")

    def skipped(self, i: int, n: int, item_id: str) -> None:
        self._text(f"[{i + 1}/{n}] {item_id}  already prepared (--force rebuilds it)")

    def done(self, seconds: float, size: int | None) -> None:
        self._text(f"   ready in {seconds:.1f} s ({_fmt_bytes(size)})")

    def failed(self, error: str) -> None:
        self._text(f"   FAILED: {error}")

    def finish(self, prepared: list[str], skipped: list[str], failed: dict[str, str]) -> int:
        self._text(f"prepared {len(prepared)} · skipped {len(skipped)} (already prepared) · "
                   f"failed {len(failed)}")
        return 1 if failed else 0

    def fail(self, message: str, code: int) -> int:
        print(f"prepare: {message}", file=sys.stderr, flush=True)
        return code


def cmd_prepare(args: argparse.Namespace) -> int:
    from .sources import source_for

    signal.signal(signal.SIGTERM, _raise_terminated)
    out = _Reporter()
    cache = Path(args.cache)
    try:
        catalog = Catalog(cache)
        for w in catalog.warnings:
            print(f"warning: {w}", file=sys.stderr)
        if not (args.ids or args.stale):
            return out.fail("give item ids or patterns (or --stale)", 2)
        ids, unmatched = catalog.match(args.ids) if args.ids else (catalog.ids(), [])
        if unmatched:
            return out.fail("no catalog item matches " + ", ".join(repr(p) for p in unmatched), 2)
        if args.stale:                  # rebuild only prepared items that lack models
            n_matched = len(ids)
            ids = list(catalog.stale(ids))
            if ids:
                print(f"{len(ids)} stale item(s): prepared before models were added", flush=True)
            elif args.ids:
                print(f"no stale item among the {n_matched} matched item(s)", flush=True)
            else:
                print("no stale items: every prepared item holds all its models", flush=True)
        prepared, skipped, failed = [], [], {}
        for i, item_id in enumerate(ids):
            if not (args.force or args.stale) and catalog.is_ready(item_id):
                skipped.append(item_id)
                out.skipped(i, len(ids), item_id)
                continue
            out.start(i, len(ids), item_id)
            t0 = time.perf_counter()
            try:
                source = source_for(item_id, catalog.sources)
                source.prepare(item_id, cache, out.callback(i, len(ids), item_id))
                item = catalog.cache.get(item_id)
                if item is None:
                    raise RuntimeError("the source returned without writing a ready item")
            except Exception as exc:  # noqa: BLE001 - reported per item, the others go on
                traceback.print_exc(file=sys.stderr)
                failed[item_id] = f"{type(exc).__name__}: {exc}"
                out.failed(failed[item_id])
                continue
            prepared.append(item_id)
            out.done(time.perf_counter() - t0, item.size_bytes)
        return out.finish(prepared, skipped, failed)
    except _Terminated:
        return out.fail("terminated (SIGTERM)", 143)
    except KeyboardInterrupt:
        return out.fail("interrupted", 130)


# ---------------------------------------------------------------------------
# list, status, export, serve
# ---------------------------------------------------------------------------
def cmd_list(args: argparse.Namespace) -> int:
    catalog = Catalog(args.cache)
    for w in catalog.warnings:
        print(f"warning: {w}", file=sys.stderr)
    items = catalog.build("server")["items"]
    if args.kind:
        items = [it for it in items if it.get("kind") == args.kind]
    if args.status == "stale":          # ready, but the manifest lacks models (missing_models)
        items = [it for it in items if it.get("status") == "ready" and it.get("missing_models")]
    elif args.status:
        items = [it for it in items if it.get("status") == args.status]
    if args.json:
        print(json.dumps(items, indent=1, ensure_ascii=False))
        return 0
    if not items:
        print("no items")
        return 0
    w = min(80, max(len(it["id"]) for it in items))
    print(f"{'ID':<{w}}  {'STATUS':<8}  {'SIZE':>9}  LABEL")
    for it in items:
        size = (_fmt_bytes(it.get("size_bytes")) if it["status"] == "ready"
                else "~" + _fmt_bytes(it.get("est_bytes")) if it.get("est_bytes") else "-")
        status = "stale" if it["status"] == "ready" and it.get("missing_models") else it["status"]
        label = it.get("label", "")
        if status == "stale":
            label += f"  [missing {', '.join(it['missing_models'])}]"
        print(f"{it['id']:<{w}}  {status:<8}  {size:>9}  {label}")
    ready = sum(it["status"] == "ready" for it in items)
    stale = sum(it["status"] == "ready" and bool(it.get("missing_models")) for it in items)
    print(f"{len(items)} items · {ready} ready"
          + (f" ({stale} stale: prepare --stale rebuilds them)" if stale else ""))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    s = Catalog(args.cache).summary()
    if args.json:
        print(json.dumps(s, indent=1, ensure_ascii=False))
        return 0
    print(f"cache      {Path(s['cache']).resolve()}")
    print(f"catalog    {s['items']} items · {s['ready']} ready · {s['stale']} stale"
          + (" (prepared before models were added: prepare --stale rebuilds them)"
             if s["stale"] else ""))
    for kind, k in s["kinds"].items():
        print(f"  {kind:<10} {k['ready']:>5} of {k['items']:<5} ready  {_fmt_bytes(k['size_bytes']) if k['ready'] else ''}"
              + (f" · {k['stale']} stale" if k["stale"] else ""))
    print(f"on disk    {_fmt_bytes(s['ready_bytes'])} in the ready items")
    if s["partials"]:
        parts = ", ".join(f"{p['name']} ({'in progress' if p['alive'] else 'stale'}, "
                          f"{_fmt_bytes(p['bytes'])})" for p in s["partials"])
        print(f"partial    {len(s['partials'])}: {parts}")
    else:
        print("partial    none")
    if s["ready_not_in_catalog"]:
        print(f"other      {len(s['ready_not_in_catalog'])} ready item(s) no current source lists: "
              + ", ".join(s["ready_not_in_catalog"][:10]))
    for w in s["warnings"]:
        print(f"warning: {w}", file=sys.stderr)
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from .export import ExportError, export_static

    t0 = time.perf_counter()
    try:
        res = export_static(args.out, args.ids, args.cache, max_points=args.max_points,
                            title=args.title, force=args.force, ready_only=args.ready_only)
    except ExportError as e:
        print(f"export: {e}", file=sys.stderr)
        return 2
    except OSError as e:                # disk full, permissions ...: the folder may be incomplete
        print(f"export failed: {e}", file=sys.stderr)
        return 1
    for w in res.warnings:
        print(f"warning: {w}", file=sys.stderr)
    kept = sum(it["points"] for it in res.items)
    full = sum(it["full_points"] for it in res.items)
    print(f"exported {len(res.items)} item(s) to {res.out_dir.resolve()} in {time.perf_counter() - t0:.1f} s")
    for it in res.items:
        print(f"  {it['id']:<34} {it['points']:>11,} of {it['full_points']:>11,} points  {_fmt_bytes(it['bytes'])}")
    print(f"points kept {kept:,} of {full:,} ({100 * kept / full if full else 100:.1f} %) · "
          f"{len(res.web_files)} web files · total {res.total_bytes / 1e6:.1f} MB")
    print(f"hosting notes: {res.out_dir / 'README.txt'}")
    return 0


def cmd_preview(args: argparse.Namespace) -> int:
    from .export import ExportError
    from .preview import FULL, PREVIEW, build_preview, estimate

    spec = FULL if args.full else PREVIEW
    t0 = time.perf_counter()
    try:
        if args.dry_run:
            est = estimate(Catalog(args.cache), spec)
            for w in est["warnings"]:
                print(f"warning: {w}", file=sys.stderr)
            for kind, n in est["items"].items():
                cap = spec.max_points[kind]
                print(f"  {kind:<10} {n:4d} data sets  ~{est['bytes'][kind] / 1e9:.2f} GB "
                      + ("(every point)" if cap is None else f"(at most {cap:,} points each)"))
            print(f"expected total ~{est['total'] / 1e9:.2f} GB of {spec.size_limit_bytes / 1e9:.2f} GB "
                  "allowed" + ("" if args.full else " (GitHub Pages)"))
            return 0
        res = build_preview(args.out, spec, args.cache, prepare=args.prepare, force=args.force,
                            data_out=args.data_out)
    except ExportError as e:
        print(f"preview: {e}", file=sys.stderr)
        return 2
    except OSError as e:                # disk full, permissions ...: the folder may be incomplete
        print(f"preview failed: {e}", file=sys.stderr)
        return 1
    for w in res.warnings:
        print(f"warning: {w}", file=sys.stderr)
    kept = sum(it["points"] for it in res.items)
    where = (f"{Path(args.data_out).resolve()}, the page in {res.out_dir.resolve()}" if args.data_out
             else str(res.out_dir.resolve()))
    print(f"preview: {len(res.items)} data sets in {where} "
          f"({time.perf_counter() - t0:.0f} s); {kept / 1e6:.1f} M points; total "
          f"{res.total_bytes / 1e9:.3f} GB; largest file {res.largest[0]} ({res.largest[1] / 1e6:.1f} MB); "
          "leak scan clean")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from .server import run

    level = "quiet" if args.quiet else "verbose" if args.verbose else "normal"
    return run(host=args.host, port=args.port, cache_root=args.cache,
               kinds=parse_kinds(args.sources), open_browser=args.open,
               allow_hosts=args.allow_host, log_level=level)


# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--cache", type=Path, default=DEFAULT_CACHE,
                        help=f"cache directory (default {DEFAULT_CACHE})")
    common.add_argument("--sources", metavar="KINDS",
                        help="comma list of source kinds, e.g. 'demo' or 'synthetic,ecosense' "
                             "(default: synthetic and ecosense, or LAI_VIEWER_SOURCES; the demo "
                             "test data only when named)")
    ap = argparse.ArgumentParser(prog="python -m lai_viewer",
                                 description="LAI canopy viewer: cache, server and static export.")
    sub = ap.add_subparsers(dest="command", required=True, metavar="COMMAND")

    p = sub.add_parser("serve", parents=[common],
                       help="start the local viewer server (it shows the prepared items)")
    p.add_argument("--host", default="127.0.0.1",
                   help="address to bind (default 127.0.0.1; the server has no authentication)")
    p.add_argument("--port", type=int, default=8766, help="port (default 8766; 0 = any free port)")
    p.add_argument("--open", action="store_true", help="open the viewer in a web browser")
    p.add_argument("--allow-host", action="append", default=[], metavar="NAME",
                   help="extra Host name a loopback-bound server accepts (e.g. behind a proxy); "
                        "'*' disables the check")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--quiet", action="store_true", help="log errors only")
    g.add_argument("--verbose", action="store_true", help="log every request")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("list", parents=[common], help="list catalog items and their cache status")
    p.add_argument("--kind", help="only this kind (synthetic, ecosense, demo)")
    p.add_argument("--status", choices=("ready", "missing", "stale"),
                   help="only items with this status (stale: prepared, but without models that "
                        "were added since)")
    p.add_argument("--json", action="store_true", help="print the catalog entries as JSON")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("prepare", parents=[common], help="build items into the cache")
    p.add_argument("ids", nargs="*", metavar="IDS_OR_GLOBS",
                   help="item ids or fnmatch patterns over catalog ids, e.g. 'eco-LT11-2025-*' "
                        "(with --stale: limit the stale items to these; default all)")
    p.add_argument("--force", action="store_true", help="rebuild items that are already prepared")
    p.add_argument("--stale", action="store_true",
                   help="rebuild only prepared items that lack models added since "
                        "(list --status stale shows them)")
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("export", parents=[common], help="write a static copy of the viewer with items")
    p.add_argument("--out", type=Path, required=True, help="output directory (must be empty unless --force)")
    p.add_argument("ids", nargs="*", metavar="IDS_OR_GLOBS",
                   help="items to export (default: every prepared item); all must be prepared")
    p.add_argument("--max-points", type=int, help="keep at most N points per item (uniform subsample)")
    p.add_argument("--title", default=TITLE, help=f"title in catalog.json (default {TITLE!r})")
    p.add_argument("--force", action="store_true",
                   help="export into a non-empty directory (a previous export there is replaced)")
    p.add_argument("--ready-only", action="store_true",
                   help="skip selected items that are not prepared instead of failing")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("preview", parents=[common],
                       help="write the public preview: a static site for a public repository")
    p.add_argument("--out", type=Path, required=True,
                   help="output directory, e.g. the working copy of the public repository")
    p.add_argument("--prepare", action="store_true",
                   help="first prepare the selected data sets that are not ready")
    p.add_argument("--force", action="store_true",
                   help="write into a non-empty directory: the files of the previous preview there "
                        "are replaced, .git and other files stay")
    p.add_argument("--dry-run", action="store_true",
                   help="only print the selection and the expected size")
    p.add_argument("--full", action="store_true",
                   help="the full version (preview.FULL): every LiDAR acquisition date, every point; "
                        "its data sets go to --data-out (for the data host), the page to --out")
    p.add_argument("--data-out", type=Path,
                   help="with --full: the folder for the data sets (cache/items/...), apart from the page")
    p.set_defaults(func=cmd_preview)

    p = sub.add_parser("status", parents=[common], help="summarise the cache")
    p.add_argument("--json", action="store_true", help="print the summary as JSON")
    p.set_defaults(func=cmd_status)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.sources:
        os.environ["LAI_VIEWER_SOURCES"] = ",".join(parse_kinds(args.sources) or [])
    try:
        return args.func(args)
    except BrokenPipeError:             # e.g. `list | head`: silence the flush at exit
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0


if __name__ == "__main__":
    sys.exit(main())
