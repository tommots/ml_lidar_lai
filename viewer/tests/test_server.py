"""Tests of the serving side: catalog, HTTP server, static export and command line.

Only the demo source is used (LAI_VIEWER_SOURCES=demo, set below), so nothing under data/ or
runs/ is read. The server runs in a background thread on a free port and only reads; items are
prepared with ``python -m lai_viewer prepare`` (subprocesses), as a user prepares them. Files go
to fresh subdirectories of $LAI_VIEWER_TEST_DIR (default: a new temp dir): cache/, cache_cli/,
cache_empty/, web_fake/, export/, export_cli/ (only these names are ever deleted there).

Run from ``viewer``:
    $PY tests/test_server.py                    one PASS/FAIL line per test, notes, exit code
    $PY -m pytest -q tests/test_server.py       the same tests under pytest

Checks
  catalog     2 demo items, missing; groups, models (= registry.catalog_models(): the gap fraction
              and the paper's 14 models, named without experiment ids) with series /
              series_label / counterpart (null), series (= registry.catalog_series(): exp21_23,
              the paper's models, the one default); gzip; HEAD
  prepared    the CLI prepares an item: the running server's catalog shows it ready with the
              manifest's size/created (no restart); a forced prepare rebuilds it (new ETag); the
              server has no preparation API (POST api/prepare, api/jobs -> 404)
  stale       an item whose manifest lacks one of its meta.model_keys: missing_models lists it,
              a plain prepare keeps it, a forced one clears it ([] = up to date, null = not cached)
  files       manifest / chunks / grids: MIME, bytes identical, Cache-Control no-cache, ETag =
              "<size>-<mtime_ns>", If-None-Match (strong, weak, list, *) -> 304, HEAD, gzip variant
  bad input   POST / PUT / DELETE -> 405 with Allow; unknown or removed endpoints -> 404; an
              unsupported method -> 501; all as JSON {"error"}
  paths       traversal ('..', %2e%2e, %2f, backslash, %5c, double encoding), cache/static,
              cache/jobs, .part/.old dirs, unlisted files, symlinks out of the item / web root,
              absolute paths, NUL, bad UTF-8, hidden files, absolute-form target, a FIFO (no hang),
              foreign Host header -> 400/403/404
  web         index and every web file served with its MIME type and identical bytes; MIME map;
              GET catalog.json answers the live catalog (the viewer asks for it first)
  export      catalog.json (static, only the item and its group), web tree, README.txt,
              read_points count == --max-points and == the source prefix, grids identical;
              non-empty dir refused; --force replaces a previous export exactly; not-prepared ids
              listed in the error; output overlapping the cache refused
  cli         list --json, prepare (text, skip, no match -> 2), status, list --status stale,
              prepare --stale (only the stale item; none -> exit 0; no ids without --stale -> 2),
              export; the removed options (prepare --progress-jsonl, serve --workers) -> 2; serve +
              SIGINT; the loud warning of a non-loopback --host (is_loopback patched: no public
              address is ever bound)
"""
from __future__ import annotations

import gzip
import http.client
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

import numpy as np

VIEWER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VIEWER))
os.environ["LAI_VIEWER_SOURCES"] = "demo"

from lai_viewer import fmt  # noqa: E402
from lai_viewer.catalog import Catalog, item_status  # noqa: E402
from lai_viewer.export import ExportError, export_static  # noqa: E402
from lai_viewer.registry import DEFAULT_SERIES, SERIES, catalog_models, catalog_series  # noqa: E402
from lai_viewer.server import Console, content_type, is_loopback, make_server  # noqa: E402

PY = sys.executable
BASE = Path(os.environ.get("LAI_VIEWER_TEST_DIR") or tempfile.mkdtemp(prefix="lai_viewer_test_"))
CACHE = BASE / "cache"
OWNED = ("cache", "cache_cli", "cache_empty", "web_fake", "export", "export_cli", "export_cli2")
STATE: dict = {}
NOTES: list[str] = []


def note(text: str) -> None:
    NOTES.append(text)
    print(f"    {text}", flush=True)


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------
def setup_module(module=None) -> None:  # noqa: ARG001 - pytest signature
    BASE.mkdir(parents=True, exist_ok=True)
    for name in OWNED:
        shutil.rmtree(BASE / name, ignore_errors=True)
    log = open(BASE / "server_test.log", "w")
    console = Console(log, "verbose")
    srv = make_server("127.0.0.1", 0, CACHE, kinds=["demo"], console=console)
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    thread.start()
    STATE.update(srv=srv, port=srv.server_address[1], thread=thread, log=log)


def teardown_module(module=None) -> None:  # noqa: ARG001
    srv = STATE.pop("srv", None)
    if srv is not None:
        srv.shutdown()
        srv.server_close()
    if "log" in STATE:
        STATE.pop("log").close()


def request(method: str, path: str, body: bytes | None = None, headers: dict | None = None,
            port: int | None = None, host: str | None = None) -> tuple[int, dict, bytes]:
    """Send the request target exactly as given (no client-side normalization)."""
    conn = http.client.HTTPConnection("127.0.0.1", port or STATE["port"], timeout=60)
    try:
        conn.putrequest(method, path, skip_host=host is not None, skip_accept_encoding=True)
        if host is not None:
            conn.putheader("Host", host)
        hdrs = dict(headers or {})
        if body is not None:
            hdrs.setdefault("Content-Length", str(len(body)))
        for k, v in hdrs.items():
            conn.putheader(k, v)
        conn.endheaders(body)
        r = conn.getresponse()
        data = r.read()
        return r.status, {k.lower(): v for k, v in r.getheaders()}, data
    finally:
        conn.close()


def get_json(path: str, **kw) -> tuple[int, dict, dict]:
    st, h, data = request("GET", path, **kw)
    return st, h, json.loads(data)


def prepare_cli(item_id: str, *flags: str, cache: Path = CACHE) -> subprocess.CompletedProcess:
    """``python -m lai_viewer prepare`` into ``cache`` (the way items get into the cache)."""
    r = run_cli("prepare", item_id, *flags, "--cache", cache)
    assert r.returncode == 0, r.stdout + r.stderr
    return r


def ensure_ready(item_id: str) -> None:
    if fmt.read_manifest(CACHE / "items" / item_id) is None:
        prepare_cli(item_id)


def catalog_item(item_id: str) -> dict:
    _, _, cat = get_json("/api/catalog")
    return next(it for it in cat["items"] if it["id"] == item_id)


def drop_layer(item_dir: Path, layer_id: str) -> None:
    """Make a prepared item stale: remove one model layer from its manifest (as if the item
    had been prepared before that model was added)."""
    path = item_dir / "manifest.json"
    m = json.loads(path.read_text())
    m["layers"] = [la for la in m["layers"] if la["id"] != layer_id]
    path.write_text(json.dumps(m, indent=1))


def run_cli(*args: str, timeout: float = 300) -> subprocess.CompletedProcess:
    env = dict(os.environ, LAI_VIEWER_SOURCES="demo")
    return subprocess.run([PY, "-m", "lai_viewer", *map(str, args)], cwd=VIEWER, env=env,
                          capture_output=True, text=True, timeout=timeout)


def assert_json_error(st: int, h: dict, data: bytes, expected: tuple[int, ...] | int, what: str) -> None:
    exp = (expected,) if isinstance(expected, int) else expected
    assert st in exp, f"{what}: status {st}, expected {exp}: {data[:200]!r}"
    assert h.get("content-type") == "application/json", f"{what}: {h.get('content-type')}"
    assert "error" in json.loads(data), f"{what}: {data[:200]!r}"


# ---------------------------------------------------------------------------
# catalog
# ---------------------------------------------------------------------------
def test_catalog_initial() -> None:
    t0 = time.perf_counter()
    st, h, cat = get_json("/api/catalog")
    note(f"GET api/catalog: {1000 * (time.perf_counter() - t0):.1f} ms, {len(json.dumps(cat))} B")
    assert st == 200 and h["content-type"] == "application/json" and h["cache-control"] == "no-store"
    assert cat["version"] == 1 and cat["mode"] == "server" and "can_prepare" not in cat
    assert cat["title"] == "LAI canopy viewer"
    assert [g["key"] for g in cat["groups"]] == ["demo"]
    assert [it["id"] for it in cat["items"]] == ["demo-stand", "demo-cylinder"]
    for it in cat["items"]:
        assert it["status"] == "missing" and it["size_bytes"] is None and it["created"] is None
        assert "job" not in it and it["kind"] == "demo" and it["group"] == "demo"
        assert it["missing_models"] is None             # not in the cache
    assert cat["models"] == catalog_models()
    # one model series, the paper's models, named without experiment ids and the default; every
    # model of a series names it; no model names a counterpart in another series
    keys = [s["key"] for s in cat["series"]]
    assert cat["series"] == catalog_series() and keys == list(SERIES) == [DEFAULT_SERIES] == ["exp21_23"], keys
    assert [(s["key"], s["label"], s["short"], s["default"]) for s in cat["series"]] == [
        ("exp21_23", "The paper's models", "paper", True)], cat["series"]
    for se in cat["series"]:
        assert set(se) == {"key", "label", "short", "description", "default", "models"}
        assert se["models"], se["key"]
        for k in se["models"]:
            mo = cat["models"][k]
            assert mo["series"] == se["key"] and mo["series_label"] == se["label"], k
    assert all("counterpart" in mo and mo["counterpart"] is None for mo in cat["models"].values())
    learned = [k for k, mo in cat["models"].items() if mo["kind"] != "plot_gap"]
    assert sorted(k for se in cat["series"] for k in se["models"]) == sorted(learned)
    assert len(learned) == 14 and all(k[:5] in ("exp21", "exp22", "exp23") for k in learned), learned
    gap = cat["models"]["plot_gap"]
    assert gap["series"] == "" and gap["counterpart"] is None
    # the paper's models: the labels of scripts/make_paper_v2.py, the side experiments in the
    # paper's words, short names in full, no tier badge
    import importlib.util
    spec = importlib.util.spec_from_file_location("make_paper_v2", VIEWER.parent / "scripts" / "make_paper_v2.py")
    paper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(paper)
    paper_keys = [*paper.MAIN_KEYS, *paper.NORETURN_KEYS, *paper.ALLSTANDS_KEYS]
    assert sorted(paper_keys) == sorted(next(se["models"] for se in cat["series"] if se["default"]))
    assert sorted(cat["models"]) == sorted(["plot_gap", *paper_keys]), sorted(cat["models"])
    want_tier = {k: 1 for k in ("exp21", "exp21b", "exp21c", "exp21d")}
    want_tier.update({k: 2 for k in ("exp21a", "exp21e", "exp21f", "exp21g")})
    want_tier.update({k: 3 for k in (*paper.NORETURN_KEYS, *paper.ALLSTANDS_KEYS)})
    want_label = {k: paper.LABEL[k] for k in paper.MAIN_KEYS}
    want_label.update({k: paper.LABEL[k].replace(" (no returns)", ", without return information")
                       for k in paper.NORETURN_KEYS})
    want_label.update({k: paper.LABEL[k].replace(" (all stands)", ", trained on the full stand set")
                       for k in paper.ALLSTANDS_KEYS})
    for k in paper_keys:
        mo = cat["models"][k]
        assert (mo["label"] == mo["short"] == want_label[k] and mo["tier"] == want_tier[k]
                and mo["tier_label"] == ""), (k, mo["label"], mo["short"], mo["tier"], mo["tier_label"])
    gap = cat["models"]["plot_gap"]
    assert (gap["label"], gap["short"], gap["group_label"]) == (
        "Gap fraction", "Gap fraction", "Parametric baseline"), gap
    note("paper models: labels == make_paper_v2.LABEL (side experiments in the paper's words), "
         "short == label, tiers 1 / 2 / 3 without a badge; the catalog lists only them and the "
         "gap fraction")
    note("series: " + ", ".join(f"{s['key']} ({len(s['models'])} models"
                                + (", default)" if s["default"] else ")") for s in cat["series"]))
    st, h, raw = request("GET", "/api/catalog", headers={"Accept-Encoding": "gzip"})
    assert st == 200 and h.get("content-encoding") == "gzip" and "Accept-Encoding" in h["vary"]
    assert json.loads(gzip.decompress(raw)) == cat
    note(f"gzip: {len(json.dumps(cat, separators=(',', ':'), ensure_ascii=False).encode())} -> {len(raw)} B")
    st, h, raw = request("HEAD", "/api/catalog")
    assert st == 200 and raw == b"" and int(h["content-length"]) > 0
    # the viewer tries catalog.json first: the server answers it with the live catalog
    st, h, alias = get_json("/catalog.json")
    assert st == 200 and h["cache-control"] == "no-store" and alias == cat
    st, _, again = get_json("/api/catalog?refresh=1")          # re-lists the sources
    assert st == 200 and again == cat
    # status rules and the hidden-directory rule of the cache index
    assert item_status(True) == "ready" and item_status(False) == "missing"
    c = Catalog(CACHE)
    assert c.match(["demo-*"]) == (["demo-stand", "demo-cylinder"], [])
    assert c.match(["demo-cyl*", "nope-*"]) == (["demo-cylinder"], ["nope-*"])


# ---------------------------------------------------------------------------
# prepared items (the CLI prepares, the server only reads)
# ---------------------------------------------------------------------------
def test_prepare_then_ready() -> None:
    """The CLI prepares an item; the running server shows it ready (no restart); a forced
    prepare rebuilds it; the server itself offers no preparation."""
    assert catalog_item("demo-stand")["status"] == "missing"
    t0 = time.perf_counter()
    r = prepare_cli("demo-stand")
    note(f"CLI prepare demo-stand: {time.perf_counter() - t0:.2f} s (incl. interpreter start)")
    assert "ready in" in r.stdout and "prepared 1 · skipped 0" in r.stdout, r.stdout
    it = catalog_item("demo-stand")
    m = fmt.read_manifest(CACHE / "items" / "demo-stand")
    assert it["status"] == "ready" and it["size_bytes"] == m["size_bytes"] and it["created"] == m["created"]
    # demo models belong to every series (they must show in the default one)
    assert all(la["series"] == "" and la["counterpart"] is None for la in m["layers"] if la["kind"] == "model")
    assert it["missing_models"] == [] and it["meta"]["model_keys"]     # up to date
    assert catalog_item("demo-cylinder")["status"] == "missing"      # the other stays missing
    # a forced prepare rebuilds a ready item (the new manifest has a new ETag)
    old = request("GET", "/cache/items/demo-stand/manifest.json")[1]["etag"]
    prepare_cli("demo-stand", "--force")
    new = request("GET", "/cache/items/demo-stand/manifest.json")[1]["etag"]
    assert new != old and catalog_item("demo-stand")["status"] == "ready"
    # no preparation through the server
    for method, path in (("POST", "/api/prepare"), ("GET", "/api/jobs"), ("GET", "/api/jobs/abc")):
        body = b'{"id": "demo-cylinder"}' if method == "POST" else None
        st, h, data = request(method, path, body=body, headers={"Content-Type": "application/json"})
        assert_json_error(st, h, data, 404, f"{method} {path}")
    assert catalog_item("demo-cylinder")["status"] == "missing"
    assert not (CACHE / "jobs").exists(), "nothing writes job logs any more"
    prepare_cli("demo-cylinder")


def test_stale_item() -> None:
    """missing_models: a manifest without one of the entry's meta.model_keys is stale until a
    forced prepare rebuilds it."""
    ensure_ready("demo-stand")
    keys = catalog_item("demo-stand")["meta"]["model_keys"]
    drop_layer(CACHE / "items" / "demo-stand", keys[-1])
    it = catalog_item("demo-stand")
    assert it["status"] == "ready" and it["missing_models"] == [keys[-1]], it["missing_models"]
    assert Catalog(CACHE).stale() == {"demo-stand": [keys[-1]]}
    r = prepare_cli("demo-stand")                                     # ready: nothing done
    assert "already prepared" in r.stdout, r.stdout
    assert catalog_item("demo-stand")["missing_models"] == [keys[-1]]
    prepare_cli("demo-stand", "--force")
    it = catalog_item("demo-stand")
    assert it["status"] == "ready" and it["missing_models"] == [], it["missing_models"]
    note(f"stale demo-stand (without {keys[-1]}) rebuilt by a forced prepare")


# ---------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------
def test_item_files() -> None:
    ensure_ready("demo-stand")
    d = CACHE / "items" / "demo-stand"
    m = fmt.read_manifest(d)
    names = [("manifest.json", "application/json")]
    names += [(c["file"], "application/octet-stream") for c in m["points"]["chunks"]]
    names += [(m["grids"]["file"], "application/octet-stream")]
    for name, ctype in names:
        url = f"/cache/items/demo-stand/{name}"
        t0 = time.perf_counter()
        st, h, body = request("GET", url)
        dt = time.perf_counter() - t0
        stt = os.stat(d / name)
        assert st == 200 and h["content-type"] == ctype, (name, st, h.get("content-type"))
        assert body == (d / name).read_bytes(), name
        assert h["cache-control"] == "no-cache" and h["etag"] == f'"{stt.st_size}-{stt.st_mtime_ns}"'
        if len(body) > 5_000_000:
            note(f"{name}: {len(body) / 1e6:.1f} MB in {dt * 1000:.0f} ms ({len(body) / 1e6 / dt:.0f} MB/s)")
        etag = h["etag"]
        for inm in (etag, "W/" + etag, f'"nope", {etag}', "*"):
            st2, h2, b2 = request("GET", url, headers={"If-None-Match": inm})
            assert st2 == 304 and b2 == b"" and h2["etag"] == etag, (name, inm, st2)
        assert request("GET", url, headers={"If-None-Match": '"nope"'})[0] == 200
        st3, h3, b3 = request("HEAD", url)
        assert st3 == 200 and b3 == b"" and int(h3["content-length"]) == stt.st_size
        assert h3["content-type"] == ctype and h3["etag"] == etag
    # the manifest gzipped (JSON), with its own ETag
    url = "/cache/items/demo-stand/manifest.json"
    st, h, body = request("GET", url, headers={"Accept-Encoding": "gzip, deflate"})
    assert st == 200 and h["content-encoding"] == "gzip" and h["etag"].endswith('-gz"')
    assert gzip.decompress(body) == (d / "manifest.json").read_bytes()
    assert request("GET", url, headers={"Accept-Encoding": "gzip", "If-None-Match": h["etag"]})[0] == 304
    assert request("GET", url, headers={"If-None-Match": h["etag"]})[0] == 200    # other representation
    assert "content-encoding" not in request("GET", url, headers={"Accept-Encoding": "gzip;q=0, *"})[1]
    # binary chunks are never re-encoded
    st, h, _ = request("GET", f"/cache/items/demo-stand/{names[1][0]}", headers={"Accept-Encoding": "gzip"})
    assert st == 200 and "content-encoding" not in h


def test_bad_requests() -> None:
    """The server only reads: writes are refused, removed endpoints are unknown, and a body sent
    anyway is read away so the answer still arrives."""
    ensure_ready("demo-stand")
    j = {"Content-Type": "application/json"}
    cases = [
        ("POST api/catalog", "POST", "/api/catalog", b"{}", j, 405),
        ("POST /", "POST", "/", b"x", {}, 405),
        ("POST a cache file", "POST", "/cache/items/demo-stand/manifest.json", b"{}", j, 405),
        ("PUT /", "PUT", "/", b"x", {}, 405),
        ("DELETE a cache file", "DELETE", "/cache/items/demo-stand/manifest.json", None, {}, 405),
        ("PATCH api/catalog", "PATCH", "/api/catalog", b"{}", j, 405),
        ("OPTIONS /", "OPTIONS", "/", None, {}, 405),
        ("POST api/prepare (removed)", "POST", "/api/prepare", b'{"id": "demo-stand"}', j, 404),
        ("GET api/prepare (removed)", "GET", "/api/prepare", None, {}, 404),
        ("GET api/jobs (removed)", "GET", "/api/jobs", None, {}, 404),
        ("unknown endpoint", "GET", "/api/nope", None, {}, 404),
        ("unsupported method", "TRACE", "/", None, {}, 501),
    ]
    for what, method, path, body, headers, expected in cases:
        st, h, data = request(method, path, body=body, headers=headers)
        assert_json_error(st, h, data, expected, what)
        if expected == 405:
            assert h.get("allow") == "GET, HEAD", (what, h.get("allow"))
    # a request body on a GET is read away; the keep-alive connection still answers the next one
    conn = http.client.HTTPConnection("127.0.0.1", STATE["port"], timeout=30)
    try:
        conn.request("GET", "/api/catalog", body=b"x" * 50_000, headers={"Content-Length": "50000"})
        r1 = conn.getresponse()
        r1.read()
        conn.request("GET", "/cache/items/demo-stand/manifest.json")
        r2 = conn.getresponse()
        assert (r1.status, r2.status) == (200, 200) and json.loads(r2.read())["item_id"] == "demo-stand"
    finally:
        conn.close()


def test_path_traversal() -> None:
    ensure_ready("demo-stand")
    items = CACHE / "items"
    src = items / "demo-stand"
    m = json.loads((src / "manifest.json").read_text())
    for name in (".demo-stand.part-424242", ".demo-stand.old-424242"):
        (items / name).mkdir(exist_ok=True)
        for f in src.iterdir():
            shutil.copyfile(f, items / name / f.name)
    (CACHE / "static").mkdir(exist_ok=True)
    (CACHE / "static" / "secret.txt").write_text("SECRET static")
    (src / "secret.txt").write_text("SECRET unlisted")
    evil = items / "demo-evil"
    shutil.rmtree(evil, ignore_errors=True)
    evil.mkdir()
    shutil.copyfile(src / "grids.bin", evil / "grids.bin")
    (evil / "points_000.bin").symlink_to(VIEWER / "lai_viewer" / "fmt.py")
    (evil / "points_001.bin").symlink_to(src / "points_001.bin")
    me = dict(m, item_id="demo-evil")
    me["points"] = dict(m["points"], chunks=m["points"]["chunks"] + [
        {"file": "../demo-stand/grids.bin", "count": 0, "bytes": 0, "offsets": {}}])
    (evil / "manifest.json").write_text(json.dumps(me))
    assert fmt.read_manifest(evil) is not None
    assert request("GET", "/cache/items/demo-evil/grids.bin")[0] == 200       # a regular file is fine

    port = STATE["port"]
    paths = [
        "/cache/items/../../lai_viewer/fmt.py",
        "/cache/items/%2e%2e/%2e%2e/lai_viewer/fmt.py",
        "/cache/items/demo-stand/..%2f..%2f..%2flai_viewer%2ffmt.py",
        "/cache/items/demo-stand/%2E%2E%2F%2E%2E%2F%2E%2E%2Flai_viewer%2Ffmt.py",
        "/cache/items/demo-stand\\..\\..\\..\\lai_viewer\\fmt.py",
        "/cache/items/demo-stand%5c..%5c..%5c..%5clai_viewer%5cfmt.py",
        "/cache/items/demo-stand/%252e%252e/%252e%252e/%252e%252e/lai_viewer/fmt.py",
        "/cache/static/secret.txt",
        "/cache/jobs/demo-stand.log",
        "/cache/items/.demo-stand.part-424242/manifest.json",
        "/cache/items/.demo-stand.old-424242/manifest.json",
        "/cache/items/demo-stand/secret.txt",
        "/cache/items/demo-stand/",
        "/cache/items/",
        "/cache/",
        "/cache/items/demo-evil/points_000.bin",
        "/cache/items/demo-evil/points_001.bin",
        "/cache/items/demo-evil/..%2fdemo-stand%2fgrids.bin",
        "//etc/passwd",
        "/%2Fetc%2Fpasswd",
        "/cache/items/%2Fetc%2Fpasswd",
        "/cache/items/demo-stand//etc/passwd",
        "/cache/items/demo-stand/%2Fetc%2Fpasswd",
        "/etc/passwd",
        "/js/../../lai_viewer/fmt.py",
        "/../lai_viewer/fmt.py",
        "/%2e%2e/lai_viewer/fmt.py",
        "/web/../lai_viewer/fmt.py",
        "/lai_viewer/fmt.py",
        "/.git/config",
        "/js/.hidden.js",
        f"http://127.0.0.1:{port}/../lai_viewer/fmt.py",
        "/cache/items/demo-stand/manifest.json%00.html",
        "/%00",
        "/cache/items/demo-stand/%ff%fe",
    ]
    results = []
    for path in paths:
        st, h, data = request("GET", path)
        results.append((st, path))
        assert_json_error(st, h, data, (400, 403, 404), path)
        for marker in (b"FORMAT_VERSION", b"SECRET", b"root:", b"=== job"):
            assert marker not in data, (path, marker)
    note("refused: " + ", ".join(f"{st}" for st, _ in results) + f" ({len(results)} paths)")
    assert dict((p, s) for s, p in results)["/cache/items/demo-stand/manifest.json%00.html"] == 400
    # Host header (DNS-rebinding guard of a loopback bind)
    st, h, data = request("GET", "/api/catalog", host=f"evil.example:{port}")
    assert_json_error(st, h, data, 403, "foreign Host")
    for host in (f"localhost:{port}", f"127.0.0.1:{port}", f"[::1]:{port}", f"app.localhost:{port}"):
        assert request("GET", "/api/catalog", host=host)[0] == 200, host

    # a web root with symlinks pointing out of it (served by a second server)
    fake = BASE / "web_fake"
    shutil.rmtree(fake, ignore_errors=True)
    (fake / "img").mkdir(parents=True)
    (fake / "index.html").write_text("<!doctype html><title>fake</title>")
    (fake / "link.js").symlink_to(VIEWER / "lai_viewer" / "fmt.py")
    (fake / "pkg").symlink_to(VIEWER / "lai_viewer", target_is_directory=True)
    (fake / "inside.js").symlink_to(fake / "index.html")
    os.mkfifo(fake / "fifo.js")                      # opening it must not hang the server
    for ext in (".svg", ".png", ".ico", ".woff2", ".css", ".json", ".bin", ".js"):
        (fake / "img" / f"a{ext}").write_bytes(b"x" * 10)
    srv2 = make_server("127.0.0.1", 0, CACHE, web_dir=fake,
                       console=Console(STATE["log"], "verbose"), catalog=Catalog(CACHE))
    t = threading.Thread(target=srv2.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    t.start()
    try:
        p2 = srv2.server_address[1]
        st, h, body = request("GET", "/", port=p2)
        assert st == 200 and b"fake" in body and h["content-type"] == "text/html; charset=utf-8"
        for path in ("/link.js", "/pkg/fmt.py", "/pkg/../link.js"):
            st, h, data = request("GET", path, port=p2)
            assert_json_error(st, h, data, (403, 404), "web symlink " + path)
            assert b"FORMAT_VERSION" not in data
        assert request("GET", "/inside.js", port=p2)[0] == 200        # symlink inside web/ is fine
        t0 = time.perf_counter()
        st, h, data = request("GET", "/fifo.js", port=p2)
        assert_json_error(st, h, data, 404, "fifo")
        assert time.perf_counter() - t0 < 5
        for ext in (".svg", ".png", ".ico", ".woff2", ".css", ".json", ".bin", ".js"):
            st, h, _ = request("GET", f"/img/a{ext}", port=p2)
            assert st == 200 and h["content-type"] == content_type(f"a{ext}"), (ext, h)
        _, _, cat = get_json("/api/catalog", port=p2)
        assert "can_prepare" not in cat and any(i["status"] == "ready" for i in cat["items"])
    finally:
        srv2.shutdown()
        srv2.server_close()
    shutil.rmtree(evil)
    for name in (".demo-stand.part-424242", ".demo-stand.old-424242"):
        shutil.rmtree(items / name)
    (src / "secret.txt").unlink()


def test_web_files() -> None:
    web = VIEWER / "web"
    index = web / "index.html"
    if not index.is_file():
        st, h, data = request("GET", "/")
        assert_json_error(st, h, data, 404, "missing index.html")
        note("web/index.html does not exist yet: '/' answers 404 JSON")
        return
    st, h, body = request("GET", "/")
    assert st == 200 and h["content-type"] == "text/html; charset=utf-8" and body == index.read_bytes()
    assert h["cache-control"] == "no-cache"
    assert request("GET", "/", headers={"If-None-Match": h["etag"]})[0] == 304
    assert request("GET", "/index.html")[2] == body
    files = [p for p in web.rglob("*") if p.is_file() and not any(s.startswith(".") for s in p.parts)]
    for p in files:
        rel = p.relative_to(web).as_posix()
        st, h, data = request("GET", "/" + rel)
        assert st == 200 and data == p.read_bytes(), rel
        assert h["content-type"] == content_type(p.name), (rel, h["content-type"])
    note(f"served {len(files)} web files ({sum(p.stat().st_size for p in files) / 1e3:.0f} kB)")
    st, h, data = request("GET", "/js/")
    assert_json_error(st, h, data, 404, "directory")
    st, h, data = request("GET", "/no-such-file.js")
    assert_json_error(st, h, data, 404, "missing file")


def test_mime_and_loopback() -> None:
    expected = {"a.js": "text/javascript; charset=utf-8", "a.css": "text/css; charset=utf-8",
                "a.json": "application/json", "a.bin": "application/octet-stream",
                "a.html": "text/html; charset=utf-8", "a.svg": "image/svg+xml", "a.png": "image/png",
                "a.ico": "image/x-icon", "a.woff2": "font/woff2", "A.JS": "text/javascript; charset=utf-8",
                "noext": "application/octet-stream"}
    for name, ctype in expected.items():
        assert content_type(name) == ctype, (name, content_type(name))
    for host, want in (("127.0.0.1", True), ("localhost", True), ("::1", True), ("127.0.0.2", True),
                       ("0.0.0.0", False), ("::", False), ("", False), ("10.1.2.3", False),
                       ("192.168.0.1", False)):
        assert is_loopback(host) is want, host


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------
def test_export() -> None:
    ensure_ready("demo-stand")
    ensure_ready("demo-cylinder")
    out = BASE / "export"
    t0 = time.perf_counter()
    res = export_static(out, ["demo-stand"], CACHE, max_points=100_000)
    dt = time.perf_counter() - t0
    src, dst = CACHE / "items" / "demo-stand", out / "cache" / "items" / "demo-stand"
    cat = json.loads((out / "catalog.json").read_text())
    assert cat["version"] == 1 and cat["mode"] == "static" and "can_prepare" not in cat
    assert cat["title"] == "LAI canopy viewer" and cat["models"] == catalog_models()
    assert cat["series"] == catalog_series()
    assert [it["id"] for it in cat["items"]] == ["demo-stand"]
    assert [g["key"] for g in cat["groups"]] == ["demo"]
    it = cat["items"][0]
    md = fmt.read_manifest(dst)
    assert it["status"] == "ready" and "job" not in it and it["size_bytes"] == md["size_bytes"]
    assert it["missing_models"] == []
    web = VIEWER / "web"
    for p in web.rglob("*"):
        if p.is_file() and not any(s.startswith(".") for s in p.relative_to(web).parts):
            q = out / p.relative_to(web)
            assert q.is_file() and q.read_bytes() == p.read_bytes(), p
    readme = (out / "README.txt").read_text()
    assert "js/lib/three/" in readme and "relative" in readme and "demo-stand" in readme
    assert sorted(f.name for f in dst.iterdir()) == sorted(
        [c["file"] for c in md["points"]["chunks"]] + ["grids.bin", "manifest.json"])
    xyz, attrs = fmt.read_points(dst)
    sxyz, sattrs = fmt.read_points(src, max_points=100_000)
    full = fmt.read_manifest(src)["points"]["count"]
    assert len(xyz) == 100_000 and md["points"]["count"] == 100_000 and md["points"]["full_count"] == full
    assert np.array_equal(xyz, sxyz) and attrs.keys() == sattrs.keys()
    assert all(np.array_equal(attrs[k], sattrs[k]) for k in attrs)
    g1, g2 = fmt.read_grids(dst), fmt.read_grids(src)
    assert g1.keys() == g2.keys() and all(np.array_equal(g1[k], g2[k], equal_nan=True) for k in g1)
    note(f"export demo-stand --max-points 100000: {dt:.2f} s, {res.total_bytes / 1e6:.2f} MB total, "
         f"{len(res.web_files)} web files, points {res.items[0]['points']:,} of {res.items[0]['full_points']:,}")
    # a non-empty directory is refused without force
    try:
        export_static(out, ["demo-stand"], CACHE)
        raise AssertionError("non-empty output accepted without force")
    except ExportError as e:
        assert "not empty" in str(e)
    # --force replaces the previous export exactly (demo-stand's folder goes away)
    (out / "user_note.txt").write_text("not ours")
    export_static(out, ["demo-cylinder"], CACHE, max_points=50_000, force=True, title="Test title")
    cat = json.loads((out / "catalog.json").read_text())
    assert [i["id"] for i in cat["items"]] == ["demo-cylinder"] and cat["title"] == "Test title"
    assert not (out / "cache" / "items" / "demo-stand").exists()
    assert (out / "user_note.txt").read_text() == "not ours"
    assert len(fmt.read_points(out / "cache" / "items" / "demo-cylinder")[0]) == 50_000
    # items that are not prepared: an error listing them, nothing prepared implicitly
    empty = BASE / "cache_empty"
    empty.mkdir(exist_ok=True)
    try:
        export_static(BASE / "export_cli2", ["demo-*"], empty)
        raise AssertionError("export of items that are not prepared")
    except ExportError as e:
        assert "demo-stand" in str(e) and "demo-cylinder" in str(e) and "not prepared" in str(e)
    assert not (empty / "items").exists()
    try:
        export_static(CACHE / "site", ["demo-stand"], CACHE)
        raise AssertionError("export into the cache")
    except ExportError as e:
        assert "overlaps" in str(e)


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------
def test_cli() -> None:
    cc = BASE / "cache_cli"
    r = run_cli("list", "--json", "--cache", cc)
    assert r.returncode == 0, r.stderr
    rows = json.loads(r.stdout)
    assert [x["id"] for x in rows] == ["demo-stand", "demo-cylinder"]
    assert {x["status"] for x in rows} == {"missing"}
    t0 = time.perf_counter()
    r = run_cli("prepare", "demo-cylinder", "--cache", cc)
    note(f"CLI prepare demo-cylinder: {time.perf_counter() - t0:.2f} s (incl. interpreter start)")
    assert r.returncode == 0 and "ready in" in r.stdout, r.stdout + r.stderr
    assert fmt.read_manifest(cc / "items" / "demo-cylinder") is not None
    r = run_cli("prepare", "demo-cylinder", "--cache", cc)
    assert r.returncode == 0 and "already prepared" in r.stdout
    r = run_cli("prepare", "nomatch-*", "--cache", cc)
    assert r.returncode == 2 and "no catalog item matches" in r.stderr
    r = run_cli("prepare", "demo-*", "--cache", cc)
    assert r.returncode == 0, r.stderr
    assert "prepared 1 · skipped 1 (already prepared) · failed 0" in r.stdout, r.stdout
    assert "[1/2] demo-stand" in r.stdout and "[2/2] demo-cylinder  already prepared" in r.stdout
    # the options of the removed on-request preparation are gone
    for args in (("prepare", "demo-stand", "--progress-jsonl"), ("serve", "--workers", "2")):
        r = run_cli(*args, "--cache", cc)
        assert r.returncode == 2 and "unrecognized arguments" in r.stderr, (args, r.stderr)
    r = run_cli("list", "--json", "--status", "ready", "--cache", cc)
    assert [x["id"] for x in json.loads(r.stdout)] == ["demo-stand", "demo-cylinder"]
    r = run_cli("list", "--kind", "demo", "--cache", cc)
    assert r.returncode == 0 and "2 items · 2 ready" in r.stdout
    r = run_cli("status", "--cache", cc)
    assert r.returncode == 0 and "2 items · 2 ready" in r.stdout, r.stdout
    r = run_cli("status", "--json", "--cache", cc)
    s = json.loads(r.stdout)
    assert s["ready"] == 2 and s["items"] == 2 and s["partials"] == [] and s["stale"] == 0
    note(f"status: {s['ready_bytes'] / 1e6:.1f} MB on disk for the 2 demo items")
    # stale items: list --status stale, status, prepare --stale (rebuilds only those)
    drop_layer(cc / "items" / "demo-cylinder", "demo_abl")
    r = run_cli("list", "--json", "--status", "stale", "--cache", cc)
    rows = json.loads(r.stdout)
    assert [(x["id"], x["missing_models"]) for x in rows] == [("demo-cylinder", ["demo_abl"])], rows
    r = run_cli("list", "--cache", cc)
    assert r.returncode == 0 and "2 items · 2 ready (1 stale" in r.stdout, r.stdout
    assert any(line.startswith("demo-cylinder") and " stale " in line for line in r.stdout.splitlines())
    r = run_cli("status", "--cache", cc)
    assert r.returncode == 0 and "2 items · 2 ready · 1 stale" in r.stdout, r.stdout
    s = json.loads(run_cli("status", "--json", "--cache", cc).stdout)
    assert s["stale"] == 1 and s["stale_items"] == ["demo-cylinder"] and s["kinds"]["demo"]["stale"] == 1
    old = fmt.read_manifest(cc / "items" / "demo-stand")["created"]
    r = run_cli("prepare", "--stale", "--cache", cc)
    assert r.returncode == 0, r.stderr
    assert "1 stale item(s)" in r.stdout and "[1/1] demo-cylinder" in r.stdout, r.stdout
    assert "prepared 1 · skipped 0 (already prepared) · failed 0" in r.stdout, r.stdout
    assert fmt.read_manifest(cc / "items" / "demo-stand")["created"] == old      # untouched
    assert json.loads(run_cli("list", "--json", "--status", "stale", "--cache", cc).stdout) == []
    r = run_cli("prepare", "--stale", "--cache", cc)
    assert r.returncode == 0 and "no stale items" in r.stdout, r.stdout + r.stderr
    r = run_cli("prepare", "demo-*", "--stale", "--cache", cc)            # patterns limit --stale
    assert r.returncode == 0 and "prepared 0" in r.stdout, r.stdout + r.stderr
    assert "no stale item among the 2 matched item(s)" in r.stdout, r.stdout
    r = run_cli("prepare", "--cache", cc)
    assert r.returncode == 2 and "--stale" in r.stderr, r.stderr
    note("CLI stale: list --status stale / status / prepare --stale rebuilt demo-cylinder only")
    out = BASE / "export_cli"
    r = run_cli("export", "--out", out, "demo-*", "--max-points", "100000", "--cache", cc)
    assert r.returncode == 0 and "points kept 200,000" in r.stdout, r.stdout + r.stderr
    note("CLI export: " + r.stdout.strip().splitlines()[-2])
    r = run_cli("export", "--out", out, "demo-stand", "--cache", cc)
    assert r.returncode == 2 and "not empty" in r.stderr
    r = run_cli("export", "--out", BASE / "export_cli2", "demo-stand", "--cache", BASE / "cache_empty")
    assert r.returncode == 2 and "not prepared" in r.stderr


def test_serve_sigint() -> None:
    """`python -m lai_viewer serve` prints the URL and what it shows; Ctrl+C stops it."""
    cc = BASE / "cache_cli"
    shutil.rmtree(cc / "items" / "demo-stand")                         # one item not prepared
    p = subprocess.Popen([PY, "-m", "lai_viewer", "serve", "--port", "0", "--cache", str(cc),
                          "--sources", "demo"], cwd=VIEWER,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         start_new_session=True)
    try:
        lines = []
        while not lines or not lines[-1].startswith("Press Ctrl+C"):
            line = p.stdout.readline()
            assert line, "server exited early"
            lines.append(line)
        m = re.search(r"http://127\.0\.0\.1:(\d+)/", lines[0])
        assert m, lines[0]
        port = int(m.group(1))
        text = "".join(lines)
        assert "(1 of 2 items ready)" in text and "prepare the others with" in text, text
        rest = "".join(lines[2:])                       # after the URL and the cache path
        assert "job" not in rest and "worker" not in rest, rest
        st, _, cat = get_json("/api/catalog", port=port)
        assert st == 200 and [i["status"] for i in cat["items"]] == ["missing", "ready"]
        t0 = time.perf_counter()
        p.send_signal(signal.SIGINT)
        out, err = p.communicate(timeout=30)
        dt = time.perf_counter() - t0
        note(f"serve: SIGINT -> exit {p.returncode} in {dt:.2f} s")
        assert p.returncode == 0, err
        assert "shutting down ..." in out, out
    finally:
        if p.poll() is None:
            p.kill()
            p.communicate()


def test_serve_nonloopback_warning() -> None:
    """A non-loopback --host prints the loud warning. is_loopback is patched to False so the
    test never binds a public address (the server listens on 127.0.0.1, read-only)."""
    code = ("import sys\n"
            f"sys.path.insert(0, {str(VIEWER)!r})\n"
            "import lai_viewer.server as s\n"
            "s.is_loopback = lambda host: False\n"
            f"sys.exit(s.run(host='127.0.0.1', port=0, cache_root={str(BASE / 'cache_cli')!r}, "
            "kinds='demo'))\n")
    p = subprocess.Popen([PY, "-c", code], cwd=VIEWER, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        lines = []
        while not lines or not lines[-1].startswith("Press Ctrl+C"):
            line = p.stdout.readline()
            assert line, "server exited early"
            lines.append(line)
        p.send_signal(signal.SIGTERM)
        out, err = p.communicate(timeout=20)
        assert p.returncode == 0, err
        assert "NOT a loopback address" in err and "NO authentication" in err, err
        assert "can read the cached data." in err and "job" not in err and "--workers" not in err, err
        note("non-loopback warning: " + err.strip().splitlines()[1].strip("! "))
    finally:
        if p.poll() is None:
            p.kill()
            p.communicate()


TESTS = [test_catalog_initial, test_prepare_then_ready, test_stale_item, test_item_files,
         test_bad_requests, test_path_traversal, test_web_files, test_mime_and_loopback,
         test_export, test_cli, test_serve_sigint, test_serve_nonloopback_warning]


def main() -> int:
    print(f"test dir: {BASE}")
    setup_module()
    failed = []
    t_all = time.perf_counter()
    try:
        for t in TESTS:
            t0 = time.perf_counter()
            try:
                t()
            except Exception:  # noqa: BLE001 - report and go on
                failed.append(t.__name__)
                print(f"FAIL {t.__name__} ({time.perf_counter() - t0:.2f} s)")
                traceback.print_exc()
            else:
                print(f"PASS {t.__name__} ({time.perf_counter() - t0:.2f} s)")
    finally:
        teardown_module()
    print(f"{len(TESTS) - len(failed)} of {len(TESTS)} tests passed in "
          f"{time.perf_counter() - t_all:.1f} s" + (f"; failed: {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
