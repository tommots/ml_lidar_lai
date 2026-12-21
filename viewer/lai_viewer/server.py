"""HTTP server of the LAI canopy viewer (FORMAT.md §4), standard library only.

Inputs:  the catalog (sources + cache), the viewer files in ``web/``.
Outputs: HTTP, bound to 127.0.0.1 by default; it only reads (GET and HEAD):

    GET  api/catalog               catalog (FORMAT.md §3), mode 'server'; ?refresh=1 re-lists the sources
    GET  cache/items/<id>/<file>   files of ready items, and only the files their manifest lists
    GET  catalog.json              the same live catalog (the viewer tries catalog.json first, which
                                   a static export has; mode 'server' tells it apart)
    GET  /, <path>                 the viewer (web/), '/' -> index.html

Every path is percent-decoded once and then checked: '.' and '..' segments, backslashes, empty
segments (absolute paths such as '//etc'), NUL and control characters are refused, hidden names
are never served, and the resolved file (symlinks followed) must lie inside web/ or inside the
item's directory of the cache. API answers are JSON with 'Cache-Control: no-store'; files carry
'Cache-Control: no-cache' and an ETag ("<size>-<mtime_ns>") so a revalidation answers 304. JSON
and other text is gzipped when the client accepts it. Errors are JSON {"error": "..."}.

The server shows prepared items only; ``python -m lai_viewer prepare`` builds them into the cache
(the viewer prepares nothing on request). It has no authentication, so it binds to loopback by
default. On a loopback bind, requests must name a loopback host (guard against DNS rebinding;
``allow_hosts`` adds names).
"""
from __future__ import annotations

import gzip
import ipaddress
import json
import os
import signal
import socket
import socketserver
import stat
import sys
import threading
import time
import traceback
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterable, TextIO
from urllib.parse import parse_qs, unquote, urlsplit

from .catalog import ITEM_ID_RE, Catalog, parse_kinds
from .config import DEFAULT_CACHE, WEB_DIR

DRAIN_LIMIT = 1 << 20           # a request body up to this size is read away before the answer
GZIP_MIN = 1024                 # smaller bodies are sent as they are
MIME = {
    ".html": "text/html; charset=utf-8", ".htm": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8", ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8", ".json": "application/json", ".map": "application/json",
    ".bin": "application/octet-stream", ".svg": "image/svg+xml", ".png": "image/png",
    ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif", ".webp": "image/webp",
    ".ico": "image/x-icon", ".woff2": "font/woff2", ".woff": "font/woff", ".ttf": "font/ttf",
    ".txt": "text/plain; charset=utf-8", ".md": "text/markdown; charset=utf-8",
    ".csv": "text/csv; charset=utf-8", ".wasm": "application/wasm",
    ".webmanifest": "application/manifest+json",
}
COMMON_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Referrer-Policy": "no-referrer",
}


def content_type(name: str) -> str:
    return MIME.get(os.path.splitext(name)[1].lower(), "application/octet-stream")


def _compressible(ctype: str) -> bool:
    return ctype.startswith(("text/", "application/json", "image/svg+xml", "application/manifest+json"))


def is_loopback(host: str) -> bool:
    """True when ``host`` (address or name) only reaches this machine."""
    h = host.strip().strip("[]").lower()
    if h == "localhost" or h.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(h, None)
    except OSError:
        return False
    return bool(infos) and all(ipaddress.ip_address(i[4][0].split("%")[0]).is_loopback for i in infos)


def _host_name(host_header: str) -> str:
    """'LOCALHOST:8765' -> 'localhost', '[::1]:8765' -> '::1'."""
    h = host_header.strip().lower()
    if h.startswith("["):
        return h[1:h.index("]")] if "]" in h else h
    return h.rsplit(":", 1)[0] if h.count(":") == 1 else h


def _inside(path: Path, root: Path) -> bool:
    return path == root or path.is_relative_to(root)


def _printable(text: str, limit: int = 160) -> str:
    text = "".join(c if c.isprintable() else "?" for c in text)
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _size(n: int) -> str:
    for unit, div in (("GB", 1 << 30), ("MB", 1 << 20), ("kB", 1 << 10)):
        if n >= div:
            return f"{n / div:.1f} {unit}"
    return f"{n} B"


class HttpError(Exception):
    def __init__(self, status: int, message: str, headers: dict | None = None) -> None:
        super().__init__(message)
        self.status = int(status)
        self.message = message
        self.headers = headers or {}


class _GzipCache:
    """Gzipped file bodies keyed by (path, etag); a bounded LRU shared by all requests."""

    def __init__(self, max_bytes: int = 64 << 20) -> None:
        self.max_bytes = max_bytes
        self._data: OrderedDict[tuple[str, str], bytes] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    def get(self, key: tuple[str, str]) -> bytes | None:
        with self._lock:
            body = self._data.get(key)
            if body is not None:
                self._data.move_to_end(key)
            return body

    def put(self, key: tuple[str, str], body: bytes) -> None:
        if len(body) > self.max_bytes // 4:
            return
        with self._lock:
            if key in self._data:
                return
            self._data[key] = body
            self._bytes += len(body)
            while self._bytes > self.max_bytes:
                _, old = self._data.popitem(last=False)
                self._bytes -= len(old)


class Console:
    """Server console: one line per event, warnings and errors highlighted."""

    COLORS = {"warn": "\033[33m", "error": "\033[1;31m"}

    def __init__(self, stream: TextIO | None = None, level: str = "normal") -> None:
        self.stream = stream if stream is not None else sys.stderr
        self.level = level              # 'quiet' (errors only), 'normal', 'verbose'
        self.color = bool(getattr(self.stream, "isatty", lambda: False)()) and "NO_COLOR" not in os.environ
        self._lock = threading.Lock()

    def __call__(self, text: str, level: str = "info") -> None:
        if self.level == "quiet" and level == "info":
            return
        stamp = time.strftime("%H:%M:%S")
        if level in self.COLORS:
            text = (f"{self.COLORS[level]}{text}\033[0m" if self.color
                    else f"{'!!' if level == 'error' else '! '} {text}")
        with self._lock:
            try:
                self.stream.write(f"{stamp} {text}\n")
                self.stream.flush()
            except (OSError, ValueError):
                pass


class ViewerServer(ThreadingHTTPServer):
    """Threaded HTTP server holding the catalog and the web root."""

    daemon_threads = True
    request_queue_size = 64

    def __init__(self, address: tuple, catalog: Catalog, web_dir: str | Path = WEB_DIR,
                 allowed_hosts: frozenset[str] | None = None,
                 console: Console | None = None) -> None:
        self.catalog = catalog
        self.cache = catalog.cache
        self.web_dir = Path(web_dir)
        self.web_real = self.web_dir.resolve()
        self.allowed_hosts = allowed_hosts         # None: no Host check (non-loopback bind)
        self.console = console or Console()
        self.gz_cache = _GzipCache()
        super().__init__(address, RequestHandler)

    def server_bind(self) -> None:
        # HTTPServer.server_bind would call socket.getfqdn (a DNS lookup that can stall startup)
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = str(self.server_address[0]), self.server_address[1]

    def handle_error(self, request, client_address) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionError, TimeoutError)):
            return                          # client went away (aborted fetch, closed tab)
        self.console(f"request handler crashed: {''.join(traceback.format_exc()).strip()}", "error")

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        if host in ("0.0.0.0", "::", ""):
            host = socket.gethostname()
        return f"http://[{host}]:{port}/" if ":" in str(host) else f"http://{host}:{port}/"


class ViewerServer6(ViewerServer):
    address_family = socket.AF_INET6


def allowed_hosts_for(host: str, extra: Iterable[str] = ()) -> frozenset[str] | None:
    """Host names a loopback-bound server answers to (None: no check)."""
    names = {h.strip().lower().strip("[]") for h in extra if h and h.strip()}
    if "*" in names or not is_loopback(host):
        return None
    return frozenset({"localhost", "127.0.0.1", "::1", host.strip().lower().strip("[]")} | names)


def make_server(host: str = "127.0.0.1", port: int = 8766, cache_root: str | Path = DEFAULT_CACHE,
                *, web_dir: str | Path = WEB_DIR, kinds: list[str] | None = None,
                allow_hosts: Iterable[str] = (), console: Console | None = None,
                catalog: Catalog | None = None) -> ViewerServer:
    """Build (and bind) the server; the caller runs ``serve_forever``."""
    console = console or Console()
    if catalog is None:
        catalog = Catalog(cache_root, kinds=kinds)
    cls = ViewerServer6 if ":" in host else ViewerServer
    return cls((host, port), catalog, web_dir=web_dir,
               allowed_hosts=allowed_hosts_for(host, allow_hosts), console=console)


# ---------------------------------------------------------------------------
# Request handler
# ---------------------------------------------------------------------------
class RequestHandler(BaseHTTPRequestHandler):
    server: ViewerServer
    server_version = "CanopyLAIExplorer/1"
    sys_version = ""
    protocol_version = "HTTP/1.1"       # keep-alive: the viewer loads many chunks in a row
    timeout = 60                        # idle / slow connections are dropped after this

    # -- plumbing ------------------------------------------------------------
    def version_string(self) -> str:
        return self.server_version

    def handle_one_request(self) -> None:
        self._t0 = time.perf_counter()
        self._status: int | None = None
        self._sent = 0
        self._body_done = False
        self.headers = None                 # never the previous keep-alive request's headers
        super().handle_one_request()
        if self._status is not None:
            self._access_log()

    def parse_request(self) -> bool:
        self._t0 = time.perf_counter()      # time from the request line, not the keep-alive wait
        return super().parse_request()

    def send_response(self, code: int, message: str | None = None) -> None:
        self._status = int(code)
        super().send_response(code, message)

    def log_request(self, code="-", size="-") -> None:  # one line per request: see _access_log
        pass

    def log_message(self, format: str, *args) -> None:  # noqa: A002 - base-class signature
        if self.server.console.level == "verbose":
            self.server.console(format % args, "warn")

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        """Errors raised by the base class (malformed request, unsupported method) as JSON."""
        try:
            phrase = HTTPStatus(code).phrase
        except ValueError:
            phrase = "error"
        self.close_connection = True        # the request could not be parsed: never read on
        self._body_done = True
        self._error(code, message or phrase)

    def do_GET(self) -> None:
        self._handle("GET")

    def do_HEAD(self) -> None:
        self._handle("HEAD")

    def do_POST(self) -> None:
        self._handle("POST")

    def do_PUT(self) -> None:
        self._handle("PUT")

    def do_DELETE(self) -> None:
        self._handle("DELETE")

    def do_PATCH(self) -> None:
        self._handle("PATCH")

    def do_OPTIONS(self) -> None:
        self._handle("OPTIONS")

    def _handle(self, method: str) -> None:
        try:
            self._discard_body()            # no route reads a body
            self._check_host()
            segs = self._segments()
            head = method == "HEAD"
            if segs[0] == "api":
                self._api(method, segs)
            elif segs == ["catalog.json"]:
                # The viewer asks for catalog.json first (static exports have one); the server
                # answers with its live catalog (mode 'server') instead of a logged 404.
                self._only(method, ("GET", "HEAD"))
                self._send_json(self.server.catalog.build("server"), head=head)
            elif segs[0] == "cache":
                self._only(method, ("GET", "HEAD"))
                self._cache_file(segs, head)
            else:
                self._only(method, ("GET", "HEAD"))
                self._web_file(segs, head)
        except HttpError as e:
            self._error(e.status, e.message, e.headers)
        except (ConnectionError, TimeoutError):
            self.close_connection = True
        except Exception:  # noqa: BLE001 - answer 500, keep serving
            self.server.console(f"{self.command} {_printable(self.path)}: "
                                f"{traceback.format_exc().strip()}", "error")
            self._error(500, "internal server error")

    # -- request checks -----------------------------------------------------
    def _check_host(self) -> None:
        allowed = self.server.allowed_hosts
        host = self.headers.get("Host")
        if allowed is None or host is None:
            return
        name = _host_name(host)
        if name in allowed or name.endswith(".localhost"):
            return
        try:
            if ipaddress.ip_address(name).is_loopback:
                return
        except ValueError:
            pass
        raise HttpError(403, f"host {name!r} is not allowed (DNS-rebinding guard); "
                             f"restart the server with --allow-host {name} to accept it")

    def _segments(self) -> list[str]:
        """Decoded path segments of the request target, refusing anything path-like-dangerous."""
        raw = self.path
        if raw.startswith(("http://", "https://")):           # absolute-form request target
            parts = urlsplit(raw)
            raw = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
        raw = raw.partition("#")[0]
        raw, _, self._query = raw.partition("?")
        if not raw.startswith("/"):
            raise HttpError(400, "bad request target")
        try:
            path = unquote(raw, errors="strict")
        except UnicodeDecodeError:
            raise HttpError(400, "bad percent-encoding in the path") from None
        if any(ord(c) < 32 or ord(c) == 127 for c in path):
            raise HttpError(400, "control characters in the path")
        if "\\" in path:
            raise HttpError(403, "forbidden path (backslash)")
        segs = path[1:].split("/")
        if any(s in (".", "..") for s in segs):
            raise HttpError(403, "forbidden path ('.' or '..' segment)")
        if any(s == "" for s in segs[:-1]):
            raise HttpError(403, "forbidden path (empty segment)")
        return segs

    def _only(self, method: str, allowed: tuple[str, ...]) -> None:
        if method not in allowed:
            raise HttpError(405, f"method {method} not allowed here", {"Allow": ", ".join(allowed)})

    def _query_flag(self, name: str) -> bool:
        values = parse_qs(getattr(self, "_query", ""), keep_blank_values=True).get(name)
        return bool(values) and values[-1].lower() not in ("0", "false", "no")

    def _accepts_gzip(self) -> bool:
        headers = getattr(self, "headers", None)
        header = headers.get("Accept-Encoding", "") if headers is not None else ""
        q = {}
        for part in header.split(","):
            token, _, params = part.strip().partition(";")
            token = token.strip().lower()
            if not token:
                continue
            weight = 1.0
            for p in params.split(";"):
                k, _, v = p.strip().partition("=")
                if k.strip().lower() == "q":
                    try:
                        weight = float(v)
                    except ValueError:
                        weight = 0.0
            q[token] = weight
        if "gzip" in q:
            return q["gzip"] > 0
        if "x-gzip" in q:
            return q["x-gzip"] > 0
        return q.get("*", 0.0) > 0

    def _not_modified(self, etag: str) -> bool:
        header = self.headers.get("If-None-Match")
        if not header:
            return False
        if header.strip() == "*":
            return True
        tags = [t.strip() for t in header.split(",")]
        return any((t[2:] if t.startswith("W/") else t) == etag for t in tags)

    # -- responses ------------------------------------------------------------
    def _send_head(self, status: int, headers: dict, length: int | None) -> None:
        self.send_response(status)
        for k, v in COMMON_HEADERS.items():
            self.send_header(k, v)
        for k, v in headers.items():
            self.send_header(k, v)
        if length is not None:
            self.send_header("Content-Length", str(length))
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()

    def _write(self, body: bytes) -> None:
        self.wfile.write(body)
        self._sent += len(body)

    def _send_json(self, obj, status: int = 200, head: bool = False,
                   headers: dict | None = None) -> None:
        body = json.dumps(obj, separators=(",", ":"), ensure_ascii=False,
                          allow_nan=False).encode("utf-8")
        h = {"Content-Type": "application/json", "Cache-Control": "no-store",
             "Vary": "Accept-Encoding", **(headers or {})}
        if len(body) >= GZIP_MIN and self._accepts_gzip():
            body = gzip.compress(body, compresslevel=5, mtime=0)
            h["Content-Encoding"] = "gzip"
        self._send_head(status, h, len(body))
        if not head:
            self._write(body)

    def _error(self, status: int, message: str, headers: dict | None = None) -> None:
        if self._status is not None:          # headers already sent: all we can do is hang up
            self.close_connection = True
            return
        try:
            if getattr(self, "headers", None) is not None:
                self._discard_body()
            self._send_json({"error": message}, status=status,
                            head=self.command == "HEAD", headers=headers)
        except (ConnectionError, TimeoutError):
            self.close_connection = True

    def _send_file(self, path: Path, head: bool) -> None:
        try:
            # O_NONBLOCK: opening a FIFO must not hang the thread (regular files ignore the flag)
            fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0))
        except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
            raise HttpError(404, "not found") from None
        except PermissionError:
            raise HttpError(403, "forbidden") from None
        with os.fdopen(fd, "rb") as f:
            st = os.fstat(f.fileno())
            if not stat.S_ISREG(st.st_mode):
                raise HttpError(404, "not found")
            ctype = content_type(path.name)
            etag = f'"{st.st_size}-{st.st_mtime_ns}"'
            text = _compressible(ctype)
            compress = text and st.st_size >= GZIP_MIN and self._accepts_gzip()
            if compress:
                etag = etag[:-1] + '-gz"'
            headers = {"Content-Type": ctype, "Cache-Control": "no-cache", "ETag": etag}
            if text:
                headers["Vary"] = "Accept-Encoding"
            if self._not_modified(etag):
                self._send_head(304, headers, None)
                return
            if compress:
                key = (str(path), etag)
                body = self.server.gz_cache.get(key)
                if body is None:
                    body = gzip.compress(f.read(), compresslevel=6, mtime=0)
                    self.server.gz_cache.put(key, body)
                headers["Content-Encoding"] = "gzip"
                self._send_head(200, headers, len(body))
                if not head:
                    self._write(body)
                return
            self._send_head(200, headers, st.st_size)
            if not head and st.st_size:
                self._sent += self.connection.sendfile(f, 0, st.st_size)

    # -- routes ---------------------------------------------------------------
    def _api(self, method: str, segs: list[str]) -> None:
        route = segs[1:]
        if len(route) > 1 and route[-1] == "":           # tolerate one trailing slash
            route = route[:-1]
        head = method == "HEAD"
        srv = self.server
        if route == ["catalog"]:
            self._only(method, ("GET", "HEAD"))
            if self._query_flag("refresh"):
                srv.catalog.refresh()
            self._send_json(srv.catalog.build("server"), head=head)
        else:
            raise HttpError(404, "unknown API endpoint")

    def _discard_body(self) -> None:
        """Read away a request body nobody will use (a reset connection would eat the answer)."""
        if self._body_done:
            return
        self._body_done = True
        if self.headers.get("Transfer-Encoding"):
            self.close_connection = True
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self.close_connection = True
            return
        if length > 0:
            self._drain(length)

    def _drain(self, length: int) -> None:
        """Read a body away (so the client sees the answer), or hang up after a large one."""
        left = min(length, DRAIN_LIMIT)
        while left > 0:
            chunk = self.rfile.read(min(left, 65536))
            if not chunk:
                break
            left -= len(chunk)
        if length > DRAIN_LIMIT:
            self.close_connection = True

    def _cache_file(self, segs: list[str], head: bool) -> None:
        if len(segs) != 4 or segs[1] != "items":
            raise HttpError(404, "not found")
        item_id, name = segs[2], segs[3]
        if not ITEM_ID_RE.fullmatch(item_id):
            raise HttpError(404, "not an item")
        item = self.server.cache.get(item_id)
        if item is None:
            raise HttpError(404, f"item {item_id!r} is not prepared")
        if name not in item.files:
            raise HttpError(404, f"{name!r} is not a file of item {item_id!r}")
        items_real = self.server.cache.items_root.resolve()
        item_real = (self.server.cache.items_root / item_id).resolve()
        path = (item_real / name).resolve()
        if not (_inside(item_real, items_real) and _inside(path, item_real)):
            raise HttpError(403, "forbidden path (outside the item directory)")
        self._send_file(path, head)

    def _web_file(self, segs: list[str], head: bool) -> None:
        if segs == [""]:
            segs = ["index.html"]
        if segs[-1] == "" or any(s.startswith(".") for s in segs):
            raise HttpError(404, "not found")           # no directory listings, no hidden files
        root = self.server.web_real
        path = root.joinpath(*segs).resolve()
        if not _inside(path, root):
            raise HttpError(403, "forbidden path (outside web/)")
        if path == root / "index.html" and not path.is_file():
            raise HttpError(404, f"the viewer page is missing: {root / 'index.html'}")
        self._send_file(path, head)

    # -- log -------------------------------------------------------------------
    def _access_log(self) -> None:
        console = self.server.console
        status = self._status or 0
        path = getattr(self, "path", "") or "-"
        method = getattr(self, "command", None) or "-"
        if status < 400 and console.level != "verbose":
            if status == 304:
                return                              # revalidations: noise
        if status == 404 and path.split("?")[0] == "/favicon.ico" and console.level != "verbose":
            return
        ms = (time.perf_counter() - self._t0) * 1000
        level = "error" if status >= 500 else "warn" if status >= 400 else "info"
        console(f"{status} {method} {_printable(path)} {_size(self._sent)} {ms:.0f} ms", level)


# ---------------------------------------------------------------------------
# serve command
# ---------------------------------------------------------------------------
def _open_browser(url: str, console: Console) -> None:
    """--open: only where a browser can show up (a desktop, or $BROWSER as VS Code Remote sets
    it); on a headless Linux login the stdlib would start a console browser in this terminal."""
    import webbrowser

    gui = (not sys.platform.startswith("linux") or os.environ.get("BROWSER")
           or os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    if not gui:
        console(f"--open: no display here; open {url} in your browser "
                "(SSH: ssh -L <port>:localhost:<port> <server>)", "warn")
        return
    try:
        if not webbrowser.open(url):
            console(f"--open: no browser found; open {url} yourself", "warn")
    except Exception as e:  # noqa: BLE001 - never take the server down for this
        console(f"--open failed ({e}); open {url} yourself", "warn")


LOUD_WARNING = """\
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!! WARNING: listening on {host}, which is NOT a loopback address.
!! The server has NO authentication: anyone who can reach this machine on
!! port {port} can read the cached data.
!! Prefer the default --host 127.0.0.1 with SSH port forwarding
!! (ssh -L {port}:localhost:{port} <server>).
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"""


def run(host: str = "127.0.0.1", port: int = 8766, cache_root: str | Path = DEFAULT_CACHE,
        kinds: str | list[str] | None = None, open_browser: bool = False,
        allow_hosts: Iterable[str] = (), log_level: str = "normal",
        web_dir: str | Path = WEB_DIR) -> int:
    """``python -m lai_viewer serve``: serve until Ctrl+C (or SIGTERM)."""
    console = Console(sys.stderr, log_level)
    kinds = parse_kinds(kinds)
    if kinds:
        os.environ["LAI_VIEWER_SOURCES"] = ",".join(kinds)
    cache_root = Path(cache_root)
    catalog = Catalog(cache_root, kinds=kinds)
    t0 = time.perf_counter()
    entries = catalog.entries()
    t_list = time.perf_counter() - t0
    for w in catalog.warnings:
        console(f"warning: {w}", "warn")
    for name in catalog.cache.remove_stale_partials():
        console(f"removed the stale partial directory items/{name}")
    try:
        srv = make_server(host, port, cache_root, web_dir=web_dir, kinds=kinds,
                          allow_hosts=allow_hosts, console=console, catalog=catalog)
    except OSError as e:
        print(f"serve: cannot listen on {host}:{port}: {e}", file=sys.stderr)
        return 1

    counts: dict[str, int] = {}
    for e in entries:
        counts[str(e.get("kind"))] = counts.get(str(e.get("kind")), 0) + 1
    ready = sum(1 for e in entries if catalog.is_ready(e["id"]))
    listing = " · ".join(f"{k} {n}" for k, n in counts.items()) or "none"
    out = sys.stdout
    print(f"LAI canopy viewer  {srv.url}", file=out)
    print(f"  cache    {cache_root.resolve()}  ({ready} of {len(entries)} items ready)", file=out)
    print(f"  sources  {listing}  (listed in {t_list:.2f} s)", file=out)
    if ready < len(entries):
        print(f"  shown    the {ready} prepared items; prepare the others with "
              "python -m lai_viewer prepare '<id or pattern>'", file=out)
    if not (Path(web_dir) / "index.html").is_file():
        console(f"warning: {Path(web_dir) / 'index.html'} does not exist yet", "warn")
    if not is_loopback(host):
        print(LOUD_WARNING.format(host=host or "all interfaces", port=srv.server_address[1]),
              file=sys.stderr)

    def _sigterm(signum, frame):  # noqa: ARG001
        raise KeyboardInterrupt
    # the handler goes in before the ready line, so a SIGTERM right after that line (a supervisor,
    # the tests) still stops the server cleanly
    previous = signal.signal(signal.SIGTERM, _sigterm)
    try:
        print("Press Ctrl+C to stop.", file=out, flush=True)
        if open_browser:
            threading.Timer(0.3, _open_browser, (srv.url, console)).start()
        srv.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        print("\nshutting down ...", file=out, flush=True)
        srv.server_close()
        signal.signal(signal.SIGTERM, previous)
    return 0
