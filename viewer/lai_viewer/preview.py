"""Public preview of the LAI canopy viewer: a static site for a public repository (GitHub Pages).

    python -m lai_viewer preview --out DIR [--prepare] [--force] [--dry-run]

The full version lives in this repository (viewer/). The preview is only ever exported from it, so
every change is made here and exported again. The export:

1. selects PREVIEW's items: the test stands of PREVIEW.synthetic_test_sets (the paper's 7
   held-out stands), and every reference position on PREVIEW.ecosense_dates; with ``prepare`` it
   first prepares those that are not ready;
2. copies each item with at most PREVIEW.max_points points, a uniform subsample (the stored order
   is random). ECOSENSE points are first cut to the prediction columns of the canopy cylinder,
   the only points the viewer draws;
3. keeps only public data: provenance, file paths, run names and fields the viewer does not read
   are dropped (``_scrub_manifest``, ``_scrub_catalog``), as are the field references without a
   value on the item's date; the info rows in PREVIEW.drop_info_rows go; the frame of a data set
   shifted to its reference position says "local"; point counts in subtitles and info rows name
   the capped count; and model, series, dataset, group and item ids are renamed to plain names
   (``id_map``);
4. copies web/ without comments (textclean), the files of viewer/preview/web/ replacing their
   namesakes (no texts for a local server, no data of other model series); js/lib/ (three.js) is copied
   as it is and checked against its VENDOR.json hashes;
5. writes the repository files of viewer/preview/repo/ (README.md and LICENSE-DATA with their
   placeholders filled, LICENSE) and .nojekyll; the export record (.lai_export.json) is added to
   .git/info/exclude, so it stays out of the repository;
6. scans every text file it wrote (LEAKS: paths, personal names, internal names, history, AI
   mentions, secrets) and checks GitHub's size limits; a hit or an oversize fails the export.

A later ``--force`` export into the same folder (the repository's working copy) first removes
exactly the files the previous export wrote (its .lai_export.json); .git and other files stay.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import textwrap
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import fmt, textclean
from .catalog import Catalog
from .config import DEFAULT_CACHE, VIEWER_DIR, WEB_DIR
from .export import RECORD, ExportError, _check_out_dir, _overlaps, _remove_previous

PREVIEW_DIR = VIEWER_DIR / "preview"            # overlays (web/) and repository files (repo/)
DOI_PENDING = "pending"                         # a DOI to come (the catalog's value) ...
DOI_PENDING_TEXT = "DOI coming soon"            # ... and what the preview says for it
DOI_RE = re.compile(r"^10\.\d{4,9}/[^\s\"<>]+$")   # as DOI_RE in web/js/itemdata.js


@dataclass(frozen=True)
class PreviewSpec:
    """What the preview holds. Change it here; the next export applies it."""
    title: str = "LAI canopy viewer"
    # the synthetic stands: the test stands of these stand sets (registry.DATASETS keys). The paper
    # evaluates on the 7 test stands of its training set; the 11 of the full stand set, some with a
    # foliation below 75 %, are left out, as the paper reports that side experiment on real data
    # only
    synthetic_test_sets: tuple[str, ...] = ("v2_foliage_max75",)
    # the LiDAR acquisition dates of the paper's transect figure (scripts/plot_ecosense_transects.py);
    # None: every date of the catalog
    ecosense_dates: tuple[str, ...] | None = ("2025-08-07", "2025-11-04", "2026-02-25", "2026-04-17")
    # at most this many points per data set, by kind (the viewer's slider ends there); 500,000 for
    # ECOSENSE keeps the four dates under GitHub Pages' 1 GB (1 million each: 1.56 GB); None: every
    # point (ECOSENSE: every point in the prediction columns)
    max_points: dict[str, int | None] = field(default_factory=lambda: {"synthetic": 1_000_000,
                                                                        "ecosense": 500_000})
    default_item: str = "eco-LT11-2025-08-07"   # the page without a link opens this data set
    drop_info_rows: tuple[str, ...] = ("Position",)     # exact coordinates of the positions
    # the paper the preview accompanies, and its data: the README, LICENSE-DATA, the Help and About
    # ask to cite them. A DOI (10.<registrant>/<suffix>) once there is one; until then DOI_PENDING,
    # shown as "DOI coming soon"; data_doi None: the data are not cited
    paper_title: str = ("Synthetic-to-real machine learning enables retrieval of forest leaf area index "
                        "from UAV LiDAR")
    paper_doi: str = DOI_PENDING
    data_doi: str | None = DOI_PENDING
    # license of the data; the ECOSENSE point clouds may need their owners' terms (the source
    # preprint is CC BY-NC 4.0): set ecosense_points_license to e.g. "CC BY-NC 4.0" then
    data_license: str = "CC BY 4.0"
    ecosense_points_license: str = "CC BY 4.0"
    size_limit_bytes: int = 1_000_000_000       # GitHub Pages: a published site of at most 1 GB
    file_limit_bytes: int = 50_000_000          # GitHub warns above 50 MB (refuses above 100 MB)
    # "preview" or "full" (catalog preview.version): the full version shows no preview badge or notes
    version: str = "preview"
    # where the viewer loads the data sets from (catalog data_base): None, next to the page; else an
    # https URL ending with '/' under which cache/items/<id>/ lies, and the export writes the data
    # sets to their own folder (build_preview data_out), apart from the page
    data_base: str | None = None
    # a note the Help shows at the top (catalog preview.privacy), and the README's privacy section
    privacy_note: str | None = None
    # the repository files (README.md, LICENSE, LICENSE-DATA): a folder of viewer/preview/
    repo_template: str = "repo"


PREVIEW = PreviewSpec()
# the full version (python -m lai_viewer preview --full --out <page> --data-out <data>): every
# reference position on every LiDAR acquisition date, at full point density. The page goes to
# GitHub Pages, the data sets to a bucket on bwSFS (one folder per export, named by its date), so
# GitHub's limits apply to the page only; the data files stay below 15 MB (1 million points each).
FULL = PreviewSpec(
    ecosense_dates=None, max_points={"synthetic": None, "ecosense": None},
    size_limit_bytes=60_000_000_000, version="full",
    data_base="https://s3.bwsfs.uni-freiburg.de/frct-lai-viewer/2026-12-03/",
    privacy_note=("This page is served by GitHub Pages, and its data sets by bwSFS, a research data "
                  "storage service at the University of Freiburg. Both log requests with IP addresses "
                  "(bwSFS keeps audit logs of its whole system); the authors log nothing. The viewer "
                  "sets no cookies; it keeps only display settings in your browser."),
    repo_template="repo_full")
GITHUB_SITE_LIMIT = 1_000_000_000               # the page of a version whose data lie elsewhere
DATA_BASE_RE = re.compile(r"https://[^\s?#@\\]+/")   # as dataBaseOf in web/js/catalog.js

# --------------------------------------------------------------------------- #
# leak scan                                                                   #
# --------------------------------------------------------------------------- #
# (name, pattern, flags, file suffixes or None for all text files). Names of people, accounts and
# machines are not written here (this file is public in the end): they come from PERSONAL.
LEAKS: list[tuple[str, str, int, tuple[str, ...] | None]] = [
    ("path", r"/mnt/|/home/|/tmp/|/Users/|/scratch|[A-Za-z]:\\\\", 0, None),
    ("email", r"[\w.+-]+@[\w-]+\.[a-z]{2,}", re.I, None),
    ("ai", r"claude|anthropic|chatgpt|openai|copilot|co-authored|\bLLM\b", re.I, None),
    ("ai-word", r"\bAI\b", 0, None),
    ("internal", r"\bexp\d|\bv2\b|re-?scans?\b|pulse10|z-?shift|lai_viewer|ml_lidar_lai|runs/|data/|"
                 r"samples/|\.npz\b|\.zarr\b|\.las\b|gsdata|trap_groups|ecosense_profiles|overleaf|"
                 r"zotero|res16|res32|foliage_max75|all_stands", re.I, None),
    ("history", r"supersed|first generation|default-pulse|\bgen 1\b|not in the paper|since 20\d\d",
     re.I, None),
    # dates in code are history notes; a data set id ('eco-LT11-2024-09-20') is not
    ("date-in-code", r"(?<!LT\d\d-)\b20\d\d-\d\d-\d\d\b", 0, (".js", ".css", ".html")),
    # a credential written into a file: a quoted value after such a name, or a known key format
    ("secret", r"(api[_-]?key|secret|passw(or)?d|token)\w*['\"]?\s*[:=]\s*['\"][^'\"\s]{8,}|"
               r"\bghp_\w{20,}|\bglpat-|\bsk-[A-Za-z0-9]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY", re.I, None),
    ("todo", r"\bTODO\b|\bFIXME\b|\bXXX\b|\bHACK\b", 0, None),
    ("commit", r"\b[0-9a-f]{40}\b", 0, None),
]
# the personal patterns, kept outside the repository: one regular expression per line
# (case-sensitive), '#' comments; 'allow: <text>' exempts an exact phrase, e.g. an author name in
# a citation of published work
PERSONAL = Path.home() / ".config" / "ml_lidar_lai" / "leak_patterns.txt"
TEXT_SUFFIXES = (".html", ".js", ".css", ".json", ".md", ".txt", ".cff", ".yml", ".yaml")


def _is_text(path: Path) -> bool:
    """A text file: one of TEXT_SUFFIXES, or a file without suffix (LICENSE, CNAME) that is UTF-8
    without NUL bytes."""
    if path.name.endswith(TEXT_SUFFIXES):
        return True
    if path.suffix:
        return False
    raw = path.read_bytes()
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return b"\0" not in raw


def personal_patterns(path: Path = PERSONAL) -> tuple[list[str], list[str]]:
    """(patterns, allowed phrases) of the personal pattern file; ([], []) without it."""
    if not path.is_file():
        return [], []
    pats, allow = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("allow:"):
            allow.append(line[len("allow:"):].strip())
        else:
            pats.append(line)
    return pats, allow


def scan_leaks(root: Path, skip: tuple[str, ...] = ("js/lib/",), personal: Path | None = PERSONAL,
               extra: tuple[str, ...] = ()) -> list[str]:
    """Hits of LEAKS and of the personal patterns (plus ``extra``) in the text files, and in
    the names of all files, under ``root``, as 'file:line: kind: context'. Files under ``skip``
    (vendored code, checked by hash) and .git are not read."""
    hits = []
    mine, allow = personal_patterns(personal) if personal else ([], [])
    pats = [(name, re.compile(p, fl), suf) for name, p, fl, suf in LEAKS]
    pats += [("personal", re.compile(p), None) for p in [*mine, *extra]]
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if rel.startswith(".git/") or rel == ".git" or not path.is_file():
            continue
        for name, rx, suf in pats:
            if name in ("path", "internal", "personal", "ai", "history") and rx.search(rel):
                hits.append(f"{rel}: {name}: file name")
        if any(rel.startswith(s) for s in skip) or not _is_text(path):
            continue
        text = path.read_text(encoding="utf-8")
        for a in allow:
            text = text.replace(a, " " * len(a))
        for name, rx, suf in pats:
            if suf and not rel.endswith(suf):
                continue
            for m in rx.finditer(text):
                line = text.count("\n", 0, m.start()) + 1
                a, b = max(0, m.start() - 40), min(len(text), m.end() + 40)
                hits.append(f"{rel}:{line}: {name}: …{text[a:b]!r}…")
    return hits


# --------------------------------------------------------------------------- #
# ids                                                                         #
# --------------------------------------------------------------------------- #
def _slug(text: str) -> str:
    t = text.lower().replace("pointnet++", "pointnet2")
    t = t.replace(", without return information", " without returns")
    t = t.replace(", trained on the full stand set", " full stand set")
    return re.sub(r"[^a-z0-9]+", "-", t).strip("-")


def id_map(catalog: dict) -> dict[str, str]:
    """Internal id -> public id for the models, series, training sets, groups and synthetic stands
    of a static catalog (ECOSENSE item ids, 'eco-LT11-2025-08-07', stay)."""
    from .registry import DATASETS
    from .sources.synthetic import COMPOSITION_TEXT

    out: dict[str, str] = {}
    for key, m in catalog["models"].items():
        out[key] = _slug(m.get("label") or key)
    for s in catalog["series"]:
        out[s["key"]] = "paper" if s.get("default") else _slug(s.get("short") or s["key"])
    datasets = {m.get("training_dataset") for m in catalog["models"].values()}
    for it in catalog["items"]:
        datasets |= set((it.get("meta") or {}).get("split_roles") or {})
        datasets |= set((it.get("meta") or {}).get("test_datasets") or [])
    for ds in sorted(d for d in datasets if d):
        if ds not in DATASETS:
            raise ExportError(f"unknown training set {ds!r}: add it to registry.DATASETS")
        out[ds] = _slug(DATASETS[ds][1].split(" (")[0])
    for g in catalog["groups"]:
        k = g["key"]
        if k.startswith("syn-") and k[4:] in out:
            out[k] = "syn-" + out[k[4:]]
    for it in catalog["items"]:
        if it["kind"] != "synthetic":
            continue
        m = it["meta"]
        out[it["id"]] = (f"syn-{_slug(COMPOSITION_TEXT[m['composition_key']])}-{m['spacing_m']}m-"
                         f"{m['height_m']}m-twig{round(100 * m['twig_density'])}-fol{m['foliation_pct']}"
                         + ("-major" if str(m.get("mesh_setting", "")).startswith("res16") else ""))
    new = list(out.values())
    dup = sorted({v for v in new if new.count(v) > 1})
    if dup:
        raise ExportError(f"public ids collide: {dup}; extend preview.id_map")
    return out


_PREFIXED = re.compile(r"^([a-z0-9_]+):(.+)$")


def rename(obj, ids: dict[str, str]):
    """``obj`` with every dict key and string equal to an internal id (or '<prefix>:<id>', as in
    'profile:exp21d') replaced by its public id."""
    def one(s: str) -> str:
        if s in ids:
            return ids[s]
        m = _PREFIXED.match(s)
        return f"{m.group(1)}:{ids[m.group(2)]}" if m and m.group(2) in ids else s
    if isinstance(obj, dict):
        return {one(k) if isinstance(k, str) else k: rename(v, ids) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rename(v, ids) for v in obj]
    if isinstance(obj, str):
        return one(obj)
    return obj


# --------------------------------------------------------------------------- #
# scrub                                                                       #
# --------------------------------------------------------------------------- #
ITEM_KEYS = ("id", "kind", "group", "label", "short_label", "subtitle", "tags", "search", "status",
             "size_bytes", "meta", "missing_models")
META_KEYS = {"ecosense": ("trap", "date", "canopy_group", "has_hdhp", "model_keys", "series_models"),
             "synthetic": ("split_roles", "model_keys", "series_models")}
FRAME_KEYS = ("units", "z_up", "crs", "description")
LICENSE_URLS = {"CC BY 4.0": "https://creativecommons.org/licenses/by/4.0/",
                "CC BY-NC 4.0": "https://creativecommons.org/licenses/by-nc/4.0/",
                "CC BY-SA 4.0": "https://creativecommons.org/licenses/by-sa/4.0/",
                "CC0 1.0": "https://creativecommons.org/publicdomain/zero/1.0/"}
LICENSE_NAMES = {"CC BY 4.0": "Creative Commons Attribution 4.0 International",
                 "CC BY-NC 4.0": "Creative Commons Attribution-NonCommercial 4.0 International",
                 "CC BY-SA 4.0": "Creative Commons Attribution-ShareAlike 4.0 International",
                 "CC0 1.0": "Creative Commons CC0 1.0 Universal"}


def _drop_keys(obj, keys: set[str]):
    if isinstance(obj, dict):
        return {k: _drop_keys(v, keys) for k, v in obj.items() if k not in keys}
    if isinstance(obj, list):
        return [_drop_keys(v, keys) for v in obj]
    return obj


def _scrub_manifest(m: dict, spec: PreviewSpec) -> dict:
    """The manifest without what the public site does not need (see the module docstring)."""
    m = _drop_keys(m, {"provenance", "source", "created"})
    frame = m.get("frame")
    if isinstance(frame, dict):
        # a frame shifted to a reference position (synthetic stands carry origin_world None)
        shifted = frame.get("origin_world") is not None
        m["frame"] = {k: v for k, v in frame.items() if k in FRAME_KEYS}
        if shifted:
            m["frame"]["crs"] = "local"         # truthy: the viewer labels the axes E, N, H
    for layer in m.get("layers", []):
        if "counterpart" in layer:
            layer["counterpart"] = None
        if isinstance(layer.get("stats"), dict):
            layer["stats"].pop("description", None)
    values = m.get("values")
    if isinstance(values, dict):
        values.pop("date_info", None)
        if isinstance(values.get("cylinder"), dict):
            values["cylinder"].pop("note", None)
            values["cylinder"].pop("n_footprints", None)
        if isinstance(values.get("references"), list):
            # a reference without a value on this date would only show an empty row
            values["references"] = [{k: v for k, v in r.items() if k != "main_text"}
                                    for r in values["references"]
                                    if isinstance(r, dict) and r.get("value") is not None]
    pts = m.get("points")
    if isinstance(pts, dict):
        pts.pop("seed", None)                   # derived from the internal item id
        for a in pts.get("attributes", []):
            a.pop("description", None)          # not shown; names internal file fields
    for g in m.get("extra_grids") or []:
        g.pop("description", None)
    for mk in m.get("markers") or []:
        mk.pop("fid", None)
    if isinstance(m.get("info"), list):
        m["info"] = [r for r in m["info"] if not (isinstance(r, list) and r and r[0] in spec.drop_info_rows)]
    return m


_SYN_POINTS = re.compile(r"(\d+(?:\.\d+)?) M points$")
_ECO_POINTS = re.compile(r"^([\d,]+) in the (\d+) prediction columns$")


def _capped_texts(m: dict) -> str | None:
    """Name the capped point count in the manifest's subtitle (synthetic stands) and "Points" info
    row (ECOSENSE); returns the new subtitle, or None if it is unchanged."""
    pts = m["points"]
    n, full = int(pts["count"]), int(pts.get("full_count", pts["count"]))
    if n >= full:
        return None
    sub, new_sub = m.get("subtitle"), None
    if isinstance(sub, str) and _SYN_POINTS.search(sub):
        new_sub = _SYN_POINTS.sub(f"{n / 1e6:.1f} of {full / 1e6:.1f} M points", sub)
        m["subtitle"] = new_sub
    for row in m.get("info") or []:
        if isinstance(row, list) and len(row) == 2 and row[0] == "Points" and isinstance(row[1], str):
            hit = _ECO_POINTS.match(row[1])
            if hit:
                row[1] = f"{n:,} of {full:,} in the {hit.group(2)} prediction columns (uniform subsample)"
    return new_sub


def _scrub_catalog(cat: dict) -> dict:
    items = []
    for it in cat["items"]:
        e = {k: it[k] for k in ITEM_KEYS if k in it}
        keep = META_KEYS.get(it["kind"], ())
        e["meta"] = {k: v for k, v in (it.get("meta") or {}).items() if k in keep}
        items.append(e)
    models = {}
    for k, m in cat["models"].items():
        m = {kk: v for kk, v in m.items() if kk != "kind"}     # 'ckpt', 'rf': not read
        if "counterpart" in m:
            m["counterpart"] = None
        models[k] = m
    # ECOSENSE group descriptions (all dates of the full data) are not shown
    groups = [{k: v for k, v in g.items() if not (k == "description" and g.get("kind") == "ecosense")}
              for g in cat["groups"]]
    return {"version": cat["version"], "mode": "static", "title": cat["title"],
            "groups": groups, "items": items, "series": cat["series"], "models": models}


# --------------------------------------------------------------------------- #
# points                                                                      #
# --------------------------------------------------------------------------- #
def _read_chunk(src_dir: Path, ch: dict, attrs: list[dict]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    raw = (src_dir / ch["file"]).read_bytes()
    n = ch["count"]
    pos = np.frombuffer(raw, dtype="<u2", count=3 * n, offset=ch["offsets"]["position"]).reshape(n, 3)
    vals = {a["name"]: np.frombuffer(raw, dtype=np.uint8, count=n * a["components"],
                                     offset=ch["offsets"][a["name"]]).reshape(n, a["components"])
            for a in attrs}
    return pos, vals


def _footprint_keep(m: dict, grids: dict[str, np.ndarray]) -> Callable[[np.ndarray], np.ndarray]:
    """Point filter: inside a prediction column of the item's mask (the cells the shader keeps,
    points.js uHClip 'cells')."""
    g = m["grid"]
    mask = grids[m["mask"]] if isinstance(m.get("mask"), str) else grids["mask"]
    mask = np.asarray(mask).reshape(g["ny"], g["nx"]) > 0.5
    lo = np.asarray(m["points"]["position"]["min"], dtype=np.float64)
    sc = np.asarray(m["points"]["position"]["scale"], dtype=np.float64)

    def keep(pos: np.ndarray) -> np.ndarray:
        xy = lo[:2] + pos[:, :2].astype(np.float64) * sc[:2]
        ix = np.floor((xy[:, 0] - g["x0"]) / g["cell"]).astype(np.int64)
        iy = np.floor((xy[:, 1] - g["y0"]) / g["cell"]).astype(np.int64)
        ok = (ix >= 0) & (iy >= 0) & (ix < g["nx"]) & (iy < g["ny"])
        out = np.zeros(len(pos), dtype=bool)
        out[ok] = mask[iy[ok], ix[ok]]
        return out
    return keep


def copy_item_preview(src_dir: Path, dst_dir: Path, max_points: int | None,
                      clip_to_columns: bool) -> dict:
    """Copy a ready item with at most ``max_points`` points (the first ones of the stored random
    order: a uniform subsample; None: all of them), with ``clip_to_columns`` only those in a
    prediction column; returns the new manifest (not yet scrubbed). ``full_count`` is the count
    before the cap (after the clip), only where the cap removed points."""
    m = fmt.read_manifest(src_dir)
    if m is None:
        raise ExportError(f"no ready item in {src_dir}")
    if not clip_to_columns:
        return fmt.copy_item(src_dir, dst_dir, max_points=max_points)
    dst_dir.mkdir(parents=True, exist_ok=False)
    pm, attrs = m["points"], m["points"]["attributes"]
    keep = _footprint_keep(m, fmt.read_grids(src_dir))
    kept_pos, kept_vals, n_in, n_kept = [], {a["name"]: [] for a in attrs}, 0, 0
    for ch in pm["chunks"]:
        pos, vals = _read_chunk(src_dir, ch, attrs)
        sel = np.flatnonzero(keep(pos))
        n_in += int(sel.size)
        take = sel if max_points is None else sel[:max(0, max_points - n_kept)]
        if take.size:
            kept_pos.append(pos[take])
            for a in attrs:
                kept_vals[a["name"]].append(vals[a["name"]][take])
            n_kept += int(take.size)
    pos = np.concatenate(kept_pos) if kept_pos else np.zeros((0, 3), dtype="<u2")
    chunks = []
    per = fmt.POINTS_PER_CHUNK
    for ci, start in enumerate(range(0, max(n_kept, 1), per)):
        stop = min(n_kept, start + per)
        if stop <= start:
            break
        buf, offsets = bytearray(), {"position": 0}
        buf += np.ascontiguousarray(pos[start:stop]).astype("<u2").tobytes()
        for a in attrs:
            buf += b"\0" * (fmt._align4(len(buf)) - len(buf))
            offsets[a["name"]] = len(buf)
            v = np.concatenate(kept_vals[a["name"]])[start:stop]
            buf += np.ascontiguousarray(v).astype(np.uint8).tobytes()
        buf += b"\0" * (fmt._align4(len(buf)) - len(buf))
        name = f"points_{ci:03d}.bin"
        (dst_dir / name).write_bytes(bytes(buf))
        chunks.append({"file": name, "count": stop - start, "bytes": len(buf), "offsets": offsets})
    shutil.copyfile(src_dir / m["grids"]["file"], dst_dir / m["grids"]["file"])
    new = dict(m)
    new["points"] = dict(pm, count=n_kept, chunks=chunks)
    if n_kept < n_in:
        new["points"]["full_count"] = n_in
    else:
        new["points"].pop("full_count", None)
    files = [c["file"] for c in chunks] + [m["grids"]["file"]]
    new["size_bytes"] = int(sum((dst_dir / f).stat().st_size for f in files))
    return new


# --------------------------------------------------------------------------- #
# web                                                                         #
# --------------------------------------------------------------------------- #
def _check_vendor(lib: Path) -> None:
    """The vendored libraries match the hashes of their VENDOR.json."""
    for vj in lib.rglob("VENDOR.json"):
        spec = json.loads(vj.read_text())
        for rel, f in spec["files"].items():
            got = hashlib.sha256((vj.parent / rel).read_bytes()).hexdigest()
            if got != f["sha256"]:
                raise ExportError(f"{vj.parent / rel}: sha256 {got} differs from VENDOR.json")


def _copy_web(web_dir: Path, overlay: Path, out: Path) -> list[str]:
    """web/ without comments, with the overlay's files in place of their namesakes."""
    written = []
    _check_vendor(web_dir / "js" / "lib")
    files = {p.relative_to(web_dir).as_posix(): p for p in web_dir.rglob("*") if p.is_file()}
    if overlay.is_dir():
        for p in overlay.rglob("*"):
            if p.is_file():
                rel = p.relative_to(overlay).as_posix()
                if rel not in files:
                    raise ExportError(f"overlay {p} replaces no file of web/")
                files[rel] = p
    for rel, src in sorted(files.items()):
        name = src.name
        if name.startswith(".") or name.endswith(("~", ".swp", ".tmp", ".orig")) or "__pycache__" in rel \
                or rel == "catalog.json" or rel.startswith("cache/"):
            continue
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if rel.startswith("js/lib/") or not name.endswith((".js", ".css", ".html")):
            shutil.copyfile(src, dst)
        else:
            text = src.read_text(encoding="utf-8")
            stripped = textclean.strip_file(name, text)
            if name.endswith(".js") and textclean.js_tokens(text) != textclean.js_tokens(stripped):
                raise ExportError(f"{rel}: removing the comments changed the code")
            dst.write_text(stripped, encoding="utf-8")
        written.append(rel)
    return written


def _exclude_record(out: Path) -> bool:
    """Keep the export record out of the repository: add it to .git/info/exclude (local, never
    committed). False when ``out`` has no .git yet."""
    if not (out / ".git").is_dir():
        return False
    ex = out / ".git" / "info" / "exclude"
    ex.parent.mkdir(parents=True, exist_ok=True)
    lines = ex.read_text(encoding="utf-8").splitlines() if ex.is_file() else []
    if f"/{RECORD}" not in lines:
        ex.write_text("\n".join([*lines, f"/{RECORD}"]) + "\n", encoding="utf-8")
    return True


# --------------------------------------------------------------------------- #
# build                                                                       #
# --------------------------------------------------------------------------- #
@dataclass
class PreviewResult:
    out_dir: Path
    items: list[dict]                   # {id, public_id, points, full_points, bytes}
    total_bytes: int
    largest: tuple[str, int]
    warnings: list[str] = field(default_factory=list)


def select(catalog: Catalog, spec: PreviewSpec = PREVIEW) -> tuple[list[str], list[str]]:
    """(item ids of the preview, warnings): the test stands of the spec's synthetic test sets and
    every reference position on the spec's dates, in catalog order."""
    from .registry import DATASETS

    unknown = [ds for ds in spec.synthetic_test_sets if ds not in DATASETS]
    if unknown:
        raise ExportError(f"PreviewSpec.synthetic_test_sets: unknown stand set(s) {unknown} "
                          "(registry.DATASETS)")
    entries = catalog.entries()
    sets = set(spec.synthetic_test_sets)
    syn = [e["id"] for e in entries if e["kind"] == "synthetic"
           and sets & set((e.get("meta") or {}).get("test_datasets") or ())]
    if sets and not syn:
        raise ExportError(f"no synthetic test stand of {sorted(sets)} in the catalog")
    eco = [e for e in entries if e["kind"] == "ecosense"]
    positions = sorted({e["meta"]["trap"] for e in eco})
    dates = (sorted({e["meta"]["date"] for e in eco}) if spec.ecosense_dates is None
             else spec.ecosense_dates)
    chosen = [e["id"] for e in eco if e["meta"]["date"] in dates]
    warnings = []
    for d in dates:
        have = {e["meta"]["trap"] for e in eco if e["meta"]["date"] == d}
        if not have:
            raise ExportError(f"no ECOSENSE data on {d}")
        if have != set(positions):
            warnings.append(f"{d}: no data at {', '.join(sorted(set(positions) - have))}")
    if spec.default_item not in chosen + syn:
        raise ExportError(f"default_item {spec.default_item!r} is not in the preview")
    return syn + chosen, warnings


def _model_mismatches(catalog: Catalog, ids: list[str]) -> list[str]:
    """'<id>: …' for the items whose catalog entry (meta.model_keys) lists other trained models
    than the layers of their prepared manifest. A source whose model outputs are incomplete lists
    none (e.g. ECOSENSE profiles without done.json while they are recomputed), and the catalog
    would publish data sets that name no model."""
    from .registry import LEARNED

    learned = {m.key for m in LEARNED}
    out = []
    for iid in ids:
        meta = (catalog.entry(iid) or {}).get("meta") or {}
        listed = set(meta.get("model_keys") or ())
        cached = catalog.cache.get(iid)
        held = {k for k in (cached.layer_ids if cached is not None else ()) if k in learned}
        if listed != held:
            out.append(f"{iid}: " + "; ".join(
                f"{len(s)} model(s) {what}" for s, what in ((held - listed, "prepared, not listed"),
                                                           (listed - held, "listed, not prepared"))
                if s))
    return out


def prepare_missing(catalog: Catalog, ids: list[str], log: Callable[[str], None] = print) -> list[str]:
    """Prepare the items of ``ids`` that are not ready; returns those that failed."""
    from .sources import source_for
    from .sources.base import no_progress

    todo = [i for i in ids if not catalog.is_ready(i)]
    failed = []
    for k, iid in enumerate(todo):
        t0 = time.perf_counter()
        try:
            source_for(iid, catalog.sources).prepare(iid, catalog.cache.root, no_progress)
            log(f"  prepared {k + 1}/{len(todo)} {iid} ({time.perf_counter() - t0:.1f} s)")
        except Exception as exc:  # noqa: BLE001 - reported, the others go on
            failed.append(f"{iid}: {type(exc).__name__}: {exc}")
            log(f"  FAILED {iid}: {exc}")
    return failed


def build_preview(out_dir: str | Path, spec: PreviewSpec = PREVIEW, cache_root: str | Path = DEFAULT_CACHE,
                  *, prepare: bool = False, force: bool = False, web_dir: str | Path = WEB_DIR,
                  preview_dir: str | Path = PREVIEW_DIR, ids: list[str] | None = None,
                  data_out: str | Path | None = None,
                  log: Callable[[str], None] = print) -> PreviewResult:
    """Write the preview (see the module docstring); raises ExportError. ``ids`` overrides the
    selection (tests). With ``spec.data_base`` (the full version) the data sets go to
    ``data_out``/cache/items/ and the page to ``out_dir``; else both to ``out_dir``."""
    out, web_dir, preview_dir = Path(out_dir), Path(web_dir), Path(preview_dir)
    data = None
    if spec.data_base is not None:
        if not DATA_BASE_RE.fullmatch(spec.data_base):
            raise ExportError(f"PreviewSpec.data_base = {spec.data_base!r}: an https URL ending with '/'")
        if data_out is None:
            raise ExportError("PreviewSpec.data_base is set: give the data sets their own folder "
                              "(--data-out), apart from the page")
        data = Path(data_out)
        if _overlaps(out, data):
            raise ExportError(f"--data-out {data} overlaps --out {out}: two separate folders")
    elif data_out is not None:
        raise ExportError("--data-out needs PreviewSpec.data_base (where the viewer finds the data sets)")
    if spec.version not in ("preview", "full"):
        raise ExportError(f"PreviewSpec.version = {spec.version!r}: 'preview' or 'full'")
    if not (preview_dir / spec.repo_template).is_dir():
        raise ExportError(f"PreviewSpec.repo_template: no folder {preview_dir / spec.repo_template}")
    for name, doi in (("paper_doi", spec.paper_doi), ("data_doi", spec.data_doi)):
        if (doi is None and name == "paper_doi") or (doi is not None and doi != DOI_PENDING
                                                     and not DOI_RE.match(doi)):
            raise ExportError(f"PreviewSpec.{name} = {doi!r}: a DOI (10.<registrant>/<suffix>) or "
                              "DOI_PENDING" + (", or None" if name == "data_doi" else ""))
    catalog = Catalog(cache_root)
    warnings: list[str] = []
    if ids is None:
        ids, warnings = select(catalog, spec)
        est = estimate(catalog, spec)["total"]
        if est > spec.size_limit_bytes:     # fail before writing (checked exactly at the end)
            raise ExportError(f"the export would have about {est / 1e9:.2f} GB, over the limit of "
                              f"{spec.size_limit_bytes / 1e9:.2f} GB: fewer dates or points "
                              "(PreviewSpec in lai_viewer/preview.py)")
    missing = [i for i in ids if not catalog.is_ready(i)]
    if missing and prepare:
        log(f"preparing {len(missing)} data set(s) that are not ready …")
        failed = prepare_missing(catalog, missing, log)
        if failed:
            raise ExportError("preparation failed:\n  " + "\n  ".join(failed))
        catalog = Catalog(cache_root)
        missing = [i for i in ids if not catalog.is_ready(i)]
    if missing:
        raise ExportError(f"{len(missing)} data set(s) are not prepared (run with --prepare): "
                          + ", ".join(missing[:10]) + (" …" if len(missing) > 10 else ""))
    differ = _model_mismatches(catalog, ids)
    if differ:
        raise ExportError(f"{len(differ)} data set(s) whose catalog entry lists other models than "
                          "their prepared data hold (model outputs missing or being rewritten, or "
                          "the cache out of date: prepare --force):\n  " + "\n  ".join(differ[:10])
                          + ("\n  …" if len(differ) > 10 else ""))
    _check_out_dir(out, catalog.cache.root, web_dir, force)
    if data is not None:
        _check_out_dir(data, catalog.cache.root, web_dir, force)
    out.mkdir(parents=True, exist_ok=True)
    if force:
        _remove_previous(out)
    if data is not None:
        data.mkdir(parents=True, exist_ok=True)
        if force:
            _remove_previous(data)
    items_root = (data if data is not None else out) / "cache" / "items"

    cat = catalog.build("static", item_ids=ids, title=spec.title)
    idmap = id_map(cat)
    public = {i: idmap.get(i, i) for i in ids}

    web_files = _copy_web(web_dir, preview_dir / "web", out)
    items, sizes, subtitles, refs = [], {}, {}, []
    for iid in ids:
        entry = catalog.entry(iid) or {}
        kind = entry.get("kind")
        if kind not in spec.max_points:
            raise ExportError(f"no point cap for kind {kind!r} in PreviewSpec.max_points")
        cap = spec.max_points[kind]                     # None: every point
        if cap is not None and cap <= 0:
            raise ExportError(f"PreviewSpec.max_points[{kind!r}] = {cap}: a positive count or None")
        dst = items_root / public[iid]
        if dst.exists():
            shutil.rmtree(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        m = copy_item_preview(catalog.cache.item_dir(iid), dst, cap, clip_to_columns=(kind == "ecosense"))
        m = rename(_scrub_manifest(m, spec), idmap)
        new_sub = _capped_texts(m)
        if new_sub:
            subtitles[public[iid]] = new_sub
        for r in (m.get("values") or {}).get("references") or []:
            if r.get("label") and r["label"] not in refs:
                refs.append(r["label"])
        (dst / fmt.MANIFEST).write_text(json.dumps(fmt._jsonable(m), ensure_ascii=False,
                                                   separators=(",", ":"), allow_nan=False), encoding="utf-8")
        sizes[public[iid]] = int(m["size_bytes"])
        pts = m["points"]
        items.append({"id": iid, "public_id": public[iid], "points": int(pts["count"]),
                      "full_points": int(pts.get("full_count", pts["count"])),
                      "bytes": sum(f.stat().st_size for f in dst.iterdir())})

    pub = rename(_scrub_catalog(cat), idmap)
    for e in pub["items"]:
        e["size_bytes"] = sizes.get(e["id"], e.get("size_bytes"))
        if e["id"] in subtitles:
            e["subtitle"] = subtitles[e["id"]]
    # About's data references: the HDHP-LAI series on the preview's dates is the paper's
    for g in pub["groups"]:
        if g.get("kind") == "ecosense" and isinstance(g.get("citations"), list):
            g["citations"] = [*g["citations"], {"role": "Field LAI (HDHP-LAI series to 2026)",
                                                "text": spec.paper_title, "doi": spec.paper_doi}]
    pub["default_item"] = idmap.get(spec.default_item, spec.default_item)
    pub["preview"] = {"max_points": dict(spec.max_points),
                      "ecosense_dates_total": len(_all_dates(catalog)),
                      "paper": {"title": spec.paper_title, "doi": spec.paper_doi},
                      "data_doi": spec.data_doi, "version": spec.version}
    if spec.privacy_note:
        pub["preview"]["privacy"] = spec.privacy_note
    if spec.data_base is not None:
        pub["data_base"] = spec.data_base           # the viewer loads cache/items/… from there
    (out / "catalog.json").write_text(json.dumps(pub, ensure_ascii=False, separators=(",", ":"),
                                                 allow_nan=False), encoding="utf-8")
    repo_files = []
    repo = preview_dir / spec.repo_template
    fill = _placeholders(catalog, ids, spec, refs)
    for p in sorted(repo.rglob("*")) if repo.is_dir() else []:
        if p.is_file():
            rel = p.relative_to(repo).as_posix()
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            if _is_text(p):
                text = p.read_text(encoding="utf-8")
                for k, v in fill.items():
                    text = text.replace("{{" + k + "}}", v)
                if "{{" in text:
                    raise ExportError(f"{p}: unknown placeholder {text[text.index('{{'):][:30]!r}")
                (out / rel).write_text(text, encoding="utf-8")
            else:
                shutil.copyfile(p, out / rel)
            repo_files.append(rel)
    (out / ".nojekyll").write_text("")
    written = sorted(set(web_files) | set(repo_files) | {"catalog.json", ".nojekyll"})
    item_ids = [public[i] for i in ids]
    (out / RECORD).write_text(json.dumps({"files": written, "items": [] if data else item_ids},
                                         indent=1), encoding="utf-8")
    if data is not None:                    # the data sets' own record, for the next --force
        (data / RECORD).write_text(json.dumps({"files": [], "items": item_ids}, indent=1),
                                   encoding="utf-8")
    if not _exclude_record(out):
        warnings.append(f"{out} has no .git yet: after git init, export again (--force), so that "
                        f"{RECORD} is excluded from the repository")

    # checks: leaks, sizes
    pending = [w for w, doi in (("the paper's DOI", spec.paper_doi), ("the data DOI", spec.data_doi))
               if doi == DOI_PENDING]
    if pending:
        warnings.append(f"{_and(pending)} {'are' if len(pending) > 1 else 'is'} still pending: the "
                        f"preview says '{DOI_PENDING_TEXT}' (PreviewSpec in lai_viewer/preview.py)")
    if not PERSONAL.is_file():
        warnings.append(f"no personal pattern file ({PERSONAL}): names of people and accounts "
                        "were not checked")
    hits = scan_leaks(out) + ([f"data: {h}" for h in scan_leaks(data)] if data is not None else [])
    if hits:
        raise ExportError(f"{len(hits)} leak(s) in the preview, nothing to publish:\n  "
                          + "\n  ".join(hits[:40]) + ("\n  …" if len(hits) > 40 else ""))
    def _files(root: Path) -> list[Path]:
        return [p for p in root.rglob("*") if p.is_file() and ".git" not in p.relative_to(root).parts]
    page = _files(out)
    files = page + (_files(data) if data is not None else [])
    total = sum(p.stat().st_size for p in files)
    largest = max(files, key=lambda p: p.stat().st_size)
    if data is not None and sum(p.stat().st_size for p in page) > GITHUB_SITE_LIMIT:
        raise ExportError(f"the page in {out} has over {GITHUB_SITE_LIMIT / 1e9:.0f} GB (GitHub Pages)")
    if total > spec.size_limit_bytes:
        raise ExportError(f"the export has {total / 1e9:.2f} GB, over the limit of "
                          f"{spec.size_limit_bytes / 1e9:.2f} GB: fewer dates or points")
    if largest.stat().st_size > spec.file_limit_bytes:
        raise ExportError(f"{largest} has {largest.stat().st_size / 1e6:.0f} MB, over "
                          f"{spec.file_limit_bytes / 1e6:.0f} MB")
    root_of = (lambda p: data if data is not None and p.is_relative_to(data) else out)
    return PreviewResult(out_dir=out, items=items, total_bytes=total,
                         largest=(largest.relative_to(root_of(largest)).as_posix(), largest.stat().st_size),
                         warnings=warnings)


def _cap_text(n: int) -> str:
    return f"{n // 1_000_000} million" if n >= 1_000_000 and n % 1_000_000 == 0 else f"{n:,}"


def _all_dates(catalog: Catalog) -> set[str]:
    """The LiDAR acquisition dates of all ECOSENSE data sets of the catalog (not only the preview's)."""
    return {e["meta"]["date"] for e in catalog.entries() if e["kind"] == "ecosense"}


def _and(words: list[str]) -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def _doi_ref(doi: str, markdown: bool) -> str:
    """A DOI as its doi.org URL (in Markdown an autolink), or DOI_PENDING_TEXT while it is pending."""
    if doi == DOI_PENDING:
        return DOI_PENDING_TEXT
    url = f"https://doi.org/{doi}"
    return f"<{url}>" if markdown else url


def _cite_texts(spec: PreviewSpec) -> tuple[str, str]:
    """The README's request to cite (Markdown) and LICENSE-DATA's attribution (plain text, wrapped):
    the paper, the data (unless ``data_doi`` is None) and the data sources."""
    def ask(markdown: bool) -> str:
        title = f"*{spec.paper_title}*" if markdown else spec.paper_title
        data = f", the data ({_doi_ref(spec.data_doi, markdown)})" if spec.data_doi else ""
        return f"the paper, {title} ({_doi_ref(spec.paper_doi, markdown)}){data}, and the data sources"
    readme = f"When you use the viewer or its data, please cite {ask(True)} below."
    license_text = textwrap.fill(f"Attribution: cite {ask(False)} listed in README.md.", width=96,
                                 break_long_words=False, break_on_hyphens=False)
    return readme, license_text


def _placeholders(catalog: Catalog, ids: list[str], spec: PreviewSpec,
                  references: list[str] | None = None) -> dict[str, str]:
    """Values of the {{…}} placeholders of the repository's text files (README.md, LICENSE-DATA);
    ``references``: labels of the field references with a value on the preview's dates."""
    entries = [catalog.entry(i) for i in ids]
    eco = [e for e in entries if e["kind"] == "ecosense"]
    dates = sorted({e["meta"]["date"] for e in eco})
    caps = spec.max_points
    if all(v is None for v in caps.values()):
        cap = ("every point of each data set (ECOSENSE: every point in the prediction columns around "
               "the reference position)")
    elif any(v is None for v in caps.values()):
        raise ExportError("PreviewSpec.max_points: either every kind capped or none")
    elif len(set(caps.values())) == 1:
        cap = f"at most {_cap_text(next(iter(caps.values())))} points per data set, uniform subsamples"
    else:
        cap = (f"at most {_cap_text(caps['synthetic'])} points per synthetic stand and "
               f"{_cap_text(caps['ecosense'])} per ECOSENSE data set, uniform subsamples (ECOSENSE: "
               "of the points in the prediction columns around the reference position)")
    cite, attribution = _cite_texts(spec)
    refs = list(references or [])
    ref_text = (f"the field reference {refs[0]}" if len(refs) == 1 else
                f"the field references {_and(refs)}" if refs else "no field reference")
    lic = spec.data_license
    if spec.ecosense_points_license != spec.data_license:
        lic = (f"{spec.data_license}; the ECOSENSE point clouds (`cache/items/eco-*/points_*.bin`): "
               f"{spec.ecosense_points_license}")
    exception = ""
    if spec.ecosense_points_license != spec.data_license:
        url = LICENSE_URLS.get(spec.ecosense_points_license, "")
        exception = (f"\nThe ECOSENSE point clouds (cache/items/eco-*/points_*.bin) are licensed under "
                     f"{spec.ecosense_points_license}" + (f": {url}" if url else "") + ".\n")
    return {"N_STANDS": str(sum(e["kind"] == "synthetic" for e in entries)),
            "N_POSITIONS": str(len({e["meta"]["trap"] for e in eco})),
            "N_DATES": str(len(dates)),
            "N_DATES_TOTAL": str(len(_all_dates(catalog))),
            "DATES": _and(dates) if dates else "",
            "POINT_CAP": cap,
            "REFERENCES": ref_text,
            "PAPER_TITLE": spec.paper_title,
            "PAPER_DOI": _doi_ref(spec.paper_doi, markdown=True),
            "CITATION": cite,
            "ATTRIBUTION": attribution,
            "DATA_LICENSE": lic,
            "DATA_LICENSE_NAME": (f"{LICENSE_NAMES[spec.data_license]} license ({spec.data_license})"
                                  if spec.data_license in LICENSE_NAMES else f"{spec.data_license} license"),
            "DATA_LICENSE_URL": LICENSE_URLS.get(spec.data_license, ""),
            "DATA_LICENSE_EXCEPTION": exception,
            "DATA_BASE": spec.data_base or "",
            "PRIVACY": spec.privacy_note or ""}


def estimate(catalog: Catalog, spec: PreviewSpec = PREVIEW) -> dict:
    """Expected size of the preview from the catalog (bytes per point as stored)."""
    ids, warnings = select(catalog, spec)
    per_kind: dict[str, list[float]] = {}
    for iid in ids:
        e = catalog.entry(iid)
        kind = e["kind"]
        n = (e["meta"].get("n_points") if kind == "synthetic" else None) or \
            max(0.0, (e.get("est_bytes", 0) - 300_000) / 14)
        bpp = 13 if kind == "synthetic" else 14
        cap = spec.max_points[kind]
        per_kind.setdefault(kind, []).append((n if cap is None else min(n, cap)) * bpp + 300_000)
    return {"items": {k: len(v) for k, v in per_kind.items()},
            "bytes": {k: sum(v) for k, v in per_kind.items()},
            "total": sum(sum(v) for v in per_kind.values()), "warnings": warnings}
