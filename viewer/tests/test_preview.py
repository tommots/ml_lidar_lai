"""Tests of the public preview export (lai_viewer/preview.py) and of the comment removal it uses
(lai_viewer/textclean.py).

The build test reads two prepared data sets of the viewer's cache (read only) and writes a small
preview into a fresh directory under $LAI_VIEWER_TEST_DIR (default: a new temp dir). Run from
``viewer``:
    $PY tests/test_preview.py                   one PASS/FAIL line per test, exit code
    $PY -m pytest -q tests/test_preview.py      the same tests under pytest

Checks
  textclean   comments go, code stays: regex vs division, strings and template literals with
              comment-like text, comments inside ${...}, GLSL comments in /* glsl */ templates,
              a block comment that spans lines stays a line break (ASI), comment-only lines go,
              idempotent; CSS strings; HTML comments, inline scripts, the import map untouched
  web         every web/ JavaScript file keeps its tokens without its comments
  select      the synthetic stands are the 7 test stands of the training set (the paper's held-out
              stands; none of the full stand set's), the ECOSENSE data sets every reference
              position on the preview's dates; an unknown stand set, or one without stands, fails;
              no stand set selects no synthetic stand
  full        FULL selects the same 7 stands and every ECOSENSE data set (24 positions x 38 dates);
              an uncapped copy keeps every point in the prediction columns (the count a capped copy
              names as full_count), in chunks of 1 million; synthetic stands keep every point
  full split  the full version's page (catalog data_base, version 'full', privacy note, its own
              README and LICENSE-DATA) and its data sets in separate folders with their own export
              records; no --data-out, an overlapping one, or one without data_base fails; --force
              removes what the previous export wrote
  model guard a data set whose catalog entry lists other models than its prepared manifest holds
              (a source whose model outputs are being rewritten lists none) is named, so the export
              refuses it
  build       a preview of one synthetic stand and one ECOSENSE data set: leak scan clean; the
              catalog is static, scrubbed (item and meta keys), names the preview's point cap and
              start item, and holds no experiment id; manifests without provenance, sources,
              date notes or the Position row, their layers' arrays all in grids.bin; points
              capped (ECOSENSE: all inside a prediction column, the cap or all of them); web files
              without comments, the overlays in place, three.js as vendored; the catalog's preview
              keys (point caps, number of all ECOSENSE dates, paper, data DOI);
              no unread internal fields (seed, main_text, n_footprints, fid, attribute and extra-grid
              descriptions, model kind, ECOSENSE group descriptions); no reference without a value;
              the ECOSENSE frame is 'local' with its description; capped counts in the subtitle and
              the Points row; no server-only sentences in the JavaScript; README and LICENSE-DATA
              placeholders filled (paper title and DOI), the MIT LICENSE; a second export (--force)
              keeps files it did not write (.git, CNAME) and excludes the export record from git
  leaks       the scan finds a path, a name, an AI mention, an experiment id, a key, and a TODO in
              a file without suffix
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
import time
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np

VIEWER = Path(__file__).resolve().parents[1]
if str(VIEWER) not in sys.path:
    sys.path.insert(0, str(VIEWER))

from lai_viewer import fmt, textclean as tc  # noqa: E402
from lai_viewer.catalog import Catalog  # noqa: E402
from lai_viewer.config import DEFAULT_CACHE, WEB_DIR  # noqa: E402
from lai_viewer.export import ExportError  # noqa: E402
from lai_viewer.preview import (DATA_BASE_RE, DOI_PENDING, DOI_PENDING_TEXT, FULL, PREVIEW,  # noqa: E402
                                _cite_texts,
                                _doi_ref, _model_mismatches, _placeholders, build_preview,
                                copy_item_preview, estimate, scan_leaks, select)
from lai_viewer.registry import DATASETS  # noqa: E402

BASE = Path(os.environ.get("LAI_VIEWER_TEST_DIR") or tempfile.mkdtemp(prefix="lai_viewer_preview_"))
OUT = BASE / "preview"
# a test stand of the training set with major simplification and more points than the cap
SYN = "syn-v2-stand_4trees_deciduous_dist4m_height20m_dens050_res16_foliage060"
ECO = "eco-LT11-2025-08-07"


def test_textclean_js() -> None:
    src = ("const a = b / c; // divide\n"
           "  // alone\n"
           "const r = /\\/\\/[a/]/g; /* inline */ const d = e / f;\n"
           "const s = 'x // not a comment', t = \"/* nor this */\";\n"
           "const u = `a ${b /* gone */ + `n${d}`} e // stays in the text`;\n"
           "x\n/* spans\n lines */y\n"
           "const g = /* glsl */`\nuniform float a; // shader note\n  // alone in glsl\nvoid main() {}\n`;\n"
           "if (a) return /re/.test(s);\n")
    out = tc.strip_js(src)
    assert "divide" not in out and "alone" not in out and "inline" not in out and "gone" not in out
    assert "shader note" not in out and "alone in glsl" not in out and "/* glsl */" not in out
    assert "'x // not a comment'" in out and '"/* nor this */"' in out and "// stays in the text" in out
    assert "/\\/\\/[a/]/g" in out and "/re/.test" in out
    assert "x\n" in out and "\ny" in out                       # the line break of the block comment
    assert tc.js_tokens(src) == tc.js_tokens(out)
    assert tc.strip_js(out) == out                              # idempotent
    assert "\n\n" not in out                                    # comment-only lines dropped


def test_textclean_css_html() -> None:
    css = "a { content: '/* keep */'; } /* drop */\n/* alone */\nb { color: red; }\n"
    out = tc.strip_css(css)
    assert "'/* keep */'" in out and "drop" not in out and "alone" not in out and "b { color: red; }" in out
    html = ('<!-- drop -->\n<script>\n  // drop too\n  var a = 1;\n</script>\n'
            '<script type="importmap">{"imports": {"x": "//keep"}}</script>\n<p>text</p>\n')
    out = tc.strip_html(html)
    assert "drop" not in out and "var a = 1;" in out and '"//keep"' in out and "<p>text</p>" in out


def test_web_tokens() -> None:
    files = [p for p in WEB_DIR.rglob("*.js") if "lib" not in p.relative_to(WEB_DIR).parts]
    assert len(files) >= 20
    for p in files:
        s = p.read_text(encoding="utf-8")
        out = tc.strip_js(s)
        assert tc.js_tokens(s) == tc.js_tokens(out), p
        assert not [t for k, t, _ in tc._pieces(out) if k == "comment"], p


def test_select() -> None:
    cat = Catalog(DEFAULT_CACHE)
    ents = {e["id"]: e for e in cat.entries()}
    test_sets = lambda i: ents[i]["meta"].get("test_datasets") or []
    stands = [i for i, e in ents.items() if e["kind"] == "synthetic"]
    eco = [i for i, e in ents.items() if e["kind"] == "ecosense" and e["meta"]["date"] in PREVIEW.ecosense_dates]
    ids, _ = select(cat, PREVIEW)
    syn = [i for i in ids if ents[i]["kind"] == "synthetic"]
    assert PREVIEW.synthetic_test_sets == ("v2_foliage_max75",)
    assert len(syn) == 7 and all(test_sets(i) == ["v2_foliage_max75"] for i in syn), syn
    assert syn == [i for i in stands if "v2_foliage_max75" in test_sets(i)] and SYN in syn
    assert any("v2_all_stands" in test_sets(i) for i in stands)        # left out, not absent
    assert not [i for i in syn if "v2_all_stands" in test_sets(i)]
    assert ids == syn + eco and PREVIEW.default_item in eco and len(eco) == 24 * len(PREVIEW.ecosense_dates)
    ids, _ = select(cat, replace(PREVIEW, synthetic_test_sets=()))
    assert ids == eco
    # a stand set the registry knows but the catalog holds no stand of: registered for this check
    # only, as every registered set has test stands
    assert "no_stands" not in DATASETS
    DATASETS["no_stands"] = DATASETS["v2_foliage_max75"]
    try:
        for bad, msg in ((("no_such_set",), "synthetic_test_sets"), (("no_stands",), "no synthetic test stand")):
            try:
                select(cat, replace(PREVIEW, synthetic_test_sets=bad))
            except ExportError as e:
                assert msg in str(e), e
            else:
                raise AssertionError(f"accepted synthetic_test_sets={bad!r}")
    finally:
        DATASETS.pop("no_stands", None)


def test_full_spec() -> None:
    """FULL: the same 7 stands, every ECOSENSE data set, every point (ECOSENSE: every point in the
    prediction columns, the count a capped copy names as full_count)."""
    cat = Catalog(DEFAULT_CACHE)
    ents = {e["id"]: e for e in cat.entries()}
    assert FULL.ecosense_dates is None and set(FULL.max_points.values()) == {None}
    ids, warnings = select(cat, FULL)
    syn = [i for i in select(cat, PREVIEW)[0] if ents[i]["kind"] == "synthetic"]
    eco = [i for i in ids if ents[i]["kind"] == "ecosense"]
    n_pos = len({ents[i]["meta"]["trap"] for i in eco})
    n_dates = len({ents[i]["meta"]["date"] for i in eco})
    assert ids[:len(syn)] == syn and len(syn) == 7 and not warnings, warnings
    assert eco == [i for i, e in ents.items() if e["kind"] == "ecosense"] and len(eco) == n_pos * n_dates
    assert (n_pos, n_dates) == (24, 38) and FULL.default_item in eco
    assert estimate(cat, FULL)["total"] > estimate(cat, PREVIEW)["total"]
    work = BASE / "full_copy"
    shutil.rmtree(work, ignore_errors=True)
    try:
        src = cat.cache.item_dir(ECO)
        full = copy_item_preview(src, work / "full", None, clip_to_columns=True)
        capped = copy_item_preview(src, work / "capped", 500_000, clip_to_columns=True)
        n = full["points"]["count"]
        assert "full_count" not in full["points"] and capped["points"]["full_count"] == n, (n, capped["points"])
        assert n <= fmt.read_manifest(src)["points"]["count"]               # clipped to the columns
        assert len(full["points"]["chunks"]) == -(-n // fmt.POINTS_PER_CHUNK)
        (work / "full" / fmt.MANIFEST).write_text(json.dumps(fmt._jsonable(full)), encoding="utf-8")
        assert len(fmt.read_points(work / "full")[0]) == n
        syn_full = copy_item_preview(cat.cache.item_dir(SYN), work / "syn", None, clip_to_columns=False)
        assert syn_full["points"]["count"] == fmt.read_manifest(cat.cache.item_dir(SYN))["points"]["count"]
        assert "every point" in _placeholders(cat, [SYN, ECO], FULL)["POINT_CAP"]
    finally:
        shutil.rmtree(work, ignore_errors=True)


def test_full_split() -> None:
    """The full version: the page (catalog with data_base, version 'full', privacy note; the
    full version's README and LICENSE-DATA) in one folder, the data sets in another, each with its
    own export record; a second export (--force) removes what the first wrote there."""
    assert FULL.version == "full" and FULL.repo_template == "repo_full"
    assert DATA_BASE_RE.fullmatch(FULL.data_base) and FULL.privacy_note
    page, data = BASE / "full_page", BASE / "full_data"
    for d in (page, data):
        shutil.rmtree(d, ignore_errors=True)
    for bad, msg in (({}, "--data-out"), ({"data_out": page / "data"}, "overlaps")):
        try:
            build_preview(page, FULL, DEFAULT_CACHE, ids=[SYN, ECO], log=lambda *_: None, **bad)
        except ExportError as e:
            assert msg in str(e), e
        else:
            raise AssertionError(f"accepted {bad}")
    try:
        build_preview(page, PREVIEW, DEFAULT_CACHE, ids=[SYN], data_out=data, log=lambda *_: None)
        raise AssertionError("accepted --data-out without data_base")
    except ExportError as e:
        assert "data_base" in str(e), e
    build_preview(page, FULL, DEFAULT_CACHE, ids=[SYN, ECO], data_out=data, log=lambda *_: None)
    c = json.loads((page / "catalog.json").read_text())
    pub = [i["id"] for i in c["items"]]
    assert c["data_base"] == FULL.data_base and c["preview"]["version"] == "full"
    assert c["preview"]["privacy"] == FULL.privacy_note and len(pub) == 2
    assert not (page / "cache").exists(), "the page must not hold the data sets"
    assert sorted(p.name for p in (data / "cache" / "items").iterdir()) == sorted(pub)
    for iid in pub:
        names = {p.name for p in (data / "cache" / "items" / iid).iterdir()}
        assert {"manifest.json", "grids.bin", "points_000.bin"} <= names, names
    readme, lic = (page / "README.md").read_text(), (page / "LICENSE-DATA").read_text()
    assert "## Where the data lie" in readme and FULL.data_base in readme and FULL.privacy_note in readme
    assert FULL.data_base in lic and "{{" not in readme + lic
    assert json.loads((page / ".lai_export.json").read_text())["items"] == []
    assert sorted(json.loads((data / ".lai_export.json").read_text())["items"]) == sorted(pub)
    assert not scan_leaks(page) and not scan_leaks(data)
    # a second export with one data set: the other one's folder goes, nothing else is touched
    (data / "note.txt").write_text("not ours")
    build_preview(page, FULL, DEFAULT_CACHE, ids=[SYN], data_out=data, force=True, log=lambda *_: None)
    assert len(list((data / "cache" / "items").iterdir())) == 1 and (data / "note.txt").exists()
    for d in (page, data):
        shutil.rmtree(d, ignore_errors=True)


def test_model_guard() -> None:
    from types import SimpleNamespace as NS
    entries = {"ok": {"meta": {"model_keys": ["exp21d", "exp21b"]}}, "none": {"meta": {"model_keys": []}},
               "stale": {"meta": {"model_keys": ["exp21d", "exp21b"]}}, "gone": {"meta": {"model_keys": ["exp21d"]}}}
    layers = {"ok": ("truth", "exp21d", "exp21b"), "none": ("exp21d", "exp21b"), "stale": ("exp21d",)}
    cat = NS(entry=entries.get,
             cache=NS(get=lambda i: NS(layer_ids=layers[i]) if i in layers else None))
    out = _model_mismatches(cat, ["ok", "none", "stale", "gone"])
    assert out == ["none: 2 model(s) prepared, not listed", "stale: 1 model(s) listed, not prepared",
                   "gone: 1 model(s) listed, not prepared"], out


def test_build() -> None:
    cat = Catalog(DEFAULT_CACHE)
    for iid in (SYN, ECO):
        assert cat.is_ready(iid), f"{iid} is not prepared: python -m lai_viewer prepare {iid}"
    if OUT.exists():
        shutil.rmtree(OUT)
    res = build_preview(OUT, PREVIEW, DEFAULT_CACHE, ids=[SYN, ECO], log=lambda *_: None)
    assert not scan_leaks(OUT)

    c = json.loads((OUT / "catalog.json").read_text())
    assert c["mode"] == "static" and "can_prepare" not in c
    pv = c["preview"]
    assert pv["max_points"] == PREVIEW.max_points and c["default_item"] == ECO
    assert pv["ecosense_dates_total"] == len({e["meta"]["date"] for e in cat.entries() if e["kind"] == "ecosense"})
    assert pv["ecosense_dates_total"] >= 38
    assert pv["paper"] == {"title": PREVIEW.paper_title, "doi": PREVIEW.paper_doi}
    assert pv["data_doi"] == PREVIEW.data_doi
    assert "references" not in pv                                   # the Help names no field reference
    assert all("kind" not in m for m in c["models"].values())
    assert all("description" not in g for g in c["groups"] if g.get("kind") == "ecosense")
    assert all(any(x.get("doi") == PREVIEW.paper_doi and "HDHP-LAI" in x.get("role", "") for x in g["citations"])
               for g in c["groups"] if g.get("kind") == "ecosense")
    raw = json.dumps(c)
    assert "exp2" not in raw and "v2" not in raw and "counterpart\": \"exp" not in raw
    syn_id = next(it["id"] for it in c["items"] if it["kind"] == "synthetic")
    assert syn_id == "syn-beech-oak-birch-maple-4m-20m-twig50-fol60-major"
    assert [g["key"] for g in c["groups"] if g["kind"] == "synthetic"] == ["syn-training-set"]
    for it in c["items"]:
        assert set(it) <= {"id", "kind", "group", "label", "short_label", "subtitle", "tags", "search",
                           "status", "size_bytes", "meta", "missing_models"}
    assert [s["key"] for s in c["series"]] == ["paper"]

    for iid in (syn_id, ECO):
        d = OUT / "cache" / "items" / iid
        m = json.loads((d / "manifest.json").read_text())
        text = json.dumps(m)
        for bad in ("provenance", "\"source\"", "date_info", "origin_world", "runs/", "data/", "exp2",
                    "\"seed\"", "main_text", "n_footprints", "\"fid\"", "LAS ", "growpy stand"):
            assert bad not in text, (iid, bad)
        assert all("description" not in a for a in m["points"]["attributes"])
        assert all("description" not in g for g in m.get("extra_grids") or [])
        assert all(r.get("value") is not None for r in (m.get("values") or {}).get("references") or [])
        assert all(r[0] != "Position" for r in m["info"])
        arrays = set(m["grids"]["arrays"])
        for la in m["layers"]:
            for k in ("profile", "total", "profile_raw"):
                assert not la.get(k) or la[k] in arrays, (iid, la["id"], k)
        cap = PREVIEW.max_points[m["kind"]]
        pts = m["points"]
        assert pts["count"] <= cap and pts["count"] == min(cap, pts.get("full_count", pts["count"]))
        if m["kind"] == "synthetic" and pts["count"] < pts.get("full_count", pts["count"]):
            want = f"{pts['count'] / 1e6:.1f} of {pts['full_count'] / 1e6:.1f} M points"
            assert m["subtitle"].endswith(want), m["subtitle"]
            assert next(it for it in c["items"] if it["id"] == iid)["subtitle"] == m["subtitle"]
        if m["kind"] == "synthetic":
            assert not m["frame"].get("crs"), m["frame"]          # x, y, z axes, not E, N
        if m["kind"] == "ecosense":
            assert m["frame"]["crs"] == "local" and "reference position" in m["frame"]["description"]
            ch = pts["chunks"][0]
            raw_b = (d / ch["file"]).read_bytes()
            q = np.frombuffer(raw_b, dtype="<u2", count=3 * ch["count"]).reshape(-1, 3)
            xy = np.asarray(pts["position"]["min"][:2]) + q[:, :2] * np.asarray(pts["position"]["scale"][:2])
            g = m["grid"]
            mask = fmt.read_grids(d)["mask"].reshape(g["ny"], g["nx"]) > 0.5
            ix = np.floor((xy[:, 0] - g["x0"]) / g["cell"]).astype(int)
            iy = np.floor((xy[:, 1] - g["y0"]) / g["cell"]).astype(int)
            assert ix.min() >= 0 and iy.min() >= 0 and ix.max() < g["nx"] and iy.max() < g["ny"]
            assert mask[iy, ix].all()
            row = re.match(r"^([\d,]+)(?: of ([\d,]+))? in the (\d+) prediction columns", dict(m["info"])["Points"])
            assert row, dict(m["info"])["Points"]
            assert int(row.group(1).replace(",", "")) == pts["count"]
            assert int((row.group(2) or row.group(1)).replace(",", "")) == pts.get("full_count", pts["count"])

    op = (OUT / "js" / "operator.js").read_text()
    assert "python" not in op and "lai_viewer" not in op
    for p in (OUT / "js").glob("*.js"):
        js = p.read_text()
        for bad in ("Rebuild this view", "Update under Models", "on click", "Ready ones open at once",
                    "choosing it loads it"):
            assert bad not in js, (p.name, bad)
    assert not re.search(r"\bexp\d", (OUT / "js" / "series_fallback.js").read_text())
    for p in (OUT / "js").glob("*.js"):
        assert not [t for k, t, _ in tc._pieces(p.read_text()) if k == "comment"], p
    vendor = json.loads((OUT / "js" / "lib" / "three" / "VENDOR.json").read_text())
    for rel in vendor["files"]:
        assert (OUT / "js" / "lib" / "three" / rel).read_bytes() == (WEB_DIR / "js" / "lib" / "three" / rel).read_bytes()
    readme = (OUT / "README.md").read_text()
    assert "{{" not in readme and "1 million points" in readme
    assert PREVIEW.paper_title in readme and f"({_doi_ref(PREVIEW.paper_doi, markdown=True)})" in readme
    if PREVIEW.data_doi:
        assert f"the data ({_doi_ref(PREVIEW.data_doi, markdown=True)})" in readme
    assert "About this repository" not in readme and "LICENSE-DATA" in readme
    assert "the field reference HDHP-LAI" in readme
    assert (OUT / "LICENSE").read_text().startswith("MIT License")
    data_lic = (OUT / "LICENSE-DATA").read_text()
    assert "{{" not in data_lic and PREVIEW.data_license in data_lic
    assert PREVIEW.paper_title in " ".join(data_lic.split())     # the attribution is wrapped
    assert f"({_doi_ref(PREVIEW.paper_doi, markdown=False)})" in " ".join(data_lic.split())
    for p in (OUT / "README.md", OUT / "LICENSE-DATA", OUT / "catalog.json", OUT / "index.html"):
        assert "10.XXXX" not in p.read_text(), p.name      # a placeholder, not a DOI
    assert (OUT / ".nojekyll").exists()
    assert res.total_bytes < PREVIEW.size_limit_bytes

    # a second export into the same folder (the repository's working copy) keeps foreign files
    (OUT / ".git").mkdir(exist_ok=True)
    (OUT / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (OUT / "CNAME").write_text("example.org\n")
    try:
        build_preview(OUT, PREVIEW, DEFAULT_CACHE, ids=[SYN, ECO], log=lambda *_: None)
        raise AssertionError("a non-empty folder without force was accepted")
    except ExportError:
        pass
    build_preview(OUT, PREVIEW, DEFAULT_CACHE, ids=[SYN, ECO], force=True, log=lambda *_: None)
    assert (OUT / ".git" / "HEAD").exists() and (OUT / "CNAME").exists()
    assert "/.lai_export.json" in (OUT / ".git" / "info" / "exclude").read_text().splitlines()


def test_doi_texts() -> None:
    """The paper and data DOIs in the README and LICENSE-DATA texts: pending ("DOI coming soon"),
    real (links), no data DOI (the data not cited); the export refuses anything else, such as the
    placeholder 10.XXXX/XXXXX."""
    one = lambda s: " ".join(s.split())     # LICENSE-DATA is wrapped
    readme, lic = _cite_texts(replace(PREVIEW, paper_doi=DOI_PENDING, data_doi=DOI_PENDING))
    tail = f"({DOI_PENDING_TEXT}), the data ({DOI_PENDING_TEXT}), and the data sources"
    assert f"*{PREVIEW.paper_title}* {tail} below." in readme, readme
    assert f"Attribution: cite the paper, {PREVIEW.paper_title} {tail} listed in README.md." == one(lic), lic
    readme, lic = _cite_texts(replace(PREVIEW, paper_doi="10.1234/abc.5", data_doi="10.5281/zenodo.1"))
    assert "(<https://doi.org/10.1234/abc.5>), the data (<https://doi.org/10.5281/zenodo.1>), and the" in readme
    assert "(https://doi.org/10.1234/abc.5), the data (https://doi.org/10.5281/zenodo.1), and the" in one(lic)
    readme, lic = _cite_texts(replace(PREVIEW, paper_doi="10.1234/abc.5", data_doi=None))
    assert readme.endswith("(<https://doi.org/10.1234/abc.5>), and the data sources below."), readme
    assert "the data (" not in readme and "the data (" not in lic
    for bad in (replace(PREVIEW, paper_doi="10.XXXX/XXXXX"), replace(PREVIEW, paper_doi=None),
                replace(PREVIEW, data_doi="doi:10.5281/zenodo.1")):
        try:
            build_preview(BASE / "bad-doi", bad, DEFAULT_CACHE, ids=[], log=lambda *_: None)
        except ExportError as e:
            assert "PreviewSpec." in str(e), e
        else:
            raise AssertionError(f"accepted paper_doi={bad.paper_doi!r}, data_doi={bad.data_doi!r}")
    assert not (BASE / "bad-doi").exists()


def test_leaks() -> None:
    d = BASE / "leaks"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    (d / "a.js").write_text("const p = '/mnt/x';\n")
    (d / "b.md").write_text("Written with Claude.\n")
    (d / "c.json").write_text('{"id": "exp21d"}\n')
    (d / "d.txt").write_text("api_key = 'abcdefghijkl'\n")
    (d / "e.html").write_text("<p>Jane Q. Example</p>\n")
    (d / "NOTES").write_text("TODO: check\n")                   # no suffix: read as text
    kinds = sorted({h.split(": ")[1] for h in scan_leaks(d, personal=None, extra=(r"Jane Q\. Example",))})
    assert kinds == ["ai", "internal", "path", "personal", "secret", "todo"], kinds


TESTS = [test_textclean_js, test_textclean_css_html, test_web_tokens, test_select, test_full_spec, test_full_split,
         test_model_guard, test_build,
         test_doi_texts, test_leaks]


def main() -> int:
    print(f"test dir: {BASE}")
    failed, t_all = [], time.perf_counter()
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
    print(f"{len(TESTS) - len(failed)} of {len(TESTS)} tests passed in {time.perf_counter() - t_all:.1f} s"
          + (f"; failed: {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
