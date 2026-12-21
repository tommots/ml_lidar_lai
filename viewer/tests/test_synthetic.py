"""Tests of the synthetic-stand source (``lai_viewer/sources/synthetic.py``).

Inputs: the project's ``data/`` (``data/<version>/``, through ``registry.DATASETS``) and ``runs/``
(read-only) and a scratch cache. Every held-out
stand is prepared in its own subprocess (as the server runs jobs); its wall time and peak RSS
(``os.wait4`` rusage) are recorded. The checks read the cache back with ``fmt.read_points`` /
``fmt.read_grids`` and compare it with independent reads of the splits, the LAS files, the
sample files, the voxel zarr stores and the stored eval bundles.

Run from ``viewer``:
    $PY tests/test_synthetic.py --cache DIR [--stands REGEX] [--reuse]
    $PY -m pytest tests/test_synthetic.py
        (cache: $LAI_VIEWER_TEST_CACHE, default <tmp>/lai_viewer_test_synthetic; ready items reused)

Checks (tolerances in brackets):
  catalog    18 items (the 7 test stands of the training set and the 11 of the full stand set)
             = union of the test splits; groups, keys and labels in order;
             models per stand; unique labels; list_items() in a fresh process < 0.5 s, second
             call < 0.01 s
  layers     truth first, then the shown models in registry order; mean_total vs the eval
             bundle (RF: mean CSV pred_total; neural: mean sum(pred); truth: mean CSV gt_total)
             [1e-5]; stored total raster mean vs mean_total [1e-5]; RF sum(profile) == total
             [1e-4]; profile / profile_raw == eval pred [exact]; eval gt == stored truth [exact];
             stats recomputed [1e-9 relative]
  alignment  every original sample: prediction_origin_world == (x0 + 2a, y0 + 2b) [1e-4];
             mask == the original samples; NaN outside the mask, finite inside
  points     count == LAS header; read_points round trip [half a quantisation step];
             attributes == LAS values in the stored order [exact]; value sets; LAS points of a
             footprint == the sample file's points of that footprint [exact]
  truth_1m   [y, x, z] == zarr [x, y, z] transposed, bottom 1 m zeroed [1e-6]; 2 x 2 x 2
             aggregation at the 2 m offset == truth on every mask cell [1e-4]
  series     every stand holds series exp21_23, the paper's models: the 7 test stands of the
             training set its 11 models trained on that set (exp21*, exp23*), the 11 test stands
             of the full stand set the 3 trained on it (exp22*); layer series / series_label /
             counterpart (null); meta.series_models; the model counts in the texts; notes in the
             paper's words (stand set, height shift, LAI cap, return information)
  texts      the paper's words: labels from the stand descriptors of the paper's
             stand inventory, no stand ids, no internal or non-paper words in the shown texts
             and the group descriptions
  provenance the inputs of the data layout: points, samples, voxels and stands index from
             data/<version>/<kind>/, splits from data/<version>/subsets/<subset>/splits.json
             (plus the z-shift subset's), no data/new_* or data/v2_* path (checked when the
             synthetic data root is the repository's data/, not under ML_LIDAR_LAI_DATA_ROOT)
  resources  per stand < 60 s wall time and < 8 GB peak RSS
"""
from __future__ import annotations

import argparse
import json
import os
import re
import resource
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np

VIEWER = Path(__file__).resolve().parents[1]
if str(VIEWER) not in sys.path:
    sys.path.insert(0, str(VIEWER))

from lai_viewer import config, fmt, registry  # noqa: E402
from lai_viewer.synthetic_meta import TREE_LAYOUT, parse_stand_name  # noqa: E402

DS_ORDER = ("v2_foliage_max75", "v2_all_stands")
# scan version of each dataset = its data version (data/v2: the 10 ns scans); a stand's points,
# voxels, samples and stands-index row are the version's
SCAN = {"v2_foliage_max75": "v2", "v2_all_stands": "v2"}
# the dataset (version, subset) of each key and of its z-shift training data
# (tests/test_data_layout.py checks them against the legacy name map)
SUBSET = {"v2_foliage_max75": ("v2", "foliage_max75"), "v2_all_stands": ("v2", "all_stands")}
ZSHIFT_SUBSET = {"v2_foliage_max75": ("v2", "foliage_max75_zshift"),
                 "v2_all_stands": ("v2", "all_stands_zshift")}
GROUPS = [
    ("syn-v2_foliage_max75", "Test stands of the training set"),
    ("syn-v2_all_stands", "Test stands of the full stand set"),
]
# the paper's composition names (Table tab:stand-inventory) and the stand label built from the
# paper's stand descriptors
COMPOSITION = {"2trees_beech": "2 beech", "2trees_maple": "2 maple",
               "4trees_beechmaple": "beech + 3 maple", "4trees_deciduous": "beech, oak, birch, maple",
               "5trees_beechmaple": "beech + 4 maple", "5trees_mixed": "fir, beech, birch, oak, maple",
               "6trees_all": "beech, oak, birch, maple, fir, pine"}


def expected_label(stand: str) -> str:
    p = parse_stand_name(stand)
    # the paper's composition (tab:stand-inventory)
    head = COMPOSITION[p["composition_key"]]
    return (f"{head} · spacing {p['spacing_m']} m · target height {p['height_m']} m · twig density "
            f"{round(100 * p['twig_density'])} % · foliation {p['foliation_pct']} %")


# words the paper does not use for these things (the shown texts of the paper's stands)
BAD_WORDS = re.compile(r"\bv2\b|re-scan|z-shift|column cap|footprint|(?-i:Helios\+\+)|colour|metres|"
                       r"centre|quantis|\bexp\d|F-MLP|PN\+\+|\bRF\b|Fus-|no-ret|gen 1|truth|"
                       r"held out|test split|train/val|stand_\d|mesh setting|res32|res16|"
                       r"\bseries\b|\btiers?\b|\bitems?\b|cache|manifest|prepar|\.csv",
                       re.IGNORECASE)
SPECIES = {1: "beech", 2: "oak", 3: "birch", 4: "maple", 5: "fir", 6: "Scots pine"}
SPECIES_COLORS = {1: "#1f77b4", 2: "#ff7f0e", 3: "#2ca02c", 4: "#d62728", 5: "#9467bd", 6: "#bcbd22"}
ORIG = re.compile(r"^(?P<stand>.+)__c(?P<i>\d{3})_(?P<j>\d{3})$")
LAS_NAME = "combined_points_classified_zmin1m.las"
# the paper's models trained on the training set (registry order), and on the full stand set
TRAINING_SET_MODELS = ["exp21d", "exp21b", "exp21", "exp21a", "exp21c", "exp21e", "exp21f", "exp21g",
                       "exp23d", "exp23b", "exp23"]
FULL_SET_MODELS = ["exp22d", "exp22b", "exp22"]
# model series (spec): display order and labels
SERIES_LABEL = {"exp21_23": "The paper's models"}
# the layer a stand opens with: the first of these models it holds, else its first neural model
DEFAULT_LAYERS = ("exp21d", "exp22d", "exp21", "exp22")
MAX_SECONDS, MAX_RSS_MB = 60.0, 8192.0
DEFAULT_CACHE = Path(os.environ.get("LAI_VIEWER_TEST_CACHE",
                                    Path(tempfile.gettempdir()) / "lai_viewer_test_synthetic"))


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------
class Report:
    """Collects (check, item, deviation, tolerance, ok) rows; prints failures at once."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, check: str, item: str, ok: bool, dev: float | None = None,
            tol: float | None = None, detail: str = "") -> bool:
        self.rows.append(dict(check=check, item=item, ok=bool(ok), dev=dev, tol=tol, detail=detail))
        if not ok:
            print(f"FAIL  {check} [{item}] dev={dev} tol={tol} {detail}", flush=True)
        return bool(ok)

    def dev(self, check: str, item: str, dev: float, tol: float, detail: str = "") -> bool:
        return self.add(check, item, bool(np.isfinite(dev) and dev <= tol), float(dev), tol, detail)

    @property
    def failed(self) -> list[dict]:
        return [r for r in self.rows if not r["ok"]]

    def summary(self) -> str:
        out, checks = [], {}
        for r in self.rows:
            checks.setdefault(r["check"], []).append(r)
        out.append(f"{'check':44s} {'pass':>9s} {'worst deviation':>17s} {'tolerance':>10s}  worst item")
        for name, rows in checks.items():
            n_ok = sum(r["ok"] for r in rows)
            devs = [r for r in rows if r["dev"] is not None]
            worst = max(devs, key=lambda r: r["dev"]) if devs else None
            wdev = f"{worst['dev']:.3g}" if worst else "-"
            tol = f"{worst['tol']:.3g}" if worst and worst["tol"] is not None else "-"
            item = short_id(worst["item"] if worst else rows[0]["item"])
            out.append(f"{'PASS' if n_ok == len(rows) else 'FAIL'} {name:39s} {n_ok:4d}/{len(rows):<4d} "
                       f"{wdev:>17s} {tol:>10s}  {item}")
        return "\n".join(out)


# ---------------------------------------------------------------------------
# independent readers
# ---------------------------------------------------------------------------
def data_ref(ds: str):
    """The dataset (``ml_lidar_lai.data.layout.DatasetRef``) of a training-dataset key."""
    return registry.DATASETS[ds][0]


def base_dir(ds: str, kind: str) -> Path:
    """A base folder (filtered_pc, voxels_1m, samples) of the dataset's version."""
    return data_ref(ds).kind_dir(kind)


def rel_data(*parts: str) -> str | None:
    """The repo-relative provenance string of data/<parts...> (None if the synthetic data root
    is not the repository's data/, e.g. under ML_LIDAR_LAI_DATA_ROOT)."""
    if config.SYNTHETIC_DATA != config.REPO / "data":
        return None
    return "/".join(("data",) + parts)


def short_id(item: str) -> str:
    """An item id without 'syn-v2-stand_' for the progress lines."""
    return item.replace("syn-v2-stand_", "", 1)


def item_id(scan: str, stand: str) -> str:
    return f"syn-{scan}-{stand}"


def zshift_text(ds: str) -> str:
    """The provenance 'training_data' of a z-shift model trained for the dataset key ``ds``."""
    z, b = ZSHIFT_SUBSET[ds], SUBSET[ds]
    if rel_data() is None:
        return f"{registry.ZSHIFT_DATA[ds].subset_dir} (the z-shift version of {data_ref(ds).subset_dir}, same test split)"
    return (f"{rel_data(z[0], 'subsets', z[1])} (the z-shift version of "
            f"{rel_data(b[0], 'subsets', b[1])}, same test split)")


def split_roles() -> dict[tuple[str, str], dict[str, str]]:
    """(scan version, stand) -> {dataset: split}."""
    roles: dict[tuple[str, str], dict[str, str]] = {}
    for ds in DS_ORDER:
        sp = json.loads(data_ref(ds).splits_file.read_text())["stands"]
        for split, ids in sp.items():
            for s in ids:
                roles.setdefault((SCAN[ds], s), {})[ds] = split
    return roles


def expected_models(test_ds: list[str]) -> list[str]:
    """Models whose test split holds the stand (registry order)."""
    return [m.key for m in registry.LEARNED if m.dataset in test_ds]


def series_of(key: str) -> str:
    """The spec's series of a model key: exp21*/exp22*/exp23* (the paper's models) -> exp21_23."""
    return {"exp21": "exp21_23", "exp22": "exp21_23", "exp23": "exp21_23"}[key[:5]]


def series_models(keys: list[str]) -> dict[str, list[str]]:
    """{series: keys} in display order, only series with models (meta.series_models)."""
    per: dict[str, list[str]] = {s: [] for s in SERIES_LABEL}
    for k in keys:
        per[series_of(k)].append(k)
    return {s: v for s, v in per.items() if v}


def read_las(stand: str, dataset: str) -> dict:
    import laspy
    path = base_dir(dataset, "filtered_pc") / stand / LAS_NAME
    parts: dict[str, list] = {k: [] for k in ("x", "y", "z", "class_material", "class_fid",
                                              "class_species", "return_number",
                                              "number_of_returns", "heliosAmplitude")}
    with laspy.open(str(path)) as f:
        n = int(f.header.point_count)
        for ch in f.chunk_iterator(2_000_000):
            for k in parts:
                parts[k].append(np.asarray(ch[k]))
    out = {k: np.concatenate(v) for k, v in parts.items()}
    out["xyz"] = np.column_stack([out.pop("x"), out.pop("y"), out.pop("z")]).astype(np.float64)
    out["n_header"] = n
    return out


def read_eval(model: registry.Model, stand: str) -> dict:
    import pandas as pd
    with np.load(model.eval_dir / "predictions_profile.npz", allow_pickle=False) as d:
        sid = d["sample_id"].astype(str)
        rows = [i for i, s in enumerate(sid) if (mt := ORIG.match(s)) and mt["stand"] == stand]
        pred, gt = d["pred"][rows], d["gt"][rows]
        n_stand = int(sum(s.startswith(stand + "__") for s in sid))
    tab = pd.read_csv(model.eval_dir / "predictions_total.csv")
    assert (tab["sample_id"].astype(str).to_numpy() == sid).all()
    cells = [ORIG.match(sid[i]) for i in rows]
    return {"pred": pred, "gt": gt, "a": np.array([int(c["i"]) // 2 for c in cells]),
            "b": np.array([int(c["j"]) // 2 for c in cells]),
            "pred_total": tab["pred_total"].to_numpy(np.float64)[rows],
            "gt_total": tab["gt_total"].to_numpy(np.float64)[rows], "n_stand_rows": n_stand}


# ---------------------------------------------------------------------------
# catalog
# ---------------------------------------------------------------------------
def check_catalog(rep: Report) -> list[dict]:
    from lai_viewer.sources.synthetic import SyntheticSource

    code = ("import json, time\n"
            "from lai_viewer.sources.synthetic import SyntheticSource\n"
            "s = SyntheticSource()\n"
            "t0 = time.perf_counter(); a = s.list_items(); t1 = time.perf_counter()\n"
            "b = s.list_items(); t2 = time.perf_counter()\n"
            "print(json.dumps({'first': t1 - t0, 'second': t2 - t1, 'n': len(a)}))\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=VIEWER, capture_output=True, text=True,
                       check=True)
    t = json.loads(r.stdout.strip().splitlines()[-1])
    rep.dev("catalog: list_items first call [s]", "catalog", t["first"], 0.5)
    rep.dev("catalog: list_items second call [s]", "catalog", t["second"], 0.01)
    print(f"list_items in a fresh process: first {t['first']:.3f} s, second {t['second'] * 1e3:.2f} ms")

    src = SyntheticSource()
    entries = src.list_items()
    roles = split_roles()
    held = {s: [ds for ds in DS_ORDER if r.get(ds) == "test"] for s, r in roles.items()}
    held = {s: v for s, v in held.items() if v}
    rep.add("catalog: 18 items (7 + 11 test stands)", "catalog",
            len(entries) == 18 == len(held), detail=f"{len(entries)} items")
    rep.add("catalog: ids = union of the test splits", "catalog",
            {e["id"] for e in entries} == {item_id(scan, s) for scan, s in held})
    groups = src.groups()
    rep.add("catalog: groups (keys, labels, order)", "catalog",
            [(g["key"], g["label"]) for g in groups] == GROUPS and all(g["kind"] == "synthetic" for g in groups))
    group_counts = {g: sum(e["group"] == g for e in entries) for g, _ in GROUPS}
    print("group sizes:", group_counts)
    rep.add("catalog: unique labels", "catalog", len({e["label"] for e in entries}) == len(entries))
    rep.add("catalog: unique short labels", "catalog",
            len({e["short_label"] for e in entries}) == len(entries))
    import pandas as pd
    for e in entries:
        stand = e["meta"]["stand_id"]
        scan = e["meta"].get("scan", "?")
        test_ds = held.get((scan, stand)) or ["?"]
        ok = (e["id"] == item_id(scan, stand) and e["kind"] == "synthetic"
              and e["group"] == f"syn-{test_ds[0]}" and e["meta"]["test_datasets"] == test_ds
              and e["meta"]["model_keys"] == expected_models(test_ds)
              and e["tags"] == [registry.DATASETS[ds][1].split(" (")[0] for ds in test_ds[1:]]
              and isinstance(e["sort_key"], list))
        rep.add("catalog: entry group / datasets / models", e["id"], ok)
        keys = expected_models(test_ds)
        per = series_models(keys)
        rep.add("series: meta.series_models = exp21_23; test stands of the training set: its 11 "
                "models, of the full stand set: its 3; the model count in the subtitle", e["id"],
                e["meta"]["series_models"] == per and list(per) == ["exp21_23"]
                and e["subtitle"].startswith(f"{len(keys)} models · ")
                and keys == (TRAINING_SET_MODELS if "v2_foliage_max75" in test_ds else
                             FULL_SET_MODELS if "v2_all_stands" in test_ds else []),
                detail=f"{e['subtitle']!r}; {e['meta']['series_models']}")
        import laspy
        with laspy.open(str(base_dir(test_ds[0], "filtered_pc") / stand / LAS_NAME)) as f:
            n = int(f.header.point_count)
        rep.add("catalog: meta.n_points == LAS header", e["id"], e["meta"]["n_points"] == n)
        idx = pd.read_csv(base_dir(test_ds[0], "voxels_1m") / "stands_index.csv").set_index("stand_id")
        rep.dev("catalog: meta.overall_lai == stands_index", e["id"],
                abs(e["meta"]["overall_lai"] - float(idx.loc[stand, "overall_lai"])), 1e-12)
        rep.add("catalog: label == the paper's stand descriptors", e["id"],
                e["label"] == expected_label(stand), detail=e["label"])
        rep.add("texts: catalog label, short label, subtitle, tags, group in the paper's words",
                e["id"], not any(BAD_WORDS.search(t) for t in
                                 [e["label"], e["short_label"], e["subtitle"], *e["tags"]]),
                detail=f"{e['short_label']!r} / {e['subtitle']!r} / {e['tags']}")
    by_id = {e["id"]: e for e in entries}
    ex = by_id.get("syn-v2-stand_4trees_deciduous_dist4m_height15m_dens050_foliage060")
    rep.add("catalog: example label", "catalog", ex is not None and ex["label"] ==
            "beech, oak, birch, maple · spacing 4 m · target height 15 m · twig density 50 % · foliation 60 %"
            and ex["short_label"] == "4 trees · 15 m · twig density 50 % · foliation 60 %",
            detail=f"{ex['label']} / {ex['short_label']}" if ex else "missing")
    bm = by_id.get("syn-v2-stand_5trees_beechmaple_dist5m_height30m_dens050_res16_foliage100")
    rep.add("catalog: 30 m beech-maple stand labelled like the paper", "catalog",
            bm is not None and bm["label"].startswith("beech + 4 maple · "),
            detail=f"{bm['label']} / {bm['short_label']}" if bm else "missing")
    n_per = {s: [e for e in entries if s in e["meta"]["series_models"]] for s in SERIES_LABEL}
    per_group = {g: [e for e in n_per["exp21_23"] if e["group"] == g] for g, _ in GROUPS}
    fol_max = max((e["meta"]["foliation_pct"] for e in per_group["syn-v2_foliage_max75"]), default=None)
    rep.add("series: every stand holds exp21_23: 7 test stands of the training set (foliation <= "
            "75 %), 11 of the full stand set", "catalog",
            len(n_per["exp21_23"]) == len(entries) == 18
            and [len(v) for v in per_group.values()] == [7, 11]
            and fol_max is not None and fol_max <= 75,
            detail=f"{ {g: len(v) for g, v in per_group.items()} } stands, max foliation of the "
                   f"training set's test stands {fol_max} %")
    desc = {g["key"]: g["description"] for g in groups}
    code = ("import json\nfrom pathlib import Path\nfrom lai_viewer import registry\n"
            "from ml_lidar_lai.data.layout import DatasetRef\n"
            "registry.DATASETS['v2_foliage_max75'] = (DatasetRef('v2', 'foliage_max75', Path('/nonexistent')), 'missing')\n"
            "from lai_viewer.sources.synthetic import SyntheticSource\n"
            "s = SyntheticSource()\n"
            "print(json.dumps({'n': len(s.list_items()), 'groups': [g['key'] for g in s.groups()]}))\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=VIEWER, capture_output=True, text=True)
    miss = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 and r.stdout.strip() else {}
    rep.add("catalog: a missing dataset is skipped with a warning; the other stands stay", "catalog",
            miss.get("n") == 11 and miss.get("groups") == ["syn-v2_all_stands"]
            and "synthetic dataset v2_foliage_max75 skipped" in r.stderr,
            detail=f"{miss}; stderr {r.stderr.strip()[:160]!r}")
    rep.add("texts: group descriptions in the paper's words (stand set, number of test stands)",
            "catalog",
            desc["syn-v2_foliage_max75"].startswith("The 7 test stands of the training set (51 stands")
            and desc["syn-v2_all_stands"].startswith("The 11 test stands of the full stand set (73 stands")
            and "(side experiment)" in desc["syn-v2_all_stands"]
            and not any(BAD_WORDS.search(d) for d in desc.values())
            and not any("experimental" in d.lower() for d in desc.values()),
            detail=" | ".join(desc.values()))
    return entries


# ---------------------------------------------------------------------------
# preparation (one subprocess per stand)
# ---------------------------------------------------------------------------
def prepare(cache: Path, item_id: str, log_dir: Path) -> dict:
    log_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "lai_viewer.sources.synthetic", "prepare", item_id,
           "--cache", str(cache), "--quiet"]
    with open(log_dir / f"{item_id}.log", "w") as log:
        t0 = time.perf_counter()
        proc = subprocess.Popen(cmd, cwd=VIEWER, stdout=log, stderr=subprocess.STDOUT)
        _, status, ru = os.wait4(proc.pid, 0)
        seconds = time.perf_counter() - t0
        proc.returncode = os.waitstatus_to_exitcode(status)
    return {"ok": proc.returncode == 0, "seconds": seconds, "rss_mb": ru.ru_maxrss / 1024.0,
            "log": str(log_dir / f"{item_id}.log")}


def item_bytes(item_dir: Path) -> int:
    return sum(f.stat().st_size for f in item_dir.iterdir() if f.is_file())


# ---------------------------------------------------------------------------
# per-item checks
# ---------------------------------------------------------------------------
def check_item(rep: Report, cache: Path, entry: dict) -> None:
    item_id = entry["id"]
    item_dir = cache / "items" / item_id
    m = fmt.read_manifest(item_dir)
    if not rep.add("item: ready manifest", item_id, m is not None):
        return
    grids = fmt.read_grids(item_dir)
    stand = entry["meta"]["stand_id"]
    roles = split_roles()[(entry["meta"]["scan"], stand)]
    test_ds = [ds for ds in DS_ORDER if roles.get(ds) == "test"]
    keys = expected_models(test_ds)
    primary = test_ds[0]

    # --- structure -------------------------------------------------------
    ids = [lay["id"] for lay in m["layers"]]
    # the Feature-MLP first, then the PointNet++ (sources/synthetic.py _manifest)
    default = next((k for k in DEFAULT_LAYERS if k in keys), None) or next(
        k for k in keys if registry.MODEL[k].kind == "ckpt")
    rep.add("layers: truth first, then models in registry order", item_id, ids == ["truth", *keys],
            detail=str(ids))
    rep.add("layers: default_layer / compare_default / mask key", item_id,
            m["default_layer"] == default and m["compare_default"] == "truth" and m["mask"] == "mask")
    rep.add("manifest: kind, frame, values", item_id,
            m["kind"] == "synthetic" and m["frame"]["name"] == "stand" and m["frame"]["origin_world"] is None
            and m["frame"]["z_up"] is True and m["values"] == {"references": [], "baselines": []})
    truth_layer = m["layers"][0]
    rep.add("layers: truth layer fields", item_id,
            truth_layer["kind"] == "truth" and truth_layer["label"] == "LAI label"
            and truth_layer["short"] == "LAI label" and truth_layer["color"] == "#1a1a1a"
            and not {"series", "series_label", "counterpart"} & truth_layer.keys())

    # --- model series ------------------------------------------------------
    fields_ok = notes_ok = True
    for lay in m["layers"][1:]:
        s = series_of(lay["id"])
        fields_ok &= (lay["series"], lay["series_label"], lay["counterpart"]) == (s, SERIES_LABEL[s], None)
        # the paper's words: the paper's stand sets, the height shift, the LAI cap
        notes_ok &= (lay["notes"].startswith(
                         "Trained on the training partition of the " + ("full stand set" if lay["id"].startswith("exp22")
                                              else "training set"))
                     and "height shift" in lay["notes"] and "44–46 m" in lay["notes"]
                     and "LAI cap" in lay["notes"]
                     and ("Without any return information" in lay["notes"]) == lay["id"].startswith("exp23")
                     and lay["provenance"]["training_data"] == zshift_text(
                         "v2_all_stands" if lay["id"].startswith("exp22") else "v2_foliage_max75"))
    held = dict(m["info"])["Test stand of"]
    texts_ok = f", {len(keys)} models" in held and "A test stand of the " in m["description"]
    rep.add("series: layer series / series_label / counterpart (null); notes in the paper's words",
            item_id, fields_ok and notes_ok
            and keys == (TRAINING_SET_MODELS if "v2_foliage_max75" in test_ds else
                         FULL_SET_MODELS if "v2_all_stands" in test_ds else []),
            detail=str(keys))
    rep.add("texts: the model count in the info row, the stand set in the description", item_id,
            texts_ok, detail=held)

    # --- texts: the paper's words ------------------------------------------
    rows = [r[0] for r in m["info"]]
    texts = [m["label"], m["short_label"], m["subtitle"], m["description"],
             m["frame"]["description"], *(str(v) for r in m["info"] for v in r[:2]),
             *(t for lay in m["layers"] for t in (lay["label"], lay["short"], lay["notes"],
                                                 lay.get("group_label") or "",
                                                 lay.get("tier_label") or "")),
             *(t for e in m["extra_grids"] for t in (e["label"], e["description"])),
             *(t for a in m["points"]["attributes"]
               for t in (a["label"], *a.get("categories", {}).values()))]
    hits = [t[:80] for t in texts if BAD_WORDS.search(t)]
    rep.add("texts: manifest rows, layers and attributes in the paper's words", item_id,
            rows[:8] == ["Composition", "Trees", "Spacing", "Target height", "Twig density",
                         "Simplification", "Foliation", "Test stand of"]
            and rows[-3:] == ["Mean label LAI", "Whole-stand LAI", "Virtual laser scanning"]
            and not hits, detail="; ".join(hits[:3]) or str(rows))

    # --- provenance: the inputs of the data layout (version base + subset) -------------------
    v = SUBSET[primary][0]
    inp = m["provenance"]["inputs"]
    want_splits = [rel_data(SUBSET[ds][0], "subsets", SUBSET[ds][1], "splits.json") for ds in roles]
    for zs in dict.fromkeys(registry.MODEL[k].dataset for k in keys if registry.MODEL[k].training_data):
        want_splits.append(rel_data(ZSHIFT_SUBSET[zs][0], "subsets", ZSHIFT_SUBSET[zs][1], "splits.json"))
    if rel_data() is not None:
        rep.add("provenance: inputs name data/<version>/<kind> and data/<version>/subsets/<subset>", item_id,
                inp["points"]["file"] == rel_data(v, "filtered_pc", stand, LAS_NAME)
                and inp["samples"] == rel_data(v, "samples", stand) == truth_layer["provenance"]["samples"]
                and inp["voxels"]["zarr"] == rel_data(v, "voxels_1m", stand, f"{stand}.zarr")
                and inp["stands_index"] == rel_data(v, "voxels_1m", "stands_index.csv")
                and inp["splits"] == want_splits
                and not any(old in json.dumps(m["provenance"]) for old in ("data/new_", "data/v2_")),
                detail=f"{inp['points']['file']}; {inp['splits']}")

    # --- grid from zarr.json (float64) -----------------------------------
    zpath = base_dir(primary, "voxels_1m") / stand / f"{stand}.zarr"
    attrs = json.loads((zpath / "zarr.json").read_text())["attributes"]
    ox, oy, _ = (float(v) for v in attrs["origin"])
    nvx, nvy, nvz = (int(v) for v in attrs["shape"])
    nx = len([s for s in range(0, max(1, nvx - 5), 2) if s + 6 <= nvx])
    ny = len([s for s in range(0, max(1, nvy - 5), 2) if s + 6 <= nvy])
    g = m["grid"]
    rep.add("grid: x0, y0, nx, ny, cell, nz, dz, ground", item_id,
            g["x0"] == ox + 2 and g["y0"] == oy + 2 and (g["nx"], g["ny"]) == (nx, ny)
            and (g["cell"], g["nz"], g["dz"]) == (2.0, 25, 2.0)
            and g["ground"] == {"mode": "constant", "z": 0.0},
            detail=f"{g['x0']}, {g['y0']}, {g['nx']} x {g['ny']}")
    x0, y0 = g["x0"], g["y0"]

    # --- alignment + truth from the sample files ---------------------------
    mask = grids["mask"]
    cells, err, tdiff = set(), 0.0, 0.0
    files = sorted((base_dir(primary, "samples") / stand).glob(f"{stand}__c*.npz"))
    for f in files:
        mt = ORIG.match(f.stem)
        a, b = int(mt["i"]) // 2, int(mt["j"]) // 2
        cells.add((b, a))
        with np.load(f, allow_pickle=False) as d:
            po = d["prediction_origin_world"].astype(np.float64)
            err = max(err, abs(po[0] - (x0 + 2 * a)), abs(po[1] - (y0 + 2 * b)))
            tdiff = max(tdiff, float(np.abs(d["profile_partial_lai"] - grids["profile:truth"][b, a]).max()))
    rep.dev("alignment: prediction_origin_world vs (x0+2a, y0+2b) [m]", item_id, err, 1e-4)
    mask_cells = set(map(tuple, np.argwhere(mask == 1).tolist()))
    rep.add("alignment: mask == original samples", item_id,
            mask_cells == cells and set(np.unique(mask).tolist()) <= {0.0, 1.0},
            detail=f"{len(cells)} samples, {len(mask_cells)} mask cells of {nx * ny}")
    rep.dev("truth: stored profile vs sample files", item_id, tdiff, 0.0)
    inside = mask == 1
    nan_ok = True
    for lay in m["layers"]:
        for key in ("profile", "total", "profile_raw"):
            if key in lay:
                arr = grids[lay[key]]
                nan_ok &= bool(np.isnan(arr[~inside]).all() and np.isfinite(arr[inside]).all())
    rep.add("grids: NaN outside the mask, finite inside", item_id, nan_ok)

    # --- layers vs the eval bundles ----------------------------------------
    truth_tot = grids["profile:truth"].astype(np.float64).sum(axis=2)    # as the source: float64 sum
    stored_truth_tot = grids["total:truth"].astype(np.float64)
    gt_mean_dev, truth_tot_dev = 0.0, 0.0
    for key in keys:
        mdl = registry.MODEL[key]
        lay = next(x for x in m["layers"] if x["id"] == key)
        ev = read_eval(mdl, stand)
        a, b = ev["a"], ev["b"]
        rep.add("eval: original rows == mask, 9 rows per footprint", item_id,
                set(zip(b.tolist(), a.tolist())) == mask_cells and len(a) == len(mask_cells)
                and ev["n_stand_rows"] == 9 * len(a),
                detail=f"{key}: {len(a)} originals of {ev['n_stand_rows']} rows")
        rep.dev("eval: gt == stored truth profile", item_id,
                float(np.abs(ev["gt"] - grids["profile:truth"][b, a]).max()), 0.0, key)
        gt_mean_dev = max(gt_mean_dev, abs(truth_layer["mean_total"] - ev["gt_total"].mean()))
        truth_tot_dev = max(truth_tot_dev, float(np.abs(stored_truth_tot[b, a] - ev["gt_total"]).max()))
        if mdl.kind == "rf":
            exp_tot = ev["pred_total"]
            prof, tot = grids[lay["profile"]].astype(np.float64), grids[lay["total"]].astype(np.float64)
            pos = tot[b, a] > 0
            rep.dev("RF: sum(profile) == total where total > 0", item_id,
                    float(np.abs(prof[b, a].sum(axis=1) - tot[b, a])[pos].max()) if pos.any() else 0.0,
                    1e-4, key)
            rep.dev("RF: sum(profile) == total everywhere", item_id,
                    float(np.abs(prof[b, a].sum(axis=1) - tot[b, a]).max()), 1e-4, key)
            rep.dev("RF: profile_raw == eval pred", item_id,
                    float(np.abs(grids[lay["profile_raw"]][b, a] - ev["pred"]).max()), 0.0, key)
            # rescaled profile = raw * pred_total / sum(raw)
            psum = ev["pred"].astype(np.float64).sum(axis=1)
            f = np.divide(exp_tot, psum, out=np.zeros_like(exp_tot), where=psum > 0)
            rep.dev("RF: profile == raw * total / sum(raw)", item_id,
                    float(np.abs(prof[b, a] - ev["pred"] * f[:, None]).max()), 1e-5, key)
            rep.add("RF: notes and profile_raw key", item_id,
                    "rescaled" in lay["notes"] and lay.get("profile_raw") == f"profile_raw:{key}")
        else:
            exp_tot = ev["pred"].astype(np.float64).sum(axis=1)
            rep.dev("neural: profile == eval pred", item_id,
                    float(np.abs(grids[lay["profile"]][b, a] - ev["pred"]).max()), 0.0, key)
        rep.dev("mean_total vs eval (RF pred_total / neural sum(pred))", item_id,
                abs(lay["mean_total"] - exp_tot.mean()), 1e-5, key)
        rep.dev("stored total raster mean vs mean_total", item_id,
                abs(float(grids[lay["total"]][inside].astype(np.float64).mean()) - lay["mean_total"]), 1e-5, key)
        rep.dev("stored total vs eval total", item_id,
                float(np.abs(grids[lay["total"]][b, a] - exp_tot).max()), 1e-4, key)
        rep.add("layer: registry fields + held_out", item_id,
                all(lay[k] == v for k, v in mdl.layer_meta().items()) and lay["held_out"] is True)
        # stats over footprint totals vs the truth totals
        t = truth_tot[b, a]
        e = exp_tot - t
        sst = ((t - t.mean()) ** 2).sum()
        want = {"bias": e.mean(), "mae": np.abs(e).mean(), "rmse": np.sqrt((e ** 2).mean()),
                "r2_1to1": 1 - (e ** 2).sum() / sst}
        st = lay["stats"]       # relative: per-stand R2(1:1) reaches -92 on near-constant truth
        rep.dev("stats: bias/mae/rmse/r2_1to1 recomputed (relative)", item_id,
                max(abs(st[k] - v) / max(1.0, abs(v)) for k, v in want.items()), 1e-9, key)
        # the per-stand note is the stats' description only (no note in the model notes)
        rep.add("stats: n and note", item_id, st["n"] == len(a)
                and "not the paper's metrics" in st["description"]
                and "not the paper's metrics" not in lay["notes"])
    rep.dev("truth: mean_total vs mean eval gt_total", item_id, gt_mean_dev, 1e-5)
    rep.dev("truth: stored totals vs eval gt_total", item_id, truth_tot_dev, 1e-4)

    # --- 1 m truth voxels ---------------------------------------------------
    import zarr
    ex = m["extra_grids"][0]
    eg = ex["grid"]
    fine = grids[ex["profile"]]
    rep.add("truth_1m: id, label, grid", item_id,
            ex["id"] == "truth_1m" and ex["label"] == "LAI label (1 m voxels)"
            and eg["x0"] == ox and eg["y0"] == oy and (eg["nx"], eg["ny"], eg["nz"]) == (nvx, nvy, nvz)
            and eg["cell"] == 1.0 and eg["dz"] == 1.0 and fine.shape == (nvy, nvx, nvz))
    leaf = np.asarray(zarr.open_group(str(zpath), mode="r")["leaf_area_m2"][...], dtype=np.float64)
    leaf[:, :, 0] = 0.0
    rep.dev("truth_1m: == zarr [x, y, z] transposed, slice 0 zeroed", item_id,
            float(np.abs(fine - leaf.transpose(1, 0, 2)).max()), 1e-6 * max(1.0, float(leaf.max())))
    f64 = fine.astype(np.float64)
    agg = np.zeros((ny, nx, 25))
    for k in range(25):
        if 2 * k >= nvz:
            break
        sl = f64[2:2 + 2 * ny, 2:2 + 2 * nx, 2 * k:2 * k + 2].sum(axis=2)
        agg[:, :, k] = sl.reshape(ny, 2, nx, 2).sum(axis=(1, 3)) / 4.0
    rep.dev("truth_1m: 2x2x2 aggregation == truth on mask cells", item_id,
            float(np.abs(agg[inside] - grids["profile:truth"][inside]).max()), 1e-4)

    # --- markers --------------------------------------------------------------
    p = parse_stand_name(stand)
    alive = [t for t in p["trees"] if t["alive"]]
    layout = TREE_LAYOUT[p["composition_key"]]
    rep.add("markers: alive trees at the stem positions", item_id,
            [(mk["type"], mk["fid"], mk["x"], mk["y"], mk["label"]) for mk in m["markers"]]
            == [("tree", t["fid"], layout[t["fid"]][1], layout[t["fid"]][2], t["species"]) for t in alive],
            detail=f"{len(m['markers'])} markers, dead fids {p['dead_fids']}")

    # --- points ---------------------------------------------------------------
    las = read_las(stand, primary)
    n = las["n_header"]
    pm = m["points"]
    rep.add("points: count == LAS header == catalog", item_id,
            pm["count"] == n == len(las["xyz"]) == entry["meta"]["n_points"], detail=f"{n:,}")
    seed = zlib.crc32(item_id.encode())
    rep.add("points: seed == crc32(item id)", item_id, pm["seed"] == seed)
    order = np.random.default_rng(seed).permutation(n)
    xyz, attr = fmt.read_points(item_dir)
    scale = np.asarray(pm["position"]["scale"])
    steps = float((np.abs(xyz - las["xyz"][order]) / scale).max())
    rep.dev("points: read_points round trip [quantisation steps]", item_id, steps, 0.5 + 1e-6,
            f"step {scale.max() * 1e3:.3f} mm")
    del xyz
    for name, src in (("material", "class_material"), ("tree", "class_fid"), ("species", "class_species"),
                      ("return_number", "return_number"), ("number_of_returns", "number_of_returns")):
        rep.add(f"points: {name} == LAS {src} (stored order)", item_id,
                np.array_equal(attr[name], las[src][order].astype(np.uint8)))
    z = las["xyz"][order, 2]
    rep.add("points: height == uint8(z over 0-50 m)", item_id,
            np.array_equal(attr["height"], fmt.scalar_to_uint8(z, 0.0, 50.0)))
    amp = las["heliosAmplitude"].astype(np.float64)
    rep.add("points: heliosAmplitude > 0", item_id, bool((amp > 0).all()), detail=f"min {amp.min():.4g}")
    la = np.log10(amp)
    lo, hi = np.percentile(la[np.isfinite(la)], [1.0, 99.0])
    meta = {a["name"]: a for a in pm["attributes"]}
    vr = meta["amplitude"]["value_range"]
    rep.dev("points: amplitude value_range == p1..p99 log10", item_id,
            max(abs(vr[0] - lo), abs(vr[1] - hi)), 1e-12, f"[{vr[0]:.3f}, {vr[1]:.3f}]")
    rep.add("points: amplitude codes", item_id,
            np.array_equal(attr["amplitude"], fmt.scalar_to_uint8(la[order], vr[0], vr[1]))
            and meta["amplitude"]["label"] == "Amplitude (log10)")
    # value sets and labels
    codes = {k: set(np.flatnonzero(np.bincount(attr[k], minlength=256)).tolist()) for k in attr}
    want_species = {t["species_code"] for t in alive}
    want_fids = {t["fid"] for t in alive}
    species_of = {t["fid"]: t["species"] for t in p["trees"]}
    cat = {k: {int(c): v for c, v in meta[k].get("categories", {}).items()} for k in meta}
    rep.add("points: value sets (material, species, tree)", item_id,
            codes["material"] <= {1, 2} and codes["species"] and codes["species"] <= want_species
            and codes["tree"] and codes["tree"] <= want_fids,
            detail=f"material {sorted(codes['material'])} species {sorted(codes['species'])} "
                   f"tree {sorted(codes['tree'])}")
    rep.add("points: categories cover the codes, labels and colours", item_id,
            set(cat["material"]) == codes["material"] and set(cat["species"]) == codes["species"]
            and set(cat["tree"]) == codes["tree"] and set(cat["return_number"]) == codes["return_number"]
            and set(cat["number_of_returns"]) == codes["number_of_returns"]
            and all(cat["species"][c] == SPECIES[c] for c in codes["species"])
            and all(meta["species"]["colors"][str(c)] == SPECIES_COLORS[c] for c in codes["species"])
            and meta["material"]["colors"] == {"1": "#5fa55a", "2": "#8c6d4f"}
            and all(cat["tree"][c] == f"tree {c} · {species_of[c]}" for c in codes["tree"]))
    rep.add("points: return_number <= number_of_returns", item_id,
            bool((las["return_number"] <= las["number_of_returns"]).all()))
    lo_b, hi_b = np.asarray(m["bounds"]["min"]), np.asarray(m["bounds"]["max"])
    rep.add("bounds: contain points and grid", item_id,
            bool((las["xyz"].min(0) >= lo_b - 1e-9).all() and (las["xyz"].max(0) <= hi_b + 1e-9).all()
                 and lo_b[0] <= x0 and lo_b[1] <= y0 and hi_b[0] >= x0 + 2 * nx and hi_b[1] >= y0 + 2 * ny
                 and lo_b[2] == 0.0))
    rep.add("points: all z >= 1 m (ground filter)", item_id, bool(las["xyz"][:, 2].min() >= 1.0),
            detail=f"z min {las['xyz'][:, 2].min():.4f}")

    # --- frame identity: LAS points of a footprint == the sample file's points there ---------
    xyz32 = las["xyz"].astype(np.float32).astype(np.float64)
    pick = [files[0], files[len(files) // 2], files[-1]]
    worst_count = 0
    for f in pick:
        mt = ORIG.match(f.stem)
        a, b = int(mt["i"]) // 2, int(mt["j"]) // 2
        fx, fy = x0 + 2 * a, y0 + 2 * b
        with np.load(f, allow_pickle=False) as d:
            sp = d["points_xyz"].astype(np.float64)

        def inside_fp(q: np.ndarray) -> np.ndarray:
            return (q[:, 0] >= fx) & (q[:, 0] < fx + 2) & (q[:, 1] >= fy) & (q[:, 1] < fy + 2)

        s_pts = sp[inside_fp(sp)]
        l_pts = xyz32[inside_fp(xyz32)]
        same = len(s_pts) == len(l_pts) and np.array_equal(
            s_pts[np.lexsort(s_pts.T[::-1])], l_pts[np.lexsort(l_pts.T[::-1])])
        worst_count = max(worst_count, abs(len(s_pts) - len(l_pts)))
        rep.add("frame: LAS footprint points == sample-file footprint points", item_id, same,
                detail=f"{f.stem.split('__')[1]}: {len(s_pts)} vs {len(l_pts)} points")


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def run(cache: Path, pattern: str | None = None, reuse: bool = False) -> Report:
    rep = Report()
    print("== catalog")
    entries = check_catalog(rep)
    if pattern:
        entries = [e for e in entries if re.search(pattern, e["id"])]
    entries.sort(key=lambda e: e["meta"]["n_points"])
    print(f"== prepare {len(entries)} stands into {cache}")
    timing = []
    for e in entries:
        item_dir = cache / "items" / e["id"]
        if reuse and fmt.read_manifest(item_dir) is not None:
            r = {"ok": True, "seconds": float("nan"), "rss_mb": float("nan"), "log": "reused"}
        else:
            r = prepare(cache, e["id"], cache.parent / f"{cache.name}_logs")
        m = fmt.read_manifest(item_dir)
        r.update(item=e["id"], n_points=e["meta"]["n_points"],
                 bytes=item_bytes(item_dir) if m else 0,
                 internal_s=(m or {}).get("provenance", {}).get("seconds"))
        timing.append(r)
        rep.add("prepare: exit code 0", e["id"], r["ok"], detail=r["log"])
        if np.isfinite(r["seconds"]):
            rep.dev("prepare: wall time [s]", e["id"], r["seconds"], MAX_SECONDS)
            rep.dev("prepare: peak RSS [MB]", e["id"], r["rss_mb"], MAX_RSS_MB)
        print(f"   {short_id(e['id']):62s} {r['n_points'] / 1e6:5.2f} M pts  {r['seconds']:6.2f} s "
              f"(in-process {r['internal_s']} s)  RSS {r['rss_mb']:7.1f} MB  {r['bytes'] / 1e6:7.1f} MB",
              flush=True)
    print("== checks")
    for e in entries:
        t0 = time.perf_counter()
        n_before = len(rep.failed)
        check_item(rep, cache, e)
        print(f"   {short_id(e['id']):62s} checked in {time.perf_counter() - t0:5.1f} s, "
              f"{len(rep.failed) - n_before} failures", flush=True)
    print("== timing and size per stand (sorted by points)")
    print(f"   {'stand':62s} {'points':>10s} {'wall s':>7s} {'peak RSS MB':>11s} {'cache MB':>9s}")
    for r in timing:
        print(f"   {short_id(r['item']):62s} {r['n_points']:10,d} {r['seconds']:7.2f} {r['rss_mb']:11.1f} "
              f"{r['bytes'] / 1e6:9.1f}")
    done = [r for r in timing if np.isfinite(r["seconds"])]
    if done:
        print(f"   total {sum(r['seconds'] for r in done):.1f} s, max {max(r['seconds'] for r in done):.2f} s, "
              f"max RSS {max(r['rss_mb'] for r in done):.1f} MB, cache total "
              f"{sum(r['bytes'] for r in timing) / 1e6:.1f} MB")
    ru_c = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
    ru_s = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"   getrusage: max RSS of any child {ru_c:.1f} MB; this test process {ru_s:.1f} MB")
    return rep


# pytest entry points ---------------------------------------------------------
def test_catalog() -> None:
    rep = Report()
    check_catalog(rep)
    assert not rep.failed, rep.failed


def test_items() -> None:
    rep = run(DEFAULT_CACHE, os.environ.get("LAI_VIEWER_TEST_STANDS"), reuse=True)
    assert not rep.failed, rep.failed[:10]


def main() -> int:
    ap = argparse.ArgumentParser(description="Tests of the synthetic-stand source")
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--stands", default=None, help="regex on item ids (default: all 18)")
    ap.add_argument("--reuse", action="store_true", help="keep ready items instead of re-preparing")
    args = ap.parse_args()
    rep = run(args.cache, args.stands, args.reuse)
    print("== summary")
    print(rep.summary())
    n_fail = len(rep.failed)
    print(f"{len(rep.rows) - n_fail} of {len(rep.rows)} checks passed, {n_fail} failed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
