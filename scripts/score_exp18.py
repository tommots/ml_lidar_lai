#!/usr/bin/env python
"""Score exp18 (z-shift training data + LAI cap) next to exp16 and the gap fraction.

exp18, exp18b and exp18d are exp16 (PointNet++), exp16b (Random Forest) and exp16d
(Feature-MLP) retrained on the z-shift subset v1/foliage_max75_zshift with the LAI cap
(scripts/make_exp18_configs.py). This script puts every exp18
model next to its exp16 sibling and the gap-fraction baseline, which is label-free and
therefore unchanged (its stored values are reused, never re-run).

exp20, exp20b and exp20d are the same without the LiDAR return channels: exp17,
exp17b and exp17d (exp16 without the returns) with the z-shift data and the cap. An
exp20 model is put next to its exp17 sibling (same features, original data) and its
exp18 peer (same data and cap, with the returns). The exp20 keys join the default key
list only once their model file exists (LATER_FAMILIES); without them the outputs hold
the exp18 models alone.

Subcommands
-----------
score (default)  tables into --out (default runs/summary/exp18/); --parts selects
                 ecosense / synthetic / probe (default all three)
probe-eval       predictions of the diagnostic probe set (shifted copies of the test
                 footprints, data/<version>/subsets/<z-shift subset>/probe_files.json,
                 never trained on)
                 into --probe-root/<key>/ (default runs/zshift_probe/), for exp18* and
                 their exp16 siblings; the exp16 bundles are not touched

ECOSENSE (part 'ecosense'): HDHP-LAI on all 24 traps and per canopy group (main text),
DHP-LAI per group and LT-LAI on the 15 deciduous traps (appendix). The references, the
pairing and the metrics are scripts/make_table_trap_groups.py's own functions, called in
the order of its main(): the exp16 and gap-fraction rows therefore reproduce
runs/summary/exp14_17/trap_groups/results_groups_long.csv, which is checked cell by cell
(%.6g) before anything is written. An exp18 model's 24 traps come from its pipeline
bundle (15 deciduous traps: runs/<run>/ecosense_validation_*/) and from
--pred-root/<key>/ (9 mixed/coniferous traps); its deciduous group is checked against
that bundle's own summary.json (make_table_trap_groups.verify).

Synthetic (part 'synthetic'): the test-split evaluation of every model (runs/<run>/eval/,
Random Forest runs/<run>/random_forest/eval/), all 9 rows per footprint (original + 8
augmented copies) and originals only (sample_id ^<stand>__cNNN_NNN$). The all-rows total
metrics must reproduce the run's own metrics.json; an exp18 model must hold exactly its
sibling's test sample ids (the z-shift test split is the source's, file for file).

Probe (part 'probe'): the probe-eval predictions, truth-based. Height bands for both the
test split and the probe: per band the mean true and predicted LAI per footprint, their
ratio, MAE and bias of the band's LAI (bands 0-10-20-28-34-40-50 m; 28 m is where the
labels of the unshifted data thin out).

Outputs (--out)
---------------
    ecosense_hdhp.csv                 main: R2(1:1), R2(fit), MAE, MAE_fit, RMSE, RMSE_fit,
                                      bias, n per method and trap group (all, deciduous,
                                      mixed_conifer), primary woody offset
    ecosense_hdhp_delta.csv           exp18x minus its exp16 sibling, per group; exp20x
                                      minus its exp17 sibling and minus its exp18 peer
                                      (column 'sibling' names the compared model)
    appendix_ecosense_dhp.csv         DHP-LAI per group
    appendix_ecosense_lt.csv          LT-LAI, 15 deciduous traps
    results_groups_long.csv           every score (all woody-offset variants), schema of
                                      runs/summary/exp14_17/trap_groups/
    predictions_per_lt_date/<key>.csv lt, date, model_LAI (%.7g) of every scored method
    per_trap_hdhp.csv                 per method and trap: n, mean HDHP-LAI, mean
                                      prediction, bias, MAE
    synthetic_test.csv                per method and subset (all rows / originals)
    synthetic_test_height_bands.csv   per method, subset and height band
    probe.csv, probe_height_bands.csv the same for the probe set
    verification.json                 reproduction checks, coverage, inputs, skipped methods

Run from the repo root with the project env:
    PY=python
    $PY scripts/score_exp18.py                                   # everything available
    $PY scripts/score_exp18.py --keys exp18d exp18 --parts ecosense
    $PY scripts/score_exp18.py --keys exp20d       # + its exp17d sibling and exp18d peer
    CUDA_VISIBLE_DEVICES=2 $PY scripts/score_exp18.py probe-eval --keys exp18 exp16 exp18b exp16b

A missing exp18 model (not trained or not evaluated yet) is skipped with a note, so the
script can run after any subset of the series is trained; --require makes it an error.
An exp20 model without a model file is left out of the default keys altogether; named
with --keys it is skipped like a missing exp18 model, and its exp18 peer is scored
next to it.

Series (--series; default exp18, which is everything above)
-----------------------------------------------------------
--series exp21 scores the v2 models (scripts/train_exp21.sh; the pulse10 re-scans with
the 45 m z-shift) the same way into
runs/summary/exp21/, probe predictions in runs/zshift_probe_v2/ (the v2 probe set of
the subset v2/foliage_max75_zshift); --series exp22 the all-stands models into
runs/summary/exp22/ (probe: runs/zshift_probe_v2_all/, v2/all_stands_zshift):
    exp21x  sibling exp16x (its configs' source, a paper model)  peer exp18x (same model,
            original scans, 40 m z-shift)
    exp23x  sibling exp17x                                       peer exp20x
    exp22x  sibling exp14x                                       (no peer: there is no exp19 model)
exp23 joins the default keys of exp21 once its model file exists. The synthetic test
splits of v2 hold the same stands and footprint lattice as v1 but other scans: the
shared footprints are recorded (test_samples_shared_with_sibling / _peer), an unequal
sample set is not an error.
    $PY scripts/score_exp18.py --series exp21
    CUDA_VISIBLE_DEVICES=2 $PY scripts/score_exp18.py probe-eval --series exp21 --keys exp21 exp16 exp18

Data: a series' probe set is the probe list of its z-shift subset (--version / --subset; the
data root is $ML_LIDAR_LAI_DATA_ROOT or REPO/data, docs/DATA.md §8), read through
ml_lidar_lai.data.layout. A probe output is current when its done.json names the same probe
list: the sha256 of its version-relative entries (layout.list_sha256, the subset spec's
lists.probe_files.json.test.sha256), or the sha256 of an earlier probe_files.json of the same
list that subset.json records (legacy.sha256). Probe outputs of either form stay current.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO / "src", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import make_table_trap_groups as tg                                # noqa: E402
from ml_lidar_lai.data import layout as L                          # noqa: E402
from ml_lidar_lai.training.metrics import regression_summary       # noqa: E402

# Series: model families scored together, one summary folder each (see the docstring).
# use_series() sets the module globals below from one entry; importers (e.g.
# analyze_vertical_profiles.py) see the default series until they call it.
SERIES = {
    "exp18": {"families": ("exp18", "exp19", "exp20"),
              "sibling": {"exp18": "exp16", "exp19": "exp14", "exp20": "exp17"},
              "peer": {"exp20": "exp18"},
              "later": ("exp20",),
              "out": REPO / "runs" / "summary" / "exp18",
              "probe_root": REPO / "runs" / "zshift_probe",
              "dataset": ("v1", "foliage_max75_zshift"),
              "same_test_split": True},
    "exp21": {"families": ("exp21", "exp23"),
              "sibling": {"exp21": "exp16", "exp23": "exp17"},
              "peer": {"exp21": "exp18", "exp23": "exp20"},
              "later": ("exp23",),
              "out": REPO / "runs" / "summary" / "exp21",
              "probe_root": REPO / "runs" / "zshift_probe_v2",
              "dataset": ("v2", "foliage_max75_zshift"),
              "same_test_split": False},
    "exp22": {"families": ("exp22",),
              "sibling": {"exp22": "exp14"},
              "peer": {},
              "later": (),
              "out": REPO / "runs" / "summary" / "exp22",
              "probe_root": REPO / "runs" / "zshift_probe_v2_all",
              "dataset": ("v2", "all_stands_zshift"),
              "same_test_split": False},
}
DEFAULT_SERIES = "exp18"
DEFAULT_OUT = SERIES[DEFAULT_SERIES]["out"]
DEFAULT_PROBE_ROOT = SERIES[DEFAULT_SERIES]["probe_root"]
DEFAULT_DATASET = SERIES[DEFAULT_SERIES]["dataset"]      # (version, z-shift subset) of the probe set
PAPER_GROUPS_LONG = tg.DEFAULT_OUT / "results_groups_long.csv"
PARTS = ("ecosense", "synthetic", "probe")
N_Z, DZ = 25, 2.0
BAND_EDGES_M = (0, 10, 20, 28, 34, 40, 50)
BANDS = [(lo, hi) for lo, hi in zip(BAND_EDGES_M[:-1], BAND_EDGES_M[1:])]
ORIG_RE = re.compile(r"^(?P<stand>.+)__c\d{3}_\d{3}$")
# z-shift family -> its source family (the configs' sources, scripts/make_exp18_configs.py)
FAMILY_SIBLING = dict(SERIES[DEFAULT_SERIES]["sibling"])
# exp20 = exp18 without the return channels: its second comparison, same data and cap
FAMILY_PEER = dict(SERIES[DEFAULT_SERIES]["peer"])
# Families registered after exp18: in the default key list only once their model exists.
LATER_FAMILIES = tuple(SERIES[DEFAULT_SERIES]["later"])
# The families of the series (tier-5 keys of other series are not selected)
FAMILIES = tuple(SERIES[DEFAULT_SERIES]["families"])
# v1: a model's test samples must equal its sibling's / peer's; v2: other scans, recorded only
SAME_TEST_SPLIT = bool(SERIES[DEFAULT_SERIES]["same_test_split"])
SERIES_NAME = DEFAULT_SERIES


def use_series(name: str) -> None:
    """Point the module globals (families, siblings, peers, default roots) at a series."""
    global DEFAULT_OUT, DEFAULT_PROBE_ROOT, DEFAULT_DATASET, FAMILY_SIBLING, FAMILY_PEER
    global LATER_FAMILIES, FAMILIES, SAME_TEST_SPLIT, SERIES_NAME
    s = SERIES[name]
    DEFAULT_OUT, DEFAULT_PROBE_ROOT, DEFAULT_DATASET = s["out"], s["probe_root"], s["dataset"]
    FAMILY_SIBLING, FAMILY_PEER = dict(s["sibling"]), dict(s["peer"])
    LATER_FAMILIES, FAMILIES = tuple(s["later"]), tuple(s["families"])
    SAME_TEST_SPLIT, SERIES_NAME = bool(s["same_test_split"]), name


def family_of(key: str) -> str | None:
    m = re.match(r"^(exp\d+)", key)
    return m.group(1) if m else None
HDHP_COLS = {"r2": "R2_1to1", "fit_r2": "R2_fit", "mae": "MAE", "mae_fit": "MAE_fit",
             "rmse": "RMSE", "rmse_fit": "RMSE_fit", "bias": "bias", "fit_slope": "fit_slope",
             "cal_slope": "cal_slope", "cal_intercept": "cal_intercept", "n": "n",
             "n_traps": "n_traps"}
DELTA_COLS = ("R2_1to1", "R2_fit", "MAE", "MAE_fit", "bias")
PRIMARY = "mean (primary)"


# --------------------------------------------------------------------------- #
# helpers                                                                     #
# --------------------------------------------------------------------------- #
def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def _rel(p: Path | str) -> str:
    try:
        return str(Path(p).resolve().relative_to(REPO))
    except ValueError:
        return str(p)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sibling_of(key: str) -> str | None:
    """exp18d -> exp16d, exp20d -> exp17d (the source run of make_exp18_configs.py);
    None for paper keys."""
    for new, old in FAMILY_SIBLING.items():
        if key.startswith(new):
            return old + key[len(new):]
    return None


def peer_of(key: str) -> str | None:
    """exp20d -> exp18d (same data and LAI cap, with the return channels); None for
    every other key."""
    for new, other in FAMILY_PEER.items():
        if key.startswith(new):
            return other + key[len(new):]
    return None


def compared_with(key: str) -> list[str]:
    """The registered models a tier-5 model is compared with: sibling, then peer."""
    return [k for k in (sibling_of(key), peer_of(key)) if k is not None and k in tg.METHOD]


def _later_without_model(key: str) -> bool:
    """A key of LATER_FAMILIES whose model file does not exist (yet)."""
    if not any(key.startswith(f) for f in LATER_FAMILIES):
        return False
    mf = tg.METHOD[key].model_file
    return mf is None or not mf.is_file()


def tier5_keys(keys: list[str] | None) -> list[str]:
    """Selected tier-5 keys in registry order. Default: every exp18 key, and every key
    of a later family (exp20) whose model file exists."""
    known = [m.key for m in tg.EXPERIMENTAL_METHODS if family_of(m.key) in FAMILIES]
    if not keys:
        return [k for k in known if not _later_without_model(k)]
    bad = [k for k in keys if k not in known]
    if bad:
        raise SystemExit(f"--keys {bad}: not a tier-5 key of series {SERIES_NAME} "
                         f"(known: {' '.join(known)})")
    return [k for k in known if k in keys]


def peers_outside(t5: list[str]) -> list[str]:
    """exp18 peers of the selected exp20 models that are not selected themselves
    (scored next to them for the deltas); empty for the default keys."""
    return list(dict.fromkeys(p for k in t5 if (p := peer_of(k)) in tg.METHOD
                              and p not in t5))


def eval_dir(m: tg.Method) -> Path:
    """Synthetic test evaluation of a run (works for relocated, absolute tier-5 runs)."""
    base = tg.REPO / "runs" / m.run
    return base / "random_forest" / "eval" if m.kind == "rf" else base / "eval"


def _fmt(x, d: int = 3) -> str:
    return "  --  " if x is None or not np.isfinite(x) else f"{x:{d + 4}.{d}f}"


# --------------------------------------------------------------------------- #
# ECOSENSE                                                                    #
# --------------------------------------------------------------------------- #
def ecosense_references(cfg: dict) -> tuple[dict, dict, pd.DataFrame]:
    """(groups, refs, trap table) exactly as make_table_trap_groups.main builds them."""
    groups = tg.trap_groups(cfg)
    ex = tg._resolve_exclude_dates(cfg["eval"].get("exclude_dates"))
    lt = tg._lt(cfg)
    minima, _ = tg.deciduous_minima(cfg, groups["deciduous"], ex["HDHP"])
    probe = tg.load_harmonized_dhp(
        lt["csv"], litter_traps=groups["deciduous"], period_splits=lt.get("period_splits"),
        exclude_dates=ex["HDHP"], id_col=str(lt.get("id_col", "ID")),
        series_end=tg._as_date_str(lt.get("series_end")), incomplete_period_baseline="own",
        woody_subtract=False)
    seasons = tg.season_table(minima, probe)
    hdhp = tg.hdhp_reference(cfg, groups, ex["HDHP"], seasons)
    st, _ = tg.shortterm_reference(cfg, groups, ex)
    traps = tg.describe_traps(hdhp, groups)
    return groups, {"hdhp": hdhp, "dhp": st}, traps


def load_tier5_predictions(m: tg.Method, groups: dict, pred_root: Path,
                           allow_partial: bool) -> tuple[pd.DataFrame | None, str]:
    """(per-(trap, date) predictions over the 24 traps, coverage) of a tier-5 model.

    Complete = make_table_trap_groups.load_predictions (its checks: exactly the 15
    deciduous traps in the bundle, exactly the 9 others in pred_root/<key>, no duplicate).
    --allow-partial (smoke) accepts any subset of the traps instead.
    """
    dec_f = m.bundle / "predictions_per_lt_date.csv"
    con_d = pred_root / m.key
    if not dec_f.is_file() or not (con_d / "done.json").is_file():
        why = [str(p) for p, ok in ((dec_f, dec_f.is_file()),
                                    (con_d / "done.json", (con_d / "done.json").is_file()))
               if not ok]
        return None, f"missing {', '.join(why)}"
    if not allow_partial:
        return tg.load_predictions(m, groups, pred_root), "complete"
    keep = ["lt", "date", "model_LAI"]
    dec = pd.read_csv(dec_f)[keep]
    con = pd.read_csv(con_d / "predictions_per_lt_date.csv")[keep]
    if not set(dec["lt"]) <= set(groups["deciduous"]) or \
            not set(con["lt"]) <= set(groups["mixed_conifer"]):
        raise SystemExit(f"{m.key}: traps outside their group in {dec_f} / {con_d}")
    both = pd.concat([dec, con], ignore_index=True)
    if both.duplicated(["lt", "date"]).any():
        raise SystemExit(f"{m.key}: duplicate (trap, date) predictions")
    full = sorted(dec["lt"].unique()) == sorted(groups["deciduous"]) and \
        sorted(con["lt"].unique()) == sorted(groups["mixed_conifer"])
    return both.sort_values(["lt", "date"]).reset_index(drop=True), \
        "complete" if full else f"partial ({both['lt'].nunique()} traps, {len(both)} trap-dates)"


def repro_check(rows: list[dict], paper: pd.DataFrame) -> dict:
    """Every cell of a paper method's rows against the paper's results_groups_long.csv,
    compared as the paper wrote them (%.6g); n and n_traps exactly."""
    key_cols = ["model", "trap_group", "target", "woody_variant"]
    p = paper.set_index(key_cols)
    bad, n_cells = [], 0
    for r in rows:
        k = tuple(r[c] for c in key_cols)
        if k not in p.index:
            bad.append(f"{k}: row absent from the paper")
            continue
        ref = p.loc[k]
        if str(ref["reference_column"]) != str(r["reference_column"]):
            bad.append(f"{k} reference_column {r['reference_column']} != {ref['reference_column']}")
        for c in ("n_traps",) + tg.RAW_KEYS:
            n_cells += 1
            a, b = r.get(c), ref[c]
            if a is None or (isinstance(a, float) and not np.isfinite(a)):
                if pd.notna(b):
                    bad.append(f"{k} {c}: {a} vs {b}")
                continue
            if c in ("n", "n_traps"):
                if int(a) != int(b):
                    bad.append(f"{k} {c}: {a} vs {b}")
            elif ("%.6g" % float(a)) != ("%.6g" % float(b)):
                bad.append(f"{k} {c}: {'%.6g' % float(a)} vs {'%.6g' % float(b)}")
    return {"cells": n_cells, "rows": len(rows), "mismatches": bad}


def score_ecosense(t5: list[str], args, out: Path, ver: dict) -> None:
    from ml_lidar_lai.utils.config import load_config
    cfg = load_config(str(tg.ECOSENSE_CFG))
    groups, refs, traps = ecosense_references(cfg)
    pred_root = Path(args.pred_root).resolve()
    paper = pd.read_csv(PAPER_GROUPS_LONG)
    paper_keys = ["plot_gap"] + [s for k in t5 if (s := sibling_of(k)) in tg.METHOD] + \
        [k for k in (args.compare or []) if k in tg.METHOD and tg.METHOD[k].tier != 5]
    order = list(dict.fromkeys(paper_keys))
    results, preds, pairs_all, coverage, skipped, checks = [], {}, {}, {}, {}, {}
    for key in order + peers_outside(t5) + t5:
        m = tg.METHOD[key]
        if m.tier == 5:
            pld, cov = load_tier5_predictions(m, groups, pred_root, args.allow_partial)
            if pld is None:
                skipped[key] = cov
                print(f"  skip {key}: {cov}")
                continue
        else:
            pld, cov = tg.load_predictions(m, groups, tg.DEFAULT_PRED), "complete"
        rows, pairs = tg.score_method(m, pld, groups, refs, cfg)
        if m.tier == 5:
            checks[key] = (tg.verify(m, rows) if cov == "complete"
                           else "skipped: partial coverage (smoke)")
        else:
            checks[key] = repro_check(rows, paper[paper["model"] == key])
        results += rows
        preds[key] = pld
        pairs_all[key] = pairs
        coverage[key] = cov
    bad = {k: v for k, v in checks.items()
           if (isinstance(v, dict) and "mismatches" in v and v["mismatches"])
           or (isinstance(v, dict) and "mismatches" not in v
               and any(t["mismatches"] for t in v.values()))}
    ver["ecosense"] = {"coverage": coverage, "skipped": skipped, "checks": checks,
                       "pred_root_tier5": str(pred_root),
                       "paper_results_groups_long": _rel(PAPER_GROUPS_LONG)}
    if bad and not args.no_repro_check:
        print(json.dumps(bad, indent=2, default=str)[:4000])
        raise SystemExit("ECOSENSE scores do NOT reproduce the paper / the exp18 bundles; "
                         "nothing written (see above)")

    res = pd.DataFrame(results)
    res["label"] = res["model"].map(lambda k: tg.METHOD[k].label)
    res["tier"] = res["model"].map(lambda k: tg.METHOD[k].tier)
    res["coverage"] = res["model"].map(coverage)
    (out / "predictions_per_lt_date").mkdir(parents=True, exist_ok=True)
    res.drop(columns=["label", "tier", "coverage"]).to_csv(
        out / "results_groups_long.csv", index=False, float_format="%.6g")
    for key, pld in preds.items():
        pld.to_csv(out / "predictions_per_lt_date" / f"{key}.csv", index=False,
                   float_format="%.7g")

    prim = res[res["woody_variant"] == PRIMARY].copy()
    keep = ["model", "label", "tier", "coverage", "trap_group"]

    def table(target: str) -> pd.DataFrame:
        t = prim[prim["target"] == target].rename(columns=HDHP_COLS)
        return t[keep + list(HDHP_COLS.values())].reset_index(drop=True)

    hd = table("HDHP")
    hd.to_csv(out / "ecosense_hdhp.csv", index=False, float_format="%.6g")
    table("DHP").to_csv(out / "appendix_ecosense_dhp.csv", index=False, float_format="%.6g")
    table("LT").to_csv(out / "appendix_ecosense_lt.csv", index=False, float_format="%.6g")

    deltas = []
    for key in [k for k in t5 if k in preds]:
        for sib in compared_with(key):        # exp18x: its exp16x; exp20x: exp17x, exp18x
            for g in tg.GROUPS:
                a = hd[(hd["model"] == key) & (hd["trap_group"] == g)]
                b = hd[(hd["model"] == sib) & (hd["trap_group"] == g)]
                if a.empty or b.empty:
                    continue
                row = {"model": key, "sibling": sib, "trap_group": g,
                       "coverage": coverage[key], "n": int(a["n"].iloc[0]),
                       "n_sibling": int(b["n"].iloc[0])}
                for c in DELTA_COLS:
                    x, y = a[c].iloc[0], b[c].iloc[0]
                    row[f"d_{c}"] = float(x) - float(y) if pd.notna(x) and pd.notna(y) else np.nan
                deltas.append(row)
    pd.DataFrame(deltas).to_csv(out / "ecosense_hdhp_delta.csv", index=False, float_format="%.6g")

    pt = []
    for key, pairs in pairs_all.items():
        ph = pairs[("all", "HDHP")]
        ok = ph[["model_LAI", "HDHP_sub"]].notna().all(axis=1)
        for trap, s in ph[ok].groupby("lt"):
            e = s["model_LAI"] - s["HDHP_sub"]
            pt.append({"model": key, "lt": trap, "n": len(s), "mean_hdhp": s["HDHP_sub"].mean(),
                       "mean_pred": s["model_LAI"].mean(), "bias": e.mean(),
                       "mae": e.abs().mean()})
    pd.DataFrame(pt).merge(traps[["lt", "group", "canopy", "evergreen_share"]], on="lt") \
        .to_csv(out / "per_trap_hdhp.csv", index=False, float_format="%.6g")

    print("\nECOSENSE vs HDHP-LAI (uncalibrated R2(1:1), MAE, bias | calibrated R2(fit), "
          "MAE_fit), primary woody offset:")
    print(f"  {'model':8s} {'group':14s} {'n':>4s} {'R2(1:1)':>8s} {'MAE':>7s} {'bias':>7s}"
          f" {'R2(fit)':>8s} {'MAE_fit':>8s}  coverage")
    for _, r in hd.iterrows():
        print(f"  {r['model']:8s} {r['trap_group']:14s} {int(r['n']):4d} {_fmt(r['R2_1to1'])}"
              f" {_fmt(r['MAE'])} {_fmt(r['bias'])} {_fmt(r['R2_fit'])} {_fmt(r['MAE_fit'])}"
              f"  {r['coverage']}")


# --------------------------------------------------------------------------- #
# synthetic test split and probe                                              #
# --------------------------------------------------------------------------- #
def load_eval(d: Path) -> dict | None:
    """predictions_total.csv + predictions_profile.npz of an evaluation folder."""
    f_csv, f_npz = d / "predictions_total.csv", d / "predictions_profile.npz"
    if not (f_csv.is_file() and f_npz.is_file()):
        return None
    tab = pd.read_csv(f_csv, dtype={"sample_id": str, "stand_id": str})
    with np.load(f_npz, allow_pickle=False) as z:
        sid = z["sample_id"].astype(str)
        out = {"sample_id": sid, "gt_profile": np.asarray(z["gt"], np.float64),
               "pred_profile": np.asarray(z["pred"], np.float64),
               "top_bin": np.asarray(z["top_bin"], np.int64) if "top_bin" in z.files else None}
    if len(tab) != len(sid) or not (tab["sample_id"].to_numpy(dtype=str) == sid).all():
        raise SystemExit(f"{f_csv}: rows are not in the order of {f_npz.name}")
    out["gt_total"] = tab["gt_total"].to_numpy(np.float64)
    out["pred_total"] = tab["pred_total"].to_numpy(np.float64)
    out["stand_id"] = tab["stand_id"].to_numpy(dtype=str)
    return out


def _subset(e: dict, mask: np.ndarray) -> dict:
    return {k: (v[mask] if isinstance(v, np.ndarray) else v) for k, v in e.items()}


def originals(e: dict) -> np.ndarray:
    return np.array([bool(ORIG_RE.match(s)) for s in e["sample_id"]])


def above_cap(pred_profile: np.ndarray, top_bin: np.ndarray) -> np.ndarray:
    """Predicted LAI per sample in the bins above the column's top bin."""
    k = np.arange(pred_profile.shape[1])
    return np.where(k[None, :] > top_bin[:, None], pred_profile, 0.0).sum(axis=1)


def metric_row(key: str, subset: str, e: dict) -> dict:
    t = regression_summary(e["pred_total"], e["gt_total"])
    p = regression_summary(e["pred_profile"].ravel(), e["gt_profile"].ravel())
    tot_pred = e["pred_profile"].sum()
    tot_gt = e["gt_profile"].sum()
    row = {"model": key, "subset": subset, "n_samples": int(len(e["sample_id"])),
           "total_R2_1to1": t["r2"], "total_R2_fit": t["fit_r2"], "total_MAE": t["mae"],
           "total_RMSE": t["rmse"], "total_bias": t["bias"],
           "profile_R2_1to1": p["r2"], "profile_MAE": p["mae"], "profile_RMSE": p["rmse"],
           "profile_bias": p["bias"]}
    for z_m in (28, 30):
        k0 = int(z_m // DZ)
        row[f"share_pred_lai_ge_{z_m}m"] = float(e["pred_profile"][:, k0:].sum() / tot_pred) \
            if tot_pred > 0 else np.nan
        row[f"share_true_lai_ge_{z_m}m"] = float(e["gt_profile"][:, k0:].sum() / tot_gt) \
            if tot_gt > 0 else np.nan
    if e.get("top_bin") is not None:
        a = above_cap(e["pred_profile"], e["top_bin"])
        row["lai_above_cap_max"] = float(a.max()) if a.size else 0.0
        row["lai_above_cap_sum"] = float(a.sum())
    return row


def band_rows(key: str, subset: str, gt: np.ndarray, pred: np.ndarray) -> list[dict]:
    """Truth-based profile error per height band (one value per footprint and band)."""
    rows = []
    for lo, hi in BANDS:
        k0, k1 = int(lo // DZ), int(hi // DZ)
        g, p = gt[:, k0:k1].sum(axis=1), pred[:, k0:k1].sum(axis=1)
        e = p - g
        rows.append({"model": key, "subset": subset, "band": f"{lo}-{hi} m", "band_lo_m": lo,
                     "band_hi_m": hi, "n_samples": int(len(g)),
                     "n_with_truth": int((g > 0).sum()), "true_lai_mean": float(g.mean()),
                     "pred_lai_mean": float(p.mean()),
                     "pred_over_true": float(p.mean() / g.mean()) if g.mean() > 0 else np.nan,
                     "mae": float(np.abs(e).mean()), "bias": float(e.mean())})
    return rows


def score_synthetic(t5: list[str], args, out: Path, ver: dict) -> None:
    keys = list(dict.fromkeys([s for k in t5 if (s := sibling_of(k)) in tg.METHOD]
                              + [k for k in (args.compare or []) if k in tg.METHOD
                                 and tg.METHOD[k].kind != "plot_gap"]
                              + peers_outside(t5) + t5))
    rows, bands, info, ids = [], [], {}, {}
    for key in keys:
        m = tg.METHOD[key]
        d = eval_dir(m)
        e = load_eval(d)
        if e is None:
            info[key] = f"skipped: no evaluation in {d}"
            print(f"  skip {key}: no evaluation in {_rel(d)}")
            continue
        ids[key] = set(e["sample_id"])
        rec = {"eval_dir": str(d), "n_rows": int(len(e["sample_id"]))}
        mj = d / "metrics.json"
        if mj.is_file():
            ref = json.loads(mj.read_text())["total"]
            mine = regression_summary(e["pred_total"], e["gt_total"])
            rec["metrics_json_max_rel_dev"] = max(
                abs(mine[c] - ref[c]) / max(1.0, abs(ref[c])) for c in ("mae", "rmse", "r2", "bias"))
        orig = originals(e)
        for subset, mask in (("all rows", np.ones(len(orig), bool)), ("originals", orig)):
            s = _subset(e, mask)
            rows.append(metric_row(key, subset, s))
            bands += band_rows(key, subset, s["gt_profile"], s["pred_profile"])
        info[key] = rec
    for key in t5:
        sib = sibling_of(key)
        if key in ids and sib in ids:
            info[key]["same_test_samples_as_sibling"] = ids[key] == ids[sib]
            if not SAME_TEST_SPLIT:                 # v2: same lattice, other scans
                info[key]["test_samples_shared_with_sibling"] = len(ids[key] & ids[sib])
            if args.allow_partial:                  # smoke: a test subset of the sibling's
                info[key]["test_samples_subset_of_sibling"] = ids[key] <= ids[sib]
        peer = peer_of(key)                         # exp20x: its exp18x, same test split
        if key in ids and peer in ids:
            info[key]["same_test_samples_as_peer"] = ids[key] == ids[peer]
            if not SAME_TEST_SPLIT:
                info[key]["test_samples_shared_with_peer"] = len(ids[key] & ids[peer])
            if args.allow_partial:                  # smoke: either may be a subset
                info[key]["test_samples_nested_with_peer"] = \
                    ids[key] <= ids[peer] or ids[peer] <= ids[key]
    bad = [k for k, v in info.items() if isinstance(v, dict)
           and (v.get("metrics_json_max_rel_dev", 0.0) > 1e-6
                or (SAME_TEST_SPLIT and v.get("same_test_samples_as_sibling") is False
                    and not v.get("test_samples_subset_of_sibling"))
                or (SAME_TEST_SPLIT and v.get("same_test_samples_as_peer") is False
                    and not v.get("test_samples_nested_with_peer")))]
    ver["synthetic"] = info
    if bad and not args.no_repro_check:
        print(json.dumps({k: info[k] for k in bad}, indent=2, default=str))
        raise SystemExit("synthetic evaluation check failed (metrics.json or test samples)")
    pd.DataFrame(rows).to_csv(out / "synthetic_test.csv", index=False, float_format="%.6g")
    pd.DataFrame(bands).to_csv(out / "synthetic_test_height_bands.csv", index=False,
                               float_format="%.6g")
    if rows:
        _print_synthetic("synthetic test split", rows)


def score_probe(t5: list[str], args, out: Path, ver: dict) -> None:
    root = Path(args.probe_root).resolve()
    keys = list(dict.fromkeys([s for k in t5 if (s := sibling_of(k)) in tg.METHOD]
                              + peers_outside(t5) + t5))
    try:                     # the series' probe list, to tell old and new records of one set apart
        ident = probe_identity(probe_ref(*DEFAULT_DATASET))
    except (SystemExit, L.LayoutError, OSError, ValueError) as exc:
        ident = None
        print(f"  note: probe list of {'/'.join(DEFAULT_DATASET)} not readable ({exc}); probe "
              f"sets compared by their recorded probe_files_sha256")
    rows, bands, info, sets = [], [], {}, set()
    for key in keys:
        d = root / key
        e = load_eval(d) if (d / "done.json").is_file() else None
        if e is None:
            info[key] = f"skipped: no probe predictions in {d}"
            print(f"  skip {key}: no probe predictions in {_rel(d)}")
            continue
        done = json.loads((d / "done.json").read_text())
        info[key] = {"dir": str(d), "n": int(len(e["sample_id"])),
                     "probe_files_sha256": done.get("probe_files_sha256")}
        sets.add(probe_set_of(done, ident))
        rows.append(metric_row(key, "probe", e))
        bands += band_rows(key, "probe", e["gt_profile"], e["pred_profile"])
    ver["probe"] = {"root": str(root), "models": info, "same_probe_set": len(sets) <= 1}
    if len(sets) > 1 and not args.no_repro_check:
        raise SystemExit(f"probe predictions from different probe sets: {sets}")
    pd.DataFrame(rows).to_csv(out / "probe.csv", index=False, float_format="%.6g")
    pd.DataFrame(bands).to_csv(out / "probe_height_bands.csv", index=False, float_format="%.6g")
    if rows:
        _print_synthetic("probe set (shifted test footprints)", rows)


def _print_synthetic(title: str, rows: list[dict]) -> None:
    print(f"\n{title}: total R2(1:1), MAE, bias | profile MAE | share of predicted (true) "
          f"LAI >= 28 m | LAI above the cap")
    for r in rows:
        cap = f"{r['lai_above_cap_max']:.2g}" if "lai_above_cap_max" in r else "-"
        print(f"  {r['model']:8s} {r['subset']:9s} {r['n_samples']:6d} {_fmt(r['total_R2_1to1'])}"
              f" {_fmt(r['total_MAE'])} {_fmt(r['total_bias'])} | {_fmt(r['profile_MAE'], 4)}"
              f" | {_fmt(r['share_pred_lai_ge_28m'])} ({_fmt(r['share_true_lai_ge_28m'])})"
              f" | {cap}")


def cmd_score(args) -> int:
    out = Path(args.out).resolve()
    if out == tg.DEFAULT_OUT.resolve() or tg.DEFAULT_OUT.resolve() in out.parents:
        raise SystemExit(f"--out {out} is inside the paper's trap-group folder; refusing")
    t5 = tier5_keys(args.keys)
    parts = list(dict.fromkeys(args.parts or PARTS))
    out.mkdir(parents=True, exist_ok=True)
    ver = {"generated": _now(), "script": "scripts/score_exp18.py", "keys": t5, "parts": parts,
           "allow_partial": bool(args.allow_partial),
           "tier5_runs": {k: str(tg.REPO / "runs" / tg.METHOD[k].run) for k in t5},
           "siblings": {k: sibling_of(k) for k in t5}}
    if SERIES_NAME != DEFAULT_SERIES:          # (the exp18 record stays as it was)
        ver["series"] = SERIES_NAME
    if any(peer_of(k) for k in t5):            # exp20 only: its exp18 peers
        ver["peers"] = {k: p for k in t5 if (p := peer_of(k))}
        ver["later_families_left_out"] = [k for k in (m.key for m in tg.EXPERIMENTAL_METHODS)
                                          if k not in t5 and _later_without_model(k)]
    if "ecosense" in parts:
        score_ecosense(t5, args, out, ver)
    if "synthetic" in parts:
        score_synthetic(t5, args, out, ver)
    if "probe" in parts:
        score_probe(t5, args, out, ver)
    if args.require:
        miss = set(ver.get("ecosense", {}).get("skipped", {}))
        miss |= {k for k, v in ver.get("synthetic", {}).items() if isinstance(v, str)}
        miss |= {k for k, v in ver.get("probe", {}).get("models", {}).items() if isinstance(v, str)}
        miss &= set(t5)
        if miss:
            raise SystemExit(f"--require: no results yet for {sorted(miss)}")
    # A run with some --parts keeps the other parts' records of an earlier run.
    vf = out / "verification.json"
    if vf.is_file() and set(parts) != set(PARTS):
        old = json.loads(vf.read_text())
        ver = {**{p: old[p] for p in PARTS if p in old and p not in parts}, **ver}
    vf.write_text(json.dumps(ver, indent=2, default=str))
    print(f"\nwrote {_rel(out)}  (verification.json: reproduction checks and coverage)")
    return 0


# --------------------------------------------------------------------------- #
# probe-eval                                                                  #
# --------------------------------------------------------------------------- #
def probe_ref(version: str, subset: str) -> L.DatasetRef:
    """The z-shift subset whose probe list a series predicts (data root: layout.data_root())."""
    return L.DatasetRef(version, subset)


def probe_identity(ref: L.DatasetRef) -> dict:
    """What identifies the subset's probe set: the files (absolute, list order), the sha256 of
    its version-relative entries (``list_sha256``), the sha256 of probe_files.json, and every
    probe_files.json sha256 that names the same list (the file itself and the earlier file of
    the same list that subset.json records, legacy.sha256['samples/probe_files.json'])."""
    pj = ref.probe_file
    if not pj.is_file():
        raise SystemExit(f"no probe set at {pj}: build the z-shift subset first "
                         f"(ml-lidar-lai-subset build --version {ref.version} --subset {ref.subset})")
    files = L.read_list_file(pj, ref=ref)["files"]["test"]
    rel = [ref.relativize(f) for f in files]
    sha = _sha256(pj)
    same = {sha}
    if ref.subset_json.is_file():
        legacy = (json.loads(ref.subset_json.read_text()).get("legacy") or {}).get("sha256") or {}
        if legacy.get("samples/probe_files.json"):
            same.add(str(legacy["samples/probe_files.json"]))
    return {"file": pj, "files": files, "list_sha256": L.list_sha256(rel), "file_sha256": sha,
            "same_list_file_sha256": sorted(same), "dataset": f"{ref.version}/{ref.subset}"}


def probe_set_of(done: dict, ident: dict | None) -> str | None:
    """The probe list a done.json was made from, as the list sha256 when it can be told (its
    own probe_list_sha256, or a probe_files.json sha256 of this subset's list), else its raw
    probe_files_sha256 (another probe set)."""
    if done.get("probe_list_sha256"):
        return str(done["probe_list_sha256"])
    if ident is not None and done.get("probe_files_sha256") in ident["same_list_file_sha256"]:
        return ident["list_sha256"]
    return done.get("probe_files_sha256")


def _probe_done(out: Path, m: tg.Method, ident: dict) -> bool:
    done = out / "done.json"
    if not done.is_file() or m.model_file is None or not m.model_file.is_file():
        return False
    d = json.loads(done.read_text())
    return probe_set_of(d, ident) == ident["list_sha256"] \
        and done.stat().st_mtime > m.model_file.stat().st_mtime


def _probe_ckpt(m: tg.Method, ref: L.DatasetRef, part: Path) -> dict:
    """The synthetic evaluation of training.evaluate on probe_files.json, model as trained."""
    from ml_lidar_lai.training.evaluate import evaluate
    from ml_lidar_lai.utils.config import dump_yaml, load_run_config
    run_cfg, run_dir = load_run_config(m.model_file)
    cfg = copy.deepcopy(run_cfg)
    # the probe list of the subset (layout.splits_file_from_cfg: dataset + splits.output_file);
    # the run's own data location (a legacy output_root, or its dataset) is replaced
    cfg.pop("output_root", None)
    cfg["dataset"] = {"version": ref.version, "subset": ref.subset, "root": os.fspath(ref.root)}
    cfg["splits"] = dict(cfg.get("splits") or {}, output_file=L.PROBE_FILE)
    cfg["eval"] = dict(cfg.get("eval") or {}, out_subdir=str(part))   # absolute: wins
    cfg["hardware"] = dict(cfg.get("hardware") or {}, devices=[0])     # the visible GPU
    dump_yaml(cfg, part / "probe_config_resolved.yaml")
    summary = evaluate(cfg, checkpoint=str(m.model_file))
    return {"run_config": str(Path(run_dir) / "config_resolved.yaml"),
            "total": summary["total"], "n": summary["n_test_samples"]}


def _probe_rf(m: tg.Method, files: list[str], part: Path, threads: int) -> dict:
    """Random Forest on the probe files: the scoring of ml-lidar-lai-baselines."""
    from ml_lidar_lai.cli.baselines import _persist, _summarize
    from ml_lidar_lai.models.baselines import RandomForestFeatureBaseline, score_baseline
    from ml_lidar_lai.training.evaluate import _resolve_plot_opts
    from ml_lidar_lai.utils.config import load_config
    rf = RandomForestFeatureBaseline.load(m.model_file)
    rf.n_jobs = int(threads)
    rf.rf_total_.n_jobs = rf.n_jobs
    rf.rf_profile_.n_jobs = rf.n_jobs
    rows = score_baseline(rf, files)
    summary = _summarize(rows, n_test_files=len(files))
    if rf.column_cap_config.enabled:
        summary["column_cap"] = rf.column_cap_config.to_dict()
    bcfg = load_config(str(tg.REPO / m.rf_config))
    _persist(rows, summary, part, _resolve_plot_opts(bcfg))
    return {"rf_config": m.rf_config, "rf_n_jobs": int(threads), "total": summary["total"],
            "n": summary["n_test_samples"]}


def cmd_probe_eval(args) -> int:
    """One child process per model (its own CUDA context and dataloader workers);
    --in-process (internal) does the work for the single key it is given."""
    keys = list(dict.fromkeys(args.keys))
    if not args.in_process:
        failed = []
        for key in keys:
            cmd = [sys.executable, str(Path(__file__).resolve()), "probe-eval", "--keys", key,
                   "--in-process", "--series", args.series, "--probe-root", str(args.probe_root),
                   "--version", args.version, "--subset", args.subset, "--device", args.device,
                   "--rf-threads", str(args.rf_threads)] + (["--force"] if args.force else [])
            if subprocess.run(cmd, cwd=str(REPO)).returncode != 0:
                failed.append(key)
                if args.stop_on_error:
                    break
        if failed:
            print(f"[{_now()}] probe-eval FAILED for {' '.join(failed)}", flush=True)
        return 1 if failed else 0
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""          # before torch initializes CUDA
    from ml_lidar_lai.utils.logging_utils import setup_logging
    setup_logging(log_dir=None, level="INFO")
    warnings.filterwarnings("ignore", message=r".*sklearn\.utils\.parallel\.delayed")
    ref = probe_ref(args.version, args.subset)
    ident = probe_identity(ref)
    pj, files, sha = ident["file"], ident["files"], ident["file_sha256"]
    root = Path(args.probe_root).resolve()
    unknown = [k for k in keys if k not in tg.METHOD or tg.METHOD[k].kind == "plot_gap"]
    if unknown:
        raise SystemExit(f"--keys {unknown}: not a learned model of the registry")
    failed = []
    for key in keys:
        m = tg.METHOD[key]
        out = root / key
        if m.model_file is None or not m.model_file.is_file():
            print(f"[{_now()}] skip    {key}: model file missing ({m.model_file})", flush=True)
            failed.append(key)
            continue
        if _probe_done(out, m, ident) and not args.force:
            print(f"[{_now()}] skip    {key}: done (newer than its model, same probe set)",
                  flush=True)
            continue
        part = root / f".{key}.part"
        if part.exists():
            shutil.rmtree(part)
        part.mkdir(parents=True)
        t0 = time.time()
        print(f"[{_now()}] start   {key} ({m.kind}) on {len(files)} probe files -> {_rel(out)}",
              flush=True)
        try:
            info = _probe_ckpt(m, ref, part) if m.kind == "ckpt" \
                else _probe_rf(m, files, part, args.rf_threads)
        except Exception as exc:                                     # noqa: BLE001
            print(f"[{_now()}] FAILED  {key}: {exc!r}", flush=True)
            failed.append(key)
            if args.stop_on_error:
                raise
            continue
        prov = {"key": key, "label": m.label, "kind": m.kind, "tier": m.tier,
                "model_file": str(m.model_file), "model_file_sha256": _sha256(m.model_file),
                "probe_files": str(pj), "probe_files_sha256": sha, "n_files": len(files),
                "dataset": ident["dataset"], "probe_list_sha256": ident["list_sha256"],
                "device": "cpu" if m.kind == "rf" or args.device == "cpu" else args.device,
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "host": socket.gethostname(), "finished": _now(),
                "seconds": round(time.time() - t0, 1), **info}
        (part / "provenance.json").write_text(json.dumps(prov, indent=2, default=str))
        (part / "done.json").write_text(json.dumps(
            {"key": key, "finished": prov["finished"], "probe_files_sha256": sha,
             "n_files": len(files), "dataset": ident["dataset"],
             "probe_list_sha256": ident["list_sha256"]}, indent=2))
        if out.exists():
            bak = out.with_name(f"{out.name}.bak")
            if bak.exists():
                shutil.rmtree(bak)
            out.rename(bak)
        part.rename(out)
        print(f"[{_now()}] ok      {key} in {time.time() - t0:.0f} s: total MAE "
              f"{info['total']['mae']:.3f}, R2 {info['total']['r2']:.3f}", flush=True)
    return 1 if failed else 0


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")

    def score_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--series", choices=sorted(SERIES), default=DEFAULT_SERIES,
                       help="model series (default %(default)s; exp21: the v2 models, "
                            "exp22: the v2 all-stands models)")
        p.add_argument("--out", default=None,
                       help=f"default: runs/summary/<series> ({_rel(DEFAULT_OUT)} for exp18)")
        p.add_argument("--keys", nargs="+", default=None,
                       help="tier-5 keys (default: all registered, missing ones skipped)")
        p.add_argument("--compare", nargs="+", default=None, metavar="KEY",
                       help="further paper methods to score next to them (e.g. exp16c)")
        p.add_argument("--parts", nargs="+", choices=PARTS, default=None)
        p.add_argument("--pred-root", default=str(tg.DEFAULT_PRED),
                       help="mixed/coniferous predictions of the tier-5 models "
                            "(default %(default)s; the paper methods always use it)")
        p.add_argument("--probe-root", default=None,
                       help="default: the series' probe root (runs/zshift_probe; exp21: "
                            "runs/zshift_probe_v2)")
        p.add_argument("--allow-partial", action="store_true",
                       help="smoke: accept tier-5 predictions for a subset of the traps and "
                            "a test set that is a subset of the sibling's")
        p.add_argument("--require", action="store_true",
                       help="fail when a selected tier-5 model has no results")
        p.add_argument("--no-repro-check", action="store_true",
                       help="write even if a reproduction check fails (debugging only)")

    score_args(ap)
    sp = sub.add_parser("score", help="tables (default)")
    score_args(sp)
    pe = sub.add_parser("probe-eval", help="predict the probe set")
    pe.add_argument("--keys", nargs="+", required=True)
    pe.add_argument("--series", choices=sorted(SERIES), default=DEFAULT_SERIES,
                    help="model series: its default probe and z-shift roots (default %(default)s)")
    pe.add_argument("--probe-root", default=None, help="default: the series' probe root")
    pe.add_argument("--version", default=None,
                    help="dataset version of the probe set (default: the series': exp18 v1, "
                         "exp21 / exp22 v2)")
    pe.add_argument("--subset", default=None,
                    help="z-shift subset whose probe_files.json is predicted (default: the "
                         "series': foliage_max75_zshift; exp22 all_stands_zshift); the data root "
                         "is $ML_LIDAR_LAI_DATA_ROOT or REPO/data")
    pe.add_argument("--zshift-root", default=None,
                    help="deprecated: a legacy z-shift root (e.g. data/v2_foliage_max75_zshift, "
                         "mapped by the legacy name map) or a subset folder; sets --version/--subset")
    pe.add_argument("--device", choices=["cuda:0", "cpu"], default="cuda:0",
                    help="cuda:0 = the GPU in CUDA_VISIBLE_DEVICES (set it to one physical id)")
    pe.add_argument("--rf-threads", type=int, default=1,
                    help="n_jobs of a Random Forest (1 is fastest for one-sample predictions)")
    pe.add_argument("--force", action="store_true")
    pe.add_argument("--stop-on-error", action="store_true")
    pe.add_argument("--in-process", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    use_series(args.series)
    args.probe_root = args.probe_root or str(DEFAULT_PROBE_ROOT)
    if args.cmd == "probe-eval":
        if args.zshift_root:
            if args.version or args.subset:
                raise SystemExit("--zshift-root is a deprecated alias of --version/--subset; give one")
            p = os.path.abspath(args.zshift_root)
            zref = L.legacy_ref(p) if L.is_legacy_path(p) else L.ref_for_file(os.path.join(p, L.SUBSET_JSON))
            if zref is None or zref.subset is None:
                raise SystemExit(f"--zshift-root {args.zshift_root}: neither a legacy z-shift root nor "
                                 f"a subset folder <data root>/<version>/subsets/<subset>")
            if zref.root != L.data_root():
                os.environ[L.DATA_ROOT_ENV] = os.fspath(zref.root)     # the children see it too
            args.version, args.subset = zref.version, zref.subset
        args.version = args.version or DEFAULT_DATASET[0]
        args.subset = args.subset or DEFAULT_DATASET[1]
        return cmd_probe_eval(args)
    args.out = args.out or str(DEFAULT_OUT)
    return cmd_score(args)


if __name__ == "__main__":
    sys.exit(main())
