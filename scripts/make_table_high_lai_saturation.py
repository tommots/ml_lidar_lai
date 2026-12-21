#!/usr/bin/env python
"""Saturation of the LiDAR signal at high LAI, simulated on the synthetic stands (Discussion; Appendix app:high-lai,
Table tab:saturation).

Within the High-LAI season no method reproduces the differences in HDHP-LAI between the 24 reference positions
(Results, Table tab:season). This script asks how much of that follows from the weak sensitivity of the LiDAR signal at
high LAI. On the synthetic stands the labels are exact, so the correlation with LAI that a method reaches between units
whose LAI differs as much as HDHP-LAI differs between the reference positions is the most it could reach there (the
matched-spread ceiling r_sat). The real values are means over the 109 prediction columns (2 m x 2 m) of the 10.9 m
canopy cylinder, so the ceiling is computed by aggregation unit. Every number is computed from data/ and runs/.

Stages
------
columns   Return counts of the 7,573 labeled 2 m columns of the 73 synthetic stands, counted in the classified
          HELIOS++ scans with the 10 ns pulse (the scans of the v2 datasets): n_total all returns, n_g18 returns below
          1.8 m (the synthetic ground is the plane z = 0; the ECOSENSE ground returns are those below 1.8 m above the
          DTM), f_total first returns, i.e. the pulses. The column origins are prediction_origin_world of the original
          samples; label LAI, stand layout, foliation and height come from counts_synthetic.csv.gz
          (scripts/plot_point_density.py), and n_total and f_total must equal its n_ret and n_pulse.
infer     Total LAI predicted by the four trained models (Feature-MLP exp21d, Random Forest exp21b, PointNet++ exp21,
          KPConv exp21c: best.pt with config_resolved.yaml, or model.joblib) for the original columns of the 8
          validation stands, the 22 stands outside the capped training set and the 7 test stands. The file list holds
          these 37 stands, sorted, because the 16,384-point subsample of the point encoders is seeded by the position
          of the file in the list. The test stands only check the setup against runs/<run>/eval/predictions_total.csv
          (Feature-MLP and Random Forest exactly, the point encoders up to their random subsample); the analysis uses
          the stored test predictions. GPU: one card, CUDA_DEVICE_ORDER=PCI_BUS_ID, default CUDA id 2, and the card
          must sit on --gpu-bus (default C1:00.0); at most --gpu-mem-gb of it.
units     Units on the 2 m column lattice of every stand, at every placement with a stride of one column whose cells
          are all labeled: squares of 1, 3, 5, 7 and 9 columns a side, the disc of the 109 cells that touch a 10.9 m
          circle around the center of a cell (the real cylinder), and the whole stand (all labeled columns). Per
          unit: mean label LAI, mean prediction of each model (held-out stands), and L_all = -ln(ground returns / all
          returns) from the counts pooled over its columns, the quantity the gap-fraction baseline transforms (a
          correlation does not depend on the baseline's linear constants). Foliation siblings of one layout share the
          lattice to within 0.12 m, so the same placement holds the same trees.
ceiling   sensitivity_by_lai.csv    change of L_all per unit label LAI between foliation siblings (the same trees at
                                    another foliation level) at the same placement, by the mean label of the pair
                                    (0-2, 2-4, 4-6, 6-8, 8-12): pairs of adjacent foliation levels whose labels differ
                                    by at least 0.5, slope through the origin pooled over the pairs, 95 % interval from
                                    10,000 bootstrap draws of the stand layouts (none where all pairs come from one
                                    layout); at the column, the 109-cell disc and the whole stand, over all 73 stands
                                    (no model involved).
          ceiling_by_unit.csv       r_sat for units with labels 4 to 9, by unit (column, 3x3, 5x5, 7x7, 9x9, disc of
                                    109 columns), for the gap fraction (L_all) over all 73 stands and over the held-out
                                    stands, and for the four trained models over the held-out stands (stands outside
                                    the training split: 7 test, 8 validation, 22 not in the capped set), with the
                                    numbers of units, stands and stand layouts.
          ceiling_extrapolated.csv  r_sat extrapolated to the 109-column cylinder from the squares.
table     observed.csv              Pearson r of the 24 position means of HDHP-LAI and of each method in the High-LAI
                                    season, with a 95 % interval from 10,000 bootstrap draws of the positions.
          table_saturation.tex      Table tab:saturation.
          text_numbers.csv          the numbers the Discussion may quote (quantity, model, value, source).

Definitions
-----------
r_sat(sigma) = |b| sigma / sqrt(b^2 sigma^2 + sd_e^2), with b the OLS slope of the method on the label over the units
with labels 4 to 9 (every placement weighted equally) and sd_e the residual SD: the correlation the same relation gives
between units whose labels have the SD sigma. sigma is the SD of the position effects of HDHP-LAI in the High-LAI
season (two-way decomposition of the 24 x 8 positions x dates, corrected for the residual: var(position means) -
MS_residual / 8), and, as an upper bound, the SD of all 192 values; both enter rounded to three decimals (0.872 and
1.050). Intervals: 10,000 bootstrap draws of the stands (stand cluster) or of the stand layouts (layout cluster) of a
subset, the same draws for every method and unit of the subset; a draw counts when at least 2 of its stands hold units.
Extrapolation to the cylinder: whole cylinders lie in 2 held-out stands of one layout only, so sd_e^2(n) = A + B n^-g
is fitted to the squares of n = 1, 9, 25, 49 and 81 columns (sizes held by at least 2 stands), with g fitted in
[0.25, 1.5] and with g = 1, and evaluated at n = 109 with b of the largest square held by at least 3 stands; intervals
from a refit on every bootstrap draw (b of the largest square the draw holds). The table gives the cylinder directly
where at least 3 stands hold whole cylinders (the gap fraction over all stands) and extrapolated otherwise.
Log-attenuation share (text_numbers.csv): ln(r_sat) / ln(r_obs), the share of the shortfall of the observed r that the
ceiling accounts for. The intervals are Monte Carlo estimates (N_BOOT draws, the extrapolation refitted on every
EXTRAP_EVERY-th draw); the point estimates do not depend on them.

Inputs   runs/summary/point_density/counts_synthetic.csv.gz, data/v2/checks/v2_scans.json (and the scans it
         names), the subset v2/all_stands (data/v2/subsets/all_stands/samples_index.parquet, the base samples
         data/v2/samples/<stand>/<stand>__cXXX_YYY.npz), data/v2/subsets/foliage_max75_zshift/splits.json (the
         paper split; scripts/synthetic_data.py), runs/<run>/{best.pt, config_resolved.yaml, model.joblib,
         eval/predictions_total.csv}, runs/summary/exp21_23/trap_groups/all/pairs/{key}_HDHP.csv,
         runs/summary/exp21_23/discussion_checks/season_dates.csv
Outputs  runs/summary/exp21_23/high_lai_season/saturation/ (--outdir): sensitivity_by_lai.csv, ceiling_by_unit.csv,
         ceiling_extrapolated.csv, observed.csv, table_saturation.tex, text_numbers.csv; cache/ with
         column_counts_synthetic.csv.gz, predictions/<key>.csv and units.parquet

Run with the project env (about 20 min: columns under a minute with 8 processes, infer about 10 min on GPU 2 with a
peak of about 15 GB, units seconds, ceiling about 5 min, table seconds):
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 python scripts/make_table_high_lai_saturation.py all
2026-12-14: floats are written [htbp] instead of [H] (no part-empty pages; placeins keeps every float in its section).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from decimal import ROUND_HALF_UP, Decimal  # noqa: E402
from itertools import combinations  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SUM = REPO / "runs/summary/exp21_23"
TG = SUM / "trap_groups"
DC = SUM / "discussion_checks"
OUTDIR = SUM / "high_lai_season" / "saturation"
COUNTS_SYN = REPO / "runs/summary/point_density/counts_synthetic.csv.gz"
sys.path.insert(0, str(REPO / "scripts"))
import synthetic_data as SD  # noqa: E402  the synthetic datasets, read through the layout resolver

# the 73 stands of v2 (subset all_stands), the version's scan record, and the paper split (the training subset)
ALL = SD.dataset("v2/all_stands")
SCANS = SD.record(ALL.version, "v2_scans.json")
SAMPLES = ALL.kind_dir("samples")
SPLITS = SD.dataset("v2/foliage_max75_zshift").splits_file

# The paper's model order.
KEYS = {"plot_gap": "Gap fraction", "exp21d": "Feature-MLP", "exp21b": "Random Forest", "exp21": "PointNet++",
        "exp21c": "KPConv"}
RUNS = {"exp21d": "v2_foliage_max75_zshift_exp21d_feature_mlp",
        "exp21b": "v2_foliage_max75_zshift_exp21b_baselines/random_forest",
        "exp21": "v2_foliage_max75_zshift_exp21", "exp21c": "v2_foliage_max75_zshift_exp21c_kpconv"}
NEURAL = ("exp21d", "exp21", "exp21c")
STAT = {"plot_gap": "L_all", **{k: f"pred_{k}" for k in RUNS}}
# subset -> methods; the gap fraction needs no model, so it also uses the 36 training stands
SUBSETS = {"held-out": list(KEYS), "all": ["plot_gap"]}
SUBSET_TEXT = {"held-out": "held-out stands", "all": "all stands"}

CELL, GROUND_M, RADIUS_M, N_CYL = 2.0, 1.8, 10.9, 109
SQUARES = {"sq1": 1, "sq3": 3, "sq5": 5, "sq7": 7, "sq9": 9}
UNITS = [*SQUARES, "disc109"]
UNIT_TEXT = {"sq1": "column", "sq3": "3 x 3 columns", "sq5": "5 x 5 columns", "sq7": "7 x 7 columns",
             "sq9": "9 x 9 columns", "disc109": "cylinder of 109 columns", "stand": "whole stand"}
LABEL_LO, LABEL_HI = 4.0, 9.0
BINS = ((0.0, 2.0), (2.0, 4.0), (4.0, 6.0), (6.0, 8.0), (8.0, 12.0))
SENS_UNITS = ("sq1", "disc109", "stand")
MIN_GAP = 0.5                        # least label difference of a sibling pair
# Bootstrap draws, and every how many draws the extrapolation is refitted. With 10,000 draws, each refitted, the
# bounds move by about 0.01 between seeds (0.07 for the Feature-MLP, whose 9 x 9 blocks lie in 5 stands); with 2,000
# draws and every 4th refitted, by up to 0.12. The point estimates do not depend on it.
N_BOOT, N_BOOT_OBS, EXTRAP_EVERY = 10_000, 10_000, 1
MIN_STANDS_FIT, MIN_STANDS_B, MIN_STANDS_TABLE = 2, 3, 3
SEED = 20261109
CONTRASTS = ("position effects", "all observations")

NUMBERS: list[dict] = []


def note(quantity: str, value: float, source: str, model: str = "") -> None:
    NUMBERS.append(dict(quantity=quantity, model=model, value=float(value), source=source))


def rnd(x: float, digits: int = 2) -> Decimal:
    """Rounded half up from the unrounded value, as scripts/make_table_two_decimals.py does."""
    return Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)


def num(x: float, digits: int = 2) -> str:
    v = rnd(x, digits)
    return f"${v}$" if v < 0 else f"{v}"


def cache(outdir: Path) -> Path:
    p = outdir / "cache"
    p.mkdir(parents=True, exist_ok=True)
    return p


def stand_roles() -> dict[str, str]:
    """train / val / test of the paper split (capped set), 'not in capped set' for the other stands of v2/all_stands."""
    sp = json.loads(SPLITS.read_text())["stands"]
    stands = [s for s in SD.subset_stands(ALL) if (SAMPLES / s).is_dir()]
    roles = {s: k for k, v in sp.items() for s in v}
    if len(stands) != 73 or not set(roles) <= set(stands):
        raise SystemExit(f"{len(stands)} stands of {SD.name(ALL)} in {SAMPLES}, or split stands missing")
    return {s: roles.get(s, "not in capped set") for s in stands}


# --------------------------------------------------------------------------------------------------------- columns
def _count_stand(job: tuple) -> pd.DataFrame:
    """Counts of one stand's scan per labeled column (2 m cell, lower-left corner at the column origin)."""
    _, las_path, sids, origins = job
    import laspy
    own = origins.min(axis=0)
    oi = np.rint((origins[:, 0] - own[0]) / CELL).astype(np.int64)
    oj = np.rint((origins[:, 1] - own[1]) / CELL).astype(np.int64)
    ni, nj = int(oi.max()) + 1, int(oj.max()) + 1
    lut = np.full(ni * nj, -1, np.int64)
    lut[oi * nj + oj] = np.arange(len(origins))
    n = len(origins)
    acc = {k: np.zeros(n, np.int64) for k in ("n_total", "n_g18", "f_total")}
    with laspy.open(las_path) as f:
        for pts in f.chunk_iterator(5_000_000):
            x, y, z = np.asarray(pts.x), np.asarray(pts.y), np.asarray(pts.z)
            rn = np.asarray(pts.return_number)
            ci = np.floor((x - own[0]) / CELL).astype(np.int64)
            cj = np.floor((y - own[1]) / CELL).astype(np.int64)
            ok = (ci >= 0) & (ci < ni) & (cj >= 0) & (cj < nj)
            fp = np.full(len(x), -1, np.int64)
            fp[ok] = lut[ci[ok] * nj + cj[ok]]
            hit = fp >= 0
            fp, z, rn = fp[hit], z[hit], rn[hit]
            acc["n_total"] += np.bincount(fp, minlength=n)
            acc["n_g18"] += np.bincount(fp[z < GROUND_M], minlength=n)
            acc["f_total"] += np.bincount(fp[rn == 1], minlength=n)
    return pd.DataFrame({"sample_id": sids, **acc})


def cmd_columns(outdir: Path, a: argparse.Namespace) -> None:
    s = pd.read_csv(COUNTS_SYN)
    idx = SD.subset_index(ALL, columns=["sample_id", "prediction_origin_world", "augmentation"])
    idx = idx[idx["augmentation"] == "none"]
    org = {k: (float(o[0]), float(o[1])) for k, o in zip(idx["sample_id"], idx["prediction_origin_world"])}
    scans = json.loads(SCANS.read_text())["stands"]
    jobs = [(st, scans[st]["points_path"], d["sample_id"].tolist(), np.array([org[k] for k in d["sample_id"]]))
            for st, d in s.groupby("stand", sort=True)]
    jobs.sort(key=lambda j: -Path(j[1]).stat().st_size)       # largest scans first, so that the pool ends together
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("fork")) as ex:
        parts = list(ex.map(_count_stand, jobs))
    m = s.merge(pd.concat(parts, ignore_index=True), on="sample_id", how="left", validate="one_to_one")
    bad = int(((m["n_total"] != m["n_ret"]) | (m["f_total"] != m["n_pulse"])).sum())
    if bad or len(m) != 7573 or m["stand"].nunique() != 73:
        raise SystemExit(f"{len(m)} columns of {m['stand'].nunique()} stands, {bad} count mismatches")
    out = m[["stand", "sample_id", "geometry", "foliage_pct", "height_m", "label_lai", "n_total", "n_g18", "f_total"]]
    out.to_csv(cache(outdir) / "column_counts_synthetic.csv.gz", index=False, float_format="%.6g")
    print(f"{len(out)} columns of {out['stand'].nunique()} stands, 0 mismatches against counts_synthetic.csv.gz, "
          f"{time.time() - t0:.0f} s")


# ----------------------------------------------------------------------------------------------------------- infer
def infer_files(roles: dict[str, str]) -> list[str]:
    out = []
    for st in sorted(s for s, r in roles.items() if r != "train"):
        out += [str(f) for f in sorted((SAMPLES / st).glob(f"{st}__c[0-9][0-9][0-9]_[0-9][0-9][0-9].npz"))]
    return out


def _gpu(a: argparse.Namespace):
    """Pin the run to one card on the expected PCI bus, with a memory cap."""
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(a.gpu))
    if os.environ["CUDA_DEVICE_ORDER"] != "PCI_BUS_ID" or os.environ["CUDA_VISIBLE_DEVICES"] != str(a.gpu):
        raise SystemExit(f"set CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={a.gpu} (or pass --gpu)")
    import torch
    props = torch.cuda.get_device_properties(0)
    q = subprocess.run(["nvidia-smi", "--query-gpu=uuid,pci.bus_id", "--format=csv,noheader"], capture_output=True,
                       text=True, check=True).stdout
    bus = {u.strip().removeprefix("GPU-"): b.strip() for u, b in (ln.split(",") for ln in q.strip().splitlines())}
    here = bus.get(str(props.uuid), "?")
    if not here.upper().endswith(a.gpu_bus.upper()):
        raise SystemExit(f"CUDA id {a.gpu} is the card on bus {here}, not {a.gpu_bus}")
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_mem_gb * 1024 ** 3 / props.total_memory), 0)
    print(f"GPU {a.gpu}: {props.name} on bus {here}, capped at {a.gpu_mem_gb} GB", flush=True)
    return torch


def _predict_neural(torch, run: str, files: list[str], batch_size: int, workers: int) -> pd.DataFrame:
    sys.path.insert(0, str(REPO / "src"))
    from ml_lidar_lai.data.dataset import FeatureConfig, OnTheFlyAug, make_loader
    from ml_lidar_lai.models import build_model, model_needs_hand_feats
    from ml_lidar_lai.models.column_cap import top_bin_min_returns_from_model_cfg
    from ml_lidar_lai.training.evaluate import collect_predictions
    from ml_lidar_lai.utils.config import load_run_config, resolve_n_z

    ckpt = REPO / "runs" / run / "best.pt"
    cfg, _ = load_run_config(ckpt)
    f = cfg["data"]["features"]
    feat = FeatureConfig(
        use_xyz=bool(f["use_xyz"]), use_number_of_returns=bool(f.get("use_number_of_returns", False)),
        use_return_number=bool(f.get("use_return_number", False)),
        use_handcrafted=bool(f.get("use_handcrafted", False)) or model_needs_hand_feats(cfg["model"]),
        handcrafted_use_n_returns=bool(f.get("handcrafted_use_n_returns", True)),
        top_bin_min_returns=top_bin_min_returns_from_model_cfg(cfg["model"]))
    loader = make_loader(files, batch_size=batch_size, num_workers=workers, shuffle=False, pin_memory=True,
                         n_points_per_sample=int(cfg["data"]["n_points_per_sample"]),
                         point_sampling=str(cfg["eval"]["point_sampling"]), features=feat, aug=OnTheFlyAug(),
                         seed=int(cfg.get("seed", 1337)))
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    model = build_model(cfg["model"], n_z=resolve_n_z(cfg)).to(dev)
    sd = torch.load(str(ckpt), map_location=dev, weights_only=True)["model"]
    model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in sd.items()}, strict=True)
    rows = collect_predictions(model, loader, dev)
    del model, loader
    torch.cuda.empty_cache()
    return pd.DataFrame({k: rows[k] for k in ("stand_id", "sample_id", "gt_total", "pred_total")})


def _predict_rf(run: str, files: list[str], jobs: int) -> pd.DataFrame:
    sys.path.insert(0, str(REPO / "src"))
    import joblib

    from ml_lidar_lai.models.baselines import score_baseline
    model = joblib.load(REPO / "runs" / run / "model.joblib")
    for est in (model.rf_total_, model.rf_profile_):
        est.n_jobs = jobs
    rows = score_baseline(model, [Path(f) for f in files])
    return pd.DataFrame({k: rows[k] for k in ("stand_id", "sample_id", "gt_total", "pred_total")})


def cmd_infer(outdir: Path, a: argparse.Namespace) -> None:
    roles = stand_roles()
    files = infer_files(roles)
    print(f"{len(files)} files from {sum(r != 'train' for r in roles.values())} stands: "
          + ", ".join(f"{k} {sum(r == k for r in roles.values())}" for k in ("val", "not in capped set", "test")))
    torch = _gpu(a) if any(k in NEURAL for k in a.models) else None
    pdir = cache(outdir) / "predictions"
    pdir.mkdir(exist_ok=True)
    for key in a.models:
        t0 = time.time()
        if key in NEURAL:
            torch.cuda.reset_peak_memory_stats(0)
            df = _predict_neural(torch, RUNS[key], files, a.batch_size, max(a.workers - 1, 0))
            mem = f", peak GPU memory {torch.cuda.max_memory_reserved(0) / 1024 ** 3:.1f} GB"
        else:
            df, mem = _predict_rf(RUNS[key], files, a.workers), ""
        df["source"] = df["stand_id"].map(roles)
        df.to_csv(pdir / f"{key}.csv", index=False, float_format="%.6g")
        st = pd.read_csv(REPO / "runs" / RUNS[key] / "eval" / "predictions_total.csv")
        c = df[df["source"] == "test"].merge(st[["sample_id", "gt_total", "pred_total"]], on="sample_id",
                                              suffixes=("", "_stored"))
        d = (c["pred_total"] - c["pred_total_stored"]).abs()
        print(f"{key}: {len(df)} predictions in {time.time() - t0:.0f} s{mem}; test check on {len(c)} columns: "
              f"labels equal {np.allclose(c['gt_total'], c['gt_total_stored'], atol=1e-4)}, |pred - stored| median "
              f"{d.median():.4f}, max {d.max():.4f}, r {np.corrcoef(c['pred_total'], c['pred_total_stored'])[0, 1]:.5f}",
              flush=True)


# ----------------------------------------------------------------------------------------------------------- units
def disc_mask(r: float = RADIUS_M, half: float = CELL / 2, stride: float = CELL) -> np.ndarray:
    """Cells of the lattice that touch a circle of radius r around the center of a cell."""
    k = int((r + half) // stride) + 1
    c = stride * np.arange(-k, k + 1)
    dx = np.maximum(np.abs(c)[:, None] - half, 0.0)
    dy = np.maximum(np.abs(c)[None, :] - half, 0.0)
    m = dx ** 2 + dy ** 2 <= r ** 2
    rows, cols = np.where(m.any(1))[0], np.where(m.any(0))[0]
    return m[rows.min():rows.max() + 1, cols.min():cols.max() + 1]


def _grid(h: int, w: int, ci: np.ndarray, cj: np.ndarray, v: np.ndarray) -> np.ndarray:
    g = np.full((h, w), np.nan)
    g[ci, cj] = v
    return g


def _unit(name: str, m: np.ndarray, cell: tuple, lab: np.ndarray, preds: dict, counts: dict, meta: dict,
          a: int, b: int) -> dict:
    def sel(g):
        return g[cell][m]
    n_tot, n_g = float(np.sum(sel(counts["n_total"]))), float(np.sum(sel(counts["n_g18"])))
    out = dict(shape=name, n_cols=int(m.sum()), a=a, b=b, label=float(np.mean(sel(lab))), **meta, n_total=n_tot,
               n_g18=n_g, L_all=-np.log(max(n_g / n_tot, 1e-5)))
    for c, g in preds.items():
        v = sel(g)
        out[c] = float(np.mean(v)) if np.isfinite(v).all() else np.nan
    return out


def stored_test_originals(run: str) -> pd.DataFrame:
    """Test predictions of runs/<run>/eval/predictions_total.csv, original columns only (no rotated or thinned copy)."""
    p = pd.read_csv(REPO / "runs" / run / "eval" / "predictions_total.csv")
    keep = [re.fullmatch(re.escape(st) + r"__c\d{3}_\d{3}", sid) is not None
            for st, sid in zip(p["stand_id"], p["sample_id"])]
    p = p[keep]
    if len(p) != 490:
        raise SystemExit(f"{run}: {len(p)} original test columns, expected 490")
    return p[["sample_id", "gt_total", "pred_total"]]


def cmd_units(outdir: Path, a: argparse.Namespace) -> None:
    s = pd.read_csv(cache(outdir) / "column_counts_synthetic.csv.gz")
    roles = stand_roles()
    s["role"] = s["stand"].map(roles)
    ij = s["sample_id"].str.extract(r"__c(\d{3})_(\d{3})$").astype(int)
    s["i"], s["j"] = ij[0], ij[1]
    for key, run in RUNS.items():
        q = pd.read_csv(cache(outdir) / "predictions" / f"{key}.csv")
        q = q[q["source"] != "test"][["sample_id", "gt_total", "pred_total"]]
        allp = pd.concat([stored_test_originals(run), q], ignore_index=True)
        if allp["sample_id"].duplicated().any():
            raise SystemExit(f"{key}: duplicated predictions")
        m = s[["sample_id", "label_lai"]].merge(allp, on="sample_id", how="left")
        ok = m["pred_total"].notna()
        if not (np.abs(m.loc[ok, "gt_total"] - m.loc[ok, "label_lai"]) < 1e-3).all():
            raise SystemExit(f"{key}: labels of the predictions differ from counts_synthetic.csv.gz")
        s[f"pred_{key}"] = m["pred_total"].to_numpy()
        held = s["role"] != "train"
        if s.loc[held, f"pred_{key}"].isna().any() or s.loc[~held, f"pred_{key}"].notna().any():
            raise SystemExit(f"{key}: predictions do not cover exactly the held-out columns")
    shapes = {name: np.ones((k, k), bool) for name, k in SQUARES.items()}
    shapes["disc109"] = disc_mask()
    if shapes["disc109"].sum() != N_CYL:
        raise SystemExit(f"disc of {shapes['disc109'].sum()} cells")
    pk = [f"pred_{k}" for k in RUNS]
    rows = []
    for stand, d in s.groupby("stand"):
        i0, j0 = d["i"].min(), d["j"].min()
        if ((d["i"] - i0) % 2).any() or ((d["j"] - j0) % 2).any():
            raise SystemExit(f"{stand}: columns off the 2 m lattice")
        ci, cj = ((d["i"] - i0) // 2).to_numpy(), ((d["j"] - j0) // 2).to_numpy()
        h_, w_ = ci.max() + 1, cj.max() + 1
        lab = _grid(h_, w_, ci, cj, d["label_lai"].to_numpy(np.float64))
        preds = {c: _grid(h_, w_, ci, cj, d[c].to_numpy(np.float64)) for c in pk}
        counts = {c: _grid(h_, w_, ci, cj, d[c].to_numpy(np.float64)) for c in ("n_total", "n_g18")}
        meta = dict(stand=stand, geometry=d["geometry"].iloc[0], role=d["role"].iloc[0],
                    height_m=float(d["height_m"].iloc[0]), foliage_pct=float(d["foliage_pct"].iloc[0]))
        labelled = np.isfinite(lab)
        for name, m in shapes.items():
            h, w = m.shape
            for ia in range(h_ - h + 1):
                for jb in range(w_ - w + 1):
                    if labelled[ia:ia + h, jb:jb + w][m].all():
                        rows.append(_unit(name, m, (slice(ia, ia + h), slice(jb, jb + w)), lab, preds, counts, meta,
                                          ia, jb))
        if labelled.sum() >= 9:
            rows.append(_unit("stand", labelled, (slice(None), slice(None)), lab, preds, counts, meta, -1, -1))
    u = pd.DataFrame(rows)
    u.to_parquet(cache(outdir) / "units.parquet", index=False)
    held = u[u["role"] != "train"]
    print(pd.concat([u.groupby("shape").agg(units=("label", "size"), stands=("stand", "nunique")),
                     held.groupby("shape").agg(held_out_units=("label", "size"), held_out_stands=("stand", "nunique"))],
                    axis=1).fillna(0).astype(int).to_string())
    print(f"wrote {cache(outdir) / 'units.parquet'} ({len(u)} units)")


# --------------------------------------------------------------------------------------------------------- ceiling
def high_dates() -> list[str]:
    s = pd.read_csv(DC / "season_dates.csv")
    out = sorted(s.loc[s["season"] == "High-LAI season", "date"])
    if len(out) != 8:
        raise SystemExit(f"{len(out)} dates in the High-LAI season")
    return out


def pairs_high(key: str) -> pd.DataFrame:
    p = pd.read_csv(TG / "all" / "pairs" / f"{key}_HDHP.csv")
    p = p[p["date"].isin(high_dates())]
    if len(p) != 192 or p["lt"].nunique() != 24:
        raise SystemExit(f"{key}: {len(p)} pairs in the High-LAI season")
    return p


def contrast() -> dict:
    """Between-position contrast of HDHP-LAI in the High-LAI season (two-way decomposition positions x dates)."""
    w = pairs_high("plot_gap").pivot(index="lt", columns="date", values="HDHP_sub").to_numpy(np.float64)
    if np.isnan(w).any():
        raise SystemExit("incomplete positions x dates matrix")
    mu = w.mean()
    pos, dat = w.mean(1) - mu, w.mean(0) - mu
    e = w - mu - pos[:, None] - dat[None, :]
    npos, nd = w.shape
    ms_res = (e ** 2).sum() / ((npos - 1) * (nd - 1))
    sd_pos = float(np.sqrt(max(pos.var(ddof=1) - ms_res / nd, 0.0)))
    sd_all = float(w.std(ddof=1))
    return {"sd_position_effects": sd_pos, "sd_position_means_ddof1": float(w.mean(1).std(ddof=1)),
            "sd_position_means_ddof0": float(w.mean(1).std(ddof=0)), "sd_all_observations": sd_all,
            "sigma": dict(zip(CONTRASTS, (round(sd_pos, 3), round(sd_all, 3))))}


def suff(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.array([len(x), x.sum(), y.sum(), (x * x).sum(), (x * y).sum(), (y * y).sum()], np.float64)


def rsat_from(S: np.ndarray, sigmas: list[float]):
    """Sums [..., 6] (n, sx, sy, sxx, sxy, syy) -> slope b, residual SD, r of the units, r_sat per sigma."""
    n, sx, sy, sxx, sxy, syy = np.moveaxis(S, -1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        cxx = sxx - sx * sx / n
        cxy = sxy - sx * sy / n
        cyy = syy - sy * sy / n
        b = cxy / cxx
        res = np.maximum(cyy - b * cxy, 0.0) / n
        r = cxy / np.sqrt(cxx * cyy)
        rs = [np.abs(b) * s / np.sqrt(b * b * s * s + res) for s in sigmas]
    return b, np.sqrt(res), r, rs


def _fit(n: np.ndarray, e2: np.ndarray, exponent: str) -> tuple[float, float, float]:
    """sd_e^2(n) = A + B n^-g with g = 1 or g fitted in [0.25, 1.5]."""
    if exponent == "1":
        coef, *_ = np.linalg.lstsq(np.c_[np.ones_like(n), 1.0 / n], e2, rcond=None)
        return max(coef[0], 0.0), max(coef[1], 0.0), 1.0

    def f(p):
        return (p[0] + p[1] * n ** (-p[2]) - e2) / max(e2.mean(), 1e-9)
    p0 = [max(e2.min() * 0.8, 1e-6), max(e2.max() - e2.min(), 1e-6), 0.8]
    r = least_squares(f, p0, bounds=([0, 0, 0.25], [np.inf, np.inf, 1.5]))
    return r.x[0], r.x[1], r.x[2]


def boot_weights(rng: np.random.Generator, stands: list[str], layout_of: dict) -> dict:
    """Bootstrap weights per stand: draws of the stands, and draws of the layouts carried to their stands."""
    lays = sorted(set(layout_of[s] for s in stands))
    li = np.array([lays.index(layout_of[s]) for s in stands])
    ws = rng.multinomial(len(stands), np.ones(len(stands)) / len(stands), size=N_BOOT).astype(float)
    wl = rng.multinomial(len(lays), np.ones(len(lays)) / len(lays), size=N_BOOT).astype(float)[:, li]
    return {"stand": ws, "layout": wl}


def ceiling_stat(us: pd.DataFrame, stat: str, stands: list[str], weights: dict, sigmas: list[float]):
    """r_sat of one method by unit over one subset, its bootstrap intervals and the draws for the extrapolation."""
    base = us[us["label"].between(LABEL_LO, LABEL_HI) & us[stat].notna()]
    sidx = {s: k for k, s in enumerate(stands)}
    recs, draws = {}, {}
    for sh in UNITS:
        d = base[base["shape"] == sh]
        P = np.zeros((len(stands), 6))
        for st, g in d.groupby("stand"):
            P[sidx[st]] = suff(g["label"].to_numpy(), g[stat].to_numpy())
        ns = int((P[:, 0] > 0).sum())
        rec = dict(unit=sh, n_columns=int(d["n_cols"].median()) if len(d) else np.nan, n_units=len(d), n_stands=ns,
                   n_layouts=d["geometry"].nunique())
        recs[sh] = rec
        if ns == 0 or len(d) < 4:
            continue
        b, sd_e, r, rs = rsat_from(P.sum(0), sigmas)
        rec |= dict(label_sd=d["label"].std(), r_units=r, slope=b, sd_resid=sd_e, r_sat=list(rs))
        for cl, W in weights.items():
            bb, ee, _, rss = rsat_from(W @ P, sigmas)
            ok = np.isfinite(rss[0]) & ((W @ (P[:, 0] > 0).astype(float)) >= 2)
            rec[f"ci_{cl}"] = [(np.nanpercentile(v[ok], 2.5), np.nanpercentile(v[ok], 97.5)) if ok.sum() > 20
                               else (np.nan, np.nan) for v in rss]
            draws[(cl, sh)] = (bb, ee, ok)
    return recs, draws


def extrapolate(recs: dict, draws: dict, sigmas: list[float]) -> list[dict]:
    """r_sat at n = 109 columns from the squares (sizes held by at least 2 stands, b of the largest with 3)."""
    pt = [(k * k, recs[sh]["slope"], recs[sh]["sd_resid"], recs[sh]["n_stands"], sh) for sh, k in SQUARES.items()
          if np.isfinite(recs[sh].get("slope", np.nan)) and recs[sh]["n_stands"] >= MIN_STANDS_FIT]
    if len(pt) < 3:
        return []
    n_arr = np.array([p[0] for p in pt], float)
    b_arr = np.array([p[1] for p in pt])
    e_arr = np.array([p[2] for p in pt]) ** 2
    big = np.where(np.array([p[3] for p in pt]) >= MIN_STANDS_B)[0]
    j = big[-1] if len(big) else len(pt) - 1
    b_use, n_b = b_arr[j], n_arr[j]
    shs = [p[4] for p in pt]
    out = []
    for exponent in ("fitted", "1"):
        A, Bc, g = _fit(n_arr, e_arr, exponent)
        e109 = max(A + Bc * float(N_CYL) ** (-g), 0.0)
        rec = dict(exponent=exponent, sizes=",".join(str(int(v)) for v in n_arr), n_columns_b=int(n_b), slope=b_use,
                   A=A, B=Bc, g=g, sd_resid_109=np.sqrt(e109),
                   r_sat=[abs(b_use) * s / np.sqrt(b_use ** 2 * s * s + e109) for s in sigmas])
        for cl in ("stand", "layout"):
            bs: list[list[float]] = [[] for _ in sigmas]
            for i in range(0, len(draws[(cl, shs[0])][0]), EXTRAP_EVERY):
                nn, ee, bbv = [], [], []
                for sh in shs:
                    bb, e, ok = draws[(cl, sh)]
                    if ok[i] and np.isfinite(bb[i]):
                        nn.append(SQUARES[sh] ** 2)
                        ee.append(e[i] ** 2)
                        bbv.append(bb[i])
                if len(nn) < 3:
                    continue
                Ai, Bi, gi = _fit(np.array(nn, float), np.array(ee), exponent)
                bi = bbv[-1]
                for k, s in enumerate(sigmas):
                    bs[k].append(abs(bi) * s / np.sqrt(bi ** 2 * s * s + max(Ai + Bi * float(N_CYL) ** (-gi), 0.0)))
            rec[f"ci_{cl}"] = [(np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) > 20 else (np.nan, np.nan)
                               for v in bs]
            rec[f"n_fits_{cl}"] = len(bs[0])
        out.append(rec)
    return out


def _long(rec: dict, sigmas: dict, keep: list[str]) -> list[dict]:
    """One row per contrast from a record with r_sat and intervals per sigma."""
    rows = []
    for k, (cname, s) in enumerate(sigmas.items()):
        row = {c: rec.get(c, np.nan) for c in keep} | dict(contrast=cname, sigma=s)
        if "r_sat" in rec:
            row |= dict(r_sat=rec["r_sat"][k], r_sat_lo_stand=rec["ci_stand"][k][0],
                        r_sat_hi_stand=rec["ci_stand"][k][1], r_sat_lo_layout=rec["ci_layout"][k][0],
                        r_sat_hi_layout=rec["ci_layout"][k][1])
        rows.append(row)
    return rows


def sibling_slopes(u: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for sh in SENS_UNITS:
        d = u[u["shape"] == sh]
        pp = []
        for (geo, ia, jb), g in d.groupby(["geometry", "a", "b"], sort=True):
            g = g.sort_values("foliage_pct")
            fol, lab, L = g["foliage_pct"].to_numpy(), g["label"].to_numpy(), g["L_all"].to_numpy()
            for i, j in combinations(range(len(g)), 2):
                if lab[j] - lab[i] < MIN_GAP:
                    continue
                pp.append(dict(geometry=geo, a=ia, b=jb, l1=lab[i], l2=lab[j], d_L=L[j] - L[i],
                               adjacent=not np.any((fol > fol[i]) & (fol < fol[j]))))
        pp = pd.DataFrame(pp)
        pp["mid"], pp["dl"] = 0.5 * (pp["l1"] + pp["l2"]), pp["l2"] - pp["l1"]
        for lo, hi in BINS:
            top = pp["mid"] <= hi if hi == BINS[-1][1] else pp["mid"] < hi
            q = pp[pp["adjacent"] & (pp["mid"] >= lo) & top]
            row = dict(unit=sh, unit_text=UNIT_TEXT[sh], label_bin=f"{lo:g}-{hi:g}", n_pairs=len(q),
                       n_placements=len(q.groupby(["geometry", "a", "b"])) if len(q) else 0,
                       n_layouts=q["geometry"].nunique())
            if len(q) >= 3:
                lays = sorted(q["geometry"].unique())
                li = q["geometry"].map({x: k for k, x in enumerate(lays)}).to_numpy()
                numer = np.bincount(li, weights=(q["d_L"] * q["dl"]).to_numpy(), minlength=len(lays))
                den = np.bincount(li, weights=(q["dl"] ** 2).to_numpy(), minlength=len(lays))
                wb = rng.multinomial(len(lays), np.ones(len(lays)) / len(lays), size=N_BOOT).astype(float)
                with np.errstate(invalid="ignore", divide="ignore"):
                    bb = (wb @ numer) / (wb @ den)
                one = len(lays) < 2                  # a bootstrap of one layout gives no interval
                row |= dict(mean_mid=q["mid"].mean(), mean_dl=q["dl"].mean(), slope=numer.sum() / den.sum(),
                            slope_lo=np.nan if one else np.nanpercentile(bb, 2.5),
                            slope_hi=np.nan if one else np.nanpercentile(bb, 97.5))
            rows.append(row)
    return pd.DataFrame(rows)


def cmd_ceiling(outdir: Path, a: argparse.Namespace) -> None:
    u = pd.read_parquet(cache(outdir) / "units.parquet")
    con = contrast()
    sig = con["sigma"]
    sigmas = list(sig.values())
    print(f"contrast of HDHP-LAI in the High-LAI season: SD of the position effects {con['sd_position_effects']:.4f}, "
          f"of all observations {con['sd_all_observations']:.4f}; used {sigmas}")
    # 1. sensitivity between foliation siblings (all 73 stands, no model)
    sens = sibling_slopes(u, np.random.default_rng(SEED))
    sens.to_csv(outdir / "sensitivity_by_lai.csv", index=False, float_format="%.6g")
    print(sens.round(4).to_string(index=False))
    # 2. r_sat by unit and extrapolated to the cylinder
    rows, ext = [], []
    keep = ["subset", "key", "method", "unit", "unit_text", "n_columns", "n_units", "n_stands", "n_layouts",
            "label_sd", "r_units", "slope", "sd_resid"]
    keep_e = ["subset", "key", "method", "exponent", "sizes", "n_columns_b", "slope", "A", "B", "g", "sd_resid_109",
              "n_fits_stand", "n_fits_layout"]
    for subset, keys in SUBSETS.items():
        us = u[u["shape"].isin(UNITS) & ((u["role"] != "train") if subset == "held-out" else True)]
        stands = sorted(us["stand"].unique())
        layout_of = us.groupby("stand")["geometry"].first().to_dict()
        weights = boot_weights(np.random.default_rng(SEED), stands, layout_of)     # same draws for every method
        for key in keys:
            recs, draws = ceiling_stat(us, STAT[key], stands, weights, sigmas)
            ident = dict(subset=subset, key=key, method=KEYS[key])
            for sh in UNITS:
                rows += _long(ident | dict(unit_text=UNIT_TEXT[sh]) | recs[sh], sig, keep)
            for rec in extrapolate(recs, draws, sigmas):
                ext += _long(ident | rec, sig, keep_e)
    cu, ce = pd.DataFrame(rows), pd.DataFrame(ext)
    cu.to_csv(outdir / "ceiling_by_unit.csv", index=False, float_format="%.6g")
    ce.to_csv(outdir / "ceiling_extrapolated.csv", index=False, float_format="%.6g")
    pd.set_option("display.width", 250)
    show = ["subset", "method", "unit", "n_units", "n_stands", "n_layouts", "r_sat", "r_sat_lo_stand",
            "r_sat_hi_stand", "r_sat_lo_layout", "r_sat_hi_layout"]
    print(cu[cu["contrast"] == CONTRASTS[0]][show].round(3).to_string(index=False))
    print(ce[ce["contrast"] == CONTRASTS[0]][["subset", "method", "exponent", "g", "r_sat", "r_sat_lo_stand",
                                                    "r_sat_hi_stand", "r_sat_lo_layout", "r_sat_hi_layout"]]
          .round(3).to_string(index=False))


# ----------------------------------------------------------------------------------------------------------- table
def rowcorr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson r of each row pair of two (draws, n) arrays."""
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))


def observed() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows, draw = [], None
    for key, name in KEYS.items():
        pm = pairs_high(key).groupby("lt")[["model_LAI", "HDHP_sub"]].mean()
        x, y = pm["model_LAI"].to_numpy(), pm["HDHP_sub"].to_numpy()
        if draw is None:                     # the same draws of the positions for every method
            draw = rng.integers(0, len(x), size=(N_BOOT_OBS, len(x)))
        br = rowcorr(x[draw], y[draw])
        rows.append(dict(key=key, method=name, n_positions=len(x), n_dates=8, r=np.corrcoef(x, y)[0, 1],
                         r_lo=np.nanpercentile(br, 2.5), r_hi=np.nanpercentile(br, 97.5),
                         spearman=spearmanr(x, y).statistic))
    return pd.DataFrame(rows)


def cmd_table(outdir: Path, a: argparse.Namespace) -> None:
    con = contrast()
    ob = observed()
    ob.to_csv(outdir / "observed.csv", index=False, float_format="%.6g")
    print(ob.round(3).to_string(index=False))
    cu = pd.read_csv(outdir / "ceiling_by_unit.csv")
    ce = pd.read_csv(outdir / "ceiling_extrapolated.csv")
    cu, ce = cu[cu["contrast"] == CONTRASTS[0]], ce[ce["contrast"] == CONTRASTS[0]]
    sens = pd.read_csv(outdir / "sensitivity_by_lai.csv")
    src_o, src_u, src_e, src_s = ("high_lai_season/saturation/" + f for f in
                                  ("observed.csv", "ceiling_by_unit.csv", "ceiling_extrapolated.csv",
                                   "sensitivity_by_lai.csv"))
    ob = ob.set_index("key")

    def unit(subset: str, key: str, sh: str) -> pd.Series:
        return cu[(cu["subset"] == subset) & (cu["key"] == key) & (cu["unit"] == sh)].iloc[0]

    def extr(subset: str, key: str, exponent: str) -> pd.Series:
        return ce[(ce["subset"] == subset) & (ce["key"] == key) & (ce["exponent"].astype(str) == exponent)].iloc[0]

    def iv(lo: float, hi: float) -> str:
        return rf"{{\footnotesize {num(lo)} to {num(hi)}}}"

    # ---- text numbers
    src_p = "trap_groups/all/pairs/plot_gap_HDHP.csv, High-LAI dates of discussion_checks/season_dates.csv"
    note("SD of the position effects of HDHP-LAI, High-LAI season", con["sd_position_effects"], src_p)
    note("SD of the position means of HDHP-LAI, High-LAI season (ddof 1)", con["sd_position_means_ddof1"], src_p)
    note("SD of HDHP-LAI over the 192 pairs, High-LAI season (ddof 1)", con["sd_all_observations"], src_p)
    note("contrast sigma used for r_sat (SD of the position effects, three decimals)", con["sigma"][CONTRASTS[0]], src_p)
    for key in KEYS:
        o = ob.loc[key]
        note("observed r of the position means, High-LAI season", o["r"], src_o, key)
        note("observed r of the position means, 95 % interval low", o["r_lo"], src_o, key)
        note("observed r of the position means, 95 % interval high", o["r_hi"], src_o, key)
    for subset, keys in SUBSETS.items():
        for key in keys:
            for sh in ("sq1", "sq9", "disc109"):
                x = unit(subset, key, sh)
                if not np.isfinite(x["r_sat"]):
                    continue
                q = f"r_sat, {UNIT_TEXT[sh]}, {SUBSET_TEXT[subset]}"
                if sh == "disc109":
                    if x["n_stands"] < MIN_STANDS_TABLE:
                        continue
                    q = f"r_sat, cylinder of 109 columns, direct, {SUBSET_TEXT[subset]}"
                note(q, x["r_sat"], src_u, key)
                note(q + ", 95 % interval low (stands)", x["r_sat_lo_stand"], src_u, key)
                note(q + ", 95 % interval high (stands)", x["r_sat_hi_stand"], src_u, key)
                if sh == "disc109":
                    note(q + ", 95 % interval low (layouts)", x["r_sat_lo_layout"], src_u, key)
                    note(q + ", 95 % interval high (layouts)", x["r_sat_hi_layout"], src_u, key)
                    for c in ("n_units", "n_stands", "n_layouts"):
                        note(f"{q}, {c.removeprefix('n_')}", x[c], src_u, key)
            for exponent, etext in (("fitted", "fitted exponent"), ("1", "exponent 1")):
                e = extr(subset, key, exponent)
                q = f"r_sat, cylinder of 109 columns, extrapolated with {etext}, {SUBSET_TEXT[subset]}"
                note(q, e["r_sat"], src_e, key)
                note(q + ", 95 % interval low (stands)", e["r_sat_lo_stand"], src_e, key)
                note(q + ", 95 % interval high (stands)", e["r_sat_hi_stand"], src_e, key)
    # log-attenuation shares at the cylinder, each method against its own observed r
    gd = unit("all", "plot_gap", "disc109")
    note("share ln(r_sat) / ln(r_obs), cylinder direct, all stands", np.log(gd["r_sat"]) / np.log(ob.loc["plot_gap", "r"]),
         f"{src_u}, {src_o}", "plot_gap")
    for key in RUNS:
        for exponent, etext in (("fitted", "fitted exponent"), ("1", "exponent 1")):
            e = extr("held-out", key, exponent)
            note(f"share ln(r_sat) / ln(r_obs), cylinder extrapolated with {etext}, held-out stands",
                 np.log(e["r_sat"]) / np.log(ob.loc[key, "r"]), f"{src_e}, {src_o}", key)
    for sh in SENS_UNITS:
        sl = sens[sens["unit"] == sh].set_index("label_bin")
        for b in ("0-2", "6-8"):
            if not np.isfinite(sl.loc[b, "slope"]):         # e.g. no whole stand pair at mean label 0-2
                continue
            q = f"change of -ln(ground/all returns) per LAI unit between foliation siblings, mean label {b}, {UNIT_TEXT[sh]}"
            note(q, sl.loc[b, "slope"], src_s)
            if np.isfinite(sl.loc[b, "slope_lo"]):
                note(q + ", 95 % interval low", sl.loc[b, "slope_lo"], src_s)
                note(q + ", 95 % interval high", sl.loc[b, "slope_hi"], src_s)
            for c in ("n_pairs", "n_placements", "n_layouts"):
                note(f"{q}, {c.removeprefix('n_')}", sl.loc[b, c], src_s)
        ratio = sl.loc["0-2", "slope"] / sl.loc["6-8", "slope"]
        if np.isfinite(ratio):
            note(f"ratio of the sibling slopes at mean label 0-2 and 6-8, {UNIT_TEXT[sh]}", ratio, src_s)

    # ---- table
    lines = [r"\begin{table}[htbp]", r"  \centering", r"  \small",
             r"  \caption{Correlation with LAI at the standard deviation of HDHP-LAI between the reference positions in "
             r"the High-LAI season, observed between the means of the $24$ reference positions against HDHP-LAI and simulated "
             r"with exact "
             r"labels on synthetic stands not used in training (gap fraction: all stands), by aggregation unit. For the "
             r"cylinder of $109$ columns, the gap fraction is simulated directly and the trained models are "
             r"extrapolated from the square units, with a fitted exponent and with exponent~$1$. Second line: "
             r"$95$\,\% interval from a bootstrap of the positions (observed) and of the stands (simulated).}",
             "  % source: runs/summary/exp21_23/high_lai_season/saturation/observed.csv, ceiling_by_unit.csv and "
             "ceiling_extrapolated.csv (contrast 'position effects'), from scripts/make_table_high_lai_saturation.py table",
             r"  \label{tab:saturation}", r"  \resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
             r"  \begin{tabular}{lccccc}", r"    \toprule",
             r"    & & \multicolumn{4}{c}{Simulated} \\", r"    \cmidrule(lr){3-6}",
             r"    & & & & \multicolumn{2}{c}{Cylinder ($109$ columns)} \\", r"    \cmidrule(lr){5-6}",
             r"    Model & Observed & $1$ column & $9 \times 9$ columns & fitted exponent & exponent~$1$ \\",
             r"    \midrule"]
    for k, (key, name) in enumerate(KEYS.items()):
        subset = "all" if key == "plot_gap" else "held-out"
        o, c1, c9, cyl = ob.loc[key], unit(subset, key, "sq1"), unit(subset, key, "sq9"), unit(subset, key, "disc109")
        for c in (c1, c9):
            if c["n_stands"] < MIN_STANDS_TABLE:
                raise SystemExit(f"{key} {c['unit']}: {c['n_stands']} stands")
        if k:
            lines.append(r"    \addlinespace[3pt]")
        first = f"    {name} & {num(o['r'])} & {num(c1['r_sat'])} & {num(c9['r_sat'])} & "
        second = f"    & {iv(o['r_lo'], o['r_hi'])} & {iv(c1['r_sat_lo_stand'], c1['r_sat_hi_stand'])} & " \
                 f"{iv(c9['r_sat_lo_stand'], c9['r_sat_hi_stand'])} & "
        if cyl["n_stands"] >= MIN_STANDS_TABLE:
            first += rf"\multicolumn{{2}}{{c}}{{{num(cyl['r_sat'])}}} \\"
            second += rf"\multicolumn{{2}}{{c}}{{{iv(cyl['r_sat_lo_stand'], cyl['r_sat_hi_stand'])}}} \\"
        else:
            ef, e1 = extr(subset, key, "fitted"), extr(subset, key, "1")
            first += f"{num(ef['r_sat'])} & {num(e1['r_sat'])} \\\\"
            second += f"{iv(ef['r_sat_lo_stand'], ef['r_sat_hi_stand'])} & {iv(e1['r_sat_lo_stand'], e1['r_sat_hi_stand'])} \\\\"
        lines += [first, second]
    lines += [r"    \bottomrule", r"  \end{tabular}}", r"\end{table}"]
    (outdir / "table_saturation.tex").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))


COMMANDS = {"columns": cmd_columns, "infer": cmd_infer, "units": cmd_units, "ceiling": cmd_ceiling, "table": cmd_table}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=[*COMMANDS, "all"])
    ap.add_argument("--outdir", type=Path, default=OUTDIR)
    ap.add_argument("--workers", type=int, default=8, help="processes for columns, threads of the Random Forest; "
                    "the point loaders use one fewer worker process")
    ap.add_argument("--models", nargs="+", default=list(RUNS), choices=list(RUNS), help="infer: models to run")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--gpu", type=int, default=2, help="infer: CUDA id under CUDA_DEVICE_ORDER=PCI_BUS_ID")
    ap.add_argument("--gpu-bus", default="C1:00.0", help="infer: PCI bus the card must sit on")
    ap.add_argument("--gpu-mem-gb", type=float, default=20.0, help="infer: cap of the GPU memory")
    a = ap.parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    for name, fn in COMMANDS.items():
        if a.what in (name, "all"):
            print(f"== {name}", flush=True)
            fn(a.outdir, a)
    if NUMBERS:
        pd.DataFrame(NUMBERS).to_csv(a.outdir / "text_numbers.csv", index=False, float_format="%.6g")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
