#!/usr/bin/env python
"""Return counts of the 99,408 ECOSENSE prediction columns, with the ground returns kept.

Cache for scripts/make_table_discussion_checks.py (gap-fraction variants and vertical profile shape).
For every prediction column of the 24 reference positions on all 38 dates, read from the samples before
ground removal (height above ground of each return from the 0.1 m DTM of configs/ecosense.yaml):
    n_total, n_g18        all returns, returns below 1.8 m above the DTM (the ground rule of Eq. eq:gap)
    w_total, w_g18        the same, each return weighted by 1 / number of returns of its pulse
    f_total, f_g18        the same, first returns only (f_total counts the pulses)
    cnt_s_ng [25]         returns above 1.8 m per 2 m height bin, in the frame the models predict in

Input   data/validation/ecosense/samples_ext26m_cont6m_pred2m_stride2m_height50m_dtmz/samples/
        configs/ecosense.yaml (the DTM at dtm.path, which must be readable)
        runs/ecosense_profiles/exp21/ (the sample ids)
Output  runs/summary/exp21_23/discussion_checks/cache/column_return_counts.npz (--out)

Run with the project env (about 3 min with 24 workers):
    python scripts/make_table_column_return_counts.py
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

UNCUT = REPO / "data/validation/ecosense/samples_ext26m_cont6m_pred2m_stride2m_height50m_dtmz/samples"
PROFILES = REPO / "runs/ecosense_profiles"
OUT = REPO / "runs/summary/exp21_23/discussion_checks/cache/column_return_counts.npz"
N_Z, DZ, THR = 25, 2.0, 1.8
CUBES_CRS = "EPSG:25832"
CHUNK = 128
_W: dict = {}


def _zbins(z: np.ndarray) -> np.ndarray:
    k = np.clip(np.floor(z / DZ).astype(np.int64), 0, N_Z - 1)
    return np.bincount(k, minlength=N_Z)[:N_Z]


def _chunk(sids: list[str]) -> dict:
    from pyproj import Transformer
    tr = Transformer.from_crs(CUBES_CRS, _W["dtm_crs"], always_xy=True)
    n = len(sids)
    out = {k: np.zeros(n, np.int32) for k in ("n_total", "n_g18", "f_total", "f_g18")}
    out |= {k: np.zeros(n, np.float32) for k in ("w_total", "w_g18")}
    out["cnt_s_ng"] = np.zeros((n, N_Z), np.int32)
    for i, sid in enumerate(sids):
        with np.load(UNCUT / f"{sid}.npz", allow_pickle=False) as d:
            xyz, o, s = d["points_xyz"], d["prediction_origin_world"], d["prediction_size_m"]
            g0 = float(d["sample_ground_z_world"])
            le, ln = float(d["lt_easting"]), float(d["lt_northing"])
            nor, rn = d["points_n_returns"], d["points_return_number"]
        m = ((xyz[:, 0] >= o[0]) & (xyz[:, 0] < o[0] + s[0])
             & (xyz[:, 1] >= o[1]) & (xyz[:, 1] < o[1] + s[1]))
        p = xyz[m].astype(np.float64)
        xt, yt = tr.transform(le + p[:, 0], ln + p[:, 1])
        gz = _W["dtm"].sample(np.asarray(xt), np.asarray(yt)).astype(np.float64)
        ok = np.isfinite(gz)
        zagl = p[:, 2] + g0 - gz
        g, ng = ok & (zagl < THR), ok & ~(zagl < THR)
        w = 1.0 / np.maximum(nor[m].astype(np.float64), 1.0)
        first = rn[m] == 1
        out["n_total"][i], out["n_g18"][i] = p.shape[0], g.sum()
        out["w_total"][i], out["w_g18"][i] = w.sum(), w[g].sum()
        out["f_total"][i], out["f_g18"][i] = first.sum(), (first & g).sum()
        out["cnt_s_ng"][i] = _zbins(p[ng, 2])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    from ml_lidar_lai.utils.config import load_config
    from ml_lidar_lai.validation.dtm import load_dtm_from_cfg
    _W["dtm"], _W["dtm_crs"] = load_dtm_from_cfg(load_config(str(REPO / "configs" / "ecosense.yaml")))
    ids: list[str] = []
    for p in ("deciduous", "mixed_conifer"):
        with np.load(PROFILES / "exp21" / f"profiles_{p}.npz", allow_pickle=False) as z:
            ids += z["sample_id"].astype(str).tolist()
    ids = sorted(ids)
    tasks = [ids[i:i + CHUNK] for i in range(0, len(ids), CHUNK)]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("fork")) as ex:
        parts = list(ex.map(_chunk, tasks))
    merged = {k: np.concatenate([r[k] for r in parts]) for k in parts[0]}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, sample_id=np.array(ids), **merged)
    print(f"wrote {out} ({len(ids):,} columns) in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
