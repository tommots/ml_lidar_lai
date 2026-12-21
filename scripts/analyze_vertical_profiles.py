#!/usr/bin/env python
"""Vertical diagnostics of the predicted ECOSENSE LAI profiles: exp16 vs exp18 (and
exp17 vs exp20).

The two problems exp18 addresses (scripts/make_exp18_configs.py) are both vertical:
(1) models trained on synthetic labels that end at ~32 m predict almost no LAI above
~28-30 m in canopies taller than ~30 m; (2) the models put small LAI into empty bins
above the canopy. This script measures both on the real data, per model and per
(trap, date), and checks the synthetic counterpart against the truth.

exp20 is exp18 without the return channels (exp17 + z-shift data + cap). Its models
are analyzed like the exp18 ones once their model file exists (the default keys of
scripts/score_exp18.py), next to their exp17 sibling, and compared with their exp18
peer as well in vertical_deltas.csv. Without an exp20 model, vertical_deltas.csv is
not written and the figure shows the exp16/exp18 pairs only.

Per model (exp16 siblings, exp18 models) and per (trap, date) of the 24 litter traps:
    share_ge_28m, share_ge_30m  share of the predicted profile LAI at >= 28 / >= 30 m
    points_share_ge_28m/30m     the same share of the footprints' returns (reference)
    centroid_pred_m             LAI-weighted mean height of the predicted profile
    centroid_points_m           mean height of the footprints' returns
                                (both on the 2 m bin centers, z = height above the
                                sample's ground, the model's frame)
    above_cap_share, above_cap_max
                                predicted LAI above the LAI cap's top bin (highest bin
                                with >= 3 returns in the footprint column, the rule of
                                src/ml_lidar_lai/models/column_cap.py), as a share of the
                                predicted LAI and as the largest footprint value; must be
                                exactly 0 for every exp18 model (checked, exit 1 otherwise)
The Random Forest's profile comes from its profile forest (its total from a separate
forest), so for it all shares are of the profile.

Synthetic: profile error per height band of the test split (originals only) and of the
probe set (shifted test footprints), with score_exp18's band table.

Inputs (read only)
------------------
    runs/ecosense_profiles/<key>/profiles_{deciduous,mixed_conifer}.npz
        per-footprint profiles of every model (scripts/run_ecosense_profile_inference.py;
        --profiles-root for the exp18 models, e.g. a smoke rehearsal)
    the ECOSENSE cut samples of configs/ecosense.yaml (points_xyz in the sample frame,
        prediction footprint) -> read once into the point-height cache below
    runs/<run>/eval/ and --probe-root/<key>/ (synthetic test split, probe set)

Outputs (--out, default runs/summary/exp18/vertical/)
------------------------------------------------------
    vertical_per_trap_date.csv  one row per model x (trap, date)
    vertical_summary.csv        compact: per model and trap group (all, deciduous,
                                mixed_conifer), LAI-weighted over all footprints
    vertical_profile_shares.csv per model and group: share of predicted LAI and of the
                                returns per 2 m bin
    synthetic_height_bands.csv  test originals and probe, per model and height band
    vertical_deltas.csv         only when an exp20 model is analyzed: per tier-5 model,
                                compared model (exp18x: its exp16x; exp20x: its exp17x
                                sibling and its exp18x peer) and trap group, both values
                                and the difference of the vertical_summary columns
    fig_vertical_diagnostics.png  one row of four panels, exp16 light gray, exp18 dark gray
                                (with exp20: exp16/exp17 light, exp18/exp20 dark)
    cache/ecosense_footprint_heights.npz
                                model-independent, built once (--workers processes):
                                per sample_id the 25 return counts of its footprint column
                                (2 m bins, clamped like the descriptor), the return count,
                                the exact mean, 95th percentile and maximum return height;
                                extended incrementally when new samples are asked for

Run from the repo root with the project env (the first run builds the cache: it reads
the 99,408 selected samples once, ~193 GiB, mostly page cache; ~5-15 min with 24 workers):
    python scripts/analyze_vertical_profiles.py
    python scripts/analyze_vertical_profiles.py --keys exp18d --workers 32
    python scripts/analyze_vertical_profiles.py --keys exp20d   # + exp17d sibling, exp18d peer
    python scripts/analyze_vertical_profiles.py --series exp21  # the v2 models (score_exp18.py
                                                                #  --series): runs/summary/exp21/vertical/
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO / "src", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import make_table_trap_groups as tg                                # noqa: E402
import score_exp18 as sx                                           # noqa: E402

DEFAULT_OUT = sx.DEFAULT_OUT / "vertical"
DEFAULT_PROFILES = REPO / "runs" / "ecosense_profiles"
PASSES = ("deciduous", "mixed_conifer")
N_Z, DZ, MIN_RETURNS = 25, 2.0, 3
Z_CENTRES = DZ * np.arange(N_Z) + DZ / 2
CACHE_VERSION = 1
CHUNK = 256
GREYS = {"exp16": "#b3b3b3", "exp18": "#4a4a4a"}       # lighter = exp16, darker = exp18
# vertical_summary columns compared in vertical_deltas.csv (exp20 only)
DELTA_COLS = ("pred_profile_lai_mean", "share_ge_28m", "share_ge_30m", "centroid_pred_m",
              "centroid_diff_m", "above_cap_share")


# --------------------------------------------------------------------------- #
# point-height cache                                                          #
# --------------------------------------------------------------------------- #
def _heights_chunk(task: tuple[str, list[str]]) -> dict:
    """Return counts per 2 m bin of the footprint column's returns, for some samples."""
    from ml_lidar_lai.models.baselines import _z_bin_counts
    samples_dir, sids = task
    n = len(sids)
    out = {"counts": np.zeros((n, N_Z), np.int32), "n_fp": np.zeros(n, np.int32),
           "z_mean": np.full(n, np.nan, np.float32), "z_p95": np.full(n, np.nan, np.float32),
           "z_max": np.full(n, np.nan, np.float32), "missing": []}
    for i, sid in enumerate(sids):
        f = Path(samples_dir) / f"{sid}.npz"
        try:
            with np.load(f, allow_pickle=False) as d:
                xyz = d["points_xyz"]
                o = d["prediction_origin_world"]
                s = d["prediction_size_m"]
        except OSError:
            out["missing"].append(sid)
            continue
        # The half-open footprint mask of handcrafted_feature_vector / column_top_bin.
        m = ((xyz[:, 0] >= o[0]) & (xyz[:, 0] < o[0] + s[0])
             & (xyz[:, 1] >= o[1]) & (xyz[:, 1] < o[1] + s[1]))
        z = xyz[m, 2]
        out["counts"][i] = _z_bin_counts(z, N_Z, 0.0, DZ)
        out["n_fp"][i] = z.size
        if z.size:
            out["z_mean"][i] = float(z.astype(np.float64).mean())
            out["z_p95"][i] = float(np.percentile(z, 95))
            out["z_max"][i] = float(z.max())
    return out


def load_cache(path: Path) -> dict | None:
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as z:
        c = {k: z[k] for k in z.files}
    if int(c.get("version", -1)) != CACHE_VERSION:
        print(f"  cache {path} has another version: rebuilding")
        return None
    return c


def build_cache(path: Path, want: list[str], samples_dir: Path, workers: int) -> dict:
    """The cache over at least ``want`` (sample ids); computes only the missing ones."""
    cache = load_cache(path)
    have = set(cache["sample_id"].tolist()) if cache is not None else set()
    todo = sorted(set(want) - have)
    if todo:
        t0 = time.time()
        print(f"  point-height cache: {len(have):,} samples cached, reading {len(todo):,} "
              f"from {samples_dir} with {workers} workers", flush=True)
        tasks = [(str(samples_dir), todo[i:i + CHUNK]) for i in range(0, len(todo), CHUNK)]
        parts, done = [], 0
        with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
            for r in ex.map(_heights_chunk, tasks):
                parts.append(r)
                done += len(r["n_fp"])
                if len(parts) % 40 == 0:
                    rate = done / (time.time() - t0)
                    print(f"    {done:,}/{len(todo):,} samples ({rate:.0f}/s, ETA "
                          f"{(len(todo) - done) / max(rate, 1e-9) / 60:.1f} min)", flush=True)
        missing = [s for r in parts for s in r["missing"]]
        if missing:
            raise SystemExit(f"{len(missing)} sample file(s) missing in {samples_dir}, e.g. "
                             f"{missing[:3]}")
        new = {k: np.concatenate([r[k] for r in parts]) for k in
               ("counts", "n_fp", "z_mean", "z_p95", "z_max")}
        new["sample_id"] = np.asarray(todo, dtype=str)
        if cache is not None:
            new = {k: np.concatenate([cache[k], new[k]]) for k in new}
        order = np.argsort(new["sample_id"])
        new = {k: v[order] for k, v in new.items()}
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez_compressed(tmp, version=np.int64(CACHE_VERSION), samples_dir=str(samples_dir),
                            n_z=np.int64(N_Z), dz=np.float64(DZ), **new)
        os.replace(tmp, path)
        print(f"  cache written: {len(new['sample_id']):,} samples in {time.time() - t0:.0f} s "
              f"-> {sx._rel(path)}", flush=True)
        cache = load_cache(path)
    return cache


# --------------------------------------------------------------------------- #
# per-model statistics                                                        #
# --------------------------------------------------------------------------- #
def load_profiles(d: Path) -> pd.DataFrame | None:
    """sample_id, lt, date, group, profile [N, 25] of one model (both passes)."""
    frames = []
    for p in PASSES:
        f = d / f"profiles_{p}.npz"
        if not f.is_file():
            return None
        with np.load(f, allow_pickle=False) as z:
            frames.append(pd.DataFrame({"sample_id": z["sample_id"].astype(str),
                                        "lt": z["lt"].astype(str), "date": z["date"].astype(str),
                                        "group": p, "profile": list(np.asarray(z["profile"],
                                                                               np.float64))}))
    return pd.concat(frames, ignore_index=True)


def top_bins(counts: np.ndarray, min_returns: int = MIN_RETURNS) -> np.ndarray:
    """column_top_bin from the cached counts: highest bin with >= min_returns, else -1."""
    ok = counts >= min_returns
    k = np.where(ok, np.arange(counts.shape[1])[None, :], -1)
    return k.max(axis=1)


def _stats(prof: np.ndarray, counts: np.ndarray, tb: np.ndarray) -> dict:
    """LAI-weighted statistics of a set of footprints (rows)."""
    lai = prof.sum()
    pts = counts.sum()
    k28, k30 = int(28 // DZ), int(30 // DZ)
    above = sx.above_cap(prof, tb)
    return {
        "n_footprints": int(prof.shape[0]),
        "pred_profile_lai_mean": float(prof.sum(axis=1).mean()),
        "share_ge_28m": float(prof[:, k28:].sum() / lai) if lai > 0 else np.nan,
        "share_ge_30m": float(prof[:, k30:].sum() / lai) if lai > 0 else np.nan,
        "points_share_ge_28m": float(counts[:, k28:].sum() / pts) if pts > 0 else np.nan,
        "points_share_ge_30m": float(counts[:, k30:].sum() / pts) if pts > 0 else np.nan,
        "centroid_pred_m": float((prof.sum(axis=0) * Z_CENTRES).sum() / lai) if lai > 0 else np.nan,
        "centroid_points_m": float((counts.sum(axis=0) * Z_CENTRES).sum() / pts) if pts > 0 else np.nan,
        "above_cap_lai_mean": float(above.mean()),
        "above_cap_share": float(above.sum() / lai) if lai > 0 else np.nan,
        "above_cap_max": float(above.max()) if above.size else 0.0,
        "n_footprints_above_cap": int((above > 0).sum()),
    }


def model_tables(key: str, prof_df: pd.DataFrame, cache_idx: dict, cache: dict) -> tuple:
    rows_td, rows_sum, rows_bins = [], [], []
    idx = np.array([cache_idx[s] for s in prof_df["sample_id"]])
    counts = cache["counts"][idx].astype(np.int64)
    tb = top_bins(counts)
    prof = np.stack(prof_df["profile"].to_numpy())
    for (lt, date), sub in prof_df.groupby(["lt", "date"], sort=True):
        i = sub.index.to_numpy()
        r = {"model": key, "lt": lt, "date": date, "group": sub["group"].iloc[0]}
        r.update(_stats(prof[i], counts[i], tb[i]))
        r["centroid_diff_m"] = r["centroid_pred_m"] - r["centroid_points_m"]
        r["z_p95_points_mean_m"] = float(np.nanmean(cache["z_p95"][idx[i]]))
        rows_td.append(r)
    for g in ("all",) + PASSES:
        mask = np.ones(len(prof_df), bool) if g == "all" else (prof_df["group"] == g).to_numpy()
        if not mask.any():
            continue
        r = {"model": key, "trap_group": g, "n_trap_dates":
             int(prof_df.loc[mask, ["lt", "date"]].drop_duplicates().shape[0])}
        r.update(_stats(prof[mask], counts[mask], tb[mask]))
        r["centroid_diff_m"] = r["centroid_pred_m"] - r["centroid_points_m"]
        rows_sum.append(r)
        lai_k, pts_k = prof[mask].sum(axis=0), counts[mask].sum(axis=0)
        for k in range(N_Z):
            rows_bins.append({"model": key, "trap_group": g, "bin": k, "z_lo_m": k * DZ,
                              "z_hi_m": (k + 1) * DZ,
                              "share_pred_lai": float(lai_k[k] / lai_k.sum()) if lai_k.sum() > 0 else np.nan,
                              "share_returns": float(pts_k[k] / pts_k.sum()) if pts_k.sum() > 0 else np.nan})
    return rows_td, rows_sum, rows_bins


def write_deltas(summ: pd.DataFrame, keys: list[str], out: Path) -> Path:
    """vertical_deltas.csv: per tier-5 model, compared model (score_exp18.compared_with:
    exp18x -> its exp16x; exp20x -> its exp17x sibling and its exp18x peer) and trap
    group, both values and their difference for DELTA_COLS."""
    rows = []
    for key in keys:
        for other in sx.compared_with(key):
            for g in ("all",) + PASSES:
                a = summ[(summ["model"] == key) & (summ["trap_group"] == g)]
                b = summ[(summ["model"] == other) & (summ["trap_group"] == g)]
                if a.empty or b.empty:
                    continue
                r = {"model": key, "compared_with": other,
                     "relation": "sibling" if other == sx.sibling_of(key) else "peer",
                     "trap_group": g, "n_trap_dates": int(a["n_trap_dates"].iloc[0]),
                     "n_trap_dates_other": int(b["n_trap_dates"].iloc[0])}
                for c in DELTA_COLS:
                    x, y = float(a[c].iloc[0]), float(b[c].iloc[0])
                    r[c], r[f"{c}_other"], r[f"d_{c}"] = x, y, x - y
                rows.append(r)
    path = out / "vertical_deltas.csv"
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.6g")
    return path


# --------------------------------------------------------------------------- #
# figure                                                                      #
# --------------------------------------------------------------------------- #
PANELS = [
    ("share_ge_28m", 100.0, "Predicted LAI at >= 28 m (%)", "eco"),
    ("centroid_diff_m", 1.0, "LAI centroid - return centroid (m)", "eco"),
    ("above_cap_share", 100.0, "Predicted LAI above the cap (%)", "eco"),
    ("probe_ratio_ge_28m", 1.0, "Predicted / true LAI at >= 28 m", "probe"),
]
SHORT = {"Random Forest": "Random\nForest", "Feature-MLP": "Feature-\nMLP",
         "Random Forest (no returns)": "Random Forest\nno returns",
         "Feature-MLP (no returns)": "Feature-MLP\nno returns",
         "PointNet++ (no returns)": "PointNet++\nno returns"}


def make_figure(summary: pd.DataFrame, bands: pd.DataFrame, pairs: list[tuple[str, str]],
                out: Path) -> Path | None:
    """One row of four grouped-bar panels: per model, exp16 (light) next to exp18 (dark);
    an exp20 model (dark) next to its exp17 sibling (light)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    s_all = summary[summary["trap_group"] == "all"].set_index("model")
    pb = bands[bands["set"] == "probe"] if not bands.empty else bands
    ratio = {}
    for key in (pb["model"].unique() if not pb.empty else []):
        b = pb[(pb["model"] == key) & (pb["band_lo_m"] >= 28)]
        t, p = b["true_lai_mean"].sum(), b["pred_lai_mean"].sum()
        ratio[key] = p / t if t > 0 else np.nan
    n_td = int(s_all["n_trap_dates"].max()) if len(s_all) else 0
    n_traps = len({lt for lt in summary.attrs.get("traps", [])}) or None
    eco_sub = f"ECOSENSE, {n_td} trap-dates" + (f" ({n_traps} traps)" if n_traps else "")
    probe_n = int(pb["n_samples"].max()) if not pb.empty else 0
    probe_sub = f"synthetic probe set ({probe_n} footprints)" if probe_n else \
        "synthetic probe set (no predictions yet)"
    pts = s_all["points_share_ge_28m"].dropna()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
    # 12 in for up to three pairs (exp18); wider with the exp20 pairs, so labels fit
    fig, axes = plt.subplots(1, len(PANELS), figsize=(12.0 * max(1.0, len(pairs) / 3), 3.4))
    width = 0.36
    for ax, (col, scale, ylabel, which) in zip(axes, PANELS):
        vals, refs = [], []
        if col == "share_ge_28m" and len(pts):
            refs.append(("returns", 100.0 * float(pts.mean())))
        if col == "probe_ratio_ge_28m":
            refs.append(("truth", 1.0))
        for gi, (old, new) in enumerate(pairs):
            for j, (key, fam) in enumerate(((old, "exp16"), (new, "exp18"))):
                if col == "probe_ratio_ge_28m":
                    v = ratio.get(key, np.nan)
                else:
                    v = s_all[col].get(key, np.nan) if key in s_all.index else np.nan
                v = v * scale if np.isfinite(v) else np.nan
                x = gi + (j - 0.5) * width
                if np.isfinite(v):
                    ax.bar(x, v, width=width * 0.94, color=GREYS[fam], zorder=2)
                    ax.text(x, v, f"{v:.2f}" if abs(v) < 10 else f"{v:.1f}", ha="center",
                            va="bottom" if v >= 0 else "top", fontsize=7, color="#222222")
                else:
                    ax.text(x, 0, "n/a", ha="center", va="bottom", fontsize=6,
                            color="#777777")
                vals.append(v)
        fin = [v for v in vals if np.isfinite(v)] + [v for _, v in refs]
        lo, hi = (min(0.0, min(fin)), max(0.0, max(fin))) if fin else (0.0, 1.0)
        pad = 0.18 * ((hi - lo) or 1.0)
        ax.set_ylim(lo - (pad if lo < 0 else 0.0), hi + pad)
        for name, v in refs:                     # reference level, labeled inside the axes
            ax.axhline(v, color="#c1553f", lw=1.2, zorder=3)
            ax.annotate(f"{name} {v:.2f}" if name == "truth" else f"{name} {v:.1f}",
                        xy=(1.0, v), xycoords=("axes fraction", "data"), ha="right",
                        va="bottom", fontsize=7, color="#222222")
        ax.axhline(0.0, color="#999999", lw=0.8, zorder=1)
        ax.set_xlim(-0.6, len(pairs) - 0.4)
        ax.set_xticks(range(len(pairs)))
        ax.set_xticklabels([SHORT.get(tg.METHOD[old].label, tg.METHOD[old].label)
                            for old, _ in pairs])
        ax.set_ylabel(ylabel)
        ax.set_title(eco_sub if which == "eco" else probe_sub, fontsize=8, color="#444444")
        ax.grid(axis="y", color="#e6e6e6", lw=0.8, zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    with_exp20 = any(sx.peer_of(new) for _, new in pairs)
    if sx.SERIES_NAME == sx.DEFAULT_SERIES:
        legend = ["exp16 / exp17 (paper models)", "exp18 / exp20 (z-shift + LAI cap)"] \
            if with_exp20 else ["exp16 (paper models)", "exp18 (z-shift + LAI cap)"]
    else:                     # another series: name the families that are in the figure
        olds = " / ".join(sorted({sx.family_of(o) for o, _ in pairs}))
        news = " / ".join(sorted({sx.family_of(n) for _, n in pairs}))
        legend = [f"{olds} (paper models)", f"{news} (v2 scans, z-shift + LAI cap)"]
    fig.legend([Patch(color=GREYS["exp16"]), Patch(color=GREYS["exp18"])], legend,
               loc="lower center", ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    path = out / "fig_vertical_diagnostics.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--series", choices=sorted(sx.SERIES), default=sx.DEFAULT_SERIES,
                    help="model series of scripts/score_exp18.py (default %(default)s; "
                         "exp21 / exp22: the v2 models)")
    ap.add_argument("--out", default=None,
                    help=f"default: <the series' summary>/vertical ({sx._rel(DEFAULT_OUT)} for exp18)")
    ap.add_argument("--keys", nargs="+", default=None,
                    help="tier-5 keys (default: every exp18 key, and every exp20 key whose "
                         "model exists; missing ones are skipped)")
    ap.add_argument("--profiles-root", default=str(DEFAULT_PROFILES),
                    help="profiles of the tier-5 models (default %(default)s; the exp16 "
                         "siblings are always read from there)")
    ap.add_argument("--probe-root", default=None, help="default: the series' probe root")
    ap.add_argument("--cache", default=None,
                    help="point-height cache (default <out>/cache/ecosense_footprint_heights.npz)")
    ap.add_argument("--workers", type=int, default=24, help="processes building the cache")
    ap.add_argument("--subset-from-tier5", action="store_true",
                    help="restrict every model to the samples of the tier-5 profiles (smoke)")
    ap.add_argument("--traps", nargs="+", default=None, metavar="LT",
                    help="restrict every model to these traps (quick looks)")
    ap.add_argument("--dates", nargs="+", default=None, metavar="YYYY-MM-DD",
                    help="restrict every model to these flights (quick looks)")
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args()
    sx.use_series(args.series)
    args.out = args.out or str(sx.DEFAULT_OUT / "vertical")
    args.probe_root = args.probe_root or str(sx.DEFAULT_PROBE_ROOT)

    from ml_lidar_lai.cli.ecosense_evaluate import _resolve_samples_dir
    from ml_lidar_lai.utils.config import load_config
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cache_path = Path(args.cache).resolve() if args.cache else out / "cache" / \
        "ecosense_footprint_heights.npz"
    t5 = sx.tier5_keys(args.keys)
    pairs_all = [(sx.sibling_of(k), k) for k in t5 if sx.sibling_of(k) in tg.METHOD]
    peers = sx.peers_outside(t5)      # exp18 peers of exp20 models named with --keys

    # ---- per-footprint profiles ---------------------------------------------------
    profiles, notes = {}, {}
    for old, new in pairs_all + [(None, p) for p in peers]:
        for key, root in ((old, DEFAULT_PROFILES), (new, Path(args.profiles_root))):
            if key is None or key in profiles:
                continue
            d = root / key
            df = load_profiles(d) if (d / "done.json").is_file() else None
            if df is None:
                notes[key] = f"skipped: no finished profiles in {d}"
                print(f"  skip {key}: no finished profiles in {sx._rel(d)}")
                continue
            profiles[key] = df
    if args.subset_from_tier5:
        ids = set().union(*[set(profiles[k]["sample_id"]) for k in t5 if k in profiles]) \
            if any(k in profiles for k in t5) else set()
        if not ids:
            raise SystemExit("--subset-from-tier5: no tier-5 profiles found")
        profiles = {k: v[v["sample_id"].isin(ids)].reset_index(drop=True)
                    for k, v in profiles.items()}
    if args.traps or args.dates:
        traps = {t.upper() for t in args.traps} if args.traps else None
        profiles = {k: v[(v["lt"].isin(traps) if traps else True)
                         & (v["date"].isin(args.dates) if args.dates else True)]
                    .reset_index(drop=True) for k, v in profiles.items()}
    profiles = {k: v for k, v in profiles.items() if len(v)}
    if not profiles:
        raise SystemExit("no profiles to analyse")

    # ---- the point heights of every sample, once ------------------------------------
    cfg = load_config(str(tg.ECOSENSE_CFG))
    samples_dir, _ = _resolve_samples_dir(cfg)
    want = sorted(set().union(*[set(v["sample_id"]) for v in profiles.values()]))
    cache = build_cache(cache_path, want, samples_dir, args.workers)
    cache_idx = {s: i for i, s in enumerate(cache["sample_id"].tolist())}

    rows_td, rows_sum, rows_bins = [], [], []
    for key, df in profiles.items():
        a, b, c = model_tables(key, df, cache_idx, cache)
        rows_td += a
        rows_sum += b
        rows_bins += c
    td = pd.DataFrame(rows_td)
    summ = pd.DataFrame(rows_sum)
    summ.attrs["traps"] = sorted(td["lt"].unique())
    summ.insert(1, "label", summ["model"].map(lambda k: tg.METHOD[k].label))
    td.to_csv(out / "vertical_per_trap_date.csv", index=False, float_format="%.6g")
    summ.to_csv(out / "vertical_summary.csv", index=False, float_format="%.6g")
    pd.DataFrame(rows_bins).to_csv(out / "vertical_profile_shares.csv", index=False,
                                   float_format="%.6g")

    # ---- synthetic: test originals and probe, by height band ---------------------------
    bands = []
    for key in dict.fromkeys([k for pair in pairs_all for k in pair] + peers):
        m = tg.METHOD[key]
        e = sx.load_eval(sx.eval_dir(m))
        if e is not None:
            o = sx.originals(e)
            bands += [dict(r, set="test originals") for r in
                      sx.band_rows(key, "originals", e["gt_profile"][o], e["pred_profile"][o])]
        pdir = Path(args.probe_root) / key
        p = sx.load_eval(pdir) if (pdir / "done.json").is_file() else None
        if p is not None:
            bands += [dict(r, set="probe") for r in
                      sx.band_rows(key, "probe", p["gt_profile"], p["pred_profile"])]
    bands_df = pd.DataFrame(bands)
    if not bands_df.empty:
        bands_df = bands_df.drop(columns=["subset"])[["model", "set"] + [
            c for c in bands_df.columns if c not in ("model", "set", "subset")]]
    bands_df.to_csv(out / "synthetic_height_bands.csv", index=False, float_format="%.6g")

    # ---- exp20 only: every tier-5 model minus each model it is compared with ---------------
    deltas_path = None
    if any(sx.peer_of(k) and k in profiles for k in t5):
        deltas_path = write_deltas(summ, [k for k in t5 if k in profiles], out)

    # ---- the cap must hold for every exp18 (and exp20) footprint ------------------------
    viol = summ[(summ["model"].isin(t5 + peers)) & (summ["trap_group"] == "all")
                & (summ["n_footprints_above_cap"] > 0)]
    print("\nvertical summary, all traps (share of predicted LAI >= 28 / 30 m vs returns; "
          "LAI centroid - return centroid; LAI above the cap):")
    for _, r in summ[summ["trap_group"] == "all"].iterrows():
        print(f"  {r['model']:8s} {r['n_trap_dates']:4d} trap-dates  >=28 m {100 * r['share_ge_28m']:6.2f}%"
              f" (returns {100 * r['points_share_ge_28m']:5.2f}%)  >=30 m {100 * r['share_ge_30m']:6.2f}%"
              f"  centroid diff {r['centroid_diff_m']:+6.2f} m  above cap "
              f"{100 * r['above_cap_share']:.3f}% (max {r['above_cap_max']:.3g}, "
              f"{r['n_footprints_above_cap']} footprints)")
    fig = None
    if not args.no_figure:
        fig = make_figure(summ, bands_df, [p for p in pairs_all if p[0] in profiles or p[1] in profiles],
                          out)
    meta = {"keys": t5, "pairs": pairs_all, "notes": notes, "cache": str(cache_path),
            "samples_dir": str(samples_dir), "n_samples": len(want),
            "subset_from_tier5": bool(args.subset_from_tier5),
            "profiles_root_tier5": str(Path(args.profiles_root).resolve()),
            "cap_rule": f">= {MIN_RETURNS} returns in a 2 m bin of the footprint column",
            "cap_violations": viol[["model", "n_footprints_above_cap", "above_cap_max"]]
            .to_dict(orient="records"), "figure": str(fig) if fig else None}
    if any(sx.peer_of(k) for k in t5):           # exp20 only
        meta["peers"] = {k: sx.peer_of(k) for k in t5 if sx.peer_of(k)}
        meta["deltas"] = str(deltas_path) if deltas_path else None
    (out / "vertical_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"\nwrote {sx._rel(out)}" + (f"  figure {sx._rel(fig)}" if fig else ""))
    if len(viol):
        print("ERROR: a tier-5 model (exp18*/exp20*) has LAI above its cap:\n"
              + viol.to_string(index=False))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
