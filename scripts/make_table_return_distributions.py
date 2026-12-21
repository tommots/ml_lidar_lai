#!/usr/bin/env python
"""Return-channel distributions, synthetic versus real, compared at matched LAI.

Why matched LAI
---------------
The number of returns a pulse produces is not a free parameter of the sensor: it
falls as the canopy gets denser, because a dense crown extinguishes the pulse
before it can yield late returns. Comparing the two domains over their whole
sample sets would therefore confound a domain difference with the fact that the
synthetic stands and the ECOSENSE plots do not span the same LAI range.

This bins both domains by reference LAI and compares them inside common bins,
so what is left is the part of the difference the canopy does not explain.

    synthetic   LAI from the sample index (exact, mesh-derived)
    ECOSENSE    LAI from the litter-trap reference of the (trap, date) the
                sample belongs to

Quantities reported, per LAI bin and pooled over the overlapping bins:

    frac_single     share of points from single-return pulses
    frac_multi      share from pulses with more than one return; this is the
                    only return quantity the hand-crafted descriptor sees
                    (``frac_nreturns_gt1``, Section 2.2.1)
    frac_five       share from pulses that produced five returns, the sensor
                    maximum in both domains
    mean_returns    mean returns per pulse
    frac_rn_five    share of points that are themselves the fifth return

Inputs
------
    data/<version>/subsets/<subset>/samples_index.parquet  synthetic LAI per sample, in the subset's
                                                        stored row order (the seeded draw depends on it)
    data/<version>/samples/*/*.npz                      synthetic return channels (a missing or
                                                        unreadable file is an error)
    data/validation/ecosense/<samples dir>/samples/*.npz  real return channels
    runs/<run>/<eco eval>/predictions_vs_groundtruth.csv  litter-trap LAI

Outputs  (runs/summary/exp14_17/return_channels/)
-------------------------------------------------
    return_distributions.csv    per-bin and pooled values for both domains
    return_distributions.tex    booktabs table for the manuscript

Sampling is bounded (``--per-domain``) because the two sample sets hold >100k
NPZ files; the per-bin counts are written to the CSV so the reader can see how
much each bin rests on. Reading only, nothing under data/ is modified.

--dataset names the synthetic subset as <version>/<subset> (scripts/synthetic_data.py; a legacy
name such as v2_foliage_max75 is an alias of v2/foliage_max75). The synthetic draw reads the
subset's own ordered index and stops on a sample file it cannot read, so no sample drops out of
the draw unnoticed.

Run with the project env:
    python scripts/make_table_return_distributions.py
2026-12-14: floats are written [htbp] instead of [H] (no part-empty pages; placeins keeps every float in its section).
"""
from __future__ import annotations

import argparse
import glob
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import synthetic_data as SD  # noqa: E402  the synthetic datasets, read through the layout resolver

RUNS = REPO / "runs"
DATA = REPO / "data"

ECO_SAMPLES = ("samples_ext26m_cont6m_pred2m_stride2m_height50m"
               "_dtmz_gridcut1m_res1m/samples")
ECO_GT = ("runs/new_foliage_max75_exp16/"
          "ecosense_validation_ext26m_cont6m_pred2m_stride2m_srccut_dtmz_gridcut1m_res1m/"
          "predictions_vs_groundtruth.csv")

# LAI bin edges. Chosen so the ECOSENSE range (litter-trap LAI roughly 0.7-6.6)
# is covered at a useful resolution and the synthetic tail is collected in one
# open bin rather than spread over empty ones.
BINS = [0, 2, 3, 4, 5, 6, 8, 100]


def return_stats(path: str, strict: bool = False) -> dict | None:
    """Per-sample summary of the two return channels, or None if absent.

    ``strict``: a file that cannot be read is an error instead of None (the synthetic draw)."""
    try:
        d = np.load(path)
    except Exception:
        if strict:
            raise
        return None
    if "points_n_returns" not in d.files:
        return None
    nr = d["points_n_returns"].astype(int)
    if nr.size == 0:
        return None
    rn = d["points_return_number"].astype(int) if "points_return_number" in d.files else None
    return {
        "frac_single": float((nr == 1).mean()),
        "frac_multi": float((nr > 1).mean()),
        "frac_five": float((nr == 5).mean()),
        "mean_returns": float(nr.mean()),
        "frac_rn_five": float((rn == 5).mean()) if rn is not None else np.nan,
    }


def synthetic_rows(dataset: str, n: int, rng: random.Random) -> pd.DataFrame:
    ref = SD.dataset(dataset)
    idx = SD.subset_index(ref)
    sub = idx.sample(min(n, len(idx)), random_state=0)
    rows = []
    for r in sub.itertuples():
        p = ref.resolve(r.path)
        if not p.is_file():
            raise SystemExit(f"{SD.rel(p)}: missing sample of {SD.name(ref)} ({SD.rel(ref.index_file)})")
        st = return_stats(str(p), strict=True)
        if st:
            rows.append({**st, "lai": float(r.total_lai), "domain": "synthetic"})
    return pd.DataFrame(rows)


def ecosense_rows(n: int, per_pair: int, rng: random.Random) -> pd.DataFrame:
    gt = pd.read_csv(REPO / ECO_GT).dropna(subset=["LTLAI"])
    lai = {(r.lt, r.date): float(r.LTLAI) for r in gt.itertuples()}
    files = glob.glob(str(DATA / "validation" / "ecosense" / ECO_SAMPLES / "*.npz"))
    rng.shuffle(files)
    rows, seen = [], {}
    for f in files:
        stem = os.path.basename(f).split("__")[0]
        lt, _, date = stem.partition("_")
        key = (lt, date)
        if key not in lai or seen.get(key, 0) >= per_pair:
            continue
        st = return_stats(f)
        if st:
            rows.append({**st, "lai": lai[key], "domain": "ecosense"})
            seen[key] = seen.get(key, 0) + 1
        if len(rows) >= n:
            break
    return pd.DataFrame(rows)


COLS = ["frac_single", "frac_multi", "frac_five", "mean_returns", "frac_rn_five"]


def _spell(n: int) -> str:
    """Small counts read better spelled out in a caption."""
    return {2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
            7: "seven", 8: "eight", 9: "nine"}.get(n, str(n))


def to_latex(pooled: pd.DataFrame, bins_used: list[str], n_syn: int, n_eco: int) -> str:
    syn = pooled.loc["synthetic"]
    eco = pooled.loc["ecosense"]
    rows = [
        ("Single-return share", "frac_single", "{:.2f}"),
        ("Multi-return share ($>1$)", "frac_multi", "{:.2f}"),
        ("Five-return share", "frac_five", "{:.2f}"),
        ("Mean return count of the source pulse", "mean_returns", "{:.2f}"),
        ("Share that are the fifth return", "frac_rn_five", "{:.3f}"),
    ]
    lo = bins_used[0].split(",")[0].lstrip("([")
    hi = bins_used[-1].split(",")[1].strip().rstrip(")]")
    body = []
    for label, key, fmt in rows:
        s, e = syn[key], eco[key]
        ratio = (s / e) if e else float("nan")
        body.append(f"    {label} & {fmt.format(s)} & {fmt.format(e)} & "
                    f"{ratio:.1f}$\\times$ \\\\")
    return "\n".join([
        r"\begin{table}[htbp]", r"\centering", r"\small",
        rf"\caption{{Return statistics of the synthetic and the real point clouds, "
        rf"compared inside the {_spell(len(bins_used))} LAI bins the two domains share, which "
        rf"together span LAI ${lo}$ to ${hi}$. "
        r"Binning on LAI separates most of the domain difference from the fact that the "
        r"number of returns per pulse falls as a canopy becomes denser; the two domains "
        r"still weight the bins differently, so the pooled values are not fully "
        r"composition-matched." "\n"
        r"Every quantity is computed over points, so a pulse contributes once for each "
        r"return it produced." "\n"
        r"The multi-return share is the only one of them the hand-crafted descriptor "
        r"reads; the others describe the per-point channels the encoders read." "\n"
        r"The ratio is the synthetic value divided by the real one." "\n"
        rf"$n={n_syn}$ synthetic and $n={n_eco}$ ECOSENSE samples.}}",
        r"\label{tab:returndist}",
        r"% source: scripts/make_table_return_distributions.py",
        r"\begin{tabular}{lccc}", r"\toprule",
        r"Quantity & Synthetic & ECOSENSE & Ratio \\", r"\midrule",
        *body,
        r"\bottomrule", r"\end{tabular}", r"\end{table}", "",
    ])


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="v1/foliage_max75",
                    help="synthetic subset <version>/<subset> or a legacy name (default: %(default)s)")
    ap.add_argument("--per-domain", type=int, default=700,
                    help="samples drawn per domain (default: %(default)s)")
    ap.add_argument("--per-pair", type=int, default=6,
                    help="max ECOSENSE samples per (trap, date), so no single "
                         "acquisition dominates a bin")
    ap.add_argument("--outdir", default=str(RUNS / "summary" / "exp14_17" / "return_channels"))
    args = ap.parse_args()

    rng = random.Random(2)
    syn = synthetic_rows(args.dataset, args.per_domain, rng)
    eco = ecosense_rows(args.per_domain, args.per_pair, rng)
    if syn.empty or eco.empty:
        raise SystemExit("no samples read; check the dataset and ecosense paths")

    df = pd.concat([syn, eco], ignore_index=True)
    df["lai_bin"] = pd.cut(df["lai"], BINS)

    per_bin = (df.groupby(["lai_bin", "domain"], observed=True)[COLS]
                 .agg(["mean", "size"]))
    counts = df.groupby(["lai_bin", "domain"], observed=True).size().unstack(fill_value=0)
    both = counts[(counts.get("synthetic", 0) >= 15) & (counts.get("ecosense", 0) >= 15)].index
    if len(both) == 0:
        raise SystemExit("no LAI bin has >=15 samples in both domains; widen --per-domain")

    pooled = df[df.lai_bin.isin(both)].groupby("domain")[COLS].mean()
    bins_used = [str(b) for b in both]

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    flat = per_bin.copy()
    flat.columns = [f"{a}_{b}" for a, b in flat.columns]
    flat.reset_index().to_csv(outdir / "return_distributions.csv", index=False)
    shared = df[df.lai_bin.isin(both)]
    (outdir / "return_distributions.tex").write_text(
        to_latex(pooled, bins_used, int((shared.domain == "synthetic").sum()),
                 int((shared.domain == "ecosense").sum())))

    print(f"synthetic n={len(syn)}  LAI {syn.lai.min():.1f}-{syn.lai.max():.1f}")
    print(f"ecosense  n={len(eco)}  LAI {eco.lai.min():.1f}-{eco.lai.max():.1f}")
    print(f"\noverlapping bins ({len(both)}):")
    print(counts.loc[both].to_string())
    print("\npooled over those bins:")
    print(pooled.round(3).to_string())
    print(f"\nwrote {outdir/'return_distributions.csv'}")
    print(f"wrote {outdir/'return_distributions.tex'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
