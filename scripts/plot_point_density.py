#!/usr/bin/env python
"""Point density of the synthetic and the real ECOSENSE point clouds in the 2 m x 2 m footprints
(paper: Methods, Virtual laser scanning, and Appendix app:vls, Figure fig:point-density).

The synthetic point clouds are the HELIOS++ scans with the 10 ns pulse of the 73 stands; the real ones
are the DJI Zenmuse L2 point clouds around the 24 litter traps on all 38 flight dates. Every number is
counted from the point clouds themselves, nothing is taken from an intermediate table.

Inputs (read-only)
------------------
    data/v2/subsets/all_stands/samples_index.parquet   the 7,573 labeled footprints of the 73 stands, in the
                                                       subset's stored order: lower-left corner
                                                       (prediction_origin_world), label LAI
    data/v2/checks/v2_scans.json                       the scan (classified LAS) of every stand
    data/validation/ecosense/<samples_subdir_from_cfg(configs/ecosense.yaml)>/samples/*.npz
                                                       ECOSENSE samples with the ground kept; the 109 footprints
                                                       per trap-date that touch the eval.buffer_radius_m disk
                                                       around the trap (validation.ecosense.select_buffer_samples)
    runs/summary/exp14_17/trap_groups/predictions_per_lt_date/plot_gap.csv   gap-fraction LAI per trap-date
    runs/summary/exp14_17/trap_groups/reference/trap_groups.csv              deciduous / mixed_conifer traps
    runs/summary/exp14_17/trap_groups/all/pairs/plot_gap_HDHP.csv            HDHP-LAI per trap-date (n = 600)

Definitions
-----------
    returns per m2   returns in the footprint / 4 m2, all heights, ground included
    pulses per m2    first returns (return number 1) in the footprint / 4 m2
    seasons          label-free, from the mean gap-fraction LAI of the deciduous traps on each date:
                     leaf-off <= LEAF_OFF x its minimum over all dates, leaf-on >= LEAF_ON x the maximum
                     of the same year, transition in between
    interior         synthetic footprints at least BUFFER_M (BUFFER_TALL_M in stands >= TALL_M high) from
                     the nearest cell of the 2 m lattice without canopy; a cell is canopy when at least
                     CANOPY_SHARE of its first returns lie >= CANOPY_Z above ground, in the scan of the most
                     foliated stand of the same tree geometry (cells outside the scan have no canopy).
                     The margins of the synthetic tree islands are open on one side, the ECOSENSE
                     footprints lie in closed forest.
    matched LAI      synthetic footprints binned by their label LAI, ECOSENSE footprints by the HDHP-LAI of
                     their trap-date

Outputs (--outdir, default runs/summary/point_density/)
-------------------------------------------------------
    counts_ecosense.csv.gz       per-footprint return and first-return counts (cache, --recount)
    counts_synthetic.csv.gz      per-footprint counts, label LAI and buffer (cache, --recount)
    point_density_summary.csv    n, mean, p05, p25, median, p75, p95 per set and measure
    point_density_by_lai.csv     the same per LAI bin, with the synthetic / ECOSENSE ratio of the medians
    season_by_date.csv           the season of each date by the rule here and by the HDHP-LAI rule of the main text
    fig_point_density.{pdf,png}

The figure labels the date groups Low-LAI season and High-LAI season, the names of the main text; leaf-off and
leaf-on are the internal keys and the names in the CSV files.

Run with the project env (~5 min with 8 workers; the plot alone, from the caches, takes seconds):
    python scripts/plot_point_density.py [--recount] [--workers 8]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
from matplotlib.lines import Line2D      # noqa: E402
from matplotlib.patches import Patch     # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

sys.path.insert(0, str(REPO / "scripts"))
import synthetic_data as SD  # noqa: E402  the synthetic datasets, read through the layout resolver

# the 73 stands of v2: the subset all_stands's ordered index (the row order of counts_synthetic.csv.gz), and the
# version's scan record
SYN = SD.dataset("v2/all_stands")
SYN_SCANS = SD.record(SYN.version, "v2_scans.json")
ECO_CFG = REPO / "configs/ecosense.yaml"
TRAP_GROUPS = REPO / "runs/summary/exp14_17/trap_groups"
PLOT_GAP = TRAP_GROUPS / "predictions_per_lt_date/plot_gap.csv"
GROUPS_CSV = TRAP_GROUPS / "reference/trap_groups.csv"
HDHP_PAIRS = TRAP_GROUPS / "all/pairs/plot_gap_HDHP.csv"
DEFAULT_OUT = REPO / "runs/summary/point_density"

CELL = 2.0                       # footprint size and lattice spacing (m)
AREA_M2 = CELL * CELL
LEAF_OFF, LEAF_ON = 1.15, 0.88   # season rule (see the module docstring)
CANOPY_Z, CANOPY_SHARE = 2.0, 0.5
BUFFER_M, BUFFER_TALL_M, TALL_M = 6.0, 8.0, 25
BINS = [0, 1, 2, 4, 6, 8, 12, 1000]
LABS = ["0–1", "1–2", "2–4", "4–6", "6–8", "8–12", "≥12"]
MEASURES = [("ret_m2", "Returns per m²"), ("pul_m2", "Pulses per m²")]

INK, MUTED, GRID, EDGE = "#1a1a1a", "#555555", "#e3e3e3", "#333333"
C_OFF, C_ON = "#9cc3ee", "#1f5fa8"     # ECOSENSE leaf-off / leaf-on
C_ECO, C_SYN = "#2a78d6", "#3a3a3a"    # ECOSENSE, all dates / synthetic


# ── ECOSENSE ────────────────────────────────────────────────────────────────
def eco_sample_files() -> list[str]:
    from dl_lidar_lai.utils.config import load_config
    from dl_lidar_lai.validation.ecosense import samples_subdir_from_cfg, select_buffer_samples, spec_from_cfg
    cfg = load_config(str(ECO_CFG))
    root = REPO / "data/validation/ecosense" / samples_subdir_from_cfg(cfg) / "samples"
    files = sorted(str(p) for p in root.glob("*.npz"))
    return select_buffer_samples(files, spec=spec_from_cfg(cfg), buffer_radius_m=float(cfg["eval"]["buffer_radius_m"]))


def _eco_chunk(paths: list[str]) -> list[tuple[str, int, int]]:
    rows = []
    for p in paths:
        with np.load(p, allow_pickle=False) as d:
            xyz, rn = d["points_xyz"], d["points_return_number"]
            o, s = d["prediction_origin_world"], d["prediction_size_m"]
        m = (xyz[:, 0] >= o[0]) & (xyz[:, 0] < o[0] + s[0]) & (xyz[:, 1] >= o[1]) & (xyz[:, 1] < o[1] + s[1])
        rows.append((Path(p).stem, int(m.sum()), int((rn[m] == 1).sum())))
    return rows


def season_by_date() -> pd.DataFrame:
    groups = pd.read_csv(GROUPS_CSV)
    pg = pd.read_csv(PLOT_GAP)
    dec = pg[pg["lt"].isin(groups.loc[groups["group"] == "deciduous", "lt"])]
    t = dec.groupby("date")["model_LAI"].mean().rename("dec_mean_gap_fraction_lai").reset_index()
    year_max = t.groupby(t["date"].str[:4])["dec_mean_gap_fraction_lai"].transform("max")
    lo = LEAF_OFF * t["dec_mean_gap_fraction_lai"].min()
    t["season"] = np.where(t["dec_mean_gap_fraction_lai"] <= lo, "leaf-off",
                           np.where(t["dec_mean_gap_fraction_lai"] >= LEAF_ON * year_max, "leaf-on", "transition"))
    return t


def season_rules(outdir: Path) -> pd.DataFrame:
    """The season of each date by the rule here and by the HDHP-LAI rule that defines the seasons of the main text
    (scripts/make_table_discussion_checks.py season_of), which covers 25 of the 38 dates."""
    t = season_by_date()
    p = pd.read_csv(HDHP_PAIRS)
    h = p[p["trap_group"] == "deciduous"].groupby("date")["HDHP_sub"].mean()
    t["dec_mean_hdhp_lai"] = t["date"].map(h)
    t["season_hdhp_rule"] = t["dec_mean_hdhp_lai"].map(
        lambda v: "no HDHP-LAI" if pd.isna(v) else "leaf-off" if v < 0.5 else "leaf-on" if v > 0.8 * h.max() else "transition")
    t.to_csv(outdir / "season_by_date.csv", index=False, float_format="%.5g")
    return pd.crosstab(t["season"], t["season_hdhp_rule"])


def count_ecosense(workers: int) -> pd.DataFrame:
    files = eco_sample_files()
    chunks = [files[i:i + 256] for i in range(0, len(files), 256)]
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
        rows = [r for part in ex.map(_eco_chunk, chunks) for r in part]
    return pd.DataFrame(rows, columns=["sample_id", "n_ret", "n_pulse"])


def annotate_ecosense(e: pd.DataFrame) -> pd.DataFrame:
    """Trap, date, season, trap group and HDHP-LAI of every ECOSENSE footprint."""
    key = e["sample_id"].str.split("__").str[0]
    e = e.assign(lt=key.str[:4], date=key.str[5:])
    e = e.merge(season_by_date()[["date", "season"]], on="date", how="left", validate="many_to_one")
    e = e.merge(pd.read_csv(GROUPS_CSV)[["lt", "group"]], on="lt", how="left", validate="many_to_one")
    e = e.merge(pd.read_csv(HDHP_PAIRS)[["lt", "date", "HDHP_sub"]], on=["lt", "date"], how="left",
                validate="many_to_one")
    if e[["season", "group"]].isna().any().any():
        raise SystemExit("ECOSENSE footprints without a season or a trap group")
    return e


# ── synthetic ───────────────────────────────────────────────────────────────
def stand_meta(stand: str) -> tuple[str, int, int]:
    """(tree geometry, foliage percentage, stand height in m) from a stand id."""
    fol = re.search(r"_foliage(\d+)$", stand)
    h = re.search(r"_height(\d+)m", stand)
    if not (fol and h):
        raise SystemExit(f"{stand}: no foliageNNN / heightNNm in the stand id")
    return stand[: fol.start()], int(fol.group(1)), int(h.group(1))


def _floor_index(v: np.ndarray, ref: float) -> np.ndarray:
    return np.floor((np.asarray(v, np.float64) - ref) / CELL).astype(np.int64)


def _syn_stand(job: tuple) -> dict:
    """Return and first-return counts of the stand's labeled footprints and, for the most foliated
    stand of a geometry, the canopy mask on the 2 m lattice anchored at the geometry's ``ref``.

    The footprints are counted on the stand's own lattice: the members of a geometry are offset
    from each other by up to 0.06 cells."""
    stand, las_path, origins, ref, with_grid = job
    import laspy
    own = origins.min(axis=0)
    oi = np.rint((origins[:, 0] - own[0]) / CELL).astype(np.int64)
    oj = np.rint((origins[:, 1] - own[1]) / CELL).astype(np.int64)
    ni, nj = int(oi.max()) + 1, int(oj.max()) + 1
    lut = np.full(ni * nj, -1, np.int64)
    lut[oi * nj + oj] = np.arange(len(origins))
    n_ret = np.zeros(len(origins), np.int64)
    n_pul = np.zeros(len(origins), np.int64)
    with laspy.open(las_path) as f:
        mins, maxs = f.header.mins, f.header.maxs
        gi0, gj0 = int(_floor_index(mins[0], ref[0])), int(_floor_index(mins[1], ref[1]))
        shape = (int(_floor_index(maxs[0], ref[0])) - gi0 + 1, int(_floor_index(maxs[1], ref[1])) - gj0 + 1)
        tot = np.zeros(shape[0] * shape[1], np.int64)
        high = np.zeros_like(tot)
        for pts in f.chunk_iterator(5_000_000):
            x, y = np.asarray(pts.x), np.asarray(pts.y)
            first = np.asarray(pts.return_number) == 1
            ci, cj = _floor_index(x, own[0]), _floor_index(y, own[1])
            ok = (ci >= 0) & (ci < ni) & (cj >= 0) & (cj < nj)
            fp = np.full(len(x), -1, np.int64)
            fp[ok] = lut[ci[ok] * nj + cj[ok]]
            hit = fp >= 0
            n_ret += np.bincount(fp[hit], minlength=len(origins))
            n_pul += np.bincount(fp[hit & first], minlength=len(origins))
            if with_grid:
                gi = np.clip(_floor_index(x, ref[0]) - gi0, 0, shape[0] - 1)
                gj = np.clip(_floor_index(y, ref[1]) - gj0, 0, shape[1] - 1)
                cell = gi * shape[1] + gj
                tot += np.bincount(cell[first], minlength=tot.size)
                high += np.bincount(cell[first & (np.asarray(pts.z) >= CANOPY_Z)], minlength=tot.size)
    out = {"stand": stand, "n_ret": n_ret, "n_pulse": n_pul}
    if with_grid:
        grid = (tot > 0) & (high >= CANOPY_SHARE * np.maximum(tot, 1))
        out.update(grid=grid.reshape(shape), offset=(gi0, gj0))
    return out


def count_synthetic(workers: int) -> pd.DataFrame:
    from scipy.ndimage import distance_transform_edt
    idx = SD.subset_index(SYN, columns=["stand_id", "sample_id", "total_lai", "prediction_origin_world",
                                        "augmentation"])
    idx = idx[idx.augmentation == "none"].reset_index(drop=True)
    scans = json.loads(SYN_SCANS.read_text())["stands"]
    meta = pd.DataFrame([stand_meta(s) for s in idx.stand_id], columns=["geometry", "foliage_pct", "height_m"])
    idx = pd.concat([idx, meta], axis=1)
    idx["x0"] = [float(o[0]) for o in idx.prediction_origin_world]
    idx["y0"] = [float(o[1]) for o in idx.prediction_origin_world]
    refs = idx.groupby("geometry")[["x0", "y0"]].min()
    top = idx.sort_values("foliage_pct").groupby("geometry").stand_id.last()
    jobs = []
    for stand, d in idx.groupby("stand_id", sort=True):
        geo = d.geometry.iloc[0]
        jobs.append((stand, scans[stand]["points_path"], d[["x0", "y0"]].to_numpy(),
                     refs.loc[geo].to_numpy(), stand == top[geo]))
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
        res = {r["stand"]: r for r in ex.map(_syn_stand, jobs)}
    idx["n_ret"], idx["n_pulse"], idx["buffer_m"] = 0, 0, np.nan
    for stand, d in idx.groupby("stand_id"):
        r = res[stand]
        idx.loc[d.index, "n_ret"], idx.loc[d.index, "n_pulse"] = r["n_ret"], r["n_pulse"]
        geo = d.geometry.iloc[0]
        g = res[top[geo]]
        padded = np.pad(g["grid"], 1, constant_values=False)       # outside the scan: no canopy
        dist = distance_transform_edt(padded) * CELL
        ci = np.rint((d.x0.to_numpy() - refs.loc[geo, "x0"]) / CELL).astype(np.int64)
        cj = np.rint((d.y0.to_numpy() - refs.loc[geo, "y0"]) / CELL).astype(np.int64)
        pi, pj = ci - g["offset"][0] + 1, cj - g["offset"][1] + 1
        inside = (pi >= 0) & (pi < padded.shape[0]) & (pj >= 0) & (pj < padded.shape[1])
        buf = np.zeros(len(d))
        buf[inside] = dist[pi[inside], pj[inside]]
        idx.loc[d.index, "buffer_m"] = buf
    return idx.drop(columns=["prediction_origin_world", "augmentation"]).rename(columns={"stand_id": "stand",
                                                                                        "total_lai": "label_lai"})


# ── tables ──────────────────────────────────────────────────────────────────
def stats(x: pd.Series) -> dict:
    q = np.percentile(x, [5, 25, 50, 75, 95])
    return dict(n_footprints=len(x), mean=float(np.mean(x)), p05=q[0], p25=q[1], median=q[2], p75=q[3], p95=q[4])


def tables(e: pd.DataFrame, s: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    sets = {f"ECOSENSE {k}": e[e.season == k] for k in ("leaf-off", "transition", "leaf-on")}
    sets |= {"ECOSENSE deciduous positions": e[e.group == "deciduous"],
             "ECOSENSE mixed/coniferous positions": e[e.group == "mixed_conifer"], "ECOSENSE all": e,
             "synthetic interior": s[s.interior], "synthetic all labelled": s,
             "synthetic interior, training stands (foliation <= 75 %)": s[s.interior & (s.foliage_pct <= 75)]}
    rows = []
    for name, d in sets.items():
        units = d.groupby(["lt", "date"]).ngroups if "lt" in d else d.stand.nunique()
        for m, _ in MEASURES:
            rows.append(dict(set=name, measure=m, units=units, **stats(d[m])))
    eco = e[e.HDHP_sub.notna()].assign(bin=lambda d: pd.cut(d.HDHP_sub, BINS, right=False, labels=LABS))
    syn = s[s.interior].assign(bin=lambda d: pd.cut(d.label_lai, BINS, right=False, labels=LABS))
    series = {"ECOSENSE all": eco, "ECOSENSE deciduous positions": eco[eco.group == "deciduous"],
              "ECOSENSE mixed/coniferous positions": eco[eco.group == "mixed_conifer"], "synthetic interior": syn}
    lrows = []
    for name, d in series.items():
        for b, g in d.groupby("bin", observed=True):
            units = g.groupby(["lt", "date"]).ngroups if "lt" in g else g.stand.nunique()
            for m, _ in MEASURES:
                lrows.append(dict(set=name, bin=str(b), measure=m, units=units, **stats(g[m])))
    lt = pd.DataFrame(lrows)
    med = lt.pivot_table(index=["bin", "measure"], columns="set", values="median")
    ratio = (med["synthetic interior"] / med["ECOSENSE all"]).rename("ratio_synthetic_to_ecosense").reset_index()
    lt = lt.merge(ratio, on=["bin", "measure"], how="left")
    return pd.DataFrame(rows), lt


# ── figure ──────────────────────────────────────────────────────────────────
def style(ax) -> None:
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def panel_box(ax, e, s, m, title) -> None:
    boxes = [("ECOSENSE\nLow-LAI\nseason", e[e.season == "leaf-off"][m], C_OFF),
             ("ECOSENSE\nHigh-LAI\nseason", e[e.season == "leaf-on"][m], C_ON),
             ("Synthetic", s[s.interior][m], C_SYN)]
    for p, (_, x, c) in enumerate(boxes):
        q05, q25, q50, q75, q95 = np.percentile(x, [5, 25, 50, 75, 95])
        ax.add_patch(plt.Rectangle((p - 0.3, q25), 0.6, q75 - q25, fc=c, ec=EDGE, lw=0.7, zorder=3))
        ax.plot([p - 0.3, p + 0.3], [q50, q50], color=INK if c == C_OFF else "white", lw=1.6, zorder=4)
        ax.plot([p, p], [q05, q25], color=EDGE, lw=0.7, zorder=2)
        ax.plot([p, p], [q75, q95], color=EDGE, lw=0.7, zorder=2)
        ax.text(p, q95, f"{q50:,.0f}", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(range(len(boxes)))
    ax.set_xticklabels([b[0] for b in boxes])
    ax.set_xlim(-0.6, len(boxes) - 0.4)
    ax.set_ylim(0, None)
    ax.set_title(title, loc="left", fontsize=8.5, color=INK)
    style(ax)


def panel_lai(ax, lt, m, title) -> None:
    x = {b: i for i, b in enumerate(LABS)}
    for name, c, mk, off in (("ECOSENSE all", C_ECO, "o", -0.07), ("synthetic interior", C_SYN, "D", 0.07)):
        d = lt[(lt.set == name) & (lt.measure == m)]
        px = np.array([x[b] for b in d.bin]) + off
        ax.vlines(px, d.p25, d.p75, color=c, lw=1.2, zorder=3)
        ax.plot(px, d["median"], marker=mk, ms=4, color=c, lw=1.1, mec="white", mew=0.5, zorder=4)
    n_eco = lt[(lt.set == "ECOSENSE all") & (lt.measure == m)].set_index("bin").units
    for b, i in x.items():
        ax.text(i, 0.02, f"{int(n_eco.get(b, 0))}", transform=ax.get_xaxis_transform(), ha="center",
                va="bottom", fontsize=6.5, color=C_ECO)
    ax.set_xticks(range(len(LABS)))
    ax.set_xticklabels(LABS)
    ax.set_xlabel("LAI", fontsize=8)
    ax.set_ylim(0, None)
    ax.set_title(title, loc="left", fontsize=8.5, color=INK)
    style(ax)


def figure(e, s, lt, out: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": "#888888",
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK})
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.4), gridspec_kw={"hspace": 0.5, "wspace": 0.3})
    for j, (m, lab) in enumerate(MEASURES):
        panel_box(axes[0, j], e, s, m, f"({'ab'[j]}) {lab}")
        panel_lai(axes[1, j], lt, m, f"({'cd'[j]}) {lab} by LAI")
        axes[0, j].set_ylabel(lab, fontsize=8)
        axes[1, j].set_ylabel(lab, fontsize=8)
    handles = [Line2D([], [], color=C_ECO, marker="o", ms=4, mec="white", label="ECOSENSE (HDHP-LAI of the position-date)"),
               Line2D([], [], color=C_SYN, marker="D", ms=4, mec="white", label="Synthetic (label LAI of the prediction column)"),
               Patch(fc="white", ec="white", label="numbers: ECOSENSE position-dates per LAI bin")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.01),
               handletextpad=0.5, columnspacing=1.2)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.95, bottom=0.12)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_point_density.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--outdir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--recount", action="store_true", help="rebuild the per-footprint count caches")
    a = ap.parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    ce, cs = a.outdir / "counts_ecosense.csv.gz", a.outdir / "counts_synthetic.csv.gz"
    if a.recount or not ce.exists():
        count_ecosense(a.workers).to_csv(ce, index=False, float_format="%.6g")
    if a.recount or not cs.exists():
        count_synthetic(a.workers).to_csv(cs, index=False, float_format="%.6g")
    e, s = annotate_ecosense(pd.read_csv(ce)), pd.read_csv(cs)
    s["interior"] = s["buffer_m"] >= np.where(s["height_m"] >= TALL_M, BUFFER_TALL_M, BUFFER_M)
    for d in (e, s):
        d["ret_m2"], d["pul_m2"] = d.n_ret / AREA_M2, d.n_pulse / AREA_M2
    gt, lt = tables(e, s)
    agreement = season_rules(a.outdir)
    gt.to_csv(a.outdir / "point_density_summary.csv", index=False, float_format="%.5g")
    lt.to_csv(a.outdir / "point_density_by_lai.csv", index=False, float_format="%.5g")
    figure(e, s, lt, a.outdir)
    print(f"ECOSENSE: {len(e):,} footprints, {e.groupby(['lt', 'date']).ngroups} trap-dates; synthetic: "
          f"{len(s):,} footprints of {s.stand.nunique()} stands, {int(s.interior.sum()):,} interior of "
          f"{s[s.interior].stand.nunique()} stands")
    with pd.option_context("display.width", 200):
        print(gt.round(1).to_string(index=False))
        print(lt[lt.set.isin(["ECOSENSE all", "synthetic interior"])].round(3).to_string(index=False))
    print(f"season rule of this figure against the HDHP-LAI rule of the main text, per date:\n{agreement}")
    print(f"wrote {a.outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
