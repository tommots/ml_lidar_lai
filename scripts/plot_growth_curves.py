#!/usr/bin/env python
"""Growth curves of the six tree species: height against the number of The Grove flushes (Appendix B).

One panel per species, shared axes, drawn in ink only (the panel title carries the species), FIG_H (3.5 in) tall; it
opens Appendix B, above the paragraph that explains it (2026-12-09: the margins are fixed in inches, so labels and
legend keep their space at any FIG_H):
- **Simulated growth**: the height after each flush of the one tree per species, grown alone, that growpy's growth model
  was fitted to (``growth_models/selected_<species>/height_curve.json``; growpy ``utils/analysis.py`` records the
  height after each ``grove.simulate(1)``, so value i belongs to flush i + 1). growpy simulated 50 flushes (49 recorded
  for oak, a timeout), fewer than the largest counts it then assigned. ``--stage simulate`` therefore grows the same
  tree again, past the largest count of its species (added 2026-12-09, for a simulated line through all target
  heights): The Grove core of the growpy environment, growpy's preset copy with ``drop_decay = 0`` and growpy's seed,
  as ``SpeciesGrowthAnalyzer`` does. The plot stage stops unless the first flushes of that run equal growpy's
  recorded curve, so the drawn curve is growpy's own run, continued.
- **Linear model**: growpy sets the flushes of each tree from its target height as
  ``max(1, int(coef * height + intercept))`` (``growth_model.json``; ``core/tree.py``
  ``calculate_growth_cycles_from_height``). The model is fitted to the flush index counted from zero
  (``analysis.py`` ``create_growth_model_for_species``), so the drawn line, height = (flushes - intercept) / coef,
  runs one flush left of the simulated curve, and the floor removes up to one more flush. Each line ends at the
  largest count of its species.
- **Target height**: the target height of the stands at the flush count growpy gave each species. The total in every
  stand's ``forest_generation_*.log`` ("Simulating growth cycles: .../N") must equal the largest of these counts,
  because growpy starts the trees that need fewer flushes later; the script stops if any stand disagrees.

Inputs (read-only)
------------------
    growpy root (ml_lidar_lai.utils.upstream, name "growpy"):
        data/assets/growth_models/selected_<species>/{growth_model.json,height_curve.json,metadata.json}
        data/assets/presets/selected_<species>.seed.json      (simulate stage)
        src/the_grove_22/modules/the_grove_22_core           (simulate stage, run by "growpy_python")
        data/output/ml_data/done/<stand>/{forest_generation_*.log,<layout>.csv}
    data/v2/voxels_1m/stands_index.parquet                   the stands and their mesh folders

Outputs (``--outdir``, default runs/summary/growth_curves)
----------------------------------------------------------
    simulated/selected_<species>.json / .log   the continued single-tree runs (simulate stage; CPU, beech about 2 h)
    fig_growth_curves.pdf / .png        the figure, 16 cm wide
    fig_growth_curves_numbers.json      every value the caption and the text use
    flush_counts_per_stand.csv          species, target height, flushes per species and logged total per stand id

Usage
-----
    python scripts/plot_growth_curves.py --stage simulate     (conda env ml_lidar_lai; starts the growpy env itself)
    python scripts/plot_growth_curves.py                      (plot stage, the default)
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ml_lidar_lai.utils import upstream as U  # noqa: E402
import plot_grove_meshes as G                  # noqa: E402  (FIG_W, INK, MUTED)

import matplotlib                              # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                # noqa: E402
from matplotlib.lines import Line2D            # noqa: E402

# The paper's species order and names (Methods: "beech, oak, birch, maple, Scots pine, and silver fir"), keyed by
# growpy's growth-model folder.
SPECIES = [
    ("selected_european_beech", "Beech"),
    ("selected_european_oak", "Oak"),
    ("selected_paper_birch", "Birch"),
    ("selected_sycamore_maple", "Maple"),
    ("selected_scots_pine", "Scots pine"),
    ("selected_silver_fir", "Silver fir"),
]
FS_TICK, FS_LABEL, FS_TITLE, FS_LEGEND = 8.5, 9.5, 10.0, 8.5     # floats.md §4
XMAX, YMAX = 105, 32
FIG_H = 3.5                # figure height [in]; 16 cm wide (plot_grove_meshes.FIG_W)
TOP_IN, BOTTOM_IN = 0.26, 0.75   # space above the top panels and below the bottom panels [in]
RE_TOTAL = re.compile(r"Simulating growth cycles:\s*\d+%\|[^|]*\|\s*\d+/(\d+)")
EXTRA_FLUSHES = 3          # the simulate stage grows each tree this many flushes past the largest count of its species

# The simulate stage's worker, run by the growpy environment's interpreter. It repeats growpy's growth-model run
# (utils/analysis.py: SpeciesGrowthAnalyzer.apply_species_preset and generate_height_curve_for_species) without its
# timeout: growpy's preset copy with drop_decay = 0, growpy's seed, one tree at the origin, one grove.simulate(1) per
# flush, and the running maximum of the highest node as the height. It rewrites its JSON every 5 flushes.
_WORKER = r'''
import json, sys, time
from pathlib import Path
growpy, key, n, out, seed = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5])
sys.path.insert(0, str(growpy / "src/the_grove_22/modules"))
import the_grove_22_core as gc
data = json.loads((growpy / "data/assets/presets" / f"{key}.seed.json").read_text())
data["drop_decay"] = 0.0
grove = gc.Grove()
grove.clear_trees()
grove.set_random_seed(seed)
grove.set_properties(gc.io.properties_from_json_string(json.dumps(data)))
grove.clear_trees()
grove.add_new_tree(gc.Vector(0, 0, 0), gc.Vector(0, 0, 1), 0)

def max_z(branch):
    best = 0.0
    for node in getattr(branch, "nodes", None) or []:
        if node.pos.z > best:
            best = node.pos.z
        for side in getattr(node, "side_branches", None) or []:
            best = max(best, max_z(side))
    return best

heights, seconds, running, t0 = [], [], 0.0, time.time()
for i in range(n):
    grove.simulate(1)
    running = max(running, max_z(grove.trees[0]) if grove.trees else 0.0)
    heights.append(running)
    seconds.append(round(time.time() - t0, 1))
    if (i + 1) % 5 == 0 or i + 1 == n:
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps({"species": key, "seed": seed, "drop_decay": 0.0, "flushes_planned": n,
                                   "height_curve": heights, "elapsed_s": seconds}, indent=1))
        tmp.replace(out)
    print(f"{key} flush {i + 1}/{n}: {running:.3f} m ({time.time() - t0:.0f} s)", flush=True)
'''


def species_key(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


def load_models(growpy: Path) -> dict:
    out = {}
    for key, _ in SPECIES:
        d = growpy / "data/assets/growth_models" / key
        m = json.loads((d / "growth_model.json").read_text())
        curve = [float(h) for h in json.loads((d / "height_curve.json").read_text())["height_curve"]]
        meta = json.loads((d / "metadata.json").read_text())
        if any(b < a for a, b in zip(curve, curve[1:])):
            raise SystemExit(f"{key}: the simulated height curve is not monotone")
        if int(meta["num_seeds"]) != 1 or len(meta["seeds_tested"]) != 1:
            raise SystemExit(f"{key}: the growth model averages several seeds; the simulate stage repeats one")
        out[key] = {"coef": float(m["coef"]), "intercept": float(m["intercept"]), "curve": curve,
                    "seeds": int(meta["num_seeds"]), "seed": int(meta["seeds_tested"][0]),
                    "planned_flushes": int(meta["planned_cycles"]), "timeouts": int(meta.get("timeouts", 0))}
    return out


def target_points(stands: pd.DataFrame) -> pd.DataFrame:
    """One row per species, target height and assigned flush count, with the number of stand ids."""
    pts = []
    for _, r in stands.iterrows():
        for kv in r.flushes_per_species.split(";"):
            k, v = kv.split("=")
            pts.append({"species": k, "target_height_m": r.target_height_m, "flushes": int(v)})
    return (pd.DataFrame(pts).groupby(["species", "target_height_m", "flushes"]).size()
            .rename("n_stand_ids").reset_index())


def stage_simulate(models: dict, pts: pd.DataFrame, outdir: Path) -> None:
    """Grow growpy's single tree of each species again, past the largest flush count of the species."""
    U.require("growpy_python")
    growpy, py = U.get("growpy"), U.get("growpy_python")
    sim = outdir / "simulated"
    sim.mkdir(parents=True, exist_ok=True)
    procs = []
    for key, _ in SPECIES:
        m = models[key]
        n = max(m["planned_flushes"], int(pts[pts.species == key].flushes.max()) + EXTRA_FLUSHES)
        out = sim / f"{key}.json"
        if out.exists() and len(json.loads(out.read_text())["height_curve"]) >= n:
            print(f"{key}: {n} flushes already simulated")
            continue
        log = open(sim / f"{key}.log", "w")
        cmd = ["nice", "-n", "10", str(py), "-c", _WORKER, str(growpy), key, str(n), str(out), str(m["seed"])]
        procs.append((key, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log))
        print(f"{key}: simulating {n} flushes (seed {m['seed']}), log {sim / (key + '.log')}", flush=True)
    failed = []
    for key, p, log in procs:
        if p.wait() != 0:
            failed.append(key)
        log.close()
    if failed:
        raise SystemExit(f"the simulation failed for {failed}; see {sim}/<species>.log")


def simulated_curve(key: str, model: dict, outdir: Path):
    """The continued single-tree run of the simulate stage, checked against growpy's recorded curve (None if absent)."""
    f = outdir / "simulated" / f"{key}.json"
    if not f.exists():
        return None
    ext = [float(h) for h in json.loads(f.read_text())["height_curve"]]
    rec = model["curve"]
    if len(ext) < len(rec) or max(abs(a - b) for a, b in zip(ext, rec)) > 1e-9:
        raise SystemExit(f"{key}: the simulate stage does not reproduce growpy's recorded height curve")
    return ext


def flushes(model: dict, height: float) -> int:
    """growpy's count, core/tree.py calculate_growth_cycles_from_height."""
    return max(1, int(model["coef"] * height + model["intercept"]))


def read_stands(growpy: Path, models: dict) -> pd.DataFrame:
    index = pd.read_parquet(ROOT / "data/v2/voxels_1m/stands_index.parquet")
    rows = []
    for sid, mesh in zip(index.stand_id, index.mesh_path):
        folder = Path(mesh).parent
        if not folder.is_dir():                     # recorded path from another machine: map it to the local growpy
            folder = growpy / "data/output/ml_data/done" / sid
        h_id = float(re.search(r"height(\d+)m", sid).group(1))
        csvs, logs = sorted(folder.glob("*.csv")), sorted(folder.glob("forest_generation_*.log"))
        if len(csvs) != 1 or len(logs) != 1:
            raise SystemExit(f"{sid}: expected one layout CSV and one generation log, found {len(csvs)} and {len(logs)}")
        layout = pd.read_csv(csvs[0])
        if set(layout["height"].astype(float)) != {h_id}:
            raise SystemExit(f"{sid}: layout heights differ from the stand id ({h_id} m)")
        keys = sorted({species_key(s) for s in layout["species"]})
        unknown = [k for k in keys if k not in models]
        if unknown:
            raise SystemExit(f"{sid}: no growth model for {unknown}")
        per = {k: flushes(models[k], h_id) for k in keys}
        totals = set(RE_TOTAL.findall(logs[0].read_text(errors="replace")))
        if len(totals) != 1:
            raise SystemExit(f"{sid}: expected one growth-cycle total in {logs[0].name}, found {sorted(totals)}")
        total = int(totals.pop())
        if total != max(per.values()):
            raise SystemExit(f"{sid}: log total {total} != model maximum {max(per.values())} ({per})")
        rows.append({"stand_id": sid, "target_height_m": h_id, "logged_total_flushes": total,
                     "flushes_per_species": ";".join(f"{k}={v}" for k, v in per.items())})
    return pd.DataFrame(rows)


def needed(curve: list, height: float):
    """Flushes the single simulated tree needed to reach ``height`` (None above its simulated range)."""
    for i, h in enumerate(curve):
        if h >= height:
            return i + 1
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--outdir", type=Path, default=ROOT / "runs/summary/growth_curves")
    ap.add_argument("--stage", choices=("simulate", "plot", "all"), default="plot",
                    help="simulate: continue the single-tree runs (growpy env, CPU); plot: the figure (default)")
    args = ap.parse_args()
    U.require("growpy")
    growpy = U.get("growpy")
    models = load_models(growpy)
    stands = read_stands(growpy, models)
    pts = target_points(stands)
    args.outdir.mkdir(parents=True, exist_ok=True)
    if args.stage in ("simulate", "all"):
        stage_simulate(models, pts, args.outdir)
        if args.stage == "simulate":
            return
    stands.to_csv(args.outdir / "flush_counts_per_stand.csv", index=False)
    for stale in ("heights_reached_per_tree.csv",):           # output of an earlier version of this script
        (args.outdir / stale).unlink(missing_ok=True)
    if pts.flushes.max() >= XMAX or pts.target_height_m.max() >= YMAX:
        raise SystemExit("data outside the plotted range; raise XMAX or YMAX")
    ext = {key: simulated_curve(key, models[key], args.outdir) for key, _ in SPECIES}
    if any(v is None for v in ext.values()) and any(v is not None for v in ext.values()):
        raise SystemExit("the simulate stage covers only some species; run --stage simulate first")
    for key, _ in SPECIES:
        if ext[key] is not None and len(ext[key]) < int(pts[pts.species == key].flushes.max()):
            raise SystemExit(f"{key}: the continued run ends before the largest flush count; run --stage simulate")

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 3, figsize=(G.FIG_W, FIG_H), sharex=True, sharey=True)
    numbers = {"n_stand_ids": int(len(stands)), "all_logged_totals_match_model": True,
               "max_flushes_assigned": int(pts.flushes.max()), "species": {}}
    numbers["simulated_curve_source"] = ("growpy growth-model run continued by --stage simulate"
                                         if ext[SPECIES[0][0]] is not None else "growpy growth-model run")
    for ax, (key, name) in zip(axes.flat, SPECIES):
        m = models[key]
        curve = ext[key] if ext[key] is not None else m["curve"]
        p = pts[pts.species == key]
        f_end = int(p.flushes.max())
        f_line = np.linspace(max(1.0, m["coef"] * 1.0 + m["intercept"]), f_end, 200)
        ax.plot(f_line, (f_line - m["intercept"]) / m["coef"], color=G.MUTED, lw=1.0, ls=(0, (4, 2.5)), zorder=1)
        ax.plot(np.arange(1, len(curve) + 1), curve, color=G.INK, lw=1.6, solid_capstyle="round", zorder=2)
        ax.scatter(p.flushes, p.target_height_m, s=20, color=G.INK, lw=0, zorder=3)
        ax.set_title(name, fontsize=FS_TITLE, color=G.INK, pad=4)
        ax.set_xlim(0, XMAX)
        ax.set_ylim(0, YMAX)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_yticks([0, 10, 20, 30])
        ax.tick_params(labelsize=FS_TICK, colors=G.INK, length=3, width=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_linewidth(0.6)
            ax.spines[s].set_color(G.INK)
        ax.grid(color="#e6e6e6", lw=0.5, zorder=0)
        targets = []
        for _, r in p.iterrows():
            n_rec = needed(m["curve"], r.target_height_m)         # within growpy's recorded run only
            n_need = needed(curve, r.target_height_m)             # within the drawn (continued) run
            after = curve[int(r.flushes) - 1] if int(r.flushes) <= len(curve) else None
            targets.append({
                "target_height_m": float(r.target_height_m), "flushes_assigned": int(r.flushes),
                "n_stand_ids": int(r.n_stand_ids),
                "flushes_single_tree_needed_recorded_run": n_rec,
                "flushes_single_tree_needed": n_need,
                "single_tree_height_after_assigned_m": round(after, 2) if after is not None else None,
                "target_minus_height_after_assigned_m": (round(float(r.target_height_m) - after, 2)
                                                         if after is not None else None),
                "extrapolated": int(r.flushes) > len(m["curve"]),
            })
        numbers["species"][name] = {
            "growth_model_folder": key, "flushes_per_m": round(m["coef"], 4), "intercept": round(m["intercept"], 4),
            "recorded_flushes": len(m["curve"]), "planned_flushes": m["planned_flushes"], "timeouts": m["timeouts"],
            "simulated_height_after_last_recorded_flush_m": round(m["curve"][-1], 2), "simulated_seeds": m["seeds"],
            "seed": m["seed"], "drawn_flushes": len(curve), "drawn_height_after_last_flush_m": round(curve[-1], 2),
            # height gained per flush over the first and the last 10 drawn flushes: does the growth slow down?
            "gain_per_flush_first10_m": round(float(np.diff(curve)[:10].mean()), 3),
            "gain_per_flush_last10_m": round(float(np.diff(curve)[-10:].mean()), 3),
            "max_flushes_assigned": f_end, "targets": targets,
        }
    for ax in axes[1, :]:
        ax.set_xlabel("Flushes", fontsize=FS_LABEL, color=G.INK)
    for ax in axes[:, 0]:
        ax.set_ylabel("Height [m]", fontsize=FS_LABEL, color=G.INK)
    handles = [
        Line2D([], [], color=G.INK, lw=1.6, label="Simulated growth"),
        Line2D([], [], color=G.MUTED, lw=1.0, ls=(0, (4, 2.5)), label="Linear model"),
        Line2D([], [], color=G.INK, lw=0, marker="o", ms=4.5, label="Target height"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=FS_LEGEND,
               labelcolor=G.INK, handlelength=2.2, columnspacing=2.2, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.085, right=0.99, top=1 - TOP_IN / FIG_H, bottom=BOTTOM_IN / FIG_H, wspace=0.12,
                        hspace=0.42)
    fig.savefig(args.outdir / "fig_growth_curves.pdf")
    fig.savefig(args.outdir / "fig_growth_curves.png", dpi=200)

    # deficits: flushes needed by the single tree minus flushes assigned, within growpy's recorded run (the range the
    # linear models were fitted to) and over every target the drawn run reaches
    gaps = [t["flushes_single_tree_needed_recorded_run"] - t["flushes_assigned"]
            for s in numbers["species"].values() for t in s["targets"] if t["flushes_single_tree_needed_recorded_run"]]
    numbers["flush_deficit_within_simulated_range"] = {"min": int(min(gaps)), "max": int(max(gaps)), "n": len(gaps)}
    gaps = [t["flushes_single_tree_needed"] - t["flushes_assigned"]
            for s in numbers["species"].values() for t in s["targets"] if t["flushes_single_tree_needed"]]
    n_all = sum(len(s["targets"]) for s in numbers["species"].values())
    numbers["flush_deficit_drawn_run"] = {"min": int(min(gaps)), "max": int(max(gaps)), "n": len(gaps),
                                          "n_targets": n_all}
    short = [t["target_minus_height_after_assigned_m"]
             for s in numbers["species"].values() for t in s["targets"]
             if t["target_minus_height_after_assigned_m"] is not None]
    numbers["target_minus_height_after_assigned_m"] = {"min": round(min(short), 2), "max": round(max(short), 2),
                                                       "n": len(short), "n_targets": n_all}
    per_m = [s["flushes_per_m"] for s in numbers["species"].values()]
    numbers["flushes_per_m_range"] = {"min": round(min(per_m), 1), "max": round(max(per_m), 1)}
    top = [s["simulated_height_after_last_recorded_flush_m"] for s in numbers["species"].values()]
    numbers["simulated_height_range_m"] = {"min": round(min(top), 1), "max": round(max(top), 1)}
    (args.outdir / "fig_growth_curves_numbers.json").write_text(json.dumps(numbers, indent=2))
    print(f"{len(stands)} stand ids, all logged totals equal the model; flushes per m "
          f"{numbers['flushes_per_m_range']}; deficit {numbers['flush_deficit_within_simulated_range']}")
    print(f"wrote {args.outdir}/fig_growth_curves.pdf")


if __name__ == "__main__":
    main()
