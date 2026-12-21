#!/usr/bin/env python
"""The paper's ECOSENSE transfer figures for the second model generation (exp21*).

Five floats are drawn by their unchanged generators with the options named in their source
comments (the manuscript's results and appendix sections), but from the second generation's
trap-group results instead of runs/summary/exp14_17/trap_groups/. Only the models change, each to
the second-generation key in the same role (scripts/make_paper_v2.py ROLE_OF). The gap-fraction
baseline plot_gap stays, and the labels and colors stay the paper's.

    float                 generator and options                                   rebound
    fig:transfer          plot_transfer_bars_groups.py --reference HDHP           MAIN_TEXT
    fig:eco-scatter       plot_ecosense_scatter_groups.py --layout groups         pet.METHODS
    fig:eco-scatter-all   plot_ecosense_scatter_groups.py --layout references     pet.METHODS
    fig:eco-scatter-grid  plot_ecosense_scatter_grid.py                          METHODS
    fig:eco-timeseries    plot_ecosense_timeseries_groups.py --traps LT11 LT12    pet.METHODS

    MAIN_TEXT, METHODS  plot_gap, exp16b, exp16d, exp16, exp16c -> plot_gap, exp21b, exp21d, exp21, exp21c
    pet.METHODS         plot_gap, exp16d, exp16 -> plot_gap, exp21d, exp21 (pet = plot_ecosense_timeseries)

Every generator gets --groups-dir runs/summary/exp21_23/trap_groups and writes to its default
<groups-dir>/paper, and its GROUPS_DIR is rebound too. make_paper_v2.extend_ppf() adds the second
generation's order and labels to plot_paper_figures (ppf), through which the bar and grid figures
order and label their models. Each float is drawn in its own interpreter, as when its generator
runs alone: plot_ecosense_timeseries sets matplotlib rcParams at import, and
plot_transfer_bars_groups sets the hatch width while it draws. In one shared process the style of
one figure would carry into the next. A float stops with an error if any of its .pdf/.png files
below was not written to the output folder during the run.

Inputs   runs/summary/exp21_23/trap_groups/ (from scripts/make_paper_v2.py trapgroups)
             {all,deciduous,mixed_conifer}/results_{long,wide}.csv       bar values
             {all,deciduous,mixed_conifer}/pairs/<key>_{HDHP,DHP,LT}.csv  scatter points
             results_groups_long.csv                                     metric boxes, fits
             predictions_per_lt_date/<key>.csv, reference/trap_groups.csv  time series
Outputs  runs/summary/exp21_23/trap_groups/paper/
             fig_transfer_bars_groups_hdhp.{pdf,png}                   fig:transfer
             fig_ecosense_scatter_groups_hdhp.{pdf,png}                fig:eco-scatter
             fig_ecosense_scatter_references.{pdf,png}                 fig:eco-scatter-all
             fig_ecosense_scatter_grid_hdhp.{pdf,png}                  fig:eco-scatter-grid
             fig_ecosense_timeseries_groups_hdhp_LT11_LT12.{pdf,png}   fig:eco-timeseries
             fig_ecosense_timeseries_groups_hdhp_LT11.{pdf,png}, ..._LT12.{pdf,png}
                 (the one-trap figures that the time-series generator also writes)

`numbers` writes nothing. It prints the values that the figures show:
    - the bar values
    - the metric boxes, with the OLS fit and Pearson r recomputed from the pairs as a check
    - the seasonal levels of the time series at LT11 and LT12, uncalibrated and calibrated. As in
      the figure, the calibration regresses HDHP_sub on the prediction over all 24 traps and dates.
Leaf-on and leaf-off flights follow make_table_trap_groups.py (LEAF_ON, LEAF_OFF). A flight is
leaf-on when its deciduous-mean HDHP-LAI is above 0.8 times the maximum, and leaf-off when that
mean is below 0.5.

Run with the project env from the repo root:
    python scripts/make_paper_v2_ecosense.py
        (all five floats, then numbers)
    python scripts/make_paper_v2_ecosense.py \
        [transfer] [scatter-groups] [scatter-references] [scatter-grid] [timeseries] [numbers] [--out-root DIR]
    --out-root DIR: the summary tree of make_paper_v2.py (default runs/summary/exp21_23), read and written
"""
from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import make_paper_v2 as P2  # noqa: E402
import synthetic_data as SD  # noqa: E402  (rel: provenance strings)


@P2.under_out
def _paths() -> None:
    """The trap-group results under P2.OUT (rebound by --out-root)."""
    global TG, PAPER
    TG = P2.TG_OUT
    PAPER = TG / "paper"


GEN2_OF = {v1: v2 for v2, v1 in P2.ROLE_OF.items()}
# The models of the floats in the generators' order: MAIN_TEXT / METHODS, and pet.METHODS.
FIVE = ["plot_gap", "exp21b", "exp21d", "exp21", "exp21c"]
THREE = ["plot_gap", "exp21d", "exp21"]
TRAPS = ["LT11", "LT12"]
# Visible labels must not name a model generation, the z-shift or an experiment key.
FORBIDDEN = re.compile(r"v2|z-?shift|exp\d", re.IGNORECASE)
GROUPS = ("all", "deciduous", "mixed_conifer")
# (target, trap group) of the scatter panels: HDHP-LAI by group (fig:eco-scatter, the grid);
# LT-LAI on the deciduous and DHP-LAI on all traps (fig:eco-scatter-all, with HDHP-LAI on all)
SCATTER_CELLS = [("HDHP", g) for g in GROUPS] + [("LT", "deciduous"), ("DHP", "all")]
REF_COL = {"HDHP": "HDHP_sub", "DHP": "DHPLAI", "LT": "LTLAI"}


def swap(keys: list[str], expected: list[str]) -> list[str]:
    """The first-generation keys a generator hard-codes -> the second generation, by role."""
    out = [GEN2_OF.get(k, k) for k in keys]
    if out != expected:
        raise SystemExit(f"the generator lists {keys}, which swaps to {out}, not {expected}")
    return out


def check_labels(labels: list[str]) -> None:
    bad = [lab for lab in labels if FORBIDDEN.search(lab)]
    if bad:
        raise SystemExit(f"visible labels {bad} name a model generation or an experiment")


def gen2_methods(pet) -> list[dict]:
    """pet.METHODS with the second-generation keys. Label, color and subtitle stay. The bundle
    glob, which these generators do not read, follows the key so that it stays consistent."""
    keys = swap([m["key"] for m in pet.METHODS], THREE)
    out = [dict(m, key=k, bundle=m["bundle"].replace(m["key"], k))
           for m, k in zip(pet.METHODS, keys)]
    check_labels([m["label"] for m in out])
    return out


def run_main(gen, argv: list[str]) -> None:
    sys.argv = [Path(gen.__file__).name, *argv]
    gen.main()


# --------------------------------------------------------------------------- #
# floats                                                                      #
# --------------------------------------------------------------------------- #
def draw_transfer() -> None:
    ppf = P2.extend_ppf()
    import plot_transfer_bars_groups as gen
    gen.MAIN_TEXT = swap(gen.MAIN_TEXT, FIVE)     # the default of its --models
    gen.GROUPS_DIR = TG
    check_labels([ppf.MODEL_LABEL[k] for k in gen.MAIN_TEXT])
    run_main(gen, ["--reference", "HDHP", "--groups-dir", str(TG)])


def draw_scatter(layout: str) -> None:
    import plot_ecosense_timeseries as pet
    pet.METHODS = gen2_methods(pet)
    import plot_ecosense_scatter_groups as gen
    gen.GROUPS_DIR = TG
    run_main(gen, ["--layout", layout, "--groups-dir", str(TG)])


def draw_grid() -> None:
    ppf = P2.extend_ppf()
    import plot_ecosense_scatter_grid as gen
    gen.METHODS = swap(gen.METHODS, FIVE)
    gen.GROUPS_DIR = TG
    check_labels([ppf.MODEL_LABEL[k] for k in gen.METHODS])
    run_main(gen, ["--groups-dir", str(TG)])


def draw_timeseries() -> None:
    import plot_ecosense_timeseries as pet
    pet.METHODS = gen2_methods(pet)
    import plot_ecosense_timeseries_groups as gen
    gen.GROUPS_DIR = TG
    run_main(gen, ["--traps", *TRAPS, "--groups-dir", str(TG)])


# --------------------------------------------------------------------------- #
# numbers                                                                     #
# --------------------------------------------------------------------------- #
def _formatted(df: pd.DataFrame, fmt: str = "{:.3f}") -> pd.DataFrame:
    """Every cell of ``df`` formatted with ``fmt``."""
    out = df.copy().astype(object)
    for c in df.columns:
        out[c] = [fmt.format(a) for a in df[c]]
    return out


def _bar_values(bars, tg_dir: Path, keys: list[str], label: dict) -> pd.DataFrame:
    bars.GROUPS_DIR = tg_dir
    df, _ = bars.load("HDHP", keys)               # what the bar figure draws
    df = df.set_index(["model", "trap_group"])
    rows = [dict(metric=metric, method=label[k], **{g: df.at[(k, g), metric] for g in GROUPS})
            for metric in ("R2_1to1", "R2_fit", "MAE", "MAE_fit") for k in keys]
    return pd.DataFrame(rows).set_index(["metric", "method"])


def _scatter_values(tg_dir: Path, keys5: list[str], keys3: list[str],
                    label: dict) -> pd.DataFrame:
    """The metric boxes of the scatter panels, with the OLS fit of prediction on reference and
    Pearson r recomputed from the drawn pairs. The HDHP-LAI panels hold all five methods (the
    grid), the LT-LAI and DHP-LAI panels the three of pet.METHODS (fig:eco-scatter-all)."""
    res = pd.read_csv(tg_dir / "results_groups_long.csv")
    res = res[res["woody_variant"] == "mean (primary)"].set_index(["model", "trap_group", "target"])
    rows = []
    for t, g in SCATTER_CELLS:
        for k in (keys5 if t == "HDHP" else keys3):
            r = res.loc[(k, g, t)]
            d = pd.read_csv(tg_dir / g / "pairs" / f"{k}_{t}.csv").dropna(
                subset=[REF_COL[t], "model_LAI"])
            x, y = d[REF_COL[t]].to_numpy(), d["model_LAI"].to_numpy()
            slope, icpt = np.polyfit(x, y, 1)
            pr = float(np.corrcoef(x, y)[0, 1])
            r2 = 1 - np.sum((y - x) ** 2) / np.sum((x - x.mean()) ** 2)
            mae = float(np.mean(np.abs(y - x)))
            for name, a, b in (("n", len(d), r["n"]), ("slope", slope, r["fit_slope"]),
                               ("intercept", icpt, r["fit_intercept"]), ("r", pr, r["pearson_r"]),
                               ("R2_1to1", r2, r["r2"]), ("MAE", mae, r["mae"]),
                               ("R2_fit", pr ** 2, r["fit_r2"])):
                if abs(float(a) - float(b)) > 5e-4:
                    raise SystemExit(f"{tg_dir.name} {k} {g} {t}: {name} {a} from the pairs, "
                                     f"{b} in results_groups_long.csv")
            rows.append(dict(panel=f"{t}/{g}", method=label[k], n=int(r["n"]),
                             R2_1to1=r["r2"], MAE=r["mae"], R2_fit=r["fit_r2"],
                             slope=r["fit_slope"], intercept=r["fit_intercept"], r=r["pearson_r"]))
    return pd.DataFrame(rows).set_index(["panel", "method"])


def _series_values(pet, tg_dir: Path, keys: list[str], label: dict, leaf_on: float,
                   leaf_off: float) -> tuple[pd.DataFrame, dict]:
    """Seasonal levels of the drawn time series at TRAPS, at the flights with HDHP-LAI."""
    paired = {k: pd.read_csv(tg_dir / "all" / "pairs" / f"{k}_HDHP.csv") for k in keys}
    calib = pet.calibration(paired, "HDHP_sub")   # what the figure applies
    for k in keys:                                # the drawn series are these values
        pld = pd.read_csv(tg_dir / "predictions_per_lt_date" / f"{k}.csv")
        m = paired[k].merge(pld, on=["lt", "date"], suffixes=("", "_pld"))
        if len(m) != len(paired[k]) or not np.allclose(m["model_LAI"], m["model_LAI_pld"]):
            raise SystemExit(f"{tg_dir.name} {k}: pairs and predictions_per_lt_date disagree")
    p0 = paired[keys[0]]
    dec = p0[p0["trap_group"] == "deciduous"].groupby("date")["HDHP_sub"].mean()
    on = set(dec[dec > leaf_on * dec.max()].index)
    off = set(dec[dec < leaf_off].index)
    rows = []
    for trap in TRAPS:
        for k in keys:
            d = paired[k][paired[k]["lt"] == trap].sort_values("date")
            ref = d["HDHP_sub"].to_numpy()
            is_on, is_off = d["date"].isin(on).to_numpy(), d["date"].isin(off).to_numpy()
            a, b = calib[k]
            for state, pred in (("uncalibrated", d["model_LAI"].to_numpy()),
                                ("calibrated", a * d["model_LAI"].to_numpy() + b)):
                per_flight = pred[is_on] / ref[is_on]
                rows.append(dict(
                    trap=trap, method=label[k], state=state,
                    leaf_on=pred[is_on].mean(), leaf_off=pred[is_off].mean(),
                    on_over_hdhp=pred[is_on].mean() / ref[is_on].mean(),
                    on_over_hdhp_min=per_flight.min(), on_over_hdhp_max=per_flight.max(),
                    off_minus_hdhp=pred[is_off].mean() - ref[is_off].mean(),
                    off_over_on=pred[is_off].mean() / pred[is_on].mean(),
                    mae=np.mean(np.abs(pred - ref)), r=np.corrcoef(pred, ref)[0, 1]))
            if k == keys[0]:
                rows.append(dict(trap=trap, method="HDHP-LAI", state="reference",
                                 leaf_on=ref[is_on].mean(), leaf_off=ref[is_off].mean(),
                                 on_over_hdhp=1.0, on_over_hdhp_min=1.0, on_over_hdhp_max=1.0,
                                 off_minus_hdhp=0.0,
                                 off_over_on=ref[is_off].mean() / ref[is_on].mean(),
                                 mae=0.0, r=1.0))
    flights = dict(leaf_on=sorted(on), leaf_off=sorted(off),
                   calib={label[k]: calib[k] for k in keys})
    return pd.DataFrame(rows).set_index(["trap", "method", "state"]), flights


def numbers() -> None:
    import make_table_trap_groups as tg           # LEAF_ON, LEAF_OFF
    import plot_ecosense_timeseries as pet        # calibration()
    import plot_transfer_bars_groups as bars      # load()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    label = {k: P2.LABEL[k] for k in FIVE}
    print(f"cells: {SD.rel(TG)}")

    print("\nfig:transfer, bar values against HDHP-LAI (all = the plain bars)")
    print(_formatted(_bar_values(bars, TG, FIVE, label)).to_string())

    print("\nfig:eco-scatter, -all and -grid: metric boxes (results_groups_long.csv, mean "
          "(primary)), fit = OLS of prediction on reference, r = Pearson; checked against the pairs")
    s2 = _scatter_values(TG, FIVE, THREE, label)
    print(_formatted(s2.drop(columns="n")).assign(n=s2["n"]).to_string())

    print(f"\nfig:eco-timeseries at {', '.join(TRAPS)}: means over the leaf-on and leaf-off "
          f"flights with HDHP-LAI (make_table_trap_groups LEAF_ON={tg.LEAF_ON}, "
          f"LEAF_OFF={tg.LEAF_OFF}); on_over_hdhp = leaf-on mean over that of HDHP-LAI "
          f"(min/max: per flight); off_over_on < 1 is a winter decline; mae and r over the "
          f"trap's flights")
    t2, f2 = _series_values(pet, TG, THREE, label, tg.LEAF_ON, tg.LEAF_OFF)
    print(f"  leaf-on flights:  {', '.join(f2['leaf_on'])}")
    print(f"  leaf-off flights: {', '.join(f2['leaf_off'])}")
    for m in f2["calib"]:
        a2, b2 = f2["calib"][m]
        print(f"  calibration {m:22s} HDHP_sub = {a2:.3f} x {b2:+.3f}")
    print(_formatted(t2, "{:.2f}").to_string())


# --------------------------------------------------------------------------- #
FLOATS = {"transfer": draw_transfer,
          "scatter-groups": lambda: draw_scatter("groups"),
          "scatter-references": lambda: draw_scatter("references"),
          "scatter-grid": draw_grid,
          "timeseries": draw_timeseries}
# the files each float must leave in PAPER, as .pdf and .png
OUTPUTS = {"transfer": ["fig_transfer_bars_groups_hdhp"],
           "scatter-groups": ["fig_ecosense_scatter_groups_hdhp"],
           "scatter-references": ["fig_ecosense_scatter_references"],
           "scatter-grid": ["fig_ecosense_scatter_grid_hdhp"],
           "timeseries": [f"fig_ecosense_timeseries_groups_hdhp_{t}"
                          for t in (*TRAPS, "_".join(TRAPS))]}


def draw(name: str) -> None:
    t0 = time.time()
    FLOATS[name]()
    missing = [f"{s}.{e}" for s in OUTPUTS[name] for e in ("pdf", "png")
               if not (PAPER / f"{s}.{e}").exists()
               or (PAPER / f"{s}.{e}").stat().st_mtime < t0 - 1]
    if missing:
        raise SystemExit(f"{name}: not written to {PAPER}: {missing}")


def main() -> int:
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__)
        return 0
    root, argv = P2.pop_out_root(sys.argv[1:])
    P2.set_out_root(root)
    todo = argv or [*FLOATS, "numbers"]
    unknown = [t for t in todo if t not in FLOATS and t != "numbers"]
    if unknown:
        raise SystemExit(f"unknown float(s) {unknown}; choose from {[*FLOATS, 'numbers']}")
    if not (TG / "results_groups_long.csv").exists():
        raise SystemExit(f"{TG} is missing; run scripts/make_paper_v2.py trapgroups first")
    if len(todo) == 1:
        if todo[0] == "numbers":
            numbers()
        else:
            draw(todo[0])
        return 0
    for t in todo:                                # each float in a fresh interpreter
        print(f"--- {t}", flush=True)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), t, *P2.out_root_argv()], check=True,
                       cwd=REPO)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
