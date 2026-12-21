#!/usr/bin/env python
"""The main-text figures with RMSE in place of MAE, and the RMSE numbers of the main-text prose.

The main text reports the RMSE and the appendix adds the MAE. The calibration is a least-squares fit, so
it never raises the calibrated RMSE above the uncalibrated one. The calibrated MAE can exceed the
uncalibrated MAE, and it does for every trained model on the synthetic test stands.

Three main-text figures print an error. Each is drawn by its generator, unchanged, with the
second-generation keys, paths and exclusions of its make_paper_v2_* wrapper. This script swaps
only the error metric, by rebinding in the generator's module:

    float            generator                                        wrapper reused            rebound here
    fig:synthetic    plot_synthetic_bars.py                           make_paper_v2_tables.py   ROWS, load (+ RMSE_fit)
    fig:transfer     plot_transfer_bars_groups.py --reference HDHP    make_paper_v2_ecosense.py PANELS, ROW_LABELS, load (+ RMSE_fit)
    fig:eco-scatter  plot_ecosense_scatter_groups.py --layout groups  make_paper_v2_ecosense.py metric_box (MAE -> RMSE, + RMSE_fit)

The fourth step, `numbers`, writes the RMSE values that the Results and the Discussion quote,
with the per-group standard deviation of HDHP-LAI that explains why R2 and RMSE can rank the two
litter-trap groups differently.

Inputs
------
    runs/summary/exp21_23/v2_foliage_max75_zshift/results_{long,wide}.csv    synthetic RMSE, RMSE_fit
    runs/summary/exp21_23/trap_groups/<group>/results_{long,wide}.csv        ECOSENSE per trap group
    runs/summary/exp21_23/trap_groups/results_groups_long.csv                metric boxes, group numbers
    runs/summary/exp21_23/trap_groups/paper_basis/results_wide.csv           all 24 litter traps
    runs/summary/exp21_23/trap_groups/<group>/pairs/plot_gap_HDHP.csv        HDHP-LAI per trap group

Outputs (runs/summary/exp21_23/main_text_rmse/)
-----------------------------------------------
    fig_synthetic_bars_rmse.{pdf,png}                  fig:synthetic
    fig_transfer_bars_groups_hdhp_rmse.{pdf,png}       fig:transfer
    fig_ecosense_scatter_groups_hdhp_rmse.{pdf,png}    fig:eco-scatter
    text_numbers.csv                                   quantity, model, trap_group, value, source

The MAE versions stay where their own wrappers write them. Each step runs in its own process, as
in make_paper_v2_ecosense.py, because the generators set matplotlib rcParams while they draw.

Run with the project env:
    python scripts/make_paper_v2_rmse.py \
        [synthetic] [transfer] [scatter] [numbers]        (default: all four)  [--out-root DIR]
    --out-root DIR: the summary tree of make_paper_v2.py (default runs/summary/exp21_23), read and written

The uncalibrated errors print as MAE_{1:1} and RMSE_{1:1}, next to MAE_fit and RMSE_fit.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import make_paper_v2 as P2  # noqa: E402
import synthetic_data as SD  # noqa: E402  (rel: provenance strings)


@P2.under_out
def _paths() -> None:
    """The outputs and trap-group results under P2.OUT (rebound by --out-root)."""
    global OUT, TG
    OUT = P2.OUT / "main_text_rmse"
    TG = P2.TG_OUT


ERROR_LABEL = "RMSE [LAI]"
# The scatter metric box gains a line (RMSE_fit). The generator tries its box fonts (FS_BOX, from
# 8 pt down) and keeps the first at which every box clears the 1:1 line. With a tighter spacing
# than the generator's 1.20 and the box moved into the bottom-right corner, the seven lines get
# the largest font that fits. The panels have no right spine, so the corner is free. The figure
# is drawn at the printed width, so that font is the printed one. A spacing of 1.15 keeps the
# subscript of R2(1:1) clear of the RMSE line under it (at 1.05 they touch).
BOX_LINESPACING = 1.15
# Bottom-right corner of the text, in axes fraction. With the group legend below the panels
# (plot_ecosense_scatter_groups.py) the panels are 1.815 in high, which leaves a margin of
# 0.015 at the 6.75 pt box font; 0.014 keeps the RMSE_{1:1} line at that font.
BOX_ANCHOR = (0.990, 0.014)
ERROR_ROW = [("RMSE", "RMSE, uncalibrated"), ("RMSE_fit", "RMSE, calibrated")]
MAE_ROW = [("MAE", "MAE, uncalibrated"), ("MAE_fit", "MAE, calibrated")]


def _rename(stem: Path) -> None:
    """<stem>.{pdf,png} -> <stem>_rmse.{pdf,png}, so the MAE and RMSE versions never share a name."""
    for ext in ("pdf", "png"):
        stem.with_suffix(f".{ext}").replace(stem.with_name(f"{stem.name}_rmse.{ext}"))
    print(f"renamed to {stem.name}_rmse.{{pdf,png}}")


# --------------------------------------------------------------------------- #
# floats                                                                      #
# --------------------------------------------------------------------------- #
def draw_synthetic() -> None:
    import make_paper_v2_tables as T
    P2.extend_ppf()            # before the generator, which orders and labels through ppf
    import plot_synthetic_bars as psb
    if psb.ROWS[1][1] != MAE_ROW:
        raise SystemExit(f"plot_synthetic_bars.ROWS no longer ends on the MAE row: {psb.ROWS}")
    psb.ROWS = [psb.ROWS[0], (ERROR_LABEL, ERROR_ROW)]
    load = psb.load

    def load_rmse(results_dir: Path, exclude):
        df = load(results_dir, exclude)
        wide = pd.read_csv(results_dir / "results_wide.csv").set_index("model")
        df["RMSE_fit"] = [wide.at[m, "synthetic:total:RMSE_fit"] for m in df.model]
        if df[["RMSE", "RMSE_fit"]].isna().any().any():
            raise SystemExit("a model has no synthetic:total RMSE or RMSE_fit")
        return df

    psb.load = load_rmse
    T._call(psb, ["--results-dir", str(P2.SUMMARY_F), "--outdir", str(OUT),
                  "--exclude", *T.EXCLUDE_FIG, "--stem", "fig_synthetic_bars_rmse"])


def draw_transfer() -> None:
    import make_paper_v2_ecosense as E
    ppf = P2.extend_ppf()
    import plot_transfer_bars_groups as gen
    gen.MAIN_TEXT = E.swap(gen.MAIN_TEXT, E.FIVE)     # the default of its --models
    gen.GROUPS_DIR = TG
    E.check_labels([ppf.MODEL_LABEL[k] for k in gen.MAIN_TEXT])
    if gen.PANELS[1] != MAE_ROW:
        raise SystemExit(f"plot_transfer_bars_groups.PANELS no longer ends on MAE: {gen.PANELS}")
    gen.PANELS = [gen.PANELS[0], ERROR_ROW]
    gen.ROW_LABELS = [gen.ROW_LABELS[0], ERROR_LABEL]
    load = gen.load

    def load_rmse(ref: str, keys: list[str]):
        df, ns = load(ref, keys)
        wide = {d: pd.read_csv(gen.GROUPS_DIR / d / "results_wide.csv").set_index("model")
                for d, _, _ in gen.TRAP_GROUPS}
        df["RMSE_fit"] = [wide[d].at[m, f"ecosense:{ref}:RMSE_fit"]
                          for m, d in zip(df.model, df.trap_group)]
        if df[["RMSE", "RMSE_fit"]].isna().any().any():
            raise SystemExit(f"a method has no ecosense:{ref} RMSE or RMSE_fit")
        return df, ns

    gen.load = load_rmse
    E.run_main(gen, ["--reference", "HDHP", "--groups-dir", str(TG), "--outdir", str(OUT)])
    _rename(OUT / "fig_transfer_bars_groups_hdhp")


def draw_scatter() -> None:
    import make_paper_v2_ecosense as E
    import plot_ecosense_timeseries as pet
    pet.METHODS = E.gen2_methods(pet)
    import plot_ecosense_scatter_groups as gen
    gen.GROUPS_DIR = TG
    box = gen.metric_box

    def metric_box_rmse(ax, r: pd.Series, fontsize: float):
        """The generator's box with RMSE for MAE, and RMSE_fit under R2(fit) (calibration
        fitted within the trap group of the panel, as in results_groups_long.csv)."""
        t = box(ax, r, fontsize)
        text = t.get_text()
        mae, r2fit = f"$\\mathrm{{MAE}}_{{1:1}}$ = {r['mae']:.2f}", f"$R^2_{{fit}}$ = {r['fit_r2']:.2f}"
        if mae not in text or r2fit not in text:
            raise SystemExit("plot_ecosense_scatter_groups.metric_box no longer prints the "
                             "MAE and R2(fit) lines")
        text = text.replace(mae, f"$\\mathrm{{RMSE}}_{{1:1}}$ = {r['rmse']:.2f}")
        text = text.replace(r2fit, f"{r2fit}\n$\\mathrm{{RMSE}}_{{fit}}$ = {r['rmse_fit']:.2f}")
        t.set_text(text)
        t.set_linespacing(BOX_LINESPACING)
        t.set_position(BOX_ANCHOR)
        return t

    gen.metric_box = metric_box_rmse
    E.run_main(gen, ["--layout", "groups", "--groups-dir", str(TG), "--outdir", str(OUT)])
    _rename(OUT / "fig_ecosense_scatter_groups_hdhp")


# --------------------------------------------------------------------------- #
# numbers                                                                     #
# --------------------------------------------------------------------------- #
def numbers() -> None:
    import make_paper_v2_ecosense as E
    rows = []

    def add(quantity: str, model: str, group: str, value: float, source: Path) -> None:
        rows.append({"quantity": quantity, "model": model, "trap_group": group,
                     "value": round(float(value), 4), "source": SD.rel(source)})

    syn = P2.SUMMARY_F / "results_wide.csv"
    w = pd.read_csv(syn).set_index("model")
    for k in P2.MAIN_KEYS:
        for m in ("RMSE", "RMSE_fit"):
            add(f"synthetic total LAI {m}", k, "", w.at[k, f"synthetic:total:{m}"], syn)

    basis = TG / "paper_basis" / "results_wide.csv"
    b = pd.read_csv(basis).set_index("model").loc[E.FIVE]
    rmse, fit = b["ecosense:HDHP:RMSE"], b["ecosense:HDHP:RMSE_fit"]
    for k in E.FIVE:
        add("HDHP-LAI RMSE", k, "all", rmse[k], basis)
        add("HDHP-LAI RMSE_fit", k, "all", fit[k], basis)
    trained = [k for k in E.FIVE if k != "plot_gap"]
    add("HDHP-LAI RMSE_fit, Feature-MLP minus Random Forest", "exp21d-exp21b", "all",
        fit["exp21d"] - fit["exp21b"], basis)
    add("HDHP-LAI RMSE, PointNet++ minus Feature-MLP", "exp21-exp21d", "all",
        rmse["exp21"] - rmse["exp21d"], basis)
    add("HDHP-LAI RMSE_fit, span of the four trained models", "trained", "all",
        fit[trained].max() - fit[trained].min(), basis)
    add("HDHP-LAI RMSE, Feature-MLP over the gap-fraction baseline", "exp21d/plot_gap", "all",
        rmse["exp21d"] / rmse["plot_gap"], basis)

    grp = TG / "results_groups_long.csv"
    g = pd.read_csv(grp)
    g = g[(g.woody_variant == "mean (primary)") & (g.target == "HDHP") & g.model.isin(E.FIVE)]
    g = g.set_index(["model", "trap_group"])
    for (k, d), r in g.iterrows():
        if d != "all":
            for m in ("r2", "fit_r2", "rmse", "rmse_fit"):
                add(f"HDHP-LAI {m}", k, d, r[m], grp)
    dec, mix = g.xs("deciduous", level=1), g.xs("mixed_conifer", level=1)
    better = pd.concat([dec.r2 > mix.r2, dec.fit_r2 > mix.fit_r2,
                        dec.rmse < mix.rmse, dec.rmse_fit < mix.rmse_fit], axis=1)
    add("HDHP-LAI comparisons better at the deciduous traps (R2_1to1, R2_fit, RMSE, RMSE_fit)",
        "five methods", "deciduous vs mixed_conifer", better.to_numpy().sum(), grp)
    for k in better.index[~better.all(axis=1)]:
        add("HDHP-LAI uncalibrated RMSE, deciduous minus mixed/coniferous traps", k,
            "deciduous vs mixed_conifer", dec.at[k, "rmse"] - mix.at[k, "rmse"], grp)

    # R2 relates the error to the population variance of the reference, so for every method
    # rmse_fit / sqrt(1 - fit_r2) is that standard deviation: check it against the pairs.
    for d in ("all", "deciduous", "mixed_conifer"):
        pairs = TG / d / "pairs" / "plot_gap_HDHP.csv"
        ref = pd.read_csv(pairs).dropna(subset=["model_LAI", "HDHP_sub"])["HDHP_sub"]
        sd = float(ref.std(ddof=0))
        n = int(g.xs(d, level=1)["n"].iloc[0])
        implied = g.xs(d, level=1).eval("rmse_fit / sqrt(1 - fit_r2)")
        if len(ref) != n or not np.allclose(implied, sd, atol=2e-3):
            raise SystemExit(f"{d}: SD of HDHP-LAI {sd:.4f} (n={len(ref)}) does not match "
                             f"the metrics ({implied.round(4).tolist()}, n={n})")
        add("HDHP-LAI standard deviation (population)", "reference", d, sd, pairs)

    out = OUT / "text_numbers.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(rows).drop(columns="source").to_string(index=False))
    print(f"wrote {SD.rel(out)}")


STEPS = {"synthetic": draw_synthetic, "transfer": draw_transfer, "scatter": draw_scatter,
         "numbers": numbers}


def main() -> int:
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__)
        return 0
    root, argv = P2.pop_out_root(sys.argv[1:])
    P2.set_out_root(root)
    todo = argv or list(STEPS)
    unknown = [t for t in todo if t not in STEPS]
    if unknown:
        raise SystemExit(f"unknown step(s) {unknown}; choose from {list(STEPS)}")
    if P2.OUT not in OUT.parents:
        raise SystemExit(f"{OUT} is outside {P2.OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    if len(todo) == 1:
        STEPS[todo[0]]()
        return 0
    for t in todo:      # one process per step: the generators set rcParams while they draw
        subprocess.run([sys.executable, str(Path(__file__).resolve()), t, *P2.out_root_argv()], check=True,
                       cwd=REPO)
    return 0


if __name__ == "__main__":
    sys.exit(main())
