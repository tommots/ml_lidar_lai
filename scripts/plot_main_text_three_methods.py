#!/usr/bin/env python
"""fig:synthetic and fig:transfer with the main-text methods only, and the numbers the main text quotes.

The main-text methods are the gap-fraction baseline, the Feature-MLP and PointNet++; the Random
Forest and KPConv are reported in the appendix. fig:eco-scatter and fig:eco-timeseries show these
three methods by default. The two figures here are drawn by the steps of
scripts/make_paper_v2_rmse.py with the model set narrowed:

    float          step of make_paper_v2_rmse.py   narrowed by
    fig:synthetic  synthetic                       make_paper_v2_tables.EXCLUDE_FIG + exp21b, exp21c
    fig:transfer   transfer                        --models plot_gap exp21d exp21 (the generator's)

The synthetic figure keeps two bars per panel, so it is drawn narrower (SYNTHETIC_FIGSIZE). It is
included at its width over that of the full figure (713.6 pt) times \\linewidth, which prints its
fonts at the size of the other bar figures; `synthetic` prints that fraction.

The step `numbers` writes the values that the Results sentences quote: those of the
three methods, the one sentence per subsection on the Random Forest and KPConv, and the checks
behind the words "all three methods", "except" and "like the model of their group".

Inputs
------
    runs/summary/exp21_23/v2_foliage_max75_zshift/results_{long,wide}.csv     synthetic
    runs/summary/exp21_23/trap_groups/paper_tables/table_synthetic_base_only.csv
    runs/summary/exp21_23/trap_groups/<group>/results_{long,wide}.csv         fig:transfer
    runs/summary/exp21_23/trap_groups/paper_basis/results_long.csv            all 24 positions
    runs/summary/exp21_23/trap_groups/results_groups_long.csv                 per group

Outputs (runs/summary/exp21_23/main_text_three/)
------------------------------------------------
    fig_synthetic_bars_main.{pdf,png}               fig:synthetic
    fig_transfer_bars_groups_hdhp_main.{pdf,png}    fig:transfer
    text_numbers.csv                                quantity, model, trap_group, value, source

Run with the project env:
    python scripts/plot_main_text_three_methods.py \\
        [synthetic] [transfer] [numbers]        (default: all three)
"""
from __future__ import annotations

import functools
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import make_paper_v2 as P2  # noqa: E402

OUT = P2.OUT / "main_text_three"
TG = P2.TG_OUT
THREE = ["plot_gap", "exp21d", "exp21"]          # gap fraction, Feature-MLP, PointNet++
APPENDIX_ONLY = ["exp21b", "exp21c"]             # Random Forest, KPConv
PARTNER = {"exp21b": "exp21d", "exp21c": "exp21"}  # the main-text model of the same group
NORETURN = {"exp21": "exp23", "exp21d": "exp23d"}
GROUPS = ("all", "deciduous", "mixed_conifer")
SYNTHETIC_FIGSIZE = (6.0, 8.0)                   # the generator's default is (10, 8)
FULL_WIDTH_PT = 713.601                          # fig_synthetic_bars_rmse.pdf, set at \linewidth


def _rename(src: Path, stem: str) -> None:
    for ext in ("pdf", "png"):
        src.with_suffix(f".{ext}").replace(OUT / f"{stem}.{ext}")
    print(f"renamed to {stem}.{{pdf,png}}")


# --------------------------------------------------------------------------- #
# floats                                                                      #
# --------------------------------------------------------------------------- #
def draw_synthetic() -> None:
    import make_paper_v2_rmse as R
    import make_paper_v2_tables as T
    P2.extend_ppf()
    import plot_synthetic_bars as psb
    T.EXCLUDE_FIG = [*T.EXCLUDE_FIG, *APPENDIX_ONLY]
    psb.figure = functools.partial(psb.figure, figsize=SYNTHETIC_FIGSIZE)
    R.OUT = OUT
    R.draw_synthetic()
    _rename(OUT / "fig_synthetic_bars_rmse", "fig_synthetic_bars_main")
    # matplotlib writes the page box uncompressed
    box = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]",
                    (OUT / "fig_synthetic_bars_main.pdf").read_bytes())
    width = float(box.group(1))
    print(f"width {width:.1f} pt: include at width={width / FULL_WIDTH_PT:.3f}\\linewidth")


def draw_transfer() -> None:
    import make_paper_v2_ecosense as E
    import make_paper_v2_rmse as R
    if E.THREE != THREE:
        raise SystemExit(f"make_paper_v2_ecosense.THREE is {E.THREE}, not {THREE}")
    run_main = E.run_main
    E.run_main = lambda gen, argv: run_main(gen, [*argv, "--models", *THREE])
    R.OUT = OUT
    R.draw_transfer()
    _rename(OUT / "fig_transfer_bars_groups_hdhp_rmse", "fig_transfer_bars_groups_hdhp_main")


# --------------------------------------------------------------------------- #
# numbers                                                                     #
# --------------------------------------------------------------------------- #
def numbers() -> None:
    rows = []

    def add(quantity: str, model: str, group: str, value, source: Path) -> None:
        rows.append({"quantity": quantity, "model": model, "trap_group": group,
                     "value": round(float(value), 4), "source": str(source.relative_to(REPO))})

    syn = P2.SUMMARY_F / "results_long.csv"
    s = pd.read_csv(syn)
    s = s[s.domain == "synthetic"].set_index(["model", "target"])
    for k in [*THREE[1:], *APPENDIX_ONLY]:
        for t in ("total", "profile"):
            add(f"synthetic {t} R2_1to1", k, "", s.at[(k, t), "R2_1to1"], syn)
        add("synthetic total RMSE", k, "", s.at[(k, "total"), "RMSE"], syn)
    gain = [s.at[(k, "total"), "R2_fit"] - s.at[(k, "total"), "R2_1to1"] for k in THREE[1:]]
    add("synthetic total R2_fit minus R2_1to1, largest", "exp21d exp21", "", max(gain), syn)
    for k in APPENDIX_ONLY:
        add("synthetic total R2_1to1, difference to the model of the same group", k, "",
            s.at[(k, "total"), "R2_1to1"] - s.at[(PARTNER[k], "total"), "R2_1to1"], syn)
    for k, k0 in NORETURN.items():
        add("synthetic total R2_1to1, with minus without the return channels", f"{k}-{k0}", "",
            s.at[(k, "total"), "R2_1to1"] - s.at[(k0, "total"), "R2_1to1"], syn)
    base = TG / "paper_tables" / "table_synthetic_base_only.csv"
    b = pd.read_csv(base)
    add("synthetic R2_1to1, base columns minus full set, largest absolute (total, profile)",
        "exp21d exp21", "", b[b.exp.isin(THREE[1:])]["d_R2_1to1"].abs().max(), base)

    basis = TG / "paper_basis" / "results_long.csv"
    e = pd.read_csv(basis)
    e = e[e.domain == "ecosense"].set_index(["model", "target"])
    for k in [*THREE, *APPENDIX_ONLY]:
        for m in ("R2_1to1", "RMSE", "slope", "pearson", "R2_fit"):
            add(f"HDHP-LAI {m}", k, "all", e.at[(k, "HDHP"), m], basis)
    for k in THREE[1:]:
        for t in ("DHP", "LT"):
            add(f"{t}-LAI R2_fit", k, "all", e.at[(k, t), "R2_fit"], basis)

    grp = TG / "results_groups_long.csv"
    g = pd.read_csv(grp)
    g = g[(g.woody_variant == "mean (primary)") & (g.target == "HDHP")]
    g = g.set_index(["model", "trap_group"])
    for k in [*THREE, *APPENDIX_ONLY]:
        for d in GROUPS:
            for m in ("r2", "fit_r2", "rmse", "rmse_fit"):
                add(f"HDHP-LAI {m}", k, d, g.at[(k, d), m], grp)
    # "All three methods ... except for the uncalibrated RMSE of PointNet++": deciduous better.
    for k in THREE:
        dec, mix = g.loc[(k, "deciduous")], g.loc[(k, "mixed_conifer")]
        for m, up in (("r2", True), ("fit_r2", True), ("rmse", False), ("rmse_fit", False)):
            better = dec[m] > mix[m] if up else dec[m] < mix[m]
            add(f"HDHP-LAI {m} better at the deciduous positions (1 = yes)", k,
                "deciduous vs mixed_conifer", better, grp)
    # "Like the model of their group": the Random Forest above and KPConv below the baseline
    # uncalibrated, both above it calibrated, in every group, in R2 and in RMSE.
    for k in APPENDIX_ONLY:
        k_up = k == "exp21b"
        for d in GROUPS:
            r, gap = g.loc[(k, d)], g.loc[("plot_gap", d)]
            unc = (r.r2 > gap.r2) and (r.rmse < gap.rmse)
            cal = (r.fit_r2 > gap.fit_r2) and (r.rmse_fit < gap.rmse_fit)
            add("relation to the baseline as the model of its group, uncalibrated (1 = yes)", k, d,
                unc if k_up else (r.r2 < gap.r2) and (r.rmse > gap.rmse), grp)
            add("better than the baseline, calibrated (1 = yes)", k, d, cal, grp)

    out = OUT / "text_numbers.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(rows).drop(columns="source").to_string(index=False))
    print(f"wrote {out.relative_to(REPO)}")


STEPS = {"synthetic": draw_synthetic, "transfer": draw_transfer, "numbers": numbers}


def main() -> int:
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__)
        return 0
    todo = sys.argv[1:] or list(STEPS)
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
        subprocess.run([sys.executable, str(Path(__file__).resolve()), t], check=True, cwd=REPO)
    return 0


if __name__ == "__main__":
    sys.exit(main())
