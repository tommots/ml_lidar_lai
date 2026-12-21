#!/usr/bin/env python
"""Appendix floats of the second model generation (exp21 / exp22 / exp23), and the numbers the
appendix text quotes.

Each float is drawn by the generator that drew its generation-1 version (the source comments
of the manuscript's appendix), with the same options. This
script imports that generator, rebinds its first-generation model keys to the second-generation
keys in the same role (make_paper_v2.ROLE_OF) and its input and output paths, and calls its
main(). No generator is edited, and nothing is written outside runs/summary/exp21_23/.

    TG  = runs/summary/exp21_23/trap_groups  (make_paper_v2.TG_OUT, from make_paper_v2.py trapgroups)
    APP = TG/paper_appendix

Subcommands, inputs -> outputs (the paper file each output replaces in brackets)
--------------------------------------------------------------------------------
returnchannels  scripts/plot_return_channels.py, then scripts/plot_return_channels_reference.py
                --references HDHP, both --results-dir TG/paper_basis; plot_return_channels.PAIRS
                (exp16, exp17), (exp16b, exp17b), (exp16d, exp17d) -> (exp21, exp23),
                (exp21b, exp23b), (exp21d, exp23d)
    TG/paper_basis/results_long.csv, results_wide.csv
    -> APP/table_return_channels_full.{csv,tex}          [tables/return_channels.tex, tab:returnchannels]
       APP/fig_return_channels_r2_fullrange_hdhp.{pdf,png}   [fig:returnchannels-r2]
       APP/fig_return_channels_mae_hdhp.{pdf,png}            [fig:returnchannels-mae]
       APP/fig_return_channels_{r2,mae}.{pdf,png}   four-row side outputs, as in generation 1
subset          scripts/make_table_training_set_selection_groups.py --groups-dir TG; its KEYS
                exp14* (full stand set) and exp16* (adopted) -> exp22* and exp21*
    TG/results_groups_long.csv
    -> APP/training_set_selection_full.{csv,tex}     [tables/subset_selection_full.tex, tab:subset-full]
       APP/training_set_selection_hdhp.{csv,tex}     tab:subset (not in the paper)
    The full table has the layout of tab:returnchannels, at three decimals;
    scripts/make_table_two_decimals.py rounds the paper's copy and sets the winner of each pair in
    bold.
returndist      scripts/make_table_return_distributions.py --dataset v2/foliage_max75: the pulse10
                training scans of generation 2 without the z-shift copies (the subset
                data/v2/subsets/foliage_max75; its samples_index lists the same 5,431 original
                footprints, in the same order, as the _zshift one).
                ECO_GT, the LT-LAI per trap and date, points at exp21's ECOSENSE bundle instead of
                exp16's, after a check that the LT-LAI column is the same in every generation-1 and
                generation-2 bundle (it is ground truth, not a model output).
    data/v2/subsets/foliage_max75/samples_index.parquet, data/v2/samples/,
    data/validation/ecosense/<samples>/samples/*.npz, ECO_GT
    -> runs/summary/exp21_23/return_channels/return_distributions.{csv,tex}
                                                     [tables/return_distributions.tex, tab:returndist]
    The ECOSENSE draw follows the directory order of the sample folder, which differs from the
    order of the generation-1 run, so the ECOSENSE column is a new draw from the same 60
    trap-dates (6 samples each, so the per-bin counts stay the same).
missedgap       scripts/make_table_missed_gap.py --out TG/missed_gap, with its TG -> TG. Its
                main() reads the Feature-MLP row of results_groups_long.csv under the literal key
                exp16d; the module's pandas is replaced by a view whose read_csv returns exp21d's
                rows under that key for that one file (stopping if the file holds rows of exp16d),
                so summary.json compares exp21d. The gap-fraction baseline and its references are
                model-independent; the script reproduces them from the cubes and checks them
                against TG (counts, LAI and scores).
    data/validation/ecosense/cubes_littertraps_ext28, the DTM of configs/ecosense.yaml, TG/reference/,
    TG/predictions_per_lt_date/plot_gap.csv, TG/results_groups_long.csv
    -> TG/missed_gap/ counts_per_plot.csv, per_plot.csv, delta_by_season.csv, scores.csv,
       bias_by_season.csv, wl_sweep.csv, table_missed_gap.{csv,tex} [tables/missed_gap.tex],
       summary.json (the numbers of app:baseline-zeng)
numbers         every number that app:foliation, app:returns and app:baseline-zeng quote, from the
                outputs above (and the subsets v2/all_stands and v2/foliage_max75, the exp22 run
                manifest), with the value printed in the paper (the appendix text and its tables; empty
                where the paper does not print the quantity) and whether the value rounds to it
    -> APP/appendix_text_numbers.csv  (section, quantity, value, paper, source, matches_paper)
datasets        scripts/make_table_dataset_subsets.py; its SETS v1/all_stands and
                v1/foliage_max75 -> v2/all_stands and v2/foliage_max75 (the same stands and
                original samples, labeled from the pulse10 data)
    data/v2/voxels_1m/stands_index.parquet (the rows of each subset's stands),
    data/v2/subsets/{all_stands,foliage_max75}/samples_index.parquet, the growpy layout CSVs
    -> runs/summary/exp21_23/stands/dataset_subsets/ table_dataset_subsets.{csv,tex}
       [tables/dataset_subsets.tex, tab:datasets], stand_lai_foliation_pairs.csv,
       table_stand_lai_by_foliation.csv
all             the six, in this order

Run with the project env from the repo root, after make_paper_v2.py summary and trapgroups:
    python scripts/make_paper_v2_appendix.py all
Every subcommand takes --out-root DIR (make_paper_v2.py: the summary tree, default runs/summary/exp21_23).
The synthetic datasets are named <version>/<subset> (scripts/synthetic_data.py).
(missedgap reads ~900 LAS cubes and the DTM of configs/ecosense.yaml, ~3 min with --workers 16;
a rerun can pass --reuse-counts.)
"""
from __future__ import annotations

import argparse
import copy
import importlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import make_paper_v2 as P2  # noqa: E402  (also puts src/ and scripts/ on sys.path)
import synthetic_data as SD  # noqa: E402  the synthetic datasets, read through the layout resolver


@P2.under_out
def _paths() -> None:
    """The outputs under P2.OUT (rebound by --out-root)."""
    global APP, RETURN_DIR, MISSED_DIR, DATASETS_DIR, NUMBERS_CSV
    APP = P2.TG_OUT / "paper_appendix"
    RETURN_DIR = P2.OUT / "return_channels"
    MISSED_DIR = P2.TG_OUT / "missed_gap"
    DATASETS_DIR = P2.OUT / "stands" / "dataset_subsets"
    NUMBERS_CSV = APP / "appendix_text_numbers.csv"


# the subsets of the full stand set and of the adopted training set (tab:datasets), <version>/<subset>; the
# generators' defaults name those of v1 (rebound to v2, never read)
DATASETS = {1: ("v1/all_stands", "v1/foliage_max75"), 2: ("v2/all_stands", "v2/foliage_max75")}
RETURNDIST_DATASET = "v2/foliage_max75"

# first-generation key -> the second-generation key in the same role
GEN2 = {v: k for k, v in P2.ROLE_OF.items()}
if len(GEN2) != len(P2.ROLE_OF):
    raise SystemExit("make_paper_v2.ROLE_OF is not one-to-one")

# Visible text must carry the paper's short labels only (LaTeX comments are not visible).
FORBIDDEN = re.compile(r"exp\d\d[a-g]?|\bv2\b|z-shift|zshift", re.IGNORECASE)

# First-generation constants of the generators, saved before any rebinding (see _module).
_ORIGINAL: dict = {}


def _rel(p: Path) -> str:
    p = Path(p).absolute()
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


def _module(name: str, *constants: str):
    """Import a generator, keeping the original value of each named module constant."""
    mod = importlib.import_module(name)
    for c in constants:
        _ORIGINAL.setdefault((name, c), copy.deepcopy(getattr(mod, c)))
    return mod


def _out(p: Path) -> Path:
    """p, after checking that it lies under runs/summary/exp21_23/."""
    p = Path(p).absolute()
    if P2.OUT.absolute() not in p.parents:
        raise SystemExit(f"refusing to write outside {_rel(P2.OUT)}: {p}")
    p.mkdir(parents=True, exist_ok=True)
    return p


def _gen2(key: str) -> str:
    try:
        return GEN2[key]
    except KeyError:
        raise SystemExit(f"make_paper_v2.ROLE_OF has no second-generation key for {key}") from None


def _call_main(mod, *args) -> None:
    """mod.main() with sys.argv set to the generator's command line."""
    saved = sys.argv
    sys.argv = [f"{mod.__name__}.py", *map(str, args)]
    print(f"\n=== {' '.join(sys.argv)}", flush=True)
    try:
        rc = mod.main()
    finally:
        sys.argv = saved
    if rc not in (None, 0):
        raise SystemExit(f"{mod.__name__}.main() returned {rc}")


def _swap_once(text: str, old: str, new: str, what: str) -> str:
    if text.count(old) != 1:
        raise SystemExit(f"{what}: expected one {old!r}, found {text.count(old)}")
    return text.replace(old, new)


def check_visible(path: Path) -> None:
    """Stop if a model key, 'v2' or 'z-shift' shows in the visible text of a .tex or .csv."""
    lines = path.read_text().splitlines()
    if path.suffix == ".tex":                       # drop LaTeX comments, keep escaped \%
        lines = [re.sub(r"(?<!\\)%.*$", "", ln) for ln in lines]
    bad = [ln for ln in lines if FORBIDDEN.search(ln)]
    if bad:
        raise SystemExit(f"{_rel(path)} shows a model key or dataset tag: {bad[0]!r}")


# --------------------------------------------------------------------------- #
# (1) return-channel ablation                                                 #
# --------------------------------------------------------------------------- #
def cmd_returnchannels(_args) -> int:
    P2.extend_ppf()
    prc = _module("plot_return_channels", "PAIRS", "TARGETS")
    prcr = _module("plot_return_channels_reference")
    pairs = []
    for a, b, label, group in _ORIGINAL[("plot_return_channels", "PAIRS")]:
        a2, b2 = _gen2(a), _gen2(b)
        if (P2.LABEL[a2], P2.LABEL[b2]) != (label, f"{label} (no returns)"):
            raise SystemExit(f"roles differ: {a}->{a2}, {b}->{b2}, label {label!r}")
        pairs.append((a2, b2, label, group))
    prc.PAIRS = pairs
    print("pairs: " + ", ".join(f"({a}, {b}) {lab}" for a, b, lab, _ in pairs))
    basis, out = P2.TG_OUT / "paper_basis", _out(APP)
    targets = list(prc.TARGETS)
    try:
        _call_main(prc, "--results-dir", basis, "--outdir", out)
        # plot_return_channels_reference restricts prc.TARGETS for the process; restored below
        _call_main(prcr, "--results-dir", basis, "--outdir", out, "--references", "HDHP")
    finally:
        prc.TARGETS = targets
    for f in ("table_return_channels_full.csv", "table_return_channels_full.tex"):
        check_visible(out / f)
    return 0


# --------------------------------------------------------------------------- #
# (2) training-set selection, full table                                      #
# --------------------------------------------------------------------------- #
def cmd_subset(_args) -> int:
    sg = _module("make_table_training_set_selection_groups", "KEYS", "BASIS")
    sg.KEYS = {ts: {model: _gen2(k) for model, k in keys.items()}
               for ts, keys in _ORIGINAL[("make_table_training_set_selection_groups", "KEYS")].items()}
    print("keys:", sg.KEYS)
    out = _out(APP)
    _call_main(sg, "--groups-dir", P2.TG_OUT, "--outdir", out)
    p = out / "training_set_selection_full.tex"
    tex = p.read_text()
    tex = _swap_once(
        tex, "% source: scripts/make_table_training_set_selection_groups.py (full table)",
        f"% source: {_rel(p)}, from scripts/make_table_training_set_selection_groups.py "
        f"(full table) through scripts/make_paper_v2_appendix.py subset "
        f"({_rel(P2.TG_OUT / 'results_groups_long.csv')}); two decimals and the winner of each pair "
        "in bold from scripts/make_table_two_decimals.py", p.name)
    p.write_text(tex)
    for f in ("training_set_selection_full.tex", "training_set_selection_hdhp.tex"):
        check_visible(out / f)
    return 0


# --------------------------------------------------------------------------- #
# (3) return distributions, synthetic against real                            #
# --------------------------------------------------------------------------- #
def _lt_lai(path: Path) -> pd.DataFrame:
    gt = pd.read_csv(path, usecols=["lt", "date", "LTLAI"])
    return gt.sort_values(["lt", "date"]).reset_index(drop=True)


def check_lt_lai_model_independent(mt, gen2_gt: Path) -> None:
    """The LT-LAI column must be the same in every bundle."""
    ref = _lt_lai(gen2_gt)
    keys = [*P2.MAIN_KEYS, *P2.NORETURN_KEYS, *P2.ALLSTANDS_KEYS]
    checked = []
    for k in keys:
        p = mt.METHOD[k].bundle / "predictions_vs_groundtruth.csv"
        if not p.is_file():
            raise SystemExit(f"missing {_rel(p)}")
        other = _lt_lai(p)
        same = (len(other) == len(ref) and (other[["lt", "date"]] == ref[["lt", "date"]]).all().all()
                and other["LTLAI"].isna().equals(ref["LTLAI"].isna())
                and np.array_equal(other["LTLAI"].dropna().to_numpy(), ref["LTLAI"].dropna().to_numpy()))
        if not same:
            raise SystemExit(f"LT-LAI of {k} ({_rel(p)}) differs from {_rel(gen2_gt)}")
        checked.append(k)
    print(f"LT-LAI identical in {len(checked)} bundles ({ref['LTLAI'].notna().sum()} trap-dates "
          f"with LT-LAI): {' '.join(checked)}")


def cmd_returndist(_args) -> int:
    rd = _module("make_table_return_distributions", "ECO_GT")
    mt = importlib.import_module("make_table_trap_groups")
    gen1_gt = REPO / _ORIGINAL[("make_table_return_distributions", "ECO_GT")]
    if gen1_gt != mt.METHOD["exp16"].bundle / "predictions_vs_groundtruth.csv":
        raise SystemExit(f"ECO_GT is no longer exp16's bundle: {gen1_gt}")
    gen2_gt = mt.METHOD[_gen2("exp16")].bundle / "predictions_vs_groundtruth.csv"
    check_lt_lai_model_independent(mt, gen2_gt)
    rd.ECO_GT = _rel(gen2_gt)

    out = _out(RETURN_DIR)
    to_latex = rd.to_latex

    def to_latex_v2(*a, **kw):
        return _swap_once(
            to_latex(*a, **kw), "% source: scripts/make_table_return_distributions.py\n",
            f"% source: {_rel(out / 'return_distributions.csv')}, from "
            f"scripts/make_table_return_distributions.py --dataset {RETURNDIST_DATASET} through "
            "scripts/make_paper_v2_appendix.py returndist\n", "return_distributions.tex")

    rd.to_latex = to_latex_v2
    try:
        _call_main(rd, "--dataset", RETURNDIST_DATASET, "--outdir", out)
    finally:
        rd.to_latex = to_latex
    for f in ("return_distributions.csv", "return_distributions.tex"):
        check_visible(out / f)
    return 0


# --------------------------------------------------------------------------- #
# (4) missed-gap correction                                                   #
# --------------------------------------------------------------------------- #
class _RoleKeyPandas:
    """pandas, except that read_csv of one file returns some models under other keys."""

    def __init__(self, path: Path, rename: dict[str, str]):
        self._path, self._rename = Path(path).resolve(), dict(rename)

    def __getattr__(self, name):
        return getattr(pd, name)

    def read_csv(self, path, *a, **kw):
        df = pd.read_csv(path, *a, **kw)
        if Path(path).resolve() == self._path:
            present = set(df["model"])
            if present & set(self._rename.values()):
                raise SystemExit(f"{_rel(self._path)} already holds "
                                 f"{sorted(present & set(self._rename.values()))}")
            if set(self._rename) - present:
                raise SystemExit(f"{_rel(self._path)} lacks {sorted(set(self._rename) - present)}")
            df["model"] = df["model"].replace(self._rename)
        return df


def cmd_missedgap(args) -> int:
    mg = _module("make_table_missed_gap", "TG")
    gen1_src = (f"% source: {_rel(_ORIGINAL[('make_table_missed_gap', 'TG')] / 'missed_gap')}/"
                "table_missed_gap.csv, from scripts/make_table_missed_gap.py")
    out = _out(MISSED_DIR)
    mg.TG, mg.DEFAULT_OUT = P2.TG_OUT, out
    fmlp = _gen2("exp16d")              # the literal key of mg.main()'s Feature-MLP comparison
    mg.pd = _RoleKeyPandas(P2.TG_OUT / "results_groups_long.csv", {fmlp: "exp16d"})
    tex_table = mg.tex_table

    def tex_table_v2(t, n_on):
        return _swap_once(tex_table(t, n_on), gen1_src,
                          f"% source: {_rel(out / 'table_missed_gap.csv')}, from "
                          "scripts/make_table_missed_gap.py through scripts/make_paper_v2_appendix.py "
                          "missedgap", "table_missed_gap.tex")

    mg.tex_table = tex_table_v2
    argv = ["--out", out, "--workers", args.workers] + (["--reuse-counts"] if args.reuse_counts else [])
    try:
        _call_main(mg, *argv)
    finally:
        mg.pd, mg.tex_table = pd, tex_table
    s = json.loads((out / "summary.json").read_text())
    print(f"Feature-MLP in summary.json is {fmlp}: {s['feature_mlp_hdhp_deciduous']}")
    for f in ("table_missed_gap.tex", "table_missed_gap.csv", "summary.json"):
        check_visible(out / f)
    return 0


# --------------------------------------------------------------------------- #
# (5) the numbers the appendix text quotes                                    #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Gen:
    n: int
    tg: Path         # trap_groups/
    rd: Path         # return_channels/
    mg: Path         # trap_groups/missed_gap/

    def key(self, gen1_key: str) -> str:
        """The second-generation key in the role of a generator's default key."""
        return _gen2(gen1_key)


@P2.under_out
def _gens() -> None:
    global GENS
    GENS = (Gen(2, P2.TG_OUT, RETURN_DIR, MISSED_DIR),)


class Rows:
    def __init__(self):
        self.rows: list[dict] = []

    def add(self, section: str, quantity: str, fn, src, paper: str = "") -> None:
        g = GENS[0]
        self.rows.append({"section": section, "quantity": quantity, "value": fn(g), "paper": paper,
                          "source": src(g)})


def _f(x) -> float:
    return float(x)


# app:foliation ---------------------------------------------------------------
def _stand_tables(n: int, which: int):
    ref = SD.dataset(DATASETS[n][which])
    st = SD.stands_index(ref)
    sm = SD.subset_index(ref)
    return st, sm[sm["augmentation"] == "none"]


def numbers_foliation(R: Rows, mt) -> None:
    S = "app:foliation"
    tabs = {(g.n, w): _stand_tables(g.n, w) for g in GENS for w in (0, 1)}

    def src_ds(g, w, what):
        ref = SD.dataset(DATASETS[g.n][w])
        if what == "stands":
            return f"{SD.rel(ref.kind_dir('voxels_1m') / SD.STANDS_INDEX)} (the stands of {SD.rel(ref.splits_file)})"
        return SD.rel(ref.index_file)

    for w, name in ((1, "adopted training set (foliation <= 75 %)"), (0, "full stand set")):
        R.add(S, f"stands, {name}", lambda g, w=w: len(tabs[(g.n, w)][0]),
              lambda g, w=w: src_ds(g, w, "stands"),
              "51" if w else "73")
    R.add(S, "fully foliated stands the full stand set adds",
          lambda g: len(tabs[(g.n, 0)][0]) - len(tabs[(g.n, 1)][0]),
          lambda g: src_ds(g, 0, "stands"), "22")
    for w, name, p_med, p_max in ((1, "adopted", "4.71", "68"), (0, "full stand set", "7.21", "113")):
        R.add(S, f"median stand LAI (overall_lai), {name}",
              lambda g, w=w: _f(tabs[(g.n, w)][0]["overall_lai"].median()),
              lambda g, w=w: src_ds(g, w, "stands"), p_med)
        R.add(S, f"maximum sample LAI (total_lai, original samples), {name}",
              lambda g, w=w: _f(tabs[(g.n, w)][1]["total_lai"].max()),
              lambda g, w=w: src_ds(g, w, "samples"), p_max)

    def split(g):
        run = mt.METHOD[g.key("exp14")].run
        m = json.loads((REPO / "runs" / run / "run_manifest.json").read_text())
        s = m["data"]["splits"]["stands_per_split"]
        return f"{s['train']}/{s['val']}/{s['test']} of {m['data']['splits']['n_stands']}"
    R.add(S, "split of the full stand set, train/val/test of stands", split,
          lambda g: f"runs/{mt.METHOD[g.key('exp14')].run}/run_manifest.json", "51/11/11 of 73")

    # tab:subset-full and the text on it
    keys = _ORIGINAL[("make_table_training_set_selection_groups", "KEYS")]
    basis = _ORIGINAL[("make_table_training_set_selection_groups", "BASIS")]
    res = {g.n: pd.read_csv(g.tg / "results_groups_long.csv") for g in GENS}
    res = {n: r[r["woody_variant"] == "mean (primary)"].set_index(["model", "trap_group", "target"])
           for n, r in res.items()}
    sets = (("Full stand set", "full"), ("adopted", "adopted"))
    models, refs = ("Random Forest", "Feature-MLP", "PointNet++"), ("LT", "DHP", "HDHP")

    def cell(g, ts, model, ref, metric):
        return _f(res[g.n].loc[(g.key(keys[ts][model]), basis[ref], ref), metric])

    def src(g):
        return _rel(g.tg / "results_groups_long.csv") + " (woody_variant mean (primary))"

    printed = {  # tables/subset_selection_full.tex: R2_1to1 LT, DHP, HDHP, then bias LT, DHP, HDHP
        ("full", "Random Forest"): ("0.53", "0.28", "0.20", "0.38", "0.69", "1.06"),
        ("full", "Feature-MLP"): ("0.70", "0.56", "0.59", "-0.11", "0.13", "0.48"),
        ("full", "PointNet++"): ("-2.54", "-3.46", "-6.71", "2.21", "2.88", "4.36"),
        ("adopted", "Random Forest"): ("0.75", "0.55", "0.68", "0.11", "0.30", "0.42"),
        ("adopted", "Feature-MLP"): ("0.73", "0.62", "0.77", "-0.35", "-0.16", "0.08"),
        ("adopted", "PointNet++"): ("0.02", "-0.22", "-0.93", "0.96", "1.31", "1.99")}
    for ts, tag in sets:
        for model in models:
            for j, (metric, mname) in enumerate((("r2", "R2_1to1"), ("bias", "bias"))):
                for i, ref in enumerate(refs):
                    R.add(S, f"tab:subset-full {tag} {model} {ref}-LAI {mname}",
                          lambda g, ts=ts, model=model, ref=ref, metric=metric:
                          cell(g, ts, model, ref, metric), src, printed[(tag, model)][3 * j + i])
    cells = [(m, r) for m in models for r in refs]

    def n_r2_rises(g):
        return sum(cell(g, "adopted", m, r, "r2") > cell(g, "Full stand set", m, r, "r2")
                   for m, r in cells)

    def n_absbias_falls(g):
        return sum(abs(cell(g, "adopted", m, r, "bias")) < abs(cell(g, "Full stand set", m, r, "bias"))
                   for m, r in cells)
    R.add(S, "model x reference cells (of 9) in which R2_1to1 rises under the cap", n_r2_rises, src, "9")
    R.add(S, "model x reference cells (of 9) in which |bias| falls under the cap", n_absbias_falls, src)

    # the calibrated columns of tab:subset-full
    def n_cells(metric, better):
        return lambda g: sum(better(cell(g, "adopted", m, r, metric), cell(g, "Full stand set", m, r, metric))
                             for m, r in cells)
    R.add(S, "model x reference cells (of 9) in which R2_fit rises under the cap",
          n_cells("fit_r2", lambda a, f: a > f), src, "9")
    R.add(S, "model x reference cells (of 9) in which MAE_fit falls under the cap",
          n_cells("mae_fit", lambda a, f: a < f), src, "9")
    R.add(S, "model x reference cells (of 9) in which MAE falls under the cap",
          n_cells("mae", lambda a, f: a < f), src)
    for model in models:
        for ref in refs:
            R.add(S, f"bias ratio full stand set / adopted, {model}, {ref}-LAI",
                  lambda g, model=model, ref=ref:
                  cell(g, "Full stand set", model, ref, "bias") / cell(g, "adopted", model, ref, "bias"),
                  src)
    for ts, tag in sets:
        for ref in refs:
            R.add(S, f"bias ratio PointNet++ / Random Forest, {tag}, {ref}-LAI",
                  lambda g, ts=ts, ref=ref:
                  cell(g, ts, "PointNet++", ref, "bias") / cell(g, ts, "Random Forest", ref, "bias"), src)
        R.add(S, f"references (of 3) with Feature-MLP bias < 0, {tag}",
              lambda g, ts=ts: sum(cell(g, ts, "Feature-MLP", r, "bias") < 0 for r in refs), src)

    def n_desc_above(g):
        return sum(cell(g, ts, m, r, "r2") > cell(g, ts, "PointNet++", r, "r2")
                   for ts, _ in sets for m in models[:2] for r in refs)
    R.add(S, "set x descriptor model x reference cells (of 12) with R2_1to1 above PointNet++",
          n_desc_above, src, "12")


# app:returns -----------------------------------------------------------------
def _left(b: str) -> float:
    return float(b.split(",")[0].lstrip("(["))


def _return_dist(g: Gen):
    """Pooled values over the bins both domains fill (>= 15 samples each), as the generator."""
    d = pd.read_csv(g.rd / "return_distributions.csv")
    size = d.pivot(index="lai_bin", columns="domain", values="mean_returns_size").fillna(0)
    shared = sorted((b for b in size.index if min(size.loc[b, "synthetic"], size.loc[b, "ecosense"]) >= 15),
                    key=_left)
    d = d[d["lai_bin"].isin(shared)]
    pooled = {}
    for dom, q in d.groupby("domain"):
        w = q["mean_returns_size"].to_numpy(float)
        pooled[dom] = {c: float(np.sum(q[f"{c}_mean"].to_numpy(float) * w) / w.sum())
                       for c in ("frac_single", "frac_multi", "frac_five", "mean_returns",
                                 "frac_rn_five")}
        pooled[dom]["n"] = int(w.sum())
    gap = (d[d["domain"] == "synthetic"].set_index("lai_bin")["mean_returns_mean"]
           - d[d["domain"] == "ecosense"].set_index("lai_bin")["mean_returns_mean"]).loc[shared]
    return shared, pooled, gap


_BASIS_CACHE: dict = {}


def _ablation_cell(g: Gen, key: str, domain: str, target: str, metric: str) -> float:
    """One metric of TG/paper_basis, MAE_fit from results_wide.csv as plot_return_channels.load."""
    if g.n not in _BASIS_CACHE:
        _BASIS_CACHE[g.n] = (pd.read_csv(g.tg / "paper_basis" / "results_long.csv"),
                             pd.read_csv(g.tg / "paper_basis" / "results_wide.csv").set_index("model"))
    long, wide = _BASIS_CACHE[g.n]
    if metric == "MAE_fit":
        return _f(wide.at[key, f"{domain}:{target}:MAE_fit"])
    q = long[(long["model"] == key) & (long["domain"] == domain) & (long["target"] == target)]
    if len(q) != 1:
        raise SystemExit(f"{_rel(g.tg)}/paper_basis: {len(q)} rows for {key} {domain} {target}")
    return _f(q[metric].iloc[0])


def numbers_returns(R: Rows) -> None:
    S = "app:returns"
    rd = {g.n: _return_dist(g) for g in GENS}

    def src_rd(g):
        return _rel(g.rd / "return_distributions.csv") + " (count-weighted over the shared bins)"

    R.add(S, "LAI bins both domains fill (>= 15 samples each)", lambda g: len(rd[g.n][0]), src_rd,
          "5")
    R.add(S, "LAI span of those bins", lambda g: f"{_left(rd[g.n][0][0]):g} to "
          f"{float(rd[g.n][0][-1].split(',')[1].strip(' )]')):g}", src_rd, "0 to 6")
    for dom, name, p in (("synthetic", "synthetic", "353"), ("ecosense", "ECOSENSE", "354")):
        R.add(S, f"samples in those bins, {name}", lambda g, dom=dom: rd[g.n][1][dom]["n"], src_rd, p)
    printed = {"frac_single": ("0.38", "0.33", "1.2"), "frac_multi": ("0.62", "0.67", "0.9"),  # tab:returndist
               "frac_five": ("0.07", "0.05", "1.3"), "mean_returns": ("2.29", "2.29", "1.0"),
               "frac_rn_five": ("0.008", "0.004", "1.9")}
    names = {"frac_single": "single-return share", "frac_multi": "multi-return share (>1)",
             "frac_five": "five-return share", "mean_returns": "mean return count of the source pulse",
             "frac_rn_five": "share that are the fifth return"}
    for c, (ps, pe, pr) in printed.items():
        R.add(S, f"{names[c]}, synthetic", lambda g, c=c: rd[g.n][1]["synthetic"][c], src_rd, ps)
        R.add(S, f"{names[c]}, ECOSENSE", lambda g, c=c: rd[g.n][1]["ecosense"][c], src_rd, pe)
        R.add(S, f"{names[c]}, ratio synthetic / ECOSENSE",
              lambda g, c=c: rd[g.n][1]["synthetic"][c] / rd[g.n][1]["ecosense"][c], src_rd, pr)
    for b in sorted(set(rd[2][0]), key=_left):
        R.add(S, f"mean returns per pulse, synthetic - ECOSENSE, LAI bin {b}",
              lambda g, b=b: _f(rd[g.n][2].loc[b]) if b in rd[g.n][0] else np.nan, src_rd)
    R.add(S, "shared bins in which the synthetic mean return count is higher",
          lambda g: int((rd[g.n][2] > 0).sum()), src_rd)

    # the ablation, Figures fig:returnchannels-r2 / -mae and tab:returnchannels
    pairs = _ORIGINAL[("plot_return_channels", "PAIRS")]
    rows = [("synthetic", "total", "synthetic total LAI"), ("ecosense", "DHP", "DHP-LAI"),
            ("ecosense", "LT", "LT-LAI"), ("ecosense", "HDHP", "HDHP-LAI")]
    metrics = ("R2_1to1", "R2_fit", "MAE", "MAE_fit")

    def src_pb(g):
        return _rel(g.tg / "paper_basis") + "/results_long.csv, results_wide.csv"

    def delta(g, a, b, dom, t, m):
        return _ablation_cell(g, g.key(b), dom, t, m) - _ablation_cell(g, g.key(a), dom, t, m)

    if [p[2] for p in pairs] != ["PointNet++", "Random Forest", "Feature-MLP"]:
        raise SystemExit(f"plot_return_channels.PAIRS changed: {pairs}")
    pn2, rf, fmlp = pairs
    for (a, b, lab, _), p_with, p_without in ((pn2, "-0.93", "-0.05"), (rf, "0.68", "-1.76"),
                                              (fmlp, "0.77", "0.23")):  # tab:returnchannels and the text
        R.add(S, f"{lab} HDHP-LAI R2_1to1 with returns",
              lambda g, a=a: _ablation_cell(g, g.key(a), "ecosense", "HDHP", "R2_1to1"), src_pb, p_with)
        R.add(S, f"{lab} HDHP-LAI R2_1to1 without returns",
              lambda g, b=b: _ablation_cell(g, g.key(b), "ecosense", "HDHP", "R2_1to1"), src_pb, p_without)
    a, b, lab, _ = pn2
    for state, k in (("with", a), ("without", b)):
        R.add(S, f"{lab} HDHP-LAI OLS slope {state} returns",
              lambda g, k=k: _ablation_cell(g, g.key(k), "ecosense", "HDHP", "slope"), src_pb)
    for state, k in (("with", a), ("without", b)):
        R.add(S, f"{lab} HDHP-LAI bias {state} returns",
              lambda g, k=k: _ablation_cell(g, g.key(k), "ecosense", "HDHP", "bias"), src_pb)
    for state, k, p in (("with", a, "0.82"), ("without", b, "0.80")):
        R.add(S, f"{lab} HDHP-LAI R2_fit {state} returns",
              lambda g, k=k: _ablation_cell(g, g.key(k), "ecosense", "HDHP", "R2_fit"), src_pb, p)
    R.add(S, f"{lab} synthetic R2_1to1 change without returns",
          lambda g: delta(g, a, b, "synthetic", "total", "R2_1to1"), src_pb)
    for a2, b2, lab2, _ in (rf, fmlp):
        R.add(S, f"{lab2} synthetic R2_1to1 change without returns",
              lambda g, a2=a2, b2=b2: delta(g, a2, b2, "synthetic", "total", "R2_1to1"), src_pb)
    R.add(S, "mean synthetic R2_1to1 change without returns, Random Forest and Feature-MLP",
          lambda g: np.mean([delta(g, x, y, "synthetic", "total", "R2_1to1") for x, y, _, _ in (rf, fmlp)]),
          src_pb)
    for x, y, lab2, _ in pairs:
        for dom, t, tname in rows:
            for m in metrics:
                R.add(S, f"ablation change (without - with), {lab2}, {tname}, {m}",
                      lambda g, x=x, y=y, dom=dom, t=t, m=m: delta(g, x, y, dom, t, m), src_pb)

    def same_direction(g):
        agree, off = 0, []
        for x, y, lab2, _ in pairs:
            for m in metrics:
                s_h = np.sign(delta(g, x, y, "ecosense", "HDHP", m))
                for t in ("DHP", "LT"):
                    if np.sign(delta(g, x, y, "ecosense", t, m)) == s_h:
                        agree += 1
                    else:
                        off.append(f"{lab2} {t} {m}")
        return f"{agree}/24" + (f" (not: {'; '.join(off)})" if off else "")
    R.add(S, "model x metric x short-term reference cells moving as against HDHP-LAI",  # the text names
          same_direction, src_pb, "22/24 (not: PointNet++ DHP R2_1to1; PointNet++ DHP MAE)")  # the two
    for dom, t, tname in (("synthetic", "total", "synthetic"), ("ecosense", "HDHP", "HDHP-LAI")):
        R.add(S, f"n, {tname}",
              lambda g, dom=dom, t=t: int(_ablation_cell(g, g.key(a), dom, t, "n")), src_pb)

    def traps_dates(g):
        p = pd.read_csv(g.tg / "all" / "pairs" / f"{g.key(a)}_HDHP.csv")
        p = p.dropna(subset=["HDHP_sub", "model_LAI"])
        return f"{p['lt'].nunique()} traps, {p['date'].nunique()} dates"
    R.add(S, "HDHP-LAI pairs", traps_dates,
          lambda g: _rel(g.tg / "all" / "pairs" / f"{g.key(a)}_HDHP.csv"))


# app:baseline-zeng -------------------------------------------------------------
def numbers_zeng(R: Rows) -> None:
    S = "app:baseline-zeng"
    js = {g.n: json.loads((g.mg / "summary.json").read_text()) for g in GENS}
    dl = {g.n: pd.read_csv(g.mg / "delta_by_season.csv").set_index(["variant", "trap_group", "season"])
          for g in GENS}
    bias = {g.n: pd.read_csv(g.mg / "bias_by_season.csv").set_index(["variant", "trap_group", "season"])
            for g in GENS}
    sc = {g.n: pd.read_csv(g.mg / "scores.csv") for g in GENS}

    def src(name):
        return lambda g: _rel(g.mg / name)

    sj = src("summary.json")
    R.add(S, "footprint diameter, reported (cm)", lambda g: 100 * js[g.n]["lam_f_reported_m"], sj, "4.2")
    R.add(S, "footprint diameter, beam divergence only (cm)",
          lambda g: 100 * js[g.n]["lam_f_divergence_m"], sj, "2.1")
    R.add(S, "max |dLAI| with a crown width of 6 or 10 m instead of 3.04 m",
          lambda g: js[g.n]["max_abs_dlai_crown_6_10m_vs_3m"], sj, "< 0.001")
    R.add(S, "share of May-Sep cylinders with w > 0 (NPQI < 1)",
          lambda g: js[g.n]["npqi_lt1_share_may_sep"], sj, "1")
    R.add(S, "May-Sep canopy cylinders",
          lambda g: int(dl[g.n].loc[("published", "all", "May-Sep"), "n_cylinders"]),
          src("delta_by_season.csv"))
    R.add(S, "May-Sep dates", lambda g: js[g.n]["n_dates"]["May-Sep"], sj, "17")
    R.add(S, "mean w, May-Sep", lambda g: js[g.n]["w_mean_may_sep"], sj)
    R.add(S, "share of the Apr/Oct/Nov cylinders with w > 0",
          lambda g: js[g.n]["transition"]["share_w_positive"], sj)  # the text: about half
    R.add(S, "Apr/Oct/Nov cylinders", lambda g: js[g.n]["transition"]["n_cylinders"], sj)
    R.add(S, "share of the Dec-Mar cylinders with w = 0 (NPQI >= 1)",
          lambda g: js[g.n]["npqi_ge1_share_dec_mar"], sj, "1")
    for v, vname, pd_, pc in (("divergence_footprint", "divergence-only footprint", "-0.11", "-0.09"),
                              ("published", "reported footprint", "-0.32", "-0.25"),
                              ("single_leaf", "single-leaf W_l", "-0.83", "-0.66")):  # tab:missedgap
        for grp, gname, p in (("deciduous", "deciduous", pd_), ("mixed_conifer", "mixed/coniferous", pc)):
            R.add(S, f"mean dLAI May-Sep, {vname}, {gname}",
                  lambda g, v=v, grp=grp: _f(dl[g.n].loc[(v, grp, "May-Sep"), "dlai_mean"]),
                  src("delta_by_season.csv"), p)
        if v != "single_leaf":
            R.add(S, f"mean relative dLAI May-Sep (%), {vname}, all traps",
                  lambda g, v=v: _f(dl[g.n].loc[(v, "all", "May-Sep"), "dlai_rel_mean_pct"]),
                  src("delta_by_season.csv"))
    R.add(S, "May-Sep pairs within the HDHP-LAI record, all traps (n, dates)",
          lambda g: (f"{int(bias[g.n].loc[('uncorrected', 'all', 'May-Sep'), 'n'])}, "
                     f"{int(bias[g.n].loc[('uncorrected', 'all', 'May-Sep'), 'n_dates'])}"),
          src("bias_by_season.csv"), "120, 5")
    for v, p in (("uncorrected", "-1.10"), ("divergence_footprint", "-1.22"), ("published", "-1.44")):
        R.add(S, f"bias against HDHP-LAI May-Sep, all traps, {v}",
              lambda g, v=v: _f(bias[g.n].loc[(v, "all", "May-Sep"), "bias"]),
              src("bias_by_season.csv"), p)
    for v, p_r2, p_mae in (("uncorrected", "0.59", "1.36"), ("divergence_footprint", "0.58", "1.38"),
                           ("published", "0.56", "1.43")):  # tab:missedgap
        R.add(S, f"HDHP-LAI all traps R2_1to1, {v}", lambda g, v=v: js[g.n]["hdhp_all"][v]["r2"], sj, p_r2)
        R.add(S, f"HDHP-LAI all traps MAE, {v}", lambda g, v=v: js[g.n]["hdhp_all"][v]["mae"], sj, p_mae)

    def every_input_set(g):
        s = sc[g.n]
        cells = [("deciduous", "HDHP"), ("mixed_conifer", "HDHP"), ("deciduous", "DHP"),
                 ("mixed_conifer", "DHP"), ("deciduous", "LT")]
        ok = n = 0
        for v in sorted(set(s["variant"]) - {"uncorrected"}):
            for grp, t in cells:
                q = s[(s["trap_group"] == grp) & (s["target"] == t)].set_index("variant")
                n += 1
                ok += bool(q.at[v, "r2"] < q.at["uncorrected", "r2"]
                           and q.at[v, "mae"] > q.at["uncorrected", "mae"])
        return f"{ok}/{n}"
    R.add(S, "variant x (group, reference) cells with lower R2_1to1 and higher MAE "
          "(the text: every input set)", every_input_set, src("scores.csv"), "50/50")
    changes = [(ref, key, v) for ref, key in (("HDHP-LAI, all traps", "HDHP_all"), ("DHP-LAI, all traps", "DHP_all"),
                                               ("LT-LAI, deciduous traps", "LT_deciduous"))
               for v in ("divergence_footprint", "published")]

    def r2_fit_change(g, key, v):
        return js[g.n]["calibrated_fit_r2"][v][key] - js[g.n]["calibrated_fit_r2"]["uncorrected"][key]
    for ref, key, v in changes:
        R.add(S, f"R2_fit change by the correction, {ref}, {v}",
              lambda g, v=v, key=key: r2_fit_change(g, key, v), sj)
    R.add(S, "largest |R2_fit change| by the correction, any reference (the text: at most)",
          lambda g: max(abs(r2_fit_change(g, key, v)) for _, key, v in changes), sj, "0.011")
    for t in ("DHP", "LT"):
        grp = "all" if t == "DHP" else "deciduous"
        R.add(S, f"n, {t}-LAI ({grp})",
              lambda g, t=t, grp=grp: int(sc[g.n].query("variant == 'uncorrected' and trap_group == "
                                                        f"'{grp}' and target == '{t}'")["n"].iloc[0]),
              src("scores.csv"))
    for v, p_r2 in (("uncorrected", "0.86"), ("published", "0.87")):
        R.add(S, f"HDHP-LAI deciduous R2_fit, gap fraction {v}",
              lambda g, v=v: js[g.n]["calibrated_fit_r2"][v]["HDHP_deciduous"], sj, p_r2)
        R.add(S, f"HDHP-LAI deciduous MAE_fit, gap fraction {v}",
              lambda g, v=v: js[g.n]["calibrated_fit_r2"][v]["HDHP_deciduous_mae_fit"], sj)
    R.add(S, "HDHP-LAI deciduous R2_fit, Feature-MLP",
          lambda g: js[g.n]["feature_mlp_hdhp_deciduous"]["fit_r2"], sj, "0.90")
    R.add(S, "HDHP-LAI deciduous MAE_fit, Feature-MLP",
          lambda g: js[g.n]["feature_mlp_hdhp_deciduous"]["mae_fit"], sj)


def _matches(value, paper: str) -> bool | None:
    """Whether a value rounds to the number printed in the paper; None if not comparable."""
    try:
        p = float(paper)
        v = float(value)
    except (TypeError, ValueError):
        return None if not isinstance(value, str) else (value == paper if paper else None)
    dec = len(paper.split(".")[1]) if "." in paper else 0
    return abs(round(v, dec) - p) < 1e-9 or abs(v - p) <= 0.5 * 10 ** -dec + 1e-12


def cmd_numbers(_args) -> int:
    _module("plot_return_channels", "PAIRS", "TARGETS")
    _module("make_table_training_set_selection_groups", "KEYS", "BASIS")
    mt = importlib.import_module("make_table_trap_groups")
    R = Rows()
    numbers_foliation(R, mt)
    numbers_returns(R)
    numbers_zeng(R)
    df = pd.DataFrame(R.rows)
    df["matches_paper"] = [_matches(v, p) for v, p in zip(df["value"], df["paper"])]
    out = _out(APP)
    df.to_csv(out / "appendix_text_numbers.csv", index=False, float_format="%.6g")
    bad = df[df["matches_paper"] == False]  # noqa: E712
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 90)
    pd.set_option("display.max_rows", 500)
    show = df[["section", "quantity", "value", "paper"]].copy()
    show["value"] = [f"{v:.4g}" if isinstance(v, (float, np.floating)) else v for v in show["value"]]
    print(show.to_string(index=False))
    print(f"\nwrote {_rel(out / 'appendix_text_numbers.csv')} ({len(df)} rows); the value differs "
          f"from the printed one in {len(bad)} rows" + (":" if len(bad) else ""))
    if len(bad):
        print(bad[["quantity", "value", "paper"]].to_string(index=False))
    return 0


# --------------------------------------------------------------------------- #
# (6) leaf area of the two stand sets                                         #
# --------------------------------------------------------------------------- #
def cmd_datasets(_args) -> int:
    ds = _module("make_table_dataset_subsets", "SETS")
    gen2 = dict(zip(DATASETS[1], DATASETS[2]))
    sets = []
    for d, label in _ORIGINAL[("make_table_dataset_subsets", "SETS")]:
        if d not in gen2:
            raise SystemExit(f"no second-generation dataset for {d}")
        sets.append((gen2[d], label))
    ds.SETS = sets
    print("sets:", sets)
    out = _out(DATASETS_DIR)
    _call_main(ds, "--outdir", out)
    check_visible(out / "table_dataset_subsets.tex")
    return 0


# --------------------------------------------------------------------------- #
def cmd_all(args) -> int:
    for fn in (cmd_returnchannels, cmd_subset, cmd_returndist, cmd_missedgap, cmd_numbers,
               cmd_datasets):
        fn(args)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("returnchannels", cmd_returnchannels), ("subset", cmd_subset),
                     ("returndist", cmd_returndist), ("missedgap", cmd_missedgap),
                     ("numbers", cmd_numbers), ("datasets", cmd_datasets), ("all", cmd_all)):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        if name in ("missedgap", "all"):
            p.add_argument("--workers", type=int, default=16,
                           help="processes for the cube pass of make_table_missed_gap.py")
            p.add_argument("--reuse-counts", action="store_true",
                           help="reuse TG/missed_gap/counts_per_plot.csv from an earlier run")
        P2.add_out_root(p)
    args = ap.parse_args()
    P2.set_out_root(args.out_root)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
