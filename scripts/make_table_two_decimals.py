#!/usr/bin/env python
"""Two decimals for the model-performance values of the appendix tables, with every value that ties
for best at two decimals in bold and, in the full-results tables, the second best underlined.

The paper prints model performance at two decimals everywhere, and every value that ties for best at
that precision is marked. The tables come from several generators at three decimals, and some of
their captions are edited by hand in the manuscript. This script therefore edits the typeset tables
in the manuscript clone cell by cell, and leaves captions, layout and comments as they are:

    table               manuscript file                 rounded cells               bold
    tab:transfer-r2     sections/appendix.tex (inline)  R2 (cells 2-7)              best per column, higher
    tab:transfer-mae    tables/transfer_error.tex       MAE (2-7)                   best per column, lower
    tab:transfer-rmse   tables/transfer_rmse.tex        RMSE (2-7)                  best per column, lower
    tab:synthetic       tables/appendix_synthetic.tex   every metric (2-7, 2-7)     R2 higher, errors lower
    tab:baseonly        tables/synthetic_base_only.tex  R2 (1, 2, 4, 5)             none
    tab:cone            tables/cone_vs_cylinder.tex     every metric (2-5)          winner of each pair
    tab:subset-full     tables/subset_selection_full.tex  every metric (2-6)        winner of each pair
    tab:returnchannels  tables/return_channels.tex      every metric (2-5)          winner of each pair
    tab:gapfactor       tables/gap_fraction_factor.tex  R2 (3, 6, 8)                none
    tab:missedgap       tables/missed_gap.tex           R2 (5, 8)                   none

Cells are counted from 0 over the '&'-separated row. Header and group rows are skipped, because
their cells are not numbers. Kept at three decimals are the differences of tab:baseonly (Delta) and
the correction factors of tab:gapfactor, which are not performance values. The other columns of
tab:gapfactor and tab:missedgap already have two decimals. tab:hdhp-groups is written at two
decimals by its own generator, scripts/make_table_hdhp_groups.py.

Rounding. Every rounded cell is resolved to its unrounded source value (RESOLVERS: model from the
row label, metric and reference from the column), and that value is rounded half up. A printed
value must equal its source value at its own precision, or the script stops, so a wrong mapping
cannot write a wrong number. Rounding the source value, not the printed one, matters for printed
values that end in 5: 0.855 is 0.8553 (0.86) for the synthetic total R2 of PointNet++, but 0.8547
(0.85) for its profile R2(fit).

Bold. In every ranked column of a tabular block, each value equal to the best one after rounding is
bold, so ties at two decimals are bold together. The rest of a ranked column loses its bold. R2 is
best when highest, errors when lowest and bias when its absolute value is lowest.

The side-experiment tables (PAIRED) compare two cases per model, so they are ranked within each pair
instead: the two rows of one model, within one reference where the table has reference rows
(\\emph{DHP-LAI}, ...), so that the bold marks the winner of each two-case comparison at each metric.
A tie at two decimals is bold in both rows. A row without a partner, the gap-fraction baseline of
tab:cone, has no winner and no bold.

Second best. A ranked column that compares at least three items also has its next distinct value after
the best one, at two decimals, underlined, ties included. When several values tie for best, the value
after them is therefore the second best. Of the tables here that holds for tab:synthetic and
tab:transfer-r2, -mae and -rmse, not for the two-case pairs. The other generators do the same:
scripts/make_table_hdhp_groups.py for tab:hdhp-groups and scripts/make_table_bar_plots.py for
tab:transfer-main.

Negative values are always written in math mode, for a real minus sign. A bold one needs \\boldmath,
because \\textbf does not reach into math mode.

Inputs
------
    runs/summary/exp21_23/trap_groups/paper_basis/results_{long,wide}.csv     ECOSENSE
    runs/summary/exp21_23/v2_foliage_max75_zshift/results_{long,wide}.csv     synthetic
    runs/summary/exp21_23/trap_groups/paper_tables/table_synthetic_base_only.csv
    runs/summary/exp21_23/trap_groups/table_gap_fraction_factor.csv, results_groups_long.csv
    runs/summary/exp21_23/trap_groups/missed_gap/table_missed_gap.csv
    runs/summary/exp21_23/trap_groups_cone/comparison/table_cone_vs_cylinder_hdhp.csv

Outputs
-------
    the manuscript files above, edited in place (not with --dry-run)
    runs/summary/exp21_23/two_decimals/changes.csv   file, block, row, cell, source, unrounded,
                                                     printed, written, bold

Changed 2026-12-09: tab:subset-full labels the adopted training set with a thin space before the percent
sign (scripts/make_table_training_set_selection_groups.py); _subset accepts that label and the old one.

Run with the project env, from the repository root:
    python scripts/make_table_two_decimals.py [--manuscript <manuscript clone>] [--dry-run]

A second run changes nothing, because two-decimal cells are checked against their source values in
the same way, and bold is recomputed.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import make_paper_v2 as P2  # noqa: E402  (labels of the second generation)

RUNS = REPO / "runs" / "summary" / "exp21_23"
OUT = RUNS / "two_decimals"
SYN = RUNS / "v2_foliage_max75_zshift"
TG = RUNS / "trap_groups"
BASIS = TG / "paper_basis"
REFS = ["DHP", "LT", "HDHP"]                       # column order of the transfer tables
KEY = {lab: k for k, lab in P2.LABEL.items() if k == "plot_gap" or re.fullmatch(r"exp21[a-g]?", k)}
GROUP = {"All": "all", "Deciduous": "deciduous", "Mixed/coniferous": "mixed_conifer"}
HI, LO, ABS = "max", "min", "abs"
BEST, SECOND = "best", "second"
CENT = Decimal("0.01")
NUM = re.compile(r"^(?P<lead>\s*)(?P<mark>\\textbf\{(?:\\boldmath)?|\\underline\{)?(?P<math>\$)?"
                 r"(?P<num>[+-]?\d+\.\d+)\$?(?(mark)\})(?P<trail>\s*)$")
GROUP_ROW = re.compile(r"\\emph\{(DHP|LT|HDHP)-LAI\}")


def load() -> dict:
    bl = pd.read_csv(BASIS / "results_long.csv")
    sl = pd.read_csv(SYN / "results_long.csv")
    gl = pd.read_csv(TG / "results_groups_long.csv")
    gl = gl[(gl.woody_variant == "mean (primary)") & (gl.target == "HDHP")]
    ga = pd.read_csv(TG / "results_groups_long.csv")
    ga = ga[ga.woody_variant == "mean (primary)"]
    cn = pd.read_csv(RUNS / "trap_groups_cone" / "comparison" / "table_cone_vs_cylinder_hdhp.csv")
    return {
        "bl": bl[bl.domain == "ecosense"].set_index(["model", "target"]),
        "bw": pd.read_csv(BASIS / "results_wide.csv").set_index("model"),
        "ga": ga.set_index(["model", "target", "trap_group"]),
        "sl": sl[sl.domain == "synthetic"].set_index(["model", "target"]),
        "sw": pd.read_csv(SYN / "results_wide.csv").set_index("model"),
        "bo": pd.read_csv(TG / "paper_tables" / "table_synthetic_base_only.csv")
                .set_index(["model", "target"]),
        "gf": pd.read_csv(TG / "table_gap_fraction_factor.csv").set_index("trap_group"),
        "gl": gl.set_index(["model", "trap_group"]),
        "mg": pd.read_csv(TG / "missed_gap" / "table_missed_gap.csv").set_index("label"),
        "cn": cn[cn.trap_group == "all"].set_index("model"),
    }


# The paper basis per reference (HDHP-LAI and DHP-LAI at all 24 positions, LT-LAI at the 15
# deciduous ones), as a trap group of results_groups_long.csv
BASIS_GROUP = {"HDHP": "all", "DHP": "all", "LT": "deciduous"}


def _calibrated_error(d, key: str, ref: str, metric: str):
    """MAE_fit or RMSE_fit on the paper basis. results_wide.csv stores these with four decimals,
    results_groups_long.csv with five to six, so the second is used after checking the two agree."""
    col = f"ecosense:{ref}:{metric}"
    precise = d["ga"].at[(key, ref, BASIS_GROUP[ref]), metric.lower()]
    if abs(precise - d["bw"].at[key, col]) > 6e-5:
        raise SystemExit(f"{key} {col}: results_groups_long {precise} does not match "
                         f"results_wide {d['bw'].at[key, col]}")
    return f"groups long {key} {ref} {BASIS_GROUP[ref]} {metric.lower()}", precise


# Each resolver returns (source description, unrounded value) for one cell.
def _transfer(metric: str):
    def resolve(d, block, label, cells, c, group):
        key, ref = KEY[label], REFS[(c - 2) % 3]
        if c < 5:
            return f"paper_basis long {key} {ref} {metric}", d["bl"].at[(key, ref), metric]
        if metric == "R2_1to1":
            return f"paper_basis long {key} {ref} R2_fit", d["bl"].at[(key, ref), "R2_fit"]
        return _calibrated_error(d, key, ref, f"{metric}_fit")
    return resolve


def _synthetic(d, block, label, cells, c, group):
    key = KEY[label]
    # the profile block has the six columns of the total (the summary writes
    # synthetic:profile:MAE_fit and RMSE_fit)
    target = "total" if block == 0 else "profile"
    metric = ["R2_1to1", "R2_fit", "MAE", "MAE_fit", "RMSE", "RMSE_fit"][c - 2]
    if metric.endswith("_fit") and not metric.startswith("R2"):
        col = f"synthetic:{target}:{metric}"
        return f"synthetic wide {key} {col}", d["sw"].at[key, col]
    return f"synthetic long {key} {target} {metric}", d["sl"].at[(key, target), metric]


def _baseonly(d, block, label, cells, c, group):
    target = "total" if c < 4 else "profile"
    col = "R2_1to1_full" if c in (1, 4) else "R2_1to1_base"
    return f"base_only {label} {target} {col}", d["bo"].at[(label, target), col]


def _returns(d, block, label, cells, c, group):
    key = KEY[label]
    if cells[1].strip() == "without":
        key = key.replace("exp21", "exp23")
    metric = ["R2_1to1", "R2_fit", "MAE", "MAE_fit"][c - 2]
    if block == 0:
        if metric == "MAE_fit":
            return f"synthetic wide {key} synthetic:total:MAE_fit", \
                d["sw"].at[key, "synthetic:total:MAE_fit"]
        return f"synthetic long {key} total {metric}", d["sl"].at[(key, "total"), metric]
    if metric == "MAE_fit":
        return _calibrated_error(d, key, group, "MAE_fit")
    return f"paper_basis long {key} {group} {metric}", d["bl"].at[(key, group), metric]


def _subset(d, block, label, cells, c, group):
    key = KEY[label]
    training_set = cells[1].strip()
    if training_set == "full stand set":
        key = key.replace("exp21", "exp22")
    elif training_set not in (r"foliation $\le$ 75\,\%", r"foliation $\le$ 75\%"):
        raise SystemExit(f"tab:subset-full: unknown training set {training_set!r}")
    metric = ["r2", "fit_r2", "mae", "mae_fit", "bias"][c - 2]
    tg = BASIS_GROUP[group]
    return f"groups long {key} {group} {tg} {metric}", d["ga"].at[(key, group, tg), metric]


def _cone(d, block, label, cells, c, group):
    case = {"canopy cylinder": "cylinder", "view cone": "cone"}[cells[1].strip()]
    col = f"{['R2_1to1', 'R2_fit', 'MAE', 'MAE_fit'][c - 2]}_{case}"
    return f"cone comparison all {KEY[label]} {col}", d["cn"].at[KEY[label], col]


def _gapfactor(d, block, label, cells, c, group):
    tg = GROUP[label]
    if c == 8:
        return f"groups long exp21d {tg} r2", d["gl"].at[("exp21d", tg), "r2"]
    col = {3: "r2_adopted", 6: "r2_best"}[c]
    return f"gap factor {tg} {col}", d["gf"].at[tg, col]


def _missedgap(d, block, label, cells, c, group):
    col = {5: "r2", 8: "fit_r2"}[c]
    return f"missed gap {label} {col}", d["mg"].at[label, col]


# (manuscript file, region start marker or None, resolver, rounded cells per tabular block,
#  ranked cells per tabular block {cell: max/min})
TABLES = [
    ("sections/appendix.tex", r"\label{tab:transfer-r2}", _transfer("R2_1to1"),
     [range(2, 8)], [{c: HI for c in range(2, 8)}]),
    ("tables/transfer_error.tex", None, _transfer("MAE"), [range(2, 8)],
     [{c: LO for c in range(2, 8)}]),
    ("tables/transfer_rmse.tex", None, _transfer("RMSE"), [range(2, 8)],
     [{c: LO for c in range(2, 8)}]),
    ("tables/appendix_synthetic.tex", None, _synthetic, [range(2, 8), range(2, 8)],
     [{2: HI, 3: HI, 4: LO, 5: LO, 6: LO, 7: LO}, {2: HI, 3: HI, 4: LO, 5: LO, 6: LO, 7: LO}]),
    ("tables/synthetic_base_only.tex", None, _baseonly, [(1, 2, 4, 5)], [{}]),
    ("tables/cone_vs_cylinder.tex", None, _cone, [range(2, 6)], [{2: HI, 3: HI, 4: LO, 5: LO}]),
    ("tables/return_channels.tex", None, _returns, [range(2, 6), range(2, 6)],
     [{2: HI, 3: HI, 4: LO, 5: LO}, {2: HI, 3: HI, 4: LO, 5: LO}]),
    ("tables/subset_selection_full.tex", None, _subset, [range(2, 7)],
     [{2: HI, 3: HI, 4: LO, 5: LO, 6: ABS}]),
    ("tables/gap_fraction_factor.tex", None, _gapfactor, [(3, 6, 8)], [{}]),
    ("tables/missed_gap.tex", None, _missedgap, [(5, 8)], [{}]),
]


# The side-experiment tables, ranked within each two-case pair of a model
PAIRED = {"tables/cone_vs_cylinder.tex", "tables/subset_selection_full.tex",
          "tables/return_channels.tex"}


def rounded(source: float, printed: str, where: str) -> Decimal:
    """The source value at two decimals, after checking it against the printed value.

    The calibrated errors (MAE_fit, RMSE_fit) are stored with four decimals only, and the generators
    format with round-half-even on binary floats (0.8095 printed 0.809), so the printed value may
    differ from the source by half a unit of its last place plus that of the fourth decimal. A
    four-decimal source that ends exactly in 50 cannot be rounded to two decimals reliably, and
    stops the script."""
    places = len(printed.split(".")[1])
    exact = Decimal(repr(float(source)))
    tolerance = Decimal(5).scaleb(-places - 1) + Decimal("0.00005")
    if abs(exact - Decimal(printed)) > tolerance:
        raise SystemExit(f"{where}: printed {printed} is not the source value {source}")
    if exact.as_tuple().exponent >= -4 and (exact * 100) % 1 == Decimal("0.5"):
        raise SystemExit(f"{where}: source value {source} lies on the two-decimal boundary")
    return exact.quantize(CENT, ROUND_HALF_UP)


def fmt(value: Decimal, mark: str | None) -> str:
    """A cell at two decimals with its mark: BEST (bold), SECOND (underlined) or None."""
    s = f"{value:.2f}"
    if s == "-0.00":
        s = "0.00"
    if s.startswith("-"):
        s = rf"\boldmath${s}$" if mark == BEST else f"${s}$"
    return {BEST: rf"\textbf{{{s}}}", SECOND: rf"\underline{{{s}}}"}.get(mark, s)


def process(text: str, start: str | None, resolve, rnd: list, ranked: list, data: dict,
            name: str, log: list) -> str:
    lines = text.split("\n")
    i = next(k for k, l in enumerate(lines) if start in l) if start else 0
    block = -1
    while i < len(lines):
        if r"\begin{tabular}" not in lines[i]:
            i += 1
            continue
        block += 1
        if block >= len(rnd):
            break
        end = next(k for k in range(i, len(lines)) if r"\end{tabular}" in lines[k])
        rows, group = [], None
        for k in range(i + 1, end):
            line = lines[k]
            if line.lstrip().startswith("%"):
                continue
            g = GROUP_ROW.search(line)
            if g and "&" not in line:
                group = g.group(1)
                continue
            if "&" not in line or "\\\\" not in line:
                continue
            body, tail = line.split("\\\\", 1)
            cells = body.split("&")
            parsed = {c: NUM.match(cells[c]) for c in rnd[block] if c < len(cells)}
            if not parsed or any(m is None for m in parsed.values()):
                continue                              # header row
            label = cells[0].strip()
            new = {}
            for c, m in parsed.items():
                src, value = resolve(data, block, label, cells, c, group)
                where = f"{name} block {block} '{label}' cell {c}"
                new[c] = (rounded(value, m["num"], where), m, src, value)
            rows.append((k, cells, tail, new, group))
        def scope(cells, grp):
            return (grp, cells[0].strip()) if name in PAIRED else (grp, None)

        best, second = {}, {}
        for c, direction in ranked[block].items():
            cols: dict = {}
            for _, cells, _, new, grp in rows:
                cols.setdefault(scope(cells, grp), []).append(new[c][0])
            for sc, col in cols.items():
                if name in PAIRED and len(col) > 2:
                    raise SystemExit(f"{name}: {sc} has {len(col)} rows, expected a pair")
                if name in PAIRED and len(col) < 2:
                    continue                          # a row without a partner has no winner
                order = sorted({abs(v) if direction == ABS else v for v in col},
                               reverse=direction == HI)
                best[(sc, c)] = order[0]
                if len(col) >= 3 and len(order) > 1:
                    second[(sc, c)] = order[1]
        for k, cells, tail, new, grp in rows:
            for c, (value, m, src, exact) in new.items():
                if c in ranked[block]:
                    shown = abs(value) if ranked[block][c] == ABS else value
                    sc = scope(cells, grp)
                    mark = (BEST if shown == best.get((sc, c))
                            else SECOND if shown == second.get((sc, c)) else None)
                else:                                 # an unranked column keeps its marks
                    was = m["mark"] or ""
                    mark = (BEST if was.startswith(r"\textbf")
                            else SECOND if was.startswith(r"\underline") else None)
                text_ = fmt(value, mark)
                cells[c] = f"{m['lead']}{text_}{m['trail']}"
                log.append({"file": name, "block": block, "row": cells[0].strip(), "cell": c,
                            "source": src, "unrounded": exact, "printed": m["num"],
                            "written": text_, "bold": mark == BEST, "second": mark == SECOND})
            lines[k] = "&".join(cells) + "\\\\" + tail
        i = end + 1
    if block + 1 < len(rnd):
        raise SystemExit(f"{name}: expected {len(rnd)} tabular blocks, found {block + 1}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manuscript", default=str(REPO / "papers" / "manuscript"))
    ap.add_argument("--dry-run", action="store_true", help="check and report, write nothing")
    args = ap.parse_args()
    ms, data = Path(args.manuscript), load()
    log, changed = [], []
    for name, start, resolve, rnd, ranked in TABLES:
        path = ms / name
        old = path.read_text()
        new = process(old, start, resolve, rnd, ranked, data, name, log)
        if new != old:
            changed.append(name)
            if not args.dry_run:
                path.write_text(new)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "changes.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)
    half = sum(1 for r in log if len(r["printed"].split(".")[1]) == 3 and r["printed"].endswith("5"))
    print(f"{len(log)} cells checked against their source values, {half} of them printed with a "
          f"final 5, {sum(r['bold'] for r in log)} bold, {sum(r['second'] for r in log)} underlined")
    print(("would change: " if args.dry_run else "changed: ") + (", ".join(changed) or "nothing"))
    print(f"wrote {(OUT / 'changes.csv').relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
