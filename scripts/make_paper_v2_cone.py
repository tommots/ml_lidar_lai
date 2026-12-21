#!/usr/bin/env python
"""The view-cone evaluation of the paper for the second model generation (exp21 / exp22 / exp23):
fig:cone (fig_cone_vs_cylinder_hdhp.pdf), the numbers of Appendix app:cone and the view-cone
sentence of the "Calibrated" paragraph, in the layout of runs/summary/exp14_17/trap_groups_cone/.

The first generation's chain is scripts/run_ecosense_cone_experiment.sh. Its stage 1 (per-sample
profiles) already exists for every second-generation model in runs/ecosense_profiles/<key>/, and
its stage 4 (the cone variant of the main-text figures, <root>/paper/) is not cited by the paper.
This script redoes stages 2, 3 and 5 with the same options and leaves every generator unchanged:
it imports them, swaps in the second-generation registry of scripts/make_paper_v2.py (P2) with
the paper's short labels, rebinds their first-generation constants, sets sys.argv and calls their
main(). It runs on the CPU only (CUDA_VISIBLE_DEVICES is cleared), with at most 8 BLAS/OpenMP
threads unless the environment sets them (as the first generation's stages 2-5).

Subcommands (run in this order, each reads the outputs of the earlier ones; `all` runs the three)
    cone     scripts/make_ecosense_cone_predictions.py with LEARNED = the 14 learned models of P2
             (exp21*, exp23*, exp22*), --rf-profile scaled: one LAI per (trap, date) for the main
             cone cone20_cam1.0, the sensitivity cones cone15/25/30_cam1.0 and cone20_cam0.5/1.5,
             the main cone with the Random Forest's raw profile (cone20_cam1.0_rfraw) and the
             recomputed cylinder, checked against P2.TG_OUT/predictions_per_lt_date/ (--stored-dir)
    score    scripts/make_table_trap_groups.py --pld-dir, once per cone variant, with
             METHODS = P2.v2_methods(tg), PAPER_SUMMARY_KEYS / PAPER_SUMMARY_DIR of P2 and exp21d
             captured for the Feature-MLP column of the gap-fraction table (the approach of
             `make_paper_v2.py trapgroups`)
    compare  scripts/make_table_cone_vs_cylinder.py: the second generation's cylinder (P2.TG_OUT)
             against its cone, the sensitivity summary and the reproduction check, for
             --models plot_gap exp21b exp21d exp21 exp21c, --ts-models plot_gap exp21d exp21

Inputs (read only)
    runs/ecosense_profiles/<key>/profiles_{deciduous,mixed_conifer}.npz, done.json, verify.json,
        provenance.json                     Stage A of the 14 second-generation models
    OUT/geometry/                          the model-independent column geometry (x, y, z0 per sample)
        and camera apex (DTM at each trap); it holds all 99,408 samples, so neither the sample files
        nor the DTM of configs/ecosense.yaml are read (make_ecosense_cone_predictions.py builds the
        cache from them when it is absent, and adds the samples it lacks)
    runs/summary/exp21_23/trap_groups/ (P2.TG_OUT)   the second generation's cylinder: scores,
        pairs, reference/, predictions_per_lt_date/ (identity check; plot_gap.csv fixes the
        24 traps x 38 dates)
    runs/summary/exp21_23/v2_foliage_max75_zshift/results_long.csv (P2.SUMMARY_F)  the rows that
        make_table_trap_groups.py must reproduce (gap fraction, synthetic)
    the gap-fraction bundle, runs/ecosense_mixed_conifer_traps/plot_gap/ and the field references
        in data/validation/ecosense/reference/, as for P2.TG_OUT

Outputs (only under OUT = runs/summary/exp21_23/trap_groups_cone/; any other target is refused)
    geometry/                              the column geometry cache (kept when present)
    cone_predictions/<variant>/<key>.csv, cone_long.csv, identity_check.csv, run_info.json,
        README.md                          stage 2
    results_groups_long.csv, all/, deciduous/, mixed_conifer/, paper_basis/, reference/,
        predictions_per_lt_date/, per_trap_hdhp.csv, table_gap_fraction_factor.*,
        table_leafoff_offsets.*, gap_fraction_factor_curve.csv, verification.json, ...
                                           stage 3: the main cone, scored like P2.TG_OUT
    sensitivity/<variant>/                 stage 3 for the six sensitivity variants
    comparison/                            stage 5: fig_cone_vs_cylinder_{hdhp,dhp,lt}.{pdf,png}
                                           (fig:cone = _hdhp), table_cone_vs_cylinder_{hdhp,dhp,lt}
                                           .{tex,csv}, fig_timeseries_cone_vs_cylinder_<trap>
                                           .{pdf,png}, cone_vs_cylinder_long.csv,
                                           sensitivity_summary.csv, reproduction_check.{csv,md},
                                           ranking_changes.md

Labels and order: every model carries its P2.LABEL short label (Random Forest, PointNet++, ...;
no generation tag). In stages 2 and 5 the models take the order and tier of their first-generation
role (registry tier 5 -> tier 1-3), so cone_long.csv, identity_check.csv, run_info.json,
cone_vs_cylinder_long.csv and reproduction_check.* list them as the first generation's files do;
the time-series rows keep the first generation's colors. Stage 3 keeps the P2.v2_methods order of
P2.TG_OUT.

Run with the project env from the repo root, after `make_paper_v2.py summary` and `trapgroups`
(CPU only, about 3 min; the log is optional):
    mkdir -p runs/summary/exp21_23/trap_groups_cone/_logs
    python scripts/make_paper_v2_cone.py all \\
        2>&1 | tee runs/summary/exp21_23/trap_groups_cone/_logs/make_paper_v2_cone.log
    (or the subcommands one by one: cone, score, compare)
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib
import os
import sys
import types
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""      # CPU only: no stage here needs a GPU
# numpy/pandas work: moderate thread pools, as run_ecosense_cone_experiment.sh sets for stages 2-5
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "8")

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO / "src", REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import make_paper_v2 as P2                   # noqa: E402
import make_table_trap_groups as tg          # noqa: E402

# the first generation's registry, captured before any rebinding: the roles' order and tiers
GEN1_METHODS = list(tg.METHODS)
GEOMETRY_FILES = ("sample_geometry.csv", "trap_apex.csv", "geometry_meta.json")

PROFILES = REPO / "runs" / "ecosense_profiles"


@P2.under_out
def _paths() -> None:
    """The outputs under P2.OUT (rebound by --out-root)."""
    global OUT, CONE_PRED, SENS_ROOT, COMPARISON, STORED
    OUT = P2.OUT / "trap_groups_cone"
    CONE_PRED = OUT / "cone_predictions"
    SENS_ROOT = OUT / "sensitivity"
    COMPARISON = OUT / "comparison"
    STORED = P2.TG_OUT / "predictions_per_lt_date"


# the variants of the first generation's run (run_ecosense_cone_experiment.sh, --rf-profile scaled)
MAIN_VARIANT = "cone20_cam1.0"
SENSITIVITY = ("cone15_cam1.0", "cone25_cam1.0", "cone30_cam1.0", "cone20_cam0.5",
               "cone20_cam1.5", f"{MAIN_VARIANT}_rfraw")
# fig:cone and its tables: the five main-text methods; time-series rows: the paper's three
FIG_MODELS = ["plot_gap", f"{P2.MAIN}b", f"{P2.MAIN}d", P2.MAIN, f"{P2.MAIN}c"]
TS_MODELS = ["plot_gap", f"{P2.MAIN}d", P2.MAIN]
IDENTITY_TOL = 0.01                          # LAI, make_ecosense_cone_predictions.WARN_DEV


def _inside(path: Path, root: Path) -> bool:
    p, r = Path(path).resolve(), Path(root).resolve()
    return p == r or r in p.parents


def _guard(*paths: Path) -> None:
    """Outputs only under OUT."""
    for p in paths:
        if not _inside(p, OUT):
            raise SystemExit(f"refusing to write {p}: this script writes under {OUT} only")


def _role(key: str) -> str:
    return P2.ROLE_OF.get(key, key)          # plot_gap is its own role


def registry() -> list:
    """P2.v2_methods(tg) (short labels) in the order of the first-generation roles, each with the
    tier of its role (1 main text, 2 appendix, 3 ablation + all stands)."""
    role = {m.key: (i, m.tier) for i, m in enumerate(GEN1_METHODS)}
    v2 = P2.v2_methods(tg)
    unknown = [m.key for m in v2 if _role(m.key) not in role]
    if unknown:
        raise SystemExit(f"no first-generation role for {unknown}")
    v2 = sorted(v2, key=lambda m: role[_role(m.key)][0])
    return [dataclasses.replace(m, tier=role[_role(m.key)][1]) for m in v2]


# --------------------------------------------------------------------------- #
# stage 2: cone predictions                                                   #
# --------------------------------------------------------------------------- #
def geometry_state() -> str:
    """Whether OUT/geometry/ holds the model-independent cache (else the cone stage builds it)."""
    dst = OUT / "geometry"
    _guard(dst)
    if all((dst / f).is_file() for f in GEOMETRY_FILES):
        return f"kept {_rel(dst)}"
    return f"{_rel(dst)} is built from the sample files and the DTM"


def v2_readme(text: str) -> str:
    """cone_predictions/README.md with the second generation's paths and Random Forest keys."""
    for old, new in (("runs/summary/exp14_17/trap_groups/", "runs/summary/exp21_23/trap_groups/"),
                     ("(`exp16b`, `exp17b`, `exp14b`, `exp15b`)",
                      f"(`{P2.MAIN}b`, `{P2.NORETURN}b`, `{P2.ALLSTANDS}b`)")):
        if old not in text:
            raise SystemExit(f"make_ecosense_cone_predictions.README no longer holds '{old}'")
        text = text.replace(old, new)
    head, _, rest = text.partition("\n")
    return (f"{head}\n\nSecond model generation (exp21 / exp22 / exp23), run through "
            f"`scripts/make_paper_v2_cone.py`. `../geometry/` is the model-independent geometry "
            f"cache (sample positions and the DTM at each position).\n{rest}")


def cmd_cone(_args) -> int:
    import make_ecosense_cone_predictions as mc
    mc.LEARNED = {m.key: m for m in registry() if m.kind in ("ckpt", "rf")}
    mc.DEFAULT_OUT, mc.STORED_DIR = OUT, STORED
    mc.README = v2_readme(mc.README)
    _guard(CONE_PRED)
    print(f"geometry: {geometry_state()}", flush=True)
    sys.argv = ["make_ecosense_cone_predictions.py", "--profiles-root", str(PROFILES),
                "--out", str(OUT), "--stored-dir", str(STORED), "--rf-profile", "scaled",
                "--models", *mc.LEARNED]
    rc = mc.main()
    if rc:
        return rc
    import pandas as pd
    idc = pd.read_csv(CONE_PRED / "identity_check.csv")
    idc = idc[idc["model"].isin(list(mc.LEARNED))]
    bad = idc[(idc["max_abs_dev"] > IDENTITY_TOL) | (idc["n_only_recomputed"] > 0)
              | (idc["n_only_stored"] > 0) | (idc["n_trap_dates_compared"] != 912)]
    print(f"identity check against {_rel(STORED)}: {len(idc)} models, max |recomputed cylinder - "
          f"stored| {idc['max_abs_dev'].max():.2g} LAI, {len(bad)} above {IDENTITY_TOL} LAI or "
          f"unmatched")
    return 1 if len(bad) or len(idc) != len(mc.LEARNED) else 0


# --------------------------------------------------------------------------- #
# stage 3: scoring per cone variant                                           #
# --------------------------------------------------------------------------- #
_TG_ORIG = {"score_method": tg.score_method, "tex_factor_table": tg.tex_factor_table}


def score_variant(pld_dir: Path, out: Path) -> int:
    """make_table_trap_groups.main() for one cone variant, with exp21d captured for the
    Feature-MLP column of the gap-fraction table (read from the literal "exp16d" in tg.main())."""
    _guard(out)
    score, factor_table = _TG_ORIG["score_method"], _TG_ORIG["tex_factor_table"]
    captured: dict = {}

    def score_and_capture(m, *a, **kw):
        rows, pairs = score(m, *a, **kw)
        if m.key == f"{P2.MAIN}d":
            for r in rows:
                if r["woody_variant"] == "mean (primary)" and r["target"] == "HDHP":
                    captured[r["trap_group"]] = r["r2"]
        return rows, pairs

    def factor_table_v2(summ, _fmlp):
        if set(captured) != set(tg.GROUPS):
            raise SystemExit(f"no {P2.MAIN}d rows for the gap-fraction table: {captured}")
        return factor_table(summ, captured)

    tg.score_method, tg.tex_factor_table = score_and_capture, factor_table_v2
    sys.argv = ["make_table_trap_groups.py", "--pld-dir", str(pld_dir), "--out", str(out)]
    try:
        return tg.main()
    finally:
        tg.score_method, tg.tex_factor_table = score, factor_table


def cmd_score(_args) -> int:
    tg.METHODS = P2.v2_methods(tg)
    tg.PAPER_SUMMARY_KEYS = P2.PAPER_SUMMARY_KEYS
    tg.PAPER_SUMMARY_DIR = P2.SUMMARY_F
    # its --pld-dir guard ("needs its own --out") then protects the second generation's cylinder
    tg.DEFAULT_OUT = P2.TG_OUT
    for v in (MAIN_VARIANT, *SENSITIVITY):
        out = OUT if v == MAIN_VARIANT else SENS_ROOT / v
        print(f"\n===== scoring {v} -> {_rel(out)}", flush=True)
        rc = score_variant(CONE_PRED / v, out)
        if rc:
            return rc
    return 0


# --------------------------------------------------------------------------- #
# stage 5: cone vs cylinder                                                   #
# --------------------------------------------------------------------------- #
def _timeseries_importlib():
    """Stands in for the importlib of make_table_cone_vs_cylinder, which reloads
    plot_ecosense_timeseries and styles each time-series row by that module's METHODS (the
    first generation's keys). After the reload, every second-generation key gets the style
    (color) of its role, with its short label."""
    def reload(mod):
        mod = importlib.reload(mod)
        if mod.__name__ == "plot_ecosense_timeseries":
            style = {m["key"]: m for m in mod.METHODS}
            mod.METHODS.extend({**style[k1], "key": k2, "label": P2.LABEL[k2]}
                               for k2, k1 in P2.ROLE_OF.items() if k1 in style and k2 not in style)
        return mod
    return types.SimpleNamespace(reload=reload, import_module=importlib.import_module)


def cmd_compare(_args) -> int:
    P2.extend_ppf()                          # x-tick labels of the bar figures (ppf.MODEL_LABEL)
    import make_table_cone_vs_cylinder as ct
    if [_role(k) for k in FIG_MODELS] != list(ct.MAIN_TEXT):
        raise SystemExit(f"{FIG_MODELS} are not the roles of {ct.MAIN_TEXT}")
    reg = registry()
    tg.METHODS = reg                         # row order of cone_vs_cylinder_long.csv
    tg.METHOD = {**tg.METHOD, **{m.key: m for m in reg}}   # labels, tiers, kinds
    ct.LEARNED = [m.key for m in reg if m.kind in ("ckpt", "rf")]   # reproduction check
    # bar color when a model has no group in <cylinder>/all/results_long.csv: its role's
    # architecture family ("exp17b" -> "exp16b")
    ct.FALLBACK_GROUP = {"plot_gap": ct.FALLBACK_GROUP["plot_gap"],
                         **{k2: ct.FALLBACK_GROUP[f"exp16{k1[len('exp16'):]}"]
                            for k2, k1 in P2.ROLE_OF.items()}}
    ct.MAIN_TEXT = list(FIG_MODELS)
    ct.CYLINDER_DIR, ct.CONE_DIR = P2.TG_OUT, OUT
    ct.importlib = _timeseries_importlib()
    _guard(COMPARISON)
    sys.argv = ["make_table_cone_vs_cylinder.py", "--cylinder", str(P2.TG_OUT),
                "--cone", str(OUT), "--cone-label", MAIN_VARIANT,
                "--sensitivity-root", str(SENS_ROOT), "--profiles-root", str(PROFILES),
                "--models", *FIG_MODELS, "--ts-models", *TS_MODELS, "--out", str(COMPARISON)]
    return ct.main()


def cmd_all(args) -> int:
    for fn in (cmd_cone, cmd_score, cmd_compare):
        rc = fn(args)
        if rc:
            return rc
    return 0


def _rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(REPO))
    except ValueError:
        return str(p)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("cone", cmd_cone), ("score", cmd_score), ("compare", cmd_compare),
                     ("all", cmd_all)):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        P2.add_out_root(p)
    args = ap.parse_args()
    P2.set_out_root(args.out_root)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
