#!/usr/bin/env python
"""The paper's results for the second model generation (exp21 / exp22 / exp23), in the layout of
runs/summary/exp14_17/ so that the existing paper generators can draw from it.

The second generation is trained on the pulse10 re-scans (10 ns pulse, 2.5 ns echo window) with
the 45 m z-shift and the LAI cap:
    exp21*   the paper's model set of exp16* (PointNet++, PointNet, KPConv, Random Forest,
             Feature-MLP, Fusion-A/B/C) on v2_foliage_max75_zshift
    exp23*   the return-channel ablation of exp17* (PointNet++, Random Forest, Feature-MLP)
    exp22*   the all-stands comparison of exp14* (PointNet++, Random Forest, Feature-MLP)
In scripts/make_table_trap_groups.py they are tier 5 and never reach its own outputs. This script
leaves that script and every other generator unchanged: it imports them, swaps in the
second-generation model registry with the paper's short labels, and writes everything under
OUT = runs/summary/exp21_23/. Run with their defaults, the generators rebuild the first
generation's runs/summary/exp14_17/ byte for byte.

Subcommands (run in this order; each reads the outputs of the earlier ones):
    summary      scripts/summarize_results.py for both v2 datasets
                 -> OUT/v2_foliage_max75_zshift/, OUT/v2_allstands_zshift/
    trapgroups   scripts/make_table_trap_groups.py with the exp21/22/23 registry
                 -> OUT/trap_groups/ (pairs, results per group, paper_basis, reference,
                    predictions_per_lt_date, per_trap_hdhp, gap-fraction tables, verification)
    zshiftcap    the height shift of the training subset v2/foliage_max75_zshift and the share of
                 the label LAI above the LAI cap -> OUT/zshift_cap/zshift_cap.json. The shift
                 parameters come from the subset's subset.json, the counts from its membership
                 (the z-shift entries of its splits.json lists; the label heights recounted from the
                 shifted files, as make_zshift_dataset.py's verify step counted them), not from the
                 builder's work counters, which a shared base folder can report as 0 on an
                 incremental build.

Every subcommand of the make_paper_v2*.py scripts takes --out-root DIR: the generation-2 summary
tree, OUT, which defaults to runs/summary/exp21_23/. The subcommands read the outputs of the
earlier ones there and write there, so a check run with --out-root in a scratch folder never
writes into runs/summary/exp21_23/ (the earlier outputs it reads must then be in DIR as well).

Run with the project env from the repo root:
    python scripts/make_paper_v2.py summary
    python scripts/make_paper_v2.py trapgroups
"""
from __future__ import annotations

import argparse
import dataclasses
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import synthetic_data as SD  # noqa: E402  the synthetic datasets, read through the layout resolver

PY = sys.executable
DEFAULT_OUT = REPO / "runs" / "summary" / "exp21_23"
OUT = DEFAULT_OUT
TG_OUT = OUT / "trap_groups"
# run prefixes of the generation-2 runs (runs/<prefix>_exp2*), not data folders
DATASET_F, DATASET_A = "v2_foliage_max75_zshift", "v2_allstands_zshift"
SUMMARY_F, SUMMARY_A = OUT / DATASET_F, OUT / DATASET_A
# the training subset of exp21 / exp23 (its parent foliage_max75 holds the 51 stands without the shift)
ZSHIFT_SUBSET = "v2/foliage_max75_zshift"
_OUT_HOOKS: list = []


def under_out(fn):
    """Register fn(), which binds a module's paths under OUT; it runs now and after every set_out_root."""
    _OUT_HOOKS.append(fn)
    fn()
    return fn


def set_out_root(root: str | Path | None) -> Path:
    """--out-root: put OUT, the generation-2 summary tree, at root (None: runs/summary/exp21_23/).

    Rebinds OUT, TG_OUT, SUMMARY_F, SUMMARY_A and the paths that the make_paper_v2*.py modules derive from them
    (under_out). The tree must not lie inside a data root."""
    global OUT, TG_OUT, SUMMARY_F, SUMMARY_A
    out = DEFAULT_OUT if root is None else Path(root).absolute()
    for d in {REPO / "data", SD.data_root().absolute()}:
        if out == d or d in out.parents:
            raise SystemExit(f"--out-root {out}: inside the data root {d}")
    OUT, TG_OUT = out, out / "trap_groups"
    SUMMARY_F, SUMMARY_A = OUT / DATASET_F, OUT / DATASET_A
    for fn in _OUT_HOOKS:
        fn()
    return OUT


def pop_out_root(argv: list[str]) -> tuple[str | None, list[str]]:
    """(--out-root value, the other arguments) of a hand-parsed command line (``--out-root DIR`` or
    ``--out-root=DIR``, anywhere in argv)."""
    root, rest, it = None, [], iter(argv)
    for a in it:
        if a == "--out-root":
            root = next(it, None)
            if root is None:
                raise SystemExit("--out-root needs a folder")
        elif a.startswith("--out-root="):
            root = a.split("=", 1)[1]
        else:
            rest.append(a)
    return root, rest


def out_root_argv() -> list[str]:
    """['--out-root', OUT] when OUT is not the default, for a subprocess of the same script."""
    return [] if OUT == DEFAULT_OUT else ["--out-root", str(OUT)]


def add_out_root(parser) -> None:
    parser.add_argument("--out-root", default=None, metavar="DIR",
                        help="the generation-2 summary tree to read the earlier outputs from and write to "
                             "(default: runs/summary/exp21_23)")

# the paper's model roles, in the paper's model order
_SUFFIXES = [("d", "Feature-MLP"), ("b", "Random Forest"), ("", "PointNet++"), ("a", "PointNet"),
             ("c", "KPConv"), ("e", "Fusion-A"), ("f", "Fusion-B"), ("g", "Fusion-C")]
_ABLATION = [("d", "Feature-MLP"), ("b", "Random Forest"), ("", "PointNet++")]
MAIN, NORETURN, ALLSTANDS = "exp21", "exp23", "exp22"
MAIN_KEYS = [f"{MAIN}{s}" for s, _ in _SUFFIXES]
NORETURN_KEYS = [f"{NORETURN}{s}" for s, _ in _ABLATION]
ALLSTANDS_KEYS = [f"{ALLSTANDS}{s}" for s, _ in _ABLATION]
LABEL = {"plot_gap": "Gap fraction"}
LABEL.update({f"{MAIN}{s}": lab for s, lab in _SUFFIXES})
LABEL.update({f"{NORETURN}{s}": f"{lab} (no returns)" for s, lab in _ABLATION})
LABEL.update({f"{ALLSTANDS}{s}": f"{lab} (all stands)" for s, lab in _ABLATION})
# second-generation key -> the first-generation key in the same role (for generators that
# hard-code the first generation's keys)
ROLE_OF = {f"{MAIN}{s}": f"exp16{s}" for s, _ in _SUFFIXES}
ROLE_OF.update({f"{NORETURN}{s}": f"exp17{s}" for s, _ in _ABLATION})
ROLE_OF.update({f"{ALLSTANDS}{s}": f"exp14{s}" for s, _ in _ABLATION})
PAPER_SUMMARY_KEYS = ("plot_gap", *MAIN_KEYS, *NORETURN_KEYS)


def extend_ppf():
    """Add the second generation to the shared order and labels of plot_paper_figures (in place,
    so every module that imported it sees them). The first generation's keys stay as they are."""
    import plot_paper_figures as ppf
    for k in [*MAIN_KEYS, *NORETURN_KEYS, *ALLSTANDS_KEYS]:
        if k not in ppf.MODEL_ORDER:
            ppf.MODEL_ORDER.append(k)
        ppf.MODEL_LABEL[k] = LABEL[k]
    return ppf


def v2_methods(tg) -> list:
    """The gap-fraction baseline and the second generation, with the paper's short labels."""
    gap = [m for m in tg.METHODS if m.kind == "plot_gap"]
    by_key = {m.key: m for m in tg.EXPERIMENTAL_METHODS}
    keys = [*MAIN_KEYS, *NORETURN_KEYS, *ALLSTANDS_KEYS]
    missing = [k for k in keys if k not in by_key]
    if missing:
        raise SystemExit(f"make_table_trap_groups has no tier-5 entry for {missing}")
    return gap + [dataclasses.replace(by_key[k], label=LABEL[k]) for k in keys]


def cmd_summary(_args) -> int:
    for dataset, keys in ((DATASET_F, ["plot_gap", *MAIN_KEYS, *NORETURN_KEYS]),
                          (DATASET_A, ["plot_gap", *ALLSTANDS_KEYS])):
        subprocess.run([PY, str(REPO / "scripts" / "summarize_results.py"), "--dataset", dataset,
                        "--models", *keys, "--outdir", str(OUT)], check=True, cwd=REPO)
    return 0


def cmd_trapgroups(_args) -> int:
    import make_table_trap_groups as tg
    tg.METHODS = v2_methods(tg)
    tg.PAPER_SUMMARY_KEYS = PAPER_SUMMARY_KEYS
    tg.PAPER_SUMMARY_DIR = SUMMARY_F
    # The Feature-MLP column of the gap-fraction table is read from the literal key "exp16d"
    # inside tg.main(); capture exp21d's primary rows instead and hand them to the table writer.
    captured: dict = {}
    score = tg.score_method

    def score_and_capture(m, *a, **kw):
        rows, pairs = score(m, *a, **kw)
        if m.key == f"{MAIN}d":
            for r in rows:
                if r["woody_variant"] == "mean (primary)" and r["target"] == "HDHP":
                    captured[r["trap_group"]] = r["r2"]
        return rows, pairs

    factor_table = tg.tex_factor_table

    def factor_table_v2(summ, _fmlp):
        if set(captured) != set(tg.GROUPS):
            raise SystemExit(f"no {MAIN}d rows for the gap-fraction table: {captured}")
        return factor_table(summ, captured)

    tg.score_method, tg.tex_factor_table = score_and_capture, factor_table_v2
    sys.argv = ["make_table_trap_groups.py", "--out", str(TG_OUT)]
    return tg.main()


def _true_lai_above_cap(path: str) -> tuple[float, float, int]:
    """(label LAI above the LAI cap, total label LAI, top bin) of one footprint sample."""
    import numpy as np
    from dl_lidar_lai.models.column_cap import column_top_bin
    with np.load(path, allow_pickle=False) as d:
        prof = d["profile_partial_lai"].astype(float)
        tb = column_top_bin(d["points_xyz"], d["prediction_origin_world"], d["prediction_size_m"],
                            n_z=len(prof), dz=float(d["prediction_size_z_m"]), min_returns=CAP_MIN_RETURNS)
    return float(prof[tb + 1:].sum()), float(prof.sum()), int(tb)


CAP_MIN_RETURNS = 3          # model.column_cap.min_returns of every second-generation run
# label heights of verify.label_height in make_zshift_dataset.py (LABEL_HEIGHTS_M, label_height_table)
LABEL_HEIGHTS_M = (28, 30, 32, 34, 36, 38, 40, 42, 44)
ZS_KIND, ZS_DERIVED = "samples_zshift", ("samples_zshift_thinned", "samples_zshift_rotated")


def _canopy_top_bin(path: str) -> int:
    import numpy as np
    with np.load(path, allow_pickle=False) as d:
        return int(d["canopy_top_bin"])


def label_height_table(ctb_src, ctb_new, bin_h: int) -> dict:
    """Train footprints with leaf area at or above each of LABEL_HEIGHTS_M, as make_zshift_dataset.py's
    label_height_table: ``ctb_src`` the canopy-top bins of the train originals, ``ctb_new`` those of their
    shifted copies (the derived copies repeat their parent's label and are not counted); a footprint has leaf
    area at or above z when its canopy-top bin is >= z // bin_h."""
    import numpy as np
    src = np.asarray(ctb_src, int)
    both = np.concatenate([src, np.asarray(ctb_new, int)])
    out = {}
    for z in LABEL_HEIGHTS_M:
        k = z // bin_h
        out[f">={z}m"] = {"source": [int((src >= k).sum()), len(src)],
                          "with_zshift": [int((both >= k).sum()), len(both)]}
    return out


def zshift_membership(zref, parent) -> dict:
    """The z-shift entries of a z-shift subset's lists, by split and kind, checked against its spec: the
    shifted copies lie in the train and val lists only, one per original footprint of the spec's z-shift
    stands, and the stands they belong to are exactly those stands."""
    from collections import Counter
    from pathlib import PurePosixPath
    spec = SD.subset_json(zref)["spec"]
    files = SD.splits(zref)["files"]
    kinds = (ZS_KIND, *ZS_DERIVED)
    by = {k: {kd: [e for e in files[k] if PurePosixPath(e).parts[0] == kd] for kd in kinds} for k in files}
    if any(by["test"].values()):
        raise SystemExit(f"{SD.name(zref)}: z-shift entries in the test list")
    stands = spec["zshift"]["stands"]
    orig = Counter(PurePosixPath(e).parts[1] for k in ("train", "val") for e in SD.splits(parent)["files"][k]
                   if PurePosixPath(e).parts[0] == "samples")
    for k in ("train", "val"):
        got = sorted({PurePosixPath(e).parts[1] for e in by[k][ZS_KIND]})
        if got != stands[k]:
            raise SystemExit(f"{SD.name(zref)}: the {k} z-shift entries cover {len(got)} stands, the spec's "
                             f"zshift.stands.{k} {len(stands[k])}")
        n = Counter(PurePosixPath(e).parts[1] for e in by[k][ZS_KIND])
        bad = [s for s in stands[k] if n[s] != orig[s]]
        if bad:
            raise SystemExit(f"{SD.name(zref)}: {bad[0]} has {n[bad[0]]} shifted copies for {orig[bad[0]]} "
                             f"original footprints")
    return by


def cmd_zshiftcap(args) -> int:
    """The height shift of the training subset (its spec and its membership) and the share of the label LAI
    that the LAI cap would remove from the synthetic footprints -> OUT/zshift_cap/zshift_cap.json."""
    import json
    from concurrent.futures import ProcessPoolExecutor
    zref = SD.dataset(ZSHIFT_SUBSET)
    spec = SD.subset_json(zref)["spec"]
    zs = spec["zshift"]
    parent = SD.dataset(f"{zref.version}/{spec['extends']}")
    files = SD.splits(zref)["files"]
    by = zshift_membership(zref, parent)
    splits = SD.splits(parent)["stands"]
    idx = SD.subset_index(parent, columns=["stand_id", "path", "augmentation", "canopy_top_bin"])
    idx = idx[idx["augmentation"] == "none"]
    split_of = {s: k for k, v in splits.items() for s in v}
    paths = parent.resolve_all(idx["path"])
    shifted_train = zref.resolve_all(by["train"][ZS_KIND])
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        res = list(ex.map(_true_lai_above_cap, paths, chunksize=32))
        ctb_new = list(ex.map(_canopy_top_bin, shifted_train, chunksize=32))
    ctb_src = idx.loc[idx["stand_id"].isin(set(splits["train"])), "canopy_top_bin"].to_numpy()
    idx = idx.assign(split=idx["stand_id"].map(split_of), above=[r[0] for r in res],
                     total=[r[1] for r in res], top_bin=[r[2] for r in res])
    cap = {}
    for name, d in (("all", idx), ("train", idx[idx["split"] == "train"])):
        cap[name] = {"n_footprints": int(len(d)), "lai_total": float(d["total"].sum()),
                     "lai_above_cap": float(d["above"].sum()),
                     "share_above_cap": float(d["above"].sum() / d["total"].sum()),
                     "n_footprints_with_lai_above_cap": int((d["above"] > 0).sum()),
                     "n_footprints_without_top_bin": int((d["top_bin"] < 0).sum())}
    out = {"zshift_record": SD.rel(zref.subset_json),
           "min_height_m": zs["min_height_m"], "shift_sets_m": zs["shift_sets_m"],
           "tall_stands": {k: len(zs["stands"][k]) for k in ("train", "val")},
           "shifted_footprints": sum(len(by[k][ZS_KIND]) for k in ("train", "val")),
           "shifted_variants": sum(len(by[k][kd]) for k in ("train", "val") for kd in ZS_DERIVED),
           "samples_per_split": {k: len(files[k]) for k in ("train", "val", "test")},
           "label_height_train_footprints": label_height_table(ctb_src, ctb_new,
                                                               int(spec["pack"]["prediction_size_z_m"])),
           "cap_min_returns": CAP_MIN_RETURNS, "cap_premise": cap}
    d = OUT / "zshift_cap"
    d.mkdir(parents=True, exist_ok=True)
    (d / "zshift_cap.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("tall_stands", "shifted_footprints", "samples_per_split",
                                          "cap_premise")}, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    zc = sub.add_parser("zshiftcap")
    zc.add_argument("--workers", type=int, default=8)
    zc.set_defaults(fn=cmd_zshiftcap)
    add_out_root(zc)
    for name, fn in (("summary", cmd_summary), ("trapgroups", cmd_trapgroups)):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        add_out_root(p)
    args = ap.parse_args()
    set_out_root(args.out_root)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
