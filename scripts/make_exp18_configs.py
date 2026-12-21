#!/usr/bin/env python
"""Generate the exp18 / exp20 configs: the exp16 / exp17 models on the z-shift dataset,
with the LAI cap.

What exp18 tests
----------------
exp18 tests two changes to the vertical LAI profiles predicted on ECOSENSE at once:

  * z-shift training data: label-consistent z-shifted copies of the tallest train/val
    stands (the z-shift subset v1/foliage_max75_zshift; docs/DATA.md §3), so the
    synthetic labels reach ~40 m instead of ~32 m;
  * LAI cap: no LAI in any 2 m bin above the highest bin with >= 3 returns in the
    footprint column (``src/dl_lidar_lai/models/column_cap.py``), built into the models.

Each exp18 run is its exp16 sibling with only these changes, so a difference in the
results is attributable to them:

    output_root -> dataset               output_root dropped; dataset: {version, subset} of
                                         the z-shift subset (``layout.ref_from_cfg``;
                                         ``dataset.root`` only with ``--data-root``)
    model.column_cap (deep models)       absent -> {enabled: true, min_returns: 3}
    baselines.random_forest.column_cap   absent -> {enabled: true, min_returns: 3}
    splits.variant_subdirs               + samples_zshift{,_thinned,_rotated} (informational:
                                         the manifest lists them; training reads the zarr
                                         stores, the RF and the evaluation splits.json)
    mesh_root / scan_root                the current roots, from the generated exp14_17
                                         config of the same run (provenance only, never read)
    experiment.name, experiment.output_dir
                                         the new run name; --runs-dir (default runs)
    hardware.devices                     [--eval-gpu] (single-GPU path = evaluation;
                                         torchrun ranks ignore it)
    train.resume                         null
    _config_path                         dropped (the archived file's own location)

Every other key is copied verbatim from the source: the deep models from the archived
``runs/<exp16 run>/config_resolved.yaml`` (what the run was trained with), the
Random Forest from ``configs/generated/exp14_17/<exp16b>.yaml``. ``verify`` refuses to
write a config that changes any key outside this list. ``configs/*.yaml`` are never
modified.

    key     run name                                        source
    exp18   new_foliage_max75_zshift_exp18                  runs/new_foliage_max75_exp16
    exp18b  new_foliage_max75_zshift_exp18b_baselines       exp16b baselines config
    exp18d  new_foliage_max75_zshift_exp18d_feature_mlp     runs/new_foliage_max75_exp16d_feature_mlp

``--models`` adds pointnet (exp18a), kpconv (exp18c) and fusion_a/b/c (exp18e/f/g), each
from its exp16 sibling; ``--dataset all_stands`` builds the same from the exp14 runs on
the z-shift subset all_stands_zshift (family exp19, so its keys never collide with
exp18; those keys need registry entries in scripts/make_table_trap_groups.py before the
ECOSENSE drivers can run them).

exp20: exp18 without the return channels (``--returns off``)
-----------------------------------------------------------
exp17 is exp16 with the LiDAR return channels removed (configs/generated/exp14_17/:
data.features.use_number_of_returns, use_return_number and handcrafted_use_n_returns
false, so the descriptor is 34 wide and the Feature-MLP has model.in_dim 34; the
Random Forest baselines.random_forest.use_n_returns false). exp20 starts from the
exp17 runs instead of the exp16 ones and changes only the keys listed above, under
the same ``verify`` rule; the generator also checks that the return channels are off
in the source and in the result (and on for exp18):

    key     run name                                                source
    exp20   new_foliage_max75_zshift_exp20_noreturns                runs/new_foliage_max75_exp17_noreturns
    exp20b  new_foliage_max75_zshift_exp20b_baselines_noreturns     exp17b baselines config
    exp20d  new_foliage_max75_zshift_exp20d_feature_mlp_noreturns   runs/new_foliage_max75_exp17d_feature_mlp_noreturns

Each exp20 model has two comparisons: its exp17 sibling (same features, original
data: the effect of the z-shift + cap without the returns) and its exp18 peer (same
data and cap, with the returns: the effect of the return channels). Only the three
architectures of exp17 have a source; all_stands has none.

exp21 / exp23 / exp22: the same on the v2 datasets (``--series v2``)
---------------------------------------------------------------------
The v2 datasets are the v1 datasets rebuilt from the pulse10 re-scans (the Zenmuse L2
dead zone), and their z-shift subsets use the 45 m shift sets (scripts/build_v2_datasets.sh).
exp21 / exp23 / exp22 take the same sources as exp18 / exp20 / exp19 and change the same
keys, plus four that make every config name the stands and scans it is trained on:

    include_stands, dataset_definition   from the specs (configs/datasets/v2.yaml and
                                         configs/datasets/v2/<subset>.yaml): the stand list,
                                         its rule, the scan setting, the split assignment,
                                         the subset spec file and its sha256, its list facts
    mesh_root / scan_root                the version's upstream roots (provenance only)

    key     run name                                                source
    exp21   v2_foliage_max75_zshift_exp21                           runs/new_foliage_max75_exp16
    exp21b  v2_foliage_max75_zshift_exp21b_baselines                exp16b baselines config
    exp21d  v2_foliage_max75_zshift_exp21d_feature_mlp              runs/new_foliage_max75_exp16d_feature_mlp
    exp23*  v2_foliage_max75_zshift_exp23*_noreturns   (--returns off; from the exp17 runs)
    exp22*  v2_allstands_zshift_exp22*                 (--dataset all_stands; from the exp14 runs)

When the z-shift subset is built, the generator also checks that its splits.json holds the
spec's stand assignment.

Datasets and run names
----------------------
Series v1 trains on v1/foliage_max75_zshift (exp18, exp20), series v2 on
v2/foliage_max75_zshift (exp21, exp23) and v2/all_stands_zshift (exp22). The archived
source runs name their data by ``output_root`` in their config_resolved.yaml, which the
layout resolver maps to the v1 subsets (docs/DATA.md §8).

The run-name prefixes of the families' own subsets are fixed (v2_foliage_max75_zshift_,
v2_allstands_zshift_, new_foliage_max75_zshift_), and so are the config file names
(= run names). ``--subset`` trains a family on another z-shift subset of the version; its
runs are named ``<version>_<subset>_<key><suffix>`` (e.g.
v2_all_stands_zshift_v3_exp22d_feature_mlp), so they never collide with an existing run.

Outputs: ``<out-dir>/<name>.yaml`` (default configs/generated/<family>/: exp18, or
exp20 with ``--returns off``; exp21 / exp23 / exp22 with ``--series v2``), one per run.

Usage
-----
    python scripts/make_exp18_configs.py --list            # plan + diff vs source, writes nothing
    python scripts/make_exp18_configs.py                   # write configs/generated/exp18/
    python scripts/make_exp18_configs.py --returns off     # write configs/generated/exp20/
    python scripts/make_exp18_configs.py --models pointnetpp rf feature_mlp kpconv
    python scripts/make_exp18_configs.py --series v2       # write configs/generated/exp21/
    # smoke (scripts/train_exp21.sh --smoke): prefixed names, 1 epoch, 10 trees, scratch roots
    python scripts/make_exp18_configs.py --series v2 --name-prefix smoke_ --epochs 1 --rf-trees 10 \\
        --data-root /tmp/.../data --runs-dir /tmp/.../runs --out-dir /tmp/.../cfg
"""
from __future__ import annotations

import argparse
import copy
import functools
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

from dl_lidar_lai.data import layout as L
from dl_lidar_lai.data import specs as S

REPO = Path(__file__).resolve().parents[1]
GEN = REPO / "configs" / "generated"
EVAL_GPU = 2
CAP = {"enabled": True, "min_returns": 3}
VARIANT_SUBDIRS = ["samples", "samples_thinned", "samples_rotated",
                   "samples_zshift", "samples_zshift_thinned", "samples_zshift_rotated"]
_INCLUDE_KEYS = ("data_config", "preprocess_config", "samples_config", "base_config",
                 "_config_path")

# arch -> (key letter, run-name suffix, kind, label)
ARCHS: dict[str, tuple[str, str, str, str]] = {
    "pointnetpp":  ("", "", "train", "PointNet++"),
    "pointnet":    ("a", "_pointnetsimple", "train", "PointNet"),
    "rf":          ("b", "_baselines", "rf", "Random Forest"),
    "kpconv":      ("c", "_kpconv", "train", "KPConv"),
    "feature_mlp": ("d", "_feature_mlp", "train", "Feature-MLP"),
    "fusion_a":    ("e", "_pointnetpp_feature_mlp", "train", "Fusion-A"),
    "fusion_b":    ("f", "_pointnetpp_feature_mlp_optimized_fusion", "train", "Fusion-B"),
    "fusion_c":    ("g", "_pointnetpp_feature_mlp_optimized_fusion_2", "train", "Fusion-C"),
}
DEFAULT_ARCHS = ("pointnetpp", "rf", "feature_mlp")

# dataset -> source data (legacy root name, display only), the z-shift subset of v1 the runs
# train on, run-name prefix, key family, sources.
# A source is the archived run (deep model) or the generated baselines config (RF).
# "noreturns" (--returns off): the family and sources without the return channels.
_F16 = "new_foliage_max75_exp16"
_F17 = "new_foliage_max75_exp17"
_A14 = "new_allstands_exp14"
DATASETS: dict[str, dict] = {
    "foliage_max75": {
        "source_data": "new_foliage_max75", "zshift_subset": "foliage_max75_zshift",
        "prefix": "new_foliage_max75_zshift", "family": "exp18",
        "sources": {
            "pointnetpp": f"runs/{_F16}",
            "pointnet": f"runs/{_F16}a_pointnetsimple",
            "rf": f"configs/generated/exp14_17/{_F16}b_baselines.yaml",
            "kpconv": f"runs/{_F16}c_kpconv",
            "feature_mlp": f"runs/{_F16}d_feature_mlp",
            "fusion_a": f"runs/{_F16}e_pointnetpp_feature_mlp",
            "fusion_b": f"runs/{_F16}f_pointnetpp_feature_mlp_optimized_fusion",
            "fusion_c": f"runs/{_F16}g_pointnetpp_feature_mlp_optimized_fusion_2",
        },
        "noreturns": {
            "family": "exp20",
            "sources": {
                "pointnetpp": f"runs/{_F17}_noreturns",
                "rf": f"configs/generated/exp14_17/{_F17}b_baselines_noreturns.yaml",
                "feature_mlp": f"runs/{_F17}d_feature_mlp_noreturns",
            },
        },
    },
    "all_stands": {
        "source_data": "new_all_stands", "zshift_subset": "all_stands_zshift",
        "prefix": "new_allstands_zshift", "family": "exp19",
        "sources": {
            "pointnetpp": f"runs/{_A14}_pointnet2_return_number_number_of_returns",
            "rf": f"configs/generated/exp14_17/{_A14}b_baselines.yaml",
            "feature_mlp": f"runs/{_A14}d_feature_mlp",
        },
    },
}

# --series v2: the v2 z-shift subsets (pulse10 re-scans, 45 m shift sets) with the same
# sources; dataset -> z-shift subset of v2, run-name prefix, key families. Stands, roots and
# split assignment come from the specs (configs/datasets/v2*, see the docstring; the frozen
# configs/generated/v2/<dataset>.yaml hold the same). No exp17-like sources exist for all_stands.
SERIES = ("v1", "v2")
SERIES_VERSION = {"v1": "v1", "v2": "v2"}       # series -> dataset version
V2: dict[str, dict] = {
    "foliage_max75": {"zshift_subset": "foliage_max75_zshift", "prefix": "v2_foliage_max75_zshift",
                      "family": "exp21", "noreturns_family": "exp23"},
    "all_stands": {"zshift_subset": "all_stands_zshift", "prefix": "v2_allstands_zshift",
                   "family": "exp22"},
}

# Keys a generated config may change relative to its source (dotted paths). ``dataset``
# replaces ``output_root``, which is dropped.
ALLOWED_TRAIN = {"_config_path", "mesh_root", "scan_root", "output_root", "dataset", "experiment.name",
                 "experiment.output_dir", "hardware.devices", "train.resume",
                 "model.column_cap", "splits.variant_subdirs"}
ALLOWED_RF = {"output_root", "dataset", "experiment.name", "experiment.output_dir",
              "baselines.random_forest.column_cap", "splits.variant_subdirs"}
# ... and with --series v2 also these (the v2 dataset definition and its roots)
ALLOWED_V2 = {"include_stands", "dataset_definition", "mesh_root", "scan_root"}
SMOKE_ONLY = {"train.epochs", "baselines.random_forest.n_estimators"}
# Descriptor width without frac_nreturns_gt1 (n_z + 9 for n_z = 25), as in the exp17 configs.
NO_RETURNS_DESCRIPTOR_DIM = 34
NO_RETURNS_SUFFIX = "_noreturns"     # run-name suffix of the --returns off family


@dataclass(frozen=True)
class Entry:
    key: str            # registry / results key, e.g. exp18d
    name: str           # run name (experiment.name, file name)
    arch: str
    kind: str           # train | rf
    label: str
    source: str         # repo-relative: runs/<run> (deep) or a baselines config (RF)
    dataset: str
    returns: bool = True    # False: the return channels are off (exp20, from exp17)
    series: str = "v1"      # v2: the pulse10 re-scan datasets (exp21, exp22, exp23)


def family_of(dataset: str, returns: bool = True, series: str = "v1") -> str:
    """Key family of a dataset, return-channel variant and series (exp18, exp19, exp20;
    v2: exp21, exp22, exp23)."""
    ds = DATASETS[dataset]
    if not returns and "noreturns" not in ds:
        raise SystemExit(f"--returns off: no {dataset} source runs without the return "
                         f"channels (only foliage_max75 has them: the exp17 runs)")
    if series == "v2":
        return V2[dataset]["family"] if returns else V2[dataset]["noreturns_family"]
    return ds["family"] if returns else ds["noreturns"]["family"]


def zshift_subset_of(dataset: str, series: str = "v1") -> str:
    """The z-shift subset a family trains on by default (its existing runs' data)."""
    return V2[dataset]["zshift_subset"] if series == "v2" else DATASETS[dataset]["zshift_subset"]


def run_prefix(dataset: str, series: str = "v1", subset: str | None = None) -> str:
    """Run-name prefix: the existing prefix for the family's own subset (never changed), else
    ``<version>_<subset>`` (a new subset gets new run names)."""
    if subset is None or subset == zshift_subset_of(dataset, series):
        return V2[dataset]["prefix"] if series == "v2" else DATASETS[dataset]["prefix"]
    return f"{SERIES_VERSION[series]}_{L._check_name(subset, 'subset')}"


def plan(dataset: str, archs: list[str], name_prefix: str = "",
         returns: bool = True, series: str = "v1", subset: str | None = None) -> list[Entry]:
    ds = DATASETS[dataset]
    family = family_of(dataset, returns, series)
    prefix = run_prefix(dataset, series, subset)
    sources = ds["sources"] if returns else ds["noreturns"]["sources"]
    out = []
    for arch in archs:
        if arch not in sources:
            raise SystemExit(f"--models {arch}: no {dataset} source run"
                             f"{'' if returns else ' without the return channels'} (known: "
                             f"{', '.join(sources)})")
        letter, suffix, kind, label = ARCHS[arch]
        key = f"{family}{letter}"
        if not returns:
            suffix, label = suffix + NO_RETURNS_SUFFIX, f"{label} (no returns)"
        out.append(Entry(key, f"{name_prefix}{prefix}_{key}{suffix}", arch, kind, label,
                         sources[arch], dataset, returns, series))
    return out


@functools.lru_cache(maxsize=None)
def subset_definition(version: str, subset: str) -> dict:
    """What a config says about its data, from the specs (configs/datasets/): the effective
    subset spec (``extends`` resolved), its spec file and sha256, the version's upstream roots.
    A training subset of these families is a z-shift subset (``extends`` + ``zshift``)."""
    try:
        sub = S.load_subset(version, subset)
        ver = S.load_version(version)
    except S.SpecError as exc:
        raise SystemExit(f"dataset {version}/{subset}: {exc}") from None
    if "zshift" not in sub:
        raise SystemExit(f"dataset {version}/{subset}: not a z-shift subset (no 'extends' + 'zshift'); "
                         f"the exp18-exp23 families train on z-shift data")
    path = S.subset_spec_path(version, subset)
    a = sub["assignment"]
    up = ver["contract"]["upstream"]
    return {"spec": sub, "spec_path": path, "spec_sha256": S.file_sha256(path),
            "mesh_root": str(up["mesh_root"]), "scan_root": str(up["scan_root"]),
            "scan_setting": dict(up["scan_setting"]),
            "include_stands": sorted(s for k in L.SPLITS for s in a[k])}


@functools.lru_cache(maxsize=None)
def _built_stands(splits_file: str) -> dict | None:
    p = Path(splits_file)
    if not p.is_file():
        return None
    return {k: sorted(v) for k, v in (json.loads(p.read_text()).get("stands") or {}).items()}


def subset_split_problem(ref: L.DatasetRef, assignment: dict) -> str | None:
    """Why the built subset's splits.json does not hold the spec's stand assignment; None if
    it does or the subset is not built (in this data root) yet."""
    have = _built_stands(os.fspath(ref.splits_file))
    if have is None:
        return None
    want = {k: sorted(assignment[k]) for k in L.SPLITS}
    return None if have == want else \
        f"{ref.splits_file} holds another stand assignment than {_spec_disp(S.subset_spec_path(ref.version, ref.subset))}"


def dataset_ref(series: str, subset: str, data_root: str | None) -> L.DatasetRef:
    version = SERIES_VERSION[series]
    return L.DatasetRef(version, subset, Path(data_root) if data_root else L.data_root())


def ref_from_zshift_root(path: str) -> L.DatasetRef:
    """--zshift-root: a legacy z-shift root name (read-only name map) or a subset folder
    <root>/<version>/subsets/<subset>."""
    p = os.path.abspath(path)
    if L.is_legacy_path(p):
        ref = L.legacy_ref(p)
    else:
        ref = L.ref_for_file(os.path.join(p, L.SUBSET_JSON))
    if ref is None or ref.subset is None:
        raise SystemExit(f"--zshift-root {path}: neither a legacy z-shift root nor a subset folder "
                         f"<data root>/<version>/subsets/<subset>; use --subset (and --data-root)")
    return ref


def _spec_disp(path: Path) -> str:
    """A spec file as configs/datasets/<...> (the specs' own repo), else absolute."""
    try:
        return "configs/datasets/" + Path(path).relative_to(S.SPECS_ROOT).as_posix()
    except ValueError:
        return str(path)


def _disp(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(REPO))
    except ValueError:
        return str(path)


def _source_cfg(e: Entry) -> tuple[dict, Path]:
    p = REPO / e.source / "config_resolved.yaml" if e.kind == "train" else REPO / e.source
    if not p.is_file():
        raise SystemExit(f"{e.key}: missing source config {p}")
    return yaml.safe_load(p.read_text()), p


def _current_roots(e: Entry, src: dict) -> tuple[str, str]:
    """mesh_root / scan_root at their current location (provenance only).

    The archived config_resolved.yaml names an earlier location of the roots; the
    generated exp14_17 config of the same run carries the current one.
    """
    gen = GEN / "exp14_17" / f"{Path(e.source).name}.yaml"
    if e.kind == "train" and gen.is_file():
        g = yaml.safe_load(gen.read_text())
        return str(g["mesh_root"]), str(g["scan_root"])
    return str(src["mesh_root"]), str(src["scan_root"])


def dataset_block(ref: L.DatasetRef, explicit_root: bool) -> dict:
    """The config's ``dataset`` block (layout.ref_from_cfg); ``root`` only when given."""
    ds = {"version": ref.version, "subset": ref.subset}
    if explicit_root:
        ds["root"] = os.fspath(ref.root)
    return ds


def _put_dataset(cfg: dict, block: dict) -> dict:
    """``dataset`` in place of ``output_root`` (same position in the file), which is dropped."""
    if "output_root" not in cfg:
        return {**cfg, "dataset": block}
    return {("dataset" if k == "output_root" else k): (block if k == "output_root" else v)
            for k, v in cfg.items()}


def build(e: Entry, *, ref: L.DatasetRef, explicit_root: bool, runs_dir: str, eval_gpu: int,
          epochs: int | None = None, rf_trees: int | None = None) -> tuple[dict, dict, Path]:
    """(generated config, source config, source path) of one plan entry."""
    src, src_path = _source_cfg(e)
    cfg = copy.deepcopy(src)
    for k in _INCLUDE_KEYS:
        cfg.pop(k, None)
    cfg = _put_dataset(cfg, dataset_block(ref, explicit_root))
    cfg["experiment"] = dict(cfg.get("experiment") or {})
    cfg["experiment"]["name"] = e.name
    cfg["experiment"]["output_dir"] = runs_dir
    splits = dict(cfg.get("splits") or {})
    splits["variant_subdirs"] = list(VARIANT_SUBDIRS)
    cfg["splits"] = splits
    if e.kind == "train":
        cfg["mesh_root"], cfg["scan_root"] = _current_roots(e, src)
        hw = dict(cfg.get("hardware") or {})
        hw["devices"] = [int(eval_gpu)]
        cfg["hardware"] = hw
        tr = dict(cfg.get("train") or {})
        tr["resume"] = None
        if epochs is not None:                          # smoke only
            tr["epochs"] = int(epochs)
        cfg["train"] = tr
        model = dict(cfg.get("model") or {})
        model["column_cap"] = dict(CAP)
        cfg["model"] = model
    else:
        bl = copy.deepcopy(cfg.get("baselines") or {})
        rf = dict(bl.get("random_forest") or {})
        rf["column_cap"] = dict(CAP)
        if rf_trees is not None:                        # smoke only
            rf["n_estimators"] = int(rf_trees)
        bl["random_forest"] = rf
        cfg["baselines"] = bl
    if e.series == "v2":
        dfn = subset_definition(ref.version, ref.subset)
        sub = dfn["spec"]
        cfg["mesh_root"], cfg["scan_root"] = dfn["mesh_root"], dfn["scan_root"]
        cfg["include_stands"] = list(dfn["include_stands"])
        cfg["dataset_definition"] = {          # provenance (nothing reads it back)
            "name": f"{ref.version}/{ref.subset}",
            "version": ref.version,
            "subset": ref.subset,
            "extends": sub.get("extends"),
            "label": sub["label"],
            "rule": sub["rule"],
            "n_stands": len(dfn["include_stands"]),
            "scan_setting": dfn["scan_setting"],
            "splits": {k: list(sub["assignment"][k]) for k in L.SPLITS},
            "version_spec": _spec_disp(S.version_spec_path(ref.version)),
            "subset_spec": _spec_disp(dfn["spec_path"]),
            "subset_spec_sha256": dfn["spec_sha256"],
            "subset_lifecycle": sub["lifecycle"],
            "lists": copy.deepcopy(sub.get("lists")),
        }
    return cfg, src, src_path


def _flat(d, prefix: str = "") -> dict:
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            p = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict) and v:
                out.update(_flat(v, p))
            else:
                out[p] = v
    return out


def diff(src: dict, new: dict) -> list[tuple[str, str, object, object]]:
    """[(op, key, old, new)] with op '~' changed, '+' added, '-' removed (dotted keys)."""
    a, b = _flat(src), _flat(new)
    rows = []
    for k in sorted(set(a) | set(b)):
        if k not in b:
            rows.append(("-", k, a[k], None))
        elif k not in a:
            rows.append(("+", k, None, b[k]))
        elif a[k] != b[k]:
            rows.append(("~", k, a[k], b[k]))
    return rows


def _covered(key: str, allowed: set[str]) -> bool:
    return any(key == a or key.startswith(a + ".") for a in allowed)


def return_channel_problems(e: Entry, cfg: dict) -> list[str]:
    """Why ``cfg`` does not have the return channels of ``e`` (on: exp18/exp19, off: exp20).

    Off is the exp17 removal of the return channels: both per-point channels
    and the descriptor's frac_nreturns_gt1 off (absent = the code default: per-point
    channels off, descriptor element on), the Feature-MLP's model.in_dim and a fusion
    model's model.handcrafted_dim 34, a point encoder's model.in_channels 3 (xyz); the
    Random Forest baselines.random_forest.use_n_returns false (absent = on). On: the
    descriptor element (and the forest's n_returns feature) not switched off.
    """
    bad = []
    if e.kind == "rf":
        rf = (cfg.get("baselines") or {}).get("random_forest") or {}
        if bool(rf.get("use_n_returns", True)) != e.returns:
            bad.append(f"baselines.random_forest.use_n_returns={rf.get('use_n_returns')}")
        return bad
    feats = (cfg.get("data") or {}).get("features") or {}
    model = cfg.get("model") or {}
    if e.returns:
        if feats.get("handcrafted_use_n_returns", True) is False:
            bad.append("data.features.handcrafted_use_n_returns=false")
        return bad
    for k in ("use_number_of_returns", "use_return_number"):
        if bool(feats.get(k, False)):
            bad.append(f"data.features.{k}={feats.get(k)}")
    if feats.get("handcrafted_use_n_returns", True) is not False:
        bad.append(f"data.features.handcrafted_use_n_returns={feats.get('handcrafted_use_n_returns')}")
    if str(model.get("name", "")) == "feature_mlp" and \
            int(model.get("in_dim") or 0) != NO_RETURNS_DESCRIPTOR_DIM:
        bad.append(f"model.in_dim={model.get('in_dim')} (want {NO_RETURNS_DESCRIPTOR_DIM})")
    if bool(model.get("fuse_handcrafted", False)) and \
            int(model.get("handcrafted_dim") or 0) != NO_RETURNS_DESCRIPTOR_DIM:
        bad.append(f"model.handcrafted_dim={model.get('handcrafted_dim')} "
                   f"(want {NO_RETURNS_DESCRIPTOR_DIM})")
    if "in_channels" in model and int(model["in_channels"]) != 3 * int(bool(feats.get("use_xyz", True))):
        bad.append(f"model.in_channels={model['in_channels']} (want xyz only)")
    return bad


def verify(e: Entry, cfg: dict, src: dict, *, smoke: bool) -> list[tuple]:
    """Refuse a config that changes anything but the listed keys; return the diff."""
    allowed = (ALLOWED_TRAIN if e.kind == "train" else ALLOWED_RF) | (SMOKE_ONLY if smoke else set())
    if "output_root" in cfg or not L.is_layout_cfg(cfg) or cfg["dataset"].get("subset") is None:
        raise SystemExit(f"{e.key}: the config must name its data as dataset: {{version, subset}} "
                         f"and no output_root")
    ref = L.ref_from_cfg(cfg)
    dfn = subset_definition(ref.version, ref.subset)       # the spec exists and is a z-shift subset
    if e.series == "v2":
        allowed |= ALLOWED_V2
        if cfg.get("include_stands") != dfn["include_stands"] or \
                (cfg.get("mesh_root"), cfg.get("scan_root")) != (dfn["mesh_root"], dfn["scan_root"]):
            raise SystemExit(f"{e.key}: stands or roots differ from {_spec_disp(dfn['spec_path'])}")
        problem = subset_split_problem(ref, dfn["spec"]["assignment"])
        if problem:
            raise SystemExit(f"{e.key}: {problem}")
    d = diff(src, cfg)
    bad = [r for r in d if not _covered(r[1], allowed)]
    if bad:
        raise SystemExit(f"{e.key}: unexpected change(s) vs the source: "
                         + "; ".join(f"{op}{k}" for op, k, _, _ in bad))
    for what, c in (("source", src), ("config", cfg)):
        rc = return_channel_problems(e, c)
        if rc:
            raise SystemExit(f"{e.key}: the {what} does not have the return channels "
                             f"{'on' if e.returns else 'off'}: {'; '.join(rc)}")
    cap = (cfg.get("model") or {}).get("column_cap") if e.kind == "train" else \
        ((cfg.get("baselines") or {}).get("random_forest") or {}).get("column_cap")
    if cap != CAP:
        raise SystemExit(f"{e.key}: column_cap {cap} != {CAP}")
    from dl_lidar_lai.models.column_cap import column_cap_from_cfg   # same parser as the runs
    if not column_cap_from_cfg(cap).enabled:
        raise SystemExit(f"{e.key}: the LAI cap does not parse as enabled")
    if e.kind == "train":
        otf = (cfg.get("data") or {}).get("on_the_fly") or {}
        if otf.get("random_yaw") or (otf.get("random_thinning") or {}).get("enabled") \
                or (otf.get("random_jitter") or {}).get("enabled"):
            raise SystemExit(f"{e.key}: an on-the-fly augmentation is on (exp16 had none)")
    return d


def _short(v) -> str:
    s = json.dumps(v, default=str) if not isinstance(v, str) else v
    return s if len(s) <= 90 else s[:87] + "..."


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=sorted(DATASETS), default="foliage_max75")
    ap.add_argument("--models", nargs="+", choices=sorted(ARCHS), default=list(DEFAULT_ARCHS),
                    help="architectures (default: %(default)s)")
    ap.add_argument("--returns", choices=["on", "off"], default="on",
                    help="on (default): the exp16 sources (exp18); off: the exp17 sources "
                         "without the LiDAR return channels (exp20; foliage_max75 only)")
    ap.add_argument("--series", choices=SERIES, default="v1",
                    help="v1 (default): the original scans (exp18 / exp19 / exp20); v2: the "
                         "pulse10 re-scan datasets with the 45 m z-shift (exp21 / exp22 / exp23)")
    ap.add_argument("--out-dir", default=None,
                    help="default: configs/generated/<family> (exp18 for foliage_max75, "
                         "exp20 with --returns off; v2: exp21, exp23, exp22)")
    ap.add_argument("--subset", default=None,
                    help="the z-shift subset of the series' version the runs train on (default: "
                         "v1 foliage_max75_zshift; v2 foliage_max75_zshift, all_stands: "
                         "all_stands_zshift). Another subset gets new run names "
                         "<version>_<subset>_<key>... (the existing names never change)")
    ap.add_argument("--data-root", default=None,
                    help="data root written to dataset.root (default: none, i.e. "
                         "$DL_LIDAR_LAI_DATA_ROOT or REPO/data when the run starts; smoke: its "
                         "scratch root)")
    ap.add_argument("--zshift-root", default=None,
                    help="deprecated: a legacy z-shift root (data/v2_foliage_max75_zshift, read "
                         "through the legacy name map) or a subset folder <root>/<version>/"
                         "subsets/<subset>; sets --subset (and --data-root for a subset folder)")
    ap.add_argument("--runs-dir", default="runs",
                    help="experiment.output_dir (default: runs; the smoke uses a scratch dir)")
    ap.add_argument("--eval-gpu", type=int, default=EVAL_GPU,
                    help="physical GPU written to hardware.devices (default %(default)s)")
    ap.add_argument("--list", action="store_true",
                    help="print the plan and each config's diff vs its source; write nothing")
    ap.add_argument("--keys", action="store_true",
                    help="print '<key> <kind> <name> <source>' per entry (for the driver; "
                         "source = the repo-relative exp16 (exp20: exp17) run or baselines "
                         "config); write nothing")
    # --- smoke overrides --------------------------------------------------------
    ap.add_argument("--name-prefix", default="",
                    help="prefix of every run and file name (smoke: smoke_)")
    ap.add_argument("--epochs", type=int, default=None, help="override train.epochs (smoke)")
    ap.add_argument("--rf-trees", type=int, default=None,
                    help="override baselines.random_forest.n_estimators (smoke)")
    args = ap.parse_args()

    ds = DATASETS[args.dataset]
    returns = args.returns == "on"
    if args.zshift_root:
        if args.subset or args.data_root:
            raise SystemExit("--zshift-root is a deprecated alias of --subset / --data-root; give one")
        zref = ref_from_zshift_root(args.zshift_root)
        if zref.version != SERIES_VERSION[args.series]:
            raise SystemExit(f"--zshift-root {args.zshift_root}: data of {zref.version}, "
                             f"series {args.series} trains on {SERIES_VERSION[args.series]}")
        args.subset = zref.subset
        if not L.is_legacy_path(os.path.abspath(args.zshift_root)):
            args.data_root = os.fspath(zref.root)
    subset = args.subset or zshift_subset_of(args.dataset, args.series)
    entries = plan(args.dataset, list(dict.fromkeys(args.models)), args.name_prefix, returns,
                   args.series, subset)
    ref = dataset_ref(args.series, subset, args.data_root)
    out_dir = Path(args.out_dir).resolve() if args.out_dir else \
        GEN / family_of(args.dataset, returns, args.series)
    smoke = any(v is not None for v in (args.epochs, args.rf_trees)) or bool(args.name_prefix)

    if args.keys:
        for e in entries:
            print(e.key, e.kind, e.name, e.source)
        return 0

    built = []
    for e in entries:
        cfg, src, src_path = build(e, ref=ref, explicit_root=bool(args.data_root),
                                   runs_dir=args.runs_dir, eval_gpu=args.eval_gpu,
                                   epochs=args.epochs, rf_trees=args.rf_trees)
        built.append((e, cfg, verify(e, cfg, src, smoke=smoke), src_path))

    if args.list:
        built_note = "" if ref.splits_file.is_file() else \
            f"  (NOT BUILT YET under {ref.root}: dl-lidar-lai-subset build --version {ref.version} " \
            f"--subset {ref.subset} --pack)"
        if args.series == "v2":
            dfn = subset_definition(ref.version, ref.subset)
            sp = dfn["spec"]["assignment"]
            print(f"dataset {args.dataset} (series v2, pulse10 re-scans): {ref.version}/"
                  f"{dfn['spec']['extends']} -> {ref.version}/{ref.subset} ({ref.subset_dir}){built_note}")
            print(f"stands: {len(dfn['include_stands'])} (train/val/test {len(sp['train'])}/"
                  f"{len(sp['val'])}/{len(sp['test'])}) from {_spec_disp(dfn['spec_path'])}")
        else:
            print(f"dataset {args.dataset}: data/{ds['source_data']} -> {ref.version}/{ref.subset} "
                  f"({ref.subset_dir}){built_note}")
        if not returns:
            print(f"return channels: off ({family_of(args.dataset, False, args.series)} = "
                  f"{family_of(args.dataset, True, args.series)} without "
                  f"them; sources: the exp17 runs, checked to have them off)")
        print(f"configs -> {_disp(out_dir)}/<name>.yaml\n")
        for e, cfg, d, src_path in built:
            print(f"{e.kind:5s} {e.key:7s} {e.name}")
            print(f"      {e.label}; source {_disp(src_path)}")
            for op, k, old, new in d:
                if op == "~":
                    print(f"      ~ {k}: {_short(old)}  ->  {_short(new)}")
                elif op == "+":
                    print(f"      + {k}: {_short(new)}")
                else:
                    print(f"      - {k}: {_short(old)}")
            print()
        n_train = sum(e.kind == "train" for e, *_ in built)
        print(f"{len(built)} configs ({n_train} deep, {len(built) - n_train} RF); every other "
              f"key equals the source (verified)")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    for e, cfg, d, src_path in built:
        path = out_dir / f"{e.name}.yaml"
        with path.open("w", encoding="utf-8") as f:
            f.write(f"# {e.key}: {e.label} on dataset {ref.version}/{ref.subset} with the LAI cap.\n"
                    f"# Generated by scripts/make_exp18_configs.py from {_disp(src_path)};\n"
                    f"# changed keys: {', '.join(k for _, k, _, _ in d)}.\n")
            if e.series == "v2":
                f.write(f"# v2 (pulse10 re-scans): {len(cfg['include_stands'])} stands, "
                        f"definition {cfg['dataset_definition']['subset_spec']}.\n")
            yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False)
        print(f"wrote {_disp(path)}  ({e.kind}, {e.key}, {len(d)} keys changed vs "
              f"{_disp(src_path)})")
    print(f"\n{len(built)} configs in {_disp(out_dir)} (all verified)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
