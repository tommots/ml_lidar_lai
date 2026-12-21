"""Model registry of the viewer: labels, groups, tiers, series, colors and run paths.

Keys and run directories follow the paper's method registry (``scripts/make_table_trap_groups.py``
``METHODS``; the labels of the paper's models: ``scripts/make_paper_v2.py`` ``LABEL``). Groups are
the paper's representation-defined model groups (Beer-Lambert physics / hand-crafted features /
raw-point encoders / fusion; ``plot_paper_figures.py`` ``GROUP_COLORS`` gives the group
colors). Per-model colors stay inside their group's hue and are the colors of the paper's figures
(``plot_ecosense_timeseries.py`` ``METHODS``, which the wrappers of ``make_paper_v2.py`` keep per
role).

Series (``SERIES``, in display order) are model versions trained and scored together; the web UI
shows the models of one series at a time and offers a switch when the catalog lists two or more.
The registry holds one series, ``exp21_23``, the paper's models (the default): exp21* (main text
and appendix), exp23* (no return channels) and exp22* (all stands), trained on the v2 datasets
(the 10 ns pulse scans, a z-shift to 44–46 m, the LAI cap; ``scripts/train_exp21.sh``) and named
without experiment ids ("The paper's models"). Series and tier are independent. The gap fraction
belongs to every series. A model's ``counterpart`` names the model of the same role in another
series, through which the web UI maps a selection between series; with one series it is null.

Tiers are the model's role in the paper: 1 the main-text model set, 2 architectures reported only
in the appendix, 3 side experiments (no return channels, all stands; reported in Results /
Discussion and the appendix). The web UI shows tiers > 2 behind "Show side experiments" when the
series has a tier 1-2 model in the item. The tiers carry no badge (empty ``TIERS`` labels; the
paper has no tiers).

Every source lists the models without an availability check: a missing evaluation, cylinder value
or calibration row is a loud error at prepare. Only the ECOSENSE profiles' done.json decides
silently whether a model is listed there (``sources/ecosense.py`` ``ecosense_models``).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ml_lidar_lai.data.layout import DatasetRef

from .config import RUNS, SYNTHETIC_DATA

GROUPS = {
    # key: (label, color of the paper's group bars); labels: the paper's Group column (tab:methods)
    "gap-fraction baseline": ("Parametric baseline", "#dd7e6b"),
    "raw-point encoder": ("Raw-point encoders", "#9fc5e8"),
    "hand-crafted features": ("Hand-crafted features", "#b6d7a8"),
    "fusion": ("Fusion", "#d9c2f0"),
}
# tier badges: none (empty labels; the paper has no tiers)
TIERS = {1: "", 2: "", 3: ""}


def _dataset(version: str, subset: str) -> DatasetRef:
    """A synthetic dataset of the data layout (``ml_lidar_lai.data.layout``):
    ``data/<version>/`` (the base folders filtered_pc, voxels_1m, samples, ...) and its subset
    ``data/<version>/subsets/<subset>/`` (splits.json, ...), under ``config.SYNTHETIC_DATA``."""
    return DatasetRef(version, subset, SYNTHETIC_DATA)


DATASETS = {
    # key: (dataset: version + subset, display name). The keys are the training-dataset keys of
    # the models, the web UI and the public slugs (preview.py), so they never change; the names
    # are the paper's (appendix: training set, full stand set). Both sets are scanned with a
    # 10 ns pulse (data version v2)
    "v2_foliage_max75": (_dataset("v2", "foliage_max75"), "training set (51 stands, foliation ≤ 75 %)"),
    "v2_all_stands": (_dataset("v2", "all_stands"),
                      "full stand set (73 stands, including the fully foliated ones)"),
}
# Layer-note sentences in the paper's words (appendix: Height shift and LAI cap, Return-channel
# ablation), shared by the ECOSENSE and synthetic sources
LAI_CAP_NOTE = ("LAI cap: no LAI above the highest height bin of the prediction column with at least "
                "three returns.")
NO_RETURNS_NOTE = ("Without any return information: neither the per-point return channels nor the "
                   "multi-return fraction.")
# methods: "The Random Forest consists of two separate models, one for the total LAI and one for
# the vertical profile"; the viewer rescales the profile as the view-cone evaluation does
RF_NOTE = ("The Random Forest consists of two models, one for the total LAI and one for the "
           "profile; the profile is rescaled to the total LAI of each prediction column (all zeros "
           "where it sums to 0).")
SUM_NOTE = "The total LAI of a prediction column is the sum of its profile."
# the z-shift training data of the models of a z-shift series (exp21_23), by their
# training-dataset key: the z-shift subset that extends the key's subset (same version, same test
# split; sources name its subset folder as the layers' training data)
ZSHIFT_DATA = {
    "v2_foliage_max75": _dataset("v2", "foliage_max75_zshift"),
    "v2_all_stands": _dataset("v2", "all_stands_zshift"),
}


@dataclass(frozen=True)
class Series:
    """A model series: models trained and scored together; one choice of the web UI's switch."""

    key: str
    label: str
    short: str
    description: str
    summary: Path       # its ECOSENSE trap-group summary: predictions_per_lt_date/<key>.csv
                        # (cylinder values) and results_groups_long.csv (calibrations)
    zshift: str = ""    # z-shift series: the height shift, for the layer notes ("with <zshift>")


# the paper's words (methods: "a height shift of the tallest stands"; "the highest labels reach 44
# to 46 m")
_ZS_V2 = "the height shift of the tallest stands (labels up to 44–46 m)"
SERIES = {s.key: s for s in (            # display order
    # trained by scripts/train_exp21.sh, scored by scripts/make_paper_v2.py into
    # runs/summary/exp21_23/trap_groups (the paper's summary); named without experiment ids, as
    # the web UI shows them, in the paper's words only
    Series("exp21_23", "The paper's models", "paper",
           "The models of the paper, trained on the training partition of the training set "
           "(51 stands, foliation ≤ 75 %) "
           "with the height shift and the LAI cap, and the side experiments without return "
           "information and trained on the training partition of the full stand set (73 stands).",
           RUNS / "summary" / "exp21_23" / "trap_groups",
           zshift=_ZS_V2),
)}
DEFAULT_SERIES = "exp21_23"       # the paper's models


@dataclass(frozen=True)
class Model:
    key: str
    run: str            # directory under runs/ ('' for the gap fraction)
    kind: str           # 'ckpt' | 'rf' | 'plot_gap'
    dataset: str        # training dataset key of DATASETS ('' for the gap fraction)
    tier: int
    label: str
    short: str
    group: str          # key of GROUPS
    color: str
    returns: bool = True    # uses the LiDAR return channels
    series: str = DEFAULT_SERIES    # key of SERIES; '' = every series (the gap fraction)
    counterpart: str | None = None  # the model of the same role in another series (FORMAT.md §2.1)

    @property
    def group_label(self) -> str:
        return GROUPS[self.group][0]

    @property
    def tier_label(self) -> str:
        """The badge of the model's place in the paper (``TIERS``)."""
        return TIERS[self.tier]

    @property
    def series_label(self) -> str:
        return SERIES[self.series].label if self.series else ""

    @property
    def training_data(self) -> DatasetRef | None:
        """The z-shift subset a model of a z-shift series was trained on (ZSHIFT_DATA), else None."""
        if self.series and SERIES[self.series].zshift:
            return ZSHIFT_DATA.get(self.dataset)
        return None

    @property
    def eval_dir(self) -> Path | None:
        """Synthetic test-split evaluation of the run (predictions_profile.npz, predictions_total.csv)."""
        if self.kind == "ckpt":
            return RUNS / self.run / "eval"
        if self.kind == "rf":
            return RUNS / self.run / "random_forest" / "eval"
        return None

    @property
    def ecosense_profiles_dir(self) -> Path | None:
        """Per-footprint ECOSENSE profiles (scripts/run_ecosense_profile_inference.py)."""
        return None if self.kind == "plot_gap" else RUNS / "ecosense_profiles" / self.key

    def layer_meta(self) -> dict:
        """The registry part of a manifest layer (FORMAT.md §2.1)."""
        return {"id": self.key, "kind": "model", "label": self.label, "short": self.short,
                "group": self.group, "group_label": self.group_label, "tier": self.tier,
                "tier_label": self.tier_label, "color": self.color,
                "training_dataset": self.dataset, "returns": self.returns,
                "series": self.series, "series_label": self.series_label,
                "counterpart": self.counterpart}

    def catalog_meta(self) -> dict:
        return {"label": self.label, "short": self.short, "group": self.group,
                "group_label": self.group_label, "tier": self.tier, "tier_label": self.tier_label,
                "color": self.color, "kind": self.kind, "training_dataset": self.dataset,
                "series": self.series, "series_label": self.series_label,
                "counterpart": self.counterpart}


# Series exp21_23, the paper's models (scripts/make_paper_v2.py: their labels and order): trained
# on the v2 datasets (10 ns pulse scans, a z-shift to 44–46 m, the LAI cap; scripts/train_exp21.sh,
# run names as there). exp21* = the model set and exp23* = the return-channel ablation, trained on
# data/v2/subsets/foliage_max75_zshift (test split file-for-file the one of v2_foliage_max75, hence
# that training-dataset key); exp22* = the all-stands ablation, trained on
# data/v2/subsets/all_stands_zshift (test split of v2_all_stands). The run-name prefixes
# (directories under runs/, immutable: v2_foliage_max75_zshift_*, v2_allstands_zshift_*) are fixed
# names, not data folders: the data of a model are its training-dataset key, DATASETS and
# ZSHIFT_DATA. The synthetic source lists each model on the test stands of its training set.
# Colors: the paper's.
_V2, _V2A = "v2_foliage_max75_zshift", "v2_allstands_zshift"
PAPER = [
    # In the paper's model order; tiers: main text 1, appendix 2. Labels and short names: the
    # paper's full names, not abbreviated.
    Model("exp21d", f"{_V2}_exp21d_feature_mlp", "ckpt", "v2_foliage_max75", 1, "Feature-MLP",
          "Feature-MLP", "hand-crafted features", "#4f8a4a"),
    Model("exp21b", f"{_V2}_exp21b_baselines", "rf", "v2_foliage_max75", 1, "Random Forest",
          "Random Forest", "hand-crafted features", "#9a8f2e"),
    Model("exp21", f"{_V2}_exp21", "ckpt", "v2_foliage_max75", 1, "PointNet++", "PointNet++",
          "raw-point encoder", "#3a6ea5"),
    Model("exp21a", f"{_V2}_exp21a_pointnetsimple", "ckpt", "v2_foliage_max75", 2, "PointNet",
          "PointNet", "raw-point encoder", "#6b8fd6"),
    Model("exp21c", f"{_V2}_exp21c_kpconv", "ckpt", "v2_foliage_max75", 1, "KPConv", "KPConv",
          "raw-point encoder", "#1f9bcf"),
    Model("exp21e", f"{_V2}_exp21e_pointnetpp_feature_mlp", "ckpt", "v2_foliage_max75", 2,
          "Fusion-A", "Fusion-A", "fusion", "#8e6bbf"),
    Model("exp21f", f"{_V2}_exp21f_pointnetpp_feature_mlp_optimized_fusion", "ckpt",
          "v2_foliage_max75", 2, "Fusion-B", "Fusion-B", "fusion", "#b38ad9"),
    Model("exp21g", f"{_V2}_exp21g_pointnetpp_feature_mlp_optimized_fusion_2", "ckpt",
          "v2_foliage_max75", 2, "Fusion-C", "Fusion-C", "fusion", "#6a4c93"),
    # side experiment: the return-channel ablation
    Model("exp23d", f"{_V2}_exp23d_feature_mlp_noreturns", "ckpt", "v2_foliage_max75", 3,
          "Feature-MLP, without return information", "Feature-MLP, without return information",
          "hand-crafted features", "#8bbf7a", returns=False),
    Model("exp23b", f"{_V2}_exp23b_baselines_noreturns", "rf", "v2_foliage_max75", 3,
          "Random Forest, without return information",
          "Random Forest, without return information", "hand-crafted features", "#c8b75a",
          returns=False),
    Model("exp23", f"{_V2}_exp23_noreturns", "ckpt", "v2_foliage_max75", 3,
          "PointNet++, without return information", "PointNet++, without return information",
          "raw-point encoder", "#8fb6d9", returns=False),
    # side experiment: training on the full stand set
    Model("exp22d", f"{_V2A}_exp22d_feature_mlp", "ckpt", "v2_all_stands", 3,
          "Feature-MLP, trained on the full stand set",
          "Feature-MLP, trained on the full stand set", "hand-crafted features", "#2f5e2b"),
    Model("exp22b", f"{_V2A}_exp22b_baselines", "rf", "v2_all_stands", 3,
          "Random Forest, trained on the full stand set",
          "Random Forest, trained on the full stand set", "hand-crafted features", "#6e6520"),
    Model("exp22", f"{_V2A}_exp22", "ckpt", "v2_all_stands", 3,
          "PointNet++, trained on the full stand set", "PointNet++, trained on the full stand set",
          "raw-point encoder", "#2b4c7e"),
]
CALIBRATION_ROW = {"trap_group": "all", "target": "HDHP", "woody_variant": "mean (primary)"}

# registry (and manifest layer) order: the gap fraction, then the paper's models
MODELS = [
    Model("plot_gap", "", "plot_gap", "", 1, "Gap fraction", "Gap fraction",
          "gap-fraction baseline", "#c1553f", returns=False, series=""),
    *PAPER,
]
MODEL = {m.key: m for m in MODELS}
LEARNED = [m for m in MODELS if m.kind != "plot_gap"]


def models_trained_on(dataset: str) -> list[Model]:
    return [m for m in LEARNED if m.dataset == dataset]


def series_models(models: list[Model]) -> dict[str, list[str]]:
    """{series key: [model keys]} of the given models, in display (SERIES) and list order; only
    the series with at least one of them (catalog ``meta.series_models``)."""
    out = {s: [m.key for m in models if m.series == s] for s in SERIES}
    return {s: keys for s, keys in out.items() if keys}


def catalog_series() -> list[dict]:
    """Catalog ``series`` (FORMAT.md §3): every series with at least one model, in display
    (SERIES) order; ``default`` marks DEFAULT_SERIES (the paper's models); ``models`` = its
    learned models in registry order."""
    per = series_models(LEARNED)
    return [{"key": s.key, "label": s.label, "short": s.short, "description": s.description,
             "default": s.key == DEFAULT_SERIES, "models": per[s.key]}
            for s in SERIES.values() if s.key in per]


def catalog_models() -> dict:
    return {m.key: m.catalog_meta() for m in MODELS}
