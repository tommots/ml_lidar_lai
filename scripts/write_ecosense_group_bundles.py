#!/usr/bin/env python
"""Litter-trap-group sub-folders in the 18 ECOSENSE evaluation bundles.

Every compared method has one ECOSENSE evaluation bundle (``Method.bundle`` in
scripts/make_table_trap_groups.py), written by ``ml-lidar-lai-ecosense-evaluate`` (the
gap-fraction baseline by scripts/run_plot_gap_baseline.py) for the 15 deciduous litter
traps of ``eval.litter_traps``. This generator adds one sub-folder per trap group to
each bundle. Each sub-folder holds a complete evaluation of its group, with the bundle's
own file set and formats and a README.md:

    <bundle>/deciduous/          the bundle's own evaluation (15 traps), copied with
                                 shutil.copy2: same bytes, same modification times
    <bundle>/mixed_coniferous/   the 9 mixed/coniferous traps
                                 (LT12 LT21 LT22 LT31 LT32 LT42 LT43 LT54 LT64)
    <bundle>/all/                all 24 traps

Nothing else in a bundle is created, changed, moved or deleted. The files at the
bundle's top level stay as they are, because the paper's scripts read them; those
scripts glob one level deep (``<run>/ecosense_validation_*/summary.json``,
``plot_gap/*/summary.json``), so they never see the sub-folders. Only the modification
time of the bundle directory itself changes when the sub-folders are added.

Inputs -> outputs
-----------------
    deciduous/         <- <bundle>/* and <bundle>/plots/*   (copies)
    mixed_coniferous/  <- runs/ecosense_mixed_conifer_traps/<key>/   (the 9-trap predictions
                          of scripts/run_ecosense_mixed_conifer_inference.py)
    all/               <- the bundle's stored 15-trap predictions + those 9-trap predictions,
                          concatenated in the order the evaluation CLI produces for 24 traps
    references         <- scripts/make_table_trap_groups.py (the paper's trap-group
                          references, built here with its own functions):
                          HDHP-LAI  hdhp_reference: deciduous rows woody-corrected upstream;
                                    mixed/coniferous rows plant area minus the mean leaf-off
                                    minimum of the 15 deciduous traps of the same season
                          DHP-LAI   shortterm_reference: deciduous traps their own 2024-12-16
                                    value subtracted, mixed/coniferous traps the mean of those 15
                          LT-LAI    not scored in mixed_coniferous/ and all/: LTLAI is NaN in
                                    every row there (needle litter is not converted to leaf
                                    area), as in runs/summary/exp14_17/trap_groups/
    settings           <- the bundle's ecosense_config_resolved.yaml (short-term track and
                          aggregation; configs/ecosense.yaml for the gap-fraction baseline),
                          configs/ecosense.yaml eval.longterm_dhp for the HDHP track (the
                          setting every bundle's HDHP files were rescored with, checked
                          against the bundle's summary.json)

Files of mixed_coniferous/ and all/: the bundle's own file set, written by the
evaluation's own functions --
    learned models  ecosense_config_resolved.yaml, harmonized_dhp_preprocessed.csv,
                    plots/ (9 PNGs), predictions_per_lt_date.csv, predictions_per_sample.csv,
                    predictions_profile.npz, predictions_vs_groundtruth(_outer).csv,
                    predictions_vs_harmonized_dhp(_uncalibrated).csv, summary.json
    gap fraction    the same without the config, the profile file and the two profile/
                    footprint plots (7 PNGs)
plus README.md; mixed_coniferous/ also gets the 9-trap run's provenance.json and config
(ecosense_config_generated.yaml for the gap fraction). all/ gets the 15-trap run's
resolved config with eval.litter_traps replaced by the 24 traps. summary.json gets one
extra top-level block, "trap_group" (traps, reference rules, offsets, source
predictions, generator, date).

How the files are made (a port of the post-inference part, no inference)
-----------------------------------------------------------------------
Learned models, in the order the bundles were made:
  1. ml-lidar-lai-ecosense-evaluate (cli/ecosense_evaluate.py main, after inference):
     per_sample from the stored predictions_per_sample.csv (pred_total float32, as
     inference returns it) -> aggregate_per_lt_date; the per-(trap, date) profile from the
     stored predictions_profile.npz (per-sample profiles are not stored, write_outputs
     only needs the mean, so per_sample carries a placeholder pred_profile it drops) ->
     _filter_pld_dates -> interpolate_ground_truth_to_model_dates -> summarize +
     provenance/aggregation/ground_truth_options -> validation.eval.write_outputs.
  2. the HDHP rescore (every bundle's HDHP files and summary["longterm_dhp"] come from
     it): predictions_per_lt_date.csv read back ->
     the CLI's own _run_longterm_track (its one call to load_harmonized_dhp is handed the
     group's HDHP reference) -> summary["longterm_dhp"] -> write_longterm_outputs.
Gap-fraction baseline: run_plot_gap_baseline.py main (the inversion's summary fields,
predictions_per_sample.csv, predictions_per_lt_date.csv) -> its --plots-only scoring
(_score_and_plot on the CSV read back) -> the rescore step above.
One deviation: validation.eval.plot_scatter raises when a reference has no value at all
(it formats the n = 0 metrics), which is the case for LT-LAI in mixed_coniferous/ and
all/. There the same figure is drawn by _plot_scatter_lt_unscored, which says "not
scored" in the LT panel. The deciduous identity test uses the original.

Safety
------
* Writes only <target>/<group>/, where <target> is the bundle, or with --mirror-root DIR
  the folder DIR/<bundle path relative to the repo>/ (used by every test).
* Every group is written to <target>/.<group>.part and renamed when complete.
* Refuses when <target>/<group> exists. --force replaces a group folder only if this
  script wrote it (README.md marker, nothing but files this script writes), checked again
  right before the replacement; a group folder that appears during the run is never
  replaced.
* Before and after each bundle, the md5 of every pre-existing file of the bundle (and of
  the mirror target) is taken; any change or new entry outside the written group folders
  stops the run.
* One run per bundle at a time (an exclusive flock on the bundle directory, no lock file);
  a second run on the same bundle refuses.
* After a crash or kill, the finished group folders are complete and the interrupted one
  is a hidden .<group>.part: rerun only the missing groups (--models/--groups; the next
  run removes the .part) or everything with --force.
* Every written group is checked before its rename: the expected file set; the
  prediction files line by line against the stored predictions; the profiles array by
  array; the copies byte for byte with their mtimes; mixed/all scores against the paper's
  runs/summary/exp14_17/trap_groups/results_groups_long.csv at that file's printed
  precision (6 significant digits).
* Bundles record the reference CSVs where they were read: on the network share
  (_OLD_REF_RE, "<project folder>" in published copies), or under
  data/validation/ecosense/reference/ of the machine that ran them (absolute) or of the config
  (repo-relative). The CSVs there are byte copies of those on the share. _current_ref() maps
  every one of these forms to this checkout's REFERENCE_DIR wherever a recorded or configured
  path is compared or opened.
  The records themselves stay as they are.
* --dry-run checks every input and prints the plan; it writes nothing.
* Never uses a GPU (CUDA_VISIBLE_DEVICES is cleared); BLAS threads default to 4.

Identity test (test only; never writes into runs/)
--------------------------------------------------
--identity-test DIR regenerates each selected bundle's own 15-trap evaluation from its
stored files with the mixed/all code path (group "deciduous", LT-LAI kept, the
references of make_table_trap_groups for the 15 deciduous traps, which are checked to
equal the pipeline's own load_lt_results / load_harmonized_dhp), into DIR/<key>/, and
compares it with the bundle: CSVs and the config byte for byte, summary.json key by key
(numbers to 1e-9 relative, the added "trap_group" block ignored), the npz arrays, the
PNGs pixel by pixel. Report: DIR/<key>.identity.json and DIR/identity_summary.json.

Run (repo root, project env)
----------------------------
    PY=python
    S=scripts/write_ecosense_group_bundles.py
    $PY $S --dry-run                                  # plan and input checks
    $PY $S --identity-test /tmp/<dir>/identity        # test: regenerate the 15-trap bundles
    $PY $S --mirror-root /tmp/<dir>/mirror            # test: everything into a mirror
    $PY $S                                            # the real write: 18 bundles x 3 groups
    $PY $S --models exp16 plot_gap --groups all       # a subset

Run time (one process, shared machine): 4.5 to 5.5 min for all 18 bundles x
3 groups (261 s and 318 s in two runs), about 4 s per mixed_coniferous/ and 10 s per all/
folder, most of it the 24-panel figures; the identity test of all 18 bundles takes 2 min.
Peak memory 0.4 GB.

Real write (after the mirror tests, from the repo root):
    python scripts/write_ecosense_group_bundles.py
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""      # nothing here runs a model; never touch a GPU
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import argparse                                                   # noqa: E402
import copy                                                       # noqa: E402
import datetime as dt                                             # noqa: E402
import hashlib                                                    # noqa: E402
import json                                                       # noqa: E402
import logging                                                    # noqa: E402
import math                                                       # noqa: E402
import re                                                         # noqa: E402
import shutil                                                     # noqa: E402
import subprocess                                                 # noqa: E402
import sys                                                        # noqa: E402
import time                                                       # noqa: E402
from contextlib import contextmanager                             # noqa: E402
from dataclasses import dataclass                                 # noqa: E402
from pathlib import Path                                          # noqa: E402

import numpy as np                                                # noqa: E402
import pandas as pd                                               # noqa: E402
import yaml                                                       # noqa: E402

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO / "src", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import make_table_trap_groups as TG                               # noqa: E402
import run_plot_gap_baseline as PG                                # noqa: E402
import ml_lidar_lai.cli.ecosense_evaluate as CLI                  # noqa: E402
from ml_lidar_lai.utils.config import dump_yaml, load_config      # noqa: E402
from ml_lidar_lai.validation import eval as E                     # noqa: E402
from ml_lidar_lai.validation.ecosense import (                    # noqa: E402
    buffer_required_cells, spec_from_cfg,
)

SCRIPT = "scripts/write_ecosense_group_bundles.py"
MARKER = f"<!-- written by {SCRIPT}; regenerate it with that script, do not edit -->"
GROUPS = ("deciduous", "mixed_coniferous", "all")
TG_GROUP = {"deciduous": "deciduous", "mixed_coniferous": "mixed_conifer", "all": "all"}
GROUP_LABEL = {"deciduous": "deciduous litter traps",
               "mixed_coniferous": "mixed/coniferous litter traps",
               "all": "all litter traps"}
MIXED_ROOT = TG.DEFAULT_PRED                          # runs/ecosense_mixed_conifer_traps
PAPER_DIR = TG.DEFAULT_OUT                            # runs/summary/exp14_17/trap_groups
PER_SAMPLE_COLS = ["stand_id", "sample_id", "n_points_raw", "pred_total", "lt", "date"]
LEARNED_FILES = ("ecosense_config_resolved.yaml", "harmonized_dhp_preprocessed.csv",
                 "predictions_per_lt_date.csv", "predictions_per_sample.csv",
                 "predictions_profile.npz", "predictions_vs_groundtruth.csv",
                 "predictions_vs_groundtruth_outer.csv", "predictions_vs_harmonized_dhp.csv",
                 "predictions_vs_harmonized_dhp_uncalibrated.csv", "summary.json")
PLOT_GAP_FILES = ("harmonized_dhp_preprocessed.csv", "predictions_per_lt_date.csv",
                  "predictions_per_sample.csv", "predictions_vs_groundtruth.csv",
                  "predictions_vs_groundtruth_outer.csv", "predictions_vs_harmonized_dhp.csv",
                  "predictions_vs_harmonized_dhp_uncalibrated.csv", "summary.json")
LONGTERM_PLOTS = ("temporal_longterm_uncalibrated_per_lt.png",
                  "scatter_longterm_uncalibrated.png",
                  "scatter_longterm_uncalibrated_by_year.png")
PLOT_GAP_PLOTS = ("temporal_per_lt.png", "temporal_combined.png", "scatter_calibration.png",
                  "residuals.png") + LONGTERM_PLOTS
LEARNED_PLOTS = PLOT_GAP_PLOTS + ("profile_per_lt.png", "buffer_spread_per_lt.png")
MIXED_EXTRA = {"ckpt": ("provenance.json",), "rf": ("provenance.json",),
               "plot_gap": ("provenance.json", "ecosense_config_generated.yaml")}
# summary.json["longterm_dhp"] fields that record the HDHP setting a bundle was scored with
LT_RECORDED = ("csv", "period_splits", "series_end", "incomplete_period_baseline",
               "woody_subtract", "exclude_dates", "date_range", "ground_truth_interpolation",
               "ground_truth_extrapolation", "ground_truth_max_gap_days")
# The reference-CSV folder of the field campaigns on the network share, which some bundles record, below any
# prefix ("<project folder>" in published copies; see _current_ref)
_OLD_REF_RE = re.compile(r"(?:<project folder>|/[^\s\"']*)/05_Validation_Data/240906_Litter_Traps_Ecosense_Ettenheim(?=/)")
RAW_KEYS = TG.RAW_KEYS
log = logging.getLogger("group_bundles")


class Refused(SystemExit):
    """A safety rule stopped the run."""


# --------------------------------------------------------------------------- #
# references (make_table_trap_groups, built exactly as its main() builds them)  #
# --------------------------------------------------------------------------- #
@dataclass
class Context:
    cfg: dict                   # configs/ecosense.yaml, the references' configuration
    groups: dict                # TG.trap_groups: all / deciduous / mixed_conifer
    ex: dict                    # eval.exclude_dates per series
    lt_cfg: dict                # eval.longterm_dhp of configs/ecosense.yaml
    hdhp: pd.DataFrame          # TG.hdhp_reference
    st: pd.DataFrame            # TG.shortterm_reference
    st_info: dict
    seasons: pd.DataFrame       # TG.season_table: woody offsets per season
    stamp: str
    git: str
    script_md5: str


def build_context() -> Context:
    cfg = load_config(str(TG.ECOSENSE_CFG))
    groups = TG.trap_groups(cfg)
    ex = CLI._resolve_exclude_dates(cfg["eval"].get("exclude_dates"))
    lt = TG._lt(cfg)
    minima, _ = TG.deciduous_minima(cfg, groups["deciduous"], ex["HDHP"])
    probe = E.load_harmonized_dhp(
        lt["csv"], litter_traps=groups["deciduous"], period_splits=lt.get("period_splits"),
        exclude_dates=ex["HDHP"], id_col=str(lt.get("id_col", "ID")),
        series_end=CLI._as_date_str(lt.get("series_end")), incomplete_period_baseline="own",
        woody_subtract=False)
    seasons = TG.season_table(minima, probe)
    hdhp = TG.hdhp_reference(cfg, groups, ex["HDHP"], seasons)
    st, st_info = TG.shortterm_reference(cfg, groups, ex)
    TG.evidence(cfg, groups, ex["HDHP"], minima)         # stops if the source is not as assumed
    try:
        git = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                             text=True, timeout=10).stdout.strip() or "unknown"
    except Exception:                                    # pragma: no cover
        git = "unknown"
    ctx = Context(cfg=cfg, groups=groups, ex=ex, lt_cfg=lt, hdhp=hdhp, st=st, st_info=st_info,
                  seasons=seasons, stamp=dt.datetime.now().isoformat(timespec="seconds"),
                  git=git, script_md5=_md5(Path(__file__)))
    _check_paper_references(ctx)
    return ctx


def _check_paper_references(ctx: Context) -> None:
    """The references must still be the ones behind the paper's trap-group scores."""
    ref = PAPER_DIR / "reference"
    for mine, name, cols in (
            (ctx.hdhp, "reference_hdhp_long.csv", ("HDHP_raw", "woody_offset", "HDHP_sub")),
            (ctx.st, "reference_dhp_shortterm.csv", ("DHPLAI_raw", "dhp_offset", "DHPLAI",
                                                     "LTLAI"))):
        stored = pd.read_csv(ref / name)
        close = all(np.allclose(stored[c].to_numpy(float), mine[c].to_numpy(float), rtol=1e-8,
                                atol=1e-9, equal_nan=True) for c in cols)
        if not (_same_keys(stored, mine) and close):
            raise Refused(f"the trap-group reference differs from the paper's {ref / name}; "
                          f"rerun scripts/make_table_trap_groups.py first")


def _same_keys(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    """Same (lt, date) rows in the same order."""
    return len(a) == len(b) and all(
        (a[c].astype(str).to_numpy() == b[c].astype(str).to_numpy()).all() for c in ("lt", "date"))


def traps_of(ctx: Context, group: str) -> list[str]:
    return list(ctx.groups[TG_GROUP[group]])


def shortterm_frame(ctx: Context, group: str, keep_lt: bool) -> pd.DataFrame:
    """The group's short-term reference in load_lt_results' layout (lt, date, DHPLAI, LTLAI)."""
    st = ctx.st[ctx.st["lt"].isin(traps_of(ctx, group))]
    gt = st[["lt", "date", "DHPLAI", "LTLAI"]].copy()
    if not keep_lt:
        gt["LTLAI"] = np.nan            # LT-LAI is not a reference for this group
    return gt.sort_values(["lt", "date"]).reset_index(drop=True)


def hdhp_frame(ctx: Context, group: str) -> pd.DataFrame:
    """The group's HDHP-LAI reference in load_harmonized_dhp's layout: lt, date, HDHP_raw,
    period, woody_min (the offset actually subtracted), HDHP_sub."""
    h = ctx.hdhp[ctx.hdhp["lt"].isin(traps_of(ctx, group))]
    out = h[["lt", "date", "HDHP_raw", "period", "woody_offset", "HDHP_sub"]] \
        .rename(columns={"woody_offset": "woody_min"})
    return out.sort_values(["lt", "date"]).reset_index(drop=True)


# A path of the reference folder in any of its recorded forms (see the module notes): an absolute path of any
# machine or the repo-relative one, followed by "/"
_REF_RE = re.compile(r"(?:/[^\s\"']*/)?data/validation/ecosense/reference(?=/)")


def _current_ref(text):
    """Text with the reference CSVs at this checkout's location, whatever form recorded them (other values
    unchanged)."""
    if not isinstance(text, str):
        return text
    ref = str(TG.REFERENCE_DIR)
    text = _OLD_REF_RE.sub(lambda _m: ref, text)
    return _REF_RE.sub(lambda _m: ref, text)


def check_pipeline_references(ctx: Context, ev: dict) -> None:
    """Identity test: for the 15 deciduous traps the group references must equal the
    pipeline's own (the CLI's load_lt_results and _run_longterm_track's load_harmonized_dhp)."""
    dec = traps_of(ctx, "deciduous")
    dr = ev.get("date_range") or {}
    own = E.load_lt_results(
        _current_ref(ev["ground_truth_csv"]), litter_traps=dec,
        date_start=CLI._as_date_str(dr.get("start")),
        date_end=CLI._as_date_str(dr.get("end")), dhp_offleaf=ev.get("dhp_offleaf_subtract"),
        exclude_dates={"LTLAI": ctx.ex["LTLAI"], "DHPLAI": ctx.ex["DHPLAI"]})
    _same_frame(shortterm_frame(ctx, "deciduous", keep_lt=True),
                own.sort_values(["lt", "date"]).reset_index(drop=True),
                ("DHPLAI", "LTLAI"), "short-term reference")
    lt = ctx.lt_cfg
    own_h = E.load_harmonized_dhp(
        lt["csv"], litter_traps=dec, period_splits=list(lt.get("period_splits") or []),
        exclude_dates=ctx.ex["HDHP"], id_col=str(lt.get("id_col", "ID")),
        series_end=CLI._as_date_str(lt.get("series_end")),
        incomplete_period_baseline=str(lt.get("incomplete_period_baseline", "own")),
        woody_subtract=bool(lt.get("woody_subtract", True)))
    _same_frame(hdhp_frame(ctx, "deciduous"), own_h,
                ("HDHP_raw", "period", "woody_min", "HDHP_sub"), "HDHP reference")


def _same_frame(a: pd.DataFrame, b: pd.DataFrame, cols, what: str) -> None:
    if not _same_keys(a, b):
        raise Refused(f"{what}: the trap-group rows differ from the pipeline's")
    for c in cols:
        x, y = a[c].to_numpy(float), b[c].to_numpy(float)
        if not np.array_equal(x, y, equal_nan=True):
            raise Refused(f"{what}: column {c} differs from the pipeline's")


# --------------------------------------------------------------------------- #
# sources and settings                                                         #
# --------------------------------------------------------------------------- #
def source_dirs(m: TG.Method, group: str) -> list[Path]:
    """Where the group's stored predictions are: the bundle (15 deciduous traps), the
    9-trap run, or both."""
    mixed = MIXED_ROOT / m.key
    return {"deciduous": [m.bundle], "mixed_coniferous": [mixed],
            "all": [m.bundle, mixed]}[group]


def bundle_settings(m: TG.Method, ctx: Context) -> tuple[dict | None, dict]:
    """(the bundle's resolved config or None, the eval block the scoring uses).

    The short-term settings and the aggregation come from the bundle's own resolved
    config (configs/ecosense.yaml for the gap fraction, which has none) and must agree
    with configs/ecosense.yaml, which the references are built from. The HDHP track uses
    configs/ecosense.yaml eval.longterm_dhp: the bundle's resolved config names an earlier
    source, while the bundle's own HDHP files and summary["longterm_dhp"] were rescored with
    the current one, which this checks."""
    cur = ctx.cfg
    cfg_b = None
    if m.kind == "plot_gap":
        ev = cur["eval"]
    else:
        cfg_b = yaml.safe_load((m.bundle / "ecosense_config_resolved.yaml").read_text())
        ev = cfg_b["eval"]
        for path in (("eval", "ground_truth_csv"), ("eval", "date_range"),
                     ("eval", "exclude_dates"), ("eval", "buffer_radius_m"),
                     ("eval", "ground_truth_interpolation"), ("eval", "dhp_offleaf_subtract"),
                     ("samples", "context_size_xy"), ("samples", "prediction_size_xy"),
                     ("samples", "prediction_size_z"), ("samples", "stride_xy"),
                     ("ecosense", "cube_extent_m"),
                     ("eval", "longterm_dhp", "period_splits"),
                     ("eval", "longterm_dhp", "calibration"),
                     ("eval", "longterm_dhp", "date_range"),
                     ("eval", "longterm_dhp", "ground_truth_interpolation")):
            a, b = _current_ref(_get(cfg_b, path)), _current_ref(_get(cur, path))
            if a != b:
                raise Refused(f"{m.key}: {'.'.join(path)} of the bundle's config ({a!r}) differs "
                              f"from configs/ecosense.yaml ({b!r})")
    rec = json.loads((m.bundle / "summary.json").read_text()).get("longterm_dhp") or {}
    lt = ctx.lt_cfg
    want = {"csv": _current_ref(str(lt.get("csv"))), "period_splits": list(lt.get("period_splits") or []),
            "series_end": CLI._as_date_str(lt.get("series_end")),
            "incomplete_period_baseline": str(lt.get("incomplete_period_baseline", "own")),
            "woody_subtract": bool(lt.get("woody_subtract", True)),
            "exclude_dates": sorted(ctx.ex["HDHP"]),
            "date_range": {k: CLI._as_date_str((lt.get("date_range") or {}).get(k))
                           for k in ("start", "end")},
            "ground_truth_interpolation": bool((lt.get("ground_truth_interpolation") or {})
                                               .get("enabled", True)),
            "ground_truth_extrapolation": bool((lt.get("ground_truth_interpolation") or {})
                                               .get("extrapolate", False)),
            "ground_truth_max_gap_days": (lt.get("ground_truth_interpolation") or {})
            .get("max_gap_days")}
    got = json.loads(json.dumps({k: rec.get(k) for k in LT_RECORDED}, default=E._json_default))
    got["csv"] = _current_ref(got["csv"])
    want = json.loads(json.dumps(want, default=E._json_default))
    if got != want:
        bad = {k: (got.get(k), want.get(k)) for k in LT_RECORDED if got.get(k) != want.get(k)}
        raise Refused(f"{m.key}: the bundle's HDHP track was not scored with configs/ecosense.yaml "
                      f"eval.longterm_dhp: {bad}")
    return cfg_b, ev


def _get(d: dict, path) -> object:
    for k in path:
        d = (d or {}).get(k)
    return d


def check_sources(m: TG.Method, ctx: Context) -> list[str]:
    """Input problems of one method (empty when everything is in place)."""
    bad = []
    names = PLOT_GAP_FILES if m.kind == "plot_gap" else LEARNED_FILES
    for f in names:
        if not (m.bundle / f).is_file():
            bad.append(f"missing {m.bundle / f}")
    mixed = MIXED_ROOT / m.key
    need = ["done.json", "predictions_per_lt_date.csv", "predictions_per_sample.csv",
            "provenance.json"] + (["summary.json", "ecosense_config_generated.yaml"]
                                  if m.kind == "plot_gap"
                                  else ["predictions_profile.npz", "ecosense_config_resolved.yaml"])
    for f in need:
        if not (mixed / f).is_file():
            bad.append(f"missing {mixed / f}")
    if bad:
        return bad
    for group, traps in (("deciduous", traps_of(ctx, "deciduous")),
                         ("mixed_coniferous", traps_of(ctx, "mixed_coniferous"))):
        d = source_dirs(m, group)[0]
        got = sorted(pd.read_csv(d / "predictions_per_lt_date.csv", usecols=["lt"])["lt"].unique())
        if got != sorted(traps):
            bad.append(f"{d} holds {got}, expected the {len(traps)} {group} traps")
    try:
        bundle_settings(m, ctx)
    except Refused as exc:
        bad.append(str(exc))
    return bad


# --------------------------------------------------------------------------- #
# the evaluation's own functions, fed with a group                             #
# --------------------------------------------------------------------------- #
@contextmanager
def _cli_hdhp_reference(frame: pd.DataFrame, traps: list[str], ctx: Context):
    """Hand the CLI's own long-term track the group's HDHP-LAI reference.

    _run_longterm_track loads its reference with one call to load_harmonized_dhp. That one
    call returns the paper's trap-group reference instead (make_table_trap_groups
    .hdhp_reference, in load_harmonized_dhp's layout), after checking that the CLI asked
    for the file, traps, exclusions and periods the reference was built from. The
    calibration, interpolation, metrics and summary block are the CLI's code.
    """
    calls: list[int] = []
    orig = CLI.load_harmonized_dhp
    lt = ctx.lt_cfg

    def _reference(csv_path, *, litter_traps=None, period_splits=None, exclude_dates=None,
                   id_col="ID", series_end=None, incomplete_period_baseline="own",
                   woody_subtract=True):
        asked = {"csv": str(csv_path), "traps": sorted(str(t).upper() for t in litter_traps or []),
                 "exclude": sorted(exclude_dates or []), "periods": list(period_splits or []),
                 "id_col": id_col, "series_end": series_end, "woody_subtract": bool(woody_subtract)}
        built = {"csv": str(lt["csv"]), "traps": sorted(traps), "exclude": sorted(ctx.ex["HDHP"]),
                 "periods": list(lt.get("period_splits") or []),
                 "id_col": str(lt.get("id_col", "ID")),
                 "series_end": CLI._as_date_str(lt.get("series_end")), "woody_subtract": False}
        if asked != built:
            raise Refused(f"the long-term track asked for {asked}, the reference is {built}")
        calls.append(1)
        return frame.copy()

    CLI.load_harmonized_dhp = _reference
    try:
        yield
    finally:
        CLI.load_harmonized_dhp = orig
    if len(calls) != 1:
        raise Refused(f"the long-term track loaded its reference {len(calls)} times, expected once")


@contextmanager
def _scatter_without_lt(active: bool):
    """write_outputs draws scatter_calibration.png with plot_scatter, which raises when a
    reference has no value; swap in _plot_scatter_lt_unscored for groups without LT-LAI."""
    orig = E.plot_scatter
    if active:
        E.plot_scatter = _plot_scatter_lt_unscored
    try:
        yield
    finally:
        E.plot_scatter = orig


def _plot_scatter_lt_unscored(merged: pd.DataFrame, out_dir: Path, *,
                              exp_name: str | None = None) -> None:
    """validation.eval.plot_scatter for a trap group whose LT-LAI is not scored.

    The same figure, code line for line, except for a panel whose reference has no
    value: no points, no fit, and "not scored" instead of the metrics box (the original
    formats the n = 0 metrics, None, and raises)."""
    import matplotlib.pyplot as plt
    if merged.empty:
        return
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.8))
    for ax, ref_col, ref_color, ref_name in [
        (axs[0], "LTLAI", E._C_LT, "Litter-trap LAI"),
        (axs[1], "DHPLAI", E._C_DHP, "Hemispherical LAI"),
    ]:
        x = merged[ref_col].astype(float).values
        y = merged["model_LAI"].astype(float).values
        m = E._metrics(y, x)
        if m["n"]:
            for lt, sub in merged.groupby("lt"):
                ax.scatter(sub[ref_col], sub["model_LAI"], s=24, alpha=0.75, label=str(lt))
        lim = float(np.nanmax([x.max(), y.max(), 1.0])) * 1.05
        ax.plot([0, lim], [0, lim], "k--", lw=1, label="1:1")
        if m["fit_slope"] is not None:
            xs = np.linspace(0, lim, 50)
            ax.plot(xs, m["fit_slope"] * xs + m["fit_intercept"],
                    color="0.3", lw=1, ls="-",
                    label=f"fit y={m['fit_slope']:.2f}x+{m['fit_intercept']:.2f}")
        ax.set_xlabel(ref_name); ax.set_ylabel("Model LAI (mean over buffer footprints)")
        ax.set_title(f"Model vs {ref_name}")
        if m["n"]:
            text = (f"n={m['n']}\n"
                    f"MAE={m['mae']:.3f}\n"
                    f"RMSE={m['rmse']:.3f}\n"
                    f"bias={m['bias']:+.3f}\n"
                    f"R²(1:1)={m['r2'] if m['r2'] is not None else float('nan'):.3f}\n"
                    f"R²(fit)={m['fit_r2'] if m['fit_r2'] is not None else float('nan'):.3f}\n"
                    f"r(Pearson)={m['pearson_r'] if m['pearson_r'] is not None else float('nan'):.3f}")
        else:
            text = f"n=0\n{ref_name}:\nnot scored for\nthis trap group"
        ax.text(0.03, 0.97, text, transform=ax.transAxes, ha="left", va="top",
                fontsize=8, family="monospace",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.85))
        ax.legend(fontsize=6, loc="lower right", ncol=2)
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    fig.suptitle("Scatter calibration", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    E._styled_savefig(fig, out_dir / "scatter_calibration.png", exp_name=exp_name)


def _hdhp_stage(m: TG.Method, group: str, part: Path, ctx: Context, summary: dict,
                gt: pd.DataFrame, title: str) -> None:
    """The HDHP rescore on the group: the predictions read back
    from predictions_per_lt_date.csv, the CLI's _run_longterm_track, write_longterm_outputs."""
    traps = traps_of(ctx, group)
    pld = pd.read_csv(part / "predictions_per_lt_date.csv")
    with _cli_hdhp_reference(hdhp_frame(ctx, group), traps, ctx):
        track = CLI._run_longterm_track(lt_cfg=ctx.lt_cfg, eco_lts=traps, per_lt_date_full=pld,
                                        gt_short=gt, exclude_hdhp=ctx.ex["HDHP"])
    summary["longterm_dhp"] = track["summary"]
    lt_dr = ctx.lt_cfg.get("date_range") or {}
    E.write_longterm_outputs(
        merged_long=track["merged_long"], merged_long_uncal=track["merged_long_uncal"],
        hdhp_cal=track["hdhp_cal"], gt_short=gt, model_pld_long=track["model_pld_long"],
        out_dir=part, calibration=track["summary"].get("calibration"),
        date_start=CLI._as_date_str(lt_dr.get("start")),
        date_end=CLI._as_date_str(lt_dr.get("end")), exp_name=title)


def _title(name: str, group: str, ctx: Context, identity: bool) -> str:
    """The figures' header: the bundle's own, plus the group outside the deciduous one."""
    if identity or group == "deciduous":
        return name
    return f"{name} | {GROUP_LABEL[group]} ({len(traps_of(ctx, group))})"


def _rescore_name(m: TG.Method, summary_src: dict) -> str:
    """The header the HDHP rescore gives the HDHP figures of a bundle."""
    return ((summary_src.get("provenance") or {}).get("exp_name")
            or m.bundle.relative_to(REPO).parts[1])


# --------------------------------------------------------------------------- #
# learned models                                                               #
# --------------------------------------------------------------------------- #
def read_learned_predictions(m: TG.Method, group: str, ctx: Context):
    """(per_sample, profiles) of the group from the stored predictions, in the order the
    evaluation CLI produces for these traps (sample files sorted by name)."""
    parts = []
    for d in source_dirs(m, group):
        ps = pd.read_csv(d / "predictions_per_sample.csv")
        if list(ps.columns) != PER_SAMPLE_COLS:
            raise Refused(f"{d}/predictions_per_sample.csv has columns {list(ps.columns)}")
        if not ps["sample_id"].is_monotonic_increasing:
            raise Refused(f"{d}/predictions_per_sample.csv is not in the CLI's sample order")
        parts.append(ps)
    ps = pd.concat(parts, ignore_index=True)
    if len(parts) > 1:
        ps = ps.sort_values("sample_id", kind="stable").reset_index(drop=True)
    if ps["sample_id"].duplicated().any():
        raise Refused(f"{m.key}: duplicate samples across the sources")
    if sorted(ps["lt"].unique()) != sorted(traps_of(ctx, group)):
        raise Refused(f"{m.key}: the stored predictions do not hold exactly the {group} traps")
    ps["pred_total"] = ps["pred_total"].astype(np.float32)    # what inference returns
    prof = {}
    for d in source_dirs(m, group):
        z = np.load(d / "predictions_profile.npz", allow_pickle=True)
        for a, b, p in zip(z["lt"], z["date"], z["model_profile"]):
            if (str(a), str(b)) in prof:
                raise Refused(f"{m.key}: duplicate profile {a} {b}")
            prof[(str(a), str(b))] = p
    return ps, prof


def learned_provenance(m: TG.Method, group: str) -> dict:
    """The CLI's provenance block: the bundle's, the 9-trap run's, or for all traps the two
    merged (they differ only in the data mount path, the location of the reference CSVs and
    n_sample_files)."""
    dec = json.loads((m.bundle / "summary.json").read_text())["provenance"]
    mix = json.loads((MIXED_ROOT / m.key / "provenance.json").read_text())["evaluation"]
    if group == "deciduous":
        return dec
    if group == "mixed_coniferous":
        return mix
    norm = {k: (_current_ref(v.replace("/mnt/data/", "/mnt/ssds/")) if isinstance(v, str) else v)
            for k, v in dec.items() if k != "n_sample_files"}
    if norm != {k: _current_ref(v) for k, v in mix.items() if k != "n_sample_files"}:
        raise Refused(f"{m.key}: the 15-trap and 9-trap evaluations differ in their provenance")
    out = dict(mix)
    out["n_sample_files"] = int(dec["n_sample_files"]) + int(mix["n_sample_files"])
    return out


def write_learned_group(m: TG.Method, group: str, part: Path, ctx: Context, *,
                        identity: bool = False) -> dict:
    """Port of ml-lidar-lai-ecosense-evaluate after inference, then the HDHP rescore."""
    cfg_b, ev = bundle_settings(m, ctx)
    keep_lt = group == "deciduous"
    per_sample, prof = read_learned_predictions(m, group, ctx)
    per_sample["pred_profile"] = [np.zeros(1, np.float32)] * len(per_sample)   # placeholder
    per_lt_date_full = E.aggregate_per_lt_date(per_sample)
    keys = list(zip(per_lt_date_full["lt"].astype(str), per_lt_date_full["date"].astype(str)))
    if sorted(keys) != sorted(prof):
        raise Refused(f"{m.key}: the stored profiles do not match the (trap, date) predictions")
    per_lt_date_full["model_profile"] = [prof[k] for k in keys]
    provenance = learned_provenance(m, group)
    title = _title(provenance["exp_name"], group, ctx, identity)

    # ---- short-term track (cli/ecosense_evaluate.py main) --------------------------
    dr = ev.get("date_range") or {}
    exclude = CLI._resolve_exclude_dates(ev.get("exclude_dates"))
    short_pld = CLI._filter_pld_dates(per_lt_date_full, dr.get("start"), dr.get("end"))
    gt = shortterm_frame(ctx, group, keep_lt)
    interp_cfg = ev.get("ground_truth_interpolation") or {}
    if bool(interp_cfg.get("enabled", False)):
        _mg = interp_cfg.get("max_gap_days")
        merged_df = E.interpolate_ground_truth_to_model_dates(
            short_pld, gt, extrapolate=bool(interp_cfg.get("extrapolate", False)),
            max_gap_days=float(_mg) if _mg is not None else None)
    else:
        merged_df = E.merge_with_ground_truth(short_pld, gt)
    summary = E.summarize(merged_df)
    summary["provenance"] = provenance
    spec = spec_from_cfg(cfg_b)
    buffer_radius_m = float(ev.get("buffer_radius_m", 5.3))
    summary["aggregation"] = {
        "method": "crown_buffer_footprints",
        "buffer_radius_m": float(buffer_radius_m),
        "cube_extent_m": float(spec.cube_extent_m),
        "prediction_size_xy_m": int(spec.prediction_size_xy),
        "context_size_xy_m": int(spec.context_size_xy),
        "stride_xy_m": int(spec.stride_xy),
        "n_footprints_per_cube": len(buffer_required_cells(spec, buffer_radius_m)),
    }
    summary["ground_truth_options"] = {
        "interpolated_to_model_dates": bool(interp_cfg.get("enabled", False)),
        "dhp_offleaf_subtract": dict(ev.get("dhp_offleaf_subtract") or {}) or {"enabled": False},
        "exclude_dates": {k: sorted(v) for k, v in exclude.items() if v},
    }
    summary["longterm_dhp"] = None          # its place in the file; the HDHP stage fills it
    with _scatter_without_lt(not keep_lt):
        E.write_outputs(per_sample=per_sample, per_lt_date=short_pld, merged=merged_df,
                        summary=summary, out_dir=part,
                        prediction_size_z=float(cfg_b["samples"]["prediction_size_z"]),
                        exp_name=title, gt=gt)

    # ---- HDHP track (the rescore of the stored predictions) --------------------------
    summ_src = json.loads((m.bundle / "summary.json").read_text())
    _hdhp_stage(m, group, part, ctx, summary, gt,
                _title(_rescore_name(m, summ_src), group, ctx, identity))

    # ---- configuration, provenance --------------------------------------------------
    if group == "mixed_coniferous":
        for f in ("ecosense_config_resolved.yaml",) + MIXED_EXTRA[m.kind]:
            shutil.copy2(MIXED_ROOT / m.key / f, part / f)
    else:
        cfg = copy.deepcopy(cfg_b)
        cfg["eval"]["litter_traps"] = traps_of(ctx, group)
        dump_yaml(cfg, part / "ecosense_config_resolved.yaml")
    return summary


# --------------------------------------------------------------------------- #
# gap-fraction baseline                                                        #
# --------------------------------------------------------------------------- #
def write_plot_gap_group(m: TG.Method, group: str, part: Path, ctx: Context, *,
                         identity: bool = False) -> dict:
    """Port of scripts/run_plot_gap_baseline.py (the bundle part of main, then --plots-only
    scoring), then the HDHP rescore."""
    _, ev = bundle_settings(m, ctx)
    keep_lt = group == "deciduous"
    dirs = source_dirs(m, group)
    src = [json.loads((d / "summary.json").read_text()) for d in dirs]
    prov = src[0]["provenance"]
    if any(s["provenance"] != prov for s in src):
        raise Refused("the gap-fraction runs of the two trap sets used different parameters")
    df = pd.concat([pd.read_csv(d / "predictions_per_sample.csv", float_precision="round_trip")
                    for d in dirs], ignore_index=True)
    if sorted(df["lt"].unique()) != sorted(traps_of(ctx, group)):
        raise Refused(f"{m.key}: the stored plots do not hold exactly the {group} traps")
    df = df.sort_values(["lt", "date"]).reset_index(drop=True)
    roots = sorted({str(s["cubes_root"]) for s in src})

    # ---- the inversion's bundle (run_plot_gap_baseline.py main) ----------------------
    summary = {
        "baseline": "plot_gap",
        "provenance": prov,
        "n_plots": int(len(df)),
        "n_failed": int(sum(int(s["n_failed"]) for s in src)),
        "n_litter_traps": int(df["lt"].nunique()),
        "n_dates": int(df["date"].nunique()),
        "cubes_root": roots[0] if len(roots) == 1 else roots,
        "wall_time_s": round(sum(float(s["wall_time_s"]) for s in src), 1),
        "gap_fraction_mean": float(df["gap_fraction"].mean()),
        "gap_saturated_frac": float(df["gap_saturated"].mean()),
        "scan_zenith_deg_mean": float(df["scan_zenith_deg"].mean()),
        "scan_zenith_measured_frac": float((df["scan_zenith_source"] == "measured").mean()),
        "pai_eff_mean": float(df["pai_eff"].mean()),
        "pai_mean": float(df["pai"].mean()),
        "lai_mean": float(df["lai"].mean()),
        "terrain": {
            "dtm_relief_m_mean": float(df["dtm_relief_m"].mean()),
            "dtm_relief_m_max": float(df["dtm_relief_m"].max()),
            "slope_deg_mean": float(df["slope_deg"].mean()),
            "slope_deg_max": float(df["slope_deg"].max()),
            "n_nodata_dtm_total": int(df["n_nodata_dtm"].sum()),
            "corr_relief_vs_gap": PG._safe_corr(df["dtm_relief_m"], df["gap_fraction"]),
            "corr_relief_vs_lai": PG._safe_corr(df["dtm_relief_m"], df["lai"]),
        },
    }
    df.to_csv(part / "predictions_per_sample.csv", index=False)
    per_lt = (df.groupby(["lt", "date"], as_index=False)
                .agg(model_LAI=("lai", "mean"), pai=("pai", "mean"),
                     pai_eff=("pai_eff", "mean"), gap_fraction=("gap_fraction", "mean"),
                     scan_zenith_deg=("scan_zenith_deg", "mean"), k=("k", "mean"),
                     n_points=("n_total", "sum")))
    per_lt["model_LAI_std"] = 0.0          # one plot per (lt, date): no spread to report
    per_lt["n_samples"] = 1
    per_lt.to_csv(part / "predictions_per_lt_date.csv", index=False)

    # ---- the scoring (--plots-only: _score_and_plot on the CSV read back) -------------
    per_lt = pd.read_csv(part / "predictions_per_lt_date.csv")
    gt = shortterm_frame(ctx, group, keep_lt)
    interp = ev.get("ground_truth_interpolation") or {}
    if bool(interp.get("enabled", False)):
        mg = interp.get("max_gap_days")
        merged = E.interpolate_ground_truth_to_model_dates(
            per_lt, gt, extrapolate=bool(interp.get("extrapolate", False)),
            max_gap_days=float(mg) if mg is not None else None)
        join = "interpolated"
    else:
        merged = E.merge_with_ground_truth(per_lt, gt)
        join = "strict inner join"
    merged.to_csv(part / "predictions_vs_groundtruth.csv", index=False)
    outer = E.outer_merge_with_ground_truth(per_lt, gt)
    outer.to_csv(part / "predictions_vs_groundtruth_outer.csv", index=False)
    plots = part / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    title = _title(m.bundle.name, group, ctx, identity)     # --plots-only: the bundle's name
    E.plot_temporal_per_lt(outer, plots, exp_name=title)
    E.plot_temporal_combined(outer, plots, exp_name=title)
    (E.plot_scatter if keep_lt else _plot_scatter_lt_unscored)(merged, plots, exp_name=title)
    E.plot_residuals(merged, plots, exp_name=title)
    out = E.summarize(merged)
    out["join"] = join
    out["n_rows"] = int(len(merged))
    out["longterm_dhp"] = None             # its place in the file; the HDHP stage fills it
    summary.update(out)

    # ---- HDHP track (the rescore of the stored predictions) --------------------------
    _hdhp_stage(m, group, part, ctx, summary, gt,
                _title(_rescore_name(m, src[0]), group, ctx, identity))
    if group == "mixed_coniferous":
        for f in MIXED_EXTRA[m.kind]:
            shutil.copy2(MIXED_ROOT / m.key / f, part / f)
    return summary


# --------------------------------------------------------------------------- #
# summary block, README                                                        #
# --------------------------------------------------------------------------- #
def _offsets(ctx: Context) -> dict:
    s = ctx.seasons.set_index("season")["mean"]
    return {"hdhp_mean_deciduous_leaf_off_minimum": {str(k): float(v) for k, v in s.items()},
            "dhp_mean_deciduous_on_reference_date": float(ctx.st_info["mean"]),
            "dhp_reference_date": ctx.st_info["reference_date"]}


def reference_rules(ctx: Context, group: str) -> dict:
    seasons = ", ".join(
        f"{r['mean']:.3f} in {r['season']}"
        + (f" (the {r['carried_from']} value, no leaf-off yet)" if r["carried_from"] else "")
        for _, r in ctx.seasons.iterrows())
    hd_dec = (f"deciduous traps: the paper's woody-corrected series, "
              f"{Path(str(ctx.lt_cfg['csv'])).name}, as it is (woody_subtract: false)")
    hd_con = ("mixed/coniferous traps: plant area of the same file minus the MEAN leaf-off "
              "minimum of the 15 deciduous traps of the same season (" + seasons + "; the "
              "minima from ECOSENSE_PAI_NEW.csv), clipped at 0")
    dhp_dec = (f"deciduous traps: each trap's own DHP-LAI on {ctx.st_info['reference_date']} "
               f"subtracted (eval.dhp_offleaf_subtract), clipped at 0")
    dhp_con = (f"mixed/coniferous traps: the mean DHP-LAI of the 15 deciduous traps on "
               f"{ctx.st_info['reference_date']} ({ctx.st_info['mean']:.3f}) subtracted, "
               f"clipped at 0")
    lt_txt = ("not scored: needle litter is not converted to leaf area, so at the "
              "mixed/coniferous traps LT-LAI sees only the broadleaf part; LTLAI is NaN in "
              "every row of this folder (as in runs/summary/exp14_17/trap_groups/"
              f"{TG_GROUP[group]}/), the deciduous traps' LT-LAI is in ../deciduous/")
    if group == "deciduous":
        return {"HDHP": hd_dec, "DHP": dhp_dec, "LT": "the litter-trap LAI, scored"}
    if group == "mixed_coniferous":
        return {"HDHP": hd_con, "DHP": dhp_con, "LT": lt_txt}
    return {"HDHP": f"{hd_dec}; {hd_con}", "DHP": f"{dhp_dec}; {dhp_con}", "LT": lt_txt}


def trap_group_block(m: TG.Method, group: str, ctx: Context) -> dict:
    traps = traps_of(ctx, group)
    return {
        "name": group,
        "label": GROUP_LABEL[group],
        "traps": traps,
        "n_traps": len(traps),
        "reference_rules": reference_rules(ctx, group),
        "woody_offsets": _offsets(ctx),
        "source_predictions": [str(d.relative_to(REPO)) for d in source_dirs(m, group)],
        "references_from": "scripts/make_table_trap_groups.py (hdhp_reference, "
                           "shortterm_reference), as in runs/summary/exp14_17/trap_groups/",
        "paper_scores": f"runs/summary/exp14_17/trap_groups/results_groups_long.csv "
                        f"(model {m.key}, trap_group {TG_GROUP[group]}, woody_variant "
                        f"'mean (primary)')",
        "calibrated_hdhp": "longterm_dhp.model_vs_HDHP (HDHPLAI) is fitted on this group by "
                           "the CLI's calibration; provenance only, not used in the paper",
        "generator": SCRIPT,
        "generator_md5": ctx.script_md5,
        "git_commit": ctx.git,
        "generated": ctx.stamp,
    }


def _fmt(v, d=3) -> str:
    return "n/a" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.{d}f}"


def _score_rows(summary: dict, group: str) -> list[str]:
    rows = []
    hd = ((summary.get("longterm_dhp") or {}).get("uncalibrated") or {})
    for name, blk, n_traps in (
            ("HDHP-LAI (main text)", hd.get("model_vs_HDHP") or {},
             len((hd.get("per_lt") or {}))),
            ("DHP-LAI (appendix)", summary.get("model_vs_DHPLAI") or {},
             sum(1 for v in (summary.get("per_lt") or {}).values()
                 if ((v.get("model_vs_DHPLAI") or {}).get("n") or 0) > 0)),
            ("LT-LAI (appendix)", summary.get("model_vs_LTLAI") or {},
             sum(1 for v in (summary.get("per_lt") or {}).values()
                 if ((v.get("model_vs_LTLAI") or {}).get("n") or 0) > 0))):
        if not blk.get("n"):
            rows.append(f"| {name} | 0 | 0 | not scored | | | | |")
            continue
        rows.append(f"| {name} | {blk['n']} | {n_traps} | {_fmt(blk.get('r2'))} | "
                    f"{_fmt(blk.get('fit_r2'))} | {_fmt(blk.get('mae'))} | "
                    f"{_fmt(blk.get('bias'))} | {_fmt(blk.get('pearson_r'))} |")
    return rows


def readme_text(m: TG.Method, group: str, ctx: Context, summary: dict, files: list[str]) -> str:
    traps = traps_of(ctx, group)
    rel = m.bundle.relative_to(REPO)
    out = [MARKER, "",
           f"# ECOSENSE evaluation, {GROUP_LABEL[group]} ({len(traps)}): {m.label} ({m.key})",
           "", f"Traps: {' '.join(traps)}", ""]
    if group == "deciduous":
        out += [f"Byte-identical copies (`shutil.copy2`: content and modification times) of the "
                f"evaluation files of the bundle one level up, `{rel}/`, which holds these 15 "
                f"traps. That is the paper's deciduous evaluation. The originals stay where they "
                f"are, because the paper's scripts read them; this folder only puts the three "
                f"trap groups side by side.", "",
                f"Copied by `{SCRIPT}` on {ctx.stamp[:10]} (git {ctx.git[:10]}).", ""]
    else:
        src = " and ".join(f"`{d.relative_to(REPO)}/`" for d in source_dirs(m, group))
        out += [f"The evaluation of this method for {GROUP_LABEL[group]}, in the file set and "
                f"formats of the bundle's own evaluation (`../deciduous/`, the 15 deciduous "
                f"traps). No inference was run: the predictions are the stored ones from {src}.",
                ""]
    out += ["## Scores (from `summary.json` in this folder)", "",
            "| reference | pairs | traps | R²(1:1) | R²(fit) | MAE | bias | Pearson r |",
            "|---|---:|---:|---:|---:|---:|---:|---:|", *_score_rows(summary, group), "",
            "HDHP-LAI = `summary.json[\"longterm_dhp\"][\"uncalibrated\"][\"model_vs_HDHP\"]`, "
            "DHP-LAI = `summary.json[\"model_vs_DHPLAI\"]`, LT-LAI = "
            "`summary.json[\"model_vs_LTLAI\"]`. MAE and bias in LAI units, bias = prediction "
            "minus reference.", ""]
    rules = reference_rules(ctx, group)
    out += ["## References", "",
            f"- **HDHP-LAI:** {rules['HDHP']}.",
            f"- **DHP-LAI:** {rules['DHP']}.",
            f"- **LT-LAI:** {rules['LT']}.",
            "- The calibrated HDHP track (`HDHPLAI`, `longterm_dhp.model_vs_HDHP`, "
            "`predictions_vs_harmonized_dhp.csv`) is the CLI's slope calibration fitted on this "
            "folder's traps. It is kept for provenance and is not used in the paper.", ""]
    if group != "deciduous":
        out += ["## How it was made", "",
                f"- **Code:** `{SCRIPT}`, a port of the post-inference part of "
                "`ml-lidar-lai-ecosense-evaluate` "
                + ("(for the gap fraction: `scripts/run_plot_gap_baseline.py` and its "
                   "`--plots-only` scoring) " if m.kind == "plot_gap" else "")
                + "plus the HDHP rescore of the stored predictions, calling the "
                "evaluation's own functions (`validation.eval`, the CLI's `_run_longterm_track`). "
                "It reproduces the bundle's own 15-trap evaluation from the stored files "
                "(identity test). One change: the LT-LAI panel of "
                "`plots/scatter_calibration.png` says \"not scored\", because the original "
                "figure function cannot draw a reference without values.",
                "- **References:** the paper's trap-group references, built with "
                "`scripts/make_table_trap_groups.py`. The scores reproduce "
                f"`runs/summary/exp14_17/trap_groups/results_groups_long.csv` (model "
                f"`{m.key}`, trap_group `{TG_GROUP[group]}`, woody_variant `mean (primary)`); "
                "summary.json[\"trap_group\"] records the rules and offsets.",
                "- **Settings:** the bundle's evaluation settings (date window, interpolation, "
                "crown buffer); the HDHP track uses `configs/ecosense.yaml` "
                "`eval.longterm_dhp` (recorded in `summary.json[\"longterm_dhp\"]`), as the "
                "bundle's own HDHP files."]
        if m.kind == "plot_gap":
            if group == "mixed_coniferous":
                out.append("- **Configuration:** `ecosense_config_generated.yaml` and "
                           "`provenance.json` are those of the 9-trap inversion; "
                           "the gap-fraction bundle itself stores no configuration.")
            else:
                out.append("- **Configuration:** none, like the bundle; the inversion's "
                           "parameters are in `summary.json[\"provenance\"]`. `n_failed` and "
                           "`wall_time_s` add up the 15-trap and the 9-trap runs; `cubes_root` "
                           "lists both mounts of the same cubes.")
        elif group == "mixed_coniferous":
            out.append("- **Configuration:** `ecosense_config_resolved.yaml` and "
                       "`provenance.json` are those of the 9-trap inference run; "
                       "their absolute paths still name the location it ran from.")
        else:
            out.append("- **Configuration:** `ecosense_config_resolved.yaml` is the bundle's "
                       "(15-trap) resolved config with `eval.litter_traps` replaced by the 24 "
                       "traps. Like the bundle's own, its `eval.longterm_dhp.csv` still names "
                       "the HDHP file of the inference run; the HDHP files here use "
                       "`summary.json[\"longterm_dhp\"][\"csv\"]`. `summary.json[\"provenance\"]` "
                       "is the 9-trap run's with `n_sample_files` of both runs. Its "
                       "`ground_truth_csv` and the config's `eval.ground_truth_csv` keep the path "
                       "of the inference run; the references were read from "
                       "`data/validation/ecosense/reference/`.")
        out += [f"- **Generated:** {ctx.stamp[:10]} (git {ctx.git[:10]}).", ""]
    out += ["## Files", ""] + [f"- `{f}`" for f in files] + [""]
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# checks of a written group                                                    #
# --------------------------------------------------------------------------- #
def _md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_state(root: Path, skip: set[str]) -> dict:
    """{relative path: (md5, size, mtime_ns)} of every file under root, and every
    directory (None), except the top-level entries named in skip."""
    out: dict = {}
    if not root.exists():
        return out
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if rel.parts[0] in skip:
            continue
        if p.is_symlink() or p.is_file():
            st = p.lstat()
            out[str(rel)] = (_md5(p) if p.is_file() else "symlink", st.st_size, st.st_mtime_ns)
        else:
            out[str(rel)] = None
    return out


def _diff_states(a: dict, b: dict) -> list[str]:
    return ([f"changed {k}" for k in a if k in b and a[k] != b[k]]
            + [f"vanished {k}" for k in a if k not in b]
            + [f"appeared {k}" for k in b if k not in a])


def expected_files(m: TG.Method, group: str) -> set[str]:
    if group == "deciduous":
        names = {p.name for p in m.bundle.iterdir() if p.is_file() and not p.name.startswith(".")}
        plots = {f"plots/{p.name}" for p in (m.bundle / "plots").iterdir() if p.is_file()}
        return names | plots | {"README.md"}
    files = set(PLOT_GAP_FILES if m.kind == "plot_gap" else LEARNED_FILES)
    plots = {f"plots/{n}" for n in (PLOT_GAP_PLOTS if m.kind == "plot_gap" else LEARNED_PLOTS)}
    extra = set(MIXED_EXTRA[m.kind]) if group == "mixed_coniferous" else set()
    return files | plots | extra | {"README.md"}


def _files_in(d: Path) -> set[str]:
    return {str(p.relative_to(d)) for p in d.rglob("*") if p.is_file() or p.is_symlink()}


def _data_lines(p: Path) -> tuple[str, list[str]]:
    lines = p.read_text().splitlines()
    return lines[0], lines[1:]


def verify_group(m: TG.Method, group: str, d: Path, ctx: Context, summary: dict | None) -> dict:
    """Checks of a written group folder before it is renamed into place."""
    rep: dict = {}
    got, want = _files_in(d), expected_files(m, group)
    if got != want:
        raise Refused(f"{m.key}/{group}: files {sorted(got ^ want)} differ from the expected set")
    if group == "deciduous":
        for f in sorted(want - {"README.md"}):
            a, b = m.bundle / f, d / f
            if _md5(a) != _md5(b) or a.stat().st_mtime_ns != b.stat().st_mtime_ns:
                raise Refused(f"{m.key}/deciduous/{f} is not an exact copy")
        rep["copies"] = len(want) - 1
        return rep
    srcs = source_dirs(m, group)
    # predictions, line by line against the stored ones
    for name, key in (("predictions_per_sample.csv", "sample_id" if m.kind != "plot_gap" else None),
                      ("predictions_per_lt_date.csv", None)):
        head, lines = _data_lines(d / name)
        src_lines = []
        for s in srcs:
            h, ls = _data_lines(s / name)
            if h != head:
                raise Refused(f"{m.key}/{group}/{name}: header differs from {s}")
            src_lines += ls
        if sorted(lines) != sorted(src_lines):
            raise Refused(f"{m.key}/{group}/{name}: rows differ from the stored predictions")
        rep[name] = f"{len(lines)} rows identical to the stored ones"
    pld = pd.read_csv(d / "predictions_per_lt_date.csv")
    if sorted(pld["lt"].unique()) != sorted(traps_of(ctx, group)):
        raise Refused(f"{m.key}/{group}: wrong traps in predictions_per_lt_date.csv")
    if m.kind != "plot_gap":
        z = np.load(d / "predictions_profile.npz", allow_pickle=True)
        ref = {}
        for s in srcs:
            zs = np.load(s / "predictions_profile.npz", allow_pickle=True)
            ref.update({(str(a), str(b)): p for a, b, p in zip(zs["lt"], zs["date"],
                                                               zs["model_profile"])})
        mine = {(str(a), str(b)): p for a, b, p in zip(z["lt"], z["date"], z["model_profile"])}
        if mine.keys() != ref.keys() or any(not np.array_equal(mine[k], ref[k]) for k in ref) \
                or z["model_profile"].dtype != np.float32:
            raise Refused(f"{m.key}/{group}: predictions_profile.npz differs from the stored ones")
        rep["predictions_profile.npz"] = f"{len(mine)} profiles identical"
    rep["paper"] = check_against_paper(m, group, summary)
    return rep


def _printed_ok(a, b, sig: int = 6) -> bool:
    """a agrees with b, which was printed with %.{sig}g, up to make_table_trap_groups'
    own tolerance |a - b| / max(1, |b|) <= TOL (1e-6). That tolerance covers the CLI's
    float32 short-term predictions against the float64 ones the paper's CSV holds; the
    bundles pass it the same way (make_table_trap_groups.verify)."""
    if a is None or b is None or (isinstance(b, float) and math.isnan(b)):
        return (a is None or (isinstance(a, float) and math.isnan(a))) and \
            (b is None or (isinstance(b, float) and math.isnan(b)))
    a, b = float(a), float(b)
    half_unit = 0.0 if b == 0.0 else 0.5 * 10 ** (math.floor(math.log10(abs(b))) - (sig - 1))
    return abs(a - b) <= half_unit * (1 + 1e-9) + TG.TOL * max(1.0, abs(b))


def check_against_paper(m: TG.Method, group: str, summary: dict) -> dict:
    """The group's scores against runs/summary/exp14_17/trap_groups/results_groups_long.csv."""
    res = pd.read_csv(PAPER_DIR / "results_groups_long.csv")
    res = res[(res["model"] == m.key) & (res["trap_group"] == TG_GROUP[group])
              & (res["woody_variant"] == "mean (primary)")]
    targets = {"HDHP": summary["longterm_dhp"]["uncalibrated"]["model_vs_HDHP"],
               "DHP": summary["model_vs_DHPLAI"]}
    if group == "deciduous":
        targets["LT"] = summary["model_vs_LTLAI"]
    out = {}
    for t, mine in targets.items():
        row = res[res["target"] == t]
        if len(row) != 1:
            raise Refused(f"{m.key}/{group}: no paper row for {t}")
        row = row.iloc[0]
        bad = [k for k in RAW_KEYS if not _printed_ok(mine.get(k), row[k])]
        if bad:
            raise Refused(f"{m.key}/{group} {t}: {bad} differ from results_groups_long.csv")
        out[t] = f"{len(RAW_KEYS)} metrics agree at the printed precision"
    if group != "deciduous" and summary["model_vs_LTLAI"]["n"] != 0:
        raise Refused(f"{m.key}/{group}: LT-LAI was scored")
    return out


# --------------------------------------------------------------------------- #
# one bundle                                                                   #
# --------------------------------------------------------------------------- #
def target_of(m: TG.Method, mirror: Path | None) -> Path:
    if mirror is None:
        return m.bundle
    # resolved, so a symlink inside the mirror cannot lead back into the repository
    return _outside_repo(mirror / m.bundle.relative_to(REPO), "mirror target")


def own_output(d: Path, m: TG.Method, group: str, *, partial: bool = False) -> bool:
    """True when d holds nothing but files this script writes for (m, group), and (unless
    partial) its README.md carries the marker."""
    if not d.is_dir() or d.is_symlink():
        return False
    extra = _files_in(d) - expected_files(m, group)
    if extra:
        return False
    if partial:
        return True
    readme = d / "README.md"
    return readme.is_file() and readme.read_text().splitlines()[:1] == [MARKER]


def preflight(m: TG.Method, groups: list[str], mirror: Path | None, force: bool) -> dict:
    """Per group: 'new', 'replace' (--force, own output) or the reason it is refused."""
    t = target_of(m, mirror)
    plan = {}
    for g in groups:
        final, part, old = t / g, t / f".{g}.part", t / f".{g}.old"
        if old.exists():
            plan[g] = f"REFUSED: {old} is left over from an interrupted replacement; inspect it"
        elif final.exists() or final.is_symlink():
            if not force:
                plan[g] = f"REFUSED: {final} exists (--force replaces it if this script wrote it)"
            elif own_output(final, m, g):
                plan[g] = "replace"
            else:
                plan[g] = f"REFUSED: {final} was not written by this script; not touched"
        elif part.exists() and not own_output(part, m, g, partial=True):
            plan[g] = f"REFUSED: {part} holds files this script does not write"
        else:
            plan[g] = "new"
    return plan


def write_group(m: TG.Method, group: str, part: Path, ctx: Context, *,
                identity: bool = False) -> dict:
    """Write one group folder into part (a fresh directory); returns its summary."""
    part.mkdir(parents=True)
    if group == "deciduous" and not identity:
        for p in sorted(m.bundle.iterdir()):
            if p.is_file() and not p.name.startswith("."):
                shutil.copy2(p, part / p.name)
        (part / "plots").mkdir()
        for p in sorted((m.bundle / "plots").iterdir()):
            if p.is_file():
                shutil.copy2(p, part / "plots" / p.name)
        summary = json.loads((m.bundle / "summary.json").read_text())
    else:
        writer = write_plot_gap_group if m.kind == "plot_gap" else write_learned_group
        summary = writer(m, group, part, ctx, identity=identity)
        summary["trap_group"] = trap_group_block(m, group, ctx)
        (part / "summary.json").write_text(json.dumps(summary, indent=2,
                                                      default=E._json_default))
    if identity:
        (part / "README.md").write_text(
            f"{MARKER}\n\nIdentity test of {SCRIPT}: the 15-trap evaluation of "
            f"`{m.bundle.relative_to(REPO)}/` regenerated from its stored files with the "
            f"mixed/all code path (group deciduous, LT-LAI kept). Not a copy.\n")
        return summary
    files = sorted(_files_in(part) | {"README.md"})
    (part / "README.md").write_text(readme_text(m, group, ctx, summary, files))
    return summary


_LOCKS: list[int] = []


def _lock(t: Path, m: TG.Method) -> None:
    """One run per bundle at a time: an exclusive flock on the target directory itself (no
    lock file is created), held until this process exits."""
    import fcntl
    fd = os.open(t, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        raise Refused(f"{m.key}: another run is writing into {t}; not touched")
    _LOCKS.append(fd)


def process_bundle(m: TG.Method, groups: list[str], ctx: Context, mirror: Path | None,
                   force: bool) -> dict:
    t = target_of(m, mirror)
    t.mkdir(parents=True, exist_ok=True)
    _lock(t, m)                          # before anything below can touch t
    plan = preflight(m, groups, mirror, force)
    if any(v.startswith("REFUSED") for v in plan.values()):
        raise Refused(f"{m.key}: " + "; ".join(f"{g}: {v}" for g, v in plan.items()))
    skip = set()
    for g in groups:
        skip |= {g, f".{g}.part", f".{g}.old"}
    guards = [m.bundle] + ([t] if t != m.bundle else [])
    before = {str(r): tree_state(r, skip if r == t else set()) for r in guards}
    rep: dict = {"bundle": str(m.bundle.relative_to(REPO)), "target": str(t), "groups": {}}
    for g in groups:
        t0 = time.time()
        final, part, old = t / g, t / f".{g}.part", t / f".{g}.old"
        if part.exists():
            log.warning("%s: removing the unfinished %s of an earlier run", m.key, part)
            shutil.rmtree(part)
        summary = write_group(m, g, part, ctx)
        checks = verify_group(m, g, part, ctx, summary)
        if final.exists() or final.is_symlink():
            # it may have appeared or changed since the plan: replace only own output (--force)
            if plan[g] != "replace" or not own_output(final, m, g):
                raise Refused(f"{m.key}: {final} appeared or changed during the run; not touched "
                              f"(this run's {g} folder is left in {part})")
            final.rename(old)
            part.rename(final)
            shutil.rmtree(old)
            action = "replaced"
        else:
            part.rename(final)
            action = "written"
        rep["groups"][g] = {"action": action, "seconds": round(time.time() - t0, 1),
                            "checks": checks}
        print(f"  {m.key:8s} {g:17s} {action:8s} {time.time() - t0:6.1f} s", flush=True)
    after = {str(r): tree_state(r, skip if r == t else set()) for r in guards}
    for r in before:
        diff = _diff_states(before[r], after[r])
        if diff:
            raise Refused(f"{m.key}: pre-existing content of {r} changed: {diff[:10]}")
    rep["guard"] = {r: f"{sum(v is not None for v in before[r].values())} files unchanged"
                    for r in before}
    return rep


# --------------------------------------------------------------------------- #
# identity test                                                                #
# --------------------------------------------------------------------------- #
def _cmp_json(a, b, path="", tol=1e-9, out=None, skip=("trap_group",)):
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        ka = [k for k in a if not (path == "" and k in skip)]
        if set(ka) != set(b):
            out.append(f"{path or '/'}: keys {sorted(set(ka) ^ set(b))}")
        for k in ka:
            if k in b:
                _cmp_json(a[k], b[k], f"{path}/{k}", tol, out, skip)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            _cmp_json(x, y, f"{path}[{i}]", tol, out, skip)
    elif isinstance(a, bool) or isinstance(b, bool) or a is None or b is None \
            or isinstance(a, str) or isinstance(b, str):
        if a != b:
            out.append(f"{path}: {a!r} vs {b!r}")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if not (a == b or abs(a - b) <= tol * max(abs(a), abs(b))):
            out.append(f"{path}: {a!r} vs {b!r} (rel {abs(a - b) / max(abs(a), abs(b)):.2e})")
    elif a != b:
        out.append(f"{path}: {a!r} vs {b!r}")
    return out


def _max_rel_json(a, b, path="", skip=("trap_group",)) -> float:
    if isinstance(a, dict) and isinstance(b, dict):
        return max([_max_rel_json(a[k], b[k], k) for k in a
                    if k in b and not (path == "" and k in skip)] or [0.0])
    if isinstance(a, list) and isinstance(b, list):
        return max([_max_rel_json(x, y) for x, y in zip(a, b)] or [0.0])
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) \
            and not isinstance(a, bool) and not isinstance(b, bool) and a != b:
        return abs(a - b) / max(abs(a), abs(b))
    return 0.0


def _cmp_csv(a: Path, b: Path) -> dict:
    if a.read_bytes() == b.read_bytes():
        return {"identical": True}
    x = pd.read_csv(a, float_precision="round_trip")
    y = pd.read_csv(b, float_precision="round_trip")
    r = {"identical": False, "shape": [list(x.shape), list(y.shape)],
         "columns_equal": list(x.columns) == list(y.columns)}
    if x.shape == y.shape and r["columns_equal"]:
        cols = {}
        for c in x.columns:
            if pd.api.types.is_numeric_dtype(x[c]) and pd.api.types.is_numeric_dtype(y[c]):
                u, v = x[c].to_numpy(float), y[c].to_numpy(float)
                nan_same = bool((np.isnan(u) == np.isnan(v)).all())
                ok = ~np.isnan(u) & ~np.isnan(v)
                d = np.abs(u[ok] - v[ok])
                rel = d / np.maximum(np.abs(v[ok]), 1e-300)
                if d.size and (d.max() > 0 or not nan_same):
                    cols[c] = {"max_abs": float(d.max()), "max_rel": float(rel.max()),
                               "n_diff": int((d > 0).sum()), "nan_pattern_equal": nan_same}
                elif not nan_same:
                    cols[c] = {"nan_pattern_equal": False}
            else:
                n = int((x[c].astype(str) != y[c].astype(str)).sum())
                if n:
                    cols[c] = {"n_diff": n}
        r["differing_columns"] = cols
        la, lb = a.read_text().splitlines(), b.read_text().splitlines()
        first = next((i for i, (p, q) in enumerate(zip(la, lb)) if p != q), None)
        if first is not None:
            r["first_diff_line"] = [first + 1, la[first][:200], lb[first][:200]]
    return r


def _cmp_png(a: Path, b: Path) -> dict:
    if a.read_bytes() == b.read_bytes():
        return {"identical": True, "pixels_identical": True}
    from PIL import Image
    x = np.asarray(Image.open(a).convert("RGBA"))
    y = np.asarray(Image.open(b).convert("RGBA"))
    if x.shape != y.shape:
        return {"identical": False, "pixels_identical": False,
                "shape": [list(x.shape), list(y.shape)]}
    diff = (x != y).any(axis=2)
    return {"identical": False, "pixels_identical": bool(not diff.any()),
            "n_pixels_differ": int(diff.sum()), "n_pixels": int(diff.size),
            "max_channel_diff": int(np.abs(x.astype(int) - y.astype(int)).max())}


def _cmp_npz(a: Path, b: Path) -> dict:
    x, y = np.load(a, allow_pickle=True), np.load(b, allow_pickle=True)
    r = {"files": [sorted(x.files), sorted(y.files)]}
    r["arrays_equal"] = sorted(x.files) == sorted(y.files) and all(
        x[k].dtype == y[k].dtype and x[k].shape == y[k].shape and np.array_equal(x[k], y[k])
        for k in x.files)
    return r


def compare_with_bundle(bundle: Path, regen: Path) -> dict:
    """The bundle's own evaluation files (top level and plots/) against a regeneration."""
    files = sorted([p.name for p in bundle.iterdir() if p.is_file()]
                   + [f"plots/{p.name}" for p in (bundle / "plots").iterdir() if p.is_file()])
    rep = {"bundle": str(bundle), "regenerated": str(regen), "files": {}, "ok": True}
    for f in files:
        a, b = bundle / f, regen / f
        if not b.exists():
            rep["files"][f] = {"missing": True}
            rep["ok"] = False
            continue
        if f.endswith(".csv"):
            r = _cmp_csv(a, b)
            ok = r["identical"]
        elif f.endswith(".json"):
            ja, jb = json.loads(_current_ref(b.read_text())), json.loads(_current_ref(a.read_text()))
            diffs = _cmp_json(ja, jb)
            r = {"n_diffs": len(diffs), "diffs": diffs[:20],
                 "max_rel_dev": _max_rel_json(ja, jb),
                 "key_order_equal": [k for k in ja if k != "trap_group"] == list(jb)}
            ok = not diffs
        elif f.endswith(".npz"):
            r = _cmp_npz(a, b)
            ok = r["arrays_equal"]
        elif f.endswith(".png"):
            r = _cmp_png(a, b)
            ok = r["pixels_identical"]
        else:
            r = {"identical": a.read_bytes() == b.read_bytes()}
            ok = r["identical"]
        r["ok"] = bool(ok)
        rep["files"][f] = r
        rep["ok"] &= bool(ok)
    rep["extra_files"] = sorted(_files_in(regen) - set(files))
    return rep


def identity_test(methods: list[TG.Method], out_root: Path, ctx: Context) -> int:
    out_root.mkdir(parents=True, exist_ok=True)
    summary = {}
    for m in methods:
        _, ev = bundle_settings(m, ctx)
        check_pipeline_references(ctx, ev)
        d = out_root / m.key
        if d.exists():
            raise Refused(f"{d} exists; the identity test writes a fresh folder")
        t0 = time.time()
        s = write_group(m, "deciduous", d, ctx, identity=True)
        rep = compare_with_bundle(m.bundle, d)
        rep["seconds"] = round(time.time() - t0, 1)
        rep["paper"] = check_against_paper(m, "deciduous", s)
        (out_root / f"{m.key}.identity.json").write_text(json.dumps(rep, indent=2))
        bad = {f: r for f, r in rep["files"].items() if not r["ok"]}
        summary[m.key] = {"ok": rep["ok"], "n_files": len(rep["files"]),
                          "not_identical": sorted(bad), "seconds": rep["seconds"]}
        print(f"  {m.key:8s} {'IDENTICAL' if rep['ok'] else 'DIFFERS'}  "
              f"{len(rep['files'])} files, {len(bad)} differ {sorted(bad)}  "
              f"({rep['seconds']:.0f} s)", flush=True)
    (out_root / "identity_summary.json").write_text(json.dumps(summary, indent=2))
    n_ok = sum(v["ok"] for v in summary.values())
    print(f"\n{n_ok}/{len(summary)} bundles reproduced; reports in {out_root}")
    return 0 if n_ok == len(summary) else 1


# --------------------------------------------------------------------------- #
def _outside_repo(p: Path, what: str) -> Path:
    p = p.resolve()
    if p == REPO or REPO in p.parents:
        raise Refused(f"{what} {p} is inside the repository; use a folder outside it")
    return p


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=None, metavar="KEY",
                    help=f"method keys (default: all {len(TG.METHODS)}: "
                         f"{' '.join(m.key for m in TG.METHODS)})")
    ap.add_argument("--groups", nargs="+", default=list(GROUPS), choices=GROUPS)
    ap.add_argument("--mirror-root", default=None, metavar="DIR",
                    help="write into DIR/<bundle path relative to the repo>/<group>/ instead of "
                         "the bundles (tests); DIR must be outside the repository")
    ap.add_argument("--dry-run", action="store_true", help="check the inputs, print the plan, "
                                                           "write nothing")
    ap.add_argument("--force", action="store_true",
                    help="replace a group folder that this script wrote (nothing else)")
    ap.add_argument("--identity-test", default=None, metavar="DIR",
                    help="test only: regenerate each bundle's own 15-trap evaluation into "
                         "DIR/<key>/ with the mixed/all code path and compare")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    keys = list(dict.fromkeys(args.models or [m.key for m in TG.METHODS]))   # no duplicates
    unknown = [k for k in keys if k not in TG.METHOD]
    if unknown:
        raise Refused(f"unknown key(s) {unknown}; known: {' '.join(TG.METHOD)}")
    methods = [TG.METHOD[k] for k in keys]
    groups = [g for g in GROUPS if g in set(args.groups)]
    mirror = _outside_repo(Path(args.mirror_root), "--mirror-root") if args.mirror_root else None

    t0 = time.time()
    ctx = build_context()
    problems = {m.key: check_sources(m, ctx) for m in methods}
    problems = {k: v for k, v in problems.items() if v}
    if problems:
        for k, v in problems.items():
            print(f"{k}: " + "\n    ".join(v))
        raise Refused(f"{len(problems)} method(s) have input problems; nothing written")

    if args.identity_test:
        out = _outside_repo(Path(args.identity_test), "--identity-test")
        print(f"identity test: {len(methods)} bundle(s) -> {out}")
        return identity_test(methods, out, ctx)

    plans = {m.key: preflight(m, groups, mirror, args.force) for m in methods}
    print(f"{len(methods)} bundle(s) x {len(groups)} group(s) "
          f"({' '.join(groups)}) -> {'mirror ' + str(mirror) if mirror else 'the bundles'}")
    for m in methods:
        t = target_of(m, mirror)
        print(f"  {m.key:8s} {m.kind:8s} {t if mirror else m.bundle.relative_to(REPO)}")
        for g in groups:
            print(f"      {g:17s} {plans[m.key][g]}   <- "
                  + ("copies of the bundle" if g == "deciduous"
                     else " + ".join(str(d.relative_to(REPO)) for d in source_dirs(m, g))))
    refused = {k: {g: v for g, v in p.items() if v.startswith("REFUSED")}
               for k, p in plans.items()}
    refused = {k: v for k, v in refused.items() if v}
    if args.dry_run:
        print(f"\ndry run: inputs OK, {sum(len(v) for v in refused.values())} refusal(s); "
              f"nothing written")
        return 1 if refused else 0
    if refused:
        raise Refused(f"refused, nothing written: {json.dumps(refused, indent=2)}")

    report = {"started": ctx.stamp, "mirror_root": str(mirror) if mirror else None,
              "groups": groups, "bundles": {}}
    for m in methods:
        report["bundles"][m.key] = process_bundle(m, groups, ctx, mirror, args.force)
    report["seconds"] = round(time.time() - t0, 1)
    print(f"\n{len(methods)} bundle(s) x {len(groups)} group(s) written and checked in "
          f"{report['seconds']:.0f} s")
    if mirror:
        (mirror / "write_report.json").write_text(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
