"""ECOSENSE items of the LAI viewer: one litter-trap cylinder on one UAV LiDAR flight date.

Item ``eco-<LT>-<YYYY-MM-DD>`` (24 traps x 38 flights = 912 items). Inputs (read-only):

    data/validation/ecosense/cubes_littertraps_ext28/clipped_cubes_YYYY_MM_DD/<LT>_cube.laz
                         (file name: configs/ecosense.yaml ecosense.cube_filename_template)
                         raw merged M1 + M2 returns of the 28 m cube (points, RGB, intensity)
    runs/ecosense_profiles/<key>/profiles_{deciduous,mixed_conifer}.npz
                         per-footprint profile [25] and pred_total of the 14 learned models
    runs/summary/exp21_23/trap_groups/       (the paper's summary, scripts/make_paper_v2.py;
                                              series exp21_23: exp21*, exp22*, exp23*; the gap
                                              fraction and the references)
        predictions_per_lt_date/<key>.csv     the paper's cylinder value (model_LAI)
        all/pairs/plot_gap_{HDHP,DHP}.csv,
        deciduous/pairs/plot_gap_LT.csv       HDHP-LAI / DHP-LAI / LT-LAI at the flight date
        reference/reference_hdhp_long.csv,
        reference/reference_dhp_shortterm.csv campaign dates (interpolated or not)
        reference/trap_groups.csv             canopy group, class, evergreen share
        results_groups_long.csv               calibration coefficients (HDHP-LAI, all traps)
    <cache>/static/ecosense/<LT>.npz|json     date-invariant DTM geometry (ecosense_static.py)

Each model reads its cylinder value and calibration from its series' summary
(``registry.SERIES``); references, campaign dates, trap groups and the gap fraction always
come from the paper's.

Output: ``<cache>/items/eco-<LT>-<date>/`` through ``fmt.ItemWriter`` (FORMAT.md).

Frame: x = E - lt_easting, y = N - lt_northing (EPSG:25832, m), z = Z - z_ref with z_ref
the DTM at the trap. Points: the raw returns of the 22 x 22 m square |x|, |y| <= 11, which
holds all 109 footprint squares of the 10.9 m cylinder. Footprint (ix, iy) is
[-11 + 2 ix, -9 + 2 ix) x [-11 + 2 iy, -9 + 2 iy); its profile bin k spans world Z
[g + 2k, g + 2k + 2), g = the footprint's sample_ground_z_world (the lowest DTM value of
its 6 x 6 m context window).
"""
from __future__ import annotations

import os
import re
import time
import zlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .. import ecosense_static as est
from .. import fmt
from ..config import CELL_M, DATA, DZ_M, NZ, REPO, RUNS
from ..registry import (CALIBRATION_ROW, DATASETS, LAI_CAP_NOTE, LEARNED, MODEL,
                        NO_RETURNS_NOTE, RF_NOTE, SERIES, SUM_NOTE, Model, series_models)
from .base import Progress, Source, no_progress

ECO = DATA / "validation" / "ecosense"
CUBES = ECO / "cubes_littertraps_ext28"
PROFILES = RUNS / "ecosense_profiles"
TG = RUNS / "summary" / "exp21_23" / "trap_groups"     # the paper's (cylinder values: summary_dir)
TRAP_GROUPS = TG / "reference" / "trap_groups.csv"
REF_HDHP_LONG = TG / "reference" / "reference_hdhp_long.csv"
REF_DHP_SHORT = TG / "reference" / "reference_dhp_shortterm.csv"
# key -> (display label, pairs file at flight dates, value column, campaign file, column)
REFERENCES = {
    "HDHP": ("HDHP-LAI", TG / "all" / "pairs" / "plot_gap_HDHP.csv", "HDHP_sub",
             REF_HDHP_LONG, "HDHP_sub"),
    "DHP": ("DHP-LAI", TG / "all" / "pairs" / "plot_gap_DHP.csv", "DHPLAI",
            REF_DHP_SHORT, "DHPLAI"),
    "LT": ("LT-LAI", TG / "deciduous" / "pairs" / "plot_gap_LT.csv", "LTLAI",
           REF_DHP_SHORT, "LTLAI"),
}
GROUP_KEY = {"deciduous": "eco-deciduous", "mixed_conifer": "eco-mixed_conifer"}
# Display names of scripts/make_table_trap_groups.py (GROUP_LABEL, SEASON) and the month
# classes of scripts/make_table_missed_gap.py (SEASON; other months are "transition").
GROUP_TEXT = {"deciduous": "Deciduous", "mixed_conifer": "Mixed/coniferous"}
SEASON = {0: "2024/25", 1: "2025/26", 2: "2026"}
MONTH_CLASS = {5: "May-Sep", 6: "May-Sep", 7: "May-Sep", 8: "May-Sep", 9: "May-Sep",
               12: "Dec-Mar", 1: "Dec-Mar", 2: "Dec-Mar", 3: "Dec-Mar"}
ACQUISITION = ("DJI Zenmuse L2 on a DJI Matrice 300, 60 m above ground, flight lines 13.68 m apart; "
               "two flights per date, merged")
# the acquisition in the paper's words (methods, ECOSENSE survey)
# Data citations of the ECOSENSE groups (catalog groups[].citations, FORMAT.md §3): rows of the
# info panel with a doi.org link, as cited in the paper: the point clouds (a bioRxiv preprint:
# replace the DOI once the journal version is out) and the field LAI (both field methods and the
# data of autumn 2024; the HDHP-LAI series to 2026 is the paper's). A change needs a server
# restart, no prepare.
CITATIONS = (
    {"role": "Point clouds", "text": "Gassilloud, Koch & Goeritz (2026), bioRxiv preprint",
     "doi": "10.64898/2026.09.16.751970"},
    {"role": "Field LAI (methods, data of autumn 2024)",
     "text": "Lotz et al. (2026), Biogeosciences 23, 1949–1963", "doi": "10.5194/bg-23-1949-2026"},
)
# the default layers: the first of these models the item holds (the Feature-MLP first, the
# PointNet++ on the compare view's left half; of the training set, else of the full stand set)
DEFAULT_LAYERS, COMPARE_DEFAULTS = ("exp21d", "exp22d"), ("exp21", "exp22")
ITEM_RE = re.compile(r"^eco-(LT\d{2})-(\d{4}-\d{2}-\d{2})$")
SID_RE = re.compile(r"^(LT\d{2})_(\d{4}-\d{2}-\d{2})__c(\d{3})_(\d{3})$")   # validation/ecosense.py make_samples_for_cube
HALF = est.SQUARE_HALF
CACHE_POINT_BYTES = 14          # uint16 x, y, z (6) + height + rgb (3) + intensity + 2 returns + ground


def item_id(lt: str, date: str) -> str:
    return f"eco-{lt}-{date}"


def parse_item_id(iid: str) -> tuple[str, str]:
    m = ITEM_RE.match(iid)
    if m is None:
        raise KeyError(f"not an ECOSENSE item id: {iid!r}")
    return m.group(1), m.group(2)


def cube_template() -> str:
    """configs/ecosense.yaml ecosense.cube_filename_template (``{lt}_cube.laz``)."""
    return str(est.eco_config()["ecosense"].get("cube_filename_template") or "{lt}_cube.laz")


def las_path(lt: str, date: str) -> Path:
    """The cube file (LAZ or LAS, as the config names it)."""
    return CUBES / f"clipped_cubes_{date.replace('-', '_')}" / cube_template().format(lt=lt)


def rel(p: Path | str) -> str:
    """Repo-relative path for provenance (absolute if outside the repo)."""
    p = Path(p)
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


def git_commit(repo: Path = REPO) -> str | None:
    """HEAD commit read from .git files (no git command)."""
    try:
        head = (repo / ".git" / "HEAD").read_text().strip()
        if not head.startswith("ref: "):
            return head
        ref = head[5:]
        p = repo / ".git" / ref
        if p.is_file():
            return p.read_text().strip()
        for line in (repo / ".git" / "packed-refs").read_text().splitlines():
            if line.endswith(" " + ref):
                return line.split()[0]
    except OSError:
        pass
    return None


# --------------------------------------------------------------------------- #
# Index tables (cheap; cached for the process)                                #
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def trap_table() -> pd.DataFrame:
    """lt -> group ('deciduous' | 'mixed_conifer'), canopy class, evergreen_share."""
    t = pd.read_csv(TRAP_GROUPS, dtype={"lt": str, "group": str, "canopy": str})
    return t.set_index("lt")


@lru_cache(maxsize=1)
def flight_cubes() -> dict[tuple[str, str], tuple[Path, int]]:
    """(lt, date) -> (cube path, points in its header) for every raw cube on disk (empty without the data)."""
    import laspy
    out = {}
    if not CUBES.is_dir():
        return out
    pre, _, post = cube_template().partition("{lt}")
    name_re = re.compile("^" + re.escape(pre) + r"(LT\d{2})" + re.escape(post) + "$")
    for d in os.scandir(CUBES):
        m = re.match(r"^clipped_cubes_(\d{4})_(\d{2})_(\d{2})$", d.name)
        if not (m and d.is_dir()):
            continue
        date = "-".join(m.groups())
        for f in os.scandir(d.path):
            m = name_re.match(f.name)
            if m:
                with open(f.path, "rb") as fh:
                    n = int(laspy.LasHeader.read_from(fh).point_count)
                out[(m.group(1), date)] = (Path(f.path), n)
    return out


@lru_cache(maxsize=1)
def reference_values() -> dict[str, dict[tuple[str, str], float]]:
    """key -> {(lt, date): value at the flight date} (pairs files; NaN rows were dropped)."""
    out = {}
    for key, (_, path, col, _, _) in REFERENCES.items():
        d = pd.read_csv(path, dtype={"lt": str, "date": str})
        out[key] = {(a, b): float(v) for a, b, v in zip(d["lt"], d["date"], d[col])
                    if np.isfinite(v)}
    return out


@lru_cache(maxsize=1)
def campaign_dates() -> dict[str, dict[str, set[str]]]:
    """key -> {lt: campaign dates with a value}: a flight on one of them is not interpolated."""
    out = {}
    for key, (_, _, _, path, col) in REFERENCES.items():
        d = pd.read_csv(path, dtype={"lt": str, "date": str})
        d = d[np.isfinite(d[col].to_numpy(np.float64))]
        out[key] = {lt: set(g["date"]) for lt, g in d.groupby("lt")}
    return out


@lru_cache(maxsize=1)
def period_splits() -> tuple[str, ...]:
    """configs/ecosense.yaml eval.longterm_dhp.period_splits (HDHP growth periods)."""
    return tuple(str(s) for s in est.eco_config()["eval"]["longterm_dhp"]["period_splits"])


def period_of(date: str) -> str:
    """Campaign periods of make_table_trap_groups.py: index = number of splits <= date."""
    return SEASON[sum(date >= s for s in period_splits())]


def month_class_of(date: str) -> str:
    return MONTH_CLASS.get(int(date[5:7]), "transition")


def summary_dir(key: str) -> Path:
    """The trap-group summary with a method's cylinder values and calibration: its series'
    (``registry.SERIES``: TG for exp21-23); TG for the gap fraction, which belongs to every
    series."""
    m = MODEL.get(key)
    return SERIES[m.series].summary if m is not None and m.series else TG


def cylinder_values_file(key: str) -> Path:
    return summary_dir(key) / "predictions_per_lt_date" / f"{key}.csv"


def results_file(key: str) -> Path:
    return summary_dir(key) / "results_groups_long.csv"


@lru_cache(maxsize=None)
def _cylinder_values(path: Path) -> dict[tuple[str, str], dict]:
    d = pd.read_csv(path, dtype={"lt": str, "date": str})
    cols = [c for c in d.columns if c not in ("lt", "date")]
    return {(a, b): {c: float(row[i]) for i, c in enumerate(cols)}
            for a, b, *row in zip(d["lt"], d["date"], *(d[c] for c in cols))}


def cylinder_value(key: str, lt: str, date: str) -> float:
    """A method's cylinder value (model_LAI, %.7g) for one (trap, date), from its series'
    summary: the paper's (TG) for exp21-23."""
    return _cylinder_values(cylinder_values_file(key))[(lt, date)]["model_LAI"]


@lru_cache(maxsize=None)
def _calibrations(path: Path) -> dict[str, dict]:
    r = pd.read_csv(path)
    r = r[(r[list(CALIBRATION_ROW)] == pd.Series(CALIBRATION_ROW)).all(axis=1)]  # all/HDHP/primary
    return {str(m): {"slope": float(a), "intercept": float(b), "n": int(n), "n_traps": int(t)}
            for m, a, b, n, t in zip(r["model"], r["cal_slope"], r["cal_intercept"], r["n"],
                                     r["n_traps"])}


def calibration(key: str) -> dict:
    """FORMAT.md 2.3b layer ``calibration`` (HDHP-LAI ~ slope * cylinder value + intercept),
    from the results_groups_long.csv of the method's series."""
    path = results_file(key)
    c = _calibrations(path)[key]
    return {"slope": c["slope"], "intercept": c["intercept"], "target": "HDHP-LAI",
            "n": c["n"],
            "description": (f"OLS fit of HDHP-LAI on the mean LAI of the canopy cylinder over "
                            f"the {c['n']} observations at all {c['n_traps']} reference positions, "
                            "evaluated on the same observations."),
            "source": (f"{rel(path)} (model={key}, trap_group=all, target=HDHP, "
                       "woody_variant=mean (primary); cal_slope, cal_intercept)")}


def ecosense_models() -> list[Model]:
    """Learned models with complete ECOSENSE profiles (done.json), registry order; a missing
    cylinder value or calibration row is a loud error at prepare."""
    return [m for m in LEARNED if m.ecosense_profiles_dir is not None
            and (m.ecosense_profiles_dir / "done.json").is_file()]


# --------------------------------------------------------------------------- #
# Per-footprint profiles                                                      #
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=2 * len(LEARNED))
def _profile_arrays(key: str, group: str) -> dict:
    """One model's profile file; rows form contiguous (lt, date) blocks of 109 footprints. The
    cache holds both canopy groups' files of every model (2 x len(LEARNED) slots), so a batch
    prepare reads each file once although catalog order alternates the groups."""
    path = PROFILES / key / f"profiles_{group}.npz"
    with np.load(path, allow_pickle=False) as z:
        a = {k: z[k] for k in ("sample_id", "lt", "date", "pred_total", "profile")}
    lt, dt = a["lt"], a["date"]
    ch = np.flatnonzero((lt[1:] != lt[:-1]) | (dt[1:] != dt[:-1])) + 1
    index = {}
    for s, e in zip(np.r_[0, ch], np.r_[ch, len(lt)]):
        k = (str(lt[s]), str(dt[s]))
        if k in index:
            raise ValueError(f"{path}: rows of {k} are not contiguous")
        index[k] = (int(s), int(e))
    a["index"] = index
    a["path"] = path
    return a


def rf_scaled(profile: np.ndarray, total: np.ndarray) -> np.ndarray:
    """Random Forest: profile forest rescaled per footprint to the total forest; all zeros
    where the raw sum is 0 (scripts/make_ecosense_cone_predictions.py ``_scaled``)."""
    psum = profile.sum(axis=1)
    f = np.divide(total, psum, out=np.zeros_like(total), where=psum > 0)
    return profile * f[:, None]


def model_footprints(model: Model, lt: str, date: str, group: str) -> dict:
    """[11, 11, 25] profile (RF: rescaled), [11, 11] total, RF raw profile; NaN off the cylinder."""
    a = _profile_arrays(model.key, group)
    try:
        s, e = a["index"][(lt, date)]
    except KeyError:
        raise KeyError(f"{a['path']}: no footprints for {lt} {date}") from None
    sid = a["sample_id"][s:e].astype(str)
    ij = []
    for t in sid:
        m = SID_RE.match(t)
        if m is None or m.group(1) != lt or m.group(2) != date:
            raise ValueError(f"{a['path']}: unexpected sample id {t!r} for {lt} {date}")
        ij.append((int(m.group(3)), int(m.group(4))))
    ix, iy = np.array(ij, dtype=np.int64).T
    total = a["pred_total"][s:e].astype(np.float64)
    raw = a["profile"][s:e].astype(np.float64)
    prof = rf_scaled(raw, total) if model.kind == "rf" else raw
    out = {"ix": ix, "iy": iy, "total_values": total, "path": a["path"]}
    for name, v in (("profile", prof), ("profile_raw", raw)):
        g = np.full((est.N_FP, est.N_FP, NZ), np.nan, dtype=np.float32)
        g[iy, ix] = v
        out[name] = g
    t = np.full((est.N_FP, est.N_FP), np.nan, dtype=np.float32)
    t[iy, ix] = total
    out["total"] = t
    return out


# --------------------------------------------------------------------------- #
# Points                                                                      #
# --------------------------------------------------------------------------- #
@dataclass
class CubePoints:
    """Raw returns of the 22 x 22 m square, float64, before quantisation."""

    x: np.ndarray                  # E - lt_easting
    y: np.ndarray                  # N - lt_northing
    Z: np.ndarray                  # world Z (LAS)
    height: np.ndarray             # Z - DTM (nearest neighbor), unclipped
    ground: np.ndarray             # bool: removed by the model input's gridcut
    rgb: np.ndarray                # uint8 [n, 3]
    intensity: np.ndarray          # uint16
    return_number: np.ndarray      # uint8
    number_of_returns: np.ndarray  # uint8
    n_las: int                     # returns in the whole 28 m cube


def read_cube(lt: str, date: str, static: est.TrapStatic) -> CubePoints:
    """Read one raw cube (LAZ or LAS), keep the 22 m square, add height above the DTM and the ground flag."""
    import laspy
    las = laspy.read(str(las_path(lt, date)))
    X, Y, Z = las.x.scaled_array(), las.y.scaled_array(), las.z.scaled_array()
    x, y = X - static.easting, Y - static.northing
    m = (np.abs(x) <= HALF) & (np.abs(y) <= HALF)
    X, Y, Z, x, y = X[m], Y[m], Z[m], x[m], y[m]
    dtm = static.dtm_at(X, Y)
    if np.isnan(dtm).any():
        raise ValueError(f"{lt} {date}: {int(np.isnan(dtm).sum())} returns without DTM value")
    rgb = np.column_stack([np.asarray(las.red)[m], np.asarray(las.green)[m],
                           np.asarray(las.blue)[m]])
    return CubePoints(
        x=x, y=y, Z=Z, height=Z - dtm.astype(np.float64), ground=static.ground_cut(x, y, Z),
        rgb=(rgb >> 8).astype(np.uint8),                      # 8-bit color stored as v << 8
        intensity=np.asarray(las.intensity)[m].astype(np.uint16),
        return_number=np.asarray(las.return_number)[m].astype(np.uint8),
        number_of_returns=np.asarray(las.number_of_returns)[m].astype(np.uint8),
        n_las=int(len(m)))


def point_attributes(p: CubePoints) -> tuple[list[fmt.PointAttribute], dict]:
    """FORMAT.md 2.5 attributes (uint8) and the intensity stretch used."""
    lo, hi = (float(v) for v in np.percentile(p.intensity, [1, 99]))
    if hi <= lo:
        hi = lo + 1.0
    codes = sorted(set(range(1, 6)) | {int(v) for v in np.unique(p.return_number)}
                   | {int(v) for v in np.unique(p.number_of_returns)})
    cats = {c: str(c) for c in codes}
    attrs = [
        fmt.PointAttribute(
            "height", "Height above ground", "scalar",
            fmt.scalar_to_uint8(np.clip(p.height, 0.0, 50.0), 0.0, 50.0), value_range=(0.0, 50.0),
            unit="m", description="Height above the DTM (0.1 m, nearest neighbor) under the return, "
                                  "clipped to 0–50 m."),
        fmt.PointAttribute(
            "rgb", "RGB color", "rgb", p.rgb,
            description="RGB color of the Zenmuse L2 camera (8 bit); (0, 0, 0) = no color."),
        fmt.PointAttribute(
            "intensity", "Intensity", "scalar", fmt.scalar_to_uint8(p.intensity, lo, hi),
            value_range=(lo, hi),
            description=(f"LAS intensity (raw units), stretched between the 1st and 99th "
                         f"percentile of this point cloud ({lo:g} and {hi:g}); intensity is "
                         "strongly seasonal.")),
        fmt.PointAttribute("return_number", "Return number", "category", p.return_number, cats),
        fmt.PointAttribute("number_of_returns", "Number of returns", "category",
                           p.number_of_returns, cats),
        fmt.PointAttribute(
            "ground", "Ground removal", "flag", p.ground.astype(np.uint8),
            {0: "kept", 1: "removed"},
            colors={0: "#4caf50", 1: "#9e9e9e"},
            description=(f"Ground removal of the model input: a return is removed when it lies "
                         f"less than {est.cut_floor_m():g} m above the highest DTM elevation of "
                         f"its {est.cut_cell_m():g} m × {est.cut_cell_m():g} m cell.")),
    ]
    return attrs, {"intensity_p1": lo, "intensity_p99": hi}


# --------------------------------------------------------------------------- #
# The source                                                                  #
# --------------------------------------------------------------------------- #
class EcosenseSource(Source):
    kind = "ecosense"

    def __init__(self) -> None:
        self._items: list[dict] | None = None
        self._ids: set[str] | None = None

    def groups(self) -> list[dict]:
        dates = sorted({d for _, d in flight_cubes()})
        span = (f"{len(dates)} LiDAR acquisition dates ({dates[0]} to {dates[-1]})" if dates
                else "no LiDAR acquisition dates")
        n = trap_table()["group"].value_counts() if TRAP_GROUPS.is_file() else {}
        return [
            {"key": GROUP_KEY["deciduous"],
             "label": f"ECOSENSE · deciduous positions ({int(n.get('deciduous', 0))})",
             "kind": self.kind,
             "description": (f"The {int(n.get('deciduous', 0))} deciduous reference positions of "
                             f"the ECOSENSE forest, {span} each."),
             "citations": [dict(c) for c in CITATIONS],
             },
            {"key": GROUP_KEY["mixed_conifer"],
             "label": f"ECOSENSE · mixed/coniferous positions ({int(n.get('mixed_conifer', 0))})",
             "kind": self.kind,
             "description": (f"The {int(n.get('mixed_conifer', 0))} mixed/coniferous reference "
                             f"positions of the ECOSENSE forest, {span} each."),
             "citations": [dict(c) for c in CITATIONS],
             },
        ]

    def list_items(self) -> list[dict]:
        if self._items is None:
            self._items = self._build_items()
            self._ids = {e["id"] for e in self._items}
        return self._items

    def owns(self, item_id: str) -> bool:
        self.list_items()
        return item_id in self._ids

    def _build_items(self) -> list[dict]:
        if not (flight_cubes() and TRAP_GROUPS.is_file()):
            return []                                  # data/ or runs/ not on this machine
        t = trap_table()
        refs = reference_values()
        models = ecosense_models()                    # the layers a fresh prepare writes
        keys, per_series = [m.key for m in models], series_models(models)
        items = []
        for (lt, date), (path, n_raw) in sorted(flight_cubes().items()):
            if lt not in t.index:
                continue
            row = t.loc[lt]
            group, canopy = str(row["group"]), str(row["canopy"])
            has = {k: (lt, date) in refs[k] for k in REFERENCES}
            hdhp = refs["HDHP"].get((lt, date))
            period, mclass = period_of(date), month_class_of(date)
            n_sq = 0.63 * n_raw                       # the 22 m square holds ~61-63 % of the cube
            # the paper's words; no canopy class and no month class (both stay in meta)
            subtitle = (f"{GROUP_TEXT[group]} position · "
                        + ("HDHP-LAI available" if hdhp is not None else "no HDHP-LAI on this date"))
            tags = [GROUP_TEXT[group].lower()] + [REFERENCES[k][0] for k in REFERENCES if has[k]]
            items.append({
                "id": item_id(lt, date), "kind": self.kind, "group": GROUP_KEY[group],
                "label": f"ECOSENSE · {lt} · {date}", "short_label": f"{lt} · {date}",
                "subtitle": subtitle, "tags": tags,
                "search": " ".join(["ecosense", lt, date, GROUP_TEXT[group]]
                                   + [REFERENCES[k][0] for k in REFERENCES if has[k]]).lower(),
                "sort_key": [lt, date],
                "est_seconds": round(2.0 + 1.6e-6 * n_sq, 1),
                "est_bytes": int(CACHE_POINT_BYTES * n_sq + 300_000),
                "meta": {"trap": lt, "date": date, "canopy_group": group, "canopy": canopy,
                         "evergreen_share": float(row["evergreen_share"]),
                         "has_hdhp": has["HDHP"], "has_dhp": has["DHP"], "has_lt": has["LT"],
                         "hdhp_lai": hdhp, "period": period, "month_class": mclass,
                         "model_keys": list(keys),
                         "series_models": {k: list(v) for k, v in per_series.items()}},
            })
        return items

    # ------------------------------------------------------------------
    def prepare(self, item_id: str, cache_root: Path, progress: Progress = no_progress) -> Path:
        lt, date = parse_item_id(item_id)
        if (lt, date) not in flight_cubes():
            raise KeyError(f"{item_id}: no cube {las_path(lt, date)}")
        t0 = time.time()
        progress(0.02, f"{lt}: terrain")
        static = est.load_trap_static(lt, cache_root)
        progress(0.08, "reading the point cloud")
        pts = read_cube(lt, date, static)
        attrs, attr_info = point_attributes(pts)
        xyz = np.column_stack([pts.x, pts.y, pts.Z - static.z_ref])

        progress(0.45, "reading the model predictions")
        group = str(trap_table().loc[lt, "group"])
        mask = est.cylinder_mask()
        grids: dict[str, np.ndarray] = {
            "mask": mask.astype(np.float32),
            "ground": (static.g - static.z_ref).astype(np.float32),
            "raster_z": (static.fp_mean - static.z_ref).astype(np.float32),
            "terrain": (static.terrain - static.z_ref).astype(np.float32),
        }
        layers = []
        for model in ecosense_models():
            layer, arrays = self._layer(model, lt, date, group, mask)
            layers.append(layer)
            grids.update(arrays)
        if not layers:
            raise RuntimeError("no ECOSENSE profiles found under " + rel(PROFILES))
        keys = [layer["id"] for layer in layers]
        default = next((k for k in DEFAULT_LAYERS if k in keys), keys[0])
        compare = next((k for k in COMPARE_DEFAULTS if k in keys), None)

        grid = fmt.GridSpec(x0=-HALF, y0=-HALF, nx=est.N_FP, ny=est.N_FP, cell=CELL_M, nz=NZ,
                            dz=DZ_M, ground={"mode": "per_cell", "array": "ground"})
        grid_meta = dict(grid.meta(), raster_z="raster_z")
        ground_rel = grids["ground"].astype(np.float64)
        zmin = float(min(xyz[:, 2].min(), np.nanmin(ground_rel), np.nanmin(grids["terrain"]),
                         np.nanmin(grids["raster_z"])))
        zmax = float(max(xyz[:, 2].max(), np.nanmax(ground_rel[mask]) + NZ * DZ_M))
        manifest = self._manifest(lt, date, group, static, pts, attr_info, layers, default,
                                  compare, grid_meta, zmin, zmax)

        progress(0.6, f"writing {len(xyz):,} points")
        with fmt.ItemWriter(cache_root, item_id) as w:
            w.write_points(xyz, attrs, seed=zlib.crc32(item_id.encode()))
            progress(0.9, "writing the LAI values")
            for name, arr in grids.items():
                w.add_grid(name, arr)
            manifest["provenance"]["seconds"] = round(time.time() - t0, 2)
            out = w.finish(manifest)
        progress(1.0, "done")
        return out

    # ------------------------------------------------------------------
    def _layer(self, model: Model, lt: str, date: str, group: str,
               mask: np.ndarray) -> tuple[dict, dict[str, np.ndarray]]:
        fp = model_footprints(model, lt, date, group)
        cells = np.zeros_like(mask)
        cells[fp["iy"], fp["ix"]] = True
        if len(fp["ix"]) != int(mask.sum()) or not np.array_equal(cells, mask):
            raise ValueError(f"{model.key} {lt} {date}: footprints != the {int(mask.sum())}-cell "
                             "cylinder")
        mean_total = float(fp["total_values"].mean())
        item_value = cylinder_value(model.key, lt, date)
        if abs(item_value - mean_total) > 1e-3:
            raise ValueError(f"{model.key} {lt} {date}: cylinder value {item_value} "
                             f"({rel(cylinder_values_file(model.key))}) != mean of the footprint "
                             f"totals {mean_total}")
        k = model.key
        series = SERIES[model.series] if model.series else None
        # the paper's words
        if series is not None and series.zshift:
            notes = [f"Trained only on synthetic stands: the training partition of the "
                     f"{DATASETS[model.dataset][1]} with {series.zshift}."]
            if not model.returns:
                notes.append(NO_RETURNS_NOTE)
            notes.append(LAI_CAP_NOTE)
        else:
            notes = [f"Trained only on synthetic stands (training set: "
                     f"{DATASETS[model.dataset][1]}); uncalibrated on ECOSENSE."]
        arrays = {f"profile:{k}": fp["profile"], f"total:{k}": fp["total"]}
        layer = dict(model.layer_meta(), profile=f"profile:{k}", total=f"total:{k}",
                     mean_total=mean_total, item_value=item_value, held_out=None)
        if model.kind == "rf":
            arrays[f"profile_raw:{k}"] = fp["profile_raw"]
            layer["profile_raw"] = f"profile_raw:{k}"
            notes.append(RF_NOTE)
        else:
            notes.append(SUM_NOTE)
        layer["notes"] = " ".join(notes)
        layer["calibration"] = calibration(k)
        layer["provenance"] = {
            "profiles": rel(fp["path"]),
            "cylinder_value": f"{rel(cylinder_values_file(k))} (model_LAI, %.7g)",
            "cylinder_value_minus_mean_total": item_value - mean_total,
            "run": rel(RUNS / model.run),
            **({"training_data": f"{rel(model.training_data.subset_dir)} (the z-shift version of "
                                 f"{rel(DATASETS[model.dataset][0].subset_dir)})"}
               if model.training_data else {}),
            "profiles_done": rel(model.ecosense_profiles_dir / "done.json"),
        }
        return layer, arrays

    # ------------------------------------------------------------------
    def _manifest(self, lt: str, date: str, group: str, static: est.TrapStatic, pts: CubePoints,
                  attr_info: dict, layers: list[dict], default: str, compare: str | None,
                  grid_meta: dict, zmin: float, zmax: float) -> dict:
        row = trap_table().loc[lt]
        r = est.cylinder_radius()
        mask = est.cylinder_mask()
        n_fp = int(mask.sum())
        # the points the viewer shows: those inside the footprints with predictions (the mask
        # cells; points.js uHClip 3: the same cell lookup on the 2 m grid from -SQUARE_HALF); the
        # 'Points' and 'Ground removal' info rows count these points
        ix = np.floor((pts.x + est.SQUARE_HALF) / CELL_M).astype(np.int64)
        iy = np.floor((pts.y + est.SQUARE_HALF) / CELL_M).astype(np.int64)
        on_grid = (ix >= 0) & (iy >= 0) & (ix < est.N_FP) & (iy < est.N_FP)
        in_fp = np.zeros(len(pts.x), dtype=bool)
        in_fp[on_grid] = mask[iy[on_grid], ix[on_grid]]
        n_pts = int(in_fp.sum())
        g_fp = float(pts.ground[in_fp].mean()) if n_pts else float("nan")
        period, mclass = period_of(date), month_class_of(date)
        refs = self._references(lt, date)
        hd = refs[0]["value"]
        n_group = int((trap_table()["group"] == group).sum())
        shift = static.meta.get("crs_shift_m")
        label = f"ECOSENSE · {lt} · {date}"
        # the paper's words throughout, as brief as possible but complete
        description = (
            f"Real UAV LiDAR point cloud of the ECOSENSE forest at reference position {lt} on "
            f"{date}. The models were trained only on synthetic stands and are applied unchanged, "
            f"so their predictions are uncalibrated. Their mean LAI over the {n_fp} prediction "
            f"columns of the canopy cylinder (radius {r:g} m) is compared with the field "
            f"reference HDHP-LAI"
            + (f" ({hd:.2f} on this date)." if hd is not None else ", which has no value on this date."))
        pg = _cylinder_values(cylinder_values_file("plot_gap"))[(lt, date)]
        pg_cfg = est.eco_config()["baselines"]["plot_gap"]
        values = {
            "cylinder": {"radius_m": r, "n_footprints": n_fp,
                         "note": (f"The mean LAI of the canopy cylinder is the unweighted mean of "
                                  f"the total LAI of the {n_fp} prediction columns (2 m × 2 m) "
                                  f"that the {r:g} m cylinder touches.")},
            "references": refs,
            "baselines": [{
                "key": "plot_gap", "label": MODEL["plot_gap"].label, "value": pg["model_LAI"],
                "color": MODEL["plot_gap"].color, "pai_eff": pg.get("pai_eff"),
                "calibration": calibration("plot_gap"),
                "description": (
                    f"The parametric baseline, which requires no training: a Beer–Lambert "
                    f"inversion of the gap fraction in the canopy cylinder (radius "
                    f"{float(pg_cfg['plot_radius_m']):g} m) around the reference position, from "
                    f"all returns without ground removal; returns below "
                    f"{float(pg_cfg['ground_threshold_m']):g} m above the terrain count as gaps. "
                    f"PAI_eff = −ln(gap fraction) / k with k = G / cos θ, "
                    f"G = {float(pg_cfg['G']):g} and θ the mean absolute scan angle of the "
                    f"returns; LAI = (1 − α) / Ω · PAI_eff with Ω = {float(pg_cfg['omega']):g} "
                    f"and α = {float(pg_cfg['alpha']):g}. Total LAI only, no vertical profile."),
                "source": f"{rel(cylinder_values_file('plot_gap'))} (model_LAI, pai_eff); "
                          f"constants: {rel(est.ECO_CFG)} baselines.plot_gap",
            }],
            "date_info": {
                "period": period, "month_class": mclass,
                "deciduous_mean_hdhp": self._deciduous_mean_hdhp(date),
                "note": ("period: the year of the HDHP-LAI series (split at "
                         + " and ".join(period_splits()) + "); month_class: May-Sep, Dec-Mar, "
                         "otherwise transition (by calendar month); "
                         "deciduous_mean_hdhp: the mean HDHP-LAI of the 15 deciduous positions on "
                         "this date (null without HDHP-LAI)."),
            },
        }
        # the summaries actually read: the gap fraction's (TG), then each layer's series
        summaries = list(dict.fromkeys([summary_dir("plot_gap")]
                                       + [summary_dir(layer["id"]) for layer in layers]))
        crs_note = ("The LAS headers declare EPSG:32632 (WGS 84 / UTM 32N); at this site it "
                    "equals EPSG:25832 (ETRS89 / UTM 32N)"
                    + (f" within {1000 * max(abs(shift[0]), abs(shift[1])):.2f} mm." if shift else "."))
        return {
            "kind": self.kind, "label": label, "short_label": f"{lt} · {date}",
            "subtitle": (f"{GROUP_TEXT[group]} position · "
                         + ("HDHP-LAI available" if hd is not None else "no HDHP-LAI on this date")),
            "description": description,
            "frame": {
                "name": "trap", "units": "m", "z_up": True,
                "description": (f"x east and y north of reference position {lt}; z above the "
                                f"ground at the position (DTM there = 0). Heights are relative to "
                                f"that ground, not above sea level."),
                "origin_world": [static.easting, static.northing, static.z_ref],
                "crs": "EPSG:25832", "crs_note": crs_note,
                "vertical_note": ("origin_world[2] is the DTM elevation at the reference position "
                                  "in the DTM's own vertical datum (very probably ellipsoidal "
                                  "heights, not above sea level)."),
            },
            "bounds": {"min": [-HALF, -HALF, zmin], "max": [HALF, HALF, zmax]},
            "grid": grid_meta,
            "mask": "mask",
            "terrain": {"label": "Terrain",
                        "grid": {"x0": -HALF, "y0": -HALF, "nx": est.TERRAIN_N,
                                 "ny": est.TERRAIN_N, "cell": est.TERRAIN_STEP},
                        "array": "terrain"},
            "layers": layers, "default_layer": default, "compare_default": compare,
            "values": values,
            "markers": [
                {"type": "trap", "x": 0.0, "y": 0.0, "z": 0.0, "label": f"{lt} litter trap"},
                {"type": "circle", "x": 0.0, "y": 0.0, "z": 0.0, "r": r,
                 "label": f"canopy cylinder (radius {r:g} m)"},
            ],
            # rows in the paper's words; no canopy class (not in the paper)
            "info": [
                ["Reference position", lt],
                ["Canopy group", f"{GROUP_TEXT[group].lower()} ({n_group} positions)"],
                ["LiDAR acquisition date", date],
                ["Points", f"{n_pts:,} in the {n_fp} prediction columns"],
                ["Ground removal", f"{100 * g_fp:.1f} % of the returns"],
                ["Terrain relief in the canopy cylinder", f"{static.relief_disk:.2f} m"],
                ["Acquisition", ACQUISITION],
                ["Position", f"E {static.easting:.2f} m, N {static.northing:.2f} m (EPSG:25832)"],
            ],
            "provenance": {
                "generator": "lai_viewer.sources.ecosense",
                "git_commit": git_commit(),
                "inputs": {
                    "las": rel(las_path(lt, date)),
                    "las_points": pts.n_las,
                    "profiles": [rel(PROFILES / layer["id"] / f"profiles_{group}.npz")
                                 for layer in layers],
                    "cylinder_values": [rel(d / "predictions_per_lt_date") for d in summaries],
                    "references": [rel(v[1]) for v in REFERENCES.values()]
                                  + [rel(REF_HDHP_LONG), rel(REF_DHP_SHORT)],
                    "calibration": [rel(d / "results_groups_long.csv") for d in summaries],
                    "trap_groups": rel(TRAP_GROUPS),
                    "samples_index": rel(est.SAMPLES_INDEX),
                    "cubes_index": rel(est.CUBES_INDEX),
                    "dtm": static.meta.get("inputs", {}).get("dtm"),
                    "static_cache": f"static/ecosense/{lt}.json (built "
                                    f"{static.meta.get('created')}; npz sha256 "
                                    f"{str(static.meta.get('npz_sha256'))[:12]})",
                    "config": rel(est.ECO_CFG),
                },
                "intensity_percentiles": attr_info,
                "notes": [
                    "Points: raw LAS returns with |x|, |y| <= 11 m (all 109 footprint squares).",
                    "Ground flag = the model input's gridcut (Z < max DTM in the trap-local 1 m "
                    "cell + 1.0 m, float32 as in the pipeline); height = Z - DTM (nearest "
                    "neighbour after reprojection to the DTM CRS).",
                    "Voxels: profile bin k of a footprint spans [g + 2k, g + 2k + 2) with g = its "
                    "sample_ground_z_world (lowest DTM value of the 6 x 6 m context window).",
                ],
            },
        }

    def _references(self, lt: str, date: str) -> list[dict]:
        vals, camps = reference_values(), campaign_dates()
        span = {}
        for key in ("DHP", "LT"):
            d = sorted(set().union(*camps[key].values())) if camps[key] else []
            span[key] = f"{d[0]} to {d[-1]}" if d else "no dates"
        # the paper's words (methods, field LAI series); HDHP-LAI is never called uncalibrated
        desc = {
            "HDHP": ("Long-term harmonized DHP LAI (HDHP-LAI), the field reference of the "
                     "evaluation: the leaf-off woody minimum of each season subtracted (at the "
                     "mixed/coniferous positions the mean of the deciduous positions), linearly "
                     "interpolated to the LiDAR acquisition date without extrapolation."),
            "DHP": (f"Short-term hemispherical-photo LAI (DHP-LAI, {span['DHP']}), taken at every "
                    "litter-trap emptying, with clumping correction and the leaf-off woody minimum "
                    "subtracted; interpolated to the LiDAR acquisition date."),
            "LT": (f"Short-term litter-trap LAI (LT-LAI, {span['LT']}) from the collected leaf "
                   "litter, at the deciduous positions only: litter traps do not capture the "
                   "foliage of evergreen conifers. Interpolated to the LiDAR acquisition date."),
        }
        out = []
        for key, (label, path, col, _, _) in REFERENCES.items():
            v = vals[key].get((lt, date))
            out.append({"key": key, "label": label, "value": v,
                        "interpolated": (None if v is None
                                         else date not in camps[key].get(lt, set())),
                        "main_text": key == "HDHP", "description": desc[key],
                        "source": f"{rel(path)} ({col})"})
        return out

    @staticmethod
    def _deciduous_mean_hdhp(date: str) -> float | None:
        t = trap_table()
        dec = t.index[t["group"] == "deciduous"]
        v = [reference_values()["HDHP"].get((lt, date)) for lt in dec]
        v = [x for x in v if x is not None]
        return float(np.mean(v)) if len(v) == len(dec) and v else None
