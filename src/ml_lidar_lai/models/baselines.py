"""Non-deep baseline models for LAI estimation.

These provide well-understood reference points against which the deep models
are benchmarked. Both operate directly on the packed NPZ samples (no
point-cloud subsampling, no augmentation) and predict both:

* ``profile``: partial LAI per z-bin, shape ``(n_z,)``
* ``total``: total LAI = ``sum(profile)``

so the shared evaluation pipeline can score them.

------------------------------------------------------------------------------
1. Beer-Lambert gap-fraction (``BeerLambertBaseline``)
------------------------------------------------------------------------------

A label-free, physics-only estimate of LAI from the vertical distribution of
returns -- the established point-cloud reference method. For each z-bin the
gap fraction (the fraction of beams that pass through the layer without being
intercepted) is estimated from cumulative return counts and inverted with the
Beer-Lambert / MacArthur-Horn law:

    P_gap(z) = exp(-LAI(z) * G(theta) / cos(theta))
    => LAI(z) = -ln(P_gap(z)) * cos(theta) / G(theta)

There is **no training and no calibration**: the only parameter is the fixed
optical constant ``G(theta)/cos(theta)`` (1.0: the planophile, horizontal-leaf
case viewed near nadir; a spherical leaf-angle distribution gives 0.5). This makes it a transferable, site-independent baseline
that can be applied directly to any point cloud, which is why it is used as
the reference for the real (ecosense) data rather than the synthetic data.

Discrete-return gap-fraction inversion measures *effective* LAI and is known
to underestimate true LAI (occlusion + foliage clumping). An optional clumping
index ``Omega`` (``clumping_factor``, default 1.0 = off) applies the standard
textbook correction ``LAI_true = LAI_eff / Omega`` for studies that need it.

Requirement: the method needs through-canopy / ground returns to gauge
penetration. It must therefore be run on the **uncut** point cloud (before any
ground-floor removal); on ground-filtered samples the lowest occupied layer
has no returns below it and the inversion saturates.

------------------------------------------------------------------------------
2. Random Forest on hand-crafted features (``RandomForestFeatureBaseline``)
------------------------------------------------------------------------------

A supervised reference that fits ``sklearn`` regressors on a small fixed-size
feature vector per sample:

    * # of points in the prediction footprint
    * # of points per z-bin (n_z features)
    * z percentiles 5/25/50/75/95 (5)
    * mean / std of z (2)
    * vertical entropy of the z-bin counts (1)
    * fraction of points with n_returns > 1 (1, if available)

Two ``sklearn.ensemble.RandomForestRegressor`` are fit on the training split:
* one for the scalar ``total``
* one (multi-output) for the n_z-vector ``profile``

Random forest was chosen over linear models because it (a) handles non-linear
interactions and (b) provides a strong off-the-shelf reference without a GPU.

Optional LAI cap (``baselines.random_forest.column_cap``, see
:mod:`ml_lidar_lai.models.column_cap`): applied after prediction. The raw
profile-forest output is zeroed above the highest 2 m bin with ``>= min_returns``
returns in the footprint column; the total stays the total-forest prediction and
is set to 0 when no bin qualifies (``top_bin == -1``). The fitted forests and the
feature vector are unchanged; the setting is stored with the model
(``column_cap_enabled`` / ``column_cap_min_returns``), and a model pickled
without the setting loads with the cap off.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Optional

import numpy as np

from ..utils.logging_utils import get_logger
from ..utils.resources import current_rss_gb, system_load_summary

_log = get_logger(__name__)


# --------------------------------------------------------------------------- #
# helpers shared by both baselines                                            #
# --------------------------------------------------------------------------- #


def _iter_samples(
    paths: Iterable[Path],
    *,
    what: str,
    log_every: int = 2000,
    ram_limit_gb: Optional[float] = None,
) -> Iterator[dict]:
    """Load packed-sample NPZs one at a time, logging progress periodically.

    Samples are yielded (not accumulated) so callers keep only the small
    reductions they need; peak RAM stays bounded regardless of dataset size.
    If ``ram_limit_gb`` is set, a warning is logged whenever the process RSS
    exceeds it.
    """
    paths = list(paths)
    n = len(paths)
    t0 = time.perf_counter()
    for i, p in enumerate(paths, 1):
        yield _load_sample(Path(p))
        if log_every and (i % log_every == 0 or i == n):
            dt = time.perf_counter() - t0
            rate = i / dt if dt > 0 else 0.0
            eta = (n - i) / rate if rate > 0 else 0.0
            _log.info(
                "  %s %d/%d (%.0f samp/s, ETA %.0fs) | %s",
                what, i, n, rate, eta, system_load_summary(),
            )
            if ram_limit_gb is not None and current_rss_gb() > float(ram_limit_gb):
                _log.warning(
                    "  RSS %.1f GB exceeds ram_limit_gb=%.1f GB",
                    current_rss_gb(), float(ram_limit_gb),
                )


def _load_sample(path: Path) -> dict:
    """Load a packed-sample NPZ and return only the fields the baselines need."""
    with np.load(path, allow_pickle=False) as d:
        return {
            "points_xyz":     d["points_xyz"].astype(np.float32),
            "points_n_returns": d["points_n_returns"].astype(np.int8) if "points_n_returns" in d.files else None,
            "pred_origin":    d["prediction_origin_world"].astype(np.float32),
            "pred_size":      d["prediction_size_m"].astype(np.float32),
            "context_origin": d["context_origin_world"].astype(np.float32),
            "context_size":   d["context_size_m"].astype(np.float32),
            "profile":        d["profile_partial_lai"].astype(np.float32),
            "total":          float(d["total_lai"]),
            "stand_id":       str(d["stand_id"]),
            "sample_id":      str(d["sample_id"]),
        }


def _points_in_prediction_footprint(s: dict) -> np.ndarray:
    """Return only the points that fall inside the (x,y) prediction footprint."""
    p = s["points_xyz"]
    o = s["pred_origin"]; sz = s["pred_size"]
    in_x = (p[:, 0] >= o[0]) & (p[:, 0] < o[0] + sz[0])
    in_y = (p[:, 1] >= o[1]) & (p[:, 1] < o[1] + sz[1])
    return p[in_x & in_y]


def _z_bin_counts(z: np.ndarray, n_z: int, z0: float, dz: float) -> np.ndarray:
    """Bin z values into n_z bins of width dz starting at z0; returns counts (n_z,)."""
    if z.size == 0:
        return np.zeros(n_z, dtype=np.int64)
    bin_idx = np.floor((z - z0) / dz).astype(np.int64)
    bin_idx = np.clip(bin_idx, 0, n_z - 1)
    return np.bincount(bin_idx, minlength=n_z)[:n_z]


# --------------------------------------------------------------------------- #
# 1. Beer-Lambert baseline                                                    #
# --------------------------------------------------------------------------- #


@dataclass
class BeerLambertBaseline:
    """Label-free Beer-Lambert / MacArthur-Horn gap-fraction baseline.

    This model has no learned parameters: it inverts the vertical return
    distribution of each sample directly into a per-bin LAI profile. It is
    therefore site-independent and is applied to the real (ecosense) point
    cloud as the established physics reference. It must be run on the
    **uncut** point cloud so that ground / through-canopy returns are present
    to gauge beam penetration.

    Parameters
    ----------
    n_z, z0, dz:
        Number of z-bins and bin geometry; must match the GT profile.
    G_theta_over_cos_theta:
        ``G(theta)/cos(theta)`` from the Beer-Lambert formula. Defaults to
        1.0 (the planophile, horizontal-leaf case at a near-nadir view; a
        spherical leaf-angle distribution gives 0.5).
    clumping_factor:
        Foliage clumping index ``Omega`` in ``(0, 1]``. Discrete-return
        gap-fraction inversion measures *effective* LAI, which underestimates
        true LAI for non-randomly distributed foliage; the textbook correction
        divides by ``Omega`` (``LAI_true = LAI_eff / Omega``). The default 1.0
        leaves the estimate uncorrected (a pure, transferable reference); set
        a site value < 1 to apply the standard clumping correction.
    """

    n_z: int
    z0: float = 0.0
    dz: float = 1.0
    G_theta_over_cos_theta: float = 1.0
    clumping_factor: float = 1.0

    def _per_bin_lai(self, sample: dict) -> np.ndarray:
        """Per-bin LAI estimate via the MacArthur-Horn / Beer-Lambert inversion.

        Beams travel downward from above the canopy. For each z-bin we track
        how many pulses reach the *top* of the bin (``enter``) and how many
        leave its *bottom* (``leave``); the within-bin gap fraction is
        ``P_gap = leave / enter`` and Beer-Lambert gives the bin's LAI as
        ``-ln(P_gap) * cos/G``. Working from the canopy top down,

            enter[i] = N_total - (returns strictly above bin i)
            leave[i] = enter[i] - counts[i]

        so the topmost bin sees all ``N_total`` pulses and each layer below
        sees only the pulses that were not yet intercepted.

        The lowest occupied bin is the **ground reference plane**: the pulses
        that reach it hit the ground rather than foliage, so it carries no LAI
        and must be excluded -- otherwise it contributes a spurious ``-ln(0)``
        term (a large, near-constant offset) to every sample. With that bin
        zeroed the per-bin estimates telescope to the canopy gap-fraction LAI
        ``-ln(N_ground / N_total) * cos/G``, which correctly *decreases* as more
        pulses reach the ground (e.g. under leaf-off conditions).
        """
        pts = _points_in_prediction_footprint(sample)
        if pts.shape[0] == 0:
            return np.zeros(self.n_z, dtype=np.float32)
        counts = _z_bin_counts(pts[:, 2], self.n_z, self.z0, self.dz).astype(np.float64)
        n_total = float(counts.sum())
        if n_total <= 0:
            return np.zeros(self.n_z, dtype=np.float32)
        # Top-down pulse bookkeeping. ``above[i]`` = returns strictly above bin
        # i, so ``enter[i]`` = pulses reaching the top of bin i (N at the canopy
        # top) and ``leave[i]`` = pulses passing out its bottom.
        above = np.cumsum(counts[::-1])[::-1] - counts          # strictly above
        enter = n_total - above                                 # pulses entering top
        leave = enter - counts                                  # pulses leaving bottom
        # Canopy gap fraction P_gap = leave / enter. The clip floor only caps a
        # fully saturated layer (leave ~ 0) so the log stays finite; it no
        # longer introduces a constant offset because the ground bin is removed
        # below.
        with np.errstate(divide="ignore", invalid="ignore"):
            p_gap = np.where(enter > 0.0, leave / np.maximum(enter, 1e-9), 1.0)
        p_gap = np.clip(p_gap, 1e-4, 1.0)
        per_bin = -np.log(p_gap) / float(self.G_theta_over_cos_theta)
        # Zero the ground reference plane (the lowest occupied bin) and any
        # empty bins beneath it: the ground is not foliage.
        occupied = np.flatnonzero(counts > 0)
        if occupied.size:
            ground = int(occupied[0])
            per_bin[: ground + 1] = 0.0
        # Optional textbook clumping correction: effective -> true LAI by
        # dividing the effective estimate by the clumping index Omega.
        omega = float(self.clumping_factor)
        if omega > 0.0 and omega != 1.0:
            per_bin = per_bin / omega
        return per_bin.astype(np.float32)

    def predict_from_sample(self, s: dict) -> dict:
        per_bin = self._per_bin_lai(s)
        return {
            "stand_id": s["stand_id"], "sample_id": s["sample_id"],
            "n_points_raw": int(s["points_xyz"].shape[0]),
            "gt_total": s["total"], "gt_profile": s["profile"],
            "pred_total": float(per_bin.sum()), "pred_profile": per_bin,
        }

    def predict_one(self, path: Path) -> dict:
        return self.predict_from_sample(_load_sample(Path(path)))


# --------------------------------------------------------------------------- #
# 2. Random Forest on hand-crafted features                                   #
# --------------------------------------------------------------------------- #


def handcrafted_feature_dim(n_z: int, use_n_returns: bool = True) -> int:
    """Length of the vector built by :func:`handcrafted_feature_vector`.

    ``use_n_returns=False`` drops the trailing ``frac_nreturns_gt1`` element,
    giving ``n_z + 9``. Default ``True`` gives ``n_z + 10``.
    """
    return n_z + 10 if use_n_returns else n_z + 9


def handcrafted_feature_vector(
    xyz: np.ndarray,
    n_returns: Optional[np.ndarray],
    pred_origin: np.ndarray,
    pred_size: np.ndarray,
    n_z: int,
    z0: float,
    dz: float,
    use_n_returns: bool = True,
) -> np.ndarray:
    """Hand-crafted per-sample feature vector (the Random-Forest features).

    This is the single source of truth for the engineered feature vector used
    both by :class:`RandomForestFeatureBaseline` and (optionally) as an extra
    input to the deep models (``data.features.use_handcrafted``). Points are
    filtered to the (x, y) prediction footprint, then summarized into
    ``handcrafted_feature_dim(n_z)`` values:

        * # points in the footprint                                  (1)
        * # points per z-bin                                         (n_z)
        * z percentiles 5/25/50/75/95                                (5)
        * mean / std of z                                            (2)
        * vertical entropy of the z-bin counts                       (1)
        * fraction of points with n_returns > 1 (0 if unavailable)   (1)
          omitted entirely when ``use_n_returns=False``, which is how the
          return-channel ablation removes return information from the
          descriptor rather than merely zeroing it.

    Coordinates are expected in **world meters** (same frame the Random Forest
    uses) so the descriptor is independent of the per-sample xyz normalization.
    """
    o = pred_origin
    sz = pred_size
    if xyz.shape[0] > 0:
        m = (
            (xyz[:, 0] >= o[0]) & (xyz[:, 0] < o[0] + sz[0])
            & (xyz[:, 1] >= o[1]) & (xyz[:, 1] < o[1] + sz[1])
        )
        pts = xyz[m]
    else:
        m = np.zeros((0,), dtype=bool)
        pts = xyz
    feats: list[float] = []
    feats.append(float(pts.shape[0]))                                            # 1
    counts = _z_bin_counts(pts[:, 2], n_z, z0, dz).astype(np.float64) if pts.size else np.zeros(n_z)
    feats.extend(counts.tolist())                                                # n_z
    if pts.shape[0] > 0:
        z = pts[:, 2]
        feats.extend(np.percentile(z, [5, 25, 50, 75, 95]).tolist())             # 5
        feats.extend([float(z.mean()), float(z.std())])                          # 2
        p = counts / counts.sum() if counts.sum() > 0 else counts
        nz = p[p > 0]
        ent = float(-np.sum(nz * np.log(nz))) if nz.size else 0.0
        feats.append(ent)                                                        # 1
    else:
        feats.extend([0.0] * 8)
    if use_n_returns:
        if n_returns is not None and pts.shape[0] > 0:
            nr = n_returns[m]
            feats.append(float((nr > 1).mean()) if nr.size else 0.0)             # 1
        else:
            feats.append(0.0)
    return np.asarray(feats, dtype=np.float32)


def _features_from_sample(s: dict, n_z: int, z0: float, dz: float,
                          use_n_returns: bool = True) -> np.ndarray:
    return handcrafted_feature_vector(
        s["points_xyz"], s.get("points_n_returns"),
        s["pred_origin"], s["pred_size"], n_z, z0, dz,
        use_n_returns=use_n_returns,
    )


def feature_names(n_z: int, use_n_returns: bool = True) -> list[str]:
    """Human-readable names for the feature vector built by ``_features_from_sample``."""
    names = ["n_points"]
    names += [f"count_z{i}" for i in range(n_z)]
    names += ["z_p05", "z_p25", "z_p50", "z_p75", "z_p95"]
    names += ["z_mean", "z_std", "z_entropy"]
    if use_n_returns:
        names += ["frac_nreturns_gt1"]
    return names


@dataclass
class RandomForestFeatureBaseline:
    n_z: int
    z0: float = 0.0
    dz: float = 1.0
    n_estimators: int = 200
    max_depth: int | None = None
    min_samples_leaf: int = 2
    n_jobs: int = -1
    random_state: int = 1337
    # False drops the descriptor's frac_nreturns_gt1 element (width n_z+9
    # instead of n_z+10). Used by the return-channel ablation; default True.
    use_n_returns: bool = True
    # LAI cap after prediction (models/column_cap.py), from
    # baselines.random_forest.column_cap. Off by default.
    # Persisted with the model; read through ``column_cap_config`` because a model
    # pickled without these fields lacks them.
    column_cap_enabled: bool = False
    column_cap_min_returns: int = 3

    def __post_init__(self):
        from sklearn.ensemble import RandomForestRegressor
        # oob_score on the total-LAI forest gives a built-in held-out estimate
        # (the bagging analog of a validation score) at no extra I/O cost.
        self.rf_total_ = RandomForestRegressor(
            n_estimators=self.n_estimators, max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf, n_jobs=self.n_jobs,
            random_state=self.random_state, bootstrap=True, oob_score=True,
        )
        self.rf_profile_ = RandomForestRegressor(
            n_estimators=self.n_estimators, max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf, n_jobs=self.n_jobs,
            random_state=self.random_state,
        )

    def fit(
        self,
        train_samples: Iterable[Path],
        *,
        ram_limit_gb: Optional[float] = None,
    ) -> "RandomForestFeatureBaseline":
        X, yt, yp = [], [], []
        for s in _iter_samples(train_samples, what="RF featurize", ram_limit_gb=ram_limit_gb):
            X.append(_features_from_sample(s, self.n_z, self.z0, self.dz,
                                  use_n_returns=self._uses_n_returns))
            yt.append(s["total"])
            yp.append(s["profile"])
        self._fit_features(
            np.stack(X),
            np.asarray(yt, dtype=np.float32),
            np.stack(yp).astype(np.float32),
        )
        return self

    def _fit_features(self, X: np.ndarray, yt: np.ndarray, yp: np.ndarray) -> None:
        self.rf_total_.fit(X, yt)
        # sklearn's RandomForestRegressor natively supports multi-output regression.
        self.rf_profile_.fit(X, yp)
        # Keep the training targets for the total forest so the full out-of-bag
        # regression summary (the RF analog of the DL validation metrics) can be
        # recomputed from ``rf_total_.oob_prediction_``.
        self._yt_train = np.asarray(yt, dtype=np.float64)

    def predict_from_sample(self, s: dict) -> dict:
        x = _features_from_sample(s, self.n_z, self.z0, self.dz,
                                  use_n_returns=self._uses_n_returns).reshape(1, -1)
        # Profile is non-negative by clipping (RF can produce small negatives at edges).
        prof = np.clip(self.rf_profile_.predict(x)[0], 0.0, None).astype(np.float32)
        tot = float(np.clip(self.rf_total_.predict(x)[0], 0.0, None))
        out = {
            "stand_id": s["stand_id"], "sample_id": s["sample_id"],
            "n_points_raw": int(s["points_xyz"].shape[0]),
            "gt_total": s["total"], "gt_profile": s["profile"],
            "pred_total": tot, "pred_profile": prof,
        }
        cap = self.column_cap_config
        if cap.enabled:
            # LAI cap: mask the raw profile-forest output above the column's top
            # bin; the total stays the total-forest prediction, 0 if no bin qualifies.
            from .column_cap import cap_profile_np
            tb = self.top_bin_of_sample(s)
            out["pred_profile"] = cap_profile_np(prof, tb)
            if tb < 0:
                out["pred_total"] = 0.0
            out["top_bin"] = tb
        return out

    # -- LAI cap ----------------------------------------------------------- #

    @property
    def column_cap_config(self):
        """The model's LAI cap as a :class:`~.column_cap.ColumnCapConfig`.

        Read through ``getattr``: a model pickled without the two fields restores
        its ``__dict__`` without them (pickle bypasses ``__init__``) and
        therefore loads with the cap off, i.e. exactly as it was fitted and scored.
        """
        from .column_cap import ColumnCapConfig
        return ColumnCapConfig(
            enabled=bool(getattr(self, "column_cap_enabled", False)),
            min_returns=int(getattr(self, "column_cap_min_returns", 3)),
        )

    def top_bin_of_sample(self, s: dict) -> int:
        """Column top bin of one loaded sample (all its points, this model's bins)."""
        from .column_cap import column_top_bin
        return column_top_bin(
            s["points_xyz"], s["pred_origin"], s["pred_size"],
            n_z=self.n_z, dz=self.dz,
            min_returns=self.column_cap_config.min_returns, z0=self.z0,
        )

    def predict_one(self, path: Path) -> dict:
        return self.predict_from_sample(_load_sample(Path(path)))

    # -- persistence (analogous to a trained checkpoint) -------------------- #

    @property
    def _uses_n_returns(self) -> bool:
        """Whether the descriptor carries ``frac_nreturns_gt1``.

        Read through ``getattr`` because a model pickled without this field
        restores its ``__dict__`` without it (pickle bypasses ``__init__``, so the
        dataclass default never runs). Such a model was fitted with the feature
        present, hence the True default.
        """
        return bool(getattr(self, "use_n_returns", True))

    def save(self, path: Path) -> None:
        """Serialize the fitted model (both forests + geometry) to ``path``."""
        import joblib
        joblib.dump(self, Path(path))

    @staticmethod
    def load(path: Path) -> "RandomForestFeatureBaseline":
        """Load a model previously written by :meth:`save`."""
        import joblib
        return joblib.load(Path(path))

    def feature_importances(self) -> dict[str, np.ndarray]:
        """Return the per-feature importances of both fitted forests."""
        return {
            "names": np.asarray(feature_names(self.n_z, self._uses_n_returns), dtype=object),
            "total": np.asarray(self.rf_total_.feature_importances_, dtype=np.float64),
            "profile": np.asarray(self.rf_profile_.feature_importances_, dtype=np.float64),
        }

    def oob_score_total(self) -> Optional[float]:
        """Out-of-bag R^2 of the total-LAI forest (bagging's held-out estimate)."""
        score = getattr(self.rf_total_, "oob_score_", None)
        return float(score) if score is not None else None

    def oob_metrics_total(self) -> Optional[dict]:
        """Full out-of-bag regression summary of the total-LAI forest.

        Uses the per-sample out-of-bag predictions (``oob_prediction_``) against
        the training targets to produce the same metric set the DL models report
        on their validation split (R²(1:1), MAE, RMSE, bias, Pearson r and the
        OLS fit slope/intercept/R²). This is the random-forest analog of a held-
        out validation score and makes the RF "training" row directly comparable
        to the deep models. Returns ``None`` for models loaded without OOB data.
        """
        from ..training.metrics import regression_summary

        oob = getattr(self.rf_total_, "oob_prediction_", None)
        yt = getattr(self, "_yt_train", None)
        if oob is None or yt is None:
            return None
        return regression_summary(np.asarray(oob, dtype=np.float64), np.asarray(yt, dtype=np.float64))

    def tree_convergence_from_samples(
        self,
        samples: Iterable[Path],
        *,
        n_points: int = 25,
        ram_limit_gb: Optional[float] = None,
    ) -> dict[str, np.ndarray]:
        """Total-LAI MAE/RMSE as a function of the number of trees.

        This is the random-forest analog of a training "loss curve": it shows
        how the ensemble error converges as trees are added. The first ``k``
        fitted trees are averaged (a partial forest) and scored against the GT
        total for a grid of ``k`` values, using a single featurization pass
        over ``samples``.
        """
        X, y = [], []
        # LAI cap: the curve scores the same totals as predict_from_sample, i.e.
        # 0 for samples whose column has no qualifying bin (top_bin == -1).
        cap_on = self.column_cap_config.enabled
        no_bin: list[bool] = []
        for s in _iter_samples(samples, what="RF learning-curve", ram_limit_gb=ram_limit_gb):
            X.append(_features_from_sample(s, self.n_z, self.z0, self.dz,
                                  use_n_returns=self._uses_n_returns))
            y.append(s["total"])
            if cap_on:
                no_bin.append(self.top_bin_of_sample(s) < 0)
        Xm = np.stack(X)
        yv = np.asarray(y, dtype=np.float64)
        # Per-tree predictions -> cumulative mean = prediction of the first k trees.
        per_tree = np.stack([est.predict(Xm) for est in self.rf_total_.estimators_], axis=0)
        csum = np.cumsum(per_tree, axis=0)
        n_trees_total = per_tree.shape[0]
        ks = np.unique(np.linspace(1, n_trees_total, min(n_points, n_trees_total)).astype(int))
        mae = np.empty(ks.size, dtype=np.float64)
        rmse = np.empty(ks.size, dtype=np.float64)
        for i, k in enumerate(ks):
            pred = np.clip(csum[k - 1] / float(k), 0.0, None)
            if cap_on:
                pred = np.where(np.asarray(no_bin, dtype=bool), 0.0, pred)
            err = pred - yv
            mae[i] = float(np.mean(np.abs(err)))
            rmse[i] = float(np.sqrt(np.mean(err ** 2)))
        return {"n_trees": ks.astype(np.int64), "mae": mae, "rmse": rmse}


# --------------------------------------------------------------------------- #
# Baseline construction + scoring helpers                                     #
# --------------------------------------------------------------------------- #


def make_baseline(
    which: str,
    bcfg: dict,
    *,
    n_z: int,
    z0: float = 0.0,
    dz: float = 1.0,
    cpu_limit: Optional[int] = None,
    seed: int = 1337,
):
    """Build (unfitted) a baseline model from a ``baselines:`` config block.

    ``which`` is ``"beer_lambert"`` or ``"random_forest"``. ``bcfg`` is the
    ``cfg["baselines"]`` mapping. For the random forest, ``n_jobs`` is clamped
    to ``cpu_limit`` so joblib never exceeds the CPU budget.
    """
    key = which.lower().replace("-", "_")
    if key in ("beer_lambert", "bl"):
        c = bcfg.get("beer_lambert", {}) or {}
        return BeerLambertBaseline(
            n_z=n_z, z0=z0, dz=dz,
            G_theta_over_cos_theta=float(c.get("G_theta_over_cos_theta", 1.0)),
            clumping_factor=float(c.get("clumping_factor", 1.0)),
        )
    if key in ("random_forest", "rf"):
        from .column_cap import column_cap_from_cfg
        c = bcfg.get("random_forest", {}) or {}
        n_jobs = int(c.get("n_jobs", -1))
        if cpu_limit is not None and (n_jobs <= 0 or n_jobs > int(cpu_limit)):
            n_jobs = int(cpu_limit)
        cap = column_cap_from_cfg(c.get("column_cap"))
        return RandomForestFeatureBaseline(
            n_z=n_z, z0=z0, dz=dz,
            n_estimators=int(c.get("n_estimators", 200)),
            max_depth=c.get("max_depth", None),
            min_samples_leaf=int(c.get("min_samples_leaf", 2)),
            n_jobs=n_jobs,
            random_state=int(seed),
            column_cap_enabled=cap.enabled,
            column_cap_min_returns=cap.min_returns,
        )
    raise ValueError(f"unknown baseline {which!r} (expected beer_lambert|random_forest)")


def score_baseline(
    model,
    test_samples: Iterable[Path],
    *,
    ram_limit_gb: Optional[float] = None,
) -> dict:
    """Run a baseline over a list of test sample paths and return a dict
    compatible with the structure consumed by ``training.evaluate``.

    With the Random Forest's LAI cap on, ``rows['top_bin']`` (int64, one per
    sample) is added; otherwise the key is absent.
    """
    rows = {
        "stand_id": [], "sample_id": [], "n_points_raw": [],
        "gt_total": [], "pred_total": [], "gt_profile": [], "pred_profile": [],
    }
    top_bins: list[int] = []
    for s in _iter_samples(test_samples, what="scoring", ram_limit_gb=ram_limit_gb):
        r = model.predict_from_sample(s)
        rows["stand_id"].append(r["stand_id"])
        rows["sample_id"].append(r["sample_id"])
        rows["n_points_raw"].append(r["n_points_raw"])
        rows["gt_total"].append(r["gt_total"])
        rows["pred_total"].append(r["pred_total"])
        rows["gt_profile"].append(r["gt_profile"])
        rows["pred_profile"].append(r["pred_profile"])
        if "top_bin" in r:
            top_bins.append(int(r["top_bin"]))
    rows["n_points_raw"] = np.asarray(rows["n_points_raw"], dtype=np.int64)
    rows["gt_total"]   = np.asarray(rows["gt_total"], dtype=np.float32)
    rows["pred_total"] = np.asarray(rows["pred_total"], dtype=np.float32)
    rows["gt_profile"] = np.stack(rows["gt_profile"]).astype(np.float32)
    rows["pred_profile"] = np.stack(rows["pred_profile"]).astype(np.float32)
    if top_bins and len(top_bins) == len(rows["stand_id"]):
        rows["top_bin"] = np.asarray(top_bins, dtype=np.int64)
    return rows
