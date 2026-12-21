"""Plot-scale gap-fraction baseline — one LAI value per litter trap and date.

This is a **second, parallel** physics baseline. It does not replace
:class:`ml_lidar_lai.models.baselines.BeerLambertBaseline` (the per-footprint
baseline, ``ml-lidar-lai-ecosense-evaluate --baseline beer_lambert``); this one is
run by ``scripts/run_plot_gap_baseline.py``.

------------------------------------------------------------------------------
Why a second baseline exists
------------------------------------------------------------------------------

The per-footprint baseline inverts the Beer-Lambert law **once per 2 m z-bin**
(MacArthur-Horn) on each 2 x 2 m prediction footprint, then averages the
footprints touched by the crown buffer. Two properties of that design make it
awkward as a *state-of-the-art reference*:

1. **The layered form is not established for discrete-return ALS.** Layer-wise
   MacArthur-Horn profiles are routine for waveform and terrestrial LiDAR, where
   the accounting is in returned energy. From discrete-return airborne data the
   per-layer recursion ``leave[k] = enter[k] - counts[k]`` makes a claim the data
   does not support: a pulse "intercepted" in a layer is precisely a pulse that
   continued, and it is counted again lower down. Published discrete-return ALS
   work reports a *bulk* gap fraction instead.
2. **The layering buys nothing for the comparison anyway.** Because
   ``leave[k] == enter[k-1]``, the per-bin terms telescope and the profile's sum
   collapses to ``-ln(N_ground / N_total) / k`` — the bulk quantity. Measured on
   62,130 ecosense footprints, the layered total and the bulk estimator agree at
   Pearson r = 0.9999. The profile is a decomposition of a number it does not
   change.

This module therefore computes the bulk quantity **directly and only once**, over
the whole plot, and then walks the standard correction chain to an approximate
true LAI so the value is comparable with what the models predict.

------------------------------------------------------------------------------
The method, step by step
------------------------------------------------------------------------------

For each (litter trap, acquisition date):

1. **Select the plot.** All returns of the clipped cube whose (x, y) lies inside
   a disk of radius ``plot_radius_m`` centered on the litter trap. A single disk,
   not a mosaic of square footprints — this mirrors the 30 m diameter circular
   plots of Zeng et al. (2026) and avoids averaging log-transformed values.
2. **Height above ground.** ``z_agl = z - DTM(x, y)``, sampled per point from the
   0.1 m site DTM, so the ground reference follows the real terrain.
3. **Gap fraction** (Zeng et al. 2026, Eq. 1)::

       Gap = N(z_agl < ground_threshold_m) / N_total

4. **Invert once** (Zeng et al. 2026, Eq. 2)::

       PAI_eff = -ln(Gap) / k,      k = G(theta) / cos(theta)

5. **Correct to LAI** (Chen 1996; Chen et al. 1997)::

       PAI = PAI_eff / omega
       LAI = (1 - alpha) * PAI

------------------------------------------------------------------------------
Choice of the three constants
------------------------------------------------------------------------------

``G(theta) = 0.5`` — the spherical (random) leaf-angle distribution, for which
G is 0.5 at every zenith angle. This is the standard simplifying assumption in
the gap-fraction literature (Campbell 1986) and exactly what Zeng et al. (2026)
adopt, so our baseline and the published method are computing the same quantity.
This deliberately differs from the per-footprint baseline, whose
``G_theta_over_cos_theta = 1.0`` is the *planophile* (horizontal-leaf) case;
random orientation is the spherical case and gives 0.5. The plausible range for real canopies is
k in [0.5, 1.0]; report a sensitivity band over it rather than defending a point
value.

``theta`` — **measured, not assumed.** The LAS cubes retain ``scan_angle_rank``,
so theta defaults to the mean |scan angle| of the returns actually inside the
plot, which is what Zeng et al. do ("the value of theta was defined as the
average scan zenith angle calculated from all LiDAR returns within each sample
plot"). Measured values at this site run ~21 deg, giving k = 0.5/cos(21 deg)
~ 0.536 — close to, but not exactly, 0.5. Using a flat k = 0.5 would overstate
LAI by ~7%. If the field is missing, ``fallback_scan_zenith_deg`` (default 21.0)
is used and the fallback is recorded in the output.

We average the *angle* and then take one cosine, rather than averaging
``1/cos(theta_i)`` per return. That follows Zeng et al. exactly, keeping the two
methods comparable. The two differ by <1% at these angles (Jensen's inequality
on a nearly linear stretch of sec).

``omega = 0.85`` — the foliage clumping index, applied as ``PAI = PAI_eff/omega``.
Gap-fraction inversion assumes randomly positioned foliage; real canopies clump
into shoots, branches and crowns, leaving larger gaps than random and so
under-reporting area. There is **no defensible table value** for temperate
broadleaf: Wei et al. (2019) find clumping varies seasonally most strongly in
deciduous broadleaf forest, and the site's own ground-truth paper (Lotz et al.
2026) computes a clumping index per image (LXG1) rather than quoting a constant.
0.85 is a mid-range value chosen a priori; treat it as provisional.

Deriving omega from our own footprint statistics was tested and rejected:
averaging per-footprint inversions is formally the Lang & Xiang (1986)
correction, but at 2 m segments it yields omega ~ 0.989 — the clumping that
matters is sub-2 m and invisible at that scale.

``alpha = 0.35`` — the woody-to-total area ratio, applied as
``LAI = (1 - alpha) * PAI``. A laser pulse is stopped by branches and stems as
well as leaves, so the inversion returns *plant* area; alpha removes the woody
part (Chen 1996). Destructively measured alpha spans 0-56% even within one
species (Zou et al. 2018), so this too is provisional. 0.35 sits below the 0.45
implied by this site's own leaf-off minimum, because a fully exposed winter
canopy overstates the growing-season woody contribution — leaves occlude
branches. Zhu et al. (2020) measured that over-correction directly for airborne
LiDAR: the leaf-off subtraction method underestimated effective LAI by 0.94.

**Only the combined factor matters.** ``(1 - alpha)/omega`` is what scales the
result; the split between the two is not identifiable from these data. Values of
alpha and omega giving ``(1 - alpha)/omega`` in [0.73, 0.79] produce results
identical to three decimals. Vary the combined factor for sensitivity, not the
individual constants.

**None of the three affects the calibrated comparison.** They are all constant
rescalings, and a two-parameter linear calibration absorbs any constant exactly.
R2(fit), MAE_fit and RMSE_fit are invariant to k, omega and alpha; only the
uncalibrated metrics move. They matter for the uncalibrated row, where a wrong
constant shows directly.

------------------------------------------------------------------------------
What this baseline does not do
------------------------------------------------------------------------------

* **No vertical profile.** One scalar per plot, by design (see above).
* **No missed-gap / footprint correction** (Zeng et al. 2026, Eqs. 3-15), which
  raises the gap fraction for canopy gaps smaller than the beam footprint. It
  needs a footprint diameter and a foliage element width that the point cloud
  does not record: the L2 footprint at 60 m is 2.1 cm from the beam divergence
  or 4.2 cm from the reported spot, and Zeng's element width (0.10-0.12 m) was
  fitted against their field LAI. The crown width it also needs is immaterial
  at this footprint. The correction can only lower LAI. Its weight
  max(1 - NPQI, 0), computed per plot as Zeng do, is positive on every May-Sep
  flight (mean 0.54) and zero on every Dec-Mar flight, so it lowers leaf-on LAI
  by about 2-6 %, where this baseline already underestimates HDHP-LAI. Applied,
  it lowers the uncalibrated R2(1:1) against every reference; calibrated, R2_fit
  moves by about +-0.01. Analysis: scripts/make_table_missed_gap.py ->
  runs/summary/exp14_17/trap_groups/missed_gap/.
* **No needle-to-shoot correction** (``gamma_E`` = 1). It would matter at the 9
  mixed/coniferous traps; their HDHP-LAI reference carries none either, as far
  as known.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from ..utils.logging_utils import get_logger

_log = get_logger(__name__)


@dataclass
class PlotGapBaseline:
    """Single-shot gap-fraction inversion over a circular plot.

    Parameters
    ----------
    plot_radius_m:
        Radius of the disk around the litter trap (m). Defaults to 10.9 —
        the same crown-buffer radius the deep models are aggregated over
        (a ~20 deg half-angle at the site's ~30 m canopy height), so both
        sides of the comparison describe the same ground area.
    ground_threshold_m:
        Height above ground below which a return counts as a ground return
        (m). 1.8 follows Zeng et al. (2026), Eq. 1.
    G:
        Leaf projection coefficient. 0.5 = spherical leaf-angle distribution.
    use_measured_scan_angle:
        Take theta from the LAS ``scan_angle_rank`` of the returns inside the
        plot. Falls back to ``fallback_scan_zenith_deg`` when unavailable.
    fallback_scan_zenith_deg:
        Mean beam zenith angle to assume when the scan angle is not recorded.
    omega:
        Foliage clumping index in (0, 1]. ``PAI = PAI_eff / omega``.
    alpha:
        Woody-to-total area ratio in [0, 1). ``LAI = (1 - alpha) * PAI``.
    max_height_m:
        Drop returns above this height above ground (noise, birds) before
        counting. ``None`` disables the filter.
    min_gap_fraction:
        Floor applied to the gap fraction so a fully closed plot stays finite.
    """

    plot_radius_m: float = 10.9
    ground_threshold_m: float = 1.8
    G: float = 0.5
    use_measured_scan_angle: bool = True
    fallback_scan_zenith_deg: float = 21.0
    omega: float = 0.85
    alpha: float = 0.35
    max_height_m: Optional[float] = 50.0
    min_gap_fraction: float = 1e-4

    def __post_init__(self) -> None:
        if not 0.0 < self.omega <= 1.0:
            raise ValueError(f"omega must be in (0, 1], got {self.omega}")
        if not 0.0 <= self.alpha < 1.0:
            raise ValueError(f"alpha must be in [0, 1), got {self.alpha}")
        if self.G <= 0.0:
            raise ValueError(f"G must be positive, got {self.G}")
        if self.plot_radius_m <= 0.0:
            raise ValueError(f"plot_radius_m must be positive, got {self.plot_radius_m}")

    # ------------------------------------------------------------------ #
    @property
    def correction_factor(self) -> float:
        """``(1 - alpha) / omega`` — the only combination the data constrains."""
        return (1.0 - self.alpha) / self.omega

    def k(self, scan_zenith_deg: float) -> float:
        """Extinction coefficient ``k = G(theta) / cos(theta)``."""
        return float(self.G / math.cos(math.radians(scan_zenith_deg)))

    # ------------------------------------------------------------------ #
    def invert(
        self,
        z_agl: np.ndarray,
        scan_zenith_deg: Optional[np.ndarray] = None,
    ) -> dict:
        """Invert one plot's returns into effective PAI, PAI and LAI.

        ``z_agl`` are heights above ground (m) of every return already selected
        into the plot disk; ``scan_zenith_deg`` the matching |scan angles| in
        degrees, or ``None`` to use the configured fallback.
        """
        z = np.asarray(z_agl, dtype=np.float64)
        sa = None if scan_zenith_deg is None else np.asarray(scan_zenith_deg, dtype=np.float64)

        if self.max_height_m is not None:
            keep = z <= float(self.max_height_m)
            z = z[keep]
            if sa is not None:
                sa = sa[keep]

        n_total = int(z.size)
        if n_total == 0:
            return self._empty_result()

        n_ground = int(np.count_nonzero(z < self.ground_threshold_m))
        gap_raw = n_ground / n_total
        gap = float(np.clip(gap_raw, self.min_gap_fraction, 1.0))

        if self.use_measured_scan_angle and sa is not None and sa.size:
            theta = float(np.mean(np.abs(sa)))
            theta_source = "measured"
        else:
            theta = float(self.fallback_scan_zenith_deg)
            theta_source = "fallback"

        k = self.k(theta)
        pai_eff = -math.log(gap) / k          # effective PAI  (Zeng Eq. 2)
        pai = pai_eff / self.omega            # clumping-corrected PAI
        lai = (1.0 - self.alpha) * pai        # leaf-only, approximate true LAI

        return {
            "n_total": n_total,
            "n_ground": n_ground,
            "gap_fraction": gap_raw,
            "gap_saturated": bool(gap_raw < self.min_gap_fraction),
            "scan_zenith_deg": theta,
            "scan_zenith_source": theta_source,
            "k": k,
            "pai_eff": pai_eff,
            "pai": pai,
            "lai": lai,
        }

    @staticmethod
    def _empty_result() -> dict:
        nan = float("nan")
        return {
            "n_total": 0, "n_ground": 0, "gap_fraction": nan, "gap_saturated": False,
            "scan_zenith_deg": nan, "scan_zenith_source": "none", "k": nan,
            "pai_eff": nan, "pai": nan, "lai": nan,
        }

    # ------------------------------------------------------------------ #
    def provenance(self) -> dict:
        """Every parameter that shaped the numbers, for the run bundle."""
        return {
            "method": "plot-scale bulk gap-fraction inversion (single shot, no profile)",
            "reference": "Zeng et al. 2026 RSE 344:115512 Eqs. 1-2; "
                         "Chen 1996 AFM 80:135 for the (1-alpha)/omega chain",
            "plot_radius_m": self.plot_radius_m,
            "ground_threshold_m": self.ground_threshold_m,
            "G": self.G,
            "use_measured_scan_angle": self.use_measured_scan_angle,
            "fallback_scan_zenith_deg": self.fallback_scan_zenith_deg,
            "omega": self.omega,
            "alpha": self.alpha,
            "correction_factor_(1-alpha)/omega": self.correction_factor,
            "max_height_m": self.max_height_m,
            "min_gap_fraction": self.min_gap_fraction,
        }


def select_plot(
    x: np.ndarray, y: np.ndarray, centre_x: float, centre_y: float, radius_m: float,
) -> np.ndarray:
    """Boolean mask of the points inside the circular plot.

    A disk, deliberately: the deep models are aggregated over the *squares*
    touched by this same disk, but a gap fraction is a ratio over the beams that
    sampled an area, and the published method (Zeng et al. 2026) defines that
    area as a circle. Using squares here would mix an exact plot boundary with a
    quantized one.
    """
    dx = np.asarray(x, dtype=np.float64) - float(centre_x)
    dy = np.asarray(y, dtype=np.float64) - float(centre_y)
    return (dx * dx + dy * dy) <= float(radius_m) ** 2


def make_plot_gap_baseline(bcfg: dict) -> PlotGapBaseline:
    """Build a :class:`PlotGapBaseline` from a ``baselines.plot_gap`` config block."""
    c = dict(bcfg.get("plot_gap", {}) or {})
    return PlotGapBaseline(
        plot_radius_m=float(c.get("plot_radius_m", 10.9)),
        ground_threshold_m=float(c.get("ground_threshold_m", 1.8)),
        G=float(c.get("G", 0.5)),
        use_measured_scan_angle=bool(c.get("use_measured_scan_angle", True)),
        fallback_scan_zenith_deg=float(c.get("fallback_scan_zenith_deg", 21.0)),
        omega=float(c.get("omega", 0.85)),
        alpha=float(c.get("alpha", 0.35)),
        max_height_m=(None if c.get("max_height_m", 50.0) is None
                      else float(c.get("max_height_m", 50.0))),
        min_gap_fraction=float(c.get("min_gap_fraction", 1e-4)),
    )