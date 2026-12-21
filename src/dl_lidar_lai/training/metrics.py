"""Regression metrics: MAE, RMSE, R², bias. Pure-numpy implementation."""
from __future__ import annotations

from typing import Mapping

import numpy as np


def mae(y_hat: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.abs(y_hat - y)))


def rmse(y_hat: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_hat - y) ** 2)))


def r2(y_hat: np.ndarray, y: np.ndarray) -> float:
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot <= 1e-12:
        return float("nan")
    return 1.0 - ss_res / ss_tot


def bias(y_hat: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(y_hat - y))


def regression_summary(y_hat: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Full regression summary comparing prediction ``y_hat`` to reference ``y``.

    Returns the standard metric set used across the whole pipeline so that the
    training history, the synthetic-test ``metrics.json``, the Random-Forest
    diagnostics and the ecosense ``summary.json`` are all directly comparable:

    * ``r2``        - coefficient of determination against the 1:1 line
                      (penalizes bias/scale, can be negative).
    * ``mae``, ``rmse``, ``bias`` - error magnitudes (bias = mean(pred - ref)).
    * ``pearson_r`` - Pearson correlation of prediction vs reference.
    * ``fit_slope`` / ``fit_intercept`` - OLS fit ``y_hat ~ slope*y + intercept``.
    * ``fit_r2``    - R² of that OLS fit (measured against the variance of the
                      *response* ``y_hat``; equals ``pearson_r**2``).

    Calibrated counterparts (a linear calibration of the prediction onto the
    reference, slope + offset — the same 2-parameter calibration applied to every
    method, including the Beer-Lambert baseline):

    * ``cal_slope`` / ``cal_intercept`` - OLS fit ``y ~ c*y_hat + d``. Note this is
      the *opposite* direction to ``fit_slope``/``fit_intercept``: a calibration
      maps predictions onto the reference, and OLS coefficients cannot simply be
      inverted.
    * ``mae_fit``, ``rmse_fit`` - error magnitudes **after** applying that
      calibration. These are the calibrated counterparts of ``mae``/``rmse``.
      R² is direction-agnostic, so the calibrated R² is already ``fit_r2`` and is
      not duplicated here.

    Non-finite pairs are dropped before any statistic is computed so the helper
    is safe on ground-truth series that contain NaNs.
    """
    y_hat = np.asarray(y_hat, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    m = np.isfinite(y_hat) & np.isfinite(y)
    y_hat = y_hat[m]
    y = y[m]
    n = int(y.size)
    nan = float("nan")
    if n == 0:
        return {
            "mae": nan, "rmse": nan, "r2": nan, "bias": nan,
            "pearson_r": nan, "fit_slope": nan, "fit_intercept": nan,
            "fit_r2": nan, "cal_slope": nan, "cal_intercept": nan,
            "mae_fit": nan, "rmse_fit": nan, "n": 0,
        }
    err = y_hat - y
    out: dict[str, float] = {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2": r2(y_hat, y),
        "bias": float(np.mean(err)),
    }
    if n >= 2 and np.std(y_hat) > 0 and np.std(y) > 0:
        out["pearson_r"] = float(np.corrcoef(y_hat, y)[0, 1])
    else:
        out["pearson_r"] = nan
    # OLS fit of prediction on reference: y_hat ~ slope * y + intercept. The
    # fit R² is measured against the variance of the response (y_hat), which is
    # the meaningful quantity when pred and ref live on different scales.
    if n >= 2 and np.std(y) > 0:
        slope, intercept = np.polyfit(y, y_hat, 1)
        ss_res_fit = float(np.sum((y_hat - (slope * y + intercept)) ** 2))
        ss_tot_pred = float(np.sum((y_hat - y_hat.mean()) ** 2))
        out["fit_slope"] = float(slope)
        out["fit_intercept"] = float(intercept)
        out["fit_r2"] = float(1.0 - ss_res_fit / ss_tot_pred) if ss_tot_pred > 0 else nan
    else:
        out["fit_slope"] = nan
        out["fit_intercept"] = nan
        out["fit_r2"] = nan
    # Linear calibration of the prediction onto the reference: y ~ c*y_hat + d,
    # applied to y_hat. This is the direction a deployed calibration uses, and is
    # not the inverse of the fit above (OLS coefficients do not invert). Gives the
    # calibrated error magnitudes; the calibrated R² is fit_r2 (direction-agnostic).
    if n >= 2 and np.std(y_hat) > 0:
        cal_slope, cal_intercept = np.polyfit(y_hat, y, 1)
        err_cal = (cal_slope * y_hat + cal_intercept) - y
        out["cal_slope"] = float(cal_slope)
        out["cal_intercept"] = float(cal_intercept)
        out["mae_fit"] = float(np.mean(np.abs(err_cal)))
        out["rmse_fit"] = float(np.sqrt(np.mean(err_cal ** 2)))
    else:
        out["cal_slope"] = nan
        out["cal_intercept"] = nan
        out["mae_fit"] = nan
        out["rmse_fit"] = nan
    out["n"] = n
    return out


def per_bin_summary(y_hat: np.ndarray, y: np.ndarray) -> dict[str, list[float]]:
    """y_hat / y of shape (N, n_z) -> per-bin metrics as lists."""
    n_z = y.shape[1]
    out = {"mae": [], "rmse": [], "r2": [], "bias": []}
    for k in range(n_z):
        out["mae"].append(mae(y_hat[:, k], y[:, k]))
        out["rmse"].append(rmse(y_hat[:, k], y[:, k]))
        out["r2"].append(r2(y_hat[:, k], y[:, k]))
        out["bias"].append(bias(y_hat[:, k], y[:, k]))
    return out
