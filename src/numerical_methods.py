"""From-scratch numerical methods for ECEN 4293.

Only NumPy is used for vector arithmetic; the spline, regression and
trapezoidal integration algorithms are implemented here rather than
calling scipy.interpolate, numpy.polyfit, or numpy.trapz.
"""
from __future__ import annotations

import numpy as np


def natural_cubic_spline(x_known, y_known, x_query):
    """Interpolate at x_query with a natural cubic spline (S'' = 0 at ends).

    x coordinates must be finite and strictly increasing, with no
    extrapolation. With two input points, the spline is linear.
    """
    x = np.asarray(x_known, dtype=float)
    y = np.asarray(y_known, dtype=float)
    q = np.asarray(x_query, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y) or len(x) < 2:
        raise ValueError("x_known/y_known must be 1D arrays of equal length >= 2")
    if not (np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(q).all()):
        raise ValueError("Spline inputs must be finite")
    h = np.diff(x)
    if np.any(h <= 0):
        raise ValueError("x_known must be strictly increasing")
    if np.any(q < x[0]) or np.any(q > x[-1]):
        raise ValueError("Spline does not extrapolate outside observed data")

    # Solve the tridiagonal system for interior second derivatives with
    # the Thomas algorithm; natural boundary values are zero.
    n = len(x)
    second = np.zeros(n)
    m = n - 2
    if m:
        lower = h[1:-1].copy()    # m-1 lower-diagonal entries
        diag = 2.0 * (h[:-1] + h[1:])
        upper = h[1:-1].copy()    # m-1 upper-diagonal entries
        rhs = 6.0 * (np.diff(y)[1:] / h[1:] - np.diff(y)[:-1] / h[:-1])
        for i in range(1, m):
            scale = lower[i - 1] / diag[i - 1]
            diag[i] -= scale * upper[i - 1]
            rhs[i] -= scale * rhs[i - 1]
        interior = np.zeros(m)
        interior[-1] = rhs[-1] / diag[-1]
        for i in range(m - 2, -1, -1):
            interior[i] = (rhs[i] - upper[i] * interior[i + 1]) / diag[i]
        second[1:-1] = interior

    i = np.clip(np.searchsorted(x, q, side="right") - 1, 0, n - 2)
    width = x[i + 1] - x[i]
    a = (x[i + 1] - q) / width
    b = (q - x[i]) / width
    interpolated = (a * y[i] + b * y[i + 1]
                    + ((a**3 - a) * second[i] + (b**3 - b) * second[i + 1])
                    * width**2 / 6.0)
    return interpolated.item() if q.ndim == 0 else interpolated


def fill_short_interior_gaps(values, max_gap_samples=2):
    """Spline-fill interior NaNs only in runs <= max_gap_samples.

    Leading/trailing NaNs and longer missing runs remain NaN so that an
    outage is not represented as an invented measurement.
    """
    v = np.asarray(values, dtype=float).copy()
    if v.ndim != 1 or max_gap_samples < 1:
        raise ValueError("Need a 1D array and max_gap_samples >= 1")
    known = np.flatnonzero(np.isfinite(v))
    if len(known) < 2:
        return v
    missing = np.flatnonzero(~np.isfinite(v))
    candidates = []
    for p in missing:
        left = np.searchsorted(known, p, side="right") - 1
        if left < 0 or left >= len(known) - 1:
            continue
        if known[left + 1] - known[left] - 1 <= max_gap_samples:
            candidates.append(p)
    if candidates:
        v[candidates] = natural_cubic_spline(known, v[known], candidates)
    return v


def power_from_irradiance(irradiance_wm2, area_m2, efficiency):
    """Proposal model P = efficiency * area * irradiance (watts)."""
    if area_m2 <= 0 or not 0 < efficiency <= 1:
        raise ValueError("area_m2 must be positive and efficiency in (0, 1]")
    g = np.asarray(irradiance_wm2, dtype=float)
    if np.any(np.isfinite(g) & (g < 0)):
        raise ValueError("Irradiance cannot be negative")
    return efficiency * area_m2 * g


def cumulative_trapezoidal_energy_kwh(time_hours, power_watts):
    """Return energy accumulated at each time using trapezoidal integration.

    Time is elapsed hours and power is watts. The result starts at zero
    and is in kWh. Missing values and non-increasing times are rejected.
    """
    t = np.asarray(time_hours, dtype=float)
    p = np.asarray(power_watts, dtype=float)
    if t.ndim != 1 or p.ndim != 1 or len(t) != len(p) or len(t) < 2:
        raise ValueError("Need matching time/power arrays with >=2 points")
    if not (np.isfinite(t).all() and np.isfinite(p).all()) or np.any(np.diff(t) <= 0):
        raise ValueError("Energy calculation needs finite data and increasing time")
    intervals = (p[:-1] + p[1:]) / 2 * np.diff(t) / 1000
    return np.concatenate(([0.0], np.cumsum(intervals)))


def trapezoidal_energy_kwh(time_hours, power_watts):
    """Return total integrated energy (kWh) using the trapezoidal rule."""
    return float(cumulative_trapezoidal_energy_kwh(time_hours, power_watts)[-1])


def least_squares_linear(irradiance, power):
    """Ordinary least-squares fit P = slope * G + intercept, from scratch."""
    x = np.asarray(irradiance, dtype=float)
    y = np.asarray(power, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape or len(x) < 2:
        raise ValueError("Regression needs matched arrays with at least two points")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Regression inputs must be finite")
    xm, ym = np.mean(x), np.mean(y)
    xx = np.sum((x - xm)**2)
    if xx <= 1e-18:
        raise ValueError("Regression requires variation in irradiance")
    slope = float(np.sum((x - xm) * (y - ym)) / xx)
    intercept = float(ym - slope * xm)
    return slope, intercept


def prediction_metrics(observed, predicted):
    """Return RMSE in W and coefficient of determination R²."""
    actual = np.asarray(observed, dtype=float)
    pred = np.asarray(predicted, dtype=float)
    if actual.shape != pred.shape or not np.isfinite(actual).all() or not np.isfinite(pred).all():
        raise ValueError("Prediction metric arrays must match and be finite")
    error_sum = float(np.sum((actual - pred)**2))
    rmse = float(np.sqrt(np.mean((actual - pred)**2)))
    total = float(np.sum((actual - np.mean(actual))**2))
    r2 = 1 - error_sum / total if total > 0 else float("nan")
    return rmse, r2
