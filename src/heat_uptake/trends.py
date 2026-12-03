"""Least-squares linear trends through repeat occupations, at every depth.

Vectorised equivalent of the per-depth loop in `combine_all_pillars.analyze_linear_trends`
(ordinary least squares, t-based confidence interval on the slope). Depths with fewer than
`min_points` finite values get NaN.
"""

from __future__ import annotations

import warnings

import numpy as np
import numpy.typing as npt
import xarray as xr
from scipy import stats

from heat_uptake.config import CONFIDENCE, MIN_OCCUPATIONS

STATS = ("trend", "trend_se", "ci_lower", "ci_upper", "r_squared", "intercept")


def fit_trends(
    values: xr.DataArray,
    time: npt.ArrayLike,
    dim: str = "profile",
    min_points: int = MIN_OCCUPATIONS,
    confidence: float = CONFIDENCE,
) -> xr.Dataset:
    """Fit ``values`` against ``time`` along ``dim``.

    Returns a Dataset with the variables in `STATS`, with ``dim`` removed. Slopes are in units of
    ``values`` per unit of ``time`` (per year for decimal years).
    """
    t = np.asarray(time, dtype=np.float64)
    if values.sizes[dim] != t.size:
        raise ValueError(f"time has {t.size} values but {dim!r} has {values.sizes[dim]}")
    y = values.transpose(..., dim).to_numpy().astype(np.float64)
    other_dims = [d for d in values.dims if d != dim]

    valid = np.isfinite(y)
    n = valid.sum(axis=-1)
    x = np.where(valid, t, np.nan)
    # Depths below the sea floor have no data: empty means and 0/0 are expected there.
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        x_mean = np.nanmean(x, axis=-1, keepdims=True)
        y_mean = np.nanmean(y, axis=-1, keepdims=True)
        dx = x - x_mean
        dy = y - y_mean
        sxx = np.nansum(dx**2, axis=-1)
        sxy = np.nansum(dx * dy, axis=-1)
        slope = sxy / sxx
        intercept = y_mean[..., 0] - slope * x_mean[..., 0]
        residual = y - (intercept[..., None] + slope[..., None] * t)
        ss_res = np.nansum(residual**2, axis=-1)
        ss_tot = np.nansum(dy**2, axis=-1)
        r_squared = 1.0 - ss_res / ss_tot
        se = np.sqrt(ss_res / (n - 2) / sxx)
        t_crit = stats.t.ppf(1.0 - (1.0 - confidence) / 2.0, np.maximum(n - 2, 1))
    margin = t_crit * se

    out = {
        "trend": slope,
        "trend_se": se,
        "ci_lower": slope - margin,
        "ci_upper": slope + margin,
        "r_squared": r_squared,
        "intercept": intercept,
    }
    too_few = n < min_points
    coords = {k: v for k, v in values.coords.items() if dim not in v.dims}
    return xr.Dataset(
        {k: (other_dims, np.where(too_few, np.nan, v).astype(np.float32)) for k, v in out.items()},
        coords=coords,
    )
