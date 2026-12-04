"""Combining estimates: inverse-variance weighting (paper Eq. 14), its correlated 95% interval,
and volume-weighted means."""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import numpy as np
import xarray as xr

SPATIAL = ("latitude", "longitude", "depth")


def inverse_variance_weighted(
    value: xr.DataArray, se: xr.DataArray, dims: str | Sequence[str]
) -> tuple[xr.DataArray, xr.DataArray]:
    """Weighted mean of ``value`` over ``dims`` with weights 1/se^2, and its propagated SE.

    Estimates with non-finite or non-positive SE get no weight. Where no estimate has weight the
    result is NaN.
    """
    valid = np.isfinite(se) & (se > 0)
    weights = (1.0 / se.where(valid) ** 2).where(valid)
    total = weights.sum(dims, skipna=True)
    mean = (value * weights).sum(dims, skipna=True) / total
    err = (1.0 / total) ** 0.5
    return mean.where(np.isfinite(mean)), err.where(np.isfinite(err))


def correlated_interval(
    value: xr.DataArray,
    se: xr.DataArray,
    ci_upper: xr.DataArray,
    dims: str | Sequence[str],
) -> tuple[xr.DataArray, xr.DataArray]:
    """Inverse-variance weighted mean over ``dims``, and its 95% half-width.

    The estimates combined here (the profile-smoothing values) are fitted to the same
    occupations, so they are not independent. The standard error is therefore that of fully
    correlated estimates, the weighted mean of the individual standard errors, rather than
    (sum 1/se^2)^-1/2, which would shrink with the number of estimates. The half-width uses the
    same t quantile (n - 2 degrees of freedom, n occupations) as the individual trend intervals,
    recovered from them as (ci_upper - value) / se.
    """
    valid = np.isfinite(se) & (se > 0) & np.isfinite(value)
    weights = (1.0 / se.where(valid) ** 2).where(valid)
    total = weights.sum(dims, skipna=True)
    mean = (value * weights).sum(dims, skipna=True) / total
    se_corr = (se * weights).sum(dims, skipna=True) / total
    t_crit = ((ci_upper - value).where(valid) / se.where(valid)).max(dims, skipna=True)
    half = t_crit * se_corr
    return mean.where(np.isfinite(mean)), half.where(np.isfinite(mean) & np.isfinite(half))


def combine_epsilon(
    ds: xr.Dataset, field: str, alpha: float | None = None
) -> tuple[xr.DataArray, xr.DataArray]:
    """Combine the profile-smoothing (epsilon_0) estimates of ``field`` (e.g. ``excess_temp``).

    Returns the weighted mean trend and its 95% half-width (`correlated_interval`). If ``alpha``
    is given, select it first; otherwise alpha is kept as a dimension. alpha_T is never combined
    by these weights: it is a structural choice, reported by scaling (trends are close to
    proportional to alpha_T), not a noisier estimate of the same quantity.
    """
    names = (f"{field}_trend", f"{field}_trend_se", f"{field}_ci_upper")
    trend, se, upper = (ds[n] for n in names)
    if alpha is not None:
        trend, se, upper = (x.sel(alpha=alpha) for x in (trend, se, upper))
    return correlated_interval(trend, se, upper, "epsilon_0")


def independent_mean_interval(half: xr.DataArray, dims: str | Sequence[str]) -> xr.DataArray:
    """95% half-width of a simple mean over ``dims`` of quantities with independent errors:
    sqrt(sum h_i^2) / N, over the finite ``half`` values. Grid cells are treated as independent."""
    n = half.notnull().sum(dims)
    return ((half**2).sum(dims, skipna=True) ** 0.5 / n).where(n > 0)


def volume_weighted_mean(da: xr.DataArray, dims: Sequence[str] = SPATIAL) -> xr.DataArray:
    """Mean over observed cells weighted by cos(latitude); the depth grid is uniform (10 m)."""
    weights = cast(xr.DataArray, np.cos(np.deg2rad(da["latitude"])))
    return da.weighted(weights).mean(list(dims), skipna=True)


def per_decade(da: xr.DataArray) -> xr.DataArray:
    """Trends are stored per year; the paper reports per decade."""
    return 10.0 * da
