"""Combining estimates: inverse-variance weighting (paper Eq. 18) and volume-weighted means."""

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


def combine_epsilon(
    ds: xr.Dataset, field: str, alpha: float | None = None
) -> tuple[xr.DataArray, xr.DataArray]:
    """Combine the profile-smoothing (epsilon_0) estimates of ``field`` (e.g. ``excess_temp``).

    If ``alpha`` is given, select it first; otherwise alpha is kept as a dimension.
    """
    trend, se = ds[f"{field}_trend"], ds[f"{field}_trend_se"]
    if alpha is not None:
        trend, se = trend.sel(alpha=alpha), se.sel(alpha=alpha)
    return inverse_variance_weighted(trend, se, "epsilon_0")


def combine_ensemble(ds: xr.Dataset, field: str) -> tuple[xr.DataArray, xr.DataArray]:
    """The estimate used for the paper's fields: combine epsilon_0, then average over alpha_T.

    For each alpha_T the profile-smoothing estimates are combined with inverse-variance weights
    (`combine_epsilon`). The alpha_T values are then treated as equally likely realisations of
    the decomposition: the field is their mean, and its standard error follows the law of total
    variance, SE^2 = mean over alpha_T of SE_alpha^2 + variance over alpha_T of the estimates.
    The first term is the statistical error of the trend fit; the second is the uncertainty
    from alpha_T.
    """
    value, se = combine_epsilon(ds, field)
    mean = value.mean("alpha")
    total_var = (se**2).mean("alpha") + value.var("alpha")
    return mean, total_var**0.5


def volume_weighted_mean(da: xr.DataArray, dims: Sequence[str] = SPATIAL) -> xr.DataArray:
    """Mean over observed cells weighted by cos(latitude); the depth grid is uniform (10 m)."""
    weights = cast(xr.DataArray, np.cos(np.deg2rad(da["latitude"])))
    return da.weighted(weights).mean(list(dims), skipna=True)


def per_decade(da: xr.DataArray) -> xr.DataArray:
    """Trends are stored per year; the paper reports per decade."""
    return 10.0 * da
