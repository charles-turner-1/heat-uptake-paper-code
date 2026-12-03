from __future__ import annotations

import numpy as np
import xarray as xr
from scipy import stats

from heat_uptake.trends import fit_trends


def test_recovers_known_slope_and_matches_scipy() -> None:
    rng = np.random.default_rng(0)
    time = np.array([1991.2, 1995.7, 2003.1, 2010.4, 2016.9])
    depth = np.arange(5)
    y = 0.02 * (time - 2000)[None, :] + rng.normal(0, 0.01, (depth.size, time.size))
    values = xr.DataArray(y, dims=("depth", "profile"), coords={"depth": depth})
    fit = fit_trends(values, time)
    for k in range(depth.size):
        ref = stats.linregress(time, y[k])
        np.testing.assert_allclose(fit["trend"][k], ref.slope, rtol=1e-5)
        np.testing.assert_allclose(fit["trend_se"][k], ref.stderr, rtol=1e-5)
        np.testing.assert_allclose(fit["intercept"][k], ref.intercept, rtol=1e-5)
        np.testing.assert_allclose(fit["r_squared"][k], ref.rvalue**2, rtol=1e-4)
        half = float(fit["ci_upper"][k] - fit["trend"][k])
        np.testing.assert_allclose(half, stats.t.ppf(0.975, time.size - 2) * ref.stderr, rtol=1e-5)


def test_missing_values_and_minimum_points() -> None:
    time = np.array([1990.0, 2000.0, 2010.0, 2020.0])
    y = np.array(
        [
            [0.0, 1.0, 2.0, 3.0],  # 4 points: fitted
            [np.nan, 1.0, 2.1, 2.9],  # 3 points: fitted
            [np.nan, np.nan, 2.0, 3.0],  # 2 points: below the minimum of 3
        ]
    )
    fit = fit_trends(xr.DataArray(y, dims=("depth", "profile")), time)
    np.testing.assert_allclose(fit["trend"][0], 0.1, rtol=1e-6)
    ref = stats.linregress(time[1:], y[1, 1:])
    np.testing.assert_allclose(fit["trend"][1], ref.slope, rtol=1e-5)
    assert np.isnan(fit["trend"][2])


def test_extra_dimensions_are_kept() -> None:
    time = np.linspace(1990, 2020, 6)
    y = np.broadcast_to(0.5 * time, (3, 4, 6)).copy()
    fit = fit_trends(xr.DataArray(y, dims=("depth", "epsilon_0", "profile")), time)
    assert fit["trend"].dims == ("depth", "epsilon_0")
    np.testing.assert_allclose(fit["trend"], 0.5, rtol=1e-6)
