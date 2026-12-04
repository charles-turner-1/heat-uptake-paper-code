from __future__ import annotations

import numpy as np
import xarray as xr

from heat_uptake.combine import inverse_variance_weighted, volume_weighted_mean
from heat_uptake.regions import REGIONS, Box, exclude_outliers, region_mask


def test_inverse_variance_weighting() -> None:
    value = xr.DataArray([1.0, 3.0, 100.0], dims="epsilon_0")
    se = xr.DataArray([1.0, 1.0, np.inf], dims="epsilon_0")  # third has no weight
    mean, err = inverse_variance_weighted(value, se, "epsilon_0")
    assert float(mean) == 2.0
    np.testing.assert_allclose(float(err), 1 / np.sqrt(2))


def test_inverse_variance_weighting_all_invalid_is_nan() -> None:
    value = xr.DataArray([1.0, 2.0], dims="epsilon_0")
    se = xr.DataArray([0.0, np.nan], dims="epsilon_0")
    mean, err = inverse_variance_weighted(value, se, "epsilon_0")
    assert np.isnan(float(mean))
    assert np.isnan(float(err))


def grid() -> xr.DataArray:
    lat = np.arange(-75.0, 80.1, 2.5)
    lon = np.arange(-180.0, 180.1, 2.5)
    return xr.DataArray(
        np.zeros((lat.size, lon.size)),
        coords={"latitude": lat, "longitude": lon},
        dims=("latitude", "longitude"),
    )


def test_region_crossing_dateline_keeps_both_sides() -> None:
    mask = region_mask(grid(), REGIONS["Subpolar North Pacific"])  # 140E to 120W
    lons = set(mask.longitude.where(mask.any("latitude"), drop=True).to_numpy().tolist())
    for inside in (140.0, 180.0, -180.0, -120.0):
        assert inside in lons
    for outside in (-117.5, 137.5):
        assert outside not in lons


def test_region_not_crossing_dateline() -> None:
    mask = region_mask(grid(), Box(-80, -10, 20, 40))
    lons = mask.longitude.where(mask.any("latitude"), drop=True)
    assert float(lons.min()) == -80.0
    assert float(lons.max()) == -10.0


def test_global_box_and_outliers() -> None:
    g = grid() + 1.0
    assert bool(region_mask(g, Box(-180, 180, -80, -40)).sel(latitude=-60.0).all())
    cleaned = exclude_outliers(g)
    assert np.isnan(float(cleaned.sel(latitude=-67.5, longitude=-105.0)))
    assert float(cleaned.sel(latitude=-67.5, longitude=-110.0)) == 1.0


def test_volume_weighting() -> None:
    da = xr.DataArray(
        [[1.0], [3.0]],
        coords={"latitude": [0.0, 60.0], "longitude": [0.0]},
        dims=("latitude", "longitude"),
    )
    # weights 1 and 0.5 -> (1 + 1.5) / 1.5
    np.testing.assert_allclose(
        float(volume_weighted_mean(da, ("latitude", "longitude"))), 2.5 / 1.5
    )


def test_combine_ensemble_adds_alpha_spread() -> None:
    from heat_uptake.combine import combine_ensemble

    # Two alpha values, one epsilon each: estimates 1 and 3 with SE 1 -> mean 2,
    # total variance = mean(SE^2) + var(estimates) = 1 + 1.
    ds = xr.Dataset(
        {
            "x_trend": (("alpha", "epsilon_0"), [[1.0], [3.0]]),
            "x_trend_se": (("alpha", "epsilon_0"), [[1.0], [1.0]]),
        },
        coords={"alpha": [0.008, 0.010], "epsilon_0": [0.1]},
    )
    mean, se = combine_ensemble(ds, "x")
    assert float(mean) == 2.0
    np.testing.assert_allclose(float(se), np.sqrt(2.0))
