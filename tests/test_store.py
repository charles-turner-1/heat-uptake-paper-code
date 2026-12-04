from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from heat_uptake.store import (
    DEPTHS,
    build_product,
    cell_location,
    cell_products,
    check_product,
    open_store,
)

EPSILONS = np.array([0.01, 0.05, 0.1, 0.2, 0.5, 1.0], dtype=np.float32)
YEARS = np.array([1992.5, 1998.0, 2005.25, 2011.75, 2016.0])
ALPHA = 0.017
DIC_RATE = 1.0  # umol/kg per year of pure excess carbon


def synthetic_cell(
    lat: float, lon: float, max_depth: float = 3000.0, rate: float = DIC_RATE
) -> tuple[xr.Dataset, pd.Series]:
    """Background profiles plus a pure excess change: DIC rises by DIC_RATE per year and
    temperature by alpha times that (so the excess temperature trend is alpha * DIC_RATE)."""
    z = DEPTHS
    background_t = 20 * np.exp(-z / 800) + 2
    background_s = 35 + 0.5 * np.exp(-z / 1000)
    background_c = 2000 + 250 * (1 - np.exp(-z / 600))
    anomaly = rate * (YEARS - YEARS.mean())[:, None]
    shape = (EPSILONS.size, YEARS.size, z.size)
    tmp = np.broadcast_to(background_t + ALPHA * anomaly, shape).astype(np.float32).copy()
    sal = np.broadcast_to(background_s + 0 * anomaly, shape).astype(np.float32).copy()
    dic = np.broadcast_to(background_c + anomaly, shape).astype(np.float32).copy()
    below = z > max_depth
    for arr in (tmp, sal, dic):
        arr[..., below] = np.nan
    codes = [f"CRUISE{i}" for i in range(YEARS.size)]
    dims = ("epsilon_0", "profile", "depth")
    cell = xr.Dataset(
        {"TMP": (dims, tmp), "SAL": (dims, sal), "DIC": (dims, dic)},
        coords={
            "latitude": [np.float32(lat)],
            "longitude": [np.float32(lon)],
            "depth": z.astype(np.float32),
            "epsilon_0": EPSILONS,
            "expocode": ("profile", codes),
        },
    )
    return cell, pd.Series(YEARS, index=codes, name="decimal_year")


def test_cell_location() -> None:
    assert cell_location(Path("lat-12.5_lon102.5.nc")) == (-12.5, 102.5)
    with pytest.raises(ValueError, match="not a cell file"):
        cell_location(Path("other.nc"))


def test_pure_excess_trend_is_recovered() -> None:
    cell, dates = synthetic_cell(25.0, -30.0)
    out = cell_products(cell, dates, alphas=(ALPHA,))
    trend = out["excess_temp_trend"].sel(alpha=np.float32(ALPHA), depth=slice(0, 2900))
    np.testing.assert_allclose(trend, ALPHA * DIC_RATE, rtol=1e-3)
    np.testing.assert_allclose(out["excess_salt_trend"].sel(depth=slice(0, 2900)), 0.0, atol=1e-5)
    assert out["excess_temp_trend"].sel(depth=4000.0).isnull().all()
    assert int(out["n_occupations"]) == YEARS.size


def test_missing_cruise_date_is_an_error() -> None:
    cell, dates = synthetic_cell(25.0, -30.0)
    with pytest.raises(KeyError, match="no cruise date"):
        cell_products(cell, dates.drop("CRUISE0"))


def test_build_product_and_checks(tmp_path: Path) -> None:
    cells_dir = tmp_path / "cells"
    cells_dir.mkdir()
    all_dates = []
    for lat, lon, depth in ((25.0, -30.0, 3000.0), (25.0, -27.5, 4500.0), (-60.0, 170.0, 2000.0)):
        cell, dates = synthetic_cell(lat, lon, depth)
        cell.to_netcdf(cells_dir / f"lat{lat}_lon{lon}.nc")
        all_dates.append(dates)
    store = tmp_path / "store.zarr"
    dates = pd.concat(all_dates)
    dates = dates[~dates.index.duplicated()]
    n = build_product(
        "goship", store, dates, alphas=(ALPHA,), workers=1, cells=sorted(cells_dir.glob("*.nc"))
    )
    assert n == 3
    ds = open_store("goship", store)
    assert check_product(ds) == []
    np.testing.assert_allclose(
        ds["excess_temp_trend"].sel(latitude=25.0, longitude=-27.5, depth=4000.0),
        ALPHA * DIC_RATE,
        rtol=1e-3,
    )
    assert ds["excess_temp_trend"].sel(latitude=25.0, longitude=-30.0, depth=4000.0).isnull().all()
    assert int(ds["n_occupations"].sel(latitude=-60.0, longitude=170.0)) == YEARS.size
    assert int((ds["n_occupations"] > 0).sum()) == 3


def test_check_product_flags_zero_standard_errors(tmp_path: Path) -> None:
    cell, dates = synthetic_cell(25.0, -30.0)
    cell.to_netcdf(tmp_path / "lat25.0_lon-30.0.nc")
    store = tmp_path / "store.zarr"
    build_product(
        "goship", store, dates, alphas=(ALPHA,), workers=1, cells=[tmp_path / "lat25.0_lon-30.0.nc"]
    )
    ds = open_store("goship", store).load()
    ds["excess_temp_trend_se"][:] = 0.0
    assert "non-positive trend standard errors" in check_product(ds)


def test_alpha_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    from heat_uptake import config
    from heat_uptake.store import alpha_profile

    theta = xr.DataArray([2.0, 10.0, 20.0], dims="depth")
    assert alpha_profile(0.017, theta) == 0.017
    monkeypatch.setattr(config, "ALPHA_TEMPERATURE_SLOPE", 0.0005)
    np.testing.assert_allclose(alpha_profile(0.025, theta), [0.024, 0.020, 0.015])


def test_open_store_rejects_other_alpha_scheme(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from heat_uptake import config

    path = tmp_path / "s.zarr"
    xr.Dataset({"x": ("depth", [1.0])}, attrs={"alpha_scheme": "temperature"}).to_zarr(
        path, group="goship"
    )
    with pytest.raises(ValueError, match="alpha scheme"):
        open_store("goship", path)
    monkeypatch.setattr(config, "ALPHA_SCHEME", "temperature")
    assert float(open_store("goship", path)["x"].sum()) == 1.0
