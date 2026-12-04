from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from heat_uptake.decomposition import decompose

DEPTH = np.arange(0.0, 2000.0, 10.0)


def profile(values: np.ndarray) -> xr.DataArray:
    return xr.DataArray(values, dims="depth", coords={"depth": DEPTH})


@pytest.fixture
def background() -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    temp = profile(20 * np.exp(-DEPTH / 800) + 2)
    salt = profile(35 + 0.5 * np.exp(-DEPTH / 1000))
    dic = profile(2000 + 250 * (1 - np.exp(-DEPTH / 600)))
    return temp, salt, dic


def test_no_change_gives_zero(background: tuple[xr.DataArray, ...]) -> None:
    t, s, c = background
    parts = decompose(t, t, s, s, c, c, alpha=0.017)
    for field in (parts.excess_temp, parts.redist_temp, parts.excess_salt, parts.redist_salt):
        np.testing.assert_allclose(field, 0.0, atol=1e-12)


def test_components_sum_to_observed_change(background: tuple[xr.DataArray, ...]) -> None:
    t, s, c = background
    rng = np.random.default_rng(1)
    t1, s1, c1 = (x + rng.normal(0, 0.01, x.size) for x in (t, s, c))
    parts = decompose(t, t1, s, s1, c, c1, alpha=0.017)
    np.testing.assert_allclose(parts.excess_temp + parts.redist_temp, t1 - t, atol=1e-9)
    np.testing.assert_allclose(parts.excess_salt + parts.redist_salt, s1 - s, atol=1e-9)


def test_pure_excess_change_is_recovered(background: tuple[xr.DataArray, ...]) -> None:
    """Adding heat and carbon along the excess axis (dtheta = alpha dDIC) is all excess."""
    t, s, c = background
    alpha, d_dic = 0.017, 5.0
    parts = decompose(t, t + alpha * d_dic, s, s, c, c + d_dic, alpha=alpha)
    np.testing.assert_allclose(parts.excess_temp, alpha * d_dic, rtol=1e-9)
    np.testing.assert_allclose(parts.redist_temp, 0.0, atol=1e-9)


def test_pure_redistribution_is_recovered(background: tuple[xr.DataArray, ...]) -> None:
    """Moving the profile vertically (heave) changes theta along the local beta_T line."""
    t, s, c = background
    shift = 20.0  # metres

    def heave(x: xr.DataArray) -> xr.DataArray:
        return profile(np.interp(DEPTH - shift, DEPTH, x.to_numpy()))

    parts = decompose(t, heave(t), s, heave(s), c, heave(c), alpha=0.017)
    interior = slice(10, -10)
    excess = parts.excess_temp.isel(depth=interior)
    redist = parts.redist_temp.isel(depth=interior)
    assert float(np.abs(excess).max()) < 0.05 * float(np.abs(redist).max())


@pytest.mark.parametrize("dic_gradient", [0.0, 1e-9])
def test_limit_where_dic_gradient_vanishes(dic_gradient: float) -> None:
    """With (near-)uniform DIC the limit form applies: excess theta = alpha dDIC."""
    t = profile(20 * np.exp(-DEPTH / 800) + 2)
    s = profile(35 + 0.5 * np.exp(-DEPTH / 1000))
    c = profile(2100.0 + dic_gradient * DEPTH)
    parts = decompose(t, t + 0.1, s, s, c, c + 3.0, alpha=0.017)
    np.testing.assert_allclose(parts.excess_temp, 0.017 * 3.0, rtol=1e-6)
    np.testing.assert_allclose(parts.redist_temp, 0.1 - 0.017 * 3.0, rtol=1e-6)
    # Redistributed salinity follows the background theta-S gradient.
    ts = s.differentiate("depth") / t.differentiate("depth")
    np.testing.assert_allclose(parts.redist_salt, ts * (0.1 - 0.017 * 3.0), rtol=1e-6)


def test_alpha_profile_matches_constant_alpha_depth_by_depth(
    background: tuple[xr.DataArray, ...],
) -> None:
    """alpha_T varying with depth = at each depth, the constant-alpha result for that depth's value."""
    t, s, c = background
    rng = np.random.default_rng(2)
    t1, s1, c1 = (x + rng.normal(0, 0.01, x.size) for x in (t, s, c))
    alpha = 0.025 - 0.0005 * t
    varying = decompose(t, t1, s, s1, c, c1, alpha=alpha)
    for i in (0, 37, 120, 199):
        const = decompose(t, t1, s, s1, c, c1, alpha=float(alpha[i]))
        for field in ("excess_temp", "redist_temp", "excess_salt", "redist_salt"):
            np.testing.assert_allclose(
                getattr(varying, field)[i], getattr(const, field)[i], rtol=1e-12
            )
