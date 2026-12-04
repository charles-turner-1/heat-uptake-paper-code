"""Split observed changes into excess and redistributed parts (paper Section 2, Eq. 15).

For each occupation the change is its departure from the background (the mean over all
occupations in the cell). With beta_T = (dtheta/dz)/(dDIC/dz) and beta_S = (dS/dz)/(dDIC/dz)
from the background profile:

    excess theta = alpha (d_theta - beta_T d_DIC) / (alpha - beta_T)           ... full form
    redistributed theta, S follow the redistribution axis; excess S is the residual.

Where dDIC/dz -> 0, beta is undefined and the analytic limit is used instead (redistribution
changes theta and S but not DIC): excess theta = alpha d_DIC, redistributed S follows the local
theta-S gradient. A Gaussian weight in dDIC/dz moves smoothly between the two forms.

Ported from `combine_all_pillars.decompose_temp_salt` without changes to the arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import xarray as xr

from heat_uptake.config import GAUSSIAN_WIDTH


@dataclass(frozen=True)
class Decomposition:
    excess_temp: xr.DataArray
    redist_temp: xr.DataArray
    excess_salt: xr.DataArray
    redist_salt: xr.DataArray


def gaussian(x: xr.DataArray, width: float) -> xr.DataArray:
    """Unnormalised Gaussian, 1 at x = 0."""
    return cast(xr.DataArray, np.exp(-0.5 * (x / width) ** 2))


def decompose(
    background_temp: xr.DataArray,
    temp: xr.DataArray,
    background_salt: xr.DataArray,
    salt: xr.DataArray,
    background_dic: xr.DataArray,
    dic: xr.DataArray,
    alpha: float | xr.DataArray,
    gaussian_width: float = GAUSSIAN_WIDTH,
) -> Decomposition:
    """Decompose temperature and salinity changes relative to a background profile.

    ``alpha`` may be a profile (alpha_T varying with depth); the decomposition is solved at each
    depth separately, so nothing else changes. All arrays need a ``depth`` dimension; ``temp``/``salt``/``dic`` may carry extra dimensions
    (occupation, epsilon_0) that broadcast against the background.
    """
    ddic = background_dic.differentiate("depth")
    dtemp = background_temp.differentiate("depth")
    dsalt = background_salt.differentiate("depth")

    beta_t = dtemp / ddic
    beta_s = dsalt / ddic
    ts_slope = dsalt / dtemp

    w_limit = gaussian(ddic, gaussian_width)
    w_full = (w_limit - 1.0) / (beta_t - alpha)

    d_temp = temp - background_temp
    d_dic = dic - background_dic
    d_salt = salt - background_salt

    # Limit dDIC/dz -> 0: rows [[0, a], [1, -a], [tau, -a tau]].
    excess_temp_limit = alpha * d_dic
    redist_temp_limit = d_temp - alpha * d_dic
    redist_salt_limit = ts_slope * d_temp - alpha * ts_slope * d_dic

    # Full form: rows [[a, -a bT], [-bT, a bT], [-bS, a bS]], scaled by w_full.
    excess_temp_full = alpha * d_temp - alpha * beta_t * d_dic
    redist_temp_full = -beta_t * d_temp + alpha * beta_t * d_dic
    redist_salt_full = -beta_s * d_temp + alpha * beta_s * d_dic

    # Where dDIC/dz is exactly zero, beta is infinite and the full form is 0 * inf = NaN even
    # though its weight is zero; use the limit there. (Elsewhere this changes nothing.)
    exact_limit = ddic == 0
    excess_temp = (w_limit * excess_temp_limit + w_full * excess_temp_full).where(
        ~exact_limit, excess_temp_limit
    )
    redist_temp = (w_limit * redist_temp_limit + w_full * redist_temp_full).where(
        ~exact_limit, redist_temp_limit
    )
    redist_salt = (w_limit * redist_salt_limit + w_full * redist_salt_full).where(
        ~exact_limit, redist_salt_limit
    )
    excess_salt = d_salt - redist_salt

    return Decomposition(
        excess_temp=excess_temp.rename("excess_temp"),
        redist_temp=redist_temp.rename("redist_temp"),
        excess_salt=excess_salt.rename("excess_salt"),
        redist_salt=redist_salt.rename("redist_salt"),
    )
