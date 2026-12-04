"""Fig. 7: local correlation between excess salinity and excess temperature trends in background
T-S space, per region, upper 1000 m.

Trends and background temperature/salinity are combined over epsilon_0 and alpha_T with
inverse-variance weights. Each T-S bin with at least MIN_COUNT grid points is coloured by the
Pearson correlation of the two trends within it. Ported from
`Analysis_Aug_2026/excess_salinity_TS_local_correlation`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import gsw
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import xarray as xr
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure

from heat_uptake import config
from heat_uptake.combine import inverse_variance_weighted
from heat_uptake.figures.common import save
from heat_uptake.regions import REGIONS, region_mask
from heat_uptake.store import open_store

DEPTH_MAX: Final = 1000
MIN_COUNT: Final = 8
SALINITY_RANGE: Final = (32.0, 38.0)
N_SALINITY_EDGES: Final = 46
N_TEMPERATURE_EDGES: Final = 42
#: Panel order (Southern Ocean and subpolar gyres first).
ORDER: Final = (
    "Southern Ocean",
    "Subpolar North Atlantic",
    "Subpolar North Pacific",
    "Subtropical North Atlantic",
    "Subtropical South Atlantic",
    "Subtropical North Pacific",
    "Subtropical Southern Indopacific",
)

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Points:
    salt: FloatArray
    temp: FloatArray
    d_salt: FloatArray
    d_temp: FloatArray


def combined_fields(ds: xr.Dataset) -> xr.Dataset:
    """Trends (per decade) and background T, S at the central alpha_T, combined over epsilon_0."""
    ds = ds.sel(alpha=config.ALPHA_CENTRAL)
    dims = ["epsilon_0"]
    out = {}
    for field, short in (("excess_temp", "temp"), ("excess_salt", "salt")):
        trend, _ = inverse_variance_weighted(ds[f"{field}_trend"], ds[f"{field}_trend_se"], dims)
        out[f"d_{short}"] = 10.0 * trend
        se = ds[f"{field}_trend_se"]
        valid = np.isfinite(se) & (se > 0)
        weights = (1.0 / se.where(valid) ** 2).where(valid)
        background = ds[f"background_{short}"]
        out[short] = (background * weights).sum(dims, skipna=True) / weights.sum(dims, skipna=True)
    return xr.Dataset(out).where(lambda d: np.isfinite(d))


def region_points(fields: xr.Dataset, region: str) -> Points:
    box = fields.where(region_mask(fields, REGIONS[region]))
    arrays = [box[v].to_numpy().ravel() for v in ("salt", "temp", "d_salt", "d_temp")]
    ok = np.logical_and.reduce([np.isfinite(a) for a in arrays])
    return Points(*(a[ok] for a in arrays))


def local_correlation(p: Points, s_edges: FloatArray, t_edges: FloatArray) -> FloatArray:
    """Pearson r(d_salt, d_temp) per T-S bin (rows: temperature, columns: salinity)."""
    n_s, n_t = len(s_edges) - 1, len(t_edges) - 1
    s_bin = np.digitize(p.salt, s_edges) - 1
    t_bin = np.digitize(p.temp, t_edges) - 1
    keep = (s_bin >= 0) & (s_bin < n_s) & (t_bin >= 0) & (t_bin < n_t)
    corr = np.full((n_t, n_s), np.nan)
    for j in range(n_t):
        for i in range(n_s):
            here = keep & (s_bin == i) & (t_bin == j)
            if here.sum() >= MIN_COUNT:
                corr[j, i] = np.corrcoef(p.d_salt[here], p.d_temp[here])[0, 1]
    return corr


def correlation_grids(fields: xr.Dataset) -> tuple[dict[str, FloatArray], FloatArray, FloatArray]:
    all_temp = fields["temp"].to_numpy()
    all_temp = all_temp[np.isfinite(all_temp) & np.isfinite(fields["salt"].to_numpy())]
    t_range = (float(np.percentile(all_temp, 0.5)), float(np.percentile(all_temp, 99.5)))
    s_edges = np.linspace(*SALINITY_RANGE, N_SALINITY_EDGES)
    t_edges = np.linspace(*t_range, N_TEMPERATURE_EDGES)
    grids = {
        name: local_correlation(region_points(fields, name), s_edges, t_edges) for name in ORDER
    }
    return grids, s_edges, t_edges


def median_correlations(grids: dict[str, FloatArray]) -> dict[str, float]:
    return {
        name: float(np.nanmedian(g)) if np.isfinite(g).any() else float("nan")
        for name, g in grids.items()
    }


def _isopycnals(ax: Any, s_range: tuple[float, float], t_range: tuple[float, float]) -> None:
    ss, tt = np.meshgrid(np.linspace(*s_range, 180), np.linspace(*t_range, 180))
    sigma = gsw.sigma0(ss, tt)
    levels = np.arange(
        np.floor(np.nanmin(sigma) * 2) / 2, np.ceil(np.nanmax(sigma) * 2) / 2 + 0.25, 0.5
    )
    contours = ax.contour(ss, tt, sigma, levels=levels, colors="k", linewidths=0.45, alpha=0.28)
    ax.clabel(contours, contours.levels[::2], inline=True, fontsize=6, fmt="%.1f")


def plot(grids: dict[str, FloatArray], s_edges: FloatArray, t_edges: FloatArray) -> Figure:
    occupied = np.logical_or.reduce([np.isfinite(g) for g in grids.values()])
    s_lo, s_hi = s_edges[:-1][occupied.any(axis=0)].min(), s_edges[1:][occupied.any(axis=0)].max()
    t_lo, t_hi = t_edges[:-1][occupied.any(axis=1)].min(), t_edges[1:][occupied.any(axis=1)].max()
    s_pad, t_pad = 0.04 * (s_hi - s_lo), 0.04 * (t_hi - t_lo)

    ncols, nrows = 3, int(np.ceil(len(ORDER) / 3))
    fig, axes_grid = plt.subplots(
        nrows, ncols, figsize=(4.4 * ncols, 3.9 * nrows), constrained_layout=True
    )
    axes = axes_grid.ravel()
    norm = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)
    medians = median_correlations(grids)
    mesh = None
    for ax, name in zip(axes, ORDER, strict=False):
        mesh = ax.pcolormesh(
            s_edges, t_edges, grids[name], cmap="RdBu_r", norm=norm, shading="auto"
        )
        _isopycnals(ax, (s_lo, s_hi), (t_lo, t_hi))
        ax.set_title(f"{name}   (median r = {medians[name]:+.2f})", fontsize=11)
        ax.set_xlim(s_lo - s_pad, s_hi + s_pad)
        ax.set_ylim(t_lo - t_pad, t_hi + t_pad)
        ax.set_xlabel("Background salinity")
        ax.set_ylabel("Background temperature")
        ax.grid(True, alpha=0.12, lw=0.5)
    empty = axes[len(ORDER) :]
    for ax in empty:
        ax.set_axis_off()
    fig.suptitle(
        "Local excess-temperature and salinity correlation in background T-S space", fontsize=14
    )
    fig.canvas.draw()
    last, left, right = (
        axes[len(ORDER) - 1].get_position(),
        empty[0].get_position(),
        empty[-1].get_position(),
    )
    bar_h = 0.03
    cax = fig.add_axes(
        (left.x0, last.y0 + 0.5 * last.height - 0.5 * bar_h, right.x1 - left.x0, bar_h)
    )
    assert mesh is not None
    fig.colorbar(
        mesh, cax=cax, orientation="horizontal", label=r"local Pearson $r(\Delta S_e, \Delta T_e)$"
    )
    return fig


def main(out_dir: Path) -> list[Path]:
    ds = open_store("goship").sel(depth=slice(0, DEPTH_MAX))
    grids, s_edges, t_edges = correlation_grids(combined_fields(ds).compute())
    return [save(plot(grids, s_edges, t_edges), out_dir / "Fig07.png")]
