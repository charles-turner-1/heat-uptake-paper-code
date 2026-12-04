"""Fig. 7: local correlation between excess salinity and excess temperature trends in background
T-S space, per region, upper 1000 m.

Trends are the alpha_T-ensemble estimate; background temperature/salinity are combined over
epsilon_0 and alpha_T with inverse-variance weights. Each T-S bin with at least MIN_COUNT points
(grid cell x 10 m level) is coloured by the Spearman rank correlation of the two trends within it,
so the few very large values from axis alignment do not dominate.

``statistics`` gives the numbers quoted with the figure: the same correlation across grid cells at
fixed depth and for 0-1000 m column means, grid cells per bin, and the excess-salinity trend
against background salinity. Ported from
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
from scipy import stats

from heat_uptake.combine import combine_ensemble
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
    cell: FloatArray


def combined_fields(ds: xr.Dataset) -> xr.Dataset:
    """Trends (per decade, ensemble estimate) and background T, S (inverse-variance weighted
    over epsilon_0 and alpha_T)."""
    dims = ["epsilon_0", "alpha"]
    out = {}
    for field, short in (("excess_temp", "temp"), ("excess_salt", "salt")):
        trend, _ = combine_ensemble(ds, field)
        out[f"d_{short}"] = 10.0 * trend
        se = ds[f"{field}_trend_se"]
        valid = np.isfinite(se) & (se > 0)
        weights = (1.0 / se.where(valid) ** 2).where(valid)
        background = ds[f"background_{short}"]
        out[short] = (background * weights).sum(dims, skipna=True) / weights.sum(dims, skipna=True)
    return xr.Dataset(out).where(lambda d: np.isfinite(d))


def region_points(fields: xr.Dataset, region: str) -> Points:
    box = fields.where(region_mask(fields, REGIONS[region]))
    n_lat, n_lon = box.sizes["latitude"], box.sizes["longitude"]
    cell = xr.DataArray(
        np.arange(n_lat * n_lon, dtype=float).reshape(n_lat, n_lon), dims=("latitude", "longitude")
    ).broadcast_like(box["temp"])
    arrays = [box[v].to_numpy().ravel() for v in ("salt", "temp", "d_salt", "d_temp")]
    arrays.append(cell.transpose(*box["temp"].dims).to_numpy().ravel())
    ok = np.logical_and.reduce([np.isfinite(a) for a in arrays])
    return Points(*(a[ok] for a in arrays))


def _bins(p: Points, s_edges: FloatArray, t_edges: FloatArray) -> list[npt.NDArray[np.bool_]]:
    """Masks of the points in each T-S bin with at least MIN_COUNT points, row-major (T, S)."""
    n_s, n_t = len(s_edges) - 1, len(t_edges) - 1
    s_bin = np.digitize(p.salt, s_edges) - 1
    t_bin = np.digitize(p.temp, t_edges) - 1
    return [(s_bin == i) & (t_bin == j) for j in range(n_t) for i in range(n_s)]


def local_correlation(p: Points, s_edges: FloatArray, t_edges: FloatArray) -> FloatArray:
    """Spearman rho(d_salt, d_temp) per T-S bin (rows: temperature, columns: salinity)."""
    n_s, n_t = len(s_edges) - 1, len(t_edges) - 1
    corr = np.full(n_t * n_s, np.nan)
    for k, here in enumerate(_bins(p, s_edges, t_edges)):
        if here.sum() >= MIN_COUNT:
            corr[k] = stats.spearmanr(p.d_salt[here], p.d_temp[here])[0]
    return corr.reshape(n_t, n_s)


def cells_per_bin(p: Points, s_edges: FloatArray, t_edges: FloatArray) -> float:
    """Median number of distinct grid cells in the bins that are plotted."""
    counts = [
        len(np.unique(p.cell[here]))
        for here in _bins(p, s_edges, t_edges)
        if here.sum() >= MIN_COUNT
    ]
    return float(np.median(counts)) if counts else float("nan")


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
    ax.clabel(contours, contours.levels[::2], inline=True, fontsize=6, fmt=r"$\sigma_0$ %.1f")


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
        ax.set_title(rf"{name}   (median $\rho$ = {medians[name]:+.2f})", fontsize=11)
        ax.set_xlim(s_lo - s_pad, s_hi + s_pad)
        ax.set_ylim(t_lo - t_pad, t_hi + t_pad)
        ax.set_xlabel("Background salinity")
        ax.set_ylabel(r"Background $\theta$ ($^{\circ}$C)")
        ax.grid(True, alpha=0.12, lw=0.5)
    empty = axes[len(ORDER) :]
    for ax in empty:
        ax.set_axis_off()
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
        mesh,
        cax=cax,
        orientation="horizontal",
        label=r"local Spearman $\rho(\mathrm{d}S_e/\mathrm{d}t,\ \mathrm{d}\theta_e/\mathrm{d}t)$",
    )
    return fig


@dataclass(frozen=True)
class RegionStats:
    local_median: float  # median Spearman rho over T-S bins
    cells_per_bin: float
    fixed_depth: float  # median over 10 m levels of rho across grid cells
    column: float  # rho across grid cells of 0-1000 m mean trends
    column_p: float
    column_n: int


@dataclass(frozen=True)
class SalinityAgainstBackground:
    slope: float  # decade^-1 per unit salinity
    rho: float
    spread: float  # standard deviation of the trends, decade^-1
    n: int


def statistics(
    fields: xr.Dataset,
) -> tuple[dict[str, RegionStats], SalinityAgainstBackground]:
    grids, s_edges, t_edges = correlation_grids(fields)
    medians = median_correlations(grids)
    out = {}
    for name in ORDER:
        box = fields.where(region_mask(fields, REGIONS[name]))
        levels = []
        for z in box["depth"].to_numpy():
            x = box["d_salt"].sel(depth=z).to_numpy().ravel()
            y = box["d_temp"].sel(depth=z).to_numpy().ravel()
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() >= MIN_COUNT:
                levels.append(stats.spearmanr(x[ok], y[ok])[0])
        x = box["d_salt"].mean("depth").to_numpy().ravel()
        y = box["d_temp"].mean("depth").to_numpy().ravel()
        ok = np.isfinite(x) & np.isfinite(y)
        rho, p = stats.spearmanr(x[ok], y[ok])
        out[name] = RegionStats(
            medians[name],
            cells_per_bin(region_points(fields, name), s_edges, t_edges),
            float(np.median(levels)),
            float(rho),
            float(p),
            int(ok.sum()),
        )
    x, y = fields["salt"].to_numpy().ravel(), fields["d_salt"].to_numpy().ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    fit = stats.linregress(x[ok], y[ok])
    background = SalinityAgainstBackground(
        float(fit.slope), float(stats.spearmanr(x[ok], y[ok])[0]), float(y[ok].std()), int(ok.sum())
    )
    return out, background


def main(out_dir: Path) -> list[Path]:
    ds = open_store("goship").sel(depth=slice(0, DEPTH_MAX))
    grids, s_edges, t_edges = correlation_grids(combined_fields(ds).compute())
    return [save(plot(grids, s_edges, t_edges), out_dir / "Fig07.png")]
