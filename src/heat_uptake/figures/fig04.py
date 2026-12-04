"""Fig. 4: upper 1000 m excess temperature trends from full GLODAP (a) and GO-SHIP (b), and (c)
the distributions of both as kernel density estimates.

alpha_T = 0.009; the profile-smoothing estimates are combined with inverse-variance weights.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.figure import Figure
from scipy.stats import gaussian_kde

from heat_uptake import config
from heat_uptake.combine import combine_epsilon, per_decade
from heat_uptake.figures.common import TEMP_TREND_LABEL, add_land, save
from heat_uptake.store import open_store

LIMIT: Final = 0.4
PRODUCTS: Final = (
    ("glodap", "Full GLODAP dataset", "steelblue"),
    ("goship", "GO-SHIP only", "darkorange"),
)


def upper_ocean_trend(ds: xr.Dataset) -> xr.DataArray:
    """Per-decade 0-1000 m mean excess temperature trend at the central alpha."""
    value, _ = combine_epsilon(ds, "excess_temp", alpha=config.ALPHA_CENTRAL)
    return per_decade(value.sel(depth=slice(0, 1000)).mean("depth")).compute()


def kde_curve(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    finite = values[np.isfinite(values)]
    return np.asarray(gaussian_kde(finite)(grid))


def plot(fields: dict[str, xr.DataArray]) -> Figure:
    fig = plt.figure(figsize=(16, 11))
    grid = fig.add_gridspec(
        3, 2, width_ratios=[4, 1], height_ratios=[1, 1, 0.07], wspace=0.05, hspace=0.2
    )
    maps = [fig.add_subplot(grid[i, 0], projection=ccrs.PlateCarree()) for i in range(2)]
    ax_kde = fig.add_subplot(grid[0:2, 1])
    ax_bar = fig.add_subplot(grid[2, :])
    y = np.linspace(-LIMIT, LIMIT, 500)
    image = None
    for ax, (product, title, colour), tag in zip(maps, PRODUCTS, "ab", strict=True):
        field = fields[product]
        image = field.plot.pcolormesh(
            ax=ax,
            transform=ccrs.PlateCarree(),
            x="longitude",
            y="latitude",
            cmap="RdBu_r",
            vmin=-LIMIT,
            vmax=LIMIT,
            add_colorbar=False,
            add_labels=False,
        )
        add_land(ax)
        ax.set_global()
        gridlines = ax.gridlines(draw_labels=True, linewidth=0.5, alpha=0.5)
        gridlines.top_labels = gridlines.right_labels = False
        ax.set_title(f"Excess temperature trends ({title})", fontsize=12)
        ax.text(0.01, 0.98, f"({tag})", transform=ax.transAxes, fontsize=13, va="top")
        density = kde_curve(field.to_numpy().ravel(), y)
        ax_kde.plot(density, y, color=colour, lw=2, label=title)
        ax_kde.fill_betweenx(y, density, alpha=0.2, color=colour)
    ax_kde.axhline(0.0, color="black", ls="--", lw=0.8, alpha=0.6)
    ax_kde.set_ylim(-LIMIT, LIMIT)
    ax_kde.set_xlabel("Density")
    ax_kde.yaxis.tick_right()
    ax_kde.yaxis.set_label_position("right")
    ax_kde.set_ylabel("Excess temperature trend (°C decade$^{-1}$)")
    ax_kde.legend(fontsize=9, loc="lower right")
    ax_kde.text(0.09, 0.98, "(c)", transform=ax_kde.transAxes, fontsize=13, va="top")
    assert image is not None
    fig.colorbar(image, cax=ax_bar, orientation="horizontal").set_label(
        TEMP_TREND_LABEL, fontsize=11
    )
    return fig


def main(out_dir: Path) -> list[Path]:
    fields = {product: upper_ocean_trend(open_store(product)) for product, _, _ in PRODUCTS}
    return [save(plot(fields), out_dir / "Fig04.png")]
