"""Figs. 2 and 3: the decomposition at one grid cell, for each profile-smoothing value.

Fig. 2: excess temperature of each occupation, relative to the mean of all occupations, against
time and depth, one panel per epsilon_0. Fig. 3: the excess temperature trend for each epsilon_0
with its 95% confidence interval, and (g) the inverse-variance weighted combination.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import matplotlib.pyplot as plt
import xarray as xr
from matplotlib.figure import Figure

from heat_uptake.combine import correlated_interval, per_decade
from heat_uptake.figures.common import save
from heat_uptake.store import open_store

PANELS: Final = "abcdef"
LIMIT: Final = 0.3


def plot_occupations(cell: xr.Dataset) -> Figure:
    fig, axes = plt.subplots(2, 3, figsize=(15, 10), sharex=True, sharey=True)
    excess = cell["excess_temp"].assign_coords(
        decimal_year=("profile", cell["decimal_year"].to_numpy())
    )
    image = None
    for k, ax in enumerate(axes.ravel()):
        image = excess.isel(epsilon_0=k).plot.pcolormesh(
            ax=ax,
            x="decimal_year",
            y="depth",
            vmin=-LIMIT,
            vmax=LIMIT,
            cmap="RdBu_r",
            add_colorbar=False,
        )
        ax.set_title(rf"$\epsilon_0$ = {float(cell['epsilon_0'][k]):.3f}")
        ax.set_xlabel("Date" if k >= 3 else "")
        ax.set_ylabel("Depth (m)" if k % 3 == 0 else "")
        ax.text(0.02, 0.96, f"({PANELS[k]})", transform=ax.transAxes, fontsize=12, va="top")
    axes[0, 0].set_ylim(6000, 0)
    assert image is not None
    fig.colorbar(
        image,
        ax=axes,
        location="right",
        shrink=0.9,
        extend="both",
        label=r"Excess temperature ($^{\circ}$C)",
    )
    return fig


def plot_trends(cell: xr.Dataset) -> Figure:
    depth = cell["depth"].to_numpy()
    fig = plt.figure(figsize=(20, 10))
    grid = fig.add_gridspec(2, 4, wspace=0.15, hspace=0.2)
    first = fig.add_subplot(grid[0, 0])
    axes = [first] + [
        fig.add_subplot(grid[k // 3, k % 3], sharex=first, sharey=first) for k in range(1, 6)
    ]
    for k, ax in enumerate(axes):
        trend = per_decade(cell["excess_temp_trend"].isel(epsilon_0=k)).to_numpy()
        lower = per_decade(cell["excess_temp_ci_lower"].isel(epsilon_0=k)).to_numpy()
        upper = per_decade(cell["excess_temp_ci_upper"].isel(epsilon_0=k)).to_numpy()
        ax.plot(trend, depth, color="black", lw=2)
        ax.fill_betweenx(depth, lower, upper, color="black", alpha=0.3)
        ax.set_title(rf"$\epsilon_0$ = {float(cell['epsilon_0'][k]):.2f}")
        ax.text(0.02, 0.98, f"({PANELS[k]})", transform=ax.transAxes, fontsize=12, va="top")
        if k >= 3:
            ax.set_xlabel(r"Trend ($^{\circ}$C decade$^{-1}$)")
        else:
            plt.setp(ax.get_xticklabels(), visible=False)
        if k % 3 == 0:
            ax.set_ylabel("Depth (m)")
        else:
            plt.setp(ax.get_yticklabels(), visible=False)

    combined, combined_half = correlated_interval(
        cell["excess_temp_trend"],
        cell["excess_temp_trend_se"],
        cell["excess_temp_ci_upper"],
        "epsilon_0",
    )
    mean, half = per_decade(combined).to_numpy(), per_decade(combined_half).to_numpy()
    right = fig.add_subplot(grid[:, 3], sharex=first)
    right.plot(mean, depth, color="black", lw=2)
    right.fill_betweenx(depth, mean - half, mean + half, color="black", alpha=0.3)
    right.set_title("(g) Weighted mean")
    right.set_xlabel(r"Trend ($^{\circ}$C decade$^{-1}$)")
    right.set_ylabel("Depth (m)")
    right.yaxis.set_label_position("right")
    right.yaxis.tick_right()
    for ax in [*axes, right]:
        ax.axvline(0.0, color="black", ls="--", alpha=0.5)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(-LIMIT, LIMIT)
        ax.set_ylim(6000, 0)
    return fig


def main(out_dir: Path) -> list[Path]:
    cell = open_store("example_cell").load()
    return [
        save(plot_occupations(cell), out_dir / "Fig02.png"),
        save(plot_trends(cell), out_dir / "Fig03.png"),
    ]
