"""Figs. 5 and 6: regional mean excess temperature and salinity trend profiles, with a map.

Profiles are simple means across grid cells in each box, at alpha_T = 0.009, after combining the
profile-smoothing (epsilon_0) estimates with inverse-variance weights; a 100 m running mean is
applied for display. Shading is a 95% interval for the regional mean, combining the per-cell
95% intervals with grid cells treated as independent. Depths with fewer than MIN_SOLID cells are
dotted; fewer than MIN_DRAWN are not drawn.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import cartopy.crs as ccrs
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.figure import Figure

from heat_uptake import config
from heat_uptake.combine import combine_epsilon, independent_mean_interval, per_decade
from heat_uptake.figures.common import (
    LINE_STYLES,
    REGION_COLOURS,
    SALT_TREND_LABEL,
    TEMP_TREND_LABEL,
    add_land,
    save,
)
from heat_uptake.regions import BASINS, REGIONS, Box, exclude_outliers, region_mask
from heat_uptake.store import open_store

MIN_SOLID: Final = 5
MIN_DRAWN: Final = 2
SMOOTH_LEVELS: Final = 10  # 100 m


@dataclass(frozen=True)
class FieldSpec:
    field: str
    label: str
    map_limit: float
    filename: str


SPECS: Final = (
    FieldSpec("excess_temp", TEMP_TREND_LABEL, 0.4, "Fig05.png"),
    FieldSpec("excess_salt", SALT_TREND_LABEL, 0.1, "Fig06.png"),
)


@dataclass(frozen=True)
class RegionalProfile:
    mean: xr.DataArray
    se: xr.DataArray
    n_cells: xr.DataArray


def combined_field(ds: xr.Dataset, field: str) -> tuple[xr.DataArray, xr.DataArray]:
    """Per-decade trend and 95% half-width at the central alpha, epsilon combined, outliers
    excluded."""
    value, half = combine_epsilon(ds, field, alpha=config.ALPHA_CENTRAL)
    return (
        exclude_outliers(per_decade(value)).compute(),
        exclude_outliers(per_decade(half)).compute(),
    )


def regional_profile(value: xr.DataArray, se: xr.DataArray, box: Box) -> RegionalProfile:
    mask = region_mask(value, box)
    v, e = value.where(mask), se.where(mask)
    horizontal = ("latitude", "longitude")
    return RegionalProfile(
        v.mean(horizontal),
        independent_mean_interval(e.where(v.notnull()), horizontal),
        v.notnull().sum(horizontal),
    )


def _visible_segments(lon_min: float, lon_max: float) -> list[tuple[float, float]]:
    if lon_min == -180 and lon_max == 180:
        return [(-180.0, 180.0)]
    segments, start = [], float(lon_min)
    while start < lon_max:
        visible = ((start + 180) % 360) - 180
        stop = min(float(lon_max), start + (180 - visible))
        segments.append((visible, visible + (stop - start)))
        start = stop
    return segments


def _style(region: str) -> str:
    for names in BASINS.values():
        if region in names:
            return LINE_STYLES[names.index(region)]
    raise KeyError(region)


def plot(value: xr.DataArray, se: xr.DataArray, spec: FieldSpec) -> Figure:
    fig = plt.figure(figsize=(14, 13))
    grid = gridspec.GridSpec(2, 3, figure=fig, height_ratios=[1, 1.15], hspace=0.18, wspace=0.08)
    axes = [fig.add_subplot(grid[0, i]) for i in range(3)]
    for ax in axes[1:]:
        ax.sharey(axes[0])
        ax.tick_params(labelleft=False)
    ax_map = fig.add_subplot(grid[1, :], projection=ccrs.PlateCarree())

    lo, hi = np.inf, -np.inf
    for ax, (basin, names), tag in zip(axes, BASINS.items(), "abc", strict=True):
        for region in names:
            prof = regional_profile(value, se, REGIONS[region])
            drawn = prof.n_cells >= MIN_DRAWN
            roll = {"depth": SMOOTH_LEVELS}
            mean = prof.mean.where(drawn).rolling(roll, center=True, min_periods=5).mean()
            half = prof.se.where(drawn).rolling(roll, center=True, min_periods=5).mean()
            z, colour = mean["depth"].to_numpy(), REGION_COLOURS[region]
            solid = (prof.n_cells >= MIN_SOLID).to_numpy()
            ax.fill_betweenx(
                z,
                (mean - half).to_numpy(),
                (mean + half).to_numpy(),
                color=colour,
                alpha=0.15,
                lw=0,
            )
            ax.plot(
                np.where(solid, mean, np.nan),
                z,
                color=colour,
                lw=2,
                ls=_style(region),
                label=region,
            )
            ax.plot(np.where(~solid, mean, np.nan), z, color=colour, lw=1.2, ls=":")
            lo = min(lo, float(np.nanmin(mean)))
            hi = max(hi, float(np.nanmax(mean)))
        ax.axvline(0, color="#555555", lw=0.8)
        ax.grid(True, color="#dddddd", lw=0.6)
        ax.set_title(basin, fontsize=13)
        ax.text(0.02, 0.98, f"({tag})", transform=ax.transAxes, va="top", fontsize=12)
        ax.set_xlabel(spec.label, fontsize=11)
        ax.legend(loc="lower right", fontsize=8.5, framealpha=0.95, handlelength=3)
    pad = 0.4 * (hi - lo)  # limits follow the profiles; wide shading is clipped
    for ax in axes:
        ax.set_xlim(lo - pad, hi + pad)
    axes[0].set_ylim(6000, 0)
    axes[0].set_ylabel("Depth (m)", fontsize=11)

    upper = value.sel(depth=slice(0, 1000)).mean("depth")
    image = upper.plot.pcolormesh(
        ax=ax_map,
        transform=ccrs.PlateCarree(),
        x="longitude",
        y="latitude",
        cmap="RdBu_r",
        vmin=-spec.map_limit,
        vmax=spec.map_limit,
        add_colorbar=False,
        add_labels=False,
    )
    add_land(ax_map)
    for region, box in REGIONS.items():
        segments = _visible_segments(box.lon_min, box.lon_max)
        for s0, s1 in segments:
            ax_map.add_patch(
                mpatches.Rectangle(
                    (s0, box.lat_min),
                    s1 - s0,
                    box.lat_max - box.lat_min,
                    lw=2.2,
                    ls=_style(region),
                    edgecolor=REGION_COLOURS[region],
                    facecolor="none",
                    transform=ccrs.PlateCarree(),
                    zorder=3,
                )
            )
        # Labels above each box, except: Subtropical North Pacific at its western end (clear of
        # the subpolar box), Southern Ocean inside, and boxes reaching the map top to their right.
        seg = segments[0] if region == "Subtropical North Pacific" else segments[-1]
        x, y, ha = seg[1] - 1, box.lat_max + 1, "right"
        if region == "Southern Ocean":
            x, y = 175, box.lat_min + 1.5
        elif box.lat_max >= 75:
            x, y, ha = box.lon_max + 2, box.lat_min, "left"
        ax_map.text(
            x,
            y,
            region,
            transform=ccrs.PlateCarree(),
            ha=ha,
            va="bottom",
            fontsize=8,
            color="#222222",
            zorder=4,
            clip_on=True,
            bbox={
                "boxstyle": "round,pad=0.2",
                "facecolor": "white",
                "edgecolor": REGION_COLOURS[region],
                "lw": 1.5,
            },
        )
    ax_map.set_global()
    gridlines = ax_map.gridlines(draw_labels=True, lw=0.5, alpha=0.5)
    gridlines.top_labels = gridlines.right_labels = False
    ax_map.text(
        0.01,
        0.97,
        "(d)",
        transform=ax_map.transAxes,
        va="top",
        fontsize=12,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
    )
    cbar = fig.colorbar(image, ax=ax_map, orientation="horizontal", pad=0.07, shrink=0.6)
    cbar.set_label(spec.label.replace("trend", "trend, 0-1000 m mean"), fontsize=11)
    return fig


def main(out_dir: Path) -> list[Path]:
    ds = open_store("goship")
    paths = []
    for spec in SPECS:
        value, se = combined_field(ds, spec.field)
        paths.append(save(plot(value, se, spec), out_dir / spec.filename))
    return paths
