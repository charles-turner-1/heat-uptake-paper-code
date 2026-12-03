"""Regional boxes used in Figs. 5-7 and Table 1, with dateline-aware selection."""

from __future__ import annotations

from typing import Final, NamedTuple

import numpy as np
import xarray as xr


class Box(NamedTuple):
    """Longitudes may exceed 180 to cross the dateline (e.g. 140 to 240 = 140E to 120W)."""

    lon_min: float
    lon_max: float
    lat_min: float
    lat_max: float


REGIONS: Final = {
    "Subpolar North Atlantic": Box(-60, 10, 50, 80),
    "Subtropical North Atlantic": Box(-80, -10, 20, 40),
    "Subtropical South Atlantic": Box(-60, 20, -35, -10),
    "Subpolar North Pacific": Box(140, 240, 40, 60),
    "Subtropical North Pacific": Box(120, 240, 10, 35),
    "Subtropical Southern Indopacific": Box(40, 290, -35, -10),
    "Southern Ocean": Box(-180, 180, -80, -40),
}

BASINS: Final = {
    "Atlantic": (
        "Subpolar North Atlantic",
        "Subtropical North Atlantic",
        "Subtropical South Atlantic",
    ),
    "Indo-Pacific": (
        "Subpolar North Pacific",
        "Subtropical North Pacific",
        "Subtropical Southern Indopacific",
    ),
    "Southern Ocean": ("Southern Ocean",),
}

#: Grid cells excluded from regional statistics: two Southern Ocean outliers (Fig. 4, near 105W).
EXCLUDED_CELLS: Final = ((-67.5, -107.5), (-67.5, -105.0))


def region_mask(da: xr.DataArray | xr.Dataset, box: Box) -> xr.DataArray:
    """Boolean (latitude, longitude) mask for ``box``; handles boxes that cross the dateline."""
    lon = da["longitude"]
    lat = da["latitude"]
    if box.lon_min == -180 and box.lon_max == 180:
        in_lon = xr.ones_like(lon, dtype=bool)
    else:
        lon360 = np.mod(lon, 360)
        lo, hi = np.mod(box.lon_min, 360), np.mod(box.lon_max, 360)
        in_lon = (lon360 >= lo) & (lon360 <= hi) if lo <= hi else (lon360 >= lo) | (lon360 <= hi)
    return in_lon & (lat >= box.lat_min) & (lat <= box.lat_max)


def exclude_outliers(da: xr.DataArray) -> xr.DataArray:
    keep = xr.ones_like(da["latitude"] + da["longitude"], dtype=bool)
    for lat, lon in EXCLUDED_CELLS:
        keep = keep & ~((da["latitude"] == lat) & (da["longitude"] == lon))
    return da.where(keep)
