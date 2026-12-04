"""Build and open the trend store.

`build_store` turns the per-cell NetCDF files written by the Julia gridding into one Zarr store
with a group per product (``goship``, ``glodap``) and an ``example_cell`` group for Figs. 2-3.
Each product group holds, on the full horizontal grid:

* ``excess_temp_*`` and ``excess_salt_*`` trend statistics (per year), dims
  (latitude, longitude, depth, epsilon_0, alpha);
* ``background_temp``, ``background_salt``, ``background_dic``: the mean over occupations, dims
  (latitude, longitude, depth, epsilon_0);
* ``n_occupations``: number of occupations in each cell.

Masking below the sea floor happens once, in the gridding; `check_product` verifies it held.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Final, cast

import dask.array as da
import numpy as np
import pandas as pd
import xarray as xr

from heat_uptake import config
from heat_uptake.decomposition import decompose
from heat_uptake.inputs import cruise_dates
from heat_uptake.trends import STATS, fit_trends

LATITUDES: Final = np.arange(-75.0, 80.0 + 1e-9, 2.5)
LONGITUDES: Final = np.arange(-180.0, 180.0 + 1e-9, 2.5)
DEPTHS: Final = np.arange(0.0, 6000.0 + 1e-9, 10.0)
FIELDS: Final = ("excess_temp", "excess_salt")
TREND_VARS: Final = tuple(f"{f}_{s}" for f in FIELDS for s in STATS)
BACKGROUND_VARS: Final = {
    "background_temp": "TMP",
    "background_salt": "SAL",
    "background_dic": "DIC",
}

#: Cell shown in Figs. 2-3: a subtropical North Atlantic cell (six occupations, 1992-2015) whose
#: profile-smoothing estimates show axis alignment near the bottom, at depths that move with epsilon_0.
EXAMPLE_CELL: Final = (25.0, -32.5)

_CELL_NAME = re.compile(r"lat(-?\d+\.\d+)_lon(-?\d+\.\d+)\.nc$")


def cell_location(path: Path) -> tuple[float, float]:
    match = _CELL_NAME.search(path.name)
    if match is None:
        raise ValueError(f"not a cell file name: {path.name}")
    return float(match.group(1)), float(match.group(2))


def occupation_times(cell: xr.Dataset, dates: pd.Series) -> np.ndarray:
    """Each occupation's mean cruise date, rounded to float32 as in the published product."""
    codes = [str(c) for c in cell["expocode"].to_numpy()]
    missing = [c for c in codes if c not in dates.index]
    if missing:
        raise KeyError(f"no cruise date for {missing}")
    return dates.loc[codes].to_numpy(dtype=np.float32).astype(np.float64)


def sort_by_time(cell: xr.Dataset, dates: pd.Series) -> tuple[xr.Dataset, np.ndarray]:
    """Occupations in date order, with their times.

    The order matters only through float32 rounding in the background mean, but that rounding is
    amplified near axis alignment, so the published product's order (by date) is kept.
    """
    time = occupation_times(cell, dates)
    order = np.argsort(time, kind="stable")
    return cell.isel(profile=order), time[order]


def alpha_profile(alpha: float, background_temp: xr.DataArray) -> float | xr.DataArray:
    """alpha_T for one ensemble member: constant, or falling with background temperature."""
    if config.ALPHA_TEMPERATURE_SLOPE == 0.0:
        return alpha
    return alpha - config.ALPHA_TEMPERATURE_SLOPE * background_temp


def cell_products(
    cell: xr.Dataset, dates: pd.Series, alphas: Sequence[float] = config.ALPHAS
) -> xr.Dataset:
    """Decomposition and trends for one gridded cell (dims depth, epsilon_0, alpha)."""
    cell, time = sort_by_time(cell, dates)
    background = {name: cell[var].mean("profile") for name, var in BACKGROUND_VARS.items()}
    per_alpha = []
    for alpha in alphas:
        parts = decompose(
            background["background_temp"],
            cell["TMP"],
            background["background_salt"],
            cell["SAL"],
            background["background_dic"],
            cell["DIC"],
            alpha=alpha_profile(alpha, background["background_temp"]),
        )
        fields = {}
        for field, values in (
            ("excess_temp", parts.excess_temp),
            ("excess_salt", parts.excess_salt),
        ):
            fit = fit_trends(values, time)
            fields.update({f"{field}_{stat}": fit[stat] for stat in STATS})
        per_alpha.append(xr.Dataset(fields))
    trends = xr.concat(per_alpha, dim=pd.Index(np.asarray(alphas, dtype=np.float32), name="alpha"))
    out = trends.assign(
        {k: v.astype(np.float32) for k, v in background.items()}
        | {"n_occupations": xr.DataArray(np.int16(cell.sizes["profile"]))}
    )
    return out.drop_vars([c for c in out.coords if c not in ("depth", "epsilon_0", "alpha")])


# --------------------------------------------------------------------------- assembly


def _template(epsilons: np.ndarray, alphas: Sequence[float]) -> xr.Dataset:
    ny, nx, nz, ne, na = len(LATITUDES), len(LONGITUDES), len(DEPTHS), len(epsilons), len(alphas)
    chunks5 = (1, nx, nz, ne, na)
    data_vars: dict[str, tuple[tuple[str, ...], da.Array]] = {
        v: (
            ("latitude", "longitude", "depth", "epsilon_0", "alpha"),
            da.full((ny, nx, nz, ne, na), np.nan, dtype=np.float32, chunks=chunks5),
        )
        for v in TREND_VARS
    }
    for v in BACKGROUND_VARS:
        data_vars[v] = (
            ("latitude", "longitude", "depth", "epsilon_0"),
            da.full((ny, nx, nz, ne), np.nan, dtype=np.float32, chunks=(1, nx, nz, ne)),
        )
    data_vars["n_occupations"] = (
        ("latitude", "longitude"),
        da.zeros((ny, nx), dtype=np.int16, chunks=(1, nx)),
    )
    return xr.Dataset(
        data_vars,
        coords={
            "latitude": LATITUDES,
            "longitude": LONGITUDES,
            "depth": DEPTHS,
            "epsilon_0": epsilons.astype(np.float32),
            "alpha": np.asarray(alphas, dtype=np.float32),
        },
        attrs={"alpha_scheme": config.ALPHA_SCHEME},
    )


_DATES: pd.Series | None = None


def _init_worker(dates: pd.Series) -> None:
    global _DATES
    _DATES = dates


def _process(path: Path, alphas: Sequence[float]) -> tuple[float, float, xr.Dataset]:
    assert _DATES is not None
    lat, lon = cell_location(path)
    with xr.open_dataset(path) as cell:
        return lat, lon, cell_products(cell.load(), _DATES, alphas)


def build_product(
    product: str,
    store: Path,
    dates: pd.Series,
    alphas: Sequence[float] = config.ALPHAS,
    workers: int | None = None,
    cells: Iterable[Path] | None = None,
) -> int:
    """Write one product group. Returns the number of cells written."""
    files = sorted(cells if cells is not None else config.cells_dir(product).glob("lat*_lon*.nc"))
    if not files:
        raise FileNotFoundError(f"no gridded cells for {product} in {config.cells_dir(product)}")
    with xr.open_dataset(files[0]) as first:
        epsilons = first["epsilon_0"].to_numpy()
    template = _template(epsilons, alphas)
    template.to_zarr(store, group=product, mode="w", compute=False)

    by_row: dict[float, list[Path]] = {}
    for f in files:
        by_row.setdefault(cell_location(f)[0], []).append(f)
    lon_index = {round(float(x), 3): i for i, x in enumerate(LONGITUDES)}
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(dates,)) as pool:
        for lat, row_files in sorted(by_row.items()):
            i = int(np.argmin(np.abs(LATITUDES - lat)))
            # deep=True: identical dask `full` arrays compute to one shared buffer otherwise.
            row = template.isel(latitude=slice(i, i + 1)).compute().copy(deep=True)
            for _, lon, ds in pool.map(_process, row_files, [alphas] * len(row_files)):
                j = lon_index[round(lon, 3)]
                for v in ds.data_vars:
                    row[v][0, j] = ds[v].transpose(*row[v].dims[2:]).to_numpy()
            row = row.drop_vars(["depth", "epsilon_0", "alpha", "longitude"])
            row.to_zarr(store, group=product, region={"latitude": slice(i, i + 1)})
    return len(files)


def build_example_cell(
    store: Path, dates: pd.Series, location: tuple[float, float] = EXAMPLE_CELL
) -> None:
    """Per-occupation excess temperature and per-epsilon trends for Figs. 2-3."""
    lat, lon = location
    path = config.cells_dir("goship") / f"lat{lat}_lon{lon}.nc"
    with xr.open_dataset(path) as raw:
        cell, time = sort_by_time(raw.load(), dates)
    parts = decompose(
        cell["TMP"].mean("profile"),
        cell["TMP"],
        cell["SAL"].mean("profile"),
        cell["SAL"],
        cell["DIC"].mean("profile"),
        cell["DIC"],
        alpha=alpha_profile(config.ALPHA_CENTRAL, cell["TMP"].mean("profile")),
    )
    fit = fit_trends(parts.excess_temp, time)
    out = xr.Dataset(
        {
            "excess_temp": parts.excess_temp.astype(np.float32),
            "decimal_year": ("profile", time),
            "expocode": ("profile", cell["expocode"].to_numpy().astype(str)),
        }
        | {f"excess_temp_{k}": fit[k] for k in STATS},
        attrs={
            "latitude": lat,
            "longitude": lon,
            "alpha": config.ALPHA_CENTRAL,
            "alpha_scheme": config.ALPHA_SCHEME,
        },
    )
    out.to_zarr(store, group="example_cell", mode="w")


def build_store(
    products: Sequence[str] = config.PRODUCTS,
    store: Path | None = None,
    workers: int | None = None,
    example_cell: bool = True,
) -> Path:
    if store is None:
        target = config.store_path()
        store = target if isinstance(target, Path) else config.local_store_path()
    dates = cruise_dates()
    for product in products:
        n = build_product(product, store, dates, workers=workers)
        problems = check_product(open_store(product, store))
        if problems:
            raise RuntimeError(f"{product}: " + "; ".join(problems))
        print(f"{product}: {n} cells written to {store}")
    if example_cell:
        build_example_cell(store, dates)
    return store


# --------------------------------------------------------------------------- reading and checks


def open_store(group: str, store: Path | str | None = None) -> xr.Dataset:
    """Open one group of the store: local Zarr, or Arraylake for an ``arraylake://`` URI."""
    from heat_uptake import remote

    store = store or config.store_path()
    if remote.is_remote(store):
        ds = remote.open_group(str(store), group)
    else:
        ds = cast(xr.Dataset, xr.open_zarr(store, group=group))
    scheme = ds.attrs.get("alpha_scheme", "constant")
    if scheme != config.ALPHA_SCHEME:
        raise ValueError(
            f"{store} [{group}] was built with alpha scheme {scheme!r} but HEAT_UPTAKE_ALPHA is "
            f"{config.ALPHA_SCHEME!r}"
        )
    return ds


def check_product(ds: xr.Dataset) -> list[str]:
    """Sanity checks on a product group; returns a list of problems (empty if fine)."""
    problems: list[str] = []
    trend = ds["excess_temp_trend"].isel(epsilon_0=0, alpha=0)
    columns = trend.notnull().sum(("latitude", "longitude")).compute().to_numpy()
    if np.any(np.diff(columns) > 0):
        problems.append("number of cells with data increases with depth somewhere")
    se = ds["excess_temp_trend_se"]
    if bool((se <= 0).any().compute()):
        problems.append("non-positive trend standard errors")
    below_floor = trend.notnull() & ds["background_temp"].isel(epsilon_0=0).isnull()
    if bool(below_floor.any().compute()):
        problems.append("trends where the background profile is masked")
    return problems
