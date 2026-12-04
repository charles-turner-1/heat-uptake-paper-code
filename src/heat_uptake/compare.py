"""Column-integrated excess and total heating, compared with published estimates.

For every GO-SHIP cell with a trend, the total potential-temperature trend and the excess
temperature trend are fitted at every depth and profile-smoothing value, combined over
epsilon_0 with inverse-variance weights (paper Eq. 14), and integrated over depth:
H = rho c_p sum(trend dz), in W m^-2. Cells are then grouped into the basins of Zika et al.
(2021, Table 1) and compared with their material warming, for a range of alpha_T.

Writes ``compare.md`` (the numbers quoted in the alpha_T discussion) and ``compare_cells.csv``.
Reads the gridded cells (``output/cells``), not the store, because the store holds no total trend.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
import xarray as xr

from heat_uptake import config
from heat_uptake.combine import inverse_variance_weighted
from heat_uptake.decomposition import decompose
from heat_uptake.inputs import cruise_dates
from heat_uptake.regions import EXCLUDED_CELLS
from heat_uptake.store import BACKGROUND_VARS, cell_location, sort_by_time
from heat_uptake.trends import fit_trends

RHO: Final = 1025.0  # kg m^-3
CP: Final = 3990.0  # J kg^-1 K^-1
DZ: Final = 10.0  # m
YEAR: Final = 365.25 * 86400.0  # s
OCEAN_AREA: Final = 3.61e14  # m^2
#: alpha_T values at which column heating is computed (K (umol/kg)^-1).
ALPHA_GRID: Final = (0.003, 0.005, 0.007, 0.009, 0.011, 0.014, 0.017, 0.020, 0.024)

#: Zika et al. (2021), Table 1: material warming (TW), its 2 s.d., and area fraction of the
#: global ocean; differences between 2006-11 and 2012-17.
ZIKA: Final = {
    "Southern Ocean": (90, 18, 0.27),
    "South Pacific": (53, 16, 0.15),
    "North Pacific": (82, 25, 0.23),
    "Indian Ocean": (45, 10, 0.12),
    "South Atlantic": (34, 11, 0.06),
    "North Atlantic (<44N)": (75, 33, 0.10),
    "North Atlantic (>44N)": (19, 6, 0.08),
}
ZIKA_GLOBAL: Final = (398, 81)
#: Zanna et al. (2019): passive (Green's function) ocean heat content change, 1990-2015, ZJ.
ZANNA_1990_2015: Final = (153, 44)
#: Bronselaer and Zanna (2020): global heat-carbon coupling range, J mol^-1.
BZ_RANGE: Final = (2e7, 6e7)

_DATES: pd.Series | None = None


def basin(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Approximate basins of Zika et al. (2021): Southern Ocean south of 32S, Atlantic split at 44N."""
    lon360 = np.mod(lon, 360)
    atl_west = np.where(lat < 9, -77, np.where(lat < 17, -85, -98))
    atl_east = np.where(lat < 30, 15, 0)
    atlantic = (lon >= atl_west) & (lon <= atl_east)
    indian = (lon360 >= 20) & (lon360 < 120)
    return np.select(
        [
            lat < -32,
            (lat < 0) & atlantic,
            (lat < 0) & indian,
            lat < 0,
            (lat >= 44) & (lon >= -100) & (lon <= 60),
            atlantic,
            indian & (lat < 32),
        ],
        [
            "Southern Ocean",
            "South Atlantic",
            "Indian Ocean",
            "South Pacific",
            "North Atlantic (>44N)",
            "North Atlantic (<44N)",
            "Indian Ocean",
        ],
        "North Pacific",
    )


def _column(trend: xr.DataArray, zmax: float | None) -> float:
    """Depth integral of a per-year temperature trend, W m^-2; NaN if no depth has a trend."""
    t = trend if zmax is None else trend.sel(depth=slice(0, zmax))
    if not bool(np.isfinite(t).any()):
        return float("nan")
    return float(RHO * CP * DZ * t.fillna(0.0).sum("depth") / YEAR)


def _init(dates: pd.Series) -> None:
    global _DATES
    _DATES = dates


def cell_columns(path: Path, alphas: Sequence[float] = ALPHA_GRID) -> dict[str, float]:
    assert _DATES is not None
    lat, lon = cell_location(path)
    with xr.open_dataset(path) as cell:
        cell, time = sort_by_time(cell.load(), _DATES)
    bg = {name: cell[var].mean("profile") for name, var in BACKGROUND_VARS.items()}
    out: dict[str, float] = {"lat": lat, "lon": lon}
    fits = {"total": cell["TMP"]}
    for a in alphas:
        parts = decompose(
            bg["background_temp"],
            cell["TMP"],
            bg["background_salt"],
            cell["SAL"],
            bg["background_dic"],
            cell["DIC"],
            alpha=a,
        )
        fits[f"excess_{a:g}"] = parts.excess_temp
    for name, values in fits.items():
        fit = fit_trends(values, time)
        mean, _ = inverse_variance_weighted(fit["trend"], fit["trend_se"], "epsilon_0")
        out[f"{name}_full"] = _column(mean, None)
        out[f"{name}_2000"] = _column(mean, 2000.0)
    return out


def cell_table(product: str = "goship", workers: int | None = None) -> pd.DataFrame:
    files = sorted(config.cells_dir(product).glob("lat*_lon*.nc"))
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(cruise_dates(),)) as pool:
        df = pd.DataFrame(pool.map(cell_columns, files, chunksize=8))
    df = df[np.isfinite(df["total_full"])]
    excluded = pd.Series(list(zip(df.lat, df.lon, strict=True))).isin(EXCLUDED_CELLS).to_numpy()
    df = pd.DataFrame(df[~excluded])
    df["weight"] = np.cos(np.deg2rad(df.lat))
    df["basin"] = basin(df.lat.to_numpy(), df.lon.to_numpy())
    return df


def _wmean(df: pd.DataFrame, col: str) -> float:
    return float(np.sum(df[col] * df.weight) / np.sum(df.weight))


def _solve(curve: np.ndarray, target: float) -> float:
    """alpha_T at which ``curve`` (over ALPHA_GRID) reaches ``target``; NaN outside the grid."""
    return float(np.interp(target, curve, ALPHA_GRID, left=np.nan, right=np.nan))


def lines(df: pd.DataFrame) -> list[str]:
    grid = ALPHA_GRID
    out = [
        "# Excess heating against published estimates",
        "",
        f"GO-SHIP cells with trends: {len(df)}. Full-depth column heating, W m^-2 of sampled area.",
        "",
        "## Global",
        f"- total theta warming, area-weighted over sampled cells: {_wmean(df, 'total_full'):.2f}"
        f" (0-2000 m: {_wmean(df, 'total_2000'):.2f})",
    ]
    excess = np.array([_wmean(df, f"excess_{a:g}_full") for a in grid])
    out.append(
        f"- alpha_T at which excess equals total over sampled cells: "
        f"{_solve(excess, _wmean(df, 'total_full')):.4f}"
    )
    for a in grid:
        out.append(
            f"- alpha_T = {a}: excess {_wmean(df, f'excess_{a:g}_full'):.2f}, "
            f"x c_p = {a * CP * 1e6:.1e} J mol^-1"
        )
    out.append(
        f"- Bronselaer and Zanna (2020) range: {BZ_RANGE[0]:.0e}-{BZ_RANGE[1]:.0e} J mol^-1 "
        f"= alpha_T {BZ_RANGE[0] / CP / 1e6:.4f}-{BZ_RANGE[1] / CP / 1e6:.4f}"
    )

    out += [
        "",
        "## By basin (Zika et al. 2021 Table 1), W m^-2 of basin area",
        "| basin | n | "
        + " | ".join(f"{a:g}" for a in grid)
        + " | Zika | alpha_T match (2 s.d.) |",
        "|" + "---|" * (len(grid) + 4),
    ]
    global_curve = np.zeros(len(grid))
    for name, (mat, sd, frac) in ZIKA.items():
        sub = df[df.basin == name]
        curve = np.array([_wmean(sub, f"excess_{a:g}_full") for a in grid])
        global_curve += curve * frac
        area = frac * OCEAN_AREA
        tgt, lo, hi = (mat * 1e12 / area, (mat - sd) * 1e12 / area, (mat + sd) * 1e12 / area)
        out.append(
            f"| {name} | {len(sub)} | "
            + " | ".join(f"{v:.2f}" for v in curve)
            + f" | {tgt:.2f} | {_solve(curve, tgt):.4f} ({_solve(curve, lo):.4f}-"
            f"{_solve(curve, hi):.4f}) |"
        )
    mat, sd = ZIKA_GLOBAL
    tw = global_curve * OCEAN_AREA / 1e12
    out += [
        "",
        "## Global, basin-area weighted (TW)",
        "- " + ", ".join(f"alpha_T {a:g}: {v:.0f}" for a, v in zip(grid, tw, strict=True)),
        f"- Zika et al. (2021) material warming {mat} +- {sd} TW: alpha_T "
        f"{_solve(tw, mat):.4f} ({_solve(tw, mat - sd):.4f}-{_solve(tw, mat + sd):.4f})",
        f"- Zanna et al. (2019) passive, 1990-2015: {ZANNA_1990_2015[0]} +- "
        f"{ZANNA_1990_2015[1]} ZJ = {ZANNA_1990_2015[0] * 1e21 / (25 * YEAR) / 1e12:.0f} TW",
    ]
    for nb in ("North Atlantic (<44N)", "North Atlantic (>44N)"):
        sub = df[df.basin == nb]
        frac = ZIKA[nb][2]
        ours = _wmean(sub, f"excess_{config.ALPHA_CENTRAL:g}_full") * frac * OCEAN_AREA / 1e12
        out.append(
            f"- {nb} at alpha_T {config.ALPHA_CENTRAL}: {ours:.0f} TW, Zika {ZIKA[nb][0]} TW, "
            f"difference {ours - ZIKA[nb][0]:+.0f} TW"
        )
    return out


def main(out_dir: Path, workers: int | None = None) -> list[Path]:
    if config.ALPHA_CENTRAL not in ALPHA_GRID:
        raise ValueError("ALPHA_CENTRAL must be on ALPHA_GRID")
    df = cell_table(workers=workers)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv, md = out_dir / "compare_cells.csv", out_dir / "compare.md"
    df.to_csv(csv, index=False)
    md.write_text("\n".join(lines(df)) + "\n")
    return [md, csv]
