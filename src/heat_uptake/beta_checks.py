"""Checks of the redistribution slopes beta_T and beta_S (paper Theory, approximations).

At epsilon_0 = EPSILON and alpha_T = config.ALPHA_CENTRAL, over all GO-SHIP grid cells with trends:

- Stability in time: beta from the first and the last occupation of each cell, against beta from
  the background (mean over occupations).
- Vertical against horizontal: beta from the vertical derivative of the background profile, against
  beta from differences between the two neighbouring cells in latitude or longitude, where the
  horizontal DIC and temperature differences are large enough to estimate.
- Where beta_T has the sign of alpha_T, and where it is close to alpha_T (axis alignment).
- Displacement: the redistributed temperature trend divided by the vertical temperature gradient,
  and the relative change in beta_T over that displacement (curvature of the theta-DIC relation).

Writes ``beta.md``.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
import xarray as xr

from heat_uptake import config
from heat_uptake.decomposition import decompose
from heat_uptake.inputs import cruise_dates
from heat_uptake.regions import EXCLUDED_CELLS
from heat_uptake.store import cell_location, open_store, sort_by_time
from heat_uptake.trends import fit_trends

EPSILON: Final = 0.1
DEPTH_BANDS: Final = ((0.0, 1000.0), (1000.0, 2000.0), (2000.0, 7000.0))
#: Minimum DIC (umol/kg) and temperature (K) differences across two cells for a horizontal slope.
MIN_DDIC: Final = 20.0
MIN_DTEMP: Final = 0.2

_DATES: pd.Series | None = None


def _init(dates: pd.Series) -> None:
    global _DATES
    _DATES = dates


def _slopes(
    temp: xr.DataArray, salt: xr.DataArray, dic: xr.DataArray
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    d_temp, d_salt, d_dic = (x.differentiate("depth") for x in (temp, salt, dic))
    return d_temp / d_dic, d_salt / d_dic, d_temp


def cell_levels(path: Path) -> pd.DataFrame | None:
    """Per-depth diagnostics for one cell; None if it has fewer than three occupations."""
    assert _DATES is not None
    with xr.open_dataset(path) as raw:
        cell, time = sort_by_time(raw.load(), _DATES)
    if cell.sizes["profile"] < 3:
        return None
    cell = cell.sel(epsilon_0=EPSILON)
    bg = {v: cell[v].mean("profile") for v in ("TMP", "SAL", "DIC")}
    beta_t, beta_s, d_temp = _slopes(bg["TMP"], bg["SAL"], bg["DIC"])
    first = _slopes(*(cell[v].isel(profile=0) for v in ("TMP", "SAL", "DIC")))
    last = _slopes(*(cell[v].isel(profile=-1) for v in ("TMP", "SAL", "DIC")))
    parts = decompose(
        bg["TMP"],
        cell["TMP"],
        bg["SAL"],
        cell["SAL"],
        bg["DIC"],
        cell["DIC"],
        alpha=config.ALPHA_CENTRAL,
    )
    total = fit_trends(cell["TMP"], time)["trend"]
    excess = fit_trends(parts.excess_temp, time)["trend"]
    displacement = 10.0 * (total - excess) / d_temp  # m per decade
    curvature = np.abs(beta_t.differentiate("depth") * displacement) / np.abs(beta_t)
    return pd.DataFrame(
        {
            "depth": beta_t["depth"].to_numpy(),
            "beta_t": beta_t.to_numpy(),
            "change_t": np.asarray(np.abs(last[0] - first[0]) / np.abs(beta_t)),
            "change_s": np.asarray(np.abs(last[1] - first[1]) / np.abs(beta_s)),
            "span": float(time.max() - time.min()),
            "displacement": np.asarray(np.abs(displacement)),
            "curvature": np.asarray(curvature),
        }
    )


def level_table(workers: int | None = None) -> pd.DataFrame:
    files = [
        f
        for f in sorted(config.cells_dir("goship").glob("lat*_lon*.nc"))
        if cell_location(f) not in EXCLUDED_CELLS
    ]
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(cruise_dates(),)) as pool:
        frames = [f for f in pool.map(cell_levels, files, chunksize=8) if f is not None]
    df = pd.concat(frames, ignore_index=True)
    return pd.DataFrame(df[np.isfinite(df["beta_t"])])


def horizontal(
    ds: xr.Dataset,
) -> dict[tuple[str, str, float], tuple[int, float, float, float, float]]:
    """(slope, dim, band start) -> (n, same sign, within x2, median horizontal, median vertical)."""
    temp, salt, dic = (ds[f"background_{v}"].load() for v in ("temp", "salt", "dic"))
    vertical = dict(zip(("beta_t", "beta_s"), _slopes(temp, salt, dic)[:2], strict=True))
    out = {}
    for dim in ("latitude", "longitude"):
        diff = {
            k: v.shift({dim: -1}) - v.shift({dim: 1})
            for k, v in (("t", temp), ("s", salt), ("c", dic))
        }
        ok = (np.abs(diff["c"]) >= MIN_DDIC) & (np.abs(diff["t"]) >= MIN_DTEMP)
        horiz = {
            "beta_t": (diff["t"] / diff["c"]).where(ok),
            "beta_s": (diff["s"] / diff["c"]).where(ok),
        }
        for name in ("beta_t", "beta_s"):
            for lo, hi in DEPTH_BANDS:
                h = horiz[name].sel(depth=slice(lo, hi)).to_numpy().ravel()
                v = vertical[name].sel(depth=slice(lo, hi)).to_numpy().ravel()
                m = np.isfinite(h) & np.isfinite(v) & (v != 0)
                h, v = h[m], v[m]
                ratio = np.abs(np.log10(np.abs(h / v)))
                out[(name, dim, lo)] = (
                    int(m.sum()),
                    float(np.mean(np.sign(h) == np.sign(v))),
                    float(np.mean(ratio < np.log10(2.0))),
                    float(np.median(h)),
                    float(np.median(v)),
                )
    return out


def sign_agreement_by_threshold(
    ds: xr.Dataset, thresholds: tuple[float, ...] = (5.0, 20.0, 40.0)
) -> dict[float, float]:
    """Upper 1000 m: fraction of beta_T horizontal (latitude) and vertical slopes with the same
    sign, for increasing minimum horizontal DIC difference."""
    temp, dic = ds["background_temp"].load(), ds["background_dic"].load()
    vertical = (temp.differentiate("depth") / dic.differentiate("depth")).sel(depth=slice(0, 1000))
    d_t = temp.shift(latitude=-1) - temp.shift(latitude=1)
    d_c = dic.shift(latitude=-1) - dic.shift(latitude=1)
    out = {}
    for thr in thresholds:
        ok = (np.abs(d_c) >= thr) & (np.abs(d_t) >= MIN_DTEMP)
        h = (d_t / d_c).where(ok).sel(depth=slice(0, 1000)).to_numpy().ravel()
        v = vertical.to_numpy().ravel()
        m = np.isfinite(h) & np.isfinite(v) & (v != 0)
        out[thr] = float(np.mean(np.sign(h[m]) == np.sign(v[m])))
    return out


def _q(s: pd.Series) -> str:
    return f"median {np.nanmedian(s):.2f} (IQR {np.nanpercentile(s, 25):.2f}-{np.nanpercentile(s, 75):.2f})"


def lines(
    df: pd.DataFrame, horiz: dict[tuple[str, str, float], tuple[int, float, float, float, float]]
) -> list[str]:
    a = config.ALPHA_CENTRAL
    out = [
        "# beta_T and beta_S checks",
        "",
        f"epsilon_0 = {EPSILON}, alpha_T = {a}; {len(df)} depth levels; "
        f"median span between first and last occupation {df['span'].median():.0f} years.",
        "",
    ]
    for lo, hi in DEPTH_BANDS:
        d = df[(df["depth"] >= lo) & (df["depth"] < hi)]
        out += [
            f"## {lo:.0f}-{hi:.0f} m",
            f"- beta_T median {d['beta_t'].median():+.3f}",
            f"- first-to-last relative change: beta_T {_q(d['change_t'])}; beta_S {_q(d['change_s'])}",
            f"- |displacement| m/decade {_q(d['displacement'])}",
            f"- relative change in beta_T over one decade of displacement {_q(d['curvature'])}",
            f"- beta_T > 0: {np.mean(d['beta_t'] > 0):.1%}; |beta_T - alpha_T| < alpha_T: "
            f"{np.mean(np.abs(d['beta_t'] - a) < a):.1%}; |beta_T| > 5 alpha_T: "
            f"{np.mean(np.abs(d['beta_t']) > 5 * a):.1%}",
        ]
        for name in ("beta_t", "beta_s"):
            for dim in ("latitude", "longitude"):
                n, same, within, mh, mv = horiz[(name, dim, lo)]
                out.append(
                    f"- {name} horizontal ({dim}) vs vertical: n {n}, same sign {same:.0%}, "
                    f"within x2 {within:.0%}, medians {mh:+.3f} vs {mv:+.3f}"
                )
        out.append("")
    out.append(
        f"All depths: beta_T > 0 median depth {df['depth'][df['beta_t'] > 0].median():.0f} m"
    )
    return out


def main(out_dir: Path, workers: int | None = None) -> list[Path]:
    df = level_table(workers)
    ds = open_store("goship").sel(epsilon_0=EPSILON)
    horiz = horizontal(ds)
    sweep = sign_agreement_by_threshold(ds)
    text = [
        *lines(df, horiz),
        "",
        "beta_T same sign, horizontal (latitude) vs vertical, upper 1000 m, by minimum |dDIC|: "
        + ", ".join(f">= {k:g}: {v:.0%}" for k, v in sweep.items()),
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "beta.md"
    path.write_text("\n".join(text) + "\n")
    return [path]
