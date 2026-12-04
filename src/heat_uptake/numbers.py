"""Every number quoted in the paper text, and Table 1.

Writes ``numbers.md`` (one section per paper passage) and ``table1.tex`` (the rows of Table 1).
Each function returns plain values so the tests and the markdown share one computation.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import xarray as xr
from scipy.stats import gaussian_kde

from heat_uptake import config
from heat_uptake.combine import (
    combine_epsilon,
    inverse_variance_weighted,
    per_decade,
    volume_weighted_mean,
)
from heat_uptake.figures import fig07
from heat_uptake.figures.fig04 import upper_ocean_trend
from heat_uptake.figures.fig05_06 import combined_field
from heat_uptake.regions import REGIONS, region_mask
from heat_uptake.store import open_store

DEPTH_RANGES: Final = {
    "0-1000 m": (0.0, 1000.0),
    "1000-2000 m": (1000.0, 2000.0),
    "below 2000 m": (2000.0, 6000.0),
}
Z95: Final = 1.96


# --------------------------------------------------------------------------- salinity check


@dataclass(frozen=True)
class SalinityCheck:
    """Volume-weighted global mean excess salinity trends, per decade (salinity is dimensionless)."""

    ivw_by_alpha: dict[float, float]
    median_by_alpha: dict[float, float]
    plain_mean_by_alpha: dict[float, float]
    realisation_range: tuple[float, float]
    typical_local: float  # volume-weighted mean |IVW trend|, central alpha


def salinity_check(ds: xr.Dataset, depth_max: float) -> SalinityCheck:
    """As in the paper's validation section: combine over epsilon_0 per alpha_T, using only cells
    where every epsilon_0 estimate is finite, so all variants use the same cells."""
    sub = ds.sel(depth=slice(0, depth_max))
    trend, se = sub["excess_salt_trend"], sub["excess_salt_trend_se"]
    complete = trend.notnull().all("epsilon_0") & se.notnull().all("epsilon_0")
    trend, se = trend.where(complete), se.where(complete)
    ivw, _ = inverse_variance_weighted(trend, se, "epsilon_0")
    ivw_mean = per_decade(volume_weighted_mean(ivw)).compute()
    median = per_decade(volume_weighted_mean(trend.median("epsilon_0"))).compute()
    plain = per_decade(volume_weighted_mean(trend.mean("epsilon_0"))).compute()
    each = per_decade(volume_weighted_mean(trend)).compute()
    local = per_decade(volume_weighted_mean(abs(ivw.sel(alpha=config.ALPHA_CENTRAL)))).compute()
    alphas = [float(a) for a in ivw_mean["alpha"].to_numpy()]
    return SalinityCheck(
        ivw_by_alpha=dict(zip(alphas, ivw_mean.to_numpy().tolist(), strict=True)),
        median_by_alpha=dict(zip(alphas, median.to_numpy().tolist(), strict=True)),
        plain_mean_by_alpha=dict(zip(alphas, plain.to_numpy().tolist(), strict=True)),
        realisation_range=(float(each.min()), float(each.max())),
        typical_local=float(local),
    )


# --------------------------------------------------------------------------- Table 1


@dataclass(frozen=True)
class RegionalRow:
    region: str
    depth_range: str
    temp: float
    temp_ci: float
    salt: float
    salt_ci: float
    n_cells: int


def regional_table(ds: xr.Dataset) -> list[RegionalRow]:
    """Regional means over cells and depths in each range; +- 1.96 x mean per-cell SE."""
    fields = {f: combined_field(ds, f) for f in ("excess_temp", "excess_salt")}
    rows = []
    for region, box in REGIONS.items():
        mask = region_mask(fields["excess_temp"][0], box)
        for label, (z0, z1) in DEPTH_RANGES.items():
            stats = []
            for value, se in fields.values():
                v = value.where(mask).sel(depth=slice(z0, z1 - 1e-6))
                e = se.where(mask).sel(depth=slice(z0, z1 - 1e-6))
                stats.append(
                    (float(v.mean()), Z95 * float(e.mean()), int(v.notnull().any("depth").sum()))
                )
            (t, tci, n), (s, sci, _) = stats
            rows.append(RegionalRow(region, label, t, tci, s, sci, n))
    return rows


def _fixed(x: float, digits: int) -> str:
    """Fixed-point string with no negative zero."""
    return f"{round(x, digits) + 0.0:.{digits}f}"


def table1_tex(rows: list[RegionalRow]) -> str:
    lines = []
    for i, row in enumerate(rows):
        name = row.region if i % len(DEPTH_RANGES) == 0 else ""
        lines.append(
            f"{name} & {row.depth_range.replace('-', '--')} & ${_fixed(row.temp, 3)} \\pm {_fixed(row.temp_ci, 3)}$ & "
            f"${_fixed(row.salt, 3)} \\pm {_fixed(row.salt_ci, 3)}$ & {row.n_cells} \\\\"
        )
        if i % len(DEPTH_RANGES) == len(DEPTH_RANGES) - 1 and i < len(rows) - 1:
            lines.append("\\hline")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- Fig. 4 comparison


@dataclass(frozen=True)
class ProductComparison:
    """Upper 1000 m excess temperature trends, deg C per decade."""

    mode: dict[str, float]
    median: dict[str, float]
    p5_p95: dict[str, tuple[float, float]]
    fraction_negative: dict[str, float]
    n_cells: dict[str, int]


def _kde_mode(values: np.ndarray, limit: float = 0.8) -> float:
    if values.size < 2:
        return float("nan")
    grid = np.linspace(-limit, limit, 500)
    return float(grid[np.argmax(gaussian_kde(values)(grid))])


def product_comparison(goship: xr.DataArray, glodap: xr.DataArray) -> ProductComparison:
    """GO-SHIP, full GLODAP, and the subsets shared by both / only in full GLODAP."""
    goship, glodap = xr.align(goship, glodap, join="outer")
    shared = goship.notnull() & glodap.notnull()
    samples = {
        "goship": goship.to_numpy(),
        "glodap": glodap.to_numpy(),
        "goship, shared cells": goship.where(shared).to_numpy(),
        "glodap, shared cells": glodap.where(shared).to_numpy(),
        "glodap, added cells": glodap.where(glodap.notnull() & goship.isnull()).to_numpy(),
    }
    finite = {k: v[np.isfinite(v)] for k, v in samples.items()}
    finite = {k: v for k, v in finite.items() if v.size > 0}
    return ProductComparison(
        mode={k: _kde_mode(v) for k, v in finite.items()},
        median={k: float(np.median(v)) for k, v in finite.items()},
        p5_p95={
            k: (float(np.percentile(v, 5)), float(np.percentile(v, 95))) for k, v in finite.items()
        },
        fraction_negative={k: float(np.mean(v < 0)) for k, v in finite.items()},
        n_cells={k: int(v.size) for k, v in finite.items()},
    )


# --------------------------------------------------------------------------- report


def _report(goship: xr.Dataset, glodap: xr.Dataset | None) -> Iterator[str]:
    yield "# Numbers quoted in the paper"
    yield ""
    yield f"alpha_T = {config.ALPHA_CENTRAL} unless stated; trends per decade."
    yield ""

    yield "## Validation checks for excess salinity (decade^-1, volume-weighted)"
    for label, depth_max in (("upper 1000 m", 1000.0), ("full depth", 6000.0)):
        check = salinity_check(goship, depth_max)
        ivw = list(check.ivw_by_alpha.values())
        gap = max(abs(check.median_by_alpha[a] - check.ivw_by_alpha[a]) for a in check.ivw_by_alpha)
        yield f"### {label}"
        yield f"- combined over profile smoothing, range across alpha_T: {min(ivw):.4f} to {max(ivw):.4f}"
        yield f"- median over profile smoothing differs from that by at most {gap:.4f}"
        yield "- plain mean over profile smoothing, by alpha_T: " + ", ".join(
            f"{v:.4f}" for v in check.plain_mean_by_alpha.values()
        )
        yield f"- individual (alpha_T, epsilon_0) estimates range: {check.realisation_range[0]:.3f} to {check.realisation_range[1]:.3f}"
        yield f"- typical local |trend|: {check.typical_local:.4f}; global mean / typical: {np.mean(ivw) / check.typical_local:.0%}"
        yield f"- most extreme individual estimate / combined mean: {max(abs(check.realisation_range[0]), abs(check.realisation_range[1])) / np.mean(ivw):.0f}x"
        yield ""

    yield "## Table 1 (regional means, +- 95% interval)"
    yield "| Region | Depth | Temperature | Salinity | n |"
    yield "|---|---|---|---|---|"
    for row in regional_table(goship):
        yield (
            f"| {row.region} | {row.depth_range} | {row.temp:.3f} ± {row.temp_ci:.3f} | "
            f"{row.salt:.4f} ± {row.salt_ci:.4f} | {row.n_cells} |"
        )
    yield ""

    yield "## Excess T-S covariation (Fig. 7), upper 1000 m, Spearman rho"
    region_stats, background = fig07.statistics(
        fig07.combined_fields(goship.sel(depth=slice(0, fig07.DEPTH_MAX))).compute()
    )
    yield "| Region | local (T-S bins) | cells/bin | fixed depth | column mean (p, n) |"
    yield "|---|---|---|---|---|"
    for name, r in region_stats.items():
        yield (
            f"| {name} | {r.local_median:+.2f} | {r.cells_per_bin:.0f} | {r.fixed_depth:+.2f} | "
            f"{r.column:+.2f} (p={r.column_p:.3f}, n={r.column_n}) |"
        )
    yield (
        f"- excess S trend against background S, all cells: slope {background.slope:+.4f} "
        f"decade^-1 per unit S, rho {background.rho:+.2f}, spread (s.d.) {background.spread:.3f}, "
        f"n={background.n}"
    )
    yield ""

    yield "## GO-SHIP vs full GLODAP (Fig. 4; upper 1000 m excess temperature, deg C decade^-1)"
    if glodap is None:
        yield "- glodap group not in the store: run `pixi run grid-glodap` and `pixi run build-store`."
    else:
        comp = product_comparison(upper_ocean_trend(goship), upper_ocean_trend(glodap))
        for key in comp.mode:
            lo, hi = comp.p5_p95[key]
            yield (
                f"- {key}: n={comp.n_cells[key]}, mode {comp.mode[key]:.3f}, median {comp.median[key]:.3f}, "
                f"5-95% {lo:.3f} to {hi:.3f}, below zero {comp.fraction_negative[key]:.1%}"
            )
    yield ""


def main(out_dir: Path) -> list[Path]:
    goship = open_store("goship")
    try:
        glodap: xr.Dataset | None = open_store("glodap")
    except (FileNotFoundError, KeyError):
        glodap = None
    out_dir.mkdir(parents=True, exist_ok=True)
    report = out_dir / "numbers.md"
    report.write_text("\n".join(_report(goship, glodap)) + "\n")
    table = out_dir / "table1.tex"
    table.write_text(table1_tex(regional_table(goship)))
    return [report, table]


__all__ = [
    "combine_epsilon",
    "main",
    "product_comparison",
    "regional_table",
    "salinity_check",
    "table1_tex",
]
