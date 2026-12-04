"""Smoke tests: every figure renders from a small synthetic store."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest

from heat_uptake import store
from heat_uptake.figures import fig02_03, fig04, fig05_06
from heat_uptake.numbers import regional_table, table1_tex
from tests.test_store import ALPHA, synthetic_cell

CELLS = (
    (25.0, -32.5, 3000.0),
    (25.0, -30.0, 4500.0),
    (55.0, -40.0, 3500.0),
    (-60.0, 170.0, 2000.0),
)


@pytest.fixture(scope="module")
def synthetic_store(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    root = tmp_path_factory.mktemp("output")
    mp = pytest.MonkeyPatch()
    mp.setenv("HEAT_UPTAKE_OUTPUT", str(root))
    dates: list[pd.Series] = []
    for product in ("goship", "glodap"):
        (root / "cells" / product).mkdir(parents=True)
        for lat, lon, depth in CELLS:
            cell, d = synthetic_cell(lat, lon, depth, rate=1.0 + 0.1 * len(dates))
            cell.to_netcdf(root / "cells" / product / f"lat{lat}_lon{lon}.nc")
            dates.append(d)
    all_dates = pd.concat(dates)
    all_dates = all_dates[~all_dates.index.duplicated()]
    path = root / "heat_uptake.zarr"
    for product in ("goship", "glodap"):
        store.build_product(
            product, path, all_dates, alphas=(ALPHA - 0.001, ALPHA, ALPHA + 0.001), workers=1
        )
    store.build_example_cell(path, all_dates)
    mp.setenv("HEAT_UPTAKE_STORE", str(path))
    yield path
    mp.undo()


@pytest.mark.parametrize("module", [fig02_03, fig04, fig05_06])
def test_figure_renders(module: object, synthetic_store: Path, tmp_path: Path) -> None:
    paths = module.main(tmp_path)  # type: ignore[attr-defined]
    assert paths
    for path in paths:
        assert path.stat().st_size > 10_000


def test_table1(synthetic_store: Path) -> None:
    rows = regional_table(store.open_store("goship", synthetic_store))
    assert len(rows) == 7 * 3
    tex = table1_tex(rows)
    assert "Subpolar North Atlantic" in tex
    assert "-0.000" not in tex


def test_fig01_from_synthetic_bottles(tmp_path: Path) -> None:
    import numpy as np

    from heat_uptake.figures import fig01

    rng = np.random.default_rng(0)
    pressure = np.tile(np.arange(5.0, 3000.0, 25.0), len(fig01.A05_EXPOCODES))
    theta = 25 * np.exp(-pressure / 700) + 2 + rng.normal(0, 0.3, pressure.size)
    dic = 2200 - 6 * (theta - 2) + rng.normal(0, 3, pressure.size)
    bottles = pd.DataFrame(
        {
            "expocode": np.repeat(fig01.A05_EXPOCODES, pressure.size // len(fig01.A05_EXPOCODES)),
            "pressure": pressure,
            "theta": theta,
            "dic": dic,
        }
    )
    curve = fig01.background_curve(bottles)
    assert curve["pressure"].is_monotonic_increasing
    beta = fig01.axes_point(curve).beta
    np.testing.assert_allclose(beta, -1 / 6, rtol=0.1)
    from heat_uptake.figures.common import save

    path = save(fig01.make_figure(bottles), tmp_path / "Fig01.png")
    assert path.stat().st_size > 10_000
