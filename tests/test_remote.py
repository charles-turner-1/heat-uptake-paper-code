"""Publishing to and reading from an Icechunk repository (a local one stands in for Arraylake)."""

from __future__ import annotations

from pathlib import Path

import icechunk
import numpy as np
import pytest
import xarray as xr

from heat_uptake import config, remote
from heat_uptake.store import open_store


def test_parse_uri() -> None:
    assert remote.parse_uri("arraylake://org/repo") == remote.RepoRef("org/repo", "main")
    assert remote.parse_uri("arraylake://org/repo@paper-v1") == remote.RepoRef(
        "org/repo", "paper-v1"
    )
    for bad in ("org/repo", "arraylake://org", "arraylake://org/a/b"):
        with pytest.raises(ValueError, match=r"(?i)arraylake"):
            remote.parse_uri(bad)


def test_store_path_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HEAT_UPTAKE_STORE", "arraylake://org/repo@v1")
    assert config.store_path() == "arraylake://org/repo@v1"
    monkeypatch.setenv("HEAT_UPTAKE_STORE", str(tmp_path / "s.zarr"))
    assert config.store_path() == tmp_path / "s.zarr"


def _local_store(path: Path) -> None:
    rng = np.random.default_rng(0)
    for group, n in (("goship", 3), ("example_cell", 2)):
        ds = xr.Dataset(
            {"excess_temp_trend": (("depth", "alpha"), rng.normal(size=(5, n)).astype("float32"))},
            coords={"depth": np.arange(5) * 10.0, "alpha": np.linspace(0.015, 0.019, n)},
        ).chunk({"depth": 2})
        ds.to_zarr(path, group=group, mode="a" if path.exists() else "w", zarr_format=3)


def test_publish_round_trip(tmp_path: Path) -> None:
    store = tmp_path / "local.zarr"
    _local_store(store)
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(tmp_path / "repo")))

    remote.publish_to(repo, store, groups=("goship", "example_cell"), tag="v1")
    for group in ("goship", "example_cell"):
        xr.testing.assert_identical(
            remote.open_group_in(repo, group, "v1").load(), open_store(group, store).load()
        )

    # Republishing changes main but the tag still points at the first snapshot.
    ds = open_store("goship", store).load()
    (ds + 1).to_zarr(store, group="goship", mode="w", zarr_format=3)
    remote.publish_to(repo, store, groups=("goship",))
    np.testing.assert_allclose(
        remote.open_group_in(repo, "goship", "main")["excess_temp_trend"],
        remote.open_group_in(repo, "goship", "v1")["excess_temp_trend"] + 1,
    )


def test_publish_to_new_branch(tmp_path: Path) -> None:
    store = tmp_path / "local.zarr"
    _local_store(store)
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(tmp_path / "repo")))
    remote.publish_to(repo, store, groups=("goship",))
    ds = open_store("goship", store).load()
    (ds * 2).to_zarr(store, group="goship", mode="w", zarr_format=3)
    remote.publish_to(repo, store, groups=("goship",), branch="variant")
    assert repo.list_branches() == {"main", "variant"}
    np.testing.assert_allclose(
        remote.open_group_in(repo, "goship", "variant")["excess_temp_trend"],
        remote.open_group_in(repo, "goship", "main")["excess_temp_trend"] * 2,
    )
