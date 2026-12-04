"""The published copy of the store on Arraylake (an Icechunk repository).

``publish`` copies the local Zarr store into the repository as one commit and can tag it;
``open_group`` reads one group back. ``open_store`` uses the latter when ``HEAT_UPTAKE_STORE``
is an ``arraylake://org/repo[@ref]`` URI, where ``ref`` is a tag or branch (default: ``main``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import cast

import icechunk
import xarray as xr
from icechunk.xarray import to_icechunk

from heat_uptake import config

SCHEME = "arraylake://"
GROUPS = ("goship", "glodap", "example_cell")


@dataclass(frozen=True)
class RepoRef:
    """An Arraylake repository and the branch or tag to read."""

    name: str  # "org/repo"
    ref: str = "main"


def parse_uri(uri: str) -> RepoRef:
    """``arraylake://org/repo[@ref]`` -> RepoRef."""
    if not uri.startswith(SCHEME):
        raise ValueError(f"not an Arraylake URI: {uri!r}")
    name, _, ref = uri.removeprefix(SCHEME).partition("@")
    org, _, repo = name.partition("/")
    if not org or not repo or "/" in repo:
        raise ValueError(f"expected arraylake://org/repo[@ref], got {uri!r}")
    return RepoRef(name, ref or "main")


def is_remote(store: Path | str) -> bool:
    return str(store).startswith(SCHEME)


def _readonly_session(repo: icechunk.Repository, ref: str) -> icechunk.Session:
    """Session at a tag if one is called ``ref``, otherwise at the branch ``ref``."""
    if ref in repo.list_tags():
        return repo.readonly_session(tag=ref)
    return repo.readonly_session(branch=ref)


def open_group_in(repo: icechunk.Repository, group: str, ref: str = "main") -> xr.Dataset:
    session = _readonly_session(repo, ref)
    return cast(xr.Dataset, xr.open_zarr(session.store, group=group, consolidated=False))


def publish_to(
    repo: icechunk.Repository,
    store: Path,
    groups: tuple[str, ...] = GROUPS,
    message: str = "Publish heat_uptake store",
    tag: str | None = None,
    branch: str = "main",
) -> str:
    """Copy ``groups`` of the local store into ``repo`` on ``branch`` as one commit; returns its id.

    A missing branch is created from the tip of ``main``.
    """
    if branch not in repo.list_branches():
        repo.create_branch(branch, repo.lookup_branch("main"))
    session = repo.writable_session(branch)
    for group in groups:
        ds = xr.open_zarr(store, group=group)
        for var in ds.variables.values():
            # Keep chunking; drop zarr-v3 codec settings that to_icechunk sets itself.
            var.encoding = {
                k: v for k, v in var.encoding.items() if k in ("chunks", "dtype", "_FillValue")
            }
        to_icechunk(ds, session, group=group, mode="w")
    snapshot = session.commit(message)
    if tag is not None:
        repo.create_tag(tag, snapshot_id=snapshot)
    return snapshot


def _arraylake_repo(name: str, create: bool = False) -> icechunk.Repository:
    from arraylake import Client

    client = Client()
    if create:
        return client.get_or_create_repo(name, description=config.ARRAYLAKE_DESCRIPTION)
    return client.get_repo(name)


def open_group(uri: str, group: str) -> xr.Dataset:
    ref = parse_uri(uri)
    return open_group_in(_arraylake_repo(ref.name), group, ref.ref)


def publish(
    name: str = config.ARRAYLAKE_REPO,
    store: Path | None = None,
    groups: tuple[str, ...] = GROUPS,
    tag: str | None = None,
    branch: str = "main",
) -> str:
    """Publish the local store to Arraylake (creating the repository if needed)."""
    message = f"Publish heat_uptake store (alpha scheme: {config.ALPHA_SCHEME})"
    return publish_to(
        _arraylake_repo(name, create=True),
        store or config.local_store_path(),
        groups,
        message=message,
        tag=tag,
        branch=branch,
    )
