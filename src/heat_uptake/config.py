"""Constants and paths shared by the pipeline and the figures.

Everything that defines the published product lives here, so a change to the method is a change
to one file.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

# --------------------------------------------------------------------------- method

#: Carbon-heat coupling alpha_T, K (umol/kg)^-1: the five-member ensemble. Multiplied by c_p this
#: is 2.8-4.4 x 10^7 J mol^-1, the middle of the global range of Bronselaer and Zanna (2020,
#: 2-6 x 10^7 J mol^-1). Over the GO-SHIP cells, 0.009 also makes global excess heating match the
#: material warming of Zika et al. (2021) and the observed total warming of the same cells.
ALPHAS: Final = (0.007, 0.008, 0.009, 0.010, 0.011)
#: The alpha_T used when a single value is shown (centre of the range).
ALPHA_CENTRAL: Final = 0.009
#: Profile-smoothing values epsilon_0 (DIVAnd noise-to-signal ratio); set in the Julia gridding.
EPSILONS: Final = (0.01, 0.05, 0.1, 0.2, 0.5, 1.0)
#: Width of the Gaussian switch to the dDIC/dz -> 0 limit of the decomposition (DIC per metre).
GAUSSIAN_WIDTH: Final = 1e-4
#: Minimum number of occupations with data at a depth for a trend to be fitted.
MIN_OCCUPATIONS: Final = 3
#: Confidence level for trend intervals.
CONFIDENCE: Final = 0.95
#: Analysis period (the GLODAPv2.2023 record ends in 2021).
FIRST_YEAR: Final = 1990
LAST_YEAR: Final = 2021

# --------------------------------------------------------------------------- inputs

GLODAP_URL: Final = (
    "https://glodap.info/glodap_files/v2.2023/GLODAPv2.2023_Merged_Master_File.csv.zip"
)
GLODAP_CSV: Final = "GLODAPv2.2023_Merged_Master_File.csv"
#: sha256 of the unzipped CSV used for the paper.
GLODAP_SHA256: Final = "cfae0bc5b38d9e2386f4a5d8569075f7785bce690b3d06ba82c9a7f51a61a820"
#: GO-SHIP expocodes (committed; see data/README.md for provenance).
GOSHIP_EXPOCODES_SHA256: Final = "79688132f342005bc4f715c240a626df29816fe506532240179f67cd59f2604a"

PRODUCTS: Final = ("goship", "glodap")


# --------------------------------------------------------------------------- paths


def repo_root() -> Path:
    """Repository root: two levels above this package (src/heat_uptake)."""
    return Path(__file__).resolve().parents[2]


def data_dir() -> Path:
    return repo_root() / "data"


def raw_dir() -> Path:
    return data_dir() / "raw"


def output_dir() -> Path:
    return Path(os.environ.get("HEAT_UPTAKE_OUTPUT", repo_root() / "output"))


def cells_dir(product: str) -> Path:
    return output_dir() / "cells" / product


ARRAYLAKE_REPO = "charles-turner/heat-uptake"
ARRAYLAKE_DESCRIPTION = (
    "Excess temperature and salinity trends from GO-SHIP and GLODAPv2.2023 "
    "(github.com/charles-turner-1/heat-uptake-paper-code)"
)


def local_store_path() -> Path:
    """The store written by build-store."""
    return output_dir() / "heat_uptake.zarr"


def store_path() -> Path | str:
    """Store the figures read: the local store, or HEAT_UPTAKE_STORE (a path or arraylake://org/repo[@ref])."""
    env = os.environ.get("HEAT_UPTAKE_STORE")
    if env is None:
        return local_store_path()
    return env if env.startswith("arraylake://") else Path(env)


def figures_dir() -> Path:
    return output_dir() / "figures"
