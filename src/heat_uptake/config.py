"""Constants and paths shared by the pipeline and the figures.

Everything that defines the published product lives here, so a change to the method is a change
to one file.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

# --------------------------------------------------------------------------- method

#: How alpha_T is set (env HEAT_UPTAKE_ALPHA):
#:   "constant":    alpha_T = a, with a from ALPHAS (the paper's method);
#:   "temperature": alpha_T = a - 0.0005 theta_bg, theta_bg the cell's background (mean over
#:                  occupations) potential temperature in deg C, following Sanders et al. (2026),
#:                  whose central value is a = 0.025.
#: Either way the store's ``alpha`` coordinate holds a, and the five members span +-0.002.
ALPHA_SCHEMES: Final = ("constant", "temperature")
ALPHA_SCHEME: Final = os.environ.get("HEAT_UPTAKE_ALPHA", "constant")
if ALPHA_SCHEME not in ALPHA_SCHEMES:
    raise ValueError(f"HEAT_UPTAKE_ALPHA must be one of {ALPHA_SCHEMES}, got {ALPHA_SCHEME!r}")
#: -d(alpha_T)/d(theta_bg), per deg C (Sanders et al., 2026); zero for the constant scheme.
ALPHA_TEMPERATURE_SLOPE: Final = 0.0005 if ALPHA_SCHEME == "temperature" else 0.0
#: The alpha_T used when a single value is shown (centre of the range).
ALPHA_CENTRAL: Final = 0.025 if ALPHA_SCHEME == "temperature" else 0.017
#: Carbon-heat coupling alpha_T (or its 0 deg C intercept), K (umol/kg)^-1: five members.
ALPHAS: Final = tuple(round(ALPHA_CENTRAL + d, 3) for d in (-0.002, -0.001, 0.0, 0.001, 0.002))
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


def results_dir() -> Path:
    """Where the store, figures and numbers go: ``output/``, or a subdirectory per alpha scheme."""
    if ALPHA_SCHEME == "constant":
        return output_dir()
    return output_dir() / f"alpha_{ALPHA_SCHEME}"


def local_store_path() -> Path:
    """The store written by build-store."""
    return results_dir() / "heat_uptake.zarr"


def store_path() -> Path | str:
    """Store the figures read: the local store, or HEAT_UPTAKE_STORE (a path or arraylake://org/repo[@ref])."""
    env = os.environ.get("HEAT_UPTAKE_STORE")
    if env is None:
        return local_store_path()
    return env if env.startswith("arraylake://") else Path(env)


def figures_dir() -> Path:
    return results_dir() / "figures"
