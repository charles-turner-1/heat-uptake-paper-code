"""Shared plotting helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Final

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from heat_uptake.regions import REGIONS

DPI: Final = 300

#: Fixed categorical order (CVD-validated), one colour per region in REGIONS order.
REGION_COLOURS: Final = dict(
    zip(
        REGIONS,
        ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"],
        strict=True,
    )
)
#: Line style by position within a basin panel, so the panels also read in greyscale.
LINE_STYLES: Final = ("-", "--", "-.")

TEMP_TREND_LABEL: Final = r"Excess temperature trend ($^{\circ}$C decade$^{-1}$)"
SALT_TREND_LABEL: Final = r"Excess salinity trend (PSU decade$^{-1}$)"


def save(fig: Figure, path: Path, **kwargs: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", **kwargs)
    plt.close(fig)
    return path


def add_land(ax: Any) -> None:
    """Grey land and coastlines on a cartopy axis."""
    import cartopy.feature as cfeature

    ax.add_feature(cfeature.LAND, color="#d9d9d9", zorder=1)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5, zorder=2)
