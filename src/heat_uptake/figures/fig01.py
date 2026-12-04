"""Fig. 1: the decomposition as an exploded view of a real theta-DIC curve.

(a) Bottle theta against DIC from every GO-SHIP occupation of A05 (24.5N, Atlantic), coloured by
year, with the mean (background) curve. At one point on the curve, the excess axis (slope
alpha_T) and the redistribution axis (the local slope of the curve, beta_T) are drawn; the box
around them is enlarged in (b).
(b) Schematic of the decomposition in that box (previously a static MATLAB EPS).

Reads the GLODAPv2.2023 CSV (``pixi run download``), not the store.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.patches import ConnectionPatch, Rectangle

from heat_uptake import config
from heat_uptake.figures.common import save

#: GO-SHIP occupations of A05 (zonal section at about 24.5N in the Atlantic).
A05_EXPOCODES: Final = (
    "29HE19920714",
    "33RO19980123",
    "74DI20040404",
    "74DI20100106",
    "29AH20110128",
    "74EQ20151206",
)
LATITUDE_RANGE: Final = (23.0, 27.0)
LONGITUDE_RANGE: Final = (-80.0, -13.0)
#: GLODAP DIC flags kept: 2 (good) and 0 (calculated/interpolated); 9 is missing.
DIC_FLAGS: Final = (0, 2)
BIN_WIDTH: Final = 100.0  # dbar, for the background curve
SMOOTHING_BINS: Final = 3  # centred running mean over bins
#: Point on the background curve where the axes are drawn (dbar), and the pressure range used
#: for the local slope beta_T there.
AXES_PRESSURE: Final = 400.0
SLOPE_PRESSURE_RANGE: Final = (300.0, 500.0)
#: Half-width of the enlarged box in DIC (umol/kg); its height follows the panel aspect.
BOX_HALF_WIDTH: Final = 18.0

EXCESS_COLOUR: Final = "#d62728"
REDIST_COLOUR: Final = "#1f5fbf"
GUIDE_COLOUR: Final = "#8c8c8c"


def a05_bottles(glodap_csv: Path | None = None) -> pd.DataFrame:
    """A05 bottles with valid theta and DIC: columns expocode, pressure, theta, dic."""
    path = glodap_csv or config.raw_dir() / config.GLODAP_CSV
    df = pd.read_csv(
        path,
        usecols=[
            "G2expocode",
            "G2latitude",
            "G2longitude",
            "G2pressure",
            "G2theta",
            "G2tco2",
            "G2tco2f",
        ],
        dtype={"G2expocode": str},
    )
    keep = (
        df["G2expocode"].isin(A05_EXPOCODES)
        & df["G2latitude"].between(*LATITUDE_RANGE)
        & df["G2longitude"].between(*LONGITUDE_RANGE)
        & df["G2tco2f"].isin(DIC_FLAGS)
        & (df["G2tco2"] > 0)
        & (df["G2theta"] > -9)
    )
    out = df.loc[keep, ["G2expocode", "G2pressure", "G2theta", "G2tco2"]]
    out.columns = pd.Index(["expocode", "pressure", "theta", "dic"])
    return out.reset_index(drop=True)


def background_curve(bottles: pd.DataFrame, bin_width: float = BIN_WIDTH) -> pd.DataFrame:
    """Mean theta and DIC in pressure bins, over all occupations (columns pressure, theta, dic)."""
    bins = (bottles["pressure"] // bin_width) * bin_width + bin_width / 2
    curve = bottles.groupby(bins)[["theta", "dic"]].mean()
    curve = curve.rolling(SMOOTHING_BINS, center=True, min_periods=1).mean()
    curve.index.name = "pressure"
    return curve.reset_index()


def local_slope(curve: pd.DataFrame, pressure_range: tuple[float, float]) -> float:
    """beta_T: least-squares slope of theta against DIC along the curve in ``pressure_range``."""
    part = curve[curve["pressure"].between(*pressure_range)]
    slope, _ = np.polyfit(part["dic"], part["theta"], 1)
    return float(slope)


@dataclass(frozen=True)
class AxesPoint:
    dic: float
    theta: float
    beta: float


def axes_point(curve: pd.DataFrame) -> AxesPoint:
    dic = float(np.interp(AXES_PRESSURE, curve["pressure"], curve["dic"]))
    theta = float(np.interp(AXES_PRESSURE, curve["pressure"], curve["theta"]))
    return AxesPoint(dic, theta, local_slope(curve, SLOPE_PRESSURE_RANGE))


def _year(expocode: str) -> int:
    return int(expocode[4:8])


def _data_panel(
    ax: Axes, bottles: pd.DataFrame, curve: pd.DataFrame, point: AxesPoint
) -> Rectangle:
    # Colour by occupation year on a continuous scale, so uneven spacing in time shows. Viridis
    # stopped short of its palest yellow so the latest occupation stays visible on white.
    cmap = ListedColormap(plt.get_cmap("viridis")(np.linspace(0.0, 0.88, 256)))
    years = np.array([_year(e) for e in A05_EXPOCODES])
    norm = Normalize(years.min(), years.max())
    # One scatter in random order, so no occupation hides the others.
    order = np.random.default_rng(0).permutation(len(bottles))
    shuffled = bottles.iloc[order]
    points = ax.scatter(
        shuffled["dic"],
        shuffled["theta"],
        s=5,
        c=[_year(e) for e in shuffled["expocode"]],
        cmap=cmap,
        norm=norm,
        alpha=0.85,
        linewidths=0,
        rasterized=True,
    )
    ax.plot(
        curve["dic"],
        curve["theta"],
        color="black",
        lw=1.4,
        label="Mean of all occupations",
        zorder=3,
    )

    xlim = (bottles["dic"].min() - 10, bottles["dic"].max() + 10)
    ylim = (bottles["theta"].min() - 1, bottles["theta"].max() + 1)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

    # Box with the same aspect as the schematic panel, in screen terms.
    ax.figure.canvas.draw()
    bbox = ax.get_window_extent()
    units_per_px = ((xlim[1] - xlim[0]) / bbox.width, (ylim[1] - ylim[0]) / bbox.height)
    half_h = BOX_HALF_WIDTH / units_per_px[0] * units_per_px[1]
    box = Rectangle(
        (point.dic - BOX_HALF_WIDTH, point.theta - half_h),
        2 * BOX_HALF_WIDTH,
        2 * half_h,
        fill=False,
        ec="black",
        lw=0.9,
        ls="--",
        zorder=5,
    )
    ax.add_patch(box)

    x = np.array([point.dic - BOX_HALF_WIDTH, point.dic + BOX_HALF_WIDTH])
    outline = [pe.Stroke(linewidth=4.2, foreground="white"), pe.Normal()]
    ax.plot(
        x,
        point.theta + config.ALPHA_CENTRAL * (x - point.dic),
        color=EXCESS_COLOUR,
        lw=2.2,
        zorder=6,
        path_effects=outline,
    )
    ax.plot(
        x,
        point.theta + point.beta * (x - point.dic),
        color=REDIST_COLOUR,
        lw=2.2,
        zorder=6,
        path_effects=outline,
    )
    ax.plot(point.dic, point.theta, "o", color="black", ms=5, zorder=7)

    ax.set_xlabel(r"DIC ($\mu$mol kg$^{-1}$)")
    ax.set_ylabel(r"$\theta$ ($^{\circ}$C)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    cax = ax.inset_axes((0.06, 0.2, 0.38, 0.035))
    bar = ax.figure.colorbar(points, cax=cax, orientation="horizontal")
    bar.set_ticks([1995, 2000, 2005, 2010, 2015])
    bar.ax.xaxis.set_ticks(years.tolist(), minor=True)  # one minor tick per occupation
    bar.ax.tick_params(labelsize=7)
    bar.ax.tick_params(which="minor", length=7, width=1.2, color="black")
    bar.set_label("Year (long ticks: A05 occupations)", fontsize=8)
    if bar.solids is not None:
        bar.solids.set_alpha(1.0)
    ax.text(0.02, 0.97, "(a)", transform=ax.transAxes, va="top", fontsize=12)
    return box


def _schematic_panel(ax: Axes) -> None:
    """The decomposition, in arbitrary units (the geometry of the original diagram)."""
    alpha, beta = 0.3, -1.75
    t1 = (3.0, 4.1)
    t2 = (8.0, 8.9)
    # Excess axis through t1 meets the redistribution axis through t2.
    xi = (t2[1] - t1[1] + alpha * t1[0] - beta * t2[0]) / (alpha - beta)
    yi = t1[1] + alpha * (xi - t1[0])

    x = np.linspace(0, 11, 2)
    ax.plot(x, t1[1] + alpha * (x - t1[0]), color=EXCESS_COLOUR, lw=2)
    for px, py in (t1, t2):
        ax.plot(x, py + beta * (x - px), color=REDIST_COLOUR, lw=2)
    for gx in (t1[0], t2[0], xi):
        ax.axvline(gx, color=GUIDE_COLOUR, ls="--", lw=0.8, ymax=0.93)
    for gy in (t1[1], yi, t2[1]):
        ax.axhline(gy, color=GUIDE_COLOUR, ls="--", lw=0.8, xmax=0.93)
    for (px, py), name in ((t1, "t_1"), (t2, "t_2")):
        ax.plot(px, py, "o", color="black", ms=6, zorder=5)
        ax.text(px - 0.15, py - 0.25, f"${name}$", ha="right", va="top", fontsize=11)

    arrow = {"arrowstyle": "-|>", "color": "black", "lw": 1.1, "mutation_scale": 12}

    label_box = {"fc": "white", "ec": "none", "pad": 1}

    def arrow_v(xpos: float, y0: float, y1: float, label: str) -> None:
        ax.annotate("", (xpos, y1), (xpos, y0), arrowprops=arrow)
        ax.text(
            xpos + 0.1, (y0 + y1) / 2, label, ha="left", va="center", fontsize=11, bbox=label_box
        )

    def arrow_h(ypos: float, x0: float, x1: float, label: str, side: str = "left") -> None:
        ax.annotate("", (x1, ypos), (x0, ypos), arrowprops=arrow)
        if side == "left":
            ax.text(x0 + 0.05, ypos, label, ha="left", va="center", fontsize=11, bbox=label_box)
        else:
            ax.text(x0 + 0.2, ypos, label, ha="left", va="center", fontsize=11, bbox=label_box)

    arrow_v(0.35, t1[1], t2[1], r"$\Delta\theta$")
    arrow_v(1.35, t1[1], yi, r"$\Delta\theta_e$")
    arrow_v(2.05, yi, t2[1], r"$\Delta\theta_r$")
    arrow_h(1.9, t1[0], t2[0], r"$\Delta$DIC")
    arrow_h(0.9, t1[0], xi, r"$\Delta$DIC$_e$")
    arrow_h(2.9, xi, t2[0], r"$\Delta$DIC$_r$", side="right")

    ax.text(
        10.6,
        t1[1] + alpha * (10.6 - t1[0]) + 0.25,
        r"$\alpha_T$",
        color=EXCESS_COLOUR,
        fontsize=14,
        ha="right",
        va="bottom",
    )
    ax.text(
        10.75,
        t2[1] + beta * (10.75 - t2[0]) + 0.2,
        r"$\beta_T$",
        color=REDIST_COLOUR,
        fontsize=14,
        ha="left",
        va="bottom",
    )

    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 11.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(1.0)
    ax.plot(1, 0, ">k", transform=ax.transAxes, clip_on=False, ms=6)
    ax.plot(0, 1, "^k", transform=ax.transAxes, clip_on=False, ms=6)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(1.0, -0.03, "DIC", transform=ax.transAxes, ha="right", va="top", fontsize=12)
    ax.text(-0.03, 1.0, r"$\theta$", transform=ax.transAxes, ha="right", va="top", fontsize=13)
    ax.text(0.02, 0.97, "(b)", transform=ax.transAxes, va="top", fontsize=12)


def make_figure(bottles: pd.DataFrame) -> Figure:
    curve = background_curve(bottles)
    point = axes_point(curve)
    fig, (ax_data, ax_schem) = plt.subplots(1, 2, figsize=(12, 5.6), gridspec_kw={"wspace": 0.18})
    box = _data_panel(ax_data, bottles, curve, point)
    _schematic_panel(ax_schem)
    # Connector lines: box corners (right side) to the schematic's left corners.
    x0, y0 = box.get_xy()
    for y_box, y_ax in ((y0, 0.0), (y0 + box.get_height(), 1.0)):
        fig.add_artist(
            ConnectionPatch(
                xyA=(x0 + box.get_width(), y_box),
                coordsA=ax_data.transData,
                xyB=(0.0, y_ax),
                coordsB=ax_schem.transAxes,
                color="black",
                lw=0.7,
                ls="--",
            )
        )
    return fig


def main(out_dir: Path) -> list[Path]:
    return [save(make_figure(a05_bottles()), out_dir / "Fig01.png")]
