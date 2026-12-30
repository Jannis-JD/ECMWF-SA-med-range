"""
Map figures: one figure per product with the 15 forecast days as panels (3 x 5), shared
colour scale, coastlines and borders. Optional contour overlay and streamlines.
"""

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config

PROJ = ccrs.PlateCarree()
EXTENT = [config.WEST, config.EAST, config.SOUTH, config.NORTH]

# Precipitation colours of ECMWF-S2S4AFRICA (get_ECMWF_functions.cmap)
PRECIP_COLORS = ["white", "wheat", "lightgreen", "green", "lightblue", "blue", "yellow", "orange", "red", "purple"]
CMAP_PRECIP = mcolors.LinearSegmentedColormap.from_list("wgbrp", PRECIP_COLORS)

PROB_LEVELS = [5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]

# UTCI assessment scale (Blazejczyk et al. 2013)
UTCI_BOUNDS = [-60, -40, -27, -13, 0, 9, 26, 32, 38, 46, 60]
UTCI_COLORS = ["#08306b", "#2171b5", "#6baed6", "#c6dbef", "#e0f3db", "#ffffbf", "#fdae61", "#f46d43", "#d73027", "#67001f"]
UTCI_LABELS = ["extreme cold", "very strong cold", "strong cold", "moderate cold", "slight cold", "no stress",
               "moderate heat", "strong heat", "very strong heat", "extreme heat"]

_FEATURES = None


def _features():
    global _FEATURES
    if _FEATURES is None:
        _FEATURES = (cfeature.COASTLINE.with_scale("50m"), cfeature.BORDERS.with_scale("50m"),
                     cfeature.LAKES.with_scale("50m"))
    return _FEATURES


def colour_scale(levels, cmap, extend="neither"):
    cmap = plt.get_cmap(cmap) if isinstance(cmap, str) else cmap
    norm = mcolors.BoundaryNorm(levels, cmap.N, extend=extend)
    return cmap, norm


def smooth(da, step_deg=0.5):
    """Average a 0.1 degree field to a coarser grid (contours, streamlines)."""
    f = max(1, int(round(step_deg / config.GRID_STEP)))
    return da.coarsen(latitude=f, longitude=f, boundary="trim").mean()


def thin_vectors(u, v, step_deg=0.5):
    """Average u, v to a coarser grid for readable streamlines."""
    return smooth(u, step_deg), smooth(v, step_deg)


def daily_panels(da, title, out_path, init, *, levels, cmap, units="", extend="neither",
                 contour=None, contour_levels=None, contour_color="k", contour_fmt="%.0f",
                 streams=None, stream_color="k", synthetic=False, note=None, ticks=None, tick_labels=None,
                 days=None):
    """Plot `da` (day, latitude, longitude) as one panel per day and save it to out_path."""
    days = list(da["day"].values) if days is None else days
    n = len(days)
    ncols = 5 if n > 4 else n
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 2.45 * nrows + 1.6),
                             subplot_kw={"projection": PROJ}, squeeze=False)
    cm, norm = colour_scale(levels, cmap, extend)
    init_ts = pd.Timestamp(init)
    mesh = None
    for k, ax in enumerate(axes.flat):
        if k >= n:
            ax.set_visible(False)
            continue
        d = days[k]
        field = da.sel(day=d)
        ax.set_extent(EXTENT, crs=PROJ)
        mesh = ax.pcolormesh(field.longitude, field.latitude, field.values, cmap=cm, norm=norm,
                             transform=PROJ, shading="nearest", rasterized=True)
        if contour is not None:
            # contours from the field averaged to 0.5 degrees: at 0.1 degrees they are jagged
            c = smooth(contour.sel(day=d))
            cs = ax.contour(c.longitude, c.latitude, c.values, levels=contour_levels, colors=contour_color,
                            linewidths=0.7, transform=PROJ)
            ax.clabel(cs, fontsize=6, fmt=contour_fmt, inline=True)
        if streams is not None:
            u, v = thin_vectors(streams[0].sel(day=d), streams[1].sel(day=d))
            ax.streamplot(u.longitude.values, u.latitude.values, u.values, v.values, density=1.1,
                          color=stream_color, linewidth=0.5, arrowsize=0.6, transform=PROJ)
        for feat in _features():
            ax.add_feature(feat, linewidth=0.4, edgecolor="0.2", facecolor="none")
        valid = init_ts + pd.Timedelta(days=int(d) - 1)
        ax.set_title(f"Day {int(d)}  {valid:%a %d %b}", fontsize=9)
    fig.suptitle(f"{title}\nECMWF IFS 0.1° open data, 00 UTC {init_ts:%d %b %Y} "
                 f"(51 members: deterministic + 50 ensemble)", fontsize=12, y=0.995)
    cax = fig.add_axes([0.25, 0.045, 0.5, 0.018])
    cb = fig.colorbar(mesh, cax=cax, orientation="horizontal", extend=extend, ticks=ticks)
    if tick_labels:
        cb.ax.set_xticklabels(tick_labels, fontsize=7, rotation=20)
    cb.set_label(units, fontsize=9)
    foot = "Days are UTC: day d covers forecast hours 24(d-1) to 24d."
    if note:
        foot = note + "   " + foot
    fig.text(0.01, 0.008, foot, fontsize=7, color="0.3")
    if synthetic:
        fig.text(0.99, 0.008, "SYNTHETIC CLIMATOLOGY - placeholder, not real data", fontsize=10,
                 color="red", ha="right", weight="bold")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.1, wspace=0.04, hspace=0.18)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=90)
    plt.close(fig)
    return out_path
