#!/usr/bin/env python3
"""
Make all single-variable map products of one group from data/<date>/<group>.zarr:

    <PLOTS_DIR>/<group>/<product>.png
    <PLOTS_DIR>/manifest_<group>.json      what was plotted (read by build_site.py)
    <ENSMEAN_DIR>/<var>.nc                 ensemble means for plot_combined.py

Usage:
    python plot_group.py --group precip [--date 2026-12-28] [--data data/2026-12-28]
"""

import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import climatology
import config
import plotting
import products
from download import default_date

P = plotting.PROB_LEVELS

# Display settings per variable: title, levels, colour map, units
STYLE = {
    "tp_daily": ("Daily precipitation", [0, 1, 2, 5, 10, 15, 20, 30, 50, 75, 100, 150], plotting.CMAP_PRECIP, "mm/day", "max"),
    "t2m_mean": ("Daily mean 2 m temperature", list(range(-5, 41, 2)) + [41], "RdYlBu_r", "°C", "both"),
    "tmax": ("Daily maximum 2 m temperature", list(range(0, 47, 2)) + [47], "RdYlBu_r", "°C", "both"),
    "tmin": ("Daily minimum 2 m temperature", list(range(-10, 33, 2)) + [33], "RdYlBu_r", "°C", "both"),
    "ws10_mean": ("Daily mean 10 m wind speed", [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20], "viridis", "m/s", "max"),
    "ws10_max": ("Daily maximum 10 m wind speed (6-hourly values)", [0, 2, 4, 6, 8, 10, 12, 15, 18, 21, 25], "viridis", "m/s", "max"),
    "gust_max": ("Daily maximum 10 m wind gust", [0, 5, 8, 10, 12, 15, 18, 20, 25, 30, 35], "plasma", "m/s", "max"),
    "cape_max": ("Daily maximum most-unstable CAPE", [0, 100, 250, 500, 750, 1000, 1500, 2000, 2500, 3000, 4000], "YlOrRd", "J/kg", "max"),
    "tcwv_mean": ("Daily mean total column water vapour", [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 70], "GnBu", "kg/m²", "max"),
    "msl_mean": ("Daily mean sea level pressure", list(range(996, 1033, 2)), "RdBu_r", "hPa", "both"),
}
ANOM_LEVELS = {
    "tp_daily": ([-30, -20, -10, -5, -2, -1, 1, 2, 5, 10, 20, 30], "BrBG"),
    "t2m_mean": (list(range(-8, 9, 1)), "RdBu_r"), "tmax": (list(range(-8, 9, 1)), "RdBu_r"),
    "tmin": (list(range(-8, 9, 1)), "RdBu_r"),
    "ws10_mean": ([-6, -4, -3, -2, -1, -0.5, 0.5, 1, 2, 3, 4, 6], "PuOr_r"),
    "ws10_max": ([-6, -4, -3, -2, -1, -0.5, 0.5, 1, 2, 3, 4, 6], "PuOr_r"),
    "tcwv_mean": ([-20, -15, -10, -5, -2, 2, 5, 10, 15, 20], "BrBG"),
    "msl_mean": (list(range(-12, 13, 2)), "RdBu_r"),
}
EFI_LEVELS = [-1, -0.8, -0.6, -0.5, -0.3, -0.1, 0.1, 0.3, 0.5, 0.6, 0.8, 1]
SOT_LEVELS = [0, 0.5, 1, 1.5, 2, 3, 4, 5, 8]


class Plotter:
    def __init__(self, group, ds, out_dir, init):
        self.group, self.ds, self.out_dir, self.init = group, ds, Path(out_dir), init
        self.manifest = []
        self.failed = []

    def save(self, name, section, title, da, **kw):
        t0 = time.time()
        try:
            path = plotting.daily_panels(da, title, self.out_dir / self.group / f"{name}.png", self.init, **kw)
            self.manifest.append({"file": f"{self.group}/{name}.png", "section": section, "title": title,
                                  "group": self.group, "synthetic": bool(kw.get("synthetic", False))})
            print(f"  {path} ({time.time() - t0:.0f}s)", flush=True)
        except Exception as e:
            self.failed.append(name)
            print(f"  FAILED {name}: {type(e).__name__}: {e}")
            traceback.print_exc()

    # ---- building blocks --------------------------------------------------------
    def mean(self, var, section, title=None, **kw):
        t, levels, cmap, units, extend = STYLE[var]
        self.save(f"{var}_mean", section, f"{title or t}: ensemble mean", products.ens_mean(self.ds[var]),
                  levels=levels, cmap=cmap, units=units, extend=extend, **kw)

    def clim(self, var):
        c = climatology.load(var, self.ds[var])
        if c is None:
            print(f"  no climatology for {var}: anomaly/percentile/EFI products skipped")
        return c

    def anomaly(self, var, section):
        c = self.clim(var)
        if c is None:
            return
        mean, _, synthetic = c
        levels, cmap = ANOM_LEVELS[var]
        self.save(f"{var}_anomaly", section, f"{STYLE[var][0]}: ensemble-mean anomaly",
                  products.anomaly(self.ds[var], mean), levels=levels, cmap=cmap, units=STYLE[var][3],
                  extend="both", synthetic=synthetic, note="Anomaly relative to the model climatology.")

    def percentiles(self, var, section, pcts, above=True):
        c = self.clim(var)
        if c is None:
            return
        _, quant, synthetic = c
        for pct in pcts:
            word = "above" if above else "below"
            self.save(f"{var}_prob_{word}_p{pct}", section,
                      f"{STYLE[var][0]}: probability {word} the climatological P{pct}",
                      products.prob_percentile(self.ds[var], quant, pct, above),
                      levels=P, cmap="YlGnBu" if var == "tp_daily" else ("YlOrRd" if above else "Blues"),
                      units="%", synthetic=synthetic)

    def thresholds(self, var, section, values, above=True, cmap=None, unit=None):
        unit = unit or STYLE.get(var, (None, None, None, ""))[3]
        title = STYLE[var][0] if var in STYLE else UTCI_TITLES[var]
        for thr in values:
            sign = "≥" if above else "≤"
            word = "ge" if above else "le"
            self.save(f"{var}_prob_{word}_{thr:g}", section, f"{title}: probability {sign} {thr:g} {unit}",
                      products.probability(self.ds[var], thr, above=above), levels=P,
                      cmap=cmap or ("YlGnBu" if var == "tp_daily" else ("YlOrRd" if above else "Blues")), units="%")

    def efi_sot(self, var, section, upper=True):
        c = self.clim(var)
        if c is None:
            return
        _, quant, synthetic = c
        da = self.ds[var]
        self.save(f"{var}_efi", section, f"{STYLE[var][0]}: Extreme Forecast Index (EFI)",
                  products.efi(da, quant), levels=EFI_LEVELS, cmap="RdBu_r" if var != "tp_daily" else "BrBG",
                  units="EFI", synthetic=synthetic,
                  note="EFI: -1/+1 = all members below/above the climate range."
                       + (" Negative EFI for daily precipitation is not meaningful (ECMWF): the climate's "
                          "low quantiles are 0 mm." if var == "tp_daily" else ""))
        word = "upper" if upper else "lower"
        self.save(f"{var}_sot_{word}", section, f"{STYLE[var][0]}: Shift of Tails ({word} tail)",
                  products.sot(da, quant, upper=upper), levels=SOT_LEVELS,
                  cmap="plasma_r" if upper else "cool", units="SOT", extend="max", synthetic=synthetic,
                  note="SOT > 0: at least 10% of the members beyond the climate 99th (1st) percentile. "
                       "Values below 0 are left white.")

    def write_ensmean(self, names, ens_dir):
        ens_dir = Path(ens_dir)
        ens_dir.mkdir(parents=True, exist_ok=True)
        for v in names:
            if v in self.ds:
                products.ens_mean(self.ds[v]).to_dataset(name=v).to_netcdf(ens_dir / f"{v}.nc")


UTCI_TITLES = {"utci_max": "Daily maximum UTCI", "utci_min": "Daily minimum UTCI"}


def plot_utci(pl):
    for var in ("utci_max", "utci_min"):
        pl.save(f"{var}_mean", "A", f"{UTCI_TITLES[var]}: ensemble mean (approximate, see notes)",
                products.ens_mean(pl.ds[var]), levels=plotting.UTCI_BOUNDS,
                cmap=matplotlib_listed(plotting.UTCI_COLORS), units="°C (thermal stress class)",
                ticks=plotting.UTCI_BOUNDS,
                note="UTCI from 6-hourly 2 m temperature, dew point, 10 m wind and 6-hour mean radiation; "
                     "direct radiation estimated from global radiation.")
    for thr in config.THRESHOLDS["utci_max"]:
        pl.save(f"utci_max_prob_gt_{thr}", "A", f"Daily maximum UTCI: probability > {thr} °C "
                f"({dict(zip([26, 32, 38, 46], ['moderate', 'strong', 'very strong', 'extreme']))[thr]} heat stress)",
                products.probability(pl.ds["utci_max"], thr, inclusive=False), levels=P, cmap="YlOrRd", units="%")
    for thr in config.THRESHOLDS["utci_min_below"]:
        pl.save(f"utci_min_prob_lt_{thr}", "A", f"Daily minimum UTCI: probability < {thr} °C (cold stress)",
                products.probability(pl.ds["utci_min"], thr, above=False, inclusive=False), levels=P,
                cmap="Blues", units="%")


def matplotlib_listed(colors):
    import matplotlib.colors as mcolors
    return mcolors.ListedColormap(colors)


def plot_winds(pl, level, section="C"):
    """Streamlines with speed shading."""
    if level == 10:
        u, v, ws, label = pl.ds["u10_mean"], pl.ds["v10_mean"], pl.ds["ws10_mean"], "10 m"
        levels = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15]
    else:
        u, v, ws, label = pl.ds[f"u{level}_mean"], pl.ds[f"v{level}_mean"], pl.ds[f"ws{level}_mean"], f"{level} hPa"
        levels = {850: [0, 2, 4, 6, 8, 10, 12, 15, 20, 25],
                  500: [0, 5, 10, 15, 20, 25, 30, 35, 40, 50],
                  }.get(level, [0, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80])
    pl.save(f"wind{level}_streamlines", section, f"{label} wind: ensemble-mean streamlines and wind speed",
            products.ens_mean(ws), levels=levels, cmap="YlGnBu", units="m/s", extend="max",
            streams=(products.ens_mean(u), products.ens_mean(v)),
            note="Shading: ensemble mean of the daily-mean wind speed. Streamlines: daily-mean wind, "
                 "averaged to 0.5°.")


def plot_heights(pl, level):
    var = f"gh{level}_mean"
    gh = pl.ds[var]
    mean = products.ens_mean(gh)
    lo, hi = float(np.floor(mean.min() / 20) * 20), float(np.ceil(mean.max() / 20) * 20)
    step = {850: 10, 500: 20}.get(level, 30)
    levels = list(np.arange(lo, hi + step, step))
    pl.save(f"{var}_mean", "C", f"{level} hPa geopotential height: ensemble mean",
            mean, levels=levels, cmap="Spectral_r", units="gpm", extend="both",
            contour=mean, contour_levels=levels[::2])
    c = pl.clim(var)
    if c is not None:
        clim_mean, _, synthetic = c
        a = {850: 60, 500: 120}.get(level, 180)
        pl.save(f"{var}_anomaly", "C", f"{level} hPa geopotential height: ensemble-mean anomaly",
                mean - clim_mean, levels=list(np.linspace(-a, a, 13)), cmap="RdBu_r", units="gpm",
                extend="both", synthetic=synthetic, contour=mean, contour_levels=levels[::2],
                note="Contours: ensemble-mean height.")


def run(group, ds, out_dir, init, ens_dir):
    pl = Plotter(group, ds, out_dir, init)
    T = config.THRESHOLDS
    if group == "precip":
        pl.mean("tp_daily", "A")
        pl.anomaly("tp_daily", "A")
        pl.percentiles("tp_daily", "A", config.PERCENTILES_UPPER)
        pl.thresholds("tp_daily", "A", T["tp_daily"])
        pl.efi_sot("tp_daily", "A", upper=True)
        pl.write_ensmean(["tp_daily"], ens_dir)
    elif group == "temp":
        for var in ("t2m_mean", "tmax", "tmin"):
            pl.mean(var, "A")
            pl.anomaly(var, "A")
            pl.percentiles(var, "A", config.PERCENTILES_ABOVE, above=True)
            pl.percentiles(var, "A", config.PERCENTILES_BELOW, above=False)
        pl.thresholds("t2m_mean", "A", T["t2m_mean"])
        pl.thresholds("tmax", "A", T["tmax"])
        pl.thresholds("tmin", "A", T["tmin_below"], above=False)
        pl.efi_sot("tmax", "A", upper=True)
        pl.efi_sot("tmin", "A", upper=False)
    elif group == "wind10":
        for var in ("ws10_mean", "ws10_max"):
            pl.mean(var, "A")
            pl.anomaly(var, "A")
            pl.percentiles(var, "A", config.PERCENTILES_ABOVE)
            pl.thresholds(var, "A", T[var])
        pl.mean("gust_max", "A")
        pl.thresholds("gust_max", "A", T["gust_max"])
        pl.efi_sot("ws10_mean", "A", upper=True)
        plot_winds(pl, 10)
    elif group == "utci":
        plot_utci(pl)
    elif group == "instab":
        pl.mean("cape_max", "B")
        pl.thresholds("cape_max", "B", T["cape_max"])
        pl.percentiles("cape_max", "B", config.PERCENTILES_ABOVE)
        pl.mean("tcwv_mean", "B")
        pl.anomaly("tcwv_mean", "B")
        pl.percentiles("tcwv_mean", "B", [90, 95])
        pl.write_ensmean(["tcwv_mean"], ens_dir)
    elif group == "msl":
        pl.mean("msl_mean", "C", contour=products.ens_mean(ds["msl_mean"]),
                contour_levels=list(range(996, 1033, 4)))
        pl.anomaly("msl_mean", "C")
        pl.write_ensmean(["msl_mean"], ens_dir)
    else:
        level = config.GROUPS[group]["inputs"]["u"]["level"]
        plot_winds(pl, level)
        plot_heights(pl, level)
        pl.write_ensmean([f"u{level}_mean", f"v{level}_mean", f"ws{level}_mean", f"gh{level}_mean"], ens_dir)
    return pl


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", required=True, choices=list(config.GROUPS))
    p.add_argument("--date", default=default_date())
    p.add_argument("--data", default=None, help="Folder with <group>.zarr. Default: <OUTPUT_DIR>/<date>")
    p.add_argument("--out", default=config.PLOTS_DIR)
    p.add_argument("--ensmean", default=config.ENSMEAN_DIR)
    args = p.parse_args()

    data = Path(args.data) if args.data else Path(config.DATA_DIR) / args.date
    ds = xr.open_zarr(str(data / f"{args.group}.zarr"), consolidated=True).load()
    init = pd.Timestamp(ds["time"].values)
    print(f"Plotting {args.group} for init {init:%Y-%m-%d %H} UTC, {ds.sizes['number']} members, "
          f"{ds.sizes['day']} days")
    pl = run(args.group, ds, args.out, init, args.ensmean)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"manifest_{args.group}.json").write_text(json.dumps(
        {"group": args.group, "init": f"{init:%Y-%m-%d %H}", "plots": pl.manifest, "failed": pl.failed}, indent=1))
    print(f"{len(pl.manifest)} plots, {len(pl.failed)} failed")
    raise SystemExit(1 if pl.failed and not pl.manifest else 0)


if __name__ == "__main__":
    main()
