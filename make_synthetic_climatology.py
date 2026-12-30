#!/usr/bin/env python3
"""
Write a SYNTHETIC 0.4 degree daily climatology for every variable that needs one, as a
placeholder until the real 0.4 degree climatology is added to the project.

    climatology_synthetic/<var>_0p4.nc     (real files go in climatology/ and take precedence)
        mean       (latitude, longitude)               daily climate mean
        quantiles  (quantile, latitude, longitude)      quantile = 0.00, 0.01, ..., 1.00
        attrs: synthetic = 1, valid_for = <MM-DD>

The fields are analytic, not data, roughly calibrated against one real December forecast:
plausible magnitudes and patterns for the calendar
day of the forecast (seasonal cycle, land/sea contrast, an elevation proxy for the
interior plateau, the subtropical highs and the Angola heat low), and a per-variable
distribution: mixed dry/gamma for rain, normal for temperature, pressure, heights and
TCWV, Weibull for wind, lognormal for CAPE. Anything computed from them (anomalies,
percentile probabilities, EFI/SOT) only shows that the products work. Every plot made
from them carries a "SYNTHETIC CLIMATOLOGY" stamp.

Usage:
    python make_synthetic_climatology.py --date 2026-12-28 [--outdir climatology]
"""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import xarray as xr
from scipy import special, stats

import config

LAT = np.round(np.arange(-36.0, -4.0 + 1e-9, 0.4), 4)
LON = np.round(np.arange(-1.2, 61.2 + 1e-9, 0.4), 4)
QUANTILES = np.round(np.linspace(0, 1, 101), 2)
# q = 0 and q = 1 are the sample minimum and maximum of a real climatology; for the
# analytic distributions they are taken at these probabilities instead of -inf/inf.
Q_EVAL = np.clip(QUANTILES, 0.002, 0.998)

VARIABLES = ["tp_daily", "t2m_mean", "tmax", "tmin", "ws10_mean", "ws10_max", "tcwv_mean",
             "cape_max", "msl_mean", "gh850_mean", "gh500_mean", f"gh{config.UPPER_LEVEL}_mean"]


def land_mask(lat, lon):
    """1 over land, from Natural Earth (via cartopy); a rough box model if that is unavailable."""
    lon2, lat2 = np.meshgrid(lon, lat)
    try:
        import cartopy.io.shapereader as shpreader
        from matplotlib.path import Path as MplPath
        pts = np.column_stack([lon2.ravel(), lat2.ravel()])
        mask = np.zeros(pts.shape[0], bool)
        for geom in shpreader.Reader(shpreader.natural_earth("110m", "physical", "land")).geometries():
            for poly in getattr(geom, "geoms", [geom]):
                if poly.bounds[2] < lon[0] or poly.bounds[0] > lon[-1] or poly.bounds[3] < lat[0] or poly.bounds[1] > lat[-1]:
                    continue
                mask |= MplPath(np.asarray(poly.exterior.coords)).contains_points(pts)
        return mask.reshape(lon2.shape).astype(float)
    except Exception as e:
        print(f"Natural Earth land mask unavailable ({type(e).__name__}), using a box model")
        west = 12.0 + 0.4 * np.clip(-(lat2 + 17), 0, None)          # 12 E north of 17 S, 18.5 E at 34 S
        east = 40.0 - 0.8 * np.clip(-(lat2 + 15), 0, None)          # 40 E north of 15 S, 25 E at 34 S
        africa = (lon2 > west) & (lon2 < east) & (lat2 > -34.8)
        madagascar = (np.hypot((lon2 - 46.8) / 3.2, (lat2 + 19.5) / 6.5) < 1)
        return (africa | madagascar).astype(float)


def gauss(lat2, lon2, lat0, lon0, s_lat, s_lon):
    return np.exp(-(((lat2 - lat0) / s_lat) ** 2 + ((lon2 - lon0) / s_lon) ** 2))


def fields(doy):
    """Distribution parameters of every variable on the 0.4 degree grid for day of year `doy`."""
    lon2, lat2 = np.meshgrid(LON, LAT)
    land = land_mask(LAT, LON)
    sea = 1 - land
    # +1 in mid-January (austral summer), -1 in mid-July
    s = np.cos(2 * np.pi * (doy - 15) / 365.25)
    summer = max(s, 0.0)
    alat = np.abs(lat2)
    frac = (alat - 5) / 30.0                                       # 0 at 5 S, 1 at 35 S
    tropic = np.exp(-((lat2 + 12) / 10) ** 2)
    # elevation proxy in km: interior plateau of southern Africa and the East African highlands
    elev = land * (1.4 * gauss(lat2, lon2, -27, 27, 6, 7) + 1.1 * gauss(lat2, lon2, -8, 35, 5, 4)
                   + 1.2 * gauss(lat2, lon2, -19, 47, 3, 1.5))

    p = {}
    # ---- temperature (degC), normal
    t_sea = 27.5 - 10.0 * frac + (1.0 + 3.0 * frac) * s
    t_land = 27.0 - 9.0 * frac + (2.0 + 6.0 * frac) * s - 6.5 * elev
    t_mean = sea * t_sea + land * t_land
    diurnal = land * (4.5 + 4.0 * (1 - tropic)) + sea * 1.5
    p["t2m_mean"] = ("normal", t_mean, sea * 1.0 + land * (1.8 + 1.2 * frac))
    p["tmax"] = ("normal", t_mean + diurnal, sea * 1.2 + land * (2.2 + 1.5 * frac))
    p["tmin"] = ("normal", t_mean - diurnal, sea * 1.2 + land * (2.0 + 1.2 * frac))

    # ---- precipitation (mm/day), mixed dry/gamma
    p_wet = 0.10 + 0.50 * tropic * (0.35 + 0.65 * summer) + 0.20 * land * summer * (1 - frac)
    p_wet += 0.25 * land * (lon2 < 22) * (lat2 < -31) * max(-s, 0.0)    # winter rain in the SW Cape
    p_wet *= np.where((land > 0) & (lon2 < 17) & (lat2 < -16), 0.2, 1.0)   # Namib
    p_wet *= np.where((sea > 0) & (lon2 < 13), 0.3, 1.0)                    # SE Atlantic: Benguela, St Helena High
    p_wet += 0.25 * gauss(lat2, lon2, -17, 49.5, 4, 1.5)                   # east coast of Madagascar
    p_wet = np.clip(p_wet, 0.03, 0.85)
    wet_mean = 4.0 + 8.0 * tropic + 4.0 * gauss(lat2, lon2, -17, 42, 6, 6)
    p["tp_daily"] = ("drygamma", p_wet, wet_mean)

    # ---- 10 m wind (m/s), Weibull
    ws = land * (2.4 + 0.6 * frac) + sea * (4.5 + 3.0 * np.clip((alat - 20) / 15, 0, 1))
    ws += 2.0 * sea * gauss(lat2, lon2, -20, 7, 8, 6)                   # Benguela trades
    p["ws10_mean"] = ("weibull", ws, land * 2.0 + sea * 2.4)
    p["ws10_max"] = ("weibull", ws * 1.35, land * 2.2 + sea * 2.6)

    # ---- moisture and instability
    tcwv = 18.0 + 34.0 * np.exp(-((lat2 + 12) / 14) ** 2) * (0.55 + 0.45 * summer) + 6.0 * sea - 7.0 * elev
    p["tcwv_mean"] = ("normal", np.clip(tcwv, 4, None), 0.18 * np.clip(tcwv, 4, None))
    tropic_wide = np.exp(-((lat2 + 15) / 14) ** 2)
    cape_median = 60.0 + land * 900.0 * tropic_wide * (0.2 + 0.8 * summer) + sea * 500.0 * tropic_wide
    p["cape_max"] = ("lognormal", cape_median, 1.1)

    # ---- pressure (hPa) and heights (gpm), normal
    msl = (1013.0 + (8.0 - 2.5 * s) * gauss(lat2, lon2, -30, 2, 9, 14) + 8.0 * gauss(lat2, lon2, -31, 66, 8, 14)
           - 5.0 * summer * gauss(lat2, lon2, -15, 19, 6, 6) - 3.0 * land * s * (1 - frac) + 2.0 * frac)
    p["msl_mean"] = ("normal", msl, 1.5 + 4.0 * frac)
    p["gh850_mean"] = ("normal", 1515.0 + 8.5 * (msl - 1013.0) + 15.0 * frac * (1 - s), 10.0 + 25.0 * frac)
    p["gh500_mean"] = ("normal", 5915.0 - 60.0 * frac ** 2 - 60.0 * frac * (1 - s), 12.0 + 45.0 * frac)
    upper = config.UPPER_LEVEL
    base = {200: 12440.0, 300: 9690.0}.get(upper, 12440.0)
    p[f"gh{upper}_mean"] = ("normal", base - 230.0 * frac - 120.0 * frac * (1 - s), 20.0 + 70.0 * frac)
    return p


def mean_and_quantiles(kind, a, b):
    """Climate mean (lat, lon) and quantiles (quantile, lat, lon) of one distribution."""
    q = Q_EVAL[:, None, None]
    if kind == "normal":
        return a, stats.norm.ppf(q, loc=a, scale=b)
    if kind == "weibull":
        scale = a / special.gamma(1 + 1 / b)
        return a, stats.weibull_min.ppf(q, b, scale=scale)
    if kind == "lognormal":
        return a * np.exp(b ** 2 / 2), stats.lognorm.ppf(q, b, scale=a)
    if kind == "drygamma":
        p_wet, wet_mean = a, b
        shape = 0.75
        q_wet = np.clip((q - (1 - p_wet)) / p_wet, 0, 0.999)
        vals = np.where(q > 1 - p_wet, stats.gamma.ppf(q_wet, shape, scale=wet_mean / shape), 0.0)
        return p_wet * wet_mean, vals
    raise ValueError(kind)


def is_real(path):
    """A climatology file that is not one of our synthetic placeholders."""
    if not path.exists():
        return False
    with xr.open_dataset(path) as ds:
        return not int(ds.attrs.get("synthetic", 0))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--date", required=True, help="Forecast date; the climatology is made for its calendar day")
    p.add_argument("--outdir", default=config.SYNTHETIC_CLIMATOLOGY_DIR)
    args = p.parse_args()

    date = datetime.strptime(args.date.replace("-", ""), "%Y%m%d")
    # the middle of the 15-day forecast: one placeholder serves the whole forecast
    doy = (date.timetuple().tm_yday + 7 - 1) % 365 + 1
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    for var, (kind, a, b) in fields(doy).items():
        path = out / f"{var}_0p4.nc"
        if is_real(Path(config.CLIMATOLOGY_DIR) / path.name):
            print(f"{var}: real climatology in {config.CLIMATOLOGY_DIR}/, no placeholder needed")
            continue
        mean, quant = mean_and_quantiles(kind, a, b)
        ds = xr.Dataset(
            {"mean": (("latitude", "longitude"), np.asarray(mean, "float32")),
             "quantiles": (("quantile", "latitude", "longitude"), np.asarray(quant, "float32"))},
            coords={"quantile": QUANTILES, "latitude": LAT, "longitude": LON},
            attrs={"synthetic": 1, "valid_for": f"{date:%m-%d} (day of year {doy}, mid-forecast)",
                   "distribution": kind,
                   "note": "SYNTHETIC placeholder made by make_synthetic_climatology.py; not data"},
        )
        enc = {v: {"zlib": True, "complevel": 4} for v in ds.data_vars}
        ds.to_netcdf(path, encoding=enc)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
