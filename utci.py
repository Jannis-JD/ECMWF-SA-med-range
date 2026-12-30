"""
Universal Thermal Climate Index (UTCI) from the ECMWF open-data fields, with thermofeel.

Inputs at each 6-hourly step: 2 m temperature and dew point, 10 m wind speed, and the
6-hour mean radiation fluxes ssrd, ssr, strd, str (differenced accumulations).

Approximations, because open data lacks what ECMWF's own UTCI uses:
  * Direct solar radiation (fdir) is not in open data. It is split off ssrd with the
    Erbs et al. (1982) diffuse-fraction model, from the clearness index
    ssrd / (top-of-atmosphere radiation on a horizontal surface).
  * The radiation is the mean of the 6 hours before the step, and the cosine of the solar
    zenith angle is averaged over the same 6 hours (sunlit part only), while temperature,
    humidity and wind are the values at the step. The daily max/min UTCI is taken from
    the four 6-hourly values, so it can miss the true afternoon peak and dawn minimum.
  * Inputs are clamped to the validity range of the UTCI polynomial: wind 0.5-17 m/s,
    mean radiant temperature 30 K below to 70 K above the air temperature.
"""

from datetime import timedelta

import numpy as np
import thermofeel

SOLAR_CONSTANT = 1361.0


def _solar_cos_zenith(lat, lon, when):
    """cos(solar zenith angle) on the (lat, lon) grid at a UTC datetime (NOAA approximation)."""
    doy = when.timetuple().tm_yday
    hours = when.hour + when.minute / 60.0
    g = 2 * np.pi / 365.0 * (doy - 1 + (hours - 12) / 24.0)
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eot = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))      # minutes
    solar_time = hours * 60 + eot + 4 * lon[None, :]                             # minutes
    hour_angle = np.deg2rad(solar_time / 4.0 - 180.0)
    phi = np.deg2rad(lat)[:, None]
    return np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(hour_angle)


def mean_cos_zenith(lat, lon, start, end, minutes=10):
    """Mean of max(cos z, 0) over [start, end], sampled every `minutes`; and the day of year."""
    times = []
    t = start + timedelta(minutes=minutes / 2)
    while t < end:
        times.append(t)
        t += timedelta(minutes=minutes)
    cz = np.mean([np.clip(_solar_cos_zenith(lat, lon, t), 0, None) for t in times], axis=0)
    return cz, start.timetuple().tm_yday


def direct_radiation(ssrd, cossza, doy):
    """Erbs diffuse fraction: the direct part (fdir) of the global radiation ssrd, W m-2."""
    toa = SOLAR_CONSTANT * (1 + 0.033 * np.cos(2 * np.pi * doy / 365.0)) * cossza
    with np.errstate(divide="ignore", invalid="ignore"):
        kt = np.where(toa > 1.0, ssrd / toa, 0.0)
    kt = np.clip(kt, 0, 1)
    fd = np.where(kt <= 0.22, 1 - 0.09 * kt,
                  np.where(kt <= 0.8, 0.9511 - 0.1604 * kt + 4.388 * kt ** 2 - 16.638 * kt ** 3 + 12.336 * kt ** 4,
                           0.165))
    return np.where(toa > 1.0, ssrd * (1 - fd), 0.0)


def utci_from_fields(t2m_k, d2m_k, wind10, ssrd, ssr, strd, strr, lat, lon, start, end):
    """UTCI in degC, shape of t2m_k (member, lat, lon). Fluxes are 6-hour means in W m-2."""
    cossza, doy = mean_cos_zenith(lat, lon, start, end)
    cossza = np.broadcast_to(cossza, t2m_k.shape).astype("float64")
    ssrd = np.clip(ssrd.astype("float64"), 0, None)
    fdir = direct_radiation(ssrd, cossza, doy)
    dsrp = thermofeel.approximate_dsrp(fdir, np.ascontiguousarray(cossza))
    mrt = thermofeel.calculate_mean_radiant_temperature(
        ssrd, ssr.astype("float64"), dsrp, strd.astype("float64"), fdir, strr.astype("float64"), cossza)
    t2 = t2m_k.astype("float64")
    mrt = np.clip(np.nan_to_num(mrt, nan=t2), t2 - 30.0, t2 + 70.0)
    va = np.clip(wind10.astype("float64"), 0.5, 17.0)
    td = np.minimum(d2m_k.astype("float64"), t2)
    out = thermofeel.calculate_utci(t2, va, mrt, td_k=td) - 273.15
    return out.astype("float32")
