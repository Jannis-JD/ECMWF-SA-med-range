"""
Load the 0.4 degree climatology of a variable and regrid it to the 0.1 degree forecast grid.

File: <CLIMATOLOGY_DIR>/<var>_0p4.nc (real, committed to climatology/), else the synthetic
placeholder <SYNTHETIC_CLIMATOLOGY_DIR>/<var>_0p4.nc; in the units of the forecast variable (see
download.ATTRS), holding
    mean       climate mean
    quantiles  climate quantiles, dim `quantile` as fractions 0.00..1.00 (0..100 is
               also accepted and divided by 100)
over (latitude, longitude), optionally with one of these time dimensions:
    day        lead day 1..15 (a model climate that depends on lead time)
    dayofyear  1..366, picked by the valid date of each forecast day
    month      1..12, picked by the valid month of each forecast day
Without a time dimension the same climate is used for all 15 days. The real 0.4 degree
climatology can be dropped in with any of these layouts; no code change is needed.

Regridding is bilinear (xarray interp); grid points outside the climatology's grid
get the nearest value.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import config


def path_for(var):
    """The real file in CLIMATOLOGY_DIR if there is one, else the synthetic placeholder."""
    real = Path(config.CLIMATOLOGY_DIR) / f"{var}_0p4.nc"
    if real.exists():
        return real
    return Path(config.SYNTHETIC_CLIMATOLOGY_DIR) / f"{var}_0p4.nc"


def available(var):
    return path_for(var).exists()


def is_synthetic(var):
    if not available(var):
        return False
    with xr.open_dataset(path_for(var)) as ds:
        return bool(int(ds.attrs.get("synthetic", 0)))


def _regrid(da, lat, lon):
    lin = da.interp(latitude=lat, longitude=lon, method="linear")
    if lin.isnull().any():
        near = da.interp(latitude=lat, longitude=lon, method="nearest",
                         kwargs={"fill_value": None})
        lin = lin.fillna(near)
    return lin


def _by_day(da, valid_dates, n_days):
    """Give `da` a `day` dimension 1..n_days, from whichever time dimension it has."""
    days = np.arange(1, n_days + 1)
    if "day" in da.dims:
        return da.sel(day=days)
    dates = pd.DatetimeIndex(valid_dates)
    if "dayofyear" in da.dims:
        out = da.sel(dayofyear=xr.DataArray(dates.dayofyear.values, dims="day"), method="nearest")
    elif "month" in da.dims:
        out = da.sel(month=xr.DataArray(dates.month.values, dims="day"))
    else:
        out = da.expand_dims(day=n_days)
    return out.assign_coords(day=days)


@lru_cache(maxsize=4)
def _load(var, lat_key, lon_key, dates_key):
    lat, lon = np.asarray(lat_key), np.asarray(lon_key)
    valid_dates = np.asarray(dates_key, dtype="datetime64[ns]")
    with xr.open_dataset(path_for(var)) as ds:
        ds = ds.load()
    if "quantile" in ds.coords and float(ds["quantile"].max()) > 1.5:
        ds = ds.assign_coords(quantile=np.round(ds["quantile"].values / 100.0, 4))
    else:
        ds = ds.assign_coords(quantile=np.round(ds["quantile"].values, 4))
    ds = ds.sortby("latitude").sortby("longitude")
    mean = _by_day(_regrid(ds["mean"], lat, lon), valid_dates, len(valid_dates))
    quant = _by_day(_regrid(ds["quantiles"], lat, lon), valid_dates, len(valid_dates))
    quant = quant.transpose("quantile", "day", "latitude", "longitude")
    mean = mean.transpose("day", "latitude", "longitude")
    return mean.astype("float32"), quant.astype("float32"), bool(int(ds.attrs.get("synthetic", 0)))


def load(var, forecast):
    """(mean, quantiles, synthetic) on the grid and days of `forecast` (a DataArray with
    latitude, longitude, day and valid_date), or None if the climatology is missing."""
    if not available(var):
        return None
    n_days = forecast.sizes["day"]
    dates = forecast["valid_date"].values if "valid_date" in forecast.coords else \
        pd.date_range("2000-01-01", periods=n_days).values
    mean, quant, synthetic = _load(var, tuple(forecast.latitude.values.tolist()),
                                   tuple(forecast.longitude.values.tolist()),
                                   tuple(pd.DatetimeIndex(dates).asi8.tolist()))
    day = forecast["day"].values
    return mean.sel(day=day), quant.sel(day=day), synthetic


def quantile(quant, q):
    """The climate quantile at fraction q (nearest stored quantile)."""
    return quant.sel(quantile=q, method="nearest").drop_vars("quantile")
