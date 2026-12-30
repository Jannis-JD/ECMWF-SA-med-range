"""
Ensemble products from the daily member fields (dims number, day, latitude, longitude).

Probabilities are the share of the 51 members (member 0 = deterministic forecast) that
meet the condition, in percent, as get_exceedance_percentage in ECMWF-S2S4AFRICA.

EFI and SOT follow efi_sot.EFI_SOT of ECMWF-S2S4AFRICA (and ECMWF's definitions):
    EFI = 2/pi * integral_0^1 (p - F_f(p)) / sqrt(p (1 - p)) dp
          F_f(p) = share of members below the climate p-quantile, p = 0.01 .. 0.99
    SOT upper = (Q_f(0.90) - Q_c(0.99)) / (Q_c(0.99) - Q_c(0.90))
    SOT lower = (Q_c(0.01) - Q_f(0.10)) / (Q_c(0.10) - Q_c(0.01))
Two changes from efi_sot.py: members equal to the climate quantile count half (mid-rank),
so that dry days, where many climate quantiles of rain are 0, do not give a false
positive EFI; and SOT is left empty where the climate tail is flat (denominator below
`sot_min_spread`), e.g. rain in dry areas.
"""

import numpy as np
import xarray as xr

import climatology


def ens_mean(da):
    return da.mean("number")


def probability(da, threshold, above=True, inclusive=True):
    """Percentage of members >= threshold (above) or <= threshold (below)."""
    if above:
        hit = da >= threshold if inclusive else da > threshold
    else:
        hit = da <= threshold if inclusive else da < threshold
    return (hit.mean("number") * 100.0).astype("float32")


def anomaly(da, clim_mean):
    return (ens_mean(da) - clim_mean).astype("float32")


def prob_percentile(da, quant, percentile, above=True):
    """P(member > climate percentile) for above, P(member < climate percentile) otherwise."""
    q = climatology.quantile(quant, percentile / 100.0)
    return probability(da, q, above=above, inclusive=False)


def efi(da, quant):
    """Extreme Forecast Index per day, -1 .. 1."""
    probs = np.round(np.arange(0.01, 1.0, 0.01), 2)
    members = da.transpose("number", "day", "latitude", "longitude").values
    clim = quant.transpose("quantile", "day", "latitude", "longitude")
    clim = clim.sel(quantile=probs, method="nearest").values        # (p, day, lat, lon)
    out = np.zeros(members.shape[1:], "float64")
    weights = np.gradient(probs)          # trapezoid-like weights on the regular p grid
    for d in range(members.shape[1]):
        m = members[:, d]
        for i, (p, w) in enumerate(zip(probs, weights)):
            c = clim[i, d]
            below = (m < c).mean(0) + 0.5 * (m == c).mean(0)
            out[d] += w * (p - below) / np.sqrt(p * (1 - p))
    out *= 2 / np.pi
    return xr.DataArray(out.astype("float32"), dims=("day", "latitude", "longitude"),
                        coords={k: da.coords[k] for k in ("day", "latitude", "longitude")})


def sot(da, quant, upper=True, sot_min_spread=0.0):
    """Shift of Tails per day; NaN where the climate tail spread is <= sot_min_spread."""
    if upper:
        qf = da.quantile(0.90, "number").drop_vars("quantile")
        c90, c99 = climatology.quantile(quant, 0.90), climatology.quantile(quant, 0.99)
        spread = c99 - c90
        out = (qf - c99) / spread
    else:
        qf = da.quantile(0.10, "number").drop_vars("quantile")
        c01, c10 = climatology.quantile(quant, 0.01), climatology.quantile(quant, 0.10)
        spread = c10 - c01
        out = (c01 - qf) / spread
    return out.where(spread > sot_min_spread).astype("float32")
