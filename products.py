"""
Ensemble products from the daily member fields (dims number, day, latitude, longitude).

Probabilities are the share of the 51 members (member 0 = deterministic forecast) that
meet the condition, in percent, as get_exceedance_percentage in ECMWF-S2S4AFRICA.

EFI and SOT are computed as efi_sot.EFI_SOT of ECMWF-S2S4AFRICA does, following ECMWF's
definitions (ECMWF Forecast User Guide, section 8.1.9.2):
    EFI = 2/pi * integral (p - F_f(p)) / sqrt(p (1 - p)) dp over p = 0.01 .. 0.99,
          trapezoidal rule
          F_f(p) = share of members strictly below the climate p-quantile
    SOT upper = (Q_f(0.90) - Q_c(0.99)) / (Q_c(0.99) - Q_c(0.90))
efi_sot.py has no lower SOT; the lower tail (used for minimum temperature) mirrors it:
    SOT lower = (Q_c(0.01) - Q_f(0.10)) / (Q_c(0.10) - Q_c(0.01))
Where the climate tail is flat (denominator 0, e.g. rain in dry areas) the SOT is
infinite or undefined and is left empty, as the plotting in efi_sot.py did.

As ECMWF notes, negative EFI for 24-hour precipitation is not meaningful: the model
climate's lower quantiles are 0 mm in almost all places.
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
    """Extreme Forecast Index per day, -1 .. 1 (efi_sot.EFI_SOT)."""
    probs = np.round(np.arange(0.01, 1.0, 0.01), 2)
    members = da.transpose("number", "day", "latitude", "longitude").values
    clim = quant.transpose("quantile", "day", "latitude", "longitude")
    clim = clim.sel(quantile=probs, method="nearest").values        # (p, day, lat, lon)
    # trapezoidal weights on the p grid, as xarray's integrate("quantile") in efi_sot.py
    dp = np.diff(probs)
    weights = np.zeros_like(probs)
    weights[:-1] += dp / 2
    weights[1:] += dp / 2
    out = np.zeros(members.shape[1:], "float64")
    for d in range(members.shape[1]):
        m = members[:, d]
        for i, (p, w) in enumerate(zip(probs, weights)):
            below = (m < clim[i, d]).mean(0)
            out[d] += w * (p - below) / np.sqrt(p * (1 - p))
    out *= 2 / np.pi
    return xr.DataArray(out.astype("float32"), dims=("day", "latitude", "longitude"),
                        coords={k: da.coords[k] for k in ("day", "latitude", "longitude")})


def sot(da, quant, upper=True):
    """Shift of Tails per day; empty where the climate tail is flat (division by zero)."""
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
    return out.where(spread > 0).astype("float32")
