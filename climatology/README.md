# Climatology (0.4°)

Put the real 0.4° × 0.4° climatology here, one NetCDF file per variable:

    climatology/<var>_0p4.nc

A file here replaces the synthetic placeholder for that variable. The placeholder is generated in
`climatology_synthetic/` by `make_synthetic_climatology.py` and is not committed. No code change is needed.
`climatology.py` regrids the file bilinearly to the 0.1° forecast grid. Grid points outside the file's grid get the
nearest value. Plots made with a real file lose the "SYNTHETIC CLIMATOLOGY" stamp.

## Variables and units

| `<var>` | Meaning | Units |
|---|---|---|
| `tp_daily` | daily precipitation | mm/day |
| `t2m_mean`, `tmax`, `tmin` | daily mean / max / min 2 m temperature | °C |
| `ws10_mean`, `ws10_max` | daily mean / max 10 m wind speed | m/s |
| `tcwv_mean` | daily mean total column water vapour | kg/m² |
| `cape_max` | daily maximum most-unstable CAPE | J/kg |
| `msl_mean` | daily mean sea level pressure | hPa |
| `gh850_mean`, `gh500_mean`, `gh200_mean` | daily mean geopotential height | gpm |

Days are UTC days, as in the forecast. Day d covers forecast hours 24(d−1) to 24d of the 00 UTC run.

## Layout

- `mean`: the climate mean, over `(latitude, longitude)`.
- `quantiles`: the climate quantiles, over `(quantile, latitude, longitude)`. `quantile` runs from 0.00 to 1.00 in
  steps of 0.01 (101 values). 0–100 is also accepted. At least 0.01–0.99 are needed for the EFI.
- Optionally, one time dimension on both variables:
  - `day`: lead day 1–15, for a lead-dependent model climate (M-climate)
  - `dayofyear`: 1–366, chosen by the valid date of each forecast day
  - `month`: 1–12, chosen by the valid month

  Without a time dimension, the same climate is used for all 15 days.
- Coordinates `latitude` and `longitude` in degrees. They should cover 5°–35° S and 0°–60° E, preferably with a
  margin of one grid cell.
- Leave out the attribute `synthetic`, or set it to 0.

A variable with no file in either folder gets no anomaly, percentile or EFI/SOT maps; the other maps are still made.
