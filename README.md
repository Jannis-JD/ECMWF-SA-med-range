# ECMWF-SA-med-range

Daily maps of the ECMWF IFS medium-range forecast at 0.1° for Southern Africa, from ECMWF open data:
- domain 5°–35° S, 0°–60° E
- 15 days from the 00 UTC run
- 51 members: the deterministic forecast as member 0 and the 50 perturbed ensemble members

The download follows the 0.1° medium-range download of
[ECMWF-S2S4AFRICA](https://github.com/Jannis-JD/ECMWF-S2S4AFRICA), extended from precipitation to all variables
below.

The maps are published on **GitHub Pages** by the workflow `.github/workflows/daily.yml`, every day at 01:15 UTC.
Each run's maps are also kept as a workflow artifact for 14 days. No forecast data is stored: it exists only
during the run.

## Products

Each map shows the 15 forecast days as panels. Days are UTC: day d covers forecast hours 24(d−1) to 24d.

**A. Surface weather and extreme weather**

| Variable | Maps |
|---|---|
| Daily precipitation (mm) | ensemble mean; anomaly; P(> P25, P50, P75, P90, P95, P99); P(≥ 1, 10, 25, 50, 100 mm); EFI; SOT |
| Temperature: daily mean, max, min (°C) | ensemble mean; anomaly; P(> P75, P90, P95); P(< P25, P10, P5); fixed thresholds (mean ≥ 30; max ≥ 35, 40; min ≤ 0, 5); EFI/SOT for max (upper tail) and min (lower tail) |
| 10 m wind speed, daily mean and max (m/s) | ensemble mean; anomaly; P(> P75, P90, P95); P(≥ 10, 15, 20 m/s); EFI/SOT of the daily mean |
| 10 m gusts, daily max (m/s) | ensemble mean; P(≥ 15, 20, 25 m/s) |
| UTCI, daily max and min (°C) | ensemble mean on the UTCI stress scale; P(max > 26, 32, 38, 46 °C); P(min < 0 °C) |

**B. Atmospheric instability and moisture**

| Variable | Maps |
|---|---|
| CAPE, daily max (J/kg) | ensemble mean; P(≥ 500, 1000, 2000, 3000); P(> P75, P90, P95) |
| TCWV (kg/m²) | ensemble mean; anomaly; P(> P90, P95) |
| CIN | **not available**: ECMWF open data does not include CIN |

**C. Synoptic circulation**

| Variable | Maps |
|---|---|
| Wind at 10 m, 850, 500 and 200 hPa | ensemble-mean streamlines with wind-speed shading |
| Geopotential height at 850, 500 and 200 hPa | ensemble mean; anomaly |
| Mean sea level pressure | ensemble mean; anomaly |

**Combined maps**: precipitation + MSLP; TCWV + 850 hPa streamlines; 500 hPa height anomaly + 500 hPa height;
200 hPa wind speed + streamlines.

The upper level is set with `UPPER_LEVEL` in `config.py` (200 or 300 hPa). Thresholds and percentiles are also
set in `config.py`.

Not yet included: the Extreme Weather Index (after the DWD example), planned for a later stage.

## Climatology

Anomalies, percentile probabilities and EFI/SOT need a climatology. The real 0.4° climatology will be added to
[climatology/](climatology/README.md), which describes the file format. Until then,
`make_synthetic_climatology.py` generates a **synthetic placeholder** in `climatology_synthetic/` (not committed):
analytic fields with plausible magnitudes for the calendar day. Every map made from it carries a red
"SYNTHETIC CLIMATOLOGY" stamp. It only shows that the products work; it is not data. A real file in
`climatology/` takes precedence for its variable. The climatology is regridded from 0.4° to the 0.1° forecast
grid.

## How the download works

`config.py` defines nine variable groups, and each runs as its own GitHub Actions job:
`precip`, `temp`, `wind10`, `utci`, `instab`, `msl`, `pl850`, `pl500`, `plupper`.

`download.py --group G` reads the open-data `.index` files and fetches only the wanted fields with HTTP range
requests, in parallel threads. Each field is cropped to the domain as soon as it is decoded. The daily statistics
are built while the steps stream in, so no global GRIB file and no 6-hourly data is kept. The result is
`data/<date>/<G>.zarr` with dims `(number=51, day=15, latitude=301, longitude=601)`.

- **Mirror:** Google Cloud (`storage.googleapis.com/ecmwf-open-data`) by default, then data.ecmwf.int and Azure
  as fallbacks. Set `SOURCES` to change the order.
- **Steps:** the fields are 3-hourly to 144 h and 6-hourly after that. The max/min temperature and gust fields
  change name with the interval (`mx2t3` → `mx2t6`, `10fg3` → `10fg`). The downloader picks whichever name the
  step has.
- **Daily values:**
  - Instantaneous fields: mean (and max) of the 06, 12, 18 and 24 UTC values.
  - Max/min temperature, gusts and CAPE: max/min over all 3- or 6-hourly windows of the day.
  - Precipitation: the accumulation over the day.
- **UTCI** (`utci.py`, with ECMWF's `thermofeel`) is approximate. Open data has no direct radiation, so it is
  split off the global radiation (Erbs model). The radiation is a 6-hour mean, and the daily max/min come from
  only 4 values a day.

`plot_group.py` makes the maps of a group. `plot_combined.py` makes the combined maps from the ensemble means the
group jobs pass on. `build_site.py` writes the Pages gallery.

## Running locally

```
pip install -r requirements.txt
python make_synthetic_climatology.py --date 2026-12-28
python download.py --group precip --date 2026-12-28                          # full: 51 members, 15 days
python download.py --group precip --date 2026-12-28 --max-step 48 --members 0-4   # quick test
python plot_group.py --group precip --date 2026-12-28
python plot_combined.py && python build_site.py
```

Open data keeps only the last few days, so older dates cannot be downloaded.

## Setup on GitHub

1. Settings → Pages → Build and deployment → Source: **GitHub Actions**.
2. Run the workflow once by hand (Actions → Daily medium-range maps → Run workflow), optionally for a single
   group, such as `precip`.
