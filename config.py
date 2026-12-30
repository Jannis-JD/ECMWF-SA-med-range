"""
Settings shared by the download, the climatology, the products and the plots.

What ECMWF open data offers at 0.1 degrees (checked with probe_opendata.py, December 2026):
  * oper/fc (deterministic, used as member 0) and enfo/pf (50 perturbed members; the
    control forecast is not in the 0.1 degree files), 00 UTC run to 360 h,
    3-hourly to 144 h, then 6-hourly.
  * Surface: tp, 2t, 2d, 10u, 10v, msl, tcwv, mucape, ssrd, ssr, strd, str, ...
    Window parameters change name with the output interval:
      max/min 2 m temperature: mx2t3/mn2t3 to 144 h, mx2t6/mn2t6 after that
      10 m gust:               10fg or 10fg3 to 144 h, 10fg after that
  * Pressure levels (u, v, gh, t, q, r, w, ...): 1000, 925, 850, 700, 600, 500, 400, 300,
    250, 200, 150, 100, 50, 10 hPa.
  * Not available: CIN and direct solar radiation (fdir).
"""

import os

# ---- Domain: Southern Africa ------------------------------------------------
NORTH, SOUTH, WEST, EAST = -5.0, -35.0, 0.0, 60.0
GRID_STEP = 0.1

# ---- Run ---------------------------------------------------------------------
RUN_HOUR = 0                  # only the 00 (and 12) UTC runs go out to 360 h
N_DAYS = 15                   # day d covers steps (24(d-1), 24d]
MAX_STEP = 24 * N_DAYS
# Model date = run date minus this many days. The 00 UTC run is complete on the
# open-data server by about 09 UTC, so a run at 01:15 UTC takes yesterday's.
DATE_OFFSET_DAYS = int(os.environ.get("DATE_OFFSET_DAYS", "1"))
RESOLUTION = "0p1"
MODEL = "ifs"

# Mirrors, tried in order. Every one serves the same files and .index files.
# Google Cloud is the default: it answers index requests in about 2 s, against 10-20 s
# from data.ecmwf.int. The AWS mirror is not used.
SOURCES = {
    "google": "https://storage.googleapis.com/ecmwf-open-data",
    "ecmwf": "https://data.ecmwf.int/forecasts",
    "azure": "https://ai4edataeuwest.blob.core.windows.net/ecmwf",
}
SOURCE_ORDER = os.environ.get("SOURCES", "google,ecmwf,azure").split(",")
DOWNLOAD_THREADS = int(os.environ.get("DOWNLOAD_THREADS", "8"))

# Members: 0 is the deterministic forecast (oper/fc), 1-50 the perturbed ones (enfo/pf).
N_MEMBERS = 51

# ---- Levels -------------------------------------------------------------------
# Upper-level circulation level: 200 or 300 hPa.
UPPER_LEVEL = int(os.environ.get("UPPER_LEVEL", "200"))

# ---- Steps ---------------------------------------------------------------------
STEPS_6H = list(range(6, MAX_STEP + 1, 6))
STEPS_3H_THEN_6H = list(range(3, 145, 3)) + list(range(150, MAX_STEP + 1, 6))
STEPS_DAILY = list(range(24, MAX_STEP + 1, 24))

# ---- Groups (one GitHub Actions job each) ----------------------------------------
# Each input names the open-data params it may appear as (first match wins per step),
# the level type and level, and the steps it is read at.
def _pl(level):
    return {
        "inputs": {
            "u": {"params": ["u"], "levtype": "pl", "level": level, "steps": STEPS_6H},
            "v": {"params": ["v"], "levtype": "pl", "level": level, "steps": STEPS_6H},
            "gh": {"params": ["gh"], "levtype": "pl", "level": level, "steps": STEPS_6H},
        },
        "outputs": [f"u{level}_mean", f"v{level}_mean", f"ws{level}_mean", f"gh{level}_mean"],
    }


GROUPS = {
    "precip": {
        "inputs": {"tp": {"params": ["tp"], "levtype": "sfc", "steps": STEPS_DAILY}},
        "outputs": ["tp_daily"],
    },
    "temp": {
        "inputs": {
            "t2m": {"params": ["2t"], "levtype": "sfc", "steps": STEPS_6H},
            "tmax": {"params": ["mx2t3", "mx2t6"], "levtype": "sfc", "steps": STEPS_3H_THEN_6H},
            "tmin": {"params": ["mn2t3", "mn2t6"], "levtype": "sfc", "steps": STEPS_3H_THEN_6H},
        },
        "outputs": ["t2m_mean", "tmax", "tmin"],
    },
    "wind10": {
        "inputs": {
            "u10": {"params": ["10u"], "levtype": "sfc", "steps": STEPS_6H},
            "v10": {"params": ["10v"], "levtype": "sfc", "steps": STEPS_6H},
            "gust": {"params": ["10fg3", "10fg", "10fg6"], "levtype": "sfc", "steps": STEPS_3H_THEN_6H},
        },
        "outputs": ["u10_mean", "v10_mean", "ws10_mean", "ws10_max", "gust_max"],
    },
    "utci": {
        "inputs": {
            name: {"params": [p], "levtype": "sfc", "steps": STEPS_6H}
            for name, p in [("t2m", "2t"), ("d2m", "2d"), ("u10", "10u"), ("v10", "10v"),
                            ("ssrd", "ssrd"), ("ssr", "ssr"), ("strd", "strd"), ("str", "str")]
        },
        "outputs": ["utci_max", "utci_min"],
    },
    "instab": {
        "inputs": {
            "cape": {"params": ["mucape"], "levtype": "sfc", "steps": STEPS_3H_THEN_6H},
            "tcwv": {"params": ["tcwv"], "levtype": "sfc", "steps": STEPS_6H},
        },
        "outputs": ["cape_max", "tcwv_mean"],
    },
    "msl": {
        "inputs": {"msl": {"params": ["msl"], "levtype": "sfc", "steps": STEPS_6H}},
        "outputs": ["msl_mean"],
    },
    "pl850": _pl(850),
    "pl500": _pl(500),
    "plupper": _pl(UPPER_LEVEL),
}
# Accumulated inputs (tp in m, radiation in J m-2) are differenced between the steps they
# are read at; at step 0 they are zero, so step 0 is never downloaded.

# ---- Products --------------------------------------------------------------------
PERCENTILES_UPPER = [25, 50, 75, 90, 95, 99]          # precipitation
PERCENTILES_ABOVE = [75, 90, 95]
PERCENTILES_BELOW = [25, 10, 5]

THRESHOLDS = {
    "tp_daily": [1, 10, 25, 50, 100],                 # mm/day, P(>=)
    "tmax": [35, 40],                                 # degC, P(>=)
    "t2m_mean": [30],
    "tmin_below": [0, 5],                             # degC, P(<=)
    "ws10_mean": [10, 15, 20],                        # m/s
    "ws10_max": [10, 15, 20],
    "gust_max": [15, 20, 25],                         # m/s (54, 72, 90 km/h)
    "utci_max": [26, 32, 38, 46],                     # UTCI heat stress classes, degC
    "utci_min_below": [0],                            # slight cold stress or worse
    "cape_max": [500, 1000, 2000, 3000],              # J/kg
}

# ---- Paths -------------------------------------------------------------------------
DATA_DIR = os.environ.get("OUTPUT_DIR", "data")
CLIMATOLOGY_DIR = os.environ.get("CLIMATOLOGY_DIR", "climatology")                 # real files, committed
SYNTHETIC_CLIMATOLOGY_DIR = os.environ.get("SYNTHETIC_CLIMATOLOGY_DIR", "climatology_synthetic")  # placeholder
PLOTS_DIR = os.environ.get("PLOTS_DIR", "plots")
ENSMEAN_DIR = os.environ.get("ENSMEAN_DIR", "ensmean")
