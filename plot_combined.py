#!/usr/bin/env python3
"""
Combined synoptic maps from the ensemble-mean files that plot_group.py writes
(<ENSMEAN_DIR>/<var>.nc), for the groups whose job succeeded:

    precipitation (shading)        + mean sea level pressure (contours)
    TCWV (shading)                 + 850 hPa streamlines
    500 hPa height anomaly (shading) + 500 hPa height (contours)
    upper-level wind speed (shading) + upper-level streamlines

Usage:
    python plot_combined.py [--ensmean ensmean] [--out plots]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import climatology
import config
import plotting
from plot_group import STYLE

GROUP = "combined"


def load(ens_dir, var):
    path = Path(ens_dir) / f"{var}.nc"
    if not path.exists():
        return None
    with xr.open_dataset(path) as ds:
        return ds[var].load()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ensmean", default=config.ENSMEAN_DIR)
    p.add_argument("--out", default=config.PLOTS_DIR)
    args = p.parse_args()
    out = Path(args.out)
    up = config.UPPER_LEVEL
    f = {v: load(args.ensmean, v) for v in ["tp_daily", "msl_mean", "tcwv_mean", "u850_mean", "v850_mean",
                                            "gh500_mean", f"u{up}_mean", f"v{up}_mean", f"ws{up}_mean"]}
    some = next((v for v in f.values() if v is not None), None)
    if some is None:
        raise SystemExit("no ensemble-mean files found")
    init = pd.Timestamp(some["time"].values)
    manifest, missing = [], []

    def save(name, title, da, inputs, **kw):
        if any(f[i] is None for i in inputs):
            missing.append({"name": name, "title": title, "missing": [i for i in inputs if f[i] is None]})
            print(f"  skipped {name}: missing {[i for i in inputs if f[i] is None]}")
            return
        plotting.daily_panels(da(), title, out / GROUP / f"{name}.png", init, **kw)
        manifest.append({"file": f"{GROUP}/{name}.png", "section": "combined", "title": title, "group": GROUP,
                         "synthetic": bool(kw.get("synthetic", False))})
        print(f"  {out / GROUP / name}.png")

    _, levels, cmap, units, extend = STYLE["tp_daily"]
    save("precip_mslp", "Daily precipitation (shading) and mean sea level pressure (contours, hPa): ensemble mean",
         lambda: f["tp_daily"], ["tp_daily", "msl_mean"], levels=levels, cmap=cmap, units=units, extend=extend,
         contour=f["msl_mean"], contour_levels=list(range(996, 1033, 2)), contour_color="0.15",
         note="Angola Low, Mozambique Channel Trough, St Helena and Mascarene Highs.")

    _, levels, cmap, units, extend = STYLE["tcwv_mean"]
    save("tcwv_wind850", "Total column water vapour (shading) and 850 hPa streamlines: ensemble mean",
         lambda: f["tcwv_mean"], ["tcwv_mean", "u850_mean", "v850_mean"], levels=levels, cmap=cmap, units=units,
         extend=extend, streams=(f["u850_mean"], f["v850_mean"]), stream_color="0.1",
         note="Moisture availability and transport.")

    gh = f["gh500_mean"]
    if gh is not None:
        c = climatology.load("gh500_mean", gh)
        anom, synthetic = (gh - c[0], c[2]) if c is not None else (None, False)
        lo, hi = float(np.floor(gh.min() / 40) * 40), float(np.ceil(gh.max() / 40) * 40)
        if anom is not None:
            save("gh500_anomaly_height", "500 hPa geopotential height anomaly (shading) and height (contours, gpm): "
                 "ensemble mean", lambda: anom, ["gh500_mean"], levels=list(np.linspace(-120, 120, 13)),
                 cmap="RdBu_r", units="gpm", extend="both", contour=gh, contour_levels=list(np.arange(lo, hi + 40, 40)),
                 synthetic=synthetic, note="Troughs, ridges and cut-off lows.")
        else:
            missing.append({"name": "gh500_anomaly_height", "title": "500 hPa height anomaly", "missing": ["climatology"]})

    save(f"wind{up}_jet", f"{up} hPa wind speed (shading) and streamlines: ensemble mean",
         lambda: f[f"ws{up}_mean"], [f"u{up}_mean", f"v{up}_mean", f"ws{up}_mean"],
         levels=[0, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80], cmap="YlGnBu", units="m/s", extend="max",
         streams=(f[f"u{up}_mean"], f[f"v{up}_mean"]), note="Jet streams and upper-level circulation.")

    out.mkdir(parents=True, exist_ok=True)
    (out / f"manifest_{GROUP}.json").write_text(json.dumps(
        {"group": GROUP, "init": f"{init:%Y-%m-%d %H}", "plots": manifest, "missing": missing}, indent=1))
    print(f"{len(manifest)} combined plots, {len(missing)} skipped")


if __name__ == "__main__":
    main()
