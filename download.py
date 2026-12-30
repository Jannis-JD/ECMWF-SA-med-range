#!/usr/bin/env python3
"""
Download one variable group of the ECMWF 0.1 degree medium-range forecast for Southern
Africa and write its daily fields as a Zarr store:

    <OUTPUT_DIR>/<date>/<group>.zarr      dims (number, day, latitude, longitude)

Member 0 is the deterministic forecast (oper/fc), members 1-50 the perturbed ensemble
members (enfo/pf), as in ECMWF-S2S4AFRICA/download_medium_range.py. The groups, their
open-data parameters and the steps they are read at are defined in config.GROUPS.

Day d (1..15) covers the forecast steps (24(d-1), 24d] of the 00 UTC run, in UTC:
  * instantaneous fields: mean (and max) of the 06, 12, 18 and 24 UTC values
  * max/min temperature and gusts: max/min of the 3-hourly (to 144 h) or 6-hourly windows
  * precipitation: accumulation over the day, mm
  * UTCI: max/min of the 4 six-hourly values (see utci.py)

Usage:
    python download.py --group precip                       # model date = DATE_STR or yesterday
    python download.py --group temp --date 2026-12-28
    python download.py --group precip --max-step 48 --members 0-4   # quick test
"""

import argparse
import math
import os
import shutil
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import xarray as xr

import config
import opendata

LOOKAHEAD = int(os.environ.get("LOOKAHEAD_STEPS", "3"))

ATTRS = {
    "tp_daily": ("Daily precipitation", "mm/day"),
    "t2m_mean": ("Daily mean 2 m temperature", "degC"),
    "tmax": ("Daily maximum 2 m temperature", "degC"),
    "tmin": ("Daily minimum 2 m temperature", "degC"),
    "u10_mean": ("Daily mean 10 m u wind", "m/s"),
    "v10_mean": ("Daily mean 10 m v wind", "m/s"),
    "ws10_mean": ("Daily mean 10 m wind speed", "m/s"),
    "ws10_max": ("Daily maximum 10 m wind speed (of the 6-hourly values)", "m/s"),
    "gust_max": ("Daily maximum 10 m wind gust", "m/s"),
    "utci_max": ("Daily maximum UTCI (of the 6-hourly values)", "degC"),
    "utci_min": ("Daily minimum UTCI (of the 6-hourly values)", "degC"),
    "cape_max": ("Daily maximum most-unstable CAPE", "J/kg"),
    "tcwv_mean": ("Daily mean total column water vapour", "kg/m2"),
    "msl_mean": ("Daily mean sea level pressure", "hPa"),
}
for _lev in sorted({850, 500, config.UPPER_LEVEL}):
    ATTRS[f"u{_lev}_mean"] = (f"Daily mean {_lev} hPa u wind", "m/s")
    ATTRS[f"v{_lev}_mean"] = (f"Daily mean {_lev} hPa v wind", "m/s")
    ATTRS[f"ws{_lev}_mean"] = (f"Daily mean {_lev} hPa wind speed", "m/s")
    ATTRS[f"gh{_lev}_mean"] = (f"Daily mean {_lev} hPa geopotential height", "gpm")


def parse_date(text):
    for fmt in ("%Y-%m-%d", "%Y%m%d"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            pass
    raise ValueError(f"date must be YYYY-MM-DD or YYYYMMDD, got {text!r}")


def parse_members(text):
    out = set()
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    bad = [n for n in out if not 0 <= n < config.N_MEMBERS]
    if bad:
        raise ValueError(f"members must be 0..{config.N_MEMBERS - 1}, got {bad}")
    return sorted(out)


def day_of(step):
    """0-based day index of the window ending at `step` hours."""
    return math.ceil(step / 24) - 1


# ============================================================
# DAILY AGGREGATION
# ============================================================

class Daily:
    """Running daily mean / max / min per output, shape (member, day, lat, lon)."""

    def __init__(self, n_members, n_days):
        self.n_members, self.n_days = n_members, n_days
        self.arrays, self.counts, self.how = {}, {}, {}

    def add(self, name, how, day, values):
        if name not in self.arrays:
            fill = {"mean": 0.0, "max": -np.inf, "min": np.inf, "sum": 0.0}[how]
            self.arrays[name] = np.full((self.n_members, self.n_days) + values.shape[1:], fill, "float32")
            self.counts[name] = np.zeros(self.n_days, int)
            self.how[name] = how
        a = self.arrays[name][:, day]
        if how in ("mean", "sum"):
            a += values
        elif how == "max":
            np.maximum(a, values, out=a)
        else:
            np.minimum(a, values, out=a)
        self.counts[name][day] += 1

    def finish(self, expected):
        out = {}
        for name, a in self.arrays.items():
            counts = self.counts[name]
            if (counts != expected[name]).any():
                raise RuntimeError(f"{name}: {counts.tolist()} values per day, expected {expected[name].tolist()}")
            if self.how[name] == "mean":
                a /= counts[None, :, None, None]
            out[name] = a
        return out


def expected_counts(group, n_days):
    """How many values each output gets per day, from the steps its inputs are read at."""
    spec = config.GROUPS[group]["inputs"]

    def per_day(steps):
        c = np.zeros(n_days, int)
        for s in steps:
            if s > 0 and day_of(s) < n_days:
                c[day_of(s)] += 1
        return c

    s6, s36, s24 = per_day(config.STEPS_6H), per_day(config.STEPS_3H_THEN_6H), per_day(config.STEPS_DAILY)
    by_input = {name: per_day(i["steps"]) for name, i in spec.items()}
    if group == "precip":
        return {"tp_daily": s24}
    if group == "temp":
        return {"t2m_mean": by_input["t2m"], "tmax": by_input["tmax"], "tmin": by_input["tmin"]}
    if group == "wind10":
        return {"u10_mean": s6, "v10_mean": s6, "ws10_mean": s6, "ws10_max": s6, "gust_max": by_input["gust"]}
    if group == "utci":
        return {"utci_max": s6, "utci_min": s6}
    if group == "instab":
        return {"cape_max": by_input["cape"], "tcwv_mean": by_input["tcwv"]}
    if group == "msl":
        return {"msl_mean": s6}
    lev = spec["u"]["level"]
    return {f"u{lev}_mean": s6, f"v{lev}_mean": s6, f"ws{lev}_mean": s6, f"gh{lev}_mean": s6}


def process_step(group, step, fields, state, daily, lat, lon, init):
    """Turn the fields of one step into daily statistics. fields: input name -> (member, lat, lon)."""
    d = day_of(step)
    if group == "precip":
        prev = state.get("tp", 0.0)
        daily.add("tp_daily", "sum", d, np.clip((fields["tp"] - prev) * 1000.0, 0, None))
        state["tp"] = fields["tp"]
    elif group == "temp":
        if "t2m" in fields:
            daily.add("t2m_mean", "mean", d, fields["t2m"] - 273.15)
        daily.add("tmax", "max", d, fields["tmax"] - 273.15)
        daily.add("tmin", "min", d, fields["tmin"] - 273.15)
    elif group == "wind10":
        if "u10" in fields:
            u, v = fields["u10"], fields["v10"]
            ws = np.hypot(u, v)
            daily.add("u10_mean", "mean", d, u)
            daily.add("v10_mean", "mean", d, v)
            daily.add("ws10_mean", "mean", d, ws)
            daily.add("ws10_max", "max", d, ws)
        daily.add("gust_max", "max", d, fields["gust"])
    elif group == "utci":
        import utci
        flux = {}
        for name in ("ssrd", "ssr", "strd", "str"):
            prev = state.get(name, 0.0)
            flux[name] = (fields[name] - prev) / (6 * 3600.0)
            state[name] = fields[name]
        start = init + timedelta(hours=step - 6)
        u = utci.utci_from_fields(fields["t2m"], fields["d2m"], np.hypot(fields["u10"], fields["v10"]),
                                  flux["ssrd"], flux["ssr"], flux["strd"], flux["str"], lat, lon,
                                  start, start + timedelta(hours=6))
        daily.add("utci_max", "max", d, u)
        daily.add("utci_min", "min", d, u)
    elif group == "instab":
        daily.add("cape_max", "max", d, fields["cape"])
        if "tcwv" in fields:
            daily.add("tcwv_mean", "mean", d, fields["tcwv"])
    elif group == "msl":
        daily.add("msl_mean", "mean", d, fields["msl"] / 100.0)
    else:
        lev = config.GROUPS[group]["inputs"]["u"]["level"]
        u, v = fields["u"], fields["v"]
        daily.add(f"u{lev}_mean", "mean", d, u)
        daily.add(f"v{lev}_mean", "mean", d, v)
        daily.add(f"ws{lev}_mean", "mean", d, np.hypot(u, v))
        daily.add(f"gh{lev}_mean", "mean", d, fields["gh"])


# ============================================================
# BUILD
# ============================================================

def build(group, init, numbers, max_step):
    spec = config.GROUPS[group]["inputs"]
    n_days = max_step // 24
    # Step 0 is never downloaded: accumulations are zero there (process_step starts
    # them from 0) and no daily statistic uses an instantaneous step-0 value.
    steps = sorted({s for i in spec.values() for s in i["steps"] if 0 < s <= max_step})
    plan = [(s, [n for n, i in spec.items() if s in i["steps"]]) for s in steps]

    fetcher = opendata.Fetcher(init, numbers)
    fetcher.prefetch_indexes([(s, spec[n]["levtype"]) for s, names in plan for n in names])
    daily = Daily(len(numbers), n_days)
    state = {}
    t0 = time.time()
    try:
        def submit(i):
            s, names = plan[i]
            return {n: fetcher.submit_step(spec[n], s) for n in names}

        # keep LOOKAHEAD steps in flight while the current one is processed
        queue = [submit(i) for i in range(min(LOOKAHEAD, len(plan)))]
        lat = lon = None
        for i, (step, names) in enumerate(plan):
            current = queue.pop(0)
            if i + LOOKAHEAD < len(plan):
                queue.append(submit(i + LOOKAHEAD))
            fields = {n: opendata.gather(f, numbers) for n, f in current.items()}
            if lat is None:
                lat, lon = fetcher.grid()
            process_step(group, step, fields, state, daily, lat, lon, init)
            fetcher.release_index(step)
            if step % 24 == 0:
                rate = fetcher.bytes / 1e6 / max(time.time() - t0, 1e-3)
                print(f"  {group}: step {step}h done, {fetcher.bytes / 1e9:.1f} GB "
                      f"({rate:.0f} MB/s), {time.time() - t0:.0f}s", flush=True)
    finally:
        fetcher.close()

    expected = expected_counts(group, n_days)
    arrays = daily.finish(expected)

    coords = {
        "number": np.asarray(numbers, dtype=int),
        "day": np.arange(1, n_days + 1),
        "latitude": lat.astype("float64"),
        "longitude": lon.astype("float64"),
        "time": np.datetime64(init, "ns"),
        "valid_date": ("day", np.array([np.datetime64((init + timedelta(days=k)).date(), "ns")
                                        for k in range(n_days)])),
    }
    data_vars = {}
    for name, a in arrays.items():
        long_name, units = ATTRS[name]
        data_vars[name] = (("number", "day", "latitude", "longitude"), a, {"long_name": long_name, "units": units})
    return xr.Dataset(data_vars, coords=coords, attrs={
        "history": f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M}Z built by download.py from ECMWF open data "
                   f"({config.MODEL} {config.RESOLUTION}; member 0 oper/fc, members 1-50 enfo/pf)",
        "group": group,
        "init": f"{init:%Y-%m-%dT%H:%M}Z",
        "day_definition": "day d covers forecast steps (24(d-1), 24d] hours, UTC",
    })


def mark_complete(path):
    (Path(path) / ".download_complete").write_text("")


def is_complete(path):
    return (Path(path) / ".download_complete").exists()


def ensure_store(group, init, numbers, max_step, out_dir):
    path = out_dir / f"{group}.zarr"
    if path.is_dir() and is_complete(path):
        print(f"{path} already complete, skipping")
        return path
    if path.exists():
        shutil.rmtree(path)
    print(f"Building {path} for init {init:%Y-%m-%d %H} UTC, members {numbers[0]}-{numbers[-1]}, "
          f"steps to {max_step}h", flush=True)
    ds = opendata.retry(lambda: build(group, init, numbers, max_step), f"build {group}", attempts=2, delay=60)
    print(f"  dims {dict(ds.sizes)} vars {list(ds.data_vars)}")
    encoding = {v: {"chunks": (ds.sizes["number"], 1, ds.sizes["latitude"], ds.sizes["longitude"])}
                for v in ds.data_vars}
    ds.to_zarr(str(path), mode="w", consolidated=True, encoding=encoding)
    mark_complete(path)
    return path


def default_date():
    if os.environ.get("DATE_STR"):
        return os.environ["DATE_STR"]
    return (datetime.now(timezone.utc) - timedelta(days=config.DATE_OFFSET_DAYS)).strftime("%Y-%m-%d")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", required=True, choices=list(config.GROUPS))
    p.add_argument("--date", default=default_date(), help="Model date, YYYY-MM-DD. Default: DATE_STR or yesterday (UTC)")
    p.add_argument("--time", type=int, default=config.RUN_HOUR, choices=[0, 12], help="Run hour UTC. Default: 0")
    p.add_argument("--max-step", type=int, default=config.MAX_STEP, help="Last step in hours, a multiple of 24 (testing)")
    p.add_argument("--members", default=f"0-{config.N_MEMBERS - 1}", help="Members, e.g. 0-50 or 0,1-4 (testing)")
    p.add_argument("--outdir", default=None, help="Output directory. Default: <OUTPUT_DIR>/<date>")
    args = p.parse_args()

    if args.max_step % 24 or not 24 <= args.max_step <= config.MAX_STEP:
        p.error(f"--max-step must be a multiple of 24 between 24 and {config.MAX_STEP}")
    init = parse_date(args.date) + timedelta(hours=args.time)
    out_dir = Path(args.outdir) if args.outdir else Path(config.DATA_DIR) / init.strftime("%Y-%m-%d")
    out_dir.mkdir(parents=True, exist_ok=True)

    failed = False
    try:
        path = ensure_store(args.group, init, parse_members(args.members), args.max_step, out_dir)
        print(f"Wrote {path}")
    except Exception as e:
        failed = True
        print(f"FAILED {args.group}: {type(e).__name__}: {e}")
        traceback.print_exc()

    # Skip interpreter teardown: ecCodes can abort on shutdown (see download_medium_range.py).
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1 if failed else 0)


if __name__ == "__main__":
    main()
