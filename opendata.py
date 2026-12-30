"""
Read ECMWF open-data fields at 0.1 degrees straight from the server, cropped to the domain.

The server keeps one GRIB2 file per run, stream, step and level type, with a JSON
.index file next to it that lists every field (param, level, member) and its byte range.
Instead of downloading whole global files (the 50-member file of one parameter and
step is about 70 MB), only the wanted fields are fetched with HTTP range requests,
adjacent fields in one request. Each field is decoded with ecCodes and cropped as soon
as it arrives, so only the domain is kept in memory.

The crop follows grib_crop_index of ECMWF-S2S4AFRICA/download_medium_range.py:
longitudes wrapped to -180..180, both axes ascending.
"""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import eccodes
import numpy as np
import requests

import config

_session_local = threading.local()


def _session():
    s = getattr(_session_local, "session", None)
    if s is None:
        s = requests.Session()
        s.headers["User-Agent"] = "ecmwf-sa-med-range"
        _session_local.session = s
    return s


def retry(fn, what, attempts=4, delay=15):
    """The open-data server times out now and then."""
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as e:
            if attempt == attempts:
                raise
            print(f"  {what} failed ({type(e).__name__}: {e}), retry {attempt}/{attempts - 1} in {delay}s",
                  flush=True)
            time.sleep(delay * attempt)


def file_url(base, init, stream, step, levtype):
    """URL without extension of the file of one step: <base>/<date>/<HH>z/ifs/0p1/<stream>/..."""
    kind = {"oper": "fc", "enfo": "ef"}[stream]
    lt = "pl" if levtype == "pl" else "sfc"
    return (f"{base}/{init:%Y%m%d}/{init:%H}z/{config.MODEL}/{config.RESOLUTION}/{stream}/"
            f"{init:%Y%m%d%H}0000-{step}h-{stream}-{kind}-{lt}")


class Source:
    """Picks the first mirror whose index for the run answers, then sticks to it."""

    def __init__(self, init, order=None):
        self.init = init
        self.order = order or config.SOURCE_ORDER
        self.base = None

    def resolve(self):
        if self.base:
            return self.base
        errors = []
        for name in self.order:
            base = config.SOURCES[name]
            url = file_url(base, self.init, "enfo", config.MAX_STEP, "sfc") + ".index"
            try:
                r = _session().head(url, timeout=60)
                if r.status_code == 200:
                    print(f"Using mirror {name}: {base}", flush=True)
                    self.base = base
                    return base
                errors.append(f"{name}: HTTP {r.status_code}")
            except requests.RequestException as e:
                errors.append(f"{name}: {type(e).__name__}")
        raise RuntimeError(f"run {self.init:%Y-%m-%d %H} UTC not found on any mirror ({'; '.join(errors)})")


def read_index(url):
    def get():
        r = _session().get(url + ".index", timeout=(30, 120))
        r.raise_for_status()
        return [json.loads(line) for line in r.text.splitlines() if line.strip()]
    return retry(get, f"index {url.rsplit('/', 1)[-1]}")


def select(records, params, levtype, level=None, numbers=None):
    """Records of the first param in `params` present in this index (names change with the step)."""
    by_param = {}
    for rec in records:
        if levtype == "pl":
            if rec.get("levtype") != "pl" or int(rec.get("levelist", -1)) != level:
                continue
        elif rec.get("levtype") != "sfc":
            continue
        by_param.setdefault(rec["param"], []).append(rec)
    for p in params:
        if p in by_param:
            recs = by_param[p]
            if numbers is not None:
                recs = [r for r in recs if int(r.get("number", 0)) in numbers]
            return p, recs
    return None, []


class Cropper:
    """Rows and columns that cut the domain out of a global regular lat/lon field."""

    def __init__(self, handle):
        if eccodes.codes_get(handle, "gridType") != "regular_ll":
            raise RuntimeError("expected a regular lat/lon grid")
        if eccodes.codes_get(handle, "iScansNegatively") or eccodes.codes_get(handle, "jPointsAreConsecutive"):
            raise RuntimeError("unexpected GRIB scanning mode")
        ni, nj = eccodes.codes_get(handle, "Ni"), eccodes.codes_get(handle, "Nj")
        lat0 = eccodes.codes_get(handle, "latitudeOfFirstGridPointInDegrees")
        lon0 = eccodes.codes_get(handle, "longitudeOfFirstGridPointInDegrees")
        dlat = eccodes.codes_get(handle, "jDirectionIncrementInDegrees")
        dlon = eccodes.codes_get(handle, "iDirectionIncrementInDegrees")
        if not eccodes.codes_get(handle, "jScansPositively"):
            dlat = -dlat
        lats = np.round(lat0 + dlat * np.arange(nj), 6)
        lons = np.round(((lon0 + dlon * np.arange(ni) + 180.0) % 360.0) - 180.0, 6)
        rows = np.flatnonzero((lats >= config.SOUTH - 1e-6) & (lats <= config.NORTH + 1e-6))
        cols = np.flatnonzero((lons >= config.WEST - 1e-6) & (lons <= config.EAST + 1e-6))
        self.rows, self.cols = rows[np.argsort(lats[rows])], cols[np.argsort(lons[cols])]
        if self.rows.size == 0 or self.cols.size == 0:
            raise RuntimeError("domain selects no grid cells")
        self.shape = (nj, ni)
        self.lat, self.lon = lats[self.rows], lons[self.cols]
        self.key = (ni, nj, lat0, lon0, dlat, dlon)

    def crop(self, handle):
        return eccodes.codes_get_values(handle).reshape(self.shape)[np.ix_(self.rows, self.cols)]


_cropper = None
# ecCodes parses its definition files the first time it meets a GRIB template, and that
# parser is not thread-safe ("fatal flex scanner internal error" with parallel threads).
# Handle creation and key reads go through this lock; unpacking the values, the
# expensive part, runs in parallel.
_eccodes_lock = threading.Lock()


def _decode(message, expect):
    """(number, cropped float32 field) of one GRIB message, checking it is what the index said."""
    global _cropper
    with _eccodes_lock:
        h = eccodes.codes_new_from_message(message)
    try:
        with _eccodes_lock:
            if _cropper is None:
                _cropper = Cropper(h)
            elif Cropper(h).key != _cropper.key:
                raise RuntimeError("field is on a different grid from the first one")
            number = int(eccodes.codes_get(h, "number")) if expect["stream"] == "enfo" else 0
            step = int(eccodes.codes_get(h, "endStep"))
        if step != expect["step"]:
            raise RuntimeError(f"field has step {step}, expected {expect['step']}")
        field = _cropper.crop(h).astype("float32")
    finally:
        with _eccodes_lock:
            eccodes.codes_release(h)
    return number, field


def _coalesce(records, max_bytes=16_000_000):
    """Group records into runs of adjacent byte ranges, each run one range request.

    Runs are capped at max_bytes so that the 50 members of a field (about 70 MB, stored
    next to each other) are spread over several parallel requests.
    """
    records = sorted(records, key=lambda r: r["_offset"])
    runs, run = [], []
    for rec in records:
        if run and (rec["_offset"] != run[-1]["_offset"] + run[-1]["_length"]
                    or rec["_offset"] + rec["_length"] - run[0]["_offset"] > max_bytes):
            runs.append(run)
            run = []
        run.append(rec)
    if run:
        runs.append(run)
    return runs


def _fetch_run(url, run, expect):
    start = run[0]["_offset"]
    end = run[-1]["_offset"] + run[-1]["_length"] - 1

    def get():
        r = _session().get(url + ".grib2", headers={"Range": f"bytes={start}-{end}"}, timeout=(30, 120))
        r.raise_for_status()
        if len(r.content) != end - start + 1:
            raise RuntimeError(f"got {len(r.content)} bytes, expected {end - start + 1}")
        return r.content

    blob = retry(get, f"fields {url.rsplit('/', 1)[-1]} [{start}-{end}]")
    out = {}
    for rec in run:
        a = rec["_offset"] - start
        number, field = _decode(blob[a:a + rec["_length"]], expect)
        out[number] = field
    return out


class Fetcher:
    """Fetch one input at one step for all wanted members, in parallel threads."""

    def __init__(self, init, numbers, threads=None):
        self.init = init
        self.numbers = sorted(numbers)
        self.source = Source(init)
        self.pool = ThreadPoolExecutor(max_workers=threads or config.DOWNLOAD_THREADS)
        # The .index files are slow to serve (10-20 s each), so they are fetched ahead
        # in their own pool, never queued behind the field downloads.
        self.index_pool = ThreadPoolExecutor(max_workers=4)
        self._index_futures = {}
        self._index_lock = threading.Lock()
        self.bytes = 0

    def _streams(self):
        return (["oper"] if 0 in self.numbers else []) + (["enfo"] if any(n > 0 for n in self.numbers) else [])

    def _index_future(self, stream, step, levtype):
        key = (stream, step, "pl" if levtype == "pl" else "sfc")
        with self._index_lock:
            if key not in self._index_futures:
                url = file_url(self.source.resolve(), self.init, stream, step, levtype)
                self._index_futures[key] = self.index_pool.submit(lambda: (url, read_index(url)))
            return self._index_futures[key]

    def prefetch_indexes(self, steps_levtypes):
        """Start fetching the indexes of all (step, levtype) pairs, in the order given."""
        for step, levtype in steps_levtypes:
            for stream in self._streams():
                self._index_future(stream, step, levtype)

    def _index(self, stream, step, levtype):
        return self._index_future(stream, step, levtype).result()

    def release_index(self, step):
        """Drop the indexes of a finished step (a 6300-line pl index is a few MB in memory)."""
        with self._index_lock:
            for key in [k for k in self._index_futures if k[1] == step]:
                del self._index_futures[key]

    def submit_step(self, spec, step):
        """Futures that give {number: field} for this input and step (oper and enfo parts)."""
        futures = []
        parts = []
        if 0 in self.numbers:
            parts.append(("oper", [0]))
        pf = [n for n in self.numbers if n > 0]
        if pf:
            parts.append(("enfo", pf))
        for stream, numbers in parts:
            url, recs = self._index(stream, step, spec["levtype"])
            want = None if stream == "oper" else set(numbers)
            param, chosen = select(recs, spec["params"], spec["levtype"], spec.get("level"), want)
            if stream == "oper":
                chosen = [r for r in chosen if r.get("type") == "fc"][:1]
            if len(chosen) != len(numbers):
                raise RuntimeError(f"{stream} step {step}h: {spec['params']} gives {len(chosen)} fields, "
                                   f"expected {len(numbers)}")
            self.bytes += sum(r["_length"] for r in chosen)
            expect = {"stream": stream, "step": step}
            for run in _coalesce(chosen):
                futures.append(self.pool.submit(_fetch_run, url, run, expect))
        return futures

    def grid(self):
        if _cropper is None:
            raise RuntimeError("no field decoded yet")
        return _cropper.lat, _cropper.lon

    def close(self):
        self.index_pool.shutdown(wait=False, cancel_futures=True)
        self.pool.shutdown(wait=True, cancel_futures=True)


def gather(futures, numbers):
    """Stack {number: field} results from submit_step into a (member, lat, lon) array."""
    fields = {}
    for f in futures:
        fields.update(f.result())
    if sorted(fields) != sorted(numbers):
        raise RuntimeError(f"members {sorted(fields)} returned, expected {sorted(numbers)}")
    return np.stack([fields[n] for n in sorted(numbers)])
