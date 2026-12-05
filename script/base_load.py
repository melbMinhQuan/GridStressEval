"""Measured base load: histograms of one customer's current, by time window and day type, from the 2013 half-hourly
smart-meter file (~/Downloads/data_only.csv; columns: customer, MATLAB day number, 48 half-hourly kWh readings).

Day types from Melbourne's daily maximum temperature (Open-Meteo archive): cold <= 14 C, hot >= 30 C, mild in between.
Customers: a full year of readings (>= 360 non-zero days), no solar export, at most 50 kWh per day on average.
Current: kWh per half hour x 2 / 0.24 kV, rounded to whole amps.

Run from the repo root:  python script/base_load.py   (writes script/data/base_load_2013.npz; about 3 minutes)
"""
import json
import sys
import urllib.request
from datetime import date
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as pc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import config  # noqa: E402

CSV = Path.home() / "Downloads" / "data_only.csv"
TEMPERATURE = config.ROOT / "script" / "data" / "melbourne_temperature_2013.json"
DAY0 = 735235                                       # MATLAB day number of 1 Jan 2013
TO_AMPS = 2 / 0.24                                  # kWh per half hour -> A at 240 V
COLD, HOT = 14, 30                                  # daily maximum temperature, C; mild in between
WINDOWS = {"window": (22, 28), "evening": (34, 40)}  # half-hour columns: 11:00-14:00, 17:00-20:00
DAY_TYPES = ("cold", "mild", "hot")
MAX_AMPS = 150
FULL_YEAR, MAX_KWH_DAY = 360, 50
HALF_HOURS = [f"h{i:02d}" for i in range(48)]
NAMES = ["customer", "day"] + HALF_HOURS
M = 86_525                                          # customer IDs 0..86,524


def temperatures():
    """Melbourne daily maximum temperature for 2013 (fetched once, then read from script/data)."""
    if not TEMPERATURE.exists():
        url = ("https://archive-api.open-meteo.com/v1/archive?latitude=-37.81&longitude=144.96"
               "&start_date=2013-01-01&end_date=2013-12-31&daily=temperature_2m_max&timezone=Australia%2FMelbourne")
        TEMPERATURE.write_bytes(urllib.request.urlopen(url, timeout=60).read())
    return np.array(json.loads(TEMPERATURE.read_text())["daily"]["temperature_2m_max"])


def day_types(tmax):
    """Day index 0..364 -> 'cold', 'mild' or 'hot'."""
    t = np.full(len(tmax), "mild", dtype=object)
    t[tmax <= COLD] = "cold"
    t[tmax >= HOT] = "hot"
    return t


def batches():
    reader = pc.open_csv(CSV, read_options=pc.ReadOptions(column_names=NAMES, block_size=64 << 20),
                         convert_options=pc.ConvertOptions(column_types={"customer": pa.int64(), "day": pa.int64(),
                                                                         **{h: pa.float64() for h in HALF_HOURS}}))
    for b in reader:
        yield b.column(0).to_numpy(), b.column(1).to_numpy(), np.column_stack(
            [b.column(i).to_numpy() for i in range(2, 50)])


def choose_customers():
    """Pass 1: full year, no solar, household size."""
    days, energy, solar = np.zeros(M), np.zeros(M), np.zeros(M, bool)
    for c, _, V in batches():
        np.logical_or.at(solar, c, (V < 0).any(axis=1))
        keep = V.sum(axis=1) != 0
        np.add.at(days, c[keep], 1)
        np.add.at(energy, c[keep], V[keep].sum(axis=1))
    kwh_day = energy / np.maximum(days, 1)
    ok = (days >= FULL_YEAR) & ~solar & (kwh_day <= MAX_KWH_DAY)
    print(f"pass 1: {ok.sum():,} customers kept (full year {(days >= FULL_YEAR).sum():,}, solar {solar.sum():,}, "
          f"over {MAX_KWH_DAY} kWh/day {((days >= FULL_YEAR) & ~solar & (kwh_day > MAX_KWH_DAY)).sum():,})")
    return ok


def build(ok, types):
    """Pass 2: histogram of one customer's current per (window, day type); mean current per day."""
    hist = {(w, t): np.zeros(MAX_AMPS + 1) for w in WINDOWS for t in DAY_TYPES}
    day_sum, day_n = np.zeros(365), np.zeros(365)
    for c, d, V in batches():
        keep = ok[c] & (V.sum(axis=1) != 0)
        d, V = d[keep] - DAY0, V[keep]
        np.add.at(day_sum, d, V.mean(axis=1) * TO_AMPS)
        np.add.at(day_n, d, 1)
        for t in DAY_TYPES:
            rows = types[d] == t
            for w, (a, b) in WINDOWS.items():
                amps = np.clip(np.rint(V[rows, a:b] * TO_AMPS), 0, MAX_AMPS).astype(int).ravel()
                hist[(w, t)] += np.bincount(amps, minlength=MAX_AMPS + 1)
    return {k: h / h.sum() for k, h in hist.items()}, day_sum / day_n, hist


if __name__ == "__main__":
    tmax = temperatures()
    types = day_types(tmax)
    print("day types:", {t: int((types == t).sum()) for t in DAY_TYPES})
    ok = choose_customers()
    pmf, daily_mean, counts = build(ok, types)
    out = config.BASE_LOAD_FILE
    np.savez_compressed(out, **{f"{w}_{t}": p for (w, t), p in pmf.items()},
                        daily_mean_amps=daily_mean, tmax=tmax, day_type=types.astype(str), customers=ok.sum())
    print(f"saved {out}")
    amps = np.arange(MAX_AMPS + 1)
    for (w, t), p in pmf.items():
        cdf = np.cumsum(p)
        q = lambda x: int(amps[np.searchsorted(cdf, x)])
        print(f"  {w:8s} {t:5s}: {int(counts[(w, t)].sum()):>11,} readings | mean {amps @ p:5.2f} A | "
              f"median {q(.5)} A, 90% {q(.9)} A, 99% {q(.99)} A")
