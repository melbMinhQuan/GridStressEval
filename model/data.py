"""2025 VIC1 data: AEMO rooftop PV (python script/pull_rooftop_aemo.py) and AEMO operational demand through Open
Electricity (python script/pull_demand_5m.py), both at 5-minute steps, AEST."""
import csv
from datetime import datetime, timedelta
from functools import lru_cache

import numpy as np

from model import config

DEMAND_LAG = 1                                    # slots a demand value is labelled late (interval end)


@lru_cache(maxsize=None)
def pv():
    """(days, slots) VIC1 rooftop PV, MW, and the date of each day."""
    if not config.ROOFTOP_CSV.exists():
        raise SystemExit(f"{config.ROOFTOP_CSV} is missing: python script/pull_rooftop_aemo.py")
    with open(config.ROOFTOP_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    mw = np.array([float(r["solar_rooftop_mw"]) for r in rows]).reshape(-1, config.SLOTS)
    days = np.array([r["interval_start"][:10] for r in rows[:: config.SLOTS]])
    return mw, days


def operational_demand():
    """(days, slots) VIC1 operational demand, MW (AEMO's, through Open Electricity), each value on the 5 minutes it
    covers: Open Electricity labels a value by the end of its interval."""
    if not config.DEMAND_CSV.exists():
        raise SystemExit(f"{config.DEMAND_CSV} is missing: python script/pull_demand_5m.py "
                         "(needs OPENELECTRICITY_API_KEY)")
    with open(config.DEMAND_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    t = [datetime.fromisoformat(r["interval_start"][:19]) for r in rows]
    if t[0] != datetime(2025, 1, 1) or len(t) != 365 * config.SLOTS or any(
            b - a != timedelta(minutes=5) for a, b in zip(t, t[1:])):
        raise SystemExit(f"{config.DEMAND_CSV}: expected every 5 minutes of 2025")
    v = np.array([float(r["demand_mw"]) for r in rows])
    return np.append(v[DEMAND_LAG:], np.repeat(v[-1], DEMAND_LAG)).reshape(-1, config.SLOTS)   # 23:55 31 Dec repeats


def underlying_demand():
    """(days, slots) VIC1 underlying demand, MW: operational demand plus the rooftop PV that supplies consumption
    behind the meter. The half-hourly PV is interpolated through its half-hour midpoints: added as 30-minute steps
    to a 5-minute series it would leave a sawtooth."""
    mw = pv()[0]
    per = config.SLOTS // 48                                                    # slots per half-hour
    halves = mw[:, ::per].ravel()
    mid = np.arange(len(halves)) * per + (per - 1) / 2                          # slot index of each midpoint
    return operational_demand() + np.interp(np.arange(mw.size), mid, halves).reshape(mw.shape)


def base_load(condition=None):
    """Measured base load of one customer, 2013 smart-meter data (python script/base_load.py): probability of drawing
    each whole amp, index = A. condition: {window, evening}_{cold, mild, hot}; default config.BASE_CONDITION."""
    if not config.BASE_LOAD_FILE.exists():
        raise SystemExit(f"{config.BASE_LOAD_FILE} is missing: python script/base_load.py")
    return np.load(config.BASE_LOAD_FILE)[condition or config.BASE_CONDITION]
