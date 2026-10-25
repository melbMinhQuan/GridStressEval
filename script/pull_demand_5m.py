#!/usr/bin/env python3
"""Pull VIC1 demand at 5-minute steps for 2025 from Open Electricity (13 API credits).

    /v4/market/network/NEM   metrics = demand, demand_gross   interval = 5m (30 days per request)

Writes script/data/NEM_VIC1_demand_2025_5m.csv: interval_start (as served, network time UTC+10), demand_mw,
demand_gross_mw. The API key comes from OPENELECTRICITY_API_KEY or script/.env (see pull_curtailment.py).
Usage:  python script/pull_demand_5m.py
"""
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pull_curtailment import MAX_RANGE_DAYS, chunk_ranges, fetch, flatten, load_api_key  # noqa: E402

OUT = Path(__file__).resolve().parent / "data"
METRICS = ["demand", "demand_gross"]
START, END = datetime(2025, 1, 1), datetime(2026, 1, 1)


def main():
    key = load_api_key(None)
    raw = OUT / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    rows = {}
    with requests.Session() as session:
        for a, b in chunk_ranges(START, END, MAX_RANGE_DAYS["5m"]):
            payload = fetch(session, key, "NEM", METRICS, "5m", a, b, "VIC1")
            (raw / f"NEM_VIC1_demand_5m_{a:%Y%m%d}_{b:%Y%m%d}.json").write_text(json.dumps(payload))
            chunk, _ = flatten(payload)
            for (ts, _region), values in chunk.items():
                rows.setdefault(ts, {}).update(values)
            print(f"{a:%Y-%m-%d} - {b:%Y-%m-%d}: {len(chunk)} intervals, {len(rows)} so far", flush=True)
            time.sleep(1)
    path = OUT / "NEM_VIC1_demand_2025_5m.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["interval_start", "demand_mw", "demand_gross_mw"])
        for ts in sorted(rows):
            w.writerow([ts, rows[ts].get("demand", ""), rows[ts].get("demand_gross", "")])
    print(f"wrote {path}: {len(rows)} rows")


if __name__ == "__main__":
    main()
