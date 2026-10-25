#!/usr/bin/env python3
"""Pull a year of rooftop solar for one NEM region from AEMO's public MMSDM archive (no API key needed).

    table:  ROOFTOP_PV_ACTUAL, TYPE = MEASUREMENT, half-hourly MW, NEM time (UTC+10, no daylight saving)
    source: https://nemweb.com.au/Data_Archive/Wholesale_Electricity/MMSDM/  (one zip per month)

AEMO labels each half-hour by its END (INTERVAL_DATETIME is "time ending"): the value at 12:30 is the mean
for 12:00-12:30. With --align end (the default) each value fills the six 5-minute steps it covers.
Open Electricity's 5-minute rooftop series (script/pull_rooftop_5m.py) puts the value labelled 12:30 on
12:30-13:00 instead, 30 minutes late; --align start reproduces that series exactly, and with it the numbers
of doc/power_saver_intervals_report.tex. Check: the mean 2025 VIC1 profile is centred on 12:20 AEST (solar
noon at 145 E) with --align end, and on 12:50 with --align start.

Writes script/data/AEMO_{REGION}_rooftop_{YEAR}_5m.csv (with --align start: ..._5m_start.csv), columns
interval_start, solar_rooftop_mw, the format of NEM_VIC1_rooftop_2025_5m.csv. Monthly zips are kept in
script/data/raw_aemo/ and reused. A blank half-hour is the mean of its neighbours.

Usage:  python script/pull_rooftop_aemo.py [--region VIC1] [--year 2025] [--align end|start]
"""
from __future__ import annotations

import argparse
import csv
import io
import urllib.request
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

OUT = Path(__file__).resolve().parent / "data"
ARCHIVE = "https://nemweb.com.au/Data_Archive/Wholesale_Electricity/MMSDM/{y}/MMSDM_{y}_{m:02d}/MMSDM_Historical_Data_SQLLoader/DATA/"
NAMES = ("PUBLIC_ARCHIVE%23ROOFTOP_PV_ACTUAL%23FILE01%23{y}{m:02d}010000.zip",   # 2024 onwards
         "PUBLIC_DVD_ROOFTOP_PV_ACTUAL_{y}{m:02d}010000.zip")                     # older months
HALF = timedelta(minutes=30)
STEP = timedelta(minutes=5)


def month_zip(year: int, month: int, raw: Path) -> bytes:
    """The month's ROOFTOP_PV_ACTUAL zip, downloaded once into raw/."""
    path = raw / f"ROOFTOP_PV_ACTUAL_{year}{month:02d}.zip"
    if not path.exists():
        for name in NAMES:
            url = ARCHIVE.format(y=year, m=month) + name.format(y=year, m=month)
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "GridStressEval"}),
                                            timeout=180) as resp:
                    path.write_bytes(resp.read())
                break
            except OSError:
                continue
        else:
            raise RuntimeError(f"no ROOFTOP_PV_ACTUAL archive for {year}-{month:02d} under {ARCHIVE.format(y=year, m=month)}")
        print(f"{year}-{month:02d}: downloaded {path.stat().st_size:,} bytes", flush=True)
    return path.read_bytes()


def half_hours(region: str, year: int, raw: Path) -> dict[datetime, float]:
    """{interval end: MW} of the MEASUREMENT estimate; blank values are left out."""
    values = {}
    for month in range(1, 13):
        with zipfile.ZipFile(io.BytesIO(month_zip(year, month, raw))) as z:
            text = z.read(z.namelist()[0]).decode("utf-8", "replace")
        cols = None
        for row in csv.reader(io.StringIO(text)):
            if row and row[0] == "I":
                cols = {c: i + 4 for i, c in enumerate(row[4:])}
            elif (row and row[0] == "D" and row[cols["REGIONID"]] == region
                  and row[cols["TYPE"]] == "MEASUREMENT" and row[cols["POWER"]].strip()):
                end = datetime.strptime(row[cols["INTERVAL_DATETIME"]], "%Y/%m/%d %H:%M:%S")
                values[end] = float(row[cols["POWER"]])
    return values


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--region", default="VIC1")
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--align", choices=("end", "start"), default="end",
                    help="end: AEMO's time-ending labels (physical); start: Open Electricity's placement")
    args = ap.parse_args()
    raw = OUT / "raw_aemo"
    raw.mkdir(parents=True, exist_ok=True)
    values = half_hours(args.region, args.year, raw)

    def value(end):
        if end in values:
            return values[end]
        before, after = values.get(end - HALF), values.get(end + HALF)          # blank: mean of neighbours
        return 0.0 if before is None and after is None else ((before or 0.0) + (after or 0.0)) / 2

    suffix = "" if args.align == "end" else "_start"
    path = OUT / f"AEMO_{args.region}_rooftop_{args.year}_5m{suffix}.csv"
    first, stop = datetime(args.year, 1, 1), datetime(args.year + 1, 1, 1)
    filled = 0
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["interval_start", "solar_rooftop_mw"])
        t = first
        while t < stop:
            floor = t.replace(minute=t.minute // 30 * 30)
            end = floor + HALF if args.align == "end" else floor                 # the half-hour this step shows
            filled += end not in values and first < end <= stop
            w.writerow([t.strftime("%Y-%m-%dT%H:%M:%S+10:00"), f"{value(end):.3f}"])
            t += STEP
    print(f"wrote {path}: {(stop - first) // STEP:,} rows, {len(values):,} half-hours, "
          f"{filled // 6} blank half-hour(s) filled")


if __name__ == "__main__":
    main()
