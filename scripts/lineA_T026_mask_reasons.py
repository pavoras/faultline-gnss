"""Which mask removes the coverage of T026? Approximate recount on a sample of centre sites.

Usage: py scripts/lineA_T026_mask_reasons.py [number of centres, default 900]

Made after the scan to explain the masked share, not part of the registered test. It rebuilds the
masks of `faultline.catalogue` for randomly drawn centre sites and all three separations and counts
centre-years by reason. It reads data before 2019 only (`lock.load_station_prelock`); the registered
total (`masked_exposure.csv`) runs to the end of 2025. Offsets are neither computed nor read.
Output: experiments/T026/mask_reasons.csv
"""
import csv
import datetime as dt
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from faultline import catalogue as cat
from faultline import io_ngl, lock

TILES = ROOT / "experiments/T021_global/tiles.json"
RAW = Path("D:/Faultline/raw")              # the same lists as in the scan (docs/slow_slip_sources.md)
COMCAT = RAW / "catalogs/comcat/comcat_M5_19940101_20261212_retr20261212T011518Z.csv"
LISTS = {"cascadia": "T018", "hawaii": "T018", "swjapan": "T018", "guerrero_oaxaca": "T020", "boso": "T020",
         "hikurangi": "T021"}
VOLCANOES = RAW / "gvp/Smithsonian_VOTW_Holocene_Volcanoes.csv"
ERUPTIONS = RAW / "gvp/Smithsonian_VOTW_Holocene_Eruptions.csv"
STEP = 5                                    # days between epochs, as in the scan
ENDS = ["2015-01-01", "2018-07-01"]         # count epochs before these dates
REASONS = ["earthquake M5+ near the date", "time after an earthquake M6.5+", "listed slow slip or eruption",
           "date not covered by the regional list", "start or end of a record"]


def mjd(text):
    return io_ngl.date_to_mjd(dt.date.fromisoformat(text))


def rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def station_days(name):
    record, meta = lock.load_station_prelock(name)
    return name, (meta["lat"], meta["lon"]), np.unique(record["mjd"]).astype(np.int64)


def listed_events():
    known, eruptions = [], []
    for region, folder in LISTS.items():
        for r in rows(RAW / "catalogues" / folder / (region + ".csv")):
            start = mjd(r["start"])
            if (start >= lock.LOCK_MJD or r["source"].startswith("WEAK")
                    or (region == "hikurangi" and r["start"] > "2010-12-31")):
                continue
            known.append((region, start, min(lock.LOCK_MJD - 1, mjd(r["end"])),
                          float(r["lat"]), float(r["lon"]), float(r["patch_km"] or 0)))
    place = {r["Volcano_Number"].strip(): (float(r["Latitude"]), float(r["Longitude"]))
             for r in rows(VOLCANOES)}
    for r in rows(ERUPTIONS):
        number, year = r["Volcano_Number"].strip(), int(float(r["StartDateYear"] or 0))
        if number in place and 0 < year < 2019:
            month, day = (int(float(r["StartDate" + k] or 0)) or 1 for k in ("Month", "Day"))
            eruptions.append((io_ngl.date_to_mjd(dt.date(year, month, day)), *place[number]))
    return known, [e for e in eruptions if e[0] < lock.LOCK_MJD]


def main(centres):
    names = sorted(f[:-4] for f in os.listdir(lock.DEFAULT_DAILY_DIR) if f.endswith(".npz"))
    with ProcessPoolExecutor(4) as pool:
        records = [x for x in pool.map(station_days, names, chunksize=200) if len(x[2])]
    days = {n: q for n, _, q in records}
    tiles = json.loads(TILES.read_bytes())["tiles"]
    net = cat.sites({n: (*p, int(q[0]), int(q[-1])) for n, p, q in records}, tiles)
    geometry = cat.Geometry(net)
    grid = np.arange(min(s.start for s in net) // STEP * STEP, lock.LOCK_MJD, STEP)
    quakes = [e for e in cat.lb.events_from_rows(lock.read_catalogue_prelock(COMCAT))
              if e.mag >= cat.C["quake"]]
    known, eruptions = listed_events()
    metadata = cat.Metadata(geometry, quakes, known=known, eruptions=eruptions)
    years = [round(365.25 * k / STEP) for k in range(-5, 6) if k]

    @lru_cache(None)
    def site(j, separation):
        """Mask bits and availability of one site at every epoch."""
        bits = np.zeros(len(grid), np.uint8)
        for b, flag in enumerate(metadata.flags(j, grid, separation)):
            bits |= np.asarray(flag, np.uint8) << b
        present = np.zeros(len(grid), bool)
        half = separation // 2
        for name in net[j].names:
            count = lambda a, b: np.searchsorted(days[name], grid + b) - np.searchsorted(days[name], grid + a)
            present |= (count(-half - 30, -half) >= 15) & (count(half, half + 30) >= 15)
        others = np.zeros(len(grid), int)
        for k in years:
            shifted = np.roll(present, -k)
            shifted[len(grid) - k:] = shifted[len(grid) - k:] & (k < 0)
            if k < 0:
                shifted[:-k] = False
            others += shifted
        present &= others >= 3
        return bits, present & (present.sum() >= 150)

    total = {end: Counter() for end in ENDS}
    for j in np.random.default_rng(1).choice(len(net), centres, replace=False).tolist():
        for separation in cat.C["durations"]:
            for members, index, _ in geometry.neighbourhoods(j, grid, separation):
                parts = [site(k, separation) for k in members]
                present = np.stack([p[1][index] for p in parts])
                usable = present[0] & (present[1:].sum(0) >= cat.C["needed"])
                bits = np.bitwise_or.reduce(np.stack([p[0][index] for p in parts]), axis=0)
                for end in ENDS:
                    values, n = np.unique(bits[usable & (grid[index] < mjd(end))], return_counts=True)
                    total[end].update(dict(zip(values.tolist(), n.tolist())))

    with open(ROOT / "experiments/T026/mask_reasons.csv", "w", encoding="utf-8", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["epochs_before", "centres", "reason", "centre_years", "share_of_masked", "share_as_only_reason"])
        for end, c in total.items():
            years_per_epoch = STEP / 365.25
            n = sum(c.values())
            masked = n - c[0]
            out.writerow([end, centres, "all coverage", round(n * years_per_epoch), "", ""])
            out.writerow([end, centres, "masked", round(masked * years_per_epoch), 1, ""])
            for b, reason in enumerate(REASONS):
                k = sum(v for bits, v in c.items() if bits >> b & 1)
                out.writerow([end, centres, reason, round(k * years_per_epoch), round(k / masked, 3),
                              round(c[1 << b] / masked, 3)])
            k = sum(v for bits, v in c.items() if bits & 3)
            only = sum(v for bits, v in c.items() if bits and not bits & ~3)
            out.writerow([end, centres, "either earthquake mask", round(k * years_per_epoch), round(k / masked, 3),
                          round(only / masked, 3)])


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 900)
