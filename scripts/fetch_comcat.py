#!/usr/bin/env python
"""Download the USGS ComCat earthquake catalogue (M >= 5.0) through the FDSN event service.

The time span [start, end) is split into calendar-year chunks. For each chunk
the event count is asked first; a chunk with more than 20,000 events (the
service limit) is halved until every piece fits. Each chunk's CSV must hold
exactly as many rows as the count endpoint reported; otherwise the chunk is
retried once and the script then stops with an error. Results are
concatenated, de-duplicated by event id, sorted by origin time and stored as
CSV with the service's own columns and field values. Responses are decoded as
UTF-8 explicitly and the CSV is written as UTF-8.

Output names carry the retrieval time, e.g.
  comcat_M5_19940101_20261211_retr20261211T185800Z.csv (+ .json sidecar),
and existing files are never overwritten, so every retrieval is kept. The
sidecar records every query URL, the per-chunk counts, the retrieval time
(UTC), the row count and the SHA-256 of the CSV file's bytes.

The end bound is exclusive: --end 2026-12-11 means origin times before
2026-12-11T00:00:00Z. All event types are kept (the `type` column says which).

This script only stores the catalogue; it does not touch station data.

Example
  py scripts/fetch_comcat.py --end 2026-12-11
"""
import argparse
import csv
import hashlib
import io
import json
import os
import time
from datetime import datetime, timezone

import requests

SERVICE = "https://earthquake.usgs.gov/fdsnws/event/1/"
LIMIT = 20000
PAUSE_S = 1.0
DEFAULT_OUT = r"D:\Faultline\raw\catalogs\comcat"

_session = requests.Session()
_session.headers["User-Agent"] = "python-requests (research download)"


class IncompleteChunk(RuntimeError):
    """A chunk's CSV did not hold as many rows as the count endpoint reported."""


def iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%S")


def get(method, params, retries=5):
    delay = 5.0
    last = None
    for _ in range(retries):
        try:
            r = _session.get(SERVICE + method, params=params, timeout=(20, 300))
            if r.status_code in (200, 204):  # 204: no events
                time.sleep(PAUSE_S)
                return r
            last = "HTTP %d: %s" % (r.status_code, r.content[:200])
        except requests.exceptions.SSLError:
            raise
        except requests.exceptions.RequestException as exc:
            last = repr(exc)
        time.sleep(delay)
        delay *= 2
    raise RuntimeError("giving up on %s %s: %s" % (method, params, last))


def chunks(start, end):
    t = start
    while t < end:
        nxt = min(datetime(t.year + 1, 1, 1, tzinfo=timezone.utc), end)
        yield t, nxt
        t = nxt


def count_events(base, log):
    rc = get("count", dict(base, format="text"))
    n = int(rc.content.decode("utf-8").strip()) if rc.status_code == 200 else 0
    log.append(dict(kind="count", url=rc.url, result=n))
    return n


def query_chunk(base, n, log):
    rq = get("query", dict(base, format="csv", orderby="time-asc", limit=LIMIT))
    text = rq.content.decode("utf-8") if rq.status_code == 200 else ""
    rows = [r for r in csv.reader(io.StringIO(text, newline="")) if r]
    got = max(len(rows) - 1, 0)
    log.append(dict(kind="query", url=rq.url, rows=got, count=n, starttime=base["starttime"],
                    endtime=base["endtime"], content_type=rq.headers.get("Content-Type", "")))
    if got != n:
        raise IncompleteChunk("%s .. %s: %d rows, count endpoint said %d"
                              % (base["starttime"], base["endtime"], got, n))
    return rows


def fetch_chunk(t0, t1, minmag, log):
    base = dict(starttime=iso(t0), endtime=iso(t1), minmagnitude=minmag)
    n = count_events(base, log)
    if n > LIMIT:
        mid = (t0 + (t1 - t0) / 2).replace(microsecond=0)
        return fetch_chunk(t0, mid, minmag, log) + fetch_chunk(mid, t1, minmag, log)
    if n == 0:
        return []
    try:
        return [query_chunk(base, n, log)]
    except IncompleteChunk as exc:  # catalogue may have changed between the calls: one retry
        log.append(dict(kind="retry", reason=str(exc)))
        n = count_events(base, log)
        return [query_chunk(base, n, log)] if n else []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="1994-01-01")
    ap.add_argument("--end", required=True, help="exclusive end date YYYY-MM-DD (UTC midnight)")
    ap.add_argument("--minmag", type=float, default=5.0)
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args()

    start = datetime.strptime(a.start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end = datetime.strptime(a.end, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    os.makedirs(a.out, exist_ok=True)
    now = datetime.now(timezone.utc)
    retrieved = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    stem = "comcat_M%g_%s_%s_retr%s" % (a.minmag, start.strftime("%Y%m%d"), end.strftime("%Y%m%d"),
                                        now.strftime("%Y%m%dT%H%M%SZ"))
    csv_path = os.path.join(a.out, stem + ".csv")
    json_path = os.path.join(a.out, stem + ".json")
    for p in (csv_path, json_path):
        if os.path.exists(p):
            raise SystemExit("refusing to overwrite %s" % p)

    log = []
    header, by_id = None, {}
    n_dup = 0
    for t0, t1 in chunks(start, end):
        for rows in fetch_chunk(t0, t1, a.minmag, log):
            if header is None:
                header = rows[0]
            elif rows[0] != header:
                raise RuntimeError("CSV header changed between chunks")
            i_id = header.index("id")
            for r in rows[1:]:
                if r[i_id] in by_id:
                    n_dup += 1
                by_id[r[i_id]] = r
        print("%s .. %s done, %d events so far" % (iso(t0), iso(t1), len(by_id)))

    i_t = header.index("time")
    events = sorted(by_id.values(), key=lambda r: r[i_t])
    # exclusive end: drop anything at or after the end instant (the service bound is inclusive)
    end_s = end.strftime("%Y-%m-%dT%H:%M:%S")
    events = [r for r in events if r[i_t][:19] < end_s]
    buf = io.StringIO(newline="")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(events)
    data = buf.getvalue().encode("utf-8")
    with open(csv_path, "xb") as f:  # "x": fail if the file exists
        f.write(data)
    sha = hashlib.sha256(data).hexdigest()
    years = {}
    for r in events:
        years[r[i_t][:4]] = years.get(r[i_t][:4], 0) + 1
    side = dict(service=SERVICE, start_inclusive=iso(start) + "Z", end_exclusive=iso(end) + "Z",
                minmagnitude=a.minmag, magnitude_note="service filters on the preferred magnitude",
                event_types="all (see column 'type')", encoding="utf-8 (responses decoded as utf-8)",
                retrieved_utc=retrieved,
                finished_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                rows=len(events), duplicates_removed=n_dup, events_per_year=years,
                csv=os.path.basename(csv_path), sha256=sha, queries=log)
    with open(json_path, "x", encoding="utf-8") as f:
        json.dump(side, f, indent=1)
    print("wrote %s (%d events), sha256 %s" % (csv_path, len(events), sha))


if __name__ == "__main__":
    main()
