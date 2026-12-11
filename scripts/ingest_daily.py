#!/usr/bin/env python
"""Convert mirrored NGL `.tenv3` files into compact per-station `.npz` files.

Only files with a completed manifest row are read: status "ok", a 64-character
SHA-256, a URL under /gps_timeseries/IGS20/tenv3/IGS20/, a local file whose
size equals the manifest byte count and whose SHA-256 equals the manifest
value. If a URL has several "ok" rows, the last one counts. The manifest is
read once at the start (complete lines only); its size, SHA-256 and row count
as read then go into the run log. Each source file is read once: the same
bytes are hashed and parsed. All outputs are written to a temporary file
named with the process id and then atomically replaced.

Output (default D:\\Faultline\\derived\\daily_v1\\):
  <STA>.npz        arrays mjd, east, north, up (m, relative to first epoch),
                   sigmas, correlations, antenna height, bad_sigma flag
                   + JSON metadata
  index.csv        one row per converted station (rewritten each run)
  ingest_log.json  summary of the last run (counts, problems, versions)

Resumable: a station is skipped when its index row has the same source
SHA-256 and parser version and the `.npz` exists. Uses 4 processes.

Examples
  py scripts/ingest_daily.py
  py scripts/ingest_daily.py --stations docs/sample_stations.txt
"""
import argparse
import csv
import hashlib
import io
import json
import os
import sys
import time
from datetime import datetime, timezone
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from faultline import DEFAULT_DERIVED_ROOT, DEFAULT_RAW_ROOT  # noqa: E402
from faultline.io_ngl import PARSER_VERSION, mjd_to_date, parse_tenv3, safe_file_name, save_station  # noqa: E402

URL_MARK = "/gps_timeseries/IGS20/tenv3/IGS20/"
INDEX_FIELDS = ["station", "lat", "lon", "height", "first_date", "last_date", "n_days",
                "n_malformed", "n_duplicate", "n_duplicate_differ", "n_bad_sigma",
                "source_sha256", "source_last_modified",
                "parser_version"]


def read_manifest_snapshot(manifest_path):
    """Read the manifest bytes once. Returns (text, info).

    Only complete lines are used: bytes after the last newline (a row the
    downloader may be writing right now) are ignored. `info` holds the size
    and SHA-256 of the bytes read and of the part used.
    """
    with open(manifest_path, "rb") as f:
        data = f.read()
    used = data[:data.rfind(b"\n") + 1]
    info = dict(path=manifest_path, bytes_read=len(data), sha256_read=hashlib.sha256(data).hexdigest(),
                bytes_used=len(used), sha256_used=hashlib.sha256(used).hexdigest())
    return used.decode("utf-8"), info


def completed_manifest_rows(manifest_text):
    """Return ({station: row} for tenv3 files with a completed manifest row, n rows read)."""
    rows = {}
    n = 0
    for row in csv.DictReader(io.StringIO(manifest_text, newline="")):
        n += 1
        url = row.get("url") or ""
        if URL_MARK not in url or not url.endswith(".tenv3"):
            continue
        if row.get("status") != "ok" or len(row.get("sha256") or "") != 64:
            continue
        try:
            int(row["bytes"])
        except (TypeError, ValueError):
            continue
        sta = url.rsplit("/", 1)[-1][:-len(".tenv3")]
        row["local_path"] = os.path.normpath(row["local_path"])
        rows[sta] = row  # last ok row wins
    return rows, n


def read_station_list(path):
    with open(path, encoding="utf-8") as f:
        return {l.split()[0] for l in f if l.strip() and not l.startswith("#")}


def read_index(path):
    if not os.path.exists(path):
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {r["station"]: r for r in csv.DictReader(f)}


def convert(job):
    """Worker: verify, parse and write one station. Returns (status, info)."""
    sta, row, out_dir = job
    src = row["local_path"]
    try:
        if not os.path.exists(src):
            return "missing_file", {"station": sta}
        with open(src, "rb") as f:
            data = f.read()  # hash and parse the same bytes
        if len(data) != int(row["bytes"]):
            return "size_mismatch", {"station": sta}
        sha = hashlib.sha256(data).hexdigest()
        if sha != row["sha256"]:
            return "sha_mismatch", {"station": sta}
        s = parse_tenv3(data.decode("ascii", errors="replace").splitlines(), station=sta)
        if len(s) == 0:
            return "empty", {"station": sta, "n_malformed": s.n_malformed}
        save_station(os.path.join(out_dir, safe_file_name(sta + ".npz")), s, sha, src)
        info = dict(station=sta, lat="%.8f" % s.lat, lon="%.8f" % s.lon, height="%.4f" % s.height,
                    first_date=mjd_to_date(s.mjd[0]).isoformat(),
                    last_date=mjd_to_date(s.mjd[-1]).isoformat(), n_days=len(s),
                    n_malformed=s.n_malformed, n_duplicate=s.n_duplicate,
                    n_duplicate_differ=s.n_duplicate_differ, n_bad_sigma=int(s.bad_sigma.sum()),
                    source_sha256=sha,
                    source_last_modified=row.get("last_modified", ""), parser_version=PARSER_VERSION)
        return "converted", info
    except Exception as exc:  # report, keep going
        return "error", {"station": sta, "error": repr(exc)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-root", default=DEFAULT_RAW_ROOT)
    ap.add_argument("--out", default=os.path.join(DEFAULT_DERIVED_ROOT, "daily_v1"))
    ap.add_argument("--stations", default=None, help="optional file with station IDs (first column)")
    ap.add_argument("--processes", type=int, default=4)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    index_path = os.path.join(a.out, "index.csv")
    manifest_path = os.path.join(a.raw_root, "manifest.csv")
    t0 = time.time()
    run_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest_text, manifest_info = read_manifest_snapshot(manifest_path)
    rows, manifest_info["rows_read"] = completed_manifest_rows(manifest_text)
    manifest_info["completed_tenv3_rows"] = len(rows)
    del manifest_text
    wanted = read_station_list(a.stations) if a.stations else None
    if wanted is not None:
        missing = sorted(wanted - set(rows))
        rows = {k: v for k, v in rows.items() if k in wanted}
    else:
        missing = []
    index = read_index(index_path)

    jobs, skipped = [], 0
    for sta, row in sorted(rows.items()):
        old = index.get(sta)
        if (old and old["source_sha256"] == row["sha256"] and old["parser_version"] == PARSER_VERSION
                and os.path.exists(os.path.join(a.out, safe_file_name(sta + ".npz")))):
            skipped += 1
            continue
        jobs.append((sta, row, a.out))

    counts = {"skipped_up_to_date": skipped}
    problems = []
    if jobs:
        with Pool(processes=max(1, a.processes)) as pool:
            for status, info in pool.imap_unordered(convert, jobs, chunksize=4):
                counts[status] = counts.get(status, 0) + 1
                if status == "converted":
                    index[info["station"]] = info
                else:
                    problems.append(dict(status=status, **info))

    if jobs:  # rewrite the index only when something changed
        tmp = "%s.%d.tmp" % (index_path, os.getpid())
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
            w.writeheader()
            for sta in sorted(index):
                w.writerow({k: index[sta].get(k, "") for k in INDEX_FIELDS})
        os.replace(tmp, index_path)
        log = dict(run_utc=run_utc, parser_version=PARSER_VERSION, manifest_at_start=manifest_info,
                   station_filter=a.stations, counts=counts,
                   stations_in_filter_without_manifest_row=missing,
                   problems=problems, index_rows=len(index), seconds=round(time.time() - t0, 1))
        log_path = os.path.join(a.out, "ingest_log.json")
        tmp = "%s.%d.tmp" % (log_path, os.getpid())
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(log, f, indent=1)
        os.replace(tmp, log_path)
    print("ingest:", ", ".join("%s=%d" % kv for kv in sorted(counts.items())),
          "| index rows:", len(index), "| not in manifest:", len(missing),
          "| %.1f s" % (time.time() - t0))
    for p in problems[:20]:
        print("  problem:", p, file=sys.stderr)


if __name__ == "__main__":
    main()
