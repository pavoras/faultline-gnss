#!/usr/bin/env python
"""Polite, resumable downloader for Nevada Geodetic Laboratory (NGL) GNSS products.

Examples
  py scripts/fetch_ngl.py --product meta
  py scripts/fetch_ngl.py --product tenv3 --stations stations_sample.txt
  py scripts/fetch_ngl.py --product tenv3 --stations all          # ~24k files, ~15 GB: be sure!
  py scripts/fetch_ngl.py --product loadpred --stations docs/loadpred_sample_stations.txt \
        --components ntal,ntol,hydl --versions cm,cf               # loading predictions, per station

Behaviour
  * at most 2 parallel connections (hard cap), a pause after every request
  * retries with exponential backoff; partial files are resumed with HTTP Range
  * a file is skipped when the local size equals the server's Content-Length
    (HEAD request) and a manifest row exists for it
  * normal TLS certificate verification is always on; a certificate error is
    recorded in the manifest as status "tls_error" and the file is NOT fetched
  * every downloaded file gets one manifest row (appended, never rewritten):
    url, local_path, bytes, last_modified, etag, sha256, fetched_utc, status
    -> manifest + the rows' Last-Modified values define "the data version"
"""
import argparse
import csv
import hashlib
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import requests

BASE = "https://geodesy.unr.edu"
DEFAULT_ROOT = r"D:\Faultline\raw\ngl"
MAX_WORKERS = 2          # hard cap, courtesy to the server
PAUSE_S = 0.3            # pause after every request, per worker
RETRIES = 5

# product -> (URL template with {sta}, relative dir under root)
STATION_PRODUCTS = {
    "tenv3": ("/gps_timeseries/IGS20/tenv3/IGS20/{sta}.tenv3", "IGS20/tenv3"),  # final daily ENU, IGS20
    "tenv": ("/gps_timeseries/IGS20/tenv/{sta}.tenv", "IGS20/tenv"),
    "txyz2": ("/gps_timeseries/IGS20/txyz/{sta}.txyz2", "IGS20/txyz2"),
    "qa": ("/gps_timeseries/IGS20/qa/{sta}.qa.gz", "IGS20/qa"),
    "loadpred_tenv3": ("/gps_timeseries/tenv3_loadpredictions/{sta}.tenv3", "tenv3_loadpredictions"),
}

# NGL loading predictions: one plain-text file per station and component,
# /gps_timeseries/loadpredictions/<component>.<version>/<sta in lower case>
LOADPRED_COMPONENTS = ["ntal", "ntol", "hydl", "slel", "mascon", "lake", "cdec"]
LOADPRED_VERSIONS = ["cm", "cf"]
LOADPRED_URL = "/gps_timeseries/loadpredictions/{sub}/{sta}"
LOADPRED_CMCF = "cmcf"   # per-station CM-to-CF translation (geocentre motion), no version suffix


def loadpred_jobs(stations, components, versions):
    """(url path, relative dir) per station, component and version. Station IDs are
    lower-cased (the server's file names are lower case). 'cmcf' is a component
    without version."""
    jobs = []
    for comp in components:
        if comp == LOADPRED_CMCF:
            subs = [(LOADPRED_CMCF, "loadpred/" + LOADPRED_CMCF)]
        elif comp in LOADPRED_COMPONENTS:
            subs = []
            for v in versions:
                if v not in LOADPRED_VERSIONS:
                    raise ValueError("unknown version %r" % v)
                subs.append(("%s.%s" % (comp, v), "loadpred/%s_%s" % (comp, v)))
        else:
            raise ValueError("unknown component %r" % comp)
        for sub, rel in subs:
            for s in stations:
                jobs.append((LOADPRED_URL.format(sub=sub, sta=s.lower()), rel))
    return jobs


# global metadata files: (URL path, relative dir under root)
META_FILES = [
    ("/NGLStationPages/DataHoldings.txt", "meta"),
    ("/NGLStationPages/DataHoldingsRapid24hr.txt", "meta"),
    ("/NGLStationPages/DataHoldingsRapid5min.txt", "meta"),
    ("/NGLStationPages/steps.txt", "meta"),
    ("/NGLStationPages/steps_readme.txt", "meta"),
    ("/NGLStationPages/decyr.txt", "meta"),
    ("/gps_timeseries/IGS20/llh/llh.out", "meta"),
    ("/gps_timeseries/IGS20/midas/midas.IGS.txt", "meta"),
    ("/gps_timeseries/IGS20/midas/midas.IGS.vel", "meta"),
    ("/gps_timeseries/Plates/sta_frames.txt", "meta"),
    ("/gps/ngl.acn.IGS20.txt", "meta"),
    ("/gps_timeseries/readmes/README_tenv3.txt", "readmes"),
    ("/gps_timeseries/readmes/README_tenv.txt", "readmes"),
    ("/gps_timeseries/readmes/README_kenv.txt", "readmes"),
    ("/gps_timeseries/readmes/README_txyz2.txt", "readmes"),
    ("/gps_timeseries/readmes/README_trop2.txt", "readmes"),
    ("/gps_timeseries/readmes/README_loadpred.txt", "readmes"),
    ("/gps_timeseries/readmes/README_tenv3load.txt", "readmes"),
    ("/gps_timeseries/readmes/QA.pdf", "readmes"),
    ("/velocities/midas.readme.txt", "readmes"),
]

MANIFEST_FIELDS = ["url", "local_path", "bytes", "last_modified", "etag", "sha256", "fetched_utc", "status"]
_lock = threading.Lock()
_session = requests.Session()
_session.headers["User-Agent"] = "python-requests (research download, polite)"
_session.headers["Accept-Encoding"] = "identity"  # sizes must match Content-Length, no transparent gzip


_WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL"} | {"COM%d" % i for i in range(10)} | {"LPT%d" % i for i in range(10)}


def safe_file_name(name):
    """Local file name for a remote file name: Windows device names (any case, any
    extension) get a leading underscore. Keep in sync with faultline.io_ngl.safe_file_name
    (a unit test checks that both agree)."""
    if name.split(".")[0].upper() in _WINDOWS_RESERVED:
        return "_" + name
    return name


def now_utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path):
    done = {}
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["status"] == "ok":
                    done[row["url"]] = row
    return done


def append_manifest(path, row):
    with _lock:
        new = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)


def request_with_retry(method, url, **kw):
    delay = 2.0
    last = None
    for attempt in range(RETRIES):
        try:
            r = _session.request(method, url, timeout=(15, 120), **kw)
            if r.status_code in (429, 500, 502, 503, 504):
                last = "HTTP %d" % r.status_code
                ra = r.headers.get("Retry-After")
                time.sleep(float(ra) if ra and ra.isdigit() else delay)
            else:
                return r
        except requests.exceptions.SSLError:
            raise  # never retry around certificate problems
        except requests.exceptions.RequestException as e:
            last = repr(e)
            time.sleep(delay)
        delay *= 2
    raise RuntimeError("giving up on %s: %s" % (url, last))


def fetch_one(url_path, rel_dir, root, manifest_path, done):
    url = BASE + url_path
    local_dir = os.path.join(root, rel_dir)
    os.makedirs(local_dir, exist_ok=True)
    local = os.path.join(local_dir, safe_file_name(url_path.rsplit("/", 1)[-1]))
    part = local + ".part"
    try:
        head = request_with_retry("HEAD", url, allow_redirects=True)
        time.sleep(PAUSE_S)
        if head.status_code == 404:
            append_manifest(manifest_path, dict(url=url, local_path=local, bytes=0, last_modified="", etag="",
                                                sha256="", fetched_utc=now_utc(), status="http_404"))
            return "404"
        head.raise_for_status()
        size = int(head.headers.get("Content-Length", -1))
        lm = head.headers.get("Last-Modified", "")
        if os.path.exists(local) and size >= 0 and os.path.getsize(local) == size:
            if url in done and done[url]["last_modified"] == lm:
                return "skip"
            if url not in done:  # complete file but no manifest row: register it
                append_manifest(manifest_path, dict(url=url, local_path=local, bytes=size, last_modified=lm,
                                                    etag=head.headers.get("ETag", ""), sha256=sha256_of(local),
                                                    fetched_utc=now_utc(), status="ok"))
                return "registered"
            # same size but different Last-Modified: content may have changed -> refetch
        start = os.path.getsize(part) if os.path.exists(part) else 0
        if start and size >= 0 and start >= size:
            start = 0
        hdr = {"Range": "bytes=%d-" % start} if start else {}
        r = request_with_retry("GET", url, headers=hdr, stream=True)
        if r.status_code == 200 and start:
            start = 0  # server ignored Range
        r.raise_for_status()
        with open(part, "ab" if start else "wb") as f:
            for chunk in r.iter_content(1 << 16):
                f.write(chunk)
        got = os.path.getsize(part)
        if size >= 0 and got != size:
            return "incomplete(%d/%d)" % (got, size)  # leave .part for resume on next run
        os.replace(part, local)
        append_manifest(manifest_path, dict(url=url, local_path=local, bytes=got,
                                            last_modified=r.headers.get("Last-Modified", lm),
                                            etag=r.headers.get("ETag", ""), sha256=sha256_of(local),
                                            fetched_utc=now_utc(), status="ok"))
        time.sleep(PAUSE_S)
        return "downloaded"
    except requests.exceptions.SSLError as e:
        append_manifest(manifest_path, dict(url=url, local_path=local, bytes=0, last_modified="", etag="",
                                            sha256="", fetched_utc=now_utc(), status="tls_error"))
        return "tls_error: %s" % e
    except Exception as e:  # keep going, report at the end
        try:
            append_manifest(manifest_path, dict(url=url, local_path=local, bytes=0, last_modified="", etag="",
                                                sha256="", fetched_utc=now_utc(), status="error"))
        except Exception:
            pass
        return "error: %r" % e


def read_stations(arg, root):
    if arg.lower() == "all":
        path = os.path.join(root, "meta", "DataHoldings.txt")
        if not os.path.exists(path):
            sys.exit("DataHoldings.txt missing: run --product meta first")
        stas = []
        with open(path, encoding="utf-8", errors="replace") as f:
            next(f)  # header
            for line in f:
                p = line.split()
                if p:
                    stas.append(p[0])
        return stas
    with open(arg, encoding="utf-8") as f:
        return [l.split()[0] for l in f if l.strip() and not l.startswith("#")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--product", required=True, choices=["meta", "loadpred"] + sorted(STATION_PRODUCTS))
    ap.add_argument("--components", default=",".join(LOADPRED_COMPONENTS),
                    help="loadpred only: comma list from %s, cmcf (default: all but cmcf)" % ",".join(LOADPRED_COMPONENTS))
    ap.add_argument("--versions", default="cm", help="loadpred only: comma list of cm, cf (default cm)")
    ap.add_argument("--stations", default=None, help='text file with one station ID per line, or "all"')
    ap.add_argument("--root", default=DEFAULT_ROOT, help="output root (default %(default)s)")
    ap.add_argument("--workers", type=int, default=2, help="parallel connections, capped at 2")
    a = ap.parse_args()
    workers = max(1, min(a.workers, MAX_WORKERS))
    os.makedirs(a.root, exist_ok=True)
    manifest_path = os.path.join(a.root, "manifest.csv")
    done = load_manifest(manifest_path)

    if a.product == "meta":
        jobs = [(p, d) for p, d in META_FILES]
    elif a.product == "loadpred":
        if not a.stations:
            sys.exit("--stations is required for product loadpred")
        try:
            jobs = loadpred_jobs(read_stations(a.stations, a.root), a.components.split(","), a.versions.split(","))
        except ValueError as e:
            sys.exit(str(e))
    else:
        if not a.stations:
            sys.exit("--stations is required for product %s" % a.product)
        tmpl, rel = STATION_PRODUCTS[a.product]
        jobs = [(tmpl.format(sta=s), rel) for s in read_stations(a.stations, a.root)]

    counts = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fetch_one, p, d, a.root, manifest_path, done) for p, d in jobs]
        for (p, _), fu in zip(jobs, futs):
            res = fu.result()
            key = res.split(":")[0].split("(")[0]
            counts[key] = counts.get(key, 0) + 1
            if res not in ("skip", "downloaded", "registered"):
                print("%s -> %s" % (p, res), file=sys.stderr)
    print("done:", ", ".join("%s=%d" % kv for kv in sorted(counts.items())), "| manifest:", manifest_path)


if __name__ == "__main__":
    main()
