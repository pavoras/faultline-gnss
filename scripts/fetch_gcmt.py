"""Download the Global CMT catalogue file (NDK format) and write a manifest.

The file jan76_dec20.ndk covers 1976 to 2020 and therefore contains events
after the lock date. It is stored as downloaded; the only reader of it in this
package, `faultline.lock.read_gcmt_prelock`, stops at the first event dated
2019-01-01 or later and never parses the rest.

Usage:
    py scripts/fetch_gcmt.py [--out D:/Faultline/raw/catalogs/gcmt]

Writes <out>/jan76_dec20.ndk and <out>/jan76_dec20.manifest.json with the url,
byte count, Last-Modified header, sha256 and retrieval time (the data version).
"""
import argparse
import datetime as dt
import hashlib
import json
import os

import requests

URL = "https://www.ldeo.columbia.edu/~gcmt/projects/CMT/catalog/jan76_dec20.ndk"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="D:/Faultline/raw/catalogs/gcmt")
    ap.add_argument("--url", default=URL)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    name = a.url.rsplit("/", 1)[1]
    path = os.path.join(a.out, name)
    r = requests.get(a.url, timeout=300)
    r.raise_for_status()
    data = r.content
    if "Content-Length" in r.headers and int(r.headers["Content-Length"]) != len(data):
        raise RuntimeError("truncated download")
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)
    man = {
        "url": a.url,
        "bytes": len(data),
        "last_modified": r.headers.get("Last-Modified"),
        "sha256": hashlib.sha256(data).hexdigest(),
        "retrieved_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "file": name,
        "note": "Global CMT Project catalogue, NDK format. Read only through "
                "faultline.lock.read_gcmt_prelock (stops at 2019-01-01).",
    }
    with open(os.path.splitext(path)[0] + ".manifest.json", "w", encoding="utf-8") as f:
        json.dump(man, f, indent=2)
    print(json.dumps(man, indent=2))


if __name__ == "__main__":
    main()
