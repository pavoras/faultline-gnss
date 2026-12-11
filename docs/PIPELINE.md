# Data pipeline

All commands run from the repository root with `py` (Python 3, numpy, scipy, requests). Data live outside git under `D:\Faultline\`; every path below is a default that can be changed with the options shown by `--help`. Tests: `py -m unittest discover -s tests`.

## 1. Mirror NGL products: `scripts/fetch_ngl.py`
- `py scripts/fetch_ngl.py --product meta`, then `--product tenv3 --stations all` (or a station list file).
- Output: `D:\Faultline\raw\ngl\` (`meta\`, `readmes\`, `IGS20\tenv3\`) and `manifest.csv` with one appended row per file: URL, local path, bytes, Last-Modified, ETag, SHA-256, fetch time, status.
- **Data version**: the manifest. A station file's version is its SHA-256; a later download with a new SHA-256 is a new data version.

## 2. Convert daily series: `scripts/ingest_daily.py`
- `py scripts/ingest_daily.py [--stations FILE] [--processes 4]`
- Input: only `.tenv3` files whose last manifest row has status `ok`; the local file must match the manifest's size and SHA-256, otherwise it is skipped and listed as a problem.
- Output: `D:\Faultline\derived\daily_v1\<STA>.npz` (compressed numpy archive) with arrays
  `mjd` (int32, Modified Julian Day of the daily solution), `east`, `north`, `up` (float64, metres, relative to the station's first epoch), `sig_e`, `sig_n`, `sig_u` (m), `corr_en`, `corr_eu`, `corr_nu`, `ant_height` (m) (float32), `bad_sigma` (bool, any sigma >= 9.0 m, NGL's "very large" marker; days kept, consumers must mask), and `meta` (JSON: station, median nominal lat/lon/height, absolute first-epoch position as integer + fraction, counts of malformed lines, repeated days (first kept) and repeated days with differing values, source SHA-256, parser version).
- `index.csv`: station, lat, lon, height, first/last date, n days, malformed, duplicate, differing-duplicate and bad-sigma counts, source SHA-256 and Last-Modified, parser version. `ingest_log.json` (last run that changed something): counts, problems, and the manifest as read at the start of the run (bytes, SHA-256, rows read; only complete lines are used).
- Each source file is read once; the same bytes are hashed and parsed. Outputs are written to temporary files named with the process id and replaced atomically.
- Resumable: a station is skipped when its index row has the same source SHA-256 and parser version and the `.npz` exists. A rerun on unchanged input writes nothing.
- Reader: `faultline.io_ngl.load_station_file(path)` returns `(arrays, meta)`.

## 3. Earthquake catalogue: `scripts/fetch_comcat.py`
- `py scripts/fetch_comcat.py --end YYYY-MM-DD` (start 1994-01-01, M >= 5.0 by default).
- USGS ComCat FDSN event service, yearly chunks; each chunk is counted first and halved if it exceeds the 20,000-event limit. End bound exclusive (UTC midnight of the end date); all event types kept.
- Each chunk's row count must equal the service's count endpoint (one retry, then the script stops).
- Output: `D:\Faultline\raw\catalogs\comcat\comcat_M5_<start>_<end>_retr<UTC retrieval time>.csv` (service columns, sorted by time, de-duplicated by id, UTF-8; existing files are never overwritten) and a `.json` sidecar with every query URL, per-chunk counts, retrieval time (UTC), row count, events per year and the CSV's SHA-256.
- The script only stores the catalogue. Nothing in this work package joins it with station data.

## 4. Data lock: `src/faultline/lock.py`
- `LOCK_DATETIME` = 2019-01-01T00:00Z, `LOCK_MJD` = 58484.
- Every earthquake-conditioned analysis reads station data only through `load_station_prelock(station, start=None, end=None)`. It returns epochs with `mjd < 58484` (last day 2018-12-31) and raises `LockViolation` for an end after the lock or a start on/after it. Returned metadata omit whole-file counts. Tested in `tests/test_lock.py`.

## 5. Station quality: `scripts/station_quality.py`
- `py scripts/station_quality.py [--stations FILE]`
- Input: `daily_v1\` (index and `.npz`) and `D:\Faultline\raw\ngl\meta\steps.txt`.
- Output: `D:\Faultline\derived\station_quality.csv`, one row per station: span, days, missing share, days flagged `bad_sigma`, malformed lines, day-to-day robust scatter per component (1.4826 MAD of consecutive-day differences / sqrt 2, mm), robust residual scatter after offset + rate + annual + semi-annual (iteratively refitted without 5-sigma outliers; steps not modelled, mm), listed NGL steps by code (1 equipment, 2 possible earthquake) before and from the lock on, other codes. `bad_sigma` days are excluded from the scatter values. Every statistic is given for the whole record and, with prefix `pre_` (`pre_first`, `pre_last`, `pre_days`, ...), for days before 2019-01-01 only. Sidecar `station_quality.json` records the SHA-256 of the index and the steps file, unparsable step lines and per-station errors (one bad file does not stop the run).
- **Station selection or weighting for earthquake-conditioned analyses may use only the `pre_` columns** (including `pre_steps_*`); the whole-record columns, `post_steps_*` and `index.csv` contain information from the locked period.
- Stations are described, never removed.

## Recording the data version of a result
Name, for each result: the manifest (or the per-station `source_sha256` in `index.csv`), the parser version, the steps file SHA-256 (sidecar of station quality) and, for catalogue use, the ComCat sidecar's SHA-256 and retrieval time.
