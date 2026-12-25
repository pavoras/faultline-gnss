# Reading the finished T026 outputs: addition to the follow-up of `prereg/lineB_split.md` (2026-12-26)

Dated 2026-12-26, after the T026 run and after its results were committed to this repository. It does not edit `prereg/lineB_split.md` or the follow-up of 2026-12-21.

## The problem

The follow-up of 2026-12-21 says that derived values from 2019 on are opened only through `src/faultline/release.py`. `scripts/lineA_T026_tables.py`, written after the run, opened outputs of the finished run directly (D051). This was a deviation when it happened, and this file does not undo it.

## The change (D052)

`scripts/lineA_T026_tables.py` may open these files under `D:/Faultline/derived/T026/` directly: `rows.npz`, `controls.json`, `thresholds.json`, `calibration.json`, `scan.json`, and `availability.json` to compare its hash. The script checks the hash of each file before use. It also reads the station index `D:/Faultline/derived/daily_v1/index.csv` (names, coordinates, first and last day; no positions), whose hash it writes to its output.

## Guard

`tests/test_release.py` accepts the script only in the reviewed version, by its SHA-256. Any edit fails the test until what the script reads has been reviewed again. Apart from the registered runner, `scripts/lineA_T026.py`, no other script may name the T026 folder. None may import the table script; only its own unit test does.

## Unchanged

- The script opens no station series and does not import the release module.
- Every other script stays under the rule of 2026-12-21. `src/faultline/lock.py` and `src/faultline/release.py` are not changed.
- No other use of data from 2019 on is released.
