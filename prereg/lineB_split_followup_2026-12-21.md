# Follow-up to `prereg/lineB_split.md`: release of the hold-out for the catalogue (2026-12-21)

Dated 2026-12-21, committed before any data from 2019-01-01 on are used. `prereg/lineB_split.md` is not edited; its last rule asks for a dated follow-up file that states the problem and the change before the affected data are used.

## The problem

The hold-out (station data and earthquakes from 2019-01-01 on) was reserved for one confirmatory test of a fixed Line B hypothesis. The pre-event slip stack was closed after T017 (D023), and no fixed hypothesis waits for the hold-out. The catalogue of T026 is worth more over the whole record than over data before 2019.

## The change (decision D038, 2026-12-21, commit 2c55a61)

- The reservation of data from 2019-01-01 on ends, for the catalogue T026.
- Rule 1 (station data through the locked loader) and rule 2 (catalogue read up to the lock) stay in force for every code path except T026. `src/faultline/lock.py` is unchanged.
- Rule 3 (Line A is tuned only on dates before 2019-01-01 and frozen before any Line B hypothesis is written) does not hold for T026: its thresholds are calibrated on dates up to the release end. T026 is therefore not a Line A detector frozen before 2019, and its output from 2019 to the release end cannot serve a confirmatory Line B test. For the prospective set the purpose of rule 3 is kept with a new date: T026's rules and frozen thresholds are fixed on data before the release end, before any prospective data exist in the project. Line A variants registered before D038 (T021 and earlier) stay tuned on dates before 2019 only.
- Rule 4 (masking of Line A detections inside the quarantine zones of hold-out earthquakes) does not apply to T026: its co-seismic and post-seismic labels and its earthquake recall read the earthquake catalogue up to the release end.

## Scope

- **Who reads.** Only `scripts/lineA_T026.py`, through `src/faultline/release.py`, after that code has been reviewed and committed. The functions refuse for any other main script, for an unregistered code state, and for dates at or after the release end.
- **What is read.** Daily station series, the earthquake catalogue, the GCMT file and the step file from 2019-01-01 to the release end of `prereg/T026_catalogue.md` (the last complete calendar year, fixed from the download manifests).
- **Derived values** from 2019 on are stored only under `D:/Faultline/derived/T026/` and opened only through `release.py`.
- **Not released.** Any other use of data from 2019 on. A later test that needs them is registered on its own and names this file.

## What it costs

No confirmatory test of a precursor hypothesis can be made on earthquakes from 2019-01-01 to the release end. Earthquakes after the end of the downloaded record remain unseen and form the prospective set.

## State of the hold-out before the release

Before D038 the hold-out was opened only through the registered gates (T017 and earlier), which opened no values from 2019 on. Two exceptions were counts only: the masked row-shape census of T025 (D036) and the SOPAC gate counts. Until the T026 release code is committed, the loader lock is in force and nothing from 2019 on has been read.
