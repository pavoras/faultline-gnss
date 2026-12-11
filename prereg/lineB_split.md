# Pre-registration: earthquake split and data lock for Line B

Fixed on 2026-12-11, before any earthquake-conditioned look at the station data. The commit that adds this file is its timestamp. Up to this point the station data were looked at only in an unconditioned first sample of 60 stations (ledger T001). This file fixes the split and the lock, not the hypotheses; those get their own file before the hold-out is touched.

## Earthquake catalogue
USGS ComCat through the FDSN event service, all events with preferred magnitude ≥ 5.0, any depth, origin time from 1994-01-01 to T0. The query, the retrieval time and a SHA-256 of the result are stored with the data. T0 is the date of the first complete mirror of the NGL daily series (2026-12-11, unless the mirror completes later; the manifest decides).

## The three sets (by origin time, UTC)
| Set | Origin time | Use |
|---|---|---|
| Exploration | before 2019-01-01T00:00:00Z | free, logged exploration |
| Hold-out | 2019-01-01T00:00:00Z to T0 | touched once, by the final test of registered hypotheses |
| Prospective | after T0 | grows with time; second, fully clean test |

## Lock rules
1. Any analysis that selects, aligns or weights station data by earthquakes (including control times drawn for such an analysis) reads station data through one loader that refuses every date from 2019-01-01 on. A unit test checks this.
2. The list of hold-out earthquakes is read by one script only, the final test, and by the masking step of rule 4, which outputs no event-specific information.
3. Line A (not conditioned on earthquakes) is tuned only on dates before 2019-01-01 and is frozen (settings in `prereg/`) before any Line B hypothesis is written.
4. Line A's global run covers all dates. Before anyone inspects its output, a masking step removes every detection whose onset lies inside the quarantine zone of a hold-out earthquake with M ≥ 6.0: epicentral distance ≤ 10^(0.5·M − 0.79) km (162 km at M 6, 512 km at M 7, 1,622 km at M 8) and time from 365 days before the origin time up to the origin time. Masked detections are stored unseen and released after the hold-out test.
5. Motion at and after a hold-out earthquake (co- and post-seismic) is not locked.

## Reporting rules already fixed
- The hold-out result is reported whatever it is, with and without the earthquakes for which pre-event claims had been published before this date.
- Sets differ in network density; this is reported, not corrected.
- If a rule here turns out to be unworkable, it is not edited: a dated follow-up file states the problem and the change, before the affected data are used.
