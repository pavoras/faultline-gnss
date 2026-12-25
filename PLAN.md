# Faultline research plan

> **Note, 2026-12-25.** The search described here has ended (decision D049 in `log/DECISIONS.md`). The plan below is kept as it was. Sections 5, 6 and 10 are out of date. For what was done and what came out, see `docs/PROJECT_RECORD.md`.

Version 1.1, 2026-12-11 (v1 revised after an independent adversarial review, see D002). Changes are recorded in `log/DECISIONS.md`.

## 1. Aim

Search the daily GNSS station position time series of the Nevada Geodetic Laboratory (NGL; all stations, all years) for ground movements that are not explained by anything known, and test under a fixed design whether station positions carry information before earthquakes. A sound null result with measured detection limits is an acceptable outcome; a false claim is not.

## 2. Starting point

- Published transient searches are regional and target-specific: slow-slip detectors for Cascadia, Japan, Hikurangi, northern Chile, Alaska, Mexico. We found no global, phenomenon-agnostic search of the NGL holdings, no published false-alarm rate for a network-wide blind search, and no global census of velocity changes. A self-supervised model trained on NGL daily series exists (GNSS-FM, arXiv 2606.07725) but was evaluated only on forecasting and earthquake-step localisation. "Not found" is not "does not exist"; the literature is re-checked before any claim.
- Pre-earthquake signals in GNSS are contested. The best-known stacked result (Bletery and Nocquet 2023, 5-minute NGL series) disappears when common-mode noise is removed; month-scale "wobbles" (Bedford et al. 2020) have been attributed by critics to filtering of network-wide steps. No systematic multi-earthquake study with stated detection limits and an untouched test set was found for daily series.
- NGL's solution uses JPL orbit and clock products, so JPL's own series are not an independent check. Independent solutions (other software, other products) exist for parts of the network: GEONET F5 (Japan), GeoNet (New Zealand), EPN (Europe), GAMIT-based solutions in North America.

## 3. Three lines of work

**Line A, census (main line).** A blind search for spatially coherent transients on time scales from days to years, everywhere, followed by attribution of each detection to a known cause. What stays unexplained is the candidate list. Products: a global catalogue of transients with attribution, and a global map of what the search could have detected. Scope after D025 and D026: the first global run covers transients of days to weeks (lags 3 to 14 days, 30 days only where the per-stream flags allow). Transients of months to years need a second, separately registered revision of the detector, with a cap on the linking of detections within a lag. Until that revision exists, they are not covered, and any census null is stated for the short time scales only.

**Line B, before earthquakes.** Free exploration on earthquakes before 2019; one or a few fixed hypotheses then tested once on earthquakes from 2019 on; later earthquakes form a growing prospective set.

**Line C, what is usually discarded (exploratory, lower priority).** The common-mode field treated as signal; a census of spectral lines other than annual, semi-annual and draconitic; changes of seasonal amplitude and of noise character; stations usually dropped as "bad"; steps that are in no list but occur at several stations at once. Line C produces hypotheses only; anything interesting moves to Line A's vetting or gets its own pre-registration.

## 4. Data foundation (work package 0)

1. Mirror the complete IGS20 daily series, the step list and the loading predictions, with a manifest (URL, bytes, Last-Modified, SHA-256). The manifest is the data version; the mirror date is T0. NGL recomputes its history from time to time, so every result names its snapshot, and a later snapshot is a new data version, never a silent update.
2. Convert to compact per-station arrays; keep the raw files.
3. Quality description of every station (length, gaps, scatter per component, listed steps). Stations are flagged, not deleted.
4. Earthquake catalogue: USGS ComCat, M ≥ 5, from 1994 to T0, stored with its query. The Line B split (section 7) is fixed before any earthquake-conditioned look at the station data.

## 5. Line A: how the search works

**Per-station measure.** For each station, component, day t and lag τ (a ladder from about 3 days to about 3 years): the change of rate at scale τ, i.e. the median position in a window after t minus twice the median around t plus the median a lag before (a second difference). A straight-line trend cancels exactly, so no trend fitted over the whole record can absorb a long transient or create a false one of opposite sign. Annual, semi-annual and draconitic (351.6-day) terms are removed first. A step, a ramp and a rate change all show up at the lags that match them. Each value is scaled by the station's own robust spread of such values at the same lag, estimated per era (early records are noisier) and leaving out the time under test. At lags too long for the record to give enough independent samples, the spread is extrapolated from shorter lags and results are descriptive only.

**Steps.** NGL's step list is a list of candidates (85 % are earthquakes within a distance rule, not measured offsets), and equipment records are incomplete. The pipeline therefore builds its own step catalogue by single-station change-point detection, marks which steps coincide with a listed equipment change, and flags same-day steps at stations that share an operator or receiver type as a possible equipment campaign. Listed equipment steps also serve as a negative control (section 6).

**Spatial coherence.** For each day and lag the scaled values form a field over the network. Detection runs twice: on the raw field, and after removing a common mode estimated as a robust median over a ring around each neighbourhood (the neighbourhood itself excluded, so a large signal neither removes itself nor leaves an opposite-sign halo). The ring radii are fixed in advance from the known spatial scale of common-mode error, not tuned on known events. The common mode is stored for Line C. A detection needs several neighbouring stations with significant and mutually consistent values at the same time and lag; one station alone is never a detection in Line A. Detections that touch in space, time and lag are merged into events, each described by place, onset, duration, displacement pattern and the stations that carry it.

**Two reference levels.** (N1) Chance coincidence of independent station noise: each station's record is shifted circularly inside its own time span by a random whole number of years, with the seam masked, so the number of active stations per day is unchanged; many such copies give the expected count and its spread (no Poisson assumption). (N2) Correlated noise: neighbouring stations share errors and unmodelled loading (NGL applies no non-tidal loading), so real data always exceed N1. Loading predictions are subtracted in a parallel pass, and each region's coherence statistic is compared with its own distribution over the whole record and with surrogate data that keep the cross-station correlation and spectra but destroy localisation in time. Only events above N2 enter the catalogue; counts are reported against both levels.

**Attribution, in this order.** (1) Earthquakes: co- and post-seismic motion from the catalogue, causal direction only. (2) Equipment: listed or self-detected campaign steps. The rule "carried by one operator or equipment type only" marks an artefact only where stations of another operator or type lie inside the footprint and are quiet; where a region has a single operator the label is "equipment not excluded", not "artefact". (3) Processing and environment: continental-scale patterns; documented product, frame and antenna-calibration changes; snow and ice (cold season, height component, recovery, latitude and altitude); storms (short lags, checked against troposphere estimates); geomagnetic storms (short lags, checked against activity indices). (4) Surface loading: agreement with atmospheric, ocean and hydrological loading predictions. (5) Known slow-slip regions and catalogues, tremor. (6) Volcanoes, known subsidence and extraction areas. (7) Unexplained. Injected events are sent through attribution as well, which measures how often a real event would be mislabelled.

**Vetting of unexplained events.** Dossiers are generated by code (one page per event) and events are ranked, so that the number inspected by hand stays small and is stated. Each dossier holds: the series of every station involved, equipment history, the same stations in an independent solution where one exists, InSAR where ready-made products exist, loading models, a literature search for the place and time. An event survives only with independent support and without an artefact explanation. Survivors go to the owner before anything is called a finding.

## 6. Line A: what the search can and cannot see

- **Injection and recovery.** Synthetic displacement fields (buried slip on a fault plane, a pressure source, a surface load disc; a range of sizes, depths, durations) are added to the real series before the pipeline. Result: detection probability as a function of size and duration for every region, i.e. a map of the smallest detectable event. Injection sets used for tuning and for reporting are separate.
- **Known events** that must be recovered, used for tuning: Cascadia slow-slip episodes (checked against tremor), Hikurangi, Guerrero, Bungo/Boso; volcanic episodes with dense GNSS (for example Kīlauea 2018); the California drought uplift. Recovery of known events in regions not used for tuning is reported separately.
- **Negative controls** that must not come out as events: listed equipment steps with their dates withheld from the pipeline (they must be flagged as single-station steps only); time-shifted data (must give the calibrated chance count).
- **Blind spots, stated in advance.** Offshore and sparsely instrumented regions; movements slower than the record is long; signals that repeat with the seasons; anything removed in NGL's processing or shorter than a day; the height component is noisier than the horizontals; single-station phenomena are by design outside Line A.

**Guard against tuning to the answer.** The detector is developed on a fixed set of tuning regions with known events, using only dates before 2019-01-01 (this keeps Line A's tuning out of Line B's hold-out period). Thresholds and settings are then frozen in `prereg/` and the global run is made once. Any later change is a new, logged run, and both are reported. Every variant compared during development is entered in `log/LEDGER.md`.

- **Rankings, not false-alarm rates (D019, D022).** Line A reports ranked lists (top K per lag and neighbourhood, K fixed in advance) without a false-alarm number. A calibrated tier on rank-based normal scores was built and tested (T012 to T014), but it could not be validated on a real coverage pattern, so it is suspended. Candidates are judged by independent evidence and by follow-up tests fixed in advance.

## 7. Line B: design

- **Split by time.** Earthquakes with origin time before 2019-01-01 UTC are the exploration set. Earthquakes from 2019-01-01 to T0 are the hold-out set. Earthquakes after T0 are the prospective set. A time split was chosen over a random split because it can be enforced in code without overlap problems (aftershock sequences and shared stations would leak across a random split) and because it mimics the only test that finally counts, a forward one. Its cost: the two sets differ in network density; this is reported, not corrected.
- **Lock.** Earthquake-conditioned analyses load station data through one function that refuses dates from 2019-01-01 on. The hold-out earthquakes are read by one script, the final test. Line A is tuned on pre-2019 dates only and is frozen before any Line B hypothesis is written. Its global run covers all dates, but its output is masked in code, before anyone sees it, inside a zone around every hold-out earthquake of M ≥ 6 (radius growing with magnitude, one year before the origin time; exact terms in `prereg/`) until the hold-out test is done.
- **Prior knowledge.** Published pre-event claims exist for some hold-out earthquakes (for example Kahramanmaraş 2023) and cannot be unknown to the analysis. The hold-out result is therefore given with and without those events, and the prospective set is the only fully clean test.
- **Power first.** Before exploring, synthetic pre-event slip of known size is injected at control times and passed through the stack, giving the smallest pre-event motion the daily data could show. If plausible sizes are far below that, this is reported and exploration is limited accordingly.
- **Exploration** (free, logged): stacked displacement along the predicted co-seismic direction in the days to months before events; rate of Line A transients near future epicentres against the background rate; dependence on magnitude, depth, mechanism, distance. Rules that hold throughout: the daily solution of the event's own UTC day is never used; events whose pre-window contains an earlier nearby earthquake (screened with the lowest-magnitude catalogue available for the region) or lies in the post-seismic period of an earlier one are treated separately, because afterslip is a known, trivial "precursor"; no single earthquake may carry more than a fixed share of a stack; common-mode removal is mandatory; every stack is repeated on control times at the same stations.
- **Confirmation.** At most three hypotheses, each with its statistic, windows, selection rules and null fixed in `prereg/` before the hold-out is touched; significance from control times and time shifts, corrected for the number of registered hypotheses; alarm-type hypotheses scored on a Molchan diagram against random alarms of equal space-time coverage. One run. Inside the null band means stop and report the null with its detection limit (what size of pre-event motion would have been seen). Outside means artefact until it also holds on the prospective set.
- **Causal processing for alarm tests (D028).** Any later alarm test (a statement that issues alarms before events in time, the alarm item of D023) needs strictly causal processing: no smoothing, rate or seasonal fit, ring median, threshold or ranking that uses data after the alarm time. Variant P is not causal (its station and network stages fit over the whole record), so its catalogue can be used to choose hypotheses, but an alarm test must rerun a causal variant on the hold-out data.
- Time scales beyond about a year before an event are outside this design; decadal rate changes are described by Line A without a formal test.

## 8. Order of work

| Step | Content | Done when |
|---|---|---|
| 0 | Data foundation (section 4); split fixed | Mirror complete with manifest; station quality table; catalogue stored; lock in code with a test |
| 1 | Line A detector, null calibration, injections, known events in tuning regions | Recovery curves and chance counts for tuning regions; negative controls pass |
| 2 | Freeze; global run; attribution | Catalogue of events with attribution; detection limits from injections; earthquake and equipment controls (D028: the census carries no significance statement) |
| 3 | Vetting of unexplained events; sensitivity map | Dossiers; survivors or a documented null |
| B1 | Line B exploration: hypotheses not using Line A output start at once (D019); those using it after step 2. Preslip stack done and closed (T016 power, T017 pre-registered bound; D023). Next: base rate of long-term reversals of motion; alarm test of earthquake rates against Line A transients after Line A is frozen; later an afterslip census and seasonal modulation (D023) | Hypotheses written or "nothing worth testing" documented |
| B2 | Pre-registration, hold-out test | One run, reported |
| C | Line C looks, as time allows, after step 0 | Notes; hypotheses passed on |
| 4 | Write-up | Manuscript(s), public code and catalogue |

A line of work is ended when its test set is spent, when injections show the targets are below what the data can show, or when all candidates are explained. Ending a main line is decided with the owner.

## 9. Feasibility

The whole daily archive is of the order of 10^8 station-days; held in memory as arrays it fits a 16 GB desktop. The per-station measure is a few passes of running medians per lag; the spatial step works on at most a few tens of thousands of stations per day. A full run is expected to take hours on four cores, so shifted-data nulls and injection campaigns (tens to hundreds of runs, regional subsets) are affordable. No GPU is needed. Figures are estimates until step 0 has measured them.

## 10. Route to publication

- Likely first paper: the census, its detection limits and its attribution, with the catalogue as a data product, whether or not unexplained events remain. Second: the Line B result, positive or null. Candidate venues: Seismica (no fees), Geophysical Journal International, JGR Solid Earth, Earth System Science Data for a catalogue. A preprint on EarthArXiv first.
- Before any submission: literature re-check; the terms for publishing a catalogue derived from NGL products settled with NGL (they ask for citation of Blewitt, Hammond and Kreemer 2018 and state no licence); an outside specialist has seen the candidates; code, settings, ledger and data manifest public. The use of AI assistance in the work is stated in the manuscript.
