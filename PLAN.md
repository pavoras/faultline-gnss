# Faultline research plan

Version 1, 2026-12-11. Changes are recorded in `log/DECISIONS.md`.

## 1. Aim

Search the daily GNSS station position time series of the Nevada Geodetic Laboratory (NGL; all stations, all years) for ground movements that are not explained by anything known, and test under a fixed design whether station positions carry information before earthquakes. A sound null result with measured detection limits is an acceptable outcome; a false claim is not.

## 2. Starting point

- Published transient searches are regional and target-specific: slow-slip detectors for Cascadia, Japan, Hikurangi, northern Chile, Alaska, Mexico. We found no global, phenomenon-agnostic search of the NGL holdings, no published false-alarm rate for a network-wide blind search, and no global census of velocity changes. A self-supervised model trained on NGL daily series exists (GNSS-FM, arXiv 2606.07725) but was evaluated only on forecasting and earthquake-step localisation. "Not found" is not "does not exist"; the literature is re-checked before any claim.
- Pre-earthquake signals in GNSS are contested. The best-known stacked result (Bletery and Nocquet 2023, 5-minute NGL series) disappears when common-mode noise is removed; month-scale "wobbles" (Bedford et al. 2020) have been attributed by critics to filtering of network-wide steps. No systematic multi-earthquake study with stated detection limits and an untouched test set was found for daily series.
- NGL's solution uses JPL orbit and clock products, so JPL's own series are not an independent check. Independent solutions (other software, other products) exist for parts of the network: GEONET F5 (Japan), GeoNet (New Zealand), EPN (Europe), GAMIT-based solutions in North America.

## 3. Three lines of work

**Line A, census (main line).** A blind search for spatially coherent transients on time scales from days to years, everywhere, followed by attribution of each detection to a known cause. What stays unexplained is the candidate list. Products: a global catalogue of transients with attribution, and a global map of what the search could have detected.

**Line B, before earthquakes.** Free exploration on earthquakes before 2019; one or a few fixed hypotheses then tested once on earthquakes from 2019 on; later earthquakes form a growing prospective set.

**Line C, what is usually discarded (exploratory, lower priority).** The common-mode field treated as signal; a census of spectral lines other than annual, semi-annual and draconitic; changes of seasonal amplitude and of noise character; stations usually dropped as "bad"; steps that are in no list but occur at several stations at once. Line C produces hypotheses only; anything interesting moves to Line A's vetting or gets its own pre-registration.

## 4. Data foundation (work package 0)

1. Mirror the complete IGS20 daily series, the step list and the loading predictions, with a manifest (URL, bytes, Last-Modified, SHA-256). The manifest is the data version; the mirror date is T0. NGL recomputes its history from time to time, so every result names its snapshot, and a later snapshot is a new data version, never a silent update.
2. Convert to compact per-station arrays; keep the raw files.
3. Quality description of every station (length, gaps, scatter per component, listed steps). Stations are flagged, not deleted.
4. Earthquake catalogue: USGS ComCat, M ≥ 5, from 1994 to T0, stored with its query. The Line B split (section 7) is fixed before any earthquake-conditioned look at the station data.

## 5. Line A: how the search works

**Per-station measure.** For each station, component, day t and lag τ (a ladder from about 3 days to about 3 years): the change of the median position between a window after t and a window τ earlier, minus what trend and seasonal cycle predict. Each change is scaled by that station's own robust spread of such changes at the same lag over its whole record. This needs no assumption about the noise spectrum and no fitted transient shapes, and a step, a ramp and a rate change all show up at the lags that match them. Listed equipment steps are masked as known, and also kept as a negative control (below).

**Spatial coherence.** For each day and lag the scaled changes form a field over the network. A regional robust median over a large radius is removed as common mode (and stored for Line C). A detection needs several neighbouring stations with significant and mutually consistent changes at the same time and lag; one station alone is never a detection in Line A. Detections that touch in space, time and lag are merged into events, each described by place, onset, duration, displacement pattern and the stations that carry it.

**False-alarm calibration.** The null is built from the real data: each station's record is shifted in time by its own random whole number of years. This keeps every station's noise, gaps, steps and seasonal cycle and destroys coincidence between neighbours. The number of events found in many shifted copies is the expected count of chance coincidences, per region and lag. Real but known coherent signals (loading, earthquakes) are not chance and are handled by attribution, not by the threshold.

**Attribution, in this order.** (1) Earthquakes: co- and post-seismic motion from the catalogue, causal direction only. (2) Equipment and network artefacts: listed steps; detections carried only by stations of one operator or one receiver/antenna type while other stations nearby are quiet. (3) Processing artefacts: patterns at continental scale, coincidence with documented product or frame changes, snow and ice signatures (cold season, height component, recovery). (4) Surface loading: agreement with NGL's atmospheric, ocean and hydrological loading predictions. (5) Known slow-slip regions and catalogues, tremor. (6) Volcanoes, known subsidence and extraction areas. (7) Unexplained.

**Vetting of unexplained events.** Each one gets a dossier: the series of every station involved, equipment history, the same stations in an independent solution where one exists, InSAR where ready-made products exist, loading models, a literature search for the place and time. An event survives only with independent support and without an artefact explanation. Survivors go to the owner before anything is called a finding.

## 6. Line A: what the search can and cannot see

- **Injection and recovery.** Synthetic displacement fields (buried slip on a fault plane, a pressure source, a surface load disc; a range of sizes, depths, durations) are added to the real series before the pipeline. Result: detection probability as a function of size and duration for every region, i.e. a map of the smallest detectable event. Injection sets used for tuning and for reporting are separate.
- **Known events** that must be recovered, used for tuning: Cascadia slow-slip episodes (checked against tremor), Hikurangi, Guerrero, Bungo/Boso; volcanic episodes with dense GNSS (for example Kīlauea 2018); the California drought uplift. Recovery of known events in regions not used for tuning is reported separately.
- **Negative controls** that must not come out as events: listed equipment steps with their dates withheld from the pipeline (they must be flagged as single-station steps only); time-shifted data (must give the calibrated chance count).
- **Blind spots, stated in advance.** Offshore and sparsely instrumented regions; movements slower than the record is long; signals that repeat with the seasons; anything removed in NGL's processing or shorter than a day; the height component is noisier than the horizontals; single-station phenomena are by design outside Line A.

**Guard against tuning to the answer.** The detector is developed on a fixed set of tuning regions with known events. Thresholds and settings are then frozen in `prereg/` and the global run is made once. Any later change is a new, logged run, and both are reported. Every variant compared during development is entered in `log/LEDGER.md`.

## 7. Line B: design

- **Split by time.** Earthquakes with origin time before 2019-01-01 UTC are the exploration set. Earthquakes from 2019-01-01 to T0 are the hold-out set. Earthquakes after T0 are the prospective set. A time split was chosen over a random split because it can be enforced in code without overlap problems (aftershock sequences and shared stations would leak across a random split) and because it mimics the only test that finally counts, a forward one. Its cost: the two sets differ in network density; this is reported, not corrected.
- **Lock.** Earthquake-conditioned analyses load station data through one function that refuses dates from 2019-01-01 on. The hold-out earthquakes are read by one script, the final test. Line A runs on all dates but is not conditioned on earthquakes; its unexplained events that fall close in space and before a hold-out earthquake are quarantined unseen until the hold-out test is done.
- **Exploration** (free, logged): stacked displacement along the predicted co-seismic direction in the days to months before events; rate of Line A transients near future epicentres against the background rate; dependence on magnitude, depth, mechanism, distance. Events whose pre-window contains an earlier nearby earthquake are treated separately, because foreshock afterslip is a known, trivial "precursor". Common-mode removal is mandatory, and every stack is repeated on control times at the same stations.
- **Confirmation.** At most three hypotheses, each with its statistic, windows, selection rules and null fixed in `prereg/` before the hold-out is touched; significance from control times and time shifts, corrected for the number of registered hypotheses; alarm-type hypotheses scored on a Molchan diagram against random alarms of equal space-time coverage. One run. Inside the null band means stop and report the null with its detection limit (what size of pre-event motion would have been seen). Outside means artefact until it also holds on the prospective set.
- Time scales beyond about a year before an event are outside this design; decadal rate changes are described by Line A without a formal test.

## 8. Order of work

| Step | Content | Done when |
|---|---|---|
| 0 | Data foundation (section 4); split fixed | Mirror complete with manifest; station quality table; catalogue stored; lock in code with a test |
| 1 | Line A detector, null calibration, injections, known events in tuning regions | Recovery curves and chance counts for tuning regions; negative controls pass |
| 2 | Freeze; global run; attribution | Catalogue of events with attribution; counts against chance expectation |
| 3 | Vetting of unexplained events; sensitivity map | Dossiers; survivors or a documented null |
| B1 | Line B exploration (can start after step 1) | Hypotheses written or "nothing worth testing" documented |
| B2 | Pre-registration, hold-out test | One run, reported |
| C | Line C looks, as time allows, after step 0 | Notes; hypotheses passed on |
| 4 | Write-up | Manuscript(s), public code and catalogue |

A line of work is ended when its test set is spent, when injections show the targets are below what the data can show, or when all candidates are explained. Ending a main line is decided with the owner.

## 9. Feasibility

The whole daily archive is of the order of 10^8 station-days; held in memory as arrays it fits a 16 GB desktop. The per-station measure is a few passes of running medians per lag; the spatial step works on at most a few tens of thousands of stations per day. A full run is expected to take hours on four cores, so shifted-data nulls and injection campaigns (tens to hundreds of runs, regional subsets) are affordable. No GPU is needed. Figures are estimates until step 0 has measured them.

## 10. Route to publication

- Likely first paper: the census, its detection limits and its attribution, with the catalogue as a data product, whether or not unexplained events remain. Second: the Line B result, positive or null. Candidate venues: Seismica (no fees), Geophysical Journal International, JGR Solid Earth, Earth System Science Data for a catalogue. A preprint on EarthArXiv first.
- Before any submission: literature re-check; the terms for publishing a catalogue derived from NGL products settled with NGL (they ask for citation of Blewitt, Hammond and Kreemer 2018 and state no licence); an outside specialist has seen the candidates; code, settings, ledger and data manifest public. The use of AI assistance in the work is stated in the manuscript.
