# Pre-registration T026: a catalogue of horizontal offsets above their neighbourhood's own noise, whole record

Line A, follow-up of T021 (D038, D039). The registration takes effect only with the files and hashes of section 11. Thresholds: `experiments/T026/config.json` (mirrored as constants in `src/faultline/catalogue.py`). Tags: [V] read in the file or computed from metadata, [M] from memory or estimate, unchecked.

## Design note

- **Can conclude.** Per episode: that a centre site and at least two of its nearest neighbours, all at least 10 km apart, each moved horizontally by at least 5 mm and by a frozen multiple of their own scatter between two 30-day windows; its class; its size; the state of every label. For the catalogue: the thresholds met two fixed empirical criteria (section 5), with the counts that entered them.
- **Cannot conclude.** Any guaranteed bound on the number of accidental episodes; a false-discovery rate or a significance per episode; that an episode is ground motion, new or a detection; any rate or upper limit; anything on offsets under 5 mm, pulses that return, vertical motion or changes slower than about two months.
- **Known weaknesses of the criteria.**
  - The real-date criterion is an empirical calibration on a random half of the units. It does not bound the other half: noise that clusters in single units (for example one unit with 50 unlabelled episodes of a regional noise process, all others none) lands in the catalogue half with probability one half and is then not seen by the calibration. The unit-share rule of section 5 catches such a unit only where it shows.
  - The criterion counts unknown real signals as accidental. The largest count that passes is 9 to 16, depending on the exposure ratio of the halves. T026 cannot show many unknowns; an excess can only show as the real count against the slid-control count.
  - Exposure near large earthquakes, listed regions and record ends is masked. Label 2 masks 2 r(M): 1,824 km for three years at M 7.5 and about 10,000 km at M 9, so Japan is masked for three years from March 2011 and south-west Japan and Boso in most years. The criteria say nothing there, and the masks remove active regions and epochs preferentially.
- **Expected.** Mostly co-seismic offsets, equipment steps, widespread dates and loading; a handful of episodes without a label; possibly none with "cause unknown"; possibly no catalogue.

## 1. Why this design

The T021 census ranks the K largest episodes per tile and stream [V docs/T021_results.md]: a quiet tile yields K episodes, an active tile is cut at K, and no episode was compared with its tile's noise. The detector of T021 has no candidate list independent of K [V `src/faultline/tier2.py`, `network_stage.py`]. T026 scans a simple statistic directly: every site, every fifth day, three durations, neighbourhoods fixed from metadata. Nothing is ranked or cut. The statistic is separable per neighbourhood and date, so every control passes through the complete search. T021's detector is not run; T022's limits do not apply.

## 2. Data, release and what was seen

**Range.** All daily series from the first day to the release end. The reservation of data from 2019-01-01 on ended with D038 (commit 2c55a61), recorded in the dated follow-up file to `prereg/lineB_split.md` (section 11).

**Release end.** 1 January of the year of the earliest retrieval date in the manifests of the position series, the earthquake catalogue, the GCMT file and the step file, if that date is 1 May or later; otherwise one year earlier. Read from the manifests only; bound with their sha256. The `inputs` step confirms that 90 % of the stations with data after 1 July of the last year reach its end; otherwise it stops. Amendment 1 (2026-12-21, before any output): "reach its end" means at least one daily solution in the last 31 days before the release end. The first `inputs` call read it as a solution on the last day itself and stopped with a refusal; it printed no count and wrote no file. One missing day says nothing about whether a series runs to the end of the year.

**Lock.** `src/faultline/lock.py` is unchanged; every other entry point stays locked at 2019-01-01. New file `src/faultline/release.py`: `load_station_released`, `read_catalogue_released`, `read_gcmt_released`, `read_steps_released`, `open_cache`. On the real data directories each refuses unless the main script is `scripts/lineA_T026.py` with its registered hash, the registration files match, the tree is clean and pushed, and commit 2c55a61 is an ancestor of HEAD. There is no switch that disables the refusals; tests run on synthetic directories. Release authority: the code accepts any clean, pushed commit that descends from 2c55a61 and holds this registration file and the dated follow-up file with its release statements. It cannot tell a reviewed registration from another commit with these files; the authority is decision D038 and the review of this registration before its commit, not the code. Every read of data from 2019 on goes through these functions. Derived values from 2019 on are cached only under `D:/Faultline/derived/T026/` and opened only through `open_cache`. Static tests: no other file imports `faultline.release` or names that path; T026 imports no module of the T021 detector; no epoch at or after the release end is returned.

**Disclosed.** The design was written from the results documents of T021 to T025, their registrations, the decision log, the code of the T021 ranking, the field names of one tile result file, and station coordinates and record ends before 2019. No series, no episode value, station or date, and no data from 2019 on were opened. A benchmark on four development units with data before 2019 (section 10) precedes this registration; its output is seconds, bytes and counts of stations and grid times.

## 3. Search

- **Sites.** Stations within 2 km form a site; a site's value is the median over its stations.
- **Grid.** Times t every 5 days. Durations D = 6, 20, 50 days.
- **Windows.** Before: the 30 days ending at t - D/2. After: the 30 days starting at t + D/2. At least 15 valid days in each. Measurement interval: [t - D/2 - 30, t + D/2 + 30]. With all 30 days valid, a step fewer than 15 days inside a window is measured in full, a step exactly 15 days inside at half, a deeper one not at all. With missing days the limit follows the valid days on each side.
- **Station offset.** Median(after) - median(before), east and north.
- **Centring.** Minus the median of the same station's offsets (same D) within 30 days of the same day of the year in other years within 5 years; at least 3 such years, otherwise no value. The subtracted vector is kept.
- **Common motion.** Per cell of a fixed 1-degree grid: the component-wise median of the centred offsets of the sites between 250 and 700 km from the cell centre (the 300 nearest at most). A surround exists with at least 10 values and at least 3 in each of three of the four quadrants. Residual offset: centred offset minus the common motion of the centre's cell.
- **Scatter.** Per site, component, D and statistic (raw, residual): 1.4826 x MAD over the grid times within 1461 days of t whose measurement interval does not overlap that of t; at least 150 values spanning 3 years. z = sqrt((dE/sE)^2 + (dN/sN)^2). Tail factor f = max(1, q95 / 2.448), q95 the 95th percentile of z over the same times; z' = z / f.
- **Qualifying site.** |offset| >= 5 mm and z' >= the threshold of the statistic and population, at the same site.
- **Neighbourhood.** For a centre and a measurement interval: the 4 nearest sites within 100 km that are at least 10 km from the centre and from each other and whose record span covers the interval; at least 2.
- **Exceedance** at (centre, t, D): the centre and at least 2 neighbours qualify. **Witnesses** (one definition throughout): every site of the neighbourhood, the centre included, that qualifies in the raw or in the residual statistic. A: the third-largest q among the witnesses, q = min(|offset| / 5 mm, z' / threshold).
- **Populations.** A duration within a density stratum. Strata by the distance from the centre to the 4th neighbour of the neighbourhood valid at (centre, t): under 25 km; 25 to 60 km; 60 to 100 km; 2 or 3 neighbours.
- **Unit.** The T021 tile core that contains the centre, otherwise its 10-degree cell.
- **Exposure.** Per (centre, t, D): evaluable if the centre and at least 2 neighbours have a value; 5 days each; summed to centre-years.
- **Partition, then joining.** Exceedances are first divided by half (section 5) and by masked or unmasked (section 5). Within one part, exceedances with centres within 100 km and overlapping measurement intervals are joined (connected components, no cap). An episode therefore lies in one half and is wholly masked or wholly unmasked. Its population is that of its peak, and it belongs to the unit of its peak's centre. The peak is the exceedance with the largest A; if two have equal A, the one with the lower centre unit id is the peak, and if those are equal too, the earlier date. Recorded: first and last transition day, the witnesses of all its exceedances, peak A, d3 (third-largest offset among the peak's witnesses, mm), direction coherence (descriptive).

## 4. Classes

Decided at the peak exceedance.
- **Local:** the centre and the same two or more neighbours qualify in the raw and in the residual statistic, and the common motion does not qualify.
- **Local on widespread:** as local, but the common motion qualifies (|c| >= 3 mm and z' >= z_raw against its own record). Its own class; never "cause unknown".
- **Widespread:** the raw statistic exceeds, the common motion qualifies, the residual does not exceed with the same sites.
- **Residual only:** the residual statistic exceeds without the raw statistic at the same sites.
- **Locality not testable:** the raw statistic exceeds and no surround exists.
- **Raw only:** the raw statistic exceeds, a surround exists, none of the above.

Where more than one definition holds, the first in this order applies: widespread, residual only, local on widespread, local, locality not testable, raw only.

No count per unit is fixed or capped.

## 5. Thresholds: two empirical criteria

**Halves.** The units are split by seed into a calibration half and an evaluation half, stratified by the unit's dominant stratum and by development unit (overlapping Cascadia, south-west Japan, Hawaii, central Europe or Boso) or not. The catalogue is the evaluation half. Calibration-half episodes are listed, flagged, and never "cause unknown".

**Masks (metadata only).** A site is masked at (t, D) if, for its own coordinates and the measurement interval padded by 5 days, the firing condition of label 1, 2 or 3 holds, or its record starts or ends within 60 days of the interval (label 7, record-end clause), or it lies in a listed region outside the list's validity period. A (centre, t, D) is masked if the centre or any member of its neighbourhood is masked. Labels 1 to 3 use the same site-and-interval conditions, so a witness on which one of them fires is always inside a mask. Masked exposure and masked episodes are outside both criteria; the episodes are still listed with their labels.

**Provisional universe.** `availability` binds the exposure of every (centre, t, D) with its population, half, unit and mask. r* = 20 / (unmasked exposure of the evaluation half over all populations). r* is fixed there and not recomputed when populations close.

**Criterion 1, slid control (all units).** Every site's series q(t) is computed on its true dates. For a centre, neighbour j is read at t + k_j years: k_j a seeded whole number from -8 to 8 without 0, distinct within the neighbourhood; a year is 365 or 366 days so that the calendar day is kept, rounded to the grid; no wrap-around. Exposure, masks and labels are taken with every site at its own true date. 10 seeded replicates, pooled. Per population and statistic the base threshold is the smallest of 3, 3.5, 4, 4.5, 5, 6, 8 at which (c + 3) / X <= r*, c the pooled count of slid episodes and X the pooled slid exposure. No value qualifies, or X = 0: the population is closed. The raw and the residual statistic are each calibrated to r*, so the slid expectation of their union is up to 2 r* (up to 40 episodes over the evaluation half's exposure); criterion 2 counts raw episodes only. The replicates recombine the same site excursions; the rule is a fixed arithmetic rule for coincidences of independent site noise, not a confidence statement.

**Criterion 2, real dates on the calibration half.** At ladder step s: every base threshold raised by s ladder values; a population that would pass 8, or that fails G2 at that step, is closed at that step. All population closures of a step are applied at once; the balance is checked once after them and again after each unit closure, the unit closures following in the fixed order below. E_cal(s), E_eval(s): the unmasked exposure of the populations open at step s, from the bound table. n(s): the raw episodes of the calibration half, unmasked, on which no gated label fires; a raw episode is an episode whose peak has a raw exceedance. Step s passes if U(n) x E_eval(s) / E_cal(s) <= 20, with U(n) the one-sided 95 % Poisson limit of n used as a fixed allowance (U(0) = 3.00, U(12) = 19.44).
- **Unit share.** If a single unit owns more than max(2, 0.25 n) of the n episodes, that unit is closed: all exceedances with a centre in the unit and the unit's exposure are removed before joining, the components are rebuilt, n is counted again, and the unit is reported. The episodes of a closed unit are still listed, flagged as from a closed unit, and are never "cause unknown". One unit is closed at a time, the one owning the most episodes (ties: the lowest unit id), and the rule is repeated until no unit is above the share. A closed unit stays closed at every step tested afterwards. Reason: a quarter of the count in one of several hundred units is a regional process, not a property the other half shares; left in, it would raise the thresholds everywhere for one region's sake, and it marks the kind of clustering the calibration cannot transfer.
- **Descent.** The strictest step is the highest s at which some population has E_cal(s) > 0 and E_eval(s) > 0; there is none: no catalogue. Steps are tested from the strictest downwards. A step fails by its count, by its balance or by G4. The first step that fails stops the descent; the last step that passed is used. The strictest step fails: no catalogue.
- **Balance.** At the bound exposures the halves must satisfy 0.8 <= E_cal(0) / E_eval(0) <= 1.25 over all populations, otherwise the run stops in `availability`. At every step the same band must hold for E_cal(s) / E_eval(s) after every closure of a population or a unit. A step outside the band, or with E_cal(s) = 0 or E_eval(s) = 0 after a closure, fails whatever its count, and the descent stops there. Within the band the largest passing n is 9 to 16.
- **After the scan,** the share is applied once to the evaluation half: m is the number of its raw, unmasked episodes on which no gated label fires, at the step used; a unit owning more than max(2, 0.25 m) of them is reported as clustered and its episodes are not "cause unknown". Nothing is removed and nothing is repeated.

**What the criteria are.** Fixed empirical rules, reported with their counts. They give no guaranteed bound for the evaluation half (design note).

**Exposure** [V: coordinates and record ends before 2019; span-based over-estimate, before masks, per duration]: 12,449 centres; 35,762, 73,011, 21,502 and 6,538 centre-years in the four strata.

**Quoted:** per population and statistic the base threshold, c, X; the slid episodes by class and label, including their count of "cause unknown"; per step tested n, U(n), E_cal, E_eval, closed units and populations; the step used; masked exposure by 10-degree cell, by 5-year epoch and by half.

## 6. Labels

Computed for every episode of every class, independent of each other, on the witnesses of all exceedances of the episode. States: fires; accounts for it; does not fire; not testable. **Removal test:** the named stations or sites are dropped and every remaining witness is tried as a centre at the same (t, D); "accounts for it" if none exceeds and at least one still has 3 measured sites; "not testable" if none has 3 measured sites.

1. **Co-seismic** (mask; test gated by G6). Fires: a ComCat event M >= 5 with origin inside the padded measurement interval and within r(M) = 10^(0.5 M - 0.79) km of a witness. With a GCMT match: Okada offsets through the same measurement, the nodal plane with the smaller residual (disclosed: favours a match); accounts if the slope of observed on predicted is in [0.5, 2] and the residual d3 is under 0.5 d3.
2. **Post-seismic** (mask). Fires: M >= 6.5 within 2 r(M) of a witness, origin from 365 d (M < 7.5) or 1095 d before the padded interval to its start.
3. **Listed slow slip or volcanic** (mask). Fires: a listed slow-slip entry whose interval [start - 5 d, end + 5 d] overlaps the padded measurement interval at all, at a witness within the entry's patch plus 50 km (the T021 strict rule, which asks the entry to cover half of the interval, would miss every event shorter than 28 to 50 days and is not used); or an eruption within 30 km of a witness starting from 365 d before the padded interval to its end. Not testable inside a listed region outside the list's validity period.
4. **Logged step** (gated). Fires: an NGL code-1 step at a station of a witness inside the measurement interval. Removal test on those stations.
5. **Asynchronous steps** (gated). Fires: at 2 or more witnesses at least 80 % of the offset falls within 3 days, anywhere in the measurement interval, and those days differ by more than 3 days. Not testable with fewer than 2 witnesses with daily data.
6. **Colocated disagreement** (gated). Fires: a witness with 2 or more stations whose offsets differ by more than 3 mm. Removal test on the site.
7. **Edge or gap.** Gap clause (gated): a witness with under 80 % valid days in a window; removal test. Record-end clause: mask.
8. **Loading** (gated). Fires: the predicted d3 (NTAL + NTOL + HYDL through the same measurement) is at least 0.3 d3. Test: the prediction subtracted at all sites and the surround, measured again. Not testable if a prediction is missing at any witness or for the dates.
9. **Seasonal recurrence** (gated). Fires: the centring removed at least half of the uncentred d3, or the neighbourhood has A >= 0.7 within 30 days of the same day of the year in 2 or more other years. Not testable with fewer than 3 other years.
10. **Busy date** (no gate; after the scan). Fires: episodes start in the same 10-day slot in at least 10 units of at least 3 different 10-degree cells, and the slot's count exceeds the 99.5th percentile over all slots.
11. **Made by centring** (gated). Fires: at 2 or more witnesses the subtracted same-season median is at least half as large as the centred offset.

**Slid-control episodes.** Every label is evaluated with each witness at its own true date and place. Label 10 is not applied.

**Summary per episode.** Every label with its state. **Any firing label, of any kind, excludes "cause unknown".** "Cause unknown": an episode of class local, in the evaluation half, unmasked, in a unit not reported as clustered; labels 4 to 9 and 11 testable and not firing; label 10 not firing; no gated label disabled. Otherwise "no label fires; not testable: [list]". A failed G6 disables the co-seismic test only.

## 7. Order, controls and gates

**Order.** `inputs` -> `availability` -> `bind` -> `controls` -> base thresholds and gates per step -> `calibration` (real dates, calibration half; the labels of section 6 except label 10 are evaluated on the calibration-half episodes at each step tested, so that n and the unit closures can be computed) -> `scan` (evaluation half) -> labels of the evaluation half, label 10 on both halves. No control or gate uses a real-date outcome, with two exceptions. (a) Injections are added to real series; real motion at the target centre within 10 days of t0 enters the kept, class and label shares and counts against the gate. (b) E reads real offsets at centres with predicted d3 of at least 10 mm within 10 days of the origin; these are inside the label-1 mask, the code asserts it, and items that are not are dropped and counted. Item pools are drawn from unmasked exposure. No unmasked real date of the evaluation half is otherwise evaluated before the step is frozen.

**Availability.** Masks of values (windows, centring, scatter, surround) and the masks of section 5. No offset value is written. Bound: the halves; the exposure table; r*; the control item list; the minimum denominators.

**Kept and matched.** A control item has a target centre and a date t0. It is **kept** at a step if the raw statistic exceeds at the target centre at a grid time within 10 days of t0, at any duration, at that step's thresholds. An earthquake of E is kept if this holds at any centre with predicted d3 at or above the stated value, with t0 the origin day.

**Minimum denominators.** Per population: 200 paired injections per amplitude; 100 items per artefact class. Per gated label: 100 positive-control items. Overall: 30 eligible earthquakes, 20 of them with predicted d3 >= 20 mm. I, C and L items are drawn without replacement from the unmasked (centre, t, D) of their population; C8 uses at least 30 different neighbourhoods and 30 different vectors per population, its items spread evenly over them. If a reservoir holds fewer distinct items than the number asked, all of them are used, the shortfall is reported, and every share and interval of section 8 uses the distinct count. A set whose distinct count is below its number is "not evaluable" and its gate counts as failed. A share conditional on kept items needs 20 kept items; below that the rule stated with the gate applies.

**Controls** (opaque ids from a seeded permutation, interleaved; computed at every ladder value; all units).
- **N, slid control** (section 5).
- **I, paired injections:** thrust and strike-slip sources of the T022 mix scaled to d3 = 3, 5, 7, 10, 14, 20, 40 mm at the third site; steps and ramps of 7, 20, 40 days; added to the daily series before every step of section 3.
- **C1, single-station step:** 10 to 40 mm at one station.
- **C2, partial campaign:** independent vectors of 5 to 30 mm at 3 sites of a neighbourhood on different days within 30 days.
- **C3, regional translation:** 5 to 20 mm on every site within 800 km.
- **C4, surround only:** 5 to 20 mm on the surround sites of one half-plane, nothing in the neighbourhood.
- **C5, translation of 150 to 300 km radius:** reported by class and label; no gate.
- **C6, C7:** an injection beside a gap; an injection with one of the three sites missing.
- **C8, decaying transient:** a logarithmic transient of 20 to 100 mm over 3 years from a date T0 on all sites of a neighbourhood; items at the grid times of the 2 years before T0.
- **L, label positive controls.** Each is a three-site injected step of 20 to 40 mm that is kept by itself, plus the label's cause: a matching step entry at one of the three sites (4); C2 (5); at a neighbourhood with a multi-station site among the three, a further 5 to 15 mm at one station of that site (6); C6 (7, gap clause); the same offset, scaled by 0.5 to 1, added to the loading prediction of the three sites on the same days (8); for half of the items of (9) a step of 50 to 80 mm with 0.55 to 0.7 of it repeated at the same day of the year in every other year within 5 years, for the other half the 20 to 40 mm step repeated in exactly 2 other years at a neighbourhood with at least 5 other years in season; C8 (11). Labels 6, 8 and 9 stay gated: each has a positive control that can be kept, so none is turned into an ungated context label. Disclosed: the control of label 8 tests the label's arithmetic on a synthetic prediction, not whether the loading models predict real offsets.
- **E, earthquake recall:** every declustered M >= 6 event with predicted d3 >= 10 mm at three sites of a neighbourhood with values.

**Gates** (evaluated at every step).
- G2 (I): share kept at d3 = 10 mm at least 0.5 per population, otherwise the population is marked "not sensitive at the cm scale"; under 0.5 at 20 mm: closed at that step.
- G3 (C3, C4): at most 0.02 of the items kept and classed local; at least 0.9 of the kept C3 items classed widespread or local on widespread (fewer than 20 kept: met). Fail: the class local and "cause unknown" are not issued.
- G4 (C1): at most 0.01 kept. Fail: that step fails, and only that step: the descent stops there as at any failing step, and the steps that passed before it stand. G4 fails at the strictest step: no catalogue.
- G5 (per gated label). Positive rule, labels 4 to 9: the label fires on at least 0.8 of its kept positive-control items (fewer than 20 kept: failed). Positive rule, label 11, in place of the former: 20 or more C8 items kept before T0: at least 0.9 of them carry the label; fewer than 20 kept and a kept share of at most 0.02: met; fewer than 20 kept and a larger share: failed. False-fire rule, labels 5, 6, 8, 9 and 11: the label fires on at most 0.1 of the kept I items with d3 >= 10 mm, pooled over the open populations; fewer than 20 such items: failed; real background at those dates counts against the label. Labels 4 and 7 read entries and data gaps and have no false-fire rule. A label passes G5 if every rule that applies to it is met. Fail: the label is disabled, does not subtract in section 5, and "cause unknown" is not issued.
- G6 (E): at least 0.7 kept at predicted d3 >= 20 mm; of the kept with a GCMT match, the test accounts for at least half (fewer than 20 such: failed). Fail: the co-seismic test is disabled.

Tasks over the time limit (3600 s): an N, C1, C3, C4 or C8 item counts against its gate; an I, L or E item as not kept or not fired. Any other error in a task is a code error and stops the run; it is not counted as an item failure.

## 8. Statements

- Per episode: dates, witnesses, population, half, masked or not, class, d3, peak A, direction coherence, every label with its state, the summary of section 6.
- For the catalogue: the three weaknesses of the design note, in words; the step used and the counts of section 5.
- Per population: open or closed and why; thresholds; real and slid counts by class and label side by side, "cause unknown" included.
- Per unit: counts by class beside the unit's slid-control count; closed and clustered units; units with no episode.
- With every use of the catalogue: the shares of G2 to G6 with exact 95 % intervals, the share of injections kept by d3 and duration, the gates that failed, the masked exposure by region, epoch and half.
- The cross-match with the T021 episodes (data before 2019), in both directions, descriptive. Two episodes match if their time spans overlap and any site of the one's footprint lies within 100 km of any site of the other's.
- No bound on accidental episodes, no false-discovery rate, no significance of a single episode, no rate of phenomena, no upper limit. The words "detection" and "candidate" are not used. An episode with "cause unknown" is a reason for a separate registered test on other evidence, not a finding.
- If the run ends without a catalogue, the control results and the failed rule are the result.

## 9. What the catalogue does not cover

More than a small number of unknown episodes (the largest count that passes the calibration is 9 to 16; the evaluation half's own count is not capped by it); masked exposure; closed populations and units; offsets under 5 mm; pulses that return within the windows; vertical motion (a later registration with its own calibration); sites without two neighbours 10 to 100 km away; changes slower than about two months; times without 3 other years in season or without 150 scatter values; very active sites, whose own offsets raise their scatter and tail factor. An unlogged equipment change at three neighbouring sites on the same day is kept and stays unlabelled.

## 10. Run time

Four workers per machine. Benchmark [V `benchmark.md` of the build]: three dense development cores and one sparse core, data before 2019 through the locked loader, four workers at once. A dense core took 1,059 to 1,304 s (about 1,200 s), the sparse core 28 s; a cold control item 13 to 24 s; peak resident memory of the four workers 1.2 to 1.4 GB; the whole table an estimated 0.6 GB. Scaled to the whole record (factor 1.63 on the data before 2019) with 10 slid replicates, on the benchmark machine: 67 h in total (item controls 33.7 h, earthquake recall 0.1 h, slid control 23.8 h, calibration 6.0 h in the worst case, availability 1.7 h, scan 1.7 h). Reading the loading predictions adds about 1 h to each stage that loads the field (estimated from the parsing rate, not measured), 71 h in all.

**Fast path.** A control item reuses the unchanged measurements of the field. Reuse ends where the injection reaches: a target time whose same-season sample within 4 years contains a changed vector gets its centring, scatter and tail factor recomputed, and for C3 to C5 and wide I sources the surround, the common motion and the residual are recomputed. The results are identical to the full computation; a test shows it.

**Laziness.** Unsharded, the calibration computes the real-date outcomes of a step only when the descent reaches it; sharded, it computes every ladder step (the worst case above). The item controls and the slid control do not depend on the step.

**Bounds.** Stage estimates on the benchmark machine, as in `estimate_hours` of the settings: availability 2.7 h; controls (items, recall and slid control) 58.6 h; thresholds and gates 0.5 h; calibration 7.0 h; scan 2.7 h. The run is split over two machines of different speed. Before the run each machine runs the same short benchmark; its speed relative to the benchmark machine and the shard weights are recorded in `prereg/T026_inputs.json`. For each stage and machine: bound = estimate x shard share / measured relative speed x 1.5, with shard share 1 for a stage run on one machine. A stage or shard that exceeds twice its bound stops the run; nothing is dropped to save time.

## 11. Implementation and registration

Code: `scripts/lineA_T026.py` (runner), `src/faultline/release.py` (section 2), `src/faultline/catalogue.py`; tests `tests/test_release.py`, `tests/test_catalogue_T026.py` on synthetic fields, including: an injected offset does not enter its own scatter; the surround never contains a neighbourhood site; a surround-only motion yields no local episode; a logged step at a qualifying centre fires label 4 whatever the neighbours' q; a witness inside a label-1 radius masks the centre; no episode crosses a half or a mask; the slid control reads each neighbour, its masks and its labels at the shifted date; the descent stops at the first failure; each release refusal; no file outside T026 reaches the T026 cache.

Prerequisites per step (each step also checks that the tree is clean and that the committed files below match their hashes):

| Step | Needs | Writes |
|---|---|---|
| `inputs` | committed and pushed: this file, the code, the settings, the follow-up file to `prereg/lineB_split.md` | `prereg/T026_inputs.json` (hashes of all of these, of every loaded module, of the input files and manifests; the release end) |
| `availability` | committed and pushed: `T026_inputs.json` | availability, mask and exposure tables (run folder) |
| `bind` | committed and pushed: `T026_inputs.json`; the availability tables in the run folder | `prereg/T026_binding.json` (hashes of those tables, the halves, r*, the control item list, the minimum denominators) |
| `controls` | committed and pushed: `T026_binding.json` | control results per ladder value, hashed into the run record |
| thresholds and gates | the run record up to `controls`, verified in the run folder | base thresholds and gate results per step, hashed into the run record |
| `calibration` | the run record so far, verified in the run folder | step used, closed units, thresholds; hashed into the run record |
| `scan` | the run record so far, verified in the run folder | the catalogue |

The run record is a hash chain in the run folder, starting from the hash of `T026_binding.json`; it is not committed during the run, and a step verifies the chain before it starts. Only `T026_inputs.json` and `T026_binding.json` are committed and pushed during the run; the run record and the result tables are committed after `scan`. No per-item output is read by a person before the coded summary of its step exists.

**Shards.** `controls` (item controls and slid control), `calibration` and `scan` may run as shards on two machines in parallel: `lineA_T026.py <controls|calibration|scan> --shard k/n --weights a,b --machine X`, then `lineA_T026.py merge <stage> --of n`. Before `inputs`, each machine runs `lineA_T026.py speed --machine A|B` (a fixed benchmark on data before 2019 through the locked loader), which writes `experiments/T026/speed_<label>.json` with the label, the first 12 hex digits of the SHA-256 of the host name, the CPU, the library versions and the relative speed; both files are committed before `inputs`, which binds them and sets the weights to 100 x speed. Shards and `merge` refuse a machine, weights or library versions that differ from `T026_inputs.json`. The BLAS core is pinned (`OPENBLAS_CORETYPE=Haswell`) on both machines. The partition is deterministic: a seeded sha256 of the item id (controls) or of the unit (calibration, scan), cut at the cumulative weights; the weights are recorded in `prereg/T026_inputs.json` and in each shard. Each shard records the commit, the hash of `T026_binding.json` and its position in the hash chain. `merge` verifies that all shards come from the same commit, binding and weights and that their coverage is complete and disjoint, combines them into exactly what the unsharded step would have written, and only then extends the hash chain. The statistics are unchanged.

Seeds, the injection design and all thresholds of sections 3 to 7 are in the settings file. Where this text and the settings differ, this text holds.

## 12. Fallback

If the whole-record run cannot be registered, the same rules apply to data before 2019 through the locked loader, without `release.py`, registered as its own file.

## 13. Amendment 2 (2026-12-22): memory, resume; before any control result

**Reason.** The first controls shard of machine A stopped after 2.5 h because the machine ran out of memory. The shard of machine B had been refused at its start. No control result was written, printed or seen. This amendment changes how the run is executed, not what it computes: sites, windows, classes, thresholds, labels, controls, gates, seeds and the order of the steps are unchanged. On data before 2019 the old and the new code give byte-identical results.

**Execution (replaces "Four workers per machine" in section 10).** One to four workers, chosen by the free memory, which leave a reserve for other programs; one BLAS thread per worker. The number of workers does not affect the result. Items are computed in regional order and stored in the order of the plan. Finished blocks are saved; the same command continues after them if commit, registration files, machine, weights, libraries and chain position are the same, and is refused otherwise. A damaged block is computed again.

**Errors.** A block that ends by lack of memory or a lost worker process is repeated for its unfinished jobs. A file action that fails for lack of memory, because another program holds the file, or by a refusal is repeated with all checks. Both a limited number of times. Any other error is a code error and stops the run, as before.

**Time.** Waiting for memory does not count towards the bound of a stage. The bound applies to each started process, so a resumed stage may take longer in total than section 10 allows. A stage that was stopped by its bound is not restarted automatically; the cause is found first, and continuing is recorded in the decision log.

**Released values on disk (adds to section 2).** The shared arrays and the saved blocks of the long stages lie under `D:/Faultline/derived/T026/work/`. They are written and read only through guarded functions of `src/faultline/release.py`, with the refusals of section 2, and are deleted at the end of the stage; a stage that is not continued leaves them there.

**Availability tables kept.** The tables were made from the commit 09d8f32 and bound in 9e3457e (`availability.json` sha256 a70b842e88e1cc1788362622f8d2216e03f30e40c12774ccfb2cf6e53b509e03, `rows.npz` sha256 5bb3671df32a9d30aa0497c30444810acee593fb31e25d4e80cbc5e6663bb4eb). They are not computed again: no function that `availability` uses has changed. The code does not check from which commit the tables come; this paragraph is the record. The steps `speed`, `inputs` and `bind` are repeated. The earlier `T026_inputs.json` and `T026_binding.json` stay in the history. The new files must equal them in the hashes of the input data, the release end, the station counts, the halves, r*, the control items and the minimum denominators; the comparison is recorded in the decision log before the controls start. Shard weights may differ; they only split the work.

**Correction to section 7.** The limit of 3600 s per task is withdrawn. The registered code never had it, because a result must not depend on the speed of a machine (D040). No item is counted as failed because of its duration.

## 14. Amendment 3 (2026-12-23): two injected controls corrected; after the first control results, before any unmasked real-date result

**What had been seen.** The first complete control run (code f15b276) was finished and its thresholds and gates were computed. The share of injections kept, the gate counts and the outcomes of the control items were read. The calibration was started on both machines and stopped during its preparation (machine B after one minute), when the first flaw below was found. No block of it had been computed, and no outcome at an unmasked real date was written, printed or seen. The two corrections are therefore made with knowledge of the control results and without knowledge of any unmasked real-date result. The results of the earthquake items (E), real offsets at masked dates (section 7, exception b), were among those read.

**Flaw 1, strike-slip injections (I).** The source was centred exactly under the target centre. On the surface above the middle of a vertical strike-slip fault the horizontal displacement is zero. The item is scaled at the third-largest site and is kept only if the target centre itself exceeds, so these items could not be kept by design. At step 0, 595 of 600 thrust items of 40 mm were kept in the populations of density strata 1 and 2 counted together, and 13 of 600 strike-slip items. The two types are half of the items each, so the share kept was capped near 0.5, the limit of G2.
*Correction:* the strike-slip source lies one centroid depth to the side of the centre, perpendicular to its strike, where its horizontal motion is about 0.7 of its largest (0.68, 0.74 and 0.74 for the three sizes). The seeds, strikes, sizes, ramps and the scaling at the third site are unchanged. The thrust source, whose motion does not vanish above its middle, is unchanged.
*Consequence for reading G2:* the share kept describes sources that move the target centre strongly. It is not the share for a source at an arbitrary place.

**Flaw 2, C8 (positive control of label 11).** C8 asks whether a transient that starts after a date makes an apparent offset at that date through the same-season centring. The items could lie as little as one grid step before the onset T0, and only the grid time was required to precede it. The measurement interval, up to 55 days on either side, then contained the transient itself. At step 0, 69 items of the open populations were kept. All of them started less than 55 days before T0; no item farther from the onset was kept. Label 11 rightly stayed silent for most of them, because they measured real injected motion, and G5 counted this as a failure (3 of 69).
*Correction:* the onset is 65 days later than the one in the item list (setting `transient_lead`), so that every measurement interval of an item, within the matching tolerance and at every duration, ends before the onset. An interval that would reach it is refused by the code. The items now lie 70 to 795 days before the onset, in place of the 2 years of section 7. The item list, the seeds and the rules of G5 are unchanged.
*Disclosure:* in the first run G5 failed for label 11 at every step, so "cause unknown" could not have been issued. The first run already shows what the corrected control will probably give: few or no kept items, which the rule for a kept share of at most 0.02 counts as met. That rule was registered before the first run. If label 11 passes in this way, C8 shows that the centring rarely makes an exceedance of this kind. It does not show that label 11 recognises one, and the catalogue says so. Evidence that the label fires on its intended cause comes only from L9: it fired on 205 of 205 kept items of the annual kind (step 0, six base populations), which tests its arithmetic. A label 11 that passes G5 also subtracts episodes from the count n(s) of section 5, which makes the calibration easier to pass. The number of calibration episodes subtracted by label 11 alone (raw, unmasked, unit not closed, label 11 the only enabled label that fires) is therefore reported beside n(s) at the step used.

**Foreseeable effects on other gates.** The results of the other items do not change, but the gates that pool over the open populations do. Three of six base populations were open at step 0 of the first run (20/2, 50/1, 6/2). With the corrected I items probably all six open. Counted from the first run over all six (four at step 6, where 20/2 and 6/2 have left the ladder):
- False-fire rule of label 11: the label fires on 0.130, 0.125, 0.116, 0.111, 0.102, 0.087 and 0.095 of the kept thrust items of 10 mm or more at steps 0 to 6 (303 of 2322 at step 0). The limit is 0.1; the first run gave 116 of 1171 (0.099) with three populations. Label 11 will therefore probably be disabled at steps 0 to 4, now by this rule, and "cause unknown" not be issued there. The limit is not changed.
- G6: in the first run it failed by its test part at step 0 (32 of 69) and by its recall part at steps 1 to 4 (47 of 56 kept at step 0, 24 or fewer after it), where the test part was met (18 of 35 at step 1). With all six populations open the test part gives 28 of 71 at step 0 and less than one half at every step, so G6 will probably fail again, by its test part.

**Remark on G3.** C4 moves only the surround and leaves the raw offsets of the neighbourhood as they are, while "kept" asks for a raw exceedance. The part of G3 that concerns C4 holds by construction and is no evidence.

**Not changed.** All other controls, all thresholds, limits, gates, minimum denominators, seeds, masks and labels. G6 failed in the first run: at step 0 the co-seismic test accounted for 32 of 69 kept earthquakes in the open populations, with a limit of one half. No flaw of its design was found, and it is not altered. The base thresholds come from the slid control, which is not affected.

**Repeated steps.** `inputs`, `bind` and `controls` with everything after it. The availability tables with the hashes of section 13 are kept: no function that `availability` uses has changed. All control items are computed again, not only the corrected ones. The items other than strike-slip I and C8 must give the same results as in the first run; the comparison is made and recorded before the calibration starts, and a difference stops the run. The first control results are kept and reported with their hashes: `controls.json` d36eb0ad090edbe7bca4e9f83512c5d7a813cd4df6cad1a62449b356a10242b5, `thresholds.json` f68c2bed5befff649a4515318b5eae418f31f9b902fac1b1b433b11a4da93a0e.

**No further change after the repeated controls.** Whatever the gates give then, the rules stand as registered.
