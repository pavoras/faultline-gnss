# Pre-registration T022: detection limit of detector P in station units

Registered 2026-12-18. The commit that adds this file together with `prereg/T022_inputs.json` is its timestamp. Runner `scripts/lineA_T022.py`, driver `experiments/T022/run_all.py`, design file `experiments/T022/design.json`. The inputs file records the SHA-256 of this file, of the runner, of the T021 stage-B module it imports, of the driver, of every loaded module of `scripts/` and `src/`, of P's frozen modules, of the accelerated kernels and their comparison, and of every input file (design, T021 tile table, T021 stage-B design, T021 stage-A results, station quality table, T021 inputs file); the runner refuses a registered tile unless all of them match and the working tree is clean and pushed. Decision entry: D031 in `log/DECISIONS.md`. Nothing in this file was derived from data dated 2019-01-01 or later.

## 1. Purpose and what is not changed

T022 measures how large a slow-slip transient must be, in displacement at the stations, for detector P to place it in the high-support class. P is Line A variant P, frozen at `2a2c17d` (D025), run in the accelerated implementation of `prereg/T021_execution.md` (D029). T022 is a measurement, not a test of a hypothesis about any phenomenon.

Taken unchanged from T021 (`prereg/T021_global_census.md` section 9.1, `prereg/T021_amendment1.md`):
- **Detector and stage A:** the detector and its settings; the T021 stage-A results and coverage flags, which are read and not recomputed.
- **Sources:**
  - models: Okada rectangle for thrust and strike-slip, Mogi point source;
  - the three footprints and their geometry (9.1.1);
  - time function: the linear ramp from 0 at onset to 1 at onset + duration, permanent after the ramp.
- **Sets around each source, defined on the physical source and relative to its unit-slip peak displacement (as registered in T021; see section 3):**
  - touched set: at least 1 % of the peak, within 700 km;
  - near set: the 10 % contour;
  - core stations: at least 25 % of the largest station displacement.
- **Placement and onset window:**
  - the centre lies within 10 km of a core station that is at least 100 km inside the core and has at least 3 years of data, weighted by onset-window length;
  - the onset window runs from max(first + 730, grid origin + 730) to min(end, 2019-01-01) - duration - 180 d.
- **Scoring (9.1.3 items 1 to 6 and 8):** the paired baseline; the changed-member rule; the hit rule; distinct episodes; attribution; the outcomes recovered, high_own and surviving, with their borrowed variants.
- **Sparse rule (9.1.2):** n = clip(floor(K/5), 2, 6) injections per run, onsets at least 365 d apart, no shared near set.
- **Fit machinery:**
  - ridge 1e-3;
  - tile-cluster bootstrap with B = 1000;
  - per-tile offset fit with 200 draws, with the fixes of amendment 1 (step halving, percentiles over infinite draws, a non-converged draw counts as +inf);
  - the censoring rule.
- **Implementation check:** the frozen-against-accelerated comparison before each tile (`prereg/T021_execution.md`).

Changed (reasons in D031):
- the amplitude unit and its cap;
- the disturbed-run rule;
- the tiles and their classes;
- the durations, ladder and rotation;
- the occupancy pre-screen;
- packing, with a solo arm;
- the fit strata;
- the chain check;
- the reading rules.

## 2. Hold-out and data

- **Data:** only data before 2019-01-01, read through the lock loader (`lock.load_station_prelock`), as in T021.
  - Every onset window ends at least 180 d plus the duration before 2019-01-01.
  - The runner's run limit is the lock (`lock.LOCK_MJD`). Beyond the station series read through the lock loader, it reads only the T021 tile table, the T021 stage-B design file, the T021 stage-A results file and the station quality table.
  - It stores its new pre-ranking statistics under its own run folder.
- **Never opened:** the hold-out earthquake list, any locked file, and any data dated 2019-01-01 or later.
- **Station spans:** `read_station_spans` uses only the pre-lock columns and caps the last day at the module limit (default 2018-01-01). The T022 runner therefore loads the station table with the limit set to the lock (2019-01-01) and refuses any span end after the lock; tests assert both.
- **Data version:** the T021 data version (manifests in the T021 inputs file), bound again through the SHA-256 of the T021 inputs file in the T022 inputs file.

## 3. Amplitude at the stations (d3 over sites)

- **Sites.** Co-located stations are merged into one site, as the network stage does (site value = median of its stations). A site **has data** for an injection if its stations have daily solutions on at least 50 % of the days in [t0 - 30, t1 + 30], counted from the daily files read through the lock loader. Here t1 = t0 + duration.
- **Definition (primary).**
  - Prediction: the static horizontal displacement at the end of the ramp, at every site that has data and lies in the touched set (at least 1 % of the unit peak, within 700 km), so only sites that actually receive the signal.
  - d3 is the value at rank 3 (largest first).
  - The station-level d3 of the earthquake control (T021 section 19.2.1; stations counted separately) is recorded for the bridge in section 8. It is not used for fitting.
- **Two normalisations.** Each injection carries two numbers:
  - the unit-slip peak, which defines the touched set, the near set and the core stations exactly as in T021. The sets, the sparse rule and the touched-station count (and with it the run time) are therefore those of T021 for the same source.
  - the unit-slip d3, which scales the signal: amplitude = rung / (unit-slip d3), in units of slip. The written series carry amplitude x f(t) x u with that scale.
  - **Test:** the d3 of the series actually written equals the rung (to 1e-9 relative).
- **Cap and redraw.**
  - A draw is rejected if fewer than 3 sites with data lie in the touched set.
  - A draw is also rejected if the scaled source peak exceeds 20 times the rung (d3 below 5 % of the peak).
  - A rejected draw is redrawn: centre, onset, strike, and rake where random; at most 50 draws, from a seeded stream per injection. After 50 rejections the injection is dropped, counted per cell, and not replaced (this unbalances the rotation slightly; the counts are reported).
  - The rejected share per stratum, rung, mechanism and footprint is reported as "placement not sampled by three sites". It is part of what P cannot be credited with, and every statement carries it, like the occupied share. The cap keeps metre-scale offsets at the first sites from being credited to a small d3.
- **Recorded per injection (not fitted, except in the secondary fits):**
  - the scaled source peak;
  - d1, d2 and d3 over sites;
  - d3 over stations, and d3 in 3-D over sites;
  - d8 over sites;
  - the number of sites with |u| >= 1, 2 and 5 mm;
  - the touched-station count.
- **Ladder (mm of d3).** 1, 2, 3, 4, 5, 6.5, 8, 10, 13, 20, 32, 64.
  - Nine rungs lie in 2 to 20 mm.
  - Thirds: low {1, 2, 3, 4}, mid {5, 6.5, 8, 10}, high {13, 20, 32, 64}.
  - Halves: lower {1, 2, 3, 4, 5, 6.5}, upper {8, 10, 13, 20, 32, 64}.
  - The ladder is fixed and is not extended after results are seen. The cap is a ratio and does not depend on the rung; the rejected share is reported per stratum, mechanism and footprint (and per rung, as a check that the shares are equal).
- **Zero-amplitude injections:** 4 per tile.

## 4. Design cells and rotation

- **Duration:** 3, 7, 14 and 30 d. 7 and 14 d match census lags. 30 d is a weeks-long ramp, of which the kernel keeps only about lag/T.
- **Mechanism:**
  - thrust: dip 15, rake 90;
  - strike-slip: dip 90, rake 0 or 180 at random;
  - Mogi.
  - Strike is uniform. Mogi is kept out of the slow-slip statement (section 8).
- **Footprint (nuisance):** small, medium or large as in T021. For cell (duration index d, mechanism index m) on tile j, the footprint is (d + m + j) mod 3.
- **Rungs:** each tile has 12 cells (4 durations x 3 mechanisms).
  - **S1 and S2 (8 tiles each):** each cell gets one rung from each third; the rung inside a third is (cell index + j) mod 4. Two full rotations: every cell sees every rung twice. Per tile: 36 nonzero and 4 zero injections.
  - **S3 and S4 (6 tiles each):** each cell gets one rung from each half; the rung inside a half is (cell index + j) mod 6. One full rotation: every cell sees every rung once. Per tile: 24 nonzero and 4 zero injections.
- **Aliasing:** the footprint rotation (period 3) and the rung rotation (period 4 or 6) leave footprint and rung partly aliased inside a cell. The fit has main effects only, so this is acceptable.
- **Season:** the summer dummy as in T021, not designed, recorded.

## 5. Tiles and tile classes

- **Strata (known before the run, from what the detector sees):**
  - S1: sparse (fewer than 50 stations counted), K = 10;
  - S2: K = 10, 50 or more stations counted;
  - S3: K = 11 to 40;
  - S4: K > 40.
  - Latitude is recorded, not a stratum.
- **Development tiles.** A tile is a development tile if its extended box overlaps a region on which P was developed: the tuning regions Cascadia, SW Japan, Hawaii and central Europe, and Boso (which shaped the detector). Development tiles are excluded from the draw on purpose, and their count is reported. The other regions not blind to the detector's development (the T020 regions and the central US control) are not development regions and stay eligible.
- **Measurable:** a run tile that is covered at one or more census lags in T021 stage A and has at least 5 placement centres.
- **Classes of the 352 run tiles** (from the T021 tile table and stage-A results; recorded in the design file):

  | Class | S1 | S2 | S3 | S4 | All |
  |---|---|---|---|---|---|
  | Blind: covered at no census lag | | | | | 108 |
  | Covered, not measurable by this design (fewer than 5 centres) | 65 | 36 | 11 | 3 | 115 |
  | Measurable development tiles (not sampled) | 0 | 0 | 7 | 15 | 22 |
  | **Population**: measurable, not development | 20 | 42 | 29 | 16 | 107 |
  | Of these, fresh (not a T021 stage-B tile), i.e. drawable | 17 | 36 | 26 | 16 | 95 |

  - The 108 blind tiles are all K = 10. The census rule removes them at every lag, so P cannot report an episode there; no limit is defined.
  - The 115 covered-but-not-measurable tiles are the worst-instrumented of their strata. T022 says nothing about them; they are not "below the limit".
  - Every statement of section 11 is made for the population (107 of 352 run tiles) or a part of it, and is also stated as a share of the 352.
- **Draw.**
  - Order: in each stratum, the drawable tiles are ordered by a hash of (SEED_T022, "tile", tile id), with SEED_T022 = 22022.
  - Number taken: S1 8, S2 8, S3 6, S4 6 (28 tiles). No T021 stage-B tile is in T022.
  - Drawn (in the design file): S1 b04_009, b18_046, b09_029, b19_025, b16_030, b16_036, b11_050, b09_028; S2 b18_012, b19_041, b24_004, b23_023, b23_012, b09_043, b17_019, b08_043; S3 b22_009, b25_002, b22_014, b22_026, b26_013, b20_010; S4 b20_013, b22_013, b22_010, b21_009, b20_012, b22_008.
  - Recorded per tile: the covered lag count. A tile covered at fewer than three lags cannot reach the class through the three-lag path, and this is part of what is measured.

## 6. Running order, pre-screen, packing and solo arm

1. **Design file.** Written before registration from metadata only (tile table, T021 stage-A results, T021 stage-B design, station metadata): tile classes, the draw, the run order, the control tiles, and for every tile its injections (cell, rung, role) and settings. It reads no series. Its SHA-256 is in the inputs file.
2. **Baselines.** A baseline run of every drawn tile, as in T021. It must reproduce the tile's T021 stage-A episodes, or the run stops.
   - For disk space the station output of a baseline is deleted after it, and rebuilt before the tile's injected runs. The rebuilt baseline must give the same ranking and member values as the first one, or the tile stops.
3. **Schedule per tile (after the tile's baseline).**
   - Every injection is placed by seeded draws that pass the cap of section 3 and the occupancy pre-screen. The pre-screen rejects a draw that would be occupied in the T021 sense (9.1.3 item 6) against the tile's own baseline. It uses the baseline only, never an injected run.
   - Both rejections share the 50-draw limit. An injection occupied at every passing draw is placed at its first passing draw, scored, reported and left out of the fits.
   - The occupied share (rejected draws) per tile and stratum is reported and carried in every statement: the limits hold for unoccupied places and times, as T021's did.
   - The schedule is a deterministic function of the design file, the seed and the baseline. After all schedules exist, `plan` writes their SHA-256, the run-time estimate and the pre-run rule of section 10 to `plan.json` before any injected run.
4. **Packing.**
   - The injections of a run come from the same ladder third.
   - Zero injections are packed with high-third injections. They therefore measure lending by a strong, distant companion only.
   - The largest companion rung is recorded for every injection.
   - Injections per run follow from each tile's K by the sparse rule.
5. **Solo arm (S1 and S2).** In each tile the first mid-third thrust or strike-slip injection in design order is run once more, alone (16 solo runs). Comparing solo and packed outcomes shows whether packing (slot competition, refit) moves recovery. The comparison is descriptive.
6. **Zero-check run.** In each tile a copy of the first placed zero injection is run alone (28 runs), for check (c) of section 9.
7. **Order of the work.**
   - Injected runs and control runs go tile by tile, interleaved over strata in draw order (S1-1, S2-1, S3-1, S4-1, S1-2, ...).
   - No score is computed before all injected runs are done.
   - Hard stop: 30 h of wall-clock time after the first injected run; the clock keeps running through an interruption. A tile unfinished at the hard stop is dropped whole, together with all later tiles, and listed.
   - A stratum left with fewer than 6 completed tiles is "described, no label" (section 11).

## 7. Disturbed runs (changed rule)

**Primary: no injection is left out for disturbance.** The fits use every nonzero, unoccupied injection of every completed run. A run is left out only for a technical failure, decided before scoring:
- a non-zero exit;
- missing stream output;
- non-finite values in its network-stage output;
- a processed-station count different from the touched count;
- or a failed signal-presence check (section 9).

Such a run is rerun once; after a second failure it is reported and left out.

**Diagnostic (reported, not used in the primary fit): value disturbance v.**
- Unrelated members are, as in T021, the baseline members whose span is more than 90 d from every injection window of the run.
- For each of them, the network-stage statistic at its own site and days in the injected run is compared with the baseline, before the top-K cut.
- v is the share whose peak value changed by more than 1 % or whose candidate no longer exists.
- A member that keeps its value but falls below the top-K cut is counted as displaced, not disturbed.
- The T021 kept share is also reported.
- A secondary fit leaves out runs with v > 0.05.

**Why this choice.**
- **T021's rule measured the injection's own success.** It flagged a run that kept less than 0.95 of its unrelated members. That share falls through top-K displacement, which the injection's own recovery causes: at K = 10 about 160 unrelated members are ranked, and a class recovery takes about 8 slots, which alone crosses the 5 % limit. 16 of the 27 unoccupied class recoveries fell in disturbed runs.
- **Any rule evaluated on the injected run correlates with amplitude,** so the safest primary excludes nothing for disturbance.
- **Credit for changes the injection did not cause is guarded elsewhere:** by the hit rule, by high_own (only the injection's own changed members count) and by the zero-amplitude injections.
- **The remaining T021 concern,** a permanent offset changing the station-stage fit at other epochs, is what v measures, apart from rank displacement.

## 8. Outcomes and fits

- **Primary outcome:** high_own (T021 9.1.3 item 5) as a function of log2 d3 over sites.
- **Secondary outcomes:** recovered and surviving, with the borrowed variants reported beside them.
- **Reading model, separate for each stratum S1 to S4, on thrust and strike-slip injections only:**
  - logistic regression with columns: intercept, log2 d3, dummies for duration 3, 14 and 30 (reference 7 d), strike-slip (reference thrust), footprint small and large (reference medium), and summer;
  - ridge 1e-3 on all columns but the intercept.
- **Mogi (descriptive, apart):** the same model on Mogi injections without the mechanism dummy. Primary axis: horizontal d3 over sites. Secondary axis: 3-D d3 over sites, because P also has vertical statistics. Mogi enters no statement of section 11.
- **Reported amplitudes:**
  - A50 and A90 per stratum and duration, on the design-marginal curve: the mean predicted probability over the stratum's thrust and strike-slip injections (their mechanism, footprint and season mix) at that duration. The mix is stated with the result.
  - Also at the reference configuration (thrust, medium, 7 d; averaged over the season mix of the rows), per footprint, and per mechanism.
- **Intervals:** 90 % tile-cluster bootstrap within each stratum (B = 1000); a percentile that reaches an infinite draw is infinite. With 6 to 8 clusters the interval is approximate and probably too narrow; this is stated.
- **Censoring (T021 and amendment 1):**
  - No success in a stratum or tile: "A50 above 64 mm". Only successes: "A50 below 1 mm".
  - A bootstrap draw without success, or with only successes, counts as beyond the ladder in that direction; a draw without convergence counts as +inf.
  - A50 is solved on [0.25, 256] mm.
  - For labels (section 11): a value between 0.25 and 1 mm counts as "below 1 mm" and a value between 64 and 256 mm as "above 64 mm". Such values are reported as extrapolations and never as measured amplitudes.
  - A point fit that did not converge, or whose slope at a duration is 0 or below, gives no A50 reading at that duration (section 11, "undetermined").
- **Per-tile A50:** the offset fit (stratum slope and effects fixed, reference configuration, summer averaged), 200 draws, as in amendment 1. Descriptive.
  - A tile whose point offset fit does not converge does not stop the fit: it is recorded (`converged: false`) and counted conservatively as censored above ("A50 above 64 mm"), in line with amendment 1, where a fit without convergence counts as +inf. The number of such tiles is reported per stratum. Per-tile values enter no statement.
- **Secondary fits:**
  - a free slope per duration;
  - the fit without v > 0.05 runs;
  - the fit with log2(d1/d3) as a covariate;
  - the fits on d8 over sites, on 3-D d3 over sites and on d3 over stations.
  - **None of them replaces the primary in any statement.**
- **Mislabel rate (T021 section 21):** computed and written by the runner for every class recovery, per label and per stratum.
- **Descriptive bridge to T021:**
  - the source peak against d3 per mechanism and footprint;
  - the 3 d curve on station d3, next to the earthquake-control recall per d3 stratum (different outcome and population; no test);
  - T021 and T022 counts are never pooled.

## 9. Controls

- **Signal-presence check (replaces the 64 mm chain check; does not use recovery).** Per injected run:
  - (a) the written series minus the baseline series equals the designed signal at every touched station (max |difference| below 1e-6 mm);
  - (b) the station-stage statistic at the three largest sites of each nonzero injection differs from the baseline inside the injection window (widened by the lag);
  - (c) the zero-check run of each tile reproduces the baseline bit for bit (station output, ranking and member values).
  - A failure is a technical fault of section 7. A stratum with no recovery at 64 mm is not a fault: it is "not seen within the ladder".
- **Zero-amplitude injections** (4 per tile, 112 in all, packed in the main runs):
  - The cross-talk rate is the share of zero injections with high_own (and with recovered), with a 90 % Clopper-Pearson interval, pooled and listed per stratum.
  - **Gate:** if the pooled upper limit for high_own exceeds 0.10, no "useful" statement is made ("not established (cross-talk)").
  - "Not useful" statements are not gated, because cross-talk can only inflate recovery.
- **Contamination controls:**
  - Types as in T021:
    - isolated steps of 3, 10 and 30 mm;
    - a co-located 10 mm step at the 3 nearest stations;
    - equipment upgrades of 5 and 15 mm at max(5, 20 % of core stations);
    - 3 mm network translations, as a step and as a 7-day ramp.
  - Control tiles: the first-drawn tile of each stratum and the second of S1 and S2 (b04_009, b18_012, b22_009, b20_013, b18_046, b19_041). This is a new rule with T021's count (T021 used the first primary tile of each of its six strata).
  - Read descriptively: the share recovered in the class and the share surviving attribution, per control type. A type that survives attribution in more than half of its injections is reported as a known false-positive path of P. The controls gate nothing.

## 10. Run time and the pre-run rule (4 cores)

**Run-time model (fixed now).** Fitted by non-negative least squares on the measured times of T021 stage B: 605 injected runs and 17 baselines on 17 tiles. The fit reproduces the 15.2 h total of those runs; the median relative error of one run is 16 %. The coefficients are fixed here and in the runner (`RUN_MODEL`, `BASELINE_MODEL` in `scripts/lineA_T022.py`; also in the design file under `settings.pre_run_rule`). With n = input stations of the tile, c = stations counted, t = stations touched by the run:
- injected run (s) = 2.41 + 13.19 n/1000 + 19.93 c/100 + 11.10 t/100; a run with a network translation touches the whole tile (t = n);
- baseline (s) = 23.0 n/1000 + 35.6 c/100, counted twice per tile (the first baseline, and the rebuild of the station output before the tile's injected runs, section 6);
- scoring 64 s per job, fit 0.1 h.
- At plan time (after all baselines) the measured baseline times replace the modelled ones, and the runs come from the actual schedules.

**Margin and limit (fixed now).** The rule compares the model estimate times 1.15 (a 15 % margin) with a limit of 30 h.

**Estimate at design time** (runs from the first passing draws on station metadata; every site assumed to have data, occupancy ignored): 23.0 h, **26.45 h with the margin**, below 30 h, so nothing would be dropped. Largest parts: S4 6.4 h, S2 4.3 h, S3 4.0 h, controls 2.5 h, S1 1.6 h, baselines 2.7 h, scoring 1.4 h. Peak disk about 20 GB (one tile's station output, working copy and network output at a time). The plan-time value will differ from 26.45 h; only the plan-time value decides.

**Pre-run rule (fixed now).**
- At plan time, with all schedules written and all baselines measured, the estimate with the margin is recomputed. While it exceeds 30 h, cells are removed before tiles:
  1. drop the Mogi cells in S4, then in S3 (Mogi enters no statement); this also removes zero injections and solo runs drawn on Mogi cells in that stratum;
  2. if the estimate is still over 30 h, drop S4 as a stratum (reported as "not measured");
  3. then drop S3 in the same way.
- The rule uses only run counts, station counts and measured baseline times, never a score.
- A labelled stratum never has fewer than 6 tiles.
- The final estimate and anything dropped are logged in `plan.json` before the first injected run. The 30 h hard stop of section 6 covers overruns during the run. The driver is resumable per tile.

**History (superseded, not used by any rule).** An earlier draft estimated 15.3 h (17.6 h with margin) from the T021 per-run timing table, with a 24 h limit. The T021 rate table itself gives 57.7 to 106.2 h for this design; it overestimates large tiles about fourfold, because rank and network times scale with the stations counted, not with the input stations.

## 11. Reading rules (fixed before the run)

**Labels.** For each stratum with at least 6 completed tiles, and each duration, take A50 on the reading curve (thrust and strike-slip, design-marginal) with its 90 % interval [L, U]:
- **mm-scale:** A50 <= 5 mm and U <= 10 mm.
- **cm-scale:** not mm-scale, A50 <= 20 mm and U <= 40 mm.
- **undetermined (point fit):** the stratum's point fit did not converge, or its slope at that duration is 0 or below (a flat or falling curve). This comes before the next two rules: such a curve is never "not seen".
- **not seen within the ladder:** no recovery in the stratum (censored above 64 mm), or L > 20 mm, or a positive-slope point A50 above 64 mm.
- **undetermined:** anything else.
- An undetermined point fit gives no L for the "not useful" statements below: that duration supports neither "useful" nor "not useful", and the stratum is stated per duration. The reason ("not converged" or "slope not positive") is reported with the labels in every summary.

A stratum with fewer than 6 completed tiles is "described, no label".

**Per-stratum statements.** Made only for labelled strata, for the stratum's population tiles (section 5).
- **"Useful for mm-scale slow slip in S":** 7 d and 14 d are both mm-scale, and the cross-talk gate passes.
- **"Not useful for mm-scale slow slip in S":** L > 5 mm (or censored above) for 7 d and for 14 d.
- **"Does not see slow slip within the ladder in S":** in addition, L > 20 mm for 7 d and 14 d.
- Otherwise the stratum is stated per duration with its labels.

**Global wording.** No pooling rule across strata.
- "P is useful for mm-scale slow slip on N of the 352 run tiles", where N is the number of population tiles in the strata with the useful statement.
- "P is not useful for mm-scale slow slip on any measured tile" only if every labelled stratum has the not-useful statement and at least three strata are labelled.
- Both are always followed by the counts of blind, covered-but-not-measurable and development tiles.

**Every statement carries:**
- the occupied share and the cap-rejected share of its strata;
- the footprint mix of the reading curve;
- the median d1/d3 of the fitted injections ("about 5 mm at the third site, with a median of x mm at the first");
- the A50 per footprint.

**Not in the global statements:** 3 d (close to a step) and 30 d (outside the census lags) are reported with the same labels.

**Development tiles.** S3 and S4 statements hold for dense tiles outside the development regions (29 of 36 measurable S3 tiles, 16 of 31 measurable S4 tiles). The 22 development tiles, which include the best-instrumented slow-slip regions, are not measured.

**Scope.** "Not useful" is evidence about this detector only. It does not by itself give up a line of the search.

## 12. Disclosure: post-hoc look at T021 stage B, and the expectation

**What was looked at.** After the T021 outcome, the stage-B injections of the 17 T021 tiles were tabulated by station-level d3 and other unregistered quantities:
- d3 strata, covered tiles, unoccupied injections, disturbed runs included (recovered / in the class):

  | d3 | Injections | Recovered | In the class |
  |---|---|---|---|
  | < 2 mm | 391 | 10 | 1 |
  | 2 to 5 mm | 46 | 16 | 3 |
  | 5 to 20 mm | 39 | 24 | 19 |
  | >= 20 mm | 4 | 4 | 4 |

- class recovery by duration at d3 >= 5 mm: 12/18 at 3 d, 9/16 at 10 d, 2/9 at 30 d;
- d8 >= 5 mm: 14/14 recovered;
- recovery by footprint at 16 to 32 mm peak;
- 16 of 27 unoccupied class recoveries in disturbed runs.

The run times of T021 stage B were also used, after that run, to fit the run-time model of section 10.

**What it shaped:**
- the unit (d3);
- the weight of the ladder at 2 to 20 mm;
- the 5 and 20 mm thresholds;
- the durations;
- the removal of the disturbed-run exclusion;
- the strata by K.

The thresholds also have a reason from outside: published slow-slip displacements are a few mm per station in Cascadia and one to a few cm at Boso, Hikurangi and Guerrero.

**What keeps it from contaminating T022:**
- no T021 stage-B tile is drawn;
- T021 and T022 counts are never pooled;
- all T022 data enter only through the fresh tiles.

The design is tuned to the expected answer; the measurement is not.

**Expectation before the run.**
- A50 near 5 to 10 mm for ramps up to 14 d in the K = 10 strata, and clearly worse at 30 d.
- The expected reading is therefore "cm-scale" or "undetermined" for 7 d and 14 d. The 5 mm line sits near the expected A50.

## 13. Implementation and binding

- **Runner** `scripts/lineA_T022.py`. It imports helpers from `scripts/lineA_stageB.py` without changing that file, so T021 stays reproducible, and keeps its own durations, cells, reference configuration, fit rows and packing. Subcommands: `classes`, `design`, `estimate`, `baseline`, `schedule`, `plan`, `inject`, `score`, `fit`, `inputs`.
- **Driver** `experiments/T022/run_all.py`: baselines of all tiles, schedules, plan, then per tile the injected runs (with the 30 h hard stop), then scoring of the completed tiles, then the fit. Resumable, logged, with `--dry-run`.
- **Gate.** A registered tile runs only if this file and `prereg/T022_inputs.json` exist and are committed and pushed with the design file, the runner, the stage-B module and the driver; the working tree is clean; every hash listed in the header matches; P's modules are unchanged since `2a2c17d`; the frozen-against-accelerated comparison passes; and T021 stage A has a result.
- **Smoke.** Before registration the chain was run on one development tile (b18_003, not in the draw), under a separate output folder, with a reduced schedule (four packed runs, the solo run and the zero-check run): baseline equal to stage A, rebuilt baseline equal, written series equal to the designed signal (largest difference 3e-10 mm), statistic changed at the three largest sites of every nonzero injection, zero check reproduced bit for bit, no technical failure. No T022 tile was run.
- **Tests** (`tests/test_lineA_T022.py`): tile classes and draw; rotation and injection counts; the written d3 equals the rung; the sets equal T021's for the same unit source; the cap rejects exactly the draws with peak > 20 x rung; the site rule; placement and pre-screen determinism; packing, solo and zero-check runs; the station table loaded inside the lock limit and refused after it; the signal-presence checks; the value disturbance; the fits, censoring, labels, the undetermined point fit, the non-converged per-tile fit, the statements and the cross-talk gate; the run-time model and the pre-run rule; the gates.

## 14. Decision

D031 in `log/DECISIONS.md`: why T022 is needed and what it changes against T021.

**Cost and data.** Expected run time about 23 h on 4 cores (26.45 h with a 15 % margin, design-time estimate), with a 30 h pre-run limit on the margin estimate and a 30 h hard stop. Data before 2019 only.
