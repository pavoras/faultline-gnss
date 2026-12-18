# T021: global run of Line A, variant P (data before 2019): results

Ledger entry T021. Registration: `prereg/T021_global_census.md`, `prereg/T021_execution.md`, amendment `prereg/T021_amendment1.md`; decisions D028 to D030. Run outputs (not in the repository): `T021_results.json` (SHA-256 `66f3e79e...0ec0`), `stageB_fit.json` (`5ad7b397...bcb`), `stageB_bound.json` (`6b32d5d1...e1`); full digests in the ledger.

## What was run

Variant P, frozen before the run, was applied to the daily NGL position series of all stations with data before 2019-01-01, in 352 tiles of about 670 km (core) and 1200 km (extended box). Each tile ranked its K largest network episodes per stream (K = 10 on 271 tiles, up to 205) at lags 3, 7 and 14 days. Episodes were joined across streams, lags and tiles. A *high-support* class (8 or more streams in one tile, or all three lags) was attributed against dated labels: listed slow-slip and volcanic events, earthquakes, NGL equipment steps, data edges and gaps. Each label was judged against random dates over the episode's own data window. The design, its confirmatory controls and its reading rules were registered before the run.

The detection limit was measured afterwards (stage B). Synthetic elastic-dislocation and inflation sources (1 to 32 mm, 3- to 30-day ramps, three footprint sizes) were injected into the real series of 17 tiles, and the whole chain was run again. The registered amplitude of an injection is the largest displacement of the source anywhere on the surface (the *source peak*). It is not the displacement at the stations.

## Registered results

- **Season check:** no seasonal excess at lags 3, 7 or 14.
- **Development check on Boso** (run before the global run; the region shaped the detector): 6 of 13 testable high-support episodes match the slow-slip list, against 1.7 expected. The list contrast is seen on Boso. This is development evidence, not an independent confirmation. Hikurangi had 2 testable episodes (not testable).
- **Earthquake positive control** (92 declustered M >= 6.5 events in tiles not used in development), by the predicted static offset d3 at the station with the third-largest predicted displacement:
  - 20 mm or more: episodes cover 29 of 31 events (10.6 expected by chance);
  - 5 to 20 mm: 14 of 24 (6.3 expected);
  - below 5 mm: at chance (9 of 37 against 7.4).

  The chain keeps large co-seismic offsets at the right time and place. This control says nothing about slow transients.
- **Equipment negative control:** 1820 of 6505 listed equipment steps fall inside a high-support episode at their station, against 1304 by chance (1.4 times).
  - The control passes its registered rule (fail only above twice chance).
  - The excess is far outside the chance spread, so the pass does not show that equipment steps stay out of the class.
- **Detection limit in source-peak units:**
  - On the 12 primary tiles, no clean injection of 1, 2 or 4 mm source peak was recovered.
  - At 8, 16 and 32 mm (about 70 injections each), 7, 5 and 9 produced a ranked episode, and 1, 2 and 5 reached the high-support class.
  - The 50 % class amplitude lies above the 32 mm top of the injected range on every tile. A logistic fit with a common slope places the design average at about 300 mm source peak, with a 90 % interval that is unbounded above. This number is an extrapolation and includes three tiles that cannot hold any episode (see Limits).
  - Extrapolation to unmeasured tiles failed validation (error about a factor 7), so no global map is given.
- **Contamination controls:** 4 of 48 artefact-like injections reached the high-support class and carried no testable label: a 10 mm single-station step, two network-wide equipment upgrades and a 3 mm common translation.
- **Zero-amplitude injections:** 3 of 102 produced a ranked episode, none in the class.
- **Loading:** on one dense tile, NGL loading predictions alone reproduce 15 of 16 high-support episodes, about 26 percentage points above the shifted-date level. Of the other two tiles, one has a single high-support episode (not reproduced) and one has none.
- **Shifted tile origins:** 4 of 6 high-support episodes reappear when the tiling is shifted.
- **Rate limit:** none is stated. For every tested population the limit would lie beyond the event density that the injections sampled.

## Tabulations made after the run (not registered, exploratory)

These figures come from the stored per-injection scores. They were made after the registered results were known and carry no confirmatory weight.

- **Station displacement of the injections** (all nonzero main injections). Injections of 8, 16 and 32 mm source peak give a median horizontal displacement of 0.6, 1.4 and 2.5 mm at the station with the third-largest predicted displacement. A "32 mm" injection is therefore usually a signal of a few millimetres at the stations.
- **Recovery by d3** (predicted horizontal displacement at the station with the third-largest predicted displacement; all 17 tiles except the uncovered ones; unoccupied injections, disturbed runs included) (covered tiles; unoccupied injections, disturbed runs included):

  | d3 | injections | episode found | high-support class |
  |---|---|---|---|
  | below 2 mm | 391 | 10 | 1 |
  | 2 to 5 mm | 46 | 16 | 3 |
  | 5 to 20 mm | 39 | 24 | 19 |
  | 20 mm or more | 4 | 4 | 4 |

  At 5 to 20 mm this is comparable to the earthquake control. The numbers are small (43 injections at 5 mm or more).
- **Duration** (unoccupied injections, disturbed runs included, all 17 tiles). At 16 to 32 mm source peak, class recovery is 12 of 74 for 3-day ramps, 10 of 75 for 10-day ramps and 2 of 66 for 30-day ramps. This matches the kernel: the second difference of window medians at lags up to 14 days keeps only about lag/T of a ramp of length T.
- **Mislabel rate** (registered in section 21, not written by the run code): of the 72 nonzero injections that reach the class, 6 carry a testable dated label.

## What the census means

- 11,077 distinct episodes, of which 914 are high-support. 857 of those carry no testable dated label (455 of 478 on tiles not used in development).
- Most labels cannot be tested for most episodes: the earthquake label is untestable on 330, the edge label on 842. Where the earthquake label can be tested, it fires at its chance rate.
- Injected signals that reach the class receive a testable label in 6 of 72 cases, and artefact-like controls survive attribution as well.
- The count of "unexplained" episodes is therefore close to the class size by construction. It does not measure unexplained phenomena. The census is a ranked list of large network disturbances, not a count of phenomena.

## Limits

- **Amplitude unit.** The registered detection limit is expressed in source peak. Displacements at the stations are several times smaller, so the registered figure of about 300 mm does not describe what the stations must record.
- **Disturbed-run rule.** Runs in which more than 5 % of unrelated top-K episodes changed were excluded from the fit, as registered. A class recovery itself pushes unrelated episodes out of the top K. As a result, 16 of 27 unoccupied class recoveries were excluded, 10 of 14 on tiles with K = 10. The registered limit is biased upward by this rule. With those runs included, class recovery at 32 mm source peak is 18 of 102.
- **Coverage.** 108 of the 352 run tiles (all sparse, K = 10) have too few unflagged streams to hold any episode. Three of the 12 primary stage-B tiles are among them.
- **Weeks-long transients.** Ramps of about 30 days are recovered poorly at the kept lags. Lag 30 was not kept, and longer lags were not run.
- **Detector response test.** Synthetic steps, ramps, pulses, logarithmic relaxations and a propagating source at 4 and 16 mm source peak were not recovered (0 of 31 scored). 17 injections that overlapped existing episodes or fell in disturbed runs were left out of the scoring, which the registration does not provide for. At these amplitudes the stations see a few millimetres at most, so the result is uninformative about these shapes.
- **Scope of the census.** It is blind to single stations, to sparse and offshore areas, and to months-long signals.
- **Injection model.** The injected sources are elastic half-space models placed near stations.
- **No findings.** Nothing in this run is a detection or a candidate. Episodes are followed up only through registered tests on data that did not select them.

A corrected stage-B measurement would define amplitude at the stations, use covered tiles only, and not count an injection's own displacement as disturbance. Such a measurement requires its own registration.
