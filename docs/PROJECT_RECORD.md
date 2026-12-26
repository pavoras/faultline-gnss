# Project record

State of 2026-12-25: commit `bd6510a` and the note on strike-slip injections added to `docs/T022_results.md` the same day. This file says what was done, when, with which data and with what outcome, so that a reader can understand, check and repeat the work from the repository alone. It adds no new result. Each number names its source: a file, a section of it, a ledger row (`log/LEDGER.md`, T001 to T026) or a decision (`log/DECISIONS.md`, D001 to D050). Where sources disagree, both versions are given in section 11.

**Conventions.** All dates are 2026 unless a year is given; times are local (UTC+1), taken from the commit history. "Data root" is the folder outside the repository that holds data and run output; its default is set in the scripts and most scripts accept another. "d3" is the horizontal displacement at the site with the third-largest value. "A50" and "A90" are the amplitudes at which 50 % and 90 % of injected signals are recovered. Hashes are SHA-256. The work was AI-assisted.

**Contents.** 1 Question and outcome. 2 Data. 3 Methods. 4 All tests. 5 Chronology and what was registered before which look. 6 The locked period. 7 Deviations, errors and corrections. 8 Measured sensitivity. 9 What was not examined. 10 Computing. 11 Inconsistencies in the record. 12 Gaps.

## 1. Question and outcome

The question (`PLAN.md` section 1): do the daily GNSS station positions published by the Nevada Geodetic Laboratory (NGL) contain ground motion that nothing known explains, and do station positions carry information before earthquakes?

| Line | Question | Tests | End |
|---|---|---|---|
| A | Search everywhere for motion shared by neighbouring stations, then name its cause | T003 to T014, T018 to T023, T025, T026 | ended 2026-12-25 (D049) |
| B | Motion before earthquakes, stacked over many events | T015 to T017 | slip stack closed 2026-12-13 (D023); line given up 2026-12-21 (D049) |
| C | Signals usually discarded; only differences between colocated stations were examined | T024 | ended 2026-12-25 (D049) |

T001 and T002 describe the data and serve all lines.

**Outcome (D049).** The search ended as mostly inconclusive. No line produced a finding. The work did not show that unknown motion is absent. Many episodes were listed, but the cause of an unexplained one could not be named with confidence, and the sensitivity needed for the published size of motion before earthquakes was out of reach.

## 2. Data

### 2.1 What was used

| Data | Source | Version or retrieval | Size | Used in | Documented in |
|---|---|---|---|---|---|
| Daily positions, IGS20 frame, `tenv3` | NGL, https://geodesy.unr.edu; GipsyX-2.3 with JPL final orbits | mirror complete 2026-12-12; T0 = 2026-12-12T00:00Z (D009) | 23,885 stations, 84.4 million station-days, about 17.2 GB | all | `docs/DATA.md` 1, 2 |
| Step list `steps.txt` | NGL | same mirror; hash 562afb1481ab2902... | 138,898 entries: 20,265 equipment (code 1), 118,633 earthquake (code 2) | T002, T015 to T026 | `docs/DATA.md` 3 |
| Loading predictions NTAL, NTOL, HYDL, centre-of-mass version | NGL, from ESMGFZ models | read 2026-12-12; rows to January 2026 | about 4.68 GB per component | T021, T023, T025, T026 | `docs/DATA.md` 7 |
| Earthquakes, M >= 5 from 1994 | USGS ComCat | retrieved 2026-12-12T01:15:18Z (D009); hash d10f331c1ab22c433d545edd1df43c2c3a1eb10b62abb9c8dd7c1729d0b712e8 | 56,528 events | T015 to T017, T021 to T023, T025, T026 (T022 through the attribution step of T021) | D009 |
| Focal mechanisms | Global CMT, `jan76_dec20.ndk` | Last-Modified 2021-07-30; hash baed5ad29a69b57344c6025b27769b1012858aa6b5c807f984696d573c0f0eb4 | 23,016,960 bytes | T016, T017, T021, T023, T025, T026 | ledger T016 |
| Slow-slip and volcanic event lists: Cascadia, south-west Japan, Hawaii | Michel et al. 2019; Okada et al. 2022; Montgomery-Brown et al. 2009, Poland et al. 2014 | terms read 2026-12-13 | small tables | T018, T019, T021 to T023, T025, T026 | `docs/DATA.md` 9, `docs/slow_slip_sources.md` |
| Slow-slip lists: Boso, Guerrero/Oaxaca, Hikurangi | compiled from published tables and figures | before T020; Hikurangi list cut again for T021 | small tables | T020 to T023, T025, T026 | `prereg/T020_fresh_regions.md` 4, `docs/slow_slip_sources.md` |
| Holocene volcanoes and eruptions | Smithsonian Global Volcanism Program (WFS) | retrieved 2026-12-19 | before 2019: 1,209 volcanoes, 10,858 eruptions | T023, T025, T026 | `docs/DATA.md` 10 |
| IGS site logs, entries before 2019 | https://files.igs.org/pub/station/log/ | fetched for T025, 2026-12-20 | | T025 | `prereg/T025_unattributed_followup.md` |
| Second position solution (raw daily positions) | SOPAC archive `GLB_Raw_TrendNeuTimeSeries_sopac_20190727.tar` | hash c49890a6812a5f85ca657c6a19cfadeaa872e0df94c4a229dac92d92c4a01ce2 | 42,354,176 bytes; 938 stations, 3,055,648 rows kept, 97,829 rejected as 2019 or later | T025 | same, sections 9 and 10 |

NGL applies no non-tidal loading (`docs/DATA.md`). NGL points to a policy that states CC BY 4.0 and asks for the citation of Blewitt et al. 2018, doi:10.1029/2018EO104623 (`docs/DATA.md` 5). The event lists are not redistributed here (`docs/DATA.md` 9).

### 2.2 How a version is fixed

- The NGL download writes a manifest with URL, bytes, Last-Modified, ETag, SHA-256 and fetch time per file (`docs/PIPELINE.md` 1). The manifest is the data version. The earthquake catalogue has a sidecar file with the query URLs, the counts, the retrieval time and the SHA-256 instead (`docs/PIPELINE.md` 3). The manifest of the volcano lists holds URL, bytes, retrieval time and SHA-256; that service sends no Last-Modified (`docs/DATA.md` 10). NGL recomputes its history, so a new download is a new version (`PLAN.md` 4).
- `prereg/T026_inputs.json` lists the hashes of all input files of the largest run: 94,068 files, of which 23,885 station files, 3 x 23,389 loading files and 16 others. `prereg/T021_inputs.json` lists 19 files: catalogues, lists, settings and derived tables. It holds no hash of a station or loading series. For the tests before T026 the version of the series rests on the NGL manifest.

| Other input | Hash (start) | Source |
|---|---|---|
| NGL download manifest | 4a7ada165ff7a925 | `prereg/T026_inputs.json` |
| Station quality table | 2a36119267bc370e | `prereg/T021_inputs.json` |
| Ring settings (T004) | b14481157e65c742 | `prereg/T021_inputs.json` |
| Tile list | 9cef8448a5917dde | both files |
| Lists: Cascadia, Hawaii, south-west Japan | 960d98f0, 087c2f0f, 19be2b98 | both files |
| Lists: Boso, Guerrero/Oaxaca, Hikurangi | 1096a65e, a1e9718b, c503fc05 | both files |
| Volcano and eruption files, raw | 1679f0d0, 25802083 | `prereg/T026_inputs.json` |
| Volcano and eruption files, before 2019 | 3d977627, e018c7ec | `docs/DATA.md` 10 |

### 2.3 What the station data look like (T002)

Records run from 1993-01-02 to 2026-11-14, with a median of 2,882 days. 17,331 stations have at least 3 years of data. Before 2019 there are 19,493 stations with data, 13,297 of them with at least 3 years. The median day-to-day scatter is 0.9 mm east, 1.0 mm north and 3.4 mm up (ledger T002).

## 3. Methods

### 3.1 Line A, the ranking detector (T003 to T023)

Design: `docs/lineA_design.md`. Code: `src/faultline/station_stage.py`, `network_stage.py`, `tier2.py`, `seasonal.py`.

1. **Station stage.** Outliers, a robust rate and seasonal terms are removed. The statistic is a second difference of window medians, after - 2 x centre + before, at lags from 3 to 960 days. A straight line cancels. Values are scaled by the station's own robust spread (design 1).
2. **Network stage.** Stations within 2 km form a site. The common motion is the median over a ring; the inner radius is 400 km, the outer radii of 800 to 2,500 km come from T004. Pass A leaves the common motion in, pass B removes it. Neighbouring sites are combined with a leave-one-out rule, so one site alone cannot produce an episode (design 2).
3. **Reference level.** Several synthetic noise copies were built and tested to give a calibrated false-alarm level (T005 to T014). None could be validated on a real coverage pattern. The calibrated level was suspended (D022), and Line A reports the K largest episodes per stream without a false-alarm number.
4. **Variant P**, frozen at commit `2a2c17d` (D025; definition in `prereg/T019_rev1_tuning.md` 3): two seasonal noise layers; fragments within 100 km merged, up to a span of 2 lags + 90 days and an extent of 600 km; at least three sites; a threshold over the full ladder; a baseline per date shift. Its working lags are 3, 7 and 14 days.
5. **Global run (T021).** P ran on 352 tiles through a faster implementation that had to reproduce the frozen code byte for byte on a recorded sample (D029). A class of high support (8 or more streams in a tile, or all three lags) was compared with dated labels: slow slip and volcanic events, earthquakes, equipment, record edges and gaps.
6. **Sensitivity.** Elastic dislocations and pressure sources were added to real series and the whole chain was run again: T021 stage B, with the amplitude defined at the source, and T022, with the amplitude defined at the stations (d3).
7. **Follow-up of the listed episodes.** T023 measured the net offset of 502 episodes, compared it with 100 random dates per episode and applied an ordered set of checks for causes. T025 examined the 12 selected episodes that no check had attributed, with comparison sets run through the same chain.

### 3.2 Line A, the direct scan (T026)

Registration: `prereg/T026_catalogue.md`. Code: `scripts/lineA_T026.py`, `src/faultline/catalogue.py`, `src/faultline/release.py`.

- **Statistic.** The horizontal offset between the medians of two 30-day windows separated by 6, 20 or 50 days, every 5 days, at every site, over the whole record to 2026-01-01. Offsets of the same season in other years are subtracted.
- **Exceedance.** The centre and at least two of its four nearest sites within 100 km each move by 5 mm or more and exceed the threshold of their population (three durations by four density classes, twelve in all).
- **Thresholds.** They come from a control in which the neighbours are read at shifted years. They are then tested on the real dates of one half of the regions; the other half is the evaluation half.
- **Masks and labels.** Times near earthquakes, listed events and record ends are masked. Every episode carries eleven labels for possible causes. "Cause unknown" is issued only for an unmasked episode of class local in the evaluation half, if all gated labels are enabled and testable and every label is silent.
- **What it allows to be said.** The registration excludes a bound on accidental episodes, a rate, an upper limit and a significance per episode.

### 3.3 Line B, slip before earthquakes (T015 to T017)

Registration: `prereg/B1_bound.md`. Code: `src/faultline/lineb_power.py`, `lineb_look.py`. The displacement expected from slip on the later rupture is computed at each station and compared with the measured displacement in windows of 7, 30 and 90 days before the event (180 days also in the power studies). The same measure at the same stations in other years gives the control distribution. Events are then stacked. T015 and T016 measured the power with slip added at control times only. T017 looked once at the real windows.

### 3.4 Line C, differences between neighbouring stations (T024)

Registration: `prereg/T024_colocated_differences.md`. Code: `src/faultline/colocated*.py`, `scripts/lineC_T024.py`. Daily positions of station pairs up to 5 km apart are subtracted. Floors, shifts at logged equipment changes and ramps of 7, 30 and 90 days are measured, with one cutoff from 199 simulated repeats.

## 4. All tests

"Registered" names the commit that fixed the design before the run; "ledger" means a ledger entry without a registration file. Lock = data before 2019-01-01 only.

| Test | Date | Question | Data and period | Outcome | Commits: design, outcome | Documented in |
|---|---|---|---|---|---|---|
| T001 | 12-11 | What do the series contain? | about 60 stations, full records | Description only; no hypothesis | ledger `86e48f2`, `eabbb25` | `docs/DATA.md` 6, `docs/sample_stats.csv` |
| T002 | 12-11, done 12-12 | Quality of every station | 23,885 stations, full records | See 2.3 | ledger `0981625`, `b479297` | `experiments/T002_station_quality/` |
| T003 | 12-12 | Station stage for all stations | 19,493 stations, 50.2 million station-days, lock | Input for the next tests | `b479297`, `0b4d84d` | ledger |
| T004 | 12-12 | How far does common motion reach? | output of T003 | Correlation 0.4 to 0.6 horizontally to about 1,000 km at lags of 3 to 60 days; ring radii fixed | `b479297`, `0b4d84d` | `experiments/T004_cm_scale/` |
| T005 | 12-12 | Is the correlated-noise reference valid? | synthetic noise on the real coverage | Fails under heavy-tailed noise; 31 of 128 rows without a valid reference (D011) | `0b4d84d`, `2df6f93` | `experiments/T005_reference_check/` |
| T006 | 12-12 | How heavy are the tails? | output of T003 | Beyond 3 spreads: about 1 % at lags 3 and 7, 11 to 13 % at lag 480 (Gaussian 0.29 %) | `7f1aca5`, `737d9e5` | `experiments/T006_z_tails/` |
| T007 | 12-12 | Second form of reference copy | synthetic | Stopped after about 12 minutes without a result: the form absorbs real events (D014) | `a560d04`, stopped `e314038` | ledger |
| T008 | 12-12 | Third form (split) | synthetic, 400 sites | Not adopted (D017) | entry after the runs, `d88c439` | ledger |
| T009 | 12-12 | Variants of the split form | synthetic, 400 sites | Fourth form chosen, with limits (D018) | entry after the runs, `e578ad5` | ledger |
| T010 | 12-12 | Is the station noise additive? | output of T003, before 2018 | Additive at lag 7, mixed at lag 120 | `e578ad5`, `af90ab8` | ledger |
| T011 | 12-12 | Fourth form with matched noise | synthetic, 400 sites | No valid reference at lag 120 (D019) | entry after the runs, `80db80a` | ledger |
| T012 | 12-12 | Rank scores against copies, 224 runs | synthetic | Rule met only at lag 480; cause: completion of gaps (D020) | `ebb93cb`, `3d5adab` | ledger |
| T013 | 12-13 | Same with a repaired gap model | synthetic | Rule met at all lags; use restricted (D021) | `36044c2`, `9cd6107` | ledger |
| T014 | 12-13 | Can the check on real data tell valid from invalid copies? | synthetic on 996 real station patterns before 2018 | No; calibrated level suspended (D022) | entry after the runs, `ac46781` | ledger |
| T015 | 12-13 | Power of the slip stack, pilot | control windows, lock; 562 eligible events | Null invalid, limits too optimistic; replaced by T016 | `6939c63`, `8a03d55` | `experiments/T015_lineB_power/` |
| T016 | 12-13 | Power, revised design | control windows, lock; 87, 85, 74 and 62 eligible events for 7, 30, 90, 180 days, of which 13, 8, 7 and 0 had enough controls | Slip needed for 50 % power at 1 % level: 0.035, 0.16 and 0.20 of the mainshock moment at 7, 30, 90 days | `fbf6386`, `2956d7c` | `experiments/T016_lineB_power/` |
| T017 | 12-13 | Motion before real earthquakes, one look | pre-event windows, lock | 7 days: 8 events, Z -0.15, bound 0.017 of the mainshock moment; 30 days: 5 events, Z -1.10, bound 0.041; 90 days: 4 events, description only. No excess outside the control band. The bounds are 4 to 10 times above the first slow slip before Iquique 2014 (about 0.4 %, own conversion); they hold for a common fraction only and do not test single published cases (D054) | registered `6600402`, entry `92141b3`, `8dd24a5` | ledger, `prereg/B1_bound.md` |
| T018 | 12-13, done 12-14 | Are known events among the ranked ones? | four tuning regions, before 2018 | Median recall above shifted dates at lags 3, 7, 14, 30: Cascadia 0.08, 0.11, 0.17, 0.25; none in south-west Japan; Hawaii 0.21, 0.24, 0.27, 0.25. Labels do not separate artefacts from signals (D024) | registered `23d684b`, `9127c9d` | ledger |
| T019 | 12-14 | Does revision P remove the winter excess? | tuning regions, before 2018 | P adopted; winter share 0.31 to 0.43 (limit 0.50) (D025) | registered `073a435`, `8cd8f4f` | ledger |
| T020 | 12-14 | Does P hold on five fresh regions? | lock | Confirmed by the registered rules: season check at all lags, recall at 7 and 14 days, not at 3; rests on about 8 to 9 events, mainly at Boso (D026) | registered `cb3fcc1`, `dd457c4` | ledger |
| T021 | 12-16 to 12-18 | Global census with P | 352 tiles, 986,886 station inputs, lock | 11,077 distinct episodes, 914 of high support, 857 of these without a testable dated label; not a count of phenomena. Earthquakes of 20 mm or more at the third station: 29 of 31 covered (10.6 by chance) | registered `fc78780`, amendment `655ceb1`, `f929928` | `docs/T021_results.md` |
| T022 | 12-18 to 12-19 | Sensitivity of P in displacement at the stations | 28 fresh tiles, lock | 107 of the 352 tiles were measured. None meets the registered rule for "useful for millimetre-scale slow slip". The two sparser strata (S1, S2; 62 tiles) are "not useful". For the two denser ones (S3, S4) neither reading holds: they reach millimetre scale at single durations only, S3 at 7 days, S4 at 3 and 14 days. Nothing is said about the other 245 tiles; see section 8 | registered `e0d972c`, `5081658` | `docs/T022_results.md` |
| T023 | 12-19 to 12-20 | Follow-up of the census where T022 measured high recovery | 502 episodes in 87 tiles, lock | 195 not measurable, 274 below the rule, 33 selected: 2 strongly explained, 19 weakly attributed, 12 without attribution. The rate limit is not informative | registered `25b9faa`, amendment `ffc10ac`, `844286e` | `docs/T023_results.md` |
| T024 | 12-20 | Noise and ramps in station differences | 2,611 pairs, 2,804 stations, 1,105 sites, lock | Registered reading "Not met": recovery fails in all 8 primary cells. 1,320 raw episodes against at most 1 in any simulated repeat, so the noise model does not describe the data | registered `3d43fa1`, `e3128fa` | `docs/T024_results.md` |
| T025 | 12-20 to 12-21 | Examination of the 12 episodes of T023 without attribution | 1,333 items, 493 to the checks, lock | Not informative: a control failed (10 of 20 steps removed, 0.95 required) and random dates also end unattributed (41 of 57). Closed as not resolvable (D037) | registered `b4c5d1b`, repair `5c28106`, binding `2fa4888`, `169fdea` | `docs/T025_results.md` |
| T026 | 12-21 to 12-25 | Catalogue of offsets by a direct scan | whole record to 2026-01-01 | 620 episodes in 103 of 522 units: 348 in the evaluation half, 272 in the calibration half; 513 masked, 107 unmasked. "Cause unknown": 0, and it could not be issued because one label failed its check | registered `93c2412`, amendments `8f1ea4a`, `a0c2fc6`, `bcb8027`; run at `380fa37`; `b74561a`, `bd6510a` | `docs/T026_results.md`, `experiments/T026/` |

**More on T021** (`docs/T021_results.md`). Earthquakes of 5 to 20 mm: 14 of 24 covered (6.3 by chance); below 5 mm: 9 of 37 (7.4). Listed equipment steps: 1,820 of 6,505 inside a high-support episode, 1.4 times chance. 108 of 352 tiles cannot hold an episode of the class. No rate limit is stated.

**More on T023** (`docs/T023_results.md`). "Unexplained" is 0 as a consequence of the rule order: nine of the ten "not localised" episodes would otherwise have been unexplained. The efficiency was 0.177 where at least 0.5 was required.

**More on T026** (`docs/T026_results.md`).
- The 107 unmasked episodes (65 evaluation, 42 calibration) form 69 groups. The largest is 16.8 mm.
- Scaled to the same exposure, the shifted-year control gives about 9 raw and 6 residual episodes against 107. Most unmasked episodes are therefore shared by neighbours at the true dates. That includes loading, seasonal motion, real motion and artefacts common to a network.
- Seven unmasked episodes carry none of the labels 4, 5, 6, 8 and 9. They have 5.0 to 5.7 mm and lie at the threshold. None was examined further.
- Compared afterwards with published reports, 8 of the 107 match reported ground motion, 74 a reported condition of another kind, and for 25 nothing was found (D056, D057; `docs/T026_results.md`, `experiments/T026/literature.csv`). None is claimed to be real or new.
- 19 masked episodes carry no label for a cause. Compared afterwards with published reports, the four above 10 mm each match a reported slow slip event (Kilauea 2012 and 2015, Gisborne 2013 and 2021; for 2013 in month only). Of the other 15, reports exist for four, one has a weak lead, and nothing was found for ten. The comparison was chosen after the result and is not a test.

## 5. Chronology and what was registered before which look

| Date, time | Commit | Step |
|---|---|---|
| 12-11 19:56 | `86e48f2` | Repository starts; ledger entry T001 |
| 12-11 20:01 | `6baef38` | Plan 1; data description and sample statistics of T001 |
| 12-11 20:03 | `eabbb25` | T001 outcome in the ledger; plan 1.1, earthquake split and data lock (`prereg/lineB_split.md`), before any look conditioned on earthquakes |
| 12-12 02:28 | `b479297` | Mirror complete, T0 fixed (D009), T002 |
| 12-12 03:11 to 12-13 12:36 | `0b4d84d` to `ac46781` | T003 to T014: detector and reference level; calibrated level suspended (D022) |
| 12-13 16:59 to 18:33 | `6939c63` to `a7173ea` | T015, T016: power of the slip stack |
| 12-13 22:00 | `6600402`, `92141b3` | T017 registered |
| 12-13 22:04 | `8dd24a5` | T017 outcome; slip stack closed |
| 12-13 23:38; 12-14 00:19 | `23d684b`; `9127c9d` | T018 registered; outcome |
| 12-14 05:36; 08:04 | `073a435`; `8cd8f4f` | T019 registered; outcome, P adopted |
| 12-14 17:02; 17:53 | `cb3fcc1`; `dd457c4` | T020 registered; outcome |
| 12-16 21:57 | `fc78780` | T021 registered |
| 12-18 01:01; 10:17 | `655ceb1`; `f929928` | T021 amendment 1; outcome |
| 12-18 11:59; 12-19 10:16 | `e0d972c`; `5081658` | T022 registered; outcome |
| 12-19 23:01 | `25b9faa` | T023 registered |
| 12-20 03:40; 03:42 | `ffc10ac`; `844286e` | T023 amendment 1; outcome |
| 12-20 04:07 | `81b77c6` | Corrections to the record of T020, T022, T023 |
| 12-20 09:27; 13:47 | `3d43fa1`; `e3128fa` | T024 registered; outcome |
| 12-20 11:25; 19:59 | `b4c5d1b`; `5c28106` | T025 registered; reader repaired |
| 12-21 09:58; 10:58 | `2fa4888`; `169fdea` | T025 availability bound; outcome |
| 12-21 12:53 | `2c55a61` | Release of the locked period decided (D038) |
| 12-21 18:23 | `93c2412` | T026 and the release file registered |
| 12-21 19:10; 19:25 | `8f1ea4a`; `09d8f32` | T026 amendment 1; inputs bound |
| 12-22 03:15 | `9e3457e` | T026 availability, halves and control items bound |
| 12-22 13:53; 14:49 | `a0c2fc6`; `f15b276` | T026 amendment 2; bound again |
| 12-23 08:06; 08:33 | `bcb8027`; `380fa37` | T026 amendment 3; bound again; the run that counts starts |
| 12-24 03:20; 20:30 | `2e05a9b`; `cdc4b4c` | T026 controls checked (D045); calibration outcome, before the scan was read (D046) |
| 12-25 09:08 | `964955c` | T026 merge continued after its time bound (D047) |
| 12-25 12:05; 12:09 | `b74561a`; `1b3a3c8` | T026 results; four large masked episodes compared with reports |
| 12-25 15:49 | `bd6510a` | Search ended (D049); all 19 masked episodes compared |

**What had been seen when a design was fixed**

| Test | Seen before registration | Source |
|---|---|---|
| T017 | T015 and T016 control windows; no real pre-event window | `prereg/B1_bound.md` |
| T019 | T018 results on the same regions; tuning data | D024 |
| T020 | No series of the five regions opened or ranked | `prereg/T020_fresh_regions.md`, opening paragraph |
| T021 | Looks at the tuning regions, disclosed; the census statistic was redesigned after visible results | D028, `prereg/T021_global_census.md` |
| T022 | A look at the T021 injections by station displacement; no T021 stage-B tile was drawn | D031 |
| T023 | Episode counts; the selection rule was revised three times after counts were known; two records of one tile were seen | `prereg/T023_census_followup.md`, `docs/T025_results.md` |
| T025 | The 12 episodes were already selected by T023: a set chosen after the result | `docs/T025_results.md` |
| T026 | Results documents of T021 to T025; no series, no episode value and nothing from 2019 on | `prereg/T026_catalogue.md` 2 |
| T026, amendment 3 | The complete first control run, including offsets of real earthquakes at masked dates; no unmasked real-date outcome | same, section 14 |

**Not registered, made after the result.** The tabulations by station displacement in `docs/T021_results.md`; the tabulations and the check of omitted injections in `docs/T022_results.md`; the explanation of the failed recovery in `docs/T024_results.md`; the diagnostic of the failed control in `docs/T025_results.md`; the comparison of labels with injections and the comparison of masked and unmasked episodes with reports in `docs/T026_results.md`. Each is marked there.

## 6. The locked period

- **Rule.** On 2026-12-11 the earthquakes were split by time: before 2019-01-01 for exploration, 2019-01-01 to T0 held back for one test of a fixed hypothesis, after T0 for a later prospective test (`prereg/lineB_split.md`). `src/faultline/lock.py` refuses station data from 2019-01-01 on; `tests/test_lock.py` checks this.
- **Release.** D038 (`2c55a61`, 2026-12-21 12:53) ended the reservation for T026 only. Reasons given: the slip stack was closed, no fixed hypothesis waited for the data, and the catalogue is worth more over the whole record.
- **Conditions.** The dated follow-up file and the T026 registration were committed first (`93c2412`, 18:23). Reading goes only through `src/faultline/release.py`, which refuses any other main script, an unregistered code state and dates from the release end (2026-01-01) on. The lock stays in force for everything else (`prereg/lineB_split_followup_2026-12-21.md`).
- **First use.** The T026 steps from the evening of 2026-12-21 on; inputs bound in `09d8f32` (19:25), availability tables in `9e3457e` (12-22 03:15).
- **Cost.** A confirmatory test of a hypothesis about motion before earthquakes is no longer possible on 2019 to the release end. Only later earthquakes remain unseen.
- **Contact with later data before the release.** T001 and T002 covered full records without reference to earthquakes. The comparison of two NGL solutions used a day in 2026, and a correlation of two stations was computed over a span that is not stated (`docs/DATA.md` 1 and 7). The T025 census of row shapes read every line of the SOPAC archive and printed only masked shapes and counts (D036). See also section 11, item 1.

## 7. Deviations, errors and corrections

| Test | What happened | Effect | Source |
|---|---|---|---|
| Line A design | Of three forms of reference copy, the rank form was adopted and withdrawn before use; the split and split-residual forms were tried and not adopted | No calibrated false-alarm level; rankings only | D013 to D022 |
| T007 | Stopped when a review showed that the form absorbs real events | No result | D014 |
| T008, T009, T011, T014 | Ledger entries written after the runs | Marked in the ledger; outputs of T008, T009 and T011 not kept | ledger |
| T015 | The control distribution was invalid | Limits too optimistic; replaced by T016 | ledger T015, T016 |
| T016 | A smoke run was disclosed only after the outcome | Recorded in `a7173ea` | ledger T016 |
| T017 | An acceptance quantile was changed from 0.25 to 0.5 shortly before the registration (`1decb01`, `6600402`) and before the look | Stricter choice of windows; no outcome was known | `prereg/B1_bound.md` 1 and 4 |
| T018 | Timing-run files deleted unread; scripts of an equality check not kept | That check cannot be repeated | `prereg/T018_tier2_tuning.md` |
| T019 | The New Year test could not be made | Continuity across the year boundary is untested | D025 |
| T020 | The text says 5 years of span; the rule used was 3 years | None on the run; erratum | `prereg/ERRATA.md` |
| T021 | The offset fit diverged in 5 of 38 point fits and 1,543 of 7,600 draws; `bound` read the wrong level of a file | Repaired in amendment 1; no registered rule changed | D030, `prereg/T021_amendment1.md` |
| T021 | The amplitude unit was the source peak, several times larger than the motion at stations; 3 of 12 primary tiles could not hold an episode; the rule on disturbed runs biased the limit upward | Measured again as T022 | D031, `docs/T021_results.md` |
| T021 | 17 injections were left out of the detector response scoring, not foreseen by the registration | That result is uninformative | `docs/T021_results.md` |
| T022 | One tile (`b22_009`) had no zero-amplitude check and few placements; 17 of 636 runs failed the presence check on both attempts and were left out | One stratum rests on five tiles in substance; labels unchanged | `docs/T022_results.md` |
| T021 to T023 | The strike-slip fault found in the T026 injections (source exactly under the target site, where it causes no horizontal motion) raised the question whether earlier injections have it too | Checked on 2026-12-25, not registered: they do not; their sources lie up to 10 km from a station. In T022, 13 of 254 strike-slip injections moved the centre site by less than d3; a refit without them changes no label | D043, D050, `docs/T022_results.md`; `scripts/lineA_T022_strike_slip_check.py`, `experiments/T022/strike_slip_check/` |
| T023 | 16 injections that failed the presence check had been omitted instead of counted as misses, 13 of them in the strata used | Amendment 1: efficiency 0.189 to 0.177, rate limit 0.561 to 0.599 per tile-year; "not informative" both times | `prereg/T023_amendment1.md` |
| T023 | The rule order put "not localised" before "unexplained" | The empty class says nothing; 12 episodes stayed without attribution | `docs/T023_results.md` |
| T024 | One pair (UPO5/UPO6) held the maximum in 173 of 199 simulated repeats and so set the common cutoff | Probably a cause of the failed recovery; not verified pair by pair | `docs/T024_results.md` |
| T024 | The scale was computed with the injected signal present; the 7-day dropout control was empty by design | Large ramps probably hide themselves; that control carries no information | same |
| T025 | The reader of the second solution accepted no file of the real archive | Repaired before any check outcome; first attempt kept; registration section 10 | D036 |
| T025 | The control step was missing at some sites that the check sees (confirmed as the cause for 8 of the 10 failures) | Gate failed; the whole run is not informative | `docs/T025_results.md` |
| T026 | "Reaches the end of the record" was read as data on the last day | Amendment 1, before any output | registration section 2 |
| T026 | First control run stopped after 2.5 h for lack of memory; nothing saved | Amendment 2; results unchanged by the new code on data before 2019 | D041, D042 |
| T026 | A limit of 3,600 s per task stood in the text but not in the code | Withdrawn in amendment 2; no task was dropped | registration section 13, D040 |
| T026 | Strike-slip injections could not be kept by design; a control for label 11 contained its own signal | Amendment 3 after the control results, before any unmasked real date. All controls repeated; 39,648 of 39,648 unchanged items identical | D043, D045 |
| T026 | The merge of the scan reached its time bound | Continued from saved blocks at the same commit | D047 |
| T026 | The co-seismic test failed its gate (28 of 71, one half required); label 11 failed its false-fire limit (0.153, limit 0.1) | Both disabled; "cause unknown" could not be issued | `docs/T026_results.md` |
| T026 | 19 masked episodes without a label for a cause were noticed only in the review | Listed and compared with reports | D048, `docs/T026_results.md` |
| T026 | The script that builds the result tables opens the outputs of the finished run directly and not through the release module, against the follow-up to the split | None on the results: it ran after the scan and opens no station series. Found by a unit test; a narrow exception was added on 2026-12-26 | D051, D052 |

## 8. Measured sensitivity

| Search | What was measured | Result | Source |
|---|---|---|---|
| P, tuning regions (T019) | Injected 5-day events at lag 7 | Found from about 4 mm on 15 sites; on 4 sites at 8 mm for 2 of 4 onsets | ledger T019 |
| P, global (T021) | Amplitude at the source, 17 tiles | A50 of the class above 32 mm on every measured tile. The unit overstates the motion at the stations several times | `docs/T021_results.md` |
| P, global (T022) | d3, 28 tiles standing for 107 measurable tiles; 245 of 352 tiles not measured | A50 of the class about 4 to 15 mm for ramps of 7 and 14 days; details and limits in the source. The later check of the strike-slip injections changed no label | `docs/T022_results.md` |
| T023 chain | Share of 20 mm offsets that stay open to the end | 5th percentile 0.177; below 0.5, so not informative. The choice of tiles and of 20 mm rests on T022 | `docs/T023_results.md` |
| Slip stack (T016, T017) | Fraction of the mainshock moment | See section 4; compared with about 4e-3 for the first slow slip before Iquique 2014, not the largest published value (D054) | ledger T016, T017 |
| Station differences (T024) | Ramps of 7 and 30 days, pairs of 1 to 300 m | Upper interval end of A50 above 16 mm in all 8 cells, A90 above 64 mm. The 30-day scatter of the differences is 0.52 to 0.62 mm east, 0.62 to 0.66 north, 1.72 to 1.88 up | `docs/T024_results.md` |
| Direct scan (T026) | Share of injected offsets kept, six open populations | 0.64 to 0.72 at 5 mm; 0.87 to 0.94 at 7 mm; 0.93 to 0.96 at 10 mm; 0.98 to 1.00 at 20 mm | `docs/T026_results.md` |
| Direct scan (T026) | Known earthquakes with a predicted offset of 20 mm or more | 49 of 56 kept | same |

The T026 shares hold for sources that move the central site strongly, not for a source at any place (amendment 3). They hold outside the masks only.

## 9. What was not examined

From D049, `docs/T026_results.md`, D023 and `PLAN.md`:

- Changes over months to years. P was used at lags of 3 to 14 days; T026 covers up to about two months.
- Vertical motion. It was ranked in T021 without a sensitivity of its own; T026 is horizontal only.
- 64 % of the exposure of T026 (317 of 494 thousand centre-years), which is masked. The masks remove active regions first.
- Six of the twelve T026 populations: the densest networks and the sparsest class.
- Motion that returns within the windows, and offsets under 5 mm in T026.
- Data from 2019 on in every test except T026 and the descriptions T001 and T002.
- Sparse and offshore areas, and motion at a single station.
- Most of Line C: the common-mode field, spectral lines, changes of noise and seasonal amplitude, stations usually dropped, unlisted steps (`PLAN.md` 3).
- Three planned items of Line B: earthquake rates against episodes, the base rate of months-long reversals, afterslip and seasonal loading (D023, items 2 to 4). No ledger entry exists for them.
- Independent solutions and InSAR as a check of single episodes (`PLAN.md` 5). Only T025 tried a second solution, with almost no coverage.
- The seven unmasked T026 episodes without the labels 4, 5, 6, 8 and 9, and the ten masked ones for which no report was found.

## 10. Computing

### 10.1 Environment

Python 3.14.7, numpy 2.5.4, scipy 1.18.1, one BLAS thread per worker (`experiments/T026/run_record.md`). `requests` is needed for downloads (`docs/PIPELINE.md`), `matplotlib` for the figures of two scripts. The run-time plans of T021 to T023 are for one machine with four cores or workers; T026 ran on two machines, A and B (section 10.2).

### 10.2 Run times

All times are wall-clock hours on these machines. All tests before T026 ran on machine A.

| Machine | Processor | Workers | Speed in the T026 benchmark |
|---|---|---|---|
| A | Intel Core i7-4790K, desktop, 4 cores, 4.0 GHz | up to 4 | 1.074 |
| B | Intel Core i7-8665U, laptop, 4 cores, 1.9 GHz (nominal; the power limit holds it lower) | up to 4 | 0.671 |

The benchmark is a fixed piece of the T026 calculation, timed on both machines (`experiments/T026/speed_A.json`, `speed_B.json`): 125 s on A and 200 s on B. To estimate a run on another computer, run it there with `py scripts/lineA_T026.py speed`. Floating-point operations per second are not given: they were not measured, and the peak value of a processor would mislead, because much of the time goes into sorting, medians and moving data in memory.

| Test | Time | Kind |
|---|---|---|
| T003 | 0.4 h | measured (ledger) |
| T004 | 0.3 h | measured (ledger) |
| T015, T016 | 0.6 h, 0.06 h | measured (ledger) |
| T021 | 26 to 29 h | estimate (D029); injected runs of stage B 15.2 h, measured (`prereg/T022_station_amplitude_limits.md` 10) |
| T022 | 19.9 h | injected runs, measured (ledger) |
| T023 | 4.4 h | measured (`docs/T023_results.md`) |
| T024 | 4.63 h | estimate only (ledger) |
| T025 | 6 to 10 h | estimate; the first, discarded availability pass took 5.7 h (`prereg/T025_unattributed_followup.md` 10) |

T026, run that counts (`experiments/T026/run_record.md`):

| Stage | Machine A | Machine B |
|---|---|---|
| Controls | 18.2 h | 16.5 h |
| Merge; thresholds | 0.4 h; 0.2 h | |
| Calibration | 1.8 h | 3.7 h |
| Calibration, merge | 13.4 h | |
| Scan | 3.0 h | 4.8 h |
| Scan, merge | 7.8 h, continued 2.6 h | |
| Sum | 47 h | 25 h |

The start and end of each stage are in the run record.

### 10.3 How to repeat a run

Tests: `py -m unittest discover -s tests`. Data steps are described in `docs/PIPELINE.md`; loading predictions come with `py scripts/fetch_ngl.py --product loadpred --stations all`, mechanisms with `py scripts/fetch_gcmt.py`.

The commands below were checked against the options of the scripts, not run again. "Check out" is the commit from which the test ran; "code" is the commit of the code it used. `<folder>` is an output folder.

| Test | Check out | Code | Command, from the repository root |
|---|---|---|---|
| T016 | `0346cf0` | `0346cf0` | `py scripts/lineB_power.py plan --out <folder>`, then `run --out <folder>`, `summary --out <folder>` |
| T017 | `92141b3` | `1decb01` | `py scripts/lineB_look.py look --out <folder>` (reads the output of T016) |
| T018 | `07c5da9` | `bc25c12` | `py scripts/lineA_tier2.py run` |
| T019 | `8e5bb4f` | `2a2c17d` | `py scripts/lineA_T019.py run` |
| T020 | `1d77b61` | `0a23a62` | `py scripts/lineA_T020.py run` |
| T021, stage A | `fc78780` | `fe14b78` | `py scripts/lineA_global.py confirm`, then `run` |
| T021, stage B, tiles | `eaa519d` | `fe14b78` | `py -u experiments/T021_global/stageB_all.py` |
| T021, stage B, fit and bound | `655ceb1` | `17c300b` | `py scripts/lineA_stageB.py fit`; `shifted plan`, `shifted run`, `shifted compare`; `bound --evaluation <T021_results.json>` |
| T022 | `e0d972c` | `e0d972c` | `py -I experiments/T022/run_all.py` |
| T023 | `91d918a` | `25b9faa` | `py -u scripts/lineA_T023.py run --root <folder> --workers 4` |
| T023, amendment 1 | `16647c6` | `16647c6` | `py scripts/lineA_T023.py restate --root <folder>` |
| T024 | not recorded; `9b56b11` is the first commit with all bound files | `3d43fa1` | `py scripts/lineC_T024.py run` |
| T025 | `5c28106`, then `2fa4888` | `5c28106` | `py -u scripts/lineA_T025.py availability --workers 4` at the first commit, `run --workers 4` at the second |
| T026 | `380fa37` | `380fa37` | `py scripts/lineA_T026.py` with `availability`, `controls`, `thresholds`, `calibration`, `scan`, one after the other |
| T026, tables | `b74561a` | `b74561a` | `py scripts/lineA_T026_tables.py` |

Sources: ledger; `docs/T022_results.md`, `docs/T023_results.md`, `docs/T025_results.md`; `prereg/T021_amendment1.md`; `experiments/T026/run_record.md`. For `eaa519d` (first commit with the driver) and `9b56b11` the source is the commit history, not a statement about the run.

- **Steps not to repeat.** `inputs` (T018 to T026), `bind` (T025, T026) and `speed --machine <label>` (T026, before `inputs`) wrote the registration files, which are in the repository.
- **T026 on two machines.** The steps `controls`, `calibration` and `scan` ran as `<step> --shard <k/n> --weights <w1,w2> --machine <label>` on each machine, then `merge <step> --of 2` (registration, section 11).
- **Earlier tests.** Code of T002 `0981625`, T003 `c113e3e`, T004 `b479297`, T005 `0b4d84d`, T006 `7f1aca5`, T007 `a560d04`, T010 `ce88c12`, T011 `717aaf0`, T012 `f7c2547`, T013 `5de789f`, T014 `7c695b1`, T015 `36903a7`. The settings are in the ledger rows. T008 and T009 ran with uncommitted code on top of `85d2384` and `d88c439` and cannot be repeated exactly.

Settings, seeds and code state are in the `prereg/*_inputs.json` files and the ledger. The registered runners refuse a code state or an input whose hash differs from the registration. Several inputs files name the inputs by absolute path, so the registered runs expect the default data root; other locations were not tried. NGL recomputes its series; a new download will not reproduce the hashes, and results will then differ in detail.

### 10.4 Run output outside the repository

| Output | SHA-256 | Source |
|---|---|---|
| T019_results.json | 146058abc2ac67d21a4b24505cf4d7b49aa2abd42ac65cc2c1adacede6141ca1 | ledger T019 |
| T020_results.json | d2f4fe5e557667560729c23f1445530e6f93ea6f681c321295f2e6af2df928c8 | ledger T020 |
| T021_results.json | 66f3e79ee802bd9454a09170800d465ecd5ff1b6d60de8c0e8443da85ae0eec0 | ledger T021 |
| T021 stageB_fit.json | 5ad7b397cfd7519de576c5c8562dd83767f95d08bc667b7bb272b76857196bcb | ledger T021 |
| T021 stageB_bound.json | 6b32d5d1d063491f7e2b79b9ed24feefded9fb47ae280a7ee165e44225850ee1 | ledger T021 |
| T022_fit.json | 5bfec568225f8d50e0d1f6b5f5b9d9353b7a7d2002b4d3db15b644304e810e0e | ledger T022 |
| T022 plan.json | 447628cddb28e0cbb69faab5ceb499646aa0cbb2c2d98ef197c6e66515a2b347 | ledger T022 |
| T023_results.json; amendment 1; calibration; exposure; census | b6eb3854...; 233cda80...; 56a1f455...; 657602ff...; 4f746654... | `docs/T023_results.md` |
| T026 binding (in the repository) | 1bafae1328926c8e130b083729dc964c61afbba43c879b1e71ae514d4e4efd4d | `experiments/T026/run_record.md` |
| T026 controls.json | 9021451e4d09fa70611b9eadc30cc56031d74c5463ca39d75fe6289984e96752 | same |
| T026 thresholds.json | 7217ec1e69f5d5ea3f40c1c008624f2c15ac30822fe248396d881d47b481aef6 | same |
| T026 calibration.json | 334596ffab000c7149eb9e046d34318765b6dfd2cac59ac79c0251f4e1f37653 | same |
| T026 scan.json | 170a9f4e96c51ebfd4075a513c7df389ce608a1dd236ce7b9d4f546ba75a597c | same |

These hashes are copied from the sources named; the files were not hashed again for this record. No full hash of the outputs of T024 and T025 was found in the results documents or the ledger. The first control run of T026 is recorded in its registration, section 14 (`controls.json` d36eb0ad..., `thresholds.json` f68c2bed...).

## 11. Inconsistencies in the record

1. **Later data before the release.** D038 says that nothing from 2019 on was looked at before it, and the follow-up file says that nothing from 2019 on had been read. T001 looked at full records of about 60 stations (`docs/DATA.md` 6 names events of 2020 and 2025), and T002 computed statistics of whole records to 2026-11-14. Neither was conditioned on earthquakes, and `prereg/lineB_split.md` mentions T001. D050 corrects the sentence in D038.
2. **Registration hashes of T023 and T024.** The hashes of the registration and inputs files quoted in the ledger rows T023 and T024 match no committed version of these files, with either kind of line ending. The committed inputs files do name the hash of the committed registration (T023 ae8b948d..., T024 37ce07ee...). The ledger hashes are probably from an earlier draft; this is not verified. For T018 to T022 the ledger hashes match the committed files; for T025 they match the first registered version with Windows line endings.
3. **End of Line B.** D023 closed the slip stack on 2026-12-13 and kept three further items. D049 says the line was given up on 2026-12-21. D038 of that day says only that no fixed hypothesis waited. No entry of 2026-12-21 records the end of the line; D050 adds this.
4. **Order of freezing.** `prereg/lineB_split.md`, rule 3, freezes Line A before any Line B hypothesis is written. T017 was registered on 2026-12-13, before P was frozen on 2026-12-14. D019, point 5, had allowed Line B work that uses no Line A output, but no dated follow-up file to the split says so.
5. **Global run over all dates.** `PLAN.md` 7 and rule 4 of the split foresee a Line A run over all dates with masking around later earthquakes. T021 used data before 2019 only.
6. **Ledger rules.** The ledger asks for an entry before each run, never rewritten. T008, T009, T011 and T014 were entered after their runs. The rows T022 and T023 were amended on 2026-12-20. The kinds "diagnostic", "describe", "test", "follow-up" and "catalogue" are not among the kinds the ledger defines.
7. **T026 time limit per task.** Section 7 of the registration names 3,600 s. Section 13 (amendment 2) withdraws the limit, which the code never had (D040), but section 7 was left as it stood. D041 replaces two other statements of D040.
8. **T026 time bound.** D047 gives a bound of 7.5 h; the process ran from 01:20:49 to 09:06:36, about 7 h 46 min. Amendment 2 does not count waiting for memory; whether this explains the difference is not recorded. D047 speaks of "twice its bound", the run record of "its registered time bound".
9. **Size of published motion before earthquakes.** D023 says the stack needs 10 to 50 times the published sizes (from T016). The ledger row T017 says its bounds lie 4 to 10 times above the largest published fraction. The two compare different quantities. The second value is not the largest published one (D054).
10. **T023 injections.** The ledger row and the results document speak of 13 omitted injections, amendment 1 of 16. The 13 are those in the strata used.
11. **T020 span.** Section 2 says 5 years, the rule used 3 (`prereg/ERRATA.md`).
12. **Printouts that go beyond the registration.** The script of T017 printed a verdict and a bound for the 90-day window, which counts as description only. The runner of T021 printed "contrast confirmed", which is not the registered wording. Neither is used in the results.
13. **Outdated headings.** `prereg/T018_tier2_tuning.md` still opens as an uncommitted draft. `prereg/T021_global_census.md` names code `fe14b78`; the present inputs file names `17c300b`, after amendment 1.
14. **Withdrawn form.** D019, point 1, refers to a form of D013, which D014 had withdrawn.
15. **Plan.** `PLAN.md` 5 describes the independent-noise reference as shifts by whole years; D008 replaced it. The rebuild of the plan announced in D032 was not made.
16. **Editorial.** `docs/T021_results.md` repeats a parenthesis under "Recovery by d3".
17. **Strike-slip sources of T022.** D043 says that T022 centred its strike-slip sources on a site. They lie up to 10 km from one (`prereg/T022_station_amplitude_limits.md`, `docs/T022_results.md`). Corrected in D050.

## 12. Gaps

- The outputs of T008, T009 and T011 were not kept, nor were the scripts of the T018 equality check and one smoke-run folder of T020.
- T018, T019 and T020 have no results document; the ledger rows and D024 to D026 are the record.
- The published event lists are not redistributed, and no script extracts them. They have to be rebuilt from the sources in `docs/slow_slip_sources.md` and `docs/DATA.md` 9; a rebuilt file will hardly have the same hash. No download script for the volcano lists was found; the source and the query are in `docs/DATA.md` 10.
- The code of T008 and T009 was not committed when they ran (ledger).
- The commit at which T024 ran is not recorded.
- `docs/PIPELINE.md` ends with the station quality table; later steps are described in the registrations only.
- Terms: settled for NGL as far as its web pages go (`docs/DATA.md` 5). No licence was confirmed for the SOPAC and IGS site logs, the ESMGFZ loading models and the volcano lists; none of these files is redistributed.
- Measured total run times of T021, T024 and T025 were not found in the tracked files.
- Not verified, by the documents' own statements: why some injections of T022 left the statistic unchanged at a site with data; why the pair UPO5/UPO6 sets the T024 cutoff.
- For this record no test, script or run was repeated. Only the registration hashes in section 11, item 2, were computed.
