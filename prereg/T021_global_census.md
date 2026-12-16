# Pre-registration T021: Line A variant P over the whole network, data before 2019 (plan step 2)

Registered 2026-12-16. The commit that adds this file together with `prereg/T021_inputs.json` is its timestamp. Runner `scripts/lineA_global.py`, stage-B runner `scripts/lineA_stageB.py`, code commit fe14b78 (recorded in the inputs file, with the tile table `experiments/T021_global/tiles.json` and the stage-B design file). P is executed by the accelerated implementation described in `prereg/T021_execution.md` (D029); its definition is that of D025, and the run is refused unless the frozen and the accelerated code agree on the recorded sample. The design was cut to a descriptive census with confirmatory controls on 2026-12-16 (sections 0 and 17.5), and review comments were folded in on 2026-12-16 (sections 0, 9.1, 19 and 25 to 28).

## 0. Scope (2026-12-16, after the cut and the external review; overrides every later section where they differ)

The census of section 17 cannot carry a significance statement: under a correct chance level no tuning region shows a list contrast (17.2, re-scores 6 and 7), the testable lists are short, and the unexplained count is close to the class count. The run is therefore registered as a **descriptive catalogue plus a measured detection limit**, with confirmatory parts that can fail.

**Confirmatory (rules fixed here):**
1. **Blind earthquake positive control** (section 19.2), computed in stage A, read **per stratum of predicted observable displacement** (elastic dislocation from the Global CMT mechanism; the r(M) rule only where no mechanism matches). Magnitude classes are description. Control events are declustered first, and the reading per stratum and its consequences are fixed in section 19.2.1 (the top stratum must be above chance, else the chain is called faulty and the secondary figure of section 28 is not stated; the lowest stratum is the negative control of the chance model).
2. **Stage B** (section 9.1): full-chain injection with paired runs, zero-amplitude injections and contamination controls; 50 % and 90 % recovery amplitudes with uncertainty per population, for recovery and for recovery that survives attribution; the extrapolation to every run tile validated on withheld tiles. Its rules are fixed in 9.1 before any stage-B or stage-A output exists.
3. **Equipment negative control** (section 19.3), read together with stage B's injected equipment-like steps. It replaces the rule of section 9.2 and gates nothing: its result decides only the wording of the equipment label.

**Development evidence, reported as such:** the list-contrast run on **Boso** (section 19.1). Boso shaped the T020 result that fixed P, so its outcome is reported with the result of the pre-fixed run and is never called an independent confirmation.

**Descriptive only, no claim, no pass or fail:**
- **Hikurangi** and the pooled Boso-plus-Hikurangi census (power at most 0.06 for Hikurangi alone, section 19.1);
- the list contrast per region (section 17; "present" or "absent" is a figure, not a verdict);
- the noise comparison of quiet against blind tiles (sections 20 and 23);
- the label rates (section 8), the catalogue, the attribution tables and the episode dossiers (section 11);
- the detector response to synthetic time functions (section 25), the loading contamination check (section 27) and the shifted-origin repeat (section 26).

**Null statement:** the primary stage-B results, the detection limits (A50, A90) and the mislabel rates, are what make a null readable. **Secondary, derived figure (not confirmatory):** the rate limit of section 28 per tested population over the stage-B exposure. It is arithmetic on the stage-B fit and the census counts, set by the unexplained background and expected to be weak; it is worded only as in section 28 and never used to call the null strong.

**Order:** the Boso list-contrast run, then stage A, then stage B. Nothing from stage A is interpreted or reported before the stage-B measurement exists; the runner refuses stage A without a recorded list-contrast result. No external catalogue is awaited.

**What may be claimed after the run:** the detection limits (A50 and A90 with uncertainty) per population where measured, and their extrapolation with its validated error; as a secondary figure, the rate limits of section 28 in their fixed wording for the populations tested, and nothing about other populations; whether the blind earthquake control is above chance per displacement stratum; whether equipment-like steps enter the class above chance; the Boso result as development evidence. Nothing else: no noise rate, no false-discovery share, no "explained by known causes", no detection, no candidate (D022).

**Later alarm tests:** any test that issues alarms in time (the alarm item of D023) needs strictly causal processing (no smoothing, rate fit, seasonal fit, ring median or threshold that uses data after the alarm time). P is not causal; this run makes no alarm statement.

## 1. Purpose and scope

Plan step 2 (phase 2: freeze, global run, attribution). Variant P (D025), frozen at `2a2c17d`, runs unchanged over every part of the network with data before 2019-01-01. The run gives a catalogue of the top-ranked episodes, their attribution to known causes and their label rates, described only (section 0). It is a **described census**, as T020's outcome permits: no episode, list or stream is called a detection or a candidate (D022), and no census figure is reported as a result before the stage-B detection-limit map exists (section 9, D027).

Out of scope, stated in advance:
- Transients of months to years: P is tested at lags 3, 7, 14 only; lag 30 runs under the T020 rule; lags 60 and 120 are not run and not interpreted. Slow slip of months, post-seismic decay, multi-year hydrological or volcanic motion are therefore outside this run (the narrowed Line A scope of D027; the scope decision is not this pre-registration's).
- Single-station phenomena (P needs footprints of at least 3 centre sites).
- Data on or after 2019-01-01 (hold-out). No code path of the runner opens them (section 13).

## 2. Fixed before the run

- P's modules (`src`, station, network and tier-2 scripts, T019, inject-rank) equal `2a2c17d` (the run refuses otherwise); P's settings: both seasonal layers (`--seasonal-scale site --seasonal-stat region`, layer 1 up to lag 60), tier-2 rules R (merge 100 km with cap 2 lag + 90 d / 600 km, footprint >= 3 centre sites, full-ladder threshold, per-shift baseline).
- Lags 3, 7, 14 (primary) and 30 (rule in section 4).
- Every registered input file by sha256 (quality table, NGL steps file, ring configuration, tile table, ComCat file and its retrieval metadata, the six compiled known-event lists), the command of every tile (sha256 of all commands), output folder, run log, disk minimum.

## 3. Tiling, ownership, joining across tiles

Choice and reasons:
- **Core tiles** of 6 degrees of latitude, each band cut into round(360 cos(phi) / 6) equal pieces (phi = band edge nearest the equator): near-equal area, about 670 km on a side. **Extended box** = core plus 2.5 degrees of latitude and 2.5 / cos(phi') degrees of longitude (phi' = extended edge furthest from the equator), about 1200 km on a side. Reason: P runs on a box; the extended box is close to the largest boxes P was tuned and tested on (Cascadia 10.5 x 8 degrees, central Europe 8 x 12), and the margin (about 280 km) is half the merge cap's 600 km extent, so an episode owned by a core is seen whole. Larger tiles would cut run time (10-degree cores: about 44 % fewer station runs) but take layer 2's regional pooling beyond the tested box sizes.
- **Per tile exactly as T020**: station stage on all stations within 2800 km of the extended box, network stage with `--region` = extended box, ranking at K = max(10, round(SY / 100)), SY = data years before 2019 of the extended box's stations with a span of at least 3 years; pass B if at least 50 stations lie 400 to 1500 km from the box. Reason: no new code path inside P; a tile is a T020 region.
- **Tiles run** if the extended box holds at least 10 stations with 3 years of data and the core holds a station. Reason: below that K = 10 is filled from a handful of sites and layer 2 has almost nothing to pool. 352 of 508 tiles with stations run (986,886 station runs in total, largest tile 8,270 input stations, K 10 to 205, pass B in 333); 156 tiles with 419 core stations do not run (listed in the map).
- **Ownership**: an episode belongs to the tile whose core holds the mean position of its footprint sites (core boxes are closed). A tile also keeps an episode whose centroid lies in the core of a tile that does not run, or of a running tile whose extended box misses one of the episode's detection sites (that tile cannot see the episode whole; section 26). Episodes kept by two tiles are joined into one distinct episode; its stream count is the largest count within one tile and the three-lag rule must hold within one tile, so copies never add streams. The number of distinct episodes with members from more than one tile, and of those whose owner by centroid is a tile that does not run (they leave the per-tile census and the noise comparison), are reported. All other episodes are dropped (their owner runs them as well).
- **Joining**: owned episodes of unflagged streams are joined across streams, passes, lags and tiles into **distinct episodes** where their detection spans overlap in time and two of their footprint sites lie within 100 km (transitively; the T020 distinct-episode rule).

## 4. Streams, flags and their consequences

Stream = tile x lag x pass x neighbourhood x statistic (up to 16 per tile and lag). Per stream at K:
- `short_or_floor`: tier 2 flags it (fewer than K episodes, or u_K at the floor).
- `coverage` (over-covering): the union of its top-K detection spans exceeds 0.5 of the most K capped episodes could cover, or more than 0.10 K episodes lie above the merge cap.
- `saturated` (T020) is not used: it needs a paired recall against a known-event list, which exists for six regions only; the coverage flag is the list-free guard against the same failure (long merged episodes filling the ranking).
- Consequence: a flagged stream's episodes are listed in the catalogue with the flag but do not enter the census. A tile is **not covered** at a lag if more than half of its streams at that lag are flagged; none of its episodes at that lag enter the census, and the map says so.
- **Season check** (T020's combined statistic, tolerance 0.05, null from 4000 joint draws, testable from 120 distinct episodes), per lag over the tiles with owned episodes of unflagged streams. A primary lag that fails it is left out of the primary census (described only).
- **Lag 30**: kept only if at least half of its streams are unflagged and the season check is judged and holds at lag 30; even then it is described only and never enters the primary census.

## 5. Outputs

- Ranked catalogue of distinct episodes (all owned episodes of unflagged streams, joined), ranked by the largest peak over u_K among their members, with: dates, centroid, footprint sites and stations, member streams, lags, tiles, owner tile, every label, the primary cause, the matched list ids, the ComCat class (co / post), the shifted labels.
- Per-stream flags and per-tile, per-lag coverage.
- Detectability map: stage A gives coverage only (run or not run with reason, stations counted, K, centre sites, streams flagged, covered per lag). Amplitudes come from stage B (section 9). The u_K threshold in z units is not converted to millimetres: that conversion would need the noise scale and the footprint geometry, and the pass-A shortcut injections showed it is not a fixed relation.
- Census tables (section 7), label rates (section 8), equipment negative control (section 19.3).

## 6. Attribution: ordered list of known causes

Every rule is in code (`ATTRIBUTION` in the runner, registered in the inputs). Unit: distinct episode; its matching span is the union of its members' [first - 1.5 lag, last + 1.5 lag]. All labels are recorded; the primary cause is the first that applies in this order:

1. `known_volcanic`: an entry of the compiled lists with kind eruption, intrusion, summit deflation or summit inflation onset (Hawaii list) overlaps the span (dates widened by 5 days) and lies within 100 km + patch_km of a footprint site.
2. `known_sse`: the same for every other compiled entry (Cascadia, SW Japan, Hawaii, Guerrero/Oaxaca, Hikurangi, Boso; location-weak entries are not used, because they would match everywhere).
3. `earthquake`: a ComCat event (M >= 5, type earthquake, origin before the limit) with origin inside the span within r(M) = 10^(0.5 M - 0.79) km of a footprint site (co-seismic), or with origin up to D(M) days before the span within r(M) (post-seismic; D = 30 d for M 6-7, 90 d for M 7-8, 365 d for M >= 8, none below 6); or an NGL code-2 step at a footprint station from 30 days before the span to its end. (Set on the Cascadia smoke, tuning data: the first draft, with 2 r(M), windows of 1 to 5 years and code-2 steps up to 365 days before, attached to 80 % of the episodes, equally at moved dates (78 %), and explained nothing. Short windows fit the days-to-weeks scope; longer post-seismic motion is out of scope, section 1.)
4. `equipment`: an NGL code-1 step at a footprint station inside the span.
5. `edge_gap`: a member has a footprint site whose first or last valid grid time lies inside the member's span, or at least half of its footprint sites have a run of invalid grid times longer than the lag inside the span. (Tier-2's rule, any site with any such run, fired on 72 % of the Cascadia smoke episodes and on 79 % at moved dates.)
6. `common_mode`: no pass-B member, and every pass-A member with the label defined carries tier-2's common-mode label.
7. `seasonal`: of the n other distinct episodes within 300 km that peak in other calendar years, k peak within 30 days of its day of the year; seasonal if P(X >= k) < 0.01 for X binomial (n, 61 / 365.25). (Tier-2's count rule, 3 or more such neighbours, fired on 99.7 % of the Cascadia smoke episodes, because a dense region has dozens of episodes in any 61-day window.)
- `loading`: **not checked in stage A**. The ranking attaches no amplitude in mm to an episode, so a predicted loading displacement has nothing to be compared with; NGL's loading predictions (NTAL, NTOL, HYDL; mirrored) enter the follow-up of single episodes (section 11).
- `unexplained`: none of 1 to 7 applies.

Order reason: listed geophysical events first (an episode matching a listed slow slip is a recovery, not an artefact, even if a gap label also fires), then earthquakes, then data problems, then the episode's own spatial and seasonal character.

**Second source for equipment steps (proposal, not built).** NGL's code-1 list is sparse (PLAN section 3). Two options, in order of preference:
- (a) Own single-station step detector, run on the footprint stations of the census episodes only (read through the lock loader, data before 2019): a step at station s on day d if |median(d .. d+9) - median(d-10 .. d-1)| exceeds 5 times the station's robust scale of such 10-day differences in that year in a horizontal component, or 8 times in the vertical, and the same difference at every other footprint station of the episode is below a third of it. Label `single_station_step` (inserted before `equipment`). Cost: about one read of up to 19,000 station files, under an hour. Its mislabel rate is measured like the others (section 8).
- (b) Equipment-change dates from IGS and EarthScope site logs (a download; covers the IGS and EarthScope stations only).
**Decision (fixed now): (a) is not used in stage A.** With the label rule of section 17.3 a label that fires at chance explains nothing, so a missing step list cannot shrink the unexplained count. (a) is built and registered before any episode of the census gets a dossier (section 11), since a dossier must rule out single-station steps.

## 7. Census statistic

Section 17 is the only census statistic of this pre-registration. The first census (U against E from whole-year shifts) is withdrawn; its text and smoke results are kept as history in section 18.

## 8. Label quality: mislabel rates (milestone point 5)

- Per dated label (earthquake, equipment, edge_gap, list), in the high-support class: observed count, the sum of its random-date chances, and the number of episodes for which it is not testable (section 17.3). Globally, on blind tiles, per density stratum.
- Mislabel rate of real signals: from stage B (section 21), the share of recovered injections that receive a label.
- A label whose observed count is not above its chance sum explains nothing in that set and is reported as such; because untestable labels do not reduce the unexplained count, a weak label lowers nothing.

## 9. Detection-limit map and negative control (milestone point 2)

PLAN section 6 asks for per-region recovery curves and a withheld-equipment-step control. Both are designed here; the pass-A shortcut (injection into the z field after the station stage, T019) is **not** used, because it skips the station stage (rate, seasonal terms, scale), where a real signal is partly absorbed.

### 9.1 Stage B: detection-limit map (a measurement, not a test)

#### 9.1.1 What is injected

Synthetic displacements are added to the daily positions (east, north, up) before the station stage; the whole chain then runs unchanged: P's station stage, network stage (variant P, lags 3 to 30), tier-2 ranking at the tile's K, ownership, joining into distinct episodes, the census attribution (cause, census-v2 labels).

**Main job, crossed design [M]:**

| Factor | Levels |
|---|---|
| Amplitude | 1, 2, 4, 8, 16, 32 mm, plus 0 (zero-amplitude copies) |
| Duration (linear ramp) | 3, 10, 30 days |
| Footprint | small, medium, large |
| Geometry | Okada thrust (dip 15, rake 90), Okada strike-slip (dip 90, rake 0 or 180 at random), Mogi inflation |
| Season | local winter, local summer (months 11-3 / 5-9 north; swapped south) |

Sources (length x width at centroid depth; Mogi: depth) [M]:

| Footprint | Thrust | Strike-slip | Mogi | radius of the 1 % contour [V] |
|---|---|---|---|---|
| small | 20 x 10 km at 8 km | 20 x 10 km at 6 km | 10 km | about 95 to 135 km |
| medium | 60 x 30 km at 15 km | 60 x 20 km at 11 km | 25 km | about 235 to 275 km |
| large | 150 x 60 km at 25 km | 150 x 40 km at 21 km | 60 km | about 485 to 575 km |

- **Amplitude** is the largest 3-D surface displacement of the source (grid search over the summed static field, 161 x 161 points and one refinement); the static field is scaled so this peak equals the amplitude. The signal at a station is that static displacement times the time function.
- Strike is uniform at random.
- **Placement:**
  - The centre is a core station with at least 3 years of data, at least 100 km inside the tile core, drawn with probability proportional to the length of its onset window, and moved by up to 10 km. Onsets are therefore uniform over the station-time of the candidates' onset windows; this is the measure of the null bound (section 28).
  - The onset window runs from max(station first day + 730, 1996-01-01) to min(station last day, 2019-01-01) - duration - 180 days; the onset day is random in the season's months within it.
- **Truncation:**
  - A station gets the signal if |u| >= 1 % of the source peak and it lies within 700 km.
  - The *near set* is |u| >= 10 % of the peak.
  - The *core stations* are |u| >= 25 % of the largest station displacement.
  - All three sets are independent of amplitude.
- **Per tile:** the 54 configurations (3 durations x 3 footprints x 3 geometries x 2 seasons) once each, at amplitude index (configuration index + tile ordinal) mod 6, plus 6 zero-amplitude injections, so 60 per tile. Over the 12 primary tiles every (configuration, amplitude) pair occurs exactly twice [V, test].

**Control job (contamination), on one primary tile per stratum (6 tiles) [M]:**
- Isolated equipment-like steps at one station: 3, 10 and 30 mm. The vector has a random horizontal azimuth with A/sqrt2 horizontal and ±A/sqrt2 vertical.
- One co-located step: the 3 stations nearest a site, the same day, the same 10 mm vector.
- Two network upgrades: max(5, 20 % of the core stations) live stations, the same day, independent vectors of 5 and 15 mm. The two upgrades use disjoint stations.
- Two network-wide common translations: a 3 mm geocentric vector at random direction, converted to ENU per station and applied to every input station. One is a step, one a 7-day ramp; each translation is a full rerun of the station stage.
- **Reported per control:**
  - entry into the top K (a changed member at its time and place);
  - entry into the high-support class;
  - surviving attribution;
  - the cause and census-v2 labels given.

**Response job (descriptive), on 2 tiles [M]:**
- **Tiles:** the first primary tile of the dense high-latitude stratum and of the medium-density low-latitude stratum.
- **Source:** the medium thrust.
- **Shapes:**
  - step;
  - ramps of 3 and 30 days;
  - pulse (10-day ramp, 5-day hold, 10-day return);
  - logarithmic relaxation (tau 10 days, normalised at 60 days);
  - propagating source: the medium thrust cut into 5 patches along strike, each starting 3 days after the previous (4 km/day), 10-day ramps.
- **Design:** amplitudes 4 and 16 mm, 2 replicates each, so 48 injections.
- **Reported:** recall (any, high_own), timing bias (first day of the distinct episode minus onset; last day minus end of the change) and fragmentation (number of distinct episodes per recovered injection).
- **Reading:** with 2 replicates per cell, only the recall pooled over amplitudes (per shape) and over all shapes is read; the per-cell values are listed without interpretation.

#### 9.1.2 Sparse rule and pairing

- **Per run:** at most n = clip(floor(K / 5), 2, 6) injections.
- **Spacing:** onsets of one run lie at least 365 days apart, and no station lies in the near set of two injections of one run. A translation is always alone.
- **Packing:** first-fit in a seeded order (checked for every run when the design is built, and by test). Zero-amplitude injections are placed first, one per run; injections of at least 8 mm then fill those runs first, one per zero injection, so that every zero injection shares a run with a large nonzero one where the sparse rule allows. In the design 99 of the 102 zero injections are so paired [V]; the other 3 (large Mogi sources on b18_047) have no compatible injection of 8 mm or more: their 10 % contours (114 to 189 stations) overlap that of each of the tile's 27 such injections [V]. They are reported and carry no cross-talk information.
- **Pairing:** every run is paired with the unperturbed baseline of its tile. Each tile is run once without injection (station stage, network stage, ranking).
- **Check against stage A:** when the stage-A result of the tile exists, the baseline's episodes must equal it ("equals_stage_a"). If they differ, stage B stops and the difference is recorded.

#### 9.1.3 Recovery rule (fixed here; tested on synthetic episodes)

1. **Eligible members:** episodes of the tile at lags 3, 7 and 14 on unflagged streams of covered lags, owned by the tile; the input of the census.
2. **Changed member:** a member of the injected run is *unchanged* if the baseline holds a member with all of the following; otherwise it is *changed*:
   - the same lag, pass and stream;
   - first and last days each within one lag;
   - station-set Jaccard index >= 0.5;
   - peak value in z units within 10 %.
3. **Hit:** a changed member hits injection i if:
   - its span [first - 1.5 lag, last + 1.5 lag] overlaps the injection window [t0, t1] (t1 = t0 + the time function's length; propagating: last patch delay + ramp);
   - and one of its footprint sites lies within 100 km of a core station of i.
   - Translations hit anywhere in the tile.
4. **Distinct episodes:** the eligible members of the injected run are joined as in the census (`join_episodes`, `distinct_from`), then attributed (`attribute`, `annotate_v2`) with the same references as stage A.
5. **Outcomes per injection (registered):**
   - **recovered** if some distinct episode holds a hit member;
   - **high_own** if, for some distinct episode, the injection's own hit members in it (changed members that meet the hit rule) alone meet the high-support rule: 8 or more streams of one tile, or the lags 3, 7 and 14 in one tile. Unchanged baseline members joined into the same distinct episode (through the transitive join or a tier-2 merge) lend neither streams nor lags;
   - **surviving** if high_own holds for a distinct episode whose census-v2 cause is "unexplained" (no testable dated label).
   - **Reported beside them, not fitted as registered outcomes:** high_borrowed and surviving_borrowed, the same with the class of the whole distinct episode (the census class), and the number of unchanged members in the best distinct episode. The difference between the two variants measures how often background episodes would lend an injection the class.
6. **Occupied:** the baseline already holds an eligible member that meets the hit rule for i. Occupied injections are reported and left out of the fits.
7. **Zero-amplitude injections are a cross-talk check**, not a false-recovery rate. A zero injection rewrites its files bit for bit, so a changed member at its time and place can only come from a companion injection of the same run at least 365 days away (or from the refit of a touched station). Every zero injection shares a run with a nonzero injection of at least 8 mm where the sparse rule allows (9.1.2); the number so paired and the number recovered are reported. Chance overlap with real episodes is already removed by the pairing with the baseline; the false-recovery path that remains is the borrowing of item 5, which high_own and the pairing handle.
8. **Recorded per recovered injection:**
   - number of distinct episodes (fragmentation);
   - number of top-K slots taken (hit members; one per stream);
   - timing bias (first - t0, last - t1);
   - streams and lags of its own members and of the whole distinct episode, best rank;
   - the cause, the labels and the untestable labels (the mislabel rate per label of section 21 comes from these).
9. **Retention (unrelated episodes keep their ranks):**
   - Unrelated members are baseline members whose span is more than 90 days from every injection window.
   - Reported: the share of them found unchanged in the injected run.
   - Also reported: the number whose rank moved by no more than the number of new changed members ranked above them in the same stream, the largest rank shift, and the number of changed members attributed to no injection.
   - **Disturbed run:** a run that keeps less than 0.95 of its unrelated members is disturbed (the injected offsets, permanent after the ramp, changed the station-stage fit of the touched stations at other epochs). Its injections are reported and left out of the fits; the number of disturbed runs is reported.

#### 9.1.4 Tiles

- **Strata:** density stratum (tile-table `stations_counted` at 50 and 200) x latitude class (|core centre| < 30 or >= 30 degrees): 6 strata.
- **Eligible:** run tiles with at least 5 centre candidates (core stations with 3 years of data at least 100 km inside the core).
- **Order:** within a stratum, the eligible tiles are ordered by sha256(seed 20261216, tile id). The first 2 are primary, the next 1 is validation.
- **Selection from the T021 tile table [V]:**
  - 12 primary and 5 validation tiles; the dense low-latitude stratum has only 2 eligible tiles, so it has no validation tile.
  - Eligible tiles per stratum (density, latitude): (0,0) 28, (0,1) 15, (1,0) 24, (1,1) 28, (2,0) 2, (2,1) 55.
  - 3 of the 17 tiles are not blind (b07_043, b22_024, b23_021); the others are blind tiles (run only after registration and stage A).

| Role | Tiles (stratum; K; input stations) [V] |
|---|---|
| primary | b16_019 (0,0; 10; 1370), b18_014 (0,0; 10; 6956), b07_013 (0,1; 10; 592), b03_007 (0,1; 10; 273), b19_040 (1,0; 10; 650), b16_017 (1,0; 10; 2453), b07_043 (1,1; 10; 997), b08_015 (1,1; 10; 630), b18_047 (2,0; 18; 2503), b19_012 (2,0; 25; 8097), b22_024 (2,1; 70; 5293), b23_021 (2,1; 96; 5329) |
| validation | b11_054 (0,0), b26_008 (0,1), b18_017 (1,0), b09_042 (1,1), b21_024 (2,1) |
| control | b16_019, b07_013, b19_040, b07_043, b18_047, b22_024 |
| response | b19_040, b22_024 |
| loading | b03_007, b08_015, b18_047 (per density stratum the primary tile with the fewest inputs) |

**Counts [V]:**

| Job | Tiles | Runs | Injections |
|---|---|---|---|
| main | 17 | 549 | 1020 (102 at zero amplitude, 99 of them paired with an injection of 8 mm or more) |
| control | 6 | 32 | 48 |
| response | 2 | 21 | 48 |

Other runs: 17 baselines, 3 loading runs.

**Design file:** `experiments/T021_global/stageB_design.json` (written by `lineA_stageB.py design` from the tile table and the station metadata only; it also holds, for every run tile, the number of centre stations, their onset-window years per ramp duration and the extrapolation covariates). Its sha256 is in the inputs file, and the runner refuses tiles if the file differs.

All other tiles of the global run are listed in the tile table only and are never run by stage B.

#### 9.1.5 Fits

1. **Main model:** a logistic regression of each registered outcome (recovered, high_own, surviving), fitted on the primary tiles' nonzero, unoccupied injections of undisturbed runs. The borrowed variants are fitted the same way and reported beside them.
   - Columns: intercept, log2 amplitude, and dummies for duration 10 and 30, footprint medium and large, geometry strike-slip and Mogi, and summer.
   - A ridge of 1e-3 on all columns but the intercept.
2. **Amplitudes reported:** A50 and A90 per configuration (season averaged) and at the reference configuration (medium thrust, 10 days). The pooled curve is the **design average** over the 12 primary tiles (2 per stratum, against 28, 15, 24, 28, 2 and 55 eligible tiles), not a population average; A50 is also reported per stratum (mean of its primary tiles' log2 A50) and as the mean weighted by the number of eligible tiles per stratum. With a common slope, A90 of a tile is its A50 times a constant factor (log2 A90 - log2 A50 = ln 9 / slope); it carries no information of its own.
3. **Uncertainty:** 90 % intervals from a tile-cluster bootstrap with B = 1000; the bootstrap coefficient draws are kept for the null bound.
4. **Per-tile effect:** a tile intercept with the slope and configuration effects fixed (offset fit) gives log2 A50 at the reference configuration for every primary and validation tile, with a 200-draw bootstrap over the tile's injections. The convergence flag of the fit is kept and reported.
   - **Censoring:** a tile with no success among its fitted injections gets "A50 above 32 mm", a tile with only successes "A50 below 1 mm"; no number is fitted for them. A bootstrap draw without success (or with only successes) counts as A50 beyond the ladder in that direction.
   - **The amplitude ladder (1 to 32 mm) is fixed and is not extended after results are seen.**
5. **Extrapolation model:**
   - Least squares of log2 A50 (reference) on tile covariates over the uncensored primary tiles; censored primary tiles are left out and listed.
   - At least 8 uncensored primary tiles are needed; with fewer, no extrapolation is made and only the measured tiles are reported.
   - Covariates: log10 density (stations counted per 10^4 km^2 of the extended box), log10 median nearest-neighbour spacing of core stations, median horizontal pre-2019 residual scatter, median core data span.
6. **Validation:**
   - On the uncensored validation tiles, report measured against predicted A50, the log2 error, whether the prediction lies in the measured interval, and the RMSE with its 90 % chi-square interval (n = number of validation errors; with 5 values the interval spans 0.67 to 2.1 times the RMSE). The measured A50 of a validation tile has its own error, which this RMSE includes.
   - Censored validation tiles are counted apart: is the prediction on the same side of the ladder (above 32 mm, or below 1 mm)?
   - **Outcome:** the extrapolation is "established" if the upper end of the RMSE interval is below 1 (a factor 2) and every censored validation tile is predicted on its side; "unreliable" if the lower end is above 1; otherwise "not established". Only when established is the map for blind tiles the prediction from their covariates, with the validation RMSE as its stated error; otherwise only the measured tiles are shown. With 5 validation tiles the upper end of the interval is about 2.1 times the RMSE, so "established" needs an RMSE below about 0.48 log2 (a factor 1.4); the expected case is "not established", with the limit of section 28 resting on the 17 measured tiles.
   - The dense low-latitude stratum has no validation tile (2 eligible tiles); its extrapolation is not validated.
7. **Validation per population (for the null bound):** on the validation tiles, per footprint class and amplitude band (section 28), the number of successes of the bound's outcome predicted from the extrapolated A50 (with the main model's slope and configuration effects) is compared with the number observed. A group whose observed count lies outside the central 95 % interval of the predicted count (Poisson-binomial, 4000 simulations), or that has no validation injection, is "not extrapolated". The check treats a validation tile's injections as independent given the predicted A50, although the tile's own error is common to them; the interval is therefore too narrow and groups fail more often than 5 % (fewer extrapolated populations; conservative).

#### 9.1.6 Loading check (descriptive; built, cheap: one full rerun per tile)

- **Input:** NGL loading predictions NTAL + NTOL + HYDL in the centre-of-mass convention (`*_cm`, the frame of the position series) replace the positions on each station's own pre-limit days. Days without a prediction are missing. The files are read only up to the date limit.
- **Chain:** the predictions go through the identical chain on the 3 loading tiles.
- **Matching rule:** a baseline distinct episode (all, and high-support) is reproduced if a distinct episode of the loading run overlaps its span and has a footprint site within 100 km of one of its sites.
- **Chance level:** the same share with the loading episodes moved by the whole-year shifts of the census.
- **Reading:** the matching rule (overlapping spans, 100 km) is loose, so only the difference between the reproduced share and the shifted share is read, never the share itself. Three tiles support no general statement about loading contamination; the result is described per tile.
- **Option:** a "corrected" mode (positions minus loading) exists and is not part of the registered design.

#### 9.1.7 Shifted-origin repeat (code and job only; not run now)

- **Shifted tiling:** band edges move by 3 degrees (half a core) and longitude pieces by half their width. Otherwise the tiling follows the same piece rule and margins as the T021 tiling.
- **Subset:** per density stratum, the 2 run tiles first in sha256(seed, id) order [V]:
  - s27_002 (2259 inputs)
  - s12_019 (768)
  - s19_041 (961)
  - s19_015 (5339)
  - s20_046 (2128, overlaps Boso and SW Japan, not blind)
  - s23_019 (5134)
- **Run:** one baseline per shifted tile.
- **Comparison:** the distinct high-support episodes whose centroid lies in the shifted cores, compared with stage A's in both directions, reporting the share reproduced under the join rule (100 km, overlapping spans).
- **Gate:** the run is refused until stage B is registered and stage A has finished.

#### 9.1.8 Station-stage reuse and the lock

- **Overlay:** per tile, one overlay folder of hard links to the daily files (plus a four-column index) serves the baseline and every run, so the station stage's fingerprint does not change.
- **Writing the touched stations:**
  - Only the touched stations' files are replaced, atomically, never written through a link.
  - The injected file is built from `lock.load_station_prelock` with the run's date limit, so no epoch on or after the limit can enter.
  - Days without signal keep their values bit for bit.
- **Rerun:** their rows in a working copy of the baseline output are marked for reprocessing ("redo" in the done list; their dropped days removed from the working outlier list), and P's station script reruns them alone. The runner checks that the number processed equals the number touched.
- **Restore:** the rows, small files and links are restored from the baseline afterwards; an interrupted run is undone at the next start.
- **Test, with P's own script on a synthetic overlay:**
  - a zero-amplitude run reproduces the station-stage output bit for bit, including `outliers.npz`;
  - a nonzero run changes only touched rows;
  - the restore returns to bit equality.
- **Date limits:**
  - The tier-2 date limit is raised to the lock only inside `lock_cutoff`.
  - Tiles run only after the registration gate passes: the pre-registration and inputs committed and pushed with the stage-B design file, P unchanged, stage A finished.
  - Smoke runs are limited to the tuning regions (data before 2018) and the central-US control, with output under `D:\Faultline\tmp\stageB`.

#### 9.1.9 Run time and disk (4 cores)

- **Rates** [S: T020 regions; V: stage-B smoke on Hawaii, 95 inputs, data before 2018]:
  - station stage 7 to 15 stations/s;
  - network stage 35 to 50 s fixed + 0.035 to 0.065 s per input station (smoke: 49 to 51 s);
  - ranking 15 to 25 s + 0.018 to 0.03 s per input station (smoke: 12 to 13 s);
  - 15 to 40 s overhead per run (smoke: write + restore 1 to 2 s; the margin covers process start and reading).
- **Per-run cost:** injected runs pay the station stage only for the touched stations, but the full network stage and ranking.

| Job | Hours (low to high) [V from the design, rates as above] |
|---|---|
| baselines (17) | 2.0 to 3.9 |
| main (549 runs) | 32.7 to 58.9 |
| control (32) | 1.8 to 3.4 |
| response (21) | 1.2 to 2.2 |
| loading (3) | 0.2 to 0.3 |
| **total now** | **37.9 to 68.7** |
| shifted repeat, later (6 baselines) | 0.7 to 1.3 |

- **Main cost:** dominated by the network stage on large-input tiles (b19_012, b18_014, b22_024, b23_021).
- **Disk:** a tile at a time; peak about 20 GB for the largest tile (two station-stage copies and one network output). `score --clean` deletes a finished tile's station outputs.

**Smoke (Hawaii, data before 2018; output deleted afterwards) [V]:**
- Baseline: 77 s.
- Two injected runs: 79 s with 80 touched stations, 73 s with 43.
- Score and loading-alone run completed.
- The zero-amplitude run kept all 235 unrelated baseline members unchanged with rank shift 0; the zero injection was not recovered (it was alone in its run, so this checks the bitwise reuse, not cross-talk).
- The 8 mm medium strike-slip injection fell on a baseline episode (occupied; labelled known_volcanic) and is therefore not fitted.
- Loading alone: 64 distinct episodes. They reproduce 49 % of the 49 baseline distinct episodes, against 42 % with whole-year shifts, and 5 of the 11 high-support episodes. This is a smoke check of the code, not a result.

#### 9.1.10 Known limits

- **Additive injection on real data:** real signals and noise are the background. An injection that lands on a real episode is occupied and not fitted; overlap that does not meet the hit rule can still bias the change test.
- **Source models:** static half-space Okada and Mogi; no layered earth, no topography, no time-dependent spatial pattern except the propagating response source.
- **Amplitude definition:** amplitude is the source peak, not the displacement at stations. The recovery curve therefore includes station geometry, as intended, and A50 is not a per-station noise threshold.
- **Season:** the season factor has little meaning near the equator. It stays in the model for balance.
- **Scored lags:** stage B scores lags 3, 7 and 14 even if the season check of stage A drops a lag from the census. In that case the high_own and surviving outcomes of stage B are wider than the census class; this is reported.
- **Injection density:** 2 injections per run on 8 of the 12 primary tiles (K = 10) can take up to 20 % of a stream's top-K slots, and one injection may fragment into several members. Injections then compete with each other and with real episodes for slots, which biases recovery downwards (conservative). The number of top-K slots taken per recovered injection is reported.
- **Permanent offsets:** an injected ramp leaves a permanent offset of up to 32 mm, and the station stage fits rate, seasonal terms and scale over the whole record, so touched stations change at all epochs. Runs that lose more than 5 % of their unrelated episodes are disturbed and not fitted (9.1.3 item 9).
- **Bootstrap:** 12 primary tiles give a coarse cluster bootstrap, and the extrapolation model has 7 residual degrees of freedom. The validation RMSE, not the in-sample fit, is the stated error.
- **Tile eligibility:** the rule (5 centre candidates 100 km inside the core) leaves out tiles whose stations sit only at the core edges. The map for such tiles is pure extrapolation.
- **Placement:** sources sit near stations (within 10 km of one), so A50 describes signals centred in the network, not offshore or between distant stations.
- **Timing estimate:** rest on T020 rates and one smoke run; the first stage-B tile will replace them with measured rates (`estimate --rates`).

### 9.2 Negative control: withheld equipment steps (part of stage A, no extra cost; the pass rule below is replaced by section 19.3)

P never reads the step list, so every stage-A tile is a run with the equipment steps withheld. The control: the class equipment label (section 17.3) observed on high-support episodes against the sum of its random-date chances (section 8). Fixed now: the control **passes** if the observed count is at most twice the chance sum; if it fails, the census is reported with the statement that listed single-station equipment steps enter the ranking as network episodes beyond chance, and the census is not interpreted until the step detector of section 6 (a) labels them.

## 10. Regions that are not blind

Tiles whose extended box overlaps a tuning region (Cascadia, SW Japan, Hawaii, central Europe) or a T020 region (Guerrero/Oaxaca, Hikurangi, Alaska, Boso, central US) are marked `not_blind` in the tile table (53 of the 352 run tiles). Their episodes are in the catalogue and in the census; the census is reported a second time on the blind tiles only. The compiled lists are used for attribution there, not as a test.

## 11. Follow-up of unexplained episodes (D022)

1. Nothing from this run is a detection or a candidate.
2. The high-support episodes of blind tiles not explained by a testable label (section 17.3) are ranked by peak over u_K; the first 20 get a dossier, after the step detector of section 6 (a) is registered and run on their footprint stations: position series of footprint and surrounding stations (plots, not scored), station logs and photos where public, NGL loading predictions over the span, ComCat seismicity below M5 and swarms, volcano and reservoir lists, published InSAR or literature for the place and time.
3. An episode that survives the dossier gets its own pre-registered follow-up test, with a hypothesis and data that did not select it (for example other stations, another analysis centre's solutions, or a repeat of the same signature in other years before 2019), before any wording beyond "unexplained episode of the census".
4. Reading fixed now (section 23): an excess of unexplained episodes in a region usually means an incomplete or period-limited reference list, not a new phenomenon. Hawaii illustrates the period effect: its list ends in March 2011, and three of its four high-support unexplained summit episodes (2010 to 2015) lie after that; the census of section 17.4 declares the list label untestable outside a list's validity period instead of counting such episodes against the list.
5. A finding claim requires the author's own approval and an outside review.

## 12. Smoke runs

The tuning-region looks under the census of section 17 are logged in section 17.2. Smoke runs under the withdrawn first census are history (section 18).

## 13. Hold-out protection

- Station data: the station stage reads through `faultline.lock` with `--end 2019-01-01`; network stage and ranking refuse grids that reach that day.
- Tier-2 date limit raised to exactly 2019-01-01 inside `lock_cutoff`, never further (test).
- ComCat: read only through `lock.read_catalogue_prelock` (stops at the first row dated 2019-01-01 or later; the count of rows read must equal the retrieval metadata's events before 2019), then cut again at the caller's limit; a limit after the lock is refused (tests with rows after the lock that would fail to parse).
- Known lists: tier-2 reader skips rows starting at or after the limit. Steps: tier-2 reader skips entries dated at or after the limit.

## 14. Line B: excluding co- and post-seismic episodes (milestone point 7; note only)

The alarm test is not part of this pre-registration. An alarm test built on this catalogue would exclude every episode with the `earthquake` label (co-seismic or post-seismic by the rule of section 6, both ComCat and NGL code-2) and, in addition, every episode within 2 r(M) of an M >= 5 event between D(M) before its onset and its end. It would also have to use station-stage runs that end before the target event: the census run's rate, seasonal terms and scale include data after the event (station-stage docstring), so a census episode before an earthquake is not a clean "before" value.

## 15. Run time, disk, staging

From the tile table and the T020 rates (station stage 7 to 15 stations/s, network stage 0.05 to 0.07 s per input station, ranking 36 to 178 s per tile; the smoke ranking took 12 to 120 s per region):
- **Stage A:** 986,886 station runs. Station stage 18 to 39 h, network stage 14 to 19 h, ranking 5 to 17 h (smoke rates scaled by K; sum of K over tiles 6,491), mostly overlapped with the next tile's station stage; on dense tiles the ranking (up to about 30 min at K 200) can exceed it: **about 32 to 65 h** in total.
- **Disk:** about 1.9 TB written in total and deleted tile by tile; peak about 20 GB (largest tile: 8,270 inputs, about 4.5 GB station and 11 GB network output, plus the next tile's station output); kept: one result file per tile (a few MB each). The runner refuses below 30 GB free.
- **Stage B** (section 9.1.9): 17 tiles with their own baseline runs (stage B does not reuse stage-A output), main, control, response and loading jobs: **about 38 to 69 h**; peak disk about 20 GB (one tile at a time). The shifted-origin repeat adds about 1 h after stage A.
- **Total:** about 70 to 135 h of computing on 4 cores.
- Not built, optional: one global station stage with per-tile subset views of its output would cut the station stage from 986,886 runs to 19,493 (saves about 18 to 38 h); it needs a test that a tile's network stage on the subset view equals the per-tile station stage.

Order: stage A, then stage B. Stage A's census figures are written to the run's files but not reported or interpreted until stage B's measurement exists.

## 16. Weak points known before the run

- Recall of P is confirmed mostly on Boso; thresholds of about 4 mm on 15 sites and 8 mm or more on 4 sites at lag 7 come from the pass-A shortcut only.
- New Year continuity of the seasonal layers untested; injected events above u_K without a rank (T019 S4) open.
- Guerrero/Oaxaca thin; offshore and sparse areas not covered (map).
- Box size: extended boxes are at the top of the tested range; layer 2's pooling over about 1200 km is untested on boxes this large in low-latitude regions.
- The census statistic (section 17) was designed after a first census without contrast; its class limits are in-sample, and the label rules of section 17.3 were set after the five looks of section 17.2. The full history is in section 18. The only out-of-sample checks before the global run are the confirmation of section 19 (out-of-sample for the census settings, not blind for the detector) and, in the run, the earthquake positive control on blind tiles.
- The class is almost entirely the 8-stream rule (Cascadia 43 of 45); "all three lags" adds 0 to 3 episodes per region.
- High-support spans are long (median about 87 days on 66 to 207 sites); the list match is loose even where it works (chance 0.16 to 0.28 for matched episodes). The census can say nothing about events of days and 1 to 2 mm, nor about regions whose lists saturate (SW Japan, Guerrero/Oaxaca by the rule of section 17.3).
- Quiet basis (section 20): 35 of the 352 run tiles, 9,373 SY; quiet tiles lie in stable interiors and differ in network type from active margins; the sparse stratum (2,944 quiet SY) carries no noise statement.
- No fully blind region with detectable, non-saturating listed slow slip is known.
- Ranking time grows with K (SW Japan, K 118: 17 to 19 min); dense tiles may make the ranking, not the station stage, the bottleneck.
- Pre-registration file names in the runner: `prereg/T021_global_census.md`, `prereg/T021_inputs.json`; execution supplement `prereg/T021_execution.md`.
- **Confirmation (2026-12-16):** no region with power gives an independent confirmation of the list contrast; Boso is development evidence and Hikurangi descriptive. The confirmatory weight rests on the earthquake control and stage B.
- **Stage B:** 12 primary and 5 validation tiles; the extrapolation model has few degrees of freedom; the dense low-latitude group has no validation tile; 14 of the 17 stage-B tiles are blind and run only after registration; sources are placed near stations; static half-space models (section 9.1.10).
- **Earthquake strata:** static Okada model in a flat half-space with uniform slip, horizontal displacement only; widths saturate for great thrust events (overstated slip and near-field displacement, which cannot move an event out of the top stratum); one control event without a mechanism; the strata edges were set after the stratum counts (not the hits) had been seen (section 19.2.1).
- **Stage-B tile list** was drawn knowing which tiles are not blind to tuning regions.
- **Rate limit (secondary figure):** expected to be weak and survivor-dominated (section 28): with n in the hundreds to about 1,600 and p near 0.5, about 0.03 to 0.07 events per centre station-year (one event per station every 15 to 35 years), mostly above the event density at which the stage-B measurement (isolated injections) holds; for those populations no limit is stated. It is a secondary, derived figure (section 0), not a result of the run.
- **Ownership rescue (section 26):** checked in unit tests only; the census join must merge the duplicates it creates.
- **Loading check:** the matching rule counts reproduction of whole distinct episodes; one smoke only (section 27).

## 17. Census redesign (v2): settings frozen 2026-12-14 20:52, before any tuning output under the new statistic was looked at

Replaces section 7 as the primary census (section 7's moved-span census is kept as a description of edge_gap only). Reasons: review `census_design` (the usable-shift filter removed the top of the ranking; the union over 48 stream-lags counts noise per stream and signal once; whole-year moves land on other list entries).

Fixed settings (written before the code that computes them was run on any region):
- **Support class.** A distinct episode is *high-support* if its members come from at least 8 distinct unflagged streams (lag x pass x neighbourhood x statistic) **within one tile**, or include all three lags 3, 7 and 14 within one tile (2026-12-16: the count is the maximum over the tiles that hold members, section 3). **In-sample:** both limits were read off the first smoke catalogues of Cascadia, SW Japan and Hawaii by the reviewer; they are tuned numbers.
- **Census set** = high-support distinct episodes of the census lags in covered tiles, owned. All other distinct episodes are listed and described, never counted.
- **List label (standard)**: as section 6 (entry dates widened by 5 days overlap [lo, hi]; within 100 km + patch_km of a footprint site). **Strict match**: the entry's [start - 5, end + 5] covers at least half of [lo, hi] and the entry lies within patch_km + 50 km of the footprint centroid.
- **Chance level from random dates** (no usable-shift filter): per episode 1000 draws, start uniform in [g0, g1 - (hi - lo)], g0 and g1 the first and last grid days of its members; footprint and duration kept; random generator seed 20261214. p_std, p_strict, p_quake = share of draws at which the standard list label, the strict list label, the earthquake label fire.
- **Saturation** (the limit 0.3 is in-sample: it came from a reading of the first smoke catalogues). If p_std > 0.3 the episode is judged with the strict match (observed and chance); if p_strict > 0.3 too, the list is *saturating, not testable* for that episode; such episodes are counted and left out of the precision.
- **Chance-corrected precision** (per region; globally per list region): n = testable high-support episodes, M = those matched, S = sum of their p; precision excess = (M - S) / n, null spread sd = sqrt(sum p (1 - p)) / n. **Contrast present** if M - S >= max(3, 2 sqrt(sum p (1 - p))).
- **Earthquake label**: observed share and random-date share in the class, reported, not tested.
- **edge_gap** (changed to a share-of-sites rule): a footprint site is *affected* if its first or last valid grid time or a run of invalid grid times longer than the lag lies in the member's span; the label fires if at least half of the footprint sites are affected. Its chance rate: moved spans as in section 7 (sites with data only), reported only.
- **Unexplained** (high-support class): none of the labels of section 6 applies, with the list label taken as the standard match, or the strict match where the list saturates.
- **Noise rate**: high-support unexplained episodes per 1000 station-years (SY of the region's K rule) in quiet regions: central Europe (tuning, data before 2018) and central US (T020 control, data before 2019).
- **Looks**: one evaluation per region under this statistic: Cascadia, SW Japan, Hawaii, central Europe, central US. Each look is logged below with its result. A setting changed after a look is recorded there and marks the result in-sample.

### 17.1 Implementation notes (code before the first v2 look)
- Census set: the distinct episodes of section 7's list (owned, unflagged streams, covered tiles, census lags); "all three lags" requires that none of 3, 7, 14 failed the season check.
- Record [g0, g1] of a distinct episode: first and last grid day over its members' streams. An episode whose record is shorter than its own span gets no chance rate ("no record") and is left out of the precision and the earthquake comparison; its count is reported.
- p_quake uses the same rule as the earthquake label: ComCat M >= 5 co-seismic (r(M) of a footprint site) or post-seismic (POST_DAYS, POST_RADIUS_FACTOR), or an NGL code-2 step at a footprint station from 30 days before the span to its end.
- One random generator (seed 20261214) per evaluation, episodes taken in a fixed order (first day, centroid).
- Noise rate in the global run: per density stratum (stations counted < 50, 50..199, >= 200), high-support unexplained episodes owned by quiet tiles per 1000 SY of those tiles; the blind non-quiet tiles' count is set against that rate times their SY (section 20).

### 17.2 Look log (one look per region under v2)
Code for every look: `scripts/lineA_global.py` with sha256 15b92385... (identical to the file in the v2 code commit). Inputs: the stage outputs of the tuning smoke were deleted on 2026-12-14 to free disk (Hawaii's were kept); for Cascadia, central Europe, central US and SW Japan the station stage and the P network stage were rerun with the same commands (T020 `stage_commands`, data before 2018, central US before 2019) into `D:/Faultline/tmp/t021v2/regen/`. A first Cascadia call stopped on the missing files before any output (no look).

| # | Region | time | high | testable (n) | M | S | excess (null sd) | contrast | earthquake obs / chance | U_high (per 1000 SY) | setting changed after |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Hawaii (K 10, SY 904) | 2026-12-14 | 11 | 11 | 4 | 1.7 | 0.210 (0.108) | absent | 3 / 1.2 | 4 (4.4) | none |
| 2 | central Europe (K 63, SY 6317; no list) | 2026-12-14 | 68 | 68 | 0 | 0.0 | - | not testable (no list) | 0 / 0.9 | 10 (1.58) | none |
| 3 | Cascadia (K 44, SY 4398) | 2026-12-14 | 45 | 45 (41 standard, 4 strict) | 11 | 5.9 | 0.114 (0.048) | present (M - S = 5.1) | 14 / 11.4 | 5 (1.14) | none |
| 4 | central US control (K 18, SY 1763; data before 2019; no list) | 2026-12-14 | 21 | 21 | 0 | 0.0 | - | not testable (no list) | 0 / 0.0 | 4 (2.27) | none |
| 5 | SW Japan (K 118, SY 11823) | 2026-12-14 | 67 | 67 (65 strict, 2 standard) | 0 | 1.2 | -0.018 (0.015) | absent | 53 / 51.6 | 10 (0.85) | none |

Observations from the looks (no setting changed; any change from here on is after all five looks and makes the class and the list test in-sample on all tuning regions):
- The regenerated inputs reproduce the first-census distinct counts (Cascadia 304, SW Japan 381, central Europe 408 as in T018/T019 outputs where known), so the regeneration did not change the data.
- **SW Japan: the strict match cannot fire on its list.** 65 of 67 episodes saturate the standard match (p_std > 0.3; the short-term slow-slip list is dense in time) and go to the strict match, which needs the entry's span (plus 5 days each side) to cover half of the episode's span; the listed short-term events last days, the high-support spans (lag 14 members widen the span by 21 days each side) last weeks to months, so M = 0 and the chance level is near 0. The list test in SW Japan is therefore uninformative, not negative. Also the earthquake label fires on 53 of 67 at a chance level of 51.6: saturated.
- Hawaii: 4 of 11 matched against 1.7; the four high-support unexplained episodes are Kilauea summit episodes (2010, 2012, 2013, 2015), consistent with an incomplete volcanic list (review), so the contrast there is understated.
- Central Europe: 40 of 68 high-support episodes carry the equipment label (step list dense there); 10 unexplained (1.58 per 1000 SY). Central US: 11 of 21 edge_gap; 4 unexplained (2.27 per 1000 SY). Pooled quiet-region pre-run rate: 14 per 8,080 SY = 1.73 per 1000 SY (Poisson 95 % interval about 0.95 to 2.9).
- Contrast present in 1 of 3 list regions (Cascadia); Hawaii below the criterion with a small n; SW Japan's list saturates (65 of 67 episodes), which section 17.3 now declares untestable from the list alone; no repair of the strict match is made.

Re-score 6 (2026-12-15, after the settings of 17.3 and 17.4; the stored rankings of looks 1 to 5, nothing re-run, nothing else read; in-sample):

| Region | high | list tests | M | S | M - S (criterion) | contrast | unexplained by a testable dated label | by any label | per 1000 SY |
|---|---|---|---|---|---|---|---|---|---|
| Cascadia | 45 | no list 45 (list untestable: coverage 0.43 over its own period) | - | - | - | not testable | 39 | 14 | 8.9 |
| Cascadia, list forced testable (description only) | 45 | strict 25, standard 9, no list 7, outside period 4 | 5 | 3.1 | 1.9 (3.2) | absent | - | - | - |
| Hawaii | 11 | standard 6, outside period 5 | 3 | 1.0 | 2.0 (3.0) | absent | 5 | 4 | 5.5 |
| SW Japan | 67 | no list 67 (list untestable, 0.78) | - | - | - | not testable | 66 | 10 | 5.6 |
| central Europe | 68 | no list | - | - | - | - | 66 | 17 | 10.4 |
| central US | 21 | no list | - | - | - | - | 21 | 5 | 11.9 |

Reading, stated plainly: **under the corrected chance level no tuning region shows a list contrast in the class.** The only "present" of look 3 came from drawing dates over years without stations or list entries (review of the pre-registration, B1; its rough estimate for Cascadia was M - S of about 0.7 from 2004, -1.5 from 2007). Nothing was tuned to recover it. Second, the statistic is close to degenerate on the tuning data: with the edge_gap label untestable where fewer than 6 whole-year moves are usable (41 of 45 episodes in Cascadia, 61 of 68 in central Europe, all 21 in the central US) and the earthquake label at chance in SW Japan (untestable on 66 of 67), "unexplained by a testable label" is nearly the class count. edge_gap fires far above its chance where it can be judged (Cascadia 27 observed against 0.7 expected, mostly untestable), so many counted episodes are data-edge effects that the statistic cannot exclude.
The reviewer's recomputations (first and second review, B1 table) are further disclosed looks at tuning output.

**Re-score 7 (2026-12-16; symmetric edge_gap chance of 17.5, stored rankings, no ranking rerun):** edge_gap observed / chance / applicable: Cascadia 27 / 0.9 / 42 (before 27 / 0.7 / 41), Hawaii 4 / 2.1 / 6 (4 / 1.4 / 5), SW Japan 36 / 0.5 / 53 (36 / 0.1 / 53), central Europe 50 / 1.4 / 62 (50 / 0.6 / 61), central US 15 / 0.0 / 21 (unchanged). Unexplained per 1000 SY: Cascadia 9.1 (8.9), Hawaii 5.5, SW Japan 5.6, central Europe 10.6 (10.4), central US 11.9. The chance level rises as intended; edge_gap stays far above chance everywhere. No setting changed after this re-score.

### 17.3 Settings changed after the five looks (in-sample; set 2026-12-14 from a review, without a further look)

Reason: in the looks, artefact labels fired on the class at their chance level and still removed episodes from the unexplained count (SW Japan: earthquake label on 53 of 67 against 51.6 expected; central Europe: equipment on 40 and edge_gap on 50 of 68). Quiet tiles have no M >= 5 earthquake, so the earthquake label cannot fire there but fires by chance elsewhere: the noise comparison was biased towards "no excess". The changes follow from that bias argument, not from a contrast figure; no region was evaluated under them. The five figures of section 17.2 stay as they were.
- **Every dated label is judged against random dates.** Per high-support episode, from the same 1000 draws: p_quake (earthquake label), p_equip (class equipment label), and p_edge (edge_gap: share of the episode's usable whole-year moved spans, sites with data only, at which the edge rule fires; no usable moved span: not testable). A label with chance above 0.3, or without a chance, is **not testable** for that episode and does not explain it. The list label: not testable where the list saturates (p_std and p_strict above 0.3) or the record is too short.
- **Class equipment label as a share-of-sites rule**: a listed equipment step inside the span at no less than half of the footprint stations (as edge_gap). The old one-station rule stays in the descriptive label rates.
- **Unexplained (the statistic)**: high-support, not explained by a testable label. The count with all observed labels ("by any label") is reported beside it.
- **Saturating lists are untestable, decided from the list alone.** A compiled list is testable if the median over its entries of the share of 90-day spans starting between 2000-01-01 and the data limit minus 90 days that overlap an entry of the same list (dates widened by 5 days) within 100 km + patch_km is below 0.3. Untestable lists are removed from the list label (they neither match nor explain); the quiet-tile rule still uses all lists. No new matching rule; the strict match is unchanged. Values (data before 2019): Boso 0.17, Hawaii 0.16, Hikurangi 0.18, Cascadia 0.26 testable; SW Japan 0.76, Guerrero/Oaxaca 0.62 untestable. **In-sample:** the 0.3 limit and the 90-day span were written knowing that SW Japan's list saturates in its look. Listed displacement is not part of the rule: the lists have no common amplitude column. **Coverage now computed over each list's own validity period** (17.4).
- **Noise statement minimum** (section 20): a density stratum carries a noise statement only if its quiet tiles hold at least 3,000 SY (an expected count of about 5 at the pre-run rate of 1.73 per 1000 SY). Set before the per-stratum quiet SY were computed. **Replaced in 17.4** (core station-years, minimum from the expected count at the re-scored reference rate).
- **Earthquake positive control** (section 19.2) and **confirmation command** added to the runner.

### 17.4 Settings changed in the second fix round (2026-12-15, from the review of the pre-registration; in-sample)

- **Draw window (replaces the record [g0, g1]).** Per episode, start days are drawn over its *footprint window*: inside the grid record, with at least max(3, half) of its footprint stations having data (station quality table, first to last day before the limit) over the whole moved span. Empty window: no chance level, all dated labels untestable. The earthquake positive control and the equipment control use the same windows (analytic).
- **List validity period.** Every compiled list has the period from its first entry start to its last entry end before the limit (entry ends capped at the limit). The list label is testable for an episode only if a testable list has an entry within the standard match distance of its footprint (else "no list") and the episode's span lies inside that list's period widened by 30 days (else "outside list period"); its draws are restricted to that part of the footprint window.
- **List coverage over the list's own period** (S3): Boso 0.15, Hawaii 0.28, Hikurangi 0.23 testable; Cascadia 0.43, Guerrero/Oaxaca 0.58, SW Japan 0.78 untestable. Cascadia's list therefore leaves the census. The limit 0.3 and the 90-day span were written knowing the coverage values of 17.3 (Boso and Hikurangi included) and Guerrero's weak T020 result.
- **edge_gap chance** needs at least 6 usable whole-year moves, else untestable (S4).
- **The statistic** (S7): U = class episodes without a testable *dated* label. common_mode and seasonal have no chance level; U without them is reported beside U.
- **p_any** = 1 - product over the testable labels of (1 - chance): the chance that a random-date copy is explained. Used for the exposure of the noise comparison (section 23).
- **Noise denominators** (B2): core station-years (stations with 3 years of data inside the core), the unit in which episodes are owned; tiles not blind to a tuning region are left out on both sides; quiet judged on the core (section 20).
- **Equipment negative control** (S1) re-registered as the mirror of the earthquake control (section 19.3).
- **The global run refuses** without a recorded confirmation result and prints the verdict (S5).
- **Inputs file** registers every census setting (block `census_v2`); the withdrawn census is kept as `moved_span_description`, marked descriptive (B4).

### 17.5 Settings changed in the cut (2026-12-16, from the review of the census null; no output looked at)

- **edge_gap chance made symmetric.** At the true span every footprint site counts (a site without data in the span is affected: its invalid run covers the span); at moved spans only sites with data were counted, so the chance side was low by construction (Cascadia: 27 observed against 0.7 expected). Now a footprint site without data in a moved span counts as affected there too; a move stays usable only if at least max(3, half) of the sites have data in it. Whether the label then fires on real events or on data-edge artefacts is measured by its mislabel rate on injected signals in stage B (section 21); the label is descriptive in any case. Not re-scored on the tuning regions (no further look).
- **Hikurangi list: restricted to its systematic window.** Decided from the list and its sources alone: the list (`D:/Faultline/raw/catalogues/T021/hikurangi.csv`, 19 rows, identical to the T020 list; SHA-256 c503fc05...; the Truttmann et al. 2024 paper added no events) is complete only for 2002 to 2010 (Wallace and Beavan 2010; Hawke's Bay only from 2006); its four 2014-15 offshore rows come from a non-systematic source. Rule: rows starting after 2010-12-31 are left out, so the validity period is 2002-10-01 to 2010-03-31 (15 entries) and Hikurangi's contribution to the confirmation comes only from episodes inside it (30-day margin). Coverage over that period: **0.274, below 0.3: testable** (0.227 before the restriction). Boso: 9 entries, 1996-05-07 to 2018-07-23, coverage 0.138, testable. Known weakness: Hawke's Bay events before 2006 are missing, so a Hawke's Bay episode of 2002 to 2005 counts as a non-match.
- **List file replaceable until the pre-registration commit.** If a further systematic source (Woods et al. 2024) arrives before the commit, the file and its hash are replaced, the complete window is set from that source by the same rule, and the coverage is recomputed from the list alone; if it reaches 0.3, Hikurangi leaves the confirmation and Boso stands alone (stated with the result). After the commit nothing changes.
- **Noise comparison descriptive** (section 23), with U also counted without any observed earthquake label.
- **The list contrast per region is descriptive** in the global run.

## 18. History of the census design (disclosure)

The census statistic was not fixed blind. In full:
- Cascadia (tuning, before 2018) was evaluated five times under the first census (U against E from whole-year shifts) while U and E were visible:

| Run | Change before it | U / E (U/E) | episodes in U and E |
|---|---|---|---|
| 1 | first label rules | 0 / 0 | 274 |
| 2 | label rules revised (short post-seismic windows, binomial seasonal test, edge share rule) | 99 / 74.6 (1.33) | 274 |
| 3 | usable shift: every footprint site present | 24 / 21.5 (1.12) | 44 |
| 4 | usable shift: max(3, half) of the sites present | 54 / 53.0 (1.02) | 120 |
| 5 | label rates made paired (no change to U, E) | 54 / 53.0 (1.02) | 120 |

- The usable-shift rule changed three times (none, all sites, max(3, half)) while U / E was visible (1.33, 1.12, 1.02). The label rules were revised on Cascadia only; Hawaii (24 / 24.9) and SW Japan (66 / 66.7) were run once each after the revisions.
- A review of that census found it without contrast for design reasons (the usable-shift filter drops the top of the ranking; the union over up to 48 stream-lags counts noise once per stream but signal once; whole-year moves land on other list entries). The v2 census (section 17) was written after that review. Its class limits (8 streams, all three lags) were read off the first-census catalogues of Cascadia, SW Japan and Hawaii and are in-sample. The edge_gap rule changed to a share-of-sites rule in v2.
- After the five v2 looks, the label rules of section 17.3 were changed without a further look (reason there); they are in-sample on all tuning regions.
- Consequence: the tuning-region contrast of section 17.2 is a calibration, not a test. The tests of the design before and in the global run are the confirmation of section 19.1 and the blind earthquake control of section 19.2.

- **Further reads (2026-12-16):** two reviews of the pre-registration read the stored tuning-region rankings and re-score tables (no new output opened in the second); re-score 7 (section 17.2) recomputed the edge_gap chance on the stored rankings; the earthquake strata edges were set after the per-stratum event counts were seen.

### 18.1 Text of the withdrawn first census and its smoke (kept for the record)

#### Withdrawn section 7: Census null and statistic (milestone point 1)

**Superseded by section 17 (census v2).** The moved-span census below is kept only as a description (edge_gap chance rate, per-shift counts); it is not a statistic of the run. History in section 18.

The ranking always fills top K and has no false-alarm level, so the census cannot count detections. Its null is about the labels: **if the dated labels were unrelated to the episodes, how many episodes would stay unexplained?**

- **Lists used**: all owned top-K episodes of unflagged streams in covered tiles at the primary lags 3, 7, 14 (a lag failing the season check is dropped); both passes, both neighbourhoods, all four statistics. Lag 30 (if kept) and per-lag lists are secondary.
- **Combination**: one list of distinct episodes, joined across streams, passes, lags and tiles (section 3), so one movement seen in several streams and lags counts once.
- **Primary statistic**: U = number of distinct episodes with no label; E = sum over the episodes of the share of their usable whole-year shifts (-5 .. +5 years) at which the dated labels (known_volcanic, known_sse, earthquake, equipment, edge_gap), re-evaluated with the episode's span moved by the shift and the footprint kept, leave the episode unexplained. `common_mode` and `seasonal` describe the episode itself and are kept as observed. A shift is usable if, for every member, the moved span lies inside the grid and at least max(3, half) of the footprint sites have a valid grid time inside it; edge_gap at the moved span is judged on those sites only (a site that did not yet exist would otherwise count as a gap and inflate the chance rate: in the smoke, without this rule, the moved counts fell from 55 at -1 year to 34 at -5 years). Episodes with fewer than 6 usable shifts are listed but left out of U and E; their number is reported (in the Cascadia smoke 184 of 304 distinct episodes, mostly large footprints with short-lived sites: the census covers a selected part of the catalogue). Reported: U, E, U / E, and for each shift the paired counts (observed and moved) on the same episodes.
- **Reading, fixed now**: U / E < 1 says the labels attach more often than chance and the explained part (E - U) is the part of the census that known causes account for beyond chance. U itself is **not** a count of new phenomena; with top K always filled, unexplained episodes include the noise tail of every tile. No threshold on U / E makes any episode a candidate. The census result is the pair (U, E) with its per-shift range, globally and on the blind tiles only.
- **Secondary, described only**: the same per lag, per owner tile, and per tile group; the per-tile U - E as a map.

#### Withdrawn section 8: Label quality: mislabel rates (milestone point 5)

Under v2 the mislabel rate comes from stage B (section 21: injected signals in the high-support class through the attribution); the list label's chance level from random dates (section 17). The rates below stay as descriptions.

Per label, three numbers are reported, globally and per lag:
- **False-attachment rate**: the share of census episodes carrying the label at the moved spans (per episode the mean over its usable shifts, then the mean over episodes). This is the rate at which the label attaches to an episode by chance at that place.
- **Observed rate** on the same episodes against it (and, separately, on all episodes). For `edge_gap` this is the requested comparison of the edge share with chance (the label fired on most true events in T018 to T020).
- **Rate on listed events**: the share of episodes matched to a compiled list (known_sse or known_volcanic) that also carry each artefact label: the rate at which a real, listed event is mislabelled as an artefact.

Measured first on the tuning regions (smoke, before 2018; section 12), then in the run over the tiles that overlap the six list regions. The equipment label's false-attachment rate is also the negative control of section 9.2. A label whose observed rate is not above its false-attachment rate explains nothing and is reported as such; the census keeps it in (fixed now), so U is conservative (lower) when labels are weak, and E carries the same weakness.

#### Withdrawn section 12: Smoke run (tuning region, before 2018)

This section records the smoke under the first census. The v2 looks (including central Europe and the central US control) are in section 17.2.

`smoke` on tuning regions with data before 2018-01-01, reusing existing P outputs (T018 station stage, T019 P network stage; region box as core and extended box). Run on Cascadia (K 44), Hawaii (K 10) and SW Japan (K 118). Ranking per region 12 s (Hawaii), 116 s (Cascadia), 1124 s (SW Japan, K 118); attribution and census 2 to 56 s.

| | Cascadia | Hawaii | SW Japan |
|---|---|---|---|
| distinct episodes (lags 3, 7, 14) | 304 | 49 | 381 |
| census episodes (>= 6 usable shifts) | 120 | 32 | 233 |
| U / E | 54 / 53.0 | 24 / 24.9 | 66 / 66.7 |
| known list label, observed / moved | 0.058 / 0.079 | 0.094+0.094 / 0.020+0.075 | 0.403 / 0.343 |
| earthquake | 0.058 / 0.073 | 0.062 / 0.043 | 0.348 / 0.379 |
| equipment | 0.058 / 0.072 | 0.031 / 0.058 | 0.000 / 0.005 |
| edge_gap | 0.092 / 0.043 | 0.094 / 0.090 | 0.026 / 0.019 |
| common_mode (no chance rate) | 0.41 | 0 | 0.31 |
| seasonal (binomial) | 0.025 | 0 | 0.004 |

Rates are on census episodes; observed / at moved dates. Rates on episodes matched to a list (Cascadia 21, Hawaii 5, SW Japan 164): edge_gap 0.67, 0.40, 0.28; equipment 0.48, 0, 0.03; earthquake 0.24, 0.20, 0.46.

What the smoke says about the design (before any global data are seen):
- **The census has almost no contrast on tuning regions.** U is about E in all three: at the distinct-episode level, after joining all streams and lags, no label attaches clearly more often at the real dates than at moved dates, including the compiled slow-slip list in Cascadia (0.058 against 0.079). The global U / E is therefore expected near 1 whatever the network holds, and would not separate "known causes explain the census" from "they do not". This is a property of the label set on top-K episodes of a ranking without a false-alarm level, not a result.
- The first label draft was degenerate (seasonal 99.7 %, earthquake 80 %, edge_gap 72 %; U = E = 0); the registered rules above are the second draft, set on Cascadia only, then checked on Hawaii and SW Japan without change.
- 61 % of the Cascadia distinct episodes (35 % in Hawaii, 39 % in SW Japan) have fewer than 6 usable shifts and are outside U and E.
- Equipment negative control (section 9.2) passes in all three (observed not above twice the moved rate). In SW Japan lag 30 is not covered (more than half of its streams flagged).


## 19. Confirmation and positive control

### 19.1 List-contrast run before the global run: verdict on Boso as development evidence; Hikurangi and the pooled set described

- **Roles (2026-12-16, overrides the bullets below where they differ).** The verdict rule below is applied to **Boso alone** (runner: `CONFIRM_VERDICT_REGION`). Boso drove T020, so the verdict is development evidence, reported with the result of this pre-fixed run, never as independent confirmation. Hikurangi (power at most 0.06) and the pooled census are reported as description. The verdict decides only the wording of the list figures of the global run.

- **What it tests.** The census settings (8-stream class, random-date chance, saturation rules, criterion) were fixed without Boso and Hikurangi, and no output of the census exists there: the check is **out-of-sample for the census settings**. It is **not blind for the detector**: T020 showed that P ranks their listed events (recall passed at lags 7 and 14, mainly on Boso; matched entries inspected). A pass confirms the statistic, not P.
- **Run** (`lineA_global.py confirm`, gated by this pre-registration): station and network stage of P anew on the T020 boxes (data before 2019, T020 station lists, K 10 and 17, passes A+B and A), ranking, attribution, census of section 17 with the rules of 17.3, pooled over both regions (n, M, S and variance summed). Both lists are testable by the rule of 17.3 (coverage 0.17 and 0.18).
- **Outcome rules (fixed now; applied to Boso alone):** fewer than 5 testable episodes: "not testable"; M - S >= max(3, 2 sd): "contrast seen on Boso"; otherwise "contrast not seen on Boso". The result is development evidence and is reported with this run's numbers. It gates nothing and changes no rule of the global run, whose list figures stay descriptive in every case (section 0); it only decides whether the list figures may be described as "the list label separates listed events from chance on the one region where it could be checked". Hikurangi and the pooled census are reported with the same numbers, without a verdict.
- **Feasibility and power** (lists, K, T020's recall outcome and the re-score of 17.2 only; no census output of Boso or Hikurangi looked at). Both lists testable (Boso 0.138; Hikurangi 0.274 over 2002-10 to 2010-03, section 17.5). Expected testable episodes: Boso about 8 to 19 (its list covers the whole data span), Hikurangi about 3 to 8 (only the 2002 to 2010 part). Chance per episode: Boso about 0.16 (9 entries in 22 years at one place, spans of about 90 days), Hikurangi about 0.27 (its coverage). **T from T020, not from the tuning regions:** Boso's listed events beat their shifted copies at every usable shift at lags 3, 7 and 14; of its 9 entries, 5 to 6 lie in the data span with a large signal, so T_Boso is about 3 to 5 if they reach the high-support class (unknown; a failure to reach it is information about the class); Hikurangi supports the sum with few paired entries, T_Hik about 0 to 2 inside 2002 to 2010. Pooled power (binomial model; criterion M - S >= max(3, 2 sd); needs M of 6 to 10): T 3 + 0: 0.18 to 0.45; T 4 + 1: 0.43 to 0.90; T 5 + 1: 0.62 to 1.0; T 5 + 2: 0.77 to 1.0. False-pass rate at T = 0: 0.01 to 0.05. Per region alone: Boso 0.44 to 0.75 at T 4, 0.68 to 1.0 at T 5; Hikurangi at most 0.06 (it cannot carry the test; pooled it adds episodes at a high chance level and costs about 0.1 to 0.2 of power at T_Hik 0). Reading: **the confirmation has fair power if Boso's large events reach the class, and little otherwise.**
- **Ryukyu dropped**: same list type as SW Japan (short-term events of days); by the rule of 17.3 it would very likely be untestable, and a predicted failure is not a test. **Nicoya not used**: too few events to reach M - S >= 3 alone, and not needed as the pooled pair is feasible.

### 19.2 Earthquake positive control (blind, in the global run)

- **List** (from ComCat and station metadata only, before 2019): every earthquake of M >= 6.5 with at least 15 stations with data (quality-table span covering its date) within r(M) of the epicentre (r = 288 km at M 6.5), whose epicentre lies in a run tile that is blind. From the tile table and the catalogue: 132 events (strata: 27 sparse, 82 middle, 23 dense).
- **Statistic**: H = events covered by a high-support episode (event date inside [lo, hi] and a footprint site within r(M)); chance P = sum over events of 1 - product over nearby high-support episodes of (1 - q), q = the probability that the episode, its start moved uniformly over its record with duration and footprint kept, covers the event date (analytic). **Passes** if H - P >= max(3, 2 sd).
- Chance over the footprint windows of the episodes (17.4), so the events' selection for well-instrumented years is matched by the draws. False-pass rate with a correct chance level, by simulation over 132 events: 0.02 to 0.03 at chances 0.1 to 0.4 per event. A pass needs a recall of about 0.15 to 0.5, depending on the chance.
- Reading: **above chance** or not, nothing more. A pass does not show that the census unit reliably contains large co-seismic offsets; the recall per magnitude class (6.5 to 7, 7 to 7.5, >= 7.5) is reported with its 95 % interval. Episodes owned by a not-blind neighbour tile can score a hit (their footprint reaches into the blind tile).

#### 19.2.1 Strata by predicted observable displacement, declustering and reading (2026-12-16; the reading of record)


Code: `scripts/lineA_global.py` (`control_events`, `control_dependence`, `read_gcmt_centroids`, `match_gcmt`,
`fault_size_m`, `control_fault`, `kth_horizontal_mm`, `displacement_stratum`, `control_displacement`,
`control_reading`, `recall_by_displacement`, `quake_control` with the fields `by_displacement`, `reading`,
`recall_by_displacement`, `dependent_removed`, `dependent_by_relation`, `dependent_hits`). Settings in `census_v2_settings()`: `quake_control`,
`quake_control_decluster`, `decluster`, `decluster_min_mag`, `quake_control_displacement`, `quake_control_reading`,
`disp_*`, `gcmt_*`, `fault_*_wc94`, `rigidity_pa`, `poisson`; file `gcmt_ndk` in `registered_files()`. Tests:
`tests/test_lineA_global.py`, class `TestControlDisplacement`.

- **Declustering.** Before any figure, the control list is declustered by the windows of Gardner and Knopoff
  (1974; Bull. Seismol. Soc. Am. 64(5), 1363-1367), the rule already used for the Line B event set
  (`lineb_power.decluster_gk74`). It is applied to the ComCat rows with M >= 6.5 dated before 2019-01-01 (the
  catalogue is read only up to the first 2019 row). In decreasing magnitude, earlier first among equal
  magnitudes, each event not yet dependent makes every smaller or equal event dependent that lies within its
  distance window, 10^(0.1238 M + 0.983) km, and within its time window, 10^(0.032 M + 2.7389) days for
  M >= 6.5, before or after it (about 71 km and 918 days at M 7; the regression fitted to the published table as given by van Stiphout,
  Zhuang and Marsan 2012, CORSSA, doi:10.5078/corssa-52382934; coefficients checked against the
  GardnerKnopoffWindow of the OpenQuake hazard toolkit, which uses the same formulas and the same M 6.5 switch;
  not checked against the 1974 table itself). Smaller catalogue rows cannot change the status of an M >= 6.5
  event, so the result equals declustering of the full catalogue for these events. Dependent events are left
  out of every figure of the control and are only counted, with their relation to the dominant event
  (aftershock: the dominant event is earlier; foreshock: it is later) and the number of them covered.
- **Strata.** For each independent control event the static horizontal surface displacement is predicted at
  every station with data at the event date (quality-table span covering the date) within r(M) of the
  epicentre; the value at rank k = 3 (largest first; 3 = the detector's minimum footprint in centre sites) is
  the event's predicted displacement d3. Strata: d3 < 2 mm, 2 to 5 mm, 5 to 20 mm, >= 20 mm (edges 2, 5,
  20 mm; lower edge inclusive).
- **Model.** Uniform-slip rectangular fault in a homogeneous elastic half-space (Okada 1985), shear modulus
  30 GPa, Poisson ratio 0.25, centred on the Global CMT centroid (latitude, longitude, depth), on the base
  nodal plane (shallower-dipping plane for dip-slip mechanisms, otherwise the first plane; the convention of
  the Line B power study). Mw from the Global CMT scalar moment; slip = M0 / (mu L W). Where the centroid is
  too shallow for the width, the fault is lowered until its top edge is 1 km deep. The flat half-space is used
  at every distance inside r(M).
- **Fault size and source check.** Length and width from Wells and Coppersmith (1994), Bull. Seismol. Soc. Am.
  84(4), 974-1002, Table 2A (p. 990), all slip types: log(RLD) = -2.44 + 0.59 M (subsurface rupture length,
  167 events) and log(RW) = -1.01 + 0.32 M (down-dip rupture width, 153 events), fitted over M 4.8 to 8.1.
  The coefficients were checked against a scanned copy of the paper; they agree with the values in the code,
  which were not changed.
- **Global CMT match.** Solutions read from the Global CMT NDK file (1976 to 2020); reading stops at the first
  solution dated 2019-01-01 or later, and nothing after it is parsed. The file's registered sha256 covers the
  whole file, including the bytes of the 2019 and 2020 solutions; those bytes are hashed, never parsed. A
  control event is matched to the solution nearest in time with |origin time difference| <= 60 s, reference
  hypocentre within 100 km of the ComCat epicentre and |Mw(GCMT) - M(ComCat)| <= 0.7.
- **Fallback.** An event without a match keeps the r(M) rule only and forms its own stratum "no mechanism"; it
  is reported, not read.
- **Figures per stratum.** H, P (analytic chance over the footprint windows, as in 19.2), null sd, recall
  with its Wilson 95 % interval; a stratum is above chance if H - P >= max(3, 2 sd).
- **Reading and its consequence (fixed before any result).**
  - The stratum d3 < 2 mm is the negative control of the chance model: the detector cannot see these steps.
    If it is above chance, the chance level is called invalid and no stratum is read.
  - Otherwise the stratum d3 >= 20 mm must be above chance. If it is not, the chain is called faulty and the
    null bound is not stated.
  - The strata 2 to 5 mm and 5 to 20 mm are described, not judged.
  - A pass shows only that the chain (tiling, quota, ownership, join, high-support class) keeps large
    co-seismic steps at the right time and place. It shows nothing about slow transients of days to weeks.
  - The reading and its consequence are written to the run's output (`quake_control.reading`) and to the
    summary. The pass rule over all independent events and the magnitude classes (6.5 to 7, 7 to 7.5,
    >= 7.5) are kept as description.
- **Comparison with stage B (descriptive).** The field `recall_by_displacement` gives, per stratum with a
  mechanism, the d3 range and median (mm), events, hits, recall with its 95 % interval, chance share and the
  excess recall (H - P) / events, in the units of the stage-B recovery curves for 3-day ramps (amplitude of
  the step at the rank-3 station). The two are not the same quantity: a co-seismic step is instantaneous and
  coincides with an earthquake, a stage-B ramp is injected into real series at random dates; the comparison
  is descriptive.

**Counts** (ComCat, station metadata and Global CMT before 2019 only; no episode output used):

- 132 control events before declustering; 40 dependent (28 aftershocks, 12 foreshocks), 92 independent.
- All 92 independent events match a Global CMT solution (the one unmatched event before declustering,
  2015-09-17 M 6.5 off central Chile, an aftershock of the 2015-09-16 Illapel earthquake, is dependent).
- Independent events per stratum (base plane): d3 < 2 mm 18, 2 to 5 mm 19, 5 to 20 mm 24, >= 20 mm 31, no
  mechanism 0. With the other nodal plane: 18, 18, 26, 30 (2 events change stratum).
- Dependent events per stratum: 7, 15, 14, 3, and 1 without a mechanism.
- Independent events per magnitude class: 36 (6.5 to 7), 28 (7 to 7.5), 28 (>= 7.5).
- d3 of the independent events (mm): minimum 0.05, 10 % 1.5, 25 % 2.6, median 7.5, 75 % 54, 90 % 249.
- With 18 to 31 events per stratum, a stratum is above chance only if its recall clearly exceeds its chance
  share; a stratum that is not above chance is not evidence of zero recall. The false-pass figures of 19.2
  were simulated for 132 events and do not apply unchanged to strata of this size.

**Disclosure.** The strata edges (2, 5, 20 mm), k = 3 and the model were set after the number of control events
per stratum had been computed from metadata (catalogue, station spans, Global CMT), and the declustering rule
was chosen after the per-stratum counts under a first, non-standard variant (dependence within r(M) of the
event, 30-day foreshock window; 79 of 132 dependent) and under the standard rule had been computed. No hit,
chance or episode figure of any kind was seen for the control events before these choices. The standard rule
was taken because it is the established method and the one already registered for the Line B event set.

**Known limits.**

- Homogeneous, flat, elastic half-space with uniform slip: no layering, no Earth curvature (r(M) reaches
  several hundred to thousands of km for M >= 7.5; the rank-3 station is normally much closer), no slip
  distribution. Displacement scales as M0 / mu, so the choice of 30 GPa moves all values by the same factor.
- The Wells and Coppersmith (1994) fits rest mostly on crustal earthquakes up to M 8.1; large subduction
  events are extrapolated.
- Fault-plane ambiguity (base-plane convention); Global CMT centroid location and depth errors (fixed depths
  for some shallow events).
- Static co-seismic offset only, horizontal only; post-seismic motion, vertical motion and each station's
  noise level are not part of d3. d3 is a property of the station geometry and the source, not of the
  detector's per-station sensitivity.
- "Data at the event date" is the quality-table span covering the date, not a solution on that day;
  co-located stations count separately, whereas the detector's footprint counts centre sites.
- Gardner and Knopoff windows are a convention: they remove some events that are independent in any physical
  sense (for example the 2012-01-10 M 7.2 event off northern Sumatra counts as a foreshock of the 2012-04-11
  M 8.6 earthquake) and keep triggered events that fall just outside the distance window (the 2005 M 8.6 Nias
  earthquake stays independent of the 2004 Sumatra earthquake). Foreshocks in this sense are events up to
  about two and a half years before a larger one within its distance window.

### 19.3 Equipment negative control (blind, in the global run)

- Events: listed NGL code-1 steps before the limit at stations whose position lies in the core of a blind run tile. Hit: a class episode whose footprint holds the station and whose span contains the step date. Chance analytic over the footprint windows. **Fails** if the hits exceed twice the chance count and hits - chance >= max(3, 2 sd); then the census is reported with the statement that equipment steps enter the class above chance and the class equipment label understates them.

## 20. Noise basis (quiet regions)

- A run tile is **quiet** if no ComCat earthquake of M >= 5 (1994 to 2018) and no compiled-list entry lies within 200 km of its **core** (17.4; before: of the extended box, which left 847 / 377 / 170 quiet core SY in the three strata).
- Denominator: **core station-years** (stations with 3 years of data inside the core), the unit in which episodes are owned (before: extended-box SY, which understated the quiet rate by about 1.7 to 2.4 times relative to the blind tiles). Tiles not blind to a tuning region are left out on both sides.
- From the tile table (code 68a1247), blind tiles only, strata < 50 / 50 to 199 / >= 200 stations counted: quiet 66 / 11 / 5 tiles, 2,509 / 1,534 / 4,832 core SY; blind non-quiet 124 / 63 / 30 tiles, 5,169 / 8,816 / 36,480 core SY. Expected quiet counts at the reference rate: 27 / 17 / 52. The dense-stratum quiet basis rests on 5 tiles (stated with it).
- Minimum basis: a stratum carries a statement if its quiet core SY expect at least 5 episodes at the reference rate 10.8 per 1000 core SY (central Europe and central US re-scored under 17.4: 87 of 8,080 SY; core = box there). Minimum 463 core SY. **In-sample:** the reference rate was read from the re-score; the 1.73 per 1000 SY of the earlier draft was a rate of the pre-17.3 rule and is withdrawn. With the reference rate, all three strata reach the minimum.
- The statistic is counted on quiet and non-quiet tiles alike (section 23), with the exposure correction for labels that fire by chance.
- Known limits: quiet tiles still hold man-made, hydrological and volcanic transients (no volcano list is used for the rule), so their rate is an upper bound on processing noise. Quiet tiles lie in stable interiors and differ in network type from active margins. A quiet core may sit next to a seismic margin within its extended box; such episodes are judged by their own labels.

## 21. Stage B in the high-support class

Stage B (section 9.1) scores each injection on its own changed members (section 9.1.3): it is recovered in the class (high_own) only if those members alone meet the 8-stream or three-lag rule; the class of a joined background episode does not count (the borrowed variant is reported beside it). Each injection recovered in the class goes through the attribution of section 6 with its own span; the share that gets a testable dated label (17.4) is the **mislabel rate** per label (labels untestable for the injected copy do not count; the rate with all observed labels is reported beside it). An injected signal is unexplained by construction, so every such label is a mislabel. Reported per amplitude band and configuration, next to the recovery fits. Recovery that survives attribution (high_own and unexplained) is the outcome that enters the exposure of section 28.

## 22. Ledger text

T021, Line A variant P over the whole network, data before 2019 (plan step 2). Written before the run. Hypothesis: none about a phenomenon. Confirmatory: (1) blind earthquake positive control in stage A, declustered, read per stratum of predicted elastic displacement at the third-largest station (from Global CMT mechanisms; the top stratum must be above chance, else the chain is called faulty and the secondary rate limit is not stated; the lowest stratum checks the chance model); (2) stage B on 17 tiles (12 primary, 5 withheld for validation): full-chain injection of elastic dislocation and inflation sources with paired baseline runs, scored on each injection's own members, 50 % and 90 % recovery amplitudes with uncertainty for recovery in the class and for recovery that survives attribution, with contamination controls (equipment-like steps, network-wide disturbances) and a validated extrapolation to every run tile; (3) equipment negative control on blind tiles (gates nothing). Development evidence: the list contrast on Boso, run once before stage A (Boso shaped the detector; never called an independent confirmation). Descriptive only: catalogue of high-support episodes with dated labels against random dates over each episode's footprint window, list contrast per region and on Hikurangi, noise comparison of quiet and blind tiles, detector response to synthetic time functions, loading contamination check, shifted-origin repeat. Primary stage-B results: detection limits and mislabel rates. Secondary, derived figure (not confirmatory): a weak rate limit per tested population over the stage-B exposure (section 28), set by the unexplained background, since the survivors number in the hundreds; stated only in the fixed wording of section 28. Order: Boso run, stage A, stage B; nothing from stage A interpreted before stage B exists. Looks at tuning data, all disclosed (section 18): seven smoke runs of the first census, five looks under census v2, re-scores 6 and 7 of the stored rankings (no list contrast in any tuning region); later setting changes without a look. Settings: pre-registration commit and code commit fe14b78 (accelerated implementation of P, `prereg/T021_execution.md`); data version and the stage-B design file in the inputs file. Outcome: pending.

## 23. Noise comparison: descriptive only (replaces the decision rule of the 2026-12-15 draft)

- The comparison per density stratum is reported as figures: U_blind and U_quiet (class episodes without a testable dated label), core SY, exposure (core SY x mean(1 - p_any)), the blind expectation from the exposure share, a binomial two-sided p and Holm over the strata, the tile-rate percentiles. **No verdict, no claim.**
- Why it cannot be a test: quiet tiles have no M >= 5 earthquake by definition. On active tiles the earthquake label is often untestable (chance above 0.3), so co- and post-seismic episodes count as unexplained there and an "excess" on blind tiles is expected whatever the detector does. Beside U, the count of the same episodes **without any observed earthquake label** is reported; it removes the predictable part, but it is not a calibrated comparison either (an earthquake label at chance also removes unrelated episodes).
- Top K is a quota per extended box: the figures describe how often top-K episodes reach the class without a testable explanation, not a count of events.
- Allowed wording: "On blind tiles, N of M high-support episodes carry no testable dated label (quiet tiles: n of m); this is a description; the comparison has a predictable direction and no claim is made from it."

## 24. Decision entry

D028 and D029 in `log/DECISIONS.md`.

## 25. Detector response to synthetic time functions (descriptive deliverable)

P's response to steps, ramps, ramp-and-return pulses, logarithmic relaxation and a source propagating along strike is measured on the stage-B machinery (response job, section 9.1): recall (any, high-support), timing bias (first day of the distinct episode minus onset; last day minus end of the change) and fragmentation (distinct episodes per recovered injection). It describes what kinds of transients the catalogue can hold and how their dates are shifted; it carries no pass or fail.

## 26. Tile margins: audit (2026-12-16) and shifted-origin repeat

- **Inputs are complete by construction.** The network stage of a tile reads every station within 2,800 km of the extended box: the largest common-mode ring (2,500 km, lag 14 pass H) plus the 300 km neighbourhood. The distance to a box is computed by sampling its edges every 0.05 degrees; the sampling can only overestimate a distance, by at most d^2 / 2D (d at most 3 km along the edge), well below 1 km at every distance that matters. The longitude margin is set at the extended edge furthest from the equator, so the margin is at least 2.5 degrees of arc (278 km) in every direction, at high latitude too.
- **Ownership was not complete.** A detection site lies within the extended box of the tile that ranks it, but an episode's detection sites spread up to 692 km from their centroid in the tuning regions (more than 278 km for 0 % of episodes in Hawaii, 5 to 9 % elsewhere). A tile could therefore drop an episode whose centroid lies in a neighbour's core while the neighbour sees only part of it, and episodes with their centroid in the core of a tile that does not run were always dropped. Fixed before registration by the ownership rule of section 3; the cost is duplicates, which the join merges, counting streams within one tile only (section 3) so that copies do not raise the class.
- **Shifted-origin repeat (robustness, registered):** the tiling with its origin shifted by half a core in latitude and longitude, rerun on 6 tiles chosen by rule (stage-B runner, `shifted`; rule and matching in section 9.1.7) after stage A; reported as the share of high-support distinct episodes reproduced. Descriptive.

## 27. Loading contamination check (descriptive)

The NGL loading predictions (on disk, data before 2019) are passed alone through the identical chain on 3 tiles (stage-B runner, `loading`; section 9.1.6). Reported: the share of the tile's top-K and high-support distinct episodes that loading alone reproduces, against the same share with whole-year shifted dates. A large share marks the class as loading-contaminated in those tiles; it changes no rule of this run. Built and smoke-tested on Hawaii only (a code check, not a result).

## 28. Null estimand (secondary, derived figure)

- **Status.** The rate limit below is a secondary, derived figure, not a confirmatory result. It costs no compute of its own (arithmetic on the stage-B fit and the census counts). The primary stage-B results are the detection limits and the mislabel rates.
- **Wording (fixed; used in section 28 outputs and in any abstract or summary line):** "The census does not constrain the rate of isolated transients of class j below about X per station-year. This limit is set by the number of unexplained episodes in the catalogue, not by the sensitivity of the search; it is an upper limit, not an estimate, and not evidence that such events are rare. Where the limit lies beyond the event density tested by injection, no limit is stated."
- The words "rate bound" are not used in a title, abstract or summary without the words "weak" and "set by the unexplained background". The figure is never used to call the null strong. A tighter limit would need a subset of survivors selected by criteria fixed in advance (a follow-up pre-registration, not part of T021).
- **Gate (enforced in code).** The subcommand `bound` reads the stage-A evaluation file: it states nothing unless the earthquake control's reading is "chain keeps large steps" (19.2.1; "chain faulty" and "chance level invalid" both stop it), and it raises if the census survivors per tile (`survivors_by_tile`, written for every run tile with zeros included) lack any exposed tile. The output records the sha256 of the evaluation file.

- **Measure.** The bound is stated in the measure the stage-B injections sample, not per area: events centred within 10 km of a core station that lies at least 100 km inside the core of a run tile, with onsets uniform over the station-time of those stations' onset windows (from two years after the station's first day to its last day before 2019 minus the duration and 180 days). The rate is per station-year of this measure. The outer band of each core (the 100 km next to its edges, about half the core's area [S]), offshore areas and areas without stations are excluded; there ownership, the rescue of episodes across tile edges and the per-box quota act in ways stage B does not sample.
- **Populations** j: ramp duration (3, 10, 30 days) x footprint (small, medium, large) x geometry (thrust, strike-slip, Mogi) x amplitude band (octaves 1-2, 2-4, 4-8, 8-16, 16-32 mm; the last includes 32), season averaged: 135 populations.
- **Detection probability** p_tj: the probability of the outcome **surviving** (high_own and cause "unexplained", 9.1.3 item 5), from the stage-B fit, evaluated at the band's **lower edge** (p rises with amplitude, so this is conservative for the band). For a measured tile: the main model's slope and configuration effects with the tile's own log2 A50 at the reference configuration; a tile censored above 32 mm has p = 0, a tile censored below 1 mm is given A50 = 1 mm. For an unmeasured run tile: the extrapolated A50, used only if the extrapolation is established (9.1.5 item 6) **and** the population's footprint class and band passed the validation count check (9.1.5 item 7); otherwise the population is "not extrapolated" and only the 17 measured tiles are exposed.
- **Exposure:** E_j = sum over the centre stations of the exposed tiles of their onset-window years (for the population's duration) x p_tj. The onset-window years per tile and duration are fixed in the design file before any run.
- **Bound:** UL95(n_j) / E_j per station-year, where UL95(n) is the exact 95 % Poisson upper limit of a count n (chi-square form; 3.00 for n = 0) and n_j = **all** surviving high-support distinct episodes of the census owned by the exposed tiles (all survivors, since their population cannot be told). Background is not subtracted (conservative). "About 3 / E" applies only to the case n_j = 0.
- **Uncertainty:** the bound is computed over 1000 draws: per draw, slope and configuration effects from the tile-cluster bootstrap, each measured tile's A50 from its own bootstrap, and one common normal shift with sd = validation RMSE for all extrapolated tiles (common, so that extrapolation errors do not average out). The median and the 84th percentile are reported; the 84th percentile is the bound of record. Code: `lineA_stageB.py` (`null_bound`, `bound_gate`, subcommand `bound --evaluation`, tested); settings in the design file.
- **Scope of the claim:** the bound speaks only of isolated, non-recurring events at rates far below K per tile and record. Stage B measured p at one to six injections per run at least 365 days apart; at higher densities events compete for the K slots and recurrent ones are absorbed by the station stage's seasonal terms or labelled seasonal, and expected count = rate x exposure is not shown. A population whose bound of record implies more events in some exposed tile's sampled station-time than injections per run at that tile is reported as **beyond the measured density**: no limit is stated for that population (the number is kept in the output file only). Nothing is said about amplitudes below 1 mm, durations, footprints or shapes outside the stage-B design, the outer band of the cores, offshore areas or areas without stations.
- **Expected strength (written before any result):** in every tuning region the unexplained class was nearly the whole high-support class, at 5.5 to 11.9 per 1000 station-years, so n_j will be in the hundreds and the bound n-dominated. Assumed below [M]: survivors scale with the core station-years of the exposed tiles at that rate, and one p for all exposed tiles. With the measured tiles alone (9,400 core station-years, 3,894 onset-window years for 10-day ramps [V from the design file]) n is about 52 to 112 and the bound of record about 0.03 to 0.07 per station-year at p = 0.5 (0.02 to 0.04 at p = 0.9). With all run tiles exposed (135,755 core station-years, 56,595 onset-window years [V]) n is about 750 to 1,600 and the bound about 0.03 to 0.06 per station-year at p = 0.5. That is one event per centre station every 15 to 35 years: a weak bound, and for most populations beyond the measured density.
