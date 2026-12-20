# T023: follow-up of the T021 census above the measured detection limit (data before 2019): results

Ledger entry T023. Registration: `prereg/T023_census_followup.md` with `prereg/T023_inputs.json`; decision D032. Registered at commit `25b9faa`; run at `91d918a`, which differs from `25b9faa` only in the ledger row (`log/LEDGER.md`, not bound). Amendment 1 (`prereg/T023_amendment1.md`): the signal-presence failures that section 6 counts as misses were missing from the efficiency rows; the statements were recomputed from the run's journals with them counted. Run outputs (not in the repository), SHA-256:
- `T023_results.json` (as run) `b6eb3854...d3478`;
- `T023_results_amendment1.json` (registered statements; gated restate at `16647c6`, amendment committed at `ffc10ac`, the restate's attribute fix at `16647c6`) `233cda80...62429`;
- `calibration.json` `56a1f455...45071`;
- `exposure.json` `657602ff...24273`;
- `census.json` `4f746654...29a01`.

## What was run

T021 produced a census of high-support episodes, almost all without a testable label. T022 measured how large a transient must be for that class to recover it. T023 follows up, by fixed rules, the census episodes of the 87 population tiles of strata S2 to S4, where T022 measured a 90 % recovery at or below X = 20 mm for 3-day and 7-day ramps.

For each episode, a step-fit estimator measured the net horizontal offset at its sites. d3_hat is the third-largest site offset. It was compared with the same estimator at 100 random dates of the episode's own window, on the same sites. An episode was selected if d3_hat >= X/2 and it exceeded this paired null on at least 95 % of at least 50 valid dates.

Each selected episode went through a fixed battery of checks:
- known events;
- co-seismic (strong and weak);
- post-seismic;
- equipment and processing;
- recurrence in other years;
- volcanic;
- loading.

An exhaustive, ordered outcome rule assigned one outcome to each episode. The same chain ran on the T022 thrust and strike-slip injections of S2 to S4 (efficiency, mislabel rate, gates) and on the T022 contamination controls (artefact gate). The accepted exposure came from 2000 placement draws per tile.

**The registered statement** is a rate limit, R95 = N95(N_open) / (ε_open,low x T):
- N_open counts all outcomes except "explained (strong)";
- N95 is the one-sided 95 % Poisson upper limit;
- ε_open,low is the 5th percentile of the tile bootstrap of the efficiency;
- T is the accepted exposure in tile-years.

The joint level of the two bounds is nominally about 90 % (not demonstrated). Two gates apply:
- efficiency: if ε_open,low < 0.5, the statement is "not informative";
- density: if 2 x R95 > 0.1, it is "beyond validated density".

## Run checks

- **Registration gate.** The run checked the registration before starting: the pre-registration, the inputs file, the code and every loaded module matched their registered hashes, and the tree was clean and pushed. After the run, the bound input files (77 entries, including the registered dry count and the run configuration) still match the inputs file. No bound file changed after `25b9faa`.
- **Completion.** 15,891 s; 0 failed tasks.
  - 148 calibration tasks.
  - 87 exposure tiles for the primary and 87 for the 14-day secondary; no exposure tile failed.
  - 502 census episodes; the longest took 324 s, against a limit of 3600 s.
  - No episode or injection was counted as "untestable" because of a failure. 4 injections are "untestable" by the registered rule (check 5 or 6 not computable).
- **Selection reproduces the registered dry count.** 502 episodes after step 3, 195 "amplitude not measurable" (39 %), 274 dropped at step 4 ("no net offset above the null"), 33 selected (S2 12, S3 11, S4 10).
  - Reasons for "not measurable": usable null window shorter than 365 d (117), fewer than 50 valid paired dates (54), fewer than 3 sites with an estimate (24).
- **Departure and amendment 1.** Section 6 registers that the thrust and strike-slip injections that failed T022's signal-presence check count as misses.
  - The runner built its injection rows from T022's score files, which do not contain them. The 13 of them on S2 to S4 tiles were therefore left out of the efficiency fit.
  - The runner was corrected after the run. All statements were then recomputed from the journals of the full run: no task was computed again and no new data were read.
  - The gates, mislabel shares, census outcomes, counts and exposure do not change. Every efficiency and rate changes slightly; no label changes.
  - **The registered values below are those with the 13 counted as misses. The as-run values are given in brackets.**
- **Occupied injections.** 9 thrust and strike-slip injections whose placement T022 scored as occupied are left out of the fit by T022's own fit code. Occupied placements are outside the registered scope (section 1, "unoccupied places and times").

## Registered results

### Outcomes of the 33 selected episodes (X = 20 mm)

| Outcome (in the order of the rule) | Count | Deciding check (count) |
|---|---|---|
| 1. explained (strong) | 2 | known-event list (check 1) 1; co-seismic strong (check 2) 1 |
| 2. explained (strong) by combination | 0 | |
| 3. attributed (weak, not tested) | 19 | co-seismic weak (check 2) 17; equipment, NGL code-1 step removal (check 4 (a)) 1; recurrence in other years, same size (check 5) 1 |
| 4. not localised | 10 | |
| 5. not significant | 1 | |
| 6. below threshold after removals | 1 | |
| 7. untestable | 0 | |
| 8. unexplained | 0 | |

- **Summary.** 2 episodes are explained (strong). 19 carry a weak attribution that was not tested. **12 have no attribution of any kind** (outcomes 4 to 6).
- **Totals.** N_open = 31 and N_unexplained = 0. By the registered rule only outcome 8 enters the list of unattributed episodes, so the list is empty.
- **The ten "not localised" episodes** have no known event, earthquake (strong or weak), post-seismic event, equipment campaign or volcano in use.
  - All ten keep at least 3 sites with z >= 3 and a residual d3 above their threshold. Their median d3_hat is 15 mm over a median of 104 sites.
  - Check 5 is computable for all ten and check 6 for nine. **Nine of the ten would be "unexplained" if the localisation rule did not come before it** (the tenth would be "untestable").
  - The localisation rule is not a test of reality: it fails on 13 of the 45 selected injections (29 %), which are real permanent offsets by construction.
  - The registration lists only outcome 8, and nothing is added to the list after the fact. These episodes are the natural input of a later registered test.
- **The weak co-seismic attribution.** The rule fires when an M >= 5 event occurred in the mask within r(M) of a deciding site; it drops the sites within r(M). It does not test whether the earthquake produced the offset.
  - It fires on 18 of the 33 census episodes (55 %). It fires on only 3 of the 45 selected injections (6.7 %), which were placed without regard to earthquakes.
  - Most of the 17 are therefore probably real earthquake offsets; about 2 of 33 would be expected by coincidence, and which ones is unknown.
  - In all 17 the residual d3 after dropping those sites is below 10 mm, by construction.
  - Weak outcomes stay in N_open because they are not explanations in the sense of a tested prediction.
- **By stratum:**
  - S2: 10 weak, 1 not localised, 1 not significant (N_open 12);
  - S3: 2 strong, 5 weak, 4 not localised (N_open 9);
  - S4: 4 weak, 5 not localised, 1 below threshold (N_open 10).
- **Checks that fired, whether or not they decided the outcome:**
  - co-seismic weak 18;
  - check 4 (c), incoherence, 13 (gated out, see below);
  - post-seismic 3;
  - equipment campaign (check 4 (b)) 3;
  - volcanic 1;
  - check 4 (a) 1; co-seismic strong 1; known-event list 1; recurrence (size) 1.
- **Episodes seen before.** Two of the N_open episodes are among the ten printed in the T021 summary; both have weak attributions. The two step-4 records seen during a dry count (tile b08_014) are both "amplitude not measurable" under the registered rule, so neither is in N_open.
- **Check 4 (a) chance level** at the random dates, over the 33 episodes: median 0.49, maximum 1.0.

### Gates

The gates and mislabel shares rest on the 45 selected injections of all durations (3 d 14, 7 d 12, 14 d 10, 30 d 9) and amplitudes from 8 to 64 mm, 11 of them in S2. They are small-number estimates.

- **Recurrence gate (check 5, vector form).** It explained 0 of the 45 selected injections, so the gate is not tripped and the vector form stays strong. It decided no census episode.
- **Incoherence gate (check 4 (c)).** It fired on 22 of the 45 selected injections (0.489 > 0.1), so the gate is tripped and check 4 (c) is dropped.
  - On the census it would have fired on 13 of the 33 selected episodes: 4 have a weak attribution by another check, and 9 have none (8 not localised, 1 below threshold).
  - Check 4 (c) can only move episodes between outcomes inside N_open, so N_open is the same with or without it.
- **Artefact gate.** 5 contamination controls reached the class in S2 to S4, and 0 of the 5 ended "unexplained" (share 0.0), so the flag is not raised. **The gate is evaluable by its rule, but it rests on one control and carries no information.**
  - Only one control reached the battery: a network-wide upgrade in S4, attributed (weak) by the campaign rule, check 4 (b).
  - Two network-wide upgrades were not selected, with d3_hat 9.2 and 9.99 mm against a threshold of 10 mm. Artefacts of this kind sit right at the selection threshold.
  - The co-located step had fewer than 3 sites with an estimate.
  - The translation ramp gave d3_hat 3681 mm and was "not measurable" (null window shorter than 365 d). The estimator has no defence there except that rule.
- **Mislabel rate, on the 45 selected injections:**
  - explained (strong) 0.0;
  - attributed (weak) 0.178: co-seismic weak 0.067, check 4 (a) 0.022, check 4 (b) 0.089;
  - not localised 0.289;
  - untestable 0.089;
  - unexplained 0.444.

### Efficiency and exposure

- **Accepted exposure.** T = 394.2 tile-years: S2 140.5, S3 135.7, S4 118.0 (weights 0.356, 0.344, 0.299). The 14-day exposure is T14 = 393.7 tile-years.
- **ε_open at d3 = 20 mm, pooled over S2 to S4.**
  - Point: 0.315 at 3 d and 0.258 at 7 d [as run 0.323, 0.273].
  - 5th percentiles: 0.201 and 0.177, so ε_open,low = 0.177 [0.189].
  - No stratum lacked a fit.
- **ε_cand.** Point 0.130 at 3 d and 0.154 at 7 d; ε_cand,low = 0.055 [0.056].
- **ε_open,low per stratum (3 d / 7 d / 14 d):**
  - S2: 0.042 / 0.00005 / 0.000001;
  - S3: 0.208 / 0.204 / 0.056;
  - S4: 0.019 / 0.060 / 0.247.
- **Where the efficiency is lost.** The loss happens in T023's own estimator and null, not in the battery and not in the detector (T022 measured A90 at or below 20 mm). Of the 43 injections with d3 >= 16 mm at 3 and 7 d (44 with the presence failure, a miss):
  - 3 never reached the class;
  - **16 are "amplitude not measurable"**: 9 null window under 365 d, 6 fewer than 3 sites, 1 fewer than 50 valid dates;
  - 6 are measurable but not selected;
  - 18 are selected: 10 unexplained, 3 not localised, 3 untestable, 2 weak.
  - No injection is explained (strong).

### Primary statement

| | N_open | N95 | ε_open,low | T (tile-years) | R95 (per tile-year) | Label |
|---|---|---|---|---|---|---|
| Primary, S2 to S4, 3 and 7 d, X = 20 mm | 31 | 41.8 | 0.177 [0.189] | 394.2 | 0.599 [0.561] | not informative |

- **Labelling.** The efficiency gate fails: 0.177 < 0.5. The density gate also fails: 2 x 0.599 = 1.20 > 0.1. The runner reports the first gate that fails. The primary statement is "not informative" and also beyond the density T022 validated. No rate is quoted in an abstract.
- **Measurable share (stated with it).** 195 of the 502 episodes after step 3 (39 %) are "amplitude not measurable". The limit speaks only for what the estimator can measure. With these episodes added to N_open: N_open = 226, R95 = 3.61 [3.38] per tile-year, not informative.

### Secondary statements (labelled; each carries the gates of the primary)

| Statement | N_open | ε_low | T | R95 [as run] | Label |
|---|---|---|---|---|---|
| With N_unexplained only (ε_cand) | 0 | 0.055 | 394.2 | 0.139 [0.137] | not informative |
| Per duration, 3 d | 31 | 0.201 | 394.2 | 0.528 [0.513] | not informative |
| Per duration, 7 d | 31 | 0.177 | 394.2 | 0.599 [0.561] | not informative |
| Per stratum S2 (largest over 3 and 7 d: 7 d) | 12 | 0.00005 | 140.5 | 2849 [2805] | not informative |
| Per stratum S3 (7 d) | 9 | 0.204 | 135.7 | 0.566 [0.557] | not informative |
| Per stratum S4 (3 d) | 10 | 0.019 | 118.0 | 7.54 [7.54] | not informative |
| Strict cell S3 7 d | 9 | 0.204 | 135.7 | 0.566 [0.557] | not informative |
| Strict cell S4 3 d | 10 | 0.019 | 118.0 | 7.54 [7.54] | not informative |
| Strict cell S4 14 d | 10 | 0.247 | 118.0 (14-day) | 0.583 [0.569] | not informative |
| X = 40 mm, 3 to 14 d (largest: 14 d) | 21 | 0.152 | 393.7 (14-day) | 0.506 [0.492] | not informative |
| With the amplitude-not-measurable episodes | 226 | 0.177 | 394.2 | 3.61 [3.38] | not informative |
| Without b22_009 in the efficiency | 31 | 0.197 | 394.2 | 0.539 [0.527] | not informative |
| Without the ten printed T021 episodes | 29 | 0.177 | 394.2 | 0.566 [0.530] | not informative |
| Without the two seen at the dry count | 31 | 0.177 | 394.2 | 0.599 [0.561] | not informative |

- **Per-stratum and X = 40 mm rows.** The runner stores no combined R95 for these statements, because one of their cells is "not informative". The table gives the largest R95 over the registered cells, taken from the per-cell values. The S4 7-day cell moved most: R95 2.39 [1.85].
- **X = 40 mm, per cell.** R95 is 0.244 at 3 d (ε_low 0.314), 0.308 at 7 d (0.249) and 0.506 at 14 d (0.152).
  - Its 22 selected episodes: 1 strong, 17 weak, 3 not localised, 1 not significant, 0 unexplained.
- **Covariate fit** (log2 live sites at onset). ε_open,low = 0.159, a change of -0.019 [-0.018]; below 0.05, so no flag.
- **Without the two seen at the dry count.** Neither episode is in N_open, so this statement equals the primary.
- **Density gate.** Every R95 above is larger than 0.05, so every statement also fails the density gate.

## What it means

- **The rate limit is not informative.** The efficiency gate fails by a factor of about 2.8. Per stratum, the efficiency falls to near zero in S2 at 7 d.
- **What the 33 selected episodes show.**
  - 2 are explained (strong).
  - 19 carry weak, untested attributions; 17 of them are near earthquakes, where 2 of 33 would be expected by chance.
  - 12 have no attribution. The registered list of unattributed episodes is empty only because "not localised", "not significant" and "below threshold" come before "unexplained" in the ordered rule. Nine of the ten not-localised episodes would otherwise be unexplained, and the localisation rule rejects 29 % of the injected real offsets.
  - The result therefore does not support a statement that no unexplained transients were found.
- **Power.** A real transient of 20 mm would reach the unexplained outcome with probability 0.13 to 0.15 (point), 0.055 (5th percentile).
- **Comparison with the injections.** 44 % of the selected injections end "unexplained", against 0 of 33 census episodes. This contrast is a count, not a test. It largely dissolves once 9 or 10 of the 33 census episodes sit one rule before "unexplained" and 18 of 33 lie near earthquakes.

## What the limit does not cover

As registered (section 7 of the pre-registration):
- (i) durations other than 3 and 7 d, including 4 to 6 d;
- (ii) transients denser than T022's sparse rule, or overlapping a census episode;
- (iii) placements T022 could not accept;
- (iv) any sub-population with efficiency below the design average, such as transients seen by exactly three sites with gappy data;
- (v) Mogi, vertical-only and reversing sources;
- (vi) S1, 30-day ramps, and the blind, not-measurable and development tiles.

In addition, 39 % of the census episodes after step 3 (195 of 502) are "amplitude not measurable" and enter no primary count. The same estimator loses 16 of 43 injections at d3 >= 16 mm the same way.

## Limits

- **Weak attributions.** 17 of the 19 weak attributions rest on the weak co-seismic rule, which does not test causation. N_open counts them, so the limit is safe against them; the outcome counts are not.
- **Localisation.** The localisation rule, placed before "unexplained", removes 29 % of the selected injections and 10 of 33 census episodes from the list.
- **Artefact gate.** It carries no information: 1 of 5 controls reached the battery. With check 4 (c) gated out, the campaign rule is the only check that caught a network-wide upgrade.
- **Efficiency.** The cells and X were chosen on the same injections that measure the efficiency (upward bias). S3 rests on about five tiles in substance. ε_low is a nominal bound. The gates and mislabel shares rest on 45 injections.
- **Amendment.** The amendment corrected an execution departure after the results had been read. It changes no label, and its direction (lower efficiency, higher limit) is the conservative one.
