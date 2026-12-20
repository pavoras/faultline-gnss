# T024: differences between colocated GNSS stations (data before 2019): results

Ledger entry T024. Registration: `prereg/T024_colocated_differences.md` with `prereg/T024_inputs.json`; decision D033. Run outputs are in `D:/Faultline/runs/T024/` (not in the repository). Some of the work was AI-assisted.

## Registered reading

**Not met.** Every one of the four combinations (band B1 or B2, horizontal or vertical input) is determined, and each fails the recovery condition at both 7 and 30 d. Confusion and flag load are met.

- **Recovery fails in all 8 primary cells.** The post-veto A50 upper interval endpoint is above 16 mm in every cell, and A90 is above 64 mm in every cell.
- **Confusion is met** in all four band-durations. **Flag load is met** in B1 and B2.
- **Integrity is intact.** The run is complete with no failed task, and the zero-replay and equal-motion checks passed.
- **Statement C, as registered:** more raw episodes than in any simulated repeat means the simulated noise law does not describe the differences. It is not evidence of ramps and no episode is an exceedance at the 5 % level. In every band the observed raw episode count exceeds every simulated repeat, so the 5 % interpretation is withdrawn for the whole screen.
- The registered sentence for this reading is: "The present line of transient screening is not worth continuing at this design." It states the outcome of the registered rule for the design that was run. The next section says how far the data support it.

## Run checks

- **Load.** 2,804 stations expected, 2,804 loaded, none failed. The roster equals the loaded set in every band.
- **Tasks.** 0 errors in every stage of the task store.
- **Keys.** 18,750 trials: 10,500 ramps and 8,250 controls. The 3,750 B0 rows are unplaceable, as registered.
- **Signal checks.** The largest injection error is 1.6e-10 mm over 15,000 trials; no integrity error.
- **Open or unknown.** None in row 0 and none in any E or control cell.
- **Work check.** It was unavailable for 261 of 318 raw B1 episodes and 28 of 48 raw B2 episodes. As registered, only positive evidence vetoes.
- **Cutoff.** u = 36.885 (the 190th of 199 simulated maxima; range 22.08 to 42.83; none infinite).

## Noise law

| Band | Observed raw episodes | Largest simulated repeat | Repeats at least as large |
|---|---:|---:|---:|
| B1 | 318 | 1 | 0 |
| B2 | 48 | 0 | 0 |
| B3 | 343 | 0 | 0 |
| B4 | 611 | 0 | 0 |
| all | 1,320 | 1 | 0 |

Breaches occur in every band for episode counts, the 50th to 99th percentiles of the within-pair maximum, and the pooled score tail. The observed 99.9th percentile of S in B1 is 4,421. Observed raw episodes at omitted logged dates: B1 10, B2 1, B3 1, B4 7. All 9 simulated repeats with a crossing at u had it in B1.

## Recovery (post-veto, 50 trials per rung)

| Cell | Sites | A50 (mm) | A50 90 % interval | A90 | Hits/50 at 16, 32, 64 mm |
|---|---:|---|---|---|---|
| B1 7 d H | 46 | 33.3 | 26.6 to 40.3 | >64 | 8, 24, 41 |
| B1 7 d V | 46 | >64 | >64 | >64 | 0, 1, 14 |
| B1 30 d H | 44 | >64 | 40.3 to >64 | >64 | 7, 17, 24 |
| B1 30 d V | 44 | >64 | >64 | >64 | 0, 2, 15 |
| B2 7 d H | 40 | 35.9 | 26.7 to 49.1 | >64 | 8, 23, 35 |
| B2 7 d V | 40 | >64 | >64 | >64 | 0, 0, 7 |
| B2 30 d H | 38 | >64 | >64 | >64 | 3, 9, 15 |
| B2 30 d V | 38 | >64 | >64 | >64 | 0, 1, 7 |

Pre-veto A50: B1 7 d H 29.6, B1 30 d H 64.0, B2 7 d H 33.9; all other cells above 64 mm. No cell has a hit at 1 to 4 mm. All eight cells have 38 to 46 sites, 0 failed bootstrap draws and a complete baseline. The vetoes add little: the row-5 loss is 0 in all primary cells except B1 7 d H (0.02 to 0.04) and B1 30 d H at 64 mm (0.02).

## Confusion

Post-veto false labels are 0 in every arm (zero change, equal motion, dropout, steps, spikes) and at every amplitude in B1 7 d, B1 30 d, B2 7 d and B2 30 d. Before the shape check, step controls at 8 and 16 mm gave 1 and 3 false labels (B1 7 d), 0 and 4 (B1 30 d), 0 and 5 (B2 7 d), 0 and 1 (B2 30 d). The 7 d dropout control is empty by design (see below).

## Flag load (7 and 30 d, pooled at u)

| Band | Scorable pair-years | Raw episodes | Survivors of rows 1 to 5 | Survivors per 10 pair-years (limit 1) | Raw per 10 pair-years | Onset days covered (limit 5 %) |
|---|---:|---:|---:|---:|---:|---:|
| B1 | 2,661.0 | 318 | 0 | 0.00 | 1.20 | 3.72 % |
| B2 | 888.2 | 48 | 0 | 0.00 | 0.54 | 1.37 % |

Survivors of rows 1 to 5 in the other bands: B3 4 of 343 raw, B4 30 of 611. Of these, row 6 labels 4 (B3) and 11 (B4); none is labelled as a seasonal recurrence (row 7); row 8 (seismic context) labels 0 and 4; the remaining 0 (B3) and 15 (B4) reach row 9, in B4 with incomplete checks for 4. No episode is a candidate; no individual significance follows.

## What the result does and does not show

The registered reading is "Not met" and no integrity rule changes it. An A50 of 33 mm or more is, however, probably not a property of the differences themselves. Two features of the design probably produce it; the first is established, the cause of the pair's maxima and the size of the second in this run are not. Checks after the run found the following.

1. **One pair sets the cutoff.** In the 199 repeats, the pair UPO5/UPO6 (B1) holds the maximum in 173; six B1 pairs hold all 199 maxima, and all 19 simulated windows above u are on UPO5/UPO6. The 190th maximum recomputed without UPO5/UPO6 is 30.1, without the six pairs 20.1; computed on B2 alone 17.3, B3 14.2, B4 18.0 (recomputed from the task store; certain). The simulated maximum score of a median pair is 4.1, of the 90th percentile pair in B1 6.2, of the 99th 18.2. A likely cause is that the noise simulation restores per-epoch endpoint scales while the screen divides by one whole-record scale per pair. This was not verified pair by pair.
2. **Ramps are lost at the raw crossing of u, not at the vetoes.** Hits at the raw crossing (stage 0) at 1, 2, 4, 8, 16, 32 and 64 mm are 0/0/0/1/11/28/44 (B1 7 d H), 0/0/0/2/8/18/27 (B1 30 d H), 0/0/0/0/8/25/40 (B2 7 d H) and 0/0/0/1/4/14/22 (B2 30 d H). Later stages remove at most 7 of 50. Occupied placements are 0 or 1 per cell.
3. **The sustained-ramp score normalises itself.** The offset left by a ramp is refitted without a step term and the scale is recomputed in each trial, as registered. On synthetic white noise (0.6 mm, package functions) the onset score stops growing with amplitude: mid-record placements saturate at S of about 7 to 48 at 30 d and 2 to 40 at 90 d from 8 to 64 mm. This probably explains why 23 of 50 B1 30 d H trials miss at 64 mm and why recovery falls with D. The saturation is certain for synthetic noise; its size in the run is likely, not measured (trial scores are not stored).
4. **So the A50 values are probably properties of this design, not of the data's floor.** The 30 d noise floor of R (B1 to B4) is 0.52 to 0.73 mm in E, 0.62 to 0.73 mm in N and 1.72 to 2.01 mm in U; none of these explains an A50 above 33 mm.
5. **"Not met" probably survives a lower cutoff.** With a band cutoff near 17, the 7 d horizontal A50 would scale to about 15 to 17 mm, so the upper interval end would stay above 16 mm; the 30 d cells would stay censored through point 3. This is a scaling estimate, not a rerun. How sure: likely, not established. A lower cutoff would also raise the flag load: the observed median within-pair maximum S is 15.2 (B1) and 11.7 (B2) against 4.1 simulated. The flag load below u was not computed.
6. **The 7 d dropout control is empty by design.** Dropping three days exceeds the allowed gap floor(7/3) = 2, so support is lost in 50 of 50 trials at 7 d in B1 to B4 and its confusion count is 0 by construction. "Confusion met" for dropout at 7 d carries no information. This is a flaw of the registration, not of the code.
7. **Harmless items.**
   - Edge counts rise at the supported-duration stage (B1 402 against 359, B2 145 against 125, B4 1,593 against 1,341): 55 B1 edges have 7 d mask support but fail the 1,096-day rule, and section 5 asks for mask support of unscorable pairs.
   - The missing-day veto share is not reported separately. It is bounded by the row-5 loss (at most 0.06), and A90 already fails at stage 0.
   - The runner has a `pilot` task class (10 tasks, one site each of repeats 1 to 10) not listed in section 11. It uses the same task and seed stream as a null site task and serves only as a storage bound.

**Checked and found consistent:** all eight recovery cells, pre-veto A50, confusion counts and flag load against the stored outputs; u comes only from simulated maxima, so the extreme observed scores do not inflate it; units; the same u for data, repeats, trials and controls; placements from supported onsets only.

**Not verified:** the cause of the UPO5/UPO6 maxima; the flag load below u; self-masking on real pairs; the scaling in point 5.

**What may be concluded.** The registered screen cannot recover 16 mm ramps, probably because one B1 pair (UPO5/UPO6) sets its single cutoff and sustained injections probably inflate their own scale (the cause of that pair's maxima and the size of the self-masking in the run are not verified). Separately, 1,320 observed raw episodes against at most 1 in any simulation show that the simulated noise law does not describe the differences. A design that avoided these two features would need a cutoff not governed by the family maximum over unequal pairs, a trial scale the injected offset cannot inflate, a dropout control within the 7 d gap limit, the missing-day share, and a null that reproduces the observed tails.

## Descriptive results

Section 0 asks for statements A and B regardless of the screen.

**A. Primary floor of R in mm** (median of site medians; daily / 30 d):

| Band | E | N | U | Pairs / sites |
|---|---|---|---|---|
| B0 | 0.38 / 0.15 | 0.39 / 0.18 | 1.78 / 0.77 | 86 / 61 |
| B1 | 0.60 / 0.52 | 0.75 / 0.62 | 2.78 / 1.72 | 359 / 224 |
| B2 | 0.65 / 0.62 | 0.80 / 0.66 | 3.01 / 1.88 | 125 / 66 |
| B3 | 0.74 / 0.67 | 0.84 / 0.69 | 3.22 / 2.01 | 180 / 101 |
| B4 | 0.86 / 0.73 | 0.94 / 0.73 | 3.48 / 2.01 | 1,341 / 550 |

**B. Real minus sham exceedance, percentage points, 90 % interval.** "Comb." is antenna, receiver and joint changes together (complete/eligible changes; sites). A is antenna, R receiver, AR joint.

| Band | Comb. | A | R | AR |
|---|---|---|---|---|
| B0 | -2.5 [-100, 100]; 18/18; 14 | -45.0 (1 site) | 0.0 [-100, 100] | none |
| B1 | 14.4 [8.7, 20.9]; 107/108; 65 | 34.6 [21.7, 52.6] | 3.5 [-0.5, 7.9] | 33.3 [12.5, 57.1] |
| B2 | 32.0 [22.2, 49.7]; 42/43; 24 | 55.6 [39.5, 90.0] | 0.0 [-0.5, 6.5] | 50.0 (no interval) |
| B3 | 15.8 [7.1, 37.3]; 19/21; 15 | 12.5 (no interval) | 16.7 (no interval) | 20.0 (no interval) |
| B4 | 23.3 [16.4, 36.1]; 216/216; 123 | 35.3 [25.7, 55.2] | -0.5 [-1.1, -0.1] | 41.0 [20.4, 66.0] |

These measure association with a change label only. Logged-step control: 0 of 120 logged changes gave an apparent ramp passing rows 1 to 3.

## Not foreseen by the registration

- Section 10 expected recovery to pass and confusion and flag load to limit; the result is the reverse.
- The observed score tails are extreme: the 99th percentile of the within-pair maximum S is 3,503,447 (B1), 44,955 (B2), 218,920 (B3) and 62,944 (B4).
- No output separates missing-day losses for injections (see point 7).
- Null repeats 1 to 10 hold 830 tasks, the others 831, because of the `pilot` class.

## Limits

No physical rate, upper limit or detection claim follows. The 5 % interpretation of the cutoff is withdrawn. A50 and A90 average over the tested placements with 50 draws per rung, and the site intervals ignore dependence beyond 5 km and the uncertainty of the fitted cutoff.
