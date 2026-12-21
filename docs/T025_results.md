# T025: fixed examination of the T023 episodes without attribution (data before 2019): results

Ledger entry T025. Registration: `prereg/T025_unattributed_followup.md` with `prereg/T025_inputs.json` (commit b4c5d1b); deviation before binding, prereg section 10 and decision D036 (commit 5c28106); pass-1 binding `prereg/T025_binding.json` (commit 2fa4888); decision D035. Run outputs are in `D:/Faultline/runs/T025/` (not in the repository; the per-item results file stays there). Some of the work was AI-assisted.

## What was registered

The 12 selected T023 census episodes without attribution (10 not localised, 1 not significant, 1 below threshold after removals) were to be reproduced with the frozen T023 estimator and examined with five fixed artefact checks (A1 logged change, A2 partner station, A3 neighbour support, A4 footprint-wide offset, A5 rate change instead of a step), their union, and two tests for positive evidence (P1 physical source model, P2 independent second solution). The identical blind chain ran on comparison sets: attributed real earthquake offsets (E_cs), injected sources (I), artefact controls (C_a, the T022 contamination controls; C_b to C_d, synthetic steps) and random dates (R). Gates on those sets decide which readings of the 12 are informative.

**Selection chain** (prereg section 1): 914 T021 high-support episodes, 502 in the 87 population tiles, 33 selected by T023 step 4, 12 without attribution. The T023 step-4 null was revised three times after counts were known. The 12 are a post-hoc set; no significance attaches to them or to anything T025 says about them.

## What ran

Pass 1 (reproduction and availability) ran on 1,333 items, of which 493 reached the checks; pass 2 (checks) and P1 ran on the 493. No task failed and all 12 episodes were reproduced (no class T). All six checks stayed in use: no fire share on I_primary or E_cs exceeded 0.2 (largest A4 on E_cs, 1 of 11).

## Registered reading

**Not informative.** By the registered rule every one of the 12 reads "run not informative", and no episode is eligible for a follow-up registration.

- **G1d fails.** On the C_d controls (a synthetic step on the footprint stations), A4 was evaluable on 20 of 24 items and removed the step on 10 (0.50; required 0.95, minimum 10 evaluable). This alone makes the whole run not informative.
- **G2 fails independently.** The primary random-date subset had 6 items (minimum 20), so the registered fallback (d3_hat >= 10 mm, T023 outcome 4 to 8) was used: 64 items, 41 U of 57 evaluable (survival 0.72; limit 0.2); N share 6 of 64.
- **G1b: too few.** C_b had 11 items, 10 evaluable (minimum 20); survival 4 of 10 (0.40) would also fail the share. **G1a:** C_a: 0 items reached T023 selection. **G1c** (reported only): 4 U of 7 evaluable C_c items.
- **G3:** I_primary passes (2 of 24 evaluable mislabelled); I_NL too few (8 evaluable, minimum 10).
- **G4:** E_cs N share 10 of 18 (0.56, above 0.5); also too few (8 evaluable, minimum 10).
- **G5:** P1 false-pass share on R 12 of 64 (0.19; limit 0.05); C_b and C_c too few. P2 not evaluable on any subset member; too few on R and E_cs. P1 and P2 are not usable.

So even with G1d passed no U reading would be informative and no episode eligible. The registered class counts of the 12 (A2 1, A3 3, U 8) carry the reading "run not informative"; for comparison, 41 of 57 evaluable random dates are U, and A4 removes the C_d step in 10 of 20 cases.

## Coverage and P1

- A1 (site logs) was evaluable on 3 of 493 items and on none of the 12; P2 (second solution) on 7 of 493 and on none of the 12; A2 (partner station) on 4 of the 12. This was fixed in the availability table bound before the check run, so no episode could have become eligible.
- P1 does not discriminate: positive on 12 of 64 random dates (0.19), 3 of 14 E_cs items, 10 of 27 injections, 1 of 24 C_d, 0 of 11 C_b and 0 of 11 C_c. Its pass rate on real signals equals its false-pass rate on noise.
- Real earthquake offsets (E_cs): 10 of 18 N, 7 U, 1 A4. The checks cannot see most real events either.

## Diagnostic: why A4 failed on C_d

The C_d overlay put the step only on stations whose data span covers the mask and both 365-day fit windows, while the T023 estimator gives an estimate to any station with 90 valid days on each side. A4 subtracts the median offset of the non-deciding sites; a site with an estimate but without the step is then left at about minus the step, and the explain rule reads the third-largest residual. The mechanism predicts that A4 fails where three or more estimated sites lack the step.

`scripts/T025_cd_diagnostic.py` counted, for the C_d items only, the sites with an estimate and how many carried the overlay (output `D:/Faultline/runs/T025/cd_diagnostic.txt`). Of the 20 items with A4 evaluable:

- the 10 where A4 fired have 13 to 36 sites with an estimate and 0 to 2 sites without the overlay (none with 3 or more);
- of the 10 where A4 did not fire, 8 have 112 to 200 sites with an estimate and 4 to 22 sites without the overlay; the other 2 have 35 sites, all carrying it.

The mechanism is confirmed for 8 of the 10 failures. The remaining 2 fail for another reason, not identified by the counts. Across all 54 C_d items that reached the checks, the median site count is 33 (range 6 to 291) and 20 items have 3 or more estimated sites without the overlay. So the control did not put a step at every site that A4 sees, and A4's third-largest-residual criterion fails whenever three sites do not share the common offset. The ten not-localised episodes among the 12 have a median footprint of 104 sites (docs/T023_results.md), so A4 as registered is weakest at the size of most targets.

## What may and may not be concluded

May be said: T025 ran as registered (one disclosed deviation before binding) and is not informative; all 12 read "run not informative" and none is eligible; all 12 were reproduced and no task failed; which gates failed and why; class U is the usual class of a random date; P1 passes on 19 % of random dates; A1 and P2 had almost no coverage. The status of the 12 is unchanged from T023: selected episodes without attribution, a post-hoc set, no significance.

Not said: that any of the 12 is a station-level artefact (the A2 and A3 labels are not read); that the U episodes remain unexplained "after a further examination" (U is what noise gets); anything from the P1 cells of the 12; that the 12 are noise, are not artefacts, or contain nothing; that the A4 code is faulty (it does what section 4 specifies; the control and the criterion are at fault); that T025 confirms T023's reading or closes Line A. No per-episode table is published.

## Lessons

- **Go/no-go gates on the bound availability table before any check runs.** The minimum evaluable counts per set (C_b, I_NL, E_cs, P1 and P2 sets) and the coverage of A1 and P2 on the 12 follow from the availability table bound before the run; a gate there would have stopped the run before any check outcome existed.
- **A control must overlay every site the check sees.** C_d should put the step on every station that receives an estimate, not on those with full fit-window spans. A footprint-wide check also needs a criterion that tolerates a few sites that do not share the offset.
- **A noise class.** The class scheme has no class for an ordinary noise excursion, so noise ends in U by construction and U cannot separate an episode from a random date. A future design needs a noise class, or a survival gate defined against the selection null, measured on random dates before registration.

## Outcome

T025 examined the 12 selected T023 episodes without attribution with five fixed artefact checks and two tests for positive evidence, and ran the same blind chain on real earthquake offsets, injected sources, synthetic steps and random dates. The run is not informative. The footprint-wide check removed a synthetic step placed on the footprint stations in only 10 of 20 cases (required: 95 %), so by the registered rule no class of the 12 is read; in 8 of the 10 failures three or more sites with an estimate had not received the step. Independently, 41 of 57 random dates ended in the top class "unattributed", the same class as 8 of the 12; the source-model test passed on 19 % of random dates; and site logs and an independent second solution covered almost none of the items. No episode is eligible for a follow-up test. The 12 remain what they were after T023: a post-hoc set of selected offsets without attribution, carrying no significance. T025 shows that these checks cannot decide them; it says nothing on whether any is real.
