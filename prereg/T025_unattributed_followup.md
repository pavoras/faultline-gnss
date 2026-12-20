# Pre-registration T025: fixed examination of the 12 T023 census episodes without attribution

Line A, follow-up of T023 (D035). The registration takes effect only with the files and hashes of section 9. Thresholds: `experiments/T025/config.json` (mirrored as constants in `src/faultline/attribution.py`). Tags: [V] read in the file or page, [M] from memory, unchecked.

## Design note

- **Can conclude.** Per episode, which fixed artefact checks account for its offset, with measured rates at which the same checks mislabel injected and real earthquake offsets and let artefacts and random-date noise through; for an unaccounted episode, whether fixed positive evidence (a source model, an independent solution) justifies writing a separate registered test.
- **Cannot conclude.** That any episode is real or new; any significance; that a missing log entry means no change; anything on the 195 not-measurable or 274 step-4-dropped episodes, vertical motion, or anthropogenic sources (not checked).
- **Expected.** Most of the 12 end in station-level, footprint-wide or "not evaluable" classes: 8 of the 10 not-localised tripped T023's gated-out incoherence check and their median footprint is 104 sites [V docs/T023_results.md]. Gates may fail, making "unattributed after T025" not informative. Expected: no eligible episode. T025 does not aim for one.

## 1. Population, selection chain and what was seen

The 12 episodes are the selected T023 census episodes (X = 20 mm) with outcomes 4 to 6, extracted by code (`scripts/T025_extract_list.py`) from `D:/Faultline/runs/T023/full/census.json`. The script compares the file's full SHA-256 `4f746654…69e29a01` (prefix and suffix as in docs/T023_results.md [V]) and stops on a mismatch. It printed only: 502 records, 33 selected, 0 without a result; 10 not localised, 1 not significant, 1 below threshold after removals; list hash `f5f0e4a0…5a73a65e0c` (12); attributed set (outcomes 1 to 3) 21, 2 strong, hash `87deb7db…5e0dc43d45`; its co-seismic subset (decided by T023 check 2, strong or weak) 18, hash `6c0829b9…2a9a3f8464` (full hashes in the settings file). The run re-derives all three lists by the same rule and stops on a mismatch. No identity, tile, date, site or record of any episode was seen by the author of this design.

**Selection chain (stated with every result).** 914 T021 high-support episodes -> 502 in the 87 population tiles with the peak inside the episode window -> 33 selected by T023 step 4 -> 12 without attribution. The T023 step-4 null was revised three times after counts were known, before registration (prereg/T023_census_followup.md section 3), and amendment 1 changed the efficiency rows after the results were read. Nine of the ten not-localised episodes would have been "unexplained" without the localisation rule, which itself rejects 13 of 45 selected injections. The 12 are a post-hoc set from a multiply revised selection; no significance can attach to them or to anything T025 says about them.

**Disclosed looks.** Before the metadata cut was coded, two whole-file counts ran on `steps.txt` (138,898 lines; 0 with code 3). Station counts of on-disk loading predictions were listed. Public pages were probed for access only (section 6).

## 2. Lock and metadata cut

Series through `lock.load_station_prelock` (before MJD 58484, 2019-01-01), as T023. Every metadata format gets its own line-level date gate, applied before any content after the date is parsed, each tested on a synthetic file whose post-2018 lines must be rejected; a source without a passing test is not used.
- NGL `steps.txt`: read as in T023 by `tier2.read_steps` under the lock limit: per line only the station, date and code fields are split off; a line dated 2019-01-01 or later is skipped and its event text is never parsed [V]. The reproduction (section 3) needs T023's data path unchanged, so no second reader is used.
- IGS site logs: each receiver, antenna and local-episodic-effect block is discarded before its text is kept if its start date is 2019-01-01 or later; removal dates from 2019 on are replaced by "open"; no text of an episodic block's date line is kept; "covered" is decided from the remaining pre-2019 entries only.
- Second solutions: unmodelled daily positions only. Products made from a whole-series fit (SOPAC "Clean", "Detrend", "Filter" and similar; model-residual files) are excluded: their pre-2019 values depend on later data and may have offsets removed. A raw product is read through its own tested line gate, or through a date-bounded request ending 2018-12-31.
- T024 roster (`pairs.csv`, `inventory.json`, `roster.json`): built from pre-lock spans [V T024 prereg]; partner identities and distances only. Coordinates (`station_quality.csv`): positions only, as T023.
- Not used: MIDAS velocities, NGL model files, the Line B hold-out list, `D:/Faultline/runs/T024/tasks.sqlite`, any earthquake catalogue beyond what T023 bound.

## 3. Reproduction and evidence availability (computed first)

**Reproduction.** Each item (the 12 and every comparison item) is measured again with the T023 estimator (`lineA_T023.measure`, frozen T023 settings). A census or E item whose d3_hat differs from its record by more than 0.5 mm, or whose selection differs, gets class T and no further reading.

**Availability.** Before any check outcome is computed, a first pass writes and hashes, per item, which checks are evaluable: A1 an IGS site log covering 2 of the 3 deciding sites; A2 a partner with an estimate at 1 deciding site; A3 2 non-deciding neighbours within 50 km at 2 deciding sites; A4 10 non-deciding sites; A5 250 valid days per side at 2 deciding sites; P1 10 sites; P2 a second solution at 2 deciding sites. A check that is not evaluable cannot attribute; missing metadata never counts as evidence of no change. The availability table and the download manifests are bound (hashed in the registration record) before the `run` step starts; the run refuses to start without them.

## 4. Checks

Explain rule (as T023): a removal explains the item if the residual d3 falls below 10 mm and to at most 0.5 d3_hat. Each check computes its removals once, on the reproduced field, independent of the others (no iteration, no order). A check **fires** on an item if its own removal alone explains it.

- **A1 logged change not modelled by T023.** IGS site-log entries (receiver, antenna, local episodic effects) dated in [mask start - 90 d, mask end + 90 d] that match no code-1 line within 2 days (code-1 steps are already modelled by T023 as mask steps or nuisance steps [V offsets.py]). Each such date is added to the station's step list and the station is measured again with the T023 estimator; a date inside the (widened) mask makes the offset inseparable and drops the station (coincidence, as T023 check 4 (a)); otherwise the re-measured offset replaces the old one.
- **A2 single station (partner).** Partner: another NGL station with an estimate within 5 km. Station-specific: |offset difference| >= 3 sigma of the difference (sigma from 1.4826 MAD over 30 or more T023 null dates) and partner projection on the station's direction < 0.3 of its offset. Such stations at deciding sites are dropped.
- **A3 isolated station-level offset.** Neighbours: non-deciding footprint sites with an estimate within 50 km. Support: projection >= 0.3 of the deciding site's offset with z >= 2. A deciding site with 2 or more neighbours and no support is dropped.
- **A4 footprint-wide offset, cause unknown.** The median offset vector of the non-deciding footprint sites (10 or more) is subtracted from every site. A network or processing artefact and a broad real signal both produce this; E tests which (section 7).
- **A-combination.** The union of all A1-A4 removals. It fires on an item where the union explains and no single A check fires.
- **A5 rate change, not a step.** At each deciding site, on the component along its offset over [mask start - 365, mask end + 365]: the T023 step model against a continuous hinge at the episode peak (no step, no date search). The statistic is the BIC difference; it counts at a site only if it is at least 10 and above the 95th percentile of the same statistic at that site over the item's own T023 null dates (the first 30 in their seeded order; calibrates the coloured noise). Two or more deciding sites give A5, a reclassification (months-to-years signal outside T023's scale), not an artefact label.

**Dropped:** local seismicity below M 5 (new catalogue download; T023: M < 5 cannot give 10 mm at three sites except within a few km); monument type; extra loading models (20 stations [V]); volcanic (T023 check 6 stands); anthropogenic sources; RINEX headers; NGL processing-change dates (A4 covers the effect).

## 5. Classes and the all-checks table

Every item gets an **all-checks table**: for each check, evaluable or not, fired or not, residual d3. The class is derived from the table:

1. T: not reproduced.
2. A1, A2, A3, A4 (in this order; the first that fires among the checks in use); all others that fire are reported with it.
3. A-combination: no single A check fires, the union does.
4. A5: rate change.
5. N: neither A2 nor A3 evaluable (the station-level checks cannot see the item).
6. U: **unattributed after T025** (top class).

**Checks in use.** After all items are run and before the label map is joined to the 12, a check (A1-A4, A-combination or A5) whose fire share (for A5: class share) exceeds 0.2 on I_primary or on E_cs (section 7) is removed from the class rule, and all classes are recomputed without it (as T023 dropped check 4 (c)). A removed check is reported per item as descriptive only; it cannot assign a class, block U or block eligibility. The word "candidate" is not used in T025.

**Eligibility for a follow-up registration** (all must hold): class U; gates G1b, G2, G3, G4 pass; P1 positive and usable; P2 agreement at 2 or more covered deciding sites, no disagreement, and usable; after the removals of the checks in use, 3 or more sites keep z >= 3 and the residual d3 is at least max(X/2, q95). Eligibility leads to an independent review before any claim; a candidate needs its own registered test on data that did not select it. Every U item is read as one of 16 terminal cells: P1 and P2 each positive, negative, not evaluable or not usable.

## 6. Positive evidence (fixed in advance)

**P1 source model.** Input: horizontal offsets of all footprint sites with an estimate, after dropping stations removed by A1-A3 in use (no A4 subtraction, which would remove part of a broad source); sigma from the T023 null. Physical models (Okada rectangular dislocation; Mogi point source; depth 0.5-30 km; 50 seeded starts each, `scipy.optimize.least_squares`) against M0 zero, M1 free offsets at the three deciding sites only, M2 one common vector. Positive if the best physical model has BIC at least 10 below every alternative, a reduced chi-square of at most 2, and predicts at 2 or more non-deciding sites z >= 3 that the observed offsets match to at least 0.5 in projection (support from sites not selected for size).

**P2 independent second solution.** Independent: other software than GipsyX and another analysis centre; combined series that include JPL solutions are excluded. Sources are used in the fixed order below; at each deciding station the first source with coverage is used, with no switching after results. At each covered deciding station the T023 estimator runs on the second solution and on NGL, both without loading or frame correction. Agreement: projection >= 0.5 of the NGL offset and angle <= 45 degrees; disagreement: projection < 0.25. It shares the raw observations, so it guards against processing artefacts only.

**Sources (access probes only, 2026-12-20).** In use: SOPAC GAMIT/GLOBK own (not combined) solution, raw daily positions, the archive `GLB_Raw_TrendNeuTimeSeries_sopac_20190727.tar` under `garner.ucsd.edu/pub/timeseries/measures/ats/inputFiles/` (anonymous HTTP; 42,354,176 bytes; Last-Modified 2019-07-28 [V header]; column order decimal year, year, day of year, north, east, up in metres and the raw, unmodelled status are taken from the product name and format [M] and are checked by the `probe` command on counts only). Dropped by the probe rule: GeoNet Tilde (unmodelled status not established), EPN (no anonymous route found). Excluded: EarthScope GAGE (needs an account [V 401]), GSI GEONET (registration [V]), JPL GipsyX (not independent of NGL [V troposphere readme; positions M]). Station match by the 4-character name; a name with more than one series is left out. A different monument under the same name shows as disagreement, the conservative side.

## 7. Comparison sets, blinding and gates

The identical chain (reproduction, availability, checks, P1, P2) runs on:
- **E**: the 21 T023-attributed episodes; **E_cs** = its 18 co-seismic episodes, the real-signal set (real earthquake offsets, about 2 coincidental [V]). Their fire shares are mislabel rates for real, often broad, signals; P1 positive share on E_cs is power; P2 agreement on E_cs is P2's true-positive rate.
- **I**: the 45 T022 thrust and strike-slip injections of S2-S4 selected under T023, at their true places and dates. I_primary: T023 outcome 4-8 (37 [V]); I_NL: T023 outcome not localised (13 [V]), the match for 10 of the 12; I_UX: unexplained (20). Reported separately. Injections are local sources only.
- **C**: artefacts on the 33 selected footprints at seeded random dates, sizes 10-40 mm: C_a the T022 contamination controls that reach T023 selection; C_b unlogged steps at 3 random footprint stations, independent directions (3 dates per footprint); C_c unlogged steps at a seeded station and its 2 nearest footprint neighbours, one common direction (3 dates per footprint), the case station-level checks cannot catch; C_d a step at every footprint station (2 dates), a code check of A4. Primary subsets: T023 selection passed, T023 outcome 4-8.
- **R**: 30 seeded dates per footprint of the 33 from the T023 usable null window, fit reach before 2019; primary subset as for C; if fewer than 20, fallback d3_hat >= 10 mm with outcome 4-8 (weaker matching, stated).

Synthetic and random-date items did not pass the T021 detector, unlike the 12; random footprint stations are A3's easiest case. G1b is therefore optimistic.

**Blinding.** All items get opaque IDs from a seeded permutation and run interleaved; the set label is not an input of any check; all tables are written and hashed before the label map is joined. No human reads per-item results before then.

**Gates.** Survival share = U / (U + items in classes A1-A4 or A-combination), over evaluable items (T and N excluded); the N share is reported for every set. A failed gate, an N share above 0.5, or fewer evaluable items than the minimum makes the named reading "not informative".
- G1 artefact survival, per type: G1b on C_b <= 0.2 (min 20) gates every U. C_a is gated the same way if it reaches 20, else reported. C_c survival is reported as what only P2 can catch. C_d: A4 (if in use) must remove at least 0.95 of evaluable items, else the A4 code is faulty and the run is not informative.
- G2 noise survival: on R, <= 0.2 (min 20). Gates every U.
All gates are computed on the classes recomputed after check removal.
- G3 injection mislabel: share of I_primary in classes A1-A4, A-combination or A5, <= 0.3 (min 20), and the same on I_NL (min 10). Else the A classes of the 12 read "weak, not informative".
- G4 real-signal mislabel: share of E_cs in classes A1-A4, A-combination or A5, <= 0.3 (min 10). Same consequence as G3.
- G5 positive evidence: P1 false-pass share at most 0.05 on each of C_b, C_c and R separately (min 20 evaluable each). P2 is never scored on I or C (their signals exist only in the NGL series); P2 chance agreement on R at most 0.1 (min 10 covered) and P2 agreement on E_cs at least 0.6 (min 5 covered). Otherwise that criterion is "not usable" and no episode can become eligible.

Failed tasks (time limit 3600 s): a target counts as N, a control as U, an injection or E item as mislabelled (the conservative side of each gate).

## 8. Statements

Per episode: all-checks table, class, residual d3, P1 and P2 cells, eligibility; no ranking by interest. Summary: counts by class for the 12 and every set and subset, gate states, per-check fire shares and the A5 class share on I_primary, I_NL, E_cs, C and R, the checks removed, the selection chain of section 1. No significance, no p-value, no rate. With 12 episodes and a P1 false-pass level of 0.05, eligibility of one episode is possible by chance; eligibility is a reason to write a test, not evidence. Implementation (new `scripts/lineA_T025.py` and `src/faultline/attribution.py`, reusing `offsets.py`, `lineA_T023.py`, `lineA_T022.py`, `sources.okada85_surface`, `lock.py`) gets unit tests on synthetic fields before the run.

## 9. Implementation, specifics and registration

Code: `scripts/lineA_T025.py` (runner), `src/faultline/attribution.py` (date gates, checks, classes, gates, P1, P2), `scripts/T025_extract_list.py` (section 1); tests `tests/test_attribution_T025.py`, `tests/test_lineA_T025.py`. Specifics fixed here, where sections 3 to 7 leave a choice:
- A1: logs from the IGS site-log directory (whole listing, not chosen per item); a 4-character name with more than one log is not covered. Re-measurement uses the T023 estimator with the item's frame vector and loading correction.
- A2: the partner is the nearest NGL station within 5 km (station-table coordinates; this includes every T024 roster edge) with an estimate at the mask; sigma of the difference from all T023 null dates of the item (at least 30 valid). A station counts for A2's evaluability only with such a sigma; both are computed in pass 1 and fixed in the bound availability table.
- Significance: a site or difference whose sigma is missing or zero has z = 0 (not significant), never infinity.
- A5: per deciding site the station with an estimate and the most valid days in the window; both models fitted by ordinary least squares with seasonal terms, mask days excluded and the T023 nuisance steps; statistic n ln(RSS_step / RSS_hinge) (equal parameter counts); the null needs at least 20 valid values.
- N: neither A2 nor A3 is evaluable among the checks in use.
- Check removal, fire shares: A1-A4 and the A-combination among items where the check (for the combination, any A check) is evaluable, the combination counted only where it fires itself (no single A check fires); A5 as the class-A5 share under the full rule among items not in T or N. Decided once on the full-check tables.
- G1d needs at least 10 evaluable C_d items. Readings coded per target: "run not informative" for every item if G1d fails or has too few items; a U item "not informative" unless G1b and G2 pass and G1a passes where C_a reaches 20; an A1-A4, A-combination or A5 item "weak, not informative" unless G3 and G4 pass. Eligibility requires the reading "informative".
- P1: local plane around the site centroid. Okada: centre, depth, strike, dip, length and width nonlinear (width clipped so that the top stays below the surface), strike-slip and dip-slip solved linearly (k = 9); Mogi: centre and depth nonlinear, volume linear (k = 4); M0 k = 0, M1 k = 6, M2 k = 2; BIC = chi-square + k ln(2m); at most 50 function evaluations per start. Input: removals of the A1-A3 checks that are in use and evaluable on the item; the deciding sites (excluded from support) are those of the reproduced field, not recomputed after removals; sites without a valid sigma (missing, zero or not finite) are left out of the fit, and P1 is not evaluable if a remaining deciding site has no valid sigma or fewer than 10 sites with a valid sigma remain.
- C overlays: steps at floor(peak) of the shifted copy, on stations whose station-table span covers the mask and both fit windows; sizes drawn from {10, 15, 20, 30, 40} mm.
- Downloads: generic client name, no account; manifest (url, bytes, Last-Modified, sha256) per file; the second solution is read from the archive in memory through the line gate, never extracted; an archive of another size than 42,354,176 bytes stops the run. The T023 census file must match the hash in the configuration.

Steps: `inputs` (registration record `prereg/T025_inputs.json`: hashes of this file, the code, the modules, the settings and the bound inputs) -> `availability` (downloads, items, pass 1: reproduction and the availability table) -> `bind` (`prereg/T025_binding.json`: hashes of the item list, label map, availability table, pass-1 journal, every pass-1 context file (the input of pass 2 and P1), manifests and gated metadata; committed before the run) -> `run` (checks, check removal, P1, P2, classes, gates; per-item tables written and hashed before the label map is joined). `availability` and `run` refuse to start unless the registration files are committed, pushed and match, and unless they run on 4 workers. A state log per journal records, with a key from the registration files, the journal at every start, after every finished task and at the end of each phase (finished-task count; byte length and hash at starts and ends). A journal from another registration, a missing journal or one with fewer finished tasks than recorded, a journal changed up to its last recorded length, or a journal or phase output without a state log stops the run, so a finished task (including a time-out) is not re-run. The state log sits in the run root; deleting it together with the journal and the phase output is not detectable by the code, and the run root is not edited by hand. No journal, context file or pass-1 output is read by a person before the coded summary is produced. Estimated run time on 4 workers: 6 to 10 h plus downloads (timing run on a development tile).
