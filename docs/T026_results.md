# T026: catalogue of horizontal offsets by a direct scan of the whole record: results

Ledger entry T026. Registration: `prereg/T026_catalogue.md` with amendments 1 to 3, `prereg/T026_inputs.json`, `prereg/T026_binding.json`; run record `experiments/T026/run_record.md`; decisions D038 to D048. Tables: `experiments/T026/results/`, made from the run output by `scripts/lineA_T026_tables.py`. The catalogue is `episodes.csv`.

## What was registered

A net horizontal offset between two 30-day windows separated by 6, 20 or 50 days is measured every 5 days at every site. An episode needs the site and two of its four nearest sites within 100 km, each at 5 mm or more and above the threshold of its population (duration by density stratum). Thresholds come from a control in which the neighbours are read at shifted years, and are then tested on the real dates of one half of the regions. Each episode carries all of eleven labels for possible causes. The text allows no bound on accidental episodes, no significance of an episode, no rate and no upper limit. An episode listed here is not a detection.

## Result

- **620 episodes**, 348 in the evaluation half (the catalogue) and 272 in the calibration half (listed and flagged). They lie in 103 of 522 units. No unit was closed or reported as clustered.
- **"Cause unknown": 0, and it could not have been otherwise.** Label 11 (made by centring) failed its false-fire limit at the step used, and the registered text then does not issue "cause unknown" for any episode. This was foreseen in amendment 3. The zero says nothing about the Earth.
- **513 episodes are masked**: an earthquake, the time after a large one, a listed slow slip or eruption, or the start or end of a record lies near them, or they lie in a region with a list of slow slip at a date the list does not cover. They are outside both criteria. The masks hide some episodes that no label for a cause explains; see the section on masked episodes.
- **107 episodes are unmasked** (65 evaluation, 42 calibration). 104 of them carry at least one of the enabled labels 4 to 9. They are not 107 independent events: joined when their dates overlap and they lie within 500 km, they form 69 groups, and five units hold 45 of them.
- The largest unmasked offset is 16.8 mm; 4 are above 11 mm and 26 at 7 mm or more. All 26 carry at least one of the labels 4, 5, 6, 8, 9.

## What the controls say

| Control at the step used | Result | Limit |
|---|---|---|
| Injections kept, 5 mm, by population | 0.64 to 0.72 | |
| 7 mm | 0.87 to 0.94 | |
| 10 mm | 0.93 to 0.96 | at least 0.5 |
| 20 mm | 0.98 to 1.00 | at least 0.5 |
| Known earthquakes with a predicted offset of 20 mm or more kept (G6) | 49 of 56 | at least 0.7 |
| Co-seismic test accounts for kept earthquakes of 10 mm or more with a GCMT match (G6) | 28 of 71, **failed** | at least 0.5 |
| Single-station steps kept (G4) | 0 of 600 | at most 0.01 |
| Regional or one-sided motion classed local (G3) | 0 of 600 each | at most 0.02 |
| False fire of labels 5, 6, 8, 9 on injections of 10 mm or more | 0.036, 0.009, 0.008, 0.007 | at most 0.1 |
| False fire of label 11, same injections | 0.153, **failed** | at most 0.1 |

Intervals are in `gates.csv` and `sensitivity.csv`. By the failed gates the co-seismic test (not the label) and label 11 are disabled. All seven steps of the descent passed (unlabelled counts 0, 1, 1, 0, 0, 1, 1 from the strictest to the base step), so the base thresholds were used.

The share kept holds for sources that move the target centre strongly, not for a source at any place (amendment 3). The false-fire shares hold for 10 mm or more; only 4 of the 107 unmasked episodes are that large. At 5 mm labels 5 and 8 fire on 0.22 and 0.15 of the injections.

## Are the causes real, or do the labels fire too readily? (post hoc)

Decision D046 asked this before the scan was read. The comparison itself was designed after the result was known. It sets the labels of the real unmasked episodes beside those of injected offsets, which have no other cause than the background at their place and date.

| Label | Real unmasked, evaluation | calibration | Injected, 5 mm | 7 mm | 10 mm or more |
|---|---|---|---|---|---|
| 4 logged step | 0.35 | 0.48 | 0.06 | 0.06 | 0.06 |
| 5 asynchronous steps | 0.69 | 0.74 | 0.22 | 0.15 | 0.04 |
| 7 edge or gap | 0.58 | 0.62 | 0.51 | 0.55 | about 0.6 |
| 8 loading | 0.58 | 0.40 | 0.15 | 0.09 | 0.01 |
| 9 seasonal recurrence | 0.37 | 0.43 | 0.05 | 0.03 | 0.01 |
| 11 made by centring (disabled) | 0.77 | 0.93 | 0.54 | 0.47 | 0.15 |
| none of 4 to 9 | 0.02 | 0.05 | 0.30 | 0.35 | about 0.36 |
| none of 4, 5, 6, 8, 9 | 0.03 | 0.12 | 0.60 | 0.72 | 0.88 |

- **Label 7 tells nothing.** It fires on more than half of the injected offsets, as often as on real episodes. Because of it, two thirds of clean offsets would not have been left unlabelled. "Few unlabelled episodes" is therefore weak evidence of anything.
- **The table above is not a fair comparison.** An episode collects labels over all its exceedances (median 8), an injection only at the one used by the gate, and small offsets collect more labels than large ones. The second table therefore compares each episode with injections of its own population and a strength within 10 %, and counts all exceedances of the injection. It repeats this for the 33 episodes with at most three exceedances (`label_background_matched.csv`).

| Label | Real, all 107 | Matched injections | Real, at most 3 exceedances | Matched injections |
|---|---|---|---|---|
| 4 logged step | 0.40 | 0.05 | 0.21 | 0.04 |
| 5 asynchronous steps | 0.71 | 0.27 | 0.55 | 0.30 |
| 7 edge or gap | 0.60 | 0.60 | 0.55 | 0.58 |
| 8 loading | 0.51 | 0.23 | 0.36 | 0.26 |
| 9 seasonal recurrence | 0.39 | 0.07 | 0.21 | 0.08 |
| 11 made by centring (disabled) | 0.83 | 0.59 | 0.73 | 0.60 |
| none of 4, 5, 6, 8, 9 | 0.07 | 0.51 | 0.21 | 0.47 |

- **Labels 4, 5 and 9 stay more frequent on real episodes** in both comparisons. For label 8 the excess is not shown: it is small once episodes with few exceedances are compared. Most unmasked episodes do not behave like a clean common offset, but about half of the clean offsets carry one of these labels too.
- **Few labels are confirmed by a removal test.** Label 4 fires on 43 unmasked episodes: taking out the logged step accounts for 12, does not for 12, and cannot be tested for 19. Label 8 fires on 55, and subtracting the predicted loading accounts for 8. Label 6 fires on 6 and accounts for 4. Labels 5 and 9 are conditions without such a test. Seven episodes carry neither 5 nor 9 and no successful test for 4, 6 or 8: 340, 364 (local, 8.5 mm, evaluation half), 370, 390, 392, 401 and 614.
- A label names a condition that is present, not a proven cause.

## The seven unmasked episodes without label 4, 5, 6, 8 or 9 (post hoc list)

| Id | Station, place | Interval | Offset | Relative to threshold | Class | Label 7 | Label 11 (disabled) |
|---|---|---|---|---|---|---|---|
| 365 | TFNO, Vancouver Island | 2009-03-07 to 03-18 | 5.2 mm | 1.03 | locality not testable | no | no |
| 164 | MTBU, south-east Australia | 2014-08-26 to 10-15 | 5.0 mm | 1.01 | widespread | no | yes |
| 181 | TELO, western Victoria, Australia | 2016-10-14 to 11-03 | 5.7 mm | 1.01 | residual only | no | yes |
| 490 | STL0, Wisconsin | 2015-12-19 to 2016-02-07 | 5.3 mm | 1.03 | raw only | yes | yes |
| 101 | KALI, Poland | 2009-11-10 to 2010-02-18 | 5.4 mm | 1.07 | raw only | yes | yes |
| 163 | ANG4, south-east Australia | 2014-08-21 to 10-10 | 5.4 mm | 1.01 | raw only | yes | yes |
| 237 | FOVA, Belgium | 2022-07-05 to 08-24 | 5.0 mm | 1.04 | local | yes | no |

365 and 490 are in the evaluation half. In the last four, the offset no longer exceeds once the station with the gap is left out. All seven lie at the threshold and at the smallest size the scan admits. 163 and 164 lie 242 km apart with almost the same dates and may be one event. Only 365 fires no label at all; it is in Cascadia, where slow slip recurs, but no listed event overlaps it. None of the seven is a finding, and none was examined further.

## Masked episodes without a label for a cause (post hoc list)

19 of the 513 masked episodes fire none of the labels 1, 3, 4, 5, 6, 8 and 9. Their ids are 77, 139, 151, 173, 182, 222, 223, 342, 346, 398, 455, 457, 522, 525, 560, 561, 569, 607 and 619. Four are larger than 10 mm:

| Id | Station, place | Interval | Offset | Labels that fire |
|---|---|---|---|---|
| 173 | KEAW, Kilauea, Hawaii | 2015-10-02 to 10-28 | 17.0 mm | none |
| 139 | KTPM, Kilauea, Hawaii | 2012-05-15 to 06-22 | 15.7 mm | 2 (after a large earthquake) |
| 561 | CNST, North Island, New Zealand | 2021-05-31 to 07-15 | 12.9 mm | 2 |
| 457 | KOKO, North Island, New Zealand | 2013-09-22 to 10-08 | 10.4 mm | 2 |

All four lie in regions where slow slip is known, and the lists used here do not cover their dates (label 3 not testable). A comparison with published reports, made after the scan, gives a known event for each:

- 173: slow slip on the south flank of Kilauea from 14 October 2015 (USGS Hawaiian Volcano Observatory, Volcano Watch, 22 October 2015).
- 139: slow slip on the south flank of Kilauea from 28 May 2012 (USGS Hawaiian Volcano Observatory, Volcano Watch, 31 May 2012).
- 561: slow slip near Gisborne in mid-June 2021 (GeoNet, review of 2021, 28 January 2022).
- 457: slow slip offshore Gisborne in September and October 2013 (GeoNet, event list of the high-rate GNSS data; the GeoNet review of 2013 places it south of Gisborne in October). Only the months are given, so the match in time is coarse.

The other 15 were compared too. Reports exist for four: 455 (slow slip north-east of Gisborne, July 2013, GeoNet review of 2013, month only), 342 (slow slip in central Oregon, late 2005, Szeliga et al. 2008), 77 (slow slip and tremor at Nicoya, May 2007, Outerbridge et al. 2010, seen in summary only) and 182 (volcanic deformation north-east of Meakandake from late October 2016, bulletin 127 of the Japanese Coordinating Committee for Prediction of Volcanic Eruptions). For 569 there is only a weak lead (floods in Queensland, around the turn of 2021 to 2022). For the other ten nothing was found: 151, 222, 223, 346, 398, 522, 525, 560, 607 and 619. They are of 5.0 to 7.4 mm and, except 398 (1.11), within 10 % of their threshold. The search of the literature was not exhaustive.

The scan found the reported events without using these reports, which supports its sensitivity in these regions. It is not a test, because the comparison was chosen after the result. 173 is larger than any unmasked episode, so the statement on the largest unmasked offset holds only outside the masks.

## The 107 unmasked episodes and published reports (post hoc)

After the scan, published reports were searched for each of the 107 unmasked episodes. The rules are in D056, the result per episode, with sources, in `experiments/T026/literature.csv`.

| Result | Episodes |
|---|---|
| Ground motion reported within 100 km at an overlapping time | 8 |
| Another condition reported (weather, water, equipment, processing) | 74 |
| Nothing found | 25 |

- **Reported motion.** Slow slip: 366 and 93 (Cascadia, March 2009), 394 (Alaska, September 2010, known by month only), 76 (Nicoya, Costa Rica, 2007). Magma: 572 (Sao Jorge, 2022), 611 (Mount Spurr, to March 2025), 34 (Long Valley, 2002). Groundwater: 184 (San Joaquin Valley, 2017; the reported motion is vertical and seasonal). Episode 93 starts a month before the slow slip and includes a logged equipment change.
- **The largest four.** 47 (Okinawa, 16.8 mm) starts on the same day as 46 and two days before 326. Antennas on the southern Ryukyu islands were replaced on 7 to 13 May 2003; for the stations of 47 and 326 only a renewal of the whole network without a date was found. A common cause is likely but not shown. 323 (southern Sweden, 11.3 mm): nothing found, directions disagree (0.31). 85 (northern France, 11.1 mm): a logged equipment change accounts for it. 511 (northern Sweden, 11.1 mm): a winter with much snow, and a logged equipment change that does not explain the whole shift. For 46 (southern Ryukyus) a slow slip event that began about April 2003 may contribute as well.
- **Without equipment.** For 54 episodes neither motion nor an equipment change is reported, and label 4 (logged equipment change) does not fire. Episodes where label 4 fires are not counted here, even if the logged change does not explain them or could not be tested. In 38 of them the agreement of directions is 0.8 or more. Of the 54, label 6 or label 8 accounts for ten (174, 233, 266, 369, 379, 411, 481, 482, 493, 601). The other 44, 31 of them with agreement of 0.8 or more, are the natural place to look first. This selection was made after the result. Episode 602 (Nebraska, 8.8 mm, agreement 1.00) belongs to it, but starts on 10 May 2024, the day of a great geomagnetic storm, and gaps account for it (label 7).
- **What it does not say.** A reported condition is not a cause: floods, snow and droughts are common, and how often one would be found for a random place and date was not measured. The same holds for chance matches with reported motion. "Nothing found" does not make an episode new. The eight matches and the entries without a match on the Japanese islands were checked a second time by an independent reader, the others were not.

## Real against slid control

The slid control gives 26 raw and 16 residual unmasked episodes at the thresholds used, over 414,189 and 385,424 centre-years. Scaled to the 148,229 centre-years of the six open populations in the real scan, that is about 9 raw and 6 residual episodes. The real scan has 107, of which 101 are raw. So most unmasked episodes are not coincidences of independent site noise. Something is shared by neighbours at the true dates: loading, seasonal motion, real motion, or an artefact of the processing or the reference frame common to a network, which the slid control removes as well. The 107 are also not independent of each other (69 groups). This is a comparison of counts, not a bound.

## Limits

- 64 % of the exposure is masked (317 of 494 thousand centre-years), and the masks remove active regions first. The criteria say nothing there. Almost all of it comes from earthquakes: in a sample of 900 centres up to mid-2018, 94 % of the masked time falls under an earthquake mask and 93 % under the mask for the time after a magnitude 6.5 or more, for 62 % as the only reason (`experiments/T026/mask_reasons.csv`, `scripts/lineA_T026_mask_reasons.py`).
- Clustering in the evaluation half can escape a calibration on the other half. The calibration counts unknown real signals in its half as accidental, so it could not have passed with more than a small number of them there (9 to 16 episodes at most). The count of the evaluation half is not capped by it. (Corrected 2026-12-26, D055.)
- Six of twelve populations were not scanned: those of the densest networks (neighbours within 25 km) and of the sparsest class. Their slid control has at most one episode each, so they were not closed for noise but because their exposure is too small to set a threshold by the registered rule.
- Nothing is said about offsets under 5 mm, pulses that return, vertical motion, or changes slower than about two months.
- The match with the T021 episodes before 2019 (399 of 456 of T026, 554 of 11,077 of T021) is descriptive; both use the same data.

## Reading

Where the scan could look, it keeps more than nine in ten injected offsets of 10 mm. Outside the masks it lists no episode of 6 mm or more without at least one of the labels 4, 5, 6, 8 or 9. The run shows no unmasked episode that calls for a separate test by the registered rule. It does not show that no unknown motion exists, because the registered reading "cause unknown" could not be given, because the labels are conditions and not causes, and because two thirds of the exposure is masked.
