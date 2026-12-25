# T022: detection limit of Line A variant P in displacement at the stations (data before 2019): results

Ledger entry T022. Registration: `prereg/T022_station_amplitude_limits.md` with `prereg/T022_inputs.json`; decision D031. Run at the registration commit `e0d972c`. Run outputs (not in the repository): `T022_fit.json` (SHA-256 `5bfec568...0e0e`), `plan.json` (`447628cd...a347`); full digests in the ledger.

## What was run

T021 measured the detection limit of variant P in the largest surface displacement of the injected source. That unit overstates what the stations record several-fold. T022 measures the limit again with the amplitude defined at the stations: d3, the static horizontal displacement at the site with the third-largest predicted displacement among the sites with data that receive the signal. The detector, its settings and the T021 scoring were left unchanged.

Synthetic thrust, strike-slip and inflation (Mogi) sources were injected into the real daily series of 28 tiles, and the whole chain was run again. The sources had linear ramps of 3, 7, 14 and 30 days and d3 between 1 and 64 mm (twelve rungs, nine of them between 2 and 20 mm). The tiles were drawn at random, in four strata by what the detector sees:
- S1: K = 10 with fewer than 50 stations counted;
- S2: K = 10 with 50 or more;
- S3: K = 11 to 40;
- S4: K > 40.

No drawn tile was a T021 stage-B tile, and none lies in a region on which the detector was tuned (Cascadia, SW Japan, Hawaii, central Europe, Boso). Four drawn tiles overlap regions that are not blind to the detector's development but that the registration left eligible:
- b18_012 (Guerrero/Oaxaca) and b25_002 (Alaska), regions of the earlier confirmation test;
- b22_009 and b22_010, the central-US quiet control.

The detector's settings were not chosen on these regions, but they were used to judge it, so these four tiles are not fully fresh.

The measured population is the 107 run tiles that are covered at a census lag, offer at least five placement centres and lie outside the development regions. The other 245 of the 352 run tiles are 108 blind tiles, 115 covered but not measurable, and 22 development tiles. T022 says nothing about them.

The primary outcome is whether an injection reaches the high-support class with its own episode members. It was fitted per stratum against log2 d3 on the thrust and strike-slip injections, with a tile-cluster bootstrap. Each run was paired with an identical baseline run without the injection. The design also included:
- zero-amplitude injections;
- a zero-only check run per tile;
- solo runs;
- contamination controls.

The reading rules were registered before the run.

## Run checks

- **Completion.** All 28 tiles completed within the registered time limits; nothing was dropped by the pre-run rule. No score was computed before the last injected run.
- **Baselines.** Every baseline reproduced the global run.
- **Zero-check runs.** They reproduced the baselines bit for bit on 27 tiles.
- **Tile b22_009 (S3).** All four zero injections and 16 of 24 nonzero injections of this tile could not be placed:
  - its zero-check run could not be made, a case the registration does not cover;
  - the tile was kept, with 4 fitted injections (3 in the class) and no per-tile value;
  - with it, S3 counts six completed tiles and is labelled. In substance S3 rests on five tiles. Set aside, S3 would have fewer than six tiles and be "described, no label" (point A50 without it: 4.0 mm at 7 days, 14.4 mm at 14 days). No statement changes either way.
- **Written series.** They equal the designed signal to 5e-8 mm.
- **Signal-presence failures.** 17 of 636 runs (30 injections) failed the registered signal-presence check on both attempts and were left out, as registered: the statistic did not change at one of an injection's three largest sites. Counting their 16 thrust and strike-slip injections as misses changes no label (an unregistered check). Why a site with data keeps a bit-identical statistic, at rungs up to 32 mm, was not examined. It means that d3 is sometimes defined on a site the detector does not use.
- **Solo against packed.** Solo and packed runs agreed in all 14 comparisons.
- **Placement.** Injections were dropped if no placement in 50 draws had at least three sites receiving the signal and a source peak under the cap. These are 26 %, 17 %, 12 % and 0 % of the thrust and strike-slip injections in S1 to S4, all with small or medium footprints. Occupied placements: about 2 % in every stratum.

## Registered results

- **Cross-talk gate passes.** 0 of 91 zero-amplitude injections reached the class (90 % upper limit 0.032); 1 produced a ranked episode. 24 of the 91 (15 of 26 in S1) ran without a nonzero companion, because the companions could not be placed, so they cannot show lending. With a companion: 0 of 67, upper limit about 0.044.
- **A50 (mm of d3) by stratum, with 90 % intervals.** From the design-marginal curve:

  | Stratum | 3 d | 7 d | 14 d | 30 d |
  |---|---|---|---|---|
  | S1 | 7.7 [4.6, 34.0] | 14.0 [7.9, 64.3] | 14.8 [9.7, 47.4] | 54 [21, inf] |
  | S2 | 7.6 [5.3, 11.2] | 7.0 [5.7, 8.9] | 13.9 [11.2, 20.4] | 29 [20, 39] |
  | S3 | 6.1 [4.3, 9.8] | 3.7 [2.6, 4.9] | 12.5 [7.3, 19.2] | 22 [11, inf] |
  | S4 | 3.2 [1.9, 5.2] | 5.2 [3.0, 10.4] | 3.9 [2.9, 5.5] | 15 [9, 33] |

  With 6 to 8 tiles per stratum the intervals are approximate and probably too narrow.
- **Labels** (mm-scale: A50 <= 5 mm and upper limit <= 10 mm; cm-scale: A50 <= 20 mm and upper limit <= 40 mm):

  | Stratum | 3 d | 7 d | 14 d | 30 d |
  |---|---|---|---|---|
  | S1 | cm | undetermined | undetermined | not seen within the ladder |
  | S2 | cm | cm | cm | undetermined |
  | S3 | cm | mm | cm | undetermined |
  | S4 | mm | cm | mm | cm |

- **Statements.**
  - **S1 and S2 (K = 10; 62 of the 352 run tiles): not useful for mm-scale slow slip.** The lower limit of A50 lies above 5 mm at 7 and 14 days: S1 7.9 and 9.7 mm, S2 5.7 and 11.2 mm.
  - In S1 the 7- and 14-day labels are "undetermined" because their upper limits exceed 40 mm. The statement uses only the lower limits, so the two do not contradict each other.
  - Both statements hold for the design mix of mechanisms and footprints. In S2 the 7-day margin is small (lower limit 5.7 against 5 mm) and is carried by the strike-slip injections and large footprints: for thrust alone the 7-day A50 is 5.3 [4.3, 6.5] mm, and at the reference configuration (thrust, medium footprint) 4.5 [2.8, 7.0] mm.
  - **S3 and S4: neither statement holds; they are stated per duration.** S3 is mm-scale at 7 days only. S4 is mm-scale at 3 and 14 days and misses at 7 days on two narrow margins (A50 5.2 against 5 mm, upper limit 10.4 against 10 mm).
  - **P is useful for mm-scale slow slip on 0 of the 352 run tiles** (108 blind, 115 covered but not measurable, 22 development tiles not measured; 107 measured). The registered wording "not useful on any measured tile" does not apply.
- **Qualifiers registered for every statement:**
  - Occupied share: S1 1.9 %, S2 2.2 %, S3 1.6 %, S4 2.1 %.
  - Not sampled by three sites (thrust and strike-slip): 26 %, 17 %, 12 %, 0 %.
  - Footprint mix of the fitted injections (small / medium / large): S1 28/47/60, S2 37/51/57, S3 24/26/31, S4 29/32/31.
  - A50 per footprint (small / medium / large, mm):

    | Stratum | 7 d | 14 d |
    |---|---|---|
    | S1 | 11.7 / 10.6 / 19.0 | 12.3 / 11.2 / 20.0 |
    | S2 | 5.6 / 5.9 / 9.4 | 11.2 / 11.9 / 18.8 |
    | S3 | 3.2 / 3.9 / 3.9 | 10.9 / 13.1 / 13.3 |
    | S4 | 4.5 / 6.4 / 4.7 | 3.4 / 4.9 / 3.5 |

  - The median ratio of the first to the third site's displacement in the fitted injections is 2.9 (per stratum 2.9, 4.1, 2.4, 2.1). At about 7 mm at the third site, the nearest site typically sees 20 to 30 mm.
- **30-day ramps** are recovered worse in every stratum, as expected from the kept lags.
- **Contamination controls:**
  - 4 of 12 network-wide equipment upgrades reached the class and survived attribution;
  - so did 1 of 6 co-located steps and 1 of 6 network translation ramps;
  - isolated steps (0 of 18) and translation steps (0 of 6) did not.

  No type survived in more than half of its injections.
- **Secondary fits:**
  - A free slope per duration, the d1/d3 covariate, 3-D d3 and d3 over stations leave the picture unchanged. On d3 over stations, S1 is worse.
  - The registered secondary outcome "recovered" (a ranked episode, defined against the paired baseline) has A50 1.5 to 3.1 mm for ramps up to 14 days in every stratum.
  - The registered fit without runs of value disturbance v > 0.05 is unusable. v exceeds 0.05 in 77 % of the 619 scored runs (median 0.19), which leaves 13, 16, 16 and 28 injections in S1 to S4, with no success in S1. (v is the share of unrelated top-ranked episodes whose value changed by more than 1 %.)

## Tabulations made after the run (not registered, exploratory)

- **Class recovery by rung** (thrust and strike-slip, all strata): 0 of 73 at 1 to 2 mm; 9 of 81 at 3 to 4 mm; 68 of 148 at 5 to 10 mm; 114 of 151 at 13 to 64 mm.
- **Sparse tiles.** In the sparsest stratum recovery levels off near 60 % even at 64 mm. The stratum holds tiles covered at only one or two census lags. Its placement drops fall in four tiles with few fitted injections, which tilts the row-weighted curve toward the better S1 tiles.
- **Value disturbance (interpretation).** An injected permanent offset changes the statistic of unrelated episodes more than 90 days away in most runs. This does not appear as cross-talk on the zero injections.

## What it means

The limits are A50 values, the amplitude at which half of the injections reach the class, not floors. Smaller signals reach the class at lower rates: 9 of 81 injections at 3 to 4 mm did.

- **Class A50 for 7- and 14-day transients:** about 4 to 15 mm of horizontal displacement at the third-best-placed site, depending on stratum, duration, mechanism and footprint.
- **Registered rule:**
  - In the K = 10 tiles (S1 and S2), P is not a millimetre-scale slow-slip detector.
  - In the densest tiles (S3, S4), it is mm-scale at single durations (3.7 mm at 7 days in S3; 3.2 and 3.9 mm at 3 and 14 days in S4) but not at both 7 and 14 days.
- **Context.** Published slow-slip displacements are a few millimetres per station in Cascadia, and one to a few centimetres at Boso, Hikurangi and Guerrero.

The measured limit belongs to the high-support class, not to the detector's sensitivity. Millimetre signals produce ranked episodes (A50 1.5 to 3 mm), but reach the class half the time only at about 4 to 15 mm. A ranked episode is defined against the paired baseline, so it is not a usable detection on its own. Any change to the class rule would need its own registration and fresh tiles.
- The expectation registered before the run (A50 near 5 to 10 mm for ramps up to 14 days in the K = 10 strata) held only in part: at 3 days in both strata (S1 7.7 mm, S2 7.6 mm) and at 7 days in S2 (7.0 mm). S1 was above it at 7 days (14.0 mm), and both strata were above it at 14 days (S1 14.8 mm, S2 13.9 mm). (Added 2026-12-20.)

## Limits

- **Small strata.** Six to eight tiles per stratum (S3 five in substance); the bootstrap intervals are approximate.
- **Not measured:**
  - 245 of the 352 run tiles (blind, covered but not measurable, or development tiles), including the 22 best-instrumented development tiles;
  - placements that three sites cannot sample, which concentrate on small sources in sparse tiles;
  - occupied places and times.
- **Injection model.** Elastic half-space sources placed near stations, with linear ramps.
- **Scope.** The measurement concerns this detector only. It does not by itself give up any line of the search.
- **Strike-slip injections (checked 2026-12-25, not registered).** The strike-slip injections of T026 had to be corrected because their source lay exactly under the target site, where a vertical strike-slip fault causes no horizontal motion (`prereg/T026_catalogue.md`, section 14). T021 stage B, T022 and T023 do not have this fault: their sources lie up to 10 km from a station, and recovery does not require motion at that station. In T022, 13 of 254 strike-slip injections moved the centre site by less than d3; a refit without them changes no label.
- **No findings.** Nothing in this run is a detection or a candidate.
