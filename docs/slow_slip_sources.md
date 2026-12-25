# Published event lists used in T018, T020, T021 and T023: sources and method

The compiled lists are not part of this repository and are not redistributed. This note gives the sources and the rules by which the rows were compiled. Terms are as read at compilation (December 2026); "unread" means that no licence was checked. SHA-256 digests of the compiled files are bound in the inputs files under `prereg/`.

## Which test uses which list

| List | T018 | T020 | T021 | T023 |
|---|---|---|---|---|
| Cascadia, SW Japan, Hawaii | yes | | yes | yes |
| Guerrero/Oaxaca, Hikurangi, Boso | | yes | yes (Hikurangi to 2010 only) | yes |
| Alaska, central-US control (empty) | | yes | | |

- T023 uses the T021 and T020 lists (match inside each list's validity period) and, separately, the Smithsonian volcano and eruption lists (`DATA.md`, section 10).
- Line C (T024) uses no event list.

## Common format and rules

- **Columns:** `id, start, end, lat, lon, patch_km, kind, tremor, source`; dates are YYYY-MM-DD.
- **`patch_km`:** sqrt(A / pi) from the source's slip or fault area A; 0 where no area is given.
- **`tremor`:** "unknown" in every list.
- **Cutoffs:** T018 reads only rows starting before 2018-01-01. Later tests read only rows starting before 2019-01-01, and T020 does not use a row that ends on or after that day.
- **Weak marks, two kinds:**
  - `WEAK` at the start of `source` (Cascadia only): the event centroid is noise-dominated. T021 leaves these rows out.
  - `conf=firm;` or `conf=weak;` at the start of `source` (the T020 lists): confidence in the entry. T020 scores only firm rows inside the region's complete window. The T021 `WEAK` filter does not remove `conf=weak` rows.

## Cascadia (2007 to 2017)

- **Source:** Michel, S., Gualandi, A. and Avouac, J.-P. (2019), Nature, doi:10.1038/s41586-019-1673-6.
  - Extended Data Table 1: 40 events (merged events such as "5 & 6" stay one row), with start and end for a minimum and a maximum duration, in decimal years. The table is an image in the PDF and was transcribed by hand.
  - Source Data of Fig. 3 (sheets `Fig3_a`, `Fig3_d`; same row order): moment, duration and area. The transcription was checked by recomputing every minimum duration against these sheets.
  - Authors' data archive, `ftp.gps.caltech.edu/pub/avouac/Cascadia_SSE_Nature/Data_for_Nature/`: `SSE_slip_relative_to_linear_trend_Nature_TXT.txt` (3339 subfaults; 3884 epochs in the file, although the ReadMe says 3384), `timeline_Nature_TXT.txt`, `Coord_Center_Subfaults_Nature_TXT.txt`.
- **Dates:** the minimum-duration picks. Date = 1 January + round(fraction of the year x days in that year) days.
- **Area:** from `Fig3_d`.
- **Centroids (computed, not published):** for each event, slip is the matrix column at the epoch nearest the end pick minus the column nearest the start pick (missing values as 0). The centroid is the mean of the subfault centres weighted by the positive part of that slip.
- **Weak mark:** `WEAK` if the largest subfault slip difference is below 8 mm.
- **Licence:** article not open access; terms of the supplement unread; no licence stated on the archive.

## SW Japan (1997 to 2017)

- **Source:** Okada, Y. et al. (2022), Earth Planets Space 74:18, doi:10.1186/s40623-022-01576-8, Additional file 2 (CSV of short-term slow-slip events, classes 1 and 2).
- **Dates:** the file gives the middle date and the duration in days. start = date - floor(duration / 2); end = start + duration.
- **Location and size:** the centre of the fault model; `patch_km` = sqrt(length x width / pi).
- **Selection:** centre within 31 to 36 N and 130 to 139 E, end before 2018-01-01; both classes kept, with the class as a suffix of the id.
- **Licence:** article CC BY 4.0; the same is assumed for the additional file (not verified).

## Hawaii (1997 to 2011)

Eighteen rows: 9 slow-slip and 9 volcanic.

- **Slow slip:** Montgomery-Brown, E.K., Segall, P. and Miklius, A. (2009), J. Geophys. Res. 114, B00A03, doi:10.1029/2008JB006074 ([author-hosted copy](https://pangea.stanford.edu/research/CDFM/pdfs2/montgomery-brown20092.pdf)).
  - Table 1: the events with probability of at least 0.75 (the eight events of 1997 to 2007 named in the abstract). Candidates below that are not used.
  - Table 2: start and end where given (three events); the others are single days from Table 1. Where Table 1 and the text differ by one day, the row spans both.
  - The June 2007 event is also described by Montgomery-Brown et al. (2010), doi:10.1029/2009JB006658, section 3.3.
- **Volcanic rows (intrusions, eruptions, summit deformation):**
  - Poland, M.P., Miklius, A. and Montgomery-Brown, E.K. (2014), [USGS Professional Paper 1801, chapter 5](https://pubs.usgs.gov/pp/1801/downloads/pp1801_Chap5_Poland.pdf), doi:10.3133/pp18015: the text on the 2003 to 2007 increase in magma supply and the following eruptive events, and Figs. 3 and 17. Montgomery-Brown et al. (2010) for the June 2007 intrusion.
  - Where the text gives only "late" or "early" in a year, a three-month window was chosen; where only an onset is given, end = start.
  - Two dike intrusions are dated from paper titles alone: Cervelli et al. (2002), doi:10.1029/2001JB000602, and Desmarais and Segall, "Transient deformation following the January 30, 1997 dike intrusion" (Stanford CDFM publication list).
- **Locations (by hand):** no source gives slip-patch coordinates. All slow-slip rows use the centre of the microearthquake box of the 2009 paper, 19.290 N, 155.142 W, with `patch_km` 10.3 from the box area. Volcanic rows use approximate coordinates of the named feature (about 5 km) from general knowledge, not from a source.
- **Licence:** USGS paper public domain; the others unread.

## Guerrero/Oaxaca (1997 to 2018; box 15.5 to 18.5 N, 95 to 102 W)

- **Long-term events:** Cruz-Atienza et al. (2025), preprint, not peer reviewed, [EarthArXiv](https://eartharxiv.org/repository/object/9797/download/18215/), doi:10.31223/X5H740, Table 1.
  - Month resolution: first day of the start month to last day of the end month.
  - Firm if an Mw is given (inverted); weak if marked "?".
  - One entry prints an end month before its start month; the end year was advanced by one and the row marked weak.
- **Short-term events:** Rousset et al. (2017), J. Geophys. Res., doi:10.1002/2017JB014448 (2005 to 2014).
  - There is no event table. The 28 dates were measured by hand on the timeline of Fig. 10 (about 1 month); window = estimate +- 15 days; all weak.
- **Locations (by hand, the sources give maps only; about 100 km):** Guerrero 17.0 N, 100.5 W; Oaxaca 16.5 N, 97.5 W; short-term events 17.3 N, 100.0 W.
- **Complete window:** 1997 to 2018 for the large long-term events.
- **Licence:** unread for both.

## Hikurangi (2002 to 2015; box 37.5 to 42.5 S, 173.5 to 179.5 E)

- **Sources:**
  - Beavan, J. et al. (2008), [GNS Science Report 2008/20](https://www.eqc.govt.nz/assets/Publications-Resources/3734-Slow-slip-events-and-small-earthquake-clustering-implications-for-the-locked-region-of-the-shallow-Hikurangi-subduction-zone-compressed.pdf) (no DOI): Fig. 3 caption list (2002 to 2006), Table 1 (2006 events), and the text on the Manawatu and late-2007 Kapiti events.
  - Wallace, L.M. and Beavan, J. (2010), J. Geophys. Res. 115, B12402, doi:10.1029/2010JB007717: Table 2 (Mw, area, duration) and Fig. 10 (month and along-strike position). Used to refine the rows above and to add the seven northern events of 2004 to 2010 that the report does not list.
  - Wang et al. (2022), Earth Planet. Sci. Lett., doi:10.1016/j.epsl.2022.117443 ([EarthArXiv copy](https://eartharxiv.org/repository/object/3183/download/6414/)): four offshore Gisborne events of 2014 to 2015 in the introduction (timing from Warren-Smith et al. 2019).
- **Dates (by hand):** month-only entries take the whole month; year-only entries take a window covering the stated years; an event without a stated end got a placeholder, replaced where the 2010 paper gives a duration.
- **Locations (by hand, about 50 to 60 km):** read from maps. For the seven added events, the distance on the Fig. 10 axis was laid off from 37.5 S, 179.3 E on a straight line of azimuth about 222 degrees (azimuth recovered from the compiled coordinates).
- **Complete window:** 2002 to 2010 (Hawke's Bay from 2006). 2011 to 2018 is essentially missing. T021 drops rows starting after 2010-12-31.
- Truttmann et al. (2024), doi:10.1029/2023GL107741, was checked and adds no events; the T021 file equals the T020 file.
- **Licence:** unread.

## Boso (1996 to 2018; box 34 to 36 N, 139.5 to 141.5 E)

- **Source:** Ozawa, S. et al. (2019), Earth Planets Space 71:78, doi:10.1186/s40623-019-1058-y, Table 1.
- **Firm:** the events with "duration for total moment". **Weak (month only):** the small 2005 and 2010 events suggested by Gardonio et al. (2018) and the March 2011 event of Kato et al. (2014), as listed there.
- **Location (by hand):** 34.95 N, 140.3 E for every row.
- **Complete window:** 1996 to 2018.
- **Licence:** CC BY 4.0.

## Alaska (1998 to 2013; box 58 to 62.5 N, 146 to 155 W)

- **Sources:** Mahanama (2019), MSc thesis, Bowling Green State University, doi:10.13140/rg.2.2.26013.93921 (introduction and a figure caption, quoting Ohta et al. 2006 and Fu et al. 2015); Li et al. (2020), Geophys. Res. Lett., doi:10.1029/2019GL086640 ([copy](https://nora.nerc.ac.uk/id/eprint/527904/1/2019GL086640.pdf)), introduction, quoting Li et al. 2016.
- **Three long-term Cook Inlet events:** decimal years converted by day of year; a year-only range takes the whole years. An event starting before 1996 is excluded. The original papers were not read.
- **Locations (by hand):** approximate points in Upper and Lower Cook Inlet; the sources give no coordinates.
- **Complete window:** none can be claimed.
- **Licence:** Li et al. 2020 CC BY; thesis unread.

## Central-US control (box 41 to 46 N, 91 to 98 W)

A chosen quiet region in the stable continental interior. The file holds the header only; no source applies.

## What a rebuild will not reproduce exactly

Values read by eye or chosen by judgement (the Rousset dates, the per-event points for Hikurangi and Alaska, the Hawaii feature coordinates and season windows) will differ from the compiled files within the stated uncertainties, so the file digests will not match.
