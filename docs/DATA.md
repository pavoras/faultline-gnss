# NGL data: products, formats, sizes, terms (as read on 2026-12-11)

Tags: `[V]` opened and read at the URL or in the downloaded file; `[S]` search snippet only; `[M]` from memory, unchecked. Base URL `https://geodesy.unr.edu` (B). Server facts were read on 2026-12-11.

## 1. Daily series: format, frames, latency

- Layout: `B/gps_timeseries/IGS20/tenv3/IGS20/<STA>.tenv3` holds the final daily series in the global IGS20 frame. `B/gps_timeseries/IGS20/tenv3/<PLATE>/<STA>.<PLATE>.tenv3` (27 plate dirs, e.g. NA, EU) holds plate-fixed series; per the portal they differ only by the subtracted plate-rotation rate in the horizontals, vertical identical [V: B/PlugNPlayPortal.php]. `IGS14/` is the older frame; its `tenv3` directory was last modified 2025-10-10, IGS20 directories on 2026-12-11 [V listings]. Whether IGS14 is still being extended was not tested.
- Columns (README `B/gps_timeseries/readmes/README_tenv3.txt`, confirmed against ALBH.tenv3) [V]: station, date YYMMMDD, decimal year (365.25 d/yr, GPS-noon convention), MJD, GPS week, day of week, reference meridian (deg), east integer part (m), east fractional (m), north integer, north fractional, up integer, up fractional (m), antenna height (m), sigma e/n/u (m), correlations en/eu/nu, nominal lat, lon, height. Position = integer + fractional part. The files have a one-line header that the README does not mention [V]. Sigmas of 9.99999 mean "very large" [V]. Integer parts are re-initialised if the series moves more than 10 m [V], so only the sum is a position.
- Products: final = JPL final orbits, NNR daily IGS20 transform, GipsyX-2.3, label "GipsyX-2.3/IGS20 of 2024-08-25", effective 2024-10-27 [V: B/gps/ngl.acn.IGS20.txt]. Portal: final solutions "~2 week latency", rapid 24 h sample "24 hour latency" [V]. Observed: final series for sampled stations end 2026-11-14 (27 days before the check), rapid 1LSU ends 2026-12-10 [V]. Rapid files (`IGS20/rapids/<PLATE>/`) hold only the last ~60 days; at 1LSU, 2026-11-13 east differs by 0.15 mm between rapid and final [V, one case]. Ultra-rapid: only an IGS14 `ultracombo/` directory seen [V listing].
- Reprocessing: not answered. Every file is rewritten whole (final files carry mtimes of 2026-11-21 although data end 11-14) [V]. No second IGS20 version exists to diff. A 2024-07-17 loading-prediction snapshot of ALBH differs from the current IGS20 file by median (0.7, -0.4, 2.4) mm and MAD (1.6, 2.5, 2.6) mm (max 18 mm) on 11,081 common days, but its frame is not stated, so this does not isolate reprocessing [V computation; frame IGS14 is a guess, `[M]`]. Action: keep the manifest (sha256 + Last-Modified) and re-fetch later to measure drift.
- Stated processing facts that matter [V, ngl.acn.IGS20.txt]: GPS only (GLONASS removed), no non-tidal atmospheric/ocean/hydrology loading applied, permanent tide not removed, 5-min VMF1 troposphere estimation, ambiguities resolved with JPL products.

## 2. Size, count, access

| Item | Value |
|---|---|
| Stations with IGS20 final daily series | 23,885 (DataHoldings.txt rows = directory entries) [V] |
| Station-days (sum of NumSol) | 84.4 million [V, computed] |
| All `.tenv3` (IGS20) | about 17.2 GB (16.1 GiB), from rounded directory listing sizes (about 1 % error) [V] |
| `.tenv` / `.txyz2` / `qa.gz` | 11.9 / 19.2 / 3.2 GB [V listing sums] |
| Measured throughput | 60 files, 111 MB, 79 s with 2 connections and 0.3 s pauses = 1.4 MB/s; extrapolated 3.5 h for all `.tenv3` [V] |
| Bulk archive | none found for time series: 404 for guessed tar/zip names under IGS20, `MIDAS_release.tar` exists (1.6 MB, 2020). QA.pdf mentions `ftp://gneiss.nbmg.unr.edu/qa.tar`; host does not resolve [V]. rsync/ftp on geodesy.unr.edu: ports 873 and 21 time out [V]. |
| robots.txt | 404 [V] |
| Stated request on bulk/rate | none found; portal says files "can be obtained using wget/curl commands in scripts" [V] |

Server is Apache; HEAD gives Content-Length and Last-Modified. Send `Accept-Encoding: identity`, otherwise Content-Length is the compressed size.

## 3. Steps file

`B/NGLStationPages/steps.txt` (readme `steps_readme.txt`) [V]: station, date YYMMMDD, code, then text. Code 1 = equipment change from IGS logs (type in col. 4). Code 2 = possible earthquake step if epicentre within r0 = 10^(0.5 M - 0.79) km of the station (M5: 51 km, M6: 162 km, M7: 512 km, M8: 1622 km); columns: threshold km, distance km, magnitude, USGS event ID; depth, style and timing are not considered ("Actual displacement may not have occurred at the marked time"). Code 3 (software/product change) is reserved, none present. The readme text states 0.8 once and 0.79 in the formula (internal inconsistency). 138,898 entries: 20,265 code 1, 118,633 code 2; 13,006 stations; 4,709 distinct events; smallest magnitude 4.4; last entry 2026-12-03; file modified 2026-12-09, "updated daily" [V]. Code-1 text is free text: 28+ spellings (Antenna_Type_Changed 4,831, Receiver_Make_and_Model_Changed 5,662, Elevation_Cutoff_Changed 5,865, Radome 521, Unknown_event variants about 50, `Large_vertical_offset_unexplained` 9, `Volcanic_Eruption` 3) [V]. Both codes together mean a "listed step" is a candidate, not a measured offset.

## 4. Other products

| Product | Facts |
|---|---|
| 5-min final | `IGS20/kenv/<STA>/<STA>.<YYYY>.kenv.zip` (3-4 MB per station-year at ALBH) [V listing] |
| 5-min rapid | `IGS20/rapids_5min/kenv/<STA>/<STA>.<YYYY>.kenv.zip`, 9,302 stations, 24 h latency. Sample `0ABI.2026.kenv.zip` (525 KB, 57 daily `.kenv.gz`, 273 epochs per day). Columns: site, J2000 s, MJD, year, month, day, doy, s of day, e/n/v from reference (m), e/n/v from daily mean (m), sigma e/n/v (m) [V file + README_kenv] |
| Plate-fixed | see section 1; `Plates/plate_XX.txt` lists stations per plate; `sta_frames.txt` about 24,100 lines [V] |
| Loading | `B/gps_timeseries/tenv3_loadpredictions/<STA>.tenv3`: 22,015 files, 36.5 GB, snapshot dated 2024-07-17; columns 1-23 as tenv3, then E/N/U triplets for NTAL, NTOL, HYDL (ESMGFZ/LSDM), GRACE mascon, and further lake/hydrology models (header of ALBH lists ntal, ntol, hydl, masc, cdec, yao_, cecm, wus_, eus_, gla_, ama_) [V]. Newer per-model files in `loadpredictions/<model>.cm|cf/` (ntal, ntol, hydl, mascon, lake, cdec, slel), updated 2026-03 to 2026-05; ntal.cm = 4.7 GB [V listing]. NGL series are in the CM frame; subtract the CM:CF file to get CF [V README_loadpred]. Pre-2002 GRACE mascon values are extrapolated [V README_tenv3load]. |
| "Cleaned" series | `IGS20/models/IGS20/{original,cleaned,detrended,flatclean}/model/` and plots `TimeSeries_cleaned` (outliers removed) exist [V listing]. Contents and method not opened. |
| QA | `IGS20/qa/<STA>.qa.gz` (final, 3.2 GB), `qa_rapid/`. CSV per RINEX day: accepted hours, satellites, phase/code RMS, chi2 per DOF, 3-D sigma [V QA.pdf]. A missing QA day is itself a warning. |
| Troposphere | `IGS20/trop/<STA>/<STA>.<YYYY>.trop.zip`, 5-min ZTD, gradients, water vapour. README warns that the two gradient columns and their sigmas are interchanged in the SINEX files [V]. |
| MIDAS | `IGS20/midas/midas.<FRAME>.txt` (also `.vel`); IGS file 21,903 stations, weekly. Columns: station, version, first/last epoch, duration, n epochs, n good, n pairs, E/N/U velocity (m/yr), uncertainties, offsets at first epoch, outlier fractions, velocity-pair std, number of steps assumed, lat, lon, height [V `velocities/midas.readme.txt`]. |
| Station pages | `B/NGLStationPages/stations/<STA>.sta`: coordinates, data links, citation, steps table at bottom (per steps readme); equipment-log text on these pages not read in detail [V partial]. |

## 5. Terms

Read: Acknowledgements and Disclaimer pages [V]. Citation: "When using NGL data products, please cite with: Blewitt et al.(2018)." (Eos 99, doi:10.1029/2018EO104623); also cite each station's original-data citation where given. MIDAS: cite Blewitt et al. 2016 (doi:10.1002/2015JB012552). Disclaimer: "supplied as-is" with no warranties (NBMG/UNR/NSHE policy quoted on the page). The linked policy page was not opened on 2026-12-11.

**Update, read on 2026-12-26 [V].** The NGL disclaimer (https://geodesy.unr.edu/Disclaimer.php) says that the data products policy of the Nevada Bureau of Mines and Geology (NBMG) applies to the data products on the NGL website. That policy (https://nbmg.unr.edu/Copyright.html) states CC BY 4.0 and asks for credit to the Nevada Bureau of Mines and Geology, University of Nevada, Reno. The series are used here under these terms. The policy page does not name GNSS data itself; that it covers them follows from the NGL disclaimer. Conditions of the operators of single stations were not checked. The original files are not redistributed.

## 6. Sample (60 stations, 12 regions, 111 MB; `docs/sample_stations.txt`, `docs/sample_stats.csv`, `docs/img/sample_contact.png`)

- Length: median 9,894 days (27 yr), range 2,424 to 12,304; missing share median 3.7 %, up to 47.5 % (PUH2, KELY). Last epochs 2026-07 to 2026-11.
- Scatter, MAD-sigma after line + annual + semi-annual fit (steps not removed): median E 4.0, N 3.3, U 9.0 mm. Day-to-day (consecutive-day differences, /sqrt2): median 1.0 / 1.0 / 3.4 mm. The gap between the two means non-seasonal variation dominates the vertical. Stable-site E/N: 1.2-2.6 mm.
- Seasonal terms clearly visible by eye at most stable and mid-latitude stations (a few mm E/N); steps visible at many stations. Listed steps per station: median 4 equipment, 7 earthquake (max 159, Japan).
- Oddities (listed, not explained):
  - CMBB: up +0.69 m between 2000-01-04 and 2000-01-06; a code-1 `Radome_Type_Changed` is listed 2000-01-06.
  - HLNA: east -17.4 m / north -5.9 m on 2013-07-06, back on 2013-07-09.
  - VMEY: up -1.0 m on 2025-01-08, back on 2025-01-15.
  - REYK: east +0.41 m on 2016-12-28, back on 2017-01-05 (up similar, 0.29 m).
  - SANT 1994-01-22 and FAIR 1994-01-22: up about -110 mm for one day, same date at two distant stations.
  - I002: up -190 mm / +160 mm on 1994-04-09/10.
  - JOKA: up -150 mm on 2018-05-02 and 05-05.
  - Long gaps: PUH2 2020-07-27 to 2025-12-19; OAX2 2003-05 to 2005-09; IQQE 2006-02 to 2008-06; SANT 2013-04 to 2014-12; KULU four gaps over 260 days.
  - Large east jumps of 0.2-0.7 m on 2011-03-10/11 at four Japanese stations and 2010-02-26/27 at Chilean stations coincide in time with listed code-2 steps.
  - Contact-sheet vertical at CMBB shows a downward slope after 2000: an effect of fitting one line across the 0.69 m step.

## 7. Loading predictions (`loadpredictions/`, read 2026-12-12)

Source: `B/gps_timeseries/readmes/README_loadpred.txt` (modified 2026-06-10; the copy in `raw/ngl/readmes/` is identical to the live file) and `README_tenv3load.txt`; index `B/gps_timeseries/loadpredictions/`; sample files fetched with `scripts/fetch_ngl.py --product loadpred` (manifest `raw/ngl/manifest.csv`). `B` = https://geodesy.unr.edu.

- **Layout** [V]: `loadpredictions/<component>.<cm|cf>/<sta>`, one text file per station (station ID in lower case, no extension). Components present as directories: `ntal`, `ntol`, `hydl`, `slel`, `mascon`, `lake`, `cdec`, each as `.cm` and `.cf`; plus `cmcf/`, `in/`, `load_plots/`. 23,464 files per `.cm` directory and 23,563 per `.cf` directory (same station set in all `.cm` directories; `.cf` has 103 stations more) [V listing].
- **Documented components** [V README_loadpred]: NTAL (non-tidal atmospheric loading), NTOL (non-tidal ocean loading), GRACE Mascon, CMCF. NTAL, NTOL and the hydrological model come from the ESMGFZ repository (Dill and Dobslaw, JGR 2013; Dill 2008); hydrology is LSDM (24-hourly terrestrial water storage, forced by ECMWF operational data, 0.5 deg grid); values at stations come from a spline fit to the GFZ grids. The README text for `hydl`, `slel`, `lake` and `cdec` is absent: `slel` (sea-level equation), the lake gauge and the CDEC (reservoir/snow gauge) products appear as directories only; `README_tenv3load` describes lake displacements from gauging stations in the western US, Dakotas, Montana and around Lake Manitoba, and from satellite altimetry (in preparation) for the older combined files. Pre-2002 GRACE mascon values are extrapolated by mean rate and seasonal cycle of the GRACE record to April 2022 [V README_tenv3load].
- **Format** [V]: a header line `station lat lon type note` (note: "tenv3 files through <date>"; longitude as in the `.cm` file, east-negative convention, e.g. -256.32 for 103.68 E; the `.cf` file shows 103.68), then one row per day: station, date (YYMMMDD), decimal year, east, north, up displacement in metres. Same daily epochs as the station's `.tenv3` (first epoch equal to the position series' first epoch in the three stations checked); the `.cf` and `cmcf` files of a station have more rows than its `.cm` files (they run to a later date, see below), identical epochs where both exist. Files hold one value triplet per epoch with no missing-value flags.
- **Sign** [V, indirect]: not stated in the READMEs. Detrended up displacements of the combined NTAL, HYDL and mascon predictions correlate positively with the detrended GNSS up component (GRAZ: 0.55, 0.54, 0.43; AUCK 0.33 for NTAL; steps not removed, so these are lower bounds), so positive up means station up, as in the position series.
- **Frame** [V README_loadpred]: NGL time series are in CM (IGS20). To place a series in CF, subtract the station's `cmcf` series (geocentre motion in E, N, U from Altamimi et al. 2023, J. Geodesy, Table 3). The matching prediction for a CM position series is therefore the `.cm` version. Measured: `.cf` minus `.cm` of one component is not equal to the `cmcf` series (maximum differences of 5 to 10 mm over 3 stations) and differs between components (NTAL, NTOL, HYDL, SLEL, mascon each by its own amount); for `lake` and `cdec` the `.cf` and `.cm` files are equal at stations without a signal. The README does not say how the `.cf` files were derived; the use of `.cf` with a CM position series is therefore not documented [V measurement, unexplained].
- **Time span** [V headers and rows, 20 stations]: all `.cm` files carry the note "through 17 jan 2026" (last row 2026-01-04 to 2026-01-17 by station); all `.cf` files and `cmcf` "through 11 apr 2026" (last row 2026-03-28 to 2026-04-11). The positions in the mirror run to 2026-11 (the sample 2026-07 to 2026-11), so neither version covers the last 7 to 10 months. Directory modification dates: `.cm` 2026-03-04 to 03-29, `.cf` 2026-04-28 to 04-29; "typically updated every few months".
- **Size** [V]: files of the same station have the same size in every component of one version (fixed-width rows). Sample (20 stations): 234,693 to 669,809 bytes per `.cm` file (median 592,437), 239,565 to 674,681 per `.cf` file. Index listing: 4.68 GB per `.cm` component (23,464 files), 4.74 GB per `.cf` component.
- **Content notes** [V, 3 to 4 stations]: `lake` and `cdec` are zero or below 0.6 mm outside the western US (CMBB: `cdec` up to 7 mm); RMS of the `.cm` vertical component at AUCK: NTAL 1.5, NTOL 2.8, HYDL 2.6, SLEL 1.3, mascon 4.3 mm.
- **Terms** [V]: for NGL see section 5; cite Dill and Dobslaw 2013 (ESMGFZ) for the model data. No licence of the model data was found, and the predictions are not redistributed.

## 8. Not verified

Reprocessing behaviour; plate-frame files other than the portal text; content of `cleaned`/`flatclean` models; equipment-log text on station pages; the NBMG policy page; whether IGS14 is still extended; whether NGL objects to a full 17 GB pull; how the `.cf` loading files were derived and the sign convention beyond the correlation check in section 7; the content of `slel`, `lake` and `cdec` beyond a few stations; the ESMGFZ model version behind the 2026 files (README text mentions only LSDM/ECMWF operational).

## 9. Known-event lists for the tuning diagnostic (T018; terms as read on 2026-12-13)

Used only to match the top-ranked events of tier 2 in the tuning regions. Rows are extracted locally into `D:\Faultline\raw\catalogues\T018\<region>.csv` (bound by SHA-256 in `prereg/T018_tier2_inputs.json`). No list or extracted row is placed in this repository or redistributed; readers obtain the lists from the sources.

| List | Source | Terms |
|---|---|---|
| Cascadia slow-slip events 2007 to 2017.6 | Michel, Gualandi and Avouac 2019, Nature, doi:10.1038/s41586-019-1673-6: Extended Data Table 1, Source Data of Fig. 3, and the slip model in the authors' data archive (ftp.gps.caltech.edu/pub/avouac/Cascadia_SSE_Nature/) for centroids | Not open access; terms of the supplementary data unread; no licence stated on the archive. Matching only. |
| SW Japan short-term slow-slip events 1997 to 2020 | Okada et al. 2022, Earth Planets Space 74:18, doi:10.1186/s40623-022-01576-8, Additional file 2 | Article published under CC BY 4.0 (stated in the article [V]); the licence of the additional file is assumed to be the article's (not verified separately). |
| Hawaii south-flank slow-slip events 1997 to 2007 | Montgomery-Brown, Segall and Miklius 2009, J. Geophys. Res. 114, B00A03, doi:10.1029/2008JB006074, Tables 1 and 2 (author-hosted copy) | Terms unread. Matching only. |
| Hawaii intrusions, eruptions, summit inflation and deflation 1997 to 2011 | Poland, Miklius and Montgomery-Brown 2014, USGS Professional Paper 1801, ch. 5, doi:10.3133/pp18015; Montgomery-Brown et al. 2010, doi:10.1029/2009JB006658; dates of two dikes from paper titles | USGS publication (public domain); others terms unread. Coordinates are approximate feature locations, not from the sources. |
| PNSN tremor catalogue (Cascadia) | https://pnsn.org/tremor | A download exists; no terms of use or licence are stated on the page [V]. Not used. |
| UW Cascadia Slow Slip Catalog 1998 to 2010 | Schmidt and Gao 2010; Gao, Schmidt and Weldon 2012; faculty.washington.edu/dasc | CC BY-SA 4.0 [V]. GNSS-derived; not used in T018 (the primary Cascadia list is Michel et al. 2019). |

## 10. Volcano and eruption lists (T023 check 6; retrieved 2026-12-19)

- **Source:** Smithsonian Institution Global Volcanism Program, Volcanoes of the World (VOTW), Holocene volcano and Holocene eruption lists, retrieved on 2026-12-19 through the GVP WFS service as CSV (`https://webservices.volcano.si.edu/geoserver/GVP-VOTW/ows`, type names `GVP-VOTW:Smithsonian_VOTW_Holocene_Volcanoes` and `GVP-VOTW:Smithsonian_VOTW_Holocene_Eruptions`, `outputFormat=csv`). Stored under `D:/Faultline/raw/gvp/` with `manifest.json` (url, bytes, retrieval time, sha256; the service sends no Last-Modified).
- **Lock-safe derived files (the only ones any code reads):** `volcanoes_pre2019.csv` (1209 volcanoes; `Last_Eruption_Year` of 2019 or later masked; sha256 `3d9776271a454ef931b5476c3846802974b5c93488b091603f022e790944cbc4`) and `eruptions_pre2019.csv` (10858 eruptions with start year before 2019; end dates in 2019 or later blanked; sha256 `e018c7eca77187c9face53e302529e25a7ea298cad02b4417fd3bba4d6bbf61e`). The raw downloads are never read by analysis code; the T023 reader refuses them.
- **Fields used:** volcano number, latitude, longitude; eruption volcano number and start year, month, day (0 = unknown; a missing month or day takes the earliest value of the stated year or month).
- **Citation:** Global Volcanism Program, Volcanoes of the World (database), Smithsonian Institution; the version string and the terms of use were not confirmed. The lists are not redistributed.

## T024 colocated GNSS differences

The roster in `D:/Faultline/derived/coloc/` comes from `scripts/coloc_inventory.py`. It projects only station, latitude, longitude and the pre-lock endpoints from `station_quality.csv`. Coordinates are whole-record medians. The code-1 projection and `scripts/lineC_T024_code2.py` admit only pre-2019 step metadata. `prereg/T024_inputs.json` binds these projections, the roster and the NGL manifest. The measurement uses final IGS20 daily solutions exclusively through `faultline.lock.load_station_prelock` with exclusive end MJD 58484. It uses no earthquake catalogue.
