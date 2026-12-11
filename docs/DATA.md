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

Read: Acknowledgements and Disclaimer pages [V]. Citation: "When using NGL data products, please cite with: Blewitt et al.(2018)." (Eos 99, doi:10.1029/2018EO104623); also cite each station's original-data citation where given. MIDAS: cite Blewitt et al. 2016 (doi:10.1002/2015JB012552). Disclaimer: "supplied as-is" with no warranties (NBMG/UNR/NSHE policy quoted on the page). No licence text; redistribution or publication of derived products is not addressed anywhere I read [V]. The linked NBMG policy page itself was not opened.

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

## 7. Not verified

Reprocessing behaviour; plate-frame files other than the portal text; content of `cleaned`/`flatclean` models; equipment-log text on station pages; the NBMG policy page; whether IGS14 is still extended; whether NGL objects to a full 17 GB pull.
