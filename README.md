# Faultline

Faultline is a search of public daily GNSS station positions for ground motion that nothing known explains. It uses the time series of 23,885 stations published by the Nevada Geodetic Laboratory (NGL). The search ran from 11 to 25 December 2026 and has ended.

The full account, with dates, methods, all tests, errors and gaps, is in [docs/PROJECT_RECORD.md](docs/PROJECT_RECORD.md).

## Result

The main product is a catalogue of small horizontal ground shifts shared by neighbouring stations. Some of its entries could be real motion that has not been reported so far. None of them is confirmed, and no entry is claimed to be new.

- **Ranking.** A first ranking method listed many episodes of motion shared by neighbouring stations. It could not tell unknown motion from artefacts reliably. For its sensitivity, see docs/T022_results.md.
- **Catalogue.** A direct scan of the whole record to the end of 2025 lists 620 episodes of horizontal offsets of 5 mm or more. Of these, 513 lie at masked times or places, near known earthquakes, listed events or the ends of records, and 107 do not. The largest of the 107 is 16.8 mm. A later search for published reports found ground motion within 100 km and at an overlapping time for 8 of the 107, among them slow slip in Cascadia, Alaska and Costa Rica. For nearly all others it found none. 44 entries have no reported motion and no equipment change, and the tests for loading and for a single faulty station do not account for them either; they are a good place to start (`docs/T026_results.md`). The strictest class of the scan, "cause unknown", was given to no entry, because one of the checks it needs failed. The four masked episodes above 10 mm that carry no label for a cause other than following a large earthquake match slow slip events that others had already reported (compared after the result; one matches by month only).
- **Motion before earthquakes.** A stack of windows before earthquakes showed no excess. Its limits, 1.7 and 4.1 % of the mainshock moment, are 4 to 10 times larger than the first slow slip before the Iquique earthquake of 2014 (about 0.4 %, our conversion). Larger values are reported for some other earthquakes; one of these, L'Aquila 2009, is in our set. The limits hold only for a fraction common to all earthquakes of the stack, so they say nothing about a single one.
- **Neighbouring stations.** Differences between stations up to 5 km apart did not reach the planned sensitivity.

## What this does not show

- It does not show that unknown ground motion is absent.
- It gives no rate and no upper limit for such motion.
- It does not test published reports of motion before earthquakes.
- The catalogue is a list of offsets that passed fixed rules. It is not a list of confirmed or new events, and it has no significance per entry.
- In the catalogue run, 64 % of the station coverage in time was masked. The masks remove active regions first. Nothing is claimed there.
- Slow changes over months to years, and vertical motion, were barely examined.

## Map of the repository

| Path | Content |
|---|---|
| `paper/` | The paper, its source and the script for its figure |
| `docs/PROJECT_RECORD.md` | Full account; start here |
| `docs/DATA.md`, `docs/PIPELINE.md` | Data sources, terms, download and preparation |
| `docs/T021_results.md` to `docs/T026_results.md` | Results of the larger tests |
| `docs/lineA_design.md` | Design of the ranking method |
| `experiments/` | Settings and small result tables of the runs that kept them |
| `experiments/T026/results/episodes.csv` | The catalogue: place, dates, size, stations, flags |
| `experiments/T026/literature.csv` | Published reports found for the 107 unmasked entries |
| `prereg/` | Designs fixed before the runs, amendments, input hashes, errata |
| `log/LEDGER.md`, `log/DECISIONS.md` | Every test; every decision with its reasons |
| `src/faultline/`, `scripts/`, `tests/` | Code, entry points, unit tests |
| `PLAN.md` | The original plan, kept as it was |

## How to rerun

You need Python 3.14 and the packages in `requirements.txt` (matplotlib only for two scripts). The data are not in the repository: about 17 GB of station series and 14 GB of loading predictions.

1. Run the unit tests: `py -m unittest discover -s tests`.
2. Download and prepare the data as described in `docs/PIPELINE.md`. The data root lies outside the repository.
3. Section 10.3 of the project record names, for each larger test, the commit to check out and the command.

Limits:

- NGL recomputes its series, so a new download differs from the version used here. The registered runs check input hashes and refuse other files.
- The lists of published slow slip events are not redistributed. They must be rebuilt from the sources named in `docs/slow_slip_sources.md`.
- The largest runs take from many hours to more than two days on desktop computers.

## Status

Ended on 25 December 2026 (decision D049). This is version 1.0, released with the paper `paper/faultline.pdf`.

## Citation

Kemper, M. (2026). A worldwide catalogue of small ground shifts shared by neighbouring GNSS stations. Version 1.0. Zenodo. https://doi.org/10.5281/zenodo.25657218

Machine-readable: `CITATION.cff`. For the station data, cite Blewitt, Hammond and Kreemer (2018), Eos 99, doi:10.1029/2018EO104623.

## Licence

- Code: MIT (`LICENSE`).
- Texts, tables and figures: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
- The station series come from the Nevada Geodetic Laboratory. Its data policy states CC BY 4.0, with credit to the Nevada Bureau of Mines and Geology, University of Nevada, Reno (`docs/DATA.md`, section 5). The series themselves are not part of this repository.

## Use of AI

This work was AI-assisted, including the code, the analysis and the text.
