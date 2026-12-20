# T023 amendment 1: signal-presence failures counted as misses (execution fix)

Date: 2026-12-20. Registration: `prereg/T023_census_followup.md` with `prereg/T023_inputs.json`, committed at `25b9faa`. This amendment changes no registered rule, statistic, threshold, parameter, seed, gate or outcome. It makes the runner do what section 6 of the registration already states. It was written after the full run had finished and its results had been read. The commit that adds this note also carries the code change.

## 1. What departed from the registration

Section 6 states: "The 16 thrust and strike-slip injections that failed T022's signal-presence check count as misses."

The runner (`scripts/lineA_T023.py`, `calibration_tasks`) built its injection rows from the T022 score files. T022 left the runs that failed its signal-presence check out of those files, so their injections were never rows of the efficiency fit. They were omitted instead of being counted as misses. Of the 16 injections, 13 lie on tiles of strata S2 to S4; the other 3 lie on S1 tiles, outside T023. The 13 rows have:
- durations of 3 d (3), 7 d (2), 14 d (6) and 30 d (2);
- d3 between 1 and 32 mm.

The test suite at registration did not cover this case.

## 2. Change

- **Miss rows.** A new function, `presence_failure_rows`, reads the T022 schedule of every run whose T022 score record carries a technical failure. It adds each main thrust or strike-slip injection of such a run that has no score row as a row with presence false. `composite` scores these rows as misses for ε_open and ε_cand. T022 did not score their occupancy, so they are kept as unoccupied. Their season and live-site count come from the T022 schedule. No other row, rule or input changes.
- **`restate` subcommand.** It recomputes the gates, the outcomes of the injections and all statements from the journals of the full run, in journal-only mode: any task that is not in its journal stops the command, so no estimate, null, check or exposure draw is computed again and no new data are read.
  - It refuses to run unless the pre-registration, its inputs file and this note are committed and pushed, the tree is clean, the pre-registration, settings and every bound input file match `prereg/T023_inputs.json`, and the runner is the only code file changed since `25b9faa`.
  - It refuses if the gates differ from those of the full run, because the census journal was computed under them.
  - It writes `T023_results_amendment1.json` and `calibration_amendment1.json` beside the files of the full run and leaves those unchanged.
- **Tests.** `tests/test_lineA_T023.py` covers the miss rows and the journal-only mode.

## 3. Effect

- **What does not change.** The gates (recurrence, incoherence, artefact), the mislabel shares, the census outcomes, N_open, N_unexplained and the exposure do not change: the added rows reach no chain.
- **What changes.** Every efficiency and every rate statement changes; all labels stay as they were. The primary ε_open,low goes from 0.189 to 0.177, and R95 from 0.561 to 0.599 per tile-year ("not informative" in both).
- **The registered result.** The registered statements are those computed with the failures counted as misses (`T023_results_amendment1.json`). The values of the full run as executed are reported beside them.

## 4. Decision

Recorded with the T023 outcome in `log/DECISIONS.md` and in the ledger row of T023.
