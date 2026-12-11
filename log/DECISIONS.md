# Decision log

Scientific and methodological decisions with their reasons, newest at the bottom. Changes to `PLAN.md` are recorded here.

## D001 (2026-12-11) Project layout and reproducibility
- Code in `src/faultline/` and `scripts/`; one folder per run under `experiments/` (settings and small metrics). Data and bulky run output live outside the repository; every download writes a manifest (URL, bytes, Last-Modified, SHA-256) that defines the data version.
- `log/LEDGER.md` records every test tried, written before the test is run. `prereg/` holds hypotheses and test designs fixed before the data that test them are looked at; the commit that adds a file is its timestamp.
- Reason: every result must be reproducible from code, logged settings and the recorded data version, and significance can only be judged against the full record of what was tried.
