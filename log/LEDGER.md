# Ledger of everything tested

Every search, test or look at the data that could produce a "finding" gets a line here **before** it is run. The ledger is what makes an honest judgement of significance possible: the more was tried, the more chance patterns are expected.

Rules:
- One entry per test, numbered T001, T002, … Never delete or rewrite an entry; add a follow-up entry instead.
- Kinds: `explore` (free look, can only produce hypotheses), `calibrate` (injection/recovery, known events, negative controls), `confirm` (a fixed hypothesis tested on data not used to form it; needs a file in `prereg/`).
- Each entry: date, kind, question/hypothesis, data touched (which stations, which period, which earthquake subset), code version (commit), settings file, outcome in one or two sentences, where the output lives.
- Tuning choices count: every detector variant or threshold that was compared goes in.

| ID | Date | Kind | Question / hypothesis | Data touched | Code + settings | Outcome | Output |
|---|---|---|---|---|---|---|---|
| T001 | 2026-12-11 | explore | First look: what do the series contain (format, gaps, noise, steps)? No hypothesis. | ~60 stations from 12 regions, full records; no earthquake-related selection | data reconnaissance, see `docs/DATA.md` | pending | `docs/DATA.md`, `docs/sample_stats.csv`, `docs/img/sample_contact.png` |
