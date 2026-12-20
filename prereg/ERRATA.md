# Errata to registered files

Registered files are not edited after their commit. Errors found later are recorded here, with the date they were found.

## 2026-12-20: `prereg/T020_fresh_regions.md`, section 2 (line 21)

The phrase "at least 5 years of span" is a typo. The registered rule, referred to there as the T018 rule, counts stations with a span of at least 3 years (`prereg/T018_tier2_tuning.md`; `prereg/T020_inputs.json`, `settings.min_years` = 3.0; `src/faultline/tier2.py`, `MIN_YEARS = 3.0`). The station counts and K values in the section 2 table were computed with 3 years, as registered in the settings and as run.
