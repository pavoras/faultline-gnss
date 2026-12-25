# T026: run record

Registered text: `prereg/T026_catalogue.md` with amendments 1 to 3. Code, settings and registration at commit 380fa37c16cd71e72c06d06be7b65b27453d1209, run from a separate clean clone on two machines (A, B; benchmark speeds and shard weights in `prereg/T026_inputs.json`). Python 3.14.7, numpy 2.5.4, scipy 1.18.1, one BLAS thread. Times are local time (UTC+1).

## Hash chain
Each link file holds the hash of the result and of the link before it; the chain starts from `prereg/T026_binding.json`.

| Step | Result file (SHA-256) | Previous link |
|---|---|---|
| binding | 1bafae1328926c8e130b083729dc964c61afbba43c879b1e71ae514d4e4efd4d | |
| controls | 9021451e4d09fa70611b9eadc30cc56031d74c5463ca39d75fe6289984e96752 | 1bafae13... (binding) |
| thresholds and gates | 7217ec1e69f5d5ea3f40c1c008624f2c15ac30822fe248396d881d47b481aef6 | aff4eb76164d43a7f45ae2c7733edfd33365f4fb842a0bb37d033939a20d4d98 |
| calibration | 334596ffab000c7149eb9e046d34318765b6dfd2cac59ac79c0251f4e1f37653 | 533baddd3257910c551eedbd9adcddb82ca91900ae0f78493c81b4f42a0036a3 |
| scan | 170a9f4e96c51ebfd4075a513c7df389ce608a1dd236ce7b9d4f546ba75a597c | faeb6ab9a78d48d9eae8a1cef3ca2a16c6cdaa81d26942ba3048318ae5b177ae |

Link of the scan: 04afc8bfd81f3bd4111ca0f9cf2b0f50336c5c67ec3f5a175c265cf27a055611. Scan shards: a6ebad0875939fd1a2b373a206f90cbb65428055b99bc9bdf5bb3e9225c3ee1c (1 of 2), a225cd95124c7dc982c73a16ff5b8661f1abfda52222dfdeb073731fa1252e99 (2 of 2).

## Stages of the run that counts

| Stage | Machine | Start | End | Exit |
|---|---|---|---|---|
| controls 1/2 | A | 2026-12-23 08:33 | 2026-12-24 02:44 | 0 |
| controls 2/2 | B | 2026-12-23 08:34 | 2026-12-24 01:06 | 0 |
| controls, merge | A | 2026-12-24 02:45 | 03:06 | 0 |
| thresholds and gates | A | 2026-12-24 03:06 | 03:19 | 0 |
| calibration 1/2 | A | 2026-12-24 03:19 | 05:09 | 0 |
| calibration 2/2 | B | 2026-12-24 03:21 | 07:05 | 0 |
| calibration, merge | A | 2026-12-24 07:05 | 20:29 | 0 |
| scan 1/2 | A | 2026-12-24 20:29 | 23:27 | 0 |
| scan 2/2 | B | 2026-12-24 20:31 | 2026-12-25 01:20 | 0 |
| scan, merge | A | 2026-12-25 01:20 | 09:06 | 124 (time bound) |
| scan, merge, continued | A | 2026-12-25 09:08 | 11:41 | 0 |

No worker was lost and no task failed or was dropped (49,248 control tasks, 0 failures).

## Deviations, refused starts and interruptions
1. Starts refused by the code before any computation: `inputs` (coverage rule, amendment 1), several starts because of line endings in the working copy, controls on machine B (cache on a substituted drive), controls on machine B on 2026-12-22 14:51 (a library not importable). No output was produced (D040).
2. The time limit of 3600 s per task named in section 7 is not in the code and was not applied (D040).
3. 2026-12-22: the first controls shard of machine A ran out of memory after 2.5 h; nothing had been saved. The run code was changed to use less memory and to resume from saved blocks (amendment 2, D041, D042).
4. 2026-12-23: the first complete control run showed two flaws in the injected controls. A calibration that had been started was stopped during its preparation, before any outcome at an unmasked real date was written, printed or seen. The results of the first control run, including the kept shares, the gates and the measured offsets of real earthquakes at masked dates, had been read before the correction was written. The controls were corrected and repeated in full (amendment 3, D043, D044). In the repeat, all 39,648 items outside the two corrected kinds equal those of the first run (D045).
5. 2026-12-25: the merge of the scan reached its registered time bound because the estimate of the stage was too low. It was continued from its saved blocks at the same commit after the cause was recorded (D047).
