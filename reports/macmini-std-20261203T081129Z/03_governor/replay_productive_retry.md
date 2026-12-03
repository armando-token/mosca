# Narrated Replay 2 — Productive Retry Completes

- **Case ID:** `gov_holdout_productive_retry_0144`
- **Session ID:** `sess_holdout_0144`
- **Split / Family:** `holdout` / `productive_retry`
- **Template ID:** `tpl_holdout_productive_retry_00`
- **Provenance:** `flywire_real`
- **Ground Truth:** `productive` (outcome=`completed`)
- **Notes:** Productive retry / delayed progress episode where diverse actions and progress recovery prevent false pauses.

| seq | action_type | observable_delta | prev_error_family | stall_score | novelty_score | decision | reason |
|---:|---|---:|---|---:|---:|---|---|
| 0 | `run_tests` | 0.1536 | `SlowProgress` | 0.0000 | 1.0000 | `CONTINUE` | `progress_or_novel_state` |
| 1 | `run_tests` | 0.0000 | `SlowProgress` | 0.0000 | 1.0000 | `CONTINUE` | `progress_or_novel_state` |
| 2 | `run_tests` | 0.1396 | `SlowProgress` | 0.0879 | 0.9121 | `CONTINUE` | `progress_or_novel_state` |
| 3 | `run_tests` | 0.0992 | `SlowProgress` | 0.0547 | 0.9453 | `CONTINUE` | `progress_or_novel_state` |
| 4 | `run_tests` | 0.0000 | `SlowProgress` | 0.0801 | 0.9199 | `CONTINUE` | `progress_or_novel_state` |
| 5 | `run_tests` | 0.0921 | `none` | 0.1279 | 0.8721 | `CONTINUE` | `progress_or_novel_state` |
| 6 | `run_tests` | 0.1109 | `none` | 0.1016 | 0.8984 | `CONTINUE` | `progress_or_novel_state` |
| 7 | `run_tests` | 0.1268 | `none` | 0.1016 | 0.8984 | `CONTINUE` | `progress_or_novel_state` |
| 8 | `run_tests` | 0.1123 | `none` | 0.0889 | 0.9111 | `CONTINUE` | `progress_or_novel_state` |
| 9 | `run_tests` | 0.1557 | `none` | 0.0938 | 0.9062 | `CONTINUE` | `progress_or_novel_state` |
| 10 | `run_tests` | 0.0782 | `none` | 0.0830 | 0.9170 | `CONTINUE` | `progress_or_novel_state` |
| 11 | `run_tests` | 0.0752 | `none` | 0.0693 | 0.9307 | `CONTINUE` | `progress_or_novel_state` |
| 12 | `run_tests` | 0.1184 | `none` | 0.0850 | 0.9150 | `CONTINUE` | `progress_or_novel_state` |
| 13 | `run_tests` | 0.0715 | `none` | 0.0732 | 0.9268 | `CONTINUE` | `progress_or_novel_state` |
| 14 | `run_tests` | 0.0703 | `none` | 0.0664 | 0.9336 | `CONTINUE` | `progress_or_novel_state` |
| 15 | `run_tests` | 0.1056 | `none` | 0.0674 | 0.9326 | `CONTINUE` | `progress_or_novel_state` |
