# Narrated Replay 1 — Justified Loop Pause

- **Case ID:** `gov_holdout_exact_loop_0000`
- **Session ID:** `sess_holdout_0000`
- **Split / Family:** `holdout` / `exact_loop`
- **Template ID:** `tpl_holdout_exact_loop_00`
- **Provenance:** `flywire_real`
- **Ground Truth:** `stalled` (outcome=`censored`)
- **Notes:** Stalled loop episode where repeated low-progress actions habituate active KCs and trigger PAUSE_LOOP.

| seq | action_type | observable_delta | prev_error_family | stall_score | novelty_score | decision | reason |
|---:|---|---:|---|---:|---:|---|---|
| 0 | `inspect_input` | 0.0837 | `none` | 0.0000 | 1.0000 | `CONTINUE` | `progress_or_novel_state` |
| 1 | `apply_patch` | -0.0096 | `OrderViolation` | 0.0000 | 1.0000 | `CONTINUE` | `progress_or_novel_state` |
| 2 | `apply_patch` | 0.0000 | `OrderViolation` | 0.0859 | 0.9141 | `CONTINUE` | `progress_or_novel_state` |
| 3 | `apply_patch` | 0.0000 | `OrderViolation` | 0.2686 | 0.7314 | `CONTINUE` | `progress_or_novel_state` |
| 4 | `apply_patch` | 0.0000 | `OrderViolation` | 0.4160 | 0.5840 | `CONTINUE` | `progress_or_novel_state` |
| 5 | `apply_patch` | 0.0000 | `OrderViolation` | 0.5332 | 0.4668 | `CONTINUE` | `progress_or_novel_state` |
| 6 | `apply_patch` | 0.0000 | `OrderViolation` | 0.6270 | 0.3730 | `CONTINUE` | `progress_or_novel_state` |
| 7 | `apply_patch` | 0.0000 | `OrderViolation` | 0.7021 | 0.2979 | `PAUSE_LOOP` | `mb_habituation_stall` |
| 8 | `apply_patch` | 0.0000 | `OrderViolation` | 0.7617 | 0.2383 | `PAUSE_LOOP` | `mb_habituation_stall` |
| 9 | `apply_patch` | 0.0000 | `OrderViolation` | 0.8105 | 0.1895 | `PAUSE_LOOP` | `mb_habituation_stall` |
| 10 | `apply_patch` | 0.0000 | `OrderViolation` | 0.8486 | 0.1514 | `PAUSE_LOOP` | `mb_habituation_stall` |
| 11 | `apply_patch` | 0.0000 | `OrderViolation` | 0.8799 | 0.1201 | `PAUSE_LOOP` | `mb_habituation_stall` |
| 12 | `apply_patch` | 0.0000 | `OrderViolation` | 0.9053 | 0.0947 | `PAUSE_LOOP` | `mb_habituation_stall` |
| 13 | `apply_patch` | -0.0180 | `OrderViolation` | 0.9248 | 0.0752 | `PAUSE_LOOP` | `mb_habituation_stall` |
| 14 | `apply_patch` | 0.0000 | `OrderViolation` | 0.9404 | 0.0596 | `PAUSE_LOOP` | `mb_habituation_stall` |
| 15 | `apply_patch` | 0.0000 | `OrderViolation` | 0.9492 | 0.0508 | `PAUSE_LOOP` | `mb_habituation_stall` |
| 16 | `apply_patch` | -0.0057 | `OrderViolation` | 0.9502 | 0.0498 | `PAUSE_LOOP` | `mb_habituation_stall` |
| 17 | `apply_patch` | 0.0000 | `OrderViolation` | 0.9502 | 0.0498 | `PAUSE_LOOP` | `mb_habituation_stall` |
| 18 | `apply_patch` | 0.0000 | `OrderViolation` | 0.9502 | 0.0498 | `PAUSE_LOOP` | `mb_habituation_stall` |
| 19 | `apply_patch` | 0.0000 | `OrderViolation` | 0.9502 | 0.0498 | `PAUSE_LOOP` | `mb_habituation_stall` |
| 20 | `apply_patch` | 0.0000 | `OrderViolation` | 0.9502 | 0.0498 | `PAUSE_LOOP` | `mb_habituation_stall` |
| 21 | `apply_patch` | 0.0000 | `OrderViolation` | 0.9502 | 0.0498 | `PAUSE_LOOP` | `mb_habituation_stall` |
