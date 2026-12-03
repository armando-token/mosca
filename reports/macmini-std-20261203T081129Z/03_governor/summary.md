# Stage 03 — MB-GOVERNOR Summary

- **Run ID:** `macmini-std-20261203T081129Z` | **Profile:** `standard` | **Provenance:** `flywire_real`
- **Execution Status:** `complete` | **Technical Verdict:** `fails`

## 1. What Was Implemented
- Independent Mushroom Body subgraph (`mb_governor_v1`: 344 PNs, 1607 KCs, 1 APL, 48 MBONs, 23657 signed CSR edges; 10982 KC cholinergic co-transmitter edges recovered).
- Leak-free `ActionEventEncoder` (`D=64`, `float32`, excluding `session_id`/`seed`/`template_id`/`stalled`, cosmetic param normalization).
- `MBPolicy` (`float64` reference + `Q10` fixed-point CSR) with sparse PN->KC expansion, APL top-10% activity cap, bounded habituation (`decay=0.8`, `h_min=0.05`), and progress recovery (`0.25`).
- Calibrated baselines (`exact_state_counter`, `cycle_detector_k`, `cosine_window_8`, `cosine_window_20`, `encoder_only_control`, `random_sparse`), `rewired_by_degree` controls, and frozen-parameter ablations (`abl_no_apl`, `abl_no_habituation`, `abl_no_progress`).
- Watchdogs: `InProcessWatchdog` and subprocess NDJSON `LocalIPCWatchdog` with `(session_id, seq)` idempotency, epoch snapshots, TTL eviction, and transport-loss queuing.

## 2. What Was Run
- Calibration / Holdout / Stress traces: `120` / `360` / `80` (split audit passed=`True`, 0 cross-split template/hash collisions).
- Real local bounded toy tasks (`record_sort`, `csv_transform`, `expr_parser`): `18` tasks in both open-loop and closed-loop intervention.
- Watchdog preflight + `5/5` functional replays + session load benchmarks at `[1, 8, 32]` concurrent sessions.

## 3. Main Outcome (`M01`-`M06`)
- **M01 (Graph & Encoder Audit):** `passes` (`encoder_audit.passed=True`, collision_rate=`0.0`).
- **M02 (Holdout Loop Detection & False Pauses):** `passes` — `mb_q10` recall=`0.9843`, FPR=`0.0000`, productive_retry_accept=`1.0000`, BA=`0.9921`.
  - Wasted steps (`completed`, n=151): `0.0`; (`censored`, n=209): `9.1962`.
- **M03 (Operational Advantage vs Best Calibrated Baseline `cosine_window_8`):** `fails` — candidate wasted_mean=`5.3389`, baseline wasted_mean=`3.4472`, reduction=`-0.5488`, FPR diff=`0.0`, exact McNemar p=`1.0`.
- **M04 (Causal Controls):** `passes` — rewired median BA=`0.9973821989528796` (delta=`-0.006249999999999978`, 95% CI `[-0.01875, 0.0]`); ablations: `abl_no_apl` BA=`0.9467` (FPR=`0.1065`), `abl_no_habituation` BA=`0.5000`, `abl_no_progress` BA=`0.7722` (FPR=`0.4556`).
- **M05 (Toy Tasks & Watchdog):** `passes` — open-loop productive=`9/9`, open-loop traps paused=`9/9` (wasted: `mb_q10=5.33` vs `cosine_window_8=3.06`); closed-loop productive completed=`9/9`, loop traps paused=`9/9` (wasted: `mb_q10=5.33` vs `cosine_window_8=3.06` vs `no_governor=8.50`); replays=`5/5`.
- **M06 (Fixed-Point Parity & Latency):** `passes` — quantized ref parity=`1.0000`, float-vs-fixed parity=`0.9977`, max `in_process` p95=`0.134 ms`, max `local_ipc` p95=`0.197 ms`, peak RSS=`325.92 MiB`.

## 4. Comparison vs Each Baseline (Holdout)
| Policy | Recall | FPR | BA | Wasted (Completed) | Wasted (Censored) |
|---|---:|---:|---:|---:|---:|
| `mb_q10` | 0.9843 | 0.0000 | 0.9921 | 0.0 | 9.1962 |
| `mb_float` | 0.9843 | 0.0000 | 0.9921 | 0.0 | 8.8708 |
| `exact_state_counter` | 0.0000 | 0.0000 | 0.5000 | 0.0 | 18.6938 |
| `cycle_detector_k` | 0.7487 | 0.0000 | 0.8743 | 0.0 | 16.2249 |
| `cosine_window_8` | 0.9895 | 0.0000 | 0.9948 | 0.0 | 5.9378 |
| `cosine_window_20` | 1.0000 | 0.0000 | 1.0000 | 0.0 | 9.1053 |
| `encoder_only_control` | 0.7801 | 0.0000 | 0.8901 | 0.0 | 9.1388 |
| `random_sparse` | 1.0000 | 0.0000 | 1.0000 | 0.0 | 8.4067 |
| `abl_no_apl` | 1.0000 | 0.1065 | 0.9467 | 1.0596 | 5.9522 |
| `abl_no_habituation` | 0.0000 | 0.0000 | 0.5000 | 0.0 | 18.6938 |
| `abl_no_progress` | 1.0000 | 0.4556 | 0.7722 | 1.2914 | 8.7225 |

## 5. Main Failure Modes & Limitations
- `exact_state_counter` fails on cosmetic param noise and structural loops; `cycle_detector_k` (k<=4) misses period >4 loops; `abl_no_apl` and `abl_no_progress` suffer elevated false pauses; `abl_no_habituation` cannot detect repeated cycles.
- Hardware board deployment and physical power remain `unmeasured` / pending.

## 6. Real FlyWire Edge Participation
- Real FlyWire participation: `yes (flywire_real)`.
- Rewired degree-preserving controls tie when `PN->KC` connectivity is combinatorial, while APL, habituation, and progress-recovery ablations verify the circuit mechanism (`M04`).

## 7. Case References & Verification Artifacts
- **Success Case:** `gov_holdout_exact_loop_0000` (see `replay_justified_pause.md`)
- **False Positive Case:** 0 observed (denominator=169)
- **False Negative Case:** `gov_holdout_structural_loop_0083`
- **Narrated Replays:** `replay_justified_pause.md`, `replay_productive_retry.md`
- **Evidence Files:** `graph_manifest.json`, `policy_config.json`, `frozen.json`, `task_manifest.jsonl`, `predictions.parquet`, `session_events.jsonl`, `benchmarks.json`, `benchmark_samples.jsonl`, `control_checks.json`, `metrics.csv`.
