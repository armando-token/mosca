# MB-GOVERNOR Warehouse Fleet Decision Report — `mb-warehouse-20261203T103830Z`

# Verdict — `mb-warehouse-20261203T103830Z` (`standard`)

- **software_verdict:** `fails` (`rule_5_baseline_recommended` — Baseline recomendado)
- **hardware_gate:** `Estado físico pendiente` (`hardware=untested`, `reason=no_uno_q_device_attached`)
- **extended_trigger:** `extended_skipped_decisive_standard` (`extended_skipped_decisive_standard: h2_est=-0.11475409815627667, h2_ci_low=-0.19409401322552056, sec_blk_est=-0.41831457255856397, sec_blk_ci_low=-0.5919955038872753, software_verdict=fails`)

## H1–H4 Hypothesis Status
| Hypothesis | Status | Point Estimate | 95% CI | Notes |
|---|---|---:|---|---|
| H1 (Trace Bank v2 M02/M03) | `fails` | `-0.4445` | `[-0.6055, -0.3008]` | M02=`fails`, M03=`fails`, M04_topo=`fails` |
| H2 (Warehouse High-Congestion Throughput vs `P1`) | `fails` | `-0.1148` | `[-0.1941, -0.0300]` | abs_diff=`-68.73` orders/hr |
| Guardrail Low/Med Throughput (`>= -0.03`) | `passes` | `-0.0140` | `[-0.0250, -0.0035]` | P3(low/med)=438.70, P1(low/med)=444.94 |
| Guardrail p95 Delivery Ratio (`<= 1.05`) | `inconclusive` | `1.0433` | `[1.0235, 1.0684]` | censored_frac(P3)=`0.7933` |
| Detection D3 (Common Replay P3) | `fails` | recall=`0.6619`, false_iv=`0.0868` | `NA` | fp/1k_ticks=`0.13`, delay_p50=`11.0`, delay_p95=`146.2` (min_rec=0.9, max_fp=0.05) |
| Secondary Blocked Ticks Reduction (`>= 0.20`) | `fails` | `-0.4183` | `[-0.5920, -0.2412]` | abs_diff=`152.78` ticks |
| H3 (Real Graph vs Rewired P4 Median, `>= 0.03`) | `inconclusive` | `-0.0596` | `[-0.1225, 0.0079]` | p4_all_valid=`True` |
| H4 (UNO Q Hardware Parity & Latency) | `untested` | `0.227 ms` (Mac) | `NA` | `hardware=untested` (`no_uno_q_device_attached`) |

## Detection (D3 — Common Replay)
| Arm | Policy | Episodes (pos/neg) | Recall | False Intervention Rate | FP / 1000 Robot-Ticks | Premature | Omissions | Delay p50 / p95 |
|---|---|---|---:|---:|---:|---:|---:|---|
| `P1` | `p1_conventional_recovery` | 659 (417/242) | 0.3621 | 0.6860 | 1.03 | 253 | 266 | 13.0 / 104.5 |
| `P2` | `cosine_window_8` | 659 (417/242) | 0.7386 | 0.0661 | 0.10 | 22 | 109 | 8.0 / 130.0 |
| `P3` | `mb_hysteresis_recovery` | 659 (417/242) | 0.6619 | 0.0868 | 0.13 | 57 | 141 | 11.0 / 146.2 |
| `P4:rewired_seed_0` | `mb_hysteresis_recovery_rewired_seed_0` | 659 (417/242) | 0.6739 | 0.0785 | 0.12 | 51 | 136 | 11.0 / 146.0 |
| `P4:rewired_seed_1` | `mb_hysteresis_recovery_rewired_seed_1` | 659 (417/242) | 0.6547 | 0.0744 | 0.11 | 58 | 144 | 11.0 / 147.0 |
| `P4:rewired_seed_2` | `mb_hysteresis_recovery_rewired_seed_2` | 659 (417/242) | 0.6307 | 0.0289 | 0.04 | 18 | 154 | 16.0 / 156.8 |
| `P4:rewired_seed_3` | `mb_hysteresis_recovery_rewired_seed_3` | 659 (417/242) | 0.6667 | 0.0744 | 0.11 | 53 | 139 | 10.5 / 144.3 |
| `P4:rewired_seed_4` | `mb_hysteresis_recovery_rewired_seed_4` | 659 (417/242) | 0.6259 | 0.0124 | 0.02 | 14 | 156 | 16.0 / 158.0 |
| `P4:rewired_seed_5` | `mb_hysteresis_recovery_rewired_seed_5` | 659 (417/242) | 0.6187 | 0.0124 | 0.02 | 9 | 159 | 18.0 / 160.1 |
| `P4:rewired_seed_6` | `mb_hysteresis_recovery_rewired_seed_6` | 659 (417/242) | 0.6595 | 0.0785 | 0.12 | 54 | 142 | 11.0 / 147.0 |
| `P4:rewired_seed_7` | `mb_hysteresis_recovery_rewired_seed_7` | 659 (417/242) | 0.6547 | 0.0661 | 0.10 | 48 | 144 | 11.0 / 146.4 |
| `P4:rewired_seed_8` | `mb_hysteresis_recovery_rewired_seed_8` | 659 (417/242) | 0.6643 | 0.0785 | 0.12 | 49 | 140 | 12.0 / 147.8 |
| `P4:rewired_seed_9` | `mb_hysteresis_recovery_rewired_seed_9` | 659 (417/242) | 0.6307 | 0.0207 | 0.03 | 18 | 154 | 16.0 / 157.7 |
| `P5:abl_no_apl` | `abl_no_apl` | 659 (417/242) | 0.5324 | 0.5992 | 0.90 | 187 | 195 | 5.0 / 11.0 |
| `P5:abl_no_habituation` | `abl_no_habituation` | 659 (417/242) | 0.0000 | 0.0000 | 0.00 | 0 | 417 | NA / NA |
| `P5:abl_no_progress` | `abl_no_progress` | 659 (417/242) | 0.0048 | 1.0000 | 1.50 | 415 | 415 | 4.0 / 6.7 |
| `P5:random_sparse` | `random_sparse` | 659 (417/242) | 0.7386 | 0.0537 | 0.08 | 21 | 109 | 9.0 / 133.9 |

## P0–P5 Arm Comparison (Holdout)
| Arm | Policy | Provenance | Worlds | Throughput/hr | Blocked Ticks | Completed / Emitted | Collisions |
|---|---|---|---:|---:|---:|---:|---:|
| `P0` | `p0_base_coordinator` | `synthetic_surrogate` | 36 | 460.00 | 535.78 | 1019/5109 | 0 |
| `P1` | `p1_conventional_recovery` | `synthetic_surrogate` | 36 | 509.09 | 365.22 | 1127/5109 | 0 |
| `P2` | `cosine_window_8` | `synthetic_surrogate` | 36 | 495.00 | 459.58 | 1096/5109 | 0 |
| `P3` | `mb_hysteresis_recovery` | `flywire_real` | 36 | 476.82 | 518.00 | 1056/5109 | 0 |
| `P4:rewired_seed_0` | `mb_hysteresis_recovery_rewired_seed_0` | `synthetic_surrogate` | 36 | 480.91 | 512.06 | 1065/5109 | 0 |
| `P4:rewired_seed_1` | `mb_hysteresis_recovery_rewired_seed_1` | `synthetic_surrogate` | 36 | 495.45 | 468.22 | 1097/5109 | 0 |
| `P4:rewired_seed_2` | `mb_hysteresis_recovery_rewired_seed_2` | `synthetic_surrogate` | 36 | 488.64 | 473.94 | 1082/5109 | 0 |
| `P4:rewired_seed_3` | `mb_hysteresis_recovery_rewired_seed_3` | `synthetic_surrogate` | 36 | 489.09 | 487.19 | 1083/5109 | 0 |
| `P4:rewired_seed_4` | `mb_hysteresis_recovery_rewired_seed_4` | `synthetic_surrogate` | 36 | 496.82 | 471.53 | 1100/5109 | 0 |
| `P4:rewired_seed_5` | `mb_hysteresis_recovery_rewired_seed_5` | `synthetic_surrogate` | 36 | 494.55 | 469.83 | 1095/5109 | 0 |
| `P4:rewired_seed_6` | `mb_hysteresis_recovery_rewired_seed_6` | `synthetic_surrogate` | 36 | 481.82 | 499.56 | 1067/5109 | 0 |
| `P4:rewired_seed_7` | `mb_hysteresis_recovery_rewired_seed_7` | `synthetic_surrogate` | 36 | 474.55 | 544.31 | 1051/5109 | 0 |
| `P4:rewired_seed_8` | `mb_hysteresis_recovery_rewired_seed_8` | `synthetic_surrogate` | 36 | 486.36 | 506.53 | 1077/5109 | 0 |
| `P4:rewired_seed_9` | `mb_hysteresis_recovery_rewired_seed_9` | `synthetic_surrogate` | 36 | 495.45 | 471.75 | 1097/5109 | 0 |
| `P5:abl_no_apl` | `abl_no_apl` | `flywire_real` | 36 | 491.82 | 459.36 | 1089/5109 | 0 |
| `P5:abl_no_habituation` | `abl_no_habituation` | `flywire_real` | 36 | 460.00 | 535.78 | 1019/5109 | 0 |
| `P5:abl_no_progress` | `abl_no_progress` | `flywire_real` | 36 | 456.82 | 635.03 | 1010/5109 | 0 |
| `P5:random_sparse` | `random_sparse` | `synthetic_surrogate` | 36 | 499.09 | 466.11 | 1105/5109 | 0 |

## Legacy Audit Context
- `legacy_run_id=macmini-std-20261203T081129Z`, `reproduction_parity_ok=True`, `premature_pauses_total=0`, `censored_omissions_total=612`.

## Final Decision
En simulación (standard), el veredicto de software es `fails` (Baseline recomendado) con `hardware_gate = Estado físico pendiente` (`hardware=untested`, `no_uno_q_device_attached`). Para H2 en alta congestión, `P3` frente a `P1` obtuvo efecto relativo `-0.1148` (IC95% `[-0.1941, -0.0300]`), ticks bloqueados `-0.4183` (IC95% `[-0.5920, -0.2412]`), y contraste de cableado H3 `-0.0596` (IC95% `[-0.1225, 0.0079]`). En Mac Mini, la latencia local p95 a 32 sesiones fue `0.227 ms` (meta `<= 5.0 ms`); la ejecución física en Arduino UNO Q permanece pendiente hasta conectar hardware.

## Traceability & R5 Artifacts
- `run_manifest.json`, `legacy_audit.json`, `frozen.json`, `scenarios.jsonl`, `per_world.csv`, `episodes.parquet`, `interventions.jsonl`, `controls.json`, `benchmarks.json`, `verdict.md`, `replays/`, `reproducer.md`.
