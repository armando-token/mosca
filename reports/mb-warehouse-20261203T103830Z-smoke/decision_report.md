# MB-GOVERNOR Warehouse Fleet Decision Report — `mb-warehouse-20261203T103830Z-smoke`

# Verdict — `mb-warehouse-20261203T103830Z-smoke` (`smoke`)

- **software_verdict:** `passes` (`rule_3_useful_supervisor_topology_inconclusive` — Supervisor útil, efecto del cableado inconcluso o refutado)
- **hardware_gate:** `Estado físico pendiente` (`hardware=untested`, `reason=no_uno_q_device_attached`)
- **extended_trigger:** `extended_skipped_decisive_standard` (`extended_skipped_decisive_standard: h2_est=0.1428571430555555, h2_ci_low=0.1428571430555555, sec_blk_est=0.13492063492063489, sec_blk_ci_low=0.13492063492063489, software_verdict=passes`)

## H1–H4 Hypothesis Status
| Hypothesis | Status | Point Estimate | 95% CI | Notes |
|---|---|---:|---|---|
| H1 (Trace Bank v2 M02/M03) | `inconclusive` | `NA` | `[NA, NA]` | M02=`NA`, M03=`NA`, M04_topo=`NA` |
| H2 (Warehouse High-Congestion Throughput vs `P1`) | `passes` | `0.1429` | `[0.1429, 0.1429]` | abs_diff=`51.43` orders/hr |
| Guardrail Low/Med Throughput (`>= -0.03`) | `passes` | `0.0000` | `[0.0000, 0.0000]` | P3(low/med)=360.00, P1(low/med)=360.00 |
| Guardrail p95 Delivery Ratio (`<= 1.05`) | `passes` | `1.0085` | `[1.0085, 1.0085]` | censored_frac(P3)=`0.5195` |
| Detection D3 (Common Replay P3) | `fails` | recall=`0.0000`, false_iv=`0.0435` | `NA` | fp/1k_ticks=`0.45`, delay_p50=`NA`, delay_p95=`NA` (min_rec=0.9, max_fp=0.05) |
| Secondary Blocked Ticks Reduction (`>= 0.20`) | `fails` | `0.1349` | `[0.1349, 0.1349]` | abs_diff=`-3.40` ticks |
| H3 (Real Graph vs Rewired P4 Median, `>= 0.03`) | `inconclusive` | `0.0000` | `[0.0000, 0.0000]` | p4_all_valid=`True` |
| H4 (UNO Q Hardware Parity & Latency) | `untested` | `0.224 ms` (Mac) | `NA` | `hardware=untested` (`no_uno_q_device_attached`) |

## Detection (D3 — Common Replay)
| Arm | Policy | Episodes (pos/neg) | Recall | False Intervention Rate | FP / 1000 Robot-Ticks | Premature | Omissions | Delay p50 / p95 |
|---|---|---|---:|---:|---:|---:|---:|---|
| `P1` | `p1_conventional_recovery` | 28 (5/23) | 0.8000 | 0.5217 | 5.36 | 0 | 1 | 2.5 / 8.1 |
| `P2` | `cosine_window_20` | 28 (5/23) | 0.4000 | 0.0435 | 0.45 | 0 | 3 | 6.5 / 7.0 |
| `P3` | `mb_net_progress` | 28 (5/23) | 0.0000 | 0.0435 | 0.45 | 0 | 5 | NA / NA |
| `P4:rewired_seed_0` | `mb_net_progress_rewired_seed_0` | 28 (5/23) | 0.0000 | 0.0435 | 0.45 | 0 | 5 | NA / NA |
| `P4:rewired_seed_1` | `mb_net_progress_rewired_seed_1` | 28 (5/23) | 0.0000 | 0.0000 | 0.00 | 0 | 5 | NA / NA |
| `P4:rewired_seed_2` | `mb_net_progress_rewired_seed_2` | 28 (5/23) | 0.0000 | 0.0000 | 0.00 | 0 | 5 | NA / NA |
| `P4:rewired_seed_3` | `mb_net_progress_rewired_seed_3` | 28 (5/23) | 0.0000 | 0.0000 | 0.00 | 0 | 5 | NA / NA |
| `P4:rewired_seed_4` | `mb_net_progress_rewired_seed_4` | 28 (5/23) | 0.0000 | 0.0000 | 0.00 | 0 | 5 | NA / NA |
| `P5:abl_no_apl` | `abl_no_apl` | 28 (5/23) | 0.6000 | 0.1304 | 1.34 | 0 | 2 | 7.0 / 7.9 |
| `P5:abl_no_habituation` | `abl_no_habituation` | 28 (5/23) | 0.0000 | 0.0000 | 0.00 | 0 | 5 | NA / NA |
| `P5:abl_no_progress` | `abl_no_progress` | 28 (5/23) | 0.0000 | 1.0000 | 10.27 | 5 | 5 | NA / NA |
| `P5:random_sparse` | `random_sparse` | 28 (5/23) | 0.0000 | 0.0000 | 0.00 | 0 | 5 | NA / NA |

## P0–P5 Arm Comparison (Holdout)
| Arm | Policy | Provenance | Worlds | Throughput/hr | Blocked Ticks | Completed / Emitted | Collisions |
|---|---|---|---:|---:|---:|---:|---:|
| `P0` | `p0_base_coordinator` | `synthetic_surrogate` | 5 | 380.57 | 21.80 | 37/77 | 0 |
| `P1` | `p1_conventional_recovery` | `synthetic_surrogate` | 5 | 360.00 | 25.20 | 35/77 | 0 |
| `P2` | `cosine_window_20` | `synthetic_surrogate` | 5 | 380.57 | 22.20 | 37/77 | 0 |
| `P3` | `mb_net_progress` | `flywire_real` | 5 | 380.57 | 21.80 | 37/77 | 0 |
| `P4:rewired_seed_0` | `mb_net_progress_rewired_seed_0` | `synthetic_surrogate` | 5 | 380.57 | 21.80 | 37/77 | 0 |
| `P4:rewired_seed_1` | `mb_net_progress_rewired_seed_1` | `synthetic_surrogate` | 5 | 380.57 | 21.80 | 37/77 | 0 |
| `P4:rewired_seed_2` | `mb_net_progress_rewired_seed_2` | `synthetic_surrogate` | 5 | 380.57 | 21.80 | 37/77 | 0 |
| `P4:rewired_seed_3` | `mb_net_progress_rewired_seed_3` | `synthetic_surrogate` | 5 | 380.57 | 21.80 | 37/77 | 0 |
| `P4:rewired_seed_4` | `mb_net_progress_rewired_seed_4` | `synthetic_surrogate` | 5 | 380.57 | 21.80 | 37/77 | 0 |
| `P5:abl_no_apl` | `abl_no_apl` | `flywire_real` | 5 | 390.86 | 21.40 | 38/77 | 0 |
| `P5:abl_no_habituation` | `abl_no_habituation` | `flywire_real` | 5 | 380.57 | 21.80 | 37/77 | 0 |
| `P5:abl_no_progress` | `abl_no_progress` | `flywire_real` | 5 | 318.86 | 70.00 | 31/77 | 0 |
| `P5:random_sparse` | `random_sparse` | `synthetic_surrogate` | 5 | 380.57 | 21.80 | 37/77 | 0 |

## Legacy Audit Context
- `legacy_audit`: `NA` (not executed for this run_id).

## Final Decision
En simulación (smoke), el veredicto de software es `passes` (Supervisor útil, efecto del cableado inconcluso o refutado) con `hardware_gate = Estado físico pendiente` (`hardware=untested`, `no_uno_q_device_attached`). Para H2 en alta congestión, `P3` frente a `P1` obtuvo efecto relativo `0.1429` (IC95% `[0.1429, 0.1429]`), ticks bloqueados `0.1349` (IC95% `[0.1349, 0.1349]`), y contraste de cableado H3 `0.0000` (IC95% `[0.0000, 0.0000]`). En Mac Mini, la latencia local p95 a 32 sesiones fue `0.224 ms` (meta `<= 5.0 ms`); la ejecución física en Arduino UNO Q permanece pendiente hasta conectar hardware.

## Traceability & R5 Artifacts
- `run_manifest.json`, `legacy_audit.json`, `frozen.json`, `scenarios.jsonl`, `per_world.csv`, `episodes.parquet`, `interventions.jsonl`, `controls.json`, `benchmarks.json`, `verdict.md`, `replays/`, `reproducer.md`.
