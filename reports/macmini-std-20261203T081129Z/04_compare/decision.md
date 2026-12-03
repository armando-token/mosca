# Decisión Comparativa Mosca_Loca (`macmini-std-20261203T081129Z`, perfil `standard`)

- **Veredicto final:** `ninguno califica`
- **Síntesis de evidencia:** Ningún prototipo supera simultáneamente las tres puertas exigidas; el mejor candidato para continuar es MB-GOVERNOR (bloqueado por: degree_rewired_control_ties_real_graph (mechanism_only_without_wiring_superiority), operational_quality_or_baseline_gate_failed (M02=True (rec=0.9842931937172775, fpr=0.0, retry=1.0), M03=fails (wasted_red=-0.5487642144349036, delta_ba=-0.002617801047120505))).
- **Entorno:** Evaluación exclusivamente por software en Mac Mini (`output=virtual_led`; transferencia física a placa pendiente y potencia eléctrica `unmeasured`).

## 1. Ficha Comparativa Final (Megaplan §8.3)

| Proyecto | Grafo y función demostrada | Baseline fuerte y delta | Control real vs recableado | Demo repetida | Medición Mac y dependencias | Dictamen |
|---|---|---|---|---|---|---|
| CONNECTOME-FACTORY | visual_fafb_retino (mixed, n=879, e=19985): looming C99 LIF | logreg_flow: BA=0.6244 vs 1.0000 (Δ=-0.3756, rec=0.2556, FPR=0.0067) | ΔBA=0.0578 IC95=[-0.0009, 0.1091] (rewired_med=0.5667, F03=inconclusive) | 5/5 | c99_fps=10293.7, e2e_fps=535.2, p95=56.798ms, RSS=2445.3MiB, t=178.4s; deps=flywire+c99 | `no califica` |
| DROSOPHILA-WAKE | mb_wake (flywire_real, n=2000, e=29232): MB novelty gate + REFLEX fast-lane | cosine_memory: cov=0.5703 vs 0.8875, call_red=34.2% (148/225) | Δcov=0.0159 IC95=[-0.0516, 0.0774] (rewired_cov=0.5502, abl_eff=0.5703) | 5/5 | reflex_p95_alone=11.441ms, load=11.523ms (ratio=1.007x), RSS=236.8MiB, vlm=untested, t=60.2s | `no califica` |
| MB-GOVERNOR | mb_governor_v1 (flywire_real, n=2000, e=23657): MBPolicy loop watchdog | cosine_window_8: rec=0.9843, FPR=0.0000, BA=0.9921 vs 0.9948, wasted_red=-54.9% | Δcorr=-0.0062 IC95=[-0.0187, 0.0000] (rewired_BA=0.9974, abl_drop=0.4921) | 5/5 | in_proc_p95=0.134ms, ipc_p95=0.197ms, RSS=325.9MiB, t=24.5s | `no califica` |

## 2. Puerta de Recomendación de 3 Partes (Megaplan §8.2.2)

| Proyecto | Puerta 1: Demo Mac repetida | Puerta 2a: Aristas FlyWire reales | Puerta 2b: Sensibilidad recableado vs ablación | Puerta 3: Calidad vs baseline | Nivel de puerta |
|---|---|---|---|---|---|
| CONNECTOME-FACTORY | `True` | `True` (`mixed`) | rewiring=`False`, ablation=`True` | `False` | `fail` |
| DROSOPHILA-WAKE | `True` | `True` (`flywire_real`) | rewiring=`False`, ablation=`True` | `False` | `fail` |
| MB-GOVERNOR | `True` | `True` (`flywire_real`) | rewiring=`False`, ablation=`True` | `False` | `fail` |

## 3. Rúbrica 0–4 con Preservación de `NA` (sin imputación de punto medio)

| Proyecto | Calidad (0.30) | Cableado (0.25) | Estabilidad (0.20) | Reconstrucción 5h (0.15) | Coste Mac (0.10) | Rango `[min, max]` | Rank |
|---|---:|---:|---:|---:|---:|---|---:|
| MB-GOVERNOR | 2.0 | 2.0 | 4.0 | 4.0 | 4.0 | `[2.9000, 2.9000]` | 1 |
| DROSOPHILA-WAKE | 0.0 | 2.0 | 4.0 | 4.0 | 4.0 | `[2.3000, 2.3000]` | 2 |
| CONNECTOME-FACTORY | 0.0 | 2.0 | 4.0 | 4.0 | 3.0 | `[2.2000, 2.2000]` | 3 |

## 4. Análisis de Sensibilidad de Pesos (±5 puntos en Calidad / Cableado / Estabilidad)

- **Ranking base:** `MB-GOVERNOR > DROSOPHILA-WAKE > CONNECTOME-FACTORY`
- **¿Cambia el ganador (top-1) al mover ±0.05?** `False` (`any_order_changed=False`)

| Escenario (±0.05) | Ranking resultante | Top-1 | ¿Cambia Top-1? |
|---|---|---|---|
| `+0.05 quality / -0.05 wiring` | MB-GOVERNOR > DROSOPHILA-WAKE > CONNECTOME-FACTORY | `MB-GOVERNOR` | `False` |
| `+0.05 quality / -0.05 stability` | MB-GOVERNOR > DROSOPHILA-WAKE > CONNECTOME-FACTORY | `MB-GOVERNOR` | `False` |
| `+0.05 wiring / -0.05 quality` | MB-GOVERNOR > DROSOPHILA-WAKE > CONNECTOME-FACTORY | `MB-GOVERNOR` | `False` |
| `+0.05 wiring / -0.05 stability` | MB-GOVERNOR > DROSOPHILA-WAKE > CONNECTOME-FACTORY | `MB-GOVERNOR` | `False` |
| `+0.05 stability / -0.05 quality` | MB-GOVERNOR > DROSOPHILA-WAKE > CONNECTOME-FACTORY | `MB-GOVERNOR` | `False` |
| `+0.05 stability / -0.05 wiring` | MB-GOVERNOR > DROSOPHILA-WAKE > CONNECTOME-FACTORY | `MB-GOVERNOR` | `False` |

## 5. Independencia Factory → WAKE

- Factory reflex did not pass/complete cleanly AND WAKE novelty gate did not pass independently (w01_passed=False, w04_passed=True).
- `factory_execution_status=complete`, `factory_technical_verdict=inconclusive`, `wake_reflex_fallback_used=False`, `wake_novelty_gate_passed_independently=False`, `wake_reflex_lane_isolated=True`.

## 6. Candidato de Continuación, Bloqueos y Prueba Decisiva

- **Mejor candidato para continuar:** `MB-GOVERNOR`
- **Qué le impide calificar:** `['degree_rewired_control_ties_real_graph (mechanism_only_without_wiring_superiority)', 'operational_quality_or_baseline_gate_failed (M02=True (rec=0.9842931937172775, fpr=0.0, retry=1.0), M03=fails (wasted_red=-0.5487642144349036, delta_ba=-0.002617801047120505))']`
- **Prueba concreta capaz de cambiar el dictamen:** Benchmark `MBPolicy` vs `cycle_detector_k` and `cosine_window_20` on long-horizon (`period > 8`) noisy-delta holdout traces (`>=360` traces) and `local_ipc` 32-session load to test whether M03 achieves >=20% wasted-step reduction or strict p95 latency advantage with `M04` rewiring separation.

## 7. Riesgos de Reconstrucción (ventana de 5 horas) y Brecha de Hardware

- **Ventana del evento:** `5 h` (`18000 s`) vs duración medida total de tubería: `263.078 s` (`rebuild_feasible_within_5h=True`).
- **Transferencia a placa física:** `pending (software-only Mac Mini evaluation; output=virtual_led is software-logged)`.
- **Potencia física:** `unmeasured`.
- **Generalización entre especímenes:** `pending (unilateral FlyWire v783 only)`.

## 8. Casos Representativos y Replays por Proyecto (Éxito, FP, FN)

### CONNECTOME-FACTORY
- **Caso exitoso:** factory_level_b_holdout_0001_camera_pan_looming [family=camera_pan_looming, y=1, pred=1, out_spikes=1, max_win=1, first_alert_step=78] (replay verified=True)
- **Falso positivo (FP):** factory_level_b_holdout_0175_sensor_noise_block [family=sensor_noise_block, y=0, pred=1, out_spikes=1, max_win=1, first_alert_step=270]
- **Falso negativo (FN):** factory_level_b_holdout_0000_looming [family=looming, y=1, pred=0, out_spikes=0, max_win=0, first_alert_step=-1] (replay verified=True)

### DROSOPHILA-WAKE
- **Caso exitoso:** {"case_id": "wake_holdout_s000:truth_ep003", "session_id": "wake_holdout_s000", "family": "similar_new", "frame_seq": 19, "novelty_score": 0.5429}
- **Falso positivo (FP):** {"case_id": "wake_holdout_s004:fp_seq39", "session_id": "wake_holdout_s004", "family": "background_change", "frame_seq": 39, "novelty_score": 0.4584}
- **Falso negativo (FN):** {"case_id": "wake_holdout_s000:truth_ep001", "session_id": "wake_holdout_s000", "family": "first_seen", "start_seq": 1, "end_seq": 4}

### MB-GOVERNOR
- **Caso exitoso:** `gov_holdout_exact_loop_0000` (see `replay_justified_pause.md`)
- **Falso positivo (FP):** 0 observed (denominator=169)
- **Falso negativo (FN):** gov_holdout_structural_loop_0083
- **Replays narrados:** `../03_governor/replay_justified_pause.md`, `../03_governor/replay_productive_retry.md`
