# Stage 01 — CONNECTOME-FACTORY Summary (`macmini-std-20261203T081129Z`, profile `standard`)

- **Execution Status:** `complete`
- **Technical Verdict:** `inconclusive`
- **Primary Subgraph:** `visual_fafb_retino` (`provenance=mixed`, `nodes=879`, `edges=19985`)
- **Selected Recipe:** `k1_s1.00` (`k_readout=1`, `weight_scale=1.000000`, `q_shift=10`)
- **Pending Reasons:** `[]`

## Suite Verdicts (`F01`-`F06`)
| Suite | Verdict | Key Evidence |
|---|---|---|
| F01 | `passes` | `has_flywire=True`, `paths_to_output=137`, `shiu_glu=retino: changed=1698 Glu edges, BA 0.6244->0.6189, recall 0.2556->0.2444, FPR 0.0067->0.0067, conclusions_changed=True; core: changed=0 Glu edges, BA 0.4867->0.4867, conclusions_changed=False` |
| F02 | `fails` | Level B holdout `BA=0.6244`, `recall=0.2556`, `FPR=0.0067` |
| F03 | `inconclusive` | `delta_BA_vs_rewired=0.0578`, 95% CI `[-0.0009, 0.1091]` |
| F04 | `fails` | `best_baseline=logreg_flow` (`BA=1.0000`), McNemar `p=0.0000` |
| F05 | `passes` | C99 exact parity=`1.0000`, float/fixed=`0.9708`, overflow=`0` |
| F06 | `passes` | Replays `5/5`, `c99_fps=10293.6550`, `e2e_fps=535.2470`, `RSS=2445.2970 MiB` |

## Megaplan §7.3 Questions

### 1. What was implemented (`Qué implementó`)
Implemented full Stage `01_factory` evaluation (`src/mosca/factory/eval.py`): unilateral FlyWire subgraph extraction (`visual_fafb_core`, `visual_fafb_retino`) + `visual_fixture` fallback, `shiu_glu_inhibitory` sensitivity audit, streaming Level B `8x8x4` Farneback flow adapter with `calibration`-only `FlowQuantileNormalizer`, 12-recipe LIF grid (`recipes.py`) with equal budget across `rewired_by_layer` controls, pre-holdout `frozen.json`, strict C99 `-O3` & ASan/UBSan builds + double-rebuild equivalence, `F01`-`F06` evaluation with group paired bootstrap & exact McNemar + Holm-Bonferroni, deterministic replays, Mac Mini benchmark, and `shared_reflex.json`.

### 2. What was run (`Qué se corrió`)
- **Level A (analytical flow):** `dev=120`, `calibration=180`, `holdout=360`
- **Level B (96x96 streaming clips):** `calibration=120`, `holdout=240`, `stress=120` (`T=30`)
- **Controls:** `rewired_by_layer` (`10` seeds), `weights_shuffled`, `inhibition_ablation`, `spatial_shuffle` (on `retino` & `core`), `divergence_threshold`, `logreg_flow`.
- **Replays & Benchmark:** `5` deterministic functional replays; `3` balanced benchmark rounds (`200` ops/round after `20` warm-up ops).

### 3. What happened (`Qué pasó`)
- Primary `visual_fafb_retino` (`mixed`) achieved Level B holdout `BA=0.6244`, `recall=0.2556`, `FPR=0.0067`, `AUPRC=0.5241`, `AUROC=0.6244`.
- Structural rewiring delta on Level B holdout: `delta_BA=0.0578` (95% group bootstrap CI `[-0.0009, 0.1091]`).
- C99 parity: `1.0000` exact match with Python fixed-point (`float_vs_fixed=0.9708`).

### 4. Difference vs each baseline (`Diferencia frente a cada baseline`)
- Best conventional baseline (`logreg_flow`): `BA=1.0000`, delta=`-0.3756` (95% CI `[-0.4177, -0.3364]`), exact McNemar `p=0.0000`.
- `divergence_threshold`: `BA=0.9156`; `logreg_flow`: `BA=1.0000`.
- `rewired_by_layer` median: `BA=0.5667`.
- `weights_shuffled`: `BA=0.5967`; `inhibition_ablation`: `BA=0.5233`; `spatial_shuffle`: `BA=0.5078`.

### 5. Main failures (`Fallos principales`)
- Clutter/occlusion and camera-pan looming clips account for missed detections or distractor spikes; `pending_reasons=[]`.
- Physical hardware board transfer and physical power measurement remain unmeasured (`output=virtual_led` software-logged only).

### 6. Real FlyWire edges used? (`Uso de aristas reales`)
- `has_flywire_data=True`, primary graph `visual_fafb_retino` (`provenance=mixed`, `synthetic_parts=['retinotopic_grid_projection']`).
- `visual_fafb_core` (`provenance=flywire_real`, `0` synthetic parts) and `visual_fixture` (`provenance=synthetic_surrogate`) were evaluated separately without provenance mixing.

### 7. Evidence paths (`Evidencia donde se verifica`)
- `stage.json`, `graph_manifest.json`, `recipes.jsonl`, `frozen.json`, `predictions.parquet`, `events.jsonl`, `control_checks.json`, `parity.json`, `benchmark.json`, `metrics.csv`, `shared_reflex.json`.

## Case Examples & Replays
- **Success case:** `factory_level_b_holdout_0001_camera_pan_looming [family=camera_pan_looming, y=1, pred=1, out_spikes=1, max_win=1, first_alert_step=78] (replay verified=True)`
- **False Positive case:** `factory_level_b_holdout_0175_sensor_noise_block [family=sensor_noise_block, y=0, pred=1, out_spikes=1, max_win=1, first_alert_step=270]`
- **False Negative case:** `factory_level_b_holdout_0000_looming [family=looming, y=1, pred=0, out_spikes=0, max_win=0, first_alert_step=-1] (replay verified=True)`

### Functional Replays (`5/5`)
- `factory_level_b_holdout_0000_looming` (`looming`, label=1): real=0, rewired=1, baseline=1, identical_repeat=True
- `factory_level_b_holdout_0003_receding` (`receding`, label=0): real=0, rewired=0, baseline=0, identical_repeat=True
- `factory_level_b_holdout_0001_camera_pan_looming` (`camera_pan_looming`, label=1): real=1, rewired=1, baseline=1, identical_repeat=True
- `factory_level_b_holdout_0004_translating_distractor` (`translating_distractor`, label=0): real=0, rewired=0, baseline=0, identical_repeat=True
- `factory_level_b_holdout_0002_clutter_occluded_looming` (`clutter_occluded_looming`, label=1): real=0, rewired=0, baseline=1, identical_repeat=True
