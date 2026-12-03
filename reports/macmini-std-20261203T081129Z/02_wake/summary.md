# 02_wake Summary (`DROSOPHILA-WAKE`)

- **Run ID:** `macmini-std-20261203T081129Z` · **Profile:** `standard` · **Execution:** `complete` · **Verdict:** `fails`
- **MB Subgraph:** `mb_wake` (`flywire_real`, hemisphere=`right`, nodes=`2000`, edges=`29232`)
- **Reflex Dependency:** `loaded_shared_reflex_graph_v1` (`provenance=mixed`, `fallback_used=False`, `c99_verified=True`)

## §7.3 Required Report Answers

1. **What was implemented:**
   - Leak-free visual-to-PN encoder (`4x4` grayscale histogram, `2x2x8` Sobel orientation, `4x4` coarse mean/std -> `D=128` -> deterministic orthogonal projection to `344` PNs; `projection_seeds=[101, 202]`).
   - Mushroom Body novelty & habituation gate (`MBNoveltyPolicy`: `PN -> KC` expansion, `8%` APL sparse inhibition, per-session synaptic familiarity `h_j in [0.1, 1.0]`, `gamma=0.5`, `rho=0.01` onto MBONs `['MBON09', 'MBON17', 'MBON17-like']`).
   - Dual-lane `WakeScheduler` (`capacity=3`, `ttl_s=2.0`, `cooldown_s=1.5`, hysteresis `[0.26, 0.43]`, frame-hash dedup, expired late-response rejection, and isolated `REFLEX_ALERT` fast lane).
   - Backends (`stub_virtual`, real-subprocess `stub_wallclock` with `SIGTERM->SIGKILL`, guarded `local_vlm` = `untested`) and CX orientation benchmark (`W06`, `flywire_cx` vs `constructed_ring`).
2. **What was run:**
   - Sessions: `cal=18`, `holdout=36` (`249` novel episodes across all 8 families), `stress=12`. Split audit passed: `True`.
   - Controls: `cosine_memory` (FIFO `size=32`), `periodic`, `random_sparse`, `rewired_by_degree` (`10` seeds), `no_habituation`, `no_apl`, `always_on`.
   - `W03` interleaved dual-mode (`3` balanced rounds, `200` ops/round after `20` warm-up ops), `W04` fault injection, `W06` CX (`36` trajectories), `5` determinism replays (`identical=True`).
3. **What happened (Key Metrics):**
   - `W01` (`mb_flywire` holdout): `useful_coverage=0.5703`, `false_wakes_per_session=0.167`, `requests=148`.
   - `W01` vs `cosine_memory`: `cosine_coverage=0.8875`, `cosine_requests=225`, `call_reduction=34.22%`, `coverage_delta=-0.31679894179894186` (95% CI `[-0.3862599206349206, -0.25595238095238093]`).
   - `W02` vs `rewired_by_degree`: `rewired_median_cov=0.5542328042328043`, `delta_cov=0.015873015873015817` (CI `[-0.051636904761904766, 0.07738095238095238]`), `delta_calls=-0.027777777777778567`.
   - `W03` Reflex under load: `lost_alerts=0`, `p95_alone_ms=11.440758299999999`, `p95_under_load_ms=11.5228375`, `p95_ratio=1.0072`, `passed=True`.
   - `W04` Fault injection: `passed=True` (`counts={'requested': 3, 'started': 2, 'timeout': 1, 'succeeded': 0, 'dropped': 4, 'deduped': 1, 'alert_emitted': 0, 'active_sessions': 0, 'queue_depth': 0}`).
   - `W05` Local VLM: `untested` (`local_vlm_not_enabled_default_stub`).
   - `W06` CX Compass: `constructed_ring MAE=7.3713°`, `reloc=0.0456s`, `connectomic_claims_valid=False`.
   - Projection Seed Sensitivity:
   - `seed=101`: `mb_cov=0.5703` (`reqs=148`), `cos_cov=0.8875` (`reqs=225`)
   - `seed=202`: `mb_cov=0.6305` (`reqs=163`), `cos_cov=0.8875` (`reqs=225`)
4. **Difference vs each baseline:** See `wake_metrics.csv` for holdout & stress comparisons across all 8 policies.
5. **Main failure modes:** `['w05_local_vlm_untested_default_stub', 'w06_cx_approximate_wedge_mapping']`.
6. **Real FlyWire edges usage:** MB subgraph `provenance=flywire_real` (`kc_cholinergic_edges_resolved=16557`, `apl_inh_edges_resolved=0`); CX wedge mapping is `Wedge mapping is approximate/synthetic; connectomic claims for W06 are explicitly unmarked.`.
7. **Evidence artifacts:** `graph_manifest.json`, `dependency_reflex.json`, `session_manifest.jsonl`, `frozen.json`, `events.jsonl`, `wake_metrics.csv`, `backend_latency.json`, `w03_samples.jsonl`, `compass_metrics.json`.

## Case Examples (Holdout `mb_flywire`)
- **Success (TP):** `{"case_id": "wake_holdout_s000:truth_ep003", "session_id": "wake_holdout_s000", "family": "similar_new", "frame_seq": 19, "novelty_score": 0.5429}`
- **False Positive (FP):** `{"case_id": "wake_holdout_s004:fp_seq39", "session_id": "wake_holdout_s004", "family": "background_change", "frame_seq": 39, "novelty_score": 0.4584}`
- **False Negative (FN):** `{"case_id": "wake_holdout_s000:truth_ep001", "session_id": "wake_holdout_s000", "family": "first_seen", "start_seq": 1, "end_seq": 4}`
