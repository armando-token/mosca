<div align="center">

<img src="docs/assets/mosca_hero.png" alt="MOSCA — Drosophila Connectome-Grounded Benchmarks" width="100%" />

<br />

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](pyproject.toml)
[![C99 Kernel](https://img.shields.io/badge/Kernel-C99%20(%E2%80%91O3%20%7C%20ASan%2BUBSan)-5319E7?style=for-the-badge&logo=c&logoColor=white)](native/lif_kernel.c)
[![Tests](https://img.shields.io/badge/Tests-172%2F172%20Passing-0E8A16?style=for-the-badge&logo=pytest&logoColor=white)](tests/)
[![FlyWire v783](https://img.shields.io/badge/FlyWire%20v783-138.6k%20Neurons%20%7C%2015.1M%20Edges-0D6B5E?style=for-the-badge)](data/raw/inputs.lock.json)
[![Apple Silicon](https://img.shields.io/badge/Platform-Apple%20Silicon%20(arm64)-111827?style=for-the-badge&logo=apple&logoColor=white)](reports/mb-warehouse-20261203T103830Z/reproducer.md)
[![Verification](https://img.shields.io/badge/Audit-Gate%201%20%26%20Gate%202%20PASS-14B8A6?style=for-the-badge)](reports/mb-warehouse-20261203T103830Z/verdict.md)
[![Hardware](https://img.shields.io/badge/Arduino%20UNO%20Q-Pending%20Hardware-D96B27?style=for-the-badge)](demo/README.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B?style=for-the-badge)](LICENSE)

<p>
  <a href="#overview">Overview</a> •
  <a href="#system-architecture">Architecture</a> •
  <a href="#verification--test-suite">Verification & Tests</a> •
  <a href="#empirical-findings">Empirical Findings</a> •
  <a href="#interactive-offline-2d-demo">Interactive Demo</a> •
  <a href="#quickstart--reproducibility">Quickstart</a> •
  <a href="#citations--licenses">Citations</a>
</p>

</div>

---

## Overview

**MOSCA (`Mosca_Loca`)** is a deterministic, reproducible engineering and scientific evaluation harness that tests whether **real *Drosophila melanogaster* connectome circuits** (pinned **FlyWire v783**) deliver measurable advantages over strong conventional baselines in edge robotics and multi-agent control on **Apple Silicon (Mac Mini, `arm64`, 8 GiB RAM)**.

The repository spans two audited research phases:

1. **Phase 1 — Three Connectomic Prototypes ([`legacy` tag `3db2184`](https://github.com/armando-token/mosca/tree/legacy)):**
   - **`CONNECTOME-FACTORY` (`01_factory`):** Retinotopic visual looming subgraph (`LPLC2`, `LC4`, `DNp01`, `T4/T5`, `LPi`), `Q10`/`Q9` fixed-point Leaky Integrate-and-Fire (LIF) simulation, and a strict zero-warning **C99 `graph_v1` kernel**.
   - **`DROSOPHILA-WAKE` (`02_wake`):** Dual-lane visual reflex fast lane (`REFLEX_ALERT`) paired with a Mushroom Body (`PN → KC/APL → MBON`) novelty gate (`VLM_QUEUE`) and Central Complex (`EPG/PEN/Delta7`) orientation benchmark.
   - **`MB-GOVERNOR` (`03_governor`):** Mushroom Body session loop watchdog (`CONTINUE`, `PAUSE_LOOP`, `REVIEW_NOVELTY`) benchmarked against state counters, cycle detectors, and cosine baselines.
   - **`04_compare`:** Three-part qualification gate, `0–4` rubric with explicit `NA` bounds (no midpoint imputation), and `±0.05` weight-sensitivity analysis.

2. **Phase 2 — `MB-GOVERNOR` Warehouse Fleet Evaluation ([PR #1](https://github.com/armando-token/mosca/pull/1) → `main`):**
   - **Temporal Trace Bank v2 & Legacy Audit:** Stratified 6-family temporal episode bank (`120` cal / `360` holdout / `80` stress), leak-free temporal adjudication (`adjudicate_temporal_episode`), strong comparators (`cycle_detector_k24`, `cosine_window_48`, `stall_timer_hysteresis`), and `10` degree-/direction-/sign-preserving rewired controls.
   - **Multi-Robot Warehouse Fleet Simulator (`src/mosca/warehouse/`):** Closed-loop **Space-Time A\*** fleet planner + `MovementArbiter` (`0` committed collisions), `WarehouseObservation v1` (`target@e<epoch>`), `P0–P5` control arms, and `2,000`-sample group-paired bootstrap CIs.
   - **Decoupled Offline 2D Replay Viewer (`demo/`):** Deterministic split-screen HTML/console player reading only `warehouse_replay_frame_v1` JSONL logs with zero simulator imports.

> **Scientific Rigor Guarantee:** Every claim is gated behind degree-/layer-preserving rewired controls, mechanistic ablations (`no_apl`, `no_habituation`, `no_progress`), strict provenance separation (`flywire_real`, `mixed`, `synthetic_surrogate`), 95% group-paired bootstrap confidence intervals, and honest falsification verdicts.

---

## System Architecture

### 1. End-to-End Platform Pipeline

```mermaid
flowchart LR
    FW["FlyWire v783 Pinned Sources<br/>(Connectivity_783, Completeness_783, Annotations)"] --> DP["Data Pipeline<br/>fetch · inspect · normalize · extract"]
    DP --> PARQ["Derived Parquet<br/>(138,639 neurons · 15,091,983 edges)"]
    PARQ --> CSR["CSR Subgraphs & Controls<br/>(5 subgraphs · degree/layer rewiring)"]

    CSR --> P1["Phase 1: 3-Prototype Harness<br/>01_factory (C99) · 02_wake · 03_governor · 04_compare"]
    CSR --> P2A["Phase 2A: Temporal Trace Bank v2<br/>adjudicate_temporal_episode · legacy_audit"]
    CSR --> P2B["Phase 2B: Warehouse Fleet Sim<br/>Space-Time A* · MovementArbiter · P0-P5"]

    P2B --> R5["R5 Artifacts & Decision Report<br/>per_world.csv · controls.json · verdict.md"]
    R5 --> DEMO["Decoupled Offline 2D Viewer<br/>demo_viewer.py -> demo/index.html"]
```

### 2. Phase 1 — Connectomic Circuits & Shared Reflex

```mermaid
flowchart TB
    CAM["Streaming 96x96 Frames<br/>8x8x4 Farneback Flow Adapter"] --> FAC["CONNECTOME-FACTORY<br/>visual_fafb_retino (879 nodes, 19,985 edges)<br/>LPLC2 / LC4 -> DNp01 (C99 Q10/Q9 LIF)"]
    FAC -->|"shared_reflex.json"| WAKE["DROSOPHILA-WAKE<br/>Isolated REFLEX_ALERT Fast Lane"]
    CAM --> ENC["Visual-to-PN Encoder<br/>D=128 -> 344 PNs"]
    ENC --> MBW["mb_wake (2,000 nodes, 29,232 edges)<br/>PN -> KC / 8% APL -> MBON Novelty Gate"]
    MBW --> SCHED["WakeScheduler<br/>(cap=3, TTL=2.0s, hysteresis [0.26, 0.43])"]
    SCHED --> VLM["VLM_QUEUE<br/>stub_virtual / stub_wallclock"]
    WAKE -.->|"parallel benchmark"| CX["flywire_cx<br/>EPG / PEN / Delta7 Compass"]

    ACT["ActionEvent Stream (D=64)"] --> GOV["MB-GOVERNOR<br/>mb_governor_v1 (2,000 nodes, 23,657 edges)<br/>344 PNs · 1,607 KCs · 1 APL · 48 MBONs"]
    GOV --> WD["InProcessWatchdog & LocalIPCWatchdog<br/>CONTINUE · PAUSE_LOOP · REVIEW_NOVELTY"]
```

### 3. Phase 2 — Closed-Loop Multi-Robot Warehouse Fleet (`src/mosca/warehouse/`)

```mermaid
flowchart LR
    SCEN["Scenario Generator<br/>3 Topologies · 7 Families · 3 Load Tiers"] --> PLAN["Space-Time A* Planner<br/>+ ConventionalFleetRecovery (P1)"]
    PLAN --> ARB["MovementArbiter<br/>(0 committed collisions · order conservation)"]
    ARB --> OBS["Telemetry<br/>WarehouseObservation v1 (target@eEpoch)"]
    OBS --> ARMS["Control Arms<br/>P0 Base · P1 Conv · P2 Cosine · P3 MB-Governor · P4 Rewired (x10) · P5 Ablations"]
    ARMS --> GATE["Intervention Gate<br/>PRIORITY_BUMP · DEFER · REQUEST_REPLAN"]
    GATE --> PLAN
    ARB --> ORC["Oracle & Evaluator<br/>Common Replay D3 · Bootstrap (2,000)"]
    ORC --> REP["Replays & HTML Demo<br/>solved_deadlock · legitimate_wait · failure_case"]
```

---

## Repository Structure

```text
Mosca_Loca/
├── configs/                         # 6 TOML configs (base, factory, wake, governor, thresholds, warehouse)
├── data/raw/inputs.lock.json        # Pinned SHA-256 lockfile for FlyWire v783 sources
├── demo/README.md                   # Decoupled 2D replay viewer walkthrough & CLI guide
├── docs/assets/                     # Hero banner & warehouse benchmark summary graphic
├── native/                          # Strict C99 graph_v1 LIF kernel (lif_kernel.h, lif_kernel.c, main.c)
├── reports/
│   ├── macmini-std-20261203T081129Z/        # Phase 1 verified standard run reports
│   ├── mb-warehouse-20261203T103830Z/       # Phase 2 verified standard run + offline demo/index.html
│   └── mb-warehouse-20261203T103830Z-smoke/ # Phase 2 verified smoke run snapshot
├── src/mosca/                       # 55 Python modules across 8 subsystems:
│   ├── data/                        #   FlyWire fetch, inspect, normalize, subgraph extract
│   ├── graphs/                      #   CSR schema & degree-/layer-preserving rewiring controls
│   ├── vision/                      #   Streaming 8x8x4 Farneback flow adapter & parity checks
│   ├── factory/                     #   LIF float64/Q10/Q9, 12-recipe grid, graph_v1 C99 exporter
│   ├── wake/                        #   PN encoder, MB novelty gate, dual-lane scheduler, CX compass
│   ├── governor/                    #   ActionEvent encoder, MBPolicy, Trace Bank v2, IPC watchdogs
│   ├── warehouse/                   #   Space-Time A*, MovementArbiter, oracle, D3 evaluator, demo_viewer
│   └── compare/                     #   3-part gate, 0-4 NA-preserving rubric, sensitivity & reports
└── tests/                           # 49 files (172 collected tests: unit, contracts, integration, e2e)
```

---

## Verification & Test Suite

All tests, C99 sanitizer builds, offline data integrity checks, and independent Gate 1 / Gate 2 audits passed on the final codebase:

| Check | Command / Scope | Result |
|---|---|---|
| **Full Pytest Suite** | `uv run --locked pytest -q` | **`172 passed`**, `0` failed, `0` skipped (`381.69s`) |
| ↳ Unit Tests | `tests/unit/` (`30` files) | **`124 passed`** |
| ↳ Contract Tests | `tests/contracts/` (`7` files) | **`27 passed`** |
| ↳ Integration Tests | `tests/integration/` (`5` files) | **`15 passed`** |
| ↳ End-to-End Tests | `tests/end_to_end/` (`3` files) | **`6 passed`** |
| **C99 Strict `-O3` Build** | `clang -std=c99 -O3 -Wall -Wextra -Werror native/main.c native/lif_kernel.c -lm` | **Exit `0`**, `0` warnings (`34,832 B`), `100%` parity vs Python Q10/Q9 (`0` overflows) |
| **C99 ASan + UBSan Build** | `clang -std=c99 -O1 -g -fsanitize=address,undefined -Wall -Wextra -Werror` | **Exit `0`**, `0` warnings (`128,320 B`) |
| **Environment & Determinism** | `uv run --locked mosca doctor --profile standard` | **Exit `0`** (`Python 3.11.17`, `Apple clang 21.0.0`, `OMP/OPENBLAS/VECLIB/MKL=1`, `opencv_threads=1`, `determinism_check_passed=true`) |
| **FlyWire v783 Cache** | `uv run --locked mosca data inspect --sources flywire-lite` | **Exit `0`** (`138,639` unique neurons, `15,091,983` edges, `join_coverage_rate=0.999899`, `0` duplicates, `5` verified subgraphs) |
| **Warehouse Physics Invariants** | `per_world.csv` (`648` `standard` + `65` `smoke` rows) | **`committed_collisions == 0`** and exact order conservation (`emitted == completed + cancelled + pending`) on **100%** of rows |
| **Independent Audit Gates** | Gate 1 (QA) + Gate 2 (Reviewers & Empirical Challengers) | **`PASS`** in both Phase 1 (`116/116`) and Phase 2 (`172/172`) |

---

## Empirical Findings

### Phase 1 — Three Connectomic Prototypes (`macmini-std-20261203T081129Z`, `standard`, `263.078s`)

- **Final Comparative Verdict:** **`none qualifies`** (`ninguno califica`) — no prototype cleared all three qualification gates simultaneously.
- **Best Continuation Candidate:** **`MB-GOVERNOR`** (Rank `#1`, `0–4` Rubric `[2.9000, 2.9000]`, ranking invariant across all 6 `±0.05` weight-sensitivity shifts).

| Prototype | Subgraph & Function | Strong Baseline & Delta | Real vs. Rewired & Ablation | Replays | Mac Mini Performance | Rubric `[min, max]` | Verdict |
|---|---|---|---|---:|---|---|---|
| **MB-GOVERNOR** (`#1`) | `mb_governor_v1` (`flywire_real`, `n=2000`, `e=23657`) | `cosine_window_8`: `BA=0.9921` vs `0.9948` (`rec=0.9843`, `FPR=0.0000`, `wasted_red=-54.9%`) | `Δcorr=-0.0062` 95% CI `[-0.0187, 0.0000]` (`rewired_BA=0.9974`, `abl_drop=0.4921`) | `5/5` | `in_proc p95=0.134 ms`, `ipc p95=0.197 ms`, `RSS=325.9 MiB`, `t=24.5s` | `[2.9000, 2.9000]` | Does not qualify |
| **DROSOPHILA-WAKE** (`#2`) | `mb_wake` (`flywire_real`, `n=2000`, `e=29232`) | `cosine_memory`: `cov=0.5703` vs `0.8875`, `call_red=34.2% (148/225)` | `Δcov=0.0159` 95% CI `[-0.0516, 0.0774]` (`rewired_cov=0.5502`, `abl_eff=0.5703`) | `5/5` | `reflex_p95_alone=11.441 ms`, `load=11.523 ms` (`1.007x`), `RSS=236.8 MiB`, `vlm=untested`, `t=60.2s` | `[2.3000, 2.3000]` | Does not qualify |
| **CONNECTOME-FACTORY** (`#3`) | `visual_fafb_retino` (`mixed`, `n=879`, `e=19985`) | `logreg_flow`: `BA=0.6244` vs `1.0000` (`Δ=-0.3756`, `rec=0.2556`, `FPR=0.0067`) | `ΔBA=0.0578` 95% CI `[-0.0009, 0.1091]` (`rewired_med=0.5667`, `F03=inconclusive`) | `5/5` | `c99_fps=10293.7`, `e2e_fps=535.2`, `p95=56.798 ms`, `RSS=2445.3 MiB`, `t=178.4s` | `[2.2000, 2.2000]` | Does not qualify |

<details>
<summary><strong>Phase 1 Suite Highlights (F01–F06, W01–W06, M01–M06)</strong></summary>

- **`01_factory` (`CONNECTOME-FACTORY`):** `F01` (FlyWire paths + `shiu_glu_inhibitory` audit), `F05` (`100%` C99 exact parity, `0` overflows, `float_vs_fixed=0.9708`), and `F06` (`10,293.7` C99 kernel fps) **pass**; `F03` vs `rewired_by_layer` is **inconclusive** (`ΔBA=+0.0578`, CI `[-0.0009, 0.1091]`); `F02`/`F04` **fail** vs `logreg_flow` (`BA=1.0000`, McNemar `p=0.0000`).
- **`02_wake` (`DROSOPHILA-WAKE`):** `W03` (`0` lost alerts, `1.007x <= 1.20x` reflex p95 ratio) and `W04` (fault injection) **pass**; `W01` cuts VLM calls by `34.22%` vs `cosine_memory` (`148` vs `225`) at lower coverage (`0.5703` vs `0.8875`); `W05` (`local_vlm`) is `untested` on 8 GiB RAM; `W06` CX `constructed_ring` `MAE=7.3713°` (`connectomic_claims_valid=False`).
- **`03_governor` (`MB-GOVERNOR`):** `M01`, `M02` (`BA=0.9921`), `M04` (mechanistic ablations: `abl_no_habituation` drops to `BA=0.5000`, `abl_no_progress` `FPR=0.4556`, `abl_no_apl` `FPR=0.1065`), `M05` (`9/9` local toy tasks + `5/5` replays), and `M06` (`in_process p95=0.134 ms`, `local_ipc p95=0.197 ms`) **pass**; fails `M03` vs `cosine_window_8` (`wasted_steps_reduction=-54.9%`).

</details>

---

### Phase 2 — `MB-GOVERNOR` Warehouse Fleet Evaluation (`mb-warehouse-20261203T103830Z`, `standard`)

<p align="center">
  <img src="docs/assets/warehouse_benchmark_summary.png" alt="Warehouse Fleet Benchmark Summary" width="92%" />
</p>

- **Final Decision (`§9.2`):** **`software_verdict = fails` (`rule_5_baseline_recommended` — Conventional Baseline Recommended)** · **`hardware_gate = pending` (`no_uno_q_device_attached`)** · `extended` profile programmatically skipped (`extended_skipped_decisive_standard`).

#### H1–H4 Hypotheses & Guardrails

| Hypothesis / Criterion | Status | Point Estimate | 95% CI | Notes |
|---|---|---:|---|---|
| **H1** (Trace Bank v2 `M02`/`M03`) | `fails` | `-0.4445` | `[-0.6055, -0.3008]` | `M02=fails`, `M03=fails`, `M04_topo=fails` |
| **H2** (High-Congestion Throughput vs `P1`) | `fails` | `-0.1148` | `[-0.1941, -0.0300]` | `-68.73` orders/hr vs `P1` |
| **Guardrail:** Low/Med Throughput (`>= -0.03`) | `passes` | `-0.0140` | `[-0.0250, -0.0035]` | `P3=438.70` vs `P1=444.94` orders/hr |
| **Guardrail:** p95 Delivery Ratio (`<= 1.05`) | `inconclusive` | `1.0433` | `[1.0235, 1.0684]` | `censored_frac(P3)=0.7933` |
| **Detection D3** (Common Replay `P3`) | `fails` | `recall=0.6619`, `false_iv=0.0868` | `NA` | `fp/1k_ticks=0.13`, `delay_p50=11.0`, `p95=146.2` |
| **Secondary:** Blocked Ticks Reduction (`>= 0.20`) | `fails` | `-0.4183` | `[-0.5920, -0.2412]` | `+152.78` blocked ticks vs `P1` |
| **H3** (`P3` Real vs Rewired `P4` Median, `>= 0.03`) | `inconclusive` | `-0.0596` | `[-0.1225, 0.0079]` | `p4_all_valid=True` (`10` seeds) |
| **H4** (UNO Q Hardware Parity & Latency) | `untested` | `0.2271 ms` idle / `0.2228 ms` load (Mac) | `NA` | 32-session Mac IPC `<= 5.0 ms` target (`RSS=1082.3 MiB`); `no_uno_q_device_attached` |

#### Holdout Arm Comparison (`P0–P5`, 36 Worlds, `0` Collisions)

| Arm | Policy | Provenance | All Scenarios (`n=36`) Orders/hr | High Congestion (`n=15`) Orders/hr | Mean Blocked Ticks | Completed / Emitted | Collisions |
|---|---|---|---:|---:|---:|---:|---:|
| **`P1`** | `p1_conventional_recovery` | `synthetic_surrogate` | **`509.09`** | **`598.91`** | **`365.22`** | **`1127 / 5109`** | `0` |
| **`P5:random_sparse`** | `random_sparse` | `synthetic_surrogate` | `499.09` | `579.27` | `466.11` | `1105 / 5109` | `0` |
| **`P2`** | `cosine_window_8` | `synthetic_surrogate` | `495.00` | `560.73` | `459.58` | `1096 / 5109` | `0` |
| **`P3`** | `mb_hysteresis_recovery` | `flywire_real` | `476.82` | `530.18` | `518.00` | `1056 / 5109` | `0` |
| **`P0`** | `p0_base_coordinator` | `synthetic_surrogate` | `460.00` | `483.27` | `535.78` | `1019 / 5109` | `0` |

<details>
<summary><strong>Full D3 Common Replay (659 Episodes), 10-Seed P4 Rewired Controls &amp; P5 Ablations</strong></summary>

| Arm | Recall (`417 pos`) | False IV Rate (`242 neg`) | FP / 1k Ticks | Delay `p50 / p95` | Holdout Orders/hr | Blocked Ticks |
|---|---:|---:|---:|---|---:|---:|
| `P1` (`p1_conventional_recovery`) | `0.3621` | `0.6860` | `1.03` | `13.0 / 104.5` | `509.09` | `365.22` |
| `P2` (`cosine_window_8`) | `0.7386` | `0.0661` | `0.10` | `8.0 / 130.0` | `495.00` | `459.58` |
| `P3` (`mb_hysteresis_recovery`) | `0.6619` | `0.0868` | `0.13` | `11.0 / 146.2` | `476.82` | `518.00` |
| `P4:rewired_seed_0..9` (range) | `0.6187–0.6739` | `0.0124–0.0785` | `0.02–0.12` | `10.5–18.0 / 144.3–160.1` | `474.55–496.82` | `468.22–544.31` |
| `P5:abl_no_apl` | `0.5324` | `0.5992` | `0.90` | `5.0 / 11.0` | `491.82` | `459.36` |
| `P5:abl_no_habituation` | `0.0000` | `0.0000` | `0.00` | `NA / NA` | `460.00` | `535.78` |
| `P5:abl_no_progress` | `0.0048` | `1.0000` | `1.50` | `4.0 / 6.7` | `456.82` | `635.03` |
| `P5:random_sparse` | `0.7386` | `0.0537` | `0.08` | `9.0 / 133.9` | `499.09` | `466.11` |

- **Legacy Audit (`legacy_audit.json`):** `legacy_run_id=macmini-std-20261203T081129Z`, `reproduction_parity_ok=True` (`max_diff=4.4444e-05`), `premature_pauses_total=0`, `censored_omissions_total=612`, `corrected_rebuild_feasible_within_5h="unknown"` (`timed_reconstruction_s=null`, `pipeline_runtime_s=263.078`).

</details>

### Key Scientific Takeaways

1. **Circuit Mechanisms Matter, Specific Combinatorial Wiring Did Not Beat Controls:** Mechanistic ablations (`abl_no_habituation`, `abl_no_progress`, `abl_no_apl`) consistently break loop detection or cause runaway false pauses, proving the biological circuit *motif* is functionally necessary — yet degree-preserving rewired controls (`P4`) and `random_sparse` (`P5`) tie or slightly exceed the real FlyWire `PN → KC` projection.
2. **Conventional Engineering Baselines Remain Strong:** On both visual looming (`logreg_flow` `BA=1.0000` vs `0.6244`) and high-congestion warehouse fleets (`P1` `598.91` vs `P3` `530.18` orders/hr), calibrated conventional heuristics and linear/cosine baselines outperformed the connectome-grounded policies.
3. **Edge-Class Systems Performance on Apple Silicon:** The deterministic C99 `graph_v1` LIF kernel achieved `10,293.7 fps` (`100%` exact fixed-point parity, `0` overflows) and the 32-session NDJSON `LocalIPCWatchdog` ran at `0.227 ms` p95 (`<= 5.0 ms` target).
4. **Transparent Falsification Over Cherry-Picking:** Both evaluation gates were designed so negative results surface cleanly with 95% CIs, pre-holdout frozen thresholds, and full replay traceability.

---

## Interactive Offline 2D Demo

[`src/mosca/warehouse/demo_viewer.py`](src/mosca/warehouse/demo_viewer.py) provides a **100% offline, deterministic, simulator-decoupled** split-screen viewer (**Left = `P3 MB-GOVERNOR`**, **Right = frozen strongest comparator**) across three curated episodes (`solved_deadlock`, `legitimate_wait`, `failure_case`):

- **Open the pre-built `standard` HTML viewer directly in any browser:** [`reports/mb-warehouse-20261203T103830Z/demo/index.html`](reports/mb-warehouse-20261203T103830Z/demo/index.html)
- **Or launch via CLI:**

```bash
# Console split-screen playback
uv run --locked mosca warehouse demo \
  --replay reports/mb-warehouse-20261203T103830Z/replays/solved_deadlock.jsonl \
  --speed 2.0

# Export standalone self-contained HTML
uv run --locked mosca warehouse demo \
  --replay reports/mb-warehouse-20261203T103830Z/replays/solved_deadlock.jsonl \
  --export-html /tmp/mosca_demo.html
```

---

## Quickstart & Reproducibility

### 1. Environment & FlyWire v783 Ingestion

```bash
uv python install 3.11
uv sync --locked --group dev

uv run --locked mosca doctor --profile standard
uv run --locked mosca data fetch --sources flywire-lite
uv run --locked mosca data inspect --sources flywire-lite
```

### 2. Run Verification & Pipelines

```bash
# Run full 172-test verification suite
uv run --locked pytest -q

# Phase 1: Three-prototype benchmark + 04_compare
uv run --locked mosca run --sequence factory,wake,governor,compare --profile smoke --run-id smoke-local --offline
uv run --locked mosca compare --run-id smoke-local

# Phase 2: Temporal Trace Bank v2 + Warehouse Fleet Simulator
uv run --locked mosca governor audit --run-id wh-local
uv run --locked mosca governor qualify --profile smoke --run-id wh-local --offline
uv run --locked mosca warehouse run --profile smoke --run-id wh-local --offline
uv run --locked mosca warehouse report --run-id wh-local --profile smoke
```

> **Git & Storage Notes:** Raw/derived FlyWire datasets (~`267 MB`, including `114 MB` `edges.parquet`), `.venv/`, raw `runs/` outputs, and `reports/**/interventions.jsonl` (`128 MiB`) are excluded via [`.gitignore`](.gitignore) and are fully reproducible from [`data/raw/inputs.lock.json`](data/raw/inputs.lock.json) and [`reproducer.md`](reports/mb-warehouse-20261203T103830Z/reproducer.md). The Phase 1 snapshot is preserved at git tag [`legacy`](https://github.com/armando-token/mosca/tree/legacy).

---

## Scope & Hardware Boundaries

- **Physical Hardware (`Arduino UNO Q`):** `hardware=untested` (`no_uno_q_device_attached`); `LocalIPCWatchdog` NDJSON protocol (`session_id@e<epoch>`, `seq`, `graph_hash`) is verified in software on Mac Mini and ready for board deployment.
- **Physical Power & Actuation:** Software-only Mac Mini evaluation (`output=virtual_led`, physical power `unmeasured`).
- **Optional Local VLM (`W05`):** Guarded behind `--enable-local-vlm` (`untested` under default 8 GiB RAM Mac Mini profile).

---

## Published Report Index

- **Phase 1 (`macmini-std-20261203T081129Z`):** [`decision.md`](reports/macmini-std-20261203T081129Z/04_compare/decision.md) · [`comparison.csv`](reports/macmini-std-20261203T081129Z/04_compare/comparison.csv) · [`reproducer.md`](reports/macmini-std-20261203T081129Z/04_compare/reproducer.md) · [`01_factory`](reports/macmini-std-20261203T081129Z/01_factory/summary.md) · [`02_wake`](reports/macmini-std-20261203T081129Z/02_wake/summary.md) · [`03_governor`](reports/macmini-std-20261203T081129Z/03_governor/summary.md)
- **Phase 2 (`mb-warehouse-20261203T103830Z`):** [`decision_report.md`](reports/mb-warehouse-20261203T103830Z/decision_report.md) · [`verdict.md`](reports/mb-warehouse-20261203T103830Z/verdict.md) · [`reproducer.md`](reports/mb-warehouse-20261203T103830Z/reproducer.md) · [`per_world.csv`](reports/mb-warehouse-20261203T103830Z/per_world.csv) · [`demo/index.html`](reports/mb-warehouse-20261203T103830Z/demo/index.html) · [`demo/README.md`](demo/README.md)

---

## Citations & Licenses

- **Project Code:** Released under the [MIT License](LICENSE).
- **FlyWire v783 Connectivity (`Connectivity_783.parquet`, `Completeness_783.csv`):** Shiu et al. (2024), *Nature* — `philshiu/Drosophila_brain_model` (Code: MIT; Dataset: CC-BY-4.0).
- **FlyWire v783 Neuron Annotations (`Supplemental_file1_neuron_annotations.tsv`):** Schlegel et al. (2024), *Nature* — `flyconnectome/flywire_annotations` v3.2.0 (Dataset: CC-BY-4.0).
