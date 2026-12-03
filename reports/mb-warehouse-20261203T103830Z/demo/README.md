# MB-GOVERNOR Warehouse Fleet — Decoupled Mac Mini Demo

This demo presents a **100% offline, deterministic, simulator-decoupled** comparative playback of `P3` (`MB-GOVERNOR`, real FlyWire v783 mushroom-body subgraph) versus the strongest frozen conventional comparator (`P1` / `P2`) on identical maps, order streams, and exogenous faults.

## Decoupling Guarantee

- `src/mosca/warehouse/demo_viewer.py` reads **only** published `warehouse_replay_frame_v1` JSONL logs (`replays/{solved_deadlock,legitimate_wait,failure_case}.jsonl`) and optional sibling R5 summary artifacts (`controls.json`, `benchmarks.json`, `run_manifest.json`, `verdict.md`).
- The viewer **never** imports `mosca.warehouse.{engine,planner,scenario,evaluate,telemetry,intervention,oracle}` and **never** mutates simulator state or RNG. Changing playback speed, stepping, or switching replays in the console or HTML UI has zero effect on simulation outcomes.

## Hardware Status (`Arduino UNO Q`)

- **Status:** `hardware=untested` (`reason=no_uno_q_device_attached`)
- Physical USB/serial probe on the Mac Mini host found no attached Arduino UNO Q device (`/dev/tty.usb*`, `/dev/cu.usb*`, `system_profiler SPUSBDataType`).
- All simulation benchmarks, fleet evaluations (`P0`–`P5`), and interactive demos run reproducibly on the Mac Mini (`arm64`, 8 GiB RAM, `workers=1`, single BLAS thread).
- The inference transport boundary (`LocalIPCWatchdog` NDJSON protocol with `session_id@e<epoch>`, `seq`, and `graph_hash`) remains verified in software and ready for drop-in Debian/MPU deployment when a physical UNO Q is attached.
- The UI displays the `decision_source` badge (`Mac` vs `UNO Q`) to distinguish recorded Mac execution from live board execution.

## 0–90s Narrative Walkthrough

1. **0–20s — Split-Screen Setup & Comparator Identification**
   - Open `demo/index.html` locally in any browser (zero external CDN dependencies) or run the console player.
   - Show the side-by-side split screen: **Left = `P3 (MB-GOVERNOR)`**, **Right = frozen strongest comparator (`P1` or `P2`)** operating on the exact same grid, pickup/drop stations, crossings, order stream, and exogenous faults.
2. **20–50s — Solved Deadlock (`replays/solved_deadlock.jsonl`)**
   - Select `solved_deadlock`. Step through the congestion onset where robots contend for a crossing/corridor, inspect `blocked_ticks_total` rising, and observe the 3-state recovery timeline:
     - `detected` -> `intervention_authorized` (`PRIORITY_BUMP` / `DEFER` / `REQUEST_REPLAN`) -> `recovered`.
   - Compare when and whether the comparator resolves the same incident and compare orders completed.
3. **50–70s — Legitimate Wait (`replays/legitimate_wait.jsonl`)**
   - Select `legitimate_wait`. Robots queue in an advancing pickup/drop station (`productive_queue` / `low_load`).
   - Confirm `P3` respects legitimate queue progress (`interventions_authorized == 0`, zero false interventions) while orders continue completing.
4. **70–90s — Aggregate Metrics & Failure Case (`replays/failure_case.jsonl`)**
   - Select `failure_case` to inspect a representative case where the baseline outperforms `P3` or an exogenous fault leaves pending/unrecovered orders.
   - Review the **Aggregate Holdout Summary** table (`P0`–`P5` throughput/hr, blocked ticks, completed/emitted orders, `0` committed collisions), H1–H4 95% confidence intervals, Mac IPC `p95 <= 5.0 ms` benchmark, and final `software_verdict` + `hardware_gate = Estado físico pendiente`.

## CLI Commands

### 1. Console Split-Screen Playback
```bash
uv run --locked mosca warehouse demo \
  --replay runs/<RUN_ID>/replays/solved_deadlock.jsonl \
  --speed 2.0
```

### 2. Export Standalone Offline HTML Viewer (`index.html`)
```bash
uv run --locked mosca warehouse demo \
  --replay runs/<RUN_ID>/replays/solved_deadlock.jsonl \
  --export-html runs/<RUN_ID>/demo/index.html
```
Passing any replay inside `replays/` automatically bundles all sibling replays (`solved_deadlock.jsonl`, `legitimate_wait.jsonl`, `failure_case.jsonl`) and sibling R5 summary metrics (`controls.json`, `benchmarks.json`, `run_manifest.json`, `verdict.md`) into a single self-contained `index.html`.
