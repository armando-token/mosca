# Mosca_Loca

Reproducible engineering and scientific evaluation harness for three Drosophila connectome-inspired prototypes on Apple Silicon Mac Mini:

1. **CONNECTOME-FACTORY (`01_factory`)**: FlyWire visual looming subgraph (`LPLC2`, `LC4`, `DNp01`, `T4/T5`, `LPi`), fixed-point LIF simulation, and deterministic C99 kernel compilation.
2. **DROSOPHILA-WAKE (`02_wake`)**: Always-active shared visual reflex fast lane (`REFLEX_ALERT`) coupled with Mushroom Body (`PN -> KC/APL -> MBON`) novelty gating (`VLM_QUEUE`) and Central Complex (`EPG/PEN/Delta7`) orientation benchmark.
3. **MB-GOVERNOR (`03_governor`)**: Independent Mushroom Body session watchdog (`CONTINUE`, `PAUSE_LOOP`, `REVIEW_NOVELTY`) evaluated against state counters, cycle detectors, and cosine baselines on synthetic traces and local toy tasks.
4. **Comparative Decision (`04_compare`)**: Gate evaluation, 0–4 rubric with explicit `NA` bounds, sensitivity shifts, and reproduction instructions.

## Environment Setup

```bash
uv python install 3.11
uv sync --locked --group dev
```

## CLI Quickstart

```bash
uv run --locked mosca doctor --profile smoke
uv run --locked mosca data fetch --sources flywire-lite
uv run --locked mosca data inspect --sources flywire-lite
uv run --locked mosca run --sequence factory,wake,governor,compare --profile smoke --run-id smoke-local
uv run --locked mosca compare --run-id smoke-local
```

`python -m mosca --help` invokes the same CLI entry point.

## Verified Results (`macmini-std-20261203T081129Z`)

Snapshot of the verified `standard` profile run (`exit_code=0`, `263.078s`, `116/116` tests passing):

- Comparative decision: [`reports/macmini-std-20261203T081129Z/04_compare/decision.md`](reports/macmini-std-20261203T081129Z/04_compare/decision.md)
- Comparison table: [`reports/macmini-std-20261203T081129Z/04_compare/comparison.csv`](reports/macmini-std-20261203T081129Z/04_compare/comparison.csv)
- Reproducer manifest: [`reports/macmini-std-20261203T081129Z/04_compare/reproducer.md`](reports/macmini-std-20261203T081129Z/04_compare/reproducer.md)
- Stage summaries:
  - [`01_factory/summary.md`](reports/macmini-std-20261203T081129Z/01_factory/summary.md)
  - [`02_wake/summary.md`](reports/macmini-std-20261203T081129Z/02_wake/summary.md)
  - [`03_governor/summary.md`](reports/macmini-std-20261203T081129Z/03_governor/summary.md)

> Note: Raw/derived FlyWire datasets (~267 MB, including 114 MB `edges.parquet`) and raw `runs/` artifacts are excluded via `.gitignore` and are fully reproducible via `uv run --locked mosca data fetch --sources flywire-lite` using the tracked [`data/raw/inputs.lock.json`](data/raw/inputs.lock.json).

## Phase 2: MB-GOVERNOR Warehouse Fleet (`__MEGAPLAN_MB_GOVERNOR_ALMACEN.md`)

Evaluates `MB-GOVERNOR` on temporal trace adjudication (`Trace Bank v2`), a multi-robot Space-Time A* warehouse simulator (`src/mosca/warehouse/`), and an offline decoupled 2D HTML replay viewer (`demo/`):

```bash
uv run --locked mosca governor audit --run-id <run-id>
uv run --locked mosca governor qualify --profile standard --run-id <run-id> --offline
uv run --locked mosca warehouse run --profile standard --run-id <run-id> --offline
uv run --locked mosca warehouse report --run-id <run-id> --profile standard
uv run --locked mosca warehouse demo --replay reports/mb-warehouse-20261203T103830Z/replays/solved_deadlock.jsonl --export-html reports/mb-warehouse-20261203T103830Z/demo/index.html
```

Verified `standard` run snapshot (`mb-warehouse-20261203T103830Z`, `172/172` tests passing, Gate 1 & Gate 2 `PASS`):

- Decision report: [`reports/mb-warehouse-20261203T103830Z/decision_report.md`](reports/mb-warehouse-20261203T103830Z/decision_report.md)
- Verdict: [`reports/mb-warehouse-20261203T103830Z/verdict.md`](reports/mb-warehouse-20261203T103830Z/verdict.md)
- Reproducer manifest: [`reports/mb-warehouse-20261203T103830Z/reproducer.md`](reports/mb-warehouse-20261203T103830Z/reproducer.md)
- Per-world metrics: [`reports/mb-warehouse-20261203T103830Z/per_world.csv`](reports/mb-warehouse-20261203T103830Z/per_world.csv)
- Offline 2D replay viewer: [`reports/mb-warehouse-20261203T103830Z/demo/index.html`](reports/mb-warehouse-20261203T103830Z/demo/index.html) · [`reports/mb-warehouse-20261203T103830Z/demo/README.md`](reports/mb-warehouse-20261203T103830Z/demo/README.md) · [`demo/README.md`](demo/README.md)

> Note: `reports/**/interventions.jsonl` (`128 MiB`) is excluded via `.gitignore` alongside `runs/` and FlyWire raw/derived parquet datasets, and is reproducible via the commands in [`reproducer.md`](reports/mb-warehouse-20261203T103830Z/reproducer.md).
