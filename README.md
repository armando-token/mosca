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
