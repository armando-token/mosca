# Reproducer — `mb-warehouse-20261203T103830Z`

- **Git SHA:** `3db21847405e1288cb9fd92cc264c76dfd798b9f` (base `3db21847405e1288cb9fd92cc264c76dfd798b9f`)
- **Code Fingerprint:** `3db21847405e1288cb9fd92cc264c76dfd798b9f:dirty:6e54bf115c156988`
- **Config Hash:** `2ba7dcaa2cd552c95e977eb52b9e1a96e9a54a32e593e8152b623a5853b9a19d`
- **Dataset Lock Hash:** `7251c476335cd54eef39d2963bdea9dfbb636ef7697332b048fed136bb6683e3`
- **Scenario Hash:** `9c3792c679fbe025ce8053603c079a099863175d0cc3d495aa12f3d07d67d0dd`

## Exact Reproduction Commands
```bash
uv sync --locked --group dev
uv run --locked mosca governor audit --run-id mb-warehouse-20261203T103830Z
uv run --locked mosca governor qualify --profile standard --run-id mb-warehouse-20261203T103830Z --offline
uv run --locked mosca warehouse run --profile standard --run-id mb-warehouse-20261203T103830Z --offline
uv run --locked mosca warehouse report --run-id mb-warehouse-20261203T103830Z --profile standard
uv run --locked mosca warehouse demo --replay reports/mb-warehouse-20261203T103830Z/replays/solved_deadlock.jsonl --export-html reports/mb-warehouse-20261203T103830Z/demo/index.html
```
