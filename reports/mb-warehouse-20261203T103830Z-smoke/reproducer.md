# Reproducer — `mb-warehouse-20261203T103830Z-smoke`

- **Git SHA:** `3db21847405e1288cb9fd92cc264c76dfd798b9f` (base `3db21847405e1288cb9fd92cc264c76dfd798b9f`)
- **Code Fingerprint:** `3db21847405e1288cb9fd92cc264c76dfd798b9f:dirty:6e54bf115c156988`
- **Config Hash:** `cb19ae9e3e9f3453e37be02375483820b60231ca2fef1e0da0c6e7821322339f`
- **Dataset Lock Hash:** `7251c476335cd54eef39d2963bdea9dfbb636ef7697332b048fed136bb6683e3`
- **Scenario Hash:** `e7589e0dc3614d80432e2fb35a3b850f7c54b1ebcfa132ce77804ceab352b31a`

## Exact Reproduction Commands
```bash
uv sync --locked --group dev
uv run --locked mosca governor audit --run-id mb-warehouse-20261203T103830Z-smoke
uv run --locked mosca governor qualify --profile smoke --run-id mb-warehouse-20261203T103830Z-smoke --offline
uv run --locked mosca warehouse run --profile smoke --run-id mb-warehouse-20261203T103830Z-smoke --offline
uv run --locked mosca warehouse report --run-id mb-warehouse-20261203T103830Z-smoke --profile smoke
uv run --locked mosca warehouse demo --replay reports/mb-warehouse-20261203T103830Z-smoke/replays/solved_deadlock.jsonl --export-html reports/mb-warehouse-20261203T103830Z-smoke/demo/index.html
```
