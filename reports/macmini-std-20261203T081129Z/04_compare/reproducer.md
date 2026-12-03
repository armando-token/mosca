# Reproducer Manifest (`macmini-std-20261203T081129Z`, profile `standard`)

## 1. Exact CLI Commands
```bash
uv run --locked mosca doctor --profile standard
uv run --locked mosca data fetch --sources flywire-lite
uv run --locked mosca data inspect --sources flywire-lite
uv run --locked mosca run --sequence factory,wake,governor,compare --profile standard --run-id macmini-std-20261203T081129Z
uv run --locked mosca compare --run-id macmini-std-20261203T081129Z
```

## 2. Code Revision & Mac Platform Summary
- **Git / Code Revision:** `no-git-repo` (code_tree_sha256=`2114593605ac9a3d4f439070abc3362c84d238e14b6feb308f46055d46fc010a`, fingerprint=`tree:2114593605ac9a3d4f439070abc3362c84d238e14b6feb308f46055d46fc010a`)
- **Hardware Model:** `Macmini9,1` (`arm64`)
- **macOS Version / Build:** `27.0.1` (`26A434`)
- **RAM / Logical CPUs:** `8.00 GiB` / `8`
- **Python / uv / clang:** `3.11.17` / `uv 0.13.0 (Homebrew 2026-10-09 aarch64-apple-darwin)` / `Apple clang version 21.0.0 (clang-2100.4.1.1)`
- **Low Power Mode / Memory Pressure:** `None` / `System-wide memory free percentage: 63%`
- **Master Seed:** `20261203`
- **Overall Verdict:** `ninguno califica`

## 3. Exact Data Fetch & Verification Steps
```bash
uv sync --locked --group dev
uv run --locked mosca data fetch --sources flywire-lite
uv run --locked mosca data inspect --sources flywire-lite
# Offline verification (after cache populated):
uv run --locked mosca data fetch --sources flywire-lite --offline
```

## 4. Short Reproducible Smoke Command per Project
```bash
# 1) CONNECTOME-FACTORY
uv run --locked mosca run --sequence factory --profile smoke --run-id smoke-factory --offline

# 2) DROSOPHILA-WAKE
uv run --locked mosca run --sequence wake --profile smoke --run-id smoke-wake --offline

# 3) MB-GOVERNOR
uv run --locked mosca run --sequence governor --profile smoke --run-id smoke-governor --offline

# 4) Full end-to-end + compare
uv run --locked mosca run --sequence factory,wake,governor,compare --profile smoke --run-id smoke-all --offline
```

## 5. Input & Artifact SHA-256 Hashes
| Artifact | SHA-256 |
|---|---|
| `uv.lock` | `d5db51da2d0e3d644bdbb37689788a77abe5409f84a19eeb33f5d26e31d3aec5` |
| `code_tree` | `2114593605ac9a3d4f439070abc3362c84d238e14b6feb308f46055d46fc010a` |
| `config_hash` | `d926eb69cd0f4ec7330ff64286ba629ca6f43757e0baefe3f257f97475fa0c87` |
| `dataset_lock_hash` | `7251c476335cd54eef39d2963bdea9dfbb636ef7697332b048fed136bb6683e3` |
| `00_env/env.json` | `e12e7b97025865afd3923bb9c763efdae0ce39f4f4ba5b4b778588a3d861d60b` |
| `00_env/inputs.lock.json` | `7251c476335cd54eef39d2963bdea9dfbb636ef7697332b048fed136bb6683e3` |
| `01_factory/stage.json` | `7ad470790029d7507ed163968b2d72f70ff03274a332d2c102cbc7ad791e98d5` |
| `01_factory/graph_manifest.json` | `f260054b83ff5c4f3a1ad726c54907c5541bd210c03fe861c1e76f327e2fafd3` |
| `01_factory/frozen.json` | `b5c5bb103fb638c4af59845fb26a1c1b67dd6a253b329eb1403b46434b0bbf1a` |
| `01_factory/shared_reflex.json` | `33881397390ce600ebfee7bf87ff03b1c39c97db35c1899c0cab622c28c46fcf` |
| `01_factory/parity.json` | `55158b55de04f463e17e2bf7e115d376fedd14bf6ff8931acc62c12925c9a8fc` |
| `01_factory/benchmark.json` | `793468fb9f5a732c14ba45116ce294ce9dc7e59e48e228867535e41504829350` |
| `02_wake/stage.json` | `a2f2ae0c53ca40f4d4707732dc81a3bbce3685ee4c24f33ac4c48956ffd2e6ba` |
| `02_wake/graph_manifest.json` | `b7f71885d4a3989dc442f05f14eb26bee7fa1052a921e2d0522deed7cb78a03d` |
| `02_wake/dependency_reflex.json` | `0228fd551bb1823e92dc6c1dcab8a5c20825b90e43ff8d08c081953f11675fb0` |
| `02_wake/frozen.json` | `0e04fcad25ca89a6a2bedaaa1dcbd6674d04a672fb23e4df6291efe4f1a2ad91` |
| `02_wake/backend_latency.json` | `882dd801fa7e1859478570d3a95909f09525f6b527cc05e744e633be3c5c3129` |
| `03_governor/stage.json` | `65fbedeedc4a6566af2e42a1add703a97c05cc1d6d95b32e600732010c90be6d` |
| `03_governor/graph_manifest.json` | `fc03e031feae403aa67646fa076182c9c9552a3ec0e07033f12073e3489e1c35` |
| `03_governor/frozen.json` | `9a1d1194c62fcaaf9d49640cdd600f59ae4042b7d2c1f17973e736c2a8b39e15` |
| `03_governor/benchmarks.json` | `ecf65a6b2b30ca894d0ef5d834e5a42880118c5a56d4083e6c06e7e3065ac46d` |
| `04_compare/scorecard.json` | `e4e89406ec1eee3d3bdc2c868591225fb02fb5d24e3258094dc5df0f9264ae7f` |
| `04_compare/comparison.csv` | `aa12e1694a192bdc3edb7ea4ccb38ef49a09d6e76ca7cf9b790cad2504641ad4` |
