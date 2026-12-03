"""Integration tests for Stage 01 (`CONNECTOME-FACTORY`) end-to-end pipeline."""

from __future__ import annotations

import csv
import shutil
from collections import defaultdict
from pathlib import Path

from mosca.artifacts import (
    PROVENANCE_TAGS,
    ControlChecks,
    FrozenManifest,
    SharedReflexContract,
    read_json,
    read_jsonl,
    read_predictions_parquet,
)
from mosca.runner import run_pipeline
from mosca.runtime import find_repo_root

REQUIRED_FACTORY_ARTIFACTS = (
    "stage.json",
    "graph_manifest.json",
    "recipes.jsonl",
    "frozen.json",
    "predictions.parquet",
    "events.jsonl",
    "control_checks.json",
    "parity.json",
    "benchmark.json",
    "metrics.csv",
    "shared_reflex.json",
    "summary.md",
)


def _assert_all_artifacts_valid(stage_dir: Path) -> None:
    for fname in REQUIRED_FACTORY_ARTIFACTS:
        p = stage_dir / fname
        assert p.is_file(), f"Missing required 01_factory artifact: {p}"

    # FrozenManifest & SharedReflexContract schema validation
    frozen = FrozenManifest.from_dict(read_json(stage_dir / "frozen.json"))
    assert frozen.stage == "01_factory"
    assert frozen.calibration_summary["split_audit_level_a"]["passed"] is True
    assert frozen.calibration_summary["split_audit_level_b"]["passed"] is True
    assert frozen.calibration_summary["vision_sanity"]["passed"] is True

    shared = SharedReflexContract.from_dict(read_json(stage_dir / "shared_reflex.json"))
    assert shared.graph_v1_path is not None and Path(shared.graph_v1_path).is_file()
    assert shared.graph_v1_sha256 is not None and len(shared.graph_v1_sha256) == 64

    # Recipes & events
    recipes = read_jsonl(stage_dir / "recipes.jsonl")
    assert len(recipes) == 12
    events = read_jsonl(stage_dir / "events.jsonl")
    assert len(events) > 0
    assert all(ev["lane"] == "REFLEX_ALERT" for ev in events)

    # Control checks invariants
    ctrl_doc = read_json(stage_dir / "control_checks.json")
    assert ctrl_doc["all_rewired_valid"] is True
    checks = [ControlChecks.from_dict(c) for c in ctrl_doc["checks"]]
    assert len(checks) >= 3
    for chk in checks:
        assert chk.duplicates == 0
        assert chk.self_loops == 0
        if chk.control_name.startswith("rewired_by_layer"):
            assert chk.in_degree_l1_diff == 0
            assert chk.out_degree_l1_diff == 0
            assert chk.weight_multiset_preserved is True
            assert chk.edge_jaccard < 1.0
            assert chk.swap_acceptance_pct > 0.0
            assert chk.paths_to_output > 0
            assert chk.silent_or_saturated_flag is False
            assert chk.valid is True

    # Parity checks (F05)
    parity = read_json(stage_dir / "parity.json")
    assert parity["compiler_o3_success"] is True
    assert parity["fixture_c99_exact_parity"] is True
    assert parity["holdout_c99_exact_parity"] == 1.0
    assert parity["float_vs_fixed_agreement"] >= 0.95
    assert parity["unexpected_overflow_count"] == 0
    assert parity["double_rebuild"]["passed"] is True
    assert parity["sanitizer_passed"] is True

    # Compiler artifacts
    assert (stage_dir / "native_bin" / "compile.log").is_file()
    assert (stage_dir / "native_bin" / "compiler.json").is_file()

    # Benchmark checks (F06 / SPEC §3)
    bench = read_json(stage_dir / "benchmark.json")
    assert bench["warmup_ops"] >= 20
    assert bench["rounds"] >= 3
    assert bench["ops_per_round"] >= 30
    assert bench["single_process_ru_maxrss_mib"] > 0.0
    assert bench["c99_kernel_fps"] >= 15.0
    assert bench["e2e_fps"] >= 15.0
    assert bench["replays_ok"] == bench["replays_planned"] > 0
    k_lat = bench["kernel_latency"]
    assert k_lat["n"] == bench["rounds"] * bench["ops_per_round"]
    assert k_lat["max_ms"] > k_lat["min_ms"], f"Degenerate constant kernel_latency: {k_lat}"
    assert all(r["op_ns_count"] >= bench["ops_per_round"] for r in bench["c99_rounds"])
    samples_path = Path(bench["samples_path"])
    assert samples_path.is_file()
    samples = read_jsonl(samples_path)
    assert len({s["kernel_ns"] for s in samples}) > 1, "kernel_ns samples must reflect real per-op timings"

    # Predictions & metrics: zero mixed-provenance aggregation
    preds = read_predictions_parquet(stage_dir / "predictions.parquet")
    assert len(preds) > 0
    provs_by_policy_subgraph: dict[str, set[str]] = defaultdict(set)
    for pr in preds:
        assert pr.provenance in PROVENANCE_TAGS
        provs_by_policy_subgraph[pr.policy].add(pr.provenance)
    for pol, pset in provs_by_policy_subgraph.items():
        assert len(pset) == 1, f"Mixed provenance for policy {pol}: {pset}"

    with open(stage_dir / "metrics.csv", "r", encoding="utf-8", newline="") as fh:
        m_rows = list(csv.DictReader(fh))
    assert len(m_rows) > 0
    sub_provs: dict[str, set[str]] = defaultdict(set)
    for row in m_rows:
        assert row["provenance"] in PROVENANCE_TAGS
        if row["subgraph"] != "vision_adapter_8x8x4":
            sub_provs[row["subgraph"]].add(row["provenance"])
    for sub_name, pset in sub_provs.items():
        assert len(pset) == 1, f"Mixed provenance in metrics.csv for subgraph {sub_name}: {pset}"

    # Summary answers all 7 Megaplan §7.3 questions and preserves case examples
    summary_text = (stage_dir / "summary.md").read_text(encoding="utf-8")
    for q_idx in range(1, 8):
        assert f"### {q_idx}." in summary_text
    assert "Success case:" in summary_text
    assert "False Positive case:" in summary_text
    assert "False Negative case:" in summary_text


def test_factory_smoke_pipeline_via_runner(tmp_path: Path) -> None:
    repo_root = find_repo_root()
    runs_root = tmp_path / "runs"

    exit_code, pipeline_status = run_pipeline(
        sequence="factory",
        profile="smoke",
        run_id="factory-smoke-test",
        offline=True,
        repo_root=repo_root,
        runs_root=runs_root,
        use_subprocess=True,
    )

    stage_dir = runs_root / "factory-smoke-test" / "01_factory"
    _assert_all_artifacts_valid(stage_dir)

    stage_doc = read_json(stage_dir / "stage.json")
    graph_manifest = read_json(stage_dir / "graph_manifest.json")

    has_derived = (
        (repo_root / "data" / "derived" / "neurons.parquet").is_file()
        and (repo_root / "data" / "derived" / "edges.parquet").is_file()
    )
    if has_derived:
        assert exit_code == 0
        assert pipeline_status.stages["factory"]["execution_status"] == "complete"
        assert stage_doc["execution_status"] == "complete"
        assert graph_manifest["has_flywire_data"] is True
        assert "visual_fafb_core" in graph_manifest["subgraphs"]
        assert "visual_fafb_retino" in graph_manifest["subgraphs"]
        assert (
            graph_manifest["subgraphs"]["visual_fafb_core"]["shiu_glu_inhibitory_sensitivity"]
            is not None
        )
        ret_shiu = graph_manifest["subgraphs"]["visual_fafb_retino"]["shiu_glu_inhibitory_sensitivity"]
        assert ret_shiu is not None
        assert ret_shiu["glu_edges_changed"] > 0
        assert "holdout_conservative_nt" in ret_shiu
        assert "holdout_shiu_glu_inhibitory" in ret_shiu
        assert isinstance(ret_shiu["conclusions_changed"], bool)
        assert stage_doc["metrics_summary"]["f05_parity"]["holdout_c99_exact_parity"] == 1.0
    else:
        assert exit_code == 2
        assert stage_doc["execution_status"] == "partial"


def test_factory_offline_synthetic_surrogate_fallback(tmp_path: Path) -> None:
    real_root = find_repo_root()
    fake_root = tmp_path / "repo_no_derived"
    fake_root.mkdir(parents=True)
    shutil.copy2(real_root / "pyproject.toml", fake_root / "pyproject.toml")
    shutil.copytree(real_root / "configs", fake_root / "configs")
    shutil.copytree(real_root / "native", fake_root / "native")
    (fake_root / "src").symlink_to(real_root / "src")
    (fake_root / "data" / "derived").mkdir(parents=True)

    runs_root = tmp_path / "runs"
    exit_code, pipeline_status = run_pipeline(
        sequence="factory",
        profile="smoke",
        run_id="factory-fallback-test",
        offline=True,
        repo_root=fake_root,
        runs_root=runs_root,
        use_subprocess=True,
    )

    assert exit_code == 2
    assert pipeline_status.stages["factory"]["execution_status"] == "partial"

    stage_dir = runs_root / "factory-fallback-test" / "01_factory"
    _assert_all_artifacts_valid(stage_dir)

    stage_doc = read_json(stage_dir / "stage.json")
    assert stage_doc["execution_status"] == "partial"
    assert stage_doc["technical_verdict"] == "inconclusive"
    assert "missing_flywire_derived_tables" in stage_doc["pending_reasons"]

    shared = SharedReflexContract.from_dict(read_json(stage_dir / "shared_reflex.json"))
    assert shared.provenance == "synthetic_surrogate"
    assert shared.fallback_mode == "visual_fixture"
    assert shared.factory_execution_status == "partial"

    graph_manifest = read_json(stage_dir / "graph_manifest.json")
    assert graph_manifest["has_flywire_data"] is False
    assert graph_manifest["primary_provenance"] == "synthetic_surrogate"
