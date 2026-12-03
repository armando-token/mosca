"""Unit and contract tests for `mosca.compare` (`scorecard.py` and `report.py`)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from mosca.artifacts import write_csv_atomic, write_json
from mosca.compare.report import run_stage
from mosca.compare.scorecard import (
    RUBRIC_AXES,
    build_scorecard,
    compute_weight_sensitivity,
    score_project_rubric,
)
from mosca.runner import StageContext, compute_upstream_hashes
from mosca.runtime import compute_config_hash, find_repo_root, get_code_fingerprint, load_configs


def _write_fake_stage(
    run_dir: Path,
    folder: str,
    stage_name: str,
    *,
    execution_status: str = "complete",
    technical_verdict: str = "passes",
    duration_s: float = 12.5,
    inputs: dict[str, Any] | None = None,
    metrics_summary: dict[str, Any] | None = None,
) -> None:
    sdir = run_dir / folder
    sdir.mkdir(parents=True, exist_ok=True)
    write_json(
        sdir / "stage.json",
        {
            "stage": stage_name,
            "run_id": run_dir.name,
            "execution_status": execution_status,
            "technical_verdict": technical_verdict,
            "started_utc": "2026-12-03T00:00:00Z",
            "finished_utc": "2026-12-03T00:00:12Z",
            "duration_s": duration_s,
            "inputs": inputs or {},
            "input_hashes": {"dataset_lock_hash": "abc123"},
            "code_git_sha": "test_sha",
            "config_hash": "cfg_sha",
            "seeds": {"master_seed": 20261203},
            "metrics_summary": metrics_summary or {},
            "pending_reasons": [],
            "error_log_path": None,
        },
    )


def _populate_synthetic_only_run(run_dir: Path) -> None:
    (run_dir / "00_env").mkdir(parents=True, exist_ok=True)
    write_json(
        run_dir / "00_env" / "env.json",
        {
            "timestamp_utc": "2026-12-03T00:00:00Z",
            "macos_version": "27.0.1",
            "build_version": "26A434",
            "hw_model": "Macmini9,1",
            "arch": "arm64",
            "total_ram_bytes": 8589934592,
            "free_disk_bytes": 100000000000,
            "cpu_logical": 8,
            "python_version": "3.11.11",
            "uv_version": "uv 0.13.0",
            "clang_version": "Apple clang 21.0.0",
            "clang_available": True,
            "blas_info": {},
            "opencv_version": "4.10.0",
            "opencv_threads": 1,
            "low_power_mode": False,
            "memory_pressure": "normal",
            "git_sha": "deadbeef",
            "git_dirty": False,
            "uv_lock_sha256": "lockhash",
            "network_ok": False,
            "cache_offline_ready": True,
            "determinism_check_passed": True,
        },
    )

    # Factory on synthetic_surrogate (perfect scores, but synthetic_surrogate MUST NOT qualify!)
    _write_fake_stage(
        run_dir,
        "01_factory",
        "factory",
        execution_status="partial",
        technical_verdict="inconclusive",
        inputs={"primary_subgraph": "visual_fixture", "primary_provenance": "synthetic_surrogate"},
        metrics_summary={
            "suite_verdicts": {"F01": "partial", "F02": "passes", "F03": "inconclusive", "F04": "passes", "F05": "passes", "F06": "passes"},
            "f02_level_b_holdout": {"n": 24, "balanced_accuracy": 0.96, "recall": 0.95, "fpr": 0.03},
            "f03_rewired_contrast": {"delta_ba": 0.25, "ci_low": 0.10, "ci_high": 0.40, "verdict": "inconclusive"},
            "f04_baseline_contrast": {"best_baseline": "logreg_flow", "best_baseline_ba": 0.90, "delta_ba": 0.06, "mcnemar_p_value": 0.25, "verdict": "passes"},
            "f05_parity": {"holdout_c99_exact_parity": 1.0, "float_vs_fixed_agreement": 1.0, "unexpected_overflow_count": 0},
            "f06_benchmark": {"replays_ok": 2, "replays_planned": 2, "c99_kernel_fps": 5000.0, "e2e_fps": 120.0, "single_process_ru_maxrss_mib": 140.0},
        },
    )
    write_json(
        run_dir / "01_factory" / "graph_manifest.json",
        {
            "has_flywire_data": False,
            "primary_subgraph": "visual_fixture",
            "primary_provenance": "synthetic_surrogate",
            "subgraphs": {"visual_fixture": {"n_nodes": 40, "n_edges": 120}},
            "f01": {},
        },
    )
    write_json(run_dir / "01_factory" / "control_checks.json", {"all_rewired_valid": True})
    write_json(
        run_dir / "01_factory" / "parity.json",
        {"holdout_c99_exact_parity": 1.0, "float_vs_fixed_agreement": 1.0, "unexpected_overflow_count": 0, "sanitizer_passed": True, "double_rebuild": {"passed": True}},
    )
    write_json(
        run_dir / "01_factory" / "benchmark.json",
        {"replays_ok": 2, "replays_planned": 2, "c99_kernel_fps": 5000.0, "e2e_fps": 120.0, "e2e_latency": {"p95_ms": 8.0}, "single_process_ru_maxrss_mib": 140.0},
    )
    (run_dir / "01_factory" / "summary.md").write_text(
        "- **Success case:** `case_s`\n- **False Positive case:** `case_fp`\n- **False Negative case:** `case_fn`\n",
        encoding="utf-8",
    )

    # WAKE also synthetic_surrogate
    _write_fake_stage(
        run_dir,
        "02_wake",
        "wake",
        execution_status="partial",
        technical_verdict="fails",
        inputs={"mb_provenance": "synthetic_surrogate"},
        metrics_summary={
            "w01_useful_coverage": 0.90,
            "w01_cosine_coverage": 0.90,
            "w01_call_reduction_vs_cosine": 0.25,
            "w01_passed": True,
            "w02_rewired_delta_cov": 0.0,
            "w03_lost_alerts": 0,
            "w03_p95_ratio": 1.10,
            "w03_passed": True,
            "w04_passed": True,
            "w05_status": "untested",
            "replays_identical": True,
        },
    )
    write_json(
        run_dir / "02_wake" / "graph_manifest.json",
        {"mb_wake": {"subgraph_name": "mb_fixture", "provenance": "synthetic_surrogate", "csr_nodes": 30, "csr_edges": 80, "rewired_by_degree_checks": [{"valid": True}]}},
    )
    write_json(
        run_dir / "02_wake" / "backend_latency.json",
        {"w03_reflex_under_load": {"lost_alerts": 0, "p95_alone_ms": 5.0, "p95_under_load_ms": 5.5, "p95_ratio": 1.1, "passed": True}, "w04_fault_injection": {"passed": True}, "w05_local_vlm": {"status": "untested"}, "replays": {"n_replays": 2, "identical": True}, "rss_mib": 120.0},
    )

    # Governor also synthetic_surrogate
    _write_fake_stage(
        run_dir,
        "03_governor",
        "governor",
        execution_status="partial",
        technical_verdict="fails",
        inputs={"provenance": "synthetic_surrogate"},
        metrics_summary={
            "provenance": "synthetic_surrogate",
            "m01_verdict": "passes",
            "m02_verdict": "passes",
            "m03_verdict": "fails",
            "m04_verdict": "passes",
            "m05_verdict": "passes",
            "m06_verdict": "passes",
            "holdout_recall": 0.95,
            "holdout_fpr": 0.02,
            "holdout_ba": 0.96,
            "best_baseline": "cosine_window_20",
            "best_baseline_ba": 0.95,
            "wasted_steps_reduction": 0.05,
            "rewired_delta_correct": 0.0,
            "rewired_delta_ci_low": -0.02,
            "rewired_delta_ci_high": 0.02,
            "replays_ok": 2,
            "replays_planned": 2,
            "q_ref_parity": 1.0,
            "float_fixed_parity": 1.0,
            "max_in_process_p95_ms": 0.4,
            "max_local_ipc_p95_ms": 1.5,
            "peak_rss_mib": 110.0,
        },
    )
    write_json(run_dir / "03_governor" / "graph_manifest.json", {"provenance": "synthetic_surrogate", "csr_info": {"csr_nodes": 30, "csr_edges": 80}})
    write_json(run_dir / "03_governor" / "control_checks.json", {"all_rewired_valid": True, "ablations": {}})
    write_json(run_dir / "03_governor" / "benchmarks.json", {"parity": {"q_shift": 10, "quantized_reference_episode_parity": 1.0, "float_vs_fixed_episode_parity": 1.0}, "max_in_process_p95_ms": 0.4, "max_local_ipc_p95_ms": 1.5, "peak_rss_mib": 110.0})


def test_na_rubric_bounds_no_midpoint_imputation() -> None:
    res = score_project_rubric(
        {
            "quality": 4.0,
            "wiring": None,
            "stability": 3.0,
            "reconstruction": None,
            "mac_cost": 2.0,
        }
    )
    assert res["midpoint_imputed"] is False
    assert res["has_na"] is True
    assert res["is_exact"] is False
    assert res["na_axes"] == ["wiring", "reconstruction"]
    assert res["axes"]["wiring"]["score"] == "NA"
    assert res["axes"]["wiring"]["numeric_score"] is None
    # min = 0.30*4 + 0.25*0 + 0.20*3 + 0.15*0 + 0.10*2 = 1.20 + 0.60 + 0.20 = 2.00
    # max = 0.30*4 + 0.25*4 + 0.20*3 + 0.15*4 + 0.10*2 = 2.00 + 1.00 + 0.60 = 3.60
    assert abs(res["min_score"] - 2.0) < 1e-6
    assert abs(res["max_score"] - 3.6) < 1e-6


def test_synthetic_surrogate_blocks_gate_and_names_continuation(tmp_path: Path) -> None:
    repo_root = find_repo_root()
    configs = load_configs(repo_root / "configs")
    run_dir = tmp_path / "runs" / "syn-only"
    _populate_synthetic_only_run(run_dir)

    sc = build_scorecard(run_dir, configs=configs)
    assert sc["overall_verdict"] == "ninguno califica"
    assert sc["selected_project"] is None
    for pname in ("factory", "wake", "governor"):
        assert sc["projects"][pname]["gate"]["gate_2_flywire_edges_present"] is False
        assert sc["projects"][pname]["gate"]["gate_tier"] == "fail"

    cont = sc["continuation"]
    assert cont is not None
    assert cont["best_continuation_candidate"] in {"factory", "wake", "governor"}
    assert len(cont["blocking_reasons"]) >= 1
    assert any("no_flywire_real_edges" in b for b in cont["blocking_reasons"])
    assert len(cont["decisive_test"]) > 20


def test_weight_sensitivity_detects_ranking_flip() -> None:
    base_w = {"quality": 0.30, "wiring": 0.25, "stability": 0.20, "reconstruction": 0.15, "mac_cost": 0.10}
    # Project A is slightly stronger in quality (4 vs 3), Project B is stronger in wiring (4 vs 3)
    # At base weights: A = 0.30*4 + 0.25*3 + 0.20*3 + 0.15*3 + 0.10*3 = 3.30
    #                  B = 0.30*3 + 0.25*4 + 0.20*3 + 0.15*3 + 0.10*3 = 3.25
    # Under +0.05 wiring / -0.05 quality: A = 0.25*4 + 0.30*3 + 1.35 = 3.25
    #                                      B = 0.25*3 + 0.30*4 + 1.35 = 3.30 -> B flips above A!
    r_a = score_project_rubric({"quality": 4.0, "wiring": 3.0, "stability": 3.0, "reconstruction": 3.0, "mac_cost": 3.0}, weights=base_w)
    r_b = score_project_rubric({"quality": 3.0, "wiring": 4.0, "stability": 3.0, "reconstruction": 3.0, "mac_cost": 3.0}, weights=base_w)
    r_c = score_project_rubric({"quality": 1.0, "wiring": 1.0, "stability": 1.0, "reconstruction": 1.0, "mac_cost": 1.0}, weights=base_w)

    def _entry(name: str, rub: dict[str, Any]) -> dict[str, Any]:
        return {
            "project": name,
            "gate": {"gate_tier": "full_pass"},
            "evidence": {"replays_ok": 5, "provenance": "flywire_real", "dependencies": []},
            "rubric": rub,
        }

    sens = compute_weight_sensitivity(
        {"factory": _entry("factory", r_a), "wake": _entry("wake", r_b), "governor": _entry("governor", r_c)},
        base_weights=base_w,
        shift=0.05,
        axes=("quality", "wiring", "stability"),
    )
    assert sens["base_top"] == "factory"
    assert sens["any_top_changed"] is True
    assert len(sens["scenarios"]) == 6
    flipped = [s for s in sens["scenarios"] if s["label"] == "+0.05 wiring / -0.05 quality"]
    assert len(flipped) == 1
    assert flipped[0]["top_project"] == "wake"
    assert flipped[0]["top_changed"] is True


def test_report_outputs_and_reproducer_fields(tmp_path: Path) -> None:
    repo_root = find_repo_root()
    configs = load_configs(repo_root / "configs")
    run_id = "cmp-report-test"
    run_dir = tmp_path / "runs" / run_id
    _populate_synthetic_only_run(run_dir)

    # Promote WAKE to flywire_real + mechanism ablation sensitivity + passing W01/W03/W04 -> provisional candidate!
    wake_stage = json.loads((run_dir / "02_wake" / "stage.json").read_text(encoding="utf-8"))
    wake_stage["execution_status"] = "complete"
    wake_stage["inputs"]["mb_provenance"] = "flywire_real"
    (run_dir / "02_wake" / "stage.json").write_text(json.dumps(wake_stage), encoding="utf-8")
    gm_wake = json.loads((run_dir / "02_wake" / "graph_manifest.json").read_text(encoding="utf-8"))
    gm_wake["mb_wake"]["provenance"] = "flywire_real"
    gm_wake["mb_wake"]["subgraph_name"] = "mb_wake"
    (run_dir / "02_wake" / "graph_manifest.json").write_text(json.dumps(gm_wake), encoding="utf-8")
    write_csv_atomic(
        run_dir / "02_wake" / "wake_metrics.csv",
        ["split", "policy", "provenance", "n_sessions", "novel_total", "novel_covered", "useful_coverage", "vlm_in_time_coverage", "false_wakes", "false_wakes_per_session", "false_wakes_per_min", "requests_issued", "calls_started", "calls_succeeded", "calls_timeout", "calls_dropped", "calls_deduped"],
        [
            {"split": "holdout", "policy": "mb_flywire", "provenance": "flywire_real", "n_sessions": 6, "novel_total": 30, "novel_covered": 27, "useful_coverage": 0.90, "vlm_in_time_coverage": 0.90, "false_wakes": 2, "false_wakes_per_session": 0.33, "false_wakes_per_min": 2.0, "requests_issued": 28, "calls_started": 28, "calls_succeeded": 28, "calls_timeout": 0, "calls_dropped": 0, "calls_deduped": 0},
            {"split": "holdout", "policy": "cosine_memory", "provenance": "synthetic_surrogate", "n_sessions": 6, "novel_total": 30, "novel_covered": 27, "useful_coverage": 0.90, "vlm_in_time_coverage": 0.90, "false_wakes": 8, "false_wakes_per_session": 1.33, "false_wakes_per_min": 8.0, "requests_issued": 40, "calls_started": 40, "calls_succeeded": 40, "calls_timeout": 0, "calls_dropped": 0, "calls_deduped": 0},
            {"split": "holdout", "policy": "rewired_by_degree_median", "provenance": "synthetic_surrogate", "n_sessions": 6, "novel_total": 30, "novel_covered": 27, "useful_coverage": 0.90, "vlm_in_time_coverage": 0.90, "false_wakes": 2, "false_wakes_per_session": 0.33, "false_wakes_per_min": 2.0, "requests_issued": 28, "calls_started": 28, "calls_succeeded": 28, "calls_timeout": 0, "calls_dropped": 0, "calls_deduped": 0},
            {"split": "holdout", "policy": "no_habituation", "provenance": "flywire_real", "n_sessions": 6, "novel_total": 30, "novel_covered": 27, "useful_coverage": 0.90, "vlm_in_time_coverage": 0.90, "false_wakes": 20, "false_wakes_per_session": 3.33, "false_wakes_per_min": 20.0, "requests_issued": 50, "calls_started": 50, "calls_succeeded": 50, "calls_timeout": 0, "calls_dropped": 0, "calls_deduped": 0},
        ],
    )

    stage_dir = run_dir / "04_compare"
    ctx = StageContext(
        run_id=run_id,
        profile="smoke",
        stage="compare",
        run_dir=run_dir,
        stage_dir=stage_dir,
        env_dir=run_dir / "00_env",
        repo_root=repo_root,
        configs=configs,
        profile_config=configs["base"]["profiles"]["smoke"],
        code_sha=get_code_fingerprint(repo_root),
        config_hash=compute_config_hash(configs, profile="smoke"),
        dataset_lock_hash="lock_test",
        upstream_hashes=compute_upstream_hashes(run_dir, "compare"),
    )
    status = run_stage(ctx)
    assert status.execution_status == "complete"

    for fname in ("decision.md", "scorecard.json", "comparison.csv", "reproducer.md", "stage.json"):
        assert (stage_dir / fname).is_file(), f"Missing {fname}"

    sc = json.loads((stage_dir / "scorecard.json").read_text(encoding="utf-8"))
    assert sc["overall_verdict"] == "candidato provisional"
    assert sc["selected_project"] == "wake"
    assert sc["projects"]["wake"]["gate"]["gate_2_provisional"] is True
    assert sc["projects"]["wake"]["gate"]["gate_2_strict"] is False

    # Verify comparison.csv Megaplan §8.3 columns
    with open(stage_dir / "comparison.csv", "r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3
    for col in (
        "proyecto",
        "grafo_y_funcion",
        "baseline_fuerte_y_delta",
        "control_real_vs_recableado",
        "demo_repetida",
        "medicion_mac_y_dependencias",
        "dictamen",
        "secondary_advantage_name",
        "secondary_advantage_delta",
    ):
        assert col in rows[0]

    # Verify delta_vs_baseline aligns strictly with primary_metric_value - baseline_value
    by_proj = {r["proyecto"]: r for r in rows}
    for pname, row in by_proj.items():
        pv = float(row["primary_metric_value"])
        bv = float(row["baseline_value"])
        dv = float(row["delta_vs_baseline"])
        assert abs(dv - (pv - bv)) < 1e-5, f"{pname}: delta={dv} != {pv}-{bv}"

    assert by_proj["DROSOPHILA-WAKE"]["secondary_advantage_name"] == "call_reduction_vs_cosine"
    assert abs(float(by_proj["DROSOPHILA-WAKE"]["secondary_advantage_delta"]) - 0.25) < 1e-5
    assert by_proj["MB-GOVERNOR"]["secondary_advantage_name"] == "wasted_steps_reduction"
    assert abs(float(by_proj["MB-GOVERNOR"]["secondary_advantage_delta"]) - 0.05) < 1e-5
    assert by_proj["CONNECTOME-FACTORY"]["secondary_advantage_delta"] == "NA"

    # Verify reproducer.md required fields
    repro = (stage_dir / "reproducer.md").read_text(encoding="utf-8")
    assert "mosca data fetch --sources flywire-lite" in repro
    assert "Macmini9,1" in repro
    assert "uv.lock" in repro
    assert "SHA-256" in repro
    assert "--sequence factory --profile smoke" in repro
    assert "--sequence wake --profile smoke" in repro
    assert "--sequence governor --profile smoke" in repro
