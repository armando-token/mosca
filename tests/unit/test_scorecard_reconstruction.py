"""Unit tests for scorecard pipeline_runtime_s vs timed_reconstruction_s separation."""

from __future__ import annotations

import json
from pathlib import Path

from mosca.artifacts import write_json
from mosca.compare.report import run_stage
from mosca.compare.scorecard import (
    build_scorecard,
    read_scorecard_with_legacy_compat,
)
from mosca.runner import StageContext, compute_upstream_hashes
from mosca.runtime import compute_config_hash, find_repo_root, get_code_fingerprint, load_configs


def _write_timed_fake_stages(run_dir: Path, durations: dict[str, float]) -> None:
    mapping = {"factory": "01_factory", "wake": "02_wake", "governor": "03_governor"}
    for stage_name, folder in mapping.items():
        sdir = run_dir / folder
        sdir.mkdir(parents=True, exist_ok=True)
        write_json(
            sdir / "stage.json",
            {
                "stage": stage_name,
                "run_id": run_dir.name,
                "execution_status": "partial",
                "technical_verdict": "inconclusive",
                "started_utc": "2026-12-03T00:00:00Z",
                "finished_utc": "2026-12-03T00:01:00Z",
                "duration_s": durations[stage_name],
                "inputs": {},
                "input_hashes": {},
                "code_git_sha": "sha",
                "config_hash": "cfg",
                "seeds": {"master_seed": 20261203},
                "metrics_summary": {},
                "pending_reasons": [],
                "error_log_path": None,
            },
        )


def test_four_minute_run_without_timed_trial_is_unknown(tmp_path: Path) -> None:
    repo_root = find_repo_root()
    configs = load_configs(repo_root / "configs")
    run_dir = tmp_path / "runs" / "four-min-no-trial"
    # 240.0 seconds (4 minutes) total measured pipeline runtime, no reconstruction_trial.json
    _write_timed_fake_stages(run_dir, {"factory": 120.0, "wake": 80.0, "governor": 40.0})

    sc = build_scorecard(run_dir, configs=configs)
    risks = sc["risks_and_gaps"]
    assert risks["pipeline_runtime_s"] == 240.0
    assert risks["measured_pipeline_duration_s"] == 240.0
    assert risks["timed_reconstruction_s"] is None
    assert risks["rebuild_feasible_within_5h"] == "unknown"
    assert risks["legacy_pipeline_runtime_estimator"] is False

    # Verify report.py §7 renders pipeline_runtime_s, timed_reconstruction_s, and unknown status
    stage_dir = run_dir / "04_compare"
    ctx = StageContext(
        run_id="four-min-no-trial",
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
    run_stage(ctx)
    dec_md = (stage_dir / "decision.md").read_text(encoding="utf-8")
    assert "pipeline_runtime_s" in dec_md
    assert "timed_reconstruction_s" in dec_md
    assert "rebuild_feasible_within_5h=unknown" in dec_md


def test_scorecard_with_timed_reconstruction_trial(tmp_path: Path) -> None:
    repo_root = find_repo_root()
    configs = load_configs(repo_root / "configs")

    # Fast timed reconstruction (< 5h) -> True
    run_fast = tmp_path / "runs" / "timed-fast"
    _write_timed_fake_stages(run_fast, {"factory": 100.0, "wake": 80.0, "governor": 60.0})
    write_json(run_fast / "reconstruction_trial.json", {"measured_s": 1234.567})
    sc_fast = build_scorecard(run_fast, configs=configs)
    assert sc_fast["risks_and_gaps"]["pipeline_runtime_s"] == 240.0
    assert sc_fast["risks_and_gaps"]["timed_reconstruction_s"] == 1234.567
    assert sc_fast["risks_and_gaps"]["rebuild_feasible_within_5h"] is True

    # Slow timed reconstruction (> 5h = 18000s) -> False
    run_slow = tmp_path / "runs" / "timed-slow"
    _write_timed_fake_stages(run_slow, {"factory": 100.0, "wake": 80.0, "governor": 60.0})
    write_json(run_slow / "reconstruction_trial.json", {"measured_s": 19500.0})
    sc_slow = build_scorecard(run_slow, configs=configs)
    assert sc_slow["risks_and_gaps"]["pipeline_runtime_s"] == 240.0
    assert sc_slow["risks_and_gaps"]["timed_reconstruction_s"] == 19500.0
    assert sc_slow["risks_and_gaps"]["rebuild_feasible_within_5h"] is False


def test_read_scorecard_with_legacy_compat(tmp_path: Path) -> None:
    legacy_sc_path = tmp_path / "legacy_scorecard.json"
    legacy_payload = {
        "schema_version": "compare_scorecard_v1",
        "overall_verdict": "ninguno califica",
        "risks_and_gaps": {
            "five_hour_event_window_s": 18000,
            "measured_pipeline_duration_s": 263.078,
            "rebuild_feasible_within_5h": True,
        },
    }
    legacy_sc_path.write_text(json.dumps(legacy_payload), encoding="utf-8")

    loaded = read_scorecard_with_legacy_compat(legacy_sc_path)
    assert loaded["legacy_pipeline_runtime_estimator"] is True
    assert loaded["risks_and_gaps"]["legacy_pipeline_runtime_estimator"] is True
    assert loaded["risks_and_gaps"]["pipeline_runtime_s"] == 263.078
    assert loaded["risks_and_gaps"]["measured_pipeline_duration_s"] == 263.078
    assert loaded["risks_and_gaps"]["timed_reconstruction_s"] is None
    assert loaded["risks_and_gaps"]["rebuild_feasible_within_5h"] is True

    # Also test against real legacy scorecard if present
    repo_root = find_repo_root()
    real_legacy = repo_root / "runs" / "macmini-std-20261203T081129Z" / "04_compare" / "scorecard.json"
    if real_legacy.is_file():
        real_loaded = read_scorecard_with_legacy_compat(real_legacy)
        assert real_loaded["legacy_pipeline_runtime_estimator"] is True
        assert real_loaded["risks_and_gaps"]["timed_reconstruction_s"] is None
        assert real_loaded["risks_and_gaps"]["pipeline_runtime_s"] == 263.078
