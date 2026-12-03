"""Contract tests for warehouse/governor CLI subcommands, `--resume`, timeouts, and E09 missing stages."""

from __future__ import annotations

import importlib
import json
import shutil
from pathlib import Path

import pytest

from mosca.artifacts import read_json, read_jsonl, read_parquet, write_json
from mosca.cli import main as cli_main
from mosca.runtime import find_repo_root
from mosca.warehouse.evaluate import (
    EPISODES_PARQUET_SCHEMA,
    _evaluate_extended_trigger,
    build_warehouse_report,
    run_warehouse_eval,
)


def _make_isolated_repo(tmp_path: Path) -> Path:
    real_root = find_repo_root()
    iso = tmp_path / "iso_repo"
    iso.mkdir(parents=True, exist_ok=True)
    for name in ("pyproject.toml", "uv.lock", "configs", "data", "src"):
        src = real_root / name
        dst = iso / name
        if src.exists() and not dst.exists():
            dst.symlink_to(src)
    return iso


def test_cli_subcommands_parsing_and_lazy_demo(capsys, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    iso = _make_isolated_repo(tmp_path)
    monkeypatch.setattr("mosca.cli.find_repo_root", lambda: iso)

    # 1. Simulate missing mosca.warehouse.demo_viewer -> exit code 2 with JSON payload
    real_import = importlib.import_module

    def fake_import(name: str, package: str | None = None):
        if name == "mosca.warehouse.demo_viewer":
            raise ModuleNotFoundError(f"Simulated missing module: {name}", name=name)
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    replay_dummy = tmp_path / "dummy.jsonl"
    replay_dummy.write_text("{}\n", encoding="utf-8")
    rc_demo = cli_main(["warehouse", "demo", "--replay", str(replay_dummy), "--speed", "2.0"])
    out_demo = json.loads(capsys.readouterr().out)
    assert rc_demo == 2
    assert out_demo["execution_status"] == "blocked"
    assert out_demo["reason"] == "missing_stage_implementation"

    # 2. Invalid profile -> exit code 1
    with pytest.raises(SystemExit) as exc_info:
        cli_main(["warehouse", "run", "--profile", "bogus", "--run-id", "x"])
    assert exc_info.value.code == 1


def test_warehouse_resume_skips_valid_and_invalidates_on_hash_mismatch(tmp_path: Path) -> None:
    real_root = find_repo_root()
    runs_root = tmp_path / "runs"

    # 1. Clean smoke run
    st1 = run_warehouse_eval(
        profile="smoke",
        run_id="wh-resume-01",
        offline=True,
        resume=False,
        repo_root=real_root,
        runs_root=runs_root,
    )
    assert st1["execution_status"] == "complete"
    assert st1["resumed_skipped_units"] == 0
    total_units = int(st1["total_units"])
    assert st1["completed_units"] == total_units

    # 2. Resume with identical hashes -> skips ALL units
    st2 = run_warehouse_eval(
        profile="smoke",
        run_id="wh-resume-01",
        offline=True,
        resume=True,
        repo_root=real_root,
        runs_root=runs_root,
    )
    assert st2["execution_status"] == "complete"
    assert st2["resumed_skipped_units"] == total_units
    assert st2["completed_units"] == total_units

    # 3. Mutate config_hash in one checkpoint -> invalidates ONLY that unit
    ckpt_dir = runs_root / "wh-resume-01" / "warehouse" / "checkpoints"
    one_ckpt = sorted(ckpt_dir.glob("smoke_w00__P1.json"))[0]
    ck_data = read_json(one_ckpt)
    ck_data["config_hash"] = "stale_hash_0000"
    write_json(one_ckpt, ck_data)

    st3 = run_warehouse_eval(
        profile="smoke",
        run_id="wh-resume-01",
        offline=True,
        resume=True,
        repo_root=real_root,
        runs_root=runs_root,
    )
    assert st3["execution_status"] == "complete"
    assert st3["resumed_skipped_units"] == total_units - 1
    assert st3["completed_units"] == total_units
    repaired = read_json(one_ckpt)
    assert repaired["config_hash"] != "stale_hash_0000"

    # 4. Mutate scenario_hash in P0 checkpoint -> invalidates P0 + dependent units for that world
    p0_ckpt = ckpt_dir / "smoke_w01__P0.json"
    p0_data = read_json(p0_ckpt)
    p0_data["scenario_hash"] = "modified_scenario_hash"
    write_json(p0_ckpt, p0_data)

    st4 = run_warehouse_eval(
        profile="smoke",
        run_id="wh-resume-01",
        offline=True,
        resume=True,
        repo_root=real_root,
        runs_root=runs_root,
    )
    assert st4["execution_status"] == "complete"
    assert st4["resumed_skipped_units"] < total_units


def test_warehouse_max_duration_partial_and_resume(tmp_path: Path) -> None:
    real_root = find_repo_root()
    runs_root = tmp_path / "runs"

    # Immediate max_duration_s=0.0 stops cleanly, allowing subsequent --resume to complete
    st_part = run_warehouse_eval(
        profile="smoke",
        run_id="wh-budget-01",
        offline=True,
        resume=False,
        max_duration_s=0.0,
        repo_root=real_root,
        runs_root=runs_root,
    )
    assert st_part["execution_status"] == "partial"
    assert any("max_duration_exceeded" in r for r in st_part["pending_reasons"])

    st_resumed = run_warehouse_eval(
        profile="smoke",
        run_id="wh-budget-01",
        offline=True,
        resume=True,
        repo_root=real_root,
        runs_root=runs_root,
    )
    assert st_resumed["execution_status"] == "complete"


def test_warehouse_policy_timeout_logging(tmp_path: Path) -> None:
    real_root = find_repo_root()
    runs_root = tmp_path / "runs"

    # Policy timeout logs explicit failure record with reproduction context and inconclusive episode
    st_to = run_warehouse_eval(
        profile="smoke",
        run_id="wh-timeout-01",
        offline=True,
        resume=False,
        policy_timeout_s=0.0,
        repo_root=real_root,
        runs_root=runs_root,
    )
    assert st_to["failures_count"] > 0
    assert st_to["execution_status"] == "partial"
    failures_path = runs_root / "wh-timeout-01" / "warehouse" / "failures.jsonl"
    assert failures_path.is_file()
    failures = read_jsonl(failures_path)
    assert len(failures) == st_to["failures_count"]
    assert failures[0]["error_type"] == "policy_timeout"
    assert "world_id" in failures[0] and "scenario_hash" in failures[0] and "arm" in failures[0]


def test_e09_missing_upstream_stages_report_na_inconclusive(tmp_path: Path) -> None:
    real_root = find_repo_root()
    runs_root = tmp_path / "runs"

    # Empty run_id with zero upstream stages -> report handles gracefully with NA / inconclusive
    rep = build_warehouse_report(
        run_id="missing-stages-run",
        profile="smoke",
        repo_root=real_root,
        runs_root=runs_root,
    )
    assert rep["execution_status"] == "partial"
    assert rep["software_verdict"] == "inconclusive"
    assert rep["h1_verdict"] == "inconclusive"
    assert rep["h2_verdict"] == "NA"
    assert rep["hardware"] == "untested"
    assert rep["hardware_gate"] == "Estado físico pendiente"

    run_dir = runs_root / "missing-stages-run"
    assert (run_dir / "run_manifest.json").is_file()
    assert (run_dir / "legacy_audit.json").is_file()
    assert read_json(run_dir / "legacy_audit.json")["status"] == "NA"
    frozen = read_json(run_dir / "frozen.json")
    assert frozen["governor"] is None and frozen["warehouse"] is None
    tbl = read_parquet(run_dir / "episodes.parquet")
    assert tbl.schema.equals(EPISODES_PARQUET_SCHEMA)
    assert tbl.num_rows == 0
    verdict_md = (run_dir / "verdict.md").read_text(encoding="utf-8")
    assert "inconclusive" in verdict_md
    assert "NA" in verdict_md


def test_extended_trigger_rule_programmatic() -> None:
    # Rule 1: H2 > 0 & CI crosses 0
    r1 = _evaluate_extended_trigger(
        {"contrasts": {"h2_high_congestion": {"estimate": 0.04, "ci_low": -0.01}, "secondary_blocked_ticks": {"estimate": 0.1, "ci_low": 0.0}}},
        "fails",
        "standard",
    )
    assert r1["triggered"] is True

    # Rule 2: H2 < 5% & secondary blocked >= 20% with CI > 0
    r2 = _evaluate_extended_trigger(
        {"contrasts": {"h2_high_congestion": {"estimate": 0.02, "ci_low": -0.02}, "secondary_blocked_ticks": {"estimate": 0.25, "ci_low": 0.05}}},
        "inconclusive",
        "standard",
    )
    assert r2["triggered"] is True

    # Decisive pass -> skipped
    r_skip = _evaluate_extended_trigger(
        {"contrasts": {"h2_high_congestion": {"estimate": 0.12, "ci_low": 0.04}, "secondary_blocked_ticks": {"estimate": 0.30, "ci_low": 0.10}}},
        "passes",
        "standard",
    )
    assert r_skip["triggered"] is False
    assert r_skip["status"] == "extended_skipped_decisive_standard"
