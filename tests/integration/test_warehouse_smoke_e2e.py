"""Integration & E09 reproducibility tests for `mosca warehouse run --profile smoke` + `report`."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from mosca.artifacts import read_json, read_jsonl, read_parquet
from mosca.cli import main as cli_main
from mosca.runtime import find_repo_root
from mosca.warehouse.engine import WarehouseSimulator
from mosca.warehouse.evaluate import (
    EPISODES_PARQUET_SCHEMA,
    _extract_common_replay_episodes,
    run_warehouse_eval,
)
from mosca.warehouse.planner import StaticDistanceCache
from mosca.warehouse.scenario import generate_profile_scenarios, load_warehouse_config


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


def test_warehouse_smoke_e2e_cli_and_r5_artifacts(
    capsys, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    iso = _make_isolated_repo(tmp_path)
    monkeypatch.setattr("mosca.cli.find_repo_root", lambda: iso)

    run_id = "smoke-e2e-01"
    rc_run = cli_main(["warehouse", "run", "--profile", "smoke", "--run-id", run_id, "--offline"])
    out_run = json.loads(capsys.readouterr().out)
    assert rc_run == 0
    assert out_run["execution_status"] == "complete"
    assert out_run["inputs"]["workers"] == 1  # Enforced when RAM < 16 GiB
    assert out_run["inputs"]["provenance"] == "flywire_real"

    rc_rep = cli_main(["warehouse", "report", "--run-id", run_id, "--profile", "smoke"])
    out_rep = json.loads(capsys.readouterr().out)
    assert rc_rep == 0
    assert out_rep["hardware"] == "untested"
    assert out_rep["hardware_reason"] == "no_uno_q_device_attached"
    assert out_rep["hardware_gate"] == "Estado físico pendiente"

    # Verify all R5 artifacts exist in BOTH runs/<run_id>/ and reports/<run_id>/
    for base_dir in (iso / "runs" / run_id, iso / "reports" / run_id):
        for fname in (
            "run_manifest.json",
            "legacy_audit.json",
            "frozen.json",
            "scenarios.jsonl",
            "per_world.csv",
            "episodes.parquet",
            "interventions.jsonl",
            "controls.json",
            "benchmarks.json",
            "verdict.md",
            "reproducer.md",
            "decision_report.md",
        ):
            assert (base_dir / fname).is_file(), f"Missing {base_dir / fname}"

        replays_dir = base_dir / "replays"
        for rname in ("solved_deadlock.jsonl", "legitimate_wait.jsonl", "failure_case.jsonl"):
            rp = replays_dir / rname
            assert rp.is_file(), f"Missing replay {rp}"
            frames = read_jsonl(rp)
            assert len(frames) > 0
            f0 = frames[0]
            assert f0["schema_version"] == "warehouse_replay_frame_v1"
            assert f0["decision_source"] == "Mac"
            assert "grid" in f0 and "width" in f0["grid"] and "height" in f0["grid"]
            assert "scenario_meta" in f0 and "world_id" in f0
            assert "P3" in f0["arms"] and "comparator" in f0["arms"]
            assert len(f0["arms"]["P3"]["robots"]) > 0

    # Verify per_world.csv invariants: 0 collisions & exact order conservation in every arm
    with open(iso / "runs" / run_id / "per_world.csv", "r", encoding="utf-8", newline="") as fh:
        pw_rows = list(csv.DictReader(fh))
    assert len(pw_rows) > 0
    arms_seen = {r["arm"] for r in pw_rows}
    assert {"P0", "P1", "P2", "P3", "P5:random_sparse", "P5:abl_no_apl", "P5:abl_no_habituation", "P5:abl_no_progress"}.issubset(arms_seen)
    assert any(a.startswith("P4:rewired_seed_") for a in arms_seen)

    for r in pw_rows:
        assert int(r["committed_collisions"]) == 0
        emitted = int(r["orders_emitted"])
        comp = int(r["orders_completed"])
        canc = int(r["orders_cancelled"])
        pend = int(r["orders_pending"])
        assert emitted == comp + canc + pend

    # Verify episodes.parquet schema and non-negative wasted_steps
    ep_tbl = read_parquet(iso / "runs" / run_id / "episodes.parquet")
    assert ep_tbl.schema.equals(EPISODES_PARQUET_SCHEMA)
    assert ep_tbl.num_rows > 0
    for w in ep_tbl.column("wasted_steps").to_pylist():
        assert w >= 0.0

    # Verify combined frozen.json, controls.json, benchmarks.json schemas
    frozen = read_json(iso / "runs" / run_id / "frozen.json")
    assert frozen["schema_version"] == "frozen_combined_v1"
    assert "governor" in frozen and "warehouse" in frozen
    assert frozen["warehouse"]["provenance"] == "flywire_real"
    # Regression: active-transit calibration must not collapse to vacuous 0.99
    assert float(frozen["warehouse"]["selected_mb_threshold"]) < 0.985
    p3_auth_total = sum(int(r["interventions_authorized"]) for r in pw_rows if r["arm"] == "P3")
    assert p3_auth_total > 0

    # Verify solved_deadlock.jsonl demonstrates real P3 intervention & recovery
    solved_frames = read_jsonl(iso / "reports" / run_id / "replays" / "solved_deadlock.jsonl")
    assert any(int(f["arms"]["P3"]["interventions_authorized"]) > 0 for f in solved_frames)
    solved_iv_states = {
        iv["state"]
        for f in solved_frames
        for iv in f["arms"]["P3"].get("interventions", [])
    }
    assert "intervention_authorized" in solved_iv_states
    assert "recovered" in solved_iv_states

    controls = read_json(iso / "runs" / run_id / "controls.json")
    assert controls["schema_version"] == "controls_combined_v1"
    assert controls["warehouse"]["p4_all_valid"] is True
    assert len(controls["warehouse"]["p4_rewired_seeds"]) == 5
    # D3 Common Replay detection metrics published per arm
    d3_det = controls["warehouse"]["common_replay_detection"]["per_arm"]
    assert "P3" in d3_det and "recall" in d3_det["P3"] and "false_intervention_rate" in d3_det["P3"]

    verdict_md = (iso / "reports" / run_id / "verdict.md").read_text(encoding="utf-8")
    assert "Detection (D3 — Common Replay)" in verdict_md
    assert "P3(low/med)=" in verdict_md
    repro_md = (iso / "reports" / run_id / "reproducer.md").read_text(encoding="utf-8")
    assert f"--export-html reports/{run_id}/demo/index.html" in repro_md

    bench = read_json(iso / "runs" / run_id / "benchmarks.json")
    assert bench["schema_version"] == "benchmarks_combined_v1"
    assert set(bench["warehouse"]["sessions"].keys()) == {"1", "8", "32"}


def test_common_replay_active_transit_only_regression() -> None:
    cfg = load_warehouse_config()
    sc = generate_profile_scenarios("smoke", 20261203, cfg)[0]
    p0_res = WarehouseSimulator(sc, arm="P0", config=cfg, distance_cache=StaticDistanceCache()).run()
    episodes = _extract_common_replay_episodes(sc, p0_res)
    assert len(episodes) > 0
    for ep in episodes:
        for ev in ep.events:
            assert ev.task_family in {"warehouse_to_pickup", "warehouse_to_drop"}


def test_warehouse_smoke_deterministic_identical_seed_reproducibility(tmp_path: Path) -> None:
    real_root = find_repo_root()
    runs_root = tmp_path / "runs"

    run_warehouse_eval(
        profile="smoke",
        run_id="det-a",
        offline=True,
        repo_root=real_root,
        runs_root=runs_root,
    )
    run_warehouse_eval(
        profile="smoke",
        run_id="det-b",
        offline=True,
        repo_root=real_root,
        runs_root=runs_root,
    )

    dir_a = runs_root / "det-a" / "warehouse"
    dir_b = runs_root / "det-b" / "warehouse"

    # Scenarios identical
    assert read_jsonl(dir_a / "scenarios.jsonl") == read_jsonl(dir_b / "scenarios.jsonl")

    # Frozen configuration identical (excluding timestamp)
    fa = read_json(dir_a / "frozen.json")
    fb = read_json(dir_b / "frozen.json")
    fa.pop("created_utc", None)
    fb.pop("created_utc", None)
    assert fa == fb

    # Functional simulation results identical across all worlds/arms
    with open(dir_a / "per_world.csv", "r", encoding="utf-8", newline="") as fh:
        rows_a = list(csv.DictReader(fh))
    with open(dir_b / "per_world.csv", "r", encoding="utf-8", newline="") as fh:
        rows_b = list(csv.DictReader(fh))
    assert len(rows_a) == len(rows_b)
    for ra, rb in zip(rows_a, rows_b):
        ra_c = {k: v for k, v in ra.items() if k != "runtime_s"}
        rb_c = {k: v for k, v in rb.items() if k != "runtime_s"}
        assert ra_c == rb_c

    # Episode adjudications identical
    assert read_parquet(dir_a / "episodes.parquet").to_pylist() == read_parquet(dir_b / "episodes.parquet").to_pylist()
