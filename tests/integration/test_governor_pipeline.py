"""Integration tests for full Stage 03 MB-GOVERNOR pipeline (smoke)."""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

from mosca.artifacts import read_json, read_jsonl, read_predictions_parquet
from mosca.runner import run_pipeline


def test_governor_smoke_stage_fixture_fallback(tmp_path: Path) -> None:
    """Verify full `smoke` execution using `mb_fixture` fallback when FlyWire Parquet is absent."""
    fake_repo = tmp_path / "repo"
    shutil.copytree(Path(__file__).resolve().parents[2] / "configs", fake_repo / "configs")
    (fake_repo / "pyproject.toml").write_text("[project]\nname='mosca'\n", encoding="utf-8")

    runs_root = tmp_path / "runs"
    rc, status = run_pipeline(
        sequence="governor",
        profile="smoke",
        run_id="smoke_fixture_test",
        offline=True,
        repo_root=fake_repo,
        runs_root=runs_root,
        use_subprocess=False,
    )
    # Fixture fallback marks execution_status="partial" (exit code 2) while emitting all evidence
    assert rc == 2
    gov_info = status.stages["governor"]
    assert gov_info["execution_status"] == "partial"

    gov_dir = runs_root / "smoke_fixture_test" / "03_governor"
    expected_files = (
        "stage.json",
        "graph_manifest.json",
        "policy_config.json",
        "frozen.json",
        "task_manifest.jsonl",
        "predictions.parquet",
        "session_events.jsonl",
        "benchmarks.json",
        "benchmark_samples.jsonl",
        "control_checks.json",
        "metrics.csv",
        "replay_justified_pause.md",
        "replay_productive_retry.md",
        "summary.md",
    )
    for fname in expected_files:
        assert (gov_dir / fname).is_file(), f"Missing artifact: {fname}"

    gm = read_json(gov_dir / "graph_manifest.json")
    assert gm["provenance"] == "synthetic_surrogate"
    assert gm["used_fixture_fallback"] is True
    assert gm["encoder_audit"]["passed"] is True

    frozen = read_json(gov_dir / "frozen.json")
    assert frozen["stage"] == "03_governor"

    preds = read_predictions_parquet(gov_dir / "predictions.parquet")
    assert len(preds) > 0
    assert all(p.provenance == "synthetic_surrogate" for p in preds)

    bench = read_json(gov_dir / "benchmarks.json")
    assert "in_process" in bench and "local_ipc" in bench
    assert bench["raw_samples_path"] == "benchmark_samples.jsonl"
    raw_samples = read_jsonl(gov_dir / "benchmark_samples.jsonl")
    assert len(raw_samples) == bench["raw_samples_count"] > 0
    assert {"in_process", "local_ipc"} == {s["track"] for s in raw_samples}
    assert bench["parity"]["quantized_reference_episode_parity"] == 1.0
    assert bench["parity"]["float_vs_fixed_episode_parity"] >= 0.95

    st = read_json(gov_dir / "stage.json")
    assert "toy_open_loop_prod_ok" in st["metrics_summary"]
    assert "toy_closed_loop_prod_ok" in st["metrics_summary"]

    with open(gov_dir / "metrics.csv", "r", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert any(r["split"] == "toy_open_loop" for r in csv_rows)
    assert any(r["split"] == "toy_closed_loop" for r in csv_rows)

    sess_events = read_jsonl(gov_dir / "session_events.jsonl")
    assert any(e.get("status") == "error" and e.get("review_required") is True for e in sess_events)
    assert any(e.get("status") == "idempotent_replay" for e in sess_events)
    assert any(e.get("event_kind") == "ttl_eviction" for e in sess_events)

    pause_md = (gov_dir / "replay_justified_pause.md").read_text(encoding="utf-8")
    retry_md = (gov_dir / "replay_productive_retry.md").read_text(encoding="utf-8")
    assert "PAUSE_LOOP" in pause_md
    assert "CONTINUE" in retry_md and "PAUSE_LOOP" not in retry_md

    summary_md = (gov_dir / "summary.md").read_text(encoding="utf-8")
    assert "Success Case:" in summary_md
    assert "False Positive Case:" in summary_md
    assert "False Negative Case:" in summary_md
    assert "M01" in summary_md and "M06" in summary_md


def test_governor_smoke_subprocess_flywire_or_fixture(tmp_path: Path) -> None:
    """Verify full subprocess dispatch of `governor` stage on repo root (uses FlyWire cache if present)."""
    repo_root = Path(__file__).resolve().parents[2]
    runs_root = tmp_path / "runs"
    rc, status = run_pipeline(
        sequence="governor",
        profile="smoke",
        run_id="smoke_subproc_test",
        offline=True,
        repo_root=repo_root,
        runs_root=runs_root,
        use_subprocess=True,
    )
    gov_dir = runs_root / "smoke_subproc_test" / "03_governor"
    st = read_json(gov_dir / "stage.json")
    assert st["execution_status"] in ("complete", "partial")
    assert rc in (0, 2)
    assert (gov_dir / "summary.md").is_file()
    assert (gov_dir / "metrics.csv").is_file()
    assert (gov_dir / "benchmark_samples.jsonl").is_file()
    assert "wasted_steps_completed" in (gov_dir / "metrics.csv").read_text(encoding="utf-8")
    assert "wasted_steps_censored" in (gov_dir / "metrics.csv").read_text(encoding="utf-8")

    # Verify provenance separation: baselines/random/rewired MUST NOT be labeled flywire_real
    subgraph_prov = read_json(gov_dir / "graph_manifest.json")["provenance"]
    preds = read_predictions_parquet(gov_dir / "predictions.parquet")
    with open(gov_dir / "metrics.csv", "r", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    for r in csv_rows:
        if r["policy"] in {
            "exact_state_counter",
            "cycle_detector_k",
            "cosine_window_8",
            "cosine_window_20",
            "encoder_only_control",
            "random_sparse",
            "no_governor",
        } or r["policy"].startswith("rewired_seed_"):
            assert r["provenance"] == "synthetic_surrogate", f"Misattributed provenance on {r['policy']}: {r['provenance']}"
        else:
            assert r["provenance"] == subgraph_prov
    for p in preds:
        if p.policy in {
            "exact_state_counter",
            "cycle_detector_k",
            "cosine_window_8",
            "cosine_window_20",
            "encoder_only_control",
            "random_sparse",
        } or p.policy.startswith("rewired_seed_"):
            assert p.provenance == "synthetic_surrogate"
        else:
            assert p.provenance == subgraph_prov
