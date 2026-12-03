"""Integration tests for full WAKE `run_stage` pipeline (including real & fallback shared_reflex.json)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mosca.artifacts import (
    FrozenManifest,
    SharedReflexContract,
    StageStatus,
    read_json,
    read_jsonl,
    write_json,
)
from mosca.factory.export import compile_native_kernel, write_graph_v1
from mosca.factory.lif import LIFParams
from mosca.runner import StageContext
from mosca.runtime import (
    compute_config_hash,
    find_repo_root,
    get_code_fingerprint,
    load_configs,
    sha256_file,
)
from mosca.seeds import audit_split_cases
from mosca.vision.feature import (
    FlowQuantileNormalizer,
    build_spatial_input_projection,
    extract_flow_from_frames,
)
from mosca.vision.fixtures import build_visual_fixture_arrays, make_fixture_clip
from mosca.wake.eval import run_stage


def _make_wake_ctx(
    tmp_path: Path,
    *,
    mode: str = "missing",
) -> StageContext:
    repo_root = find_repo_root()
    configs = load_configs(repo_root / "configs")
    run_id = f"wake_integ_{mode}"
    run_dir = tmp_path / "runs" / run_id
    stage_dir = run_dir / "02_wake"
    env_dir = run_dir / "00_env"
    factory_dir = run_dir / "01_factory"
    stage_dir.mkdir(parents=True, exist_ok=True)
    env_dir.mkdir(parents=True, exist_ok=True)
    factory_dir.mkdir(parents=True, exist_ok=True)

    master_seed = int(configs["base"]["general"]["master_seed"])

    if mode == "real":
        vg = build_visual_fixture_arrays()
        proj = build_spatial_input_projection(len(vg.input_nodes))
        native_dir = factory_dir / "native"
        native_dir.mkdir(parents=True, exist_ok=True)
        proj_path = native_dir / "reflex_projection.npy"
        np.save(proj_path, proj)
        proj_sha = sha256_file(proj_path)

        loom_clip = make_fixture_clip("looming", t_steps=10, master_seed=master_seed)
        rec_clip = make_fixture_clip("receding", t_steps=10, master_seed=master_seed)
        norm = FlowQuantileNormalizer(quantile=0.95).fit(
            [extract_flow_from_frames(loom_clip), extract_flow_from_frames(rec_clip)]
        )
        params = LIFParams(dt_ms=0.5, input_scale=1.5, readout_window_steps=10, k_readout=1, q_shift=10)
        gv1_path, gv1_sha = write_graph_v1(
            native_dir / "reflex_primary.gv1",
            params=params,
            weight_scale=1.5,
            graph=vg,
        )
        comp = compile_native_kernel(native_dir / "mosca_lif", repo_root=repo_root)
        native_bin = comp["bin_path"] if comp["success"] else None

        contract = SharedReflexContract(
            schema_version="1.0",
            provenance="mixed",
            factory_execution_status="complete",
            factory_verdict="passes",
            vision_adapter_spec={
                "grid_rows": 8,
                "grid_cols": 8,
                "channels": 4,
                "flow_method": "farneback",
                "frame_duration_ms": 10.0,
                "dt_ms": 0.5,
                "normalizer": norm.to_dict(),
                "projection_path": str(proj_path),
                "projection_sha256": proj_sha,
                "n_inputs": int(len(vg.input_nodes)),
            },
            calibration_stats={"primary_subgraph": "visual_fafb_retino"},
            selected_recipe={
                "recipe_id": "k1_s1.50",
                "dt_ms": 0.5,
                "input_scale": 1.5,
                "readout_window_steps": 10,
                "k_readout": 1,
                "q_shift": 10,
                "weight_scale": 1.5,
            },
            graph_v1_path=str(gv1_path),
            graph_v1_sha256=gv1_sha,
            native_bin_path=str(native_bin) if native_bin else None,
            fallback_mode=None,
        )
        write_json(factory_dir / "shared_reflex.json", contract.to_dict())
    elif mode == "incomplete":
        contract = SharedReflexContract(
            schema_version="1.0",
            provenance="mixed",
            factory_execution_status="complete",
            factory_verdict="passes",
            vision_adapter_spec={"grid_rows": 8, "grid_cols": 8, "channels": 4},
            calibration_stats={},
            selected_recipe={"recipe_id": "k1_s1.50"},
            graph_v1_path=None,
            graph_v1_sha256=None,
            native_bin_path=None,
            fallback_mode=None,
        )
        write_json(factory_dir / "shared_reflex.json", contract.to_dict())

    return StageContext(
        run_id=run_id,
        profile="smoke",
        stage="wake",
        run_dir=run_dir,
        stage_dir=stage_dir,
        env_dir=env_dir,
        repo_root=repo_root,
        configs=configs,
        profile_config=configs["base"]["profiles"]["smoke"],
        code_sha=get_code_fingerprint(repo_root),
        config_hash=compute_config_hash(configs, profile="smoke"),
        dataset_lock_hash="test_lock",
        offline=True,
        enable_local_vlm=False,
        upstream_hashes={},
        master_seed=master_seed,
    )


def test_wake_smoke_stage_with_missing_shared_reflex_fallback(tmp_path: Path) -> None:
    ctx = _make_wake_ctx(tmp_path, mode="missing")
    status = run_stage(ctx)
    assert isinstance(status, StageStatus)
    assert status.stage == "wake"
    assert status.execution_status == "partial"

    expected_files = (
        "graph_manifest.json",
        "dependency_reflex.json",
        "session_manifest.jsonl",
        "frozen.json",
        "events.jsonl",
        "wake_metrics.csv",
        "backend_latency.json",
        "w03_samples.jsonl",
        "compass_metrics.json",
        "summary.md",
    )
    for fname in expected_files:
        assert (ctx.stage_dir / fname).is_file(), f"Missing artifact: {fname}"

    dep = read_json(ctx.stage_dir / "dependency_reflex.json")
    assert dep["present"] is False
    assert dep["fallback_used"] is True
    assert dep["fallback_mode"] == "visual_fixture"
    assert dep["provenance"] == "synthetic_surrogate"

    frozen = FrozenManifest.from_dict(read_json(ctx.stage_dir / "frozen.json"))
    assert frozen.stage == "wake"

    sess_rows = read_jsonl(ctx.stage_dir / "session_manifest.jsonl")
    assert len(sess_rows) == 12
    assert audit_split_cases(sess_rows).passed is True

    blat = read_json(ctx.stage_dir / "backend_latency.json")
    w03 = blat["w03_reflex_under_load"]
    assert w03["lost_alerts"] == 0
    assert len(w03["interleaved_round_orders"]) >= 3
    assert set(w03["reflex_alone"]["stage_latency"].keys()) == {"encode", "kernel", "scheduler", "e2e"}
    assert "projection_seed_sensitivity" in blat
    assert blat["w04_fault_injection"]["passed"] is True
    assert blat["w05_local_vlm"]["status"] == "untested"
    assert blat["replays"]["identical"] is True

    gm = read_json(ctx.stage_dir / "graph_manifest.json")
    assert "projection_seed_sensitivity" in gm
    assert "projection_seed_sensitivity" in status.metrics_summary

    w03_samples = read_jsonl(ctx.stage_dir / "w03_samples.jsonl")
    assert len(w03_samples) == 2 * 3 * 30  # 2 modes * 3 rounds * 30 ops

    cmp_m = read_json(ctx.stage_dir / "compass_metrics.json")
    assert cmp_m["w06_verdict"] == "passes"

    summary_txt = (ctx.stage_dir / "summary.md").read_text(encoding="utf-8")
    assert "Success (TP):" in summary_txt
    assert "False Positive (FP):" in summary_txt
    assert "False Negative (FN):" in summary_txt
    assert "Projection Seed Sensitivity:" in summary_txt


def test_wake_smoke_stage_with_real_graph_v1_shared_reflex(tmp_path: Path) -> None:
    ctx = _make_wake_ctx(tmp_path, mode="real")
    status = run_stage(ctx)
    assert isinstance(status, StageStatus)
    assert status.execution_status == "complete"

    dep = read_json(ctx.stage_dir / "dependency_reflex.json")
    assert dep["present"] is True
    assert dep["loaded"] is True
    assert dep["fallback_used"] is False
    assert dep["provenance"] == "mixed"
    assert dep["graph_v1_loaded"] is True
    assert dep["projection_loaded"] is True
    assert dep["normalizer_source"] == "vision_adapter_spec"
    assert dep["c99_verified"] is True
    assert status.metrics_summary["w03_lost_alerts"] == 0
    assert status.metrics_summary["w04_passed"] is True
    assert status.metrics_summary["w05_status"] == "untested"


def test_wake_smoke_stage_with_incomplete_shared_reflex_falls_back(tmp_path: Path) -> None:
    ctx = _make_wake_ctx(tmp_path, mode="incomplete")
    status = run_stage(ctx)
    assert status.execution_status == "partial"
    dep = read_json(ctx.stage_dir / "dependency_reflex.json")
    assert dep["present"] is True
    assert dep["fallback_used"] is True
    assert dep["provenance"] == "synthetic_surrogate"
    assert dep["graph_v1_loaded"] is False
