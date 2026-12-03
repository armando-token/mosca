"""E08 performance benchmarks: 1, 8, 32 sessions under `idle` & `under_load`, bytes/obs, RSS, <=5ms p95."""

from __future__ import annotations

from mosca.governor.candidates import _load_mb_bundle
from mosca.governor.policies import MBPolicyConfig, build_governor_csr
from mosca.runtime import find_repo_root
from mosca.warehouse.evaluate import run_warehouse_benchmarks


def test_e08_session_latency_idle_and_under_load_and_rss() -> None:
    root = find_repo_root()
    bundle, _ = _load_mb_bundle(root, 20261203, "mb_governor_v1")
    csr, _ = build_governor_csr(bundle)
    cfg = MBPolicyConfig(pause_threshold=0.55, seed=20261203)

    bench = run_warehouse_benchmarks(
        csr,
        config=cfg,
        session_loads=(1, 8, 32),
        warmup_ops=20,
        rounds=3,
        ops_per_round=200,
        repo_root=root,
        target_p95_ms=5.0,
    )

    assert bench["schema_version"] == "warehouse_benchmarks_v1"
    assert bench["blas_threads"] == 1
    assert bench["observation_bytes_mean"] > 0.0
    assert bench["peak_rss_mib"] < 1024.0

    for cond in ("idle", "under_load"):
        assert cond in bench["conditions"]
        cond_res = bench["conditions"][cond]
        assert cond_res["cpu_load_condition"] == cond
        assert cond_res["observation_bytes_mean"] > 0.0
        for s_key in ("1", "8", "32"):
            assert s_key in cond_res["sessions"]
            entry = cond_res["sessions"][s_key]
            assert entry["rounds"] >= 3
            assert entry["ops_per_round"] >= 200
            assert entry["total_samples"] >= 600
            # Separate encode, kernel, IPC overhead, and E2E
            for metric_blk in ("e2e", "kernel", "ipc_overhead", "encode"):
                assert metric_blk in entry
                assert entry[metric_blk]["p95_ms"] is not None
                assert entry[metric_blk]["p95_ms"] >= 0.0

    assert bench["p95_at_32_sessions_ms"] is not None
    assert bench["p95_at_32_sessions_ms"] <= 5.0
    assert bench["within_target_p95"] is True
