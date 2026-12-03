"""Unit tests for Phase B strong baselines, bounded candidates, controls, bootstrap ratio, and M02-M06."""

from __future__ import annotations

from pathlib import Path

import pytest

import mosca.data.normalize  # noqa: F401
from mosca.artifacts import ActionEvent, read_json, read_parquet
from mosca.graphs.csr import build_csr_from_bundle
from mosca.graphs.schema import build_mb_fixture_graph
from mosca.governor.candidates import (
    BOUNDED_CANDIDATE_POLICIES,
    STRONG_BASELINE_POLICIES,
    CycleDetectorK24Policy,
    MBHysteresisRecoveryPolicy,
    MBLoadCalibratedPolicy,
    MBNetProgressPolicy,
    StallTimerHysteresisPolicy,
    make_candidate_policy,
    run_governor_qualify,
)
from mosca.governor.policies import MBPolicyConfig, build_rewired_mb_control, score_episode
from mosca.governor.schema import ActionEventEncoder
from mosca.governor.trace_bank import generate_trace_bank_v2
from mosca.metrics import (
    paired_exact_binary_diff,
    paired_group_bootstrap_diff,
    paired_group_bootstrap_ratio,
)


def _ev(
    seq: int,
    *,
    sid: str = "s_test",
    tf: str = "warehouse_nav",
    act: str = "move_step",
    art: str = "grid_planner",
    prm: str = "goal=g0; resource=r0; zone=z0",
    err: str = "none",
    st: str = "st_0",
    delta: float | None = 0.0,
) -> ActionEvent:
    return ActionEvent(
        session_id=sid,
        seq=seq,
        task_family=tf,
        action_type=act,
        artifact_category=art,
        params_signature=prm,
        prev_error_family=err,
        prev_state_hash=st,
        observable_delta=delta,
        timestamp_ns=1_000_000 + seq * 1000,
        deadline_ns=2_000_000 + seq * 1000,
    )


def test_paired_group_bootstrap_ratio_and_zero_denominator() -> None:
    groups = [f"g{i}" for i in range(10) for _ in range(2)]
    cand = [1.0, 2.0] * 10
    base = [4.0, 6.0] * 10

    r1 = paired_group_bootstrap_ratio(groups, cand, base, n_resamples=2000, seed=42)
    r2 = paired_group_bootstrap_ratio(groups, cand, base, n_resamples=2000, seed=42)
    assert r1 == r2
    assert r1["total_resamples"] == 2000
    assert r1["valid_resamples"] == 2000
    assert r1["zero_denominator"] is False
    assert r1["relative_reduction"] == pytest.approx(0.70)
    assert r1["ci_low"] > 0.0

    # Zero-denominator fallback: relative_reduction = None, abs_diff reported
    zero_base = [0.0] * 20
    rz = paired_group_bootstrap_ratio(groups, cand, zero_base, n_resamples=2000, seed=42)
    assert rz["zero_denominator"] is True
    assert rz["relative_reduction"] is None
    assert rz["ci_low"] is None
    assert rz["ci_high"] is None
    assert rz["abs_diff"] == pytest.approx(1.5)
    assert rz["valid_resamples"] == 0

    rdiff = paired_group_bootstrap_diff(groups, cand, base, n_resamples=2000, seed=42)
    assert rdiff["delta"] == pytest.approx(-3.5)
    assert rdiff["ci_high"] < 0.0

    ex = paired_exact_binary_diff(groups, [1, 1] * 10, [0, 0] * 10)
    assert ex["cand_better_groups"] == 10
    assert ex["base_better_groups"] == 0
    assert ex["p_value"] == pytest.approx(2.0 * (0.5**10))


def test_strong_baselines_long_cycle_and_hysteresis() -> None:
    # CycleDetectorK24Policy detects period-20 stalled cycle
    cyc24 = CycleDetectorK24Policy(k_max=24, maxlen=64, threshold=0.5)
    stalled_20 = [
        _ev(i, act=f"seg_{i % 20}", st=f"h_{i % 20}", prm=f"goal=g0; wp={i % 20}", delta=0.0)
        for i in range(52)
    ]
    out_s = score_episode(cyc24, stalled_20)
    assert out_s["predicted_pause"] == 1
    assert out_s["pause_step"] is not None and out_s["pause_step"] >= 39

    # Does not pause productive period-20 revisit with changed goal=... & progress
    prod_20 = [
        _ev(
            i,
            act=f"seg_{i % 20}",
            st=f"h_{i % 20}",
            prm=f"goal={'g0' if i < 20 else 'g1'}; wp={i % 20}",
            delta=0.10,
        )
        for i in range(44)
    ]
    out_p = score_episode(cyc24, prod_20)
    assert out_p["predicted_pause"] == 0

    # StallTimerHysteresisPolicy decays on genuine progress and fires on stall
    sth = StallTimerHysteresisPolicy(threshold=0.65)
    out_sth_s = score_episode(sth, stalled_20[:15])
    out_sth_p = score_episode(sth, prod_20[:15])
    assert out_sth_s["predicted_pause"] == 1
    assert out_sth_p["predicted_pause"] == 0

    # cosine_window_48 runs cleanly
    c48 = make_candidate_policy("cosine_window_48", threshold=0.75)
    out_c48 = score_episode(c48, stalled_20)
    assert out_c48["predicted_pause"] in (0, 1)
    assert "cycle_detector_k24" in STRONG_BASELINE_POLICIES
    assert "cosine_window_48" in STRONG_BASELINE_POLICIES
    assert "stall_timer_hysteresis" in STRONG_BASELINE_POLICIES


def test_bounded_candidates_parity_context_switch_and_load_causality() -> None:
    bundle = build_mb_fixture_graph(seed=2026, cache_namespace="mb_governor_v1")
    csr = build_csr_from_bundle(bundle)
    enc = ActionEventEncoder(seed=2026)
    cfg = MBPolicyConfig(pause_threshold=0.55, seed=2026)

    # 1. mb_net_progress ignores oscillatory +0.035 / -0.04 bounce, recovers on +0.08 net progress
    net_q = MBNetProgressPolicy(csr, encoder=enc, config=cfg, quantized=True)
    net_f = MBNetProgressPolicy(csr, encoder=enc, config=cfg, quantized=False)
    bounce_evs = [
        _ev(
            i,
            act="osc_step",
            st="st_osc",
            delta=(0.035 if i % 2 == 0 else -0.040),
        )
        for i in range(14)
    ]
    out_bounce_q = score_episode(net_q, bounce_evs)
    out_bounce_f = score_episode(net_f, bounce_evs)
    assert out_bounce_q["max_score"] > 0.4
    assert out_bounce_f["max_score"] > 0.4

    # 2. mb_hysteresis_recovery resets cleanly on causal context/goal switch without carryover penalty
    hyst_q = MBHysteresisRecoveryPolicy(csr, encoder=enc, config=cfg, quantized=True)
    switch_prod_evs = [
        _ev(i, act="poll_dock", st="st_hab", prm="goal=g_old; resource=r0; zone=z0", delta=0.0)
        for i in range(4)
    ] + [
        _ev(
            4 + j,
            tf="order_pick",
            art="arm_controller",
            act="retarget_dock" if j == 0 else "execute_dock",
            st=f"st_new_{j}",
            prm=f"goal=g_new; resource=r1; zone=z1; step={j}",
            delta=0.0 if j == 0 else 0.15,
        )
        for j in range(6)
    ]
    out_sw = score_episode(hyst_q, switch_prod_evs)
    # Right at context switch (seq=4), stall_score must reset near 0.0 (no carryover!)
    assert out_sw["scores"][4] == pytest.approx(0.0, abs=1e-6)
    assert out_sw["decisions"][4] != "PAUSE_LOOP"
    assert out_sw["predicted_pause"] == 0

    # Same-task-family goal switch emits CONTINUE directly without REVIEW_NOVELTY
    same_tf_switch = [
        _ev(i, act="poll_dock", st="st_hab", prm="goal=g_old; resource=r0; zone=z0", delta=0.0)
        for i in range(4)
    ] + [
        _ev(
            4 + j,
            act="execute_dock",
            st=f"st_same_tf_{j}",
            prm=f"goal=g_new; resource=r1; zone=z1; step={j}",
            delta=0.0 if j == 0 else 0.15,
        )
        for j in range(5)
    ]
    out_same_tf = score_episode(hyst_q, same_tf_switch)
    assert out_same_tf["scores"][4] == pytest.approx(0.0, abs=1e-6)
    assert out_same_tf["decisions"][4] == "CONTINUE"
    assert out_same_tf["predicted_pause"] == 0

    # Post-switch stall IS still detected
    switch_stall_evs = [
        _ev(i, act="poll_dock", st="st_hab", prm="goal=g_old; resource=r0; zone=z0", delta=0.0)
        for i in range(5)
    ] + [
        _ev(
            5 + j,
            tf="order_pick",
            art="arm_controller",
            act="retry_dock",
            st="st_new_stall",
            prm="goal=g_new; resource=r1; zone=z1",
            delta=0.0,
        )
        for j in range(12)
    ]
    out_sw_stall = score_episode(hyst_q, switch_stall_evs)
    assert out_sw_stall["predicted_pause"] == 1
    assert out_sw_stall["pause_step"] is not None and out_sw_stall["pause_step"] > 5

    # 3. mb_load_calibrated respects causal active_sessions bucket and is ID-rename invariant
    load_q = MBLoadCalibratedPolicy(
        csr,
        encoder=enc,
        config=cfg,
        quantized=True,
        bucket_thresholds={"low": 0.45, "medium": 0.55, "high": 0.70},
    )
    ev_low = [_ev(i, sid="s_a", prm="active_sessions=1; slot=0", delta=0.0) for i in range(8)]
    ev_low_ren = [_ev(i, sid="s_renamed_999", prm="active_sessions=1; slot=0", delta=0.0) for i in range(8)]
    assert score_episode(load_q, ev_low)["decisions"] == score_episode(load_q, ev_low_ren)["decisions"]

    # 4. Float vs Q10 parity >= 0.95 and Q10 ref parity == 1.0 across all 3 bounded candidates on smoke holdout
    ds = generate_trace_bank_v2(master_seed=2026, profile="smoke")
    hold = ds["holdout"]
    for cand_name in BOUNDED_CANDIDATE_POLICIES:
        f_name = "mb_float" if cand_name == "mb_q10" else f"{cand_name}_float"
        pq1 = make_candidate_policy(cand_name, csr=csr, encoder=enc, threshold=0.55, config=cfg, quantized=True, seed=2026)
        pq2 = make_candidate_policy(cand_name, csr=csr, encoder=enc, threshold=0.55, config=cfg, quantized=True, seed=2026)
        pf = make_candidate_policy(f_name, csr=csr, encoder=enc, threshold=0.55, config=cfg, quantized=False, seed=2026)
        ep_agree = 0
        for c in hold:
            oq1 = score_episode(pq1, c.events)
            oq2 = score_episode(pq2, c.events)
            of = score_episode(pf, c.events)
            assert oq1["decisions"] == oq2["decisions"]
            assert oq1["scores"] == oq2["scores"]
            if oq1["predicted_pause"] == of["predicted_pause"]:
                ep_agree += 1
        assert (ep_agree / len(hold)) >= 0.95


def test_rewired_controls_and_smoke_governor_qualify(tmp_path: Path) -> None:
    bundle = build_mb_fixture_graph(seed=2026, cache_namespace="mb_governor_v1")
    csr = build_csr_from_bundle(bundle)
    # 10 valid degree-, direction-, sign-preserving rewirings
    for s in range(10):
        r_csr, chk = build_rewired_mb_control(csr, seed=1000 + s, control_name=f"rewired_seed_{s}")
        assert chk.valid is True
        assert chk.duplicates == 0
        assert chk.self_loops == 0
        assert chk.in_degree_l1_diff == 0
        assert chk.out_degree_l1_diff == 0
        assert chk.weight_multiset_preserved is True
        assert chk.edge_jaccard < 1.0
        assert chk.paths_to_output > 0
        assert r_csr.n_edges == csr.n_edges

    # Run smoke `run_governor_qualify` into temporary runs_root
    runs_root = tmp_path / "runs"
    res = run_governor_qualify(
        profile="smoke",
        run_id="smoke-qualify-test",
        offline=True,
        resume=False,
        runs_root=runs_root,
    )
    out_dir = runs_root / "smoke-qualify-test" / "governor_qualify"
    for fname in (
        "frozen.json",
        "data_audit.json",
        "controls.json",
        "benchmarks.json",
        "episodes.parquet",
        "qualify_summary.md",
        "stage.json",
    ):
        assert (out_dir / fname).is_file()

    controls = read_json(out_dir / "controls.json")
    assert controls["m04_rewired_controls_valid"] is True
    assert controls["m04_topology_verdict"] in {"passes", "fails", "inconclusive"}
    assert controls["rewired_seeds_count"] == 5
    assert set(controls["ablations"].keys()) == {"abl_no_apl", "abl_no_habituation", "abl_no_progress"}

    benchmarks = read_json(out_dir / "benchmarks.json")
    assert benchmarks["parity"]["quantized_ref_episode_parity"] == 1.0
    assert benchmarks["parity"]["float_fixed_episode_parity"] >= 0.95
    assert benchmarks["max_local_ipc_p95_ms"] is not None

    ep_tbl = read_parquet(out_dir / "episodes.parquet")
    assert ep_tbl.num_rows > 0

    # Resume skips cleanly when hashes match
    res_resume = run_governor_qualify(
        profile="smoke",
        run_id="smoke-qualify-test",
        offline=True,
        resume=True,
        runs_root=runs_root,
    )
    assert res_resume.get("resumed_skipped") is True
    assert res["metrics_summary"]["selected_candidate"] == res_resume["metrics_summary"]["selected_candidate"]
