"""Unit tests for InterventionController, cooldowns, bump locks, shadow vs closed-loop (E07)."""

from __future__ import annotations

import mosca.data.normalize  # noqa: F401
from mosca.graphs.csr import build_csr_from_bundle
from mosca.graphs.schema import build_mb_fixture_graph
from mosca.governor.policies import MBPolicy, MBPolicyConfig
from mosca.governor.schema import ActionEventEncoder
from mosca.warehouse.engine import WarehouseSimulator
from mosca.warehouse.intervention import (
    INTERVENTION_LOG_STATES,
    InterventionController,
    PolicyRecommendation,
)
from mosca.warehouse.scenario import (
    WarehouseScenario,
    build_analytical_map,
    compute_scenario_hash,
)


def _rec(
    target_id: str,
    tick: int,
    *,
    expires_tick: int | None = None,
    zone_id: str = "zone_hub",
    action_hint: str | None = None,
    score: float = 0.85,
) -> PolicyRecommendation:
    return PolicyRecommendation(
        decision="REVIEW_STALL",
        target_id=target_id,
        score=score,
        evidence={"reason": "test_stall", "block_reason": "occupied"},
        issued_tick=tick,
        expires_tick=tick + 3 if expires_tick is None else expires_tick,
        policy_name="test_policy",
        zone_id=zone_id,
        action_hint=action_hint,
    )


def test_intervention_cooldown_expiry_false_service_and_3state_logs() -> None:
    ctrl = InterventionController(
        world_id="w_test",
        arm="P3",
        policy_name="mb_test",
        cooldown_ticks=4,
        zone_cooldown_ticks=3,
        alert_ttl_ticks=3,
        max_concurrent_priority_bumps_per_zone=1,
        max_replans_per_window=3,
        replan_window_ticks=12,
        defer_hold_ticks=2,
        priority_bump_delta=10.0,
        priority_bump_ttl_ticks=6,
        recovery_window_ticks=8,
    )

    # 1. Expired alert -> logged as detected -> expired
    d_exp = ctrl.process(
        [_rec("r0", issued_tick := 0, expires_tick=2)],
        current_tick=5,
        robot_contexts={"r0": {"zone_id": "zone_hub", "order_phase": "to_drop", "block_reason": "occupied"}},
    )
    assert d_exp == []
    assert ctrl.expired_count == 1

    # 2. False intervention during active station service -> rejected ("active_station_service")
    d_svc = ctrl.process(
        [_rec("r1", tick=6)],
        current_tick=6,
        robot_contexts={"r1": {"zone_id": "zone_nw", "order_phase": "picking", "block_reason": "service_wait"}},
    )
    assert d_svc == []
    assert any(l["state"] == "rejected" and l["reason"] == "active_station_service" for l in ctrl.logs)

    # 3. Valid DEFER -> authorized, then cooldown blocks immediate repeat, then recovered
    d_ok = ctrl.process(
        [_rec("r0", tick=10, action_hint="DEFER")],
        current_tick=10,
        robot_contexts={"r0": {"zone_id": "zone_hub", "order_phase": "to_drop", "block_reason": "occupied"}},
    )
    assert len(d_ok) == 1
    assert d_ok[0].action == "DEFER"
    assert d_ok[0].defer_hold_ticks == 2

    # Immediate repeat at tick 11 hits robot_cooldown_active
    d_cd = ctrl.process(
        [_rec("r0", tick=11, action_hint="DEFER")],
        current_tick=11,
        robot_contexts={"r0": {"zone_id": "zone_hub", "order_phase": "to_drop", "block_reason": "occupied"}},
    )
    assert d_cd == []
    assert any(l["state"] == "rejected" and l["reason"] == "robot_cooldown_active" for l in ctrl.logs)

    # Independent progress at tick 13 closes intervention as "recovered"
    ctrl.update_recovery_outcomes(current_tick=13, progressed_robots={"r0"})
    assert ctrl.recovered_count == 1
    rec_logs = [l for l in ctrl.logs if l["state"] == "recovered"]
    assert len(rec_logs) == 1 and rec_logs[0]["recovered_tick"] == 13
    assert all(l["state"] in INTERVENTION_LOG_STATES for l in ctrl.logs)


def test_simultaneous_priority_bump_lock_and_replan_window_limit() -> None:
    ctrl = InterventionController(
        cooldown_ticks=1,
        zone_cooldown_ticks=1,
        max_concurrent_priority_bumps_per_zone=1,
        max_replans_per_window=3,
        replan_window_ticks=12,
        priority_bump_delta=10.0,
        priority_bump_ttl_ticks=6,
        recovery_window_ticks=4,
    )

    ctxs = {
        "r0": {"zone_id": "zone_hub", "order_phase": "to_drop", "block_reason": "occupied"},
        "r1": {"zone_id": "zone_hub", "order_phase": "to_pickup", "block_reason": "occupied"},
    }
    # Simultaneous PRIORITY_BUMP for r0 and r1 in the same zone -> only 1 authorized!
    dirs = ctrl.process(
        [
            _rec("r0", tick=0, action_hint="PRIORITY_BUMP", score=0.95),
            _rec("r1", tick=0, action_hint="PRIORITY_BUMP", score=0.90),
        ],
        current_tick=0,
        robot_contexts=ctxs,
    )
    assert len(dirs) == 1
    assert dirs[0].target_id == "r0"
    assert dirs[0].action == "PRIORITY_BUMP"
    assert dirs[0].priority_bump_delta == 10.0
    assert any(l["target_id"] == "r1" and l["state"] == "rejected" for l in ctrl.logs)

    # Replan limit: max 3 REQUEST_REPLAN in 12 ticks; 4th is rejected
    for t in (1, 3, 5):
        d = ctrl.process(
            [_rec("r2", tick=t, zone_id="zone_se", action_hint="REQUEST_REPLAN")],
            current_tick=t,
            robot_contexts={"r2": {"zone_id": "zone_se", "order_phase": "to_drop", "block_reason": "blocked_cell"}},
        )
        assert len(d) == 1 and d[0].action == "REQUEST_REPLAN"

    d4 = ctrl.process(
        [_rec("r2", tick=7, zone_id="zone_se", action_hint="REQUEST_REPLAN")],
        current_tick=7,
        robot_contexts={"r2": {"zone_id": "zone_se", "order_phase": "to_drop", "block_reason": "blocked_cell"}},
    )
    assert d4 == []
    assert any(l["state"] == "rejected" and l["reason"] == "replan_limit_exceeded" for l in ctrl.logs)

    # Unrecovered replan logged after recovery_window_ticks=4 expires
    ctrl.update_recovery_outcomes(current_tick=10, progressed_robots=set())
    assert ctrl.unrecovered_replan_count >= 1
    assert any(l["state"] == "unrecovered_replan" for l in ctrl.logs)


def test_shadow_vs_closed_loop_and_disable_supervisor_mid_transit() -> None:
    gmap, robots, orders, faults = build_analytical_map("two_robot_crossing")
    sc_hash = compute_scenario_hash(gmap, robots, orders, faults, 40, 0, 901)
    sc = WarehouseScenario(
        world_id="an_shadow_vs_cl",
        split="holdout",
        family="two_robot_crossing",
        topology="analytical",
        load_tier="medium",
        grid_map=gmap,
        robots=robots,
        orders=orders,
        faults=faults,
        horizon_ticks=40,
        warmup_ticks=0,
        seed=901,
        scenario_hash=sc_hash,
    )

    # Force a deterministic stall review signal so we can verify shadow == P0 trajectory
    def always_review_r0(obs_list, _zobs, tick):
        if tick == 2:
            return [
                PolicyRecommendation(
                    decision="REVIEW_STALL",
                    target_id="r0",
                    score=0.95,
                    evidence={"reason": "test_trigger"},
                    issued_tick=tick,
                    expires_tick=tick + 3,
                    zone_id="zone_hub",
                    action_hint="DEFER",
                )
            ]
        return []

    res_p0 = WarehouseSimulator(sc, arm="P0").run()
    res_shadow = WarehouseSimulator(
        sc, arm="P3", policy_name="test_shadow", supervisor_fn=always_review_r0, shadow=True
    ).run()
    res_closed = WarehouseSimulator(
        sc, arm="P3", policy_name="test_closed", supervisor_fn=always_review_r0, shadow=False
    ).run()

    # Shadow mode logs detection/rejection without altering trajectory from P0
    assert res_shadow.interventions_authorized == 0
    assert res_shadow.observations_stream_hash == res_p0.observations_stream_hash
    assert res_shadow.orders_completed == res_p0.orders_completed
    assert any(l["state"] == "detected" for l in res_shadow.intervention_logs)
    assert any(l["reason"] == "shadow_mode_no_actuation" for l in res_shadow.intervention_logs)

    # Closed-loop authorizes the intervention and completes safely with 0 collisions
    assert res_closed.interventions_authorized == 1
    assert res_closed.committed_collisions == 0
    assert res_closed.orders_completed == 2

    # Disabling supervisor mid-transit cleanly returns to base coordination
    bundle = build_mb_fixture_graph(seed=11, cache_namespace="mb_governor_v1")
    csr = build_csr_from_bundle(bundle)
    pol = MBPolicy(csr, encoder=ActionEventEncoder(seed=11), config=MBPolicyConfig(pause_threshold=0.55, seed=11), quantized=True)
    sim_disable = WarehouseSimulator(sc, arm="P3", policy=pol)
    for t in range(10):
        sim_disable.step(t)
    sim_disable.set_supervisor_enabled(False)
    for t in range(10, sc.horizon_ticks):
        sim_disable.step(t)
    assert sim_disable.committed_collisions_total == 0

    # Productive queue legitimate cycle check: P1 must NOT trigger false interventions on productive_queue
    g_q, r_q, o_q, f_q = build_analytical_map("productive_queue")
    sc_q = WarehouseScenario(
        world_id="an_prod_q",
        split="holdout",
        family="productive_queue",
        topology="analytical",
        load_tier="low",
        grid_map=g_q,
        robots=r_q,
        orders=o_q,
        faults=f_q,
        horizon_ticks=50,
        warmup_ticks=0,
        seed=902,
        scenario_hash=compute_scenario_hash(g_q, r_q, o_q, f_q, 50, 0, 902),
    )
    res_q = WarehouseSimulator(sc_q, arm="P1").run()
    assert res_q.committed_collisions == 0
    assert res_q.orders_completed == 3
    assert res_q.interventions_authorized == 0
