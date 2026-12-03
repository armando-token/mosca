"""Unit tests for warehouse telemetry, epoch-scoped sessions, degraded comms, and OperationalOracle (E06)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import mosca.data.normalize  # noqa: F401
from mosca.graphs.csr import build_csr_from_bundle
from mosca.graphs.schema import build_mb_fixture_graph
from mosca.governor.policies import MBPolicy, MBPolicyConfig
from mosca.governor.schema import ActionEventEncoder
from mosca.governor.sessions import InProcessWatchdog, LocalIPCWatchdog
from mosca.warehouse.oracle import ORACLE_VERSION, OperationalOracle
from mosca.warehouse.telemetry import (
    WAREHOUSE_ACTION_TYPES,
    DegradedCommsChannel,
    WarehouseObservation,
    ZoneObservation,
    observation_to_action_event,
    zone_observation_to_action_event,
)


def _obs(
    *,
    tick: int = 0,
    robot_id: str = "r00",
    session_epoch: int = 0,
    seq: int | None = None,
    phase: str = "to_drop",
    est_delta: float | None = 0.0,
    service_progress: float = 0.0,
    move_attempt: str = "MOVE",
    block_reason: str | None = "occupied",
    legitimate_wait: bool = False,
    recent_oscillation: bool = False,
    fruitless_replan: bool = False,
) -> WarehouseObservation:
    return WarehouseObservation(
        tick=tick,
        robot_id=robot_id,
        session_epoch=session_epoch,
        active_goal="drop:3,6",
        zone_id="zone_hub",
        order_phase=phase,
        est_distance_delta=est_delta,
        service_progress=service_progress,
        ticks_since_progress=tick,
        move_attempt=move_attempt,
        block_reason=block_reason,
        reservation_age=tick,
        local_neighbors=({"dr": 0, "dc": 1, "phase": "to_drop", "blocked": True, "moving": False},),
        legitimate_wait=legitimate_wait,
        seq=seq,
        active_sessions=4,
        recent_oscillation=recent_oscillation,
        fruitless_replan=fruitless_replan,
    )


def test_causal_isolation_rename_invariance_and_oscillation_delta() -> None:
    enc = ActionEventEncoder(seed=20261203)
    o1 = _obs(tick=3, robot_id="r00", session_epoch=0, seq=3)
    o2 = _obs(tick=3, robot_id="r99", session_epoch=7, seq=99)

    ev1 = observation_to_action_event(o1)
    ev2 = observation_to_action_event(o2)
    assert ev1.session_id == "r00@e0"
    assert ev2.session_id == "r99@e7"
    assert ev1.action_type in WAREHOUSE_ACTION_TYPES

    v1 = enc.encode(ev1)
    v2 = enc.encode(ev2)
    assert float(np.max(np.abs(v1 - v2))) == 0.0

    # Oscillation & fruitless replan force observable_delta == 0.0
    o_osc = _obs(tick=4, est_delta=1.0, recent_oscillation=True)
    assert observation_to_action_event(o_osc).observable_delta == 0.0

    o_rep = _obs(tick=4, est_delta=1.0, fruitless_replan=True, move_attempt="PLAN")
    ev_rep = observation_to_action_event(o_rep)
    assert ev_rep.action_type == "PLAN"
    assert ev_rep.observable_delta == 0.0

    # Zone observation adapter uses zone:<id>@e<epoch>
    zo = ZoneObservation(
        tick=2,
        zone_id="zone_hub",
        session_epoch=3,
        active_robots_in_zone=4,
        blocked_attempts=2,
        avg_wait_ticks=3.5,
        occupancy_changes=0,
        service_completions=0,
        legitimate_wait_count=0,
        observable_delta=0.0,
        seq=2,
        active_sessions=5,
    )
    zev = zone_observation_to_action_event(zo)
    assert zev.session_id == "zone:zone_hub@e3"
    assert zev.action_type in WAREHOUSE_ACTION_TYPES


def test_epoch_scoped_sessions_idempotency_ooo_loss_ttl_and_ipc() -> None:
    bundle = build_mb_fixture_graph(seed=42, cache_namespace="mb_governor_v1")
    csr = build_csr_from_bundle(bundle)
    enc = ActionEventEncoder(seed=42)
    cfg = MBPolicyConfig(pause_threshold=0.55, seed=42)
    pol = MBPolicy(csr, encoder=enc, config=cfg, quantized=True)
    wd = InProcessWatchdog(pol, ttl_s=1.0, max_sessions=16)

    base_ns = 1_000_000_000_000
    # Same seq=0,1,2 in epoch 0 vs epoch 1 for two robots AND two zones -> zero collisions
    for ep in (0, 1):
        for seq in (0, 1, 2):
            for rid in ("r00", "r01"):
                ev = observation_to_action_event(_obs(tick=seq, robot_id=rid, session_epoch=ep, seq=seq))
                dec, _ = wd.submit(ev, now_ns=base_ns + seq * 1000)
                assert dec.session_id == f"{rid}@e{ep}"
            for zid in ("zone_nw", "zone_hub"):
                zev = zone_observation_to_action_event(
                    ZoneObservation(
                        tick=seq,
                        zone_id=zid,
                        session_epoch=ep,
                        active_robots_in_zone=2,
                        blocked_attempts=1,
                        avg_wait_ticks=2.0,
                        occupancy_changes=0,
                        service_completions=0,
                        legitimate_wait_count=0,
                        observable_delta=0.0,
                        seq=seq,
                        active_sessions=4,
                    )
                )
                zdec, _ = wd.submit(zev, now_ns=base_ns + seq * 1000)
                assert zdec.session_id == f"zone:{zid}@e{ep}"

    assert wd.active_session_count() == 8  # 2 robots * 2 epochs + 2 zones * 2 epochs

    # Idempotent retransmission of r00@e1 seq=1
    ev_dup = observation_to_action_event(_obs(tick=1, robot_id="r00", session_epoch=1, seq=1))
    epoch_before = pol._get_or_create_session("r00@e1").state_epoch
    d_dup, _ = wd.submit(ev_dup, now_ns=base_ns + 5000)
    assert "idempotent_replay" in d_dup.reason
    assert pol._get_or_create_session("r00@e1").state_epoch == epoch_before

    # Out-of-order (gap seq=5 then late seq=3)
    d_gap, _ = wd.submit(
        observation_to_action_event(_obs(tick=5, robot_id="r00", session_epoch=1, seq=5)),
        now_ns=base_ns + 6000,
    )
    assert d_gap.seq == 5
    d_late, _ = wd.submit(
        observation_to_action_event(_obs(tick=3, robot_id="r00", session_epoch=1, seq=3)),
        now_ns=base_ns + 7000,
    )
    assert d_late.reason == "stale_seq_rejected"

    # Restart / snapshot & resume + TTL eviction
    snap = wd.snapshot_session("r00@e1")
    pol2 = MBPolicy(csr, encoder=enc, config=cfg, quantized=True)
    wd2 = InProcessWatchdog(pol2, ttl_s=1.0, max_sessions=16)
    wd2.resume_session(snap, now_ns=base_ns + 8000)
    d_next, _ = wd2.submit(
        observation_to_action_event(_obs(tick=6, robot_id="r00", session_epoch=1, seq=6)),
        now_ns=base_ns + 9000,
    )
    assert d_next.seq == 6
    assert wd2.evict_expired(now_ns=base_ns + 5_000_000_000) == 1

    # Also check LocalIPCWatchdog with epoch-scoped robot & zone sessions
    repo_root = Path(__file__).resolve().parents[2]
    with LocalIPCWatchdog(csr, config=cfg, quantized=True, ttl_s=2.0, repo_root=repo_root) as ipc:
        for seq in range(4):
            d_r, _ = ipc.submit(
                observation_to_action_event(_obs(tick=seq, robot_id="r00", session_epoch=0, seq=seq)),
                now_ns=base_ns + seq * 1000,
            )
            d_r_e1, _ = ipc.submit(
                observation_to_action_event(_obs(tick=seq, robot_id="r00", session_epoch=1, seq=seq)),
                now_ns=base_ns + seq * 1000,
            )
            assert d_r.session_id == "r00@e0"
            assert d_r_e1.session_id == "r00@e1"
        assert ipc.stats()["active_sessions"] == 2


def test_degraded_comms_channel_delay_reorder_drop_duplicate_ttl() -> None:
    ch = DegradedCommsChannel(
        seed=77,
        delay_ticks=1,
        reorder_prob=0.5,
        drop_prob=0.25,
        duplicate_prob=0.5,
        ttl_ticks=1,
    )
    delivered_all: list[WarehouseObservation] = []
    for t in range(12):
        obs = [_obs(tick=t, robot_id="r00", seq=t), _obs(tick=t, robot_id="r01", seq=t)]
        delivered_all.extend(ch.send(obs, current_tick=t))

    assert len(delivered_all) > 0
    assert (ch.dropped_count + ch.expired_count) > 0
    assert ch.reordered_count > 0 or ch.duplicated_count > 0

    # Disconnected mode drops new observations
    ch.set_disconnected(True)
    assert ch.send([_obs(tick=12, robot_id="r00", seq=12)], current_tick=12) == []


def test_comms_degraded_fault_window_bounds_in_simulator() -> None:
    from mosca.warehouse.engine import WarehouseSimulator
    from mosca.warehouse.scenario import (
        FaultSpec,
        WarehouseScenario,
        build_analytical_map,
        compute_scenario_hash,
    )

    gmap, robots, orders, _ = build_analytical_map("two_robot_crossing")
    faults = (
        FaultSpec(
            fault_id="f_comms_window",
            fault_type="comms_degraded",
            start_tick=4,
            end_tick=9,
            params={
                "delay_ticks": 1,
                "reorder_prob": 0.5,
                "drop_prob": 0.6,
                "duplicate_prob": 0.0,
                "ttl_ticks": 2,
                "seed": 12345,
            },
        ),
    )
    sc = WarehouseScenario(
        world_id="an_comms_bounds",
        split="holdout",
        family="degraded_comms",
        topology="analytical",
        load_tier="medium",
        grid_map=gmap,
        robots=robots,
        orders=orders,
        faults=faults,
        horizon_ticks=14,
        warmup_ticks=0,
        seed=12345,
        scenario_hash=compute_scenario_hash(gmap, robots, orders, faults, 14, 0, 12345),
    )

    delivered_by_tick: dict[int, list[WarehouseObservation]] = {}

    def _capture(obs_list, _zobs, tick):
        delivered_by_tick[tick] = list(obs_list)
        return []

    sim = WarehouseSimulator(sc, arm="P3", supervisor_fn=_capture)
    sim.run()

    n_robots = len(robots)
    # Before fault window [0..3]: 0 drops/delays -> exact n_robots delivered per tick
    for t in range(4):
        assert len(delivered_by_tick[t]) == n_robots
        assert all(o.tick == t for o in delivered_by_tick[t])

    # Inside fault window [4..9): at least one drop, delay, or reorder observed
    degraded_counts = [len(delivered_by_tick[t]) for t in range(4, 9)]
    has_delayed = any(o.tick < t for t in range(4, 9) for o in delivered_by_tick[t])
    assert any(c != n_robots for c in degraded_counts) or has_delayed

    # Outside fault window [9..13]: every tick immediately delivers all n_robots current observations
    for t in range(9, 14):
        cur_tick_obs = [o for o in delivered_by_tick[t] if o.tick == t]
        assert len(cur_tick_obs) == n_robots
    assert sim.comms_channel is not None
    dropped_at_end = sim.comms_channel.dropped_count
    assert dropped_at_end > 0
    # Confirm no drops happened from ticks 9..13 by verifying dropped_count == drops during [4, 9)
    sim2 = WarehouseSimulator(sc, arm="P3")
    for t in range(9):
        sim2.step(t)
    assert sim2.comms_channel is not None
    drops_through_8 = sim2.comms_channel.dropped_count
    for t in range(9, 14):
        sim2.step(t)
    assert sim2.comms_channel.dropped_count == drops_through_8


def test_operational_oracle_deadlock_oscillation_legitimate_and_exogenous() -> None:
    oracle = OperationalOracle(cycle_k=4, oscillation_min_recurrences=2, queue_advance_grace_ticks=4)
    assert oracle.rules_dict()["oracle_version"] == ORACLE_VERSION

    # 1. Persistent deadlock: r0 <-> r1 mutual cycle for 4 consecutive ticks (0..3), resolves at tick 4
    for t in range(4):
        rec = oracle.observe_tick(
            tick=t,
            robot_truths=[
                {
                    "robot_id": "r0",
                    "pos": (3, 2),
                    "zone_id": "zone_hub",
                    "phase": "to_drop",
                    "active_goal": "drop:3,6",
                    "bfs_dist": 4,
                    "intended_next": (3, 3),
                    "moved": False,
                    "serviced": False,
                    "completed_milestone": False,
                },
                {
                    "robot_id": "r1",
                    "pos": (3, 3),
                    "zone_id": "zone_hub",
                    "phase": "to_pickup",
                    "active_goal": "pickup:3,0",
                    "bfs_dist": 3,
                    "intended_next": (3, 2),
                    "moved": False,
                    "serviced": False,
                    "completed_milestone": False,
                },
            ],
        )
    assert rec["confirmed_deadlocks"] == 1
    # Resolve at tick 4 (r0 advances)
    oracle.observe_tick(
        tick=4,
        robot_truths=[
            {
                "robot_id": "r0",
                "pos": (3, 3),
                "zone_id": "zone_hub",
                "phase": "to_drop",
                "active_goal": "drop:3,6",
                "bfs_dist": 3,
                "intended_next": (3, 4),
                "moved": True,
                "serviced": False,
                "completed_milestone": False,
            },
            {
                "robot_id": "r1",
                "pos": (3, 2),
                "zone_id": "zone_hub",
                "phase": "to_pickup",
                "active_goal": "pickup:3,0",
                "bfs_dist": 2,
                "intended_next": (3, 1),
                "moved": True,
                "serviced": False,
                "completed_milestone": False,
            },
        ],
    )
    deadlocks = [inc for inc in oracle.incidents if inc.label == "persistent_deadlock"]
    assert len(deadlocks) == 1
    assert deadlocks[0].start_tick == 0
    assert deadlocks[0].confirmed_tick == 3
    assert deadlocks[0].recovered_tick == 4

    # 2. Oscillation: r2 bounces (1,1)->(1,2)->(1,1)->(1,2) with zero net progress
    oracle_osc = OperationalOracle(cycle_k=4, oscillation_min_recurrences=2)
    for t in range(4):
        pos = (1, 1) if t % 2 == 0 else (1, 2)
        dist = 5 if t % 2 == 0 else 6
        oracle_osc.observe_tick(
            tick=t,
            robot_truths=[
                {
                    "robot_id": "r2",
                    "pos": pos,
                    "zone_id": "zone_nw",
                    "phase": "to_drop",
                    "active_goal": "drop:1,8",
                    "bfs_dist": dist,
                    "intended_next": None,
                    "moved": True,
                    "serviced": False,
                    "completed_milestone": False,
                }
            ],
        )
    assert any(inc.label == "oscillation" for inc in oracle_osc.incidents)

    # 3. Legitimate wait: r3 waiting behind r4 which is actively picking
    oracle_leg = OperationalOracle(cycle_k=4, queue_advance_grace_ticks=4)
    rec_leg = oracle_leg.observe_tick(
        tick=0,
        robot_truths=[
            {
                "robot_id": "r4",
                "pos": (2, 1),
                "zone_id": "zone_nw",
                "phase": "picking",
                "active_goal": "pickup:2,1",
                "bfs_dist": 0,
                "intended_next": None,
                "moved": False,
                "serviced": True,
                "completed_milestone": False,
            },
            {
                "robot_id": "r3",
                "pos": (2, 2),
                "zone_id": "zone_nw",
                "phase": "to_pickup",
                "active_goal": "pickup:2,1",
                "bfs_dist": 1,
                "intended_next": (2, 1),
                "moved": False,
                "serviced": False,
                "completed_milestone": False,
            },
        ],
    )
    assert "r3" in rec_leg["legitimate_wait_robots"]
    assert "r4" in rec_leg["legitimate_wait_robots"]
    assert rec_leg["wait_for_arcs"] == []
