"""Unit tests for Warehouse planner, MovementArbiter, topologies, and Moving AI parser (E04)."""

from __future__ import annotations

import numpy as np

from mosca.warehouse.engine import MovementArbiter, WarehouseSimulator
from mosca.warehouse.planner import (
    ConventionalFleetRecovery,
    RobotPlanInput,
    SpaceTimePlanner,
    StaticDistanceCache,
)
from mosca.warehouse.scenario import (
    CORRIDOR,
    FREE,
    OBSTACLE,
    STATION_DROP,
    STATION_PICKUP,
    WAREHOUSE_TOPOLOGIES,
    OrderSpec,
    RobotInit,
    WarehouseScenario,
    build_analytical_map,
    build_topology_map,
    compute_scenario_hash,
    load_warehouse_config,
    parse_moving_ai_map,
)


def test_config_and_topologies_connectivity() -> None:
    cfg = load_warehouse_config()
    assert cfg["world"]["allow_follow_released_cell"] is False
    assert cfg["planner"]["reservation_horizon_H"] == 12
    assert cfg["intervention"]["defer_hold_ticks"] == 2
    assert cfg["oracle"]["cycle_k"] == 4

    for topo in WAREHOUSE_TOPOLOGIES:
        for size in (16, 32, 48, 64):
            gmap = build_topology_map(topo, size=size)
            ok, errs = gmap.validate_connectivity()
            assert ok, f"{topo} {size}x{size} failed: {errs}"
            assert len(gmap.pickup_cells) >= 1
            assert len(gmap.drop_cells) >= 1


def test_optimal_small_map_path_and_static_bfs_cache() -> None:
    gmap, robots, orders, faults = build_analytical_map("blocked_recovery")
    cache = StaticDistanceCache()
    planner = SpaceTimePlanner(
        reservation_horizon_H=12,
        replan_period_ticks=4,
        node_expansion_budget=2000,
        allow_follow_released_cell=False,
        distance_cache=cache,
    )
    # Without fault, shortest path (2,2)->(2,7) is 5 steps
    d_open = cache.distance(gmap, (2, 2), (2, 7), frozenset())
    assert d_open == 5
    # Calling again uses cached table
    assert cache.distance(gmap, (2, 2), (2, 7), frozenset()) == 5

    # With cell (2,4) blocked, shortest path routes around via row 4:
    # (2,2)->(2,1)->(3,1)->(4,1)->(4,2)->(4,3)->(4,4)->(4,5)->(4,6)->(4,7)->(3,7)->(2,7) = 11 steps
    blocked = frozenset({(2, 4)})
    d_blocked = cache.distance(gmap, (2, 2), (2, 7), blocked)
    assert d_blocked == 11

    res = planner.plan_step(
        robots=[
            RobotPlanInput(
                robot_id="r0",
                pos=(2, 2),
                goal=(2, 7),
                phase="to_drop",
                base_priority=1.0,
                wait_ticks=0,
            )
        ],
        grid_map=gmap,
        blocked_cells=blocked,
        current_tick=0,
        horizon_ticks=40,
    )
    assert res["r0"].reason == "planned"
    assert len(res["r0"].path) - 1 == 11
    assert res["r0"].path[-1] == (2, 7)


def test_allow_follow_released_cell_false_planner_and_arbiter() -> None:
    gmap, _, _, _ = build_analytical_map("productive_queue")
    planner = SpaceTimePlanner(allow_follow_released_cell=False)

    # r0 at (2,4) moving to (2,5); r1 at (2,3) wants (2,4) on the same tick -> forbidden!
    plans = planner.plan_step(
        robots=[
            RobotPlanInput(robot_id="r0", pos=(2, 4), goal=(2, 7), phase="to_drop", base_priority=2.0, wait_ticks=0),
            RobotPlanInput(robot_id="r1", pos=(2, 3), goal=(2, 7), phase="to_drop", base_priority=1.0, wait_ticks=0),
        ],
        grid_map=gmap,
        blocked_cells=frozenset(),
        current_tick=0,
        horizon_ticks=20,
    )
    assert plans["r0"].next_cell == (2, 5)
    # r1 cannot step into (2,4) at tick 0->1 while r0 occupied (2,4) at tick 0
    assert plans["r1"].next_cell != (2, 4)

    # Arbiter also strictly rejects following into a released cell on the same tick
    arbiter = MovementArbiter(allow_follow_released_cell=False)
    arb = arbiter.arbitrate(
        tick=0,
        grid_map=gmap,
        current_positions={"r0": (2, 4), "r1": (2, 3)},
        proposals={"r0": (2, 5), "r1": (2, 4)},
        priorities={"r0": 2.0, "r1": 1.0},
    )
    assert arb.committed_collisions == 0
    assert arb.committed_positions["r0"] == (2, 5)
    assert arb.committed_positions["r1"] == (2, 3)
    assert len(arb.rejected_proposals) == 1
    assert arb.rejected_proposals[0].reason == "follow_released_forbidden"


def test_arbiter_swap_chain_same_dest_and_station_stop() -> None:
    gmap, _, _, _ = build_analytical_map("invalid_swap")
    arbiter = MovementArbiter(allow_follow_released_cell=True)

    # 1. Head-on edge swap rejection
    swap_res = arbiter.arbitrate(
        tick=0,
        grid_map=gmap,
        current_positions={"r0": (2, 2), "r1": (2, 3)},
        proposals={"r0": (2, 3), "r1": (2, 2)},
        priorities={"r0": 5.0, "r1": 1.0},
    )
    assert swap_res.committed_collisions == 0
    assert swap_res.committed_positions == {"r0": (2, 2), "r1": (2, 3)}
    assert len(swap_res.rejected_proposals) >= 1

    # 2. Chain of 3 robots with head stopped in station
    arb_strict = MovementArbiter(allow_follow_released_cell=False)
    chain_res = arb_strict.arbitrate(
        tick=1,
        grid_map=gmap,
        current_positions={"r0": (2, 4), "r1": (2, 3), "r2": (2, 2)},
        proposals={"r0": (2, 5), "r1": (2, 4), "r2": (2, 3)},
        priorities={"r0": 3.0, "r1": 2.0, "r2": 1.0},
        stationary_forced={"r0"},  # r0 is servicing at station -> forced stationary
    )
    assert chain_res.committed_collisions == 0
    assert chain_res.committed_positions == {"r0": (2, 4), "r1": (2, 3), "r2": (2, 2)}
    assert len(chain_res.rejected_proposals) == 3

    # 3. Two robots proposing the same empty destination (2,3): higher priority wins
    dest_res = arb_strict.arbitrate(
        tick=2,
        grid_map=gmap,
        current_positions={"r0": (2, 2), "r1": (1, 3)},
        proposals={"r0": (2, 3), "r1": (2, 3)},
        priorities={"r0": 1.0, "r1": 4.0},
    )
    assert dest_res.committed_collisions == 0
    assert dest_res.committed_positions["r1"] == (2, 3)
    assert dest_res.committed_positions["r0"] == (2, 2)
    assert dest_res.rejected_proposals[0].reason == "vertex_conflict"


def test_planner_budget_exhaustion_and_window_end() -> None:
    gmap = build_topology_map("crossing_hub", size=16)
    planner = SpaceTimePlanner(
        reservation_horizon_H=12,
        node_expansion_budget=2,  # tiny budget forces exhaustion on multi-step goal
    )
    res = planner.plan_step(
        robots=[
            RobotPlanInput(
                robot_id="r0",
                pos=(2, 0),
                goal=(13, 15),
                phase="to_drop",
                base_priority=1.0,
                wait_ticks=0,
            )
        ],
        grid_map=gmap,
        blocked_cells=frozenset(),
        current_tick=0,
        horizon_ticks=20,
    )
    assert res["r0"].reason == "budget_exhausted"
    assert res["r0"].next_cell == (2, 0)

    # End-of-window: remaining = 1 tick -> path length <= 2 (start + 1 step)
    planner_ok = SpaceTimePlanner(reservation_horizon_H=12, node_expansion_budget=2000)
    res_end = planner_ok.plan_step(
        robots=[
            RobotPlanInput(
                robot_id="r0",
                pos=(2, 0),
                goal=(13, 15),
                phase="to_drop",
                base_priority=1.0,
                wait_ticks=0,
            )
        ],
        grid_map=gmap,
        blocked_cells=frozenset(),
        current_tick=19,
        horizon_ticks=20,
    )
    assert res_end["r0"].reason == "planned"
    assert len(res_end["r0"].path) == 2


def test_moving_ai_map_parser_offline_inline() -> None:
    sample_map = "\n".join(
        [
            "type octile",
            "height 8",
            "width 8",
            "map",
            "@@@@@@@@",
            "@......@",
            "@.@@@@.@",
            "@......@",
            "@.@@.@.@",
            "@......@",
            "@..@@..@",
            "@@@@@@@@",
        ]
    )
    meta = {"name": "inline_test_8x8", "origin": "inline_unit_fixture", "license": "MIT-test"}
    gmap = parse_moving_ai_map(sample_map, source_meta=meta, n_pickups=2, n_drops=2)
    assert gmap.height == 8 and gmap.width == 8
    assert gmap.metadata["origin"] == "inline_unit_fixture"
    assert gmap.metadata["format"] == "moving_ai_map"
    ok, errs = gmap.validate_connectivity()
    assert ok, f"Parsed map disconnected: {errs}"
    assert len(gmap.pickup_cells) == 2
    assert len(gmap.drop_cells) == 2


def test_p1_conventional_recovery_resolves_cycle_and_bottleneck() -> None:
    p1 = ConventionalFleetRecovery(stall_ticks_threshold=4, cycle_k=4, recovery_cooldown_ticks=4)
    recs = p1.recommend(
        current_tick=5,
        robot_states=[
            {
                "robot_id": "r0",
                "pos": (3, 2),
                "zone_id": "zone_hub",
                "order_phase": "to_drop",
                "intended_next": (3, 3),
                "ticks_since_progress": 2,
                "block_reason": "occupied",
                "legitimate_wait": False,
            },
            {
                "robot_id": "r1",
                "pos": (3, 3),
                "zone_id": "zone_hub",
                "order_phase": "to_drop",
                "intended_next": (3, 2),
                "ticks_since_progress": 2,
                "block_reason": "occupied",
                "legitimate_wait": False,
            },
        ],
    )
    assert len(recs) == 2
    assert all(r.decision == "REVIEW_STALL" for r in recs)
    assert any(r.evidence["in_cycle"] is True for r in recs)

    # Full simulation on two_robot_crossing with P1 completes both orders cleanly
    gmap, robots, orders, faults = build_analytical_map("two_robot_crossing")
    sc_hash = compute_scenario_hash(gmap, robots, orders, faults, 40, 0, 123)
    sc = WarehouseScenario(
        world_id="an_crossing",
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
        seed=123,
        scenario_hash=sc_hash,
    )
    res = WarehouseSimulator(sc, arm="P1").run()
    assert res.committed_collisions == 0
    assert res.orders_completed == 2
