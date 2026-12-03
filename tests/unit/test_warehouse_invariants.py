"""Unit & property tests for simulator invariants and order conservation (E05)."""

from __future__ import annotations

import pytest

from mosca.warehouse.engine import ORDER_STATES, WarehouseSimulator
from mosca.warehouse.scenario import (
    ANALYTICAL_MICRO_MAPS,
    WAREHOUSE_FAMILIES,
    WAREHOUSE_TOPOLOGIES,
    OrderSpec,
    WarehouseScenario,
    build_analytical_map,
    compute_scenario_hash,
    generate_profile_scenarios,
    generate_warehouse_scenario,
)


def _run_analytical(name: str, *, arm: str = "P0", horizon: int = 50):
    gmap, robots, orders, faults = build_analytical_map(name)
    sc_hash = compute_scenario_hash(gmap, robots, orders, faults, horizon, 0, 777)
    sc = WarehouseScenario(
        world_id=f"an_{name}",
        split="holdout",
        family="two_robot_crossing",
        topology="analytical",
        load_tier="medium",
        grid_map=gmap,
        robots=robots,
        orders=orders,
        faults=faults,
        horizon_ticks=horizon,
        warmup_ticks=0,
        seed=777,
        scenario_hash=sc_hash,
    )
    return WarehouseSimulator(sc, arm=arm).run()


@pytest.mark.parametrize("micro_name", ANALYTICAL_MICRO_MAPS)
def test_analytical_fixtures_invariants(micro_name: str) -> None:
    res = _run_analytical(micro_name, arm="P1", horizon=50)
    assert res.committed_collisions == 0
    assert res.orders_emitted == (
        res.orders_completed + res.orders_cancelled + res.orders_pending
    )
    if micro_name == "blocked_recovery":
        assert res.orders_completed == 1
        assert res.orders_cancelled == 0
    elif micro_name == "no_route":
        assert res.orders_completed == 0
        assert res.orders_cancelled == 1
        assert res.order_ledger[0]["cancel_reason"] == "no_route"
    elif micro_name in ("two_robot_crossing", "productive_queue"):
        assert res.orders_completed >= 2


def test_smoke_fixtures_conservation_and_determinism() -> None:
    scenarios = generate_profile_scenarios("smoke", master_seed=20261203)
    assert len(scenarios) == 5

    for sc in scenarios:
        for arm in ("P0", "P1"):
            sim1 = WarehouseSimulator(sc, arm=arm)
            r1 = sim1.run()
            sim2 = WarehouseSimulator(sc, arm=arm)
            r2 = sim2.run()

            assert r1.committed_collisions == 0
            assert r1.orders_emitted == r1.orders_completed + r1.orders_cancelled + r1.orders_pending
            # Bit-for-bit deterministic replay
            assert r1.observations_stream_hash == r2.observations_stream_hash
            assert r1.orders_completed == r2.orders_completed
            assert r1.blocked_ticks_total == r2.blocked_ticks_total
            assert r1.order_ledger == r2.order_ledger


@pytest.mark.parametrize("seed", [101, 202, 303])
def test_property_all_seven_families_per_tick_invariants(seed: int) -> None:
    for idx, fam in enumerate(WAREHOUSE_FAMILIES):
        topo = WAREHOUSE_TOPOLOGIES[idx % len(WAREHOUSE_TOPOLOGIES)]
        tier = "high" if fam in ("burst_bottleneck", "single_lane_corridor") else "medium"
        if fam == "low_load":
            tier = "low"
        sc = generate_warehouse_scenario(
            world_id=f"prop_{fam}_{seed}",
            split="calibration",
            family=fam,
            topology=topo,
            load_tier=tier,
            grid_size=16,
            n_robots=8,
            horizon_ticks=40,
            warmup_ticks=5,
            master_seed=seed,
        )
        sim = WarehouseSimulator(sc, arm="P1")
        for t in range(sc.horizon_ticks):
            sim.step(t)
            # Check order states and no premature completion without loading
            counts = {s: 0 for s in ORDER_STATES}
            for ort in sim.orders.values():
                counts[ort.state] += 1
                if ort.state == "completed":
                    assert ort.loaded_tick is not None
                    assert ort.completed_tick is not None
                    assert ort.completed_tick >= ort.loaded_tick
                    assert ort.drop_progress >= ort.spec.drop_ticks
            assert len(sim.emitted_order_ids) == sum(counts.values())
            assert sim.committed_collisions_total == 0


def test_exogenous_order_cancellation_never_counts_completed() -> None:
    gmap, robots, _orders, faults = build_analytical_map("blocked_recovery")
    orders = (
        OrderSpec(
            order_id="ord_cancel",
            release_tick=0,
            pickup_cell=(2, 1),
            drop_cell=(2, 7),
            pickup_ticks=2,
            drop_ticks=2,
            priority=1.0,
            cancel_at_tick=3,
        ),
    )
    sc_hash = compute_scenario_hash(gmap, robots, orders, faults, 30, 0, 55)
    sc = WarehouseScenario(
        world_id="an_cancel",
        split="holdout",
        family="blocked_cell_or_robot",
        topology="analytical",
        load_tier="low",
        grid_map=gmap,
        robots=robots,
        orders=orders,
        faults=faults,
        horizon_ticks=30,
        warmup_ticks=0,
        seed=55,
        scenario_hash=sc_hash,
    )
    res = WarehouseSimulator(sc, arm="P0").run()
    assert res.orders_emitted == 1
    assert res.orders_cancelled == 1
    assert res.orders_completed == 0
    assert res.orders_pending == 0
    assert res.order_ledger[0]["cancel_reason"] == "exogenous_cancel"
