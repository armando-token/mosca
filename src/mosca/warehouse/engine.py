"""Warehouse simulation engine: order ledger, MovementArbiter, and deterministic tick loop."""

from __future__ import annotations

import hashlib
import json
from collections import deque
from dataclasses import dataclass, field
from typing import AbstractSet, Any, Callable, Mapping, Sequence

import numpy as np

from mosca.warehouse.intervention import (
    InterventionController,
    InterventionDirective,
    PolicyRecommendation,
)
from mosca.warehouse.oracle import OperationalOracle
from mosca.warehouse.planner import (
    ConventionalFleetRecovery,
    PlanResult,
    RobotPlanInput,
    SpaceTimePlanner,
    StaticDistanceCache,
)
from mosca.warehouse.scenario import (
    CARDINAL_DELTAS,
    STATION_DROP,
    STATION_PICKUP,
    Coord,
    FaultSpec,
    GridMap,
    OrderSpec,
    RobotInit,
    WarehouseScenario,
    load_warehouse_config,
)
from mosca.warehouse.telemetry import (
    DegradedCommsChannel,
    WarehouseObservation,
    ZoneObservation,
    observation_to_action_event,
    zone_observation_to_action_event,
)

ORDER_STATES: frozenset[str] = frozenset({"queued", "reserved", "loaded", "completed", "cancelled"})


class SimulationInvariantError(AssertionError):
    """Raised if any simulator safety, conservation, or monotonicity invariant is violated."""


@dataclass
class OrderRuntime:
    spec: OrderSpec
    state: str = "queued"
    assigned_robot: str | None = None
    reserved_tick: int | None = None
    loaded_tick: int | None = None
    completed_tick: int | None = None
    cancelled_tick: int | None = None
    cancel_reason: str | None = None
    pickup_progress: int = 0
    drop_progress: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.spec.order_id,
            "release_tick": int(self.spec.release_tick),
            "pickup_cell": list(self.spec.pickup_cell),
            "drop_cell": list(self.spec.drop_cell),
            "state": self.state,
            "assigned_robot": self.assigned_robot,
            "reserved_tick": self.reserved_tick,
            "loaded_tick": self.loaded_tick,
            "completed_tick": self.completed_tick,
            "cancelled_tick": self.cancelled_tick,
            "cancel_reason": self.cancel_reason,
            "pickup_progress": int(self.pickup_progress),
            "drop_progress": int(self.drop_progress),
        }


@dataclass
class RobotRuntime:
    init: RobotInit
    pos: Coord
    prev_pos: Coord
    session_epoch: int = 0
    assigned_order_id: str | None = None
    phase: str = "idle"  # "idle" | "to_pickup" | "picking" | "to_drop" | "dropping"
    wait_ticks: int = 0
    ticks_since_progress: int = 0
    blocked_ticks_total: int = 0
    reservation_age: int = 0
    cached_path: tuple[Coord, ...] = ()
    last_plan_tick: int = -999
    defer_ticks_remaining: int = 0
    priority_bump_delta: float = 0.0
    priority_bump_expires_tick: int = -1
    replan_requested: bool = False
    last_block_reason: str | None = None
    last_move_attempt: str = "WAIT"
    last_dist_to_goal: int | None = None
    last_service_progress: float = 0.0
    total_moves: int = 0
    no_route_streak: int = 0
    recent_positions: deque[Coord] = field(default_factory=lambda: deque(maxlen=6))
    recent_replan_dists: deque[tuple[int, int | None]] = field(default_factory=lambda: deque(maxlen=4))
    seq_counter: int = 0

    @property
    def robot_id(self) -> str:
        return self.init.robot_id


@dataclass(frozen=True)
class RejectedProposal:
    tick: int
    robot_id: str
    from_cell: Coord
    to_cell: Coord
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "tick": int(self.tick),
            "robot_id": self.robot_id,
            "from_cell": list(self.from_cell),
            "to_cell": list(self.to_cell),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ArbitrationResult:
    committed_positions: dict[str, Coord]
    moved_robots: frozenset[str]
    rejected_proposals: tuple[RejectedProposal, ...]
    committed_collisions: int


class MovementArbiter:
    """Simultaneous fixed-point movement arbiter with strict `committed_collisions == 0` verification."""

    def __init__(self, *, allow_follow_released_cell: bool = False) -> None:
        self.allow_follow_released_cell = bool(allow_follow_released_cell)

    def arbitrate(
        self,
        *,
        tick: int,
        grid_map: GridMap,
        current_positions: Mapping[str, Coord],
        proposals: Mapping[str, Coord],
        priorities: Mapping[str, float],
        blocked_cells: AbstractSet[Coord] = frozenset(),
        stationary_forced: AbstractSet[str] = frozenset(),
        allowed_zones: Mapping[str, tuple[str, ...] | None] | None = None,
    ) -> ArbitrationResult:
        robot_ids = sorted(current_positions.keys())
        rank_map = {rid: idx for idx, rid in enumerate(robot_ids)}

        # Start with proposed targets, validating static bounds/passability/step/zone/stationary
        target: dict[str, Coord] = {}
        rejected_map: dict[str, RejectedProposal] = {}

        def _reject(rid: str, to_c: Coord, reason: str) -> None:
            cur = current_positions[rid]
            if rid not in rejected_map and to_c != cur:
                rejected_map[rid] = RejectedProposal(
                    tick=tick,
                    robot_id=rid,
                    from_cell=cur,
                    to_cell=to_c,
                    reason=reason,
                )
            target[rid] = cur

        for rid in robot_ids:
            cur = current_positions[rid]
            prop = proposals.get(rid, cur)
            if prop == cur:
                target[rid] = cur
                continue
            if rid in stationary_forced:
                _reject(rid, prop, "stationary_forced")
                continue
            if not grid_map.in_bounds(prop):
                _reject(rid, prop, "out_of_bounds")
                continue
            if abs(prop[0] - cur[0]) + abs(prop[1] - cur[1]) > 1:
                _reject(rid, prop, "invalid_step")
                continue
            if not grid_map.is_traversable(prop, blocked_cells):
                _reject(rid, prop, "blocked_cell")
                continue
            az = (allowed_zones or {}).get(rid)
            if az is not None and grid_map.zone_at(prop) not in az:
                _reject(rid, prop, "zone_denied")
                continue
            target[rid] = prop

        # Iterative fixed-point resolution
        for _ in range(len(robot_ids) + 4):
            changed = False

            # 1. Follow-released-cell check
            if not self.allow_follow_released_cell:
                occ_start = {pos: rid for rid, pos in current_positions.items()}
                for rid in robot_ids:
                    cur = current_positions[rid]
                    nxt = target[rid]
                    if nxt != cur:
                        holder = occ_start.get(nxt)
                        if holder is not None and holder != rid:
                            _reject(rid, nxt, "follow_released_forbidden")
                            changed = True

            # 2. Edge-swap check (A: u->v and B: v->u)
            occ_start = {pos: rid for rid, pos in current_positions.items()}
            for rid in robot_ids:
                cur = current_positions[rid]
                nxt = target[rid]
                if nxt == cur:
                    continue
                other = occ_start.get(nxt)
                if other is not None and other != rid and target[other] == cur:
                    # Reject lower-priority robot (both if tied? no, keep determinism: reject lower priority first)
                    p_r = (float(priorities.get(rid, 0.0)), -rank_map[rid])
                    p_o = (float(priorities.get(other, 0.0)), -rank_map[other])
                    if p_r < p_o:
                        _reject(rid, nxt, "edge_swap_conflict")
                    else:
                        _reject(other, cur, "edge_swap_conflict")
                    changed = True

            # 3. Vertex-conflict check
            claims: dict[Coord, list[str]] = {}
            for rid in robot_ids:
                claims.setdefault(target[rid], []).append(rid)
            for cell, claimants in claims.items():
                if len(claimants) <= 1:
                    continue
                # Any robot staying at `cell` holds it unconditionally
                stayers = [r for r in claimants if current_positions[r] == cell]
                if stayers:
                    for r in claimants:
                        if r not in stayers:
                            _reject(r, cell, "occupied")
                            changed = True
                else:
                    # Multiple movers claiming empty cell `cell`: highest (priority, -rank) wins
                    winner = max(
                        claimants,
                        key=lambda r: (float(priorities.get(r, 0.0)), -rank_map[r]),
                    )
                    for r in claimants:
                        if r != winner:
                            _reject(r, cell, "vertex_conflict")
                            changed = True

            if not changed:
                break

        # Post-commit safety verification
        committed = dict(target)
        collisions = self._count_committed_collisions(
            grid_map=grid_map,
            old_positions=current_positions,
            new_positions=committed,
            blocked_cells=blocked_cells,
        )
        if collisions != 0:
            raise SimulationInvariantError(
                f"MovementArbiter post-commit collision count={collisions} at tick {tick}"
            )
        moved = frozenset(rid for rid in robot_ids if committed[rid] != current_positions[rid])
        rejected = tuple(rejected_map[rid] for rid in sorted(rejected_map.keys()))
        return ArbitrationResult(
            committed_positions=committed,
            moved_robots=moved,
            rejected_proposals=rejected,
            committed_collisions=collisions,
        )

    def _count_committed_collisions(
        self,
        *,
        grid_map: GridMap,
        old_positions: Mapping[str, Coord],
        new_positions: Mapping[str, Coord],
        blocked_cells: AbstractSet[Coord],
    ) -> int:
        collisions = 0
        # Vertex collisions
        seen_cells: dict[Coord, str] = {}
        for rid, pos in new_positions.items():
            if not grid_map.in_bounds(pos) or grid_map.cell_type(pos) == 1:
                collisions += 1
            if pos != old_positions[rid] and pos in blocked_cells:
                collisions += 1
            if pos in seen_cells:
                collisions += 1
            else:
                seen_cells[pos] = rid

        # Edge swap & follow-released check
        rids = sorted(new_positions.keys())
        occ_old = {old_positions[r]: r for r in rids}
        for r in rids:
            u = old_positions[r]
            v = new_positions[r]
            if v != u:
                other = occ_old.get(v)
                if other is not None and other != r:
                    if not self.allow_follow_released_cell:
                        collisions += 1
                    elif new_positions[other] == u:
                        collisions += 1
        return collisions


@dataclass
class SimulationResult:
    world_id: str
    arm: str
    policy_name: str
    horizon_ticks: int
    warmup_ticks: int
    tick_duration_s: float
    orders_emitted: int
    orders_completed: int
    orders_cancelled: int
    orders_pending: int
    throughput_per_hr: float
    p95_delivery_ticks: float | None
    completion_rate: float
    blocked_ticks_total: int
    blocked_ticks_per_robot: float
    committed_collisions: int
    rejected_proposals: int
    interventions_authorized: int
    replans: int
    unrecovered_replans: int
    order_ledger: list[dict[str, Any]]
    observations_stream: list[dict[str, Any]]
    observations_stream_hash: str
    zone_observations_stream: list[dict[str, Any]]
    oracle_incidents: list[dict[str, Any]]
    oracle_counts: dict[str, int]
    intervention_logs: list[dict[str, Any]]
    rejected_proposal_logs: list[dict[str, Any]]
    frames: list[dict[str, Any]]


class WarehouseSimulator:
    """Deterministic discrete-tick warehouse simulator with strict order & collision invariants."""

    def __init__(
        self,
        scenario: WarehouseScenario,
        *,
        arm: str = "P0",
        config: Mapping[str, Any] | None = None,
        policy: Any | None = None,
        policy_name: str | None = None,
        supervisor_fn: Callable[[Sequence[WarehouseObservation], Sequence[ZoneObservation], int], Sequence[PolicyRecommendation]] | None = None,
        zone_mode: bool = False,
        shadow: bool = False,
        record_frames: bool = False,
        distance_cache: StaticDistanceCache | None = None,
    ) -> None:
        self.scenario = scenario
        self.arm = str(arm)
        self.config = dict(config or load_warehouse_config())
        self.zone_mode = bool(zone_mode)
        self.shadow = bool(shadow)
        self.record_frames = bool(record_frames)

        wcfg = dict(self.config.get("world") or {})
        self.tick_duration_s = float(wcfg.get("tick_duration_s", 1.0))
        self.allow_follow_released_cell = bool(wcfg.get("allow_follow_released_cell", False))

        self.distance_cache = distance_cache or StaticDistanceCache()
        self.planner = SpaceTimePlanner.from_config(self.config, distance_cache=self.distance_cache)
        self.arbiter = MovementArbiter(allow_follow_released_cell=self.allow_follow_released_cell)
        self.oracle = OperationalOracle.from_config(self.config)

        resolved_name = policy_name or (
            getattr(policy, "name", None) if policy is not None else f"arm_{self.arm}"
        )
        self.policy_name = str(resolved_name)
        self.policy = policy
        self.supervisor_fn = supervisor_fn
        self.p1_recovery = ConventionalFleetRecovery.from_config(self.config) if self.arm == "P1" else None
        self.controller = InterventionController.from_config(
            self.config,
            world_id=scenario.world_id,
            arm=self.arm,
            policy_name=self.policy_name,
            shadow=self.shadow,
            enabled=True,
        )

        # Initialize runtime state
        self.tick = -1
        self.robots: dict[str, RobotRuntime] = {}
        for r in scenario.robots:
            rt = RobotRuntime(init=r, pos=r.start_pos, prev_pos=r.start_pos)
            rt.recent_positions.append(r.start_pos)
            self.robots[r.robot_id] = rt

        self._pending_release_orders: dict[int, list[OrderSpec]] = {}
        for o in scenario.orders:
            self._pending_release_orders.setdefault(int(o.release_tick), []).append(o)

        self.orders: dict[str, OrderRuntime] = {}
        self.emitted_order_ids: list[str] = []
        self.active_blocked_cells: set[Coord] = set()
        self.active_stalled_robots: set[str] = set()
        self.comms_channel: DegradedCommsChannel | None = None
        for f in scenario.faults:
            if f.fault_type == "comms_degraded":
                self.comms_channel = DegradedCommsChannel(
                    seed=int(f.params.get("seed", scenario.seed & 0xFFFFFFFF)),
                    delay_ticks=int(f.params.get("delay_ticks", 1)),
                    reorder_prob=float(f.params.get("reorder_prob", 0.2)),
                    drop_prob=float(f.params.get("drop_prob", 0.15)),
                    duplicate_prob=float(f.params.get("duplicate_prob", 0.1)),
                    ttl_ticks=int(f.params.get("ttl_ticks", 3)),
                )
                break

        self.committed_collisions_total = 0
        self.rejected_proposals_logs: list[dict[str, Any]] = []
        self.observations_stream: list[dict[str, Any]] = []
        self.zone_observations_stream: list[dict[str, Any]] = []
        self.frames: list[dict[str, Any]] = []
        self._total_replans = 0
        self._prev_obs_by_robot: dict[str, WarehouseObservation] = {}
        self._zone_occ_prev: dict[str, set[tuple[str, Coord]]] = {}

        # Verify initial state invariants
        self._verify_initial_state()

    def _verify_initial_state(self) -> None:
        seen_pos: set[Coord] = set()
        for rid, rt in self.robots.items():
            if not self.scenario.grid_map.is_traversable(rt.pos):
                raise SimulationInvariantError(f"Robot {rid} spawned on untraversable cell {rt.pos}")
            if rt.pos in seen_pos:
                raise SimulationInvariantError(f"Double spawn occupancy at {rt.pos}")
            seen_pos.add(rt.pos)

    def set_supervisor_enabled(self, enabled: bool) -> None:
        self.controller.set_enabled(enabled)

    def _active_comms_fault(self, tick: int) -> FaultSpec | None:
        for f in self.scenario.faults:
            if f.fault_type == "comms_degraded" and f.start_tick <= tick < f.end_tick:
                return f
        return None

    def _robot_goal(self, rt: RobotRuntime) -> Coord | None:
        if rt.assigned_order_id is None:
            return None
        ord_rt = self.orders[rt.assigned_order_id]
        if rt.phase in ("to_pickup", "picking"):
            return ord_rt.spec.pickup_cell
        if rt.phase in ("to_drop", "dropping"):
            return ord_rt.spec.drop_cell
        return None

    def _ingest(self, tick: int) -> None:
        # 1. Release orders scheduled for this tick
        for spec in self._pending_release_orders.get(tick, ()):
            if spec.order_id in self.orders:
                raise SimulationInvariantError(f"Duplicate order_id emitted: {spec.order_id}")
            self.orders[spec.order_id] = OrderRuntime(spec=spec, state="queued")
            self.emitted_order_ids.append(spec.order_id)

        # 2. Update active faults (`cell_block`, `robot_stall`)
        occupied = {rt.pos for rt in self.robots.values()}
        new_blocked: set[Coord] = set()
        new_stalled: set[str] = set()
        for f in self.scenario.faults:
            if f.start_tick <= tick <= f.end_tick:
                if f.fault_type == "cell_block" and f.target_cell is not None:
                    # Do not materialize a cell block directly under a currently occupying robot
                    if f.target_cell not in occupied or f.target_cell in self.active_blocked_cells:
                        new_blocked.add(f.target_cell)
                elif f.fault_type == "robot_stall" and f.target_robot is not None:
                    new_stalled.add(f.target_robot)
        self.active_blocked_cells = new_blocked
        self.active_stalled_robots = new_stalled

        # 3. Expire priority bumps & defer holds
        for rt in self.robots.values():
            if rt.priority_bump_delta > 0.0 and tick >= rt.priority_bump_expires_tick:
                rt.priority_bump_delta = 0.0
                rt.priority_bump_expires_tick = -1
            if rt.defer_ticks_remaining > 0:
                rt.defer_ticks_remaining -= 1

        # 4. Handle exogenous order cancellations and persistent no_route cancellations
        for ord_rt in self.orders.values():
            if ord_rt.state in ("completed", "cancelled"):
                continue
            if ord_rt.spec.cancel_at_tick is not None and tick >= ord_rt.spec.cancel_at_tick:
                self._cancel_order(ord_rt, tick=tick, reason="exogenous_cancel")

    def _cancel_order(self, ord_rt: OrderRuntime, *, tick: int, reason: str) -> None:
        ord_rt.state = "cancelled"
        ord_rt.cancelled_tick = tick
        ord_rt.cancel_reason = reason
        if ord_rt.assigned_robot is not None:
            rt = self.robots[ord_rt.assigned_robot]
            rt.assigned_order_id = None
            rt.phase = "idle"
            rt.cached_path = ()
            rt.last_dist_to_goal = None
            rt.no_route_streak = 0
            ord_rt.assigned_robot = None

    def _assign_orders(self, tick: int) -> None:
        """Assign queued orders to idle robots by shortest static BFS ETA with stable tie-break."""
        queued = [
            o for o in self.orders.values() if o.state == "queued"
        ]
        if not queued:
            return
        queued.sort(key=lambda o: (-float(o.spec.priority), int(o.spec.release_tick), o.spec.order_id))

        idle_robots = [
            rt for rt in self.robots.values()
            if rt.phase == "idle" and rt.assigned_order_id is None and rt.robot_id not in self.active_stalled_robots
        ]
        if not idle_robots:
            return

        gmap = self.scenario.grid_map
        for ord_rt in queued:
            if not idle_robots:
                break
            # Check pickup->drop reachability first
            pd_dist = self.distance_cache.distance(
                gmap, ord_rt.spec.pickup_cell, ord_rt.spec.drop_cell, self.active_blocked_cells
            )
            if pd_dist is None:
                continue

            best_rt: RobotRuntime | None = None
            best_key: tuple[int, str] | None = None
            for rt in idle_robots:
                d = self.distance_cache.distance(
                    gmap, rt.pos, ord_rt.spec.pickup_cell, self.active_blocked_cells
                )
                if d is None:
                    continue
                cand_key = (d, rt.robot_id)
                if best_key is None or cand_key < best_key:
                    best_key = cand_key
                    best_rt = rt

            if best_rt is not None:
                idle_robots.remove(best_rt)
                ord_rt.state = "reserved"
                ord_rt.assigned_robot = best_rt.robot_id
                ord_rt.reserved_tick = tick
                best_rt.assigned_order_id = ord_rt.spec.order_id
                best_rt.phase = "to_pickup"
                best_rt.cached_path = ()
                best_rt.reservation_age = 0
                best_rt.last_dist_to_goal = best_key[0]  # type: ignore[index]
                best_rt.no_route_streak = 0
                best_rt.session_epoch += 0  # keeps current epoch; bumped only on explicit session restart

    def _idle_vacate_goal(self, rt: RobotRuntime) -> Coord | None:
        """If an idle robot is sitting on a station cell, pick a nearby non-station cell to vacate to."""
        gmap = self.scenario.grid_map
        if gmap.cell_type(rt.pos) not in (STATION_PICKUP, STATION_DROP):
            return None
        occupied = {r.pos for r in self.robots.values() if r.robot_id != rt.robot_id}
        # Prefer adjacent free/corridor cell first
        for dr, dc in CARDINAL_DELTAS:
            nxt = (rt.pos[0] + dr, rt.pos[1] + dc)
            if gmap.is_traversable(nxt, self.active_blocked_cells) and gmap.cell_type(nxt) not in (STATION_PICKUP, STATION_DROP) and nxt not in occupied:
                return nxt
        # Fallback BFS to nearest unoccupied non-station cell
        seen = {rt.pos}
        q: deque[Coord] = deque([rt.pos])
        while q:
            cur = q.popleft()
            for nxt in gmap.neighbors(cur, self.active_blocked_cells):
                if nxt in seen:
                    continue
                seen.add(nxt)
                if gmap.cell_type(nxt) not in (STATION_PICKUP, STATION_DROP) and nxt not in occupied:
                    return nxt
                q.append(nxt)
        return None

    def _plan_actions(self, tick: int) -> dict[str, PlanResult]:
        plan_inputs: list[RobotPlanInput] = []
        for rid in sorted(self.robots.keys()):
            rt = self.robots[rid]
            goal = self._robot_goal(rt)
            phase_for_plan = rt.phase
            if goal is None and rt.phase == "idle":
                vacate = self._idle_vacate_goal(rt)
                if vacate is not None:
                    goal = vacate
                    phase_for_plan = "to_vacate"
            plan_inputs.append(
                RobotPlanInput(
                    robot_id=rid,
                    pos=rt.pos,
                    goal=goal,
                    phase=phase_for_plan,
                    base_priority=rt.init.base_priority,
                    wait_ticks=rt.wait_ticks,
                    bump_delta=rt.priority_bump_delta,
                    defer_hold=(rt.defer_ticks_remaining > 0),
                    stalled_fault=(rid in self.active_stalled_robots),
                    replan_requested=rt.replan_requested,
                    cached_path=rt.cached_path,
                    last_plan_tick=rt.last_plan_tick,
                    allowed_zones=rt.init.allowed_zones,
                )
            )

        plans = self.planner.plan_step(
            robots=plan_inputs,
            grid_map=self.scenario.grid_map,
            blocked_cells=self.active_blocked_cells,
            current_tick=tick,
            horizon_ticks=self.scenario.horizon_ticks,
        )

        for rid, res in plans.items():
            rt = self.robots[rid]
            rt.replan_requested = False
            if res.replanned:
                self._total_replans += 1
                rt.last_plan_tick = tick
                goal = self._robot_goal(rt)
                d_now = (
                    self.distance_cache.distance(self.scenario.grid_map, rt.pos, goal, self.active_blocked_cells)
                    if goal is not None
                    else None
                )
                rt.recent_replan_dists.append((tick, d_now))
            rt.cached_path = res.path
            if res.reason == "no_route":
                rt.no_route_streak += 1
            else:
                rt.no_route_streak = 0
        return plans

    def _arbitrate_and_move(self, tick: int, plans: Mapping[str, PlanResult]) -> tuple[ArbitrationResult, set[str]]:
        cur_pos = {rid: rt.pos for rid, rt in self.robots.items()}
        proposals = {rid: plans[rid].next_cell for rid in self.robots}
        priorities = {rid: plans[rid].effective_priority for rid in self.robots}
        stationary = {
            rid
            for rid, rt in self.robots.items()
            if rt.phase in ("picking", "dropping")
            or rt.defer_ticks_remaining > 0
            or rid in self.active_stalled_robots
        }
        allowed_z = {rid: rt.init.allowed_zones for rid, rt in self.robots.items()}

        arb = self.arbiter.arbitrate(
            tick=tick,
            grid_map=self.scenario.grid_map,
            current_positions=cur_pos,
            proposals=proposals,
            priorities=priorities,
            blocked_cells=self.active_blocked_cells,
            stationary_forced=stationary,
            allowed_zones=allowed_z,
        )
        self.committed_collisions_total += arb.committed_collisions
        for rp in arb.rejected_proposals:
            self.rejected_proposals_logs.append(rp.to_dict())

        rej_by_robot = {rp.robot_id: rp.reason for rp in arb.rejected_proposals}
        progressed_move: set[str] = set()

        for rid, rt in self.robots.items():
            rt.prev_pos = rt.pos
            new_pos = arb.committed_positions[rid]
            moved = new_pos != rt.pos
            rt.pos = new_pos
            rt.recent_positions.append(new_pos)

            plan_res = plans[rid]
            goal = self._robot_goal(rt)
            new_dist = (
                self.distance_cache.distance(self.scenario.grid_map, new_pos, goal, self.active_blocked_cells)
                if goal is not None
                else None
            )

            if rt.phase == "picking":
                rt.last_move_attempt = "PICK"
                rt.last_block_reason = "service_wait"
            elif rt.phase == "dropping":
                rt.last_move_attempt = "DROP"
                rt.last_block_reason = "service_wait"
            elif rt.defer_ticks_remaining > 0:
                rt.last_move_attempt = "YIELD"
                rt.last_block_reason = "defer"
            elif rid in self.active_stalled_robots:
                rt.last_move_attempt = "WAIT"
                rt.last_block_reason = "robot_stall"
            elif moved:
                rt.last_move_attempt = "MOVE"
                rt.last_block_reason = None
                rt.total_moves += 1
            elif plan_res.reason == "budget_exhausted":
                rt.last_move_attempt = "PLAN"
                rt.last_block_reason = "budget_exhausted"
            elif plan_res.reason == "no_route":
                rt.last_move_attempt = "WAIT"
                rt.last_block_reason = "blocked_cell"
            elif rid in rej_by_robot:
                rt.last_move_attempt = "MOVE"
                rt.last_block_reason = rej_by_robot[rid]
            elif plan_res.next_cell == rt.prev_pos and rt.phase in ("to_pickup", "to_drop"):
                rt.last_move_attempt = "WAIT"
                rt.last_block_reason = "reservation_wait"
            else:
                rt.last_move_attempt = "WAIT"
                rt.last_block_reason = None

            # Update wait/progress counters
            if rt.phase in ("to_pickup", "to_drop"):
                if moved:
                    rt.wait_ticks = 0
                    if rt.last_dist_to_goal is not None and new_dist is not None and new_dist < rt.last_dist_to_goal:
                        rt.ticks_since_progress = 0
                        progressed_move.add(rid)
                    else:
                        rt.ticks_since_progress += 1
                else:
                    rt.wait_ticks += 1
                    rt.ticks_since_progress += 1
                    rt.blocked_ticks_total += 1
                rt.reservation_age += 1
            else:
                rt.wait_ticks = 0
                if rt.phase == "idle":
                    rt.ticks_since_progress = 0
                    rt.reservation_age = 0

            rt.last_dist_to_goal = new_dist

        return arb, progressed_move

    def _advance_service(self, tick: int) -> tuple[set[str], set[str]]:
        """Advance pickup/drop service and arrival transitions. Returns `(serviced, completed_milestones)`."""
        serviced: set[str] = set()
        completed_milestones: set[str] = set()

        for rid in sorted(self.robots.keys()):
            rt = self.robots[rid]
            rt.last_service_progress = 0.0
            if rt.assigned_order_id is None:
                continue
            ord_rt = self.orders[rt.assigned_order_id]

            # Arrival transitions
            if rt.phase == "to_pickup" and rt.pos == ord_rt.spec.pickup_cell:
                rt.phase = "picking"
                rt.cached_path = ()
                rt.ticks_since_progress = 0
                completed_milestones.add(rid)
            elif rt.phase == "to_drop" and rt.pos == ord_rt.spec.drop_cell:
                rt.phase = "dropping"
                rt.cached_path = ()
                rt.ticks_since_progress = 0
                completed_milestones.add(rid)

            # Service progress
            if rt.phase == "picking":
                if ord_rt.state != "reserved":
                    raise SimulationInvariantError(
                        f"Order {ord_rt.spec.order_id} in invalid state {ord_rt.state} during picking"
                    )
                ord_rt.pickup_progress += 1
                rt.last_service_progress = 1.0 / float(max(1, ord_rt.spec.pickup_ticks))
                rt.ticks_since_progress = 0
                serviced.add(rid)
                if ord_rt.pickup_progress >= ord_rt.spec.pickup_ticks:
                    ord_rt.state = "loaded"
                    ord_rt.loaded_tick = tick
                    rt.phase = "to_drop"
                    rt.cached_path = ()
                    rt.last_dist_to_goal = self.distance_cache.distance(
                        self.scenario.grid_map, rt.pos, ord_rt.spec.drop_cell, self.active_blocked_cells
                    )
                    completed_milestones.add(rid)

            elif rt.phase == "dropping":
                if ord_rt.state != "loaded":
                    raise SimulationInvariantError(
                        f"Order {ord_rt.spec.order_id} cannot drop without loaded state (got {ord_rt.state})"
                    )
                ord_rt.drop_progress += 1
                rt.last_service_progress = 1.0 / float(max(1, ord_rt.spec.drop_ticks))
                rt.ticks_since_progress = 0
                serviced.add(rid)
                if ord_rt.drop_progress >= ord_rt.spec.drop_ticks:
                    ord_rt.state = "completed"
                    ord_rt.completed_tick = tick
                    rt.assigned_order_id = None
                    rt.phase = "idle"
                    rt.cached_path = ()
                    rt.last_dist_to_goal = None
                    rt.reservation_age = 0
                    completed_milestones.add(rid)

        return serviced, completed_milestones

    def _emit_observations_and_oracle(
        self,
        tick: int,
        plans: Mapping[str, PlanResult],
        moved_robots: AbstractSet[str],
        serviced_robots: AbstractSet[str],
        completed_milestones: AbstractSet[str],
    ) -> tuple[list[WarehouseObservation], list[ZoneObservation]]:
        gmap = self.scenario.grid_map
        pos_to_robot = {rt.pos: rid for rid, rt in self.robots.items()}
        active_sessions = sum(1 for rt in self.robots.values() if rt.phase != "idle")
        active_sessions = max(1, active_sessions)

        robot_obs: list[WarehouseObservation] = []
        robot_truths: list[dict[str, Any]] = []

        for rid in sorted(self.robots.keys()):
            rt = self.robots[rid]
            goal = self._robot_goal(rt)
            goal_str = f"{'pickup' if rt.phase in ('to_pickup','picking') else 'drop'}:{goal[0]},{goal[1]}" if goal is not None else None
            zone_id = gmap.zone_at(rt.pos)

            prev_obs = self._prev_obs_by_robot.get(rid)
            # Causal distance delta from previous distance to current distance
            est_delta: float | None = None
            if prev_obs is not None and rt.phase in ("to_pickup", "to_drop") and rt.last_dist_to_goal is not None:
                # Recompute strictly causal step distance improvement
                prev_pos_d = self.distance_cache.distance(gmap, rt.prev_pos, goal, self.active_blocked_cells) if goal is not None else None
                if prev_pos_d is not None:
                    est_delta = float(prev_pos_d - rt.last_dist_to_goal)

            # Bounded local neighbors (Manhattan <= 2), NO neighbor IDs exposed
            neighbors: list[dict[str, Any]] = []
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    if dr == 0 and dc == 0:
                        continue
                    if abs(dr) + abs(dc) > 2:
                        continue
                    cand_c = (rt.pos[0] + dr, rt.pos[1] + dc)
                    n_rid = pos_to_robot.get(cand_c)
                    if n_rid is not None:
                        n_rt = self.robots[n_rid]
                        neighbors.append(
                            {
                                "dr": dr,
                                "dc": dc,
                                "phase": n_rt.phase,
                                "blocked": n_rt.ticks_since_progress >= 2,
                                "moving": n_rid in moved_robots,
                            }
                        )

            # Causal legitimate_wait: ONLY from observable service phase or observable advancing queue ahead
            intended_next = plans[rid].next_cell
            ahead_advancing = False
            if rt.phase in ("to_pickup", "to_drop") and goal is not None:
                # Identify immediate ahead robot via intended_next or shortest-path neighbor toward goal
                cur_rid = rid
                seen_chain = {rid}
                for _ in range(4):
                    cur_rt = self.robots[cur_rid]
                    cur_goal = self._robot_goal(cur_rt)
                    cand_ahead: str | None = None
                    if cur_rid == rid and intended_next != cur_rt.pos:
                        cand_ahead = pos_to_robot.get(intended_next)
                    if cand_ahead is None and cur_goal is not None:
                        d_here = self.distance_cache.distance(gmap, cur_rt.pos, cur_goal, self.active_blocked_cells)
                        if d_here is not None:
                            for dr, dc in CARDINAL_DELTAS:
                                n_cell = (cur_rt.pos[0] + dr, cur_rt.pos[1] + dc)
                                if n_cell in pos_to_robot:
                                    d_n = self.distance_cache.distance(gmap, n_cell, cur_goal, self.active_blocked_cells)
                                    if d_n is not None and d_n < d_here:
                                        cand_ahead = pos_to_robot[n_cell]
                                        break
                    if cand_ahead is None or cand_ahead in seen_chain:
                        if cand_ahead in seen_chain:
                            ahead_advancing = False
                        break
                    seen_chain.add(cand_ahead)
                    ahead_rt = self.robots[cand_ahead]
                    if (
                        ahead_rt.phase in ("picking", "dropping")
                        or cand_ahead in moved_robots
                        or ahead_rt.ticks_since_progress <= 3
                    ):
                        ahead_advancing = True
                        break
                    cur_rid = cand_ahead

            legit_wait = (
                rt.phase in ("picking", "dropping")
                or (
                    rt.phase in ("to_pickup", "to_drop")
                    and rt.last_move_attempt in ("WAIT", "MOVE")
                    and ahead_advancing
                    and rt.ticks_since_progress <= 4
                )
            )

            # Detect observable 2-cell oscillation A->B->A->B
            recent_osc = False
            if len(rt.recent_positions) >= 4:
                pts = list(rt.recent_positions)[-4:]
                if pts[0] != pts[1] and pts[0] == pts[2] and pts[1] == pts[3]:
                    recent_osc = True

            # Detect fruitless replan (2 consecutive replans with no distance reduction)
            fruitless = False
            if len(rt.recent_replan_dists) >= 2:
                (_t0, d0), (_t1, d1) = rt.recent_replan_dists[-2], rt.recent_replan_dists[-1]
                if d0 is not None and d1 is not None and d1 >= d0 and rt.ticks_since_progress >= 4:
                    fruitless = True

            obs = WarehouseObservation(
                tick=tick,
                robot_id=rid,
                session_epoch=rt.session_epoch,
                active_goal=goal_str,
                zone_id=zone_id,
                order_phase=rt.phase,
                est_distance_delta=est_delta,
                service_progress=rt.last_service_progress,
                ticks_since_progress=rt.ticks_since_progress,
                move_attempt=rt.last_move_attempt,
                block_reason=rt.last_block_reason,
                reservation_age=rt.reservation_age,
                local_neighbors=tuple(neighbors[:8]),
                legitimate_wait=legit_wait,
                seq=rt.seq_counter,
                active_sessions=active_sessions,
                recent_oscillation=recent_osc,
                fruitless_replan=fruitless,
            )
            rt.seq_counter += 1
            self._prev_obs_by_robot[rid] = obs
            robot_obs.append(obs)
            self.observations_stream.append(obs.to_dict())

            # Ground-truth snapshot strictly for OperationalOracle
            robot_truths.append(
                {
                    "robot_id": rid,
                    "pos": rt.pos,
                    "zone_id": zone_id,
                    "phase": rt.phase,
                    "active_goal": goal_str,
                    "bfs_dist": rt.last_dist_to_goal,
                    "intended_next": intended_next if intended_next != rt.pos else None,
                    "moved": rid in moved_robots,
                    "serviced": rid in serviced_robots,
                    "completed_milestone": rid in completed_milestones,
                    "exogenous_stall": rid in self.active_stalled_robots,
                    "no_route": plans[rid].reason == "no_route",
                }
            )

        # Build ZoneObservations
        zone_obs: list[ZoneObservation] = []
        for zname in sorted(set(gmap.zone_names)):
            z_obs = [o for o in robot_obs if o.zone_id == zname]
            cur_occ = {(o.robot_id, self.robots[o.robot_id].pos) for o in z_obs}
            prev_occ = self._zone_occ_prev.get(zname, set())
            occ_changes = len(cur_occ.symmetric_difference(prev_occ))
            self._zone_occ_prev[zname] = cur_occ

            active_z = [o for o in z_obs if o.order_phase != "idle"]
            blk_cnt = sum(1 for o in z_obs if o.block_reason is not None and not o.legitimate_wait)
            avg_wait = float(np.mean([o.ticks_since_progress for o in active_z])) if active_z else 0.0
            svc_comp = sum(1 for o in z_obs if self.robots[o.robot_id].robot_id in completed_milestones)
            legit_cnt = sum(1 for o in z_obs if o.legitimate_wait)
            if svc_comp > 0 or occ_changes > 0:
                z_delta = 0.25 if svc_comp > 0 else 0.10
            elif blk_cnt > 0:
                z_delta = 0.0
            else:
                z_delta = 0.05 if not active_z else 0.0

            zo = ZoneObservation(
                tick=tick,
                zone_id=zname,
                session_epoch=0,
                active_robots_in_zone=len(active_z),
                blocked_attempts=blk_cnt,
                avg_wait_ticks=avg_wait,
                occupancy_changes=occ_changes,
                service_completions=svc_comp,
                legitimate_wait_count=legit_cnt,
                observable_delta=z_delta,
                seq=tick,
                active_sessions=max(1, len(gmap.zone_names)),
            )
            zone_obs.append(zo)
            self.zone_observations_stream.append(zo.to_dict())

        # Oracle observes ground truth
        self.oracle.observe_tick(tick=tick, robot_truths=robot_truths)

        # Pass observations through degraded comms channel if comms_degraded fault is active
        if self.comms_channel is not None:
            degraded_active = self._active_comms_fault(tick) is not None
            delivered_obs = self.comms_channel.send(robot_obs, current_tick=tick, degraded=degraded_active)
            return delivered_obs, zone_obs
        return robot_obs, zone_obs

    def _supervisor_step(
        self,
        tick: int,
        delivered_obs: Sequence[WarehouseObservation],
        zone_obs: Sequence[ZoneObservation],
        plans: Mapping[str, PlanResult],
        progressed_robots: set[str],
    ) -> None:
        self.controller.update_recovery_outcomes(current_tick=tick, progressed_robots=progressed_robots)
        if self.arm == "P0":
            return

        alert_ttl = self.controller.alert_ttl_ticks
        recs: list[PolicyRecommendation] = []

        if self.supervisor_fn is not None:
            recs = list(self.supervisor_fn(delivered_obs, zone_obs, tick))
        elif self.arm == "P1" and self.p1_recovery is not None:
            pos_to_robot = {rt.pos: rid for rid, rt in self.robots.items()}
            obs_by_rid = {o.robot_id: o for o in delivered_obs}
            p1_inputs: list[dict[str, Any]] = []
            for rid, rt in self.robots.items():
                o = obs_by_rid.get(rid)
                p1_inputs.append(
                    {
                        "robot_id": rid,
                        "pos": rt.pos,
                        "zone_id": self.scenario.grid_map.zone_at(rt.pos),
                        "order_phase": rt.phase,
                        "intended_next": plans[rid].next_cell if plans[rid].next_cell != rt.pos else None,
                        "ticks_since_progress": o.ticks_since_progress if o is not None else rt.ticks_since_progress,
                        "block_reason": o.block_reason if o is not None else rt.last_block_reason,
                        "legitimate_wait": o.legitimate_wait if o is not None else False,
                    }
                )
            recs = self.p1_recovery.recommend(current_tick=tick, robot_states=p1_inputs)
        elif self.policy is not None:
            if self.zone_mode:
                for zo in zone_obs:
                    ev = zone_observation_to_action_event(zo)
                    dec_ev, sc = self.policy.step_with_score(ev)
                    if dec_ev.decision == "PAUSE_LOOP":
                        recs.append(
                            PolicyRecommendation(
                                decision="REVIEW_STALL",
                                target_id=f"zone:{zo.zone_id}",
                                score=float(sc),
                                evidence={"reason": dec_ev.reason, "zone_id": zo.zone_id},
                                issued_tick=zo.tick,
                                expires_tick=zo.tick + alert_ttl,
                                policy_name=self.policy_name,
                                zone_id=zo.zone_id,
                            )
                        )
            else:
                for obs in delivered_obs:
                    if obs.order_phase not in ("to_pickup", "to_drop"):
                        continue
                    ev = observation_to_action_event(obs)
                    dec_ev, sc = self.policy.step_with_score(ev)
                    if dec_ev.decision == "PAUSE_LOOP":
                        recs.append(
                            PolicyRecommendation(
                                decision="REVIEW_STALL",
                                target_id=obs.robot_id,
                                score=float(sc),
                                evidence={
                                    "reason": dec_ev.reason,
                                    "block_reason": obs.block_reason,
                                    "recent_oscillation": obs.recent_oscillation,
                                    "ticks_since_progress": obs.ticks_since_progress,
                                },
                                issued_tick=obs.tick,
                                expires_tick=obs.tick + alert_ttl,
                                policy_name=self.policy_name,
                                zone_id=obs.zone_id,
                            )
                        )

        robot_ctxs = {
            rid: {
                "zone_id": self.scenario.grid_map.zone_at(rt.pos),
                "order_phase": rt.phase,
                "block_reason": rt.last_block_reason,
                "ticks_since_progress": rt.ticks_since_progress,
                "recent_oscillation": (
                    len(rt.recent_positions) >= 4
                    and rt.recent_positions[-4] != rt.recent_positions[-3]
                    and rt.recent_positions[-4] == rt.recent_positions[-2]
                    and rt.recent_positions[-3] == rt.recent_positions[-1]
                ),
            }
            for rid, rt in self.robots.items()
        }

        directives = self.controller.process(recs, current_tick=tick, robot_contexts=robot_ctxs)
        for d in directives:
            if not d.authorized or d.target_id not in self.robots:
                continue
            rt = self.robots[d.target_id]
            if d.action == "DEFER":
                rt.defer_ticks_remaining = max(rt.defer_ticks_remaining, d.defer_hold_ticks)
                rt.cached_path = ()
            elif d.action == "PRIORITY_BUMP":
                rt.priority_bump_delta = d.priority_bump_delta
                rt.priority_bump_expires_tick = tick + d.priority_bump_ttl_ticks
                rt.replan_requested = True
            elif d.action == "REQUEST_REPLAN":
                rt.cached_path = ()
                rt.replan_requested = True

    def _finalize_horizon_no_route_cancellations(self, tick: int) -> None:
        """Cancel orders that are unreachable (`no_route`) due to active cell blocks at horizon close."""
        if not self.active_blocked_cells:
            return
        gmap = self.scenario.grid_map
        for ord_rt in self.orders.values():
            if ord_rt.state in ("completed", "cancelled"):
                continue
            if ord_rt.state == "queued":
                pd = self.distance_cache.distance(gmap, ord_rt.spec.pickup_cell, ord_rt.spec.drop_cell, self.active_blocked_cells)
                if pd is None:
                    self._cancel_order(ord_rt, tick=tick, reason="no_route")
            elif ord_rt.state == "reserved" and ord_rt.assigned_robot is not None:
                rt = self.robots[ord_rt.assigned_robot]
                d1 = self.distance_cache.distance(gmap, rt.pos, ord_rt.spec.pickup_cell, self.active_blocked_cells)
                d2 = self.distance_cache.distance(gmap, ord_rt.spec.pickup_cell, ord_rt.spec.drop_cell, self.active_blocked_cells)
                if d1 is None or d2 is None:
                    self._cancel_order(ord_rt, tick=tick, reason="no_route")
            elif ord_rt.state == "loaded" and ord_rt.assigned_robot is not None:
                rt = self.robots[ord_rt.assigned_robot]
                d2 = self.distance_cache.distance(gmap, rt.pos, ord_rt.spec.drop_cell, self.active_blocked_cells)
                if d2 is None:
                    self._cancel_order(ord_rt, tick=tick, reason="no_route")

    def verify_invariants(self, tick: int) -> None:
        """Verify all per-tick simulator invariants (E05)."""
        if tick != self.tick:
            raise SimulationInvariantError(f"Tick regression or mismatch: expected {self.tick}, got {tick}")

        gmap = self.scenario.grid_map
        occupied: set[Coord] = set()
        for rid, rt in self.robots.items():
            if not gmap.in_bounds(rt.pos) or gmap.cell_type(rt.pos) == 1:
                raise SimulationInvariantError(f"Robot {rid} on untraversable cell {rt.pos} at tick {tick}")
            if rt.pos in occupied:
                raise SimulationInvariantError(f"Double occupancy at {rt.pos} at tick {tick}")
            occupied.add(rt.pos)

        # Single order state + conservation invariant
        counts = {s: 0 for s in ORDER_STATES}
        seen_ids: set[str] = set()
        for oid, ort in self.orders.items():
            if oid in seen_ids:
                raise SimulationInvariantError(f"Duplicate order in ledger: {oid}")
            seen_ids.add(oid)
            if ort.state not in ORDER_STATES:
                raise SimulationInvariantError(f"Invalid order state {ort.state!r} for {oid}")
            if ort.state == "completed" and (ort.loaded_tick is None or ort.drop_progress < ort.spec.drop_ticks):
                raise SimulationInvariantError(f"Order {oid} completed without pickup/drop completion")
            counts[ort.state] += 1

        emitted = len(self.emitted_order_ids)
        ledger_total = sum(counts.values())
        if emitted != ledger_total or emitted != len(self.orders):
            raise SimulationInvariantError(
                f"Order conservation violated at tick {tick}: emitted={emitted}, ledger_total={ledger_total}, counts={counts}"
            )

    def step(self, tick: int) -> None:
        if tick <= self.tick:
            raise SimulationInvariantError(f"Tick regression: {tick} <= {self.tick}")
        self.tick = tick

        self._ingest(tick)
        self._assign_orders(tick)
        plans = self._plan_actions(tick)
        arb, progressed_move = self._arbitrate_and_move(tick, plans)
        serviced, completed_milestones = self._advance_service(tick)

        # Also check persistent no_route cancellation when fault persists through horizon
        if tick == self.scenario.horizon_ticks - 1:
            self._finalize_horizon_no_route_cancellations(tick)

        delivered_obs, zone_obs = self._emit_observations_and_oracle(
            tick, plans, arb.moved_robots, serviced, completed_milestones
        )
        progressed_all = progressed_move | serviced | completed_milestones
        self._supervisor_step(tick, delivered_obs, zone_obs, plans, progressed_all)
        self.verify_invariants(tick)

        if self.record_frames:
            self.frames.append(
                {
                    "tick": int(tick),
                    "robots": [
                        {
                            "robot_id": rid,
                            "pos": list(rt.pos),
                            "phase": rt.phase,
                            "order_id": rt.assigned_order_id,
                            "wait_ticks": rt.wait_ticks,
                            "ticks_since_progress": rt.ticks_since_progress,
                            "bump": rt.priority_bump_delta > 0.0,
                            "defer": rt.defer_ticks_remaining > 0,
                        }
                        for rid, rt in sorted(self.robots.items())
                    ],
                    "blocked_cells": [list(c) for c in sorted(self.active_blocked_cells)],
                    "orders_completed": sum(1 for o in self.orders.values() if o.state == "completed"),
                    "orders_cancelled": sum(1 for o in self.orders.values() if o.state == "cancelled"),
                }
            )

    def run(self) -> SimulationResult:
        for t in range(self.scenario.horizon_ticks):
            self.step(t)

        emitted = len(self.emitted_order_ids)
        completed_orders = [o for o in self.orders.values() if o.state == "completed"]
        cancelled_orders = [o for o in self.orders.values() if o.state == "cancelled"]
        pending_orders = [o for o in self.orders.values() if o.state in ("queued", "reserved", "loaded")]

        warmup = min(self.scenario.warmup_ticks, max(0, self.scenario.horizon_ticks - 1))
        measured_ticks = max(1, self.scenario.horizon_ticks - warmup)
        measured_hours = (float(measured_ticks) * self.tick_duration_s) / 3600.0
        completed_after_warmup = sum(
            1 for o in completed_orders if o.completed_tick is not None and o.completed_tick >= warmup
        )
        throughput_per_hr = float(completed_after_warmup) / measured_hours if measured_hours > 0.0 else 0.0

        delivery_latencies = [
            float(o.completed_tick - o.spec.release_tick)
            for o in completed_orders
            if o.completed_tick is not None
        ]
        p95_deliv = float(np.percentile(delivery_latencies, 95)) if delivery_latencies else None
        comp_rate = float(len(completed_orders)) / float(emitted) if emitted > 0 else 1.0

        blocked_total = sum(rt.blocked_ticks_total for rt in self.robots.values())
        blocked_per_robot = float(blocked_total) / float(max(1, len(self.robots)))

        stream_bytes = json.dumps(self.observations_stream, sort_keys=True, separators=(",", ":")).encode("utf-8")
        stream_hash = hashlib.sha256(stream_bytes).hexdigest()

        return SimulationResult(
            world_id=self.scenario.world_id,
            arm=self.arm,
            policy_name=self.policy_name,
            horizon_ticks=self.scenario.horizon_ticks,
            warmup_ticks=self.scenario.warmup_ticks,
            tick_duration_s=self.tick_duration_s,
            orders_emitted=emitted,
            orders_completed=len(completed_orders),
            orders_cancelled=len(cancelled_orders),
            orders_pending=len(pending_orders),
            throughput_per_hr=throughput_per_hr,
            p95_delivery_ticks=p95_deliv,
            completion_rate=comp_rate,
            blocked_ticks_total=blocked_total,
            blocked_ticks_per_robot=blocked_per_robot,
            committed_collisions=self.committed_collisions_total,
            rejected_proposals=len(self.rejected_proposals_logs),
            interventions_authorized=self.controller.authorized_count,
            replans=self.controller.replan_count,
            unrecovered_replans=self.controller.unrecovered_replan_count,
            order_ledger=[o.to_dict() for o in self.orders.values()],
            observations_stream=self.observations_stream,
            observations_stream_hash=stream_hash,
            zone_observations_stream=self.zone_observations_stream,
            oracle_incidents=[inc.to_dict() for inc in self.oracle.incidents],
            oracle_counts=self.oracle.incidents_by_label(),
            intervention_logs=self.controller.logs,
            rejected_proposal_logs=self.rejected_proposals_logs,
            frames=self.frames,
        )
