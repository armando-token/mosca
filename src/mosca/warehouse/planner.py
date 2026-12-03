"""Space-Time A* planner with cached static BFS heuristic and P1 conventional recovery."""

from __future__ import annotations

import heapq
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import AbstractSet, Any, Mapping, Sequence

import numpy as np

from mosca.warehouse.intervention import PolicyRecommendation
from mosca.warehouse.scenario import CARDINAL_DELTAS, Coord, GridMap


class StaticDistanceCache:
    """Bounded LRU cache of static BFS shortest-path distance tables per `(grid_hash, blocked_cells)`."""

    def __init__(self, max_tables: int = 128) -> None:
        self.max_tables = max(1, int(max_tables))
        # key: (grid_hash, frozenset[Coord]) -> dict[goal_coord, np.ndarray(int32)]
        self._tables: OrderedDict[tuple[str, frozenset[Coord]], dict[Coord, np.ndarray]] = OrderedDict()

    def _get_map_cache(
        self, grid_map: GridMap, blocked_cells: AbstractSet[Coord]
    ) -> dict[Coord, np.ndarray]:
        key = (grid_map.grid_hash(), frozenset(blocked_cells))
        entry = self._tables.get(key)
        if entry is not None:
            self._tables.move_to_end(key)
            return entry
        entry = {}
        self._tables[key] = entry
        while len(self._tables) > self.max_tables:
            self._tables.popitem(last=False)
        return entry

    def get_distance_grid(
        self,
        grid_map: GridMap,
        goal: Coord,
        blocked_cells: AbstractSet[Coord] = frozenset(),
    ) -> np.ndarray:
        """Return int32 `(H, W)` BFS distance grid to `goal` (`-1` if unreachable)."""
        mcache = self._get_map_cache(grid_map, blocked_cells)
        dist = mcache.get(goal)
        if dist is not None:
            return dist

        dist = np.full((grid_map.height, grid_map.width), -1, dtype=np.int32)
        if not grid_map.is_traversable(goal, blocked_cells):
            mcache[goal] = dist
            return dist

        dist[goal[0], goal[1]] = 0
        q: deque[Coord] = deque([goal])
        cells = grid_map.cells
        h, w = grid_map.height, grid_map.width
        blk = blocked_cells
        while q:
            r, c = q.popleft()
            d_next = int(dist[r, c]) + 1
            for dr, dc in CARDINAL_DELTAS:
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and dist[nr, nc] == -1 and int(cells[nr, nc]) != 1:
                    if (nr, nc) not in blk:
                        dist[nr, nc] = d_next
                        q.append((nr, nc))
        mcache[goal] = dist
        return dist

    def distance(
        self,
        grid_map: GridMap,
        src: Coord,
        goal: Coord,
        blocked_cells: AbstractSet[Coord] = frozenset(),
    ) -> int | None:
        if not grid_map.in_bounds(src) or not grid_map.in_bounds(goal):
            return None
        dgrid = self.get_distance_grid(grid_map, goal, blocked_cells)
        d = int(dgrid[src[0], src[1]])
        return None if d < 0 else d


@dataclass(frozen=True)
class RobotPlanInput:
    robot_id: str
    pos: Coord
    goal: Coord | None
    phase: str  # "idle" | "to_pickup" | "picking" | "to_drop" | "dropping"
    base_priority: float
    wait_ticks: int
    bump_delta: float = 0.0
    defer_hold: bool = False
    stalled_fault: bool = False
    replan_requested: bool = False
    cached_path: tuple[Coord, ...] = ()
    last_plan_tick: int = -999
    allowed_zones: tuple[str, ...] | None = None


@dataclass(frozen=True)
class PlanResult:
    robot_id: str
    path: tuple[Coord, ...]  # path[0] == current pos; path[1] (if len>1) is next cell
    next_cell: Coord
    reason: str  # "planned" | "cached" | "budget_exhausted" | "no_route" | "at_goal" | "hold_service" | "hold_defer" | "hold_fault" | "idle"
    expansions: int
    replanned: bool
    effective_priority: float


class SpaceTimeReservationTable:
    """Vertex + edge + follow-released-cell space-time reservation table."""

    def __init__(self, allow_follow_released_cell: bool = False) -> None:
        self.allow_follow_released_cell = bool(allow_follow_released_cell)
        # time -> {coord: robot_id}
        self.vertex: dict[int, dict[Coord, str]] = {}
        # time -> set[(from_coord, to_coord)] for transition t -> t+1
        self.edges: dict[int, set[tuple[Coord, Coord]]] = {}

    def reserve_vertex(self, t: int, cell: Coord, robot_id: str) -> None:
        self.vertex.setdefault(t, {})[cell] = robot_id

    def reserve_step(self, t: int, u: Coord, v: Coord, robot_id: str) -> None:
        self.reserve_vertex(t, u, robot_id)
        self.reserve_vertex(t + 1, v, robot_id)
        if u != v:
            self.edges.setdefault(t, set()).add((u, v))

    def reserve_path(self, start_tick: int, path: Sequence[Coord], robot_id: str) -> None:
        if not path:
            return
        self.reserve_vertex(start_tick, path[0], robot_id)
        for i in range(len(path) - 1):
            self.reserve_step(start_tick + i, path[i], path[i + 1], robot_id)

    def can_transition(self, robot_id: str, t: int, u: Coord, v: Coord) -> bool:
        t_next = t + 1
        occ_next = self.vertex.get(t_next, {}).get(v)
        if occ_next is not None and occ_next != robot_id:
            return False
        if u != v:
            # Edge swap check: another robot moving v -> u at t -> t+1
            if (v, u) in self.edges.get(t, ()):
                return False
            # Strict allow_follow_released_cell = false:
            # Forbid entering v at t+1 if v was occupied by another robot at t
            if not self.allow_follow_released_cell:
                occ_prev = self.vertex.get(t, {}).get(v)
                if occ_prev is not None and occ_prev != robot_id:
                    return False
        return True

    def path_is_valid(
        self,
        *,
        robot_id: str,
        start_tick: int,
        path: Sequence[Coord],
        grid_map: GridMap,
        blocked_cells: AbstractSet[Coord],
        allowed_zones: tuple[str, ...] | None = None,
    ) -> bool:
        if len(path) < 2:
            return False
        allowed_set = set(allowed_zones) if allowed_zones is not None else None
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            if not grid_map.is_traversable(v, blocked_cells):
                return False
            if allowed_set is not None and grid_map.zone_at(v) not in allowed_set:
                return False
            if not self.can_transition(robot_id, start_tick + i, u, v):
                return False
        return True


class SpaceTimePlanner:
    """Rolling-horizon Space-Time A* planner with static BFS heuristic & event-driven replanning."""

    def __init__(
        self,
        *,
        reservation_horizon_H: int = 12,
        replan_period_ticks: int = 4,
        node_expansion_budget: int = 2000,
        aging_weight: float = 0.05,
        allow_follow_released_cell: bool = False,
        distance_cache: StaticDistanceCache | None = None,
    ) -> None:
        self.reservation_horizon_H = max(1, int(reservation_horizon_H))
        self.replan_period_ticks = max(1, int(replan_period_ticks))
        self.node_expansion_budget = max(1, int(node_expansion_budget))
        self.aging_weight = float(aging_weight)
        self.allow_follow_released_cell = bool(allow_follow_released_cell)
        self.distance_cache = distance_cache or StaticDistanceCache()

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        distance_cache: StaticDistanceCache | None = None,
    ) -> "SpaceTimePlanner":
        wcfg = dict(config.get("world") or {})
        pcfg = dict(config.get("planner") or {})
        return cls(
            reservation_horizon_H=int(pcfg.get("reservation_horizon_H", 12)),
            replan_period_ticks=int(pcfg.get("replan_period_ticks", 4)),
            node_expansion_budget=int(pcfg.get("node_expansion_budget", 2000)),
            aging_weight=float(pcfg.get("aging_weight", 0.05)),
            allow_follow_released_cell=bool(wcfg.get("allow_follow_released_cell", False)),
            distance_cache=distance_cache,
        )

    def effective_priority(self, r: RobotPlanInput) -> float:
        return float(r.base_priority) + self.aging_weight * float(r.wait_ticks) + float(r.bump_delta)

    def _astar_single(
        self,
        *,
        robot: RobotPlanInput,
        grid_map: GridMap,
        blocked_cells: AbstractSet[Coord],
        table: SpaceTimeReservationTable,
        current_tick: int,
        horizon: int,
        dist_grid: np.ndarray,
    ) -> tuple[tuple[Coord, ...], str, int]:
        start = robot.pos
        goal = robot.goal
        assert goal is not None

        h0 = int(dist_grid[start[0], start[1]])
        if h0 < 0:
            return (start,), "no_route", 0
        if start == goal:
            return (start,), "at_goal", 0

        allowed_set = set(robot.allowed_zones) if robot.allowed_zones is not None else None
        # Priority queue items: (f, h, wait_count, dt, cell)
        pq: list[tuple[int, int, int, int, Coord]] = [(h0, h0, 0, 0, start)]
        best_cost: dict[tuple[Coord, int], int] = {(start, 0): 0}
        parent: dict[tuple[Coord, int], tuple[Coord, int] | None] = {(start, 0): None}

        expansions = 0
        goal_node: tuple[Coord, int] | None = None
        horizon_node: tuple[Coord, int] | None = None
        best_partial_node: tuple[Coord, int] = (start, 0)
        best_partial_score = (h0, 0)

        while pq:
            if expansions >= self.node_expansion_budget:
                return (start,), "budget_exhausted", expansions

            _f, h_cur, w_cur, dt, cell = heapq.heappop(pq)
            if w_cur > best_cost.get((cell, dt), 10**9):
                continue
            expansions += 1

            if cell == goal:
                goal_node = (cell, dt)
                break
            if dt >= horizon:
                horizon_node = (cell, dt)
                break

            if dt > 0:
                cand_score = (h_cur, -dt)
                if cand_score < best_partial_score:
                    best_partial_score = cand_score
                    best_partial_node = (cell, dt)

            t_abs = current_tick + dt
            # Candidate transitions: 4 cardinal moves + WAIT (stay at cell)
            candidates: list[Coord] = []
            for dr, dc in CARDINAL_DELTAS:
                nxt = (cell[0] + dr, cell[1] + dc)
                if grid_map.is_traversable(nxt, blocked_cells):
                    if allowed_set is None or grid_map.zone_at(nxt) in allowed_set:
                        candidates.append(nxt)
            candidates.append(cell)

            for nxt in candidates:
                if not table.can_transition(robot.robot_id, t_abs, cell, nxt):
                    continue
                h_nxt = int(dist_grid[nxt[0], nxt[1]])
                if h_nxt < 0:
                    continue
                is_wait = 1 if nxt == cell else 0
                w_nxt = w_cur + is_wait
                key_nxt = (nxt, dt + 1)
                if w_nxt < best_cost.get(key_nxt, 10**9):
                    best_cost[key_nxt] = w_nxt
                    parent[key_nxt] = (cell, dt)
                    f_nxt = (dt + 1) + h_nxt
                    heapq.heappush(pq, (f_nxt, h_nxt, w_nxt, dt + 1, nxt))

        chosen = goal_node or horizon_node or best_partial_node
        if chosen == (start, 0):
            return (start,), "no_route" if h0 < 0 else "blocked", expansions

        rev: list[Coord] = []
        cur: tuple[Coord, int] | None = chosen
        while cur is not None:
            rev.append(cur[0])
            cur = parent.get(cur)
        rev.reverse()
        return tuple(rev), "planned", expansions

    def plan_step(
        self,
        *,
        robots: Sequence[RobotPlanInput],
        grid_map: GridMap,
        blocked_cells: AbstractSet[Coord],
        current_tick: int,
        horizon_ticks: int,
    ) -> dict[str, PlanResult]:
        """Plan or reuse event-driven Space-Time paths for all robots at `current_tick`."""
        remaining = max(1, int(horizon_ticks) - int(current_tick))
        eff_horizon = min(self.reservation_horizon_H, remaining)

        table = SpaceTimeReservationTable(allow_follow_released_cell=self.allow_follow_released_cell)
        # Seed current tick occupancy for all robots
        for r in robots:
            table.reserve_vertex(current_tick, r.pos, r.robot_id)

        # Pre-reserve stationary robots across the horizon so moving robots route around them
        stationary_reasons: dict[str, str] = {}
        for r in robots:
            if r.stalled_fault:
                stationary_reasons[r.robot_id] = "hold_fault"
            elif r.defer_hold:
                stationary_reasons[r.robot_id] = "hold_defer"
            elif r.phase in ("picking", "dropping"):
                stationary_reasons[r.robot_id] = "hold_service"
            elif r.goal is None or r.phase == "idle":
                stationary_reasons[r.robot_id] = "idle"
            elif r.pos == r.goal:
                stationary_reasons[r.robot_id] = "at_goal"

            if r.robot_id in stationary_reasons:
                for dt in range(eff_horizon + 1):
                    table.reserve_vertex(current_tick + dt, r.pos, r.robot_id)

        # Order moving robots by descending effective priority, tie-break by robot_id
        prioritized = sorted(
            robots,
            key=lambda r: (-self.effective_priority(r), r.robot_id),
        )

        results: dict[str, PlanResult] = {}
        for r in prioritized:
            eff_p = self.effective_priority(r)
            if r.robot_id in stationary_reasons:
                results[r.robot_id] = PlanResult(
                    robot_id=r.robot_id,
                    path=(r.pos,),
                    next_cell=r.pos,
                    reason=stationary_reasons[r.robot_id],
                    expansions=0,
                    replanned=False,
                    effective_priority=eff_p,
                )
                continue

            assert r.goal is not None
            dist_grid = self.distance_cache.get_distance_grid(grid_map, r.goal, blocked_cells)
            if int(dist_grid[r.pos[0], r.pos[1]]) < 0:
                for dt in range(eff_horizon + 1):
                    table.reserve_vertex(current_tick + dt, r.pos, r.robot_id)
                results[r.robot_id] = PlanResult(
                    robot_id=r.robot_id,
                    path=(r.pos,),
                    next_cell=r.pos,
                    reason="no_route",
                    expansions=0,
                    replanned=False,
                    effective_priority=eff_p,
                )
                continue

            # Check whether cached path can be shifted forward and reused
            cached = r.cached_path
            if cached and cached[0] != r.pos and len(cached) > 1 and cached[1] == r.pos:
                cached = cached[1:]
            need_replan = (
                r.replan_requested
                or not cached
                or cached[0] != r.pos
                or len(cached) < 2
                or (current_tick - r.last_plan_tick) >= self.replan_period_ticks
                or not table.path_is_valid(
                    robot_id=r.robot_id,
                    start_tick=current_tick,
                    path=cached,
                    grid_map=grid_map,
                    blocked_cells=blocked_cells,
                    allowed_zones=r.allowed_zones,
                )
            )

            if not need_replan:
                table.reserve_path(current_tick, cached, r.robot_id)
                results[r.robot_id] = PlanResult(
                    robot_id=r.robot_id,
                    path=tuple(cached),
                    next_cell=cached[1],
                    reason="cached",
                    expansions=0,
                    replanned=False,
                    effective_priority=eff_p,
                )
                continue

            path, reason, expansions = self._astar_single(
                robot=r,
                grid_map=grid_map,
                blocked_cells=blocked_cells,
                table=table,
                current_tick=current_tick,
                horizon=eff_horizon,
                dist_grid=dist_grid,
            )
            if len(path) >= 2:
                table.reserve_path(current_tick, path, r.robot_id)
                nxt = path[1]
            else:
                for dt in range(eff_horizon + 1):
                    table.reserve_vertex(current_tick + dt, r.pos, r.robot_id)
                nxt = r.pos
            results[r.robot_id] = PlanResult(
                robot_id=r.robot_id,
                path=path,
                next_cell=nxt,
                reason=reason,
                expansions=expansions,
                replanned=True,
                effective_priority=eff_p,
            )

        return results


class ConventionalFleetRecovery:
    """P1 baseline combining blocked-tick threshold and wait-for graph cycle detection (`k=4`)."""

    def __init__(
        self,
        *,
        stall_ticks_threshold: int = 4,
        cycle_k: int = 4,
        recovery_cooldown_ticks: int = 4,
        alert_ttl_ticks: int = 3,
    ) -> None:
        self.stall_ticks_threshold = max(1, int(stall_ticks_threshold))
        self.cycle_k = max(2, int(cycle_k))
        self.recovery_cooldown_ticks = max(1, int(recovery_cooldown_ticks))
        self.alert_ttl_ticks = max(1, int(alert_ttl_ticks))
        self._last_alert_tick: dict[str, int] = {}

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "ConventionalFleetRecovery":
        pcfg = dict(config.get("planner") or {})
        icfg = dict(config.get("intervention") or {})
        return cls(
            stall_ticks_threshold=int(pcfg.get("p1_stall_ticks_threshold", 4)),
            cycle_k=int(pcfg.get("p1_cycle_k", 4)),
            recovery_cooldown_ticks=int(pcfg.get("p1_recovery_cooldown_ticks", 4)),
            alert_ttl_ticks=int(icfg.get("alert_ttl_ticks", 3)),
        )

    def _find_cycles(self, wait_for: Mapping[str, str]) -> set[str]:
        in_cycle: set[str] = set()
        for start in sorted(wait_for.keys()):
            cur: str | None = start
            seen: list[str] = []
            for _ in range(self.cycle_k + 1):
                if cur is None:
                    break
                if cur in seen:
                    idx = seen.index(cur)
                    cycle = seen[idx:]
                    if 2 <= len(cycle) <= self.cycle_k:
                        in_cycle.update(cycle)
                    break
                seen.append(cur)
                cur = wait_for.get(cur)
        return in_cycle

    def recommend(
        self,
        *,
        current_tick: int,
        robot_states: Sequence[Mapping[str, Any]],
    ) -> list[PolicyRecommendation]:
        """Return `PolicyRecommendation` items for robots meeting cycle or stall thresholds."""
        pos_to_robot = {tuple(st["pos"]): str(st["robot_id"]) for st in robot_states}
        wait_for: dict[str, str] = {}
        state_by_id = {str(st["robot_id"]): st for st in robot_states}

        for st in robot_states:
            rid = str(st["robot_id"])
            phase = str(st.get("order_phase", "idle"))
            if phase not in ("to_pickup", "to_drop"):
                continue
            intended = st.get("intended_next")
            if intended is not None:
                nxt = tuple(intended)
                holder = pos_to_robot.get(nxt)
                if holder is not None and holder != rid:
                    wait_for[rid] = holder

        cycle_members = self._find_cycles(wait_for)
        recs: list[PolicyRecommendation] = []

        for st in sorted(robot_states, key=lambda x: str(x["robot_id"])):
            rid = str(st["robot_id"])
            phase = str(st.get("order_phase", "idle"))
            if phase not in ("to_pickup", "to_drop"):
                continue
            # Do not intervene on legitimate productive queue waiting when front robot is servicing/moving
            legit = bool(st.get("legitimate_wait", False))
            ticks_no_prog = int(st.get("ticks_since_progress", 0))
            block_reason = st.get("block_reason")
            zone_id = str(st.get("zone_id", "unknown"))

            in_cyc = rid in cycle_members
            stalled = (ticks_no_prog >= self.stall_ticks_threshold) and not legit

            if not in_cyc and not stalled:
                continue
            if current_tick - self._last_alert_tick.get(rid, -999) < self.recovery_cooldown_ticks:
                continue

            self._last_alert_tick[rid] = current_tick
            if in_cyc:
                # Prefer priority bump on highest-wait or lowest-id member in cycle, defer others
                hint = "PRIORITY_BUMP"
                score = 0.90
                reason = "p1_wait_for_cycle"
            elif block_reason in ("blocked_cell", "budget_exhausted"):
                hint = "REQUEST_REPLAN"
                score = 0.80
                reason = f"p1_stall_{block_reason}"
            else:
                hint = "REQUEST_REPLAN" if ticks_no_prog >= self.stall_ticks_threshold + 2 else "PRIORITY_BUMP"
                score = min(0.95, 0.55 + 0.05 * ticks_no_prog)
                reason = "p1_stall_threshold"

            recs.append(
                PolicyRecommendation(
                    decision="REVIEW_STALL",
                    target_id=rid,
                    score=float(score),
                    evidence={
                        "reason": reason,
                        "in_cycle": in_cyc,
                        "ticks_since_progress": ticks_no_prog,
                        "block_reason": block_reason,
                    },
                    issued_tick=current_tick,
                    expires_tick=current_tick + self.alert_ttl_ticks,
                    policy_name="p1_conventional_recovery",
                    zone_id=zone_id,
                    action_hint=hint,
                )
            )

        return recs


def calibrate_p1_params(
    calibration_results: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    """Select best `(stall_ticks_threshold, cycle_k)` on calibration worlds by throughput & blocked ticks."""
    if not calibration_results:
        return {"p1_stall_ticks_threshold": 4, "p1_cycle_k": 4, "p1_recovery_cooldown_ticks": 4}
    best = max(
        calibration_results,
        key=lambda r: (float(r.get("throughput_per_hr", 0.0)), -float(r.get("blocked_ticks_total", 0.0))),
    )
    return {
        "p1_stall_ticks_threshold": int(best.get("p1_stall_ticks_threshold", 4)),
        "p1_cycle_k": int(best.get("p1_cycle_k", 4)),
        "p1_recovery_cooldown_ticks": int(best.get("p1_recovery_cooldown_ticks", 4)),
    }
