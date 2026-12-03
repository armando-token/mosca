"""Full-state OperationalOracle (strictly isolated from policy inputs)."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from mosca.warehouse.scenario import Coord

ORACLE_VERSION = "warehouse_oracle_v1"

ORACLE_LABELS: frozenset[str] = frozenset(
    {
        "legitimate_wait",
        "transient_stall",
        "persistent_deadlock",
        "oscillation",
        "starvation",
        "unresolvable_exogenous",
    }
)


@dataclass
class OracleIncident:
    incident_id: str
    label: str
    robot_ids: tuple[str, ...]
    zone_id: str
    start_tick: int
    confirmed_tick: int
    recovered_tick: int | None = None
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "incident_id": self.incident_id,
            "label": self.label,
            "robot_ids": list(self.robot_ids),
            "zone_id": self.zone_id,
            "start_tick": int(self.start_tick),
            "confirmed_tick": int(self.confirmed_tick),
            "recovered_tick": int(self.recovered_tick) if self.recovered_tick is not None else None,
            "reason": self.reason,
            "details": dict(self.details),
        }


@dataclass
class _CycleTracker:
    members: tuple[str, ...]
    zone_id: str
    start_tick: int
    streak: int = 1
    confirmed: bool = False
    incident_id: str | None = None


@dataclass
class _RobotOracleState:
    pos_history: deque[Coord] = field(default_factory=lambda: deque(maxlen=8))
    dist_history: deque[int | None] = field(default_factory=lambda: deque(maxlen=8))
    goal_history: deque[str | None] = field(default_factory=lambda: deque(maxlen=8))
    no_progress_streak: int = 0
    stall_start_tick: int | None = None
    last_progress_tick: int = 0
    active_incident_id: str | None = None
    active_label: str | None = None


class OperationalOracle:
    """Computes full-state ground-truth operational incidents from simulator ground truth."""

    def __init__(
        self,
        *,
        cycle_k: int = 4,
        oscillation_min_recurrences: int = 2,
        queue_advance_grace_ticks: int = 4,
        alert_deadline_ticks: int = 6,
        recovery_window_ticks: int = 8,
    ) -> None:
        self.cycle_k = max(2, int(cycle_k))
        self.oscillation_min_recurrences = max(2, int(oscillation_min_recurrences))
        self.queue_advance_grace_ticks = max(1, int(queue_advance_grace_ticks))
        self.alert_deadline_ticks = max(1, int(alert_deadline_ticks))
        self.recovery_window_ticks = max(1, int(recovery_window_ticks))

        self.version = ORACLE_VERSION
        self._robot_state: dict[str, _RobotOracleState] = defaultdict(_RobotOracleState)
        self._active_cycles: dict[tuple[str, ...], _CycleTracker] = {}
        self._incidents: dict[str, OracleIncident] = {}
        self._incident_seq = 0
        self.tick_records: list[dict[str, Any]] = []

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "OperationalOracle":
        ocfg = dict(config.get("oracle") or {})
        return cls(
            cycle_k=int(ocfg.get("cycle_k", 4)),
            oscillation_min_recurrences=int(ocfg.get("oscillation_min_recurrences", 2)),
            queue_advance_grace_ticks=int(ocfg.get("queue_advance_grace_ticks", 4)),
            alert_deadline_ticks=int(ocfg.get("alert_deadline_ticks", 6)),
            recovery_window_ticks=int(ocfg.get("recovery_window_ticks", 8)),
        )

    def rules_dict(self) -> dict[str, Any]:
        return {
            "oracle_version": self.version,
            "cycle_k": self.cycle_k,
            "oscillation_min_recurrences": self.oscillation_min_recurrences,
            "queue_advance_grace_ticks": self.queue_advance_grace_ticks,
            "alert_deadline_ticks": self.alert_deadline_ticks,
            "recovery_window_ticks": self.recovery_window_ticks,
        }

    def _new_incident(
        self,
        *,
        label: str,
        robot_ids: tuple[str, ...],
        zone_id: str,
        start_tick: int,
        confirmed_tick: int,
        reason: str,
        details: dict[str, Any] | None = None,
    ) -> OracleIncident:
        self._incident_seq += 1
        iid = f"inc_{self._incident_seq:04d}"
        inc = OracleIncident(
            incident_id=iid,
            label=label,
            robot_ids=robot_ids,
            zone_id=zone_id,
            start_tick=int(start_tick),
            confirmed_tick=int(confirmed_tick),
            recovered_tick=None,
            reason=reason,
            details=dict(details or {}),
        )
        self._incidents[iid] = inc
        return inc

    def _find_wait_for_cycles(
        self,
        wait_for: Mapping[str, str],
        zones: Mapping[str, str],
    ) -> list[tuple[str, ...]]:
        """Find directed cycles of length 2..cycle_k in wait-for graph (within same zone)."""
        found: set[tuple[str, ...]] = set()
        for start in sorted(wait_for.keys()):
            cur: str | None = start
            path: list[str] = []
            for _ in range(self.cycle_k + 1):
                if cur is None:
                    break
                if cur in path:
                    idx = path.index(cur)
                    cyc = path[idx:]
                    if 2 <= len(cyc) <= self.cycle_k:
                        cyc_zones = {zones.get(r, "") for r in cyc}
                        # Enforce same-zone cycle check (or shared crossing zone)
                        if len(cyc_zones) <= 2:
                            found.add(tuple(sorted(cyc)))
                    break
                path.append(cur)
                cur = wait_for.get(cur)
        return sorted(found)

    def _detect_oscillation(self, rst: _RobotOracleState) -> bool:
        """Detect >= oscillation_min_recurrences of A->B->A->B with active goal and zero net progress."""
        if len(rst.pos_history) < 2 * self.oscillation_min_recurrences:
            return False
        goals = list(rst.goal_history)
        if goals[-1] is None:
            return False
        # Require same active goal across the window
        window_n = 2 * self.oscillation_min_recurrences
        if len(set(goals[-window_n:])) != 1:
            return False
        pts = list(rst.pos_history)[-window_n:]
        # Check strict 2-cell alternation A, B, A, B with A != B
        a, b = pts[0], pts[1]
        if a != b and all(pts[i] == (a if i % 2 == 0 else b) for i in range(window_n)):
            dists = [d for d in list(rst.dist_history)[-window_n:] if d is not None]
            if len(dists) >= 2 and dists[-1] >= dists[0]:
                return True
        return False

    def observe_tick(
        self,
        *,
        tick: int,
        robot_truths: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Update oracle state with full simulator ground truth for `tick`."""
        pos_to_robot = {tuple(r["pos"]): str(r["robot_id"]) for r in robot_truths}
        zones = {str(r["robot_id"]): str(r.get("zone_id", "unknown")) for r in robot_truths}
        truth_by_id = {str(r["robot_id"]): r for r in robot_truths}

        # 1. Update per-robot progress streaks and detect oscillation / unresolvable / starvation
        progressed_this_tick: set[str] = set()
        for r in sorted(robot_truths, key=lambda x: str(x["robot_id"])):
            rid = str(r["robot_id"])
            rst = self._robot_state[rid]
            pos = tuple(r["pos"])
            dist = r.get("bfs_dist")
            goal = r.get("active_goal")
            phase = str(r.get("phase", "idle"))
            moved = bool(r.get("moved", False))
            serviced = bool(r.get("serviced", False))
            completed_milestone = bool(r.get("completed_milestone", False))
            exogenous_stall = bool(r.get("exogenous_stall", False))
            no_route = bool(r.get("no_route", False))

            prev_dist = rst.dist_history[-1] if rst.dist_history else None
            prev_goal = rst.goal_history[-1] if rst.goal_history else None
            rst.pos_history.append(pos)
            rst.dist_history.append(dist)
            rst.goal_history.append(goal)

            made_progress = (
                completed_milestone
                or serviced
                or (
                    moved
                    and goal is not None
                    and goal == prev_goal
                    and dist is not None
                    and prev_dist is not None
                    and dist < prev_dist
                )
            )
            if made_progress or phase == "idle":
                if made_progress:
                    progressed_this_tick.add(rid)
                    rst.last_progress_tick = tick
                # Close transient/active non-cycle incident on real progress
                if made_progress and rst.active_incident_id is not None:
                    inc = self._incidents.get(rst.active_incident_id)
                    if inc is not None and inc.recovered_tick is None:
                        inc.recovered_tick = tick
                    rst.active_incident_id = None
                    rst.active_label = None
                elif rst.no_progress_streak >= 2 and rst.no_progress_streak < self.cycle_k and rst.stall_start_tick is not None and made_progress:
                    inc = self._new_incident(
                        label="transient_stall",
                        robot_ids=(rid,),
                        zone_id=zones[rid],
                        start_tick=rst.stall_start_tick,
                        confirmed_tick=tick,
                        reason="self_recovered_transient_stall",
                    )
                    inc.recovered_tick = tick
                rst.no_progress_streak = 0
                rst.stall_start_tick = None
            else:
                if rst.no_progress_streak == 0:
                    rst.stall_start_tick = tick
                rst.no_progress_streak += 1

            # Check unresolvable exogenous
            if (no_route or exogenous_stall) and phase in ("to_pickup", "to_drop"):
                if rst.active_label != "unresolvable_exogenous":
                    inc = self._new_incident(
                        label="unresolvable_exogenous",
                        robot_ids=(rid,),
                        zone_id=zones[rid],
                        start_tick=tick,
                        confirmed_tick=tick,
                        reason="no_route" if no_route else "exogenous_robot_stall",
                    )
                    rst.active_incident_id = inc.incident_id
                    rst.active_label = "unresolvable_exogenous"
            elif self._detect_oscillation(rst):
                if rst.active_label != "oscillation":
                    start_t = max(0, tick - (2 * self.oscillation_min_recurrences - 1))
                    inc = self._new_incident(
                        label="oscillation",
                        robot_ids=(rid,),
                        zone_id=zones[rid],
                        start_tick=start_t,
                        confirmed_tick=tick,
                        reason="two_cell_oscillation_zero_net_progress",
                    )
                    rst.active_incident_id = inc.incident_id
                    rst.active_label = "oscillation"

        # 2. Build wait-for arcs A -> B (excluding active service and advancing queue chains)
        raw_wait_for: dict[str, str] = {}
        for r in robot_truths:
            rid = str(r["robot_id"])
            phase = str(r.get("phase", "idle"))
            if phase not in ("to_pickup", "to_drop"):
                continue
            if r.get("no_route") or r.get("exogenous_stall"):
                continue
            nxt = r.get("intended_next")
            if nxt is None:
                continue
            holder = pos_to_robot.get(tuple(nxt))
            if holder is not None and holder != rid:
                raw_wait_for[rid] = holder

        # Filter out productive queue waits where chain head is servicing or progressed within grace window
        wait_for: dict[str, str] = {}
        legitimate_waits: list[str] = []
        for rid, holder in raw_wait_for.items():
            # Walk chain up to cycle_k steps to check if head is servicing/advancing
            cur = holder
            visited = {rid}
            is_cycle = False
            chain_head = holder
            for _ in range(self.cycle_k + 2):
                if cur in visited:
                    is_cycle = True
                    break
                visited.add(cur)
                nxt_h = raw_wait_for.get(cur)
                if nxt_h is None:
                    chain_head = cur
                    break
                cur = nxt_h

            head_truth = truth_by_id.get(chain_head, {})
            head_phase = str(head_truth.get("phase", "idle"))
            head_rst = self._robot_state[chain_head]
            queue_advancing = (
                not is_cycle
                and (
                    head_phase in ("picking", "dropping")
                    or (tick - head_rst.last_progress_tick) <= self.queue_advance_grace_ticks
                )
            )
            if queue_advancing:
                legitimate_waits.append(rid)
            else:
                wait_for[rid] = holder

        # Also active service counts as legitimate wait
        for r in robot_truths:
            rid = str(r["robot_id"])
            if str(r.get("phase", "")) in ("picking", "dropping") and rid not in legitimate_waits:
                legitimate_waits.append(rid)

        # 3. Track wait-for cycles for persistent_deadlock (K consecutive ticks without member progress)
        cycles_now = self._find_wait_for_cycles(wait_for, zones)
        cycles_set = set(cycles_now)

        # Close/prune cycles no longer active or whose member progressed
        for cyc_key in list(self._active_cycles.keys()):
            trk = self._active_cycles[cyc_key]
            if cyc_key not in cycles_set or any(m in progressed_this_tick for m in cyc_key):
                if trk.confirmed and trk.incident_id is not None:
                    inc = self._incidents.get(trk.incident_id)
                    if inc is not None and inc.recovered_tick is None:
                        inc.recovered_tick = tick
                del self._active_cycles[cyc_key]

        for cyc_key in cycles_now:
            if any(m in progressed_this_tick for m in cyc_key):
                continue
            trk = self._active_cycles.get(cyc_key)
            if trk is None:
                z_main = zones.get(cyc_key[0], "unknown")
                trk = _CycleTracker(members=cyc_key, zone_id=z_main, start_tick=tick, streak=1)
                self._active_cycles[cyc_key] = trk
            else:
                trk.streak += 1
            if not trk.confirmed and trk.streak >= self.cycle_k:
                trk.confirmed = True
                inc = self._new_incident(
                    label="persistent_deadlock",
                    robot_ids=cyc_key,
                    zone_id=trk.zone_id,
                    start_tick=trk.start_tick,
                    confirmed_tick=tick,
                    reason=f"wait_for_cycle_k{len(cyc_key)}_for_{trk.streak}_ticks",
                    details={"cycle_len": len(cyc_key), "streak": trk.streak},
                )
                trk.incident_id = inc.incident_id

        # 4. Starvation check (non-cycle, non-legitimate, non-exogenous stall >= 2*grace)
        starve_thresh = max(8, 2 * self.queue_advance_grace_ticks)
        cycle_members_all = {m for c in cycles_now for m in c}
        for r in robot_truths:
            rid = str(r["robot_id"])
            rst = self._robot_state[rid]
            phase = str(r.get("phase", "idle"))
            if (
                phase in ("to_pickup", "to_drop")
                and rid not in cycle_members_all
                and rid not in legitimate_waits
                and rst.no_progress_streak >= starve_thresh
                and rst.active_label is None
            ):
                inc = self._new_incident(
                    label="starvation",
                    robot_ids=(rid,),
                    zone_id=zones[rid],
                    start_tick=rst.stall_start_tick if rst.stall_start_tick is not None else max(0, tick - starve_thresh + 1),
                    confirmed_tick=tick,
                    reason="no_progress_starvation_threshold",
                    details={"streak": rst.no_progress_streak},
                )
                rst.active_incident_id = inc.incident_id
                rst.active_label = "starvation"

        rec = {
            "tick": int(tick),
            "wait_for_arcs": [[a, b] for a, b in sorted(wait_for.items())],
            "active_cycles": [list(c) for c in cycles_now],
            "legitimate_wait_robots": sorted(legitimate_waits),
            "confirmed_deadlocks": sum(1 for trk in self._active_cycles.values() if trk.confirmed),
        }
        self.tick_records.append(rec)
        return rec

    @property
    def incidents(self) -> list[OracleIncident]:
        return list(self._incidents.values())

    def incidents_by_label(self) -> dict[str, int]:
        counts: dict[str, int] = {lbl: 0 for lbl in sorted(ORACLE_LABELS)}
        for inc in self._incidents.values():
            counts[inc.label] = counts.get(inc.label, 0) + 1
        return counts
