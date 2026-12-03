"""PolicyRecommendation schema and deterministic InterventionController with shadow & 3-state logging."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

INTERVENTION_ACTIONS: frozenset[str] = frozenset({"DEFER", "PRIORITY_BUMP", "REQUEST_REPLAN", "NONE"})
INTERVENTION_LOG_STATES: frozenset[str] = frozenset(
    {
        "detected",
        "intervention_authorized",
        "rejected",
        "expired",
        "recovered",
        "unrecovered_replan",
    }
)


@dataclass(frozen=True)
class PolicyRecommendation:
    """Unified recommendation produced by MBPolicy or baseline detectors."""

    decision: str  # "CONTINUE" | "REVIEW_STALL"
    target_id: str
    score: float
    evidence: dict[str, Any]
    issued_tick: int
    expires_tick: int
    policy_name: str = ""
    zone_id: str = ""
    action_hint: str | None = None  # optional "DEFER" | "PRIORITY_BUMP" | "REQUEST_REPLAN"

    def __post_init__(self) -> None:
        if self.decision not in ("CONTINUE", "REVIEW_STALL"):
            raise ValueError(f"Invalid PolicyRecommendation decision: {self.decision!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "target_id": self.target_id,
            "score": float(self.score),
            "evidence": dict(self.evidence),
            "issued_tick": int(self.issued_tick),
            "expires_tick": int(self.expires_tick),
            "policy_name": self.policy_name,
            "zone_id": self.zone_id,
            "action_hint": self.action_hint,
        }


@dataclass(frozen=True)
class InterventionDirective:
    """Authorized (or rejected/no-op) actuation command delivered to planner/engine."""

    authorized: bool
    action: str  # "DEFER" | "PRIORITY_BUMP" | "REQUEST_REPLAN" | "NONE"
    target_id: str
    zone_id: str
    defer_hold_ticks: int = 0
    priority_bump_delta: float = 0.0
    priority_bump_ttl_ticks: int = 0
    reason: str = ""


@dataclass
class _OpenIntervention:
    target_id: str
    zone_id: str
    action: str
    issued_tick: int
    authorized_tick: int
    deadline_tick: int
    score: float
    policy: str


class InterventionController:
    """Maps valid non-expired `REVIEW_STALL` recommendations to bounded actuation with cooldowns and 3-state logging."""

    def __init__(
        self,
        *,
        world_id: str = "",
        arm: str = "",
        policy_name: str = "",
        cooldown_ticks: int = 4,
        zone_cooldown_ticks: int = 3,
        alert_ttl_ticks: int = 3,
        max_concurrent_priority_bumps_per_zone: int = 1,
        max_replans_per_window: int = 3,
        replan_window_ticks: int = 12,
        defer_hold_ticks: int = 2,
        priority_bump_delta: float = 10.0,
        priority_bump_ttl_ticks: int = 6,
        recovery_window_ticks: int = 8,
        shadow: bool = False,
        enabled: bool = True,
    ) -> None:
        self.world_id = str(world_id)
        self.arm = str(arm)
        self.policy_name = str(policy_name)
        self.cooldown_ticks = int(cooldown_ticks)
        self.zone_cooldown_ticks = int(zone_cooldown_ticks)
        self.alert_ttl_ticks = int(alert_ttl_ticks)
        self.max_concurrent_priority_bumps_per_zone = int(max_concurrent_priority_bumps_per_zone)
        self.max_replans_per_window = int(max_replans_per_window)
        self.replan_window_ticks = int(replan_window_ticks)
        self.defer_hold_ticks = int(defer_hold_ticks)
        self.priority_bump_delta = float(priority_bump_delta)
        self.priority_bump_ttl_ticks = int(priority_bump_ttl_ticks)
        self.recovery_window_ticks = int(recovery_window_ticks)
        self.shadow = bool(shadow)
        self.enabled = bool(enabled)

        self._robot_cooldown_until: dict[str, int] = {}
        self._zone_cooldown_until: dict[str, int] = {}
        # Active priority bumps: zone_id -> list[(robot_id, expires_tick)]
        self._active_bumps: dict[str, list[tuple[str, int]]] = defaultdict(list)
        self._last_bumped_robot_in_zone: dict[str, tuple[str, int]] = {}
        # Replan timestamps per robot
        self._replan_history: dict[str, deque[int]] = defaultdict(deque)
        # Open authorized interventions awaiting recovery outcome
        self._open_interventions: dict[str, _OpenIntervention] = {}
        self.logs: list[dict[str, Any]] = []

        # Summary counters
        self.detected_count = 0
        self.authorized_count = 0
        self.rejected_count = 0
        self.expired_count = 0
        self.recovered_count = 0
        self.unrecovered_replan_count = 0
        self.replan_count = 0

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        world_id: str = "",
        arm: str = "",
        policy_name: str = "",
        shadow: bool = False,
        enabled: bool = True,
    ) -> "InterventionController":
        icfg = dict(config.get("intervention") or {})
        ocfg = dict(config.get("oracle") or {})
        return cls(
            world_id=world_id,
            arm=arm,
            policy_name=policy_name,
            cooldown_ticks=int(icfg.get("cooldown_ticks", 4)),
            zone_cooldown_ticks=int(icfg.get("zone_cooldown_ticks", 3)),
            alert_ttl_ticks=int(icfg.get("alert_ttl_ticks", 3)),
            max_concurrent_priority_bumps_per_zone=int(icfg.get("max_concurrent_priority_bumps_per_zone", 1)),
            max_replans_per_window=int(icfg.get("max_replans_per_window", 3)),
            replan_window_ticks=int(icfg.get("replan_window_ticks", 12)),
            defer_hold_ticks=int(icfg.get("defer_hold_ticks", 2)),
            priority_bump_delta=float(icfg.get("priority_bump_delta", 10.0)),
            priority_bump_ttl_ticks=int(icfg.get("priority_bump_ttl_ticks", 6)),
            recovery_window_ticks=int(ocfg.get("recovery_window_ticks", 8)),
            shadow=shadow,
            enabled=enabled,
        )

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def _emit_log(
        self,
        *,
        tick: int,
        target_id: str,
        zone_id: str,
        state: str,
        action: str,
        score: float,
        reason: str,
        recovered_tick: int | None = None,
        policy: str | None = None,
    ) -> None:
        if state not in INTERVENTION_LOG_STATES:
            raise ValueError(f"Invalid intervention state: {state!r}")
        self.logs.append(
            {
                "world_id": self.world_id,
                "arm": self.arm,
                "policy": policy or self.policy_name,
                "tick": int(tick),
                "target_id": target_id,
                "zone_id": zone_id,
                "state": state,
                "action": action,
                "score": float(score),
                "reason": reason,
                "recovered_tick": recovered_tick,
            }
        )

    def _prune_state(self, current_tick: int) -> None:
        for zid in list(self._active_bumps.keys()):
            kept = [(rid, exp) for rid, exp in self._active_bumps[zid] if current_tick < exp]
            if kept:
                self._active_bumps[zid] = kept
            else:
                del self._active_bumps[zid]
        cutoff = current_tick - self.replan_window_ticks
        for rid, dq in self._replan_history.items():
            while dq and dq[0] <= cutoff:
                dq.popleft()

    def _choose_action(
        self,
        rec: PolicyRecommendation,
        target_id: str,
        zone_id: str,
        robot_ctx: Mapping[str, Any],
        current_tick: int,
    ) -> tuple[str | None, str]:
        """Deterministically choose an action and validate constraints."""
        block_reason = str(robot_ctx.get("block_reason") or rec.evidence.get("block_reason") or "")
        recent_osc = bool(robot_ctx.get("recent_oscillation") or rec.evidence.get("recent_oscillation", False))
        ticks_no_prog = int(robot_ctx.get("ticks_since_progress", rec.evidence.get("ticks_since_progress", 0)))

        if rec.action_hint in ("DEFER", "PRIORITY_BUMP", "REQUEST_REPLAN"):
            desired = rec.action_hint
        else:
            if recent_osc or block_reason in ("blocked_cell", "budget_exhausted"):
                desired = "REQUEST_REPLAN"
            elif block_reason in ("occupied", "vertex_conflict", "follow_released_forbidden"):
                # Priority bump if zone bump slot is free; otherwise defer or replan
                active_zone_bumps = self._active_bumps.get(zone_id, [])
                if len(active_zone_bumps) < self.max_concurrent_priority_bumps_per_zone:
                    desired = "PRIORITY_BUMP"
                elif ticks_no_prog >= 6 and len(self._replan_history[target_id]) < self.max_replans_per_window:
                    desired = "REQUEST_REPLAN"
                else:
                    desired = "DEFER"
            else:
                desired = "DEFER" if ticks_no_prog < 6 else "REQUEST_REPLAN"

        if desired == "PRIORITY_BUMP":
            active_zone_bumps = self._active_bumps.get(zone_id, [])
            if len(active_zone_bumps) >= self.max_concurrent_priority_bumps_per_zone:
                return None, "zone_priority_bump_locked"
            # Prevent indefinite ping-pong between two robots in the same zone
            last_entry = self._last_bumped_robot_in_zone.get(zone_id)
            if last_entry is not None:
                last_rid, last_exp = last_entry
                if last_rid != target_id and current_tick < last_exp + self.zone_cooldown_ticks:
                    return None, "simultaneous_bump_pingpong_prevented"
        elif desired == "REQUEST_REPLAN":
            if len(self._replan_history[target_id]) >= self.max_replans_per_window:
                return None, "replan_limit_exceeded"

        return desired, "ok"

    def process(
        self,
        recommendations: Sequence[PolicyRecommendation],
        *,
        current_tick: int,
        robot_contexts: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> list[InterventionDirective]:
        """Process recommendations deterministically (sorted by score desc, target_id asc)."""
        self._prune_state(current_tick)
        ctxs = robot_contexts or {}
        directives: list[InterventionDirective] = []

        ordered = sorted(
            (r for r in recommendations if r.decision == "REVIEW_STALL"),
            key=lambda r: (-float(r.score), r.target_id),
        )

        for rec in ordered:
            target_id = rec.target_id
            zone_id = rec.zone_id or str((ctxs.get(target_id) or {}).get("zone_id") or "unknown")
            pol_name = rec.policy_name or self.policy_name

            # Resolve zone-level target to highest-wait eligible robot in that zone
            if target_id.startswith("zone:"):
                z_name = target_id.split(":", 1)[1]
                zone_id = z_name
                z_robots = [
                    (rid, c)
                    for rid, c in ctxs.items()
                    if str(c.get("zone_id")) == z_name and str(c.get("order_phase", "idle")) in ("to_pickup", "to_drop")
                ]
                if not z_robots:
                    self.detected_count += 1
                    self._emit_log(
                        tick=current_tick,
                        target_id=target_id,
                        zone_id=zone_id,
                        state="detected",
                        action="NONE",
                        score=rec.score,
                        reason="zone_review_stall",
                        policy=pol_name,
                    )
                    self.rejected_count += 1
                    self._emit_log(
                        tick=current_tick,
                        target_id=target_id,
                        zone_id=zone_id,
                        state="rejected",
                        action="NONE",
                        score=rec.score,
                        reason="no_eligible_robot_in_zone",
                        policy=pol_name,
                    )
                    continue
                z_robots.sort(key=lambda item: (-int(item[1].get("ticks_since_progress", 0)), item[0]))
                target_id = z_robots[0][0]

            r_ctx = ctxs.get(target_id, {})
            if not zone_id or zone_id == "unknown":
                zone_id = str(r_ctx.get("zone_id") or "unknown")

            self.detected_count += 1
            self._emit_log(
                tick=current_tick,
                target_id=target_id,
                zone_id=zone_id,
                state="detected",
                action=rec.action_hint or "PENDING",
                score=rec.score,
                reason=str(rec.evidence.get("reason", "stall_detected")),
                policy=pol_name,
            )

            # 1. Expiry check
            if current_tick > rec.expires_tick:
                self.expired_count += 1
                self._emit_log(
                    tick=current_tick,
                    target_id=target_id,
                    zone_id=zone_id,
                    state="expired",
                    action="NONE",
                    score=rec.score,
                    reason="alert_ttl_expired",
                    policy=pol_name,
                )
                continue

            # 2. Supervisor enabled check
            if not self.enabled:
                self.rejected_count += 1
                self._emit_log(
                    tick=current_tick,
                    target_id=target_id,
                    zone_id=zone_id,
                    state="rejected",
                    action="NONE",
                    score=rec.score,
                    reason="supervisor_disabled",
                    policy=pol_name,
                )
                continue

            # 3. Active service / defer protection (never interrupt active pickup/drop service)
            phase = str(r_ctx.get("order_phase", ""))
            if phase in ("picking", "dropping"):
                self.rejected_count += 1
                self._emit_log(
                    tick=current_tick,
                    target_id=target_id,
                    zone_id=zone_id,
                    state="rejected",
                    action="NONE",
                    score=rec.score,
                    reason="active_station_service",
                    policy=pol_name,
                )
                continue

            # 4. Per-robot & per-zone cooldown checks
            if current_tick < self._robot_cooldown_until.get(target_id, -1):
                self.rejected_count += 1
                self._emit_log(
                    tick=current_tick,
                    target_id=target_id,
                    zone_id=zone_id,
                    state="rejected",
                    action="NONE",
                    score=rec.score,
                    reason="robot_cooldown_active",
                    policy=pol_name,
                )
                continue

            if current_tick < self._zone_cooldown_until.get(zone_id, -1):
                self.rejected_count += 1
                self._emit_log(
                    tick=current_tick,
                    target_id=target_id,
                    zone_id=zone_id,
                    state="rejected",
                    action="NONE",
                    score=rec.score,
                    reason="zone_cooldown_active",
                    policy=pol_name,
                )
                continue

            # 5. Choose action and check zone bump lock / replan window budget
            chosen_action, choose_reason = self._choose_action(rec, target_id, zone_id, r_ctx, current_tick)
            if chosen_action is None:
                self.rejected_count += 1
                self._emit_log(
                    tick=current_tick,
                    target_id=target_id,
                    zone_id=zone_id,
                    state="rejected",
                    action=rec.action_hint or "NONE",
                    score=rec.score,
                    reason=choose_reason,
                    policy=pol_name,
                )
                continue

            # 6. Shadow mode: log detection & hypothetical action without actuating
            if self.shadow:
                self.rejected_count += 1
                self._emit_log(
                    tick=current_tick,
                    target_id=target_id,
                    zone_id=zone_id,
                    state="rejected",
                    action=chosen_action,
                    score=rec.score,
                    reason="shadow_mode_no_actuation",
                    policy=pol_name,
                )
                continue

            # 7. Authorize intervention & update budgets/cooldowns
            self.authorized_count += 1
            self._robot_cooldown_until[target_id] = current_tick + self.cooldown_ticks
            self._zone_cooldown_until[zone_id] = current_tick + self.zone_cooldown_ticks

            directive = InterventionDirective(
                authorized=True,
                action=chosen_action,
                target_id=target_id,
                zone_id=zone_id,
                defer_hold_ticks=self.defer_hold_ticks if chosen_action == "DEFER" else 0,
                priority_bump_delta=self.priority_bump_delta if chosen_action == "PRIORITY_BUMP" else 0.0,
                priority_bump_ttl_ticks=self.priority_bump_ttl_ticks if chosen_action == "PRIORITY_BUMP" else 0,
                reason="authorized",
            )
            if chosen_action == "PRIORITY_BUMP":
                exp = current_tick + self.priority_bump_ttl_ticks
                self._active_bumps[zone_id].append((target_id, exp))
                self._last_bumped_robot_in_zone[zone_id] = (target_id, exp)
            elif chosen_action == "REQUEST_REPLAN":
                self._replan_history[target_id].append(current_tick)
                self.replan_count += 1

            self._open_interventions[target_id] = _OpenIntervention(
                target_id=target_id,
                zone_id=zone_id,
                action=chosen_action,
                issued_tick=rec.issued_tick,
                authorized_tick=current_tick,
                deadline_tick=current_tick + self.recovery_window_ticks,
                score=rec.score,
                policy=pol_name,
            )
            self._emit_log(
                tick=current_tick,
                target_id=target_id,
                zone_id=zone_id,
                state="intervention_authorized",
                action=chosen_action,
                score=rec.score,
                reason="authorized",
                policy=pol_name,
            )
            directives.append(directive)

        return directives

    def update_recovery_outcomes(
        self,
        *,
        current_tick: int,
        progressed_robots: set[str],
    ) -> None:
        """Close open authorized interventions as `recovered` or `unrecovered_replan` / `expired`."""
        for rid in list(self._open_interventions.keys()):
            open_iv = self._open_interventions[rid]
            if current_tick <= open_iv.authorized_tick:
                continue
            if rid in progressed_robots:
                self.recovered_count += 1
                self._emit_log(
                    tick=current_tick,
                    target_id=rid,
                    zone_id=open_iv.zone_id,
                    state="recovered",
                    action=open_iv.action,
                    score=open_iv.score,
                    reason="independent_progress_observed",
                    recovered_tick=current_tick,
                    policy=open_iv.policy,
                )
                del self._open_interventions[rid]
            elif current_tick >= open_iv.deadline_tick:
                if open_iv.action == "REQUEST_REPLAN":
                    self.unrecovered_replan_count += 1
                    self._emit_log(
                        tick=current_tick,
                        target_id=rid,
                        zone_id=open_iv.zone_id,
                        state="unrecovered_replan",
                        action=open_iv.action,
                        score=open_iv.score,
                        reason="recovery_window_expired_after_replan",
                        recovered_tick=None,
                        policy=open_iv.policy,
                    )
                else:
                    self.expired_count += 1
                    self._emit_log(
                        tick=current_tick,
                        target_id=rid,
                        zone_id=open_iv.zone_id,
                        state="expired",
                        action=open_iv.action,
                        score=open_iv.score,
                        reason="recovery_window_expired",
                        recovered_tick=None,
                        policy=open_iv.policy,
                    )
                del self._open_interventions[rid]
