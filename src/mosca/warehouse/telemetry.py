"""Warehouse causal telemetry schemas, ActionEvent adapters, and degraded comms channel."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from mosca.artifacts import ActionEvent
from mosca.seeds import rng_from_seed

WAREHOUSE_ACTION_TYPES: frozenset[str] = frozenset(
    {"MOVE", "WAIT_RESERVATION", "YIELD", "PLAN", "PICK", "DROP"}
)


def _short_causal_hash(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return "wh_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class WarehouseObservation:
    """Strictly causal per-robot observation (never contains oracle labels or world seeds)."""

    tick: int
    robot_id: str
    session_epoch: int
    active_goal: str | None
    zone_id: str
    order_phase: str  # "idle" | "to_pickup" | "picking" | "to_drop" | "dropping"
    est_distance_delta: float | None
    service_progress: float
    ticks_since_progress: int
    move_attempt: str  # "MOVE" | "WAIT" | "PICK" | "DROP" | "YIELD" | "PLAN"
    block_reason: str | None
    reservation_age: int
    local_neighbors: tuple[dict[str, Any], ...]
    legitimate_wait: bool
    schema_version: str = "warehouse_observation_v1"
    seq: int | None = None
    active_sessions: int = 1
    recent_oscillation: bool = False
    fruitless_replan: bool = False

    def __post_init__(self) -> None:
        if self.schema_version != "warehouse_observation_v1":
            raise ValueError(f"Unsupported schema_version: {self.schema_version!r}")

    @property
    def effective_seq(self) -> int:
        return int(self.seq if self.seq is not None else self.tick)

    @property
    def routing_session_id(self) -> str:
        return f"{self.robot_id}@e{self.session_epoch}"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["local_neighbors"] = [dict(x) for x in self.local_neighbors]
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "WarehouseObservation":
        return cls(
            schema_version=str(d.get("schema_version", "warehouse_observation_v1")),
            tick=int(d["tick"]),
            robot_id=str(d["robot_id"]),
            session_epoch=int(d["session_epoch"]),
            active_goal=str(d["active_goal"]) if d.get("active_goal") is not None else None,
            zone_id=str(d["zone_id"]),
            order_phase=str(d["order_phase"]),
            est_distance_delta=float(d["est_distance_delta"]) if d.get("est_distance_delta") is not None else None,
            service_progress=float(d["service_progress"]),
            ticks_since_progress=int(d["ticks_since_progress"]),
            move_attempt=str(d["move_attempt"]),
            block_reason=str(d["block_reason"]) if d.get("block_reason") is not None else None,
            reservation_age=int(d["reservation_age"]),
            local_neighbors=tuple(dict(x) for x in (d.get("local_neighbors") or ())),
            legitimate_wait=bool(d["legitimate_wait"]),
            seq=int(d["seq"]) if d.get("seq") is not None else None,
            active_sessions=int(d.get("active_sessions", 1)),
            recent_oscillation=bool(d.get("recent_oscillation", False)),
            fruitless_replan=bool(d.get("fruitless_replan", False)),
        )

    def serialized_bytes(self) -> int:
        return len(json.dumps(self.to_dict(), separators=(",", ":"), default=str).encode("utf-8"))


@dataclass(frozen=True)
class ZoneObservation:
    """Strictly causal per-zone rolling aggregate observation."""

    tick: int
    zone_id: str
    session_epoch: int
    active_robots_in_zone: int
    blocked_attempts: int
    avg_wait_ticks: float
    occupancy_changes: int
    service_completions: int
    legitimate_wait_count: int
    observable_delta: float | None
    schema_version: str = "warehouse_zone_observation_v1"
    seq: int | None = None
    active_sessions: int = 1

    @property
    def effective_seq(self) -> int:
        return int(self.seq if self.seq is not None else self.tick)

    @property
    def routing_session_id(self) -> str:
        return f"zone:{self.zone_id}@e{self.session_epoch}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ZoneObservation":
        return cls(
            schema_version=str(d.get("schema_version", "warehouse_zone_observation_v1")),
            tick=int(d["tick"]),
            zone_id=str(d["zone_id"]),
            session_epoch=int(d["session_epoch"]),
            active_robots_in_zone=int(d["active_robots_in_zone"]),
            blocked_attempts=int(d["blocked_attempts"]),
            avg_wait_ticks=float(d["avg_wait_ticks"]),
            occupancy_changes=int(d["occupancy_changes"]),
            service_completions=int(d["service_completions"]),
            legitimate_wait_count=int(d["legitimate_wait_count"]),
            observable_delta=float(d["observable_delta"]) if d.get("observable_delta") is not None else None,
            seq=int(d["seq"]) if d.get("seq") is not None else None,
            active_sessions=int(d.get("active_sessions", 1)),
        )


def _map_action_type(obs: WarehouseObservation) -> str:
    if obs.order_phase == "picking" or obs.move_attempt == "PICK":
        return "PICK"
    if obs.order_phase == "dropping" or obs.move_attempt == "DROP":
        return "DROP"
    if obs.move_attempt == "YIELD" or obs.block_reason == "defer":
        return "YIELD"
    if obs.move_attempt == "PLAN" or obs.block_reason == "budget_exhausted" or obs.fruitless_replan:
        return "PLAN"
    if obs.move_attempt == "WAIT" and obs.legitimate_wait:
        return "WAIT_RESERVATION"
    if obs.move_attempt == "WAIT" and obs.block_reason in ("reservation_wait", "service_wait"):
        return "WAIT_RESERVATION"
    return "MOVE"


def observation_to_action_event(
    obs: WarehouseObservation,
    *,
    prev_obs: WarehouseObservation | None = None,
) -> ActionEvent:
    """Convert `WarehouseObservation` to causal `ActionEvent` with epoch-scoped `session_id`."""
    act = _map_action_type(obs)

    # Strictly causal observable_delta: 2-cell oscillation or fruitless replan yields 0.0
    if obs.recent_oscillation or obs.fruitless_replan:
        delta: float | None = 0.0
    elif obs.order_phase in ("picking", "dropping") and obs.service_progress > 0.0:
        delta = float(min(1.0, max(0.10, obs.service_progress)))
    elif obs.legitimate_wait:
        # Legitimate queue / reservation wait counts as modest causal progress when queue advances
        delta = 0.05 if obs.ticks_since_progress <= 4 else 0.0
    elif obs.est_distance_delta is None:
        delta = None
    else:
        raw_d = float(obs.est_distance_delta)
        if not math.isfinite(raw_d):
            delta = None
        else:
            # Normalize step delta to [-1.0, 1.0] scale consistent with ActionEventEncoder bins
            delta = float(max(-1.0, min(1.0, raw_d * 0.25)))

    # Neighbor congestion bucket (no neighbor IDs leaked into features)
    n_neigh = len(obs.local_neighbors)
    neigh_blocked = sum(1 for n in obs.local_neighbors if n.get("blocked"))
    state_payload = {
        "zone": obs.zone_id,
        "phase": obs.order_phase,
        "goal": obs.active_goal or "none",
        "attempt": obs.move_attempt,
        "block": obs.block_reason or "none",
        "neigh": n_neigh,
        "n_blk": neigh_blocked,
        "osc": bool(obs.recent_oscillation),
    }
    state_hash = _short_causal_hash(state_payload)

    params_sig = (
        f"goal={obs.active_goal or 'none'}; "
        f"zone={obs.zone_id}; "
        f"phase={obs.order_phase}; "
        f"active_sessions={int(max(1, obs.active_sessions))}"
    )

    seq = obs.effective_seq
    ts_ns = int(obs.tick) * 1_000_000_000
    return ActionEvent(
        session_id=obs.routing_session_id,
        seq=seq,
        task_family=f"warehouse_{obs.order_phase}",
        action_type=act,
        artifact_category="warehouse_robot",
        params_signature=params_sig,
        prev_error_family=obs.block_reason or "none",
        prev_state_hash=state_hash,
        observable_delta=delta,
        timestamp_ns=ts_ns,
        deadline_ns=ts_ns + 1_000_000_000,
    )


def zone_observation_to_action_event(zobs: ZoneObservation) -> ActionEvent:
    """Convert `ZoneObservation` to causal `ActionEvent` with epoch-scoped zone `session_id`."""
    if zobs.blocked_attempts > 0 and zobs.occupancy_changes == 0 and zobs.service_completions == 0:
        act = "WAIT_RESERVATION" if zobs.legitimate_wait_count >= zobs.blocked_attempts else "MOVE"
    elif zobs.service_completions > 0:
        act = "DROP"
    else:
        act = "MOVE"

    state_hash = _short_causal_hash(
        {
            "zone": zobs.zone_id,
            "active": min(8, zobs.active_robots_in_zone),
            "blocked": min(8, zobs.blocked_attempts),
            "occ_chg": 1 if zobs.occupancy_changes > 0 else 0,
            "svc": 1 if zobs.service_completions > 0 else 0,
        }
    )
    params_sig = (
        f"zone={zobs.zone_id}; "
        f"resource=zone_{zobs.zone_id}; "
        f"active_sessions={int(max(1, zobs.active_sessions))}"
    )
    err = "zone_blocked" if (zobs.blocked_attempts > 0 and zobs.legitimate_wait_count == 0) else "none"
    ts_ns = int(zobs.tick) * 1_000_000_000
    return ActionEvent(
        session_id=zobs.routing_session_id,
        seq=zobs.effective_seq,
        task_family="warehouse_zone",
        action_type=act,
        artifact_category="warehouse_zone",
        params_signature=params_sig,
        prev_error_family=err,
        prev_state_hash=state_hash,
        observable_delta=zobs.observable_delta,
        timestamp_ns=ts_ns,
        deadline_ns=ts_ns + 1_000_000_000,
    )


class DegradedCommsChannel:
    """Deterministic simulation of packet delay, reordering, drop/loss, duplicate, and TTL expiry."""

    def __init__(
        self,
        *,
        seed: int = 20261203,
        delay_ticks: int = 0,
        reorder_prob: float = 0.0,
        drop_prob: float = 0.0,
        duplicate_prob: float = 0.0,
        ttl_ticks: int = 3,
    ) -> None:
        self._rng = rng_from_seed(seed)
        self.delay_ticks = max(0, int(delay_ticks))
        self.reorder_prob = float(reorder_prob)
        self.drop_prob = float(drop_prob)
        self.duplicate_prob = float(duplicate_prob)
        self.ttl_ticks = max(1, int(ttl_ticks))
        self.disconnected = False
        self._in_flight: list[tuple[int, WarehouseObservation]] = []
        self.dropped_count = 0
        self.reordered_count = 0
        self.duplicated_count = 0
        self.expired_count = 0

    def set_disconnected(self, disconnected: bool) -> None:
        self.disconnected = bool(disconnected)

    def send(
        self,
        observations: Sequence[WarehouseObservation],
        current_tick: int,
        *,
        degraded: bool = True,
    ) -> list[WarehouseObservation]:
        """Accept observations emitted at `current_tick` and return observations delivered at `current_tick`."""
        if not degraded:
            delivered: list[WarehouseObservation] = []
            remaining: list[tuple[int, WarehouseObservation]] = []
            for deliver_tick, obs in self._in_flight:
                if deliver_tick <= current_tick:
                    if (current_tick - obs.tick) > self.ttl_ticks:
                        self.expired_count += 1
                    else:
                        delivered.append(obs)
                else:
                    remaining.append((deliver_tick, obs))
            self._in_flight = remaining
            delivered.extend(observations)
            return delivered

        for obs in observations:
            if self.disconnected or (self.drop_prob > 0.0 and float(self._rng.random()) < self.drop_prob):
                self.dropped_count += 1
                continue
            extra_delay = 0
            if self.delay_ticks > 0:
                extra_delay = int(self._rng.integers(0, self.delay_ticks + 1))
            if self.reorder_prob > 0.0 and float(self._rng.random()) < self.reorder_prob:
                extra_delay += 1
                self.reordered_count += 1
            deliver_tick = int(current_tick) + extra_delay
            self._in_flight.append((deliver_tick, obs))
            if self.duplicate_prob > 0.0 and float(self._rng.random()) < self.duplicate_prob:
                self._in_flight.append((deliver_tick + 1, obs))
                self.duplicated_count += 1

        if self.disconnected:
            return []

        delivered: list[WarehouseObservation] = []
        remaining: list[tuple[int, WarehouseObservation]] = []
        for deliver_tick, obs in self._in_flight:
            if deliver_tick <= current_tick:
                if (current_tick - obs.tick) > self.ttl_ticks:
                    self.expired_count += 1
                else:
                    delivered.append(obs)
            else:
                remaining.append((deliver_tick, obs))
        self._in_flight = remaining
        return delivered
