"""Dual-lane WakeEvent scheduler with isolated REFLEX_ALERT fast lane and bounded VLM_QUEUE."""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from mosca.artifacts import WakeEvent


@dataclass
class _SessionState:
    session_id: str
    gate_high: bool = False
    episode_counter: int = 0
    current_episode_id: str = ""
    last_request_ns: int | None = None
    recent_hashes: deque[str] = field(default_factory=lambda: deque(maxlen=16))
    active_hashes: set[str] = field(default_factory=set)


@dataclass
class _QueuedVLMItem:
    event: WakeEvent
    payload: Any = None


class WakeScheduler:
    """Two-lane WAKE scheduler isolating `REFLEX_ALERT` from `VLM_QUEUE` locks and backpressure.

    Never inspects or stores `truth_episode_id`; assigns local `episode_id` strictly from
    observed novelty score transitions, frame hashes, and timestamps.
    """

    def __init__(
        self,
        *,
        queue_capacity: int = 3,
        queue_capacity_bounds: tuple[int, int] = (1, 4),
        ttl_s: float = 2.0,
        cooldown_s: float = 1.5,
        theta_high: float = 0.65,
        theta_low: float = 0.35,
        coalesce_duplicates: bool = True,
        disable_hysteresis: bool = False,
    ) -> None:
        lo, hi = int(queue_capacity_bounds[0]), int(queue_capacity_bounds[1])
        cap = int(queue_capacity)
        if cap < lo or cap > hi:
            raise ValueError(f"queue_capacity={cap} outside allowed bounds [{lo}, {hi}]")
        if theta_low > theta_high:
            raise ValueError(f"theta_low ({theta_low}) must be <= theta_high ({theta_high})")

        self.queue_capacity = cap
        self.ttl_ns = int(round(float(ttl_s) * 1e9))
        self.cooldown_ns = int(round(float(cooldown_s) * 1e9))
        self.theta_high = float(theta_high)
        self.theta_low = float(theta_low)
        self.coalesce_duplicates = bool(coalesce_duplicates)
        self.disable_hysteresis = bool(disable_hysteresis)

        # Strictly separate fast lane (never touches _vlm_lock or _vlm_queue)
        self._reflex_events: deque[WakeEvent] = deque()
        self._reflex_counts: dict[str, int] = {"alert_emitted": 0}

        # VLM queue state protected by its own lock
        self._vlm_lock = threading.Lock()
        self._vlm_queue: deque[_QueuedVLMItem] = deque()
        self._in_flight: dict[str, _QueuedVLMItem] = {}  # episode_id -> item
        self._sessions: dict[str, _SessionState] = {}
        self._vlm_events: list[WakeEvent] = []
        self._counts: dict[str, int] = {
            "requested": 0,
            "started": 0,
            "timeout": 0,
            "succeeded": 0,
            "dropped": 0,
            "deduped": 0,
        }

    def _get_session(self, session_id: str) -> _SessionState:
        st = self._sessions.get(session_id)
        if st is None:
            st = _SessionState(session_id=session_id)
            self._sessions[session_id] = st
        return st

    # ------------------------------------------------------------------
    # Critical Fast Lane: REFLEX_ALERT (never waits on VLM_QUEUE locks)
    # ------------------------------------------------------------------

    def emit_reflex_alert(
        self,
        *,
        session_id: str,
        frame_seq: int,
        ts_ns: int,
        frame_hash: str,
        score: float | None = 1.0,
        policy: str = "shared_reflex",
        reason: str = "looming_reflex_alert",
    ) -> WakeEvent:
        """Emit an immediate `REFLEX_ALERT` event without touching `VLM_QUEUE` locks or queues."""
        ev = WakeEvent(
            session_id=str(session_id),
            episode_id=f"{session_id}:reflex:{int(frame_seq)}",
            frame_seq=int(frame_seq),
            ts_ns=int(ts_ns),
            novelty_score=float(score) if score is not None else None,
            policy=str(policy),
            frame_hash=str(frame_hash),
            deadline_ns=int(ts_ns),
            reason=str(reason),
            status="alert_emitted",
            lane="REFLEX_ALERT",
        )
        self._reflex_events.append(ev)
        self._reflex_counts["alert_emitted"] += 1
        return ev

    # ------------------------------------------------------------------
    # Async Novelty Lane: VLM_QUEUE
    # ------------------------------------------------------------------

    def _record_vlm_event(self, ev: WakeEvent) -> WakeEvent:
        self._vlm_events.append(ev)
        self._counts[ev.status] = self._counts.get(ev.status, 0) + 1
        return ev

    def _purge_expired_locked(self, now_ns: int) -> list[WakeEvent]:
        expired_events: list[WakeEvent] = []
        kept: deque[_QueuedVLMItem] = deque()
        while self._vlm_queue:
            item = self._vlm_queue.popleft()
            if int(now_ns) > item.event.deadline_ns:
                st = self._sessions.get(item.event.session_id)
                if st is not None:
                    st.active_hashes.discard(item.event.frame_hash)
                ev = WakeEvent(
                    session_id=item.event.session_id,
                    episode_id=item.event.episode_id,
                    frame_seq=item.event.frame_seq,
                    ts_ns=int(now_ns),
                    novelty_score=item.event.novelty_score,
                    policy=item.event.policy,
                    frame_hash=item.event.frame_hash,
                    deadline_ns=item.event.deadline_ns,
                    reason="ttl_expired_in_queue",
                    status="dropped",
                    lane="VLM_QUEUE",
                )
                expired_events.append(self._record_vlm_event(ev))
            else:
                kept.append(item)
        self._vlm_queue = kept

        timed_out_keys: list[str] = []
        for ep_id, item in self._in_flight.items():
            if int(now_ns) > item.event.deadline_ns:
                timed_out_keys.append(ep_id)
        for ep_id in timed_out_keys:
            item = self._in_flight.pop(ep_id)
            st = self._sessions.get(item.event.session_id)
            if st is not None:
                st.active_hashes.discard(item.event.frame_hash)
            ev = WakeEvent(
                session_id=item.event.session_id,
                episode_id=item.event.episode_id,
                frame_seq=item.event.frame_seq,
                ts_ns=int(now_ns),
                novelty_score=item.event.novelty_score,
                policy=item.event.policy,
                frame_hash=item.event.frame_hash,
                deadline_ns=item.event.deadline_ns,
                reason="ttl_expired_in_flight",
                status="timeout",
                lane="VLM_QUEUE",
            )
            expired_events.append(self._record_vlm_event(ev))
        return expired_events

    def poll_timeouts(self, now_ns: int) -> list[WakeEvent]:
        """Expire queued and in-flight VLM requests whose deadline has passed."""
        with self._vlm_lock:
            return self._purge_expired_locked(int(now_ns))

    def submit_novelty(
        self,
        *,
        session_id: str,
        frame_seq: int,
        ts_ns: int,
        novelty_score: float,
        policy: str,
        frame_hash: str,
        payload: Any = None,
    ) -> WakeEvent | None:
        """Evaluate hysteresis, dedup/coalescing, cooldown, and queue capacity for a frame.

        Returns a `WakeEvent` if the frame triggers or is suppressed (`requested`, `deduped`,
        `dropped`), or `None` if below threshold / gate not triggered.
        """
        with self._vlm_lock:
            self._purge_expired_locked(int(ts_ns))
            st = self._get_session(session_id)
            score = float(novelty_score)

            # Update hysteresis gate
            if self.disable_hysteresis:
                triggered = score >= self.theta_high
                if triggered:
                    st.episode_counter += 1
                    st.current_episode_id = f"{session_id}:ep{st.episode_counter:04d}"
            else:
                if not st.gate_high:
                    if score >= self.theta_high:
                        st.gate_high = True
                        st.episode_counter += 1
                        st.current_episode_id = f"{session_id}:ep{st.episode_counter:04d}"
                        triggered = True
                    else:
                        triggered = False
                else:
                    if score <= self.theta_low:
                        st.gate_high = False
                    triggered = False

            if not triggered:
                return None

            ep_id = st.current_episode_id or f"{session_id}:ep{st.episode_counter:04d}"
            deadline_ns = int(ts_ns) + self.ttl_ns

            # Coalesce duplicate frame hashes (in-flight, queued, or recently requested)
            if self.coalesce_duplicates and (
                frame_hash in st.active_hashes or frame_hash in st.recent_hashes
            ):
                return self._record_vlm_event(
                    WakeEvent(
                        session_id=session_id,
                        episode_id=ep_id,
                        frame_seq=int(frame_seq),
                        ts_ns=int(ts_ns),
                        novelty_score=score,
                        policy=str(policy),
                        frame_hash=str(frame_hash),
                        deadline_ns=deadline_ns,
                        reason="duplicate_frame_hash",
                        status="deduped",
                        lane="VLM_QUEUE",
                    )
                )

            # Cooldown enforcement
            if st.last_request_ns is not None and (int(ts_ns) - st.last_request_ns) < self.cooldown_ns:
                return self._record_vlm_event(
                    WakeEvent(
                        session_id=session_id,
                        episode_id=ep_id,
                        frame_seq=int(frame_seq),
                        ts_ns=int(ts_ns),
                        novelty_score=score,
                        policy=str(policy),
                        frame_hash=str(frame_hash),
                        deadline_ns=deadline_ns,
                        reason="cooldown_active",
                        status="dropped",
                        lane="VLM_QUEUE",
                    )
                )

            # Bounded queue check
            if len(self._vlm_queue) >= self.queue_capacity:
                return self._record_vlm_event(
                    WakeEvent(
                        session_id=session_id,
                        episode_id=ep_id,
                        frame_seq=int(frame_seq),
                        ts_ns=int(ts_ns),
                        novelty_score=score,
                        policy=str(policy),
                        frame_hash=str(frame_hash),
                        deadline_ns=deadline_ns,
                        reason="queue_full",
                        status="dropped",
                        lane="VLM_QUEUE",
                    )
                )

            st.last_request_ns = int(ts_ns)
            st.recent_hashes.append(frame_hash)
            st.active_hashes.add(frame_hash)
            ev = WakeEvent(
                session_id=session_id,
                episode_id=ep_id,
                frame_seq=int(frame_seq),
                ts_ns=int(ts_ns),
                novelty_score=score,
                policy=str(policy),
                frame_hash=str(frame_hash),
                deadline_ns=deadline_ns,
                reason="novel_episode_trigger",
                status="requested",
                lane="VLM_QUEUE",
            )
            self._vlm_queue.append(_QueuedVLMItem(event=ev, payload=payload))
            return self._record_vlm_event(ev)

    def pop_next_vlm_request(self, now_ns: int) -> tuple[WakeEvent, Any] | None:
        """Pop the next non-expired queued request and emit a `started` WakeEvent."""
        with self._vlm_lock:
            self._purge_expired_locked(int(now_ns))
            if not self._vlm_queue:
                return None
            item = self._vlm_queue.popleft()
            started_ev = WakeEvent(
                session_id=item.event.session_id,
                episode_id=item.event.episode_id,
                frame_seq=item.event.frame_seq,
                ts_ns=int(now_ns),
                novelty_score=item.event.novelty_score,
                policy=item.event.policy,
                frame_hash=item.event.frame_hash,
                deadline_ns=item.event.deadline_ns,
                reason="worker_started",
                status="started",
                lane="VLM_QUEUE",
            )
            self._in_flight[item.event.episode_id] = item
            self._record_vlm_event(started_ev)
            return started_ev, item.payload

    def complete_vlm_request(
        self,
        request_event: WakeEvent,
        *,
        now_ns: int,
        ok: bool = True,
        error_reason: str | None = None,
    ) -> tuple[bool, WakeEvent]:
        """Finalize an in-flight VLM request, strictly rejecting expired late responses."""
        with self._vlm_lock:
            ep_id = request_event.episode_id
            had_in_flight = self._in_flight.pop(ep_id, None)
            st = self._sessions.get(request_event.session_id)
            if st is not None:
                st.active_hashes.discard(request_event.frame_hash)

            if int(now_ns) > request_event.deadline_ns:
                ev = WakeEvent(
                    session_id=request_event.session_id,
                    episode_id=ep_id,
                    frame_seq=request_event.frame_seq,
                    ts_ns=int(now_ns),
                    novelty_score=request_event.novelty_score,
                    policy=request_event.policy,
                    frame_hash=request_event.frame_hash,
                    deadline_ns=request_event.deadline_ns,
                    reason="late_response_expired",
                    status="timeout",
                    lane="VLM_QUEUE",
                )
                return False, self._record_vlm_event(ev)

            if had_in_flight is None:
                ev = WakeEvent(
                    session_id=request_event.session_id,
                    episode_id=ep_id,
                    frame_seq=request_event.frame_seq,
                    ts_ns=int(now_ns),
                    novelty_score=request_event.novelty_score,
                    policy=request_event.policy,
                    frame_hash=request_event.frame_hash,
                    deadline_ns=request_event.deadline_ns,
                    reason=error_reason or "unknown_or_already_completed",
                    status="dropped",
                    lane="VLM_QUEUE",
                )
                return False, self._record_vlm_event(ev)

            if not ok:
                ev = WakeEvent(
                    session_id=request_event.session_id,
                    episode_id=ep_id,
                    frame_seq=request_event.frame_seq,
                    ts_ns=int(now_ns),
                    novelty_score=request_event.novelty_score,
                    policy=request_event.policy,
                    frame_hash=request_event.frame_hash,
                    deadline_ns=request_event.deadline_ns,
                    reason=error_reason or "worker_error",
                    status="dropped",
                    lane="VLM_QUEUE",
                )
                return False, self._record_vlm_event(ev)

            ev = WakeEvent(
                session_id=request_event.session_id,
                episode_id=ep_id,
                frame_seq=request_event.frame_seq,
                ts_ns=int(now_ns),
                novelty_score=request_event.novelty_score,
                policy=request_event.policy,
                frame_hash=request_event.frame_hash,
                deadline_ns=request_event.deadline_ns,
                reason="vlm_response_accepted",
                status="succeeded",
                lane="VLM_QUEUE",
            )
            return True, self._record_vlm_event(ev)

    def close_session(self, session_id: str, *, now_ns: int | None = None) -> int:
        """Clean up session state and drop any remaining queued items for `session_id`."""
        with self._vlm_lock:
            removed = 0
            kept: deque[_QueuedVLMItem] = deque()
            while self._vlm_queue:
                item = self._vlm_queue.popleft()
                if item.event.session_id == session_id:
                    removed += 1
                    ts = int(now_ns) if now_ns is not None else item.event.ts_ns
                    self._record_vlm_event(
                        WakeEvent(
                            session_id=session_id,
                            episode_id=item.event.episode_id,
                            frame_seq=item.event.frame_seq,
                            ts_ns=ts,
                            novelty_score=item.event.novelty_score,
                            policy=item.event.policy,
                            frame_hash=item.event.frame_hash,
                            deadline_ns=item.event.deadline_ns,
                            reason="session_closed",
                            status="dropped",
                            lane="VLM_QUEUE",
                        )
                    )
                else:
                    kept.append(item)
            self._vlm_queue = kept
            for ep_id in [k for k, v in self._in_flight.items() if v.event.session_id == session_id]:
                self._in_flight.pop(ep_id, None)
            self._sessions.pop(session_id, None)
            return removed

    def active_session_count(self) -> int:
        with self._vlm_lock:
            return len(self._sessions)

    def queue_depth(self) -> int:
        with self._vlm_lock:
            return len(self._vlm_queue)

    def snapshot_counts(self) -> dict[str, int]:
        with self._vlm_lock:
            out = dict(self._counts)
        out["alert_emitted"] = int(self._reflex_counts["alert_emitted"])
        out["active_sessions"] = self.active_session_count()
        out["queue_depth"] = self.queue_depth()
        return out

    def drain_events(self, *, sorted_by_time: bool = True) -> list[WakeEvent]:
        """Collect all emitted events from both lanes."""
        with self._vlm_lock:
            vlm_copy = list(self._vlm_events)
        reflex_copy = list(self._reflex_events)
        all_events = reflex_copy + vlm_copy
        if sorted_by_time:
            all_events.sort(key=lambda e: (e.ts_ns, e.frame_seq, 0 if e.lane == "REFLEX_ALERT" else 1))
        return all_events
