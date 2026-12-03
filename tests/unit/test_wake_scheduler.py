"""Unit tests for WAKE dual-lane scheduler, bounds, TTL, cooldown, hysteresis, dedup, and isolation."""

from __future__ import annotations

import threading
import time

import pytest

from mosca.wake.backends import VirtualStubBackend, WallclockStubBackend
from mosca.wake.scheduler import WakeScheduler


def test_scheduler_queue_bounds_and_validation() -> None:
    with pytest.raises(ValueError):
        WakeScheduler(queue_capacity=0)
    with pytest.raises(ValueError):
        WakeScheduler(queue_capacity=5)
    with pytest.raises(ValueError):
        WakeScheduler(theta_high=0.3, theta_low=0.5)

    sched = WakeScheduler(queue_capacity=3, ttl_s=2.0, cooldown_s=1.5, theta_high=0.65, theta_low=0.35)
    for i in range(4):
        ev = sched.submit_novelty(
            session_id=f"s{i}",
            frame_seq=0,
            ts_ns=i * 10_000_000,
            novelty_score=0.90,
            policy="mb",
            frame_hash=f"fh_{i}",
        )
        assert ev is not None
        if i < 3:
            assert ev.status == "requested"
        else:
            assert ev.status == "dropped"
            assert ev.reason == "queue_full"
    assert sched.queue_depth() == 3


def test_scheduler_hysteresis_cooldown_dedup_and_late_rejection() -> None:
    sched = WakeScheduler(queue_capacity=3, ttl_s=2.0, cooldown_s=1.5, theta_high=0.65, theta_low=0.35)

    # Rising edge >= theta_high triggers
    ev1 = sched.submit_novelty(session_id="s1", frame_seq=0, ts_ns=0, novelty_score=0.80, policy="mb", frame_hash="h1")
    assert ev1 is not None and ev1.status == "requested"

    # Score remains above theta_low (0.50 > 0.35) -> hysteresis keeps gate high (no re-trigger)
    assert sched.submit_novelty(session_id="s1", frame_seq=1, ts_ns=200_000_000, novelty_score=0.50, policy="mb", frame_hash="h2") is None
    assert sched.submit_novelty(session_id="s1", frame_seq=2, ts_ns=400_000_000, novelty_score=0.90, policy="mb", frame_hash="h2") is None

    # Score drops <= theta_low -> resets gate
    assert sched.submit_novelty(session_id="s1", frame_seq=3, ts_ns=600_000_000, novelty_score=0.20, policy="mb", frame_hash="bg") is None

    # Duplicate frame hash -> deduped (never enters queue or bills budget)
    ev_dup = sched.submit_novelty(session_id="s1", frame_seq=4, ts_ns=700_000_000, novelty_score=0.90, policy="mb", frame_hash="h1")
    assert ev_dup is not None and ev_dup.status == "deduped"
    assert sched.queue_depth() == 1

    # Reset gate again, new hash within cooldown (1.0s < 1.5s) -> dropped cooldown_active
    assert sched.submit_novelty(session_id="s1", frame_seq=5, ts_ns=800_000_000, novelty_score=0.20, policy="mb", frame_hash="bg2") is None
    ev_cd = sched.submit_novelty(session_id="s1", frame_seq=6, ts_ns=1_000_000_000, novelty_score=0.90, policy="mb", frame_hash="h_new")
    assert ev_cd is not None and ev_cd.status == "dropped" and ev_cd.reason == "cooldown_active"

    # Pop ev1 and simulate late response after deadline_ns (ttl=2.0s)
    popped = sched.pop_next_vlm_request(1_100_000_000)
    assert popped is not None
    started_ev, _ = popped
    assert started_ev.status == "started"

    accepted, ev_late = sched.complete_vlm_request(started_ev, now_ns=started_ev.deadline_ns + 50_000_000, ok=True)
    assert accepted is False
    assert ev_late.status == "timeout"
    assert ev_late.reason == "late_response_expired"

    # Clean session teardown leaves 0 active sessions
    sched.close_session("s1", now_ns=3_000_000_000)
    assert sched.active_session_count() == 0
    assert sched.queue_depth() == 0


def test_reflex_alert_isolated_when_vlm_lock_held() -> None:
    """REFLEX_ALERT fast lane MUST emit immediately even while VLM_QUEUE lock is blocked."""
    sched = WakeScheduler(queue_capacity=2, ttl_s=2.0, cooldown_s=1.5)
    lock_acquired = threading.Event()
    release_lock = threading.Event()

    def _hold_vlm_lock() -> None:
        with sched._vlm_lock:
            lock_acquired.set()
            release_lock.wait(timeout=2.0)

    t = threading.Thread(target=_hold_vlm_lock, daemon=True)
    t.start()
    assert lock_acquired.wait(timeout=1.0)

    t0 = time.perf_counter_ns()
    ev = sched.emit_reflex_alert(
        session_id="fast",
        frame_seq=7,
        ts_ns=123_000_000,
        frame_hash="fh_fast",
        score=1.0,
    )
    dt_ms = (time.perf_counter_ns() - t0) / 1e6
    assert ev.lane == "REFLEX_ALERT"
    assert ev.status == "alert_emitted"
    assert dt_ms < 20.0  # Immediate emission without waiting on blocked VLM_QUEUE lock

    release_lock.set()
    t.join(timeout=1.0)


def test_backends_virtual_and_wallclock_timeout_cleanup() -> None:
    vb = VirtualStubBackend(seed=7, crash_rate=0.0, timeout_rate=0.0, late_response_rate=1.0)
    sched = WakeScheduler(queue_capacity=3, ttl_s=1.0, cooldown_s=0.5)
    req = sched.submit_novelty(session_id="v", frame_seq=0, ts_ns=0, novelty_score=0.9, policy="mb", frame_hash="hv")
    assert req is not None
    popped = sched.pop_next_vlm_request(100_000_000)
    assert popped is not None
    started, _ = popped
    resp = vb.process_request(started)
    assert resp.in_time is False
    ok, fin_ev = sched.complete_vlm_request(started, now_ns=resp.finish_ts_ns, ok=resp.ok)
    assert ok is False and fin_ev.status == "timeout"

    with WallclockStubBackend(work_ms=10.0, request_timeout_s=0.15, kill_grace_s=0.1) as wb:
        r_ok = wb.execute_request("ep_ok", work_ms=5.0, timeout_s=1.0)
        assert r_ok["ok"] is True
        r_to = wb.execute_request("ep_to", work_ms=500.0, timeout_s=0.1)
        assert r_to["timed_out"] is True
        r_rec = wb.execute_request("ep_rec", work_ms=5.0, timeout_s=1.0)
        assert r_rec["ok"] is True
