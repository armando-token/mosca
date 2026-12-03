"""Regression tests for WakeScheduler in-flight completion invariants (Gate 2 Shard 2)."""

from __future__ import annotations

from mosca.wake.scheduler import WakeScheduler


def test_complete_vlm_request_rejects_duplicate_and_closed_session_completions() -> None:
    """Duplicate ok=True completions or completions after close_session must not succeed."""
    sched = WakeScheduler(
        queue_capacity=2,
        ttl_s=1.0,
        cooldown_s=0.0,
        disable_hysteresis=True,
    )
    req = sched.submit_novelty(
        session_id="s_dup",
        frame_seq=0,
        ts_ns=0,
        novelty_score=0.9,
        policy="mb",
        frame_hash="fh_dup",
    )
    assert req is not None and req.status == "requested"

    popped = sched.pop_next_vlm_request(10_000_000)
    assert popped is not None
    started_ev, _ = popped

    ok1, ev1 = sched.complete_vlm_request(started_ev, now_ns=20_000_000, ok=True)
    assert ok1 is True and ev1.status == "succeeded"

    # Duplicate completion before deadline must be rejected, not counted as a second success
    ok2, ev2 = sched.complete_vlm_request(started_ev, now_ns=30_000_000, ok=True)
    assert ok2 is False
    assert ev2.status == "dropped"
    assert sched.snapshot_counts()["succeeded"] == 1

    # Completion arriving after close_session evicted the in-flight item must also be rejected
    sched_closed = WakeScheduler(
        queue_capacity=2,
        ttl_s=1.0,
        cooldown_s=0.0,
        disable_hysteresis=True,
    )
    sched_closed.submit_novelty(
        session_id="s_closed",
        frame_seq=0,
        ts_ns=0,
        novelty_score=0.9,
        policy="mb",
        frame_hash="fh_closed",
    )
    popped_closed = sched_closed.pop_next_vlm_request(10_000_000)
    assert popped_closed is not None
    st_closed, _ = popped_closed
    sched_closed.close_session("s_closed", now_ns=15_000_000)

    ok_after_close, ev_after_close = sched_closed.complete_vlm_request(
        st_closed, now_ns=20_000_000, ok=True
    )
    assert ok_after_close is False
    assert ev_after_close.status == "dropped"
    assert sched_closed.snapshot_counts()["succeeded"] == 0
