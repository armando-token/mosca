"""Unit tests for InProcessWatchdog and LocalIPCWatchdog session semantics (M05/M06)."""

from __future__ import annotations

from pathlib import Path

import mosca.data.normalize  # noqa: F401
from mosca.artifacts import ActionEvent
from mosca.graphs.csr import build_csr_from_bundle
from mosca.graphs.schema import build_mb_fixture_graph
from mosca.governor.policies import MBPolicy, MBPolicyConfig
from mosca.governor.schema import ActionEventEncoder
from mosca.governor.sessions import InProcessWatchdog, LocalIPCWatchdog


def _make_ev(sid: str, seq: int, *, delta: float = 0.0, state: str = "st_loop") -> ActionEvent:
    return ActionEvent(
        session_id=sid,
        seq=seq,
        task_family="record_sort",
        action_type="apply_comparator_patch",
        artifact_category="python_module",
        params_signature="order=bug; key=score",
        prev_error_family="ComparatorCycle",
        prev_state_hash=state,
        observable_delta=delta,
        timestamp_ns=1_000_000 + seq * 1000,
        deadline_ns=2_000_000 + seq * 1000,
    )


def test_in_process_idempotency_stale_resume_ttl_and_transport_loss() -> None:
    bundle = build_mb_fixture_graph(seed=99, cache_namespace="mb_governor_v1")
    csr = build_csr_from_bundle(bundle)
    enc = ActionEventEncoder(seed=99)
    cfg = MBPolicyConfig(pause_threshold=0.55, seed=99)
    pol = MBPolicy(csr, encoder=enc, config=cfg, quantized=True)
    wd = InProcessWatchdog(pol, ttl_s=1.0, max_sessions=8)

    base_ns = 1_000_000_000_000
    d0, _ = wd.submit(_make_ev("s1", 0), now_ns=base_ns)
    d1, _ = wd.submit(_make_ev("s1", 1), now_ns=base_ns + 100_000)
    d2, _ = wd.submit(_make_ev("s1", 2), now_ns=base_ns + 200_000)

    # Idempotency: replaying (s1, seq=1) must return identical decision & state_epoch without mutating h
    epoch_before = pol._get_or_create_session("s1").state_epoch
    h_before = pol._get_or_create_session("s1").h_q.copy()
    d1_dup, _ = wd.submit(_make_ev("s1", 1), now_ns=base_ns + 300_000)
    assert d1_dup.decision == d1.decision
    assert d1_dup.state_epoch == d1.state_epoch
    assert pol._get_or_create_session("s1").state_epoch == epoch_before
    assert (pol._get_or_create_session("s1").h_q == h_before).all()

    # Jump forward past cache window and test stale seq rejection
    for k in range(3, 70):
        wd.submit(_make_ev("s1", k), now_ns=base_ns + k * 1000)
    stale_dec, _ = wd.submit(_make_ev("s1", 0), now_ns=base_ns + 80_000)
    assert stale_dec.reason == "stale_seq_rejected"
    assert any(e.get("status") == "stale_rejected" for e in wd.events_log)

    # Epoch snapshot & resume parity
    snap = wd.snapshot_session("s1")
    next_ev = _make_ev("s1", 70)
    cont_dec, _ = wd.submit(next_ev, now_ns=base_ns + 90_000)

    pol2 = MBPolicy(csr, encoder=enc, config=cfg, quantized=True)
    wd2 = InProcessWatchdog(pol2, ttl_s=1.0, max_sessions=8)
    wd2.resume_session(snap, now_ns=base_ns + 90_000)
    res_dec, _ = wd2.submit(next_ev, now_ns=base_ns + 90_000)
    assert res_dec.decision == cont_dec.decision
    assert res_dec.readout == cont_dec.readout

    # Simulated transport loss logs error/review & drains on recovery
    wd.set_transport_loss(True)
    loss_dec, _ = wd.submit(_make_ev("s1", 71), now_ns=base_ns + 100_000)
    assert "error" in loss_dec.reason
    assert any(e.get("status") == "error" and e.get("review_required") is True for e in wd.events_log)
    wd.set_transport_loss(False)
    drained = wd.drain_retry_queue(now_ns=base_ns + 110_000)
    assert len(drained) == 1 and drained[0].seq == 71

    # TTL eviction frees session memory
    mem_before = wd.session_memory_bytes()
    assert mem_before > 0
    evicted = wd.evict_expired(now_ns=base_ns + 5_000_000_000)  # +5s > 1s TTL
    assert evicted == 1
    assert wd.active_session_count() == 0
    assert wd.session_memory_bytes() < mem_before


def test_local_ipc_watchdog_worker_and_shutdown() -> None:
    bundle = build_mb_fixture_graph(seed=55, cache_namespace="mb_governor_v1")
    csr = build_csr_from_bundle(bundle)
    cfg = MBPolicyConfig(pause_threshold=0.55, seed=55)
    repo_root = Path(__file__).resolve().parents[2]

    with LocalIPCWatchdog(csr, config=cfg, quantized=True, ttl_s=1.0, repo_root=repo_root) as ipc:
        base_ns = 2_000_000_000_000
        # Alternating 2 sessions
        decs_a = []
        decs_b = []
        for i in range(10):
            da, tm = ipc.submit(_make_ev("ipc_loop", i, delta=0.0, state="st_same"), now_ns=base_ns + i * 1000)
            db, _ = ipc.submit(_make_ev("ipc_prod", i, delta=0.25, state=f"st_{i}"), now_ns=base_ns + i * 1000)
            decs_a.append(da.decision)
            decs_b.append(db.decision)
            assert tm["e2e_ns"] > 0

        assert "PAUSE_LOOP" in decs_a
        assert "PAUSE_LOOP" not in decs_b

        # Snapshot/resume via IPC
        snap = ipc.snapshot_session("ipc_prod")
        assert snap["session_id"] == "ipc_prod"

        # Transport loss via IPC
        ipc.set_transport_loss(True)
        ld, _ = ipc.submit(_make_ev("ipc_prod", 10, delta=0.2), now_ns=base_ns + 20_000)
        assert "error" in ld.reason
        ipc.set_transport_loss(False)
        assert len(ipc.drain_retry_queue(now_ns=base_ns + 21_000)) == 1

        # TTL eviction via IPC
        assert ipc.evict_expired(now_ns=base_ns + 5_000_000_000) == 2
        assert ipc.stats()["active_sessions"] == 0

        proc = ipc._proc

    # Worker exited cleanly with returncode 0 after context exit
    assert proc.poll() == 0
