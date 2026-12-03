"""Idempotent session watchdogs (in_process & local_ipc subprocess worker), TTL eviction, and benchmarks."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import mosca.data.normalize  # noqa: F401
from mosca.artifacts import ActionEvent, DecisionEvent
from mosca.graphs.csr import CSRGraph, build_csr_from_edges
from mosca.governor.policies import MBPolicy, MBPolicyConfig
from mosca.governor.schema import ActionEventEncoder
from mosca.metrics import latency_percentiles
from mosca.runtime import configure_threads, get_process_tree_ps_mib, get_rss_mib


def _serialize_csr(csr: CSRGraph) -> dict[str, Any]:
    return {
        "name": csr.name,
        "n_nodes": int(csr.n_nodes),
        "edges": csr.edge_list(),
        "root_ids": csr.root_ids.tolist(),
        "node_roles": list(csr.node_roles),
        "node_types": list(csr.node_types),
        "input_nodes": csr.input_nodes.tolist(),
        "output_nodes": csr.output_nodes.tolist(),
    }


def _deserialize_csr(data: Mapping[str, Any]) -> CSRGraph:
    return build_csr_from_edges(
        name=str(data["name"]),
        n_nodes=int(data["n_nodes"]),
        edges=[(int(u), int(v), float(w), int(s)) for u, v, w, s in data["edges"]],
        root_ids=np.asarray(data["root_ids"], dtype=np.int64),
        node_roles=list(data["node_roles"]),
        node_types=list(data["node_types"]),
        input_nodes=[int(x) for x in data["input_nodes"]],
        output_nodes=[int(x) for x in data["output_nodes"]],
        drop_zero_sign=False,
        deduplicate=False,
    )


@dataclass
class _SessionMeta:
    session_id: str
    last_seen_ns: int
    last_seq: int = -1
    seen_decisions: OrderedDict[int, DecisionEvent] = field(default_factory=OrderedDict)
    max_cached_seqs: int = 64

    def cache_decision(self, seq: int, dec: DecisionEvent) -> None:
        self.seen_decisions[seq] = dec
        self.seen_decisions.move_to_end(seq)
        while len(self.seen_decisions) > self.max_cached_seqs:
            self.seen_decisions.popitem(last=False)


class InProcessWatchdog:
    """In-process governor session manager with idempotency, epoch snapshots, TTL eviction, and loss queue."""

    def __init__(
        self,
        policy: MBPolicy,
        *,
        ttl_s: float = 30.0,
        max_sessions: int = 64,
    ) -> None:
        self.policy = policy
        self.ttl_ns = int(round(float(ttl_s) * 1e9))
        self.max_sessions = int(max_sessions)
        self._sessions: OrderedDict[str, _SessionMeta] = OrderedDict()
        self._transport_loss = False
        self._retry_queue: deque[ActionEvent] = deque()
        self.events_log: list[dict[str, Any]] = []

    def active_session_count(self) -> int:
        return len(self._sessions)

    def session_memory_bytes(self) -> int:
        return int(self.policy.session_memory_bytes() + len(self._sessions) * 256)

    def set_transport_loss(self, enabled: bool) -> None:
        self._transport_loss = bool(enabled)
        self.events_log.append(
            {
                "event_kind": "transport_state",
                "status": "error" if self._transport_loss else "recovered",
                "review_required": self._transport_loss,
                "reason": "simulated_transport_loss_enabled" if self._transport_loss else "transport_restored",
                "ts_ns": time.monotonic_ns(),
                "queued_len": len(self._retry_queue),
            }
        )

    def evict_expired(self, now_ns: int | None = None) -> int:
        cur_ns = int(now_ns if now_ns is not None else time.monotonic_ns())
        expired = [
            sid
            for sid, meta in self._sessions.items()
            if (cur_ns - meta.last_seen_ns) > self.ttl_ns
        ]
        for sid in expired:
            self._sessions.pop(sid, None)
            self.policy.reset_session(sid)
            self.events_log.append(
                {
                    "event_kind": "ttl_eviction",
                    "session_id": sid,
                    "status": "evicted",
                    "reason": "ttl_expired",
                    "ts_ns": cur_ns,
                }
            )
        return len(expired)

    def _ensure_capacity(self, sid: str, cur_ns: int) -> None:
        if sid in self._sessions:
            return
        self.evict_expired(cur_ns)
        while len(self._sessions) >= self.max_sessions:
            evicted_sid, _ = self._sessions.popitem(last=False)
            self.policy.reset_session(evicted_sid)
            self.events_log.append(
                {
                    "event_kind": "lru_eviction",
                    "session_id": evicted_sid,
                    "status": "evicted",
                    "reason": "max_sessions_capacity",
                    "ts_ns": cur_ns,
                }
            )

    def submit(
        self,
        event: ActionEvent | Mapping[str, Any],
        *,
        now_ns: int | None = None,
    ) -> tuple[DecisionEvent, dict[str, int]]:
        """Process one ActionEvent with idempotency, TTL tracking, and timing breakdown."""
        t0 = time.perf_counter_ns()
        ev = event if isinstance(event, ActionEvent) else ActionEvent.from_dict(dict(event))
        cur_ns = int(now_ns if now_ns is not None else time.monotonic_ns())

        if self._transport_loss:
            self._retry_queue.append(ev)
            t1 = time.perf_counter_ns()
            lat = max(1, t1 - t0)
            self.events_log.append(
                {
                    "event_kind": "error",
                    "session_id": ev.session_id,
                    "seq": ev.seq,
                    "status": "error",
                    "review_required": True,
                    "reason": "transport_loss_queued_locally",
                    "ts_ns": cur_ns,
                    "queue_depth": len(self._retry_queue),
                }
            )
            dec = DecisionEvent(
                session_id=ev.session_id,
                seq=ev.seq,
                decision="CONTINUE",
                reason="error_review_transport_loss_queued",
                readout=None,
                novelty_score=None,
                state_epoch=-1,
                latency_ns=lat,
            )
            return dec, {"encode_ns": 0, "kernel_ns": 0, "e2e_ns": lat}

        self._ensure_capacity(ev.session_id, cur_ns)
        meta = self._sessions.get(ev.session_id)
        if meta is None:
            meta = _SessionMeta(session_id=ev.session_id, last_seen_ns=cur_ns)
            self._sessions[ev.session_id] = meta
        else:
            meta.last_seen_ns = cur_ns
            self._sessions.move_to_end(ev.session_id)

        # Idempotency check by (session_id, seq)
        if ev.seq in meta.seen_decisions:
            cached = meta.seen_decisions[ev.seq]
            t1 = time.perf_counter_ns()
            lat = max(1, t1 - t0)
            self.events_log.append(
                {
                    "event_kind": "decision",
                    "session_id": ev.session_id,
                    "seq": ev.seq,
                    "status": "idempotent_replay",
                    "decision": cached.decision,
                    "state_epoch": cached.state_epoch,
                    "ts_ns": cur_ns,
                }
            )
            replayed = DecisionEvent(
                session_id=cached.session_id,
                seq=cached.seq,
                decision=cached.decision,
                reason=f"idempotent_replay:{cached.reason}",
                readout=cached.readout,
                novelty_score=cached.novelty_score,
                state_epoch=cached.state_epoch,
                latency_ns=lat,
            )
            return replayed, {"encode_ns": 0, "kernel_ns": 0, "e2e_ns": lat}

        # Stale out-of-order rejection if seq < last_seq and not cached
        if ev.seq < meta.last_seq:
            t1 = time.perf_counter_ns()
            lat = max(1, t1 - t0)
            self.events_log.append(
                {
                    "event_kind": "review",
                    "session_id": ev.session_id,
                    "seq": ev.seq,
                    "status": "stale_rejected",
                    "review_required": True,
                    "reason": f"stale_seq_{ev.seq}_lt_{meta.last_seq}",
                    "ts_ns": cur_ns,
                }
            )
            dec = DecisionEvent(
                session_id=ev.session_id,
                seq=ev.seq,
                decision="CONTINUE",
                reason="stale_seq_rejected",
                readout=None,
                novelty_score=None,
                state_epoch=self.policy._get_or_create_session(ev.session_id).state_epoch,
                latency_ns=lat,
            )
            return dec, {"encode_ns": 0, "kernel_ns": 0, "e2e_ns": lat}

        ooo_gap = meta.last_seq >= 0 and ev.seq > meta.last_seq + 1
        tk0 = time.perf_counter_ns()
        dec, _score = self.policy.step_with_score(ev)
        tk1 = time.perf_counter_ns()
        kernel_ns = max(1, tk1 - tk0)
        e2e_ns = max(kernel_ns, tk1 - t0)

        final_dec = DecisionEvent(
            session_id=dec.session_id,
            seq=dec.seq,
            decision=dec.decision,
            reason=dec.reason,
            readout=dec.readout,
            novelty_score=dec.novelty_score,
            state_epoch=dec.state_epoch,
            latency_ns=e2e_ns,
        )
        meta.last_seq = max(meta.last_seq, ev.seq)
        meta.cache_decision(ev.seq, final_dec)

        self.events_log.append(
            {
                "event_kind": "decision",
                "session_id": ev.session_id,
                "seq": ev.seq,
                "status": "out_of_order_processed" if ooo_gap else "ok",
                "decision": final_dec.decision,
                "reason": final_dec.reason,
                "readout": final_dec.readout,
                "novelty_score": final_dec.novelty_score,
                "state_epoch": final_dec.state_epoch,
                "latency_ns": e2e_ns,
                "ts_ns": cur_ns,
            }
        )
        return final_dec, {"encode_ns": 0, "kernel_ns": kernel_ns, "e2e_ns": e2e_ns}

    def drain_retry_queue(self, *, now_ns: int | None = None) -> list[DecisionEvent]:
        out: list[DecisionEvent] = []
        while self._retry_queue:
            ev = self._retry_queue.popleft()
            dec, _ = self.submit(ev, now_ns=now_ns)
            out.append(dec)
        return out

    def snapshot_session(self, session_id: str) -> dict[str, Any]:
        meta = self._sessions.get(session_id)
        if meta is None:
            raise KeyError(f"Unknown session_id: {session_id}")
        pol_snap = self.policy.export_session_snapshot(session_id)
        return {
            "session_id": session_id,
            "last_seen_ns": meta.last_seen_ns,
            "last_seq": meta.last_seq,
            "seen_decisions": {str(k): v.to_dict() for k, v in meta.seen_decisions.items()},
            "policy_snapshot": pol_snap,
        }

    def resume_session(self, snapshot: Mapping[str, Any], *, now_ns: int | None = None) -> None:
        sid = str(snapshot["session_id"])
        cur_ns = int(now_ns if now_ns is not None else time.monotonic_ns())
        self._ensure_capacity(sid, cur_ns)
        self.policy.restore_session_snapshot(snapshot["policy_snapshot"])
        meta = _SessionMeta(
            session_id=sid,
            last_seen_ns=cur_ns,
            last_seq=int(snapshot["last_seq"]),
        )
        for k, v in (snapshot.get("seen_decisions") or {}).items():
            meta.cache_decision(int(k), DecisionEvent.from_dict(v))
        self._sessions[sid] = meta
        self.events_log.append(
            {
                "event_kind": "epoch_resume",
                "session_id": sid,
                "status": "resumed",
                "state_epoch": int(snapshot["policy_snapshot"]["state_epoch"]),
                "last_seq": meta.last_seq,
                "ts_ns": cur_ns,
            }
        )


# =============================================================================
# Local IPC Subprocess Worker & Client (NDJSON over stdin/stdout pipes)
# =============================================================================


class LocalIPCWatchdog:
    """Separate-process local IPC watchdog speaking NDJSON over stdin/stdout pipes."""

    def __init__(
        self,
        csr: CSRGraph,
        *,
        config: MBPolicyConfig | None = None,
        quantized: bool = True,
        ttl_s: float = 30.0,
        max_sessions: int = 64,
        repo_root: Path | None = None,
    ) -> None:
        self.csr = csr
        self.config = config or MBPolicyConfig()
        self.quantized = bool(quantized)
        self.ttl_s = float(ttl_s)
        self.max_sessions = int(max_sessions)

        env = os.environ.copy()
        if repo_root is not None:
            src_dir = str((repo_root / "src").resolve())
            existing = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{src_dir}:{existing}" if existing else src_dir

        self._proc = subprocess.Popen(
            [sys.executable, "-m", "mosca.governor.sessions", "--worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        init_resp = self._rpc(
            {
                "op": "init",
                "csr": _serialize_csr(csr),
                "config": self.config.__dict__,
                "quantized": self.quantized,
                "ttl_s": self.ttl_s,
                "max_sessions": self.max_sessions,
            }
        )
        if not init_resp.get("ok"):
            self.shutdown()
            raise RuntimeError(f"LocalIPCWatchdog worker failed init: {init_resp}")

    @property
    def worker_pid(self) -> int:
        return int(self._proc.pid)

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._proc.poll() is not None:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"IPC worker exited unexpectedly (rc={self._proc.returncode}): {err}")
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"IPC worker closed stdout prematurely: {err}")
        return dict(json.loads(line))

    def submit(
        self,
        event: ActionEvent | Mapping[str, Any],
        *,
        now_ns: int | None = None,
    ) -> tuple[DecisionEvent, dict[str, int]]:
        t0 = time.perf_counter_ns()
        ev_dict = event.to_dict() if isinstance(event, ActionEvent) else dict(event)
        resp = self._rpc({"op": "step", "event": ev_dict, "now_ns": now_ns})
        t1 = time.perf_counter_ns()
        if not resp.get("ok"):
            raise RuntimeError(f"IPC step failed: {resp}")
        dec = DecisionEvent.from_dict(resp["decision_event"])
        e2e_ns = max(1, t1 - t0)
        timings = dict(resp.get("timings") or {})
        kernel_ns = int(timings.get("kernel_ns", dec.latency_ns))
        return dec, {
            "encode_ns": int(timings.get("encode_ns", 0)),
            "kernel_ns": kernel_ns,
            "ipc_ns": max(0, e2e_ns - kernel_ns),
            "e2e_ns": e2e_ns,
        }

    def snapshot_session(self, session_id: str) -> dict[str, Any]:
        resp = self._rpc({"op": "snapshot", "session_id": session_id})
        if not resp.get("ok"):
            raise KeyError(resp.get("error", session_id))
        return dict(resp["snapshot"])

    def resume_session(self, snapshot: Mapping[str, Any], *, now_ns: int | None = None) -> None:
        resp = self._rpc({"op": "resume", "snapshot": dict(snapshot), "now_ns": now_ns})
        if not resp.get("ok"):
            raise RuntimeError(f"IPC resume failed: {resp}")

    def evict_expired(self, now_ns: int | None = None) -> int:
        resp = self._rpc({"op": "evict_expired", "now_ns": now_ns})
        return int(resp["evicted"])

    def set_transport_loss(self, enabled: bool) -> None:
        self._rpc({"op": "set_transport_loss", "enabled": bool(enabled)})

    def drain_retry_queue(self, *, now_ns: int | None = None) -> list[DecisionEvent]:
        resp = self._rpc({"op": "drain_retry_queue", "now_ns": now_ns})
        return [DecisionEvent.from_dict(d) for d in resp["decisions"]]

    def stats(self) -> dict[str, Any]:
        resp = self._rpc({"op": "stats"})
        return dict(resp["stats"])

    def drain_events(self) -> list[dict[str, Any]]:
        resp = self._rpc({"op": "drain_events"})
        return list(resp["events"])

    def shutdown(self) -> None:
        if self._proc.poll() is None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.write(json.dumps({"op": "shutdown"}) + "\n")
                    self._proc.stdin.flush()
                self._proc.wait(timeout=3.0)
            except Exception:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=2.0)
                except Exception:
                    self._proc.kill()
                    self._proc.wait()
        for pipe in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass

    def __enter__(self) -> "LocalIPCWatchdog":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.shutdown()


def _run_ipc_worker() -> None:
    """NDJSON stdin/stdout worker loop for `LocalIPCWatchdog`."""
    configure_threads(1)
    wd: InProcessWatchdog | None = None
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            op = req.get("op")
            if op == "shutdown":
                sys.stdout.write(json.dumps({"ok": True, "op": "shutdown"}) + "\n")
                sys.stdout.flush()
                break
            if op == "init":
                csr = _deserialize_csr(req["csr"])
                cfg = MBPolicyConfig(**req["config"])
                enc = ActionEventEncoder(seed=cfg.seed)
                pol = MBPolicy(csr, encoder=enc, config=cfg, quantized=bool(req.get("quantized", True)))
                wd = InProcessWatchdog(
                    pol,
                    ttl_s=float(req.get("ttl_s", 30.0)),
                    max_sessions=int(req.get("max_sessions", 64)),
                )
                sys.stdout.write(json.dumps({"ok": True, "pid": os.getpid()}) + "\n")
                sys.stdout.flush()
                continue

            if wd is None:
                sys.stdout.write(json.dumps({"ok": False, "error": "not_initialized"}) + "\n")
                sys.stdout.flush()
                continue

            if op == "step":
                dec, timings = wd.submit(req["event"], now_ns=req.get("now_ns"))
                sys.stdout.write(
                    json.dumps(
                        {"ok": True, "decision_event": dec.to_dict(), "timings": timings},
                        separators=(",", ":"),
                    )
                    + "\n"
                )
            elif op == "snapshot":
                snap = wd.snapshot_session(req["session_id"])
                sys.stdout.write(json.dumps({"ok": True, "snapshot": snap}, separators=(",", ":")) + "\n")
            elif op == "resume":
                wd.resume_session(req["snapshot"], now_ns=req.get("now_ns"))
                sys.stdout.write(json.dumps({"ok": True}) + "\n")
            elif op == "evict_expired":
                n_ev = wd.evict_expired(now_ns=req.get("now_ns"))
                sys.stdout.write(json.dumps({"ok": True, "evicted": n_ev}) + "\n")
            elif op == "set_transport_loss":
                wd.set_transport_loss(bool(req["enabled"]))
                sys.stdout.write(json.dumps({"ok": True}) + "\n")
            elif op == "drain_retry_queue":
                decs = [d.to_dict() for d in wd.drain_retry_queue(now_ns=req.get("now_ns"))]
                sys.stdout.write(json.dumps({"ok": True, "decisions": decs}, separators=(",", ":")) + "\n")
            elif op == "stats":
                sys.stdout.write(
                    json.dumps(
                        {
                            "ok": True,
                            "stats": {
                                "active_sessions": wd.active_session_count(),
                                "session_memory_bytes": wd.session_memory_bytes(),
                                "worker_rss_mib": get_rss_mib(),
                            },
                        }
                    )
                    + "\n"
                )
            elif op == "drain_events":
                evs = list(wd.events_log)
                wd.events_log.clear()
                sys.stdout.write(json.dumps({"ok": True, "events": evs}, separators=(",", ":")) + "\n")
            else:
                sys.stdout.write(json.dumps({"ok": False, "error": f"unknown_op:{op}"}) + "\n")
            sys.stdout.flush()
        except Exception as exc:
            sys.stdout.write(json.dumps({"ok": False, "error": f"{type(exc).__name__}:{exc}"}) + "\n")
            sys.stdout.flush()


# =============================================================================
# Session Load Benchmarking (SPEC §3 & §6.3 M06)
# =============================================================================


def run_session_benchmarks(
    csr: CSRGraph,
    *,
    config: MBPolicyConfig,
    session_loads: Sequence[int],
    warmup_ops: int = 20,
    rounds: int = 3,
    ops_per_round: int = 200,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Benchmark `in_process` and `local_ipc` tracks separately at `1, 8, 32` concurrent sessions."""
    enc = ActionEventEncoder(seed=config.seed)

    def _make_workload(n_sessions: int, n_ops: int) -> list[ActionEvent]:
        events: list[ActionEvent] = []
        for idx in range(n_ops):
            s_idx = idx % n_sessions
            seq = idx // n_sessions
            events.append(
                ActionEvent(
                    session_id=f"bench_sess_{s_idx:03d}",
                    seq=seq,
                    task_family="record_sort",
                    action_type="apply_comparator" if seq % 2 == 0 else "run_sort_check",
                    artifact_category="python_module",
                    params_signature=f"key=score; mode=m{seq % 3}; nonce={idx}",
                    prev_error_family="OrderViolation" if seq % 3 == 0 else "none",
                    prev_state_hash=f"st_{s_idx}_{seq % 4}",
                    observable_delta=0.0 if seq % 4 != 3 else 0.12,
                    timestamp_ns=1_000_000 + idx * 1000,
                    deadline_ns=2_000_000 + idx * 1000,
                )
            )
        return events

    in_process_results: dict[str, Any] = {}
    local_ipc_results: dict[str, Any] = {}
    raw_samples: list[dict[str, Any]] = []

    for n_sess in session_loads:
        key = str(int(n_sess))
        warm_events = _make_workload(int(n_sess), warmup_ops)
        round_events = _make_workload(int(n_sess), ops_per_round)

        # Track 1: in_process
        pol_in = MBPolicy(csr, encoder=enc, config=config, quantized=True)
        wd_in = InProcessWatchdog(pol_in, ttl_s=30.0, max_sessions=max(64, int(n_sess) * 2))
        for ev in warm_events:
            wd_in.submit(ev)
        # Clear warmup sessions cleanly before round measurement
        for s_idx in range(int(n_sess)):
            pol_in.reset_session(f"bench_sess_{s_idx:03d}")
        wd_in._sessions.clear()

        in_e2e_ns: list[int] = []
        in_kernel_ns: list[int] = []
        t_wall_0 = time.perf_counter_ns()
        for r in range(rounds):
            for s_idx in range(int(n_sess)):
                pol_in.reset_session(f"bench_sess_{s_idx:03d}")
            wd_in._sessions.clear()
            for op_idx, ev in enumerate(round_events):
                _dec, tm = wd_in.submit(ev)
                e2e_v = int(tm["e2e_ns"])
                kern_v = int(tm["kernel_ns"])
                enc_v = int(tm.get("encode_ns", 0))
                in_e2e_ns.append(e2e_v)
                in_kernel_ns.append(kern_v)
                raw_samples.append(
                    {
                        "track": "in_process",
                        "concurrent_sessions": int(n_sess),
                        "round": int(r),
                        "op_idx": int(op_idx),
                        "session_id": ev.session_id,
                        "seq": int(ev.seq),
                        "encode_ns": enc_v,
                        "kernel_ns": kern_v,
                        "ipc_ns": 0,
                        "e2e_ns": e2e_v,
                    }
                )
        t_wall_1 = time.perf_counter_ns()
        wall_s = max(1e-9, (t_wall_1 - t_wall_0) / 1e9)
        in_stats = latency_percentiles(in_e2e_ns)
        in_kernel_stats = latency_percentiles(in_kernel_ns)
        in_process_results[key] = {
            "concurrent_sessions": int(n_sess),
            "warmup_ops": int(warmup_ops),
            "rounds": int(rounds),
            "ops_per_round": int(ops_per_round),
            "e2e": in_stats,
            "kernel": in_kernel_stats,
            "ops_per_s": round(len(in_e2e_ns) / wall_s, 2),
            "active_sessions_peak": wd_in.active_session_count(),
            "session_memory_bytes_total": wd_in.session_memory_bytes(),
            "per_session_bytes": pol_in.per_session_footprint_bytes(),
            "single_process_ru_maxrss_mib": round(get_rss_mib(), 3),
        }

        # Track 2: local_ipc (separate subprocess worker)
        with LocalIPCWatchdog(
            csr,
            config=config,
            quantized=True,
            ttl_s=30.0,
            max_sessions=max(64, int(n_sess) * 2),
            repo_root=repo_root,
        ) as wd_ipc:
            for ev in warm_events:
                wd_ipc.submit(ev)
            ipc_e2e_ns: list[int] = []
            ipc_kernel_ns: list[int] = []
            ipc_overhead_ns: list[int] = []
            t_ipc_0 = time.perf_counter_ns()
            for r in range(rounds):
                # Use distinct round session prefixes so each round exercises fresh + active concurrent sessions
                for op_idx, ev in enumerate(round_events):
                    r_ev = ActionEvent(
                        session_id=f"r{r}_{ev.session_id}",
                        seq=ev.seq,
                        task_family=ev.task_family,
                        action_type=ev.action_type,
                        artifact_category=ev.artifact_category,
                        params_signature=ev.params_signature,
                        prev_error_family=ev.prev_error_family,
                        prev_state_hash=ev.prev_state_hash,
                        observable_delta=ev.observable_delta,
                        timestamp_ns=ev.timestamp_ns,
                        deadline_ns=ev.deadline_ns,
                    )
                    _dec, tm = wd_ipc.submit(r_ev)
                    e2e_v = int(tm["e2e_ns"])
                    kern_v = int(tm["kernel_ns"])
                    enc_v = int(tm.get("encode_ns", 0))
                    ipc_v = int(tm.get("ipc_ns", 0))
                    ipc_e2e_ns.append(e2e_v)
                    ipc_kernel_ns.append(kern_v)
                    ipc_overhead_ns.append(ipc_v)
                    raw_samples.append(
                        {
                            "track": "local_ipc",
                            "concurrent_sessions": int(n_sess),
                            "round": int(r),
                            "op_idx": int(op_idx),
                            "session_id": r_ev.session_id,
                            "seq": int(r_ev.seq),
                            "encode_ns": enc_v,
                            "kernel_ns": kern_v,
                            "ipc_ns": ipc_v,
                            "e2e_ns": e2e_v,
                        }
                    )
            t_ipc_1 = time.perf_counter_ns()
            ipc_wall_s = max(1e-9, (t_ipc_1 - t_ipc_0) / 1e9)
            w_stats = wd_ipc.stats()
            tree_mib = get_process_tree_ps_mib()
            local_ipc_results[key] = {
                "concurrent_sessions": int(n_sess),
                "warmup_ops": int(warmup_ops),
                "rounds": int(rounds),
                "ops_per_round": int(ops_per_round),
                "e2e": latency_percentiles(ipc_e2e_ns),
                "kernel": latency_percentiles(ipc_kernel_ns),
                "ipc_overhead": latency_percentiles(ipc_overhead_ns),
                "ops_per_s": round(len(ipc_e2e_ns) / ipc_wall_s, 2),
                "worker_active_sessions": int(w_stats["active_sessions"]),
                "worker_session_memory_bytes": int(w_stats["session_memory_bytes"]),
                "worker_rss_mib": round(float(w_stats["worker_rss_mib"]), 3),
                "process_tree_ps_mib": round(float(tree_mib), 3) if tree_mib is not None else None,
            }

    return {
        "schema_version": "governor_benchmarks_v1",
        "graph_csr_bytes": MBPolicy(csr, encoder=enc, config=config, quantized=True).graph_csr_bytes(),
        "per_session_bytes": MBPolicy(csr, encoder=enc, config=config, quantized=True).per_session_footprint_bytes(),
        "in_process": in_process_results,
        "local_ipc": local_ipc_results,
        "raw_samples": raw_samples,
    }


def _main() -> None:
    parser = argparse.ArgumentParser(description="Mosca MB-GOVERNOR session worker")
    parser.add_argument("--worker", action="store_true", help="Run NDJSON IPC worker loop")
    args = parser.parse_args()
    if args.worker:
        _run_ipc_worker()


if __name__ == "__main__":
    _main()


__all__ = [
    "InProcessWatchdog",
    "LocalIPCWatchdog",
    "run_session_benchmarks",
]
