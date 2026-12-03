"""Integration tests for Phase E1 / E10 decoupled demo viewer, determinism, and connection-loss recovery."""

from __future__ import annotations

import ast
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

import mosca.data.normalize  # noqa: F401
from mosca.cli import main as cli_main
from mosca.governor.policies import MBPolicyConfig
from mosca.governor.sessions import LocalIPCWatchdog
from mosca.graphs.csr import build_csr_from_bundle
from mosca.graphs.schema import build_mb_fixture_graph
from mosca.runtime import find_repo_root
from mosca.warehouse.demo_viewer import (
    export_html_viewer,
    load_replay_frames,
    play_console_replay,
    render_ascii_frame,
)
from mosca.warehouse.engine import WarehouseSimulator
from mosca.warehouse.evaluate import build_warehouse_report, run_warehouse_eval
from mosca.warehouse.scenario import generate_warehouse_scenario
from mosca.warehouse.telemetry import WarehouseObservation, observation_to_action_event


@pytest.fixture(scope="module")
def smoke_replays_bundle(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Generate real decoupled smoke replays once for E10 tests."""
    root = find_repo_root()
    base_tmp = tmp_path_factory.mktemp("e10_smoke")
    runs_root = base_tmp / "runs"
    run_id = "e10-smoke-01"
    run_warehouse_eval(
        profile="smoke",
        run_id=run_id,
        offline=True,
        repo_root=root,
        runs_root=runs_root,
    )
    build_warehouse_report(
        run_id=run_id,
        profile="smoke",
        repo_root=root,
        runs_root=runs_root,
    )
    run_dir = runs_root / run_id
    replays_dir = run_dir / "replays"
    return {
        "run_dir": run_dir,
        "solved_deadlock": replays_dir / "solved_deadlock.jsonl",
        "legitimate_wait": replays_dir / "legitimate_wait.jsonl",
        "failure_case": replays_dir / "failure_case.jsonl",
    }


def test_e10_demo_viewer_ast_and_runtime_import_isolation() -> None:
    """Verify `demo_viewer.py` imports zero simulator, planner, scenario, oracle, or RNG modules."""
    root = find_repo_root()
    viewer_path = root / "src" / "mosca" / "warehouse" / "demo_viewer.py"
    tree = ast.parse(viewer_path.read_text(encoding="utf-8"), filename=str(viewer_path))

    forbidden_prefixes = (
        "mosca.warehouse.engine",
        "mosca.warehouse.planner",
        "mosca.warehouse.scenario",
        "mosca.warehouse.evaluate",
        "mosca.warehouse.telemetry",
        "mosca.warehouse.intervention",
        "mosca.warehouse.oracle",
        "mosca.governor",
        "numpy",
        "random",
    )
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            imported.append(mod)

    for mod in imported:
        for bad in forbidden_prefixes:
            assert not (mod == bad or mod.startswith(bad + ".")), f"Forbidden import in demo_viewer.py: {mod}"

    # Verify in a clean Python subprocess that loading demo_viewer standalone loads zero simulator or RNG modules
    probe_code = (
        "import importlib.util, json, sys\n"
        f"spec = importlib.util.spec_from_file_location('demo_viewer_isolated', {str(viewer_path)!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "loaded_mosca = sorted(m for m in sys.modules if m.startswith('mosca') or m in ('numpy', 'random'))\n"
        "print(json.dumps(loaded_mosca))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        capture_output=True,
        text=True,
        check=True,
    )
    loaded_wh = json.loads(proc.stdout.strip())
    assert loaded_wh == []


def test_e10_console_playback_and_html_export_on_three_replays(
    smoke_replays_bundle: dict[str, Path], tmp_path: Path
) -> None:
    """Verify decoupled console playback and zero-CDN standalone HTML export for all 3 replays."""
    for kind in ("solved_deadlock", "legitimate_wait", "failure_case"):
        rpath = smoke_replays_bundle[kind]
        assert rpath.is_file()
        frames = load_replay_frames(rpath)
        assert len(frames) > 0

        ascii_out = render_ascii_frame(frames[0], comparative=True)
        assert "P3 (MB-GOVERNOR)" in ascii_out
        assert "Comparator (" in ascii_out
        assert f"[{frames[0]['decision_source']}]" in ascii_out

        buf = io.StringIO()
        summary = play_console_replay(rpath, speed=8.0, stream=buf)
        assert summary["frames_played"] == len(frames)
        assert summary["replay_kind"] == kind
        assert summary["decision_source"] == "Mac"
        assert summary["p3_final"]["committed_collisions"] == 0
        assert summary["comparator_final"]["committed_collisions"] == 0
        assert summary["p3_final"]["orders_emitted"] == (
            summary["p3_final"]["orders_completed"]
            + summary["p3_final"]["orders_pending"]
            + int(frames[-1]["arms"]["P3"]["orders_cancelled"])
        )
        if kind == "solved_deadlock":
            assert summary["p3_final"]["interventions_authorized"] > 0
            p3_states = [ev["state"] for ev in summary["p3_recovery_timeline"]]
            assert "detected" in p3_states
            assert "intervention_authorized" in p3_states
            assert "recovered" in p3_states
            idx_det = p3_states.index("detected")
            idx_auth = next(i for i, st in enumerate(p3_states) if i > idx_det and st == "intervention_authorized")
            idx_rec = next(i for i, st in enumerate(p3_states) if i > idx_auth and st == "recovered")
            assert idx_det < idx_auth < idx_rec
        elif kind == "legitimate_wait":
            assert summary["p3_final"]["interventions_authorized"] == 0

    out_html = tmp_path / "demo" / "index.html"
    exported = export_html_viewer(
        {
            "solved_deadlock": smoke_replays_bundle["solved_deadlock"],
            "legitimate_wait": smoke_replays_bundle["legitimate_wait"],
            "failure_case": smoke_replays_bundle["failure_case"],
        },
        out_html,
    )
    assert exported.is_file()
    html_text = exported.read_text(encoding="utf-8")

    # Zero external CDN or remote HTTP dependencies
    assert "http://" not in html_text
    assert "https://" not in html_text
    assert "cdn." not in html_text

    # Contains all 3 replays, controls, split-screen, timeline, badges, and aggregate metrics
    for token in (
        "solved_deadlock",
        "legitimate_wait",
        "failure_case",
        "btn-play",
        "btn-back",
        "btn-fwd",
        "btn-reset",
        "tick-slider",
        "speed-slider",
        "canvas-p3",
        "canvas-cmp",
        "decision_source",
        "hardware: untested",
        "no_uno_q_device_attached",
        "P3 — MB-GOVERNOR",
        "fmtNum",
        "Number.isFinite",
    ):
        assert token in html_text

    # Also verify null estimate/CI fields are preserved as null (rendered as "NA" by fmtNum, never 0.0000)
    null_html = tmp_path / "demo" / "null_check.html"
    export_html_viewer(
        smoke_replays_bundle["solved_deadlock"],
        null_html,
        summary_metrics={
            "hardware": "untested",
            "hardware_reason": "no_uno_q_device_attached",
            "h2": {"estimate": None, "ci_low": None, "ci_high": None, "verdict": "inconclusive"},
        },
    )
    null_text = null_html.read_text(encoding="utf-8")
    assert '"estimate":null,"ci_low":null,"ci_high":null' in null_text


def test_e10_ten_deterministic_replay_repetitions(smoke_replays_bundle: dict[str, Path]) -> None:
    """Verify 10 deterministic repetitions (across varying playback speeds) produce byte-identical output."""
    rpath = smoke_replays_bundle["solved_deadlock"]
    speeds = (0.5, 1.0, 2.0, 4.0, 8.0, 1.0, 2.0, 4.0, 8.0, 0.5)
    baseline_summary: dict | None = None
    baseline_rendered: str | None = None

    for spd in speeds:
        buf = io.StringIO()
        summary = play_console_replay(rpath, speed=spd, stream=buf)
        rendered = buf.getvalue()
        if baseline_summary is None:
            baseline_summary = summary
            baseline_rendered = rendered
        else:
            assert summary == baseline_summary
            assert rendered == baseline_rendered


def test_e10_controlled_connection_loss_recovery_and_base_fallback() -> None:
    """Simulate IPC transport disconnect/reconnect & worker drop: fallback to base coordination, preserve invariants."""
    root = find_repo_root()
    bundle = build_mb_fixture_graph(seed=20261203, cache_namespace="mb_governor_v1")
    csr = build_csr_from_bundle(bundle)
    cfg = MBPolicyConfig(pause_threshold=0.55, seed=20261203)

    scenario = generate_warehouse_scenario(
        world_id="e10_conn_loss",
        split="replay",
        family="two_robot_crossing",
        topology="crossing_hub",
        load_tier="high",
        grid_size=16,
        n_robots=6,
        horizon_ticks=40,
        warmup_ticks=2,
        master_seed=20261203,
    )

    class _DisconnectAwareIPCAdapter:
        """Supervisor adapter speaking to `LocalIPCWatchdog` with controlled disconnect/reconnect fallback."""

        def __init__(self, ipc_watchdog: LocalIPCWatchdog) -> None:
            self.ipc = ipc_watchdog
            self.disconnect_events: list[dict[str, object]] = []
            self._loss_injected = False
            self._restored = False

        def reset_session(self, session_id: str) -> None:
            pass

        def step_with_score(self, ev):  # type: ignore[no-untyped-def]
            # Inject controlled transport loss at seq 8, then restore at seq 14
            if ev.seq >= 8 and not self._loss_injected:
                self._loss_injected = True
                self.ipc.set_transport_loss(True)
                self.disconnect_events.append({"seq": int(ev.seq), "event": "disconnect_injected"})
            elif ev.seq >= 14 and not self._restored:
                self._restored = True
                self.ipc.set_transport_loss(False)
                drained = self.ipc.drain_retry_queue()
                self.disconnect_events.append(
                    {"seq": int(ev.seq), "event": "reconnected_drained", "drained_count": len(drained)}
                )

            dec, _ = self.ipc.submit(ev)
            if dec.reason == "error_review_transport_loss_queued":
                self.disconnect_events.append(
                    {"seq": int(ev.seq), "session_id": ev.session_id, "fallback": "base_coordination"}
                )
                return dec, 0.0
            return dec, float(dec.novelty_score or 0.0)

    with LocalIPCWatchdog(csr, config=cfg, quantized=True, ttl_s=10.0, repo_root=root) as ipc:
        adapter = _DisconnectAwareIPCAdapter(ipc)
        sim = WarehouseSimulator(
            scenario,
            arm="P3",
            policy=adapter,
            policy_name="ipc_mb_q10",
        )
        res = sim.run()

        # Verify simulator invariants held throughout disconnect and recovery
        assert res.committed_collisions == 0
        assert res.orders_emitted == (
            res.orders_completed + res.orders_cancelled + res.orders_pending
        )
        assert any(d.get("event") == "disconnect_injected" for d in adapter.disconnect_events)
        assert any(d.get("fallback") == "base_coordination" for d in adapter.disconnect_events)
        assert any(d.get("event") == "reconnected_drained" and int(d.get("drained_count", 0)) > 0 for d in adapter.disconnect_events)

        events = ipc.drain_events()
        reasons = {str(e.get("reason")) for e in events}
        assert "simulated_transport_loss_enabled" in reasons
        assert "transport_loss_queued_locally" in reasons
        assert "transport_restored" in reasons

        # Also verify worker restart + snapshot/resume preserves session continuity
        first_rid = scenario.robots[0].robot_id
        target_sid = f"{first_rid}@e0"
        snap = ipc.snapshot_session(target_sid)
        with LocalIPCWatchdog(csr, config=cfg, quantized=True, ttl_s=10.0, repo_root=root) as ipc2:
            ipc2.resume_session(snap)
            resumed_ev = observation_to_action_event(
                WarehouseObservation(
                    tick=99,
                    robot_id=first_rid,
                    session_epoch=0,
                    active_goal="drop:2,4",
                    zone_id="zone_hub",
                    order_phase="to_drop",
                    est_distance_delta=0.0,
                    service_progress=0.0,
                    ticks_since_progress=5,
                    move_attempt="WAIT",
                    block_reason="occupied",
                    reservation_age=5,
                    local_neighbors=(),
                    legitimate_wait=False,
                    seq=99,
                    active_sessions=2,
                )
            )
            dec_after, _ = ipc2.submit(resumed_ev)
            assert dec_after.session_id == target_sid
            assert dec_after.seq == 99


def test_e10_cli_warehouse_demo_invocation(
    capsys, smoke_replays_bundle: dict[str, Path], tmp_path: Path
) -> None:
    """Verify `mosca warehouse demo --replay ... --speed ... --export-html ...` CLI works end-to-end."""
    out_html = tmp_path / "cli_demo" / "index.html"
    rc = cli_main(
        [
            "warehouse",
            "demo",
            "--replay",
            str(smoke_replays_bundle["solved_deadlock"]),
            "--speed",
            "4.0",
            "--export-html",
            str(out_html),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert out_html.is_file()
    # Top-level JSON summary printed by cli.py starts at "\n{\n"
    json_start = captured.out.rfind("\n{\n")
    if json_start < 0:
        json_start = captured.out.find("{")
    assert json_start >= 0
    payload = json.loads(captured.out[json_start:])
    assert payload["replay_kind"] == "solved_deadlock"
    assert payload["exported_html"] == str(out_html)
    assert payload["frames_played"] > 0
