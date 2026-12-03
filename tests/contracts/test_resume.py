"""Contract & negative tests for `--resume`, RunLock, and timeout/heartbeat supervision."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from mosca.artifacts import write_json
from mosca.runner import run_command_with_timeout, run_pipeline
from mosca.runtime import RunLock, find_repo_root


def _install_fake_stages(monkeypatch: pytest.MonkeyPatch, call_log: list[str], *, fail_stage: str | None = None) -> None:
    """Register lightweight in-memory stage modules in sys.modules for contract testing."""
    for pkg in ("mosca.factory", "mosca.wake", "mosca.governor", "mosca.compare"):
        if pkg not in sys.modules:
            pkg_mod = types.ModuleType(pkg)
            monkeypatch.setitem(sys.modules, pkg, pkg_mod)

    def _make_stage(name: str, mod_name: str):
        mod = types.ModuleType(mod_name)

        def run_stage(ctx):
            call_log.append(name)
            if fail_stage == name:
                raise RuntimeError(f"boom in {name}")
            if name == "factory":
                write_json(ctx.stage_dir / "shared_reflex.json", {"version": 1, "calls": len(call_log)})
            return {
                "execution_status": "complete",
                "technical_verdict": "passes",
                "metrics_summary": {"calls": len(call_log)},
                "pending_reasons": [],
            }

        mod.run_stage = run_stage  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, mod_name, mod)

    _make_stage("factory", "mosca.factory.eval")
    _make_stage("wake", "mosca.wake.eval")
    _make_stage("governor", "mosca.governor.eval")
    _make_stage("compare", "mosca.compare.report")


def test_resume_skips_valid_and_invalidates_incompatible_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    _install_fake_stages(monkeypatch, calls)
    runs_root = tmp_path / "runs"
    repo_root = find_repo_root()

    # 1. Clean initial run
    rc1, st1 = run_pipeline(
        sequence="factory,wake,governor",
        profile="smoke",
        run_id="resume-run",
        offline=True,
        repo_root=repo_root,
        runs_root=runs_root,
        use_subprocess=False,
    )
    assert rc1 == 0
    assert calls == ["factory", "wake", "governor"]
    assert st1.stages["wake"]["resumed_skipped"] is False

    # 2. Resume with identical fingerprints -> skips all 3
    calls.clear()
    rc2, st2 = run_pipeline(
        sequence="factory,wake,governor",
        profile="smoke",
        run_id="resume-run",
        resume=True,
        offline=True,
        repo_root=repo_root,
        runs_root=runs_root,
        use_subprocess=False,
    )
    assert rc2 == 0
    assert calls == []
    assert all(st2.stages[s]["resumed_skipped"] is True for s in ("factory", "wake", "governor"))

    # 3. Negative test: incompatible config_hash on wake -> reruns wake & downstream governor, keeps factory skipped!
    wake_stage_path = runs_root / "resume-run" / "02_wake" / "stage.json"
    wake_stage = __import__("json").loads(wake_stage_path.read_text(encoding="utf-8"))
    wake_stage["config_hash"] = "incompatible_hash_0000"
    write_json(wake_stage_path, wake_stage)

    calls.clear()
    rc3, st3 = run_pipeline(
        sequence="factory,wake,governor",
        profile="smoke",
        run_id="resume-run",
        resume=True,
        offline=True,
        repo_root=repo_root,
        runs_root=runs_root,
        use_subprocess=False,
    )
    assert rc3 == 0
    assert calls == ["wake", "governor"]
    assert st3.stages["factory"]["resumed_skipped"] is True
    assert st3.stages["wake"]["resumed_skipped"] is False
    assert st3.stages["governor"]["resumed_skipped"] is False

    # 4. Negative test: upstream shared_reflex.json modified -> invalidates wake & governor
    write_json(runs_root / "resume-run" / "01_factory" / "shared_reflex.json", {"version": 2})
    calls.clear()
    rc4, st4 = run_pipeline(
        sequence="factory,wake,governor",
        profile="smoke",
        run_id="resume-run",
        resume=True,
        offline=True,
        repo_root=repo_root,
        runs_root=runs_root,
        use_subprocess=False,
    )
    assert rc4 == 0
    assert calls == ["wake", "governor"]
    assert st4.stages["factory"]["resumed_skipped"] is True

    # 5. Negative test: schema-corrupt stage.json -> invalidates & reruns that stage cleanly
    write_json(runs_root / "resume-run" / "03_governor" / "stage.json", {"bad_schema": True})
    calls.clear()
    rc5, st5 = run_pipeline(
        sequence="factory,wake,governor",
        profile="smoke",
        run_id="resume-run",
        resume=True,
        offline=True,
        repo_root=repo_root,
        runs_root=runs_root,
        use_subprocess=False,
    )
    assert rc5 == 0
    assert calls == ["governor"]


def test_corrupt_pipeline_status_on_resume_and_runlock_contention(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_dir = runs_root / "corrupt-run"
    run_dir.mkdir(parents=True)
    (run_dir / "pipeline_status.json").write_text("{broken json", encoding="utf-8")

    rc_corrupt, _ = run_pipeline(
        sequence="factory",
        profile="smoke",
        run_id="corrupt-run",
        resume=True,
        offline=True,
        repo_root=find_repo_root(),
        runs_root=runs_root,
        use_subprocess=False,
    )
    assert rc_corrupt == 1

    # Active RunLock held by another handle -> exit code 1
    lock_run_dir = runs_root / "locked-run"
    lock_run_dir.mkdir(parents=True)
    held = RunLock(lock_run_dir / ".run.lock")
    held.acquire()
    try:
        rc_locked, _ = run_pipeline(
            sequence="factory",
            profile="smoke",
            run_id="locked-run",
            offline=True,
            repo_root=find_repo_root(),
            runs_root=runs_root,
            use_subprocess=False,
        )
        assert rc_locked == 1
    finally:
        held.release()


def test_timeout_sigterm_to_sigkill_and_heartbeat(tmp_path: Path) -> None:
    hb_path = tmp_path / "heartbeat.json"
    # Spawn a process that traps SIGTERM and sleeps, forcing SIGKILL escalation
    script = "import signal, time; signal.signal(signal.SIGTERM, lambda *a: None); time.sleep(30)"
    _rc, timed_out, _out, _err = run_command_with_timeout(
        [sys.executable, "-c", script],
        timeout_s=0.3,
        grace_s=0.3,
        heartbeat_path=hb_path,
        heartbeat_interval_s=0.1,
        run_id="hb-test",
        stage="factory",
    )
    assert timed_out is True
    assert hb_path.is_file()
    hb = __import__("json").loads(hb_path.read_text(encoding="utf-8"))
    assert hb["stage"] == "factory"
    assert hb["state"] == "timeout_sigkill"
