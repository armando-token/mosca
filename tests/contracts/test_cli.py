"""Contract tests for `mosca` CLI, exit codes, lazy dispatch, and fault injection."""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from mosca.artifacts import read_json
from mosca.cli import main as cli_main
from mosca.runner import run_pipeline
from mosca.runtime import find_repo_root


def test_help_and_invalid_args() -> None:
    proc_help = subprocess.run(
        [sys.executable, "-m", "mosca", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_help.returncode == 0
    assert "Examples:" in proc_help.stdout
    assert "doctor" in proc_help.stdout
    assert "data" in proc_help.stdout
    assert "run" in proc_help.stdout
    assert "compare" in proc_help.stdout

    proc_bad = subprocess.run(
        [sys.executable, "-m", "mosca", "run", "--profile", "invalid_profile"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad.returncode == 1


def test_lazy_data_commands_without_m1(capsys, monkeypatch: pytest.MonkeyPatch) -> None:
    # Simulate M1 modules absent so the lazy-dispatch contract stays valid with or without M1 installed.
    real_import = importlib.import_module

    def fake_import(name: str, package: str | None = None):
        if name in {"mosca.data.fetch", "mosca.data.inspect"}:
            raise ModuleNotFoundError(f"Simulated missing module: {name}", name=name)
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import)

    rc_fetch = cli_main(["data", "fetch", "--sources", "flywire-lite", "--offline"])
    out_fetch = json.loads(capsys.readouterr().out)
    assert rc_fetch == 2
    assert out_fetch["execution_status"] == "blocked"
    assert out_fetch["reason"] == "missing_stage_implementation"

    rc_inspect = cli_main(["data", "inspect", "--sources", "flywire-lite"])
    out_inspect = json.loads(capsys.readouterr().out)
    assert rc_inspect == 2
    assert out_inspect["execution_status"] == "blocked"
    assert out_inspect["reason"] == "missing_stage_implementation"


def test_runner_lazy_dispatch_and_fault_injection(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    exit_code, status = run_pipeline(
        sequence="factory,wake,governor",
        profile="smoke",
        run_id="m0-fault-test",
        offline=True,
        inject_fault="factory",
        repo_root=find_repo_root(),
        runs_root=runs_root,
        use_subprocess=False,
    )
    # Blocked stages -> exit code 2, pipeline_status.json and error.log persisted, progression continued
    assert exit_code == 2
    assert status.overall_execution_status == "partial_or_blocked"
    assert set(status.stages.keys()) == {"factory", "wake", "governor"}

    factory_dir = runs_root / "m0-fault-test" / "01_factory"
    assert (factory_dir / "error.log").is_file()
    factory_stage = read_json(factory_dir / "stage.json")
    assert factory_stage["execution_status"] == "blocked"
    assert "injected_fault:factory" in factory_stage["pending_reasons"]

    # Automatic progression continued to wake and governor
    for folder in ("02_wake", "03_governor"):
        st = read_json(runs_root / "m0-fault-test" / folder / "stage.json")
        assert st["execution_status"] in {"complete", "partial", "blocked"}

    ps_disk = read_json(runs_root / "m0-fault-test" / "pipeline_status.json")
    assert ps_disk["exit_code"] == 2
    assert ps_disk["active_lock_pid"] is None
