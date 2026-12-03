"""Contract tests for `mosca doctor` and `env.json`."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from mosca.artifacts import EnvReport, read_json
from mosca.doctor import _synthetic_visual_fixture_eval, run_determinism_smoke_check, run_doctor


def test_doctor_smoke_offline_writes_valid_env_json(tmp_path: Path) -> None:
    out_path = tmp_path / "00_env" / "env.json"
    report = run_doctor(profile="smoke", offline=True, out_path=out_path)
    assert out_path.is_file()
    raw = read_json(out_path)
    parsed = EnvReport.from_dict(raw)
    assert parsed.python_version.startswith("3.11.")
    assert parsed.opencv_threads == 1
    assert parsed.network_ok is None
    assert parsed.determinism_check_passed is True
    assert parsed.uv_lock_sha256 is not None and len(parsed.uv_lock_sha256) == 64
    assert report.blas_info["thread_env"]["OMP_NUM_THREADS"] == "1"


def test_doctor_determinism_fixture_matches_reference() -> None:
    fixtures_dir = Path(__file__).resolve().parents[1] / "fixtures"
    ref = json.loads((fixtures_dir / "sample_doctor_ref.json").read_text(encoding="utf-8"))
    out = _synthetic_visual_fixture_eval(master_seed=ref["master_seed"])
    assert out["decision"] == ref["expected_decision"]
    assert out["seed"] == ref["expected_seed"]
    assert run_determinism_smoke_check(master_seed=ref["master_seed"]) is True


def test_cli_doctor_subprocess(tmp_path: Path) -> None:
    out_path = tmp_path / "env.json"
    proc = subprocess.run(
        [sys.executable, "-m", "mosca", "doctor", "--profile", "smoke", "--offline", "--out", str(out_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["determinism_check_passed"] is True
