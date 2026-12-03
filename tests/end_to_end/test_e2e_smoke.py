"""End-to-end smoke pipeline tests (`factory -> wake -> governor -> compare`, `mosca compare`, `--resume`)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from mosca.artifacts import read_json, write_json
from mosca.cli import main as cli_main
from mosca.runner import run_pipeline
from mosca.runtime import find_repo_root


def test_e2e_smoke_pipeline_compare_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = find_repo_root()
    runs_root = tmp_path / "runs"
    run_id = "e2e-smoke-01"

    # 1. Run full smoke sequence: factory -> wake -> governor -> compare
    rc, status = run_pipeline(
        sequence="factory,wake,governor,compare",
        profile="smoke",
        run_id=run_id,
        offline=True,
        repo_root=repo_root,
        runs_root=runs_root,
        use_subprocess=True,
    )
    run_dir = runs_root / run_id
    assert (run_dir / "pipeline_status.json").is_file()
    ps = read_json(run_dir / "pipeline_status.json")
    assert set(ps["stages"].keys()) == {"factory", "wake", "governor", "compare"}

    has_derived = (
        (repo_root / "data" / "derived" / "neurons.parquet").is_file()
        and (repo_root / "data" / "derived" / "edges.parquet").is_file()
    )
    if has_derived:
        assert rc == 0
        assert ps["stages"]["factory"]["execution_status"] == "complete"
        assert ps["stages"]["wake"]["execution_status"] == "complete"
        assert ps["stages"]["governor"]["execution_status"] == "complete"
        assert ps["stages"]["compare"]["execution_status"] == "complete"
    else:
        assert rc == 2

    # Check all 04_compare outputs
    cmp_dir = run_dir / "04_compare"
    for fname in ("decision.md", "scorecard.json", "comparison.csv", "reproducer.md", "stage.json"):
        assert (cmp_dir / fname).is_file(), f"Missing 04_compare/{fname}"

    sc = read_json(cmp_dir / "scorecard.json")
    assert sc["overall_verdict"] in {"recomendado", "candidato provisional", "ninguno califica"}
    assert len(sc["weight_sensitivity"]["scenarios"]) == 6
    with open(cmp_dir / "comparison.csv", "r", encoding="utf-8", newline="") as fh:
        cmp_rows = list(csv.DictReader(fh))
    assert len(cmp_rows) == 3

    # 2. Verify --resume skips all complete stages when fingerprints match
    if has_derived:
        rc_res, st_res = run_pipeline(
            sequence="factory,wake,governor,compare",
            profile="smoke",
            run_id=run_id,
            resume=True,
            offline=True,
            repo_root=repo_root,
            runs_root=runs_root,
            use_subprocess=True,
        )
        assert rc_res == 0
        for st_name in ("factory", "wake", "governor", "compare"):
            assert st_res.stages[st_name]["resumed_skipped"] is True

        # 3. Mutate governor checkpoint config_hash -> skips factory & wake, reruns governor & compare!
        gov_stage_p = run_dir / "03_governor" / "stage.json"
        gov_stage = json.loads(gov_stage_p.read_text(encoding="utf-8"))
        gov_stage["config_hash"] = "mutated_config_hash_for_invalidation"
        write_json(gov_stage_p, gov_stage)

        rc_inv, st_inv = run_pipeline(
            sequence="factory,wake,governor,compare",
            profile="smoke",
            run_id=run_id,
            resume=True,
            offline=True,
            repo_root=repo_root,
            runs_root=runs_root,
            use_subprocess=True,
        )
        assert rc_inv == 0
        assert st_inv.stages["factory"]["resumed_skipped"] is True
        assert st_inv.stages["wake"]["resumed_skipped"] is True
        assert st_inv.stages["governor"]["resumed_skipped"] is False
        assert st_inv.stages["compare"]["resumed_skipped"] is False

    # 4. Verify standalone `mosca compare --run-id ...` CLI command
    fake_root = tmp_path / "cli_root"
    fake_root.mkdir(parents=True, exist_ok=True)
    (fake_root / "configs").symlink_to(repo_root / "configs")
    (fake_root / "src").symlink_to(repo_root / "src")
    (fake_root / "pyproject.toml").symlink_to(repo_root / "pyproject.toml")
    (fake_root / "runs").symlink_to(runs_root)
    if (repo_root / "data").exists():
        (fake_root / "data").symlink_to(repo_root / "data")
    monkeypatch.setattr("mosca.cli.find_repo_root", lambda: fake_root)

    cmp_rc = cli_main(["compare", "--run-id", run_id])
    assert cmp_rc == 0
    assert (cmp_dir / "scorecard.json").is_file()
