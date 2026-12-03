"""End-to-end fault-injection test (`--inject-fault factory`) per SPEC §7.0."""

from __future__ import annotations

import csv
from pathlib import Path

from mosca.artifacts import read_json
from mosca.runner import run_pipeline
from mosca.runtime import find_repo_root


def test_inject_fault_factory_preserves_diagnostics_and_continues(tmp_path: Path) -> None:
    repo_root = find_repo_root()
    runs_root = tmp_path / "runs"
    run_id = "e2e-fault-factory"

    exit_code, status = run_pipeline(
        sequence="factory,wake,governor,compare",
        profile="smoke",
        run_id=run_id,
        offline=True,
        inject_fault="factory",
        repo_root=repo_root,
        runs_root=runs_root,
        use_subprocess=True,
    )

    # SPEC §5.2: exit code 2 when any stage is blocked/partial while pipeline completes & persists status
    assert exit_code == 2
    run_dir = runs_root / run_id
    ps = read_json(run_dir / "pipeline_status.json")
    assert ps["exit_code"] == 2
    assert set(ps["stages"].keys()) == {"factory", "wake", "governor", "compare"}

    # 1. Factory diagnostics preserved & marked blocked
    fac_dir = run_dir / "01_factory"
    assert (fac_dir / "error.log").is_file()
    err_txt = (fac_dir / "error.log").read_text(encoding="utf-8")
    assert "Injected fault for stage 'factory'" in err_txt

    fac_stage = read_json(fac_dir / "stage.json")
    assert fac_stage["execution_status"] == "blocked"
    assert fac_stage["technical_verdict"] == "untested"
    assert "injected_fault:factory" in fac_stage["pending_reasons"]
    assert fac_stage["error_log_path"] is not None

    # 2. Automatic continuation through WAKE (with reflex fallback), Governor, and Compare
    wake_stage = read_json(run_dir / "02_wake" / "stage.json")
    assert wake_stage["execution_status"] == "partial"
    dep_ref = read_json(run_dir / "02_wake" / "dependency_reflex.json")
    assert dep_ref["present"] is False
    assert dep_ref["fallback_used"] is True
    assert dep_ref["fallback_mode"] == "visual_fixture"

    gov_stage = read_json(run_dir / "03_governor" / "stage.json")
    assert gov_stage["execution_status"] in {"complete", "partial"}

    cmp_dir = run_dir / "04_compare"
    cmp_stage = read_json(cmp_dir / "stage.json")
    assert cmp_stage["execution_status"] == "complete"
    assert "upstream_factory_blocked" in cmp_stage["pending_reasons"]

    # 3. 04_compare preserves NA for blocked Factory without fabricating any number
    sc = read_json(cmp_dir / "scorecard.json")
    fac_sc = sc["projects"]["factory"]
    assert fac_sc["evidence"]["execution_status"] == "blocked"
    assert fac_sc["evidence"]["holdout_ba"] is None
    assert fac_sc["evidence"]["c99_kernel_fps"] is None
    assert fac_sc["gate"]["gate_tier"] == "fail"
    assert fac_sc["rubric"]["midpoint_imputed"] is False
    assert fac_sc["rubric"]["has_na"] is True
    assert fac_sc["rubric"]["min_score"] == 0.0
    assert fac_sc["rubric"]["max_score"] == 4.0
    for ax_name in ("quality", "wiring", "stability", "reconstruction", "mac_cost"):
        assert fac_sc["rubric"]["axes"][ax_name]["score"] == "NA"

    # Factory-WAKE independence note explicitly captures Factory block vs WAKE novelty independence
    fw_ind = sc["factory_wake_independence"]
    assert fw_ind["factory_execution_status"] == "blocked"
    assert fw_ind["wake_reflex_fallback_used"] is True
    assert "INDEPENDENTLY" in fw_ind["summary"] or fw_ind["wake_novelty_gate_passed_independently"] is not None

    with open(cmp_dir / "comparison.csv", "r", encoding="utf-8", newline="") as fh:
        rows = {r["proyecto"]: r for r in csv.DictReader(fh)}
    fac_row = rows["CONNECTOME-FACTORY"]
    assert fac_row["execution_status"] == "blocked"
    assert fac_row["primary_metric_value"] == "NA"
    assert fac_row["rewired_delta"] == "NA"
    assert fac_row["p95_ms"] == "NA"
    assert fac_row["rss_mib"] == "NA"
    assert fac_row["replays_ok"] == "NA"

    dec_md = (cmp_dir / "decision.md").read_text(encoding="utf-8")
    assert "Independencia Factory" in dec_md
    assert "CONNECTOME-FACTORY" in dec_md
    assert "DROSOPHILA-WAKE" in dec_md
    assert "MB-GOVERNOR" in dec_md
