"""Unit tests for governor trace dataset split audit and real local bounded toy tasks."""

from __future__ import annotations

import mosca.data.normalize  # noqa: F401
from mosca.graphs.csr import build_csr_from_bundle
from mosca.graphs.schema import build_mb_fixture_graph
from mosca.governor.policies import MBPolicyConfig, calibrate_threshold_on_cal, make_policy
from mosca.governor.schema import ActionEventEncoder
from mosca.governor.tasks import (
    TRACE_FAMILIES,
    build_toy_task_specs,
    generate_governor_dataset,
    run_toy_task_closed_loop,
    run_toy_task_open_loop,
)
from mosca.seeds import audit_split_cases


def test_zero_cross_split_template_leakage_smoke_and_standard() -> None:
    for profile, expected_counts in (
        ("smoke", {"calibration": 16, "holdout": 24, "stress": 12}),
        ("standard", {"calibration": 120, "holdout": 360, "stress": 80}),
    ):
        ds = generate_governor_dataset(master_seed=20261203, profile=profile)
        for sp, exp_n in expected_counts.items():
            assert len(ds[sp]) == exp_n

        cases = [ep.case.to_dict() for sp in ("calibration", "holdout", "stress") for ep in ds[sp]]
        audit = audit_split_cases(cases)
        assert audit.passed is True
        assert audit.asset_hash_collisions == []
        assert audit.template_family_overlaps == []
        assert audit.near_duplicate_collisions == []

        hold_fams = {ep.case.family for ep in ds["holdout"]}
        assert hold_fams == set(TRACE_FAMILIES)

        if profile == "standard":
            # >= 6 distinct templates per family in holdout
            for fam in TRACE_FAMILIES:
                tpls = {ep.case.template_id for ep in ds["holdout"] if ep.case.family == fam}
                assert len(tpls) >= 6


def test_real_toy_tasks_open_and_closed_loop() -> None:
    bundle = build_mb_fixture_graph(seed=42, cache_namespace="mb_governor_v1")
    csr = build_csr_from_bundle(bundle)
    enc = ActionEventEncoder(seed=42)
    ds = generate_governor_dataset(master_seed=42, profile="smoke")
    cal = calibrate_threshold_on_cal(
        lambda th: make_policy("mb_q10", csr=csr, encoder=enc, threshold=th, seed=42),
        ds["calibration"],
        target_fpr=0.05,
    )
    cfg = MBPolicyConfig(pause_threshold=cal["threshold"], seed=42)

    specs = build_toy_task_specs(master_seed=42, count=6)
    assert {s.task_type for s in specs} == {"record_sort", "csv_transform", "expr_parser"}

    for sp in specs:
        pol_open = make_policy("mb_q10", csr=csr, encoder=enc, threshold=cal["threshold"], config=cfg)
        pol_closed = make_policy("mb_q10", csr=csr, encoder=enc, threshold=cal["threshold"], config=cfg)
        res_open = run_toy_task_open_loop(sp, pol_open, policy_name="mb_q10")
        res_closed = run_toy_task_closed_loop(sp, pol_closed, policy_name="mb_q10")
        res_none = run_toy_task_closed_loop(sp, None, policy_name="no_governor")

        if sp.mode == "productive":
            assert res_open.goal_achieved is True
            assert res_closed.goal_achieved is True
            assert res_closed.false_pause is False
            assert res_none.goal_achieved is True
        else:
            assert res_none.goal_achieved is False
            assert res_open.correct_pause is True
            assert res_closed.correct_pause is True
            # Closed-loop intervention stops early and wastes fewer steps than no_governor
            assert res_closed.steps_executed < res_none.steps_executed
            assert res_closed.wasted_steps < res_none.wasted_steps
