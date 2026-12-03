"""Unit & robustness tests for mosca.metrics."""

from __future__ import annotations

import pytest

from mosca.metrics import (
    assess_contrast_verdict,
    balanced_accuracy_score_safe,
    binary_classification_metrics,
    evaluate_rewired_contrast,
    exact_mcnemar_from_preds,
    holm_bonferroni,
    latency_percentiles,
    paired_group_bootstrap_metric,
    paired_group_bootstrap_values,
)


def test_binary_classification_metrics_and_undefined_nulls() -> None:
    y_true = [1, 1, 0, 0]
    y_pred = [1, 0, 0, 0]
    y_score = [0.9, 0.4, 0.2, 0.1]
    res = binary_classification_metrics(y_true, y_pred, y_score)
    assert res["recall"] == pytest.approx(0.5)
    assert res["specificity"] == pytest.approx(1.0)
    assert res["fpr"] == pytest.approx(0.0)
    assert res["balanced_accuracy"] == pytest.approx(0.75)
    assert res["auroc"] == pytest.approx(1.0)
    assert res["auprc"] == pytest.approx(1.0)

    # Single-class edge case -> undefined metrics stay None (never fabricated)
    single_res = binary_classification_metrics([1, 1], [1, 0], [0.8, 0.3])
    assert single_res["specificity"] is None
    assert single_res["fpr"] is None
    assert single_res["balanced_accuracy"] is None
    assert single_res["auroc"] is None


def test_latency_percentiles() -> None:
    empty = latency_percentiles([])
    assert empty["n"] == 0
    assert empty["p95_ms"] is None

    samples = [1_000_000 * i for i in range(1, 101)]  # 1ms .. 100ms
    stats = latency_percentiles(samples)
    assert stats["n"] == 100
    assert stats["p50_ms"] == pytest.approx(50.5)
    assert stats["p95_ms"] == pytest.approx(95.05)


def test_paired_group_bootstrap_deterministic_and_grouped() -> None:
    groups = ["g1", "g1", "g2", "g2", "g3", "g3", "g4", "g4"]
    y_true = [1, 0, 1, 0, 1, 0, 1, 0]
    pred_a = [1, 0, 1, 0, 1, 0, 1, 0]
    pred_b = [0, 0, 1, 1, 0, 1, 1, 1]

    r1 = paired_group_bootstrap_metric(
        groups, y_true, pred_a, pred_b, balanced_accuracy_score_safe, n_resamples=200, seed=12345
    )
    r2 = paired_group_bootstrap_metric(
        groups, y_true, pred_a, pred_b, balanced_accuracy_score_safe, n_resamples=200, seed=12345
    )
    assert r1 == r2
    assert r1["n_groups"] == 4
    assert r1["point_a"] == pytest.approx(1.0)
    assert r1["ci_low"] <= r1["delta"] <= r1["ci_high"]

    v_res = paired_group_bootstrap_values(
        groups,
        [1.0, 1.0, 0.9, 0.9, 0.8, 0.8, 1.0, 1.0],
        [0.5, 0.5, 0.5, 0.5, 0.4, 0.4, 0.6, 0.6],
        n_resamples=200,
        seed=99,
    )
    assert v_res["delta"] > 0.3
    assert v_res["ci_low"] > 0.0


def test_exact_mcnemar_and_holm_bonferroni() -> None:
    y_true = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0]
    pred_a = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0]
    pred_b = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    mc = exact_mcnemar_from_preds(y_true, pred_a, pred_b)
    assert mc["a_only_correct"] == 8
    assert mc["b_only_correct"] == 0
    assert mc["p_value"] == pytest.approx(2 * (0.5**8))

    # Zero discordant pairs -> p = 1.0
    mc_tie = exact_mcnemar_from_preds([1, 0], [1, 0], [1, 0])
    assert mc_tie["p_value"] == pytest.approx(1.0)

    adj = holm_bonferroni([0.01, None, 0.04, 0.03])
    assert adj[1] is None
    assert adj[0] == pytest.approx(0.03)
    assert adj[3] == pytest.approx(0.06)
    assert adj[2] == pytest.approx(0.06)


def test_rewired_contrast_and_inconclusive_verdicts() -> None:
    rewired = evaluate_rewired_contrast(
        ["s1", "s2", "s3", "s4"],
        [0.90, 0.88, 0.92, 0.89],
        {
            "seed_0": [0.60, 0.62, 0.58, 0.61],
            "seed_1": [0.64, 0.61, 0.63, 0.60],
            "seed_2": [0.62, 0.60, 0.65, 0.62],
        },
        n_resamples=200,
        seed=7,
    )
    assert rewired["n_rewire_seeds"] == 3
    assert rewired["delta"] > 0.25

    # Missing/empty cases -> inconclusive
    v_empty = assess_contrast_verdict(
        family_counts={},
        required_families=["looming", "translation"],
        min_family_n=10,
        delta=None,
        ci_low=None,
        ci_high=None,
    )
    assert v_empty.verdict == "inconclusive"
    assert v_empty.n == 0
    assert set(v_empty.missing_families) == {"looming", "translation"}

    # Under-sampled family -> inconclusive
    v_small = assess_contrast_verdict(
        family_counts={"looming": 12, "translation": 4},
        required_families=["looming", "translation"],
        min_family_n=10,
        delta=0.20,
        ci_low=0.05,
        ci_high=0.35,
        merit_margin=0.10,
    )
    assert v_small.verdict == "inconclusive"
    assert v_small.under_sampled_families == {"translation": 4}

    # CI crosses margin -> inconclusive
    v_cross = assess_contrast_verdict(
        family_counts={"looming": 15, "translation": 15},
        required_families=["looming", "translation"],
        min_family_n=10,
        delta=0.12,
        ci_low=-0.02,
        ci_high=0.26,
        merit_margin=0.10,
        ci_floor=0.0,
    )
    assert v_cross.verdict == "inconclusive"

    # Degenerate control -> inconclusive
    v_bad_ctrl = assess_contrast_verdict(
        family_counts={"looming": 15, "translation": 15},
        required_families=["looming", "translation"],
        min_family_n=10,
        delta=0.25,
        ci_low=0.15,
        ci_high=0.35,
        merit_margin=0.10,
        control_valid=False,
    )
    assert v_bad_ctrl.verdict == "inconclusive"

    # Clear pass
    v_pass = assess_contrast_verdict(
        family_counts={"looming": 15, "translation": 15},
        required_families=["looming", "translation"],
        min_family_n=10,
        delta=0.25,
        ci_low=0.12,
        ci_high=0.38,
        merit_margin=0.10,
        ci_floor=0.0,
        control_valid=True,
    )
    assert v_pass.verdict == "passes"
