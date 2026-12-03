"""Unit tests for leak-free ActionEventEncoder (M01)."""

from __future__ import annotations

import numpy as np

from mosca.artifacts import ActionEvent
from mosca.governor.schema import (
    EVENT_FEATURE_DIM,
    ActionEventEncoder,
    audit_encoder_no_leakage,
    normalize_params_signature,
)


def test_encoder_no_id_or_oracle_leakage() -> None:
    enc = ActionEventEncoder()
    base = {
        "session_id": "sess_001",
        "seq": 5,
        "task_family": "record_sort",
        "action_type": "apply_comparator",
        "artifact_category": "python_module",
        "params_signature": "key=score; order=asc; nonce=11",
        "prev_error_family": "OrderViolation",
        "prev_state_hash": "abc123def456",
        "observable_delta": 0.0,
        "timestamp_ns": 100_000,
        "deadline_ns": 200_000,
        "seed": 11111,
        "template_id": "tpl_holdout_01",
        "stalled": True,
        "productive_steps_remaining": 0,
        "case_id": "case_1",
        "truth_episode_id": "ep_1",
    }
    v0 = enc.encode(base)
    assert v0.shape == (EVENT_FEATURE_DIM,)
    assert v0.dtype == np.float32
    assert np.all(np.isfinite(v0))

    mutated = dict(base)
    mutated.update(
        {
            "session_id": "completely_different_session_999",
            "seq": 999,
            "timestamp_ns": 999_999_999,
            "deadline_ns": 888_888_888,
            "seed": 999999999,
            "template_id": "tpl_other_99",
            "stalled": False,
            "productive_steps_remaining": 25,
            "case_id": "case_999",
            "truth_episode_id": "ep_999",
        }
    )
    v1 = enc.encode(mutated)
    assert np.array_equal(v0, v1)


def test_encoder_rename_invariance_sequence() -> None:
    enc = ActionEventEncoder()
    seq_a = [
        ActionEvent(
            session_id="alpha",
            seq=i,
            task_family="csv_transform",
            action_type="strip_whitespace" if i == 0 else "normalize_dates",
            artifact_category="csv_table",
            params_signature=f"col=c{i}; nonce={i * 7}",
            prev_error_family="none" if i == 0 else "DateSlashFormat",
            prev_state_hash=f"st_{i}",
            observable_delta=0.25 if i > 0 else 0.0,
            timestamp_ns=1000 + i * 100,
            deadline_ns=2000 + i * 100,
        )
        for i in range(4)
    ]
    seq_b = [
        ActionEvent(**{**ev.to_dict(), "session_id": "omega_renamed"})
        for ev in seq_a
    ]
    arr_a = enc.encode_sequence(seq_a)
    arr_b = enc.encode_sequence(seq_b)
    assert arr_a.shape == (4, EVENT_FEATURE_DIM)
    assert arr_a.dtype == np.float32
    assert np.array_equal(arr_a, arr_b)


def test_encoder_missing_and_nonfinite_fields() -> None:
    enc = ActionEventEncoder()
    for bad_delta in (None, float("nan"), float("inf"), float("-inf")):
        ev = {
            "task_family": "",
            "action_type": None,
            "artifact_category": "",
            "params_signature": None,
            "prev_error_family": "",
            "prev_state_hash": None,
            "observable_delta": bad_delta,
        }
        v = enc.encode(ev)
        assert v.shape == (EVENT_FEATURE_DIM,)
        assert v.dtype == np.float32
        assert bool(np.all(np.isfinite(v)))
        assert float(v[52]) == 1.0  # missing/non-finite progress bin


def test_encoder_cosmetic_vs_semantic_variations() -> None:
    assert normalize_params_signature("order=asc; nonce=12; ts=99 #cosmetic") == normalize_params_signature(
        "nonce=888; order=asc; jitter=0.1"
    )
    enc = ActionEventEncoder()
    ev_base = {
        "task_family": "expr_parser",
        "action_type": "fix_precedence",
        "artifact_category": "parser_rules",
        "params_signature": "mul_higher=true; nonce=10; ts=100 #noise",
        "prev_error_family": "PrecedenceError",
        "prev_state_hash": "st_1",
        "observable_delta": 0.0,
    }
    ev_cosmetic = {
        **ev_base,
        "params_signature": "mul_higher=true; nonce=99999; jitter=0.05; ts=500 #other",
    }
    ev_semantic = {
        **ev_base,
        "params_signature": "mul_higher=false; support_parens=true",
        "observable_delta": 0.35,
    }
    vb = enc.encode(ev_base)
    vc = enc.encode(ev_cosmetic)
    vs = enc.encode(ev_semantic)
    assert np.array_equal(vb, vc)
    assert float(np.linalg.norm(vb - vs)) > 0.3


def test_audit_encoder_no_leakage_passes() -> None:
    report = audit_encoder_no_leakage(ActionEventEncoder())
    assert report["passed"] is True
    assert report["collision_rate_200"] == 0.0
    assert report["rename_invariance_max_diff"] == 0.0
    assert report["oracle_exclusion_max_diff"] == 0.0
