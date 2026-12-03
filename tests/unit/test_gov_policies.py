"""Unit tests for MBPolicy (float64 & Q10/Q9 CSR), baselines, rewired & ablation controls."""

from __future__ import annotations

import numpy as np

import mosca.data.normalize  # noqa: F401
from mosca.artifacts import ActionEvent
from mosca.graphs.csr import build_csr_from_bundle
from mosca.graphs.schema import build_mb_fixture_graph
from mosca.governor.policies import (
    ALL_BASELINE_POLICIES,
    MBPolicy,
    MBPolicyConfig,
    build_rewired_mb_control,
    calibrate_threshold_on_cal,
    make_policy,
    q_mul_trunc,
    score_episode,
)
from mosca.governor.schema import ActionEventEncoder
from mosca.governor.tasks import generate_governor_dataset


def test_q_mul_trunc_signed_semantics() -> None:
    assert q_mul_trunc(1024, 512, 10) == 512
    assert q_mul_trunc(-1024, 512, 10) == -512
    # Truncation toward zero on negative non-multiple
    assert q_mul_trunc(-3, 512, 10) == -1
    assert q_mul_trunc(0, 999, 10) == 0


def test_mb_float_vs_fixed_q10_q9_parity_and_determinism() -> None:
    bundle = build_mb_fixture_graph(seed=123, cache_namespace="mb_governor_v1")
    csr = build_csr_from_bundle(bundle)
    enc = ActionEventEncoder(seed=123)
    ds = generate_governor_dataset(master_seed=123, profile="smoke")
    cal_eps = ds["calibration"]
    hold_eps = ds["holdout"]

    cal = calibrate_threshold_on_cal(
        lambda th: make_policy("mb_q10", csr=csr, encoder=enc, threshold=th, seed=123),
        cal_eps,
        target_fpr=0.05,
    )
    cfg = MBPolicyConfig(pause_threshold=cal["threshold"], seed=123)
    pol_f = MBPolicy(csr, encoder=enc, config=cfg, quantized=False)
    pol_q1 = MBPolicy(csr, encoder=enc, config=cfg, quantized=True)
    pol_q2 = MBPolicy(csr, encoder=enc, config=cfg, quantized=True)

    assert pol_q1.graph_csr_bytes() > 0
    assert pol_q1.per_session_footprint_bytes() > 0

    ep_agree = 0
    for ep in hold_eps:
        of = score_episode(pol_f, ep.events)
        oq1 = score_episode(pol_q1, ep.events)
        oq2 = score_episode(pol_q2, ep.events)
        # 100% deterministic quantized reference parity
        assert oq1["decisions"] == oq2["decisions"]
        assert oq1["scores"] == oq2["scores"]
        if of["predicted_pause"] == oq1["predicted_pause"]:
            ep_agree += 1

    assert (ep_agree / len(hold_eps)) >= 0.95
    assert pol_q1.saturation_count == 0

    # Test Q9 fallback switching
    pol_q1.switch_to_q9()
    assert pol_q1.q_shift == 9
    assert pol_q1.used_q9_fallback is True
    out_q9 = score_episode(pol_q1, hold_eps[0].events)
    assert len(out_q9["decisions"]) == len(hold_eps[0].events)


def test_baselines_rewired_and_ablations() -> None:
    bundle = build_mb_fixture_graph(seed=2026, cache_namespace="mb_governor_v1")
    csr = build_csr_from_bundle(bundle)
    enc = ActionEventEncoder(seed=2026)

    # Rewired control passes structural invariants
    rew_csr, checks = build_rewired_mb_control(csr, seed=77)
    assert checks.valid is True
    assert checks.duplicates == 0
    assert checks.self_loops == 0
    assert checks.in_degree_l1_diff == 0
    assert checks.out_degree_l1_diff == 0
    assert checks.weight_multiset_preserved is True
    assert checks.edge_jaccard < 1.0

    # All baselines run cleanly via unified make_policy interface
    ds = generate_governor_dataset(master_seed=2026, profile="smoke")
    sample_events = ds["holdout"][0].events
    for pname in (*ALL_BASELINE_POLICIES, "random_sparse"):
        pol = make_policy(pname, csr=csr, encoder=enc, threshold=0.6, seed=2026)
        out = score_episode(pol, sample_events)
        assert out["predicted_pause"] in (0, 1)
        assert len(out["decisions"]) == len(sample_events)

    # Causal ablation mechanistic checks
    cfg = MBPolicyConfig(pause_threshold=0.55, seed=2026)
    # 1. abl_no_habituation: repeated identical loop steps never decay novelty (<1.0)
    pol_no_hab = make_policy("abl_no_habituation", csr=csr, encoder=enc, threshold=0.55, config=cfg, quantized=True)
    loop_evs = [
        ActionEvent(
            session_id="s_abl",
            seq=i,
            task_family="record_sort",
            action_type="apply_comparator",
            artifact_category="python_module",
            params_signature="key=score",
            prev_error_family="OrderViolation",
            prev_state_hash="st_same",
            observable_delta=0.0,
            timestamp_ns=1000 + i,
            deadline_ns=2000 + i,
        )
        for i in range(10)
    ]
    out_no_hab = score_episode(pol_no_hab, loop_evs)
    assert out_no_hab["predicted_pause"] == 0
    assert max(out_no_hab["scores"]) == 0.0

    # 2. abl_no_progress: repeated action with strong positive progress still habituates without recovery
    pol_prog = make_policy("mb_q10", csr=csr, encoder=enc, threshold=0.55, config=cfg)
    pol_no_prog = make_policy("abl_no_progress", csr=csr, encoder=enc, threshold=0.55, config=cfg, quantized=True)
    prod_evs = [
        ActionEvent(**{**ev.to_dict(), "session_id": "s_prog", "observable_delta": 0.35})
        for ev in loop_evs
    ]
    out_prog = score_episode(pol_prog, prod_evs)
    out_no_prog = score_episode(pol_no_prog, prod_evs)
    assert out_prog["max_score"] < 0.2
    assert out_no_prog["max_score"] > 0.7

    # 3. abl_no_apl: activates all positive-drive KCs (> k_active cap)
    pol_apl = MBPolicy(csr, encoder=enc, config=cfg)
    pol_no_apl = MBPolicy(csr, encoder=enc, config=MBPolicyConfig(use_apl=False, seed=2026))
    x = enc.encode(loop_evs[0])
    drive = np.asarray(pol_apl.w_pn_kc @ np.maximum(0.0, pol_apl.pn_proj @ x.astype(np.float64))).ravel()
    act_with_apl = pol_apl._select_active_kcs_float(drive)
    act_no_apl = pol_no_apl._select_active_kcs_float(drive)
    assert len(act_with_apl) <= pol_apl.k_active
    assert len(act_no_apl) > len(act_with_apl)
