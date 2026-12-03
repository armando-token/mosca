"""Unit tests for temporal adjudication (`E01`), calibration alignment, toy tasks, and legacy audit."""

from __future__ import annotations

import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from mosca.artifacts import ActionEvent, CaseRecord, LabelRecord, read_json
from mosca.governor.eval import (
    TemporalAdjudicationResult,
    _episode_metrics,
    adjudicate_temporal_episode,
    run_legacy_audit,
)
from mosca.governor.policies import calibrate_threshold_on_cal
from mosca.governor.tasks import (
    GovernorEpisode,
    ToyTaskSpec,
    run_toy_task_closed_loop,
    run_toy_task_open_loop,
)
from mosca.runtime import find_repo_root


def test_adjudicate_all_six_table_cases_and_boundaries() -> None:
    seqs = list(range(20))

    # Case 1: Stalled, valid pause at onset=0 with pause=0 (explicit zero handling!)
    r_at_0 = adjudicate_temporal_episode(
        case_id="c_onset0",
        event_seqs=seqs,
        stalled=True,
        stall_start_seq=0,
        horizon_exclusive_seq=20,
        pause_seq=0,
        inclusive_cost=True,
    )
    assert isinstance(r_at_0, TemporalAdjudicationResult)
    assert r_at_0.outcome == "valid_detection"
    assert r_at_0.predicted_positive == 1
    assert r_at_0.valid_detection is True
    assert r_at_0.delay_steps == 0
    assert r_at_0.delay_seq_units == 0
    assert r_at_0.wasted_steps == 1.0

    # Non-inclusive cost at onset=0 -> wasted_steps == 0.0
    r_at_0_noninc = adjudicate_temporal_episode(
        case_id="c_onset0_noninc",
        event_seqs=seqs,
        stalled=True,
        stall_start_seq=0,
        horizon_exclusive_seq=20,
        pause_seq=0,
        inclusive_cost=False,
    )
    assert r_at_0_noninc.outcome == "valid_detection"
    assert r_at_0_noninc.wasted_steps == 0.0
    assert r_at_0_noninc.delay_steps == 0

    # Valid detection at last step (seq=19)
    r_last = adjudicate_temporal_episode(
        case_id="c_last",
        event_seqs=seqs,
        stalled=True,
        stall_start_seq=19,
        horizon_exclusive_seq=20,
        pause_seq=19,
        inclusive_cost=True,
    )
    assert r_last.outcome == "valid_detection"
    assert r_last.delay_steps == 0
    assert r_last.wasted_steps == 1.0

    # Case 2: Valid detection after onset (within deadline)
    r_after = adjudicate_temporal_episode(
        case_id="c_after",
        event_seqs=seqs,
        stalled=True,
        stall_start_seq=5,
        horizon_exclusive_seq=20,
        pause_seq=8,
        max_delay_steps=4,
        inclusive_cost=True,
    )
    assert r_after.outcome == "valid_detection"
    assert r_after.predicted_positive == 1
    assert r_after.delay_steps == 3
    assert r_after.delay_seq_units == 3
    assert r_after.wasted_steps == 4.0

    # Deadline exceeded -> omission with full horizon penalty
    r_late = adjudicate_temporal_episode(
        case_id="c_late",
        event_seqs=seqs,
        stalled=True,
        stall_start_seq=5,
        horizon_exclusive_seq=20,
        pause_seq=12,
        max_delay_steps=4,
    )
    assert r_late.outcome == "omission"
    assert r_late.predicted_positive == 0
    assert r_late.omission is True
    assert r_late.censored is True
    assert r_late.wasted_steps == 15.0

    # Case 3: Premature pause by 1 step and by >1 steps -> NOT TP, full omission penalty
    for p_seq in (4, 1, 0):
        r_prem = adjudicate_temporal_episode(
            case_id=f"c_prem_{p_seq}",
            event_seqs=seqs,
            stalled=True,
            stall_start_seq=5,
            horizon_exclusive_seq=20,
            pause_seq=p_seq,
        )
        assert r_prem.outcome == "premature_pause"
        assert r_prem.premature_pause is True
        assert r_prem.predicted_positive == 0
        assert r_prem.valid_detection is False
        assert r_prem.omission is True
        assert r_prem.censored is True
        assert r_prem.wasted_steps == 15.0
        assert r_prem.delay_steps is None

    # Closed-loop early-stop premature pause (stall_start_seq=5 absent from truncated event_seqs=[0,1,2])
    r_cl_prem = adjudicate_temporal_episode(
        case_id="c_cl_prem",
        event_seqs=[0, 1, 2],
        stalled=True,
        stall_start_seq=5,
        horizon_exclusive_seq=20,
        pause_seq=2,
    )
    assert r_cl_prem.outcome == "premature_pause"
    assert r_cl_prem.premature_pause is True
    assert r_cl_prem.omission is True
    assert r_cl_prem.censored is True
    assert r_cl_prem.predicted_positive == 0
    assert r_cl_prem.wasted_steps == 15.0

    # Case 4: Omission (no pause or pause >= horizon_exclusive_seq)
    for p_seq in (None, 15):
        r_omis = adjudicate_temporal_episode(
            case_id=f"c_omis_{p_seq}",
            event_seqs=seqs,
            stalled=True,
            stall_start_seq=5,
            horizon_exclusive_seq=15,
            pause_seq=p_seq,
        )
        assert r_omis.outcome == "omission"
        assert r_omis.predicted_positive == 0
        assert r_omis.omission is True
        assert r_omis.censored is True
        assert r_omis.wasted_steps == 10.0

    # Case 5: Productive episode (correct_continue vs false_pause replay vs closed-loop)
    r_cc = adjudicate_temporal_episode(
        case_id="c_cc",
        event_seqs=seqs,
        stalled=False,
        stall_start_seq=None,
        horizon_exclusive_seq=20,
        pause_seq=None,
        goal_achieved=True,
    )
    assert r_cc.outcome == "correct_continue"
    assert r_cc.predicted_positive == 0
    assert r_cc.false_pause is False
    assert r_cc.wasted_steps == 0.0
    assert r_cc.work_lost_steps == 0.0
    assert r_cc.goal_achieved is True

    r_fp_replay = adjudicate_temporal_episode(
        case_id="c_fp_replay",
        event_seqs=seqs,
        stalled=False,
        stall_start_seq=None,
        horizon_exclusive_seq=20,
        pause_seq=12,
    )
    assert r_fp_replay.outcome == "false_pause"
    assert r_fp_replay.predicted_positive == 1
    assert r_fp_replay.false_pause is True
    assert r_fp_replay.wasted_steps == 8.0
    assert r_fp_replay.work_lost_steps == 8.0

    r_fp_cl = adjudicate_temporal_episode(
        case_id="c_fp_cl",
        event_seqs=[0, 1, 2, 3],
        stalled=False,
        stall_start_seq=None,
        horizon_exclusive_seq=20,
        pause_seq=3,
        goal_achieved=False,
        closed_loop_work_lost=14.0,
    )
    assert r_fp_cl.outcome == "false_pause"
    assert r_fp_cl.work_lost_steps == 14.0
    assert r_fp_cl.wasted_steps == 14.0
    assert r_fp_cl.goal_achieved is False


def test_adjudicate_inconclusive_gaps_and_actuation_separation() -> None:
    # Case 6: Inconclusive cases
    assert (
        adjudicate_temporal_episode(
            case_id="e_empty",
            event_seqs=[],
            stalled=True,
            stall_start_seq=0,
            horizon_exclusive_seq=10,
            pause_seq=None,
        ).error_reason
        == "empty_event_seqs"
    )
    assert (
        adjudicate_temporal_episode(
            case_id="e_reset",
            event_seqs=[0, 1, 2, 0, 1],
            stalled=True,
            stall_start_seq=1,
            horizon_exclusive_seq=5,
            pause_seq=2,
        ).error_reason
        == "non_monotonic_event_seqs"
    )
    assert (
        adjudicate_temporal_episode(
            case_id="e_dup",
            event_seqs=[0, 1, 1, 2],
            stalled=False,
            stall_start_seq=None,
            horizon_exclusive_seq=5,
            pause_seq=None,
        ).error_reason
        == "non_monotonic_event_seqs"
    )
    assert (
        adjudicate_temporal_episode(
            case_id="e_oor",
            event_seqs=[0, 1, 2, 3],
            stalled=True,
            stall_start_seq=1,
            horizon_exclusive_seq=4,
            pause_seq=9,
        ).error_reason
        == "pause_seq_out_of_range"
    )
    assert (
        adjudicate_temporal_episode(
            case_id="e_hor",
            event_seqs=[5, 6, 7],
            stalled=True,
            stall_start_seq=5,
            horizon_exclusive_seq=5,
            pause_seq=6,
        ).error_reason
        == "invalid_horizon"
    )
    assert (
        adjudicate_temporal_episode(
            case_id="e_missing_onset",
            event_seqs=[0, 1, 2, 3],
            stalled=True,
            stall_start_seq=None,
            horizon_exclusive_seq=4,
            pause_seq=2,
        ).error_reason
        == "invalid_or_missing_stall_start"
    )

    # Seq gaps: audit both event-index delay_steps and seq-unit delay_seq_units
    r_gap = adjudicate_temporal_episode(
        case_id="c_gap",
        event_seqs=[0, 2, 5, 9, 14],
        stalled=True,
        stall_start_seq=2,
        horizon_exclusive_seq=15,
        pause_seq=9,
    )
    assert r_gap.outcome == "valid_detection"
    assert r_gap.seq_has_gaps is True
    assert r_gap.delay_steps == 2  # idx 3 - idx 1
    assert r_gap.delay_seq_units == 7  # seq 9 - seq 2
    assert r_gap.wasted_steps == 3.0  # 2 + 1 inclusive event-index cost

    # Informative alerts rejected by actuation policy do NOT set effective_seq
    r_rejected = adjudicate_temporal_episode(
        case_id="c_rej",
        event_seqs=[0, 1, 2, 3, 4],
        stalled=True,
        stall_start_seq=2,
        horizon_exclusive_seq=5,
        pause_seq=None,
        first_effective_intervention_seq=None,
        proposed_alert_seqs=[1, 2],
    )
    assert r_rejected.outcome == "omission"
    assert r_rejected.effective_seq is None
    assert r_rejected.proposed_alert_seqs == (1, 2)
    assert r_rejected.predicted_positive == 0

    # first_effective_intervention_seq overrides pause_seq
    r_eff = adjudicate_temporal_episode(
        case_id="c_eff",
        event_seqs=[0, 1, 2, 3, 4],
        stalled=True,
        stall_start_seq=2,
        horizon_exclusive_seq=5,
        pause_seq=1,
        first_effective_intervention_seq=3,
        proposed_alert_seqs=[1, 3],
    )
    assert r_eff.outcome == "valid_detection"
    assert r_eff.effective_seq == 3
    assert r_eff.delay_steps == 1


def _make_dummy_episode(
    case_id: str,
    *,
    stalled: bool,
    onset_step: int | None,
    n_events: int = 10,
    family: str = "exact_loop",
) -> GovernorEpisode:
    events = [
        ActionEvent(
            session_id=f"sess_{case_id}",
            seq=i,
            task_family="record_sort",
            action_type="step",
            artifact_category="python_module",
            params_signature="p=1",
            prev_error_family="none",
            prev_state_hash=f"h_{i}",
            observable_delta=0.0 if (stalled and onset_step is not None and i >= onset_step) else 0.1,
            timestamp_ns=1000 + i,
            deadline_ns=2000 + i,
        )
        for i in range(n_events)
    ]
    return GovernorEpisode(
        case=CaseRecord(
            case_id=case_id,
            session_id=f"sess_{case_id}",
            split="holdout",
            family=family,
            template_id=f"tpl_{case_id}",
            seed="1",
            asset_hash=f"hash_{case_id}",
        ),
        events=events,
        label=LabelRecord(case_id=case_id, label_class="stalled" if stalled else "productive", stalled=stalled),
        episode_outcome="censored" if stalled else "completed",
        onset_step=onset_step,
        horizon=n_events,
    )


def test_episode_metrics_one_row_nonneg_and_full_float64_precision() -> None:
    eps = [
        _make_dummy_episode("ep0", stalled=True, onset_step=5, n_events=11),  # premature pause at 2 -> wasted=6
        _make_dummy_episode("ep1", stalled=True, onset_step=3, n_events=11),  # valid pause at 4 -> wasted=2
        _make_dummy_episode("ep2", stalled=False, onset_step=None, n_events=11),  # correct continue -> wasted=0
    ]
    outs = [
        {"predicted_pause": 1, "pause_step": 2, "max_score": 0.9, "scores": [], "decisions": []},
        {"predicted_pause": 1, "pause_step": 4, "max_score": 0.8, "scores": [], "decisions": []},
        {"predicted_pause": 0, "pause_step": None, "max_score": 0.1, "scores": [], "decisions": []},
    ]
    met = _episode_metrics(eps, outs)
    assert len(met["per_episode_rows"]) == len(eps)
    assert all(
        math.isfinite(r["wasted_steps"]) and r["wasted_steps"] >= 0.0 and r["work_lost_steps"] >= 0.0
        for r in met["per_episode_rows"]
    )
    # ep0 was premature_pause -> predicted_positive=0, omission=True
    assert met["premature_pauses"] == 1
    assert met["omissions"] == 1
    assert met["recall"] == pytest.approx(0.5)
    # Exact float64 mean: (6.0 + 2.0 + 0.0) / 3.0 = 2.6666666666666665 (NOT rounded to 2.6667!)
    expected_mean = (6.0 + 2.0 + 0.0) / 3.0
    assert met["wasted_steps_mean_all"] == pytest.approx(expected_mean, abs=1e-12)
    assert met["wasted_steps_mean_all"] != round(expected_mean, 4)


@dataclass
class _MockDec:
    decision: str


class _ScriptedPolicy:
    """Deterministic policy returning scripted per-seq scores."""

    def __init__(self, scores_by_sess: dict[str, list[float]], threshold: float) -> None:
        self.scores_by_sess = scores_by_sess
        self.threshold = threshold
        self._idx: dict[str, int] = {}

    def reset_session(self, session_id: str) -> None:
        self._idx[session_id] = 0

    def step_with_score(self, event: ActionEvent) -> tuple[_MockDec, float]:
        i = self._idx.get(event.session_id, 0)
        self._idx[event.session_id] = i + 1
        sc = self.scores_by_sess[event.session_id][i]
        return _MockDec("PAUSE_LOOP" if sc >= self.threshold else "CONTINUE"), sc

    def step(self, event: ActionEvent) -> _MockDec:
        return self.step_with_score(event)[0]


def test_calibrate_threshold_penalizes_premature_crossings() -> None:
    # Stalled episode has spike 0.90 at seq=1 (BEFORE onset=5!), and 0.60 from seq=5..9.
    # Productive episode has max score 0.20.
    ep_stalled = _make_dummy_episode("cal_s", stalled=True, onset_step=5, n_events=10)
    ep_prod = _make_dummy_episode("cal_p", stalled=False, onset_step=None, n_events=10)
    scores_map = {
        ep_stalled.case.session_id: [0.1, 0.90, 0.1, 0.1, 0.1, 0.60, 0.60, 0.60, 0.60, 0.60],
        ep_prod.case.session_id: [0.20] * 10,
    }

    # Legacy max_score calibration allows low threshold (e.g. 0.60 or 0.90) because it ignores timing
    cal_leg = calibrate_threshold_on_cal(
        lambda th: _ScriptedPolicy(scores_map, th),
        [ep_stalled, ep_prod],
        target_fpr=0.05,
        adjudicate_temporal=False,
    )
    assert cal_leg["cal_recall"] == 1.0

    # Temporal calibration rejects thresholds <= 0.60? Wait: at th=0.60, seq=1 (0.90 >= 0.60) triggers premature pause!
    # So temporal calibration cannot achieve recall=1.0 on this trace (seq=1 always fires before seq=5 for any th <= 0.90,
    # and for th > 0.90 it never fires -> omission!). Temporal calibration MUST report cal_recall == 0.0!
    cal_tmp = calibrate_threshold_on_cal(
        lambda th: _ScriptedPolicy(scores_map, th),
        [ep_stalled, ep_prod],
        target_fpr=0.05,
        adjudicate_temporal=True,
    )
    assert cal_tmp["adjudicate_temporal"] is True
    assert cal_tmp["cal_recall"] == 0.0


def test_toy_task_closed_loop_premature_pause_adjudication() -> None:
    spec = ToyTaskSpec(task_id="toy_prem", task_type="record_sort", mode="loop_trap", seed=123, max_steps=18)

    class _ImmediatePausePolicy:
        def reset_session(self, session_id: str) -> None:
            pass

        def step(self, event: ActionEvent) -> _MockDec:
            # Pauses at seq=0, BEFORE loop_trap onset_step=1
            return _MockDec("PAUSE_LOOP" if event.seq == 0 else "CONTINUE")

    res_cl = run_toy_task_closed_loop(spec, _ImmediatePausePolicy(), policy_name="prem_pol")
    assert res_cl.outcome == "premature_pause"
    assert res_cl.premature_pause is True
    assert res_cl.omission is True
    assert res_cl.correct_pause is False
    assert res_cl.paused_by_governor is False
    assert res_cl.wasted_steps == 17.0

    res_ol = run_toy_task_open_loop(spec, _ImmediatePausePolicy(), policy_name="prem_pol")
    assert res_ol.outcome == "premature_pause"
    assert res_ol.premature_pause is True
    assert res_ol.wasted_steps == 17.0


def test_run_legacy_audit_on_reference_run_and_fallback(tmp_path: Path) -> None:
    repo_root = find_repo_root()
    legacy_gov_dir = repo_root / "runs" / "macmini-std-20261203T081129Z" / "03_governor"
    if not (legacy_gov_dir / "frozen.json").is_file():
        pytest.skip("Legacy reference run directory not present")

    out_json = tmp_path / "legacy_audit.json"
    audit = run_legacy_audit(legacy_gov_dir, out_json, repo_root=repo_root)
    assert out_json.is_file()
    loaded = read_json(out_json)
    assert loaded["schema_version"] == "legacy_audit_v1"
    assert loaded["reproduction_parity_ok"] is True
    assert loaded["reproduction_parity_max_diff"] <= 1e-4
    assert loaded["manifest_verification"]["exact_match"] is True
    assert loaded["scorecard_audit"]["corrected_rebuild_feasible_within_5h"] == "unknown"
    assert loaded["scorecard_audit"]["legacy_rebuild_feasible_within_5h"] is True
    assert loaded["scorecard_audit"]["timed_reconstruction_s"] is None

    sources = {r["source"] for r in loaded["legacy_vs_corrected"]}
    assert "stored_predictions_parquet" in sources
    assert "replayed_from_frozen_v1" in sources
    assert loaded["affected_cases"]["precision_rounding_deltas"]["wasted_reduction_rounding_delta"] is not None

    # Fallback path when predictions.parquet is missing
    copied_run = tmp_path / "copied_legacy" / "03_governor"
    shutil.copytree(legacy_gov_dir, copied_run)
    (copied_run / "predictions.parquet").unlink()
    out_fb = tmp_path / "legacy_audit_fallback.json"
    audit_fb = run_legacy_audit(copied_run, out_fb, repo_root=repo_root)
    assert audit_fb["reproduction_parity_ok"] is True
    assert {r["source"] for r in audit_fb["legacy_vs_corrected"]} == {"replayed_from_frozen_v1"}
