"""Strong baselines, bounded calibration candidates, rewired/ablation controls, and M02-M06 qualification."""

from __future__ import annotations

import math
import time
import tomllib
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pyarrow as pa

import mosca.data.normalize  # noqa: F401
from mosca.artifacts import ActionEvent, DecisionEvent, write_json, write_parquet
from mosca.data.extract import extract_mb_subgraph
from mosca.graphs.csr import CSRGraph
from mosca.graphs.schema import GraphBundle, build_mb_fixture_graph
from mosca.governor.eval import adjudicate_temporal_episode
from mosca.governor.policies import (
    ALL_BASELINE_POLICIES,
    BaseBaselinePolicy,
    CosineWindowPolicy,
    MBPolicy,
    MBPolicyConfig,
    _clamp32_array,
    _extract_progress_signal,
    build_governor_csr,
    build_rewired_mb_control,
    calibrate_threshold_on_cal,
    make_policy,
    q_mul_trunc,
    q_mul_trunc_array,
    score_episode,
)
from mosca.governor.schema import ActionEventEncoder, normalize_params_signature
from mosca.governor.sessions import run_session_benchmarks
from mosca.governor.tasks import build_toy_task_specs, run_toy_task_closed_loop
from mosca.governor.trace_bank import (
    TRACE_FAMILIES_V2,
    TraceBankCase,
    audit_trace_bank_leakage,
    generate_trace_bank_v2,
    load_governor_qualify_config,
)
from mosca.metrics import (
    binary_classification_metrics,
    evaluate_rewired_contrast,
    paired_exact_binary_diff,
    paired_group_bootstrap_ratio,
)
from mosca.runtime import (
    compute_code_tree_sha,
    compute_config_hash,
    find_repo_root,
    get_code_fingerprint,
    get_rss_mib,
    sha256_file,
    utc_now_iso,
)
from mosca.seeds import derive_seed

# Canonical Arrow schema matching SPEC §3.4.1 `episodes.parquet`
EPISODES_PARQUET_SCHEMA = pa.schema(
    [
        ("case_id", pa.string()),
        ("source_stage", pa.string()),
        ("split", pa.string()),
        ("world_or_group_id", pa.string()),
        ("family", pa.string()),
        ("arm", pa.string()),
        ("policy", pa.string()),
        ("provenance", pa.string()),
        ("stalled", pa.bool_()),
        ("outcome", pa.string()),
        ("onset_seq", pa.int64()),
        ("pause_seq", pa.int64()),
        ("horizon_seq", pa.int64()),
        ("wasted_steps", pa.float64()),
        ("delay_steps", pa.int64()),
        ("premature_pause", pa.bool_()),
        ("omission", pa.bool_()),
        ("false_pause", pa.bool_()),
        ("inconclusive", pa.bool_()),
    ]
)

STRONG_BASELINE_POLICIES: tuple[str, ...] = (
    *ALL_BASELINE_POLICIES[:-1],  # exact_state_counter, cycle_detector_k, cosine_window_8, cosine_window_20
    "cycle_detector_k24",
    "cosine_window_48",
    "stall_timer_hysteresis",
)

BOUNDED_CANDIDATE_POLICIES: tuple[str, ...] = (
    "mb_q10",
    "mb_net_progress",
    "mb_hysteresis_recovery",
    "mb_load_calibrated",
)

LOAD_BUCKETS: tuple[str, ...] = ("low", "medium", "high")


def _parse_observable_delta(event: ActionEvent | Mapping[str, Any]) -> float | None:
    raw = event.observable_delta if isinstance(event, ActionEvent) else event.get("observable_delta")
    if raw is None:
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _extract_param_kv(params_signature: str | None) -> dict[str, str]:
    norm = normalize_params_signature(params_signature)
    out: dict[str, str] = {}
    if norm in {"__missing__", "__cosmetic_only__"}:
        return out
    for tok in norm.split("|"):
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def _extract_causal_context(event: ActionEvent) -> tuple[str, str, str, str, str]:
    """Extract strictly causal context tuple (task_family, artifact_category, goal, resource, zone)."""
    kv = _extract_param_kv(event.params_signature)
    return (
        str(event.task_family or "").strip().lower(),
        str(event.artifact_category or "").strip().lower(),
        kv.get("goal", ""),
        kv.get("resource", ""),
        kv.get("zone", ""),
    )


def _extract_causal_load_bucket(event: ActionEvent) -> str:
    """Classify causal active session load (`active_sessions=<int>`) into pre-holdout buckets."""
    kv = _extract_param_kv(event.params_signature)
    raw = kv.get("active_sessions")
    n_sess = 1
    if raw is not None:
        try:
            n_sess = max(1, int(float(raw)))
        except (TypeError, ValueError):
            n_sess = 1
    if n_sess <= 4:
        return "low"
    if n_sess <= 16:
        return "medium"
    return "high"


# =============================================================================
# Strong Conventional Baselines for Periods 12-24
# =============================================================================


class CycleDetectorK24Policy(BaseBaselinePolicy):
    """Bounded-memory periodic cycle detector up to period `k_max=24` (`maxlen=64`)."""

    def __init__(
        self,
        *,
        k_max: int = 24,
        maxlen: int = 64,
        threshold: float = 0.5,
        name: str = "cycle_detector_k24",
    ) -> None:
        super().__init__(threshold=threshold, name=name)
        self.k_max = int(k_max)
        self.maxlen = max(2 * self.k_max, int(maxlen))
        self._sessions: dict[str, dict[str, Any]] = {}

    def reset_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def step_with_score(self, event: ActionEvent | Mapping[str, Any]) -> tuple[DecisionEvent, float]:
        ev = event if isinstance(event, ActionEvent) else ActionEvent.from_dict(dict(event))
        st = self._sessions.setdefault(
            ev.session_id,
            {"hist": deque(maxlen=self.maxlen), "repeats": 0, "epoch": 0},
        )
        prog = _extract_progress_signal(ev)
        tok = (ev.action_type, normalize_params_signature(ev.params_signature), ev.prev_state_hash)
        if prog > 0.0:
            st["hist"].clear()
            st["repeats"] = 0
        else:
            st["hist"].append(tok)
            h_list = list(st["hist"])
            n_h = len(h_list)
            matched = False
            max_p = min(self.k_max, n_h // 2)
            for p in range(1, max_p + 1):
                if h_list[-p:] == h_list[-2 * p : -p]:
                    matched = True
                    break
            st["repeats"] = st["repeats"] + 1 if matched else max(0, st["repeats"] - 1)
        st["epoch"] += 1
        r = st["repeats"]
        score = float(r) / float(r + 2.0) if r > 0 else 0.0
        dec = "PAUSE_LOOP" if score >= self.threshold else "CONTINUE"
        return (
            DecisionEvent(
                session_id=ev.session_id,
                seq=ev.seq,
                decision=dec,
                reason="cycle_k24_detected" if dec == "PAUSE_LOOP" else "no_cycle_k24",
                readout=round(score, 6),
                novelty_score=round(max(0.0, 1.0 - score), 6),
                state_epoch=st["epoch"],
                latency_ns=0,
            ),
            score,
        )


class StallTimerHysteresisPolicy(BaseBaselinePolicy):
    """Tracks consecutive zero/low-net-progress events with hysteresis decay on real progress."""

    def __init__(
        self,
        *,
        window_size: int = 4,
        threshold: float = 0.65,
        name: str = "stall_timer_hysteresis",
    ) -> None:
        super().__init__(threshold=threshold, name=name)
        self.window_size = int(window_size)
        self._sessions: dict[str, dict[str, Any]] = {}

    def reset_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def step_with_score(self, event: ActionEvent | Mapping[str, Any]) -> tuple[DecisionEvent, float]:
        ev = event if isinstance(event, ActionEvent) else ActionEvent.from_dict(dict(event))
        st = self._sessions.setdefault(
            ev.session_id,
            {
                "deltas": deque(maxlen=self.window_size),
                "timer": 0.0,
                "prog_streak": 0,
                "epoch": 0,
            },
        )
        d_raw = _parse_observable_delta(ev)
        d_val = 0.0 if d_raw is None else max(-5.0, min(5.0, d_raw))
        st["deltas"].append(d_val)
        net_d = float(sum(st["deltas"]))

        if d_raw is not None and d_val > 0.03 and net_d > 0.03:
            st["prog_streak"] += 1
            decay = 0.25 if st["prog_streak"] >= 2 else 0.50
            st["timer"] = float(st["timer"]) * decay
        else:
            st["prog_streak"] = 0
            inc = 0.5 if d_raw is None else 1.0
            st["timer"] = float(st["timer"]) + inc

        st["epoch"] += 1
        score = float(1.0 - math.exp(-st["timer"] / 5.0))
        dec = "PAUSE_LOOP" if score >= self.threshold else "CONTINUE"
        return (
            DecisionEvent(
                session_id=ev.session_id,
                seq=ev.seq,
                decision=dec,
                reason="stall_timer_hysteresis" if dec == "PAUSE_LOOP" else "progress_or_below_timer",
                readout=round(score, 6),
                novelty_score=round(max(0.0, 1.0 - score), 6),
                state_epoch=st["epoch"],
                latency_ns=0,
            ),
            score,
        )


# =============================================================================
# Bounded Calibration Candidates (Both float64 and Q10/Q9 Fixed-Point CSR)
# =============================================================================


class MBNetProgressPolicy(MBPolicy):
    """Candidate 1: MBPolicy with rolling net cumulative progress (`window=4`) rejecting zero-sum bounces."""

    def __init__(
        self,
        csr: CSRGraph,
        *,
        encoder: ActionEventEncoder | None = None,
        config: MBPolicyConfig | None = None,
        quantized: bool = False,
        name: str = "mb_net_progress",
        net_window: int = 4,
        net_threshold: float = 0.03,
    ) -> None:
        super().__init__(csr, encoder=encoder, config=config, quantized=quantized, name=name)
        self.net_window = int(net_window)
        self.net_threshold = float(net_threshold)
        self._delta_wins: dict[str, deque[float]] = {}
        self._delta_q_wins: dict[str, deque[int]] = {}

    def reset_session(self, session_id: str) -> None:
        super().reset_session(session_id)
        self._delta_wins.pop(session_id, None)
        self._delta_q_wins.pop(session_id, None)

    def switch_to_q9(self) -> None:
        super().switch_to_q9()
        self._delta_wins.clear()
        self._delta_q_wins.clear()

    def step_with_score(self, event: ActionEvent | Mapping[str, Any]) -> tuple[DecisionEvent, float]:
        ev = event if isinstance(event, ActionEvent) else ActionEvent.from_dict(dict(event))
        st = self._get_or_create_session(ev.session_id)
        d_win = self._delta_wins.setdefault(ev.session_id, deque(maxlen=self.net_window))
        q_win = self._delta_q_wins.setdefault(ev.session_id, deque(maxlen=self.net_window))

        x_t = self.encoder.encode(ev, prev_event=st.prev_event)
        d_raw = _parse_observable_delta(ev)
        d_val = 0.0 if d_raw is None else max(-5.0, min(5.0, d_raw))
        d_win.append(d_val)
        q_win.append(int(round(d_val * self.q_scale)))

        tf_norm = str(ev.task_family or "").strip().lower()
        is_unseen_tf = bool(tf_norm) and (tf_norm not in st.seen_task_families) and st.step_count > 0

        if self.quantized:
            x_q = np.rint(x_t.astype(np.float64) * self.q_scale).astype(np.int64)
            pn_raw_q = q_mul_trunc_array(self.pn_proj_q @ x_q, 1, self.q_shift)
            pn_act_q, s1 = _clamp32_array(np.maximum(0, pn_raw_q))
            kc_raw_q = q_mul_trunc_array(self.w_pn_kc_q @ pn_act_q, 1, self.q_shift)
            kc_drive_q, s2 = _clamp32_array(kc_raw_q)
            self.saturation_count += s1 + s2

            active = self._select_active_kcs_quantized(kc_drive_q)
            if active.size == 0 or not self.has_mbon_path:
                novelty_q = self.q_scale
            else:
                w_act = self.mbon_w_q[active].astype(np.int64)
                den = int(np.sum(w_act))
                if den <= 0:
                    novelty_q = self.q_scale
                else:
                    num = int(np.sum(w_act * st.h_q[active].astype(np.int64)))
                    novelty_q = int(num // den)
            novelty = float(novelty_q) / float(self.q_scale)
            stall_score = 1.0 - novelty

            d_q = q_win[-1]
            net_q = int(sum(q_win))
            d_min_q = int(round(0.025 * self.q_scale))
            net_min_q = int(round(self.net_threshold * self.q_scale))
            if self.config.use_progress and d_raw is not None and d_q > d_min_q and net_q > net_min_q:
                prog_q = min(self.q_scale, max(self.q_scale // 4, (net_q * 5) // 2))
                r_act_q = q_mul_trunc(self.recovery_q, prog_q, self.q_shift)
                r_glob_q = q_mul_trunc(self.recovery_half_q, prog_q, self.q_shift)
                h_cur = st.h_q.astype(np.int64)
                h_new = np.minimum(
                    self.q_scale,
                    h_cur + q_mul_trunc_array(self.q_scale - h_cur, r_glob_q, self.q_shift),
                )
                if active.size > 0:
                    h_act = h_new[active]
                    h_new[active] = np.minimum(
                        self.q_scale,
                        h_act + q_mul_trunc_array(self.q_scale - h_act, r_act_q, self.q_shift),
                    )
                st.h_q = np.clip(h_new, self.h_min_q, self.q_scale).astype(np.int32)
            elif self.config.use_habituation and active.size > 0:
                h_act = st.h_q[active].astype(np.int64)
                st.h_q[active] = np.maximum(
                    self.h_min_q,
                    q_mul_trunc_array(h_act, self.decay_q, self.q_shift),
                ).astype(np.int32)
        else:
            pn_act = np.maximum(0.0, self.pn_proj @ x_t.astype(np.float64))
            kc_drive = np.asarray(self.w_pn_kc @ pn_act).ravel()
            active = self._select_active_kcs_float(kc_drive)
            if active.size == 0 or not self.has_mbon_path:
                novelty = 1.0
            else:
                w_act = self.mbon_w[active]
                den_f = float(np.sum(w_act))
                novelty = 1.0 if den_f <= 0.0 else float(np.sum(w_act * st.h_float[active]) / den_f)
            stall_score = 1.0 - novelty

            net_d = float(sum(d_win))
            if self.config.use_progress and d_raw is not None and d_val > 0.025 and net_d > self.net_threshold:
                prog = float(min(1.0, max(0.25, net_d * 2.5)))
                r_act = self.config.progress_recovery * prog
                r_glob = 0.5 * self.config.progress_recovery * prog
                st.h_float = np.minimum(1.0, st.h_float + r_glob * (1.0 - st.h_float))
                if active.size > 0:
                    st.h_float[active] = np.minimum(
                        1.0, st.h_float[active] + r_act * (1.0 - st.h_float[active])
                    )
                st.h_float = np.clip(st.h_float, self.config.h_min, 1.0)
            elif self.config.use_habituation and active.size > 0:
                st.h_float[active] = np.maximum(
                    self.config.h_min,
                    st.h_float[active] * self.config.habituation_decay,
                )

        if tf_norm:
            st.seen_task_families.add(tf_norm)
        st.prev_event = ev
        st.last_seq = ev.seq
        st.step_count += 1
        st.state_epoch += 1

        if stall_score >= self.config.pause_threshold:
            decision = "PAUSE_LOOP"
            reason = "mb_net_progress_stall"
        elif self.config.enable_review_novelty and is_unseen_tf and novelty >= self.config.review_novelty_threshold:
            decision = "REVIEW_NOVELTY"
            reason = "unseen_task_family_novelty"
        else:
            decision = "CONTINUE"
            reason = "net_progress_or_novel"

        return (
            DecisionEvent(
                session_id=ev.session_id,
                seq=ev.seq,
                decision=decision,
                reason=reason,
                readout=round(stall_score, 6),
                novelty_score=round(novelty, 6),
                state_epoch=st.state_epoch,
                latency_ns=0,
            ),
            float(stall_score),
        )


class MBHysteresisRecoveryPolicy(MBPolicy):
    """Candidate 2: Progress recovery with hysteresis + clean habituation reset on causal context switch."""

    def __init__(
        self,
        csr: CSRGraph,
        *,
        encoder: ActionEventEncoder | None = None,
        config: MBPolicyConfig | None = None,
        quantized: bool = False,
        name: str = "mb_hysteresis_recovery",
        net_window: int = 4,
    ) -> None:
        super().__init__(csr, encoder=encoder, config=config, quantized=quantized, name=name)
        self.net_window = int(net_window)
        self._ctx_state: dict[str, dict[str, Any]] = {}

    def reset_session(self, session_id: str) -> None:
        super().reset_session(session_id)
        self._ctx_state.pop(session_id, None)

    def switch_to_q9(self) -> None:
        super().switch_to_q9()
        self._ctx_state.clear()

    def step_with_score(self, event: ActionEvent | Mapping[str, Any]) -> tuple[DecisionEvent, float]:
        ev = event if isinstance(event, ActionEvent) else ActionEvent.from_dict(dict(event))
        st = self._get_or_create_session(ev.session_id)
        cst = self._ctx_state.setdefault(
            ev.session_id,
            {
                "prev_ctx": None,
                "d_win": deque(maxlen=self.net_window),
                "q_win": deque(maxlen=self.net_window),
                "streak": 0,
            },
        )

        cur_ctx = _extract_causal_context(ev)
        context_switched = cst["prev_ctx"] is not None and cur_ctx != cst["prev_ctx"]
        if context_switched:
            # Reset habituation cleanly so prior objective never penalizes the new objective
            st.h_float.fill(1.0)
            st.h_q.fill(self.q_scale)
            cst["d_win"].clear()
            cst["q_win"].clear()
            cst["streak"] = 0
        cst["prev_ctx"] = cur_ctx

        x_t = self.encoder.encode(ev, prev_event=None if context_switched else st.prev_event)
        d_raw = _parse_observable_delta(ev)
        d_val = 0.0 if d_raw is None else max(-5.0, min(5.0, d_raw))
        cst["d_win"].append(d_val)
        cst["q_win"].append(int(round(d_val * self.q_scale)))

        tf_norm = str(ev.task_family or "").strip().lower()
        is_unseen_tf = bool(tf_norm) and (tf_norm not in st.seen_task_families) and st.step_count > 0

        if self.quantized:
            x_q = np.rint(x_t.astype(np.float64) * self.q_scale).astype(np.int64)
            pn_raw_q = q_mul_trunc_array(self.pn_proj_q @ x_q, 1, self.q_shift)
            pn_act_q, s1 = _clamp32_array(np.maximum(0, pn_raw_q))
            kc_raw_q = q_mul_trunc_array(self.w_pn_kc_q @ pn_act_q, 1, self.q_shift)
            kc_drive_q, s2 = _clamp32_array(kc_raw_q)
            self.saturation_count += s1 + s2

            active = self._select_active_kcs_quantized(kc_drive_q)
            if active.size == 0 or not self.has_mbon_path:
                novelty_q = self.q_scale
            else:
                w_act = self.mbon_w_q[active].astype(np.int64)
                den = int(np.sum(w_act))
                novelty_q = self.q_scale if den <= 0 else int(np.sum(w_act * st.h_q[active].astype(np.int64)) // den)
            novelty = float(novelty_q) / float(self.q_scale)
            stall_score = 1.0 - novelty

            d_q = cst["q_win"][-1]
            net_q = int(sum(cst["q_win"]))
            d_min_q = int(round(0.025 * self.q_scale))
            net_min_q = int(round(0.02 * self.q_scale))
            if self.config.use_progress and d_raw is not None and d_q > d_min_q and net_q > net_min_q:
                cst["streak"] += 1
                base_pq = min(self.q_scale, max(self.q_scale // 4, (net_q * 5) // 2))
                prog_q = min(self.q_scale, (base_pq * 3) // 2) if cst["streak"] >= 2 else base_pq
                r_act_q = q_mul_trunc(self.recovery_q, prog_q, self.q_shift)
                r_glob_q = q_mul_trunc(self.recovery_half_q, prog_q, self.q_shift)
                h_cur = st.h_q.astype(np.int64)
                h_new = np.minimum(
                    self.q_scale,
                    h_cur + q_mul_trunc_array(self.q_scale - h_cur, r_glob_q, self.q_shift),
                )
                if active.size > 0:
                    h_act = h_new[active]
                    h_new[active] = np.minimum(
                        self.q_scale,
                        h_act + q_mul_trunc_array(self.q_scale - h_act, r_act_q, self.q_shift),
                    )
                st.h_q = np.clip(h_new, self.h_min_q, self.q_scale).astype(np.int32)
            else:
                cst["streak"] = 0
                if self.config.use_habituation and active.size > 0:
                    h_act = st.h_q[active].astype(np.int64)
                    st.h_q[active] = np.maximum(
                        self.h_min_q,
                        q_mul_trunc_array(h_act, self.decay_q, self.q_shift),
                    ).astype(np.int32)
        else:
            pn_act = np.maximum(0.0, self.pn_proj @ x_t.astype(np.float64))
            kc_drive = np.asarray(self.w_pn_kc @ pn_act).ravel()
            active = self._select_active_kcs_float(kc_drive)
            if active.size == 0 or not self.has_mbon_path:
                novelty = 1.0
            else:
                w_act = self.mbon_w[active]
                den_f = float(np.sum(w_act))
                novelty = 1.0 if den_f <= 0.0 else float(np.sum(w_act * st.h_float[active]) / den_f)
            stall_score = 1.0 - novelty

            net_d = float(sum(cst["d_win"]))
            if self.config.use_progress and d_raw is not None and d_val > 0.025 and net_d > 0.02:
                cst["streak"] += 1
                base_p = float(min(1.0, max(0.25, net_d * 2.5)))
                prog = float(min(1.0, 1.5 * base_p)) if cst["streak"] >= 2 else base_p
                r_act = self.config.progress_recovery * prog
                r_glob = 0.5 * self.config.progress_recovery * prog
                st.h_float = np.minimum(1.0, st.h_float + r_glob * (1.0 - st.h_float))
                if active.size > 0:
                    st.h_float[active] = np.minimum(
                        1.0, st.h_float[active] + r_act * (1.0 - st.h_float[active])
                    )
                st.h_float = np.clip(st.h_float, self.config.h_min, 1.0)
            else:
                cst["streak"] = 0
                if self.config.use_habituation and active.size > 0:
                    st.h_float[active] = np.maximum(
                        self.config.h_min,
                        st.h_float[active] * self.config.habituation_decay,
                    )

        if tf_norm:
            st.seen_task_families.add(tf_norm)
        st.prev_event = ev
        st.last_seq = ev.seq
        st.step_count += 1
        st.state_epoch += 1

        if stall_score >= self.config.pause_threshold:
            decision = "PAUSE_LOOP"
            reason = "mb_hysteresis_stall"
        elif self.config.enable_review_novelty and is_unseen_tf and novelty >= self.config.review_novelty_threshold:
            decision = "REVIEW_NOVELTY"
            reason = "unseen_task_family_novelty"
        else:
            decision = "CONTINUE"
            reason = "context_reset_or_progress" if context_switched else "progress_or_novel_state"

        return (
            DecisionEvent(
                session_id=ev.session_id,
                seq=ev.seq,
                decision=decision,
                reason=reason,
                readout=round(stall_score, 6),
                novelty_score=round(novelty, 6),
                state_epoch=st.state_epoch,
                latency_ns=0,
            ),
            float(stall_score),
        )


class MBLoadCalibratedPolicy(MBPolicy):
    """Candidate 3: MBPolicy with threshold offset conditioned strictly on causal `active_sessions` bucket."""

    def __init__(
        self,
        csr: CSRGraph,
        *,
        encoder: ActionEventEncoder | None = None,
        config: MBPolicyConfig | None = None,
        quantized: bool = False,
        name: str = "mb_load_calibrated",
        bucket_thresholds: Mapping[str, float] | None = None,
    ) -> None:
        super().__init__(csr, encoder=encoder, config=config, quantized=quantized, name=name)
        base_th = float(self.config.pause_threshold)
        self.bucket_thresholds: dict[str, float] = {
            b: float((bucket_thresholds or {}).get(b, base_th)) for b in LOAD_BUCKETS
        }
        self._init_bucket_thresholds_q()

    def _init_bucket_thresholds_q(self) -> None:
        self.bucket_thresh_q: dict[str, int] = {
            b: int(round(th * self.q_scale)) for b, th in self.bucket_thresholds.items()
        }

    def switch_to_q9(self) -> None:
        super().switch_to_q9()
        self._init_bucket_thresholds_q()

    def step_with_score(self, event: ActionEvent | Mapping[str, Any]) -> tuple[DecisionEvent, float]:
        ev = event if isinstance(event, ActionEvent) else ActionEvent.from_dict(dict(event))
        dec_ev, stall_score = super().step_with_score(ev)
        bucket = _extract_causal_load_bucket(ev)
        th_b = self.bucket_thresholds[bucket]

        if stall_score >= th_b:
            decision = "PAUSE_LOOP"
            reason = f"mb_load_{bucket}_stall"
        elif dec_ev.decision == "REVIEW_NOVELTY":
            decision = "REVIEW_NOVELTY"
            reason = dec_ev.reason
        else:
            decision = "CONTINUE"
            reason = f"mb_load_{bucket}_ok"

        return (
            DecisionEvent(
                session_id=dec_ev.session_id,
                seq=dec_ev.seq,
                decision=decision,
                reason=reason,
                readout=dec_ev.readout,
                novelty_score=dec_ev.novelty_score,
                state_epoch=dec_ev.state_epoch,
                latency_ns=dec_ev.latency_ns,
            ),
            float(stall_score),
        )


def make_candidate_policy(
    policy_name: str,
    *,
    csr: CSRGraph | None = None,
    encoder: ActionEventEncoder | None = None,
    threshold: float = 0.55,
    config: MBPolicyConfig | None = None,
    quantized: bool | None = None,
    seed: int = 20261203,
    bucket_thresholds: Mapping[str, float] | None = None,
) -> Any:
    """Unified factory for v1 policies, new strong baselines, bounded candidates, and controls."""
    enc = encoder or ActionEventEncoder(seed=seed)
    base_cfg = config or MBPolicyConfig(pause_threshold=threshold, seed=seed)
    cfg_th = MBPolicyConfig(**{**base_cfg.__dict__, "pause_threshold": threshold})

    if policy_name == "cycle_detector_k24":
        return CycleDetectorK24Policy(k_max=24, maxlen=64, threshold=threshold, name=policy_name)
    if policy_name == "cosine_window_48":
        return CosineWindowPolicy(window_size=48, threshold=threshold, encoder=enc, name=policy_name)
    if policy_name == "stall_timer_hysteresis":
        return StallTimerHysteresisPolicy(threshold=threshold, name=policy_name)
    if policy_name in {"mb_net_progress", "mb_net_progress_float"}:
        assert csr is not None
        q_flag = (policy_name == "mb_net_progress") if quantized is None else bool(quantized)
        return MBNetProgressPolicy(csr, encoder=enc, config=cfg_th, quantized=q_flag, name=policy_name)
    if policy_name in {"mb_hysteresis_recovery", "mb_hysteresis_recovery_float"}:
        assert csr is not None
        q_flag = (policy_name == "mb_hysteresis_recovery") if quantized is None else bool(quantized)
        return MBHysteresisRecoveryPolicy(csr, encoder=enc, config=cfg_th, quantized=q_flag, name=policy_name)
    if policy_name in {"mb_load_calibrated", "mb_load_calibrated_float"}:
        assert csr is not None
        q_flag = (policy_name == "mb_load_calibrated") if quantized is None else bool(quantized)
        return MBLoadCalibratedPolicy(
            csr,
            encoder=enc,
            config=cfg_th,
            quantized=q_flag,
            name=policy_name,
            bucket_thresholds=bucket_thresholds,
        )
    return make_policy(
        policy_name,
        csr=csr,
        encoder=enc,
        threshold=threshold,
        config=cfg_th,
        quantized=bool(quantized) if quantized is not None else False,
        seed=seed,
    )


def _calibrate_load_buckets(
    *,
    csr: CSRGraph,
    encoder: ActionEventEncoder,
    base_cfg_kwargs: dict[str, Any],
    cal_cases: Sequence[TraceBankCase],
    target_fpr: float,
    quantized: bool,
    master_seed: int,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Calibrate `mb_load_calibrated` global + per-causal-load-bucket thresholds strictly on `cal`."""
    pname = "mb_load_calibrated" if quantized else "mb_load_calibrated_float"
    global_cal = calibrate_threshold_on_cal(
        lambda th: make_candidate_policy(
            pname,
            csr=csr,
            encoder=encoder,
            threshold=th,
            config=MBPolicyConfig(pause_threshold=th, **base_cfg_kwargs),
            quantized=quantized,
            seed=master_seed,
        ),
        cal_cases,
        target_fpr=target_fpr,
        adjudicate_temporal=True,
        minimize_wasted=True,
    )
    global_th = float(global_cal["threshold"])
    bucket_thresholds: dict[str, float] = {}
    for bucket in LOAD_BUCKETS:
        sub_cases = [
            c
            for c in cal_cases
            if c.events and _extract_causal_load_bucket(c.events[0]) == bucket
        ]
        n_pos = sum(1 for c in sub_cases if c.stalled)
        n_neg = sum(1 for c in sub_cases if not c.stalled)
        if n_pos >= 2 and n_neg >= 2:
            sub_cal = calibrate_threshold_on_cal(
                lambda th: make_candidate_policy(
                    pname,
                    csr=csr,
                    encoder=encoder,
                    threshold=th,
                    config=MBPolicyConfig(pause_threshold=th, **base_cfg_kwargs),
                    quantized=quantized,
                    seed=master_seed,
                ),
                sub_cases,
                target_fpr=target_fpr,
                adjudicate_temporal=True,
                minimize_wasted=True,
            )
            bucket_thresholds[bucket] = float(sub_cal["threshold"])
        else:
            bucket_thresholds[bucket] = global_th

    # Re-evaluate overall calibration metrics with bucket thresholds applied
    pol = make_candidate_policy(
        pname,
        csr=csr,
        encoder=encoder,
        threshold=global_th,
        config=MBPolicyConfig(pause_threshold=global_th, **base_cfg_kwargs),
        quantized=quantized,
        seed=master_seed,
        bucket_thresholds=bucket_thresholds,
    )
    outs = [score_episode(pol, c.events) for c in cal_cases]
    ev_metrics = _evaluate_cases_temporal(cal_cases, outs)
    cal_summary = {
        "threshold": global_th,
        "bucket_thresholds": bucket_thresholds,
        "cal_recall": round(float(ev_metrics["recall"] or 0.0), 6),
        "cal_balanced_accuracy": round(float(ev_metrics["balanced_accuracy"] or 0.0), 6),
        "cal_fpr": round(float(ev_metrics["fpr"] or 0.0), 6),
        "cal_wasted_steps_mean_all": float(ev_metrics["wasted_steps_mean_all"] or 0.0),
        "cal_delay_steps_mean": (
            float(ev_metrics["delay_steps_mean"])
            if ev_metrics["delay_steps_mean"] is not None
            else float("inf")
        ),
        "cal_premature_pauses": int(ev_metrics["premature_pauses"]),
        "cal_omissions": int(ev_metrics["omissions"]),
        "adjudicate_temporal": True,
        "feasible_target_fpr": float(ev_metrics["fpr"] or 0.0) <= target_fpr + 1e-12,
    }
    return cal_summary, bucket_thresholds


def _evaluate_cases_temporal(
    cases: Sequence[TraceBankCase],
    outputs: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Adjudicate `cases` via shared `adjudicate_temporal_episode` and compute full-precision stats."""
    if len(cases) != len(outputs):
        raise ValueError(f"Case/output length mismatch: {len(cases)} != {len(outputs)}")

    y_true = [1 if c.stalled else 0 for c in cases]
    y_score = [float(o["max_score"]) for o in outputs]
    y_pred: list[int] = []
    wasted_all: list[float] = []
    delay_vals: list[float] = []
    per_case_rows: list[dict[str, Any]] = []
    by_fam: dict[str, list[int]] = {}
    premature_cnt = 0
    omission_cnt = 0
    censored_cnt = 0
    inconclusive_cnt = 0

    for idx, (c, out) in enumerate(zip(cases, outputs)):
        by_fam.setdefault(c.family_id, []).append(idx)
        seqs = [int(ev.seq) for ev in c.events]
        adj = adjudicate_temporal_episode(
            case_id=c.case_id,
            event_seqs=seqs,
            stalled=bool(c.stalled),
            stall_start_seq=c.stall_start_seq,
            horizon_exclusive_seq=c.horizon_exclusive_seq,
            pause_seq=out.get("pause_step"),
            scores=out.get("scores"),
            decisions=out.get("decisions"),
        )
        assert math.isfinite(adj.wasted_steps) and adj.wasted_steps >= 0.0
        y_pred.append(int(adj.predicted_positive))
        wasted_all.append(float(adj.wasted_steps))
        if adj.delay_steps is not None:
            delay_vals.append(float(adj.delay_steps))
        if adj.premature_pause:
            premature_cnt += 1
        if adj.omission:
            omission_cnt += 1
        if adj.censored:
            censored_cnt += 1
        if adj.inconclusive:
            inconclusive_cnt += 1
        per_case_rows.append(
            {
                "case_id": c.case_id,
                "group_id": c.group_id,
                "family": c.family_id,
                "stalled": bool(c.stalled),
                "outcome": adj.outcome,
                "predicted_positive": int(adj.predicted_positive),
                "onset_seq": adj.stall_start_seq,
                "pause_seq": adj.pause_seq,
                "horizon_seq": adj.horizon_exclusive_seq,
                "wasted_steps": float(adj.wasted_steps),
                "delay_steps": adj.delay_steps,
                "premature_pause": adj.premature_pause,
                "omission": adj.omission,
                "false_pause": adj.false_pause,
                "inconclusive": adj.inconclusive,
            }
        )

    cls_m = binary_classification_metrics(y_true, y_pred, y_score)
    fam_breakdown: dict[str, dict[str, Any]] = {}
    for fam in TRACE_FAMILIES_V2:
        idxs = by_fam.get(fam, [])
        if not idxs:
            continue
        yt_f = [y_true[i] for i in idxs]
        yp_f = [y_pred[i] for i in idxs]
        ys_f = [y_score[i] for i in idxs]
        fm = binary_classification_metrics(yt_f, yp_f, ys_f)
        fm["wasted_steps_mean"] = float(np.mean([wasted_all[i] for i in idxs]))
        fm["premature_pauses"] = sum(1 for i in idxs if per_case_rows[i]["premature_pause"])
        fm["omissions"] = sum(1 for i in idxs if per_case_rows[i]["omission"])
        fm["false_pauses"] = sum(1 for i in idxs if per_case_rows[i]["false_pause"])
        fam_breakdown[fam] = fm

    fpr = cls_m["fpr"]
    w_arr = np.asarray(wasted_all, dtype=np.float64)
    d_arr = np.asarray(delay_vals, dtype=np.float64)
    correct = [1.0 if int(t) == int(p) else 0.0 for t, p in zip(y_true, y_pred)]
    return {
        **cls_m,
        "accuracy": float(np.mean(correct)) if correct else None,
        "productive_retry_acceptance": (1.0 - fpr) if fpr is not None else None,
        "wasted_steps_mean_all": float(np.mean(w_arr)) if w_arr.size > 0 else None,
        "wasted_steps_p95_all": float(np.percentile(w_arr, 95)) if w_arr.size > 0 else None,
        "delay_steps_mean": float(np.mean(d_arr)) if d_arr.size > 0 else None,
        "delay_steps_p95": float(np.percentile(d_arr, 95)) if d_arr.size > 0 else None,
        "premature_pauses": premature_cnt,
        "omissions": omission_cnt,
        "censored_positives": censored_cnt,
        "inconclusive_cases": inconclusive_cnt,
        "per_episode_wasted": wasted_all,
        "per_episode_predicted_positive": y_pred,
        "per_episode_correct": correct,
        "per_episode_rows": per_case_rows,
        "family_breakdown": fam_breakdown,
    }


def _selection_sort_key(cal_summary: Mapping[str, Any]) -> tuple[Any, ...]:
    """SPEC §3.2.2 selection rule: `cal_fpr <= 0.05`, min wasted, tie-break delay, -recall, -BA."""
    feasible = 1 if bool(cal_summary.get("feasible_target_fpr", False)) else 0
    fpr = float(cal_summary.get("cal_fpr") or 1.0)
    wasted = float(cal_summary.get("cal_wasted_steps_mean_all") or 1e9)
    delay = cal_summary.get("cal_delay_steps_mean")
    delay_val = float(delay) if (delay is not None and math.isfinite(float(delay))) else 1e9
    recall = float(cal_summary.get("cal_recall") or 0.0)
    ba = float(cal_summary.get("cal_balanced_accuracy") or 0.0)
    return (
        feasible,
        -fpr if not feasible else 0.0,
        -wasted,
        -delay_val,
        recall,
        ba,
    )


def _load_toml_safe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        with open(path, "rb") as fh:
            return tomllib.load(fh)
    except Exception:
        return {}


def _load_mb_bundle(repo_root: Path, master_seed: int, cache_namespace: str = "mb_governor_v1") -> tuple[GraphBundle, bool]:
    cache_dir = repo_root / "data" / "derived" / "subgraphs" / cache_namespace
    if (cache_dir / "manifest.json").is_file() and (cache_dir / "provenance.json").is_file():
        try:
            b = GraphBundle.load(cache_dir)
            if b.provenance.get("provenance") == "flywire_real":
                return b, False
        except Exception:
            pass
    n_path = repo_root / "data" / "derived" / "neurons.parquet"
    e_path = repo_root / "data" / "derived" / "edges.parquet"
    if n_path.is_file() and e_path.is_file():
        b = extract_mb_subgraph(
            cache_namespace=cache_namespace,
            repo_root=repo_root,
            neurons_path=n_path,
            edges_path=e_path,
            out_dir=cache_dir,
            allow_fixture_fallback=True,
            seed=master_seed,
        )
        return b, b.provenance.get("provenance") != "flywire_real"
    return build_mb_fixture_graph(seed=master_seed, cache_namespace=cache_namespace), True


def _write_qualify_episodes_parquet(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    table = pa.table(
        {
            "case_id": pa.array([str(r["case_id"]) for r in rows], type=pa.string()),
            "source_stage": pa.array([str(r["source_stage"]) for r in rows], type=pa.string()),
            "split": pa.array([str(r["split"]) for r in rows], type=pa.string()),
            "world_or_group_id": pa.array([str(r["world_or_group_id"]) for r in rows], type=pa.string()),
            "family": pa.array([str(r["family"]) for r in rows], type=pa.string()),
            "arm": pa.array([str(r["arm"]) for r in rows], type=pa.string()),
            "policy": pa.array([str(r["policy"]) for r in rows], type=pa.string()),
            "provenance": pa.array([str(r["provenance"]) for r in rows], type=pa.string()),
            "stalled": pa.array([bool(r["stalled"]) for r in rows], type=pa.bool_()),
            "outcome": pa.array([str(r["outcome"]) for r in rows], type=pa.string()),
            "onset_seq": pa.array([int(r["onset_seq"]) if r["onset_seq"] is not None else None for r in rows], type=pa.int64()),
            "pause_seq": pa.array([int(r["pause_seq"]) if r["pause_seq"] is not None else None for r in rows], type=pa.int64()),
            "horizon_seq": pa.array([int(r["horizon_seq"]) if r["horizon_seq"] is not None else None for r in rows], type=pa.int64()),
            "wasted_steps": pa.array([float(r["wasted_steps"]) for r in rows], type=pa.float64()),
            "delay_steps": pa.array([int(r["delay_steps"]) if r["delay_steps"] is not None else None for r in rows], type=pa.int64()),
            "premature_pause": pa.array([bool(r["premature_pause"]) for r in rows], type=pa.bool_()),
            "omission": pa.array([bool(r["omission"]) for r in rows], type=pa.bool_()),
            "false_pause": pa.array([bool(r["false_pause"]) for r in rows], type=pa.bool_()),
            "inconclusive": pa.array([bool(r["inconclusive"]) for r in rows], type=pa.bool_()),
        },
        schema=EPISODES_PARQUET_SCHEMA,
    )
    return write_parquet(path, table)


def _policy_provenance(policy_name: str, subgraph_provenance: str) -> str:
    if policy_name.startswith("mb_") or policy_name.startswith("abl_"):
        return subgraph_provenance
    return "synthetic_surrogate"


def run_governor_qualify(
    *,
    profile: str,
    run_id: str,
    offline: bool = True,
    resume: bool = False,
    max_duration_s: float | None = None,
    repo_root: Path | None = None,
    runs_root: Path | None = None,
) -> dict[str, Any]:
    """Run Phase B governor qualification (`mosca governor qualify`) and write `runs/<run_id>/governor_qualify/`."""
    del offline  # Local/offline deterministic execution; never requires network
    t_start = time.monotonic()
    started_utc = utc_now_iso()
    root = (repo_root or find_repo_root()).resolve()
    out_dir = ((runs_root or (root / "runs")).resolve()) / run_id / "governor_qualify"
    out_dir.mkdir(parents=True, exist_ok=True)

    gov_toml = _load_toml_safe(root / "configs" / "governor.toml")
    th_toml = _load_toml_safe(root / "configs" / "thresholds.toml")
    wh_toml = _load_toml_safe(root / "configs" / "warehouse.toml")
    base_toml = _load_toml_safe(root / "configs" / "base.toml")

    master_seed = int((base_toml.get("general") or {}).get("master_seed", 20261203))
    qual_cfg = load_governor_qualify_config(profile, repo_root=root)
    code_sha = get_code_fingerprint(root)
    code_tree_sha = compute_code_tree_sha(root)
    config_hash = compute_config_hash(
        {"governor": gov_toml, "thresholds": th_toml, "warehouse_qualify": qual_cfg},
        profile=profile,
    )
    lock_path = root / "data" / "raw" / "inputs.lock.json"
    dataset_lock_hash = sha256_file(lock_path) if lock_path.is_file() else "missing"

    required_files = (
        "stage.json",
        "frozen.json",
        "data_audit.json",
        "controls.json",
        "benchmarks.json",
        "episodes.parquet",
        "qualify_summary.md",
    )
    stage_path = out_dir / "stage.json"
    if resume and stage_path.is_file() and all((out_dir / f).is_file() for f in required_files):
        try:
            import json

            prev = json.loads(stage_path.read_text(encoding="utf-8"))
            if (
                prev.get("execution_status") == "complete"
                and prev.get("code_git_sha") == code_sha
                and prev.get("config_hash") == config_hash
                and (prev.get("input_hashes") or {}).get("dataset_lock_hash") == dataset_lock_hash
                and (prev.get("inputs") or {}).get("profile") == profile
            ):
                return {**prev, "resumed_skipped": True, "output_dir": str(out_dir)}
        except Exception:
            pass

    def _check_budget() -> bool:
        return max_duration_s is not None and (time.monotonic() - t_start) > float(max_duration_s)

    # 1. Generate stratified Trace Bank v2 & run anti-leakage audit
    datasets = generate_trace_bank_v2(master_seed=master_seed, profile=profile, repo_root=root)
    cal_cases = datasets["calibration"]
    hold_cases = datasets["holdout"]
    stress_cases = datasets["stress"]

    data_audit = audit_trace_bank_leakage(datasets)
    write_json(out_dir / "data_audit.json", data_audit)
    if not data_audit["passed"]:
        raise RuntimeError(f"Trace Bank v2 anti-leakage audit failed: {data_audit}")

    # 2. Load MB subgraph & encoder
    cache_ns = str((gov_toml.get("subgraph") or {}).get("cache_namespace", "mb_governor_v1"))
    bundle, used_fixture_fallback = _load_mb_bundle(root, master_seed, cache_ns)
    provenance_tag = str(bundle.provenance.get("provenance", "synthetic_surrogate"))
    csr, csr_info = build_governor_csr(bundle)
    encoder = ActionEventEncoder(seed=master_seed)

    pol_raw = gov_toml.get("policy") or {}
    target_fpr = float(pol_raw.get("target_false_pause_rate", 0.05))
    base_hp: dict[str, Any] = {
        "active_fraction": float(pol_raw.get("active_fraction", 0.10)),
        "habituation_decay": float(pol_raw.get("habituation_decay", 0.80)),
        "progress_recovery": float(pol_raw.get("progress_recovery", 0.25)),
        "h_min": float(pol_raw.get("h_min", 0.05)),
        "q_shift": int(pol_raw.get("q_shift", 10)),
        "q_fallback_shift": int(pol_raw.get("q_fallback_shift", 9)),
        "seed": master_seed,
    }
    th_gov = th_toml.get("governor") or {}
    m02_recall_min = float(th_gov.get("m02_loop_recall_min", 0.90))
    m02_fpr_max = float(th_gov.get("m02_false_pause_max", 0.05))
    m02_accept_min = float(th_gov.get("m02_productive_retry_accept_min", 0.95))
    m03_red_min = float(th_gov.get("m03_wasted_step_reduction_min", 0.20))
    m03_fpr_diff_max = float(th_gov.get("m03_false_pause_degradation_max", 0.02))
    m06_ref_parity_min = float(th_gov.get("m06_fixed_ref_parity_exact", 1.0))
    m06_float_fixed_min = float(th_gov.get("m06_float_fixed_min", 0.95))
    m06_p95_max_ms = float(th_gov.get("m06_p95_max_ms", 5.0))

    # 3. Calibrate strictly on `calibration` split using adjudicate_temporal_episode
    cal_summaries: dict[str, dict[str, Any]] = {}
    policies_to_calibrate = (
        "mb_float",
        "mb_q10",
        "mb_net_progress",
        "mb_net_progress_float",
        "mb_hysteresis_recovery",
        "mb_hysteresis_recovery_float",
        *STRONG_BASELINE_POLICIES,
        "encoder_only_control",
        "random_sparse",
    )
    for pname in policies_to_calibrate:
        is_q = pname in {"mb_q10", "mb_net_progress", "mb_hysteresis_recovery", "random_sparse"}
        cal_res = calibrate_threshold_on_cal(
            lambda th, pn=pname, qf=is_q: make_candidate_policy(
                pn,
                csr=csr,
                encoder=encoder,
                threshold=th,
                config=MBPolicyConfig(pause_threshold=th, **base_hp),
                quantized=qf,
                seed=master_seed,
            ),
            cal_cases,
            target_fpr=target_fpr,
            adjudicate_temporal=True,
            minimize_wasted=True,
        )
        # Ensure `cal_delay_steps_mean` is recorded for tie-breaking
        pol_probe = make_candidate_policy(
            pname,
            csr=csr,
            encoder=encoder,
            threshold=float(cal_res["threshold"]),
            config=MBPolicyConfig(pause_threshold=float(cal_res["threshold"]), **base_hp),
            quantized=is_q,
            seed=master_seed,
        )
        probe_outs = [score_episode(pol_probe, c.events) for c in cal_cases]
        probe_eval = _evaluate_cases_temporal(cal_cases, probe_outs)
        cal_res["cal_delay_steps_mean"] = (
            float(probe_eval["delay_steps_mean"])
            if probe_eval["delay_steps_mean"] is not None
            else float("inf")
        )
        cal_summaries[pname] = cal_res

    # Candidate 3: `mb_load_calibrated` (both quantized and float64)
    load_q_sum, load_q_buckets = _calibrate_load_buckets(
        csr=csr,
        encoder=encoder,
        base_cfg_kwargs=base_hp,
        cal_cases=cal_cases,
        target_fpr=target_fpr,
        quantized=True,
        master_seed=master_seed,
    )
    load_f_sum, load_f_buckets = _calibrate_load_buckets(
        csr=csr,
        encoder=encoder,
        base_cfg_kwargs=base_hp,
        cal_cases=cal_cases,
        target_fpr=target_fpr,
        quantized=False,
        master_seed=master_seed,
    )
    cal_summaries["mb_load_calibrated"] = load_q_sum
    cal_summaries["mb_load_calibrated_float"] = load_f_sum

    # Check Q10 saturation on calibration; fall back to Q9 if >0
    q_sat_probe = make_candidate_policy(
        "mb_q10",
        csr=csr,
        encoder=encoder,
        threshold=float(cal_summaries["mb_q10"]["threshold"]),
        config=MBPolicyConfig(pause_threshold=float(cal_summaries["mb_q10"]["threshold"]), **base_hp),
        quantized=True,
        seed=master_seed,
    )
    for c in cal_cases:
        score_episode(q_sat_probe, c.events)
    used_q9_fallback = q_sat_probe.saturation_count > 0
    if used_q9_fallback:
        base_hp["q_shift"] = int(base_hp["q_fallback_shift"])
        cal_summaries["mb_q9"] = calibrate_threshold_on_cal(
            lambda th: make_candidate_policy(
                "mb_q9",
                csr=csr,
                encoder=encoder,
                threshold=th,
                config=MBPolicyConfig(pause_threshold=th, **base_hp),
                quantized=True,
                seed=master_seed,
            ),
            cal_cases,
            target_fpr=target_fpr,
            adjudicate_temporal=True,
            minimize_wasted=True,
        )

    # Select best bounded MB candidate and best strong baseline strictly on `cal`
    v1_q_name = "mb_q9" if used_q9_fallback else "mb_q10"
    cand_pool = (v1_q_name, "mb_net_progress", "mb_hysteresis_recovery", "mb_load_calibrated")
    selected_candidate_name = max(cand_pool, key=lambda n: _selection_sort_key(cal_summaries[n]))
    float_counterpart_map = {
        "mb_q10": "mb_float",
        "mb_q9": "mb_float",
        "mb_net_progress": "mb_net_progress_float",
        "mb_hysteresis_recovery": "mb_hysteresis_recovery_float",
        "mb_load_calibrated": "mb_load_calibrated_float",
    }
    selected_float_name = float_counterpart_map[selected_candidate_name]

    best_baseline_name = max(
        STRONG_BASELINE_POLICIES,
        key=lambda b: _selection_sort_key(cal_summaries[b]),
    )

    # Build & calibrate 5-10 valid rewired controls on `cal` ONLY (with up to 3 retries per seed)
    n_rewire_seeds = int(qual_cfg["rewire_seeds"])
    rewired_graphs: dict[str, CSRGraph] = {}
    rewired_logs: list[dict[str, Any]] = []
    for rs_idx in range(n_rewire_seeds):
        r_name = f"rewired_seed_{rs_idx}"
        r_csr: CSRGraph | None = None
        r_chk = None
        r_seed_used = 0
        attempt_used = 0
        for attempt in range(3):
            attempt_used = attempt + 1
            r_seed_used = derive_seed(master_seed, "governor_rewire_v2", f"attempt_{attempt}", f"seed_{rs_idx}")
            cand_csr, cand_chk = build_rewired_mb_control(csr, seed=r_seed_used, control_name=r_name)
            r_csr = cand_csr
            r_chk = cand_chk
            if cand_chk.valid:
                break
        assert r_csr is not None and r_chk is not None
        rewired_graphs[r_name] = r_csr
        rewired_logs.append(
            {
                "name": r_name,
                "seed": str(r_seed_used),
                "attempts": attempt_used,
                "swap_acceptance_pct": r_chk.swap_acceptance_pct,
                "edge_jaccard": r_chk.edge_jaccard,
                "edges_changed_frac": round(1.0 - float(r_chk.edge_jaccard), 6),
                "paths_to_output": r_chk.paths_to_output,
                "in_degree_l1_diff": r_chk.in_degree_l1_diff,
                "out_degree_l1_diff": r_chk.out_degree_l1_diff,
                "duplicates": r_chk.duplicates,
                "self_loops": r_chk.self_loops,
                "weight_multiset_preserved": r_chk.weight_multiset_preserved,
                "valid": bool(r_chk.valid),
            }
        )
        cal_summaries[r_name] = calibrate_threshold_on_cal(
            lambda th, rc=r_csr: make_candidate_policy(
                selected_candidate_name,
                csr=rc,
                encoder=encoder,
                threshold=th,
                config=MBPolicyConfig(pause_threshold=th, **base_hp),
                quantized=True,
                seed=master_seed,
                bucket_thresholds={b: th for b in LOAD_BUCKETS},
            ),
            cal_cases,
            target_fpr=target_fpr,
            adjudicate_temporal=True,
            minimize_wasted=True,
        )

    m04_rewired_controls_valid = (
        len(rewired_logs) == n_rewire_seeds and all(bool(item["valid"]) for item in rewired_logs)
    )

    selected_thresh = float(cal_summaries[selected_candidate_name]["threshold"])
    selected_float_thresh = float(cal_summaries[selected_float_name]["threshold"])
    frozen_mb_cfg = MBPolicyConfig(pause_threshold=selected_thresh, **base_hp)

    # Freeze configuration strictly BEFORE opening holdout / stress
    frozen_payload = {
        "schema_version": "governor_qualify_frozen_v2",
        "created_utc": utc_now_iso(),
        "profile": profile,
        "master_seed": master_seed,
        "code_sha": code_sha,
        "code_tree_sha256": code_tree_sha,
        "config_hash": config_hash,
        "dataset_lock_hash": dataset_lock_hash,
        "subgraph_hash": bundle.bundle_hash(),
        "provenance": provenance_tag,
        "used_fixture_fallback": used_fixture_fallback,
        "used_q9_fallback": used_q9_fallback,
        "q_shift_active": int(base_hp["q_shift"]),
        "input_adapter_spec": encoder.spec_dict(),
        "load_buckets": {"low": "<=4", "medium": "5..16", "high": ">16"},
        "search_bounds": {"target_false_pause_rate": target_fpr, "grid_steps": 81},
        "mb_hyperparams": base_hp,
        "selected_candidate": {
            "policy": selected_candidate_name,
            "float_counterpart": selected_float_name,
            "threshold": selected_thresh,
            "float_threshold": selected_float_thresh,
            "bucket_thresholds": load_q_buckets if selected_candidate_name == "mb_load_calibrated" else None,
        },
        "best_baseline": {
            "policy": best_baseline_name,
            "threshold": float(cal_summaries[best_baseline_name]["threshold"]),
        },
        "calibrated_thresholds": {k: float(v["threshold"]) for k, v in cal_summaries.items()},
        "calibration_summaries": cal_summaries,
        "thresholds": dict(th_gov),
        "qualify_counts": qual_cfg,
    }
    write_json(out_dir / "frozen.json", frozen_payload)

    if _check_budget():
        partial = {
            "stage": "governor_qualify",
            "run_id": run_id,
            "execution_status": "partial",
            "technical_verdict": "inconclusive",
            "started_utc": started_utc,
            "finished_utc": utc_now_iso(),
            "duration_s": round(time.monotonic() - t_start, 4),
            "inputs": {"profile": profile},
            "input_hashes": {"dataset_lock_hash": dataset_lock_hash},
            "code_git_sha": code_sha,
            "config_hash": config_hash,
            "pending_reasons": ["max_duration_exceeded_after_calibration"],
        }
        write_json(stage_path, partial)
        return {**partial, "output_dir": str(out_dir)}

    # 4. Build frozen evaluation policies & open holdout / stress
    eval_policies: dict[str, Any] = {}
    for pname in (
        "mb_float",
        v1_q_name,
        "mb_net_progress",
        "mb_net_progress_float",
        "mb_hysteresis_recovery",
        "mb_hysteresis_recovery_float",
        "mb_load_calibrated",
        "mb_load_calibrated_float",
        "random_sparse",
        *STRONG_BASELINE_POLICIES,
        "encoder_only_control",
    ):
        th = float(cal_summaries[pname]["threshold"])
        is_q = pname in {
            v1_q_name,
            "mb_net_progress",
            "mb_hysteresis_recovery",
            "mb_load_calibrated",
            "random_sparse",
        }
        b_ths = (
            load_q_buckets
            if pname == "mb_load_calibrated"
            else (load_f_buckets if pname == "mb_load_calibrated_float" else None)
        )
        eval_policies[pname] = make_candidate_policy(
            pname,
            csr=csr,
            encoder=encoder,
            threshold=th,
            config=MBPolicyConfig(pause_threshold=th, **base_hp),
            quantized=is_q,
            seed=master_seed,
            bucket_thresholds=b_ths,
        )

    # Ablations evaluated with frozen candidate hyperparameters per SPEC §3.2.2
    for abl_name in ("abl_no_apl", "abl_no_habituation", "abl_no_progress"):
        eval_policies[abl_name] = make_candidate_policy(
            abl_name,
            csr=csr,
            encoder=encoder,
            threshold=selected_thresh,
            config=frozen_mb_cfg,
            quantized=True,
            seed=master_seed,
        )

    for r_name, r_csr in rewired_graphs.items():
        r_th = float(cal_summaries[r_name]["threshold"])
        eval_policies[r_name] = make_candidate_policy(
            selected_candidate_name,
            csr=r_csr,
            encoder=encoder,
            threshold=r_th,
            config=MBPolicyConfig(pause_threshold=r_th, **base_hp),
            quantized=True,
            seed=master_seed,
            bucket_thresholds={b: r_th for b in LOAD_BUCKETS},
        )

    results_by_split: dict[str, dict[str, dict[str, Any]]] = {"holdout": {}, "stress": {}}
    parquet_rows: list[dict[str, Any]] = []
    for split_name, split_cases in (("holdout", hold_cases), ("stress", stress_cases)):
        for pname, pol in eval_policies.items():
            outs = [score_episode(pol, c.events) for c in split_cases]
            ev_res = _evaluate_cases_temporal(split_cases, outs)
            results_by_split[split_name][pname] = ev_res
            prov = _policy_provenance(pname, provenance_tag)
            for row, c in zip(ev_res["per_episode_rows"], split_cases):
                parquet_rows.append(
                    {
                        "case_id": row["case_id"],
                        "source_stage": "governor_qualify",
                        "split": split_name,
                        "world_or_group_id": c.group_id,
                        "family": row["family"],
                        "arm": "governor_qualify",
                        "policy": pname,
                        "provenance": prov,
                        "stalled": row["stalled"],
                        "outcome": row["outcome"],
                        "onset_seq": row["onset_seq"],
                        "pause_seq": row["pause_seq"],
                        "horizon_seq": row["horizon_seq"],
                        "wasted_steps": row["wasted_steps"],
                        "delay_steps": row["delay_steps"],
                        "premature_pause": row["premature_pause"],
                        "omission": row["omission"],
                        "false_pause": row["false_pause"],
                        "inconclusive": row["inconclusive"],
                    }
                )

    _write_qualify_episodes_parquet(out_dir / "episodes.parquet", parquet_rows)

    # 5. Statistical evaluation M02, M03, M04 (2,000-sample paired group bootstrap)
    n_resamples = int(qual_cfg["bootstrap_resamples"])
    hold_groups = [c.group_id for c in hold_cases]
    cand_hold = results_by_split["holdout"][selected_candidate_name]
    base_hold = results_by_split["holdout"][best_baseline_name]

    # M02 corrected
    m02_pass = (
        cand_hold["recall"] is not None
        and float(cand_hold["recall"]) >= m02_recall_min
        and cand_hold["fpr"] is not None
        and float(cand_hold["fpr"]) <= m02_fpr_max
        and cand_hold["productive_retry_acceptance"] is not None
        and float(cand_hold["productive_retry_acceptance"]) >= m02_accept_min
    )
    m02_verdict = "passes" if m02_pass else "fails"

    # M03 corrected (paired_group_bootstrap_ratio with zero-denominator fallback)
    m03_boot = paired_group_bootstrap_ratio(
        hold_groups,
        cand_hold["per_episode_wasted"],
        base_hold["per_episode_wasted"],
        n_resamples=n_resamples,
        seed=derive_seed(master_seed, "governor_qualify_boot", "holdout", "m03_ratio"),
    )
    fpr_diff = (
        float(cand_hold["fpr"]) - float(base_hold["fpr"])
        if (cand_hold["fpr"] is not None and base_hold["fpr"] is not None)
        else None
    )
    if m03_boot["zero_denominator"]:
        m03_verdict = (
            "passes"
            if (m03_boot["point_cand"] == 0.0 and fpr_diff is not None and fpr_diff <= m03_fpr_diff_max)
            else "inconclusive"
        )
    else:
        rel_red = m03_boot["relative_reduction"]
        ci_low = m03_boot["ci_low"]
        ci_high = m03_boot["ci_high"]
        if (
            rel_red is not None
            and ci_low is not None
            and rel_red >= m03_red_min
            and ci_low > 0.0
            and fpr_diff is not None
            and fpr_diff <= m03_fpr_diff_max
        ):
            m03_verdict = "passes"
        elif rel_red is not None and ci_low is not None and ci_high is not None and rel_red >= m03_red_min and ci_low <= 0.0 <= ci_high:
            m03_verdict = "inconclusive"
        else:
            m03_verdict = "fails"

    # M04 topology & mechanism
    rewired_correct_by_seed = {
        r_name: results_by_split["holdout"][r_name]["per_episode_correct"]
        for r_name in sorted(rewired_graphs.keys())
    }
    rewired_boot = evaluate_rewired_contrast(
        hold_groups,
        cand_hold["per_episode_correct"],
        rewired_correct_by_seed,
        n_resamples=n_resamples,
        seed=derive_seed(master_seed, "governor_qualify_boot", "holdout", "m04_rewired"),
    )
    seed_matrix = np.asarray([rewired_correct_by_seed[s] for s in sorted(rewired_graphs.keys())], dtype=np.float64)
    per_unit_rewired_median = np.median(seed_matrix, axis=0) if seed_matrix.size > 0 else np.zeros(len(hold_cases))
    exact_rewired_diff = paired_exact_binary_diff(
        hold_groups,
        cand_hold["per_episode_correct"],
        per_unit_rewired_median.tolist(),
    )
    rewired_seed_dist = {
        r_name: {
            "accuracy": results_by_split["holdout"][r_name]["accuracy"],
            "balanced_accuracy": results_by_split["holdout"][r_name]["balanced_accuracy"],
            "recall": results_by_split["holdout"][r_name]["recall"],
            "fpr": results_by_split["holdout"][r_name]["fpr"],
            "wasted_steps_mean_all": results_by_split["holdout"][r_name]["wasted_steps_mean_all"],
        }
        for r_name in sorted(rewired_graphs.keys())
    }
    rewired_bas = [
        float(v["balanced_accuracy"])
        for v in rewired_seed_dist.values()
        if v["balanced_accuracy"] is not None
    ]
    rewired_median_ba = float(np.median(rewired_bas)) if rewired_bas else None
    cand_acc = float(cand_hold["accuracy"] or 0.0)
    rew_med_acc = float(rewired_boot["rewired_median_point"] or 0.0)
    ceiling_detected = cand_acc >= 0.97 and rew_med_acc >= 0.97

    delta_correct = rewired_boot["delta"]
    rew_ci_low = rewired_boot["ci_low"]
    rew_ci_high = rewired_boot["ci_high"]
    if not m04_rewired_controls_valid or delta_correct is None or rew_ci_low is None:
        m04_topology_verdict = "inconclusive"
    elif delta_correct >= 0.03 and rew_ci_low > 0.0:
        m04_topology_verdict = "passes"
    elif ceiling_detected or (delta_correct >= 0.03 and rew_ci_high is not None and rew_ci_low <= 0.0 <= rew_ci_high):
        m04_topology_verdict = "inconclusive"
    else:
        m04_topology_verdict = "fails"

    ablations_summary = {
        abl: {
            "recall": results_by_split["holdout"][abl]["recall"],
            "fpr": results_by_split["holdout"][abl]["fpr"],
            "balanced_accuracy": results_by_split["holdout"][abl]["balanced_accuracy"],
            "wasted_steps_mean_all": results_by_split["holdout"][abl]["wasted_steps_mean_all"],
            "delta_wasted_vs_candidate": (
                float(results_by_split["holdout"][abl]["wasted_steps_mean_all"])
                - float(cand_hold["wasted_steps_mean_all"])
            ),
        }
        for abl in ("abl_no_apl", "abl_no_habituation", "abl_no_progress")
    }

    controls_payload = {
        "schema_version": "governor_qualify_controls_v2",
        "m04_rewired_controls_valid": m04_rewired_controls_valid,
        "m04_topology_verdict": m04_topology_verdict,
        "rewired_seeds_count": n_rewire_seeds,
        "rewired_structural_checks": rewired_logs,
        "rewired_contrast": {
            **rewired_boot,
            "rewired_median_ba": rewired_median_ba,
            "candidate_ba": cand_hold["balanced_accuracy"],
            "ba_delta": (
                float(cand_hold["balanced_accuracy"]) - rewired_median_ba
                if (cand_hold["balanced_accuracy"] is not None and rewired_median_ba is not None)
                else None
            ),
            "per_seed_distribution": rewired_seed_dist,
            "paired_exact_binary_diff": exact_rewired_diff,
            "ceiling_check": {
                "detected": ceiling_detected,
                "candidate_accuracy": cand_acc,
                "rewired_median_accuracy": rew_med_acc,
                "threshold": 0.97,
            },
        },
        "encoder_only_control": {
            "recall": results_by_split["holdout"]["encoder_only_control"]["recall"],
            "fpr": results_by_split["holdout"]["encoder_only_control"]["fpr"],
            "balanced_accuracy": results_by_split["holdout"]["encoder_only_control"]["balanced_accuracy"],
            "wasted_steps_mean_all": results_by_split["holdout"]["encoder_only_control"]["wasted_steps_mean_all"],
        },
        "random_sparse": {
            "recall": results_by_split["holdout"]["random_sparse"]["recall"],
            "fpr": results_by_split["holdout"]["random_sparse"]["fpr"],
            "balanced_accuracy": results_by_split["holdout"]["random_sparse"]["balanced_accuracy"],
            "wasted_steps_mean_all": results_by_split["holdout"]["random_sparse"]["wasted_steps_mean_all"],
        },
        "ablations": ablations_summary,
    }
    write_json(out_dir / "controls.json", controls_payload)

    # 6. M05-M06: Closed-loop toy replays, float vs fixed parity (all candidates + selected), & IPC benchmarks
    n_toy = 6 if profile == "smoke" else 18
    toy_specs = build_toy_task_specs(master_seed=master_seed, count=n_toy)
    toy_cand = [
        run_toy_task_closed_loop(
            sp,
            make_candidate_policy(
                selected_candidate_name,
                csr=csr,
                encoder=encoder,
                threshold=selected_thresh,
                config=frozen_mb_cfg,
                quantized=True,
                seed=master_seed,
                bucket_thresholds=load_q_buckets if selected_candidate_name == "mb_load_calibrated" else None,
            ),
            policy_name=selected_candidate_name,
        )
        for sp in toy_specs
    ]
    toy_base = [
        run_toy_task_closed_loop(
            sp,
            make_candidate_policy(
                best_baseline_name,
                encoder=encoder,
                threshold=float(cal_summaries[best_baseline_name]["threshold"]),
                seed=master_seed,
            ),
            policy_name=best_baseline_name,
        )
        for sp in toy_specs
    ]
    toy_none = [run_toy_task_closed_loop(sp, None, policy_name="no_governor") for sp in toy_specs]

    all_eval_cases = [*hold_cases, *stress_cases]
    parity_by_family: dict[str, dict[str, Any]] = {}
    for q_name, f_name in (
        (v1_q_name, "mb_float"),
        ("mb_net_progress", "mb_net_progress_float"),
        ("mb_hysteresis_recovery", "mb_hysteresis_recovery_float"),
        ("mb_load_calibrated", "mb_load_calibrated_float"),
    ):
        q_th = float(cal_summaries[q_name]["threshold"])
        f_th = float(cal_summaries[f_name]["threshold"])
        # Compare quantized vs float at IDENTICAL threshold (`q_th`) for exact arithmetic parity,
        # AND deterministic reference parity (two independent quantized instances)
        b_q = load_q_buckets if q_name == "mb_load_calibrated" else None
        b_q_same = {b: q_th for b in LOAD_BUCKETS} if q_name == "mb_load_calibrated" else None
        pol_qa = make_candidate_policy(
            q_name,
            csr=csr,
            encoder=encoder,
            threshold=q_th,
            config=MBPolicyConfig(pause_threshold=q_th, **base_hp),
            quantized=True,
            seed=master_seed,
            bucket_thresholds=b_q,
        )
        pol_qb = make_candidate_policy(
            q_name,
            csr=csr,
            encoder=encoder,
            threshold=q_th,
            config=MBPolicyConfig(pause_threshold=q_th, **base_hp),
            quantized=True,
            seed=master_seed,
            bucket_thresholds=b_q,
        )
        pol_f = make_candidate_policy(
            f_name,
            csr=csr,
            encoder=encoder,
            threshold=q_th,
            config=MBPolicyConfig(pause_threshold=q_th, **base_hp),
            quantized=False,
            seed=master_seed,
            bucket_thresholds=b_q if b_q is not None else b_q_same,
        )
        ep_ff = 0
        ep_qq = 0
        step_ff = 0
        step_qq = 0
        total_steps = 0
        for c in all_eval_cases:
            oqa = score_episode(pol_qa, c.events)
            oqb = score_episode(pol_qb, c.events)
            of = score_episode(pol_f, c.events)
            if oqa["predicted_pause"] == of["predicted_pause"]:
                ep_ff += 1
            if oqa["predicted_pause"] == oqb["predicted_pause"] and oqa["decisions"] == oqb["decisions"]:
                ep_qq += 1
            for dqa, dqb, df in zip(oqa["decisions"], oqb["decisions"], of["decisions"]):
                total_steps += 1
                if dqa == df:
                    step_ff += 1
                if dqa == dqb:
                    step_qq += 1
        n_c = max(1, len(all_eval_cases))
        parity_by_family[q_name] = {
            "quantized_ref_episode_parity": round(ep_qq / n_c, 6),
            "quantized_ref_step_parity": round(step_qq / max(1, total_steps), 6),
            "float_fixed_episode_parity": round(ep_ff / n_c, 6),
            "float_fixed_step_parity": round(step_ff / max(1, total_steps), 6),
            "saturation_count": int(pol_qa.saturation_count),
            "calibrated_float_threshold": f_th,
        }

    sel_parity = parity_by_family[selected_candidate_name]

    bench_toml = base_toml.get("benchmark") or {}
    ops_per_round = int(bench_toml.get("min_ops_smoke", 30) if profile == "smoke" else bench_toml.get("min_ops_standard", 200))
    sess_bench = run_session_benchmarks(
        csr,
        config=frozen_mb_cfg,
        session_loads=[1, 8, 32],
        warmup_ops=int(bench_toml.get("warmup_ops", 20)),
        rounds=int(bench_toml.get("rounds", 3)),
        ops_per_round=ops_per_round,
        repo_root=root,
    )
    sess_bench.pop("raw_samples", None)
    max_ipc_p95 = max(
        (v["e2e"]["p95_ms"] for v in sess_bench["local_ipc"].values() if v["e2e"]["p95_ms"] is not None),
        default=None,
    )
    max_in_p95 = max(
        (v["e2e"]["p95_ms"] for v in sess_bench["in_process"].values() if v["e2e"]["p95_ms"] is not None),
        default=None,
    )

    benchmarks_payload = {
        "schema_version": "governor_qualify_benchmarks_v2",
        "selected_candidate": selected_candidate_name,
        "parity": sel_parity,
        "parity_all_candidates": parity_by_family,
        "closed_loop_toy_tasks": {
            "n_tasks": len(toy_specs),
            "candidate_wasted_mean": float(np.mean([r.wasted_steps for r in toy_cand])),
            "baseline_wasted_mean": float(np.mean([r.wasted_steps for r in toy_base])),
            "no_governor_wasted_mean": float(np.mean([r.wasted_steps for r in toy_none])),
            "candidate_prod_ok": sum(1 for r in toy_cand if (not r.expected_stalled) and r.goal_achieved),
            "candidate_prod_n": sum(1 for r in toy_cand if not r.expected_stalled),
            "candidate_loop_ok": sum(1 for r in toy_cand if r.expected_stalled and r.correct_pause),
            "candidate_loop_n": sum(1 for r in toy_cand if r.expected_stalled),
        },
        "session_benchmarks": sess_bench,
        "max_in_process_p95_ms": max_in_p95,
        "max_local_ipc_p95_ms": max_ipc_p95,
        "target_p95_ms": m06_p95_max_ms,
        "peak_rss_mib": round(get_rss_mib(), 3),
    }
    write_json(out_dir / "benchmarks.json", benchmarks_payload)

    m06_pass = (
        sel_parity["quantized_ref_episode_parity"] >= m06_ref_parity_min
        and sel_parity["float_fixed_episode_parity"] >= m06_float_fixed_min
        and max_ipc_p95 is not None
        and max_ipc_p95 <= m06_p95_max_ms
    )
    m06_verdict = "passes" if m06_pass else "fails"

    if any(v == "fails" for v in (m02_verdict, m03_verdict, m06_verdict)):
        tech_verdict = "fails"
    elif any(v == "inconclusive" for v in (m02_verdict, m03_verdict, m04_topology_verdict, m06_verdict)):
        tech_verdict = "inconclusive"
    elif m04_topology_verdict == "fails":
        tech_verdict = "fails"
    else:
        tech_verdict = "passes"

    # Write human-readable qualify_summary.md
    summary_lines = [
        "# Governor Qualify (Phase B) — Summary",
        "",
        f"- **Run ID:** `{run_id}` | **Profile:** `{profile}` | **Provenance:** `{provenance_tag}`",
        f"- **Selected Candidate (Cal Only):** `{selected_candidate_name}` (threshold=`{selected_thresh}`)",
        f"- **Best Strong Baseline (Cal Only):** `{best_baseline_name}` (threshold=`{cal_summaries[best_baseline_name]['threshold']}`)",
        "",
        "## M02–M06 Verdicts",
        f"- **M02 (Detection & False Pauses):** `{m02_verdict}` (recall=`{cand_hold['recall']:.4f}`, fpr=`{cand_hold['fpr']:.4f}`, accept=`{cand_hold['productive_retry_acceptance']:.4f}`, premature=`{cand_hold['premature_pauses']}`, omissions=`{cand_hold['omissions']}`)",
        f"- **M03 (Wasted Steps vs `{best_baseline_name}`):** `{m03_verdict}` (reduction=`{m03_boot['relative_reduction']}`, CI=`[{m03_boot['ci_low']}, {m03_boot['ci_high']}]`, fpr_diff=`{fpr_diff}`)",
        f"- **M04 (Rewired Topology):** `m04_rewired_controls_valid={m04_rewired_controls_valid}`, `m04_topology_verdict={m04_topology_verdict}` (delta_correct=`{delta_correct}`, CI=`[{rew_ci_low}, {rew_ci_high}]`, rewired_median_ba=`{rewired_median_ba}`)",
        f"- **M06 (Parity & Latency):** `{m06_verdict}` (q_ref=`{sel_parity['quantized_ref_episode_parity']}`, float_fixed=`{sel_parity['float_fixed_episode_parity']}`, ipc_p95_ms=`{max_ipc_p95}`)",
        "",
        "## Holdout Policy Comparison",
        "| Policy | Recall | FPR | BA | Wasted Mean | Premature | Omissions |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for pname in (
        selected_candidate_name,
        selected_float_name,
        v1_q_name,
        "mb_net_progress",
        "mb_hysteresis_recovery",
        "mb_load_calibrated",
        *STRONG_BASELINE_POLICIES,
        "encoder_only_control",
        "random_sparse",
        "abl_no_apl",
        "abl_no_habituation",
        "abl_no_progress",
    ):
        if pname not in results_by_split["holdout"]:
            continue
        m = results_by_split["holdout"][pname]
        summary_lines.append(
            f"| `{pname}` | {m['recall']:.4f} | {m['fpr']:.4f} | {m['balanced_accuracy']:.4f} | "
            f"{m['wasted_steps_mean_all']:.4f} | {m['premature_pauses']} | {m['omissions']} |"
        )
    summary_lines.append("")
    (out_dir / "qualify_summary.md").write_text("\n".join(summary_lines), encoding="utf-8")

    stage_payload: dict[str, Any] = {
        "stage": "governor_qualify",
        "run_id": run_id,
        "execution_status": "partial" if used_fixture_fallback else "complete",
        "technical_verdict": tech_verdict,
        "started_utc": started_utc,
        "finished_utc": utc_now_iso(),
        "duration_s": round(time.monotonic() - t_start, 4),
        "inputs": {
            "profile": profile,
            "provenance": provenance_tag,
            "cal_count": len(cal_cases),
            "holdout_count": len(hold_cases),
            "stress_count": len(stress_cases),
            "rewire_seeds": n_rewire_seeds,
        },
        "input_hashes": {
            "dataset_lock_hash": dataset_lock_hash,
            "subgraph_bundle_hash": bundle.bundle_hash(),
        },
        "code_git_sha": code_sha,
        "config_hash": config_hash,
        "seeds": {"master_seed": master_seed, "rewire_seeds": n_rewire_seeds},
        "metrics_summary": {
            "selected_candidate": selected_candidate_name,
            "best_baseline": best_baseline_name,
            "m02_verdict": m02_verdict,
            "m03_verdict": m03_verdict,
            "m04_rewired_controls_valid": m04_rewired_controls_valid,
            "m04_topology_verdict": m04_topology_verdict,
            "m06_verdict": m06_verdict,
            "holdout_recall": cand_hold["recall"],
            "holdout_fpr": cand_hold["fpr"],
            "holdout_ba": cand_hold["balanced_accuracy"],
            "holdout_wasted_mean": cand_hold["wasted_steps_mean_all"],
            "baseline_wasted_mean": base_hold["wasted_steps_mean_all"],
            "m03_relative_reduction": m03_boot["relative_reduction"],
            "m03_ci_low": m03_boot["ci_low"],
            "m03_ci_high": m03_boot["ci_high"],
            "m03_valid_resamples": m03_boot["valid_resamples"],
            "m04_delta_correct": delta_correct,
            "m04_ci_low": rew_ci_low,
            "m04_ci_high": rew_ci_high,
            "rewired_median_ba": rewired_median_ba,
            "q_ref_parity": sel_parity["quantized_ref_episode_parity"],
            "float_fixed_parity": sel_parity["float_fixed_episode_parity"],
            "max_local_ipc_p95_ms": max_ipc_p95,
            "peak_rss_mib": benchmarks_payload["peak_rss_mib"],
        },
        "holdout_family_breakdown": cand_hold["family_breakdown"],
        "output_dir": str(out_dir),
        "pending_reasons": ["hardware_board_transfer_pending"] + (["flywire_absent_used_mb_fixture"] if used_fixture_fallback else []),
    }
    write_json(stage_path, stage_payload)
    return stage_payload


__all__ = [
    "BOUNDED_CANDIDATE_POLICIES",
    "CycleDetectorK24Policy",
    "EPISODES_PARQUET_SCHEMA",
    "LOAD_BUCKETS",
    "MBHysteresisRecoveryPolicy",
    "MBLoadCalibratedPolicy",
    "MBNetProgressPolicy",
    "STRONG_BASELINE_POLICIES",
    "StallTimerHysteresisPolicy",
    "make_candidate_policy",
    "run_governor_qualify",
]
