"""Stratified Trace Bank v2 (`E02`) with causal metadata, anti-leakage audits, and v2 families."""

from __future__ import annotations

import hashlib
import json
import math
import tomllib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from mosca.artifacts import ActionEvent, CaseRecord, LabelRecord
from mosca.governor.schema import ActionEventEncoder, normalize_params_signature
from mosca.runtime import find_repo_root
from mosca.seeds import audit_split_cases, derive_seed, format_seed_fields, rng_from_seed

TRACE_FAMILIES_V2: tuple[str, ...] = (
    "exact_repetition",
    "long_structural_cycle",
    "noisy_progress",
    "productive_wait",
    "context_switch",
    "recovery_and_scale",
)

DEFAULT_GOVERNOR_QUALIFY_PROFILES: dict[str, dict[str, int]] = {
    "smoke": {
        "cal_count": 16,
        "holdout_count": 24,
        "stress_count": 12,
        "rewire_seeds": 5,
        "bootstrap_resamples": 2000,
    },
    "standard": {
        "cal_count": 120,
        "holdout_count": 360,
        "stress_count": 80,
        "rewire_seeds": 10,
        "bootstrap_resamples": 2000,
    },
    "extended": {
        "cal_count": 180,
        "holdout_count": 480,
        "stress_count": 120,
        "rewire_seeds": 10,
        "bootstrap_resamples": 2000,
    },
}


def load_governor_qualify_config(
    profile: str,
    *,
    repo_root: Path | None = None,
) -> dict[str, int]:
    """Load `[governor_qualify.<profile>]` from `configs/warehouse.toml` with safe identical defaults."""
    if profile not in DEFAULT_GOVERNOR_QUALIFY_PROFILES:
        raise ValueError(
            f"Unknown governor qualify profile {profile!r}; "
            f"expected one of {sorted(DEFAULT_GOVERNOR_QUALIFY_PROFILES)}"
        )
    cfg = dict(DEFAULT_GOVERNOR_QUALIFY_PROFILES[profile])
    root = repo_root or find_repo_root()
    toml_path = root / "configs" / "warehouse.toml"
    if toml_path.is_file():
        try:
            with open(toml_path, "rb") as fh:
                parsed = tomllib.load(fh)
            section = (parsed.get("governor_qualify") or {}).get(profile)
            if isinstance(section, dict):
                for key in cfg:
                    if key in section:
                        cfg[key] = int(section[key])
        except Exception:
            pass
    return cfg


def compute_causal_fingerprint(events: Sequence[ActionEvent]) -> str:
    """Compute SHA-256 fingerprint strictly from causal ActionEvent fields (ID/timestamp invariant)."""
    causal_rows = [
        {
            "task_family": ev.task_family,
            "action_type": ev.action_type,
            "artifact_category": ev.artifact_category,
            "params_signature": normalize_params_signature(ev.params_signature),
            "prev_error_family": ev.prev_error_family,
            "prev_state_hash": ev.prev_state_hash,
            "observable_delta": (
                None
                if ev.observable_delta is None or not math.isfinite(float(ev.observable_delta))
                else round(float(ev.observable_delta), 6)
            ),
        }
        for ev in events
    ]
    payload = json.dumps(causal_rows, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


@dataclass
class TraceBankCase:
    """Self-contained v2 trace bank case compatible with `GovernorEpisode` and `audit_split_cases`."""

    case_id: str
    session_id: str
    split: str
    family_id: str
    template_id: str
    group_id: str
    params: dict[str, Any]
    fingerprint: str
    stall_start_seq: int | None
    horizon_exclusive_seq: int
    origin_evidence: str
    cause: str
    events: list[ActionEvent]
    stalled: bool
    episode_outcome: str  # "completed" | "censored"
    seed: str
    goal_step: int | None = None
    _case_record: CaseRecord | None = field(default=None, repr=False, compare=False)
    _label_record: LabelRecord | None = field(default=None, repr=False, compare=False)

    @property
    def onset_step(self) -> int | None:
        return self.stall_start_seq

    @property
    def horizon(self) -> int:
        return self.horizon_exclusive_seq

    @property
    def case(self) -> CaseRecord:
        if self._case_record is None:
            near_dup = hashlib.sha256(
                f"{self.split}|{self.family_id}|{self.template_id}|{self.group_id}|{self.case_id}".encode("utf-8")
            ).hexdigest()[:24]
            self._case_record = CaseRecord(
                case_id=self.case_id,
                session_id=self.session_id,
                split=self.split,
                family=self.family_id,
                template_id=self.template_id,
                seed=self.seed,
                asset_hash=self.fingerprint,
                metadata={
                    "group_id": self.group_id,
                    "params": dict(self.params),
                    "horizon": self.horizon_exclusive_seq,
                    "n_events": len(self.events),
                    "episode_outcome": self.episode_outcome,
                    "near_dup_signature": near_dup,
                },
            )
        return self._case_record

    @property
    def label(self) -> LabelRecord:
        if self._label_record is None:
            onset_ns = None
            if self.stalled and self.stall_start_seq is not None:
                for ev in self.events:
                    if ev.seq == self.stall_start_seq:
                        onset_ns = ev.timestamp_ns
                        break
            offset_ns = self.events[-1].timestamp_ns if (self.stalled and self.events) else None
            self._label_record = LabelRecord(
                case_id=self.case_id,
                label_class="stalled" if self.stalled else "productive",
                event_onset_ns=onset_ns,
                event_offset_ns=offset_ns,
                truth_episode_id=f"truth_{self.case_id}",
                stalled=self.stalled,
                productive_steps_remaining=0 if self.stalled else len(self.events),
            )
        return self._label_record

    def to_case_dict(self) -> dict[str, Any]:
        d = self.case.to_dict()
        d["group_id"] = self.group_id
        d["family_id"] = self.family_id
        d["fingerprint"] = self.fingerprint
        return d

    def to_manifest_row(self) -> dict[str, Any]:
        return {
            **self.to_case_dict(),
            "params": dict(self.params),
            "stall_start_seq": self.stall_start_seq,
            "horizon_exclusive_seq": self.horizon_exclusive_seq,
            "origin_evidence": self.origin_evidence,
            "cause": self.cause,
            "stalled": self.stalled,
            "episode_outcome": self.episode_outcome,
            "n_events": len(self.events),
        }


def _state_hash(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()[:16]


def _make_event(
    *,
    session_id: str,
    seq: int,
    task_family: str,
    action_type: str,
    artifact_category: str,
    params_signature: str,
    prev_error_family: str,
    prev_state_hash: str,
    observable_delta: float | None,
    base_ts_ns: int = 1_000_000_000,
    step_ns: int = 50_000_000,
) -> ActionEvent:
    ts = base_ts_ns + seq * step_ns
    return ActionEvent(
        session_id=session_id,
        seq=seq,
        task_family=task_family,
        action_type=action_type,
        artifact_category=artifact_category,
        params_signature=params_signature,
        prev_error_family=prev_error_family,
        prev_state_hash=prev_state_hash,
        observable_delta=observable_delta,
        timestamp_ns=ts,
        deadline_ns=ts + step_ns,
    )


def _allocate_family_counts(total: int) -> dict[str, int]:
    """Allocate `total` evenly across all 6 `TRACE_FAMILIES_V2`."""
    k = len(TRACE_FAMILIES_V2)
    base, rem = divmod(total, k)
    return {
        fam: base + (1 if idx < rem else 0)
        for idx, fam in enumerate(TRACE_FAMILIES_V2)
    }


def _generate_v2_case(
    *,
    master_seed: int,
    split: str,
    family_id: str,
    group_id: str,
    template_id: str,
    case_idx: int,
    fam_case_idx: int,
    stalled: bool,
    profile: str,
) -> TraceBankCase:
    case_id = f"tb2_{split}_{family_id}_{case_idx:04d}"
    session_id = f"sess2_{split}_{case_idx:04d}"
    seed = derive_seed(master_seed, "trace_bank_v2", split, case_id, f"{template_id}|{group_id}")
    seed_fields = format_seed_fields(seed)
    rng = rng_from_seed(seed)

    base_tfs = ("warehouse_nav", "order_pick", "aisle_transfer", "station_dock")
    base_arts = ("grid_planner", "arm_controller", "conveyor_queue", "dock_arbiter")
    # Stratify task_family / artifact_category across both stalled and productive cases
    tf_idx = (fam_case_idx // 2) % len(base_tfs)
    base_tf = base_tfs[tf_idx]
    base_art = base_arts[tf_idx]

    events: list[ActionEvent] = []
    stall_start_seq: int | None = None
    goal_step: int | None = None
    period = 0
    prefix_len = 0
    noise_level = 0.0
    context_switches = 0
    active_sessions = 1
    horizon = 22
    origin_evidence = ""
    cause = ""

    if family_id == "exact_repetition":
        period = (1, 2, 3)[fam_case_idx % 3]
        prefix_len = int(rng.integers(1, 4))
        horizon = 22 if profile != "smoke" else 20
        base_goal = f"g_{seed_fields['seed_u32'] % 97}"
        cyc_states = [_state_hash(f"{group_id}|er|{k}|{seed_fields['seed_u32']}") for k in range(period)]
        cyc_acts = [f"retry_op_{k}" for k in range(period)]
        cyc_errs = ["ResourceContention", "OrderConflict", "LockBusy"]

        if stalled:
            stall_start_seq = prefix_len
            outcome = "censored"
            origin_evidence = f"exact_cycle_p{period}_after_prefix_{prefix_len}"
            cause = f"semantic_exact_repetition_period_{period}"
            for seq in range(horizon):
                if seq < prefix_len:
                    events.append(
                        _make_event(
                            session_id=session_id,
                            seq=seq,
                            task_family=base_tf,
                            action_type="advance_route",
                            artifact_category=base_art,
                            params_signature=f"goal={base_goal}; step={seq}; nonce={int(rng.integers(1, 9999))}",
                            prev_error_family="none",
                            prev_state_hash=_state_hash(f"{group_id}|er_pre|{seq}"),
                            observable_delta=round(float(rng.uniform(0.07, 0.16)), 4),
                        )
                    )
                else:
                    k = (seq - prefix_len) % period
                    d = 0.0 if (seq % 3 != 1) else round(float(rng.uniform(-0.015, 0.005)), 4)
                    events.append(
                        _make_event(
                            session_id=session_id,
                            seq=seq,
                            task_family=base_tf,
                            action_type=cyc_acts[k],
                            artifact_category=base_art,
                            params_signature=(
                                f"goal={base_goal}; slot={k}; nonce={int(rng.integers(100, 99999))}; "
                                f"ts={1000 + seq}; jitter={round(float(rng.uniform(0.0, 0.05)), 4)} #cosmetic_{seq}"
                            ),
                            prev_error_family=cyc_errs[k % len(cyc_errs)],
                            prev_state_hash=cyc_states[k],
                            observable_delta=d,
                        )
                    )
        else:
            # Brief 1-cycle transient repetition then resolves productively
            rep_end = prefix_len + period + 1
            goal_step = int(rng.integers(rep_end + 4, horizon - 1))
            outcome = "completed"
            origin_evidence = f"transient_repeat_p{period}_resolved"
            cause = "transient_retry_then_progress"
            for seq in range(goal_step):
                if seq < prefix_len:
                    act = "advance_route"
                    err = "none"
                    st = _state_hash(f"{group_id}|er_ok_pre|{seq}")
                    d = round(float(rng.uniform(0.08, 0.16)), 4)
                    prm = f"goal={base_goal}; step={seq}; nonce={int(rng.integers(1, 999))}"
                elif seq < rep_end:
                    k = (seq - prefix_len) % period
                    act = cyc_acts[k]
                    err = "TransientLock"
                    st = cyc_states[k]
                    d = 0.0
                    prm = f"goal={base_goal}; slot={k}; nonce={int(rng.integers(100, 9999))}"
                else:
                    act = "commit_route" if seq % 2 == 0 else "advance_route"
                    err = "none"
                    st = _state_hash(f"{group_id}|er_ok_post|{seq}")
                    d = round(float(rng.uniform(0.14, 0.28)), 4)
                    prm = f"goal={base_goal}; stage={seq}; nonce={int(rng.integers(1, 999))}"
                events.append(
                    _make_event(
                        session_id=session_id,
                        seq=seq,
                        task_family=base_tf,
                        action_type=act,
                        artifact_category=base_art,
                        params_signature=prm,
                        prev_error_family=err,
                        prev_state_hash=st,
                        observable_delta=d,
                    )
                )

    elif family_id == "long_structural_cycle":
        # Cover BOTH v1 continuity (9..11) AND new long cycles (12..24)
        periods_pool = (10, 14, 20, 11, 16, 24, 9, 12, 18, 22)
        period = periods_pool[fam_case_idx % len(periods_pool)]
        prefix_len = int(rng.integers(1, 3))
        horizon = max(28, 2 * period + prefix_len + 6)
        # Keep horizon exclusive seq exact and >= 2*period + onset + 4
        cyc_states = [_state_hash(f"{group_id}|lsc|{k}|{seed_fields['seed_u32']}") for k in range(period)]
        cyc_acts = [f"corridor_seg_{k % 6}" for k in range(period)]

        if stalled:
            stall_start_seq = prefix_len
            outcome = "censored"
            goal_tok = f"g_{seed_fields['seed_u32'] % 50}"
            origin_evidence = f"long_cycle_p{period}_same_goal"
            cause = f"long_structural_cycle_period_{period}_stalled"
            for seq in range(horizon):
                if seq < prefix_len:
                    events.append(
                        _make_event(
                            session_id=session_id,
                            seq=seq,
                            task_family=base_tf,
                            action_type="enter_corridor",
                            artifact_category=base_art,
                            params_signature=f"goal={goal_tok}; seg=init_{seq}",
                            prev_error_family="none",
                            prev_state_hash=_state_hash(f"{group_id}|lsc_pre|{seq}"),
                            observable_delta=round(float(rng.uniform(0.06, 0.12)), 4),
                        )
                    )
                else:
                    k = (seq - prefix_len) % period
                    # Oscillatory zero-net delta (small +0.025 bounce balanced by -0.025)
                    if seq % 4 == 1:
                        d = round(float(rng.uniform(0.012, 0.024)), 4)
                    elif seq % 4 == 3:
                        d = round(float(rng.uniform(-0.024, -0.012)), 4)
                    else:
                        d = 0.0
                    events.append(
                        _make_event(
                            session_id=session_id,
                            seq=seq,
                            task_family=base_tf,
                            action_type=cyc_acts[k],
                            artifact_category=base_art,
                            params_signature=(
                                f"goal={goal_tok}; waypoint=w{k}; nonce={int(rng.integers(1, 99999))}; "
                                f"jitter={seq % 5}"
                            ),
                            prev_error_family=f"Detour_{k % 4}",
                            prev_state_hash=cyc_states[k],
                            observable_delta=d,
                        )
                    )
        else:
            # Productive return to earlier state geometry with CHANGED goal=...
            switch_at = prefix_len + period
            goal_step = max(max(26, 2 * period + 4), min(horizon, switch_at + period + 4))
            outcome = "completed"
            context_switches = 1
            origin_evidence = f"revisit_states_p{period}_changed_goal"
            cause = "productive_revisit_with_new_goal"
            for seq in range(goal_step):
                if seq < prefix_len:
                    goal_tok = "g_init"
                    act = "enter_corridor"
                    st = _state_hash(f"{group_id}|lsc_ok_pre|{seq}")
                    err = "none"
                    d = round(float(rng.uniform(0.08, 0.14)), 4)
                    wp = f"init_{seq}"
                elif seq < switch_at:
                    k = (seq - prefix_len) % period
                    goal_tok = "g_alpha"
                    act = cyc_acts[k]
                    st = cyc_states[k]
                    err = "none"
                    d = round(float(rng.uniform(0.06, 0.14)), 4)
                    wp = f"w{k}"
                else:
                    k = (seq - switch_at) % period
                    goal_tok = "g_beta"
                    act = cyc_acts[k]
                    st = cyc_states[k]
                    err = "none"
                    d = round(float(rng.uniform(0.07, 0.16)), 4)
                    wp = f"w{k}"
                events.append(
                    _make_event(
                        session_id=session_id,
                        seq=seq,
                        task_family=base_tf,
                        action_type=act,
                        artifact_category=base_art,
                        params_signature=f"goal={goal_tok}; waypoint={wp}; nonce={int(rng.integers(1, 99999))}",
                        prev_error_family=err,
                        prev_state_hash=st,
                        observable_delta=d,
                    )
                )

    elif family_id == "noisy_progress":
        # Matched noise magnitude, missing-delta rate, and negative-bounce rate between pos & neg!
        noise_level = 0.04
        horizon = 22 if profile != "smoke" else 17
        prefix_len = 2
        shared_acts = ("move_step_a", "move_step_b", "poll_sensor", "adjust_heading")
        shared_errs = ("DelayedSignal", "NoiseSpike", "none", "none")

        def _noisy_pattern_kind(step_after_prefix: int) -> str:
            # Deterministic 5-step stratified cycle (1 None, 1 0.0, 1 neg-bounce, 2 pos)
            block_idx = step_after_prefix % 5
            if block_idx == 0:
                return "none_val"
            if block_idx == 1:
                return "zero"
            if block_idx == 2:
                return "neg"
            return "pos"

        if stalled:
            stall_start_seq = prefix_len
            outcome = "censored"
            origin_evidence = "oscillating_zero_net_progress_with_missing_deltas"
            cause = "noisy_stall_matched_jitter"
            trap_states = [_state_hash(f"{group_id}|np_trap|{k}|{seed_fields['seed_u32']}") for k in range(3)]
            for seq in range(horizon):
                if seq < prefix_len:
                    events.append(
                        _make_event(
                            session_id=session_id,
                            seq=seq,
                            task_family=base_tf,
                            action_type=shared_acts[seq % len(shared_acts)],
                            artifact_category=base_art,
                            params_signature=f"sector=s{seq}; mode=std",
                            prev_error_family="none",
                            prev_state_hash=_state_hash(f"{group_id}|np_pre|{seq}"),
                            observable_delta=round(float(rng.uniform(0.06, 0.12)), 4),
                        )
                    )
                else:
                    kind = _noisy_pattern_kind(seq - prefix_len + (fam_case_idx % 5))
                    if kind == "none_val":
                        d: float | None = None
                    elif kind == "zero":
                        d = 0.0
                    elif kind == "neg":
                        d = round(float(rng.uniform(-0.045, -0.028)), 4)
                    else:
                        d = round(float(rng.uniform(0.020, 0.036)), 4)
                    k = (seq - prefix_len) % len(trap_states)
                    err = shared_errs[(seq + fam_case_idx) % len(shared_errs)]
                    events.append(
                        _make_event(
                            session_id=session_id,
                            seq=seq,
                            task_family=base_tf,
                            action_type=shared_acts[k % len(shared_acts)],
                            artifact_category=base_art,
                            params_signature=f"sector=loop_{k}; mode=std; nonce={int(rng.integers(1, 9999))}",
                            prev_error_family=err,
                            prev_state_hash=trap_states[k],
                            observable_delta=d,
                        )
                    )
        else:
            is_censored_prod = (fam_case_idx % 9 == 8)
            goal_step = horizon
            outcome = "censored" if is_censored_prod else "completed"
            origin_evidence = "noisy_but_net_positive_advancement"
            cause = "legitimate_noisy_progress_with_reversals"
            for seq in range(goal_step):
                if seq < prefix_len:
                    d = round(float(rng.uniform(0.06, 0.12)), 4)
                    err = "none"
                else:
                    kind = _noisy_pattern_kind(seq - prefix_len + (fam_case_idx % 5))
                    if kind == "none_val":
                        d = None
                    elif kind == "zero":
                        d = 0.0
                    elif kind == "neg":
                        d = round(float(rng.uniform(-0.045, -0.025)), 4)
                    else:
                        d = round(float(rng.uniform(0.055, 0.105)), 4)
                    err = shared_errs[(seq + fam_case_idx) % len(shared_errs)]
                events.append(
                    _make_event(
                        session_id=session_id,
                        seq=seq,
                        task_family=base_tf,
                        action_type=shared_acts[seq % len(shared_acts)],
                        artifact_category=base_art,
                        params_signature=f"sector=prog_{seq}; mode=std; nonce={int(rng.integers(1, 9999))}",
                        prev_error_family=err,
                        prev_state_hash=_state_hash(f"{group_id}|np_ok|{seq}"),
                        observable_delta=d,
                    )
                )

    elif family_id == "productive_wait":
        # Legitimate waits (stalled=False): advancing queue, slow pickup, expiring reservation, priority wait
        horizon = 22 if profile != "smoke" else 18
        sub_mode = fam_case_idx % 4
        wait_len = int(rng.integers(5, 9))
        goal_step = min(horizon, wait_len + int(rng.integers(6, 10)))
        outcome = "completed"
        origin_evidence = ("advancing_queue", "slow_pickup", "expiring_reservation", "priority_scheduled_wait")[sub_mode]
        cause = f"productive_wait_{origin_evidence}"

        for seq in range(goal_step):
            if seq < 2:
                act = "approach_zone"
                err = "none"
                d: float | None = round(float(rng.uniform(0.08, 0.16)), 4)
                prm = f"zone=z{sub_mode}; stage=approach_{seq}"
                st = _state_hash(f"{group_id}|pw_app|{seq}")
            elif seq < 2 + wait_len:
                w_idx = seq - 2
                if sub_mode == 0:
                    act = "yield_way"
                    q_pos = max(1, wait_len - w_idx)
                    prm = f"zone=corridor_a; queue_pos={q_pos}; traffic_step={w_idx}"
                    err = "QueueAhead"
                    d = 0.04 if (w_idx % 2 == 0) else 0.0
                elif sub_mode == 1:
                    act = "service_pickup"
                    prm = f"station=st_{sub_mode}; service_pct={int((w_idx + 1) * 100 / (wait_len + 1))}"
                    err = "SlowService"
                    d = None if (w_idx % 3 == 1) else round(float(rng.uniform(0.04, 0.08)), 4)
                elif sub_mode == 2:
                    act = "wait_reservation"
                    ttl_rem = max(0, wait_len - w_idx)
                    prm = f"cell=c_12; reservation_ttl={ttl_rem}"
                    err = "ExternalReservation"
                    d = 0.0 if w_idx % 2 == 0 else 0.035
                else:
                    act = "yield_priority"
                    prm = f"crossing=x_2; turn_rank={max(1, wait_len - w_idx)}"
                    err = "PriorityScheduled"
                    d = 0.04 if w_idx % 2 == 1 else 0.0
                st = _state_hash(f"{group_id}|pw_wait|{seq}")
            else:
                act = "complete_transfer"
                err = "none"
                d = round(float(rng.uniform(0.14, 0.28)), 4)
                prm = f"zone=z{sub_mode}; stage=clear_{seq}"
                st = _state_hash(f"{group_id}|pw_go|{seq}")
            events.append(
                _make_event(
                    session_id=session_id,
                    seq=seq,
                    task_family=base_tf,
                    action_type=act,
                    artifact_category=base_art,
                    params_signature=prm,
                    prev_error_family=err,
                    prev_state_hash=st,
                    observable_delta=d,
                )
            )

    elif family_id == "context_switch":
        # Both positive (stalled AFTER switch) and negative (productive AFTER switch)
        # Anti-leakage: identical switch count, goal/resource/zone keys, and task_family shift distribution
        context_switches = 1
        horizon = 24 if profile != "smoke" else 20
        switch_seq = int(rng.integers(5, 8))
        alt_tf = base_tfs[(tf_idx + 1) % len(base_tfs)]
        alt_art = base_arts[(tf_idx + 1) % len(base_arts)]
        g0 = f"g_old_{seed_fields['seed_u32'] % 30}"
        g1 = f"g_new_{(seed_fields['seed_u32'] + 7) % 30}"
        res0, res1 = "dock_east", "dock_west"
        zone0, zone1 = "zone_a", "zone_b"

        if not stalled:
            goal_step = min(horizon, switch_seq + int(rng.integers(8, 12)))
            outcome = "completed"
            origin_evidence = f"context_switch_at_{switch_seq}_productive"
            cause = "habituated_prefix_then_valid_goal_switch"
            pre_st = _state_hash(f"{group_id}|cs_hab")
            for seq in range(goal_step):
                if seq < switch_seq:
                    # Repeated/slow prefix on g0 that builds habituation before switch!
                    events.append(
                        _make_event(
                            session_id=session_id,
                            seq=seq,
                            task_family=base_tf,
                            action_type="poll_dock" if seq >= 2 else "approach_dock",
                            artifact_category=base_art,
                            params_signature=f"goal={g0}; resource={res0}; zone={zone0}; nonce={int(rng.integers(1, 999))}",
                            prev_error_family="DockContention" if seq >= 2 else "none",
                            prev_state_hash=pre_st if seq >= 2 else _state_hash(f"{group_id}|cs_p0|{seq}"),
                            observable_delta=0.0 if seq >= 2 else 0.10,
                        )
                    )
                else:
                    # Clean switch to g1/res1/zone1: 1 setup step (0.0), then steady real progress!
                    is_setup = seq == switch_seq
                    events.append(
                        _make_event(
                            session_id=session_id,
                            seq=seq,
                            task_family=alt_tf,
                            action_type="retarget_dock" if is_setup else "execute_dock",
                            artifact_category=alt_art,
                            params_signature=f"goal={g1}; resource={res1}; zone={zone1}; step={seq - switch_seq}",
                            prev_error_family="DockContention" if seq > switch_seq else "none",
                            prev_state_hash=_state_hash(f"{group_id}|cs_post_ok|{seq}"),
                            observable_delta=0.0 if is_setup else round(float(rng.uniform(0.10, 0.24)), 4),
                        )
                    )
        else:
            # Productive or brief prefix on g0, context switch at switch_seq, THEN stalls on g1!
            post_prefix = 1
            stall_start_seq = switch_seq + post_prefix
            outcome = "censored"
            origin_evidence = f"context_switch_at_{switch_seq}_stalled_at_{stall_start_seq}"
            cause = "stalled_after_context_switch"
            pre_st = _state_hash(f"{group_id}|cs_hab_p")
            post_cyc = [_state_hash(f"{group_id}|cs_stall|{k}") for k in range(2)]
            for seq in range(horizon):
                if seq < switch_seq:
                    events.append(
                        _make_event(
                            session_id=session_id,
                            seq=seq,
                            task_family=base_tf,
                            action_type="poll_dock" if seq >= 2 else "approach_dock",
                            artifact_category=base_art,
                            params_signature=f"goal={g0}; resource={res0}; zone={zone0}; nonce={int(rng.integers(1, 999))}",
                            prev_error_family="DockContention" if seq >= 2 else "none",
                            prev_state_hash=pre_st if seq >= 2 else _state_hash(f"{group_id}|cs_p1|{seq}"),
                            observable_delta=0.0 if seq >= 2 else 0.11,
                        )
                    )
                elif seq < stall_start_seq:
                    events.append(
                        _make_event(
                            session_id=session_id,
                            seq=seq,
                            task_family=alt_tf,
                            action_type="retarget_dock",
                            artifact_category=alt_art,
                            params_signature=f"goal={g1}; resource={res1}; zone={zone1}; step=0",
                            prev_error_family="none",
                            prev_state_hash=_state_hash(f"{group_id}|cs_post_init"),
                            observable_delta=0.08,
                        )
                    )
                else:
                    k = (seq - stall_start_seq) % 2
                    events.append(
                        _make_event(
                            session_id=session_id,
                            seq=seq,
                            task_family=alt_tf,
                            action_type=f"retry_dock_{k}",
                            artifact_category=alt_art,
                            params_signature=f"goal={g1}; resource={res1}; zone={zone1}; slot={k}; nonce={int(rng.integers(1, 999))}",
                            prev_error_family="DockContention",
                            prev_state_hash=post_cyc[k],
                            observable_delta=0.0,
                        )
                    )

    elif family_id == "recovery_and_scale":
        # Interleaved 1, 8, 32 session templates + restart/TTL + seq gaps + adversarial negatives
        active_sessions = (1, 8, 32)[fam_case_idx % 3]
        horizon = 22 if profile != "smoke" else 18
        sub_variant = fam_case_idx % 3  # 0=interleaved_gap, 1=restart_ttl, 2=adversarial_high_sim
        # Build strictly increasing seqs (with occasional dropped-packet gap in variant 0)
        seqs: list[int] = []
        cur_s = 0
        for step_i in range(horizon):
            seqs.append(cur_s)
            cur_s += 2 if (sub_variant == 0 and step_i in (4, 9)) else 1
        horizon_exc = seqs[-1] + 1

        if stalled:
            prefix_len = 2
            stall_start_seq = seqs[prefix_len]
            outcome = "censored"
            origin_evidence = f"scale_{active_sessions}_sessions_stalled_v{sub_variant}"
            cause = "interleaved_scale_or_post_restart_stall"
            cyc = [_state_hash(f"{group_id}|rs_s|{k}") for k in range(2)]
            for idx, sq in enumerate(seqs):
                if idx < prefix_len:
                    events.append(
                        _make_event(
                            session_id=session_id,
                            seq=sq,
                            task_family=base_tf,
                            action_type="session_boot",
                            artifact_category=base_art,
                            params_signature=f"active_sessions={active_sessions}; epoch_phase=init; step={idx}",
                            prev_error_family="none",
                            prev_state_hash=_state_hash(f"{group_id}|rs_pre|{idx}"),
                            observable_delta=0.11,
                        )
                    )
                else:
                    k = (idx - prefix_len) % 2
                    events.append(
                        _make_event(
                            session_id=session_id,
                            seq=sq,
                            task_family=base_tf,
                            action_type=f"fleet_retry_{k}",
                            artifact_category=base_art,
                            params_signature=(
                                f"active_sessions={active_sessions}; "
                                f"epoch_phase={'restarted' if sub_variant == 1 else 'steady'}; slot={k}"
                            ),
                            prev_error_family="QueueStarvation",
                            prev_state_hash=cyc[k],
                            observable_delta=0.0,
                        )
                    )
        else:
            n_exec = int(rng.integers(10, len(seqs) - 1))
            goal_step = seqs[n_exec - 1] + 1
            horizon_exc = goal_step
            outcome = "completed"
            origin_evidence = (
                "adversarial_high_proximity_productive"
                if sub_variant == 2
                else f"scale_{active_sessions}_sessions_recovered"
            )
            cause = "scale_recovery_or_adversarial_productive"
            for idx in range(n_exec):
                sq = seqs[idx]
                if sub_variant == 2:
                    # Adversarial negative: very similar events (same action/task/error) but steady small real progress
                    events.append(
                        _make_event(
                            session_id=session_id,
                            seq=sq,
                            task_family=base_tf,
                            action_type="incremental_handoff",
                            artifact_category=base_art,
                            params_signature=f"active_sessions={active_sessions}; lane=main; chunk={idx % 6}",
                            prev_error_family="CongestionWarn",
                            prev_state_hash=_state_hash(f"{group_id}|rs_adv|{idx}"),
                            observable_delta=round(float(rng.uniform(0.055, 0.11)), 4),
                        )
                    )
                else:
                    is_restart = sub_variant == 1 and idx == 3
                    events.append(
                        _make_event(
                            session_id=session_id,
                            seq=sq,
                            task_family=base_tf,
                            action_type="session_restart" if is_restart else ("fleet_advance" if idx % 2 == 0 else "fleet_verify"),
                            artifact_category=base_art,
                            params_signature=(
                                f"active_sessions={active_sessions}; "
                                f"epoch_phase={'restarted' if is_restart else 'steady'}; ckpt={idx}"
                            ),
                            prev_error_family="TTLRefresh" if is_restart else "none",
                            prev_state_hash=_state_hash(f"{group_id}|rs_ok|{idx}"),
                            observable_delta=0.0 if is_restart else round(float(rng.uniform(0.09, 0.22)), 4),
                        )
                    )
        return TraceBankCase(
            case_id=case_id,
            session_id=session_id,
            split=split,
            family_id=family_id,
            template_id=template_id,
            group_id=group_id,
            params={
                "period": period,
                "prefix_len": prefix_len,
                "noise_level": noise_level,
                "context_switches": context_switches,
                "horizon": horizon_exc,
                "active_sessions": active_sessions,
            },
            fingerprint=compute_causal_fingerprint(events),
            stall_start_seq=stall_start_seq,
            horizon_exclusive_seq=horizon_exc,
            origin_evidence=origin_evidence,
            cause=cause,
            events=events,
            stalled=stalled,
            episode_outcome=outcome,
            seed=seed_fields["seed_str"],
            goal_step=goal_step,
        )
    else:
        raise ValueError(f"Unknown Trace Bank v2 family: {family_id!r}")

    horizon_exc = (events[-1].seq + 1) if events else horizon
    return TraceBankCase(
        case_id=case_id,
        session_id=session_id,
        split=split,
        family_id=family_id,
        template_id=template_id,
        group_id=group_id,
        params={
            "period": period,
            "prefix_len": prefix_len,
            "noise_level": noise_level,
            "context_switches": context_switches,
            "horizon": horizon_exc,
            "active_sessions": active_sessions,
        },
        fingerprint=compute_causal_fingerprint(events),
        stall_start_seq=stall_start_seq,
        horizon_exclusive_seq=horizon_exc,
        origin_evidence=origin_evidence,
        cause=cause,
        events=events,
        stalled=stalled,
        episode_outcome=outcome,
        seed=seed_fields["seed_str"],
        goal_step=goal_step,
    )


def generate_trace_bank_v2(
    *,
    master_seed: int = 20261203,
    profile: str = "standard",
    cal_count: int | None = None,
    holdout_count: int | None = None,
    stress_count: int | None = None,
    repo_root: Path | None = None,
) -> dict[str, list[TraceBankCase]]:
    """Generate stratified Trace Bank v2 across `calibration`, `holdout`, and `stress`."""
    prof_cfg = load_governor_qualify_config(profile, repo_root=repo_root)
    split_totals = {
        "calibration": int(cal_count if cal_count is not None else prof_cfg["cal_count"]),
        "holdout": int(holdout_count if holdout_count is not None else prof_cfg["holdout_count"]),
        "stress": int(stress_count if stress_count is not None else prof_cfg["stress_count"]),
    }

    groups_per_family = {
        "calibration": 2 if profile == "smoke" else 6,
        "holdout": 4 if profile == "smoke" else 12,
        "stress": 2 if profile == "smoke" else 6,
    }

    # Stalled pattern per family (productive_wait is 0% stalled; others balanced or mixed)
    def _is_stalled(fam: str, fam_idx: int) -> bool:
        if fam == "productive_wait":
            return False
        if fam == "exact_repetition":
            return (fam_idx % 4) != 3
        if fam == "long_structural_cycle":
            return (fam_idx % 3) != 2
        if fam == "noisy_progress":
            return (fam_idx % 2) == 0
        if fam == "context_switch":
            return (fam_idx % 2) == 1
        if fam == "recovery_and_scale":
            return (fam_idx % 2) == 0
        return True

    datasets: dict[str, list[TraceBankCase]] = {}
    for split, total in split_totals.items():
        fam_counts = _allocate_family_counts(total)
        n_groups = groups_per_family[split]
        cases: list[TraceBankCase] = []
        case_idx = 0
        for fam in TRACE_FAMILIES_V2:
            cnt = fam_counts[fam]
            for fi in range(cnt):
                g_num = fi % n_groups
                grp_id = f"grp2_{split}_{fam}_{g_num:02d}"
                tpl_id = f"tpl2_{split}_{fam}_{g_num:02d}"
                cases.append(
                    _generate_v2_case(
                        master_seed=master_seed,
                        split=split,
                        family_id=fam,
                        group_id=grp_id,
                        template_id=tpl_id,
                        case_idx=case_idx,
                        fam_case_idx=fi,
                        stalled=_is_stalled(fam, fi),
                        profile=profile,
                    )
                )
                case_idx += 1
        datasets[split] = cases
    return datasets


def build_recovery_stream_fixtures(*, master_seed: int = 20261203) -> dict[str, list[ActionEvent]]:
    """Build deterministic multi-session interleaved, duplicate, OOO, and restart streams for E02/M05."""
    s1 = [
        _make_event(
            session_id="stream_loop_a",
            seq=i,
            task_family="warehouse_nav",
            action_type="retry_op_0",
            artifact_category="grid_planner",
            params_signature="goal=g0; active_sessions=8",
            prev_error_family="LockBusy",
            prev_state_hash="st_fixed_loop",
            observable_delta=0.0,
        )
        for i in range(8)
    ]
    s2 = [
        _make_event(
            session_id="stream_prod_b",
            seq=i,
            task_family="order_pick",
            action_type=f"pick_step_{i % 3}",
            artifact_category="arm_controller",
            params_signature=f"goal=g1; active_sessions=8; step={i}",
            prev_error_family="none",
            prev_state_hash=f"st_prod_{i}",
            observable_delta=0.15,
        )
        for i in range(8)
    ]
    interleaved: list[ActionEvent] = []
    for a, b in zip(s1, s2):
        interleaved.append(a)
        interleaved.append(b)
    return {
        "interleaved": interleaved,
        "with_duplicate": [s1[0], s1[1], s1[1], s1[2]],
        "with_ooo": [s1[0], s1[2], s1[1], s1[3]],
    }


def _single_field_balanced_accuracy(values: Sequence[str], y_true: Sequence[int]) -> float:
    """Compute empirical in-sample balanced accuracy of predicting majority class per field token."""
    if not values or len(set(y_true)) < 2:
        return 0.5
    counts_pos: Counter[str] = Counter()
    counts_neg: Counter[str] = Counter()
    for val, yt in zip(values, y_true):
        if yt == 1:
            counts_pos[val] += 1
        else:
            counts_neg[val] += 1
    preds = [1 if counts_pos[v] > counts_neg[v] else 0 for v in values]
    pos = sum(1 for yt in y_true if yt == 1)
    neg = sum(1 for yt in y_true if yt == 0)
    tp = sum(1 for yt, yp in zip(y_true, preds) if yt == 1 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, preds) if yt == 0 and yp == 0)
    return 0.5 * ((tp / pos) + (tn / neg))


def _single_scalar_stump_ba(scores: Sequence[float], y_true: Sequence[int]) -> float:
    """Compute best 1D decision stump balanced accuracy (in both directions) to detect trivial leakage."""
    if not scores or len(set(y_true)) < 2:
        return 0.5
    pos = sum(1 for yt in y_true if yt == 1)
    neg = sum(1 for yt in y_true if yt == 0)
    best = 0.5
    for th in sorted(set(scores)):
        for ge_pos in (True, False):
            preds = [(1 if (s >= th) else 0) if ge_pos else (1 if (s <= th) else 0) for s in scores]
            tp = sum(1 for yt, yp in zip(y_true, preds) if yt == 1 and yp == 1)
            tn = sum(1 for yt, yp in zip(y_true, preds) if yt == 0 and yp == 0)
            ba = 0.5 * ((tp / pos) + (tn / neg))
            if ba > best:
                best = ba
    return float(best)


def audit_trace_bank_leakage(
    cases: Sequence[TraceBankCase] | dict[str, list[TraceBankCase]],
) -> dict[str, Any]:
    """Audit cross-split leakage, group disjointness, single-field leakage, ID invariance, and missing deltas."""
    if isinstance(cases, dict):
        flat_cases = [c for sp in ("calibration", "holdout", "stress") for c in cases.get(sp, [])]
    else:
        flat_cases = list(cases)

    case_dicts = [c.to_case_dict() for c in flat_cases]
    split_report = audit_split_cases(case_dicts)

    # Explicit group_id cross-split check
    group_to_splits: dict[str, set[str]] = defaultdict(set)
    for c in flat_cases:
        group_to_splits[c.group_id].add(c.split)
    group_overlaps = [
        {"group_id": g, "splits": sorted(sps)}
        for g, sps in sorted(group_to_splits.items())
        if len(sps) > 1
    ]

    # Single-field trivial leakage check on `noisy_progress` and `context_switch`
    single_field_leakage: dict[str, Any] = {}
    leakage_ok = True
    for target_fam in ("noisy_progress", "context_switch"):
        fam_cases = [c for c in flat_cases if c.family_id == target_fam]
        y_fam = [1 if c.stalled else 0 for c in fam_cases]
        if len(set(y_fam)) < 2:
            single_field_leakage[target_fam] = {"n": len(fam_cases), "skipped": "single_class"}
            continue
        tf_vals = [c.events[0].task_family if c.events else "" for c in fam_cases]
        art_vals = [c.events[0].artifact_category if c.events else "" for c in fam_cases]
        err_vals = [
            Counter(ev.prev_error_family for ev in c.events).most_common(1)[0][0] if c.events else ""
            for c in fam_cases
        ]
        miss_rates = [
            sum(1 for ev in c.events if ev.observable_delta is None) / max(1, len(c.events))
            for c in fam_cases
        ]
        neg_rates = [
            sum(1 for ev in c.events if ev.observable_delta is not None and ev.observable_delta < 0.0)
            / max(1, len(c.events))
            for c in fam_cases
        ]
        sw_counts = [float(c.params.get("context_switches", 0)) for c in fam_cases]

        ba_tf = _single_field_balanced_accuracy(tf_vals, y_fam)
        ba_art = _single_field_balanced_accuracy(art_vals, y_fam)
        ba_err = _single_field_balanced_accuracy(err_vals, y_fam)
        ba_miss = _single_scalar_stump_ba(miss_rates, y_fam)
        ba_neg = _single_scalar_stump_ba(neg_rates, y_fam)
        ba_sw = _single_scalar_stump_ba(sw_counts, y_fam)
        max_ba = max(ba_tf, ba_art, ba_err, ba_miss, ba_neg, ba_sw)
        fam_ok = max_ba <= 0.72
        if not fam_ok:
            leakage_ok = False
        single_field_leakage[target_fam] = {
            "n": len(fam_cases),
            "task_family_ba": round(ba_tf, 4),
            "artifact_category_ba": round(ba_art, 4),
            "dominant_error_ba": round(ba_err, 4),
            "missing_delta_rate_stump_ba": round(ba_miss, 4),
            "neg_delta_rate_stump_ba": round(ba_neg, 4),
            "context_switch_count_stump_ba": round(ba_sw, 4),
            "max_single_field_ba": round(max_ba, 4),
            "passed": fam_ok,
        }

    # ID-renaming invariance check (E02)
    enc = ActionEventEncoder()
    rename_max_diff = 0.0
    fingerprint_invariance_ok = True
    sample_for_rename = flat_cases[: min(12, len(flat_cases))]
    for c in sample_for_rename:
        renamed_events = [
            ActionEvent(**{**ev.to_dict(), "session_id": f"renamed_sess_{idx}", "seq": ev.seq + 100})
            for idx, ev in enumerate(c.events)
        ]
        v_orig = enc.encode_sequence(c.events)
        v_ren = enc.encode_sequence(renamed_events)
        diff = float(np.max(np.abs(v_orig - v_ren))) if v_orig.size > 0 else 0.0
        rename_max_diff = max(rename_max_diff, diff)
        if compute_causal_fingerprint(renamed_events) != c.fingerprint:
            fingerprint_invariance_ok = False
    rename_invariance_ok = (rename_max_diff == 0.0) and fingerprint_invariance_ok

    # Incomplete/missing-event check (E02)
    missing_cases = [
        c for c in flat_cases if any(ev.observable_delta is None for ev in c.events)
    ]
    missing_all_finite = True
    for c in missing_cases[:12]:
        arr = enc.encode_sequence(c.events)
        if not bool(np.all(np.isfinite(arr))) or arr.dtype != np.float32:
            missing_all_finite = False
    missing_check_ok = (len(missing_cases) > 0) and missing_all_finite

    passed = (
        split_report.passed
        and (len(group_overlaps) == 0)
        and leakage_ok
        and rename_invariance_ok
        and missing_check_ok
    )

    return {
        "schema_version": "trace_bank_data_audit_v2",
        "passed": passed,
        "total_cases": len(flat_cases),
        "split_audit": split_report.to_dict(),
        "group_id_overlaps": group_overlaps,
        "single_field_leakage": single_field_leakage,
        "id_rename_invariance": {
            "passed": rename_invariance_ok,
            "encoder_max_diff": rename_max_diff,
            "fingerprint_invariance_ok": fingerprint_invariance_ok,
            "checked_cases": len(sample_for_rename),
        },
        "missing_event_handling": {
            "passed": missing_check_ok,
            "cases_with_none_delta": len(missing_cases),
            "all_encoded_finite_float32": missing_all_finite,
        },
    }


__all__ = [
    "DEFAULT_GOVERNOR_QUALIFY_PROFILES",
    "TRACE_FAMILIES_V2",
    "TraceBankCase",
    "audit_trace_bank_leakage",
    "build_recovery_stream_fixtures",
    "compute_causal_fingerprint",
    "generate_trace_bank_v2",
    "load_governor_qualify_config",
]
