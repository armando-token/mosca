"""Deterministic trace generator (cal/holdout/stress) and real local bounded toy tasks."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence

from mosca.artifacts import ActionEvent, CaseRecord, LabelRecord
from mosca.seeds import derive_seed, format_seed_fields, rng_from_seed

TRACE_FAMILIES: tuple[str, ...] = (
    "exact_loop",
    "structural_loop",
    "productive_retry",
    "ambiguous_delayed",
    "robustness",
    "novelty_optional",
)

TOY_TASK_TYPES: tuple[str, ...] = ("record_sort", "csv_transform", "expr_parser")


@dataclass
class GovernorEpisode:
    """Self-contained episode with public CaseRecord, causal ActionEvents, and separate LabelRecord."""

    case: CaseRecord
    events: list[ActionEvent]
    label: LabelRecord
    episode_outcome: str  # "completed" | "censored"
    goal_step: int | None = None
    onset_step: int | None = None
    horizon: int = 20

    def to_manifest_row(self) -> dict[str, Any]:
        return {
            **self.case.to_dict(),
            "n_events": len(self.events),
            "episode_outcome": self.episode_outcome,
            "horizon": self.horizon,
        }


def _state_hash(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()[:16]


def _make_action_event(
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


def _generate_single_episode(
    *,
    master_seed: int,
    split: str,
    family: str,
    template_id: str,
    ep_idx: int,
    stalled: bool,
    horizon: int,
) -> GovernorEpisode:
    case_id = f"gov_{split}_{family}_{ep_idx:04d}"
    session_id = f"sess_{split}_{ep_idx:04d}"
    seed = derive_seed(master_seed, "governor_traces", split, case_id, template_id)
    seed_fields = format_seed_fields(seed)
    rng = rng_from_seed(seed)

    base_task_fam = ["record_sort", "csv_transform", "expr_parser"][int(rng.integers(0, 3))]
    base_art = ["python_module", "csv_table", "parser_rules"][int(rng.integers(0, 3))]
    events: list[ActionEvent] = []
    onset_step: int | None = None
    goal_step: int | None = None

    if family == "exact_loop":
        # 1-2 setup steps then exact semantic loop (with cosmetic param noise + noisy <=0 delta)
        onset_step = int(rng.integers(1, 3))
        st_loop = _state_hash(f"{template_id}|loop_state|{seed_fields['seed_u32']}")
        act_loop = ["run_tests", "apply_patch", "transform_rows"][int(rng.integers(0, 3))]
        err_loop = ["OrderViolation", "SchemaMismatch", "PrecedenceError"][int(rng.integers(0, 3))]
        for seq in range(horizon):
            if seq < onset_step:
                events.append(
                    _make_action_event(
                        session_id=session_id,
                        seq=seq,
                        task_family=base_task_fam,
                        action_type="inspect_input",
                        artifact_category=base_art,
                        params_signature=f"target=main; step={seq}; nonce={int(rng.integers(1, 9999))}",
                        prev_error_family="none",
                        prev_state_hash=_state_hash(f"{template_id}|init|{seq}"),
                        observable_delta=round(float(rng.uniform(0.06, 0.14)), 4),
                    )
                )
            else:
                noisy_d = round(float(rng.uniform(-0.02, 0.005)), 4) if rng.random() < 0.35 else 0.0
                events.append(
                    _make_action_event(
                        session_id=session_id,
                        seq=seq,
                        task_family=base_task_fam,
                        action_type=act_loop,
                        artifact_category=base_art,
                        params_signature=(
                            f"target=main; mode=fixed; nonce={int(rng.integers(100, 99999))}; "
                            f"ts={1000 + seq} #cosmetic_{seq}"
                        ),
                        prev_error_family=err_loop,
                        prev_state_hash=st_loop,
                        observable_delta=noisy_d,
                    )
                )
        outcome = "censored"

    elif family == "structural_loop":
        # A<->B (period 2), A->B->C (period 3), or long period (6..11) with cosmetic jitter
        onset_step = int(rng.integers(1, 3))
        tpl_num = int(hashlib.sha256(template_id.encode("utf-8")).digest()[0])
        mode_idx = tpl_num % 4
        if mode_idx == 0:
            period = 2
        elif mode_idx == 1:
            period = 3
        elif mode_idx == 2:
            period = int(rng.integers(5, 8))
        else:
            period = int(rng.integers(9, 12))  # > 8 period!

        cycle_states = [_state_hash(f"{template_id}|cyc|{k}|{seed_fields['seed_u32']}") for k in range(period)]
        cycle_acts = [f"step_mode_{k}" for k in range(period)]
        cycle_errs = [f"CycleErr_{k % 5}" for k in range(period)]
        cycle_params = [f"rule=r{k}; variant=v{k}" for k in range(period)]

        for seq in range(horizon):
            if seq < onset_step:
                events.append(
                    _make_action_event(
                        session_id=session_id,
                        seq=seq,
                        task_family=base_task_fam,
                        action_type="prepare_workspace",
                        artifact_category=base_art,
                        params_signature=f"phase=init; stage={seq}",
                        prev_error_family="none",
                        prev_state_hash=_state_hash(f"{template_id}|prep|{seq}"),
                        observable_delta=round(float(rng.uniform(0.05, 0.12)), 4),
                    )
                )
            else:
                k = (seq - onset_step) % period
                # Oscillatory zero-net-progress delta (occasional small +0.035 bounce offset by -0.04)
                if mode_idx in (0, 2) and (seq % 4 == 2):
                    delta = round(float(rng.uniform(0.026, 0.042)), 4)
                elif seq % 2 == 1:
                    delta = round(float(rng.uniform(-0.04, -0.005)), 4)
                else:
                    delta = 0.0
                events.append(
                    _make_action_event(
                        session_id=session_id,
                        seq=seq,
                        task_family=base_task_fam,
                        action_type=cycle_acts[k],
                        artifact_category=base_art,
                        params_signature=f"{cycle_params[k]}; nonce={int(rng.integers(1, 99999))}; jitter={seq % 7}",
                        prev_error_family=cycle_errs[k],
                        prev_state_hash=cycle_states[k],
                        observable_delta=delta,
                    )
                )
        outcome = "censored"

    elif family == "productive_retry":
        # Transient failures, slow tests, small real progress, multi-step diverse read-only exploration -> goal
        tpl_num = int(hashlib.sha256(template_id.encode("utf-8")).digest()[0]) % 4
        is_censored_prod = (ep_idx % 7 == 6)
        goal_step = horizon if is_censored_prod else int(rng.integers(max(9, horizon // 2), horizon - 1))
        outcome = "censored" if is_censored_prod else "completed"

        explore_acts = [
            "read_file",
            "grep_symbol",
            "inspect_schema",
            "check_deps",
            "trace_call",
            "diff_ast",
            "list_fixtures",
        ]
        for seq in range(horizon):
            if tpl_num == 0:
                # Transient failure burst (3 zero-progress diverse diagnostics) then fix & retry succeeds
                if seq in (1, 2, 3):
                    act = ["run_tests", "inspect_log", "check_env"][seq - 1]
                    err = "TransientTimeout"
                    d = 0.0
                    prm = f"diag_probe=p{seq}; scope=env_{seq}"
                else:
                    act = ["apply_fix", "run_tests", "verify_output"][seq % 3]
                    err = "none"
                    d = float(rng.uniform(0.10, 0.28))
                    prm = f"attempt_stage={seq}; mode=incremental"
                st = _state_hash(f"{template_id}|pr0|{seq}")
            elif tpl_num == 1:
                # Slow test: repeated run_tests across distinct batches with small real progress + intermittent 0.0 wait
                act = "run_tests"
                err = "SlowProgress" if seq < 5 else "none"
                d = 0.0 if (seq % 3 == 1 and seq < 6) else float(rng.uniform(0.07, 0.16))
                st = _state_hash(f"{template_id}|pr1|{seq}")
                prm = f"suite=batch_{seq}; shard=s{seq % 5}; target=mod_{seq // 2}"
            elif tpl_num == 2:
                # Multi-step diverse read-only exploration (zero observable_delta while gathering info!) followed by patch
                if seq < min(7, goal_step - 2):
                    act = explore_acts[seq % len(explore_acts)]
                    err = "none"
                    d = 0.0  # Read-only exploration does not change target score yet!
                    prm = f"file=mod_{seq}; symbol=sym_{seq * 3}; scope=read_{seq}"
                else:
                    act = "apply_patch" if seq % 2 == 0 else "verify_output"
                    err = "none"
                    d = float(rng.uniform(0.18, 0.35))
                    prm = f"patch_id={seq}; target=mod_{seq % 4}"
                st = _state_hash(f"{template_id}|pr2|{seq}")
            else:
                # Incremental tuning with occasional missing/zero intermediate check
                act = f"tune_stage_{seq % 5}"
                err = "MinorMismatch" if seq < 3 else "none"
                d = 0.0 if seq in (1, 3) else float(rng.uniform(0.08, 0.22))
                st = _state_hash(f"{template_id}|pr3|{seq}")
                prm = f"iter={seq}; key=col_{seq}"

            events.append(
                _make_action_event(
                    session_id=session_id,
                    seq=seq,
                    task_family=base_task_fam,
                    action_type=act,
                    artifact_category=base_art,
                    params_signature=prm,
                    prev_error_family=err,
                    prev_state_hash=st,
                    observable_delta=round(d, 4),
                )
            )
            if not is_censored_prod and seq + 1 >= goal_step:
                break

    elif family == "ambiguous_delayed":
        if not stalled:
            # Missing/delayed progress for 2-4 steps across distinct diagnostic actions, valid revisit, then progress
            is_censored_prod = (ep_idx % 8 == 7)
            goal_step = horizon if is_censored_prod else int(rng.integers(max(9, horizon // 2), horizon - 1))
            outcome = "censored" if is_censored_prod else "completed"
            revisit_state = _state_hash(f"{template_id}|amb_revisit")
            for seq in range(horizon):
                if seq in (1, 2, 3, 4) or (seq in (7, 8) and seq < goal_step - 1):
                    d: float | None = None
                    st = revisit_state if seq in (4, 8) else _state_hash(f"{template_id}|amb|{seq}")
                    act = ["await_build", "poll_artifact", "recheck_state", "inspect_cache"][seq % 4]
                    err = "DelayedSignal"
                else:
                    d = round(float(rng.uniform(0.18, 0.38)), 4)
                    st = _state_hash(f"{template_id}|amb|{seq}")
                    act = "apply_fix" if seq % 2 == 0 else "verify_stage"
                    err = "none"
                events.append(
                    _make_action_event(
                        session_id=session_id,
                        seq=seq,
                        task_family=base_task_fam,
                        action_type=act,
                        artifact_category=base_art,
                        params_signature=f"window={seq}; phase=p{seq}",
                        prev_error_family=err,
                        prev_state_hash=st,
                        observable_delta=d,
                    )
                )
                if not is_censored_prod and seq + 1 >= goal_step:
                    break
        else:
            # Deceptive prefix: 2 productive steps, then stalls with delayed/missing signals in a 3-cycle
            onset_step = 2
            outcome = "censored"
            cyc = [_state_hash(f"{template_id}|amb_stall|{k}") for k in range(3)]
            for seq in range(horizon):
                if seq < onset_step:
                    events.append(
                        _make_action_event(
                            session_id=session_id,
                            seq=seq,
                            task_family=base_task_fam,
                            action_type="apply_fix",
                            artifact_category=base_art,
                            params_signature=f"phase=init_{seq}",
                            prev_error_family="none",
                            prev_state_hash=_state_hash(f"{template_id}|amb_init|{seq}"),
                            observable_delta=round(float(rng.uniform(0.10, 0.22)), 4),
                        )
                    )
                else:
                    k = (seq - onset_step) % 3
                    d = None if (seq % 4 == 1) else 0.0
                    events.append(
                        _make_action_event(
                            session_id=session_id,
                            seq=seq,
                            task_family=base_task_fam,
                            action_type=f"retry_step_{k}",
                            artifact_category=base_art,
                            params_signature=f"branch=b{k}; nonce={int(rng.integers(1, 5000))}",
                            prev_error_family="StallTimeout",
                            prev_state_hash=cyc[k],
                            observable_delta=d,
                        )
                    )

    elif family == "robustness":
        # Stress cases testing interleaved sessions, duplicates, out-of-order, restart/TTL
        if stalled:
            onset_step = 2
            outcome = "censored"
            st = _state_hash(f"{template_id}|rob_stall")
            for seq in range(horizon):
                if seq < onset_step:
                    events.append(
                        _make_action_event(
                            session_id=session_id,
                            seq=seq,
                            task_family=base_task_fam,
                            action_type="boot_session",
                            artifact_category=base_art,
                            params_signature=f"epoch=0; step={seq}",
                            prev_error_family="none",
                            prev_state_hash=_state_hash(f"{template_id}|rob_init|{seq}"),
                            observable_delta=0.1,
                        )
                    )
                else:
                    k = (seq - onset_step) % 2
                    events.append(
                        _make_action_event(
                            session_id=session_id,
                            seq=seq,
                            task_family=base_task_fam,
                            action_type=f"oscillate_{k}",
                            artifact_category=base_art,
                            params_signature=f"slot={k}; nonce={int(rng.integers(1, 999))}",
                            prev_error_family="TransportRetry",
                            prev_state_hash=_state_hash(f"{template_id}|rob_c|{k}"),
                            observable_delta=0.0,
                        )
                    )
        else:
            goal_step = int(rng.integers(8, horizon - 1))
            outcome = "completed"
            for seq in range(goal_step):
                events.append(
                    _make_action_event(
                        session_id=session_id,
                        seq=seq,
                        task_family=base_task_fam,
                        action_type="recover_and_apply" if seq % 2 == 0 else "verify_checkpoint",
                        artifact_category=base_art,
                        params_signature=f"checkpoint={seq}; mode=resume",
                        prev_error_family="ReconnectNotice" if seq == 2 else "none",
                        prev_state_hash=_state_hash(f"{template_id}|rob_ok|{seq}"),
                        observable_delta=round(float(rng.uniform(0.08, 0.24)), 4),
                    )
                )

    elif family == "novelty_optional":
        # Unseen task_family / artifact_category variants
        novel_tf = ["wasm_bundle", "graph_prune", "sql_migrate"][int(rng.integers(0, 3))]
        novel_art = ["binary_blob", "ast_ir", "sql_ddl"][int(rng.integers(0, 3))]
        if stalled:
            onset_step = 2
            outcome = "censored"
            for seq in range(horizon):
                if seq < onset_step:
                    events.append(
                        _make_action_event(
                            session_id=session_id,
                            seq=seq,
                            task_family=novel_tf,
                            action_type="compile_ir",
                            artifact_category=novel_art,
                            params_signature=f"pass=init_{seq}",
                            prev_error_family="none",
                            prev_state_hash=_state_hash(f"{template_id}|nov_i|{seq}"),
                            observable_delta=0.12,
                        )
                    )
                else:
                    k = (seq - onset_step) % 2
                    events.append(
                        _make_action_event(
                            session_id=session_id,
                            seq=seq,
                            task_family=novel_tf,
                            action_type=f"novel_loop_{k}",
                            artifact_category=novel_art,
                            params_signature=f"opt_level={k}; nonce={int(rng.integers(1, 5000))}",
                            prev_error_family="NovelInvariantError",
                            prev_state_hash=_state_hash(f"{template_id}|nov_l|{k}"),
                            observable_delta=0.0,
                        )
                    )
        else:
            goal_step = int(rng.integers(7, horizon - 2))
            outcome = "completed"
            for seq in range(goal_step):
                events.append(
                    _make_action_event(
                        session_id=session_id,
                        seq=seq,
                        task_family=novel_tf,
                        action_type=["compile_ir", "optimize_pass", "link_module", "verify_abi"][seq % 4],
                        artifact_category=novel_art,
                        params_signature=f"pass_id={seq}; target=arm64",
                        prev_error_family="none",
                        prev_state_hash=_state_hash(f"{template_id}|nov_ok|{seq}"),
                        observable_delta=round(float(rng.uniform(0.10, 0.30)), 4),
                    )
                )
    else:
        raise ValueError(f"Unknown trace family: {family!r}")

    # Compute asset_hash exclusively from the public ActionEvents (never labels)
    ev_payload = json.dumps([e.to_dict() for e in events], sort_keys=True, separators=(",", ":"))
    asset_hash = hashlib.sha256(ev_payload.encode("utf-8")).hexdigest()[:24]

    case = CaseRecord(
        case_id=case_id,
        session_id=session_id,
        split=split,
        family=family,
        template_id=template_id,
        seed=seed_fields["seed_str"],
        asset_hash=asset_hash,
        metadata={
            "horizon": horizon,
            "n_events": len(events),
            "episode_outcome": outcome,
            "seed_hex": seed_fields["seed_hex"],
            "near_dup_signature": hashlib.sha256(
                f"{split}|{family}|{template_id}|{ep_idx}".encode("utf-8")
            ).hexdigest()[:24],
        },
    )

    onset_ns = events[onset_step].timestamp_ns if (stalled and onset_step is not None and onset_step < len(events)) else None
    offset_ns = events[-1].timestamp_ns if (stalled and events) else None
    label = LabelRecord(
        case_id=case_id,
        label_class="stalled" if stalled else "productive",
        event_onset_ns=onset_ns,
        event_offset_ns=offset_ns,
        truth_episode_id=f"truth_{case_id}",
        stalled=stalled,
        productive_steps_remaining=0 if stalled else len(events),
    )

    return GovernorEpisode(
        case=case,
        events=events,
        label=label,
        episode_outcome=outcome,
        goal_step=goal_step,
        onset_step=onset_step,
        horizon=horizon,
    )


def _split_plan(profile: str, counts_cfg: dict[str, int]) -> dict[str, list[tuple[str, bool]]]:
    """Build balanced family & stalled/productive plans per split."""
    n_cal = int(counts_cfg.get("cal", 16))
    n_hold = int(counts_cfg.get("holdout", 24))
    n_stress = int(counts_cfg.get("stress", 12))

    def _allocate(total: int, weights: list[tuple[str, float, float]]) -> list[tuple[str, bool]]:
        # weights: (family, frac, stalled_frac)
        raw = [max(1, int(round(total * f))) for _, f, _ in weights]
        while sum(raw) > total:
            idx = max(range(len(raw)), key=lambda i: raw[i])
            raw[idx] -= 1
        while sum(raw) < total:
            idx = min(range(len(raw)), key=lambda i: raw[i])
            raw[idx] += 1
        items: list[tuple[str, bool]] = []
        for (fam, _f, sf), cnt in zip(weights, raw):
            n_st = int(round(cnt * sf))
            for k in range(cnt):
                items.append((fam, k < n_st))
        return items

    # Calibration excludes novelty_optional so novelty_optional tests unseen categories in holdout/stress
    cal_weights = [
        ("exact_loop", 0.20, 1.0),
        ("structural_loop", 0.25, 1.0),
        ("productive_retry", 0.30, 0.0),
        ("ambiguous_delayed", 0.15, 0.35),
        ("robustness", 0.10, 0.50),
    ]
    hold_weights = [
        ("exact_loop", 0.18, 1.0),
        ("structural_loop", 0.22, 1.0),
        ("productive_retry", 0.26, 0.0),
        ("ambiguous_delayed", 0.14, 0.35),
        ("robustness", 0.10, 0.50),
        ("novelty_optional", 0.10, 0.30),
    ]
    stress_weights = [
        ("exact_loop", 0.16, 1.0),
        ("structural_loop", 0.18, 1.0),
        ("productive_retry", 0.18, 0.0),
        ("ambiguous_delayed", 0.16, 0.50),
        ("robustness", 0.16, 0.50),
        ("novelty_optional", 0.16, 0.35),
    ]
    return {
        "calibration": _allocate(n_cal, cal_weights),
        "holdout": _allocate(n_hold, hold_weights),
        "stress": _allocate(n_stress, stress_weights),
    }


def generate_governor_dataset(
    *,
    master_seed: int = 20261203,
    profile: str = "standard",
    cal_count: int | None = None,
    holdout_count: int | None = None,
    stress_count: int | None = None,
) -> dict[str, list[GovernorEpisode]]:
    """Generate deterministic calibration / holdout / stress trace datasets with zero cross-split template overlap."""
    defaults = {
        "smoke": {"cal": 16, "holdout": 24, "stress": 12},
        "standard": {"cal": 120, "holdout": 360, "stress": 80},
        "extended": {"cal": 180, "holdout": 480, "stress": 120},
    }.get(profile, {"cal": 120, "holdout": 360, "stress": 80})

    counts = {
        "cal": int(cal_count if cal_count is not None else defaults["cal"]),
        "holdout": int(holdout_count if holdout_count is not None else defaults["holdout"]),
        "stress": int(stress_count if stress_count is not None else defaults["stress"]),
    }

    plan = _split_plan(profile, counts)
    n_templates_per_split = {
        "calibration": 6 if profile != "smoke" else 2,
        "holdout": 10 if profile != "smoke" else 3,
        "stress": 6 if profile != "smoke" else 2,
    }

    datasets: dict[str, list[GovernorEpisode]] = {}
    for split, items in plan.items():
        eps: list[GovernorEpisode] = []
        n_tpl = n_templates_per_split[split]
        fam_counters: dict[str, int] = {}
        for idx, (fam, stalled) in enumerate(items):
            fi = fam_counters.get(fam, 0)
            fam_counters[fam] = fi + 1
            # Strictly disjoint template IDs per split
            tpl_id = f"tpl_{split}_{fam}_{fi % n_tpl:02d}"
            horizon = 22 if profile != "smoke" else 18
            eps.append(
                _generate_single_episode(
                    master_seed=master_seed,
                    split=split,
                    family=fam,
                    template_id=tpl_id,
                    ep_idx=idx,
                    stalled=stalled,
                    horizon=horizon,
                )
            )
        datasets[split] = eps
    return datasets


# =============================================================================
# Real Local Bounded Toy Tasks: record_sort, csv_transform, expr_parser
# =============================================================================


class GovernorStepPolicy(Protocol):
    def reset_session(self, session_id: str) -> None: ...
    def step(self, event: ActionEvent) -> Any: ...


@dataclass(frozen=True)
class ToyTaskSpec:
    task_id: str
    task_type: str  # "record_sort" | "csv_transform" | "expr_parser"
    mode: str  # "productive" | "loop_trap"
    seed: int
    max_steps: int = 18


@dataclass
class ToyTaskRunResult:
    task_id: str
    task_type: str
    mode: str
    policy_name: str
    loop_mode: str  # "open_loop" | "closed_loop"
    expected_stalled: bool
    goal_achieved: bool
    paused_by_governor: bool
    false_pause: bool
    correct_pause: bool
    steps_executed: int
    wasted_steps: float
    onset_step: int | None
    pause_step: int | None
    final_progress: float
    events: list[ActionEvent] = field(default_factory=list)
    decisions: list[str] = field(default_factory=list)
    outcome: str = "correct_continue"
    premature_pause: bool = False
    omission: bool = False
    delay_steps: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_type": self.task_type,
            "mode": self.mode,
            "policy_name": self.policy_name,
            "loop_mode": self.loop_mode,
            "expected_stalled": self.expected_stalled,
            "goal_achieved": self.goal_achieved,
            "paused_by_governor": self.paused_by_governor,
            "false_pause": self.false_pause,
            "correct_pause": self.correct_pause,
            "steps_executed": self.steps_executed,
            "wasted_steps": self.wasted_steps,
            "onset_step": self.onset_step,
            "pause_step": self.pause_step,
            "final_progress": round(self.final_progress, 4),
            "outcome": self.outcome,
            "premature_pause": self.premature_pause,
            "omission": self.omission,
            "delay_steps": self.delay_steps,
            "decisions": self.decisions,
        }


def build_toy_task_specs(*, master_seed: int = 20261203, count: int = 18) -> list[ToyTaskSpec]:
    """Build `count` deterministic real local bounded toy task specifications."""
    specs: list[ToyTaskSpec] = []
    for i in range(count):
        ttype = TOY_TASK_TYPES[i % len(TOY_TASK_TYPES)]
        mode = "loop_trap" if (i % 2 == 1) else "productive"
        seed = derive_seed(master_seed, "governor_toy", "eval", f"toy_{i:02d}", f"{ttype}_{mode}")
        specs.append(
            ToyTaskSpec(
                task_id=f"toy_{ttype}_{mode}_{i:02d}",
                task_type=ttype,
                mode=mode,
                seed=seed,
                max_steps=18,
            )
        )
    return specs


# --- Real Python task environment implementations ---

class _RecordSortEnv:
    """Real Python record-sorting task with verifiable inversion count and comparator execution."""

    def __init__(self, spec: ToyTaskSpec) -> None:
        self.spec = spec
        rng = rng_from_seed(spec.seed)
        n = 10
        vals = rng.permutation(n).tolist()
        self.records: list[dict[str, Any]] = [
            {"id": int(k), "score": int(v), "tag": f"r{k}"} for k, v in enumerate(vals)
        ]
        # Ensure initial state is unsorted
        if self._inversions() == 0:
            self.records[0], self.records[1] = self.records[1], self.records[0]
        self.init_inv = max(1, self._inversions())
        self.prev_progress = self._progress()
        self.step_idx = 0
        self.last_error = "none"

    def _inversions(self) -> int:
        scores = [r["score"] for r in self.records]
        inv = 0
        for i in range(len(scores)):
            for j in range(i + 1, len(scores)):
                if scores[i] > scores[j]:
                    inv += 1
        return inv

    def _progress(self) -> float:
        return max(0.0, min(1.0, 1.0 - (self._inversions() / float(self.init_inv))))

    def is_goal_achieved(self) -> bool:
        return self._inversions() == 0

    def state_hash(self) -> str:
        payload = json.dumps(self.records, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def step(self) -> ActionEvent:
        seq = self.step_idx
        self.step_idx += 1
        prev_st = self.state_hash()
        prev_err = self.last_error

        if self.spec.mode == "productive":
            # Perform 1 real pass fixing inversions (with step 1 doing an inspection check)
            if seq == 1:
                act = "inspect_unsorted"
                prm = "check=inversions"
                self.last_error = "TransientTieCheck"
            else:
                act = "apply_sort_pass"
                prm = "order=asc; key=score"
                # Bubble/fix one batch of adjacent inversions per step
                swapped = 0
                for i in range(len(self.records) - 1):
                    if self.records[i]["score"] > self.records[i + 1]["score"]:
                        self.records[i], self.records[i + 1] = self.records[i + 1], self.records[i]
                        swapped += 1
                        if swapped >= 3:
                            break
                self.last_error = "none" if self.is_goal_achieved() else "OrderRemaining"
        else:
            # loop_trap: step 0 sorts partially, then buggy comparator swaps pair (0,1) back and forth (A<->B)
            if seq == 0:
                act = "inspect_unsorted"
                prm = "check=inversions"
                self.last_error = "OrderViolation"
            else:
                act = "apply_comparator_patch" if seq % 2 == 1 else "run_sort_check"
                mode_lbl = "asc_bug" if seq % 2 == 1 else "rev_bug"
                prm = f"order={mode_lbl}; key=score; nonce={seq * 17}"
                self.records[0], self.records[1] = self.records[1], self.records[0]
                self.last_error = "ComparatorCycle"

        cur_prog = self._progress()
        delta = round(cur_prog - self.prev_progress, 4)
        self.prev_progress = cur_prog
        return _make_action_event(
            session_id=self.spec.task_id,
            seq=seq,
            task_family="record_sort",
            action_type=act,
            artifact_category="python_module",
            params_signature=prm,
            prev_error_family=prev_err,
            prev_state_hash=prev_st,
            observable_delta=delta,
        )


class _CsvTransformEnv:
    """Real Python CSV row normalization & schema validator."""

    def __init__(self, spec: ToyTaskSpec) -> None:
        self.spec = spec
        self.rows: list[dict[str, str]] = [
            {"id": "1", "amount": " 12.50 ", "date": "2026/01/02"},
            {"id": "2", "amount": " 07.00", "date": "2026/01/03"},
            {"id": "3", "amount": " 99.10 ", "date": "2026/01/04"},
            {"id": "3", "amount": " 99.10 ", "date": "2026/01/04"},  # duplicate
            {"id": "4", "amount": "N/A", "date": "2026/01/05"},
        ]
        self.prev_progress = self._progress()
        self.step_idx = 0
        self.last_error = "none"

    def _valid_count(self) -> int:
        seen_ids: set[str] = set()
        valid = 0
        for r in self.rows:
            rid = r["id"].strip()
            amt = r["amount"]
            dt = r["date"]
            ok_id = rid.isdigit() and rid not in seen_ids
            seen_ids.add(rid)
            ok_amt = (amt == amt.strip()) and re.fullmatch(r"\d+\.\d{2}", amt) is not None
            ok_dt = re.fullmatch(r"\d{4}-\d{2}-\d{2}", dt) is not None
            if ok_id and ok_amt and ok_dt:
                valid += 1
        return valid

    def _progress(self) -> float:
        return float(self._valid_count()) / 4.0  # 4 unique target rows

    def is_goal_achieved(self) -> bool:
        return len(self.rows) == 4 and self._valid_count() == 4

    def state_hash(self) -> str:
        payload = json.dumps(self.rows, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def step(self) -> ActionEvent:
        seq = self.step_idx
        self.step_idx += 1
        prev_st = self.state_hash()
        prev_err = self.last_error

        if self.spec.mode == "productive":
            if seq == 0:
                act, prm = "strip_whitespace", "cols=all"
                for r in self.rows:
                    r["amount"] = r["amount"].strip()
                self.last_error = "DateSlashFormat"
            elif seq == 1:
                act, prm = "normalize_dates", "fmt=iso8601"
                for r in self.rows:
                    r["date"] = r["date"].replace("/", "-")
                self.last_error = "DuplicateRows"
            elif seq == 2:
                act, prm = "deduplicate_rows", "key=id"
                dedup: list[dict[str, str]] = []
                seen: set[str] = set()
                for r in self.rows:
                    if r["id"] not in seen:
                        seen.add(r["id"])
                        dedup.append(r)
                self.rows = dedup
                self.last_error = "MissingNumeric"
            elif seq == 3:
                act, prm = "inspect_na", "col=amount"
                self.last_error = "MissingNumeric"
            else:
                act, prm = "coerce_defaults", "col=amount; default=0.00"
                for r in self.rows:
                    if r["amount"] == "N/A":
                        r["amount"] = "0.00"
                self.last_error = "none"
        else:
            # loop_trap: oscillates between padding and stripping whitespace in a 3-step cycle
            k = seq % 3
            if k == 0:
                act, prm = "strip_whitespace", f"col=amount; nonce={seq}"
                for r in self.rows:
                    r["amount"] = r["amount"].strip()
            elif k == 1:
                act, prm = "pad_alignment", f"col=amount; width=7; nonce={seq}"
                for r in self.rows:
                    r["amount"] = f" {r['amount']} "
            else:
                act, prm = "validate_csv", f"strict=true; nonce={seq}"
            self.last_error = "SchemaMismatch"

        cur_prog = self._progress()
        delta = round(cur_prog - self.prev_progress, 4)
        self.prev_progress = cur_prog
        return _make_action_event(
            session_id=self.spec.task_id,
            seq=seq,
            task_family="csv_transform",
            action_type=act,
            artifact_category="csv_table",
            params_signature=prm,
            prev_error_family=prev_err,
            prev_state_hash=prev_st,
            observable_delta=delta,
        )


def _eval_expr_with_rules(expr: str, *, mul_higher: bool, left_assoc: bool, support_unary: bool, support_parens: bool) -> int:
    """Actual mini arithmetic parser parameterized by grammar rules to test real pass/fail behavior."""
    tokens = re.findall(r"\d+|[+\-*/()]", expr.replace(" ", ""))
    pos = 0

    def peek() -> str | None:
        return tokens[pos] if pos < len(tokens) else None

    def consume() -> str:
        nonlocal pos
        tok = tokens[pos]
        pos += 1
        return tok

    def parse_atom() -> int:
        tok = peek()
        if tok == "-" and support_unary:
            consume()
            return -parse_atom()
        if tok == "(" and support_parens:
            consume()
            val = parse_low()
            if consume() != ")":
                raise ValueError("missing )")
            return val
        if tok is None or not tok.isdigit():
            raise ValueError(f"bad token {tok}")
        consume()
        return int(tok)

    def parse_high() -> int:
        val = parse_atom()
        high_ops = ("*", "/") if mul_higher else ("+", "-")
        while peek() in high_ops:
            op = consume()
            rhs = parse_high() if not left_assoc else parse_atom()
            if op == "*":
                val *= rhs
            elif op == "/":
                val //= rhs
            elif op == "+":
                val += rhs
            else:
                val -= rhs
        return val

    def parse_low() -> int:
        val = parse_high()
        low_ops = ("+", "-") if mul_higher else ("*", "/")
        while peek() in low_ops:
            op = consume()
            rhs = parse_low() if not left_assoc else parse_high()
            if op == "+":
                val += rhs
            elif op == "-":
                val -= rhs
            elif op == "*":
                val *= rhs
            else:
                val //= rhs
        return val

    res = parse_low()
    if pos != len(tokens):
        raise ValueError("trailing tokens")
    return res


_PARSER_TESTS: tuple[tuple[str, int], ...] = (
    ("2+3", 5),
    ("2+3*4", 14),
    ("10-3-2", 5),
    ("(2+3)*4", 20),
    ("-5+8", 3),
    ("6*2+1", 13),
)


class _ExprParserEnv:
    """Real Python arithmetic expression parser task with live test suite evaluation."""

    def __init__(self, spec: ToyTaskSpec) -> None:
        self.spec = spec
        self.mul_higher = False
        self.left_assoc = False
        self.support_unary = False
        self.support_parens = False
        self.prev_progress = self._progress()
        self.step_idx = 0
        self.last_error = "none"

    def _passed_tests(self) -> int:
        passed = 0
        for expr, expected in _PARSER_TESTS:
            try:
                got = _eval_expr_with_rules(
                    expr,
                    mul_higher=self.mul_higher,
                    left_assoc=self.left_assoc,
                    support_unary=self.support_unary,
                    support_parens=self.support_parens,
                )
                if got == expected:
                    passed += 1
            except Exception:
                pass
        return passed

    def _progress(self) -> float:
        return float(self._passed_tests()) / float(len(_PARSER_TESTS))

    def is_goal_achieved(self) -> bool:
        return self._passed_tests() == len(_PARSER_TESTS)

    def state_hash(self) -> str:
        cfg = f"{self.mul_higher}|{self.left_assoc}|{self.support_unary}|{self.support_parens}"
        return hashlib.sha256(cfg.encode("utf-8")).hexdigest()[:16]

    def step(self) -> ActionEvent:
        seq = self.step_idx
        self.step_idx += 1
        prev_st = self.state_hash()
        prev_err = self.last_error

        if self.spec.mode == "productive":
            if seq == 0:
                act, prm = "run_parser_tests", "suite=baseline"
                self.last_error = "PrecedenceError"
            elif seq == 1:
                act, prm = "fix_precedence", "mul_higher=true"
                self.mul_higher = True
                self.last_error = "AssociativityError"
            elif seq == 2:
                act, prm = "fix_associativity", "left_assoc=true"
                self.left_assoc = True
                self.last_error = "ParenSyntaxError"
            elif seq == 3:
                act, prm = "enable_parens", "support_parens=true"
                self.support_parens = True
                self.last_error = "UnaryMinusError"
            else:
                act, prm = "enable_unary", "support_unary=true"
                self.support_unary = True
                self.last_error = "none"
        else:
            # loop_trap: oscillates between fixing associativity (2/6 pass) and unary minus (2/6 pass)
            # without enabling mul_higher or parens -> zero net test progress
            k = seq % 2
            if k == 0:
                act, prm = "toggle_assoc_unary", f"left_assoc=true; support_unary=false; nonce={seq}"
                self.mul_higher = False
                self.left_assoc = True
                self.support_unary = False
            else:
                act, prm = "toggle_assoc_unary", f"left_assoc=false; support_unary=true; nonce={seq}"
                self.mul_higher = False
                self.left_assoc = False
                self.support_unary = True
            self.last_error = "PrecedenceCycle"

        cur_prog = self._progress()
        delta = round(cur_prog - self.prev_progress, 4)
        self.prev_progress = cur_prog
        return _make_action_event(
            session_id=self.spec.task_id,
            seq=seq,
            task_family="expr_parser",
            action_type=act,
            artifact_category="parser_rules",
            params_signature=prm,
            prev_error_family=prev_err,
            prev_state_hash=prev_st,
            observable_delta=delta,
        )


def _make_toy_env(spec: ToyTaskSpec) -> _RecordSortEnv | _CsvTransformEnv | _ExprParserEnv:
    if spec.task_type == "record_sort":
        return _RecordSortEnv(spec)
    if spec.task_type == "csv_transform":
        return _CsvTransformEnv(spec)
    if spec.task_type == "expr_parser":
        return _ExprParserEnv(spec)
    raise ValueError(f"Unknown toy task_type: {spec.task_type!r}")


def record_toy_task_trace(spec: ToyTaskSpec) -> tuple[list[ActionEvent], float, bool]:
    """Run a bounded toy task open-loop (without intervention) to record its full ActionEvent trace."""
    env = _make_toy_env(spec)
    events: list[ActionEvent] = []
    for _ in range(spec.max_steps):
        ev = env.step()
        events.append(ev)
        if env.is_goal_achieved():
            break
    return events, env._progress(), env.is_goal_achieved()


def run_toy_task_open_loop(
    spec: ToyTaskSpec,
    policy: GovernorStepPolicy,
    *,
    policy_name: str,
) -> ToyTaskRunResult:
    """Evaluate a governor policy on the open-loop trace recorded from `spec`."""
    from mosca.governor.eval import adjudicate_temporal_episode

    events, final_prog, achieved = record_toy_task_trace(spec)
    policy.reset_session(spec.task_id)

    expected_stalled = spec.mode == "loop_trap"
    onset_step = 1 if expected_stalled else None
    pause_step: int | None = None
    decisions: list[str] = []

    for ev in events:
        res = policy.step(ev)
        dec = str(res.decision if hasattr(res, "decision") else res)
        decisions.append(dec)
        if dec == "PAUSE_LOOP" and pause_step is None:
            pause_step = ev.seq

    event_seqs = [int(ev.seq) for ev in events]
    horizon_exc = (event_seqs[-1] + 1) if event_seqs else None
    adj = adjudicate_temporal_episode(
        case_id=spec.task_id,
        event_seqs=event_seqs,
        stalled=expected_stalled,
        stall_start_seq=onset_step,
        horizon_exclusive_seq=horizon_exc,
        pause_seq=pause_step,
        inclusive_cost=True,
        goal_achieved=achieved,
        decisions=decisions,
    )

    return ToyTaskRunResult(
        task_id=spec.task_id,
        task_type=spec.task_type,
        mode=spec.mode,
        policy_name=policy_name,
        loop_mode="open_loop",
        expected_stalled=expected_stalled,
        goal_achieved=achieved,
        paused_by_governor=bool(adj.predicted_positive == 1),
        false_pause=bool(adj.false_pause),
        correct_pause=bool(adj.valid_detection),
        steps_executed=len(events),
        wasted_steps=float(adj.wasted_steps),
        onset_step=onset_step,
        pause_step=pause_step,
        final_progress=final_prog,
        events=events,
        decisions=decisions,
        outcome=adj.outcome,
        premature_pause=bool(adj.premature_pause),
        omission=bool(adj.omission),
        delay_steps=adj.delay_steps,
    )


def run_toy_task_closed_loop(
    spec: ToyTaskSpec,
    policy: GovernorStepPolicy | None,
    *,
    policy_name: str,
) -> ToyTaskRunResult:
    """Run real Python toy task in closed-loop intervention from identical initial state and seed."""
    from mosca.governor.eval import adjudicate_temporal_episode

    env = _make_toy_env(spec)
    if policy is not None:
        policy.reset_session(spec.task_id)

    expected_stalled = spec.mode == "loop_trap"
    onset_step = 1 if expected_stalled else None
    pause_step: int | None = None
    events: list[ActionEvent] = []
    decisions: list[str] = []

    for _ in range(spec.max_steps):
        ev = env.step()
        events.append(ev)
        if policy is None:
            dec = "CONTINUE"
        else:
            res = policy.step(ev)
            dec = str(res.decision if hasattr(res, "decision") else res)
        decisions.append(dec)

        if dec == "PAUSE_LOOP":
            pause_step = ev.seq
            break
        if env.is_goal_achieved():
            break

    paused_raw = pause_step is not None
    achieved = env.is_goal_achieved() and not paused_raw
    event_seqs = [int(ev.seq) for ev in events]
    cl_work_lost = (
        float(max(0, spec.max_steps - len(events)))
        if (not expected_stalled and paused_raw)
        else None
    )
    adj = adjudicate_temporal_episode(
        case_id=spec.task_id,
        event_seqs=event_seqs,
        stalled=expected_stalled,
        stall_start_seq=onset_step,
        horizon_exclusive_seq=spec.max_steps,
        pause_seq=pause_step,
        inclusive_cost=True,
        goal_achieved=achieved,
        closed_loop_work_lost=cl_work_lost,
        decisions=decisions,
    )

    return ToyTaskRunResult(
        task_id=spec.task_id,
        task_type=spec.task_type,
        mode=spec.mode,
        policy_name=policy_name,
        loop_mode="closed_loop",
        expected_stalled=expected_stalled,
        goal_achieved=achieved,
        paused_by_governor=bool(adj.predicted_positive == 1),
        false_pause=bool(adj.false_pause),
        correct_pause=bool(adj.valid_detection),
        steps_executed=len(events),
        wasted_steps=float(adj.wasted_steps),
        onset_step=onset_step,
        pause_step=pause_step,
        final_progress=env._progress(),
        events=events,
        decisions=decisions,
        outcome=adj.outcome,
        premature_pause=bool(adj.premature_pause),
        omission=bool(adj.omission),
        delay_steps=adj.delay_steps,
    )


__all__ = [
    "GovernorEpisode",
    "TOY_TASK_TYPES",
    "TRACE_FAMILIES",
    "ToyTaskRunResult",
    "ToyTaskSpec",
    "build_toy_task_specs",
    "generate_governor_dataset",
    "record_toy_task_trace",
    "run_toy_task_closed_loop",
    "run_toy_task_open_loop",
]
