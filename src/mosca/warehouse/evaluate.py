"""Phase D warehouse fleet evaluation (P0-P5), E08 benchmarks, `--resume`, and R5 reporting."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
import tomllib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pyarrow as pa

import mosca.data.normalize  # noqa: F401
from mosca.artifacts import (
    ActionEvent,
    CorruptArtifactError,
    read_json,
    read_jsonl,
    read_parquet,
    write_csv_atomic,
    write_json,
    write_jsonl,
    write_parquet,
)
from mosca.data.extract import extract_mb_subgraph
from mosca.governor.candidates import (
    BOUNDED_CANDIDATE_POLICIES,
    LOAD_BUCKETS,
    STRONG_BASELINE_POLICIES,
    make_candidate_policy,
)
from mosca.governor.eval import adjudicate_temporal_episode
from mosca.governor.policies import (
    MBPolicy,
    MBPolicyConfig,
    build_governor_csr,
    build_rewired_mb_control,
    calibrate_threshold_on_cal,
    make_policy,
)
from mosca.governor.schema import ActionEventEncoder
from mosca.governor.sessions import InProcessWatchdog, LocalIPCWatchdog
from mosca.graphs.csr import CSRGraph
from mosca.graphs.schema import GraphBundle, build_mb_fixture_graph
from mosca.metrics import latency_percentiles
from mosca.runner import SignalInterruptFlag, compute_dataset_lock_hash, validate_unit_checkpoint
from mosca.runtime import (
    atomic_write_text,
    compute_code_tree_sha,
    compute_config_hash,
    configure_threads,
    find_repo_root,
    get_code_fingerprint,
    get_git_info,
    get_rss_mib,
    probe_hardware_os,
    sha256_bytes,
    sha256_file,
    utc_now_iso,
)
from mosca.seeds import derive_seed, rng_from_seed
from mosca.warehouse.engine import WarehouseSimulator
from mosca.warehouse.oracle import ORACLE_VERSION
from mosca.warehouse.planner import (
    ConventionalFleetRecovery,
    StaticDistanceCache,
    calibrate_p1_params,
)
from mosca.warehouse.scenario import (
    CROSSING,
    OBSTACLE,
    STATION_DROP,
    STATION_PICKUP,
    WarehouseScenario,
    build_analytical_map,
    compute_scenario_hash,
    generate_profile_scenarios,
    generate_warehouse_scenario,
    load_warehouse_config,
)
from mosca.warehouse.telemetry import (
    WarehouseObservation,
    ZoneObservation,
    observation_to_action_event,
    zone_observation_to_action_event,
)

# Canonical Arrow schema matching SPEC.md §3.4.1 `episodes.parquet`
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

PER_WORLD_CSV_FIELDS: list[str] = [
    "world_id",
    "split",
    "family",
    "topology",
    "load_tier",
    "arm",
    "policy",
    "provenance",
    "orders_emitted",
    "orders_completed",
    "orders_cancelled",
    "orders_pending",
    "throughput_per_hr",
    "p95_delivery_ticks",
    "completion_rate",
    "blocked_ticks_total",
    "blocked_ticks_per_robot",
    "committed_collisions",
    "rejected_proposals",
    "interventions_authorized",
    "replans",
    "unrecovered_replans",
    "runtime_s",
]

WAREHOUSE_P2_CANDIDATES: tuple[str, ...] = (
    "exact_state_counter",
    "cycle_detector_k",
    "cycle_detector_k24",
    "cosine_window_8",
    "cosine_window_20",
    "cosine_window_48",
    "stall_timer_hysteresis",
)

OPERATIONAL_STALL_ORACLE_LABELS: frozenset[str] = frozenset(
    {"persistent_deadlock", "oscillation", "starvation"}
)


def write_episodes_parquet(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    """Write episode adjudication rows using the exact canonical SPEC §3.4.1 Arrow schema."""
    target = Path(path)
    if not rows:
        empty_cols = {
            name: pa.array([], type=field.type)
            for name, field in zip(EPISODES_PARQUET_SCHEMA.names, EPISODES_PARQUET_SCHEMA)
        }
        table = pa.table(empty_cols, schema=EPISODES_PARQUET_SCHEMA)
        return write_parquet(target, table)

    def _opt_int(v: Any) -> int | None:
        if v is None:
            return None
        return int(v)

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
            "onset_seq": pa.array([_opt_int(r.get("onset_seq")) for r in rows], type=pa.int64()),
            "pause_seq": pa.array([_opt_int(r.get("pause_seq")) for r in rows], type=pa.int64()),
            "horizon_seq": pa.array([_opt_int(r.get("horizon_seq")) for r in rows], type=pa.int64()),
            "wasted_steps": pa.array([float(r["wasted_steps"]) for r in rows], type=pa.float64()),
            "delay_steps": pa.array([_opt_int(r.get("delay_steps")) for r in rows], type=pa.int64()),
            "premature_pause": pa.array([bool(r["premature_pause"]) for r in rows], type=pa.bool_()),
            "omission": pa.array([bool(r["omission"]) for r in rows], type=pa.bool_()),
            "false_pause": pa.array([bool(r["false_pause"]) for r in rows], type=pa.bool_()),
            "inconclusive": pa.array([bool(r["inconclusive"]) for r in rows], type=pa.bool_()),
        },
        schema=EPISODES_PARQUET_SCHEMA,
    )
    return write_parquet(target, table)


def _load_toml_safe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        with open(path, "rb") as fh:
            return tomllib.load(fh)
    except Exception:
        return {}


def probe_uno_q_device() -> tuple[str | dict[str, Any], str]:
    """Probe physical Arduino UNO Q availability without fabricating measurements."""
    env_dev = os.environ.get("MOSCA_UNO_Q_DEVICE", "").strip()
    if env_dev and Path(env_dev).exists():
        return {"device_path": env_dev, "status": "attached"}, "uno_q_device_detected"

    serial_matches: list[str] = []
    for pattern in ("tty.usbmodem*", "tty.usbserial*", "cu.usbmodem*", "cu.usbserial*"):
        for p in sorted(Path("/dev").glob(pattern)):
            serial_matches.append(str(p))

    if serial_matches and sys.platform == "darwin":
        try:
            proc = subprocess.run(
                ["system_profiler", "SPUSBDataType"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            low = (proc.stdout or "").lower()
            if "arduino" in low and "uno" in low:
                return {"serial_ports": serial_matches, "status": "attached"}, "uno_q_usb_detected"
        except Exception:
            pass

    return "untested", "no_uno_q_device_attached"


def resolve_worker_count(wh_cfg: Mapping[str, Any], profile: str) -> tuple[int, float | None]:
    """Enforce `workers = 1` whenever RAM < `min_ram_gb_for_2_workers` (16 GiB)."""
    prof_cfg = dict((wh_cfg.get("profiles") or {}).get(profile) or {})
    ext_cfg = dict((wh_cfg.get("profiles") or {}).get("extended") or {})
    requested = int(prof_cfg.get("workers", 1))
    min_ram_gb = float(ext_cfg.get("min_ram_gb_for_2_workers", 16.0))
    hw = probe_hardware_os()
    total_bytes = hw.get("total_ram_bytes")
    ram_gb = (float(total_bytes) / float(1024**3)) if total_bytes else None
    if ram_gb is None or ram_gb < min_ram_gb:
        return 1, ram_gb
    return max(1, requested), ram_gb


def _load_mb_bundle_for_warehouse(
    repo_root: Path,
    master_seed: int,
    cache_namespace: str = "mb_governor_v1",
    *,
    allow_synthetic_fallback: bool = True,
) -> tuple[GraphBundle, bool]:
    cache_dir = repo_root / "data" / "derived" / "subgraphs" / cache_namespace
    if (cache_dir / "manifest.json").is_file() and (cache_dir / "provenance.json").is_file():
        try:
            bundle = GraphBundle.load(cache_dir)
            if bundle.provenance.get("provenance") == "flywire_real":
                return bundle, False
        except Exception:
            pass
    n_path = repo_root / "data" / "derived" / "neurons.parquet"
    e_path = repo_root / "data" / "derived" / "edges.parquet"
    if n_path.is_file() and e_path.is_file():
        bundle = extract_mb_subgraph(
            cache_namespace=cache_namespace,
            repo_root=repo_root,
            neurons_path=n_path,
            edges_path=e_path,
            out_dir=cache_dir,
            allow_fixture_fallback=allow_synthetic_fallback,
            seed=master_seed,
        )
        return bundle, bundle.provenance.get("provenance") != "flywire_real"
    if not allow_synthetic_fallback:
        raise FileNotFoundError(f"Missing FlyWire cache at {cache_dir}")
    return build_mb_fixture_graph(seed=master_seed, cache_namespace=cache_namespace), True


def _policy_provenance(policy_name: str, subgraph_provenance: str) -> str:
    if policy_name.startswith("mb_") or policy_name.startswith("abl_") or policy_name.startswith("P3"):
        return subgraph_provenance
    return "synthetic_surrogate"


def _build_smoke_calibration_worlds(master_seed: int, wh_cfg: Mapping[str, Any]) -> list[WarehouseScenario]:
    """Generate dedicated disjoint `calibration` worlds for `smoke` so calibration never touches holdout."""
    base_h = int((wh_cfg.get("profiles") or {}).get("smoke", {}).get("horizon_ticks", 80))
    warmup = min(10, int((wh_cfg.get("world") or {}).get("warmup_ticks", 20)))
    specs = [
        ("smoke_cal_00", "calibration", "two_robot_crossing", "crossing_hub", "high", 16, 8, max(base_h, 100)),
        ("smoke_cal_01", "calibration", "productive_queue", "corridor_aisles", "low", 16, 4, min(base_h, 80)),
        ("smoke_cal_03", "calibration", "burst_bottleneck", "burst_depot", "high", 16, 10, max(base_h, 120)),
    ]
    return [
        generate_warehouse_scenario(
            world_id=wid,
            split=sp,
            family=fam,
            topology=topo,
            load_tier=tier,
            grid_size=gsz,
            n_robots=nrob,
            horizon_ticks=hor,
            warmup_ticks=warmup,
            master_seed=master_seed,
        )
        for wid, sp, fam, topo, tier, gsz, nrob, hor in specs
    ]


def _build_extended_calibration_worlds(master_seed: int, wh_cfg: Mapping[str, Any]) -> list[WarehouseScenario]:
    """Generate disjoint `calibration` worlds if `extended` runs standalone without prior `standard` frozen.json."""
    horizon = min(180, int((wh_cfg.get("profiles") or {}).get("extended", {}).get("horizon_ticks", 360)))
    warmup = int((wh_cfg.get("world") or {}).get("warmup_ticks", 20))
    specs = [
        ("ext_cal_00", "calibration", "two_robot_crossing", "crossing_hub", "high", 32, 16),
        ("ext_cal_01", "calibration", "productive_queue", "corridor_aisles", "low", 32, 16),
        ("ext_cal_02", "calibration", "single_lane_corridor", "corridor_aisles", "high", 32, 16),
        ("ext_cal_03", "calibration", "burst_bottleneck", "burst_depot", "high", 32, 24),
        ("ext_cal_04", "calibration", "blocked_cell_or_robot", "crossing_hub", "medium", 32, 16),
        ("ext_cal_05", "calibration", "low_load", "burst_depot", "low", 32, 12),
    ]
    return [
        generate_warehouse_scenario(
            world_id=wid,
            split=sp,
            family=fam,
            topology=topo,
            load_tier=tier,
            grid_size=gsz,
            n_robots=nrob,
            horizon_ticks=horizon,
            warmup_ticks=warmup,
            master_seed=master_seed,
        )
        for wid, sp, fam, topo, tier, gsz, nrob in specs
    ]


# =============================================================================
# Common Replay Extraction & Temporal Adjudication
# =============================================================================


class _CommonReplayEpisode:
    """Adapter exposing `.case`, `.label`, `.onset_step`, `.events` compatible with `calibrate_threshold_on_cal`."""

    def __init__(
        self,
        *,
        case_id: str,
        world_id: str,
        split: str,
        family: str,
        stalled: bool,
        onset_step: int | None,
        events: list[ActionEvent],
        active_mask: list[bool],
    ) -> None:
        self.case = type("_Case", (), {"case_id": case_id, "family": family, "world_id": world_id, "split": split})()
        self.label = type("_Label", (), {"stalled": stalled})()
        self.onset_step = onset_step
        self.events = events
        self.active_mask = active_mask


def _extract_common_replay_episodes(
    scenario: WarehouseScenario,
    p0_res: Any,
) -> list[_CommonReplayEpisode]:
    """Build per-robot causal ActionEvent episodes from a frozen P0 stream + OperationalOracle incidents."""
    obs_by_robot: dict[str, list[WarehouseObservation]] = defaultdict(list)
    for raw in p0_res.observations_stream:
        obs = WarehouseObservation.from_dict(raw)
        obs_by_robot[obs.robot_id].append(obs)

    # Map earliest confirmed operational stall start_tick per robot
    stall_onset_by_robot: dict[str, int] = {}
    for inc in p0_res.oracle_incidents:
        if str(inc.get("label")) in OPERATIONAL_STALL_ORACLE_LABELS:
            st_tick = int(inc["start_tick"])
            for rid in inc.get("robot_ids") or ():
                rid_s = str(rid)
                if rid_s not in stall_onset_by_robot or st_tick < stall_onset_by_robot[rid_s]:
                    stall_onset_by_robot[rid_s] = st_tick

    episodes: list[_CommonReplayEpisode] = []
    for r in scenario.robots:
        rid = r.robot_id
        # Align 1:1 with closed-loop `_supervisor_step` (`engine.py:1091-1094`):
        # score strictly on active transit observations (`to_pickup`, `to_drop`).
        r_obs = sorted(
            (o for o in obs_by_robot.get(rid, []) if o.order_phase in ("to_pickup", "to_drop")),
            key=lambda o: o.effective_seq,
        )
        if not r_obs:
            continue
        events: list[ActionEvent] = [observation_to_action_event(o) for o in r_obs]
        active_mask: list[bool] = [True] * len(events)

        onset_seq: int | None = None
        stalled = False
        if rid in stall_onset_by_robot:
            st_tick = stall_onset_by_robot[rid]
            for o in r_obs:
                if int(o.tick) >= st_tick:
                    onset_seq = int(o.effective_seq)
                    break
            if onset_seq is not None:
                stalled = True

        episodes.append(
            _CommonReplayEpisode(
                case_id=f"{scenario.world_id}:{rid}",
                world_id=scenario.world_id,
                split=scenario.split,
                family=scenario.family,
                stalled=stalled,
                onset_step=onset_seq,
                events=events,
                active_mask=active_mask,
            )
        )
    return episodes


def _evaluate_policy_on_common_replay(
    *,
    policy_factory: Callable[[], Any],
    episodes: Sequence[_CommonReplayEpisode],
    source_stage: str,
    arm: str,
    policy_name: str,
    provenance: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run `policy_factory()` over frozen P0 causal episodes and adjudicate via `adjudicate_temporal_episode`."""
    pol = policy_factory()
    rows: list[dict[str, Any]] = []
    wasted_vals: list[float] = []
    tp = fp = tn = fn = 0
    premature_cnt = omission_cnt = false_pause_cnt = inconclusive_cnt = 0

    for ep in episodes:
        if not ep.events:
            continue
        sid = ep.events[0].session_id
        pol.reset_session(sid)
        seqs: list[int] = []
        scores: list[float] = []
        decisions: list[str] = []
        pause_seq: int | None = None

        for ev, is_active in zip(ep.events, ep.active_mask):
            dec_ev, sc = pol.step_with_score(ev)
            seqs.append(int(ev.seq))
            scores.append(float(sc))
            decisions.append(dec_ev.decision)
            if is_active and dec_ev.decision == "PAUSE_LOOP" and pause_seq is None:
                pause_seq = int(ev.seq)

        horizon_exc = seqs[-1] + 1
        adj = adjudicate_temporal_episode(
            case_id=ep.case.case_id,
            event_seqs=seqs,
            stalled=bool(ep.label.stalled),
            stall_start_seq=ep.onset_step,
            horizon_exclusive_seq=horizon_exc,
            pause_seq=pause_seq,
            scores=scores,
            decisions=decisions,
        )
        if ep.label.stalled:
            if adj.predicted_positive == 1:
                tp += 1
            else:
                fn += 1
        else:
            if adj.predicted_positive == 1:
                fp += 1
            else:
                tn += 1

        if adj.premature_pause:
            premature_cnt += 1
        if adj.omission:
            omission_cnt += 1
        if adj.false_pause:
            false_pause_cnt += 1
        if adj.inconclusive:
            inconclusive_cnt += 1

        wasted_vals.append(float(adj.wasted_steps))
        rows.append(
            {
                "case_id": ep.case.case_id,
                "source_stage": source_stage,
                "split": ep.case.split,
                "world_or_group_id": ep.case.world_id,
                "family": ep.case.family,
                "arm": arm,
                "policy": policy_name,
                "provenance": provenance,
                "stalled": bool(ep.label.stalled),
                "outcome": adj.outcome,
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

    pos_n = tp + fn
    neg_n = tn + fp
    recall = float(tp / pos_n) if pos_n > 0 else None
    fpr = float(fp / neg_n) if neg_n > 0 else None
    summary = {
        "n_episodes": len(rows),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "recall": recall,
        "fpr": fpr,
        "wasted_steps_mean": float(np.mean(wasted_vals)) if wasted_vals else 0.0,
        "premature_pauses": premature_cnt,
        "omissions": omission_cnt,
        "false_pauses": false_pause_cnt,
        "inconclusive_cases": inconclusive_cnt,
    }
    return rows, summary


def _evaluate_p1_on_common_replay(
    *,
    scenario: WarehouseScenario,
    p0_res: Any,
    episodes: Sequence[_CommonReplayEpisode],
    p1_params: Mapping[str, int],
    source_stage: str,
    provenance: str,
) -> list[dict[str, Any]]:
    """Evaluate `ConventionalFleetRecovery` (P1) on frozen P0 Common Replay observations."""
    obs_by_tick: dict[int, list[WarehouseObservation]] = defaultdict(list)
    for raw in p0_res.observations_stream:
        obs = WarehouseObservation.from_dict(raw)
        obs_by_tick[int(obs.tick)].append(obs)

    p1 = ConventionalFleetRecovery(
        stall_ticks_threshold=int(p1_params.get("p1_stall_ticks_threshold", 4)),
        cycle_k=int(p1_params.get("p1_cycle_k", 4)),
        recovery_cooldown_ticks=int(p1_params.get("p1_recovery_cooldown_ticks", 4)),
    )
    first_alert_seq: dict[str, int] = {}
    for t in sorted(obs_by_tick.keys()):
        robot_states = []
        for idx, o in enumerate(sorted(obs_by_tick[t], key=lambda x: x.robot_id)):
            robot_states.append(
                {
                    "robot_id": o.robot_id,
                    "pos": (idx, 0),  # positions unavailable in observation; stall threshold still active
                    "zone_id": o.zone_id,
                    "order_phase": o.order_phase,
                    "intended_next": None,
                    "ticks_since_progress": o.ticks_since_progress,
                    "block_reason": o.block_reason,
                    "legitimate_wait": o.legitimate_wait,
                }
            )
        recs = p1.recommend(current_tick=t, robot_states=robot_states)
        for rec in recs:
            if rec.decision == "REVIEW_STALL" and rec.target_id not in first_alert_seq:
                # Find active transit seq for that robot at tick t
                for o in obs_by_tick[t]:
                    if o.robot_id == rec.target_id and o.order_phase in ("to_pickup", "to_drop"):
                        first_alert_seq[rec.target_id] = int(o.effective_seq)
                        break

    rows: list[dict[str, Any]] = []
    for ep in episodes:
        if not ep.events:
            continue
        rid = ep.case.case_id.split(":", 1)[1]
        seqs = [int(ev.seq) for ev in ep.events]
        pause_seq = first_alert_seq.get(rid)
        adj = adjudicate_temporal_episode(
            case_id=ep.case.case_id,
            event_seqs=seqs,
            stalled=bool(ep.label.stalled),
            stall_start_seq=ep.onset_step,
            horizon_exclusive_seq=seqs[-1] + 1,
            pause_seq=pause_seq,
        )
        rows.append(
            {
                "case_id": ep.case.case_id,
                "source_stage": source_stage,
                "split": ep.case.split,
                "world_or_group_id": ep.case.world_id,
                "family": ep.case.family,
                "arm": "P1",
                "policy": "p1_conventional_recovery",
                "provenance": provenance,
                "stalled": bool(ep.label.stalled),
                "outcome": adj.outcome,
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
    return rows


# =============================================================================
# Closed-Loop Runner Helper & Simulation Row Formatter
# =============================================================================


def _sim_result_to_per_world_row(
    scenario: WarehouseScenario,
    sim_res: Any,
    *,
    provenance: str,
    runtime_s: float,
) -> dict[str, Any]:
    return {
        "world_id": scenario.world_id,
        "split": scenario.split,
        "family": scenario.family,
        "topology": scenario.topology,
        "load_tier": scenario.load_tier,
        "arm": sim_res.arm,
        "policy": sim_res.policy_name,
        "provenance": provenance,
        "orders_emitted": int(sim_res.orders_emitted),
        "orders_completed": int(sim_res.orders_completed),
        "orders_cancelled": int(sim_res.orders_cancelled),
        "orders_pending": int(sim_res.orders_pending),
        "throughput_per_hr": round(float(sim_res.throughput_per_hr), 6),
        "p95_delivery_ticks": round(float(sim_res.p95_delivery_ticks), 6)
        if sim_res.p95_delivery_ticks is not None
        else None,
        "completion_rate": round(float(sim_res.completion_rate), 6),
        "blocked_ticks_total": int(sim_res.blocked_ticks_total),
        "blocked_ticks_per_robot": round(float(sim_res.blocked_ticks_per_robot), 6),
        "committed_collisions": int(sim_res.committed_collisions),
        "rejected_proposals": int(sim_res.rejected_proposals),
        "interventions_authorized": int(sim_res.interventions_authorized),
        "replans": int(sim_res.replans),
        "unrecovered_replans": int(sim_res.unrecovered_replans),
        "runtime_s": round(float(runtime_s), 6),
    }


def _run_closed_loop_arm(
    scenario: WarehouseScenario,
    *,
    arm: str,
    wh_cfg: Mapping[str, Any],
    distance_cache: StaticDistanceCache,
    policy: Any | None = None,
    policy_name: str | None = None,
    zone_mode: bool = False,
    p1_params: Mapping[str, int] | None = None,
    provenance: str = "synthetic_surrogate",
) -> tuple[Any, dict[str, Any], float]:
    cfg_eff = dict(wh_cfg)
    if p1_params is not None:
        cfg_eff["planner"] = {**dict(wh_cfg.get("planner") or {}), **dict(p1_params)}

    t0 = time.monotonic()
    sim = WarehouseSimulator(
        scenario,
        arm=arm,
        config=cfg_eff,
        policy=policy,
        policy_name=policy_name,
        zone_mode=zone_mode,
        shadow=False,
        record_frames=False,
        distance_cache=distance_cache,
    )
    res = sim.run()
    dt = time.monotonic() - t0
    if int(res.committed_collisions) != 0:
        raise AssertionError(
            f"Safety invariant failed in {scenario.world_id} arm={arm}: committed_collisions={res.committed_collisions}"
        )
    row = _sim_result_to_per_world_row(scenario, res, provenance=provenance, runtime_s=dt)
    return res, row, dt


# =============================================================================
# Decoupled Replay Generation (`solved_deadlock`, `legitimate_wait`, `failure_case`)
# =============================================================================


def _capture_step_frames(
    scenario: WarehouseScenario,
    *,
    arm: str,
    wh_cfg: Mapping[str, Any],
    distance_cache: StaticDistanceCache,
    policy: Any | None = None,
    policy_name: str | None = None,
    zone_mode: bool = False,
    p1_params: Mapping[str, int] | None = None,
) -> tuple[Any, list[dict[str, Any]]]:
    """Run `WarehouseSimulator.step(t)` tick-by-tick and extract decoupled self-contained arm snapshots."""
    cfg_eff = dict(wh_cfg)
    if p1_params is not None:
        cfg_eff["planner"] = {**dict(wh_cfg.get("planner") or {}), **dict(p1_params)}
    sim = WarehouseSimulator(
        scenario,
        arm=arm,
        config=cfg_eff,
        policy=policy,
        policy_name=policy_name,
        zone_mode=zone_mode,
        shadow=False,
        record_frames=False,
        distance_cache=distance_cache,
    )

    arm_snapshots: list[dict[str, Any]] = []
    prev_log_idx = 0
    for t in range(scenario.horizon_ticks):
        sim.step(t)
        tick_logs = list(sim.controller.logs[prev_log_idx:])
        prev_log_idx = len(sim.controller.logs)

        robots_snap: list[dict[str, Any]] = []
        for rid in sorted(sim.robots.keys()):
            rt = sim.robots[rid]
            goal = sim._robot_goal(rt)
            robots_snap.append(
                {
                    "robot_id": rid,
                    "pos": [int(rt.pos[0]), int(rt.pos[1])],
                    "goal": [int(goal[0]), int(goal[1])] if goal is not None else None,
                    "phase": rt.phase,
                    "order_id": rt.assigned_order_id,
                    "wait_ticks": int(rt.wait_ticks),
                    "blocked_ticks": int(rt.blocked_ticks_total),
                    "ticks_since_progress": int(rt.ticks_since_progress),
                    "bump": bool(rt.priority_bump_delta > 0.0),
                    "defer": bool(rt.defer_ticks_remaining > 0),
                }
            )

        arm_snapshots.append(
            {
                "tick": int(t),
                "arm": arm,
                "policy": sim.policy_name,
                "orders_emitted": len(sim.emitted_order_ids),
                "orders_completed": sum(1 for o in sim.orders.values() if o.state == "completed"),
                "orders_cancelled": sum(1 for o in sim.orders.values() if o.state == "cancelled"),
                "orders_pending": sum(1 for o in sim.orders.values() if o.state in ("queued", "reserved", "loaded")),
                "blocked_ticks_total": sum(rt.blocked_ticks_total for rt in sim.robots.values()),
                "committed_collisions": int(sim.committed_collisions_total),
                "interventions_authorized": int(sim.controller.authorized_count),
                "blocked_cells": [[int(c[0]), int(c[1])] for c in sorted(sim.active_blocked_cells)],
                "robots": robots_snap,
                "interventions": tick_logs,
            }
        )

    # Finalize summary SimulationResult fields (consistent with sim.run() without re-stepping)
    emitted = len(sim.emitted_order_ids)
    completed_orders = [o for o in sim.orders.values() if o.state == "completed"]
    cancelled_orders = [o for o in sim.orders.values() if o.state == "cancelled"]
    pending_orders = [o for o in sim.orders.values() if o.state in ("queued", "reserved", "loaded")]
    warmup = min(scenario.warmup_ticks, max(0, scenario.horizon_ticks - 1))
    measured_ticks = max(1, scenario.horizon_ticks - warmup)
    measured_hours = (float(measured_ticks) * sim.tick_duration_s) / 3600.0
    completed_after_warmup = sum(
        1 for o in completed_orders if o.completed_tick is not None and o.completed_tick >= warmup
    )
    tp_hr = float(completed_after_warmup) / measured_hours if measured_hours > 0.0 else 0.0
    summary = {
        "orders_emitted": emitted,
        "orders_completed": len(completed_orders),
        "orders_cancelled": len(cancelled_orders),
        "orders_pending": len(pending_orders),
        "throughput_per_hr": tp_hr,
        "blocked_ticks_total": sum(rt.blocked_ticks_total for rt in sim.robots.values()),
        "interventions_authorized": sim.controller.authorized_count,
        "oracle_counts": sim.oracle.incidents_by_label(),
    }
    return summary, arm_snapshots


def _build_decoupled_replay_frames(
    *,
    replay_kind: str,
    scenario: WarehouseScenario,
    p3_factory: Callable[[], Any],
    p3_policy_name: str,
    comp_arm: str,
    comp_factory: Callable[[], Any] | None,
    comp_policy_name: str,
    zone_mode: bool,
    p1_params: Mapping[str, int],
    wh_cfg: Mapping[str, Any],
    distance_cache: StaticDistanceCache,
    graph_hash: str,
    provenance: str,
    decision_source: str = "Mac",
) -> list[dict[str, Any]]:
    """Build self-contained per-tick split-screen replay frames readable without importing simulator code."""
    p3_sum, p3_snaps = _capture_step_frames(
        scenario,
        arm="P3",
        wh_cfg=wh_cfg,
        distance_cache=distance_cache,
        policy=p3_factory(),
        policy_name=p3_policy_name,
        zone_mode=zone_mode,
    )
    comp_sum, comp_snaps = _capture_step_frames(
        scenario,
        arm=comp_arm,
        wh_cfg=wh_cfg,
        distance_cache=distance_cache,
        policy=comp_factory() if comp_factory is not None else None,
        policy_name=comp_policy_name,
        zone_mode=False,
        p1_params=p1_params if comp_arm == "P1" else None,
    )

    gmap = scenario.grid_map
    obstacles = [[int(r), int(c)] for r, c in np.argwhere(gmap.cells == OBSTACLE)]
    pickups = [[int(r), int(c)] for r, c in gmap.pickup_cells]
    drops = [[int(r), int(c)] for r, c in gmap.drop_cells]
    crossings = [[int(r), int(c)] for r, c in gmap.crossing_cells]
    grid_payload = {
        "name": gmap.name,
        "width": int(gmap.width),
        "height": int(gmap.height),
        "cells": gmap.cells.tolist(),
        "obstacles": obstacles,
        "pickups": pickups,
        "drops": drops,
        "crossings": crossings,
    }
    scenario_meta = {
        "world_id": scenario.world_id,
        "family": scenario.family,
        "topology": scenario.topology,
        "load_tier": scenario.load_tier,
        "n_robots": len(scenario.robots),
        "horizon_ticks": scenario.horizon_ticks,
        "seed": str(scenario.seed),
        "scenario_hash": scenario.scenario_hash,
        "candidate_arm": "P3",
        "candidate_policy": p3_policy_name,
        "comparator_arm": comp_arm,
        "comparator_policy": comp_policy_name,
        "graph_hash": graph_hash,
        "provenance": provenance,
        "p3_summary": p3_sum,
        "comparator_summary": comp_sum,
    }

    frames: list[dict[str, Any]] = []
    for t in range(len(p3_snaps)):
        s_p3 = p3_snaps[t]
        s_cmp = comp_snaps[t]
        frames.append(
            {
                "schema_version": "warehouse_replay_frame_v1",
                "replay_kind": replay_kind,
                "world_id": scenario.world_id,
                "tick": int(t),
                "horizon_ticks": int(scenario.horizon_ticks),
                "decision_source": decision_source,
                "grid": grid_payload,
                "scenario_meta": scenario_meta,
                "arms": {
                    "P3": s_p3,
                    "comparator": s_cmp,
                },
            }
        )
    return frames


def _analytical_scenario(
    name: str,
    *,
    world_id: str,
    family: str,
    horizon_ticks: int = 40,
    warmup_ticks: int = 5,
    seed: int = 20261203,
) -> WarehouseScenario:
    gmap, robots, orders, faults = build_analytical_map(name)
    sc_hash = compute_scenario_hash(gmap, robots, orders, faults, horizon_ticks, warmup_ticks, seed)
    return WarehouseScenario(
        world_id=world_id,
        split="replay",
        family=family,
        topology=name,
        load_tier="medium",
        grid_map=gmap,
        robots=robots,
        orders=orders,
        faults=faults,
        horizon_ticks=horizon_ticks,
        warmup_ticks=warmup_ticks,
        seed=seed,
        scenario_hash=sc_hash,
    )


# =============================================================================
# E08 Latency & RSS Benchmarks (`idle` and `under_load`)
# =============================================================================


def _measure_session_condition(
    *,
    csr: CSRGraph,
    config: MBPolicyConfig,
    session_loads: Sequence[int],
    warmup_ops: int,
    rounds: int,
    ops_per_round: int,
    repo_root: Path | None,
    cpu_load_condition: str,
) -> dict[str, Any]:
    """Benchmark 1, 8, 32 sessions with >=200 obs x >=3 rounds separating encode/kernel/IPC/E2E."""
    configure_threads(1)
    enc = ActionEventEncoder(seed=config.seed)

    def _make_warehouse_workload(n_sessions: int, n_ops: int) -> tuple[list[WarehouseObservation], list[ActionEvent]]:
        obs_list: list[WarehouseObservation] = []
        ev_list: list[ActionEvent] = []
        phases = ("to_pickup", "to_drop", "picking", "dropping")
        blocks = (None, "occupied", "reservation_wait", "vertex_conflict")
        for idx in range(n_ops):
            s_idx = idx % n_sessions
            seq = idx // n_sessions
            phase = phases[seq % len(phases)]
            blk = blocks[seq % len(blocks)]
            legit = phase in ("picking", "dropping")
            obs = WarehouseObservation(
                tick=seq,
                robot_id=f"r{s_idx:02d}",
                session_epoch=0,
                active_goal=f"drop:{(s_idx * 3) % 16},{(seq + s_idx) % 16}",
                zone_id=f"zone_{s_idx % 5}",
                order_phase=phase,
                est_distance_delta=0.0 if blk is not None else 1.0,
                service_progress=0.5 if legit else 0.0,
                ticks_since_progress=seq % 6 if blk is not None else 0,
                move_attempt="WAIT" if blk is not None else "MOVE",
                block_reason=blk,
                reservation_age=seq % 8,
                local_neighbors=({"dr": 0, "dc": 1, "phase": "to_drop", "blocked": blk is not None, "moving": blk is None},),
                legitimate_wait=legit,
                seq=seq,
                active_sessions=n_sessions,
                recent_oscillation=False,
                fruitless_replan=False,
            )
            obs_list.append(obs)
            ev_list.append(observation_to_action_event(obs))
        return obs_list, ev_list

    load_proc: subprocess.Popen[str] | None = None
    if cpu_load_condition == "under_load":
        # Light deterministic background CPU contention during measurement only
        load_code = (
            "import time; t_end = time.monotonic() + 60.0; x = 1.0001\n"
            "while time.monotonic() < t_end:\n"
            "    x = (x * 1.00003 + 0.1) % 997.0\n"
        )
        load_proc = subprocess.Popen(
            [sys.executable, "-c", load_code],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        time.sleep(0.05)

    sessions_out: dict[str, Any] = {}
    all_obs_bytes: list[int] = []
    max_worker_rss = 0.0
    try:
        for n_sess in session_loads:
            key = str(int(n_sess))
            warm_obs, warm_evs = _make_warehouse_workload(int(n_sess), warmup_ops)
            round_obs, _round_evs = _make_warehouse_workload(int(n_sess), ops_per_round)
            all_obs_bytes.extend(o.serialized_bytes() for o in round_obs)

            # In-process measurement
            pol_in = MBPolicy(csr, encoder=enc, config=config, quantized=True)
            wd_in = InProcessWatchdog(pol_in, ttl_s=30.0, max_sessions=max(64, int(n_sess) * 2))
            for ev in warm_evs:
                wd_in.submit(ev)
            for s_idx in range(int(n_sess)):
                pol_in.reset_session(f"r{s_idx:02d}@e0")
            wd_in._sessions.clear()

            in_e2e_ns: list[int] = []
            in_kernel_ns: list[int] = []
            for _r in range(rounds):
                for s_idx in range(int(n_sess)):
                    pol_in.reset_session(f"r{s_idx:02d}@e0")
                wd_in._sessions.clear()
                for obs in round_obs:
                    te0 = time.perf_counter_ns()
                    ev = observation_to_action_event(obs)
                    te1 = time.perf_counter_ns()
                    _dec, tm = wd_in.submit(ev)
                    encode_ns = max(1, te1 - te0)
                    in_kernel_ns.append(int(tm["kernel_ns"]))
                    in_e2e_ns.append(int(tm["e2e_ns"]) + encode_ns)

            # Local IPC measurement (separate subprocess NDJSON worker)
            with LocalIPCWatchdog(
                csr,
                config=config,
                quantized=True,
                ttl_s=30.0,
                max_sessions=max(64, int(n_sess) * 2),
                repo_root=repo_root,
            ) as wd_ipc:
                for ev in warm_evs:
                    wd_ipc.submit(ev)
                ipc_e2e_ns: list[int] = []
                ipc_kernel_ns: list[int] = []
                ipc_overhead_ns: list[int] = []
                encode_ns_list: list[int] = []
                t_wall_0 = time.perf_counter_ns()
                for r in range(rounds):
                    for obs in round_obs:
                        te0 = time.perf_counter_ns()
                        # Epoch-scoped session per round so each round maintains concurrent sessions
                        obs_r = WarehouseObservation(
                            tick=obs.tick,
                            robot_id=obs.robot_id,
                            session_epoch=r + 1,
                            active_goal=obs.active_goal,
                            zone_id=obs.zone_id,
                            order_phase=obs.order_phase,
                            est_distance_delta=obs.est_distance_delta,
                            service_progress=obs.service_progress,
                            ticks_since_progress=obs.ticks_since_progress,
                            move_attempt=obs.move_attempt,
                            block_reason=obs.block_reason,
                            reservation_age=obs.reservation_age,
                            local_neighbors=obs.local_neighbors,
                            legitimate_wait=obs.legitimate_wait,
                            seq=obs.seq,
                            active_sessions=obs.active_sessions,
                        )
                        ev = observation_to_action_event(obs_r)
                        te1 = time.perf_counter_ns()
                        enc_ns = max(1, te1 - te0)
                        _dec, tm = wd_ipc.submit(ev)
                        encode_ns_list.append(enc_ns)
                        ipc_kernel_ns.append(int(tm["kernel_ns"]))
                        ipc_overhead_ns.append(int(tm["ipc_ns"]))
                        ipc_e2e_ns.append(enc_ns + int(tm["e2e_ns"]))
                t_wall_1 = time.perf_counter_ns()
                wall_s = max(1e-9, (t_wall_1 - t_wall_0) / 1e9)
                w_stats = wd_ipc.stats()
                w_rss = float(w_stats["worker_rss_mib"])
                max_worker_rss = max(max_worker_rss, w_rss)

                sessions_out[key] = {
                    "concurrent_sessions": int(n_sess),
                    "cpu_load_condition": cpu_load_condition,
                    "rounds": int(rounds),
                    "ops_per_round": int(ops_per_round),
                    "total_samples": len(ipc_e2e_ns),
                    "e2e": latency_percentiles(ipc_e2e_ns),
                    "kernel": latency_percentiles(ipc_kernel_ns),
                    "ipc_overhead": latency_percentiles(ipc_overhead_ns),
                    "encode": latency_percentiles(encode_ns_list),
                    "in_process_e2e": latency_percentiles(in_e2e_ns),
                    "in_process_kernel": latency_percentiles(in_kernel_ns),
                    "ops_per_s": round(len(ipc_e2e_ns) / wall_s, 2),
                    "worker_active_sessions": int(w_stats["active_sessions"]),
                    "worker_session_memory_bytes": int(w_stats["session_memory_bytes"]),
                    "worker_rss_mib": round(w_rss, 3),
                }
    finally:
        if load_proc is not None:
            load_proc.terminate()
            try:
                load_proc.wait(timeout=2.0)
            except Exception:
                load_proc.kill()
                load_proc.wait()

    obs_bytes_mean = float(np.mean(all_obs_bytes)) if all_obs_bytes else 0.0
    p95_list = [
        float(v["e2e"]["p95_ms"])
        for v in sessions_out.values()
        if v["e2e"].get("p95_ms") is not None
    ]
    max_p95 = max(p95_list) if p95_list else None
    p95_32 = (
        float(sessions_out["32"]["e2e"]["p95_ms"])
        if "32" in sessions_out and sessions_out["32"]["e2e"].get("p95_ms") is not None
        else max_p95
    )
    return {
        "cpu_load_condition": cpu_load_condition,
        "observation_bytes_mean": round(obs_bytes_mean, 2),
        "sessions": sessions_out,
        "max_local_p95_ms": max_p95,
        "p95_at_32_sessions_ms": p95_32,
        "max_worker_rss_mib": round(max_worker_rss, 3),
    }


def run_warehouse_benchmarks(
    csr: CSRGraph,
    *,
    config: MBPolicyConfig,
    session_loads: Sequence[int] = (1, 8, 32),
    warmup_ops: int = 20,
    rounds: int = 3,
    ops_per_round: int = 200,
    repo_root: Path | None = None,
    target_p95_ms: float = 5.0,
) -> dict[str, Any]:
    """Run E08 benchmarks across `1, 8, 32` sessions under both `idle` and `under_load`."""
    configure_threads(1)
    idle_res = _measure_session_condition(
        csr=csr,
        config=config,
        session_loads=session_loads,
        warmup_ops=warmup_ops,
        rounds=rounds,
        ops_per_round=ops_per_round,
        repo_root=repo_root,
        cpu_load_condition="idle",
    )
    under_load_res = _measure_session_condition(
        csr=csr,
        config=config,
        session_loads=session_loads,
        warmup_ops=warmup_ops,
        rounds=rounds,
        ops_per_round=ops_per_round,
        repo_root=repo_root,
        cpu_load_condition="under_load",
    )
    peak_rss = max(get_rss_mib(), float(idle_res["max_worker_rss_mib"]), float(under_load_res["max_worker_rss_mib"]))
    p95_32_idle = idle_res["p95_at_32_sessions_ms"]
    p95_32_load = under_load_res["p95_at_32_sessions_ms"]
    return {
        "schema_version": "warehouse_benchmarks_v1",
        "cpu_load_condition": "idle",
        "blas_threads": 1,
        "clock": "time.perf_counter_ns",
        "observation_bytes_mean": idle_res["observation_bytes_mean"],
        "sessions": idle_res["sessions"],
        "sessions_under_load": under_load_res["sessions"],
        "conditions": {
            "idle": idle_res,
            "under_load": under_load_res,
        },
        "max_local_p95_ms": idle_res["max_local_p95_ms"],
        "max_under_load_p95_ms": under_load_res["max_local_p95_ms"],
        "p95_at_32_sessions_ms": p95_32_idle,
        "p95_at_32_sessions_under_load_ms": p95_32_load,
        "target_p95_ms": float(target_p95_ms),
        "within_target_p95": bool(p95_32_idle is not None and p95_32_idle <= float(target_p95_ms)),
        "peak_rss_mib": round(peak_rss, 3),
    }


# =============================================================================
# Stratified Paired World Bootstrap (`2000` resamples, world_id unit)
# =============================================================================


def stratified_paired_world_bootstrap(
    strata: Sequence[str],
    cand_values: Sequence[float],
    base_values: Sequence[float],
    *,
    mode: str = "rel_improvement",  # "rel_improvement" ((c-b)/b), "rel_reduction" (1 - c/b), "diff" (c-b), "ratio" (c/b)
    n_resamples: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Stratified paired world-level bootstrap preserving stratum sample sizes."""
    n = len(cand_values)
    if not (len(strata) == n == len(base_values)):
        raise ValueError("strata, cand_values, base_values must have equal length")
    if n == 0:
        return {
            "n_worlds": 0,
            "n_strata": 0,
            "n_resamples": int(n_resamples),
            "valid_resamples": 0,
            "point_cand": None,
            "point_base": None,
            "abs_diff": None,
            "estimate": None,
            "ci_low": None,
            "ci_high": None,
            "zero_denominator": False,
        }

    c_arr = np.asarray([float(x) for x in cand_values], dtype=np.float64)
    b_arr = np.asarray([float(x) for x in base_values], dtype=np.float64)
    by_stratum: dict[str, list[int]] = defaultdict(list)
    for idx, st in enumerate(strata):
        by_stratum[str(st)].append(idx)

    stratum_blocks = [np.asarray(by_stratum[k], dtype=np.int64) for k in sorted(by_stratum.keys())]
    point_c = float(np.mean(c_arr))
    point_b = float(np.mean(b_arr))
    abs_diff = float(point_c - point_b)

    rng = rng_from_seed(seed)
    boot_c = np.zeros(n_resamples, dtype=np.float64)
    boot_b = np.zeros(n_resamples, dtype=np.float64)
    for blk in stratum_blocks:
        m = len(blk)
        draws = rng.integers(0, m, size=(n_resamples, m))
        sampled_idx = blk[draws]
        boot_c += np.sum(c_arr[sampled_idx], axis=1)
        boot_b += np.sum(b_arr[sampled_idx], axis=1)
    boot_c /= float(n)
    boot_b /= float(n)

    q_low = 100.0 * (alpha / 2.0)
    q_high = 100.0 * (1.0 - alpha / 2.0)

    if mode == "diff":
        diffs = boot_c - boot_b
        return {
            "n_worlds": n,
            "n_strata": len(stratum_blocks),
            "n_resamples": int(n_resamples),
            "valid_resamples": int(n_resamples),
            "point_cand": point_c,
            "point_base": point_b,
            "abs_diff": abs_diff,
            "estimate": abs_diff,
            "ci_low": float(np.percentile(diffs, q_low)),
            "ci_high": float(np.percentile(diffs, q_high)),
            "zero_denominator": False,
        }

    if point_b <= 0.0:
        abs_diffs = boot_c - boot_b
        return {
            "n_worlds": n,
            "n_strata": len(stratum_blocks),
            "n_resamples": int(n_resamples),
            "valid_resamples": 0,
            "point_cand": point_c,
            "point_base": point_b,
            "abs_diff": abs_diff,
            "estimate": None,
            "ci_low": None,
            "ci_high": None,
            "abs_ci_low": float(np.percentile(abs_diffs, q_low)),
            "abs_ci_high": float(np.percentile(abs_diffs, q_high)),
            "zero_denominator": True,
        }

    valid_mask = boot_b > 0.0
    valid_resamples = int(np.sum(valid_mask))
    if mode == "rel_improvement":
        est = float((point_c - point_b) / point_b)
        b_vals = (boot_c[valid_mask] - boot_b[valid_mask]) / boot_b[valid_mask]
    elif mode == "rel_reduction":
        est = float(1.0 - (point_c / point_b))
        b_vals = 1.0 - (boot_c[valid_mask] / boot_b[valid_mask])
    elif mode == "ratio":
        est = float(point_c / point_b)
        b_vals = boot_c[valid_mask] / boot_b[valid_mask]
    else:
        raise ValueError(f"Unknown bootstrap mode: {mode!r}")

    ci_low = float(np.percentile(b_vals, q_low)) if valid_resamples > 0 else None
    ci_high = float(np.percentile(b_vals, q_high)) if valid_resamples > 0 else None
    return {
        "n_worlds": n,
        "n_strata": len(stratum_blocks),
        "n_resamples": int(n_resamples),
        "valid_resamples": valid_resamples,
        "point_cand": point_c,
        "point_base": point_b,
        "abs_diff": abs_diff,
        "estimate": est,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "zero_denominator": False,
    }


def _compute_warehouse_contrasts(
    *,
    per_world_rows: Sequence[Mapping[str, Any]],
    comparator_arm: str,
    rewired_names: Sequence[str],
    wh_cfg: Mapping[str, Any],
    master_seed: int,
    n_resamples: int,
) -> dict[str, Any]:
    """Compute world-level stratified paired bootstrap contrasts for H2, guardrails, secondary, and H3."""
    hold_rows = [r for r in per_world_rows if r["split"] == "holdout"]
    by_arm_world: dict[tuple[str, str], Mapping[str, Any]] = {
        (str(r["arm"]), str(r["world_id"])): r for r in hold_rows
    }
    hold_worlds = sorted({str(r["world_id"]) for r in hold_rows})
    world_meta = {str(r["world_id"]): r for r in hold_rows}
    th_cfg = dict(wh_cfg.get("thresholds") or {})

    def _paired_worlds(arm_a: str, arm_b: str, tier_filter: set[str] | None = None) -> list[str]:
        wids: list[str] = []
        for wid in hold_worlds:
            if tier_filter is not None and str(world_meta[wid]["load_tier"]) not in tier_filter:
                continue
            if (arm_a, wid) in by_arm_world and (arm_b, wid) in by_arm_world:
                wids.append(wid)
        return wids

    # H2 primary: high-congestion worlds (fallback to all holdout worlds if profile has no "high" tier)
    high_wids = _paired_worlds("P3", comparator_arm, {"high"})
    used_high_fallback = False
    if not high_wids:
        high_wids = _paired_worlds("P3", comparator_arm, None)
        used_high_fallback = True

    h2_boot = stratified_paired_world_bootstrap(
        [f"{world_meta[w]['family']}|{world_meta[w]['load_tier']}" for w in high_wids],
        [float(by_arm_world[("P3", w)]["throughput_per_hr"]) for w in high_wids],
        [float(by_arm_world[(comparator_arm, w)]["throughput_per_hr"]) for w in high_wids],
        mode="rel_improvement",
        n_resamples=n_resamples,
        seed=derive_seed(master_seed, "warehouse_boot", "h2", comparator_arm),
    )
    h2_min = float(th_cfg.get("h2_throughput_improvement_min", 0.05))
    h2_ci_floor = float(th_cfg.get("h2_ci_lower_min", 0.0))
    if not high_wids or h2_boot["estimate"] is None or h2_boot["ci_low"] is None:
        h2_verdict = "inconclusive"
    elif h2_boot["estimate"] >= h2_min and h2_boot["ci_low"] > h2_ci_floor:
        h2_verdict = "passes"
    elif h2_boot["estimate"] > 0.0 and h2_boot["ci_low"] <= h2_ci_floor <= (h2_boot["ci_high"] or 0.0):
        h2_verdict = "inconclusive"
    else:
        h2_verdict = "fails"

    # Guardrail 1: low/medium throughput non-inferiority (>= -0.03)
    lm_wids = _paired_worlds("P3", comparator_arm, {"low", "medium"})
    if not lm_wids:
        lm_wids = _paired_worlds("P3", comparator_arm, None)
    ni_tp_margin = float(th_cfg.get("non_inferiority_throughput_margin", -0.03))
    lm_tp_boot = stratified_paired_world_bootstrap(
        [f"{world_meta[w]['family']}|{world_meta[w]['load_tier']}" for w in lm_wids],
        [float(by_arm_world[("P3", w)]["throughput_per_hr"]) for w in lm_wids],
        [float(by_arm_world[(comparator_arm, w)]["throughput_per_hr"]) for w in lm_wids],
        mode="rel_improvement",
        n_resamples=n_resamples,
        seed=derive_seed(master_seed, "warehouse_boot", "holdout", "guardrail_tp"),
    )
    if not lm_wids or lm_tp_boot["ci_low"] is None:
        lm_tp_verdict = "inconclusive"
    elif lm_tp_boot["ci_low"] >= ni_tp_margin:
        lm_tp_verdict = "passes"
    elif (lm_tp_boot["ci_high"] or -1.0) < ni_tp_margin:
        lm_tp_verdict = "fails"
    else:
        lm_tp_verdict = "inconclusive"

    # Guardrail 2: p95 delivery ratio (<= 1.05) + censored/pending fraction
    p95_wids = [
        w
        for w in lm_wids
        if by_arm_world[("P3", w)].get("p95_delivery_ticks") is not None
        and by_arm_world[(comparator_arm, w)].get("p95_delivery_ticks") is not None
    ]
    p95_ratio_max = float(th_cfg.get("non_inferiority_p95_ratio_max", 1.05))
    p95_boot = stratified_paired_world_bootstrap(
        [f"{world_meta[w]['family']}|{world_meta[w]['load_tier']}" for w in p95_wids],
        [float(by_arm_world[("P3", w)]["p95_delivery_ticks"]) for w in p95_wids],
        [float(by_arm_world[(comparator_arm, w)]["p95_delivery_ticks"]) for w in p95_wids],
        mode="ratio",
        n_resamples=n_resamples,
        seed=derive_seed(master_seed, "warehouse_boot", "holdout", "guardrail_p95"),
    )
    if not p95_wids or p95_boot["ci_high"] is None:
        p95_verdict = "inconclusive"
    elif p95_boot["ci_high"] <= p95_ratio_max:
        p95_verdict = "passes"
    elif (p95_boot["ci_low"] or 999.0) > p95_ratio_max:
        p95_verdict = "fails"
    else:
        p95_verdict = "inconclusive"

    # Secondary blocked ticks reduction across all holdout worlds
    all_wids = _paired_worlds("P3", comparator_arm, None)
    blk_red_min = float(th_cfg.get("secondary_blocked_ticks_reduction_min", 0.20))
    sec_blk_boot = stratified_paired_world_bootstrap(
        [f"{world_meta[w]['family']}|{world_meta[w]['load_tier']}" for w in all_wids],
        [float(by_arm_world[("P3", w)]["blocked_ticks_total"]) for w in all_wids],
        [float(by_arm_world[(comparator_arm, w)]["blocked_ticks_total"]) for w in all_wids],
        mode="rel_reduction",
        n_resamples=n_resamples,
        seed=derive_seed(master_seed, "warehouse_boot", "holdout", "secondary_blocked"),
    )
    if sec_blk_boot["estimate"] is None or sec_blk_boot["ci_low"] is None:
        sec_blk_verdict = "inconclusive"
    elif sec_blk_boot["estimate"] >= blk_red_min and sec_blk_boot["ci_low"] > 0.0:
        sec_blk_verdict = "passes"
    elif sec_blk_boot["ci_low"] <= 0.0 <= (sec_blk_boot["ci_high"] or 0.0):
        sec_blk_verdict = "inconclusive"
    else:
        sec_blk_verdict = "fails"

    # H3: P3 vs P4 rewired median (blocked ticks reduction >= 3%, CI > 0, throughput >= -3%)
    p4_wids = [
        w
        for w in hold_worlds
        if ("P3", w) in by_arm_world and all((f"P4:{rn}", w) in by_arm_world for rn in rewired_names)
    ]
    p4_med_blocked = [
        float(np.median([float(by_arm_world[(f"P4:{rn}", w)]["blocked_ticks_total"]) for rn in rewired_names]))
        for w in p4_wids
    ]
    p4_med_tp = [
        float(np.median([float(by_arm_world[(f"P4:{rn}", w)]["throughput_per_hr"]) for rn in rewired_names]))
        for w in p4_wids
    ]
    h3_blk_boot = stratified_paired_world_bootstrap(
        [f"{world_meta[w]['family']}|{world_meta[w]['load_tier']}" for w in p4_wids],
        [float(by_arm_world[("P3", w)]["blocked_ticks_total"]) for w in p4_wids],
        p4_med_blocked,
        mode="rel_reduction",
        n_resamples=n_resamples,
        seed=derive_seed(master_seed, "warehouse_boot", "holdout", "h3_blocked"),
    )
    h3_tp_boot = stratified_paired_world_bootstrap(
        [f"{world_meta[w]['family']}|{world_meta[w]['load_tier']}" for w in p4_wids],
        [float(by_arm_world[("P3", w)]["throughput_per_hr"]) for w in p4_wids],
        p4_med_tp,
        mode="rel_improvement",
        n_resamples=n_resamples,
        seed=derive_seed(master_seed, "warehouse_boot", "holdout", "h3_tp"),
    )
    h3_blk_min = float(th_cfg.get("h3_blocked_ticks_reduction_min", 0.03))
    h3_tp_margin = float(th_cfg.get("h3_throughput_margin", -0.03))
    if not p4_wids or not rewired_names or h3_blk_boot["estimate"] is None or h3_blk_boot["ci_low"] is None:
        h3_verdict = "inconclusive"
    elif (
        h3_blk_boot["estimate"] >= h3_blk_min
        and h3_blk_boot["ci_low"] > 0.0
        and (h3_tp_boot["ci_low"] is not None and h3_tp_boot["ci_low"] >= h3_tp_margin)
    ):
        h3_verdict = "passes"
    elif h3_blk_boot["ci_low"] <= 0.0 <= (h3_blk_boot["ci_high"] or 0.0):
        h3_verdict = "inconclusive"
    else:
        h3_verdict = "fails"

    # Per-arm aggregate summary across holdout worlds
    arms_summary: dict[str, dict[str, Any]] = {}
    arm_keys = sorted({str(r["arm"]) for r in hold_rows})
    for a in arm_keys:
        arows = [r for r in hold_rows if str(r["arm"]) == a]
        emitted_sum = sum(int(r["orders_emitted"]) for r in arows)
        comp_sum = sum(int(r["orders_completed"]) for r in arows)
        pend_sum = sum(int(r["orders_pending"]) for r in arows)
        canc_sum = sum(int(r["orders_cancelled"]) for r in arows)
        p95_vals = [float(r["p95_delivery_ticks"]) for r in arows if r.get("p95_delivery_ticks") is not None]
        arms_summary[a] = {
            "n_worlds": len(arows),
            "policy": arows[0]["policy"],
            "provenance": arows[0]["provenance"],
            "throughput_mean": float(np.mean([float(r["throughput_per_hr"]) for r in arows])),
            "blocked_ticks_mean": float(np.mean([float(r["blocked_ticks_total"]) for r in arows])),
            "p95_delivery_mean": float(np.mean(p95_vals)) if p95_vals else None,
            "orders_emitted": emitted_sum,
            "orders_completed": comp_sum,
            "orders_cancelled": canc_sum,
            "orders_pending": pend_sum,
            "censored_fraction": float(pend_sum / emitted_sum) if emitted_sum > 0 else 0.0,
            "committed_collisions_total": sum(int(r["committed_collisions"]) for r in arows),
            "interventions_authorized_total": sum(int(r["interventions_authorized"]) for r in arows),
        }

    # P3 vs P1 and P3 vs P2 pairwise summary for transparency
    pairwise_vs: dict[str, Any] = {}
    for cmp_a in ("P0", "P1", "P2"):
        cwids = _paired_worlds("P3", cmp_a, None)
        if cwids:
            pairwise_vs[cmp_a] = {
                "throughput_rel": stratified_paired_world_bootstrap(
                    [f"{world_meta[w]['family']}|{world_meta[w]['load_tier']}" for w in cwids],
                    [float(by_arm_world[("P3", w)]["throughput_per_hr"]) for w in cwids],
                    [float(by_arm_world[(cmp_a, w)]["throughput_per_hr"]) for w in cwids],
                    mode="rel_improvement",
                    n_resamples=n_resamples,
                    seed=derive_seed(master_seed, "warehouse_boot", "pair_tp", cmp_a),
                ),
                "blocked_rel_reduction": stratified_paired_world_bootstrap(
                    [f"{world_meta[w]['family']}|{world_meta[w]['load_tier']}" for w in cwids],
                    [float(by_arm_world[("P3", w)]["blocked_ticks_total"]) for w in cwids],
                    [float(by_arm_world[(cmp_a, w)]["blocked_ticks_total"]) for w in cwids],
                    mode="rel_reduction",
                    n_resamples=n_resamples,
                    seed=derive_seed(master_seed, "warehouse_boot", "pair_blk", cmp_a),
                ),
            }

    return {
        "comparator_arm": comparator_arm,
        "n_resamples": int(n_resamples),
        "used_high_tier_fallback": used_high_fallback,
        "h2_high_congestion": {
            "verdict": h2_verdict,
            "threshold_min": h2_min,
            **h2_boot,
        },
        "guardrail_low_med_throughput": {
            "verdict": lm_tp_verdict,
            "margin": ni_tp_margin,
            **lm_tp_boot,
        },
        "guardrail_p95_delivery": {
            "verdict": p95_verdict,
            "ratio_max": p95_ratio_max,
            **p95_boot,
        },
        "secondary_blocked_ticks": {
            "verdict": sec_blk_verdict,
            "threshold_min": blk_red_min,
            **sec_blk_boot,
        },
        "h3_rewired_contrast": {
            "verdict": h3_verdict,
            "threshold_min": h3_blk_min,
            "blocked_reduction": h3_blk_boot,
            "throughput_rel": h3_tp_boot,
        },
        "arms_summary": arms_summary,
        "pairwise_vs": pairwise_vs,
    }


def _compute_common_replay_detection_metrics(
    *,
    episode_rows: Sequence[Mapping[str, Any]],
    hold_worlds: Sequence[WarehouseScenario],
    wh_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute D3 Common Replay detection metrics per arm/policy against `configs/warehouse.toml` thresholds."""
    th_cfg = dict(wh_cfg.get("thresholds") or {})
    recall_min = float(th_cfg.get("detection_recall_min", 0.90))
    false_iv_max = float(th_cfg.get("detection_false_intervention_max", 0.05))
    total_robot_ticks = sum(int(sc.horizon_ticks) * len(sc.robots) for sc in hold_worlds)

    hold_eps = [r for r in episode_rows if str(r.get("split")) == "holdout"]
    by_arm: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in hold_eps:
        by_arm[str(r["arm"])].append(r)

    per_arm: dict[str, dict[str, Any]] = {}
    for arm_k in sorted(by_arm.keys()):
        rows = by_arm[arm_k]
        pol_name = str(rows[0]["policy"]) if rows else "NA"
        pos_rows = [r for r in rows if bool(r["stalled"])]
        neg_rows = [r for r in rows if not bool(r["stalled"])]
        tp = sum(1 for r in pos_rows if str(r["outcome"]) == "valid_detection")
        fn = len(pos_rows) - tp
        fp = sum(1 for r in neg_rows if bool(r["false_pause"]))
        tn = len(neg_rows) - fp
        prem = sum(1 for r in rows if bool(r["premature_pause"]))
        omis = sum(1 for r in rows if bool(r["omission"]))
        delays = [
            float(r["delay_steps"])
            for r in pos_rows
            if str(r["outcome"]) == "valid_detection" and r.get("delay_steps") is not None
        ]
        recall = float(tp / len(pos_rows)) if pos_rows else None
        false_iv_rate = float(fp / len(neg_rows)) if neg_rows else None
        fp_per_1k = (float(fp) / float(total_robot_ticks)) * 1000.0 if total_robot_ticks > 0 else None
        delay_p50 = float(np.percentile(delays, 50)) if delays else None
        delay_p95 = float(np.percentile(delays, 95)) if delays else None
        per_arm[arm_k] = {
            "arm": arm_k,
            "policy": pol_name,
            "n_episodes": len(rows),
            "pos_n": len(pos_rows),
            "neg_n": len(neg_rows),
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "recall": recall,
            "false_intervention_rate": false_iv_rate,
            "false_interventions_per_1000_robot_ticks": round(fp_per_1k, 4) if fp_per_1k is not None else None,
            "total_robot_ticks": int(total_robot_ticks),
            "premature_pauses": prem,
            "omissions": omis,
            "delay_p50": delay_p50,
            "delay_p95": delay_p95,
            "wasted_steps_mean": float(np.mean([float(r["wasted_steps"]) for r in rows])) if rows else None,
            "passes_d3_recall": (recall is not None and recall >= recall_min),
            "passes_d3_false_intervention": (false_iv_rate is not None and false_iv_rate <= false_iv_max),
        }

    return {
        "thresholds": {
            "detection_recall_min": recall_min,
            "detection_false_intervention_max": false_iv_max,
        },
        "total_robot_ticks": int(total_robot_ticks),
        "per_arm": per_arm,
    }


# =============================================================================
# Main Warehouse Eval Entrypoint (`mosca warehouse run`)
# =============================================================================


def run_warehouse_eval(
    *,
    profile: str,
    run_id: str,
    offline: bool = True,
    resume: bool = False,
    max_duration_s: float | None = None,
    repo_root: Path | None = None,
    runs_root: Path | None = None,
    policy_timeout_s: float | None = None,
) -> dict[str, Any]:
    """Run Phase D fleet evaluation (`P0`-`P5`), E08 benchmarks, and write `runs/<run_id>/warehouse/`."""
    del offline  # Local/offline deterministic simulation; never requires network
    configure_threads(1)
    t_start = time.monotonic()
    started_utc = utc_now_iso()

    root = (repo_root or find_repo_root()).resolve()
    base_runs = (runs_root or (root / "runs")).resolve()
    run_dir = base_runs / run_id
    wh_dir = run_dir / "warehouse"
    ckpt_dir = wh_dir / "checkpoints"
    replays_dir = wh_dir / "replays"
    wh_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    replays_dir.mkdir(parents=True, exist_ok=True)

    wh_cfg = load_warehouse_config(root / "configs" / "warehouse.toml" if (root / "configs" / "warehouse.toml").is_file() else None)
    gov_toml = _load_toml_safe(root / "configs" / "governor.toml")
    base_toml = _load_toml_safe(root / "configs" / "base.toml")
    master_seed = int((base_toml.get("general") or {}).get("master_seed", 20261203))
    prof_cfg = dict((wh_cfg.get("profiles") or {}).get(profile) or {})
    if not prof_cfg:
        raise ValueError(f"Unknown warehouse profile: {profile!r}")

    workers, ram_gb = resolve_worker_count(wh_cfg, profile)
    code_sha = get_code_fingerprint(root)
    code_tree_sha = compute_code_tree_sha(root)
    config_hash = compute_config_hash({"warehouse": wh_cfg, "governor": gov_toml}, profile=profile)
    dataset_lock_hash = compute_dataset_lock_hash(root)
    hw_status, hw_reason = probe_uno_q_device()

    # Load FlyWire `mb_governor_v1` graph (synthetic fallback only if missing)
    cache_ns = str((gov_toml.get("subgraph") or {}).get("cache_namespace", "mb_governor_v1"))
    bundle, used_fixture_fallback = _load_mb_bundle_for_warehouse(root, master_seed, cache_ns)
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

    # Build valid degree/direction/sign-preserving rewired controls (5 in smoke, 10 in standard/extended)
    n_rewire_seeds = int(prof_cfg.get("rewire_seeds", 5 if profile == "smoke" else 10))
    rewired_graphs: dict[str, CSRGraph] = {}
    rewired_checks: list[dict[str, Any]] = []
    for rs_idx in range(n_rewire_seeds):
        r_name = f"rewired_seed_{rs_idx}"
        r_csr: CSRGraph | None = None
        r_chk = None
        r_seed_used = 0
        attempts = 0
        for attempt in range(3):
            attempts = attempt + 1
            r_seed_used = derive_seed(master_seed, "warehouse_rewire", f"attempt_{attempt}", f"seed_{rs_idx}")
            cand_csr, cand_chk = build_rewired_mb_control(csr, seed=r_seed_used, control_name=r_name)
            r_csr, r_chk = cand_csr, cand_chk
            if cand_chk.valid:
                break
        assert r_csr is not None and r_chk is not None
        rewired_graphs[r_name] = r_csr
        rewired_checks.append(
            {
                "name": r_name,
                "seed": str(r_seed_used),
                "attempts": attempts,
                "swap_acceptance_pct": r_chk.swap_acceptance_pct,
                "edge_jaccard": r_chk.edge_jaccard,
                "edges_changed_frac": round(1.0 - float(r_chk.edge_jaccard), 6),
                "paths_to_output": r_chk.paths_to_output,
                "valid": bool(r_chk.valid),
            }
        )
    p4_all_valid = bool(rewired_checks) and all(bool(x["valid"]) for x in rewired_checks)

    # Generate scenarios
    all_scenarios = generate_profile_scenarios(profile, master_seed=master_seed, config=wh_cfg)
    cal_worlds = [s for s in all_scenarios if s.split == "calibration"]
    hold_worlds = [s for s in all_scenarios if s.split == "holdout"]
    if not cal_worlds:
        cal_worlds = _build_smoke_calibration_worlds(master_seed, wh_cfg) if profile == "smoke" else _build_extended_calibration_worlds(master_seed, wh_cfg)
    if not hold_worlds:
        hold_worlds = list(all_scenarios)

    # Write scenarios.jsonl (all calibration + holdout worlds)
    all_manifest_worlds = [*cal_worlds, *hold_worlds]
    write_jsonl(wh_dir / "scenarios.jsonl", [s.summary_dict() for s in all_manifest_worlds])
    scenario_manifest_hash = sha256_bytes(
        json.dumps([s.summary_dict() for s in all_manifest_worlds], sort_keys=True, separators=(",", ":")).encode("utf-8")
    )

    dist_cache = StaticDistanceCache()
    frozen_path = wh_dir / "frozen.json"
    reused_frozen: dict[str, Any] | None = None
    if resume and frozen_path.is_file():
        try:
            cand_frozen = read_json(frozen_path)
            if (
                cand_frozen.get("profile") == profile
                and int(cand_frozen.get("master_seed", -1)) == master_seed
                and cand_frozen.get("code_sha") == code_sha
                and cand_frozen.get("config_hash") == config_hash
                and cand_frozen.get("dataset_lock_hash") == dataset_lock_hash
                and cand_frozen.get("scenario_hash") == scenario_manifest_hash
                and cand_frozen.get("subgraph_hash") == bundle.bundle_hash()
            ):
                reused_frozen = cand_frozen
        except Exception:
            reused_frozen = None

    if reused_frozen is not None:
        frozen_payload = reused_frozen
        frozen_hash = sha256_file(frozen_path)
        selected_mb_name = str(frozen_payload["selected_mb_policy"])
        selected_mb_thresh = float(frozen_payload["selected_mb_threshold"])
        selected_zone_mode = bool(frozen_payload["selected_zone_mode"])
        selected_p2_name = str(frozen_payload["selected_p2_baseline"])
        selected_p2_thresh = float(frozen_payload["selected_p2_threshold"])
        comparator_arm = str(frozen_payload["comparator_arm"])
        frozen_p1_params = {str(k): int(v) for k, v in dict(frozen_payload["p1_params"]).items()}
        p4_thresholds = {str(k): float(v) for k, v in dict(frozen_payload["p4_thresholds"]).items()}
        p5_rand_thresh = float(frozen_payload["p5_random_sparse_threshold"])
    elif max_duration_s is not None and (time.monotonic() - t_start) > float(max_duration_s):
        partial_stage = {
            "stage": "warehouse",
            "run_id": run_id,
            "execution_status": "partial",
            "technical_verdict": "inconclusive",
            "started_utc": started_utc,
            "finished_utc": utc_now_iso(),
            "duration_s": round(time.monotonic() - t_start, 4),
            "inputs": {"profile": profile, "workers": workers, "ram_gb": ram_gb},
            "input_hashes": {"dataset_lock_hash": dataset_lock_hash, "scenario_hash": scenario_manifest_hash},
            "code_git_sha": code_sha,
            "config_hash": config_hash,
            "completed_units": 0,
            "resumed_skipped_units": 0,
            "total_units": 0,
            "pending_reasons": [f"max_duration_exceeded:{max_duration_s}s"],
            "failures_count": 0,
            "output_dir": str(wh_dir),
        }
        write_json(wh_dir / "stage.json", partial_stage)
        return partial_stage
    else:
        # =====================================================================
        # Calibration strictly on `calibration` split -> freeze BEFORE holdout
        # =====================================================================
        cal_p0_results: dict[str, Any] = {}
        cal_replay_eps: list[_CommonReplayEpisode] = []
        for sc in cal_worlds:
            p0_res, _row, _dt = _run_closed_loop_arm(
                sc,
                arm="P0",
                wh_cfg=wh_cfg,
                distance_cache=dist_cache,
                policy_name="p0_base_coordinator",
                provenance="synthetic_surrogate",
            )
            cal_p0_results[sc.world_id] = p0_res
            cal_replay_eps.extend(_extract_common_replay_episodes(sc, p0_res))

        # Calibrate P1 (`ConventionalFleetRecovery`) on calibration worlds
        p1_grid = (
            [{"p1_stall_ticks_threshold": 3, "p1_cycle_k": 4}, {"p1_stall_ticks_threshold": 4, "p1_cycle_k": 4}, {"p1_stall_ticks_threshold": 5, "p1_cycle_k": 4}]
            if profile == "smoke"
            else [
                {"p1_stall_ticks_threshold": 3, "p1_cycle_k": 4},
                {"p1_stall_ticks_threshold": 4, "p1_cycle_k": 4},
                {"p1_stall_ticks_threshold": 5, "p1_cycle_k": 4},
                {"p1_stall_ticks_threshold": 4, "p1_cycle_k": 3},
                {"p1_stall_ticks_threshold": 6, "p1_cycle_k": 4},
            ]
        )
        p1_cal_rows: list[dict[str, Any]] = []
        cal_probe_worlds = cal_worlds[: min(6, len(cal_worlds))]
        for p1_cand in p1_grid:
            tp_list: list[float] = []
            blk_list: list[float] = []
            for sc in cal_probe_worlds:
                _r, r_row, _dt = _run_closed_loop_arm(
                    sc,
                    arm="P1",
                    wh_cfg=wh_cfg,
                    distance_cache=dist_cache,
                    policy_name="p1_conventional_recovery",
                    p1_params=p1_cand,
                    provenance="synthetic_surrogate",
                )
                tp_list.append(float(r_row["throughput_per_hr"]))
                blk_list.append(float(r_row["blocked_ticks_total"]))
            p1_cal_rows.append(
                {
                    **p1_cand,
                    "p1_recovery_cooldown_ticks": int((wh_cfg.get("planner") or {}).get("p1_recovery_cooldown_ticks", 4)),
                    "throughput_per_hr": float(np.mean(tp_list)),
                    "blocked_ticks_total": float(np.mean(blk_list)),
                }
            )
        frozen_p1_params = calibrate_p1_params(p1_cal_rows)

        # Calibrate P2 (7 conventional event detectors) on calibration Common Replay + closed-loop
        p2_cal_summaries: dict[str, dict[str, Any]] = {}
        for bname in WAREHOUSE_P2_CANDIDATES:
            cal_res = calibrate_threshold_on_cal(
                lambda th, bn=bname: make_candidate_policy(
                    bn,
                    encoder=encoder,
                    threshold=th,
                    seed=master_seed,
                ),
                cal_replay_eps,
                target_fpr=target_fpr,
                grid_steps=81,
                adjudicate_temporal=True,
                minimize_wasted=True,
            )
            p2_cal_summaries[bname] = cal_res

        def _cal_wasted_val(summary: Mapping[str, Any]) -> float:
            raw = summary.get("cal_wasted_steps_mean_all")
            return 1e9 if raw is None else float(raw)

        p2_ranked_replay = sorted(
            WAREHOUSE_P2_CANDIDATES,
            key=lambda b: (
                1 if p2_cal_summaries[b]["feasible_target_fpr"] else 0,
                -_cal_wasted_val(p2_cal_summaries[b]),
                float(p2_cal_summaries[b]["cal_recall"]),
                float(p2_cal_summaries[b]["cal_balanced_accuracy"]),
            ),
            reverse=True,
        )
        p2_closed_cands = p2_ranked_replay if profile == "smoke" else p2_ranked_replay[:3]
        p2_closed_scores: dict[str, tuple[float, float]] = {}
        for bname in p2_closed_cands:
            b_th = float(p2_cal_summaries[bname]["threshold"])
            tp_l: list[float] = []
            blk_l: list[float] = []
            for sc in cal_probe_worlds:
                pol_b = make_candidate_policy(bname, encoder=encoder, threshold=b_th, seed=master_seed)
                _r, r_row, _dt = _run_closed_loop_arm(
                    sc,
                    arm="P2",
                    wh_cfg=wh_cfg,
                    distance_cache=dist_cache,
                    policy=pol_b,
                    policy_name=bname,
                    provenance="synthetic_surrogate",
                )
                tp_l.append(float(r_row["throughput_per_hr"]))
                blk_l.append(float(r_row["blocked_ticks_total"]))
            p2_closed_scores[bname] = (float(np.mean(tp_l)), -float(np.mean(blk_l)))
        selected_p2_name = max(p2_closed_cands, key=lambda b: p2_closed_scores[b])
        selected_p2_thresh = float(p2_cal_summaries[selected_p2_name]["threshold"])

        p1_cal_tp = max(r["throughput_per_hr"] for r in p1_cal_rows)
        p2_cal_tp = p2_closed_scores[selected_p2_name][0]
        comparator_arm = "P1" if p1_cal_tp >= p2_cal_tp else "P2"

        qual_frozen_path = run_dir / "governor_qualify" / "frozen.json"
        qual_frozen: dict[str, Any] | None = None
        if qual_frozen_path.is_file():
            try:
                qual_frozen = read_json(qual_frozen_path)
            except CorruptArtifactError:
                qual_frozen = None

        if qual_frozen is not None and isinstance(qual_frozen.get("selected_candidate"), dict):
            selected_mb_name = str(qual_frozen["selected_candidate"].get("policy", "mb_q10"))
            if selected_mb_name not in BOUNDED_CANDIDATE_POLICIES and selected_mb_name != "mb_q9":
                selected_mb_name = "mb_q10"
            if bool(qual_frozen.get("used_q9_fallback", False)):
                base_hp["q_shift"] = int(base_hp["q_fallback_shift"])
        else:
            mb_cands: dict[str, dict[str, Any]] = {}
            for cname in BOUNDED_CANDIDATE_POLICIES:
                mb_cands[cname] = calibrate_threshold_on_cal(
                    lambda th, cn=cname: make_candidate_policy(
                        cn,
                        csr=csr,
                        encoder=encoder,
                        threshold=th,
                        config=MBPolicyConfig(pause_threshold=th, **base_hp),
                        quantized=True,
                        seed=master_seed,
                    ),
                    cal_replay_eps,
                    target_fpr=target_fpr,
                    grid_steps=81,
                    adjudicate_temporal=True,
                    minimize_wasted=True,
                )
            selected_mb_name = max(
                BOUNDED_CANDIDATE_POLICIES,
                key=lambda cn: (
                    1 if mb_cands[cn]["feasible_target_fpr"] else 0,
                    -(1e9 if mb_cands[cn].get("cal_wasted_steps_mean_all") is None else float(mb_cands[cn]["cal_wasted_steps_mean_all"])),
                    float(mb_cands[cn]["cal_recall"]),
                    float(mb_cands[cn]["cal_balanced_accuracy"]),
                ),
            )

        p3_cal_summary = calibrate_threshold_on_cal(
            lambda th: make_candidate_policy(
                selected_mb_name,
                csr=csr,
                encoder=encoder,
                threshold=th,
                config=MBPolicyConfig(pause_threshold=th, **base_hp),
                quantized=True,
                seed=master_seed,
                bucket_thresholds={b: th for b in LOAD_BUCKETS},
            ),
            cal_replay_eps,
            target_fpr=target_fpr,
            grid_steps=81,
            adjudicate_temporal=True,
            minimize_wasted=True,
        )
        selected_mb_thresh = float(p3_cal_summary["threshold"])
        if qual_frozen is not None and qual_frozen.get("selected_candidate", {}).get("threshold") is not None:
            sat_probe = make_candidate_policy(
                selected_mb_name,
                csr=csr,
                encoder=encoder,
                threshold=selected_mb_thresh,
                config=MBPolicyConfig(pause_threshold=selected_mb_thresh, **base_hp),
                quantized=True,
                seed=master_seed,
            )
            for ep in cal_replay_eps[: min(12, len(cal_replay_eps))]:
                for ev in ep.events:
                    sat_probe.step_with_score(ev)
            if getattr(sat_probe, "saturation_count", 0) > 0:
                base_hp["q_shift"] = int(base_hp["q_fallback_shift"])

        robot_lvl_tp: list[float] = []
        robot_lvl_blk: list[float] = []
        robot_lvl_auth: int = 0
        zone_lvl_tp: list[float] = []
        zone_lvl_blk: list[float] = []
        zone_lvl_auth: int = 0
        for sc in cal_probe_worlds:
            pol_r = make_candidate_policy(
                selected_mb_name,
                csr=csr,
                encoder=encoder,
                threshold=selected_mb_thresh,
                config=MBPolicyConfig(pause_threshold=selected_mb_thresh, **base_hp),
                quantized=True,
                seed=master_seed,
                bucket_thresholds={b: selected_mb_thresh for b in LOAD_BUCKETS},
            )
            _rr, row_r, _ = _run_closed_loop_arm(
                sc,
                arm="P3",
                wh_cfg=wh_cfg,
                distance_cache=dist_cache,
                policy=pol_r,
                policy_name=selected_mb_name,
                zone_mode=False,
                provenance=provenance_tag,
            )
            robot_lvl_tp.append(float(row_r["throughput_per_hr"]))
            robot_lvl_blk.append(float(row_r["blocked_ticks_total"]))
            robot_lvl_auth += int(row_r["interventions_authorized"])

            pol_z = make_candidate_policy(
                selected_mb_name,
                csr=csr,
                encoder=encoder,
                threshold=selected_mb_thresh,
                config=MBPolicyConfig(pause_threshold=selected_mb_thresh, **base_hp),
                quantized=True,
                seed=master_seed,
                bucket_thresholds={b: selected_mb_thresh for b in LOAD_BUCKETS},
            )
            _rz, row_z, _ = _run_closed_loop_arm(
                sc,
                arm="P3_zone",
                wh_cfg=wh_cfg,
                distance_cache=dist_cache,
                policy=pol_z,
                policy_name=f"{selected_mb_name}_zone",
                zone_mode=True,
                provenance=provenance_tag,
            )
            zone_lvl_tp.append(float(row_z["throughput_per_hr"]))
            zone_lvl_blk.append(float(row_z["blocked_ticks_total"]))
            zone_lvl_auth += int(row_z["interventions_authorized"])

        robot_score = (float(np.mean(robot_lvl_tp)), -float(np.mean(robot_lvl_blk)))
        zone_score = (float(np.mean(zone_lvl_tp)), -float(np.mean(zone_lvl_blk)))
        # Select zone_mode only when zone detector is genuinely active and strictly improves throughput
        selected_zone_mode = bool(zone_lvl_auth > 0 and zone_score[0] > robot_score[0] + 1e-9)

        p4_thresholds = {}
        for r_name, r_csr in rewired_graphs.items():
            r_cal = calibrate_threshold_on_cal(
                lambda th, rc=r_csr: make_candidate_policy(
                    selected_mb_name,
                    csr=rc,
                    encoder=encoder,
                    threshold=th,
                    config=MBPolicyConfig(pause_threshold=th, **base_hp),
                    quantized=True,
                    seed=master_seed,
                    bucket_thresholds={b: th for b in LOAD_BUCKETS},
                ),
                cal_replay_eps,
                target_fpr=target_fpr,
                grid_steps=81,
                adjudicate_temporal=True,
                minimize_wasted=True,
            )
            p4_thresholds[r_name] = float(r_cal["threshold"])

        p5_rand_cal = calibrate_threshold_on_cal(
            lambda th: make_candidate_policy(
                "random_sparse",
                csr=csr,
                encoder=encoder,
                threshold=th,
                config=MBPolicyConfig(pause_threshold=th, **base_hp),
                quantized=True,
                seed=master_seed,
            ),
            cal_replay_eps,
            target_fpr=target_fpr,
            grid_steps=81,
            adjudicate_temporal=True,
            minimize_wasted=True,
        )
        p5_rand_thresh = float(p5_rand_cal["threshold"])

        frozen_payload = {
            "schema_version": "warehouse_frozen_v1",
            "created_utc": utc_now_iso(),
            "profile": profile,
            "master_seed": master_seed,
            "code_sha": code_sha,
            "config_hash": config_hash,
            "dataset_lock_hash": dataset_lock_hash,
            "scenario_hash": scenario_manifest_hash,
            "subgraph_hash": bundle.bundle_hash(),
            "provenance": provenance_tag,
            "selected_mb_policy": selected_mb_name,
            "selected_mb_threshold": selected_mb_thresh,
            "selected_zone_mode": selected_zone_mode,
            "robot_vs_zone_calibration": {
                "robot_level_throughput_mean": robot_score[0],
                "robot_level_blocked_mean": -robot_score[1],
                "robot_level_interventions_authorized": robot_lvl_auth,
                "zone_level_throughput_mean": zone_score[0],
                "zone_level_blocked_mean": -zone_score[1],
                "zone_level_interventions_authorized": zone_lvl_auth,
                "selected_mode": "zone" if selected_zone_mode else "robot",
            },
            "selected_p2_baseline": selected_p2_name,
            "selected_p2_threshold": selected_p2_thresh,
            "p2_calibration_summaries": p2_cal_summaries,
            "comparator_arm": comparator_arm,
            "p1_params": frozen_p1_params,
            "p4_thresholds": p4_thresholds,
            "p5_random_sparse_threshold": p5_rand_thresh,
            "oracle_version": ORACLE_VERSION,
            "oracle_k": int((wh_cfg.get("oracle") or {}).get("cycle_k", 4)),
            "thresholds": dict(wh_cfg.get("thresholds") or {}),
            "budget": dict(wh_cfg.get("intervention") or {}),
            "governor_qualify_frozen_used": qual_frozen is not None,
        }
        write_json(frozen_path, frozen_payload)
        frozen_hash = sha256_file(frozen_path)

    # =========================================================================
    # Evaluate Holdout Worlds across P0-P5 with Checkpoints, `--resume` & Signals
    # =========================================================================
    arm_specs: list[tuple[str, str, str, Callable[[], Any] | None]] = [
        ("P1", "p1_conventional_recovery", "synthetic_surrogate", None),
        (
            "P2",
            selected_p2_name,
            "synthetic_surrogate",
            lambda: make_candidate_policy(
                selected_p2_name,
                encoder=encoder,
                threshold=selected_p2_thresh,
                seed=master_seed,
            ),
        ),
        (
            "P3",
            selected_mb_name,
            provenance_tag,
            lambda: make_candidate_policy(
                selected_mb_name,
                csr=csr,
                encoder=encoder,
                threshold=selected_mb_thresh,
                config=MBPolicyConfig(pause_threshold=selected_mb_thresh, **base_hp),
                quantized=True,
                seed=master_seed,
                bucket_thresholds={b: selected_mb_thresh for b in LOAD_BUCKETS},
            ),
        ),
    ]
    for r_name in sorted(rewired_graphs.keys()):
        r_csr = rewired_graphs[r_name]
        r_th = p4_thresholds[r_name]
        arm_specs.append(
            (
                f"P4:{r_name}",
                f"{selected_mb_name}_{r_name}",
                "synthetic_surrogate",
                lambda rc=r_csr, rt=r_th: make_candidate_policy(
                    selected_mb_name,
                    csr=rc,
                    encoder=encoder,
                    threshold=rt,
                    config=MBPolicyConfig(pause_threshold=rt, **base_hp),
                    quantized=True,
                    seed=master_seed,
                    bucket_thresholds={b: rt for b in LOAD_BUCKETS},
                ),
            )
        )
    arm_specs.append(
        (
            "P5:random_sparse",
            "random_sparse",
            "synthetic_surrogate",
            lambda: make_candidate_policy(
                "random_sparse",
                csr=csr,
                encoder=encoder,
                threshold=p5_rand_thresh,
                config=MBPolicyConfig(pause_threshold=p5_rand_thresh, **base_hp),
                quantized=True,
                seed=master_seed,
            ),
        )
    )
    for abl_name in ("abl_no_apl", "abl_no_habituation", "abl_no_progress"):
        arm_specs.append(
            (
                f"P5:{abl_name}",
                abl_name,
                provenance_tag,
                lambda an=abl_name: make_candidate_policy(
                    an,
                    csr=csr,
                    encoder=encoder,
                    threshold=selected_mb_thresh,
                    config=MBPolicyConfig(pause_threshold=selected_mb_thresh, **base_hp),
                    quantized=True,
                    seed=master_seed,
                ),
            )
        )

    per_world_rows: list[dict[str, Any]] = []
    episode_rows: list[dict[str, Any]] = []
    intervention_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    completed_units = 0
    resumed_skipped_units = 0
    total_units = len(hold_worlds) * (1 + len(arm_specs))
    interrupted_reason: str | None = None

    with SignalInterruptFlag() as sig_flag:
        for sc in hold_worlds:
            if sig_flag.interrupted:
                interrupted_reason = f"signal:{sig_flag.signal_name}"
                break
            if max_duration_s is not None and (time.monotonic() - t_start) > float(max_duration_s):
                interrupted_reason = f"max_duration_exceeded:{max_duration_s}s"
                break

            # P0 unit (base coordinator + frozen causal stream)
            p0_ckpt_path = ckpt_dir / f"{sc.world_id}__P0.json"
            p0_input_hashes = {"frozen_hash": frozen_hash}
            p0_ok = False
            p0_res = None
            p0_stream_hash = ""
            p0_replay_eps: list[_CommonReplayEpisode] = []

            if resume:
                ok, _reason, ck_data = validate_unit_checkpoint(
                    p0_ckpt_path,
                    expected_code_sha=code_sha,
                    expected_config_hash=config_hash,
                    expected_dataset_lock_hash=dataset_lock_hash,
                    expected_scenario_hash=sc.scenario_hash,
                    expected_input_hashes=p0_input_hashes,
                )
                if ok and ck_data is not None and isinstance(ck_data.get("observations_stream"), list):
                    p0_ok = True
                    resumed_skipped_units += 1
                    completed_units += 1
                    per_world_rows.append(ck_data["per_world_row"])
                    p0_stream_hash = str(ck_data["p0_stream_hash"])
                    p0_res = type(
                        "_P0Cached",
                        (),
                        {
                            "observations_stream": ck_data["observations_stream"],
                            "observations_stream_hash": p0_stream_hash,
                            "oracle_incidents": ck_data["oracle_incidents"],
                        },
                    )()

            if not p0_ok:
                p0_res, p0_row, _dt0 = _run_closed_loop_arm(
                    sc,
                    arm="P0",
                    wh_cfg=wh_cfg,
                    distance_cache=dist_cache,
                    policy_name="p0_base_coordinator",
                    provenance="synthetic_surrogate",
                )
                p0_stream_hash = str(p0_res.observations_stream_hash)
                per_world_rows.append(p0_row)
                completed_units += 1
                write_json(
                    p0_ckpt_path,
                    {
                        "unit_id": f"{sc.world_id}__P0",
                        "world_id": sc.world_id,
                        "arm": "P0",
                        "policy": "p0_base_coordinator",
                        "code_sha": code_sha,
                        "config_hash": config_hash,
                        "dataset_lock_hash": dataset_lock_hash,
                        "scenario_hash": sc.scenario_hash,
                        "input_hashes": p0_input_hashes,
                        "completed_events_ok": True,
                        "p0_stream_hash": p0_stream_hash,
                        "per_world_row": p0_row,
                        "observations_stream": p0_res.observations_stream,
                        "oracle_incidents": p0_res.oracle_incidents,
                    },
                )

            p0_replay_eps = _extract_common_replay_episodes(sc, p0_res)

            for arm_key, pol_name, pol_prov, pol_factory in arm_specs:
                if sig_flag.interrupted:
                    interrupted_reason = f"signal:{sig_flag.signal_name}"
                    break
                if max_duration_s is not None and (time.monotonic() - t_start) > float(max_duration_s):
                    interrupted_reason = f"max_duration_exceeded:{max_duration_s}s"
                    break

                safe_arm = arm_key.replace(":", "_")
                ckpt_path = ckpt_dir / f"{sc.world_id}__{safe_arm}.json"
                unit_input_hashes = {
                    "frozen_hash": frozen_hash,
                    "p0_stream_hash": p0_stream_hash,
                }
                if resume:
                    ok, _reason, ck_data = validate_unit_checkpoint(
                        ckpt_path,
                        expected_code_sha=code_sha,
                        expected_config_hash=config_hash,
                        expected_dataset_lock_hash=dataset_lock_hash,
                        expected_scenario_hash=sc.scenario_hash,
                        expected_input_hashes=unit_input_hashes,
                    )
                    if ok and ck_data is not None:
                        resumed_skipped_units += 1
                        completed_units += 1
                        per_world_rows.append(ck_data["per_world_row"])
                        episode_rows.extend(ck_data.get("replay_episodes") or [])
                        intervention_rows.extend(ck_data.get("interventions") or [])
                        continue

                t_unit0 = time.monotonic()
                try:
                    # 1. Verify frozen P0 causal stream SHA-256 before Common Replay
                    recomputed_stream_hash = sha256_bytes(
                        json.dumps(p0_res.observations_stream, sort_keys=True, separators=(",", ":")).encode("utf-8")
                    )
                    if recomputed_stream_hash != p0_stream_hash:
                        raise RuntimeError(f"Common replay stream hash mismatch for {sc.world_id}")

                    if arm_key == "P1":
                        rep_rows = _evaluate_p1_on_common_replay(
                            scenario=sc,
                            p0_res=p0_res,
                            episodes=p0_replay_eps,
                            p1_params=frozen_p1_params,
                            source_stage="warehouse",
                            provenance=pol_prov,
                        )
                    else:
                        assert pol_factory is not None
                        rep_rows, _rep_sum = _evaluate_policy_on_common_replay(
                            policy_factory=pol_factory,
                            episodes=p0_replay_eps,
                            source_stage="warehouse",
                            arm=arm_key,
                            policy_name=pol_name,
                            provenance=pol_prov,
                        )

                    if policy_timeout_s is not None and (time.monotonic() - t_unit0) > float(policy_timeout_s):
                        raise TimeoutError(
                            f"Policy {pol_name} ({arm_key}) exceeded policy_timeout_s={policy_timeout_s}"
                        )

                    # 2. Closed-Loop evaluation (shared input representation across P3/P4/P5)
                    pol_cl = pol_factory() if pol_factory is not None else None
                    z_mode = bool(selected_zone_mode and (arm_key == "P3" or arm_key.startswith("P4:") or arm_key.startswith("P5:")))
                    sim_res, pw_row, _dt = _run_closed_loop_arm(
                        sc,
                        arm=arm_key,
                        wh_cfg=wh_cfg,
                        distance_cache=dist_cache,
                        policy=pol_cl,
                        policy_name=pol_name,
                        zone_mode=z_mode,
                        p1_params=frozen_p1_params if arm_key == "P1" else None,
                        provenance=pol_prov,
                    )

                    if policy_timeout_s is not None and (time.monotonic() - t_unit0) > float(policy_timeout_s):
                        raise TimeoutError(
                            f"Policy {pol_name} ({arm_key}) exceeded policy_timeout_s={policy_timeout_s}"
                        )

                    iv_logs = list(sim_res.intervention_logs)
                    per_world_rows.append(pw_row)
                    episode_rows.extend(rep_rows)
                    intervention_rows.extend(iv_logs)
                    completed_units += 1

                    write_json(
                        ckpt_path,
                        {
                            "unit_id": f"{sc.world_id}__{safe_arm}",
                            "world_id": sc.world_id,
                            "arm": arm_key,
                            "policy": pol_name,
                            "code_sha": code_sha,
                            "config_hash": config_hash,
                            "dataset_lock_hash": dataset_lock_hash,
                            "scenario_hash": sc.scenario_hash,
                            "input_hashes": unit_input_hashes,
                            "completed_events_ok": True,
                            "p0_stream_hash": p0_stream_hash,
                            "per_world_row": pw_row,
                            "replay_episodes": rep_rows,
                            "interventions": iv_logs,
                        },
                    )
                except TimeoutError as exc:
                    failures.append(
                        {
                            "error_type": "policy_timeout",
                            "message": str(exc),
                            "world_id": sc.world_id,
                            "arm": arm_key,
                            "policy": pol_name,
                            "seed": str(sc.seed),
                            "scenario_hash": sc.scenario_hash,
                            "config_hash": config_hash,
                            "timeout_s": policy_timeout_s,
                            "recorded_utc": utc_now_iso(),
                        }
                    )
                    episode_rows.append(
                        {
                            "case_id": f"{sc.world_id}:timeout:{arm_key}",
                            "source_stage": "warehouse",
                            "split": sc.split,
                            "world_or_group_id": sc.world_id,
                            "family": sc.family,
                            "arm": arm_key,
                            "policy": pol_name,
                            "provenance": pol_prov,
                            "stalled": True,
                            "outcome": "inconclusive",
                            "onset_seq": None,
                            "pause_seq": None,
                            "horizon_seq": None,
                            "wasted_steps": 0.0,
                            "delay_steps": None,
                            "premature_pause": False,
                            "omission": False,
                            "false_pause": False,
                            "inconclusive": True,
                        }
                    )

            if interrupted_reason is not None:
                break

    if failures:
        write_jsonl(wh_dir / "failures.jsonl", failures)

    if interrupted_reason is not None:
        partial_stage = {
            "stage": "warehouse",
            "run_id": run_id,
            "execution_status": "partial",
            "technical_verdict": "inconclusive",
            "started_utc": started_utc,
            "finished_utc": utc_now_iso(),
            "duration_s": round(time.monotonic() - t_start, 4),
            "inputs": {"profile": profile, "workers": workers, "ram_gb": ram_gb},
            "input_hashes": {
                "dataset_lock_hash": dataset_lock_hash,
                "frozen_hash": frozen_hash,
            },
            "code_git_sha": code_sha,
            "config_hash": config_hash,
            "completed_units": completed_units,
            "resumed_skipped_units": resumed_skipped_units,
            "total_units": total_units,
            "pending_reasons": [interrupted_reason],
            "failures_count": len(failures),
            "output_dir": str(wh_dir),
        }
        write_json(wh_dir / "stage.json", partial_stage)
        return partial_stage

    # Write staged results atomically
    write_csv_atomic(wh_dir / "per_world.csv", PER_WORLD_CSV_FIELDS, per_world_rows)
    write_episodes_parquet(wh_dir / "episodes.parquet", episode_rows)
    write_jsonl(wh_dir / "interventions.jsonl", intervention_rows)

    # =========================================================================
    # Compute Stratified Bootstrap Contrasts & Controls (`controls.json`)
    # =========================================================================
    n_resamples = int(prof_cfg.get("bootstrap_resamples", 2000))
    if n_resamples < 2000 and profile != "smoke":
        n_resamples = 2000
    # Use 2000 resamples consistently for world-level bootstrap (takes <2ms in NumPy)
    n_resamples = max(2000, n_resamples)
    contrasts = _compute_warehouse_contrasts(
        per_world_rows=per_world_rows,
        comparator_arm=comparator_arm,
        rewired_names=sorted(rewired_graphs.keys()),
        wh_cfg=wh_cfg,
        master_seed=master_seed,
        n_resamples=n_resamples,
    )

    p5_summary: dict[str, Any] = {}
    for p5_arm in ("P5:random_sparse", "P5:abl_no_apl", "P5:abl_no_habituation", "P5:abl_no_progress"):
        if p5_arm in contrasts["arms_summary"]:
            p5_summary[p5_arm.split(":", 1)[1]] = contrasts["arms_summary"][p5_arm]

    common_replay_detection = _compute_common_replay_detection_metrics(
        episode_rows=episode_rows,
        hold_worlds=hold_worlds,
        wh_cfg=wh_cfg,
    )

    controls_payload = {
        "schema_version": "warehouse_controls_v1",
        "comparator_arm": comparator_arm,
        "p4_rewired_seeds": rewired_checks,
        "p4_all_valid": p4_all_valid,
        "p5_random_sparse": p5_summary.get("random_sparse"),
        "p5_ablations": {
            k: p5_summary[k]
            for k in ("abl_no_apl", "abl_no_habituation", "abl_no_progress")
            if k in p5_summary
        },
        "contrasts": contrasts,
        "common_replay_detection": common_replay_detection,
    }
    write_json(wh_dir / "controls.json", controls_payload)

    # =========================================================================
    # Generate 3 Self-Contained Decoupled Replays (`replays/`)
    # =========================================================================
    p3_factory_for_replay = lambda: make_candidate_policy(
        selected_mb_name,
        csr=csr,
        encoder=encoder,
        threshold=selected_mb_thresh,
        config=MBPolicyConfig(pause_threshold=selected_mb_thresh, **base_hp),
        quantized=True,
        seed=master_seed,
        bucket_thresholds={b: selected_mb_thresh for b in LOAD_BUCKETS},
    )
    comp_pol_name = "p1_conventional_recovery" if comparator_arm == "P1" else selected_p2_name
    comp_factory_for_replay = (
        None
        if comparator_arm == "P1"
        else (
            lambda: make_candidate_policy(
                selected_p2_name,
                encoder=encoder,
                threshold=selected_p2_thresh,
                seed=master_seed,
            )
        )
    )

    # 1. solved_deadlock.jsonl: prefer holdout worlds with P3 intervention + recovery (`recovered`), else fallback
    by_wid_p3 = {str(r["world_id"]): r for r in per_world_rows if r["arm"] == "P3"}
    by_wid_cmp = {str(r["world_id"]): r for r in per_world_rows if r["arm"] == comparator_arm}
    sc_by_id = {s.world_id: s for s in hold_worlds}
    recovered_worlds_p3 = {
        str(iv["world_id"])
        for iv in intervention_rows
        if str(iv.get("arm")) == "P3" and str(iv.get("state")) == "recovered"
    }

    solved_tier1 = [
        wid
        for wid, r3 in by_wid_p3.items()
        if int(r3["interventions_authorized"]) > 0
        and wid in recovered_worlds_p3
        and int(r3["orders_completed"]) >= int((by_wid_cmp.get(wid) or {}).get("orders_completed", 0))
    ]
    solved_tier2 = [
        wid
        for wid, r3 in by_wid_p3.items()
        if int(r3["interventions_authorized"]) > 0 and wid in recovered_worlds_p3
    ]
    solved_tier3 = [
        wid
        for wid, r3 in by_wid_p3.items()
        if int(r3["interventions_authorized"]) > 0
    ]
    solved_candidates = solved_tier1 or solved_tier2 or solved_tier3
    if solved_candidates:
        solved_wid = max(
            solved_candidates,
            key=lambda w: (
                int(by_wid_p3[w]["orders_completed"]) - int((by_wid_cmp.get(w) or by_wid_p3[w])["orders_completed"]),
                int((by_wid_cmp.get(w) or by_wid_p3[w])["blocked_ticks_total"]) - int(by_wid_p3[w]["blocked_ticks_total"]),
                int(by_wid_p3[w]["interventions_authorized"]),
                w,
            ),
        )
        solved_sc = sc_by_id[solved_wid]
    else:
        # Deterministic congested bottleneck fallback that exercises P3 intervention & recovery
        solved_sc = generate_warehouse_scenario(
            world_id="replay_solved_deadlock",
            split="replay",
            family="burst_bottleneck",
            topology="burst_depot",
            load_tier="high",
            grid_size=16,
            n_robots=10,
            horizon_ticks=120,
            warmup_ticks=10,
            master_seed=master_seed,
        )

    # 2. legitimate_wait.jsonl: productive_queue world (or analytical productive_queue) with 0 false interventions
    prod_candidates = [
        wid
        for wid, r3 in by_wid_p3.items()
        if sc_by_id[wid].family in ("productive_queue", "low_load")
        and int(r3["interventions_authorized"]) == 0
    ]
    if prod_candidates:
        legit_sc = sc_by_id[sorted(prod_candidates)[0]]
    else:
        legit_sc = _analytical_scenario(
            "productive_queue",
            world_id="replay_legitimate_wait",
            family="productive_queue",
            horizon_ticks=40,
            warmup_ticks=2,
            seed=master_seed,
        )

    # 3. failure_case.jsonl: holdout world where comparator beat P3 or P3 had highest uncompleted/blocked delta, else blocked_recovery / no_route
    fail_candidates = sorted(
        by_wid_p3.keys(),
        key=lambda w: (
            float(by_wid_p3[w]["throughput_per_hr"]) - float((by_wid_cmp.get(w) or by_wid_p3[w])["throughput_per_hr"]),
            float((by_wid_cmp.get(w) or by_wid_p3[w])["blocked_ticks_total"]) - float(by_wid_p3[w]["blocked_ticks_total"]),
            -int(by_wid_p3[w]["orders_pending"]),
            w,
        ),
    )
    if fail_candidates and (
        float(by_wid_p3[fail_candidates[0]]["throughput_per_hr"])
        < float((by_wid_cmp.get(fail_candidates[0]) or by_wid_p3[fail_candidates[0]])["throughput_per_hr"])
        or int(by_wid_p3[fail_candidates[0]]["orders_pending"]) > 0
        or int(by_wid_p3[fail_candidates[0]]["unrecovered_replans"]) > 0
    ):
        fail_sc = sc_by_id[fail_candidates[0]]
    else:
        fail_sc = _analytical_scenario(
            "no_route",
            world_id="replay_failure_case",
            family="blocked_cell_or_robot",
            horizon_ticks=30,
            warmup_ticks=2,
            seed=master_seed,
        )

    replays_exist = all(
        (replays_dir / fn).is_file()
        for fn in ("solved_deadlock.jsonl", "legitimate_wait.jsonl", "failure_case.jsonl")
    )
    if not (resume and reused_frozen is not None and replays_exist and resumed_skipped_units == total_units):
        for fname, r_kind, r_sc in (
            ("solved_deadlock.jsonl", "solved_deadlock", solved_sc),
            ("legitimate_wait.jsonl", "legitimate_wait", legit_sc),
            ("failure_case.jsonl", "failure_case", fail_sc),
        ):
            frames = _build_decoupled_replay_frames(
                replay_kind=r_kind,
                scenario=r_sc,
                p3_factory=p3_factory_for_replay,
                p3_policy_name=selected_mb_name,
                comp_arm=comparator_arm,
                comp_factory=comp_factory_for_replay,
                comp_policy_name=comp_pol_name,
                zone_mode=selected_zone_mode,
                p1_params=frozen_p1_params,
                wh_cfg=wh_cfg,
                distance_cache=dist_cache,
                graph_hash=bundle.bundle_hash(),
                provenance=provenance_tag,
                decision_source="Mac",
            )
            write_jsonl(replays_dir / fname, frames)

    # =========================================================================
    # E08 Latency Benchmarks (`benchmarks.json`)
    # =========================================================================
    th_cfg = dict(wh_cfg.get("thresholds") or {})
    bench_cfg = base_toml.get("benchmark") or {}
    bench_path = wh_dir / "benchmarks.json"
    bench_res: dict[str, Any] | None = None
    if resume and reused_frozen is not None and bench_path.is_file():
        try:
            prev_bench = read_json(bench_path)
            if (
                prev_bench.get("schema_version") == "warehouse_benchmarks_v1"
                and prev_bench.get("code_sha") == code_sha
                and prev_bench.get("frozen_hash") == frozen_hash
            ):
                bench_res = prev_bench
        except Exception:
            bench_res = None

    if bench_res is None:
        ops_per_round = (
            int(bench_cfg.get("min_ops_smoke", 30))
            if profile == "smoke"
            else max(200, int(bench_cfg.get("min_ops_standard", 200)))
        )
        bench_res = run_warehouse_benchmarks(
            csr,
            config=MBPolicyConfig(pause_threshold=selected_mb_thresh, **base_hp),
            session_loads=(1, 8, 32),
            warmup_ops=int(bench_cfg.get("warmup_ops", 20)),
            rounds=max(3, int(bench_cfg.get("rounds", 3))),
            ops_per_round=ops_per_round,
            repo_root=root,
            target_p95_ms=float(th_cfg.get("latency_p95_max_ms", 5.0)),
        )
        bench_res["code_sha"] = code_sha
        bench_res["frozen_hash"] = frozen_hash
        write_json(bench_path, bench_res)

    # Determine stage technical verdict
    h2_v = contrasts["h2_high_congestion"]["verdict"]
    h3_v = contrasts["h3_rewired_contrast"]["verdict"]
    g_tp_v = contrasts["guardrail_low_med_throughput"]["verdict"]
    g_p95_v = contrasts["guardrail_p95_delivery"]["verdict"]
    if failures or not p4_all_valid:
        tech_verdict = "inconclusive"
    elif g_tp_v == "fails" or g_p95_v == "fails":
        tech_verdict = "fails"
    elif h2_v == "passes" and g_tp_v == "passes" and g_p95_v == "passes":
        tech_verdict = "passes"
    elif h2_v == "inconclusive" or g_tp_v == "inconclusive" or g_p95_v == "inconclusive":
        tech_verdict = "inconclusive"
    else:
        tech_verdict = "fails"

    exec_status = "partial" if (used_fixture_fallback or failures) else "complete"
    pending_reasons: list[str] = []
    if hw_status == "untested":
        pending_reasons.append(hw_reason)
    if used_fixture_fallback:
        pending_reasons.append("flywire_absent_used_mb_fixture")
    if failures:
        pending_reasons.append(f"policy_timeouts:{len(failures)}")

    stage_payload = {
        "stage": "warehouse",
        "run_id": run_id,
        "execution_status": exec_status,
        "technical_verdict": tech_verdict,
        "started_utc": started_utc,
        "finished_utc": utc_now_iso(),
        "duration_s": round(time.monotonic() - t_start, 4),
        "inputs": {
            "profile": profile,
            "provenance": provenance_tag,
            "cal_worlds": len(cal_worlds),
            "holdout_worlds": len(hold_worlds),
            "rewire_seeds": n_rewire_seeds,
            "workers": workers,
            "ram_gb": round(ram_gb, 2) if ram_gb is not None else None,
        },
        "input_hashes": {
            "dataset_lock_hash": dataset_lock_hash,
            "subgraph_bundle_hash": bundle.bundle_hash(),
            "frozen_hash": frozen_hash,
            "scenario_hash": scenario_manifest_hash,
        },
        "code_git_sha": code_sha,
        "code_tree_sha256": code_tree_sha,
        "config_hash": config_hash,
        "seeds": {"master_seed": master_seed, "rewire_seeds": n_rewire_seeds},
        "hardware": hw_status,
        "hardware_reason": hw_reason,
        "completed_units": completed_units,
        "resumed_skipped_units": resumed_skipped_units,
        "total_units": total_units,
        "failures_count": len(failures),
        "metrics_summary": {
            "comparator_arm": comparator_arm,
            "selected_mb_policy": selected_mb_name,
            "selected_p2_baseline": selected_p2_name,
            "selected_zone_mode": selected_zone_mode,
            "h2_verdict": h2_v,
            "h2_estimate": contrasts["h2_high_congestion"]["estimate"],
            "h2_ci_low": contrasts["h2_high_congestion"]["ci_low"],
            "h2_ci_high": contrasts["h2_high_congestion"]["ci_high"],
            "guardrail_tp_verdict": g_tp_v,
            "guardrail_p95_verdict": g_p95_v,
            "secondary_blocked_verdict": contrasts["secondary_blocked_ticks"]["verdict"],
            "secondary_blocked_reduction": contrasts["secondary_blocked_ticks"]["estimate"],
            "h3_verdict": h3_v,
            "h3_blocked_reduction": contrasts["h3_rewired_contrast"]["blocked_reduction"]["estimate"],
            "h3_ci_low": contrasts["h3_rewired_contrast"]["blocked_reduction"]["ci_low"],
            "h3_ci_high": contrasts["h3_rewired_contrast"]["blocked_reduction"]["ci_high"],
            "p4_all_valid": p4_all_valid,
            "p95_at_32_sessions_ms": bench_res["p95_at_32_sessions_ms"],
            "within_target_p95": bench_res["within_target_p95"],
            "peak_rss_mib": bench_res["peak_rss_mib"],
        },
        "pending_reasons": pending_reasons,
        "output_dir": str(wh_dir),
    }
    write_json(wh_dir / "stage.json", stage_payload)
    return stage_payload


# =============================================================================
# R5 Aggregation & Decision Report (`mosca warehouse report`)
# =============================================================================


def _evaluate_extended_trigger(wh_controls: Mapping[str, Any] | None, software_verdict: str, profile: str) -> dict[str, Any]:
    """Evaluate exact SPEC §3.4.2 programmatic `extended` trigger rule."""
    if profile == "extended":
        return {"triggered": False, "status": "extended_already_executed", "reasons": ["current_profile_is_extended"]}
    if not wh_controls or not isinstance(wh_controls.get("contrasts"), dict):
        return {"triggered": False, "status": "NA", "reasons": ["warehouse_contrasts_missing"]}

    c = wh_controls["contrasts"]
    h2 = c.get("h2_high_congestion") or {}
    sec = c.get("secondary_blocked_ticks") or {}
    h2_est = h2.get("estimate")
    h2_ci_low = h2.get("ci_low")
    sec_est = sec.get("estimate")
    sec_ci_low = sec.get("ci_low")

    reasons: list[str] = []
    # Rule 1: H2 point > 0.0 AND 95% CI crosses 0.0 (ci_low <= 0.0)
    if h2_est is not None and h2_ci_low is not None and float(h2_est) > 0.0 and float(h2_ci_low) <= 0.0:
        reasons.append(f"h2_positive_ci_crosses_zero:est={h2_est:.4f},ci_low={h2_ci_low:.4f}")
    # Rule 2: H2 fails (<=0 or <5%) AND secondary blocked_ticks reduction >= 0.20 with ci_low > 0.0
    if (
        (h2_est is None or float(h2_est) < 0.05)
        and sec_est is not None
        and sec_ci_low is not None
        and float(sec_est) >= 0.20
        and float(sec_ci_low) > 0.0
    ):
        reasons.append(f"h2_failed_but_secondary_blocked_passed:sec_est={sec_est:.4f},sec_ci_low={sec_ci_low:.4f}")
    # Rule 3: software_verdict is "inconclusive"
    if software_verdict == "inconclusive":
        reasons.append("software_verdict_inconclusive")

    if reasons:
        return {"triggered": True, "status": "extended_recommended", "reasons": reasons}

    rationale = (
        f"extended_skipped_decisive_standard: h2_est={h2_est}, h2_ci_low={h2_ci_low}, "
        f"sec_blk_est={sec_est}, sec_blk_ci_low={sec_ci_low}, software_verdict={software_verdict}"
    )
    return {"triggered": False, "status": "extended_skipped_decisive_standard", "reasons": [rationale]}


def _fmt(v: Any, digits: int = 4) -> str:
    if v is None:
        return "NA"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return f"{v:.{digits}f}" if math.isfinite(v) else "NA"
    return str(v)


def _fmt_ci(low: Any, high: Any, digits: int = 4) -> str:
    return f"[{_fmt(low, digits)}, {_fmt(high, digits)}]"


def build_warehouse_report(
    *,
    run_id: str,
    profile: str | None = None,
    repo_root: Path | None = None,
    runs_root: Path | None = None,
) -> dict[str, Any]:
    """Validate & aggregate `governor_audit/`, `governor_qualify/`, `warehouse/` into R5 artifacts."""
    root = (repo_root or find_repo_root()).resolve()
    base_runs = (runs_root or (root / "runs")).resolve()
    run_dir = base_runs / run_id
    report_dir = root / "reports" / run_id
    if runs_root is not None:
        # When caller isolates runs_root (e.g. tmp_path in tests), mirror reports under runs_root.parent / reports
        report_dir = base_runs.parent / "reports" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    def _safe_read_json(p: Path) -> dict[str, Any] | None:
        if not p.is_file():
            return None
        try:
            return read_json(p)
        except CorruptArtifactError:
            return None

    audit_dir = run_dir / "governor_audit"
    qual_dir = run_dir / "governor_qualify"
    wh_dir = run_dir / "warehouse"

    legacy_audit = _safe_read_json(audit_dir / "legacy_audit.json")
    gov_frozen = _safe_read_json(qual_dir / "frozen.json")
    gov_controls = _safe_read_json(qual_dir / "controls.json")
    gov_bench = _safe_read_json(qual_dir / "benchmarks.json")
    gov_stage = _safe_read_json(qual_dir / "stage.json")

    wh_frozen = _safe_read_json(wh_dir / "frozen.json")
    wh_controls = _safe_read_json(wh_dir / "controls.json")
    wh_bench = _safe_read_json(wh_dir / "benchmarks.json")
    wh_stage = _safe_read_json(wh_dir / "stage.json")

    inferred_profile = (
        profile
        or (wh_stage or {}).get("inputs", {}).get("profile")
        or (gov_stage or {}).get("inputs", {}).get("profile")
        or "standard"
    )

    wh_cfg = load_warehouse_config(root / "configs" / "warehouse.toml" if (root / "configs" / "warehouse.toml").is_file() else None)
    gov_toml = _load_toml_safe(root / "configs" / "governor.toml")
    base_toml = _load_toml_safe(root / "configs" / "base.toml")
    master_seed = int((base_toml.get("general") or {}).get("master_seed", 20261203))
    workers, _ram_gb = resolve_worker_count(wh_cfg, str(inferred_profile))
    git_sha, _dirty = get_git_info(root)
    code_sha = get_code_fingerprint(root)
    code_tree_sha = compute_code_tree_sha(root)
    config_hash = compute_config_hash({"warehouse": wh_cfg, "governor": gov_toml}, profile=str(inferred_profile))
    dataset_lock_hash = compute_dataset_lock_hash(root)
    uv_lock_path = root / "uv.lock"
    uv_lock_sha = sha256_file(uv_lock_path) if uv_lock_path.is_file() else None
    hw_info = probe_hardware_os()
    hw_status, hw_reason = probe_uno_q_device()
    if wh_stage and wh_stage.get("hardware") is not None:
        hw_status = wh_stage["hardware"]
        hw_reason = str(wh_stage.get("hardware_reason", hw_reason))

    # 1. legacy_audit.json
    if legacy_audit is None:
        legacy_audit_out: dict[str, Any] = {
            "schema_version": "legacy_audit_missing_v1",
            "status": "NA",
            "reason": "governor_audit_stage_missing",
        }
    else:
        legacy_audit_out = legacy_audit

    # 2. frozen.json
    combined_frozen = {
        "schema_version": "frozen_combined_v1",
        "governor": gov_frozen,
        "warehouse": wh_frozen,
    }

    # 3. controls.json
    combined_controls = {
        "schema_version": "controls_combined_v1",
        "governor": gov_controls,
        "warehouse": wh_controls,
    }

    # 4. benchmarks.json
    obs_bytes_mean = float((wh_bench or {}).get("observation_bytes_mean") or 0.0)
    combined_benchmarks = {
        "schema_version": "benchmarks_combined_v1",
        "hardware": hw_status,
        "hardware_reason": hw_reason,
        "cpu_load_condition": (wh_bench or {}).get("cpu_load_condition", "idle"),
        "observation_bytes_mean": obs_bytes_mean,
        "governor": gov_bench,
        "warehouse": {
            "sessions": (wh_bench or {}).get("sessions", {}),
            "sessions_under_load": (wh_bench or {}).get("sessions_under_load", {}),
            "max_local_p95_ms": (wh_bench or {}).get("max_local_p95_ms"),
            "max_under_load_p95_ms": (wh_bench or {}).get("max_under_load_p95_ms"),
            "p95_at_32_sessions_ms": (wh_bench or {}).get("p95_at_32_sessions_ms"),
            "target_p95_ms": (wh_bench or {}).get("target_p95_ms", 5.0),
            "peak_rss_mib": (wh_bench or {}).get("peak_rss_mib") or (gov_bench or {}).get("peak_rss_mib"),
        }
        if wh_bench is not None
        else None,
    }

    # 5. scenarios.jsonl, per_world.csv, interventions.jsonl
    sc_src = wh_dir / "scenarios.jsonl"
    scenarios_records = read_jsonl(sc_src) if sc_src.is_file() else []

    pw_src = wh_dir / "per_world.csv"
    per_world_rows: list[dict[str, Any]] = []
    if pw_src.is_file():
        with open(pw_src, "r", encoding="utf-8", newline="") as fh:
            per_world_rows = list(csv.DictReader(fh))

    iv_src = wh_dir / "interventions.jsonl"
    iv_records = read_jsonl(iv_src) if iv_src.is_file() else []

    # 6. episodes.parquet (aggregate governor_qualify + warehouse without clobbering)
    ep_rows_combined: list[dict[str, Any]] = []
    for ep_src in (qual_dir / "episodes.parquet", wh_dir / "episodes.parquet"):
        if ep_src.is_file():
            try:
                tbl = read_parquet(ep_src)
                ep_rows_combined.extend(tbl.to_pylist())
            except CorruptArtifactError:
                pass

    # 7. Replays copy
    src_replays = wh_dir / "replays"
    for dest_root in (run_dir, report_dir):
        dst_replays = dest_root / "replays"
        dst_replays.mkdir(parents=True, exist_ok=True)
        if src_replays.is_dir():
            for rp in sorted(src_replays.glob("*.jsonl")):
                shutil.copy2(rp, dst_replays / rp.name)

    # 8. Evaluate H1-H4, Megaplan §9.2 Rules 1-5 (`software_verdict`) + Rule 6 (`hardware_gate`)
    gov_ms = (gov_stage or {}).get("metrics_summary") or {}
    wh_ms = (wh_stage or {}).get("metrics_summary") or {}

    m02_v = gov_ms.get("m02_verdict", "NA")
    m03_v = gov_ms.get("m03_verdict", "NA")
    m04_topo_v = gov_ms.get("m04_topology_verdict", "NA")
    h1_verdict = (
        "passes"
        if (m02_v == "passes" and m03_v == "passes")
        else ("inconclusive" if (gov_stage is None or m02_v == "inconclusive" or m03_v == "inconclusive") else "fails")
    )

    h2_v = wh_ms.get("h2_verdict", "NA") if wh_stage else "NA"
    g_tp_v = wh_ms.get("guardrail_tp_verdict", "NA") if wh_stage else "NA"
    g_p95_v = wh_ms.get("guardrail_p95_verdict", "NA") if wh_stage else "NA"
    sec_blk_v = wh_ms.get("secondary_blocked_verdict", "NA") if wh_stage else "NA"
    h3_v = wh_ms.get("h3_verdict", "NA") if wh_stage else "NA"
    h4_verdict = "untested" if hw_status == "untested" else ("passes" if (wh_bench or {}).get("within_target_p95") else "fails")

    guardrails_ok = (g_tp_v == "passes" and g_p95_v == "passes")
    guardrails_fail = (g_tp_v == "fails" or g_p95_v == "fails")

    # Megaplan §9.2 Rules 1-5 (`software_verdict`)
    if wh_stage is None:
        software_verdict = "inconclusive"
        decision_rule = "incomplete_upstream_stages"
        decision_label = "Resultado inconcluso (faltan corridas de almacén)"
    elif guardrails_fail or h2_v == "fails" and sec_blk_v != "passes":
        software_verdict = "fails"
        decision_rule = "rule_5_baseline_recommended"
        decision_label = "Baseline recomendado"
    elif h2_v == "passes" and guardrails_ok and h3_v == "passes" and m02_v == "passes" and m03_v == "passes":
        software_verdict = "passes"
        decision_rule = "rule_1_recommended_candidate"
        decision_label = "Candidato recomendado (en simulación)"
    elif h2_v == "passes" and guardrails_ok and h3_v == "passes":
        software_verdict = "passes"
        decision_rule = "rule_2_warehouse_candidate"
        decision_label = "Candidato de almacén"
    elif h2_v == "passes" and guardrails_ok and h3_v != "passes":
        software_verdict = "passes"
        decision_rule = "rule_3_useful_supervisor_topology_inconclusive"
        decision_label = "Supervisor útil, efecto del cableado inconcluso o refutado"
    elif h2_v != "passes" and sec_blk_v == "passes" and not guardrails_fail:
        software_verdict = "inconclusive"
        decision_rule = "rule_4_partial_finding"
        decision_label = "Hallazgo parcial"
    elif guardrails_fail:
        software_verdict = "fails"
        decision_rule = "rule_5_baseline_recommended"
        decision_label = "Baseline recomendado"
    else:
        software_verdict = "inconclusive"
        decision_rule = "rule_4_or_inconclusive"
        decision_label = "Resultado inconcluso"

    # Megaplan §9.2 Rule 6 overlay (`hardware_gate`)
    if hw_status == "untested":
        hardware_gate = "Estado físico pendiente"
    elif h4_verdict == "passes":
        hardware_gate = "Hardware verificado"
    else:
        hardware_gate = "Hardware fallido"

    extended_trigger = _evaluate_extended_trigger(wh_controls, software_verdict, str(inferred_profile))

    # Build `run_manifest.json`
    scenario_hash = (wh_frozen or {}).get("scenario_hash", "missing")
    run_manifest = {
        "schema_version": "run_manifest_v1",
        "run_id": run_id,
        "profile": str(inferred_profile),
        "created_utc": utc_now_iso(),
        "git_sha": git_sha,
        "base_commit": "3db21847405e1288cb9fd92cc264c76dfd798b9f",
        "code_sha": code_sha,
        "code_tree_sha256": code_tree_sha,
        "config_hash": config_hash,
        "dataset_lock_hash": dataset_lock_hash,
        "scenario_hash": scenario_hash,
        "env": {
            "macos_version": hw_info.get("macos_version"),
            "build_version": hw_info.get("build_version"),
            "hw_model": hw_info.get("hw_model"),
            "cpu_logical": hw_info.get("cpu_logical"),
            "total_ram_bytes": hw_info.get("total_ram_bytes"),
        },
        "arch": hw_info.get("arch", platform.machine()),
        "python_version": hw_info.get("python_version", platform.python_version()),
        "uv_lock_sha256": uv_lock_sha,
        "workers": workers,
        "blas_threads": 1,
        "master_seed": master_seed,
        "hardware": hw_status,
        "hardware_reason": hw_reason,
        "stages_present": {
            "governor_audit": legacy_audit is not None,
            "governor_qualify": gov_stage is not None,
            "warehouse": wh_stage is not None,
        },
        "software_verdict": software_verdict,
        "hardware_gate": hardware_gate,
        "extended_trigger": extended_trigger,
    }

    # Build `verdict.md`
    contrasts = (wh_controls or {}).get("contrasts") or {}
    arms_summary = contrasts.get("arms_summary") or {}
    h2_c = contrasts.get("h2_high_congestion") or {}
    g_tp_c = contrasts.get("guardrail_low_med_throughput") or {}
    g_p95_c = contrasts.get("guardrail_p95_delivery") or {}
    sec_c = contrasts.get("secondary_blocked_ticks") or {}
    h3_c = (contrasts.get("h3_rewired_contrast") or {}).get("blocked_reduction") or {}

    comp_arm = contrasts.get("comparator_arm") or wh_ms.get("comparator_arm") or "NA"
    lm_p3_tp_str = _fmt(g_tp_c.get("point_cand"), 2)
    lm_cmp_tp_str = _fmt(g_tp_c.get("point_base"), 2)

    det_blk = (wh_controls or {}).get("common_replay_detection") or {}
    det_per_arm = det_blk.get("per_arm") or {}
    det_th = det_blk.get("thresholds") or {}
    det_recall_min = float(det_th.get("detection_recall_min", 0.90))
    det_false_max = float(det_th.get("detection_false_intervention_max", 0.05))
    det_p3 = det_per_arm.get("P3") or {}
    if det_p3:
        if det_p3.get("recall") is None or det_p3.get("false_intervention_rate") is None:
            d3_verdict = "inconclusive"
        elif det_p3.get("passes_d3_recall") and det_p3.get("passes_d3_false_intervention"):
            d3_verdict = "passes"
        else:
            d3_verdict = "fails"
    else:
        d3_verdict = "NA"

    final_decision_sentences = (
        f"En simulación ({inferred_profile}), el veredicto de software es `{software_verdict}` ({decision_label}) "
        f"con `hardware_gate = {hardware_gate}` (`hardware={hw_status}`, `{hw_reason}`). "
        f"Para H2 en alta congestión, `P3` frente a `{comp_arm}` obtuvo efecto relativo `{_fmt(h2_c.get('estimate'))}` "
        f"(IC95% `{_fmt_ci(h2_c.get('ci_low'), h2_c.get('ci_high'))}`), ticks bloqueados `{_fmt(sec_c.get('estimate'))}` "
        f"(IC95% `{_fmt_ci(sec_c.get('ci_low'), sec_c.get('ci_high'))}`), y contraste de cableado H3 `{_fmt(h3_c.get('estimate'))}` "
        f"(IC95% `{_fmt_ci(h3_c.get('ci_low'), h3_c.get('ci_high'))}`). "
        f"En Mac Mini, la latencia local p95 a 32 sesiones fue `{_fmt((wh_bench or {}).get('p95_at_32_sessions_ms'), 3)} ms` "
        f"(meta `<= 5.0 ms`); la ejecución física en Arduino UNO Q permanece pendiente hasta conectar hardware."
    )

    verdict_lines = [
        f"# Verdict — `{run_id}` (`{inferred_profile}`)",
        "",
        f"- **software_verdict:** `{software_verdict}` (`{decision_rule}` — {decision_label})",
        f"- **hardware_gate:** `{hardware_gate}` (`hardware={hw_status}`, `reason={hw_reason}`)",
        f"- **extended_trigger:** `{extended_trigger['status']}` (`{'; '.join(extended_trigger['reasons'])}`)",
        "",
        "## H1–H4 Hypothesis Status",
        "| Hypothesis | Status | Point Estimate | 95% CI | Notes |",
        "|---|---|---:|---|---|",
        f"| H1 (Trace Bank v2 M02/M03) | `{h1_verdict}` | `{_fmt(gov_ms.get('m03_relative_reduction'))}` | `{_fmt_ci(gov_ms.get('m03_ci_low'), gov_ms.get('m03_ci_high'))}` | M02=`{m02_v}`, M03=`{m03_v}`, M04_topo=`{m04_topo_v}` |",
        f"| H2 (Warehouse High-Congestion Throughput vs `{comp_arm}`) | `{h2_v}` | `{_fmt(h2_c.get('estimate'))}` | `{_fmt_ci(h2_c.get('ci_low'), h2_c.get('ci_high'))}` | abs_diff=`{_fmt(h2_c.get('abs_diff'), 2)}` orders/hr |",
        f"| Guardrail Low/Med Throughput (`>= -0.03`) | `{g_tp_v}` | `{_fmt(g_tp_c.get('estimate'))}` | `{_fmt_ci(g_tp_c.get('ci_low'), g_tp_c.get('ci_high'))}` | P3(low/med)={lm_p3_tp_str}, {comp_arm}(low/med)={lm_cmp_tp_str} |",
        f"| Guardrail p95 Delivery Ratio (`<= 1.05`) | `{g_p95_v}` | `{_fmt(g_p95_c.get('estimate'))}` | `{_fmt_ci(g_p95_c.get('ci_low'), g_p95_c.get('ci_high'))}` | censored_frac(P3)=`{_fmt((arms_summary.get('P3') or {}).get('censored_fraction'))}` |",
        f"| Detection D3 (Common Replay P3) | `{d3_verdict}` | recall=`{_fmt(det_p3.get('recall'))}`, false_iv=`{_fmt(det_p3.get('false_intervention_rate'))}` | `NA` | fp/1k_ticks=`{_fmt(det_p3.get('false_interventions_per_1000_robot_ticks'), 2)}`, delay_p50=`{_fmt(det_p3.get('delay_p50'), 1)}`, delay_p95=`{_fmt(det_p3.get('delay_p95'), 1)}` (min_rec={det_recall_min}, max_fp={det_false_max}) |",
        f"| Secondary Blocked Ticks Reduction (`>= 0.20`) | `{sec_blk_v}` | `{_fmt(sec_c.get('estimate'))}` | `{_fmt_ci(sec_c.get('ci_low'), sec_c.get('ci_high'))}` | abs_diff=`{_fmt(sec_c.get('abs_diff'), 2)}` ticks |",
        f"| H3 (Real Graph vs Rewired P4 Median, `>= 0.03`) | `{h3_v}` | `{_fmt(h3_c.get('estimate'))}` | `{_fmt_ci(h3_c.get('ci_low'), h3_c.get('ci_high'))}` | p4_all_valid=`{(wh_controls or {}).get('p4_all_valid', 'NA')}` |",
        f"| H4 (UNO Q Hardware Parity & Latency) | `{h4_verdict}` | `{_fmt((wh_bench or {}).get('p95_at_32_sessions_ms'), 3)} ms` (Mac) | `NA` | `hardware={hw_status}` (`{hw_reason}`) |",
        "",
        "## Detection (D3 — Common Replay)",
        "| Arm | Policy | Episodes (pos/neg) | Recall | False Intervention Rate | FP / 1000 Robot-Ticks | Premature | Omissions | Delay p50 / p95 |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    if det_per_arm:
        for arm_k in sorted(det_per_arm.keys()):
            d_s = det_per_arm[arm_k]
            verdict_lines.append(
                f"| `{arm_k}` | `{d_s['policy']}` | {d_s['n_episodes']} ({d_s['pos_n']}/{d_s['neg_n']}) | "
                f"{_fmt(d_s.get('recall'))} | {_fmt(d_s.get('false_intervention_rate'))} | "
                f"{_fmt(d_s.get('false_interventions_per_1000_robot_ticks'), 2)} | "
                f"{d_s.get('premature_pauses', 0)} | {d_s.get('omissions', 0)} | "
                f"{_fmt(d_s.get('delay_p50'), 1)} / {_fmt(d_s.get('delay_p95'), 1)} |"
            )
    else:
        verdict_lines.append("| `NA` | `NA` | NA | NA | NA | NA | NA | NA | NA |")

    verdict_lines.extend([
        "",
        "## P0–P5 Arm Comparison (Holdout)",
        "| Arm | Policy | Provenance | Worlds | Throughput/hr | Blocked Ticks | Completed / Emitted | Collisions |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ])
    if arms_summary:
        for arm_k in sorted(arms_summary.keys()):
            a_s = arms_summary[arm_k]
            verdict_lines.append(
                f"| `{arm_k}` | `{a_s['policy']}` | `{a_s['provenance']}` | {a_s['n_worlds']} | "
                f"{_fmt(a_s['throughput_mean'], 2)} | {_fmt(a_s['blocked_ticks_mean'], 2)} | "
                f"{a_s['orders_completed']}/{a_s['orders_emitted']} | {a_s['committed_collisions_total']} |"
            )
    else:
        verdict_lines.append("| `NA` | `NA` | `NA` | 0 | NA | NA | NA | NA |")

    verdict_lines.extend(
        [
            "",
            "## Legacy Audit Context",
            (
                f"- `legacy_run_id={legacy_audit.get('legacy_run_id')}`, "
                f"`reproduction_parity_ok={legacy_audit.get('reproduction_parity_ok')}`, "
                f"`premature_pauses_total={(legacy_audit.get('affected_cases') or {}).get('premature_pauses_total')}`, "
                f"`censored_omissions_total={(legacy_audit.get('affected_cases') or {}).get('censored_omissions_total')}`."
                if legacy_audit is not None
                else "- `legacy_audit`: `NA` (not executed for this run_id)."
            ),
            "",
            "## Final Decision",
            final_decision_sentences,
            "",
        ]
    )
    verdict_text = "\n".join(verdict_lines)

    # Build `reproducer.md`
    repro_lines = [
        f"# Reproducer — `{run_id}`",
        "",
        f"- **Git SHA:** `{git_sha or 'unknown'}` (base `3db21847405e1288cb9fd92cc264c76dfd798b9f`)",
        f"- **Code Fingerprint:** `{code_sha}`",
        f"- **Config Hash:** `{config_hash}`",
        f"- **Dataset Lock Hash:** `{dataset_lock_hash}`",
        f"- **Scenario Hash:** `{scenario_hash}`",
        "",
        "## Exact Reproduction Commands",
        "```bash",
        "uv sync --locked --group dev",
        f"uv run --locked mosca governor audit --run-id {run_id}",
        f"uv run --locked mosca governor qualify --profile {inferred_profile} --run-id {run_id} --offline",
        f"uv run --locked mosca warehouse run --profile {inferred_profile} --run-id {run_id} --offline",
        f"uv run --locked mosca warehouse report --run-id {run_id} --profile {inferred_profile}",
        f"uv run --locked mosca warehouse demo --replay reports/{run_id}/replays/solved_deadlock.jsonl --export-html reports/{run_id}/demo/index.html",
        "```",
        "",
    ]
    reproducer_text = "\n".join(repro_lines)

    # Build 1-page `decision_report.md` (Megaplan §9.3)
    decision_lines = [
        f"# MB-GOVERNOR Warehouse Fleet Decision Report — `{run_id}`",
        "",
        verdict_text,
        "## Traceability & R5 Artifacts",
        "- `run_manifest.json`, `legacy_audit.json`, `frozen.json`, `scenarios.jsonl`, `per_world.csv`, `episodes.parquet`, `interventions.jsonl`, `controls.json`, `benchmarks.json`, `verdict.md`, `replays/`, `reproducer.md`.",
        "",
    ]
    decision_text = "\n".join(decision_lines)

    # Write all R5 artifacts atomically to BOTH `runs/<run_id>/` and `reports/<run_id>/`
    for dest in (run_dir, report_dir):
        write_json(dest / "run_manifest.json", run_manifest)
        write_json(dest / "legacy_audit.json", legacy_audit_out)
        write_json(dest / "frozen.json", combined_frozen)
        write_jsonl(dest / "scenarios.jsonl", scenarios_records)
        write_csv_atomic(dest / "per_world.csv", PER_WORLD_CSV_FIELDS, per_world_rows)
        write_episodes_parquet(dest / "episodes.parquet", ep_rows_combined)
        write_jsonl(dest / "interventions.jsonl", iv_records)
        write_json(dest / "controls.json", combined_controls)
        write_json(dest / "benchmarks.json", combined_benchmarks)
        atomic_write_text(dest / "verdict.md", verdict_text)
        atomic_write_text(dest / "reproducer.md", reproducer_text)
        atomic_write_text(dest / "decision_report.md", decision_text)

    return {
        "execution_status": "complete" if (wh_stage is not None and gov_stage is not None) else "partial",
        "run_id": run_id,
        "profile": str(inferred_profile),
        "software_verdict": software_verdict,
        "hardware_gate": hardware_gate,
        "hardware": hw_status,
        "hardware_reason": hw_reason,
        "extended_trigger": extended_trigger,
        "h1_verdict": h1_verdict,
        "h2_verdict": h2_v,
        "h3_verdict": h3_v,
        "h4_verdict": h4_verdict,
        "run_dir": str(run_dir),
        "report_dir": str(report_dir),
    }


__all__ = [
    "EPISODES_PARQUET_SCHEMA",
    "PER_WORLD_CSV_FIELDS",
    "build_warehouse_report",
    "probe_uno_q_device",
    "resolve_worker_count",
    "run_warehouse_benchmarks",
    "run_warehouse_eval",
    "stratified_paired_world_bootstrap",
    "write_episodes_parquet",
]
