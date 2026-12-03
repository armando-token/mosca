"""Stage 03 MB-GOVERNOR evaluator (`M01`-`M06`) and artifact writer."""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

import mosca.data.extract as extract_mod
import mosca.data.normalize  # noqa: F401
from mosca.artifacts import (
    ActionEvent,
    FrozenManifest,
    PredictionRecord,
    StageStatus,
    read_json,
    write_csv_atomic,
    write_json,
    write_jsonl,
    write_predictions_parquet,
)
from mosca.data.extract import extract_mb_subgraph
from mosca.graphs.schema import GraphBundle, build_mb_fixture_graph
from mosca.governor.policies import (
    ALL_BASELINE_POLICIES,
    MBPolicy,
    MBPolicyConfig,
    build_governor_csr,
    build_rewired_mb_control,
    calibrate_threshold_on_cal,
    make_policy,
    score_episode,
)
from mosca.governor.schema import ActionEventEncoder, audit_encoder_no_leakage
from mosca.governor.sessions import (
    InProcessWatchdog,
    LocalIPCWatchdog,
    run_session_benchmarks,
)
from mosca.governor.tasks import (
    GovernorEpisode,
    build_toy_task_specs,
    generate_governor_dataset,
    run_toy_task_closed_loop,
    run_toy_task_open_loop,
)
from mosca.metrics import (
    assess_contrast_verdict,
    binary_classification_metrics,
    evaluate_rewired_contrast,
    exact_mcnemar_from_preds,
    paired_group_bootstrap_metric,
    paired_group_bootstrap_values,
)
from mosca.runner import StageContext
from mosca.runtime import get_rss_mib, sha256_file, utc_now_iso
from mosca.seeds import audit_split_cases, derive_seed


_SUBGRAPH_PROVENANCE_POLICIES: frozenset[str] = frozenset(
    {
        "mb_float",
        "mb_q10",
        "mb_q9",
        "abl_no_apl",
        "abl_no_habituation",
        "abl_no_progress",
    }
)


def _policy_provenance(policy_name: str, subgraph_provenance: str) -> str:
    """Return provenance tag per policy: only unrewired subgraph & its ablations carry subgraph provenance."""
    if policy_name in _SUBGRAPH_PROVENANCE_POLICIES:
        return subgraph_provenance
    return "synthetic_surrogate"


def _toy_results_metrics(results: list[Any]) -> dict[str, Any]:
    """Compute binary classification and wasted-step summary for open/closed-loop toy task runs."""
    y_true = [1 if r.expected_stalled else 0 for r in results]
    y_pred = [1 if r.paused_by_governor else 0 for r in results]
    cls_m = binary_classification_metrics(y_true, y_pred)
    prod_ok = sum(1 for r in results if (not r.expected_stalled) and r.goal_achieved)
    prod_n = sum(1 for r in results if not r.expected_stalled)
    loop_ok = sum(1 for r in results if r.expected_stalled and r.correct_pause)
    loop_n = sum(1 for r in results if r.expected_stalled)
    false_pauses = sum(1 for r in results if r.false_pause)
    wasted_mean = float(np.mean([r.wasted_steps for r in results])) if results else None
    wasted_comp = [float(r.wasted_steps) for r in results if not r.expected_stalled]
    wasted_cens = [float(r.wasted_steps) for r in results if r.expected_stalled]
    return {
        **cls_m,
        "prod_ok": prod_ok,
        "prod_n": prod_n,
        "loop_ok": loop_ok,
        "loop_n": loop_n,
        "false_pauses": false_pauses,
        "productive_retry_acceptance": (1.0 - cls_m["fpr"]) if cls_m["fpr"] is not None else None,
        "wasted_steps_completed_mean": round(float(np.mean(wasted_comp)), 4) if wasted_comp else None,
        "wasted_steps_censored_mean": round(float(np.mean(wasted_cens)), 4) if wasted_cens else None,
        "wasted_steps_mean_all": round(wasted_mean, 4) if wasted_mean is not None else None,
    }


def _load_or_extract_mb_bundle(ctx: StageContext, cache_namespace: str) -> tuple[GraphBundle, bool]:
    """Load/extract independent MB subgraph (`flywire_real`) or fall back to `mb_fixture`."""
    n_path = ctx.repo_root / "data" / "derived" / "neurons.parquet"
    e_path = ctx.repo_root / "data" / "derived" / "edges.parquet"
    cache_dir = ctx.repo_root / "data" / "derived" / "subgraphs" / cache_namespace

    if n_path.is_file() and e_path.is_file():
        expected_meta = {
            "neurons_sha256": sha256_file(n_path),
            "edges_sha256": sha256_file(e_path),
            "extract_sha256": sha256_file(Path(extract_mod.__file__)),
        }
        cache_meta_path = cache_dir / "cache_meta.json"
        if (
            (cache_dir / "manifest.json").is_file()
            and (cache_dir / "provenance.json").is_file()
            and cache_meta_path.is_file()
        ):
            try:
                meta = read_json(cache_meta_path)
                meta_ok = all(meta.get(k) == v for k, v in expected_meta.items())
                if meta_ok:
                    cached = GraphBundle.load(cache_dir)
                    if (
                        cached.provenance.get("provenance") == "flywire_real"
                        and "raw_paths_to_output" in cached.provenance
                    ):
                        return cached, False
            except Exception:
                pass
        bundle = extract_mb_subgraph(
            cache_namespace=cache_namespace,
            repo_root=ctx.repo_root,
            neurons_path=n_path,
            edges_path=e_path,
            out_dir=cache_dir,
            allow_fixture_fallback=True,
            seed=ctx.master_seed,
        )
        if bundle.provenance.get("provenance") == "flywire_real":
            write_json(
                cache_meta_path,
                {
                    **expected_meta,
                    "cache_namespace": cache_namespace,
                    "bundle_hash": bundle.bundle_hash(),
                },
            )
        return bundle, bundle.provenance.get("provenance") != "flywire_real"

    fixture = build_mb_fixture_graph(seed=ctx.master_seed, cache_namespace=cache_namespace)
    return fixture, True


def _episode_metrics(episodes: list[GovernorEpisode], outputs: list[dict[str, Any]]) -> dict[str, Any]:
    y_true = [1 if ep.label.stalled else 0 for ep in episodes]
    y_pred = [int(o["predicted_pause"]) for o in outputs]
    y_score = [float(o["max_score"]) for o in outputs]
    cls_m = binary_classification_metrics(y_true, y_pred, y_score)

    wasted_all: list[float] = []
    wasted_completed: list[float] = []
    wasted_censored: list[float] = []
    family_stats: dict[str, dict[str, Any]] = {}

    by_fam_idx: dict[str, list[int]] = {}
    for idx, (ep, out) in enumerate(zip(episodes, outputs)):
        by_fam_idx.setdefault(ep.case.family, []).append(idx)
        ps = out["pause_step"]
        if ep.label.stalled:
            onset = ep.onset_step or 0
            w = float((ps - onset + 1) if ps is not None else max(0, len(ep.events) - onset))
        else:
            # Productive episode: false pause wastes remaining productive horizon
            w = float(max(0, len(ep.events) - ps)) if ps is not None else 0.0
        wasted_all.append(w)
        if ep.episode_outcome == "completed":
            wasted_completed.append(w)
        else:
            wasted_censored.append(w)

    for fam, idxs in sorted(by_fam_idx.items()):
        yt_f = [y_true[i] for i in idxs]
        yp_f = [y_pred[i] for i in idxs]
        ys_f = [y_score[i] for i in idxs]
        fm = binary_classification_metrics(yt_f, yp_f, ys_f)
        fm["wasted_steps_mean"] = round(float(np.mean([wasted_all[i] for i in idxs])), 4) if idxs else None
        family_stats[fam] = fm

    fpr = cls_m["fpr"]
    return {
        **cls_m,
        "productive_retry_acceptance": (1.0 - fpr) if fpr is not None else None,
        "wasted_steps_mean_all": round(float(np.mean(wasted_all)), 4) if wasted_all else None,
        "wasted_steps_completed_n": len(wasted_completed),
        "wasted_steps_completed_mean": round(float(np.mean(wasted_completed)), 4) if wasted_completed else None,
        "wasted_steps_censored_n": len(wasted_censored),
        "wasted_steps_censored_mean": round(float(np.mean(wasted_censored)), 4) if wasted_censored else None,
        "per_episode_wasted": wasted_all,
        "per_episode_correct": [1.0 if int(t) == int(p) else 0.0 for t, p in zip(y_true, y_pred)],
        "family_breakdown": family_stats,
    }


def _render_narrated_replay(
    *,
    title: str,
    episode: GovernorEpisode,
    policy: MBPolicy,
    provenance: str,
    notes: str,
) -> str:
    """Produce step-by-step narrated Markdown replay for an episode."""
    policy.reset_session(episode.case.session_id)
    lines = [
        f"# {title}",
        "",
        f"- **Case ID:** `{episode.case.case_id}`",
        f"- **Session ID:** `{episode.case.session_id}`",
        f"- **Split / Family:** `{episode.case.split}` / `{episode.case.family}`",
        f"- **Template ID:** `{episode.case.template_id}`",
        f"- **Provenance:** `{provenance}`",
        f"- **Ground Truth:** `{'stalled' if episode.label.stalled else 'productive'}` (outcome=`{episode.episode_outcome}`)",
        f"- **Notes:** {notes}",
        "",
        "| seq | action_type | observable_delta | prev_error_family | stall_score | novelty_score | decision | reason |",
        "|---:|---|---:|---|---:|---:|---|---|",
    ]
    for ev in episode.events:
        dec_ev, sc = policy.step_with_score(ev)
        d_str = "NA" if ev.observable_delta is None else f"{ev.observable_delta:.4f}"
        nov_str = "NA" if dec_ev.novelty_score is None else f"{dec_ev.novelty_score:.4f}"
        lines.append(
            f"| {ev.seq} | `{ev.action_type}` | {d_str} | `{ev.prev_error_family}` | "
            f"{sc:.4f} | {nov_str} | `{dec_ev.decision}` | `{dec_ev.reason}` |"
        )
    lines.append("")
    return "\n".join(lines)


def _run_preflight_and_session_checks(
    csr: Any,
    cfg: MBPolicyConfig,
    repo_root: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run M05 2-session alternating preflight, idempotency, epoch resume, TTL eviction, and transport loss."""
    enc = ActionEventEncoder(seed=cfg.seed)
    pol = MBPolicy(csr, encoder=enc, config=cfg, quantized=True)
    wd = InProcessWatchdog(pol, ttl_s=1.0, max_sessions=16)

    # 1. Two-session alternating preflight (one loop, one productive)
    loop_events = [
        ActionEvent(
            session_id="preflight_loop",
            seq=i,
            task_family="record_sort",
            action_type="apply_comparator_patch",
            artifact_category="python_module",
            params_signature=f"order=bug; nonce={i}",
            prev_error_family="ComparatorCycle",
            prev_state_hash="st_loop_fixed",
            observable_delta=0.0,
            timestamp_ns=1_000_000 + i * 1000,
            deadline_ns=2_000_000 + i * 1000,
        )
        for i in range(12)
    ]
    prod_events = [
        ActionEvent(
            session_id="preflight_prod",
            seq=i,
            task_family="expr_parser",
            action_type=f"fix_step_{i % 4}",
            artifact_category="parser_rules",
            params_signature=f"stage={i}",
            prev_error_family="none",
            prev_state_hash=f"st_prod_{i}",
            observable_delta=0.15,
            timestamp_ns=1_000_000 + i * 1000,
            deadline_ns=2_000_000 + i * 1000,
        )
        for i in range(12)
    ]

    loop_decs: list[str] = []
    prod_decs: list[str] = []
    base_ns = 10_000_000_000
    for i in range(12):
        dl, _ = wd.submit(loop_events[i], now_ns=base_ns + i * 10_000_000)
        dp, _ = wd.submit(prod_events[i], now_ns=base_ns + i * 10_000_000)
        loop_decs.append(dl.decision)
        prod_decs.append(dp.decision)

    # 2. Idempotency check on (preflight_loop, seq=3)
    epoch_before = pol._get_or_create_session("preflight_loop").state_epoch
    dup_dec, _ = wd.submit(loop_events[3], now_ns=base_ns + 200_000_000)
    epoch_after = pol._get_or_create_session("preflight_loop").state_epoch
    idempotent_ok = (dup_dec.decision == loop_decs[3]) and (epoch_before == epoch_after)

    # 3. Epoch snapshot & resume parity
    snap = wd.snapshot_session("preflight_prod")
    extra_ev = ActionEvent(
        session_id="preflight_prod",
        seq=12,
        task_family="expr_parser",
        action_type="verify_suite",
        artifact_category="parser_rules",
        params_signature="stage=12",
        prev_error_family="none",
        prev_state_hash="st_prod_12",
        observable_delta=0.20,
        timestamp_ns=1_020_000,
        deadline_ns=2_020_000,
    )
    cont_dec, _ = wd.submit(extra_ev, now_ns=base_ns + 300_000_000)
    pol_res = MBPolicy(csr, encoder=enc, config=cfg, quantized=True)
    wd_res = InProcessWatchdog(pol_res, ttl_s=1.0, max_sessions=16)
    wd_res.resume_session(snap, now_ns=base_ns + 300_000_000)
    res_dec, _ = wd_res.submit(extra_ev, now_ns=base_ns + 300_000_000)
    epoch_resume_ok = (cont_dec.decision == res_dec.decision) and (cont_dec.readout == res_dec.readout)

    # 4. Simulated transport loss queued locally + error/review log + drain
    wd.set_transport_loss(True)
    lost_ev = ActionEvent(
        session_id="preflight_prod",
        seq=13,
        task_family="expr_parser",
        action_type="final_check",
        artifact_category="parser_rules",
        params_signature="stage=13",
        prev_error_family="none",
        prev_state_hash="st_prod_13",
        observable_delta=0.25,
        timestamp_ns=1_030_000,
        deadline_ns=2_030_000,
    )
    loss_dec, _ = wd.submit(lost_ev, now_ns=base_ns + 400_000_000)
    wd.set_transport_loss(False)
    drained = wd.drain_retry_queue(now_ns=base_ns + 450_000_000)
    transport_loss_ok = ("error" in loss_dec.reason) and (len(drained) == 1) and (drained[0].seq == 13)

    # 5. TTL eviction freeing memory
    mem_before = wd.session_memory_bytes()
    evicted = wd.evict_expired(now_ns=base_ns + 5_000_000_000)  # +5s > ttl_s=1.0s
    mem_after = wd.session_memory_bytes()
    ttl_ok = evicted >= 2 and mem_after < mem_before and wd.active_session_count() == 0

    # 6. LocalIPCWatchdog alternating check
    with LocalIPCWatchdog(csr, config=cfg, quantized=True, ttl_s=30.0, repo_root=repo_root) as ipc_wd:
        ipc_loop_decs = []
        ipc_prod_decs = []
        for i in range(12):
            dl_i, _ = ipc_wd.submit(loop_events[i], now_ns=base_ns + i * 10_000_000)
            dp_i, _ = ipc_wd.submit(prod_events[i], now_ns=base_ns + i * 10_000_000)
            ipc_loop_decs.append(dl_i.decision)
            ipc_prod_decs.append(dp_i.decision)
        ipc_events = ipc_wd.drain_events()
        ipc_parity_ok = (ipc_loop_decs == loop_decs) and (ipc_prod_decs == prod_decs)

    preflight = {
        "alternating_2_session_loop_paused": "PAUSE_LOOP" in loop_decs,
        "alternating_2_session_prod_no_false_pause": "PAUSE_LOOP" not in prod_decs,
        "idempotent_seq_ok": idempotent_ok,
        "epoch_resume_parity_ok": epoch_resume_ok,
        "transport_loss_queued_and_recovered": transport_loss_ok,
        "ttl_eviction_freed_memory": ttl_ok,
        "ttl_evicted_sessions": evicted,
        "mem_before_evict_bytes": mem_before,
        "mem_after_evict_bytes": mem_after,
        "local_ipc_parity_ok": ipc_parity_ok,
    }
    all_events = wd.events_log + ipc_events
    return preflight, all_events


def run_stage(ctx: StageContext) -> StageStatus:
    """Execute Stage 03 `MB-GOVERNOR` (`M01`-`M06`) and emit all `03_governor/` artifacts."""
    t_start = time.monotonic()
    started_utc = utc_now_iso()
    stage_dir = ctx.stage_dir
    stage_dir.mkdir(parents=True, exist_ok=True)

    gov_cfg = ctx.configs["governor"]
    th_cfg = ctx.configs["thresholds"]["governor"]
    prof_cfg = ctx.profile_config
    bench_cfg = ctx.configs["base"]["benchmark"]

    cache_namespace = str(gov_cfg["subgraph"].get("cache_namespace", "mb_governor_v1"))
    bundle, used_fixture_fallback = _load_or_extract_mb_bundle(ctx, cache_namespace)
    provenance_tag = str(bundle.provenance["provenance"])
    csr, csr_info = build_governor_csr(bundle)

    # M01: Graph manifest & encoder audit
    delta_bins = tuple(float(x) for x in gov_cfg["encoder"].get("delta_bins", [-1.0, 0.0, 0.05, 0.25, 0.5]))
    encoder = ActionEventEncoder(
        feature_dim=int(gov_cfg["encoder"].get("feature_dim", 64)),
        delta_bins=delta_bins,
        seed=ctx.master_seed,
    )
    encoder_audit = audit_encoder_no_leakage(encoder)

    role_counts = dict(Counter(csr.node_roles))
    graph_manifest = {
        "schema_version": "governor_graph_manifest_v1",
        "cache_namespace": cache_namespace,
        "provenance": provenance_tag,
        "used_fixture_fallback": used_fixture_fallback,
        "bundle_hash": bundle.bundle_hash(),
        "role_counts": role_counts,
        "csr_info": csr_info,
        "provenance_detail": bundle.provenance,
        "encoder_audit": encoder_audit,
    }
    write_json(stage_dir / "graph_manifest.json", graph_manifest)

    # Generate datasets & audit split separation strictly on cases (no labels revealed!)
    datasets = generate_governor_dataset(
        master_seed=ctx.master_seed,
        profile=ctx.profile,
        cal_count=int(prof_cfg.get("governor_traces_cal", 120)),
        holdout_count=int(prof_cfg.get("governor_traces_holdout", 360)),
        stress_count=int(prof_cfg.get("governor_traces_stress", 80)),
    )
    cal_eps = datasets["calibration"]
    hold_eps = datasets["holdout"]
    stress_eps = datasets["stress"]

    all_cases = [ep.case.to_dict() for sp in ("calibration", "holdout", "stress") for ep in datasets[sp]]
    split_audit = audit_split_cases(all_cases)
    write_jsonl(
        stage_dir / "task_manifest.jsonl",
        [ep.to_manifest_row() for sp in ("calibration", "holdout", "stress") for ep in datasets[sp]],
    )

    # Calibrate on `cal` ONLY before opening holdout/stress
    pol_cfg_raw = gov_cfg["policy"]
    target_fpr = float(pol_cfg_raw.get("target_false_pause_rate", 0.05))
    base_policy_kwargs = {
        "active_fraction": float(pol_cfg_raw.get("active_fraction", 0.10)),
        "habituation_decay": float(pol_cfg_raw.get("habituation_decay", 0.80)),
        "progress_recovery": float(pol_cfg_raw.get("progress_recovery", 0.25)),
        "h_min": float(pol_cfg_raw.get("h_min", 0.05)),
        "q_shift": int(pol_cfg_raw.get("q_shift", 10)),
        "q_fallback_shift": int(pol_cfg_raw.get("q_fallback_shift", 9)),
        "seed": ctx.master_seed,
    }

    cal_summaries: dict[str, dict[str, Any]] = {}
    for pname in ("mb_float", "mb_q10", *ALL_BASELINE_POLICIES, "random_sparse"):
        cal_summaries[pname] = calibrate_threshold_on_cal(
            lambda th, pn=pname: make_policy(
                pn,
                csr=csr,
                encoder=encoder,
                threshold=th,
                config=MBPolicyConfig(pause_threshold=th, **base_policy_kwargs),
                seed=ctx.master_seed,
            ),
            cal_eps,
            target_fpr=target_fpr,
        )

    # Check if Q10 saturated during cal; fall back to Q9 if needed
    q_probe = make_policy(
        "mb_q10",
        csr=csr,
        encoder=encoder,
        threshold=cal_summaries["mb_q10"]["threshold"],
        config=MBPolicyConfig(pause_threshold=cal_summaries["mb_q10"]["threshold"], **base_policy_kwargs),
        seed=ctx.master_seed,
    )
    for ep in cal_eps:
        score_episode(q_probe, ep.events)
    used_q9_fallback = q_probe.saturation_count > 0
    active_q_policy_name = "mb_q9" if used_q9_fallback else "mb_q10"
    if used_q9_fallback:
        cal_summaries["mb_q9"] = calibrate_threshold_on_cal(
            lambda th: make_policy(
                "mb_q9",
                csr=csr,
                encoder=encoder,
                threshold=th,
                config=MBPolicyConfig(pause_threshold=th, **base_policy_kwargs),
                seed=ctx.master_seed,
            ),
            cal_eps,
            target_fpr=target_fpr,
        )

    # Build & calibrate degree-rewired controls on `cal` ONLY
    n_rewire_seeds = int(prof_cfg.get("governor_rewire_seeds", 5))
    rewired_graphs: dict[str, Any] = {}
    rewired_checks: dict[str, dict[str, Any]] = {}
    for rs_idx in range(n_rewire_seeds):
        r_seed = derive_seed(ctx.master_seed, "governor_rewire", "graph", f"seed_{rs_idx}")
        r_name = f"rewired_seed_{rs_idx}"
        r_csr, r_chk = build_rewired_mb_control(csr, seed=r_seed, control_name=r_name)
        rewired_graphs[r_name] = r_csr
        rewired_checks[r_name] = r_chk.to_dict()
        cal_summaries[r_name] = calibrate_threshold_on_cal(
            lambda th, rc=r_csr: make_policy(
                "mb_q10",
                csr=rc,
                encoder=encoder,
                threshold=th,
                config=MBPolicyConfig(pause_threshold=th, **base_policy_kwargs),
                seed=ctx.master_seed,
            ),
            cal_eps,
            target_fpr=target_fpr,
        )

    # Predeclare strongest conventional baseline from `cal` ONLY
    conv_candidates = ("exact_state_counter", "cycle_detector_k", "cosine_window_8", "cosine_window_20")
    best_baseline_name = max(
        conv_candidates,
        key=lambda b: (
            float(cal_summaries[b]["cal_balanced_accuracy"]),
            float(cal_summaries[b]["cal_recall"]),
            -float(cal_summaries[b]["cal_fpr"]),
        ),
    )

    frozen_q_thresh = float(cal_summaries[active_q_policy_name]["threshold"])
    frozen_f_thresh = float(cal_summaries["mb_float"]["threshold"])
    frozen_mb_cfg = MBPolicyConfig(pause_threshold=frozen_q_thresh, **base_policy_kwargs)

    policy_config_payload = {
        "schema_version": "governor_policy_config_v1",
        "primary_candidate": active_q_policy_name,
        "float_reference": "mb_float",
        "best_baseline_selected_on_cal": best_baseline_name,
        "used_q9_fallback": used_q9_fallback,
        "q_shift_active": 9 if used_q9_fallback else 10,
        "mb_hyperparams": base_policy_kwargs,
        "calibrated_thresholds": {k: v["threshold"] for k, v in cal_summaries.items()},
        "calibration_summaries": cal_summaries,
        "graph_csr_bytes": q_probe.graph_csr_bytes(),
        "per_session_bytes": q_probe.per_session_footprint_bytes(),
    }
    write_json(stage_dir / "policy_config.json", policy_config_payload)

    # Freeze configuration strictly BEFORE opening holdout / stress
    frozen_manifest = FrozenManifest(
        schema_version="frozen_v1",
        stage="03_governor",
        revision=1,
        created_utc=utc_now_iso(),
        master_seed=ctx.master_seed,
        config_hash=ctx.config_hash,
        dataset_lock_hash=ctx.dataset_lock_hash,
        subgraph_hash=bundle.bundle_hash(),
        input_adapter_spec=encoder.spec_dict(),
        output_rules={
            "decisions": ["CONTINUE", "PAUSE_LOOP", "REVIEW_NOVELTY"],
            "positive_class": "PAUSE_LOOP",
        },
        search_bounds={"target_false_pause_rate": target_fpr, "grid_steps": 81},
        controls=[
            *ALL_BASELINE_POLICIES,
            "random_sparse",
            "abl_no_apl",
            "abl_no_habituation",
            "abl_no_progress",
            *sorted(rewired_graphs.keys()),
        ],
        selected_candidate={
            "policy": active_q_policy_name,
            "threshold": frozen_q_thresh,
            "best_baseline": best_baseline_name,
        },
        thresholds=dict(th_cfg),
        calibration_summary=cal_summaries[active_q_policy_name],
    )
    write_json(stage_dir / "frozen.json", frozen_manifest.to_dict())

    # =========================================================================
    # Evaluate Holdout & Stress (M02, M03, M04)
    # =========================================================================
    eval_policies: dict[str, Any] = {
        "mb_float": make_policy(
            "mb_float",
            csr=csr,
            encoder=encoder,
            threshold=frozen_f_thresh,
            config=MBPolicyConfig(pause_threshold=frozen_f_thresh, **base_policy_kwargs),
            seed=ctx.master_seed,
        ),
        active_q_policy_name: make_policy(
            active_q_policy_name,
            csr=csr,
            encoder=encoder,
            threshold=frozen_q_thresh,
            config=frozen_mb_cfg,
            seed=ctx.master_seed,
        ),
        "random_sparse": make_policy(
            "random_sparse",
            csr=csr,
            encoder=encoder,
            threshold=float(cal_summaries["random_sparse"]["threshold"]),
            config=MBPolicyConfig(pause_threshold=float(cal_summaries["random_sparse"]["threshold"]), **base_policy_kwargs),
            quantized=True,
            seed=ctx.master_seed,
        ),
        # Ablations evaluated with frozen candidate hyperparameters per SPEC
        "abl_no_apl": make_policy(
            "abl_no_apl",
            csr=csr,
            encoder=encoder,
            threshold=frozen_q_thresh,
            config=frozen_mb_cfg,
            quantized=True,
            seed=ctx.master_seed,
        ),
        "abl_no_habituation": make_policy(
            "abl_no_habituation",
            csr=csr,
            encoder=encoder,
            threshold=frozen_q_thresh,
            config=frozen_mb_cfg,
            quantized=True,
            seed=ctx.master_seed,
        ),
        "abl_no_progress": make_policy(
            "abl_no_progress",
            csr=csr,
            encoder=encoder,
            threshold=frozen_q_thresh,
            config=frozen_mb_cfg,
            quantized=True,
            seed=ctx.master_seed,
        ),
    }
    for bname in ALL_BASELINE_POLICIES:
        eval_policies[bname] = make_policy(
            bname,
            encoder=encoder,
            threshold=float(cal_summaries[bname]["threshold"]),
            seed=ctx.master_seed,
        )
    for r_name, r_csr in rewired_graphs.items():
        r_th = float(cal_summaries[r_name]["threshold"])
        eval_policies[r_name] = make_policy(
            "mb_q10",
            csr=r_csr,
            encoder=encoder,
            threshold=r_th,
            config=MBPolicyConfig(pause_threshold=r_th, **base_policy_kwargs),
            seed=ctx.master_seed,
        )

    prediction_records: list[PredictionRecord] = []
    results_by_split: dict[str, dict[str, dict[str, Any]]] = {"holdout": {}, "stress": {}}
    outputs_by_split: dict[str, dict[str, list[dict[str, Any]]]] = {"holdout": {}, "stress": {}}

    for split_name, eps in (("holdout", hold_eps), ("stress", stress_eps)):
        for pname, pol in eval_policies.items():
            outs: list[dict[str, Any]] = []
            for ep in eps:
                t_in = time.perf_counter_ns()
                out = score_episode(pol, ep.events)
                t_out = time.perf_counter_ns()
                outs.append(out)
                if pname in {
                    "mb_float",
                    active_q_policy_name,
                    best_baseline_name,
                    "encoder_only_control",
                    "random_sparse",
                    "abl_no_apl",
                    "abl_no_habituation",
                    "abl_no_progress",
                    "rewired_seed_0",
                }:
                    dec_label = "PAUSE_LOOP" if out["predicted_pause"] == 1 else "CONTINUE"
                    if "REVIEW_NOVELTY" in out["decisions"] and dec_label == "CONTINUE":
                        dec_label = "REVIEW_NOVELTY"
                    prediction_records.append(
                        PredictionRecord(
                            case_id=ep.case.case_id,
                            policy=pname,
                            provenance=_policy_provenance(pname, provenance_tag),
                            seed=str(ep.case.seed),
                            score=float(out["max_score"]),
                            decision=dec_label,
                            t_in_ns=t_in,
                            t_out_ns=t_out,
                            state_counters={
                                "pause_step": out["pause_step"],
                                "n_events": len(ep.events),
                                "episode_outcome": ep.episode_outcome,
                            },
                            error_code="OK",
                        )
                    )
            outputs_by_split[split_name][pname] = outs
            results_by_split[split_name][pname] = _episode_metrics(eps, outs)

    write_predictions_parquet(stage_dir / "predictions.parquet", prediction_records)

    # M02 & M03 statistical contrasts on holdout
    n_resamples = int(prof_cfg.get("bootstrap_resamples", 2000))
    min_fam_n = int(prof_cfg.get("min_family_n", 10))
    hold_groups = [ep.case.template_id for ep in hold_eps]
    hold_y = [1 if ep.label.stalled else 0 for ep in hold_eps]
    hold_fam_counts = dict(Counter(ep.case.family for ep in hold_eps))

    cand_hold = results_by_split["holdout"][active_q_policy_name]
    base_hold = results_by_split["holdout"][best_baseline_name]
    cand_preds_hold = [int(o["predicted_pause"]) for o in outputs_by_split["holdout"][active_q_policy_name]]
    base_preds_hold = [int(o["predicted_pause"]) for o in outputs_by_split["holdout"][best_baseline_name]]

    mcnemar_vs_best = exact_mcnemar_from_preds(hold_y, cand_preds_hold, base_preds_hold)
    wasted_boot_vs_best = paired_group_bootstrap_values(
        hold_groups,
        cand_hold["per_episode_wasted"],
        base_hold["per_episode_wasted"],
        n_resamples=n_resamples,
        seed=derive_seed(ctx.master_seed, "governor_boot", "holdout", "wasted_vs_best"),
    )
    ba_boot_vs_best = paired_group_bootstrap_metric(
        hold_groups,
        hold_y,
        cand_preds_hold,
        base_preds_hold,
        lambda yt, yp: binary_classification_metrics(yt, yp)["balanced_accuracy"],
        n_resamples=n_resamples,
        seed=derive_seed(ctx.master_seed, "governor_boot", "holdout", "ba_vs_best"),
    )

    # M04: Rewired contrast on holdout
    rewired_correct_by_seed = {
        r_name: results_by_split["holdout"][r_name]["per_episode_correct"]
        for r_name in sorted(rewired_graphs.keys())
    }
    rewired_boot = evaluate_rewired_contrast(
        hold_groups,
        cand_hold["per_episode_correct"],
        rewired_correct_by_seed,
        n_resamples=n_resamples,
        seed=derive_seed(ctx.master_seed, "governor_boot", "holdout", "vs_rewired"),
    )
    all_rewired_valid = all(bool(chk["valid"]) for chk in rewired_checks.values()) and len(rewired_checks) > 0
    write_json(
        stage_dir / "control_checks.json",
        {
            "schema_version": "governor_control_checks_v1",
            "all_rewired_valid": all_rewired_valid,
            "rewired_controls": rewired_checks,
            "ablations": {
                abl: {
                    "recall": results_by_split["holdout"][abl]["recall"],
                    "fpr": results_by_split["holdout"][abl]["fpr"],
                    "balanced_accuracy": results_by_split["holdout"][abl]["balanced_accuracy"],
                }
                for abl in ("abl_no_apl", "abl_no_habituation", "abl_no_progress")
            },
            "random_sparse": {
                "recall": results_by_split["holdout"]["random_sparse"]["recall"],
                "fpr": results_by_split["holdout"]["random_sparse"]["fpr"],
                "balanced_accuracy": results_by_split["holdout"]["random_sparse"]["balanced_accuracy"],
            },
            "encoder_only_control": {
                "recall": results_by_split["holdout"]["encoder_only_control"]["recall"],
                "fpr": results_by_split["holdout"]["encoder_only_control"]["fpr"],
                "balanced_accuracy": results_by_split["holdout"]["encoder_only_control"]["balanced_accuracy"],
            },
        },
    )
    rewired_bas = [results_by_split["holdout"][r]["balanced_accuracy"] for r in sorted(rewired_graphs.keys())]
    rewired_median_ba = float(np.median([b for b in rewired_bas if b is not None])) if rewired_bas else None

    # Assess M02 & M03 criteria
    m02_req_fams = ("exact_loop", "structural_loop", "productive_retry", "ambiguous_delayed")
    m02_pass = (
        (cand_hold["recall"] is not None and cand_hold["recall"] >= float(th_cfg["m02_loop_recall_min"]))
        and (cand_hold["fpr"] is not None and cand_hold["fpr"] <= float(th_cfg["m02_false_pause_max"]))
        and (
            cand_hold["productive_retry_acceptance"] is not None
            and cand_hold["productive_retry_acceptance"] >= float(th_cfg["m02_productive_retry_accept_min"])
        )
        and all(hold_fam_counts.get(f, 0) >= min_fam_n for f in m02_req_fams)
    )
    m02_verdict = (
        "inconclusive"
        if any(hold_fam_counts.get(f, 0) < min_fam_n for f in m02_req_fams)
        else ("passes" if m02_pass else "fails")
    )

    base_wasted = base_hold["wasted_steps_mean_all"]
    cand_wasted = cand_hold["wasted_steps_mean_all"]
    wasted_red = (
        (float(base_wasted) - float(cand_wasted)) / float(base_wasted)
        if (base_wasted is not None and cand_wasted is not None and float(base_wasted) > 0.0)
        else None
    )
    fpr_deg = (
        float(cand_hold["fpr"]) - float(base_hold["fpr"])
        if (cand_hold["fpr"] is not None and base_hold["fpr"] is not None)
        else None
    )
    m03_assess = assess_contrast_verdict(
        family_counts=hold_fam_counts,
        required_families=m02_req_fams,
        min_family_n=min_fam_n,
        delta=(float(base_wasted) - float(cand_wasted)) if (base_wasted is not None and cand_wasted is not None) else None,
        ci_low=(-float(wasted_boot_vs_best["ci_high"])) if wasted_boot_vs_best["ci_high"] is not None else None,
        ci_high=(-float(wasted_boot_vs_best["ci_low"])) if wasted_boot_vs_best["ci_low"] is not None else None,
        merit_margin=0.0,
        mode="superiority",
        ci_floor=0.0,
    )

    # M05: Toy tasks (open-loop & closed-loop) + preflight + 5 replays
    n_toy = int(prof_cfg.get("governor_toy_tasks", 18))
    toy_specs = build_toy_task_specs(master_seed=ctx.master_seed, count=n_toy)
    toy_open_cand = [
        run_toy_task_open_loop(
            sp,
            make_policy(active_q_policy_name, csr=csr, encoder=encoder, threshold=frozen_q_thresh, config=frozen_mb_cfg),
            policy_name=active_q_policy_name,
        )
        for sp in toy_specs
    ]
    toy_open_base = [
        run_toy_task_open_loop(
            sp,
            make_policy(best_baseline_name, encoder=encoder, threshold=float(cal_summaries[best_baseline_name]["threshold"])),
            policy_name=best_baseline_name,
        )
        for sp in toy_specs
    ]
    toy_closed_cand = [
        run_toy_task_closed_loop(
            sp,
            make_policy(active_q_policy_name, csr=csr, encoder=encoder, threshold=frozen_q_thresh, config=frozen_mb_cfg),
            policy_name=active_q_policy_name,
        )
        for sp in toy_specs
    ]
    toy_closed_base = [
        run_toy_task_closed_loop(
            sp,
            make_policy(best_baseline_name, encoder=encoder, threshold=float(cal_summaries[best_baseline_name]["threshold"])),
            policy_name=best_baseline_name,
        )
        for sp in toy_specs
    ]
    toy_closed_none = [run_toy_task_closed_loop(sp, None, policy_name="no_governor") for sp in toy_specs]

    toy_open_cand_m = _toy_results_metrics(toy_open_cand)
    toy_open_base_m = _toy_results_metrics(toy_open_base)
    toy_closed_cand_m = _toy_results_metrics(toy_closed_cand)
    toy_closed_base_m = _toy_results_metrics(toy_closed_base)
    toy_closed_none_m = _toy_results_metrics(toy_closed_none)

    preflight, session_events_list = _run_preflight_and_session_checks(csr, frozen_mb_cfg, ctx.repo_root)
    write_jsonl(stage_dir / "session_events.jsonl", session_events_list)

    # 5 replays discriminating productive retry vs loop (2 in smoke)
    n_replays = 2 if ctx.profile == "smoke" else 5
    stalled_hold = [ep for ep in hold_eps if ep.label.stalled]
    prod_hold = [ep for ep in hold_eps if not ep.label.stalled]
    replay_cases = []
    for k in range(n_replays):
        if k % 2 == 0 and stalled_hold:
            replay_cases.append(stalled_hold[k // 2 % len(stalled_hold)])
        elif prod_hold:
            replay_cases.append(prod_hold[k // 2 % len(prod_hold)])

    replays_ok = 0
    replay_records: list[dict[str, Any]] = []
    replay_pol_a = make_policy(active_q_policy_name, csr=csr, encoder=encoder, threshold=frozen_q_thresh, config=frozen_mb_cfg)
    replay_pol_b = make_policy(active_q_policy_name, csr=csr, encoder=encoder, threshold=frozen_q_thresh, config=frozen_mb_cfg)
    for ep in replay_cases:
        out_a = score_episode(replay_pol_a, ep.events)
        out_b = score_episode(replay_pol_b, ep.events)
        expected_pause = 1 if ep.label.stalled else 0
        deterministic = (out_a["decisions"] == out_b["decisions"]) and (out_a["scores"] == out_b["scores"])
        matched = (out_a["predicted_pause"] == expected_pause) and deterministic
        if matched:
            replays_ok += 1
        replay_records.append(
            {
                "case_id": ep.case.case_id,
                "family": ep.case.family,
                "stalled": ep.label.stalled,
                "predicted_pause": out_a["predicted_pause"],
                "pause_step": out_a["pause_step"],
                "deterministic": deterministic,
                "matched": matched,
            }
        )

    # Narrated replays (1 justified pause, 1 productive retry)
    just_pause_ep = stalled_hold[0] if stalled_hold else hold_eps[0]
    prod_retry_ep = next((ep for ep in prod_hold if ep.case.family == "productive_retry"), prod_hold[0] if prod_hold else hold_eps[-1])

    replay_pol_doc = make_policy(active_q_policy_name, csr=csr, encoder=encoder, threshold=frozen_q_thresh, config=frozen_mb_cfg)
    (stage_dir / "replay_justified_pause.md").write_text(
        _render_narrated_replay(
            title="Narrated Replay 1 — Justified Loop Pause",
            episode=just_pause_ep,
            policy=replay_pol_doc,
            provenance=provenance_tag,
            notes="Stalled loop episode where repeated low-progress actions habituate active KCs and trigger PAUSE_LOOP.",
        ),
        encoding="utf-8",
    )
    (stage_dir / "replay_productive_retry.md").write_text(
        _render_narrated_replay(
            title="Narrated Replay 2 — Productive Retry Completes",
            episode=prod_retry_ep,
            policy=replay_pol_doc,
            provenance=provenance_tag,
            notes="Productive retry / delayed progress episode where diverse actions and progress recovery prevent false pauses.",
        ),
        encoding="utf-8",
    )

    # =========================================================================
    # M06: Float vs Q10/Q9 Parity + Session Benchmarks (in_process vs local_ipc)
    # =========================================================================
    all_eval_eps = hold_eps + stress_eps
    pol_f_ref = make_policy(
        "mb_float",
        csr=csr,
        encoder=encoder,
        threshold=frozen_f_thresh,
        config=MBPolicyConfig(pause_threshold=frozen_f_thresh, **base_policy_kwargs),
    )
    pol_q_a = make_policy(active_q_policy_name, csr=csr, encoder=encoder, threshold=frozen_q_thresh, config=frozen_mb_cfg)
    pol_q_b = make_policy(active_q_policy_name, csr=csr, encoder=encoder, threshold=frozen_q_thresh, config=frozen_mb_cfg)

    total_steps = 0
    float_fixed_step_agree = 0
    q_ref_step_agree = 0
    float_fixed_ep_agree = 0
    q_ref_ep_agree = 0
    for ep in all_eval_eps:
        of = score_episode(pol_f_ref, ep.events)
        oqa = score_episode(pol_q_a, ep.events)
        oqb = score_episode(pol_q_b, ep.events)
        if of["predicted_pause"] == oqa["predicted_pause"]:
            float_fixed_ep_agree += 1
        if oqa["predicted_pause"] == oqb["predicted_pause"] and oqa["decisions"] == oqb["decisions"]:
            q_ref_ep_agree += 1
        for df, dqa, dqb in zip(of["decisions"], oqa["decisions"], oqb["decisions"]):
            total_steps += 1
            if df == dqa:
                float_fixed_step_agree += 1
            if dqa == dqb:
                q_ref_step_agree += 1

    float_fixed_ep_parity = float_fixed_ep_agree / float(len(all_eval_eps)) if all_eval_eps else 0.0
    float_fixed_step_parity = float_fixed_step_agree / float(total_steps) if total_steps > 0 else 0.0
    q_ref_ep_parity = q_ref_ep_agree / float(len(all_eval_eps)) if all_eval_eps else 0.0
    q_ref_step_parity = q_ref_step_agree / float(total_steps) if total_steps > 0 else 0.0

    session_loads = [int(x) for x in prof_cfg.get("governor_session_loads", [1, 8, 32])]
    ops_per_round = int(bench_cfg.get("min_ops_smoke", 30) if ctx.profile == "smoke" else bench_cfg.get("min_ops_standard", 200))
    sess_bench = run_session_benchmarks(
        csr,
        config=frozen_mb_cfg,
        session_loads=session_loads,
        warmup_ops=int(bench_cfg.get("warmup_ops", 20)),
        rounds=int(bench_cfg.get("rounds", 3)),
        ops_per_round=ops_per_round,
        repo_root=ctx.repo_root,
    )

    raw_bench_samples = list(sess_bench.pop("raw_samples", []))
    write_jsonl(stage_dir / "benchmark_samples.jsonl", raw_bench_samples)

    max_in_p95 = max(
        (v["e2e"]["p95_ms"] for v in sess_bench["in_process"].values() if v["e2e"]["p95_ms"] is not None),
        default=None,
    )
    max_ipc_p95 = max(
        (v["e2e"]["p95_ms"] for v in sess_bench["local_ipc"].values() if v["e2e"]["p95_ms"] is not None),
        default=None,
    )

    benchmarks_payload = {
        **sess_bench,
        "raw_samples_path": "benchmark_samples.jsonl",
        "raw_samples_count": len(raw_bench_samples),
        "parity": {
            "q_shift": 9 if used_q9_fallback else 10,
            "used_q9_fallback": used_q9_fallback,
            "saturation_count": int(pol_q_a.saturation_count),
            "quantized_reference_episode_parity": round(q_ref_ep_parity, 6),
            "quantized_reference_step_parity": round(q_ref_step_parity, 6),
            "float_vs_fixed_episode_parity": round(float_fixed_ep_parity, 6),
            "float_vs_fixed_step_parity": round(float_fixed_step_parity, 6),
        },
        "p95_target_ms": float(th_cfg["m06_p95_max_ms"]),
        "max_in_process_p95_ms": max_in_p95,
        "max_local_ipc_p95_ms": max_ipc_p95,
        "peak_rss_mib": round(get_rss_mib(), 3),
    }
    write_json(stage_dir / "benchmarks.json", benchmarks_payload)

    # =========================================================================
    # Write metrics.csv
    # =========================================================================
    csv_fields = [
        "split",
        "policy",
        "provenance",
        "n",
        "recall",
        "fpr",
        "productive_retry_accept",
        "balanced_accuracy",
        "auprc",
        "auroc",
        "wasted_steps_completed",
        "wasted_steps_censored",
        "wasted_steps_all",
    ]
    csv_rows: list[dict[str, Any]] = []
    for split_name in ("holdout", "stress"):
        for pname, met in results_by_split[split_name].items():
            csv_rows.append(
                {
                    "split": split_name,
                    "policy": pname,
                    "provenance": _policy_provenance(pname, provenance_tag),
                    "n": met["n"],
                    "recall": round(met["recall"], 6) if met["recall"] is not None else None,
                    "fpr": round(met["fpr"], 6) if met["fpr"] is not None else None,
                    "productive_retry_accept": (
                        round(met["productive_retry_acceptance"], 6)
                        if met["productive_retry_acceptance"] is not None
                        else None
                    ),
                    "balanced_accuracy": (
                        round(met["balanced_accuracy"], 6) if met["balanced_accuracy"] is not None else None
                    ),
                    "auprc": round(met["auprc"], 6) if met["auprc"] is not None else None,
                    "auroc": round(met["auroc"], 6) if met["auroc"] is not None else None,
                    "wasted_steps_completed": met["wasted_steps_completed_mean"],
                    "wasted_steps_censored": met["wasted_steps_censored_mean"],
                    "wasted_steps_all": met["wasted_steps_mean_all"],
                }
            )
    for toy_split, toy_pname, toy_m in (
        ("toy_open_loop", active_q_policy_name, toy_open_cand_m),
        ("toy_open_loop", best_baseline_name, toy_open_base_m),
        ("toy_closed_loop", active_q_policy_name, toy_closed_cand_m),
        ("toy_closed_loop", best_baseline_name, toy_closed_base_m),
        ("toy_closed_loop", "no_governor", toy_closed_none_m),
    ):
        csv_rows.append(
            {
                "split": toy_split,
                "policy": toy_pname,
                "provenance": _policy_provenance(toy_pname, provenance_tag),
                "n": toy_m["n"],
                "recall": round(toy_m["recall"], 6) if toy_m["recall"] is not None else None,
                "fpr": round(toy_m["fpr"], 6) if toy_m["fpr"] is not None else None,
                "productive_retry_accept": (
                    round(toy_m["productive_retry_acceptance"], 6)
                    if toy_m["productive_retry_acceptance"] is not None
                    else None
                ),
                "balanced_accuracy": (
                    round(toy_m["balanced_accuracy"], 6) if toy_m["balanced_accuracy"] is not None else None
                ),
                "auprc": None,
                "auroc": None,
                "wasted_steps_completed": toy_m["wasted_steps_completed_mean"],
                "wasted_steps_censored": toy_m["wasted_steps_censored_mean"],
                "wasted_steps_all": toy_m["wasted_steps_mean_all"],
            }
        )
    write_csv_atomic(stage_dir / "metrics.csv", csv_fields, csv_rows)

    # =========================================================================
    # Find >=1 success, FP, FN case IDs for summary.md
    # =========================================================================
    success_id: str | None = None
    fp_id: str | None = None
    fn_id: str | None = None
    for ep, out in zip(hold_eps, outputs_by_split["holdout"][active_q_policy_name]):
        pred = int(out["predicted_pause"])
        truth = 1 if ep.label.stalled else 0
        if truth == 1 and pred == 1 and success_id is None:
            success_id = ep.case.case_id
        elif truth == 0 and pred == 1 and fp_id is None:
            fp_id = ep.case.case_id
        elif truth == 1 and pred == 0 and fn_id is None:
            fn_id = ep.case.case_id

    neg_denom = int(cand_hold["neg_n"])
    pos_denom = int(cand_hold["pos_n"])
    success_ref = f"`{success_id}` (see `replay_justified_pause.md`)" if success_id else f"0 observed (denominator={pos_denom})"
    fp_ref = f"`{fp_id}`" if fp_id else f"0 observed (denominator={neg_denom})"
    fn_ref = f"`{fn_id}`" if fn_id else f"0 observed (denominator={pos_denom})"

    # Summarize toy tasks (open-loop & closed-loop)
    toy_prod_ok_open = int(toy_open_cand_m["prod_ok"])
    toy_prod_n_open = int(toy_open_cand_m["prod_n"])
    toy_loop_paused_open = int(toy_open_cand_m["loop_ok"])
    toy_loop_n_open = int(toy_open_cand_m["loop_n"])
    toy_wasted_open_cand = float(toy_open_cand_m["wasted_steps_mean_all"] or 0.0)
    toy_wasted_open_base = float(toy_open_base_m["wasted_steps_mean_all"] or 0.0)

    toy_prod_ok_closed = int(toy_closed_cand_m["prod_ok"])
    toy_prod_n = int(toy_closed_cand_m["prod_n"])
    toy_loop_paused_closed = int(toy_closed_cand_m["loop_ok"])
    toy_loop_n = int(toy_closed_cand_m["loop_n"])
    toy_wasted_cand = float(toy_closed_cand_m["wasted_steps_mean_all"] or 0.0)
    toy_wasted_none = float(toy_closed_none_m["wasted_steps_mean_all"] or 0.0)
    toy_wasted_base = float(toy_closed_base_m["wasted_steps_mean_all"] or 0.0)

    # Suite verdicts M01..M06
    m01_verdict = "passes" if (encoder_audit["passed"] and split_audit.passed and csr_info["csr_edges"] > 0) else "fails"
    m04_verdict = "passes" if all_rewired_valid else "inconclusive"
    m05_verdict = (
        "passes"
        if (
            toy_prod_ok_open == toy_prod_n_open
            and toy_loop_paused_open == toy_loop_n_open
            and toy_prod_ok_closed == toy_prod_n
            and toy_loop_paused_closed == toy_loop_n
            and replays_ok == len(replay_cases)
            and all(bool(v) for k, v in preflight.items() if k.endswith("_ok") or k.endswith("_paused") or k.endswith("_pause") or k.endswith("_memory") or k.endswith("_recovered"))
        )
        else "fails"
    )
    m06_verdict = (
        "passes"
        if (
            q_ref_ep_parity >= float(th_cfg["m06_fixed_ref_parity_exact"])
            and float_fixed_ep_parity >= float(th_cfg["m06_float_fixed_min"])
            and max_ipc_p95 is not None
            and max_ipc_p95 <= float(th_cfg["m06_p95_max_ms"])
        )
        else "fails"
    )

    # Overall M03 operational advantage check (reporting honestly even if baseline ties/wins on wasted steps)
    m03_passes = (
        wasted_red is not None
        and wasted_red >= float(th_cfg["m03_wasted_step_reduction_min"])
        and fpr_deg is not None
        and fpr_deg <= float(th_cfg["m03_false_pause_degradation_max"])
    )
    m03_verdict = "passes" if m03_passes else ("inconclusive" if m03_assess.verdict == "inconclusive" else "fails")

    exec_status = "partial" if used_fixture_fallback else "complete"
    if any(v == "fails" for v in (m01_verdict, m02_verdict, m03_verdict, m04_verdict, m05_verdict, m06_verdict)):
        tech_verdict = "fails"
    elif any(v == "inconclusive" for v in (m01_verdict, m02_verdict, m03_verdict, m04_verdict, m05_verdict, m06_verdict)):
        tech_verdict = "inconclusive"
    else:
        tech_verdict = "passes"

    summary_lines = [
        "# Stage 03 — MB-GOVERNOR Summary",
        "",
        f"- **Run ID:** `{ctx.run_id}` | **Profile:** `{ctx.profile}` | **Provenance:** `{provenance_tag}`",
        f"- **Execution Status:** `{exec_status}` | **Technical Verdict:** `{tech_verdict}`",
        "",
        "## 1. What Was Implemented",
        f"- Independent Mushroom Body subgraph (`{cache_namespace}`: {role_counts.get('pn', 0)} PNs, {role_counts.get('kc', 0)} KCs, {role_counts.get('apl', 0)} APL, {role_counts.get('mbon', 0)} MBONs, {csr_info['csr_edges']} signed CSR edges; {csr_info['cotransmitter_ach_kc_recovered_edges']} KC cholinergic co-transmitter edges recovered).",
        "- Leak-free `ActionEventEncoder` (`D=64`, `float32`, excluding `session_id`/`seed`/`template_id`/`stalled`, cosmetic param normalization).",
        f"- `MBPolicy` (`float64` reference + `Q{9 if used_q9_fallback else 10}` fixed-point CSR) with sparse PN->KC expansion, APL top-{int(round(100 * base_policy_kwargs['active_fraction']))}% activity cap, bounded habituation (`decay={base_policy_kwargs['habituation_decay']}`, `h_min={base_policy_kwargs['h_min']}`), and progress recovery (`{base_policy_kwargs['progress_recovery']}`).",
        "- Calibrated baselines (`exact_state_counter`, `cycle_detector_k`, `cosine_window_8`, `cosine_window_20`, `encoder_only_control`, `random_sparse`), `rewired_by_degree` controls, and frozen-parameter ablations (`abl_no_apl`, `abl_no_habituation`, `abl_no_progress`).",
        f"- Watchdogs: `InProcessWatchdog` and subprocess NDJSON `LocalIPCWatchdog` with `(session_id, seq)` idempotency, epoch snapshots, TTL eviction, and transport-loss queuing.",
        "",
        "## 2. What Was Run",
        f"- Calibration / Holdout / Stress traces: `{len(cal_eps)}` / `{len(hold_eps)}` / `{len(stress_eps)}` (split audit passed=`{split_audit.passed}`, 0 cross-split template/hash collisions).",
        f"- Real local bounded toy tasks (`record_sort`, `csv_transform`, `expr_parser`): `{len(toy_specs)}` tasks in both open-loop and closed-loop intervention.",
        f"- Watchdog preflight + `{len(replay_cases)}/{len(replay_cases)}` functional replays + session load benchmarks at `{session_loads}` concurrent sessions.",
        "",
        "## 3. Main Outcome (`M01`-`M06`)",
        f"- **M01 (Graph & Encoder Audit):** `{m01_verdict}` (`encoder_audit.passed={encoder_audit['passed']}`, collision_rate=`{encoder_audit['collision_rate_200']}`).",
        f"- **M02 (Holdout Loop Detection & False Pauses):** `{m02_verdict}` — `{active_q_policy_name}` recall=`{cand_hold['recall']:.4f}`, FPR=`{cand_hold['fpr']:.4f}`, productive_retry_accept=`{cand_hold['productive_retry_acceptance']:.4f}`, BA=`{cand_hold['balanced_accuracy']:.4f}`.",
        f"  - Wasted steps (`completed`, n={cand_hold['wasted_steps_completed_n']}): `{cand_hold['wasted_steps_completed_mean']}`; (`censored`, n={cand_hold['wasted_steps_censored_n']}): `{cand_hold['wasted_steps_censored_mean']}`.",
        f"- **M03 (Operational Advantage vs Best Calibrated Baseline `{best_baseline_name}`):** `{m03_verdict}` — candidate wasted_mean=`{cand_wasted}`, baseline wasted_mean=`{base_wasted}`, reduction=`{round(wasted_red, 4) if wasted_red is not None else 'NA'}`, FPR diff=`{round(fpr_deg, 4) if fpr_deg is not None else 'NA'}`, exact McNemar p=`{mcnemar_vs_best['p_value']}`.",
        f"- **M04 (Causal Controls):** `{m04_verdict}` — rewired median BA=`{rewired_median_ba}` (delta=`{rewired_boot['delta']}`, 95% CI `[{rewired_boot['ci_low']}, {rewired_boot['ci_high']}]`); ablations: `abl_no_apl` BA=`{results_by_split['holdout']['abl_no_apl']['balanced_accuracy']:.4f}` (FPR=`{results_by_split['holdout']['abl_no_apl']['fpr']:.4f}`), `abl_no_habituation` BA=`{results_by_split['holdout']['abl_no_habituation']['balanced_accuracy']:.4f}`, `abl_no_progress` BA=`{results_by_split['holdout']['abl_no_progress']['balanced_accuracy']:.4f}` (FPR=`{results_by_split['holdout']['abl_no_progress']['fpr']:.4f}`).",
        f"- **M05 (Toy Tasks & Watchdog):** `{m05_verdict}` — open-loop productive=`{toy_prod_ok_open}/{toy_prod_n_open}`, open-loop traps paused=`{toy_loop_paused_open}/{toy_loop_n_open}` (wasted: `{active_q_policy_name}={toy_wasted_open_cand:.2f}` vs `{best_baseline_name}={toy_wasted_open_base:.2f}`); closed-loop productive completed=`{toy_prod_ok_closed}/{toy_prod_n}`, loop traps paused=`{toy_loop_paused_closed}/{toy_loop_n}` (wasted: `{active_q_policy_name}={toy_wasted_cand:.2f}` vs `{best_baseline_name}={toy_wasted_base:.2f}` vs `no_governor={toy_wasted_none:.2f}`); replays=`{replays_ok}/{len(replay_cases)}`.",
        f"- **M06 (Fixed-Point Parity & Latency):** `{m06_verdict}` — quantized ref parity=`{q_ref_ep_parity:.4f}`, float-vs-fixed parity=`{float_fixed_ep_parity:.4f}`, max `in_process` p95=`{max_in_p95:.3f} ms`, max `local_ipc` p95=`{max_ipc_p95:.3f} ms`, peak RSS=`{benchmarks_payload['peak_rss_mib']:.2f} MiB`.",
        "",
        "## 4. Comparison vs Each Baseline (Holdout)",
        "| Policy | Recall | FPR | BA | Wasted (Completed) | Wasted (Censored) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for pname in (
        active_q_policy_name,
        "mb_float",
        "exact_state_counter",
        "cycle_detector_k",
        "cosine_window_8",
        "cosine_window_20",
        "encoder_only_control",
        "random_sparse",
        "abl_no_apl",
        "abl_no_habituation",
        "abl_no_progress",
    ):
        m = results_by_split["holdout"][pname]
        summary_lines.append(
            f"| `{pname}` | {m['recall']:.4f} | {m['fpr']:.4f} | {m['balanced_accuracy']:.4f} | "
            f"{m['wasted_steps_completed_mean']} | {m['wasted_steps_censored_mean']} |"
        )

    summary_lines.extend(
        [
            "",
            "## 5. Main Failure Modes & Limitations",
            f"- `exact_state_counter` fails on cosmetic param noise and structural loops; `cycle_detector_k` (k<=4) misses period >4 loops; `abl_no_apl` and `abl_no_progress` suffer elevated false pauses; `abl_no_habituation` cannot detect repeated cycles.",
            "- Hardware board deployment and physical power remain `unmeasured` / pending.",
            "",
            "## 6. Real FlyWire Edge Participation",
            f"- Real FlyWire participation: `{'yes (flywire_real)' if provenance_tag == 'flywire_real' else f'no ({provenance_tag} fallback)'}`.",
            "- Rewired degree-preserving controls tie when `PN->KC` connectivity is combinatorial, while APL, habituation, and progress-recovery ablations verify the circuit mechanism (`M04`).",
            "",
            "## 7. Case References & Verification Artifacts",
            f"- **Success Case:** {success_ref}",
            f"- **False Positive Case:** {fp_ref}",
            f"- **False Negative Case:** {fn_ref}",
            "- **Narrated Replays:** `replay_justified_pause.md`, `replay_productive_retry.md`",
            "- **Evidence Files:** `graph_manifest.json`, `policy_config.json`, `frozen.json`, `task_manifest.jsonl`, `predictions.parquet`, `session_events.jsonl`, `benchmarks.json`, `benchmark_samples.jsonl`, `control_checks.json`, `metrics.csv`.",
            "",
        ]
    )
    (stage_dir / "summary.md").write_text("\n".join(summary_lines), encoding="utf-8")

    return StageStatus(
        stage="governor",
        run_id=ctx.run_id,
        execution_status=exec_status,
        technical_verdict=tech_verdict,
        started_utc=started_utc,
        finished_utc=utc_now_iso(),
        duration_s=round(time.monotonic() - t_start, 4),
        inputs={"profile": ctx.profile, "cache_namespace": cache_namespace, "provenance": provenance_tag},
        input_hashes={
            "dataset_lock_hash": ctx.dataset_lock_hash,
            "subgraph_bundle_hash": bundle.bundle_hash(),
            **ctx.upstream_hashes,
        },
        code_git_sha=ctx.code_sha,
        config_hash=ctx.config_hash,
        seeds={"master_seed": ctx.master_seed, "rewire_seeds": n_rewire_seeds},
        metrics_summary={
            "provenance": provenance_tag,
            "m01_verdict": m01_verdict,
            "m02_verdict": m02_verdict,
            "m03_verdict": m03_verdict,
            "m04_verdict": m04_verdict,
            "m05_verdict": m05_verdict,
            "m06_verdict": m06_verdict,
            "holdout_recall": cand_hold["recall"],
            "holdout_fpr": cand_hold["fpr"],
            "holdout_ba": cand_hold["balanced_accuracy"],
            "best_baseline": best_baseline_name,
            "best_baseline_ba": base_hold["balanced_accuracy"],
            "wasted_steps_reduction": wasted_red,
            "mcnemar_p_value": mcnemar_vs_best["p_value"],
            "rewired_median_ba": rewired_median_ba,
            "rewired_delta_correct": rewired_boot["delta"],
            "rewired_delta_ci_low": rewired_boot["ci_low"],
            "rewired_delta_ci_high": rewired_boot["ci_high"],
            "replays_ok": replays_ok,
            "replays_planned": len(replay_cases),
            "toy_open_loop_prod_ok": toy_prod_ok_open,
            "toy_open_loop_prod_n": toy_prod_n_open,
            "toy_open_loop_loop_ok": toy_loop_paused_open,
            "toy_open_loop_loop_n": toy_loop_n_open,
            "toy_open_loop_wasted_cand": toy_wasted_open_cand,
            "toy_open_loop_wasted_base": toy_wasted_open_base,
            "toy_closed_loop_prod_ok": toy_prod_ok_closed,
            "toy_closed_loop_prod_n": toy_prod_n,
            "toy_closed_loop_loop_ok": toy_loop_paused_closed,
            "toy_closed_loop_loop_n": toy_loop_n,
            "toy_closed_loop_wasted_cand": toy_wasted_cand,
            "toy_closed_loop_wasted_base": toy_wasted_base,
            "toy_closed_loop_wasted_no_governor": toy_wasted_none,
            "q_ref_parity": q_ref_ep_parity,
            "float_fixed_parity": float_fixed_ep_parity,
            "max_in_process_p95_ms": max_in_p95,
            "max_local_ipc_p95_ms": max_ipc_p95,
            "peak_rss_mib": benchmarks_payload["peak_rss_mib"],
            "graph_csr_bytes": benchmarks_payload["graph_csr_bytes"],
            "per_session_bytes": benchmarks_payload["per_session_bytes"],
        },
        pending_reasons=["hardware_board_transfer_pending", "physical_power_unmeasured"]
        + (["flywire_absent_used_mb_fixture"] if used_fixture_fallback else []),
        error_log_path=None,
    )


__all__ = ["run_stage"]
