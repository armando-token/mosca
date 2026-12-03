"""Scorecard evaluation, 3-part Recommendation Gate, 0-4 NA-preserving rubric, and +/-5% sensitivity."""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path
from typing import Any

from mosca.artifacts import CorruptArtifactError, read_json

RUBRIC_AXES: tuple[str, ...] = (
    "quality",
    "wiring",
    "stability",
    "reconstruction",
    "mac_cost",
)

DEFAULT_RUBRIC_WEIGHTS: dict[str, float] = {
    "quality": 0.30,
    "wiring": 0.25,
    "stability": 0.20,
    "reconstruction": 0.15,
    "mac_cost": 0.10,
}

SENSITIVITY_AXES_DEFAULT: tuple[str, ...] = ("quality", "wiring", "stability")

PROJECT_ORDER: tuple[str, ...] = ("factory", "wake", "governor")
PROJECT_DISPLAY_NAMES: dict[str, str] = {
    "factory": "CONNECTOME-FACTORY",
    "wake": "DROSOPHILA-WAKE",
    "governor": "MB-GOVERNOR",
}


# ---------------------------------------------------------------------------
# Safe Artifact Readers (never fabricate numbers on missing/corrupt files)
# ---------------------------------------------------------------------------


def _safe_read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return read_json(path)
    except (CorruptArtifactError, OSError, ValueError):
        return None


def _safe_read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    try:
        with open(path, "r", encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))
    except OSError:
        return []


def _safe_read_text(path: Path) -> str | None:
    if not path.is_file():
        return None
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None


def _to_float(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    s = str(val).strip()
    if not s or s.upper() in {"NA", "NAN", "NONE", "NULL", "INF", "-INF"}:
        return None
    try:
        f = float(s)
        return f if math.isfinite(f) else None
    except ValueError:
        return None


def _to_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return int(val)
    f = _to_float(val)
    if f is None:
        return None
    return int(round(f))


def _extract_case_line(summary_text: str | None, prefixes: tuple[str, ...]) -> str | None:
    if not summary_text:
        return None
    for line in summary_text.splitlines():
        stripped = line.strip()
        for pref in prefixes:
            if pref in stripped:
                part = stripped.split(pref, 1)[1].strip()
                # Clean leading markdown formatting
                part = part.lstrip(":").strip().strip("*").strip()
                if part.startswith("`") and part.endswith("`") and part.count("`") == 2:
                    part = part[1:-1]
                return part
    return None


def _parse_ci_from_line(summary_text: str | None, marker: str) -> tuple[float | None, float | None]:
    if not summary_text:
        return None, None
    for line in summary_text.splitlines():
        if marker in line:
            m = re.search(r"CI\s*`?\[([^\],]+),\s*([^\]]+)\]`?", line)
            if m:
                return _to_float(m.group(1)), _to_float(m.group(2))
    return None, None


def _find_csv_row(
    rows: list[dict[str, str]],
    *,
    split: str,
    policy: str,
    family: str | None = None,
) -> dict[str, str] | None:
    for r in rows:
        if r.get("split") == split and r.get("policy") == policy:
            if family is None or r.get("family") == family:
                return r
    return None


# ---------------------------------------------------------------------------
# Stage Evidence Extractors
# ---------------------------------------------------------------------------


def extract_factory_evidence(run_dir: Path) -> dict[str, Any]:
    """Read `01_factory/` artifacts without fabricating missing metrics."""
    sdir = run_dir / "01_factory"
    stage = _safe_read_json(sdir / "stage.json")
    gm = _safe_read_json(sdir / "graph_manifest.json")
    ctrl = _safe_read_json(sdir / "control_checks.json")
    parity = _safe_read_json(sdir / "parity.json")
    bench = _safe_read_json(sdir / "benchmark.json")
    m_rows = _safe_read_csv(sdir / "metrics.csv")
    summary_txt = _safe_read_text(sdir / "summary.md")

    exec_status = (stage or {}).get("execution_status", "missing")
    tech_verdict = (stage or {}).get("technical_verdict", "untested")
    ms = (stage or {}).get("metrics_summary") or {}
    suite_verdicts = dict(ms.get("suite_verdicts") or {})
    f02_ms = dict(ms.get("f02_level_b_holdout") or {})
    f03_ms = dict(ms.get("f03_rewired_contrast") or {})
    f04_ms = dict(ms.get("f04_baseline_contrast") or {})
    f05_ms = dict(ms.get("f05_parity") or {})
    f06_ms = dict(ms.get("f06_benchmark") or {})

    has_flywire = bool((gm or {}).get("has_flywire_data", False))
    primary_subgraph = (gm or {}).get("primary_subgraph") or ((stage or {}).get("inputs") or {}).get("primary_subgraph")
    provenance = (gm or {}).get("primary_provenance") or ((stage or {}).get("inputs") or {}).get("primary_provenance")

    subgraphs_info = (gm or {}).get("subgraphs") or {}
    pri_sub_info = subgraphs_info.get(primary_subgraph or "", {})
    n_nodes = _to_int(pri_sub_info.get("n_nodes"))
    n_edges = _to_int(pri_sub_info.get("n_edges"))

    primary_policy_lbl = "flywire" if has_flywire else "visual_fixture"
    pri_csv = _find_csv_row(m_rows, split="level_b_holdout", policy=primary_policy_lbl, family="ALL")

    holdout_ba = _to_float(f02_ms.get("balanced_accuracy"))
    if holdout_ba is None and pri_csv:
        holdout_ba = _to_float(pri_csv.get("balanced_accuracy"))
    holdout_recall = _to_float(f02_ms.get("recall"))
    if holdout_recall is None and pri_csv:
        holdout_recall = _to_float(pri_csv.get("recall"))
    holdout_fpr = _to_float(f02_ms.get("fpr"))
    if holdout_fpr is None and pri_csv:
        holdout_fpr = _to_float(pri_csv.get("fpr"))
    holdout_n = _to_int(f02_ms.get("n")) or (_to_int(pri_csv.get("n")) if pri_csv else None)

    best_base_name = f04_ms.get("best_baseline")
    best_base_ba = _to_float(f04_ms.get("best_baseline_ba"))
    delta_vs_base = _to_float(f04_ms.get("delta_ba"))
    mcnemar_p = _to_float(f04_ms.get("mcnemar_p_value"))
    f04_verdict = f04_ms.get("verdict") or suite_verdicts.get("F04")

    # Compute rewired median BA from metrics.csv if available
    rewired_bas = [
        _to_float(r.get("balanced_accuracy"))
        for r in m_rows
        if r.get("split") == "level_b_holdout"
        and r.get("family") == "ALL"
        and str(r.get("policy", "")).startswith("rewired_by_layer:")
    ]
    rewired_bas_valid = sorted(x for x in rewired_bas if x is not None)
    if rewired_bas_valid:
        mid = len(rewired_bas_valid) // 2
        rewired_median_ba = (
            rewired_bas_valid[mid]
            if len(rewired_bas_valid) % 2 == 1
            else 0.5 * (rewired_bas_valid[mid - 1] + rewired_bas_valid[mid])
        )
    else:
        rewired_median_ba = None

    f03_delta_ba = _to_float(f03_ms.get("delta_ba"))
    f03_ci_low = _to_float(f03_ms.get("ci_low"))
    f03_ci_high = _to_float(f03_ms.get("ci_high"))
    f03_verdict = f03_ms.get("verdict") or suite_verdicts.get("F03")

    # Mechanism ablations from metrics.csv
    inh_row = _find_csv_row(m_rows, split="level_b_holdout", policy="inhibition_ablation", family="ALL")
    shuf_row = _find_csv_row(m_rows, split="level_b_holdout", policy="weights_shuffled", family="ALL")
    spat_row = _find_csv_row(m_rows, split="level_b_holdout", policy="spatial_shuffle", family="ALL")
    inh_ba = _to_float(inh_row.get("balanced_accuracy")) if inh_row else None
    shuf_ba = _to_float(shuf_row.get("balanced_accuracy")) if shuf_row else None
    spat_ba = _to_float(spat_row.get("balanced_accuracy")) if spat_row else None

    ablation_drops = [
        holdout_ba - x
        for x in (inh_ba, shuf_ba, spat_ba)
        if holdout_ba is not None and x is not None
    ]
    max_ablation_drop = max(ablation_drops) if ablation_drops else None

    replays_ok = _to_int((bench or {}).get("replays_ok"))
    if replays_ok is None:
        replays_ok = _to_int(f06_ms.get("replays_ok"))
    replays_planned = _to_int((bench or {}).get("replays_planned"))
    if replays_planned is None:
        replays_planned = _to_int(f06_ms.get("replays_planned"))

    c99_fps = _to_float((bench or {}).get("c99_kernel_fps")) or _to_float(f06_ms.get("c99_kernel_fps"))
    e2e_fps = _to_float((bench or {}).get("e2e_fps")) or _to_float(f06_ms.get("e2e_fps"))
    e2e_p95_ms = _to_float(((bench or {}).get("e2e_latency") or {}).get("p95_ms"))
    kernel_p95_ms = _to_float(((bench or {}).get("kernel_latency") or {}).get("p95_ms"))
    rss_mib = _to_float((bench or {}).get("single_process_ru_maxrss_mib")) or _to_float(
        f06_ms.get("single_process_ru_maxrss_mib")
    )

    c99_parity = _to_float((parity or {}).get("holdout_c99_exact_parity"))
    if c99_parity is None:
        c99_parity = _to_float(f05_ms.get("holdout_c99_exact_parity"))
    float_fixed = _to_float((parity or {}).get("float_vs_fixed_agreement"))
    if float_fixed is None:
        float_fixed = _to_float(f05_ms.get("float_vs_fixed_agreement"))
    sanitizer_ok = (parity or {}).get("sanitizer_passed")
    double_rebuild_ok = ((parity or {}).get("double_rebuild") or {}).get("passed")
    overflow_cnt = _to_int((parity or {}).get("unexpected_overflow_count"))
    if overflow_cnt is None:
        overflow_cnt = _to_int(f05_ms.get("unexpected_overflow_count"))

    all_rewired_valid = (ctrl or {}).get("all_rewired_valid")
    duration_s = _to_float((stage or {}).get("duration_s"))
    pending_reasons = list((stage or {}).get("pending_reasons") or [])
    error_log_path = (stage or {}).get("error_log_path")

    # Case examples
    case_success = _extract_case_line(summary_txt, ("- **Success case:**", "Success case:"))
    case_fp = _extract_case_line(summary_txt, ("- **False Positive case:**", "False Positive case:"))
    case_fn = _extract_case_line(summary_txt, ("- **False Negative case:**", "False Negative case:"))

    shiu_raw = ((gm or {}).get("f01") or {}).get("shiu_glu_inhibitory_changed_edges")
    if isinstance(shiu_raw, dict):
        shiu_by_sub = {str(k): _to_int(v) for k, v in shiu_raw.items()}
        shiu_changed = shiu_by_sub.get(str(primary_subgraph or ""))
        if shiu_changed is None:
            shiu_changed = next((v for v in shiu_by_sub.values() if v is not None), None)
    else:
        shiu_changed = _to_int(shiu_raw)
        shiu_by_sub = {str(primary_subgraph): shiu_changed} if (primary_subgraph and shiu_changed is not None) else {}

    return {
        "project": "factory",
        "display_name": PROJECT_DISPLAY_NAMES["factory"],
        "stage_dir": str(sdir),
        "stage_present": stage is not None,
        "execution_status": exec_status,
        "technical_verdict": tech_verdict,
        "duration_s": duration_s,
        "provenance": provenance,
        "has_flywire_data": has_flywire,
        "primary_subgraph": primary_subgraph,
        "n_nodes": n_nodes,
        "n_edges": n_edges,
        "suite_verdicts": suite_verdicts,
        "holdout_n": holdout_n,
        "holdout_ba": holdout_ba,
        "holdout_recall": holdout_recall,
        "holdout_fpr": holdout_fpr,
        "best_baseline_name": best_base_name,
        "best_baseline_ba": best_base_ba,
        "delta_vs_baseline_ba": delta_vs_base,
        "mcnemar_p_value": mcnemar_p,
        "f04_verdict": f04_verdict,
        "rewired_median_ba": rewired_median_ba,
        "f03_delta_ba": f03_delta_ba,
        "f03_ci_low": f03_ci_low,
        "f03_ci_high": f03_ci_high,
        "f03_verdict": f03_verdict,
        "all_rewired_valid": all_rewired_valid,
        "ablation_bas": {
            "inhibition_ablation": inh_ba,
            "weights_shuffled": shuf_ba,
            "spatial_shuffle": spat_ba,
        },
        "max_ablation_drop": max_ablation_drop,
        "c99_exact_parity": c99_parity,
        "float_vs_fixed_agreement": float_fixed,
        "unexpected_overflow_count": overflow_cnt,
        "sanitizer_passed": sanitizer_ok,
        "double_rebuild_passed": double_rebuild_ok,
        "replays_ok": replays_ok,
        "replays_planned": replays_planned,
        "c99_kernel_fps": c99_fps,
        "e2e_fps": e2e_fps,
        "e2e_p95_ms": e2e_p95_ms,
        "kernel_p95_ms": kernel_p95_ms,
        "rss_mib": rss_mib,
        "power_watts": "unmeasured",
        "shiu_glu_changed_edges": shiu_changed,
        "shiu_glu_changed_edges_by_subgraph": shiu_by_sub,
        "shiu_conclusions_changed": ((gm or {}).get("f01") or {}).get("conclusions_changed_under_shiu_glu"),
        "pending_reasons": pending_reasons,
        "error_log_path": error_log_path,
        "case_examples": {
            "success": case_success or ("NA (stage missing or blocked)" if stage is None or exec_status == "blocked" else "NA"),
            "false_positive": case_fp or ("NA (stage missing or blocked)" if stage is None or exec_status == "blocked" else "NA"),
            "false_negative": case_fn or ("NA (stage missing or blocked)" if stage is None or exec_status == "blocked" else "NA"),
        },
        "dependencies": ["flywire-lite", "clang_c99"],
        "input_hashes": dict((stage or {}).get("input_hashes") or {}),
    }


def extract_wake_evidence(run_dir: Path) -> dict[str, Any]:
    """Read `02_wake/` artifacts without fabricating missing metrics."""
    sdir = run_dir / "02_wake"
    stage = _safe_read_json(sdir / "stage.json")
    gm = _safe_read_json(sdir / "graph_manifest.json")
    dep_ref = _safe_read_json(sdir / "dependency_reflex.json")
    blat = _safe_read_json(sdir / "backend_latency.json")
    compass = _safe_read_json(sdir / "compass_metrics.json")
    w_rows = _safe_read_csv(sdir / "wake_metrics.csv")
    summary_txt = _safe_read_text(sdir / "summary.md")

    exec_status = (stage or {}).get("execution_status", "missing")
    tech_verdict = (stage or {}).get("technical_verdict", "untested")
    ms = (stage or {}).get("metrics_summary") or {}
    mb_info = (gm or {}).get("mb_wake") or {}

    provenance = mb_info.get("provenance") or ((stage or {}).get("inputs") or {}).get("mb_provenance")
    has_flywire = provenance in {"flywire_real", "mixed"}
    n_nodes = _to_int(mb_info.get("csr_nodes"))
    n_edges = _to_int(mb_info.get("csr_edges"))

    mb_csv = _find_csv_row(w_rows, split="holdout", policy="mb_flywire")
    cos_csv = _find_csv_row(w_rows, split="holdout", policy="cosine_memory")
    rew_csv = _find_csv_row(w_rows, split="holdout", policy="rewired_by_degree_median")
    no_hab_csv = _find_csv_row(w_rows, split="holdout", policy="no_habituation")
    no_apl_csv = _find_csv_row(w_rows, split="holdout", policy="no_apl")
    rand_csv = _find_csv_row(w_rows, split="holdout", policy="random_sparse")

    useful_cov = _to_float(ms.get("w01_useful_coverage"))
    if useful_cov is None and mb_csv:
        useful_cov = _to_float(mb_csv.get("useful_coverage"))
    cos_cov = _to_float(ms.get("w01_cosine_coverage"))
    if cos_cov is None and cos_csv:
        cos_cov = _to_float(cos_csv.get("useful_coverage"))
    call_red = _to_float(ms.get("w01_call_reduction_vs_cosine"))
    if call_red is None and mb_csv and cos_csv:
        mb_req = _to_float(mb_csv.get("requests_issued"))
        cos_req = _to_float(cos_csv.get("requests_issued"))
        if mb_req is not None and cos_req is not None and cos_req > 0:
            call_red = 1.0 - (mb_req / cos_req)

    mb_reqs = _to_int(mb_csv.get("requests_issued")) if mb_csv else None
    cos_reqs = _to_int(cos_csv.get("requests_issued")) if cos_csv else None
    fw_per_sess = _to_float(mb_csv.get("false_wakes_per_session")) if mb_csv else None
    fw_per_min = _to_float(mb_csv.get("false_wakes_per_min")) if mb_csv else None
    cos_fw_per_min = _to_float(cos_csv.get("false_wakes_per_min")) if cos_csv else None
    n_sessions_ho = _to_int(mb_csv.get("n_sessions")) if mb_csv else None
    novel_total_ho = _to_int(mb_csv.get("novel_total")) if mb_csv else None

    w01_cov_ci_low, w01_cov_ci_high = _parse_ci_from_line(summary_txt, "W01` vs `cosine_memory`")
    w02_rew_ci_low, w02_rew_ci_high = _parse_ci_from_line(summary_txt, "W02` vs `rewired_by_degree`")

    rewired_cov = _to_float(rew_csv.get("useful_coverage")) if rew_csv else None
    rewired_reqs = _to_int(rew_csv.get("requests_issued")) if rew_csv else None
    w02_rewired_delta_cov = _to_float(ms.get("w02_rewired_delta_cov"))
    if w02_rewired_delta_cov is None and useful_cov is not None and rewired_cov is not None:
        w02_rewired_delta_cov = useful_cov - rewired_cov
    w02_rewired_call_red = (
        (1.0 - mb_reqs / rewired_reqs)
        if (mb_reqs is not None and rewired_reqs is not None and rewired_reqs > 0)
        else None
    )

    rew_checks = mb_info.get("rewired_by_degree_checks") or []
    all_rewired_valid = bool(rew_checks) and all(bool(c.get("valid")) for c in rew_checks)

    no_hab_cov = _to_float(no_hab_csv.get("useful_coverage")) if no_hab_csv else None
    no_hab_fw_min = _to_float(no_hab_csv.get("false_wakes_per_min")) if no_hab_csv else None
    no_apl_cov = _to_float(no_apl_csv.get("useful_coverage")) if no_apl_csv else None
    no_apl_fw_min = _to_float(no_apl_csv.get("false_wakes_per_min")) if no_apl_csv else None
    rand_cov = _to_float(rand_csv.get("useful_coverage")) if rand_csv else None

    # Sensitivity across ablations (either coverage drop or false-wake surge)
    ablation_effects: list[float] = []
    if useful_cov is not None:
        for alt_cov in (no_hab_cov, no_apl_cov):
            if alt_cov is not None:
                ablation_effects.append(abs(useful_cov - alt_cov))
    if fw_per_min is not None:
        for alt_fw in (no_hab_fw_min, no_apl_fw_min):
            if alt_fw is not None and alt_fw > fw_per_min:
                # Normalize false-wake delta relative to max(1.0, alt_fw)
                ablation_effects.append((alt_fw - fw_per_min) / max(1.0, alt_fw))
    max_ablation_effect = max(ablation_effects) if ablation_effects else None

    w03 = (blat or {}).get("w03_reflex_under_load") or {}
    w04 = (blat or {}).get("w04_fault_injection") or {}
    w05 = (blat or {}).get("w05_local_vlm") or {}
    rep_info = (blat or {}).get("replays") or {}

    lost_alerts = _to_int(w03.get("lost_alerts"))
    if lost_alerts is None:
        lost_alerts = _to_int(ms.get("w03_lost_alerts"))
    p95_alone_ms = _to_float(w03.get("p95_alone_ms"))
    p95_under_load_ms = _to_float(w03.get("p95_under_load_ms"))
    p95_ratio = _to_float(w03.get("p95_ratio"))
    if p95_ratio is None:
        p95_ratio = _to_float(ms.get("w03_p95_ratio"))
    w03_passed = w03.get("passed")
    if w03_passed is None:
        w03_passed = ms.get("w03_passed")
    w04_passed = w04.get("passed")
    if w04_passed is None:
        w04_passed = ms.get("w04_passed")
    w05_status = w05.get("status") or ms.get("w05_status") or "untested"

    replays_planned = _to_int(rep_info.get("n_replays"))
    replays_identical = rep_info.get("identical")
    if replays_identical is None:
        replays_identical = ms.get("replays_identical")
    replays_ok = (replays_planned if replays_identical else 0) if replays_planned is not None else None

    rss_mib = _to_float((blat or {}).get("rss_mib"))
    cx_mae = _to_float(ms.get("w06_mae_deg"))
    if cx_mae is None and compass:
        cx_mae = _to_float(((compass.get("policies") or {}).get("ring_attractor_constructed") or {}).get("circular_mae_deg"))
    cx_reloc_s = _to_float(ms.get("w06_reloc_s"))
    if cx_reloc_s is None and compass:
        cx_reloc_s = _to_float(((compass.get("policies") or {}).get("ring_attractor_constructed") or {}).get("relocalization_time_s"))

    duration_s = _to_float((stage or {}).get("duration_s"))
    pending_reasons = list((stage or {}).get("pending_reasons") or [])
    error_log_path = (stage or {}).get("error_log_path")

    case_success = _extract_case_line(summary_txt, ("- **Success (TP):**", "Success (TP):"))
    case_fp = _extract_case_line(summary_txt, ("- **False Positive (FP):**", "False Positive (FP):"))
    case_fn = _extract_case_line(summary_txt, ("- **False Negative (FN):**", "False Negative (FN):"))

    return {
        "project": "wake",
        "display_name": PROJECT_DISPLAY_NAMES["wake"],
        "stage_dir": str(sdir),
        "stage_present": stage is not None,
        "execution_status": exec_status,
        "technical_verdict": tech_verdict,
        "duration_s": duration_s,
        "provenance": provenance,
        "has_flywire_data": has_flywire,
        "primary_subgraph": mb_info.get("subgraph_name"),
        "primary_side": mb_info.get("primary_side"),
        "n_nodes": n_nodes,
        "n_edges": n_edges,
        "n_sessions_holdout": n_sessions_ho,
        "novel_total_holdout": novel_total_ho,
        "useful_coverage": useful_cov,
        "cosine_coverage": cos_cov,
        "cov_delta_vs_cosine": (useful_cov - cos_cov) if (useful_cov is not None and cos_cov is not None) else None,
        "w01_cov_ci_low": w01_cov_ci_low,
        "w01_cov_ci_high": w01_cov_ci_high,
        "mb_requests": mb_reqs,
        "cosine_requests": cos_reqs,
        "call_reduction_vs_cosine": call_red,
        "false_wakes_per_session": fw_per_sess,
        "false_wakes_per_min": fw_per_min,
        "cosine_false_wakes_per_min": cos_fw_per_min,
        "w01_passed": ms.get("w01_passed"),
        "rewired_coverage": rewired_cov,
        "rewired_requests": rewired_reqs,
        "w02_rewired_delta_cov": w02_rewired_delta_cov,
        "w02_rewired_call_reduction": w02_rewired_call_red,
        "w02_rewired_ci_low": w02_rew_ci_low,
        "w02_rewired_ci_high": w02_rew_ci_high,
        "all_rewired_valid": all_rewired_valid,
        "ablation_metrics": {
            "no_habituation_cov": no_hab_cov,
            "no_habituation_fw_min": no_hab_fw_min,
            "no_apl_cov": no_apl_cov,
            "no_apl_fw_min": no_apl_fw_min,
            "random_sparse_cov": rand_cov,
        },
        "max_ablation_effect": max_ablation_effect,
        "w03_lost_alerts": lost_alerts,
        "w03_p95_alone_ms": p95_alone_ms,
        "w03_p95_under_load_ms": p95_under_load_ms,
        "w03_p95_ratio": p95_ratio,
        "w03_passed": w03_passed,
        "w04_passed": w04_passed,
        "w05_status": w05_status,
        "enable_local_vlm": bool(((stage or {}).get("inputs") or {}).get("enable_local_vlm", False)),
        "w06_mae_deg": cx_mae,
        "w06_reloc_s": cx_reloc_s,
        "w06_connectomic_claims_valid": (compass or {}).get("connectomic_claims_valid"),
        "replays_ok": replays_ok,
        "replays_planned": replays_planned,
        "replays_identical": replays_identical,
        "rss_mib": rss_mib,
        "power_watts": (blat or {}).get("power_watts", "unmeasured"),
        "reflex_dependency": dep_ref or {},
        "projection_seed_sensitivity": (
            (blat or {}).get("projection_seed_sensitivity")
            or (gm or {}).get("projection_seed_sensitivity")
            or ms.get("projection_seed_sensitivity")
            or {}
        ),
        "pending_reasons": pending_reasons,
        "error_log_path": error_log_path,
        "case_examples": {
            "success": case_success or ("NA (stage missing or blocked)" if stage is None or exec_status == "blocked" else "NA"),
            "false_positive": case_fp or ("NA (stage missing or blocked)" if stage is None or exec_status == "blocked" else "NA"),
            "false_negative": case_fn or ("NA (stage missing or blocked)" if stage is None or exec_status == "blocked" else "NA"),
        },
        "dependencies": ["flywire-lite", "01_factory/shared_reflex.json (fallback_capable)", "stub_wallclock"],
        "input_hashes": dict((stage or {}).get("input_hashes") or {}),
    }


def extract_governor_evidence(run_dir: Path) -> dict[str, Any]:
    """Read `03_governor/` artifacts without fabricating missing metrics."""
    sdir = run_dir / "03_governor"
    stage = _safe_read_json(sdir / "stage.json")
    gm = _safe_read_json(sdir / "graph_manifest.json")
    ctrl = _safe_read_json(sdir / "control_checks.json")
    bench = _safe_read_json(sdir / "benchmarks.json")
    g_rows = _safe_read_csv(sdir / "metrics.csv")
    summary_txt = _safe_read_text(sdir / "summary.md")

    exec_status = (stage or {}).get("execution_status", "missing")
    tech_verdict = (stage or {}).get("technical_verdict", "untested")
    ms = (stage or {}).get("metrics_summary") or {}

    provenance = ms.get("provenance") or (gm or {}).get("provenance") or ((stage or {}).get("inputs") or {}).get("provenance")
    has_flywire = provenance in {"flywire_real", "mixed"}
    csr_info = (gm or {}).get("csr_info") or {}
    n_nodes = _to_int(csr_info.get("csr_nodes"))
    n_edges = _to_int(csr_info.get("csr_edges"))

    q_shift = _to_int(((bench or {}).get("parity") or {}).get("q_shift")) or 10
    cand_policy = f"mb_q{q_shift}"
    cand_csv = _find_csv_row(g_rows, split="holdout", policy=cand_policy) or _find_csv_row(
        g_rows, split="holdout", policy="mb_q10"
    )
    best_base_name = ms.get("best_baseline")
    base_csv = _find_csv_row(g_rows, split="holdout", policy=str(best_base_name)) if best_base_name else None

    holdout_n = _to_int(cand_csv.get("n")) if cand_csv else None
    holdout_recall = _to_float(ms.get("holdout_recall"))
    if holdout_recall is None and cand_csv:
        holdout_recall = _to_float(cand_csv.get("recall"))
    holdout_fpr = _to_float(ms.get("holdout_fpr"))
    if holdout_fpr is None and cand_csv:
        holdout_fpr = _to_float(cand_csv.get("fpr"))
    holdout_ba = _to_float(ms.get("holdout_ba"))
    if holdout_ba is None and cand_csv:
        holdout_ba = _to_float(cand_csv.get("balanced_accuracy"))
    prod_retry_accept = _to_float(cand_csv.get("productive_retry_accept")) if cand_csv else (
        (1.0 - holdout_fpr) if holdout_fpr is not None else None
    )

    best_base_ba = _to_float(ms.get("best_baseline_ba"))
    if best_base_ba is None and base_csv:
        best_base_ba = _to_float(base_csv.get("balanced_accuracy"))
    cand_wasted_all = _to_float(cand_csv.get("wasted_steps_all")) if cand_csv else None
    base_wasted_all = _to_float(base_csv.get("wasted_steps_all")) if base_csv else None
    cand_wasted_comp = _to_float(cand_csv.get("wasted_steps_completed")) if cand_csv else None
    cand_wasted_cens = _to_float(cand_csv.get("wasted_steps_censored")) if cand_csv else None

    wasted_red = _to_float(ms.get("wasted_steps_reduction"))
    mcnemar_p = _to_float(ms.get("mcnemar_p_value"))
    base_fpr = _to_float(base_csv.get("fpr")) if base_csv else None
    fpr_diff = (holdout_fpr - base_fpr) if (holdout_fpr is not None and base_fpr is not None) else None

    rewired_median_ba = _to_float(ms.get("rewired_median_ba"))
    rewired_delta_correct = _to_float(ms.get("rewired_delta_correct"))
    rewired_ci_low = _to_float(ms.get("rewired_delta_ci_low"))
    rewired_ci_high = _to_float(ms.get("rewired_delta_ci_high"))
    all_rewired_valid = (ctrl or {}).get("all_rewired_valid")

    abls = (ctrl or {}).get("ablations") or {}
    abl_drops = [
        holdout_ba - _to_float(v.get("balanced_accuracy"))  # type: ignore[operator]
        for v in abls.values()
        if holdout_ba is not None and isinstance(v, dict) and _to_float(v.get("balanced_accuracy")) is not None
    ]
    max_ablation_drop = max(abl_drops) if abl_drops else None

    replays_ok = _to_int(ms.get("replays_ok"))
    replays_planned = _to_int(ms.get("replays_planned"))
    toy_prod_ok = _to_int(ms.get("toy_closed_loop_prod_ok"))
    toy_prod_n = _to_int(ms.get("toy_closed_loop_prod_n"))
    toy_loop_ok = _to_int(ms.get("toy_closed_loop_loop_ok"))
    toy_loop_n = _to_int(ms.get("toy_closed_loop_loop_n"))

    q_ref_parity = _to_float(ms.get("q_ref_parity"))
    if q_ref_parity is None:
        q_ref_parity = _to_float(((bench or {}).get("parity") or {}).get("quantized_reference_episode_parity"))
    float_fixed_parity = _to_float(ms.get("float_fixed_parity"))
    if float_fixed_parity is None:
        float_fixed_parity = _to_float(((bench or {}).get("parity") or {}).get("float_vs_fixed_episode_parity"))

    max_in_p95 = _to_float(ms.get("max_in_process_p95_ms"))
    if max_in_p95 is None:
        max_in_p95 = _to_float((bench or {}).get("max_in_process_p95_ms"))
    max_ipc_p95 = _to_float(ms.get("max_local_ipc_p95_ms"))
    if max_ipc_p95 is None:
        max_ipc_p95 = _to_float((bench or {}).get("max_local_ipc_p95_ms"))
    rss_mib = _to_float(ms.get("peak_rss_mib"))
    if rss_mib is None:
        rss_mib = _to_float((bench or {}).get("peak_rss_mib"))
    graph_csr_bytes = _to_int(ms.get("graph_csr_bytes")) or _to_int((bench or {}).get("graph_csr_bytes"))
    per_session_bytes = _to_int(ms.get("per_session_bytes")) or _to_int((bench or {}).get("per_session_bytes"))

    suite_verdicts = {
        k: ms.get(f"{k.lower()}_verdict")
        for k in ("M01", "M02", "M03", "M04", "M05", "M06")
        if ms.get(f"{k.lower()}_verdict") is not None
    }

    duration_s = _to_float((stage or {}).get("duration_s"))
    pending_reasons = list((stage or {}).get("pending_reasons") or [])
    error_log_path = (stage or {}).get("error_log_path")

    case_success = _extract_case_line(summary_txt, ("- **Success Case:**", "Success Case:"))
    case_fp = _extract_case_line(summary_txt, ("- **False Positive Case:**", "False Positive Case:"))
    case_fn = _extract_case_line(summary_txt, ("- **False Negative Case:**", "False Negative Case:"))

    return {
        "project": "governor",
        "display_name": PROJECT_DISPLAY_NAMES["governor"],
        "stage_dir": str(sdir),
        "stage_present": stage is not None,
        "execution_status": exec_status,
        "technical_verdict": tech_verdict,
        "duration_s": duration_s,
        "provenance": provenance,
        "has_flywire_data": has_flywire,
        "primary_subgraph": (gm or {}).get("cache_namespace"),
        "n_nodes": n_nodes,
        "n_edges": n_edges,
        "suite_verdicts": suite_verdicts,
        "holdout_n": holdout_n,
        "holdout_recall": holdout_recall,
        "holdout_fpr": holdout_fpr,
        "productive_retry_accept": prod_retry_accept,
        "holdout_ba": holdout_ba,
        "best_baseline_name": best_base_name,
        "best_baseline_ba": best_base_ba,
        "delta_vs_baseline_ba": (holdout_ba - best_base_ba) if (holdout_ba is not None and best_base_ba is not None) else None,
        "wasted_steps_cand_all": cand_wasted_all,
        "wasted_steps_base_all": base_wasted_all,
        "wasted_steps_completed": cand_wasted_comp,
        "wasted_steps_censored": cand_wasted_cens,
        "wasted_steps_reduction": wasted_red,
        "fpr_diff_vs_baseline": fpr_diff,
        "mcnemar_p_value": mcnemar_p,
        "rewired_median_ba": rewired_median_ba,
        "rewired_delta_correct": rewired_delta_correct,
        "rewired_delta_ci_low": rewired_ci_low,
        "rewired_delta_ci_high": rewired_ci_high,
        "all_rewired_valid": all_rewired_valid,
        "ablation_bas": {
            k: _to_float(v.get("balanced_accuracy"))
            for k, v in abls.items()
            if isinstance(v, dict)
        },
        "max_ablation_drop": max_ablation_drop,
        "replays_ok": replays_ok,
        "replays_planned": replays_planned,
        "toy_closed_loop_prod_ok": toy_prod_ok,
        "toy_closed_loop_prod_n": toy_prod_n,
        "toy_closed_loop_loop_ok": toy_loop_ok,
        "toy_closed_loop_loop_n": toy_loop_n,
        "toy_open_loop_prod_ok": _to_int(ms.get("toy_open_loop_prod_ok")),
        "toy_open_loop_prod_n": _to_int(ms.get("toy_open_loop_prod_n")),
        "toy_open_loop_loop_ok": _to_int(ms.get("toy_open_loop_loop_ok")),
        "toy_open_loop_loop_n": _to_int(ms.get("toy_open_loop_loop_n")),
        "raw_samples_count": _to_int((bench or {}).get("raw_samples_count")),
        "q_ref_parity": q_ref_parity,
        "float_fixed_parity": float_fixed_parity,
        "max_in_process_p95_ms": max_in_p95,
        "max_local_ipc_p95_ms": max_ipc_p95,
        "rss_mib": rss_mib,
        "graph_csr_bytes": graph_csr_bytes,
        "per_session_bytes": per_session_bytes,
        "power_watts": "unmeasured",
        "pending_reasons": pending_reasons,
        "error_log_path": error_log_path,
        "case_examples": {
            "success": case_success or ("NA (stage missing or blocked)" if stage is None or exec_status == "blocked" else "NA"),
            "false_positive": case_fp or ("NA (stage missing or blocked)" if stage is None or exec_status == "blocked" else "NA"),
            "false_negative": case_fn or ("NA (stage missing or blocked)" if stage is None or exec_status == "blocked" else "NA"),
        },
        "dependencies": ["flywire-lite", "local_ipc_watchdog"],
        "input_hashes": dict((stage or {}).get("input_hashes") or {}),
    }


# ---------------------------------------------------------------------------
# 3-Part Recommendation Gate (Megaplan §8.2.2, SPEC §6.4)
# ---------------------------------------------------------------------------


def evaluate_recommendation_gate(
    ev: dict[str, Any],
    *,
    thresholds: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate the 3-part Recommendation Gate distinguishing structural rewiring vs ablation."""
    proj = ev["project"]
    exec_status = ev.get("execution_status", "missing")
    stage_ok = ev.get("stage_present", False) and exec_status != "blocked"

    # Gate 1: Reproducible Mac demo
    rep_ok = ev.get("replays_ok")
    rep_plan = ev.get("replays_planned")
    gate_1 = bool(
        stage_ok
        and rep_ok is not None
        and rep_plan is not None
        and rep_plan > 0
        and rep_ok == rep_plan
    )

    # Gate 2: Real FlyWire edges participate + causal rewiring/ablation sensitivity
    prov = ev.get("provenance")
    real_edges_present = prov in {"flywire_real", "mixed"}

    structural_rewire_sensitive = False
    ablation_sensitive = False
    wiring_note = "missing_or_blocked"

    if stage_ok:
        if not real_edges_present:
            wiring_note = f"synthetic_surrogate_only (provenance={prov})"
        else:
            if proj == "factory":
                th_f = thresholds.get("factory", {})
                d_min = float(th_f.get("f03_delta_ba_min", 0.10))
                ci_min = float(th_f.get("f03_ci_lower_min", 0.0))
                d_ba = ev.get("f03_delta_ba")
                c_lo = ev.get("f03_ci_low")
                rw_valid = bool(ev.get("all_rewired_valid"))
                structural_rewire_sensitive = bool(
                    rw_valid and d_ba is not None and c_lo is not None and d_ba >= d_min and c_lo > ci_min
                )
                max_drop = ev.get("max_ablation_drop")
                ablation_sensitive = bool(max_drop is not None and max_drop >= 0.05)
                wiring_note = (
                    f"provenance={prov}, f03_delta_ba={d_ba}, ci_low={c_lo}, "
                    f"max_ablation_drop={max_drop}"
                )
            elif proj == "wake":
                rw_valid = bool(ev.get("all_rewired_valid"))
                d_cov = ev.get("w02_rewired_delta_cov")
                c_lo = ev.get("w02_rewired_ci_low")
                call_red_rw = ev.get("w02_rewired_call_reduction")
                # Structural rewiring sensitivity if real MB beats degree-rewired in coverage or call efficiency
                structural_rewire_sensitive = bool(
                    rw_valid
                    and (
                        (d_cov is not None and c_lo is not None and d_cov >= 0.05 and c_lo > 0.0)
                        or (
                            d_cov is not None
                            and d_cov >= -0.02
                            and call_red_rw is not None
                            and call_red_rw >= 0.10
                        )
                    )
                )
                max_eff = ev.get("max_ablation_effect")
                ablation_sensitive = bool(max_eff is not None and max_eff >= 0.05)
                wiring_note = (
                    f"provenance={prov}, w02_delta_cov={d_cov}, w02_call_red_vs_rewired={call_red_rw}, "
                    f"max_ablation_effect={max_eff}"
                )
            elif proj == "governor":
                rw_valid = bool(ev.get("all_rewired_valid"))
                d_corr = ev.get("rewired_delta_correct")
                c_lo = ev.get("rewired_delta_ci_low")
                structural_rewire_sensitive = bool(
                    rw_valid and d_corr is not None and c_lo is not None and d_corr >= 0.03 and c_lo > 0.0
                )
                max_drop = ev.get("max_ablation_drop")
                ablation_sensitive = bool(max_drop is not None and max_drop >= 0.05)
                wiring_note = (
                    f"provenance={prov}, m04_delta_correct={d_corr}, ci_low={c_lo}, "
                    f"max_ablation_drop={max_drop}"
                )

    gate_2_strict = bool(real_edges_present and structural_rewire_sensitive)
    gate_2_provisional = bool(real_edges_present and (structural_rewire_sensitive or ablation_sensitive))

    # Gate 3: Defensible operational quality vs strong baseline on its domain
    gate_3 = False
    quality_note = "missing_or_blocked"
    if stage_ok:
        if proj == "factory":
            th_f = thresholds.get("factory", {})
            ba = ev.get("holdout_ba")
            rec = ev.get("holdout_recall")
            fpr = ev.get("holdout_fpr")
            f04_v = ev.get("f04_verdict")
            d_base = ev.get("delta_vs_baseline_ba")
            gate_3 = bool(
                ba is not None
                and rec is not None
                and fpr is not None
                and ba >= float(th_f.get("f04_ba_min", 0.80))
                and rec >= float(th_f.get("f04_recall_min", 0.85))
                and fpr <= float(th_f.get("f04_fpr_max", 0.15))
                and f04_v == "passes"
            )
            quality_note = f"F04={f04_v}, BA={ba}, recall={rec}, FPR={fpr}, delta_vs_base={d_base}"
        elif proj == "wake":
            th_w = thresholds.get("wake", {})
            cov = ev.get("useful_coverage")
            red = ev.get("call_reduction_vs_cosine")
            dcov = ev.get("cov_delta_vs_cosine")
            w03_ok = ev.get("w03_passed") is True
            w04_ok = ev.get("w04_passed") is True
            w01_ok = bool(
                cov is not None
                and red is not None
                and dcov is not None
                and cov >= float(th_w.get("w01_coverage_min", 0.85))
                and red >= float(th_w.get("w01_call_reduction_min", 0.20))
                and dcov >= -float(th_w.get("w01_coverage_loss_max", 0.05))
                and ev.get("w01_passed") is True
            )
            gate_3 = bool(w01_ok and w03_ok and w04_ok)
            quality_note = f"W01={w01_ok} (cov={cov}, call_red={red}, dcov={dcov}), W03={w03_ok}, W04={w04_ok}"
        elif proj == "governor":
            th_g = thresholds.get("governor", {})
            rec = ev.get("holdout_recall")
            fpr = ev.get("holdout_fpr")
            ret = ev.get("productive_retry_accept")
            m02_ok = bool(
                rec is not None
                and fpr is not None
                and ret is not None
                and rec >= float(th_g.get("m02_loop_recall_min", 0.90))
                and fpr <= float(th_g.get("m02_false_pause_max", 0.05))
                and ret >= float(th_g.get("m02_productive_retry_accept_min", 0.95))
            )
            m03_v = (ev.get("suite_verdicts") or {}).get("M03")
            wred = ev.get("wasted_steps_reduction")
            # M03 passes via wasted-step reduction OR measured cost/latency parity with non-inferior BA
            ba_delta = ev.get("delta_vs_baseline_ba")
            m03_defensible = bool(m03_v == "passes")
            gate_3 = bool(m02_ok and m03_defensible)
            quality_note = (
                f"M02={m02_ok} (rec={rec}, fpr={fpr}, retry={ret}), "
                f"M03={m03_v} (wasted_red={wred}, delta_ba={ba_delta})"
            )

    if gate_1 and gate_2_strict and gate_3 and exec_status == "complete":
        gate_tier = "full_pass"
    elif gate_1 and gate_2_provisional and gate_3:
        gate_tier = "provisional_pass"
    else:
        gate_tier = "fail"

    return {
        "gate_1_reproducible_demo": gate_1,
        "gate_2_flywire_edges_present": real_edges_present,
        "gate_2_structural_rewiring_sensitive": structural_rewire_sensitive,
        "gate_2_mechanism_ablation_sensitive": ablation_sensitive,
        "gate_2_strict": gate_2_strict,
        "gate_2_provisional": gate_2_provisional,
        "gate_3_operational_vs_baseline": gate_3,
        "gate_tier": gate_tier,
        "notes": {
            "wiring": wiring_note,
            "quality": quality_note,
        },
    }


# ---------------------------------------------------------------------------
# 0-4 Rubric Scoring with Exact NA -> [min_score, max_score] Bounds
# ---------------------------------------------------------------------------


def _score_factory_axes(ev: dict[str, Any], gate: dict[str, Any], thresholds: dict[str, Any]) -> dict[str, float | None]:
    if not ev.get("stage_present") or ev.get("execution_status") == "blocked":
        return {ax: None for ax in RUBRIC_AXES}

    th_f = thresholds.get("factory", {})
    ba = ev.get("holdout_ba")
    rec = ev.get("holdout_recall")
    fpr = ev.get("holdout_fpr")
    d_base = ev.get("delta_vs_baseline_ba")

    # quality (0.30)
    if ba is None or rec is None or fpr is None or d_base is None or ev.get("f04_verdict") == "inconclusive":
        q_score: float | None = None
    elif (
        ba >= float(th_f.get("f04_ba_min", 0.80))
        and rec >= float(th_f.get("f04_recall_min", 0.85))
        and fpr <= float(th_f.get("f04_fpr_max", 0.15))
        and ev.get("f04_verdict") == "passes"
    ):
        q_score = 4.0 if d_base >= 0.0 else 3.0
    elif ba >= float(th_f.get("f04_ba_min", 0.80)) and rec >= 0.80:
        q_score = 2.0
    elif ba >= 0.65:
        q_score = 1.0
    else:
        q_score = 0.0

    # wiring (0.25)
    if ev.get("provenance") is None:
        w_score: float | None = None
    elif not gate["gate_2_flywire_edges_present"]:
        w_score = 0.0
    elif ev.get("f03_delta_ba") is None or ev.get("f03_ci_low") is None:
        w_score = None
    elif gate["gate_2_structural_rewiring_sensitive"]:
        w_score = 4.0 if gate["gate_2_mechanism_ablation_sensitive"] else 3.0
    elif gate["gate_2_mechanism_ablation_sensitive"]:
        w_score = 2.0
    else:
        w_score = 1.0 if (ev.get("f03_delta_ba") or 0.0) > 0.0 else 0.0

    # stability (0.20)
    rep_ok = ev.get("replays_ok")
    rep_plan = ev.get("replays_planned")
    c99_par = ev.get("c99_exact_parity")
    fl_fx = ev.get("float_vs_fixed_agreement")
    if rep_ok is None or rep_plan is None or rep_plan == 0:
        s_score: float | None = None
    elif rep_ok == rep_plan:
        if c99_par is None or fl_fx is None:
            s_score = 2.0
        elif (
            c99_par >= float(th_f.get("f05_c99_parity_exact", 1.0))
            and fl_fx >= float(th_f.get("f05_float_fixed_min", 0.95))
            and (ev.get("unexpected_overflow_count") or 0) == 0
            and ev.get("double_rebuild_passed") is True
        ):
            s_score = 4.0 if ev.get("sanitizer_passed") is True else 3.0
        else:
            s_score = 2.0
    elif rep_ok > 0:
        s_score = 1.0
    else:
        s_score = 0.0

    # reconstruction (0.15)
    dur = ev.get("duration_s")
    if dur is None:
        r_score: float | None = None
    elif ev.get("execution_status") == "complete" and dur <= 600.0:
        r_score = 4.0
    elif ev.get("execution_status") == "complete" and dur <= 3600.0:
        r_score = 3.0
    elif dur <= 7200.0:
        r_score = 2.0
    else:
        r_score = 1.0

    # mac_cost (0.10)
    e2e_fps = ev.get("e2e_fps")
    c99_fps = ev.get("c99_kernel_fps")
    rss = ev.get("rss_mib")
    if e2e_fps is None or rss is None:
        m_score: float | None = None
    elif e2e_fps >= 30.0 and (c99_fps or 0.0) >= 100.0 and rss <= 1024.0:
        m_score = 4.0
    elif e2e_fps >= float(th_f.get("f06_min_fps", 15.0)) and rss <= 2500.0:
        m_score = 3.0
    elif (c99_fps or 0.0) >= float(th_f.get("f06_min_fps", 15.0)) or e2e_fps >= 10.0:
        m_score = 2.0
    elif rss <= 2500.0:
        m_score = 1.0
    else:
        m_score = 0.0

    return {
        "quality": q_score,
        "wiring": w_score,
        "stability": s_score,
        "reconstruction": r_score,
        "mac_cost": m_score,
    }


def _score_wake_axes(ev: dict[str, Any], gate: dict[str, Any], thresholds: dict[str, Any]) -> dict[str, float | None]:
    if not ev.get("stage_present") or ev.get("execution_status") == "blocked":
        return {ax: None for ax in RUBRIC_AXES}

    th_w = thresholds.get("wake", {})
    cov = ev.get("useful_coverage")
    red = ev.get("call_reduction_vs_cosine")
    dcov = ev.get("cov_delta_vs_cosine")

    # quality (0.30)
    if cov is None or red is None or dcov is None:
        q_score: float | None = None
    elif (
        cov >= float(th_w.get("w01_coverage_min", 0.85))
        and red >= float(th_w.get("w01_call_reduction_min", 0.20))
        and dcov >= -float(th_w.get("w01_coverage_loss_max", 0.05))
    ):
        q_score = 4.0 if (cov >= 0.90 and red >= 0.30) else 3.0
    elif cov >= float(th_w.get("w01_coverage_min", 0.85)) and red >= 0.10:
        q_score = 2.0
    elif cov >= 0.75:
        q_score = 1.0
    else:
        q_score = 0.0

    # wiring (0.25)
    if ev.get("provenance") is None:
        w_score: float | None = None
    elif not gate["gate_2_flywire_edges_present"]:
        w_score = 0.0
    elif ev.get("w02_rewired_delta_cov") is None:
        w_score = None
    elif gate["gate_2_structural_rewiring_sensitive"]:
        w_score = 4.0 if gate["gate_2_mechanism_ablation_sensitive"] else 3.0
    elif gate["gate_2_mechanism_ablation_sensitive"]:
        w_score = 2.0
    else:
        w_score = 1.0

    # stability (0.20)
    rep_ok = ev.get("replays_ok")
    rep_plan = ev.get("replays_planned")
    w03_lost = ev.get("w03_lost_alerts")
    w04_ok = ev.get("w04_passed")
    if rep_ok is None or rep_plan is None or rep_plan == 0 or w03_lost is None or w04_ok is None:
        s_score: float | None = None
    elif rep_ok == rep_plan:
        if ev.get("w03_passed") is True and w04_ok is True:
            s_score = 4.0
        elif w03_lost == 0 and w04_ok is True:
            s_score = 3.0
        else:
            s_score = 2.0
    elif rep_ok > 0:
        s_score = 1.0
    else:
        s_score = 0.0

    # reconstruction (0.15)
    dur = ev.get("duration_s")
    w05_status = ev.get("w05_status")
    if dur is None:
        r_score: float | None = None
    elif ev.get("enable_local_vlm") and w05_status in {"blocked", "untested"}:
        # User explicitly enabled local_vlm and it blocked/did not run
        r_score = None
    elif ev.get("execution_status") == "complete" and dur <= 600.0:
        r_score = 4.0
    elif ev.get("execution_status") == "complete" and dur <= 3600.0:
        r_score = 3.0
    elif dur <= 7200.0:
        r_score = 2.0
    else:
        r_score = 1.0

    # mac_cost (0.10)
    p95_load = ev.get("w03_p95_under_load_ms")
    p95_ratio = ev.get("w03_p95_ratio")
    rss = ev.get("rss_mib")
    if p95_load is None or rss is None:
        m_score: float | None = None
    elif p95_load <= 20.0 and (p95_ratio is not None and p95_ratio <= float(th_w.get("w03_p95_ratio_max", 1.20))) and rss <= 1024.0:
        m_score = 4.0
    elif p95_load <= 50.0 and rss <= 2500.0:
        m_score = 3.0
    elif rss <= 2500.0:
        m_score = 2.0
    else:
        m_score = 1.0

    return {
        "quality": q_score,
        "wiring": w_score,
        "stability": s_score,
        "reconstruction": r_score,
        "mac_cost": m_score,
    }


def _score_governor_axes(ev: dict[str, Any], gate: dict[str, Any], thresholds: dict[str, Any]) -> dict[str, float | None]:
    if not ev.get("stage_present") or ev.get("execution_status") == "blocked":
        return {ax: None for ax in RUBRIC_AXES}

    th_g = thresholds.get("governor", {})
    rec = ev.get("holdout_recall")
    fpr = ev.get("holdout_fpr")
    ret = ev.get("productive_retry_accept")
    wred = ev.get("wasted_steps_reduction")
    d_ba = ev.get("delta_vs_baseline_ba")

    # quality (0.30)
    if rec is None or fpr is None or ret is None or ev.get("holdout_ba") is None:
        q_score: float | None = None
    else:
        m02_ok = (
            rec >= float(th_g.get("m02_loop_recall_min", 0.90))
            and fpr <= float(th_g.get("m02_false_pause_max", 0.05))
            and ret >= float(th_g.get("m02_productive_retry_accept_min", 0.95))
        )
        m03_ok = (ev.get("suite_verdicts") or {}).get("M03") == "passes"
        if m02_ok and m03_ok:
            q_score = 4.0 if (wred is not None and wred >= 0.20 and (d_ba or 0.0) >= 0.0) else 3.0
        elif m02_ok:
            q_score = 2.0
        elif (ev.get("holdout_ba") or 0.0) >= 0.75:
            q_score = 1.0
        else:
            q_score = 0.0

    # wiring (0.25)
    if ev.get("provenance") is None:
        w_score: float | None = None
    elif not gate["gate_2_flywire_edges_present"]:
        w_score = 0.0
    elif ev.get("rewired_delta_correct") is None:
        w_score = None
    elif gate["gate_2_structural_rewiring_sensitive"]:
        w_score = 4.0 if gate["gate_2_mechanism_ablation_sensitive"] else 3.0
    elif gate["gate_2_mechanism_ablation_sensitive"]:
        w_score = 2.0
    else:
        w_score = 1.0

    # stability (0.20)
    rep_ok = ev.get("replays_ok")
    rep_plan = ev.get("replays_planned")
    q_par = ev.get("q_ref_parity")
    fl_fx = ev.get("float_fixed_parity")
    m05_v = (ev.get("suite_verdicts") or {}).get("M05")
    if rep_ok is None or rep_plan is None or rep_plan == 0 or q_par is None or fl_fx is None:
        s_score: float | None = None
    elif rep_ok == rep_plan:
        if (
            q_par >= float(th_g.get("m06_fixed_ref_parity_exact", 1.0))
            and fl_fx >= float(th_g.get("m06_float_fixed_min", 0.95))
            and m05_v == "passes"
        ):
            s_score = 4.0
        elif q_par >= 1.0 and fl_fx >= 0.95:
            s_score = 3.0
        else:
            s_score = 2.0
    elif rep_ok > 0:
        s_score = 1.0
    else:
        s_score = 0.0

    # reconstruction (0.15)
    dur = ev.get("duration_s")
    if dur is None:
        r_score: float | None = None
    elif ev.get("execution_status") == "complete" and dur <= 600.0:
        r_score = 4.0
    elif ev.get("execution_status") == "complete" and dur <= 3600.0:
        r_score = 3.0
    elif dur <= 7200.0:
        r_score = 2.0
    else:
        r_score = 1.0

    # mac_cost (0.10)
    ipc_p95 = ev.get("max_local_ipc_p95_ms")
    inp_p95 = ev.get("max_in_process_p95_ms")
    rss = ev.get("rss_mib")
    p95_lim = float(th_g.get("m06_p95_max_ms", 5.0))
    if ipc_p95 is None or inp_p95 is None or rss is None:
        m_score: float | None = None
    elif ipc_p95 <= p95_lim and inp_p95 <= 1.0 and rss <= 1024.0:
        m_score = 4.0
    elif ipc_p95 <= p95_lim and rss <= 2500.0:
        m_score = 3.0
    elif inp_p95 <= p95_lim and rss <= 2500.0:
        m_score = 2.0
    elif rss <= 2500.0:
        m_score = 1.0
    else:
        m_score = 0.0

    return {
        "quality": q_score,
        "wiring": w_score,
        "stability": s_score,
        "reconstruction": r_score,
        "mac_cost": m_score,
    }


def score_project_rubric(
    axis_scores: dict[str, float | None],
    *,
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute exact `[min_score, max_score]` bounds preserving `NA` without midpoint imputation."""
    w = dict(weights or DEFAULT_RUBRIC_WEIGHTS)
    min_score = 0.0
    max_score = 0.0
    na_axes: list[str] = []
    observed_weight = 0.0
    observed_weighted_sum = 0.0
    axes_detail: dict[str, Any] = {}

    for ax in RUBRIC_AXES:
        wt = float(w.get(ax, 0.0))
        val = axis_scores.get(ax)
        if val is None or (isinstance(val, float) and not math.isfinite(val)):
            na_axes.append(ax)
            lo = 0.0
            hi = 4.0
            axes_detail[ax] = {
                "score": "NA",
                "numeric_score": None,
                "weight": wt,
                "bounds": [0.0, 4.0],
            }
        else:
            clipped = max(0.0, min(4.0, float(val)))
            lo = clipped
            hi = clipped
            observed_weight += wt
            observed_weighted_sum += wt * clipped
            axes_detail[ax] = {
                "score": clipped,
                "numeric_score": clipped,
                "weight": wt,
                "bounds": [clipped, clipped],
            }
        min_score += wt * lo
        max_score += wt * hi

    return {
        "axes": axes_detail,
        "weights": {ax: float(w.get(ax, 0.0)) for ax in RUBRIC_AXES},
        "na_axes": na_axes,
        "has_na": len(na_axes) > 0,
        "is_exact": len(na_axes) == 0,
        "min_score": round(min_score, 6),
        "max_score": round(max_score, 6),
        "observed_weight": round(observed_weight, 6),
        "observed_weighted_sum": round(observed_weighted_sum, 6) if observed_weight > 0.0 else None,
        "midpoint_imputed": False,
    }


def _rank_key(proj_entry: dict[str, Any], rubric: dict[str, Any]) -> tuple[Any, ...]:
    gate_tier = proj_entry["gate"]["gate_tier"]
    tier_val = {"full_pass": 2, "provisional_pass": 1, "fail": 0}.get(gate_tier, 0)
    ev = proj_entry["evidence"]
    rep_ok = ev.get("replays_ok") or 0
    has_flywire = 1 if ev.get("provenance") in {"flywire_real", "mixed"} else 0
    n_deps = len(ev.get("dependencies") or [])
    # Tie-breaker: gate_tier -> min_score -> max_score -> flywire -> most repeatable evidence -> fewest deps
    return (
        tier_val,
        round(float(rubric["min_score"]), 6),
        round(float(rubric["max_score"]), 6),
        has_flywire,
        rep_ok,
        -n_deps,
    )


def compute_weight_sensitivity(
    projects_data: dict[str, dict[str, Any]],
    *,
    base_weights: dict[str, float],
    shift: float = 0.05,
    axes: tuple[str, ...] = SENSITIVITY_AXES_DEFAULT,
) -> dict[str, Any]:
    """Perturb rubric weights by ±`shift` across pairs in `axes` and detect ranking changes."""
    base_ranking = sorted(
        projects_data.keys(),
        key=lambda p: _rank_key(projects_data[p], projects_data[p]["rubric"]),
        reverse=True,
    )
    base_top = base_ranking[0] if base_ranking else None

    scenarios: list[dict[str, Any]] = []
    any_top_changed = False
    any_order_changed = False

    for plus_ax in axes:
        for minus_ax in axes:
            if plus_ax == minus_ax:
                continue
            w_mod = dict(base_weights)
            w_mod[plus_ax] = round(float(w_mod[plus_ax]) + float(shift), 6)
            w_mod[minus_ax] = round(float(w_mod[minus_ax]) - float(shift), 6)
            if w_mod[minus_ax] < 0.0:
                continue

            scored: dict[str, dict[str, Any]] = {}
            for pname, pdata in projects_data.items():
                axis_raw = {
                    ax: pdata["rubric"]["axes"][ax]["numeric_score"]
                    for ax in RUBRIC_AXES
                }
                scored[pname] = score_project_rubric(axis_raw, weights=w_mod)

            ranking = sorted(
                projects_data.keys(),
                key=lambda p: _rank_key(projects_data[p], scored[p]),
                reverse=True,
            )
            top = ranking[0] if ranking else None
            if top != base_top:
                any_top_changed = True
            if ranking != base_ranking:
                any_order_changed = True

            scenarios.append(
                {
                    "label": f"+{shift:.2f} {plus_ax} / -{shift:.2f} {minus_ax}",
                    "weights": w_mod,
                    "scores": {
                        p: {"min": scored[p]["min_score"], "max": scored[p]["max_score"]}
                        for p in PROJECT_ORDER
                        if p in scored
                    },
                    "ranking": ranking,
                    "top_project": top,
                    "top_changed": top != base_top,
                    "order_changed": ranking != base_ranking,
                }
            )

    return {
        "shift": float(shift),
        "axes": list(axes),
        "base_ranking": base_ranking,
        "base_top": base_top,
        "any_top_changed": any_top_changed,
        "any_order_changed": any_order_changed,
        "scenarios": scenarios,
    }


# ---------------------------------------------------------------------------
# Factory-WAKE Independence Check & Continuation Advice
# ---------------------------------------------------------------------------


def evaluate_factory_wake_independence(
    factory_ev: dict[str, Any],
    wake_ev: dict[str, Any],
    wake_gate: dict[str, Any],
) -> dict[str, Any]:
    """Explicitly check whether Factory reflex failure propagates to WAKE or WAKE succeeds independently."""
    dep = wake_ev.get("reflex_dependency") or {}
    factory_failed_or_blocked = (
        factory_ev.get("execution_status") in {"missing", "blocked", "partial"}
        or factory_ev.get("technical_verdict") in {"fails", "inconclusive", "untested"}
    )
    wake_used_fallback = bool(dep.get("fallback_used", False))
    wake_novelty_ok = bool(wake_ev.get("w01_passed")) and bool(wake_ev.get("w04_passed"))
    wake_reflex_isolated = (wake_ev.get("w03_lost_alerts") == 0) if wake_ev.get("w03_lost_alerts") is not None else False

    if not wake_ev.get("stage_present") or wake_ev.get("execution_status") == "blocked":
        summary = "WAKE stage missing or blocked; independence cannot be verified."
    elif factory_failed_or_blocked:
        if wake_novelty_ok:
            summary = (
                "Factory reflex did not pass/complete cleanly "
                f"(status={factory_ev.get('execution_status')}, verdict={factory_ev.get('technical_verdict')}); "
                f"WAKE fell back to `{dep.get('fallback_mode')}` for reflex (`fallback_used={wake_used_fallback}`) "
                "and succeeded INDEPENDENTLY on its MB novelty gate (W01/W04)."
            )
        else:
            summary = (
                "Factory reflex did not pass/complete cleanly AND WAKE novelty gate did not pass independently "
                f"(w01_passed={wake_ev.get('w01_passed')}, w04_passed={wake_ev.get('w04_passed')})."
            )
    else:
        summary = (
            "Factory reflex completed cleanly and shared_reflex.json was consumed by WAKE; "
            f"WAKE novelty gate (W01={wake_ev.get('w01_passed')}, W03_isolated={wake_reflex_isolated}, "
            f"gate_3={wake_gate['gate_3_operational_vs_baseline']}) evaluated independently on its own MB subgraph."
        )

    return {
        "factory_execution_status": factory_ev.get("execution_status"),
        "factory_technical_verdict": factory_ev.get("technical_verdict"),
        "wake_execution_status": wake_ev.get("execution_status"),
        "wake_reflex_fallback_used": wake_used_fallback,
        "wake_reflex_fallback_mode": dep.get("fallback_mode"),
        "wake_reflex_diagnostic": dep.get("diagnostic"),
        "wake_novelty_gate_passed_independently": wake_novelty_ok,
        "wake_reflex_lane_isolated": wake_reflex_isolated,
        "summary": summary,
    }


def _build_blocking_and_decisive_test(
    best_proj: str,
    ev: dict[str, Any],
    gate: dict[str, Any],
) -> tuple[list[str], str]:
    blockers: list[str] = []
    if not ev.get("stage_present") or ev.get("execution_status") == "blocked":
        blockers.append(f"stage_{ev.get('execution_status')}")
    if not gate["gate_1_reproducible_demo"]:
        blockers.append(f"reproducible_demo_failed (replays={ev.get('replays_ok')}/{ev.get('replays_planned')})")
    if not gate["gate_2_flywire_edges_present"]:
        blockers.append(f"no_flywire_real_edges (provenance={ev.get('provenance')})")
    elif not gate["gate_2_provisional"]:
        blockers.append("no_causal_graph_or_ablation_sensitivity_on_flywire_edges")
    elif not gate["gate_2_strict"]:
        blockers.append("degree_rewired_control_ties_real_graph (mechanism_only_without_wiring_superiority)")
    if not gate["gate_3_operational_vs_baseline"]:
        blockers.append(f"operational_quality_or_baseline_gate_failed ({gate['notes']['quality']})")

    if best_proj == "factory":
        if not gate["gate_2_flywire_edges_present"]:
            decisive_test = (
                "Run `mosca data fetch --sources flywire-lite && mosca data inspect --sources flywire-lite` "
                "and rerun Factory on `visual_fafb_core`/`visual_fafb_retino` to test whether F03 (`delta_BA >= +0.10`, "
                "95% CI > 0) and F04 (`BA >= 0.80`) hold with real FlyWire edges."
            )
        else:
            decisive_test = (
                "Compare `visual_fafb_retino` with calibrated bilateral/retinotopic LPi->T4/T5 weights vs "
                "`rewired_by_layer` and `logreg_flow` on a balanced speed-matched Level B holdout (`>=240` clips) "
                "to test whether F03 (`delta_BA >= +0.10`, CI lower > 0) and F04 (`BA >= 0.80`, `FPR <= 0.15`) both pass."
            )
    elif best_proj == "wake":
        if not gate["gate_2_flywire_edges_present"]:
            decisive_test = (
                "Extract `mb_wake` from FlyWire v783 (`mosca data fetch --sources flywire-lite`) and rerun W01/W02/W03 "
                "to verify >=20% VLM call reduction at >=0.85 coverage and <=1.20x reflex p95 under load."
            )
        elif not ev.get("w03_passed"):
            decisive_test = (
                "Run `W03` dual-mode reflex benchmark with C99 binary pinned to isolated process/CPU affinity "
                "across 3x200 ops to determine if `p95(reflex_under_load) <= 1.20 * p95(reflex_alone)` holds reliably."
            )
        else:
            decisive_test = (
                "Evaluate `mb_flywire` vs `rewired_by_degree` (10 seeds) and `cosine_memory` on `>=36` holdout sessions "
                "with real `local_vlm` (`W05`) enabled to verify whether FlyWire PN->KC structure outperforms degree-rewired "
                "in call efficiency and in-time VLM response accuracy."
            )
    else:
        if not gate["gate_2_flywire_edges_present"]:
            decisive_test = (
                "Extract `mb_governor_v1` from FlyWire v783 (`flywire_real`) and rerun M02/M03/M04 to test "
                "M02 (`recall>=0.90`, `FPR<=0.05`) and M03 (`>=20%` wasted-step reduction vs best calibrated baseline)."
            )
        else:
            decisive_test = (
                "Benchmark `MBPolicy` vs `cycle_detector_k` and `cosine_window_20` on long-horizon (`period > 8`) "
                "noisy-delta holdout traces (`>=360` traces) and `local_ipc` 32-session load to test whether M03 "
                "achieves >=20% wasted-step reduction or strict p95 latency advantage with `M04` rewiring separation."
            )

    return blockers, decisive_test


# ---------------------------------------------------------------------------
# Full Scorecard Builder
# ---------------------------------------------------------------------------


def build_scorecard(
    run_dir: Path,
    *,
    configs: dict[str, Any],
) -> dict[str, Any]:
    """Read all available stage evidence in `run_dir` and build the full comparative scorecard."""
    thresholds = configs.get("thresholds", {})
    cmp_cfg = thresholds.get("compare", {})
    weights = {
        ax: float((cmp_cfg.get("rubric_weights") or {}).get(ax, DEFAULT_RUBRIC_WEIGHTS[ax]))
        for ax in RUBRIC_AXES
    }
    shift = float(cmp_cfg.get("sensitivity_shift", 0.05))
    sens_axes = tuple(cmp_cfg.get("sensitivity_axes", list(SENSITIVITY_AXES_DEFAULT)))

    evidences = {
        "factory": extract_factory_evidence(run_dir),
        "wake": extract_wake_evidence(run_dir),
        "governor": extract_governor_evidence(run_dir),
    }

    axis_scorers = {
        "factory": _score_factory_axes,
        "wake": _score_wake_axes,
        "governor": _score_governor_axes,
    }

    projects_out: dict[str, dict[str, Any]] = {}
    for pname in PROJECT_ORDER:
        ev = evidences[pname]
        gate = evaluate_recommendation_gate(ev, thresholds=thresholds)
        raw_axes = axis_scorers[pname](ev, gate, thresholds)
        rubric = score_project_rubric(raw_axes, weights=weights)
        projects_out[pname] = {
            "project": pname,
            "display_name": PROJECT_DISPLAY_NAMES[pname],
            "evidence": ev,
            "gate": gate,
            "rubric": rubric,
        }

    ranking = sorted(
        list(PROJECT_ORDER),
        key=lambda p: _rank_key(projects_out[p], projects_out[p]["rubric"]),
        reverse=True,
    )
    for rank_idx, pname in enumerate(ranking, start=1):
        projects_out[pname]["rank"] = rank_idx

    sensitivity = compute_weight_sensitivity(
        projects_out,
        base_weights=weights,
        shift=shift,
        axes=sens_axes,
    )
    fw_independence = evaluate_factory_wake_independence(
        evidences["factory"],
        evidences["wake"],
        projects_out["wake"]["gate"],
    )

    # Check overlapping reachable [min, max] intervals among top candidates
    top_name = ranking[0]
    top_entry = projects_out[top_name]
    top_tier = top_entry["gate"]["gate_tier"]

    if top_tier == "full_pass":
        overall_verdict = "recomendado"
        selected_project: str | None = top_name
        evidence_sentence = (
            f"{PROJECT_DISPLAY_NAMES[top_name]} superó las tres puertas de recomendación con aristas FlyWire reales, "
            f"ventaja frente a recableado y demo repetida en Mac Mini "
            f"(puntuación [{top_entry['rubric']['min_score']:.2f}, {top_entry['rubric']['max_score']:.2f}])."
        )
        continuation_info = None
    elif top_tier == "provisional_pass":
        overall_verdict = "candidato provisional"
        selected_project = top_name
        provisional_reason = (
            "sensibilidad demostrada por ablación de mecanismo (control recableado empata)"
            if not top_entry["gate"]["gate_2_strict"]
            else "criterios parciales o estado parcial documentado"
        )
        evidence_sentence = (
            f"{PROJECT_DISPLAY_NAMES[top_name]} califica como candidato provisional en Mac Mini "
            f"({provisional_reason}; puntuación [{top_entry['rubric']['min_score']:.2f}, {top_entry['rubric']['max_score']:.2f}])."
        )
        blockers, dec_test = _build_blocking_and_decisive_test(top_name, top_entry["evidence"], top_entry["gate"])
        continuation_info = {
            "best_continuation_candidate": top_name,
            "best_continuation_display_name": PROJECT_DISPLAY_NAMES[top_name],
            "blocking_reasons": blockers,
            "decisive_test": dec_test,
        }
    else:
        overall_verdict = "ninguno califica"
        selected_project = None
        # Choose best continuation candidate by highest observed rubric score + flywire + replays
        best_cont = max(
            list(PROJECT_ORDER),
            key=lambda p: (
                1 if projects_out[p]["evidence"].get("stage_present") and projects_out[p]["evidence"].get("execution_status") != "blocked" else 0,
                1 if projects_out[p]["evidence"].get("provenance") in {"flywire_real", "mixed"} else 0,
                float(projects_out[p]["rubric"]["min_score"]),
                float(projects_out[p]["rubric"]["max_score"]),
                projects_out[p]["evidence"].get("replays_ok") or 0,
            ),
        )
        blockers, dec_test = _build_blocking_and_decisive_test(
            best_cont,
            projects_out[best_cont]["evidence"],
            projects_out[best_cont]["gate"],
        )
        evidence_sentence = (
            f"Ningún prototipo supera simultáneamente las tres puertas exigidas; el mejor candidato para continuar es "
            f"{PROJECT_DISPLAY_NAMES[best_cont]} (bloqueado por: {', '.join(blockers)})."
        )
        continuation_info = {
            "best_continuation_candidate": best_cont,
            "best_continuation_display_name": PROJECT_DISPLAY_NAMES[best_cont],
            "blocking_reasons": blockers,
            "decisive_test": dec_test,
        }

    # Check if top two candidates overlap in [min, max] score bounds
    tie_note = None
    if len(ranking) >= 2:
        p1, p2 = projects_out[ranking[0]], projects_out[ranking[1]]
        r1, r2 = p1["rubric"], p2["rubric"]
        overlaps = not (r1["max_score"] < r2["min_score"] or r2["max_score"] < r1["min_score"])
        if overlaps and p1["gate"]["gate_tier"] == p2["gate"]["gate_tier"]:
            tie_note = (
                f"Overlapping rubric bounds between {p1['display_name']} [{r1['min_score']:.2f}, {r1['max_score']:.2f}] "
                f"and {p2['display_name']} [{r2['min_score']:.2f}, {r2['max_score']:.2f}]; "
                "resolved by most direct repeatable evidence and fewest dependencies."
            )

    # 5-hour rebuild feasibility & physical hardware transfer risks (Megaplan §8.2.5)
    total_measured_duration_s = sum(
        float(evidences[p]["duration_s"])
        for p in PROJECT_ORDER
        if evidences[p].get("duration_s") is not None
    )
    pipeline_runtime_s = round(total_measured_duration_s, 3)
    recon_trial = _safe_read_json(run_dir / "reconstruction_trial.json")
    timed_raw = _to_float((recon_trial or {}).get("measured_s"))
    if timed_raw is not None and timed_raw < 0.0:
        timed_raw = None
    timed_reconstruction_s = round(timed_raw, 3) if timed_raw is not None else None
    rebuild_feasible_within_5h: str | bool = (
        "unknown" if timed_reconstruction_s is None else bool(timed_reconstruction_s < (5 * 3600))
    )

    risks = {
        "five_hour_event_window_s": 5 * 3600,
        "pipeline_runtime_s": pipeline_runtime_s,
        "measured_pipeline_duration_s": pipeline_runtime_s,
        "timed_reconstruction_s": timed_reconstruction_s,
        "rebuild_feasible_within_5h": rebuild_feasible_within_5h,
        "legacy_pipeline_runtime_estimator": False,
        "hardware_board_transfer": "pending (software-only Mac Mini evaluation; output=virtual_led is software-logged)",
        "physical_power_watts": "unmeasured",
        "cross_specimen_transfer": "pending (unilateral FlyWire v783 only)",
    }

    return {
        "schema_version": "compare_scorecard_v1",
        "overall_verdict": overall_verdict,
        "selected_project": selected_project,
        "selected_display_name": PROJECT_DISPLAY_NAMES[selected_project] if selected_project else None,
        "evidence_sentence": evidence_sentence,
        "ranking": ranking,
        "tie_break_note": tie_note,
        "continuation": continuation_info,
        "projects": projects_out,
        "weight_sensitivity": sensitivity,
        "factory_wake_independence": fw_independence,
        "risks_and_gaps": risks,
    }


def read_scorecard_with_legacy_compat(path: Path | str) -> dict[str, Any]:
    """Load a scorecard.json (including legacy files) and normalize runtime/reconstruction fields."""
    data = read_json(path)
    risks = dict(data.get("risks_and_gaps") or {})

    if "pipeline_runtime_s" not in risks and "measured_pipeline_duration_s" in risks:
        risks["pipeline_runtime_s"] = risks["measured_pipeline_duration_s"]
    if "measured_pipeline_duration_s" not in risks and "pipeline_runtime_s" in risks:
        risks["measured_pipeline_duration_s"] = risks["pipeline_runtime_s"]

    has_timed_field = "timed_reconstruction_s" in risks
    if not has_timed_field:
        risks["timed_reconstruction_s"] = None
        is_legacy = isinstance(risks.get("rebuild_feasible_within_5h"), bool) or (
            "measured_pipeline_duration_s" in risks
        )
    else:
        is_legacy = bool(risks.get("legacy_pipeline_runtime_estimator", False))

    risks["legacy_pipeline_runtime_estimator"] = is_legacy
    data["risks_and_gaps"] = risks
    data["legacy_pipeline_runtime_estimator"] = is_legacy
    return data
