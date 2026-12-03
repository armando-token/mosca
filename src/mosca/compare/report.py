"""Stage 04 (`04_compare`) report generator: decision.md, scorecard.json, comparison.csv, reproducer.md."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from mosca.artifacts import (
    CorruptArtifactError,
    StageStatus,
    read_json,
    write_csv_atomic,
    write_json,
)
from mosca.compare.scorecard import (
    PROJECT_DISPLAY_NAMES,
    PROJECT_ORDER,
    RUBRIC_AXES,
    build_scorecard,
)
from mosca.runner import StageContext
from mosca.runtime import (
    atomic_write_text,
    compute_code_tree_sha,
    get_git_info,
    sha256_file,
    utc_now_iso,
)


def _fmt_num(val: Any, digits: int = 4) -> str:
    if val is None:
        return "NA"
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return f"{val:.{digits}f}"
    return str(val)


def _fmt_pct(val: Any, digits: int = 1) -> str:
    if val is None or not isinstance(val, (int, float)):
        return "NA"
    return f"{float(val) * 100.0:.{digits}f}%"


def _build_comparison_rows(scorecard: dict[str, Any]) -> tuple[list[str], list[dict[str, Any]]]:
    fieldnames = [
        "proyecto",
        "grafo_y_funcion",
        "baseline_fuerte_y_delta",
        "control_real_vs_recableado",
        "demo_repetida",
        "medicion_mac_y_dependencias",
        "dictamen",
        "provenance",
        "execution_status",
        "technical_verdict",
        "holdout_n",
        "primary_metric_name",
        "primary_metric_value",
        "baseline_name",
        "baseline_value",
        "delta_vs_baseline",
        "secondary_advantage_name",
        "secondary_advantage_delta",
        "rewired_delta",
        "rewired_ci_low",
        "rewired_ci_high",
        "replays_ok",
        "replays_planned",
        "p95_ms",
        "rss_mib",
        "rubric_min",
        "rubric_max",
    ]

    projects = scorecard["projects"]
    selected = scorecard.get("selected_project")
    overall = scorecard.get("overall_verdict")
    rows: list[dict[str, Any]] = []

    for pname in PROJECT_ORDER:
        p = projects[pname]
        ev = p["evidence"]
        gate = p["gate"]
        rub = p["rubric"]

        if pname == selected:
            dictamen = overall
        elif not ev.get("stage_present") or ev.get("execution_status") == "blocked":
            dictamen = f"bloqueado ({ev.get('execution_status')})"
        elif gate["gate_tier"] == "provisional_pass":
            dictamen = "candidato provisional"
        else:
            dictamen = "no califica"

        if pname == "factory":
            grafo_fn = (
                f"{ev.get('primary_subgraph') or 'NA'} ({ev.get('provenance') or 'NA'}, "
                f"n={ev.get('n_nodes') or 'NA'}, e={ev.get('n_edges') or 'NA'}): looming C99 LIF"
            )
            base_col = (
                f"{ev.get('best_baseline_name') or 'NA'}: "
                f"BA={_fmt_num(ev.get('holdout_ba'))} vs {_fmt_num(ev.get('best_baseline_ba'))} "
                f"(Δ={_fmt_num(ev.get('delta_vs_baseline_ba'))}, rec={_fmt_num(ev.get('holdout_recall'))}, "
                f"FPR={_fmt_num(ev.get('holdout_fpr'))})"
            )
            ctrl_col = (
                f"ΔBA={_fmt_num(ev.get('f03_delta_ba'))} "
                f"IC95=[{_fmt_num(ev.get('f03_ci_low'))}, {_fmt_num(ev.get('f03_ci_high'))}] "
                f"(rewired_med={_fmt_num(ev.get('rewired_median_ba'))}, F03={ev.get('f03_verdict') or 'NA'})"
            )
            demo_col = (
                f"{ev.get('replays_ok') if ev.get('replays_ok') is not None else 'NA'}/"
                f"{ev.get('replays_planned') if ev.get('replays_planned') is not None else 'NA'}"
            )
            mac_col = (
                f"c99_fps={_fmt_num(ev.get('c99_kernel_fps'), 1)}, e2e_fps={_fmt_num(ev.get('e2e_fps'), 1)}, "
                f"p95={_fmt_num(ev.get('e2e_p95_ms'), 3)}ms, RSS={_fmt_num(ev.get('rss_mib'), 1)}MiB, "
                f"t={_fmt_num(ev.get('duration_s'), 1)}s; deps=flywire+c99"
            )
            pri_name = "level_b_holdout_ba"
            pri_val = ev.get("holdout_ba")
            base_val = ev.get("best_baseline_ba")
            sec_name = "NA"
            sec_delta = None
            rew_delta = ev.get("f03_delta_ba")
            ci_lo = ev.get("f03_ci_low")
            ci_hi = ev.get("f03_ci_high")
            p95_ms = ev.get("e2e_p95_ms")

        elif pname == "wake":
            grafo_fn = (
                f"{ev.get('primary_subgraph') or 'NA'} ({ev.get('provenance') or 'NA'}, "
                f"n={ev.get('n_nodes') or 'NA'}, e={ev.get('n_edges') or 'NA'}): MB novelty gate + REFLEX fast-lane"
            )
            base_col = (
                f"cosine_memory: cov={_fmt_num(ev.get('useful_coverage'))} vs {_fmt_num(ev.get('cosine_coverage'))}, "
                f"call_red={_fmt_pct(ev.get('call_reduction_vs_cosine'))} "
                f"({ev.get('mb_requests') if ev.get('mb_requests') is not None else 'NA'}/"
                f"{ev.get('cosine_requests') if ev.get('cosine_requests') is not None else 'NA'})"
            )
            ctrl_col = (
                f"Δcov={_fmt_num(ev.get('w02_rewired_delta_cov'))} "
                f"IC95=[{_fmt_num(ev.get('w02_rewired_ci_low'))}, {_fmt_num(ev.get('w02_rewired_ci_high'))}] "
                f"(rewired_cov={_fmt_num(ev.get('rewired_coverage'))}, abl_eff={_fmt_num(ev.get('max_ablation_effect'))})"
            )
            demo_col = (
                f"{ev.get('replays_ok') if ev.get('replays_ok') is not None else 'NA'}/"
                f"{ev.get('replays_planned') if ev.get('replays_planned') is not None else 'NA'}"
            )
            mac_col = (
                f"reflex_p95_alone={_fmt_num(ev.get('w03_p95_alone_ms'), 3)}ms, "
                f"load={_fmt_num(ev.get('w03_p95_under_load_ms'), 3)}ms (ratio={_fmt_num(ev.get('w03_p95_ratio'), 3)}x), "
                f"RSS={_fmt_num(ev.get('rss_mib'), 1)}MiB, vlm={ev.get('w05_status')}, t={_fmt_num(ev.get('duration_s'), 1)}s"
            )
            pri_name = "useful_coverage"
            pri_val = ev.get("useful_coverage")
            base_val = ev.get("cosine_coverage")
            sec_name = "call_reduction_vs_cosine"
            sec_delta = ev.get("call_reduction_vs_cosine")
            rew_delta = ev.get("w02_rewired_delta_cov")
            ci_lo = ev.get("w02_rewired_ci_low")
            ci_hi = ev.get("w02_rewired_ci_high")
            p95_ms = ev.get("w03_p95_under_load_ms")

        else:  # governor
            grafo_fn = (
                f"{ev.get('primary_subgraph') or 'NA'} ({ev.get('provenance') or 'NA'}, "
                f"n={ev.get('n_nodes') or 'NA'}, e={ev.get('n_edges') or 'NA'}): MBPolicy loop watchdog"
            )
            base_col = (
                f"{ev.get('best_baseline_name') or 'NA'}: "
                f"rec={_fmt_num(ev.get('holdout_recall'))}, FPR={_fmt_num(ev.get('holdout_fpr'))}, "
                f"BA={_fmt_num(ev.get('holdout_ba'))} vs {_fmt_num(ev.get('best_baseline_ba'))}, "
                f"wasted_red={_fmt_pct(ev.get('wasted_steps_reduction'))}"
            )
            ctrl_col = (
                f"Δcorr={_fmt_num(ev.get('rewired_delta_correct'))} "
                f"IC95=[{_fmt_num(ev.get('rewired_delta_ci_low'))}, {_fmt_num(ev.get('rewired_delta_ci_high'))}] "
                f"(rewired_BA={_fmt_num(ev.get('rewired_median_ba'))}, abl_drop={_fmt_num(ev.get('max_ablation_drop'))})"
            )
            demo_col = (
                f"{ev.get('replays_ok') if ev.get('replays_ok') is not None else 'NA'}/"
                f"{ev.get('replays_planned') if ev.get('replays_planned') is not None else 'NA'}"
            )
            mac_col = (
                f"in_proc_p95={_fmt_num(ev.get('max_in_process_p95_ms'), 3)}ms, "
                f"ipc_p95={_fmt_num(ev.get('max_local_ipc_p95_ms'), 3)}ms, "
                f"RSS={_fmt_num(ev.get('rss_mib'), 1)}MiB, t={_fmt_num(ev.get('duration_s'), 1)}s"
            )
            pri_name = "holdout_ba"
            pri_val = ev.get("holdout_ba")
            base_val = ev.get("best_baseline_ba")
            sec_name = "wasted_steps_reduction"
            sec_delta = ev.get("wasted_steps_reduction")
            rew_delta = ev.get("rewired_delta_correct")
            ci_lo = ev.get("rewired_delta_ci_low")
            ci_hi = ev.get("rewired_delta_ci_high")
            p95_ms = ev.get("max_local_ipc_p95_ms")

        delta_val = (
            float(pri_val) - float(base_val)
            if (isinstance(pri_val, (int, float)) and isinstance(base_val, (int, float)))
            else None
        )

        rows.append(
            {
                "proyecto": p["display_name"],
                "grafo_y_funcion": grafo_fn,
                "baseline_fuerte_y_delta": base_col,
                "control_real_vs_recableado": ctrl_col,
                "demo_repetida": demo_col,
                "medicion_mac_y_dependencias": mac_col,
                "dictamen": dictamen,
                "provenance": ev.get("provenance"),
                "execution_status": ev.get("execution_status"),
                "technical_verdict": ev.get("technical_verdict"),
                "holdout_n": ev.get("holdout_n") if pname != "wake" else ev.get("novel_total_holdout"),
                "primary_metric_name": pri_name,
                "primary_metric_value": round(pri_val, 6) if isinstance(pri_val, float) else pri_val,
                "baseline_name": ev.get("best_baseline_name") if pname != "wake" else "cosine_memory",
                "baseline_value": round(base_val, 6) if isinstance(base_val, float) else base_val,
                "delta_vs_baseline": round(delta_val, 6) if isinstance(delta_val, float) else delta_val,
                "secondary_advantage_name": sec_name,
                "secondary_advantage_delta": round(sec_delta, 6) if isinstance(sec_delta, float) else sec_delta,
                "rewired_delta": round(rew_delta, 6) if isinstance(rew_delta, float) else rew_delta,
                "rewired_ci_low": round(ci_lo, 6) if isinstance(ci_lo, float) else ci_lo,
                "rewired_ci_high": round(ci_hi, 6) if isinstance(ci_hi, float) else ci_hi,
                "replays_ok": ev.get("replays_ok"),
                "replays_planned": ev.get("replays_planned"),
                "p95_ms": round(p95_ms, 4) if isinstance(p95_ms, float) else p95_ms,
                "rss_mib": round(ev.get("rss_mib"), 3) if isinstance(ev.get("rss_mib"), float) else ev.get("rss_mib"),
                "rubric_min": rub["min_score"],
                "rubric_max": rub["max_score"],
            }
        )

    return fieldnames, rows


def _render_decision_md(
    ctx: StageContext,
    scorecard: dict[str, Any],
    comp_rows: list[dict[str, Any]],
) -> str:
    verdict = scorecard["overall_verdict"]
    ev_sent = scorecard["evidence_sentence"]
    projects = scorecard["projects"]
    sens = scorecard["weight_sensitivity"]
    fw_ind = scorecard["factory_wake_independence"]
    risks = scorecard["risks_and_gaps"]
    cont = scorecard.get("continuation")

    lines: list[str] = [
        f"# Decisión Comparativa Mosca_Loca (`{ctx.run_id}`, perfil `{ctx.profile}`)",
        "",
        f"- **Veredicto final:** `{verdict}`",
        f"- **Síntesis de evidencia:** {ev_sent}",
        f"- **Entorno:** Evaluación exclusivamente por software en Mac Mini (`output=virtual_led`; transferencia física a placa pendiente y potencia eléctrica `unmeasured`).",
        "",
        "## 1. Ficha Comparativa Final (Megaplan §8.3)",
        "",
        "| Proyecto | Grafo y función demostrada | Baseline fuerte y delta | Control real vs recableado | Demo repetida | Medición Mac y dependencias | Dictamen |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in comp_rows:
        lines.append(
            f"| {r['proyecto']} | {r['grafo_y_funcion']} | {r['baseline_fuerte_y_delta']} | "
            f"{r['control_real_vs_recableado']} | {r['demo_repetida']} | {r['medicion_mac_y_dependencias']} | "
            f"`{r['dictamen']}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Puerta de Recomendación de 3 Partes (Megaplan §8.2.2)",
            "",
            "| Proyecto | Puerta 1: Demo Mac repetida | Puerta 2a: Aristas FlyWire reales | Puerta 2b: Sensibilidad recableado vs ablación | Puerta 3: Calidad vs baseline | Nivel de puerta |",
            "|---|---|---|---|---|---|",
        ]
    )
    for pname in PROJECT_ORDER:
        p = projects[pname]
        g = p["gate"]
        lines.append(
            f"| {p['display_name']} | `{g['gate_1_reproducible_demo']}` | "
            f"`{g['gate_2_flywire_edges_present']}` (`{p['evidence'].get('provenance') or 'NA'}`) | "
            f"rewiring=`{g['gate_2_structural_rewiring_sensitive']}`, ablation=`{g['gate_2_mechanism_ablation_sensitive']}` | "
            f"`{g['gate_3_operational_vs_baseline']}` | `{g['gate_tier']}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Rúbrica 0–4 con Preservación de `NA` (sin imputación de punto medio)",
            "",
            "| Proyecto | Calidad (0.30) | Cableado (0.25) | Estabilidad (0.20) | Reconstrucción 5h (0.15) | Coste Mac (0.10) | Rango `[min, max]` | Rank |",
            "|---|---:|---:|---:|---:|---:|---|---:|",
        ]
    )
    for pname in scorecard["ranking"]:
        p = projects[pname]
        rub = p["rubric"]
        ax = rub["axes"]
        lines.append(
            f"| {p['display_name']} | {ax['quality']['score']} | {ax['wiring']['score']} | "
            f"{ax['stability']['score']} | {ax['reconstruction']['score']} | {ax['mac_cost']['score']} | "
            f"`[{rub['min_score']:.4f}, {rub['max_score']:.4f}]` | {p['rank']} |"
        )
    if scorecard.get("tie_break_note"):
        lines.append(f"\n- **Desempate:** {scorecard['tie_break_note']}")

    lines.extend(
        [
            "",
            "## 4. Análisis de Sensibilidad de Pesos (±5 puntos en Calidad / Cableado / Estabilidad)",
            "",
            f"- **Ranking base:** `{' > '.join(PROJECT_DISPLAY_NAMES[p] for p in sens['base_ranking'])}`",
            f"- **¿Cambia el ganador (top-1) al mover ±0.05?** `{sens['any_top_changed']}` (`any_order_changed={sens['any_order_changed']}`)",
            "",
            "| Escenario (±0.05) | Ranking resultante | Top-1 | ¿Cambia Top-1? |",
            "|---|---|---|---|",
        ]
    )
    for sc in sens["scenarios"]:
        rk_str = " > ".join(PROJECT_DISPLAY_NAMES[p] for p in sc["ranking"])
        lines.append(
            f"| `{sc['label']}` | {rk_str} | `{PROJECT_DISPLAY_NAMES[sc['top_project']]}` | `{sc['top_changed']}` |"
        )

    lines.extend(
        [
            "",
            "## 5. Independencia Factory → WAKE",
            "",
            f"- {fw_ind['summary']}",
            f"- `factory_execution_status={fw_ind['factory_execution_status']}`, "
            f"`factory_technical_verdict={fw_ind['factory_technical_verdict']}`, "
            f"`wake_reflex_fallback_used={fw_ind['wake_reflex_fallback_used']}`, "
            f"`wake_novelty_gate_passed_independently={fw_ind['wake_novelty_gate_passed_independently']}`, "
            f"`wake_reflex_lane_isolated={fw_ind['wake_reflex_lane_isolated']}`.",
        ]
    )

    if cont is not None:
        lines.extend(
            [
                "",
                "## 6. Candidato de Continuación, Bloqueos y Prueba Decisiva",
                "",
                f"- **Mejor candidato para continuar:** `{cont['best_continuation_display_name']}`",
                f"- **Qué le impide calificar:** `{cont['blocking_reasons']}`",
                f"- **Prueba concreta capaz de cambiar el dictamen:** {cont['decisive_test']}",
            ]
        )

    timed_s = risks.get("timed_reconstruction_s")
    timed_display = f"{timed_s} s" if timed_s is not None else "NA (no timed reconstruction trial)"
    pipe_s = risks.get("pipeline_runtime_s", risks.get("measured_pipeline_duration_s"))
    lines.extend(
        [
            "",
            "## 7. Riesgos de Reconstrucción (ventana de 5 horas) y Brecha de Hardware",
            "",
            (
                f"- **Ventana del evento:** `5 h` (`{risks['five_hour_event_window_s']} s`) | "
                f"**`pipeline_runtime_s`:** `{pipe_s} s` | "
                f"**`timed_reconstruction_s`:** `{timed_display}` "
                f"(`rebuild_feasible_within_5h={risks['rebuild_feasible_within_5h']}`)."
            ),
            f"- **Transferencia a placa física:** `{risks['hardware_board_transfer']}`.",
            f"- **Potencia física:** `{risks['physical_power_watts']}`.",
            f"- **Generalización entre especímenes:** `{risks['cross_specimen_transfer']}`.",
            "",
            "## 8. Casos Representativos y Replays por Proyecto (Éxito, FP, FN)",
            "",
        ]
    )
    for pname in PROJECT_ORDER:
        ev = projects[pname]["evidence"]
        ex = ev["case_examples"]
        lines.extend(
            [
                f"### {projects[pname]['display_name']}",
                f"- **Caso exitoso:** {ex['success']}",
                f"- **Falso positivo (FP):** {ex['false_positive']}",
                f"- **Falso negativo (FN):** {ex['false_negative']}",
            ]
        )
        if pname == "governor":
            lines.append("- **Replays narrados:** `../03_governor/replay_justified_pause.md`, `../03_governor/replay_productive_retry.md`")
        lines.append("")

    return "\n".join(lines)


def _render_reproducer_md(
    ctx: StageContext,
    scorecard: dict[str, Any],
) -> str:
    env_path = ctx.env_dir / "env.json"
    env_data: dict[str, Any] = {}
    if env_path.is_file():
        try:
            env_data = read_json(env_path)
        except CorruptArtifactError:
            env_data = {}

    git_sha, git_dirty = get_git_info(ctx.repo_root)
    tree_sha = compute_code_tree_sha(ctx.repo_root)
    git_line = (
        f"`{git_sha}` (dirty=`{git_dirty}`, tree_sha256=`{tree_sha}`)"
        if git_sha
        else f"`no-git-repo` (code_tree_sha256=`{tree_sha}`, fingerprint=`{ctx.code_sha}`)"
    )

    uv_lock_path = ctx.repo_root / "uv.lock"
    uv_lock_sha = sha256_file(uv_lock_path) if uv_lock_path.is_file() else "missing"

    artifact_hashes: dict[str, str] = {
        "uv.lock": uv_lock_sha,
        "code_tree": tree_sha,
        "config_hash": ctx.config_hash,
        "dataset_lock_hash": ctx.dataset_lock_hash,
    }
    candidate_files = [
        ("00_env/env.json", ctx.env_dir / "env.json"),
        ("00_env/inputs.lock.json", ctx.env_dir / "inputs.lock.json"),
        ("01_factory/stage.json", ctx.run_dir / "01_factory" / "stage.json"),
        ("01_factory/graph_manifest.json", ctx.run_dir / "01_factory" / "graph_manifest.json"),
        ("01_factory/frozen.json", ctx.run_dir / "01_factory" / "frozen.json"),
        ("01_factory/shared_reflex.json", ctx.run_dir / "01_factory" / "shared_reflex.json"),
        ("01_factory/parity.json", ctx.run_dir / "01_factory" / "parity.json"),
        ("01_factory/benchmark.json", ctx.run_dir / "01_factory" / "benchmark.json"),
        ("02_wake/stage.json", ctx.run_dir / "02_wake" / "stage.json"),
        ("02_wake/graph_manifest.json", ctx.run_dir / "02_wake" / "graph_manifest.json"),
        ("02_wake/dependency_reflex.json", ctx.run_dir / "02_wake" / "dependency_reflex.json"),
        ("02_wake/frozen.json", ctx.run_dir / "02_wake" / "frozen.json"),
        ("02_wake/backend_latency.json", ctx.run_dir / "02_wake" / "backend_latency.json"),
        ("03_governor/stage.json", ctx.run_dir / "03_governor" / "stage.json"),
        ("03_governor/graph_manifest.json", ctx.run_dir / "03_governor" / "graph_manifest.json"),
        ("03_governor/frozen.json", ctx.run_dir / "03_governor" / "frozen.json"),
        ("03_governor/benchmarks.json", ctx.run_dir / "03_governor" / "benchmarks.json"),
        ("04_compare/scorecard.json", ctx.stage_dir / "scorecard.json"),
        ("04_compare/comparison.csv", ctx.stage_dir / "comparison.csv"),
    ]
    for label, fpath in candidate_files:
        artifact_hashes[label] = sha256_file(fpath) if fpath.is_file() else "missing"

    ram_bytes = env_data.get("total_ram_bytes")
    ram_gib = f"{int(ram_bytes) / (1024**3):.2f} GiB" if isinstance(ram_bytes, (int, float)) else "NA"

    lines = [
        f"# Reproducer Manifest (`{ctx.run_id}`, profile `{ctx.profile}`)",
        "",
        "## 1. Exact CLI Commands",
        "```bash",
        f"uv run --locked mosca doctor --profile {ctx.profile}",
        "uv run --locked mosca data fetch --sources flywire-lite",
        "uv run --locked mosca data inspect --sources flywire-lite",
        f"uv run --locked mosca run --sequence factory,wake,governor,compare --profile {ctx.profile} --run-id {ctx.run_id}",
        f"uv run --locked mosca compare --run-id {ctx.run_id}",
        "```",
        "",
        "## 2. Code Revision & Mac Platform Summary",
        f"- **Git / Code Revision:** {git_line}",
        f"- **Hardware Model:** `{env_data.get('hw_model', 'NA')}` (`{env_data.get('arch', 'NA')}`)",
        f"- **macOS Version / Build:** `{env_data.get('macos_version', 'NA')}` (`{env_data.get('build_version', 'NA')}`)",
        f"- **RAM / Logical CPUs:** `{ram_gib}` / `{env_data.get('cpu_logical', 'NA')}`",
        f"- **Python / uv / clang:** `{env_data.get('python_version', 'NA')}` / `{env_data.get('uv_version', 'NA')}` / `{env_data.get('clang_version', 'NA')}`",
        f"- **Low Power Mode / Memory Pressure:** `{env_data.get('low_power_mode', 'NA')}` / `{env_data.get('memory_pressure', 'NA')}`",
        f"- **Master Seed:** `{ctx.master_seed}`",
        f"- **Overall Verdict:** `{scorecard['overall_verdict']}`",
        "",
        "## 3. Exact Data Fetch & Verification Steps",
        "```bash",
        "uv sync --locked --group dev",
        "uv run --locked mosca data fetch --sources flywire-lite",
        "uv run --locked mosca data inspect --sources flywire-lite",
        "# Offline verification (after cache populated):",
        "uv run --locked mosca data fetch --sources flywire-lite --offline",
        "```",
        "",
        "## 4. Short Reproducible Smoke Command per Project",
        "```bash",
        "# 1) CONNECTOME-FACTORY",
        "uv run --locked mosca run --sequence factory --profile smoke --run-id smoke-factory --offline",
        "",
        "# 2) DROSOPHILA-WAKE",
        "uv run --locked mosca run --sequence wake --profile smoke --run-id smoke-wake --offline",
        "",
        "# 3) MB-GOVERNOR",
        "uv run --locked mosca run --sequence governor --profile smoke --run-id smoke-governor --offline",
        "",
        "# 4) Full end-to-end + compare",
        "uv run --locked mosca run --sequence factory,wake,governor,compare --profile smoke --run-id smoke-all --offline",
        "```",
        "",
        "## 5. Input & Artifact SHA-256 Hashes",
        "| Artifact | SHA-256 |",
        "|---|---|",
    ]
    for label, digest in artifact_hashes.items():
        lines.append(f"| `{label}` | `{digest}` |")
    lines.append("")
    return "\n".join(lines)


def run_stage(ctx: StageContext) -> StageStatus:
    """Execute Stage 04 (`04_compare`) and emit `decision.md`, `scorecard.json`, `comparison.csv`, `reproducer.md`, `stage.json`."""
    started_utc = utc_now_iso()
    t0 = time.monotonic()
    stage_dir = ctx.stage_dir
    stage_dir.mkdir(parents=True, exist_ok=True)

    scorecard = build_scorecard(ctx.run_dir, configs=ctx.configs)
    scorecard["run_id"] = ctx.run_id
    scorecard["profile"] = ctx.profile
    scorecard["generated_utc"] = utc_now_iso()

    write_json(stage_dir / "scorecard.json", scorecard)

    comp_fields, comp_rows = _build_comparison_rows(scorecard)
    write_csv_atomic(stage_dir / "comparison.csv", comp_fields, comp_rows)

    decision_md = _render_decision_md(ctx, scorecard, comp_rows)
    atomic_write_text(stage_dir / "decision.md", decision_md)

    reproducer_md = _render_reproducer_md(ctx, scorecard)
    atomic_write_text(stage_dir / "reproducer.md", reproducer_md)

    projects = scorecard["projects"]
    pending_reasons: list[str] = []
    any_missing_or_blocked = False
    for pname in PROJECT_ORDER:
        ev = projects[pname]["evidence"]
        st = ev.get("execution_status")
        if not ev.get("stage_present") or st == "blocked":
            any_missing_or_blocked = True
            pending_reasons.append(f"upstream_{pname}_{st}")
        elif st == "partial":
            pending_reasons.append(f"upstream_{pname}_partial")

    overall_v = scorecard["overall_verdict"]
    if overall_v == "recomendado":
        tech_verdict = "passes"
    elif overall_v == "candidato provisional" or any_missing_or_blocked:
        tech_verdict = "inconclusive"
    else:
        tech_verdict = "fails"

    status = StageStatus(
        stage="compare",
        run_id=ctx.run_id,
        execution_status="complete",
        technical_verdict=tech_verdict,
        started_utc=started_utc,
        finished_utc=utc_now_iso(),
        duration_s=round(time.monotonic() - t0, 4),
        inputs={
            "profile": ctx.profile,
            "run_dir": str(ctx.run_dir),
        },
        input_hashes={
            "dataset_lock_hash": ctx.dataset_lock_hash,
            **ctx.upstream_hashes,
        },
        code_git_sha=ctx.code_sha,
        config_hash=ctx.config_hash,
        seeds={"master_seed": ctx.master_seed},
        metrics_summary={
            "overall_verdict": overall_v,
            "selected_project": scorecard.get("selected_project"),
            "ranking": scorecard.get("ranking"),
            "weight_sensitivity_top_changed": scorecard["weight_sensitivity"]["any_top_changed"],
            "rubric_bounds": {
                p: [
                    projects[p]["rubric"]["min_score"],
                    projects[p]["rubric"]["max_score"],
                ]
                for p in PROJECT_ORDER
            },
        },
        pending_reasons=pending_reasons,
        error_log_path=None,
    )
    write_json(stage_dir / "stage.json", status.to_dict())
    return status


__all__ = ["run_stage"]
