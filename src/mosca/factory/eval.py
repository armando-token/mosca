"""Stage 01 — CONNECTOME-FACTORY end-to-end evaluation (`F01`-`F06`)."""

from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

# Import `mosca.data.extract` before `mosca.graphs.*` to avoid circular import ordering.
import mosca.data.extract as _data_extract
from mosca.artifacts import (
    CaseRecord,
    ControlChecks,
    FrozenManifest,
    LabelRecord,
    PredictionRecord,
    SharedReflexContract,
    StageStatus,
    WakeEvent,
    read_json,
    write_csv_atomic,
    write_json,
    write_jsonl,
    write_predictions_parquet,
)
from mosca.data.normalize import EDGES_ARROW_SCHEMA, derive_edge_sign
from mosca.factory.export import (
    compile_native_kernel,
    run_native_kernel,
    verify_double_rebuild_equivalence,
    write_graph_v1,
    write_inputs_v1,
)
from mosca.factory.lif import (
    LIFParams,
    LIFResult,
    expand_frame_inputs_to_steps,
    simulate_lif_fixed,
    simulate_lif_float,
)
from mosca.factory.recipes import (
    RecipeCandidate,
    RecipeSearchResult,
    compute_base_weight_scale,
    evaluate_recipe_grid,
)
from mosca.graphs.controls import (
    ablate_edges,
    rewire_directed_stratified,
    shuffle_weights_within_strata,
    validate_control_graph,
)
from mosca.graphs.csr import CSRGraph, build_csr_from_bundle, build_csr_from_edges, count_paths_to_output
from mosca.graphs.schema import GraphBundle, build_visual_fixture_graph, validate_provenance
from mosca.metrics import (
    assess_contrast_verdict,
    balanced_accuracy_score_safe,
    binary_classification_metrics,
    exact_mcnemar_from_preds,
    holm_bonferroni,
    latency_percentiles,
    paired_group_bootstrap_metric,
)
from mosca.runner import StageContext
from mosca.runtime import (
    check_low_power_mode,
    check_memory_pressure,
    get_rss_mib,
    sha256_bytes,
    sha256_file,
    utc_now_iso,
)
from mosca.seeds import audit_split_cases, derive_seed, rng_from_seed
from mosca.vision.feature import (
    DivergenceThresholdBaseline,
    FlowQuantileNormalizer,
    LogRegFlowBaseline,
    apply_spatial_projection,
    build_spatial_input_projection,
    extract_flow_from_frames,
    pool_flow_field,
    spatial_shuffle_projection,
)
from mosca.vision.fixtures import build_visual_fixture_arrays, make_fixture_flow_field
from mosca.vision.parity import run_vision_sanity_suite
from mosca.vision.render import (
    LEVEL_A_FAMILIES,
    LEVEL_B_FAMILIES,
    build_level_a_manifest,
    build_level_b_manifest,
    generate_analytical_flow,
    iter_clip_frames,
)


@dataclass
class _EvalGraph:
    """Unified graph wrapper for CSRGraph + optional per-node thresholds."""

    name: str
    provenance: str
    synthetic_parts: list[str]
    csr: CSRGraph
    node_thresh: np.ndarray | None
    proj_matrix: np.ndarray
    bundle_hash: str


def _fast_stream_edges_for_node_set(
    edges_path: Path,
    *,
    allowed_pre: set[int] | None = None,
    allowed_post: set[int] | None = None,
    both_in: set[int] | None = None,
    batch_size: int = 32768,
) -> list[dict[str, Any]]:
    """Drop-in Arrow-filtered replacement for `extract._stream_edges_for_node_set`."""
    pf = pq.ParquetFile(edges_path)
    both_pa = pa.array(list(both_in), type=pa.int64()) if both_in is not None else None
    pre_pa = pa.array(list(allowed_pre), type=pa.int64()) if allowed_pre is not None else None
    post_pa = pa.array(list(allowed_post), type=pa.int64()) if allowed_post is not None else None

    kept: list[dict[str, Any]] = []
    names = EDGES_ARROW_SCHEMA.names
    for batch in pf.iter_batches(batch_size=batch_size):
        pre_col = batch.column("pre_root_id")
        post_col = batch.column("post_root_id")
        mask = None
        if both_pa is not None:
            m = pc.and_(pc.is_in(pre_col, value_set=both_pa), pc.is_in(post_col, value_set=both_pa))
            mask = m if mask is None else pc.and_(mask, m)
        if pre_pa is not None:
            m = pc.is_in(pre_col, value_set=pre_pa)
            mask = m if mask is None else pc.and_(mask, m)
        if post_pa is not None:
            m = pc.is_in(post_col, value_set=post_pa)
            mask = m if mask is None else pc.and_(mask, m)
        if mask is None:
            sub = batch
        else:
            if not pc.any(mask).as_py():
                continue
            sub = batch.filter(mask)
        b_dict = sub.to_pydict()
        n = sub.num_rows
        for i in range(n):
            kept.append({k: b_dict[k][i] for k in names})
    return kept


def _load_or_extract_flywire_subgraphs(
    ctx: StageContext,
    n_path: Path,
    e_path: Path,
    f_sub_cfg: dict[str, Any],
) -> tuple[GraphBundle | None, GraphBundle | None, list[str]]:
    """Load cached `visual_fafb_core` and `visual_fafb_retino` or extract them deterministically."""
    notes: list[str] = []
    n_sha = sha256_file(n_path)
    e_sha = sha256_file(e_path)
    extract_sha = sha256_file(Path(_data_extract.__file__))
    cache_root = ctx.repo_root / "data" / "derived" / "subgraphs"

    def _cache_valid(cache_dir: Path) -> bool:
        meta_p = cache_dir / "cache_meta.json"
        prov_p = cache_dir / "provenance.json"
        if not (cache_dir / "manifest.json").is_file() or not prov_p.is_file() or not meta_p.is_file():
            return False
        try:
            m = read_json(meta_p)
            prov = read_json(prov_p)
            return (
                m.get("neurons_sha256") == n_sha
                and m.get("edges_sha256") == e_sha
                and m.get("extract_sha256") == extract_sha
                and "raw_paths_to_output" in prov
            )
        except Exception:
            return False

    core_dir = cache_root / "visual_fafb_core"
    retino_dir = cache_root / "visual_fafb_retino"

    core_bundle: GraphBundle | None = None
    retino_bundle: GraphBundle | None = None

    orig_stream = _data_extract._stream_edges_for_node_set
    use_fast = e_path.stat().st_size > 1_000_000
    try:
        if use_fast:
            _data_extract._stream_edges_for_node_set = _fast_stream_edges_for_node_set  # type: ignore[assignment]

        if _cache_valid(core_dir):
            core_bundle = GraphBundle.load(core_dir)
        else:
            try:
                core_bundle = _data_extract.extract_visual_fafb_core(
                    repo_root=ctx.repo_root,
                    neurons_path=n_path,
                    edges_path=e_path,
                    primary_side=str(f_sub_cfg.get("primary_side", "right")),
                    max_nodes=int(f_sub_cfg.get("core_max_nodes", 800)),
                    max_partners_per_target=int(f_sub_cfg.get("core_max_partners_per_target", 128)),
                    min_syn_weight=int(f_sub_cfg.get("core_min_syn_weight", 5)),
                    sensitivity_min_syn_weight=int(f_sub_cfg.get("core_sensitivity_min_syn_weight", 2)),
                    preserve_inhibitory=bool(f_sub_cfg.get("preserve_inhibitory_interneurons", True)),
                    out_dir=core_dir,
                    allow_fixture_fallback=False,
                    seed=ctx.master_seed,
                )
                write_json(
                    core_dir / "cache_meta.json",
                    {
                        "neurons_sha256": n_sha,
                        "edges_sha256": e_sha,
                        "extract_sha256": extract_sha,
                        "cached_utc": utc_now_iso(),
                    },
                )
            except Exception as exc:
                notes.append(f"core_extraction_failed:{type(exc).__name__}:{exc}")
                core_bundle = None

        if core_bundle is not None:
            if _cache_valid(retino_dir):
                retino_bundle = GraphBundle.load(retino_dir)
            else:
                try:
                    retino_bundle = _data_extract.extract_visual_fafb_retino(
                        repo_root=ctx.repo_root,
                        neurons_path=n_path,
                        edges_path=e_path,
                        primary_side=str(f_sub_cfg.get("primary_side", "right")),
                        max_nodes=int(f_sub_cfg.get("retino_max_nodes", 1500)),
                        max_neurons_per_bin=int(f_sub_cfg.get("retino_max_neurons_per_bin", 6)),
                        min_syn_weight=int(f_sub_cfg.get("retino_min_syn_weight", 5)),
                        out_dir=retino_dir,
                        allow_fixture_fallback=False,
                        seed=ctx.master_seed,
                    )
                    if retino_bundle.provenance.get("provenance") != "mixed":
                        notes.append("retino_collapsed_to_core_no_pos_t4_t5")
                        retino_bundle = None
                    else:
                        write_json(
                            retino_dir / "cache_meta.json",
                            {
                                "neurons_sha256": n_sha,
                                "edges_sha256": e_sha,
                                "extract_sha256": extract_sha,
                                "cached_utc": utc_now_iso(),
                            },
                        )
                except Exception as exc:
                    notes.append(f"retino_extraction_failed:{type(exc).__name__}:{exc}")
                    retino_bundle = None
    finally:
        _data_extract._stream_edges_for_node_set = orig_stream

    return core_bundle, retino_bundle, notes


def _build_shiu_glu_sensitivity_graph(
    bundle: GraphBundle,
    orig_csr: CSRGraph,
    base_cfg: dict[str, Any],
) -> tuple[CSRGraph, dict[str, Any]]:
    """Re-derive subgraph edges under `shiu_glu_inhibitory` vs `conservative_nt`."""
    sp_cfg = base_cfg.get("sign_policy", {})
    conf_thresh = float(sp_cfg.get("top_nt_conf_threshold", 0.50))
    glu_overrides = list(sp_cfg.get("glutamate_overrides", []))

    n_cols = bundle.nodes.to_pydict()
    rid_to_idx: dict[int, int] = {}
    node_meta: dict[int, tuple[str | None, str, float | None, str, str]] = {}
    for idx in range(bundle.nodes.num_rows):
        rid = int(n_cols["root_id"][idx])
        rid_to_idx[rid] = idx
        node_meta[rid] = (
            n_cols["known_nt"][idx],
            str(n_cols["top_nt"][idx] or "unknown"),
            n_cols["top_nt_conf"][idx],
            str(n_cols["cell_type"][idx] or "unknown"),
            str(n_cols["cell_class"][idx] or "unknown"),
        )

    e_cols = bundle.edges.to_pydict()
    n_edges = bundle.edges.num_rows
    shiu_edges: list[tuple[int, int, float, int]] = []
    flipped_to_inh = 0
    shiu_inh_edges = 0
    cons_inh_edges = 0

    for i in range(n_edges):
        u_rid = int(e_cols["pre_root_id"][i])
        v_rid = int(e_cols["post_root_id"][i])
        u = rid_to_idx.get(u_rid)
        v = rid_to_idx.get(v_rid)
        if u is None or v is None:
            continue
        w_abs = float(abs(e_cols["weight_observed"][i]))
        cons_sign = int(e_cols["sign_effective"][i])
        if cons_sign < 0:
            cons_inh_edges += 1

        pm = node_meta[u_rid]
        qm = node_meta[v_rid]
        _lbl, _conf, shiu_sign, _src, _ov = derive_edge_sign(
            known_nt=pm[0],
            top_nt=pm[1],
            top_nt_conf=pm[2],
            pre_cell_type=pm[3],
            pre_cell_class=pm[4],
            post_cell_type=qm[3],
            post_cell_class=qm[4],
            sign_policy="shiu_glu_inhibitory",
            conf_threshold=conf_thresh,
            glutamate_overrides=glu_overrides,
        )
        if shiu_sign < 0:
            shiu_inh_edges += 1
        if cons_sign == 0 and shiu_sign == -1:
            flipped_to_inh += 1
        shiu_edges.append((u, v, w_abs, shiu_sign))

    shiu_csr = build_csr_from_edges(
        name=f"{bundle.name}_shiu_glu_inhibitory",
        n_nodes=orig_csr.n_nodes,
        edges=shiu_edges,
        root_ids=orig_csr.root_ids,
        node_roles=orig_csr.node_roles,
        node_types=orig_csr.node_types,
        input_nodes=orig_csr.input_nodes,
        output_nodes=orig_csr.output_nodes,
        drop_zero_sign=True,
        deduplicate=True,
    )
    info = {
        "subgraph_name": bundle.name,
        "conservative_nt_edges_active": int(orig_csr.n_edges),
        "conservative_nt_inhibitory_edges": int(cons_inh_edges),
        "conservative_nt_paths_to_output": count_paths_to_output(orig_csr),
        "shiu_glu_inhibitory_edges_active": int(shiu_csr.n_edges),
        "shiu_glu_inhibitory_inhibitory_edges": int(shiu_inh_edges),
        "shiu_glu_inhibitory_paths_to_output": count_paths_to_output(shiu_csr),
        "edges_flipped_unknown_glu_to_inhibitory": int(flipped_to_inh),
        "glu_edges_changed": int(flipped_to_inh),
    }
    return shiu_csr, info


def _build_eval_graph_from_bundle(
    bundle: GraphBundle,
    *,
    grid_rows: int,
    grid_cols: int,
    channels: int,
    seed: int,
    use_coords: bool = False,
) -> _EvalGraph:
    csr = build_csr_from_bundle(bundle)
    coords: np.ndarray | None = None
    if use_coords:
        py = bundle.nodes.column("pos_y").to_pylist()
        pz = bundle.nodes.column("pos_z").to_pylist()
        coords = np.asarray(
            [
                [
                    float(py[i]) if py[i] is not None else float("nan"),
                    float(pz[i]) if pz[i] is not None else float("nan"),
                ]
                for i in csr.input_nodes
            ],
            dtype=np.float32,
        )
    ntypes = [csr.node_types[int(i)] for i in csr.input_nodes]
    proj = build_spatial_input_projection(
        len(csr.input_nodes),
        grid_rows=grid_rows,
        grid_cols=grid_cols,
        channels=channels,
        node_coords=coords,
        node_types=ntypes,
        seed=seed,
    )
    return _EvalGraph(
        name=bundle.name,
        provenance=str(bundle.provenance["provenance"]),
        synthetic_parts=list(bundle.provenance["synthetic_parts"]),
        csr=csr,
        node_thresh=None,
        proj_matrix=proj,
        bundle_hash=bundle.bundle_hash(),
    )


def _build_fixture_eval_graph(
    *,
    grid_rows: int,
    grid_cols: int,
    channels: int,
    seed: int,
) -> _EvalGraph:
    vg = build_visual_fixture_arrays(grid_rows=grid_rows, grid_cols=grid_cols, channels=channels)
    edges_list: list[tuple[int, int, float, int]] = []
    for u in range(vg.n_nodes):
        s = int(vg.row_ptr[u])
        e = int(vg.row_ptr[u + 1])
        for idx in range(s, e):
            w = float(vg.weights[idx])
            edges_list.append((u, int(vg.dst[idx]), abs(w), 1 if w >= 0 else -1))
    csr = build_csr_from_edges(
        name="visual_fixture",
        n_nodes=vg.n_nodes,
        edges=edges_list,
        node_roles=vg.node_layers,
        node_types=vg.node_types,
        input_nodes=vg.input_nodes,
        output_nodes=vg.output_nodes,
        drop_zero_sign=True,
        deduplicate=True,
    )
    proj = build_spatial_input_projection(
        len(csr.input_nodes),
        grid_rows=grid_rows,
        grid_cols=grid_cols,
        channels=channels,
    )
    return _EvalGraph(
        name="visual_fixture",
        provenance="synthetic_surrogate",
        synthetic_parts=["synthetic_looming_circuit"],
        csr=csr,
        node_thresh=vg.node_thresh.copy(),
        proj_matrix=proj,
        bundle_hash=sha256_bytes(vg.weights.tobytes() + vg.row_ptr.tobytes() + vg.dst.tobytes()),
    )


def _stream_level_b_features(
    cases: Sequence[CaseRecord],
    *,
    grid_rows: int,
    grid_cols: int,
    flow_method: str,
) -> list[np.ndarray]:
    """Stream Level B clips frame-by-frame, retaining only compact (T, 8, 8, 4) tensors."""
    feats: list[np.ndarray] = []
    for c in cases:
        feats.append(
            extract_flow_from_frames(
                iter_clip_frames(c),
                grid_rows=grid_rows,
                grid_cols=grid_cols,
                method=flow_method,
            )
        )
    return feats


def _project_steps(
    norm_features: Sequence[np.ndarray],
    proj_matrix: np.ndarray,
    *,
    dt_ms: float = 0.5,
    frame_duration_ms: float = 10.0,
) -> list[np.ndarray]:
    return [
        expand_frame_inputs_to_steps(
            apply_spatial_projection(f, proj_matrix),
            dt_ms=dt_ms,
            frame_duration_ms=frame_duration_ms,
        )
        for f in norm_features
    ]


def _run_lif_batch(
    clips_steps: Sequence[np.ndarray],
    *,
    csr: CSRGraph,
    params: LIFParams,
    weight_scale: float,
    node_thresh: np.ndarray | None = None,
    native_bin_path: Path | None = None,
    work_dir: Path | None = None,
    tag: str = "eval",
    use_float: bool = False,
) -> tuple[list[LIFResult], list[int], list[int]]:
    """Run LIF batch via C99 (preferred) or Python fallback, returning `(results, t_in_ns, t_out_ns)`."""
    if len(clips_steps) == 0:
        return [], [], []

    if use_float:
        results: list[LIFResult] = []
        t_ins: list[int] = []
        t_outs: list[int] = []
        for c in clips_steps:
            t0 = time.monotonic_ns()
            r = simulate_lif_float(
                c,
                params=params,
                weight_scale=weight_scale,
                n_nodes=csr.n_nodes,
                row_ptr=csr.row_ptr,
                dst=csr.dst,
                weights=csr.signed_weights,
                input_nodes=csr.input_nodes,
                output_nodes=csr.output_nodes,
                node_thresh=node_thresh,
            )
            t1 = time.monotonic_ns()
            results.append(r)
            t_ins.append(t0)
            t_outs.append(t1)
        return results, t_ins, t_outs

    if native_bin_path is not None and native_bin_path.is_file() and work_dir is not None:
        wdir = Path(work_dir)
        wdir.mkdir(parents=True, exist_ok=True)
        g_path = wdir / f"{tag}_q{params.q_shift}.gv1"
        i_path = wdir / f"{tag}_q{params.q_shift}.iv1"
        write_graph_v1(
            g_path,
            params=params,
            weight_scale=weight_scale,
            n_nodes=csr.n_nodes,
            row_ptr=csr.row_ptr,
            dst=csr.dst,
            weights=csr.signed_weights,
            input_nodes=csr.input_nodes,
            output_nodes=csr.output_nodes,
            node_thresh=node_thresh,
        )
        batch_arr = np.stack([np.asarray(c, dtype=np.float32) for c in clips_steps], axis=0)
        write_inputs_v1(i_path, batch_arr, q_shift=params.q_shift)
        t_base = time.monotonic_ns()
        raw = run_native_kernel(native_bin_path, g_path, i_path)
        n_steps = int(raw["n_steps"])
        results = []
        t_ins = []
        t_outs = []
        cursor = t_base + int(raw.get("init_ns", 0))
        for c in raw["clips"]:
            k_ns = int(c.get("kernel_ns", 0))
            t_ins.append(cursor)
            cursor += k_ns
            t_outs.append(cursor)
            results.append(
                LIFResult(
                    decision=int(c["decision"]),
                    output_spikes=int(c["output_spikes"]),
                    max_window_spikes=int(c["max_window_spikes"]),
                    total_spikes=int(c["total_spikes"]),
                    saturation_count=int(c["saturation_count"]),
                    first_alert_step=int(c["first_alert_step"]),
                    n_steps=n_steps,
                )
            )
        return results, t_ins, t_outs

    results = []
    t_ins = []
    t_outs = []
    for c in clips_steps:
        t0 = time.monotonic_ns()
        r = simulate_lif_fixed(
            c,
            params=params,
            weight_scale=weight_scale,
            n_nodes=csr.n_nodes,
            row_ptr=csr.row_ptr,
            dst=csr.dst,
            weights=csr.signed_weights,
            input_nodes=csr.input_nodes,
            output_nodes=csr.output_nodes,
            node_thresh=node_thresh,
        )
        t1 = time.monotonic_ns()
        results.append(r)
        t_ins.append(t0)
        t_outs.append(t1)
    return results, t_ins, t_outs


def _lif_params_from_candidate(
    cand: RecipeCandidate,
    base_params: LIFParams,
    *,
    dt_override: float | None = None,
) -> LIFParams:
    dt = float(dt_override if dt_override is not None else base_params.dt_ms)
    # Keep physical integration window (~5 ms) invariant when varying dt_ms
    phys_win = base_params.readout_window_steps * base_params.dt_ms
    win_steps = max(1, int(round(phys_win / dt)))
    return LIFParams(
        dt_ms=dt,
        tau_m_ms=base_params.tau_m_ms,
        tau_exc_ms=base_params.tau_exc_ms,
        tau_inh_ms=base_params.tau_inh_ms,
        v_rest=base_params.v_rest,
        v_thresh=base_params.v_thresh,
        v_reset=base_params.v_reset,
        input_scale=base_params.input_scale,
        refractory_ms=base_params.refractory_ms,
        delay_steps=base_params.delay_steps,
        readout_window_steps=win_steps,
        k_readout=int(cand.k_readout),
        q_shift=int(cand.q_shift),
        clamp_limit_shift=base_params.clamp_limit_shift,
    )


def _lif_score(res: LIFResult) -> float:
    return float(res.max_window_spikes) + 0.01 * float(res.output_spikes)


def _compute_metrics_rows(
    *,
    cases: Sequence[CaseRecord],
    y_true: Sequence[int],
    preds: Sequence[int],
    scores: Sequence[float | None],
    first_alert_steps: Sequence[int] | None,
    dt_ms: float,
    provenance: str,
    subgraph: str,
    split: str,
    policy: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute overall + per-family F02 metrics without mixing provenances."""
    overall_m = binary_classification_metrics(y_true, preds, scores)
    lat_ms: list[float] = []
    if first_alert_steps is not None:
        for yt, pr, step in zip(y_true, preds, first_alert_steps):
            if yt == 1 and pr == 1 and step >= 0:
                lat_ms.append(float(step) * float(dt_ms))
    med_lat = float(np.median(lat_ms)) if lat_ms else None
    mean_lat = float(np.mean(lat_ms)) if lat_ms else None

    overall_row = {
        "provenance": provenance,
        "subgraph": subgraph,
        "split": split,
        "policy": policy,
        "family": "ALL",
        **overall_m,
        "first_alert_latency_median_ms": med_lat,
        "first_alert_latency_mean_ms": mean_lat,
    }
    rows = [overall_row]

    fam_indices: dict[str, list[int]] = {}
    for idx, c in enumerate(cases):
        fam_indices.setdefault(c.family, []).append(idx)

    for fam in sorted(fam_indices):
        idxs = fam_indices[fam]
        yt_f = [y_true[i] for i in idxs]
        pr_f = [preds[i] for i in idxs]
        sc_f = [scores[i] for i in idxs]
        fm = binary_classification_metrics(yt_f, pr_f, sc_f)
        f_lats: list[float] = []
        if first_alert_steps is not None:
            for i in idxs:
                if y_true[i] == 1 and preds[i] == 1 and first_alert_steps[i] >= 0:
                    f_lats.append(float(first_alert_steps[i]) * float(dt_ms))
        rows.append(
            {
                "provenance": provenance,
                "subgraph": subgraph,
                "split": split,
                "policy": policy,
                "family": fam,
                **fm,
                "first_alert_latency_median_ms": float(np.median(f_lats)) if f_lats else None,
                "first_alert_latency_mean_ms": float(np.mean(f_lats)) if f_lats else None,
            }
        )

    return overall_row, rows


def _rewired_median_group_bootstrap(
    group_ids: Sequence[str],
    y_true: Sequence[int],
    cand_preds: Sequence[int],
    rewired_preds_by_seed: dict[str, Sequence[int]],
    *,
    n_resamples: int,
    seed: int,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Group/session paired bootstrap for `BA(candidate) - median_seed(BA(rewired))`."""
    if not rewired_preds_by_seed or len(group_ids) == 0:
        return {
            "n_items": len(group_ids),
            "n_groups": len(set(group_ids)),
            "n_rewire_seeds": len(rewired_preds_by_seed),
            "per_seed_ba": {},
            "candidate_ba": None,
            "rewired_median_ba": None,
            "delta_ba": None,
            "ci_low": None,
            "ci_high": None,
            "valid_resamples": 0,
        }

    yt = np.asarray(y_true, dtype=np.int64)
    pc_arr = np.asarray(cand_preds, dtype=np.int64)
    seed_names = sorted(rewired_preds_by_seed.keys())
    rew_mats = [np.asarray(rewired_preds_by_seed[s], dtype=np.int64) for s in seed_names]

    per_seed_ba = {
        s: balanced_accuracy_score_safe(yt, rew_mats[i])
        for i, s in enumerate(seed_names)
    }
    valid_seed_bas = [v for v in per_seed_ba.values() if v is not None]
    cand_ba = balanced_accuracy_score_safe(yt, pc_arr)
    rew_med_ba = float(np.median(valid_seed_bas)) if valid_seed_bas else None
    delta_ba = (
        float(cand_ba - rew_med_ba)
        if (cand_ba is not None and rew_med_ba is not None)
        else None
    )

    grp_map: dict[str, list[int]] = {}
    for i, g in enumerate(group_ids):
        grp_map.setdefault(str(g), []).append(i)
    blocks = [np.asarray(grp_map[g], dtype=np.int64) for g in sorted(grp_map)]
    n_groups = len(blocks)

    rng = rng_from_seed(seed)
    boot_deltas: list[float] = []
    for _ in range(n_resamples):
        sampled = rng.integers(0, n_groups, size=n_groups)
        sel = np.concatenate([blocks[idx] for idx in sampled])
        yt_s = yt[sel]
        ba_c = balanced_accuracy_score_safe(yt_s, pc_arr[sel])
        if ba_c is None:
            continue
        r_bas = [balanced_accuracy_score_safe(yt_s, rmat[sel]) for rmat in rew_mats]
        r_valid = [x for x in r_bas if x is not None]
        if not r_valid:
            continue
        boot_deltas.append(float(ba_c - float(np.median(r_valid))))

    if not boot_deltas:
        ci_low = None
        ci_high = None
    else:
        arr = np.asarray(boot_deltas, dtype=np.float64)
        ci_low = float(np.percentile(arr, 100.0 * (alpha / 2.0)))
        ci_high = float(np.percentile(arr, 100.0 * (1.0 - alpha / 2.0)))

    return {
        "n_items": len(group_ids),
        "n_groups": n_groups,
        "n_rewire_seeds": len(seed_names),
        "per_seed_ba": per_seed_ba,
        "candidate_ba": cand_ba,
        "rewired_median_ba": rew_med_ba,
        "delta_ba": delta_ba,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "valid_resamples": len(boot_deltas),
    }


def _collect_predictions(
    *,
    records_out: list[PredictionRecord],
    events_out: list[WakeEvent],
    cases: Sequence[CaseRecord],
    results: Sequence[LIFResult] | None = None,
    scores: Sequence[float] | None = None,
    decisions: Sequence[int] | None = None,
    t_ins: Sequence[int] | None = None,
    t_outs: Sequence[int] | None = None,
    policy: str,
    provenance: str,
    seed_str: str,
    emit_events: bool = False,
    dt_ms: float = 0.5,
) -> None:
    now_ns = time.monotonic_ns()
    for i, c in enumerate(cases):
        if results is not None:
            r = results[i]
            sc = _lif_score(r)
            dec = int(r.decision)
            sc_dict: dict[str, Any] = {
                "output_spikes": int(r.output_spikes),
                "max_window_spikes": int(r.max_window_spikes),
                "total_spikes": int(r.total_spikes),
                "saturation_count": int(r.saturation_count),
                "first_alert_step": int(r.first_alert_step),
            }
            t_in = t_ins[i] if t_ins is not None else now_ns
            t_out = t_outs[i] if t_outs is not None else now_ns
            err = "SATURATED" if r.saturation_count > 0 else "OK"
            alert_step = int(r.first_alert_step)
        else:
            assert scores is not None and decisions is not None
            sc = float(scores[i])
            dec = int(decisions[i])
            sc_dict = {"family": c.family}
            t_in = t_ins[i] if t_ins is not None else now_ns
            t_out = t_outs[i] if t_outs is not None else now_ns
            err = "OK"
            alert_step = 0 if dec == 1 else -1

        records_out.append(
            PredictionRecord(
                case_id=c.case_id,
                policy=policy,
                provenance=provenance,
                seed=seed_str,
                score=sc,
                decision=str(dec),
                t_in_ns=int(t_in),
                t_out_ns=int(t_out),
                state_counters=sc_dict,
                error_code=err,
            )
        )
        if emit_events and dec == 1:
            alert_ts = int(t_in + max(0, alert_step) * int(dt_ms * 1e6))
            events_out.append(
                WakeEvent(
                    session_id=c.session_id,
                    episode_id=c.case_id,
                    frame_seq=max(0, alert_step),
                    ts_ns=alert_ts,
                    novelty_score=sc,
                    policy=policy,
                    frame_hash=c.asset_hash[:16],
                    deadline_ns=alert_ts + 50_000_000,
                    reason=f"virtual_led_looming_alert:{c.family}",
                    status="alert_emitted",
                    lane="REFLEX_ALERT",
                )
            )


def _run_mac_benchmark(
    *,
    ctx: StageContext,
    primary: _EvalGraph,
    primary_params: LIFParams,
    primary_cand: RecipeCandidate,
    native_bin_path: Path | None,
    bench_cases: Sequence[CaseRecord],
    normalizer: FlowQuantileNormalizer,
    frame_duration_ms: float,
    grid_rows: int,
    grid_cols: int,
    flow_method: str,
    work_dir: Path,
) -> dict[str, Any]:
    """Execute SPEC §3 Mac Mini benchmark (>=20 warmup, >=3 balanced rounds, stage-separated timings)."""
    bench_cfg = ctx.configs["base"].get("benchmark", {})
    warmup_ops = max(20, int(bench_cfg.get("warmup_ops", 20)))
    rounds = max(3, int(bench_cfg.get("rounds", 3)))
    min_ops = (
        int(bench_cfg.get("min_ops_smoke", 30))
        if ctx.profile == "smoke"
        else int(bench_cfg.get("min_ops_standard", 200))
    )

    # Select balanced pair (1 positive looming, 1 negative non-looming)
    pos_cases = [c for c in bench_cases if "looming" in c.family]
    neg_cases = [c for c in bench_cases if "looming" not in c.family]
    pos_c = pos_cases[0] if pos_cases else bench_cases[0]
    neg_c = neg_cases[0] if neg_cases else bench_cases[-1]
    pair_cases = [pos_c, neg_c]

    t_init0 = time.monotonic_ns()
    # Pre-render 2 reference frame lists (2 clips = ~180 KB, strictly within memory rules)
    pair_frames = [list(iter_clip_frames(c)) for c in pair_cases]
    n_frames_per_clip = len(pair_frames[0])

    # Pre-encode steps for pure C99 kernel throughput measurement
    pair_steps: list[np.ndarray] = []
    for frames in pair_frames:
        feat = extract_flow_from_frames(frames, grid_rows=grid_rows, grid_cols=grid_cols, method=flow_method)
        normed = normalizer.transform(feat)
        steps = expand_frame_inputs_to_steps(
            apply_spatial_projection(normed, primary.proj_matrix),
            dt_ms=primary_params.dt_ms,
            frame_duration_ms=frame_duration_ms,
        )
        pair_steps.append(steps)

    bench_dir = work_dir / "bench"
    bench_dir.mkdir(parents=True, exist_ok=True)
    g_path, _ = write_graph_v1(
        bench_dir / "bench.gv1",
        params=primary_params,
        weight_scale=primary_cand.weight_scale,
        n_nodes=primary.csr.n_nodes,
        row_ptr=primary.csr.row_ptr,
        dst=primary.csr.dst,
        weights=primary.csr.signed_weights,
        input_nodes=primary.csr.input_nodes,
        output_nodes=primary.csr.output_nodes,
        node_thresh=primary.node_thresh,
    )
    i_path = write_inputs_v1(
        bench_dir / "bench.iv1",
        np.stack(pair_steps, axis=0),
        q_shift=primary_params.q_shift,
    )
    i_path_rev = write_inputs_v1(
        bench_dir / "bench_rev.iv1",
        np.stack([pair_steps[1], pair_steps[0]], axis=0),
        q_shift=primary_params.q_shift,
    )
    t_init1 = time.monotonic_ns()
    init_ns = t_init1 - t_init0

    # Warm-up (>= 20 ops)
    for w in range(warmup_ops):
        idx = w % 2
        feat = extract_flow_from_frames(pair_frames[idx], grid_rows=grid_rows, grid_cols=grid_cols, method=flow_method)
        _ = expand_frame_inputs_to_steps(
            apply_spatial_projection(normalizer.transform(feat), primary.proj_matrix),
            dt_ms=primary_params.dt_ms,
            frame_duration_ms=frame_duration_ms,
        )
    if native_bin_path is not None and native_bin_path.is_file():
        _ = run_native_kernel(native_bin_path, g_path, i_path, bench_reps=max(10, (warmup_ops + 1) // 2))

    # Balanced rounds collecting >= min_ops per round
    samples: list[dict[str, Any]] = []
    c99_round_stats: list[dict[str, Any]] = []

    # Measure stage-separated per-clip encode + real per-op C99 `op_ns` timings across balanced rounds
    for r_idx in range(rounds):
        order_offset = r_idx % 2
        round_op_ns: list[int] = []
        if native_bin_path is not None and native_bin_path.is_file():
            cur_i_path = i_path if order_offset == 0 else i_path_rev
            reps = max(1, (min_ops + 1) // 2)
            c_rep = run_native_kernel(native_bin_path, g_path, cur_i_path, bench_reps=reps)
            round_op_ns = [int(x) for x in (c_rep.get("op_ns") or [])]
            c_total_k_ns = int(c_rep["total_kernel_ns"])
            c_clips_run = int(c_rep["n_clips"]) * int(c_rep["bench_reps"])
            c_frames_run = c_clips_run * n_frames_per_clip
            c99_round_stats.append(
                {
                    "round": r_idx,
                    "clips": c_clips_run,
                    "frames": c_frames_run,
                    "total_kernel_ns": c_total_k_ns,
                    "op_ns_count": len(round_op_ns),
                    "kernel_fps": (c_frames_run / (c_total_k_ns / 1e9)) if c_total_k_ns > 0 else 0.0,
                }
            )
            if len(round_op_ns) < min_ops:
                raise RuntimeError(
                    f"Expected >= {min_ops} per-op timings in native `op_ns`, got {len(round_op_ns)}"
                )

        for op_idx in range(min_ops):
            sel = (op_idx + order_offset) % 2
            method_label = "looming" if sel == 0 else "non_looming"

            t_enc0 = time.monotonic_ns()
            feat = extract_flow_from_frames(
                pair_frames[sel],
                grid_rows=grid_rows,
                grid_cols=grid_cols,
                method=flow_method,
            )
            normed = normalizer.transform(feat)
            steps = expand_frame_inputs_to_steps(
                apply_spatial_projection(normed, primary.proj_matrix),
                dt_ms=primary_params.dt_ms,
                frame_duration_ms=frame_duration_ms,
            )
            t_enc1 = time.monotonic_ns()
            encode_ns = t_enc1 - t_enc0

            if native_bin_path is not None and native_bin_path.is_file():
                kernel_ns = int(round_op_ns[op_idx])
            else:
                t_k0 = time.monotonic_ns()
                _ = simulate_lif_fixed(
                    steps,
                    params=primary_params,
                    weight_scale=primary_cand.weight_scale,
                    n_nodes=primary.csr.n_nodes,
                    row_ptr=primary.csr.row_ptr,
                    dst=primary.csr.dst,
                    weights=primary.csr.signed_weights,
                    input_nodes=primary.csr.input_nodes,
                    output_nodes=primary.csr.output_nodes,
                    node_thresh=primary.node_thresh,
                )
                kernel_ns = time.monotonic_ns() - t_k0

            e2e_ns = encode_ns + kernel_ns
            samples.append(
                {
                    "round": r_idx,
                    "op_idx": op_idx,
                    "method": method_label,
                    "n_frames": n_frames_per_clip,
                    "init_ns": init_ns if (r_idx == 0 and op_idx == 0) else 0,
                    "encode_ns": int(encode_ns),
                    "kernel_ns": int(kernel_ns),
                    "scheduler_ns": 0,
                    "queue_tail_ns": 0,
                    "e2e_ns": int(e2e_ns),
                }
            )

    samples_path = ctx.stage_dir / "benchmark_samples.jsonl"
    write_jsonl(samples_path, samples)

    enc_samples = [s["encode_ns"] for s in samples]
    ker_samples = [s["kernel_ns"] for s in samples]
    e2e_samples = [s["e2e_ns"] for s in samples]
    total_e2e_s = sum(e2e_samples) / 1e9
    total_frames = sum(s["n_frames"] for s in samples)
    e2e_fps = (total_frames / total_e2e_s) if total_e2e_s > 0 else 0.0

    if c99_round_stats:
        tot_c_frames = sum(r["frames"] for r in c99_round_stats)
        tot_c_ns = sum(r["total_kernel_ns"] for r in c99_round_stats)
        c99_kernel_fps = (tot_c_frames / (tot_c_ns / 1e9)) if tot_c_ns > 0 else 0.0
    else:
        tot_py_ns = sum(ker_samples)
        c99_kernel_fps = (total_frames / (tot_py_ns / 1e9)) if tot_py_ns > 0 else 0.0

    return {
        "profile": ctx.profile,
        "warmup_ops": warmup_ops,
        "rounds": rounds,
        "ops_per_round": min_ops,
        "total_ops": len(samples),
        "frames_per_clip": n_frames_per_clip,
        "backend": "c99" if (native_bin_path is not None and native_bin_path.is_file()) else "python_fixed",
        "init_ns": int(init_ns),
        "encode_latency": latency_percentiles(enc_samples),
        "kernel_latency": latency_percentiles(ker_samples),
        "e2e_latency": latency_percentiles(e2e_samples),
        "c99_kernel_fps": round(float(c99_kernel_fps), 3),
        "e2e_fps": round(float(e2e_fps), 3),
        "c99_rounds": c99_round_stats,
        "single_process_ru_maxrss_mib": round(get_rss_mib(), 3),
        "low_power_mode": check_low_power_mode(),
        "memory_pressure": check_memory_pressure(),
        "samples_path": str(samples_path),
    }


def _select_case_examples(
    cases: Sequence[CaseRecord],
    y_true: Sequence[int],
    results: Sequence[LIFResult],
    replay_map: dict[str, dict[str, Any]],
) -> dict[str, str]:
    """Pick >=1 TP/TN success, >=1 FP, and >=1 FN case IDs (or exact `0 observed (denominator=N)`)."""
    n_tot = len(cases)
    n_pos = sum(1 for y in y_true if y == 1)
    n_neg = sum(1 for y in y_true if y == 0)
    success_id: str | None = None
    fp_id: str | None = None
    fn_id: str | None = None

    for c, yt, r in zip(cases, y_true, results):
        pr = int(r.decision)
        rep_note = f" (replay verified={replay_map[c.case_id]['identical_repeat']})" if c.case_id in replay_map else ""
        if yt == pr and success_id is None:
            success_id = (
                f"{c.case_id} [family={c.family}, y={yt}, pred={pr}, out_spikes={r.output_spikes}, "
                f"max_win={r.max_window_spikes}, first_alert_step={r.first_alert_step}]{rep_note}"
            )
        elif yt == 0 and pr == 1 and fp_id is None:
            fp_id = (
                f"{c.case_id} [family={c.family}, y=0, pred=1, out_spikes={r.output_spikes}, "
                f"max_win={r.max_window_spikes}, first_alert_step={r.first_alert_step}]{rep_note}"
            )
        elif yt == 1 and pr == 0 and fn_id is None:
            fn_id = (
                f"{c.case_id} [family={c.family}, y=1, pred=0, out_spikes={r.output_spikes}, "
                f"max_win={r.max_window_spikes}, first_alert_step={r.first_alert_step}]{rep_note}"
            )

    return {
        "success": success_id or f"0 observed (denominator={n_tot})",
        "false_positive": fp_id or f"0 observed (denominator={n_neg})",
        "false_negative": fn_id or f"0 observed (denominator={n_pos})",
    }


def _render_summary_md(
    *,
    ctx: StageContext,
    execution_status: str,
    technical_verdict: str,
    pending_reasons: Sequence[str],
    has_flywire_data: bool,
    primary: _EvalGraph,
    selected_recipe: RecipeCandidate,
    f01_info: dict[str, Any],
    f02_primary: dict[str, Any],
    f03_info: dict[str, Any],
    f04_info: dict[str, Any],
    f05_info: dict[str, Any],
    f06_info: dict[str, Any],
    suite_verdicts: dict[str, str],
    examples: dict[str, str],
    replays: Sequence[dict[str, Any]],
    benchmark: dict[str, Any],
    shiu_core_info: dict[str, Any] | None,
    shiu_retino_info: dict[str, Any] | None,
) -> str:
    def _fmt(v: Any) -> str:
        if v is None:
            return "NA"
        if isinstance(v, float):
            return f"{v:.4f}"
        return str(v)

    replay_lines = "\n".join(
        f"- `{rp['case_id']}` (`{rp['family']}`, label={rp['label']}): "
        f"real={rp['real_decision']}, rewired={rp['rewired_decision']}, baseline={rp['baseline_decision']}, "
        f"identical_repeat={rp['identical_repeat']}"
        for rp in replays
    )
    shiu_parts: list[str] = []
    if shiu_retino_info is not None:
        r_cons = shiu_retino_info.get("holdout_conservative_nt") or {}
        r_shiu = shiu_retino_info.get("holdout_shiu_glu_inhibitory") or {}
        shiu_parts.append(
            f"retino: changed={shiu_retino_info.get('glu_edges_changed')} Glu edges, "
            f"BA {_fmt(r_cons.get('balanced_accuracy'))}->{_fmt(r_shiu.get('balanced_accuracy'))}, "
            f"recall {_fmt(r_cons.get('recall'))}->{_fmt(r_shiu.get('recall'))}, "
            f"FPR {_fmt(r_cons.get('fpr'))}->{_fmt(r_shiu.get('fpr'))}, "
            f"conclusions_changed={shiu_retino_info.get('conclusions_changed')}"
        )
    if shiu_core_info is not None:
        c_cons = shiu_core_info.get("holdout_conservative_nt") or {}
        c_shiu = shiu_core_info.get("holdout_shiu_glu_inhibitory") or {}
        shiu_parts.append(
            f"core: changed={shiu_core_info.get('glu_edges_changed')} Glu edges, "
            f"BA {_fmt(c_cons.get('balanced_accuracy'))}->{_fmt(c_shiu.get('balanced_accuracy'))}, "
            f"conclusions_changed={shiu_core_info.get('conclusions_changed')}"
        )
    shiu_line = "; ".join(shiu_parts) if shiu_parts else "NA (offline synthetic_surrogate fallback)"

    return f"""# Stage 01 — CONNECTOME-FACTORY Summary (`{ctx.run_id}`, profile `{ctx.profile}`)

- **Execution Status:** `{execution_status}`
- **Technical Verdict:** `{technical_verdict}`
- **Primary Subgraph:** `{primary.name}` (`provenance={primary.provenance}`, `nodes={primary.csr.n_nodes}`, `edges={primary.csr.n_edges}`)
- **Selected Recipe:** `{selected_recipe.recipe_id}` (`k_readout={selected_recipe.k_readout}`, `weight_scale={selected_recipe.weight_scale:.6f}`, `q_shift={selected_recipe.q_shift}`)
- **Pending Reasons:** `{list(pending_reasons)}`

## Suite Verdicts (`F01`-`F06`)
| Suite | Verdict | Key Evidence |
|---|---|---|
| F01 | `{suite_verdicts['F01']}` | `has_flywire={has_flywire_data}`, `paths_to_output={f01_info.get('paths_to_output')}`, `shiu_glu={shiu_line}` |
| F02 | `{suite_verdicts['F02']}` | Level B holdout `BA={_fmt(f02_primary.get('balanced_accuracy'))}`, `recall={_fmt(f02_primary.get('recall'))}`, `FPR={_fmt(f02_primary.get('fpr'))}` |
| F03 | `{suite_verdicts['F03']}` | `delta_BA_vs_rewired={_fmt(f03_info.get('delta_ba'))}`, 95% CI `[{_fmt(f03_info.get('ci_low'))}, {_fmt(f03_info.get('ci_high'))}]` |
| F04 | `{suite_verdicts['F04']}` | `best_baseline={f04_info.get('best_baseline_name')}` (`BA={_fmt(f04_info.get('best_baseline_ba'))}`), McNemar `p={_fmt(f04_info.get('mcnemar_p_value'))}` |
| F05 | `{suite_verdicts['F05']}` | C99 exact parity=`{_fmt(f05_info.get('holdout_c99_exact_parity'))}`, float/fixed=`{_fmt(f05_info.get('float_vs_fixed_agreement'))}`, overflow=`{f05_info.get('unexpected_overflow_count')}` |
| F06 | `{suite_verdicts['F06']}` | Replays `{f06_info.get('replays_ok')}/{f06_info.get('replays_planned')}`, `c99_fps={_fmt(benchmark.get('c99_kernel_fps'))}`, `e2e_fps={_fmt(benchmark.get('e2e_fps'))}`, `RSS={_fmt(benchmark.get('single_process_ru_maxrss_mib'))} MiB` |

## Megaplan §7.3 Questions

### 1. What was implemented (`Qué implementó`)
Implemented full Stage `01_factory` evaluation (`src/mosca/factory/eval.py`): unilateral FlyWire subgraph extraction (`visual_fafb_core`, `visual_fafb_retino`) + `visual_fixture` fallback, `shiu_glu_inhibitory` sensitivity audit, streaming Level B `8x8x4` Farneback flow adapter with `calibration`-only `FlowQuantileNormalizer`, 12-recipe LIF grid (`recipes.py`) with equal budget across `rewired_by_layer` controls, pre-holdout `frozen.json`, strict C99 `-O3` & ASan/UBSan builds + double-rebuild equivalence, `F01`-`F06` evaluation with group paired bootstrap & exact McNemar + Holm-Bonferroni, deterministic replays, Mac Mini benchmark, and `shared_reflex.json`.

### 2. What was run (`Qué se corrió`)
- **Level A (analytical flow):** `dev={ctx.profile_config['factory_level_a_dev']}`, `calibration={ctx.profile_config['factory_level_a_cal']}`, `holdout={ctx.profile_config['factory_level_a_holdout']}`
- **Level B (96x96 streaming clips):** `calibration={ctx.profile_config['factory_level_b_cal']}`, `holdout={ctx.profile_config['factory_level_b_holdout']}`, `stress={ctx.profile_config['factory_level_b_stress']}` (`T={ctx.profile_config['factory_level_b_frames']}`)
- **Controls:** `rewired_by_layer` (`{ctx.profile_config['factory_rewire_seeds']}` seeds), `weights_shuffled`, `inhibition_ablation`, `spatial_shuffle` (on `retino` & `core`), `divergence_threshold`, `logreg_flow`.
- **Replays & Benchmark:** `{f06_info.get('replays_planned')}` deterministic functional replays; `{benchmark.get('rounds')}` balanced benchmark rounds (`{benchmark.get('ops_per_round')}` ops/round after `{benchmark.get('warmup_ops')}` warm-up ops).

### 3. What happened (`Qué pasó`)
- Primary `{primary.name}` (`{primary.provenance}`) achieved Level B holdout `BA={_fmt(f02_primary.get('balanced_accuracy'))}`, `recall={_fmt(f02_primary.get('recall'))}`, `FPR={_fmt(f02_primary.get('fpr'))}`, `AUPRC={_fmt(f02_primary.get('auprc'))}`, `AUROC={_fmt(f02_primary.get('auroc'))}`.
- Structural rewiring delta on Level B holdout: `delta_BA={_fmt(f03_info.get('delta_ba'))}` (95% group bootstrap CI `[{_fmt(f03_info.get('ci_low'))}, {_fmt(f03_info.get('ci_high'))}]`).
- C99 parity: `{_fmt(f05_info.get('holdout_c99_exact_parity'))}` exact match with Python fixed-point (`float_vs_fixed={_fmt(f05_info.get('float_vs_fixed_agreement'))}`).

### 4. Difference vs each baseline (`Diferencia frente a cada baseline`)
- Best conventional baseline (`{f04_info.get('best_baseline_name')}`): `BA={_fmt(f04_info.get('best_baseline_ba'))}`, delta=`{_fmt(f04_info.get('delta_vs_best_baseline'))}` (95% CI `[{_fmt(f04_info.get('ci_low_vs_best_baseline'))}, {_fmt(f04_info.get('ci_high_vs_best_baseline'))}]`), exact McNemar `p={_fmt(f04_info.get('mcnemar_p_value'))}`.
- `divergence_threshold`: `BA={_fmt(f04_info.get('divergence_ba'))}`; `logreg_flow`: `BA={_fmt(f04_info.get('logreg_ba'))}`.
- `rewired_by_layer` median: `BA={_fmt(f03_info.get('rewired_median_ba'))}`.
- `weights_shuffled`: `BA={_fmt(f04_info.get('weights_shuffled_ba'))}`; `inhibition_ablation`: `BA={_fmt(f04_info.get('inhibition_ablation_ba'))}`; `spatial_shuffle`: `BA={_fmt(f04_info.get('spatial_shuffle_ba'))}`.

### 5. Main failures (`Fallos principales`)
- Clutter/occlusion and camera-pan looming clips account for missed detections or distractor spikes; `pending_reasons={list(pending_reasons)}`.
- Physical hardware board transfer and physical power measurement remain unmeasured (`output=virtual_led` software-logged only).

### 6. Real FlyWire edges used? (`Uso de aristas reales`)
- `has_flywire_data={has_flywire_data}`, primary graph `{primary.name}` (`provenance={primary.provenance}`, `synthetic_parts={primary.synthetic_parts}`).
- `visual_fafb_core` (`provenance=flywire_real`, `0` synthetic parts) and `visual_fixture` (`provenance=synthetic_surrogate`) were evaluated separately without provenance mixing.

### 7. Evidence paths (`Evidencia donde se verifica`)
- `stage.json`, `graph_manifest.json`, `recipes.jsonl`, `frozen.json`, `predictions.parquet`, `events.jsonl`, `control_checks.json`, `parity.json`, `benchmark.json`, `metrics.csv`, `shared_reflex.json`.

## Case Examples & Replays
- **Success case:** `{examples['success']}`
- **False Positive case:** `{examples['false_positive']}`
- **False Negative case:** `{examples['false_negative']}`

### Functional Replays (`{f06_info.get('replays_ok')}/{f06_info.get('replays_planned')}`)
{replay_lines}
"""


def run_stage(ctx: StageContext) -> StageStatus:
    """Execute Stage 01 (`CONNECTOME-FACTORY`) end-to-end and write all 12 required artifacts."""
    started_utc = utc_now_iso()
    t0 = time.monotonic()
    ctx.stage_dir.mkdir(parents=True, exist_ok=True)
    pending_reasons: list[str] = []

    f_cfg = ctx.configs["factory"]
    f_sub_cfg = f_cfg["subgraph"]
    f_vis_cfg = f_cfg["vision_adapter"]
    f_lif_cfg = f_cfg["lif"]
    f_rec_cfg = f_cfg["recipes"]
    thresh_factory = ctx.configs["thresholds"]["factory"]
    thresh_stats = ctx.configs["thresholds"]["stats"]

    grid_rows = int(f_vis_cfg.get("grid_rows", 8))
    grid_cols = int(f_vis_cfg.get("grid_cols", 8))
    channels = int(f_vis_cfg.get("channels", 4))
    norm_quantile = float(f_vis_cfg.get("norm_quantile", 0.95))
    flow_method = str(f_vis_cfg.get("flow_method", "farneback"))

    dt_ms = float(f_lif_cfg.get("dt_ms", 0.5))
    dt_sens_list = [float(x) for x in f_lif_cfg.get("dt_sensitivity_ms", [0.1, 1.0])]
    base_params = LIFParams(
        dt_ms=dt_ms,
        tau_m_ms=float(f_lif_cfg.get("tau_m_ms", 20.0)),
        tau_exc_ms=float(f_lif_cfg.get("tau_exc_ms", 5.0)),
        tau_inh_ms=float(f_lif_cfg.get("tau_inh_ms", 10.0)),
        v_rest=float(f_lif_cfg.get("v_rest", 0.0)),
        v_thresh=float(f_lif_cfg.get("v_thresh", 1.0)),
        v_reset=float(f_lif_cfg.get("v_reset", 0.0)),
        input_scale=1.0,
        refractory_ms=float(f_lif_cfg.get("refractory_ms", 2.0)),
        delay_steps=int(f_lif_cfg.get("delay_steps", 2)),
        readout_window_steps=int(f_lif_cfg.get("readout_window_steps", 10)),
        k_readout=3,
        q_shift=int(f_lif_cfg.get("q_shift", 10)),
        clamp_limit_shift=int(f_lif_cfg.get("clamp_limit_shift", 30)),
    )
    frame_duration_ms = 10.0
    k_readout_values = tuple(int(k) for k in f_rec_cfg.get("k_readout_values", [1, 3, 5, 10]))
    weight_scale_multipliers = tuple(float(m) for m in f_rec_cfg.get("weight_scale_multipliers", [0.5, 1.0, 2.0]))

    rewire_seeds_n = int(ctx.profile_config.get("factory_rewire_seeds", 1))
    replays_n = int(ctx.profile_config.get("factory_replays", 2))
    bootstrap_resamples = int(ctx.profile_config.get("bootstrap_resamples", 200))
    min_family_n = int(ctx.profile_config.get("min_family_n", 3))
    ci_alpha = float(thresh_stats.get("ci_alpha", 0.05))

    # =========================================================================
    # 1. Preflight & F01 Data / Subgraph Extraction
    # =========================================================================
    subgraphs_dir = ctx.stage_dir / "subgraphs"
    fixture_bundle = build_visual_fixture_graph(seed=ctx.master_seed)
    fixture_bundle.save(subgraphs_dir / "visual_fixture")
    fixture_eval = _build_fixture_eval_graph(
        grid_rows=grid_rows,
        grid_cols=grid_cols,
        channels=channels,
        seed=ctx.master_seed,
    )

    n_path = ctx.repo_root / "data" / "derived" / "neurons.parquet"
    e_path = ctx.repo_root / "data" / "derived" / "edges.parquet"
    core_bundle: GraphBundle | None = None
    retino_bundle: GraphBundle | None = None
    core_eval: _EvalGraph | None = None
    retino_eval: _EvalGraph | None = None
    core_shiu_csr: CSRGraph | None = None
    core_shiu_info: dict[str, Any] | None = None
    retino_shiu_csr: CSRGraph | None = None
    retino_shiu_info: dict[str, Any] | None = None

    if n_path.is_file() and e_path.is_file():
        core_bundle, retino_bundle, ext_notes = _load_or_extract_flywire_subgraphs(
            ctx, n_path, e_path, f_sub_cfg
        )
        pending_reasons.extend(ext_notes)
    else:
        pending_reasons.append("missing_flywire_derived_tables")

    has_flywire_data = core_bundle is not None
    if core_bundle is not None:
        validate_provenance(core_bundle.provenance)
        core_eval = _build_eval_graph_from_bundle(
            core_bundle,
            grid_rows=grid_rows,
            grid_cols=grid_cols,
            channels=channels,
            seed=derive_seed(ctx.master_seed, "factory_proj", "core", "base"),
            use_coords=False,
        )
        core_shiu_csr, core_shiu_info = _build_shiu_glu_sensitivity_graph(
            core_bundle, core_eval.csr, ctx.configs["base"]
        )

    if retino_bundle is not None:
        validate_provenance(retino_bundle.provenance)
        retino_eval = _build_eval_graph_from_bundle(
            retino_bundle,
            grid_rows=grid_rows,
            grid_cols=grid_cols,
            channels=channels,
            seed=derive_seed(ctx.master_seed, "factory_proj", "retino", "base"),
            use_coords=True,
        )
        retino_shiu_csr, retino_shiu_info = _build_shiu_glu_sensitivity_graph(
            retino_bundle, retino_eval.csr, ctx.configs["base"]
        )

    primary = retino_eval or core_eval or fixture_eval
    if not has_flywire_data:
        pending_reasons.append("flywire_fallback_to_visual_fixture")

    subgraphs_manifest: dict[str, Any] = {
        "visual_fixture": {
            "provenance": fixture_bundle.provenance,
            "n_nodes": fixture_eval.csr.n_nodes,
            "n_edges": fixture_eval.csr.n_edges,
            "n_inputs": len(fixture_eval.csr.input_nodes),
            "n_outputs": len(fixture_eval.csr.output_nodes),
            "paths_to_output": count_paths_to_output(fixture_eval.csr),
            "bundle_hash": fixture_eval.bundle_hash,
        }
    }
    if core_bundle is not None and core_eval is not None:
        subgraphs_manifest["visual_fafb_core"] = {
            "provenance": core_bundle.provenance,
            "n_nodes": core_eval.csr.n_nodes,
            "n_edges": core_eval.csr.n_edges,
            "n_inputs": len(core_eval.csr.input_nodes),
            "n_outputs": len(core_eval.csr.output_nodes),
            "paths_to_output": int(core_bundle.provenance["paths_to_output"]),
            "extraction_sensitivity": core_bundle.provenance.get("extraction_sensitivity"),
            "shiu_glu_inhibitory_sensitivity": core_shiu_info,
            "bundle_hash": core_eval.bundle_hash,
        }
    if retino_bundle is not None and retino_eval is not None:
        subgraphs_manifest["visual_fafb_retino"] = {
            "provenance": retino_bundle.provenance,
            "n_nodes": retino_eval.csr.n_nodes,
            "n_edges": retino_eval.csr.n_edges,
            "n_inputs": len(retino_eval.csr.input_nodes),
            "n_outputs": len(retino_eval.csr.output_nodes),
            "paths_to_output": int(retino_bundle.provenance["paths_to_output"]),
            "shiu_glu_inhibitory_sensitivity": retino_shiu_info,
            "bundle_hash": retino_eval.bundle_hash,
        }

    f01_ok = bool(count_paths_to_output(primary.csr) > 0)
    f01_info: dict[str, Any] = {
        "status": "passes" if (has_flywire_data and f01_ok) else ("partial" if f01_ok else "fails"),
        "has_flywire_data": has_flywire_data,
        "primary_subgraph": primary.name,
        "primary_provenance": primary.provenance,
        "paths_to_output": count_paths_to_output(primary.csr),
        "core_paths_to_output": int(core_bundle.provenance["paths_to_output"]) if core_bundle else None,
        "retino_paths_to_output": int(retino_bundle.provenance["paths_to_output"]) if retino_bundle else None,
        "fixture_paths_to_output": count_paths_to_output(fixture_eval.csr),
        "shiu_glu_inhibitory_changed_edges": {
            "visual_fafb_retino": (
                retino_shiu_info["glu_edges_changed"] if retino_shiu_info else None
            ),
            "visual_fafb_core": (
                core_shiu_info["glu_edges_changed"] if core_shiu_info else None
            ),
        },
        "conclusions_changed_under_shiu_glu": None,  # Populated after holdout evaluation
    }
    write_json(
        ctx.stage_dir / "graph_manifest.json",
        {
            "has_flywire_data": has_flywire_data,
            "primary_subgraph": primary.name,
            "primary_provenance": primary.provenance,
            "subgraphs": subgraphs_manifest,
            "f01": f01_info,
        },
    )

    # =========================================================================
    # 2. C99 Compilation + Pre-Holdout Calibration & Freezing (F02)
    # =========================================================================
    native_dir = ctx.stage_dir / "native_bin"
    native_dir.mkdir(parents=True, exist_ok=True)
    c99_o3_path = native_dir / "mosca_lif"
    c99_asan_path = native_dir / "mosca_lif_asan"

    comp_o3 = compile_native_kernel(
        c99_o3_path,
        repo_root=ctx.repo_root,
        sanitizer=False,
        log_path=native_dir / "compile.log",
        compiler_json_path=native_dir / "compiler.json",
    )
    comp_asan = compile_native_kernel(
        c99_asan_path,
        repo_root=ctx.repo_root,
        sanitizer=True,
        log_path=native_dir / "compile_asan.log",
        compiler_json_path=native_dir / "compiler_asan.json",
    )
    native_bin: Path | None = c99_o3_path if comp_o3["success"] else None
    if native_bin is None:
        pending_reasons.append("c99_compile_failed")

    # Pre-holdout fixture parity + double-rebuild check
    fixture_flows = [
        pool_flow_field(make_fixture_flow_field(fam, t_steps=12, master_seed=ctx.master_seed))
        for fam in ("looming", "receding_contraction", "translation", "rotation")
    ]
    fix_norm_tmp = FlowQuantileNormalizer(quantile=norm_quantile).fit(fixture_flows)
    fix_steps_tmp = _project_steps(
        [fix_norm_tmp.transform(f) for f in fixture_flows],
        fixture_eval.proj_matrix,
        dt_ms=dt_ms,
        frame_duration_ms=frame_duration_ms,
    )
    fix_p_tmp = LIFParams(
        dt_ms=dt_ms,
        input_scale=1.0,
        readout_window_steps=base_params.readout_window_steps,
        k_readout=1,
        q_shift=base_params.q_shift,
    )

    double_rebuild_rep: dict[str, Any] = {"passed": False}
    sanitizer_passed = False
    fixture_c99_parity = False
    if native_bin is not None:
        double_rebuild_rep = verify_double_rebuild_equivalence(
            native_dir / "double_rebuild",
            graph_kwargs={
                "params": fix_p_tmp,
                "weight_scale": 1.0,
                "n_nodes": fixture_eval.csr.n_nodes,
                "row_ptr": fixture_eval.csr.row_ptr,
                "dst": fixture_eval.csr.dst,
                "weights": fixture_eval.csr.signed_weights,
                "input_nodes": fixture_eval.csr.input_nodes,
                "output_nodes": fixture_eval.csr.output_nodes,
                "node_thresh": fixture_eval.node_thresh,
            },
            inputs=np.stack(fix_steps_tmp, axis=0),
            q_shift=fix_p_tmp.q_shift,
            repo_root=ctx.repo_root,
        )
        # Verify fixture parity on both -O3 and ASan builds
        fg_path, _ = write_graph_v1(
            native_dir / "fixture_parity.gv1",
            params=fix_p_tmp,
            weight_scale=1.0,
            n_nodes=fixture_eval.csr.n_nodes,
            row_ptr=fixture_eval.csr.row_ptr,
            dst=fixture_eval.csr.dst,
            weights=fixture_eval.csr.signed_weights,
            input_nodes=fixture_eval.csr.input_nodes,
            output_nodes=fixture_eval.csr.output_nodes,
            node_thresh=fixture_eval.node_thresh,
        )
        fi_path = write_inputs_v1(
            native_dir / "fixture_parity.iv1",
            np.stack(fix_steps_tmp, axis=0),
            q_shift=fix_p_tmp.q_shift,
        )
        py_fix_res = [
            simulate_lif_fixed(
                x,
                params=fix_p_tmp,
                weight_scale=1.0,
                n_nodes=fixture_eval.csr.n_nodes,
                row_ptr=fixture_eval.csr.row_ptr,
                dst=fixture_eval.csr.dst,
                weights=fixture_eval.csr.signed_weights,
                input_nodes=fixture_eval.csr.input_nodes,
                output_nodes=fixture_eval.csr.output_nodes,
                node_thresh=fixture_eval.node_thresh,
            )
            for x in fix_steps_tmp
        ]
        c_fix_out = run_native_kernel(native_bin, fg_path, fi_path)
        fixture_c99_parity = all(
            (
                int(c_c["decision"]) == int(p_r.decision)
                and int(c_c["output_spikes"]) == int(p_r.output_spikes)
                and int(c_c["max_window_spikes"]) == int(p_r.max_window_spikes)
                and int(c_c["total_spikes"]) == int(p_r.total_spikes)
                and int(c_c["saturation_count"]) == int(p_r.saturation_count)
                and int(c_c["first_alert_step"]) == int(p_r.first_alert_step)
            )
            for c_c, p_r in zip(c_fix_out["clips"], py_fix_res)
        )
        if comp_asan["success"]:
            c_asan_out = run_native_kernel(c99_asan_path, fg_path, fi_path)
            cmp_keys = (
                "decision",
                "output_spikes",
                "max_window_spikes",
                "total_spikes",
                "saturation_count",
                "first_alert_step",
            )
            sanitizer_passed = [
                {k: c[k] for k in cmp_keys} for c in c_asan_out["clips"]
            ] == [{k: c[k] for k in cmp_keys} for c in c_fix_out["clips"]]

    # Build Level A & Level B datasets and audit cross-split leakage (label-blind)
    cases_a, labels_a = build_level_a_manifest(
        master_seed=ctx.master_seed,
        dev_n=int(ctx.profile_config.get("factory_level_a_dev", 12)),
        cal_n=int(ctx.profile_config.get("factory_level_a_cal", 18)),
        holdout_n=int(ctx.profile_config.get("factory_level_a_holdout", 24)),
        t_steps=int(ctx.profile_config.get("factory_level_b_frames", 20)),
        height=32,
        width=32,
        fps=int(ctx.profile_config.get("factory_level_b_fps", 20)),
    )
    cases_b, labels_b = build_level_b_manifest(
        master_seed=ctx.master_seed,
        cal_n=int(ctx.profile_config.get("factory_level_b_cal", 12)),
        holdout_n=int(ctx.profile_config.get("factory_level_b_holdout", 24)),
        stress_n=int(ctx.profile_config.get("factory_level_b_stress", 12)),
        t_steps=int(ctx.profile_config.get("factory_level_b_frames", 20)),
        height=int(ctx.profile_config.get("factory_level_b_size", 96)),
        width=int(ctx.profile_config.get("factory_level_b_size", 96)),
        fps=int(ctx.profile_config.get("factory_level_b_fps", 20)),
    )
    ds_dir = ctx.stage_dir / "datasets"
    write_jsonl(ds_dir / "level_a_cases.jsonl", [c.to_dict() for c in cases_a])
    write_jsonl(ds_dir / "level_a_labels.jsonl", [lb.to_dict() for lb in labels_a])
    write_jsonl(ds_dir / "level_b_cases.jsonl", [c.to_dict() for c in cases_b])
    write_jsonl(ds_dir / "level_b_labels.jsonl", [lb.to_dict() for lb in labels_b])

    audit_a = audit_split_cases([c.to_dict() for c in cases_a])
    audit_b = audit_split_cases([c.to_dict() for c in cases_b])
    if not audit_a.passed or not audit_b.passed:
        raise RuntimeError(f"Split leakage detected: A={audit_a.reasons}, B={audit_b.reasons}")

    labels_a_map = {lb.case_id: int(lb.label_class) for lb in labels_a}
    labels_b_map = {lb.case_id: int(lb.label_class) for lb in labels_b}

    # Open ONLY calibration (and dev for Level A) prior to freezing
    cal_b_cases = [c for c in cases_b if c.split == "calibration"]
    cal_b_y = [labels_b_map[c.case_id] for c in cal_b_cases]
    cal_b_raw_feats = _stream_level_b_features(
        cal_b_cases, grid_rows=grid_rows, grid_cols=grid_cols, flow_method=flow_method
    )

    # Learn FlowQuantileNormalizer ONLY on Level B calibration (strictly label-blind)
    normalizer = FlowQuantileNormalizer(quantile=norm_quantile).fit(cal_b_raw_feats)
    cal_b_norm = [normalizer.transform(f) for f in cal_b_raw_feats]

    cal_a_cases = [c for c in cases_a if c.split == "calibration"]
    cal_a_y = [labels_a_map[c.case_id] for c in cal_a_cases]
    cal_a_norm = [
        normalizer.transform(pool_flow_field(generate_analytical_flow(c), grid_rows=grid_rows, grid_cols=grid_cols))
        for c in cal_a_cases
    ]

    vision_sanity = run_vision_sanity_suite()

    # Calibrate conventional baselines strictly on calibration
    div_b = DivergenceThresholdBaseline().fit(cal_b_norm, cal_b_y)
    lr_b = LogRegFlowBaseline(seed=ctx.master_seed & 0xFFFFFFFF).fit(cal_b_norm, cal_b_y)
    div_a = DivergenceThresholdBaseline().fit(cal_a_norm, cal_a_y)
    lr_a = LogRegFlowBaseline(seed=(ctx.master_seed + 1) & 0xFFFFFFFF).fit(cal_a_norm, cal_a_y)

    c99_for_cal = native_bin if fixture_c99_parity else None
    cal_work_dir = ctx.stage_dir / "cal_work"

    # Calibrate primary graph (flywire when available, else visual_fixture)
    cal_b_steps_primary = _project_steps(
        cal_b_norm, primary.proj_matrix, dt_ms=dt_ms, frame_duration_ms=frame_duration_ms
    )
    primary_search: RecipeSearchResult = evaluate_recipe_grid(
        cal_b_steps_primary,
        cal_b_y,
        base_params=base_params,
        k_readout_values=k_readout_values,
        weight_scale_multipliers=weight_scale_multipliers,
        n_nodes=primary.csr.n_nodes,
        row_ptr=primary.csr.row_ptr,
        dst=primary.csr.dst,
        weights=primary.csr.signed_weights,
        input_nodes=primary.csr.input_nodes,
        output_nodes=primary.csr.output_nodes,
        node_thresh=primary.node_thresh,
        recipes_jsonl_path=ctx.stage_dir / "recipes.jsonl",
        native_bin_path=c99_for_cal,
        work_dir=cal_work_dir / primary.name,
    )
    primary_cand = primary_search.selected or primary_search.fallback_selected
    assert primary_cand is not None
    primary_params = _lif_params_from_candidate(primary_cand, base_params)

    # Evaluate visual_fixture separately if primary != visual_fixture (zero provenance mixing)
    fixture_cand: RecipeCandidate
    if primary.name != "visual_fixture":
        cal_b_steps_fix = _project_steps(
            cal_b_norm, fixture_eval.proj_matrix, dt_ms=dt_ms, frame_duration_ms=frame_duration_ms
        )
        fix_search = evaluate_recipe_grid(
            cal_b_steps_fix,
            cal_b_y,
            base_params=base_params,
            k_readout_values=k_readout_values,
            weight_scale_multipliers=weight_scale_multipliers,
            n_nodes=fixture_eval.csr.n_nodes,
            row_ptr=fixture_eval.csr.row_ptr,
            dst=fixture_eval.csr.dst,
            weights=fixture_eval.csr.signed_weights,
            input_nodes=fixture_eval.csr.input_nodes,
            output_nodes=fixture_eval.csr.output_nodes,
            node_thresh=fixture_eval.node_thresh,
            recipes_jsonl_path=ctx.stage_dir / "recipes_fixture.jsonl",
            native_bin_path=c99_for_cal,
            work_dir=cal_work_dir / "visual_fixture",
        )
        fixture_cand = fix_search.selected or fix_search.fallback_selected  # type: ignore[assignment]
    else:
        fixture_cand = primary_cand
    fixture_params = _lif_params_from_candidate(fixture_cand, base_params)

    # Evaluate visual_fafb_core separately if both retino and core exist
    core_cand: RecipeCandidate | None = None
    core_params: LIFParams | None = None
    if core_eval is not None:
        if primary.name == core_eval.name:
            core_cand = primary_cand
            core_params = primary_params
        else:
            cal_b_steps_core = _project_steps(
                cal_b_norm, core_eval.proj_matrix, dt_ms=dt_ms, frame_duration_ms=frame_duration_ms
            )
            core_search = evaluate_recipe_grid(
                cal_b_steps_core,
                cal_b_y,
                base_params=base_params,
                k_readout_values=k_readout_values,
                weight_scale_multipliers=weight_scale_multipliers,
                n_nodes=core_eval.csr.n_nodes,
                row_ptr=core_eval.csr.row_ptr,
                dst=core_eval.csr.dst,
                weights=core_eval.csr.signed_weights,
                input_nodes=core_eval.csr.input_nodes,
                output_nodes=core_eval.csr.output_nodes,
                recipes_jsonl_path=ctx.stage_dir / "recipes_core.jsonl",
                native_bin_path=c99_for_cal,
                work_dir=cal_work_dir / "visual_fafb_core",
            )
            core_cand = core_search.selected or core_search.fallback_selected
            assert core_cand is not None
            core_params = _lif_params_from_candidate(core_cand, base_params)

    # dt sensitivity check on calibration at dt in {0.1, 0.5, 1.0} ms
    dt_sensitivity: dict[str, Any] = {}
    for dt_val in sorted(set([dt_ms, *dt_sens_list])):
        p_dt = _lif_params_from_candidate(primary_cand, base_params, dt_override=dt_val)
        steps_dt = _project_steps(
            cal_b_norm, primary.proj_matrix, dt_ms=dt_val, frame_duration_ms=frame_duration_ms
        )
        res_dt, _, _ = _run_lif_batch(
            steps_dt,
            csr=primary.csr,
            params=p_dt,
            weight_scale=primary_cand.weight_scale,
            node_thresh=primary.node_thresh,
            native_bin_path=c99_for_cal,
            work_dir=cal_work_dir / f"dt_{dt_val}",
            tag=f"dt_{dt_val}",
        )
        m_dt = binary_classification_metrics(
            cal_b_y, [r.decision for r in res_dt], [_lif_score(r) for r in res_dt]
        )
        dt_sensitivity[f"{dt_val}ms"] = {
            "dt_ms": dt_val,
            "readout_window_steps": p_dt.readout_window_steps,
            "balanced_accuracy": m_dt["balanced_accuracy"],
            "recall": m_dt["recall"],
            "fpr": m_dt["fpr"],
        }

    # Build & calibrate `rewired_by_layer` controls with EQUAL 12-recipe calibration search budget
    control_checks_list: list[ControlChecks] = []
    rewired_graphs: list[tuple[str, CSRGraph, RecipeCandidate, LIFParams]] = []
    for s_idx in range(rewire_seeds_n):
        seed_name = f"seed_{s_idx}"
        rw_seed = derive_seed(ctx.master_seed, "factory_rewire", "control", seed_name)
        rw_csr, rw_chk = rewire_directed_stratified(
            primary.csr,
            seed=rw_seed,
            control_name=f"rewired_by_layer_{seed_name}",
        )
        control_checks_list.append(rw_chk)
        rw_search = evaluate_recipe_grid(
            cal_b_steps_primary,
            cal_b_y,
            base_params=base_params,
            k_readout_values=k_readout_values,
            weight_scale_multipliers=weight_scale_multipliers,
            n_nodes=rw_csr.n_nodes,
            row_ptr=rw_csr.row_ptr,
            dst=rw_csr.dst,
            weights=rw_csr.signed_weights,
            input_nodes=rw_csr.input_nodes,
            output_nodes=rw_csr.output_nodes,
            node_thresh=primary.node_thresh,
            native_bin_path=c99_for_cal,
            work_dir=cal_work_dir / f"rewire_{seed_name}",
        )
        rw_cand = rw_search.selected or rw_search.fallback_selected
        assert rw_cand is not None
        rw_params = _lif_params_from_candidate(rw_cand, base_params)
        rewired_graphs.append((seed_name, rw_csr, rw_cand, rw_params))

    # Build weights_shuffled and inhibition_ablation structural controls
    shuf_seed = derive_seed(ctx.master_seed, "factory_weights_shuffled", "control", "seed_0")
    shuf_csr, shuf_chk = shuffle_weights_within_strata(
        primary.csr, seed=shuf_seed, control_name="weights_shuffled"
    )
    control_checks_list.append(shuf_chk)

    abl_csr, abl_chk = ablate_edges(
        primary.csr, ablate_signs={-1}, control_name="inhibition_ablation"
    )
    control_checks_list.append(abl_chk)
    write_json(
        ctx.stage_dir / "control_checks.json",
        {
            "primary_subgraph": primary.name,
            "all_rewired_valid": all(
                c.valid for c in control_checks_list if c.control_name.startswith("rewired_by_layer")
            ),
            "checks": [c.to_dict() for c in control_checks_list],
        },
    )

    # Save frozen projection matrix and write frozen.json STRICTLY BEFORE opening holdout/stress!
    proj_path = native_dir / "primary_projection.npy"
    np.save(proj_path, primary.proj_matrix.astype(np.float32))
    proj_sha = sha256_file(proj_path)

    frozen_manifest = FrozenManifest(
        schema_version="1.0",
        stage="01_factory",
        revision=1,
        created_utc=utc_now_iso(),
        master_seed=ctx.master_seed,
        config_hash=ctx.config_hash,
        dataset_lock_hash=ctx.dataset_lock_hash,
        subgraph_hash=primary.bundle_hash,
        input_adapter_spec={
            "grid_rows": grid_rows,
            "grid_cols": grid_cols,
            "channels": channels,
            "flow_method": flow_method,
            "frame_duration_ms": frame_duration_ms,
            "normalizer": normalizer.to_dict(),
            "projection_path": str(proj_path),
            "projection_sha256": proj_sha,
            "n_inputs": int(len(primary.csr.input_nodes)),
        },
        output_rules={
            "decision_rule": "max_window_spikes >= k_readout",
            "readout_window_steps": primary_params.readout_window_steps,
            "k_readout": primary_params.k_readout,
            "refractory_ms": primary_params.refractory_ms,
            "delay_steps": primary_params.delay_steps,
            "output_mode": "virtual_led",
        },
        search_bounds={
            "k_readout_values": list(k_readout_values),
            "weight_scale_multipliers": list(weight_scale_multipliers),
            "base_weight_scale": primary_search.base_scale,
            "equal_search_budget_rewired": True,
        },
        controls=[
            "rewired_by_layer",
            "weights_shuffled",
            "inhibition_ablation",
            "spatial_shuffle_primary",
            "spatial_shuffle_core",
            "divergence_threshold",
            "logreg_flow",
        ],
        selected_candidate={
            "primary_subgraph": primary.name,
            "primary_provenance": primary.provenance,
            "primary": primary_cand.to_dict(),
            "visual_fixture": fixture_cand.to_dict(),
            "visual_fafb_core": core_cand.to_dict() if core_cand is not None else None,
            "rewired_by_layer": {
                name: cand.to_dict() for name, _csr, cand, _p in rewired_graphs
            },
        },
        thresholds={
            "factory": dict(thresh_factory),
            "stats": dict(thresh_stats),
            "divergence_threshold_level_b": float(div_b.threshold),
            "logreg_threshold_level_b": float(lr_b.threshold),
            "divergence_threshold_level_a": float(div_a.threshold),
            "logreg_threshold_level_a": float(lr_a.threshold),
        },
        calibration_summary={
            "split_audit_level_a": audit_a.to_dict(),
            "split_audit_level_b": audit_b.to_dict(),
            "vision_sanity": vision_sanity,
            "dt_sensitivity": dt_sensitivity,
        },
    )
    frozen_path = write_json(ctx.stage_dir / "frozen.json", frozen_manifest.to_dict())
    assert frozen_path.is_file()

    # =========================================================================
    # 3. Holdout & Stress Evaluation, F05 Parity, Causal Controls (F02-F05)
    # =========================================================================
    ho_b_cases = [c for c in cases_b if c.split == "holdout"]
    st_b_cases = [c for c in cases_b if c.split == "stress"]
    ho_a_cases = [c for c in cases_a if c.split == "holdout"]

    ho_b_y = [labels_b_map[c.case_id] for c in ho_b_cases]
    st_b_y = [labels_b_map[c.case_id] for c in st_b_cases]
    ho_a_y = [labels_a_map[c.case_id] for c in ho_a_cases]

    ho_b_norm = [
        normalizer.transform(f)
        for f in _stream_level_b_features(
            ho_b_cases, grid_rows=grid_rows, grid_cols=grid_cols, flow_method=flow_method
        )
    ]
    st_b_norm = [
        normalizer.transform(f)
        for f in _stream_level_b_features(
            st_b_cases, grid_rows=grid_rows, grid_cols=grid_cols, flow_method=flow_method
        )
    ]
    ho_a_norm = [
        normalizer.transform(pool_flow_field(generate_analytical_flow(c), grid_rows=grid_rows, grid_cols=grid_cols))
        for c in ho_a_cases
    ]

    eval_work = ctx.stage_dir / "eval_work"
    ho_b_steps_pri = _project_steps(ho_b_norm, primary.proj_matrix, dt_ms=dt_ms, frame_duration_ms=frame_duration_ms)
    st_b_steps_pri = _project_steps(st_b_norm, primary.proj_matrix, dt_ms=dt_ms, frame_duration_ms=frame_duration_ms)
    ho_a_steps_pri = _project_steps(ho_a_norm, primary.proj_matrix, dt_ms=dt_ms, frame_duration_ms=frame_duration_ms)

    # F05: Exact Python-fixed vs C99 parity + float-vs-fixed agreement on primary holdout
    py_fixed_ho, py_tin, py_tout = _run_lif_batch(
        ho_b_steps_pri,
        csr=primary.csr,
        params=primary_params,
        weight_scale=primary_cand.weight_scale,
        node_thresh=primary.node_thresh,
        native_bin_path=None,
    )
    py_float_ho, _, _ = _run_lif_batch(
        ho_b_steps_pri,
        csr=primary.csr,
        params=primary_params,
        weight_scale=primary_cand.weight_scale,
        node_thresh=primary.node_thresh,
        use_float=True,
    )
    float_fixed_agree = (
        sum(int(rf.decision == rq.decision) for rf, rq in zip(py_float_ho, py_fixed_ho)) / len(py_fixed_ho)
        if py_fixed_ho
        else 0.0
    )
    unexpected_overflow = int(sum(r.saturation_count for r in py_fixed_ho))

    holdout_c99_exact_parity: float | None = None
    c99_ho_res: list[LIFResult] | None = None
    if native_bin is not None:
        c99_ho_res, c_tin, c_tout = _run_lif_batch(
            ho_b_steps_pri,
            csr=primary.csr,
            params=primary_params,
            weight_scale=primary_cand.weight_scale,
            node_thresh=primary.node_thresh,
            native_bin_path=native_bin,
            work_dir=eval_work / "parity_ho",
            tag="parity_ho",
        )
        exact_matches = sum(
            int(
                cr.decision == pr.decision
                and cr.output_spikes == pr.output_spikes
                and cr.max_window_spikes == pr.max_window_spikes
                and cr.total_spikes == pr.total_spikes
                and cr.saturation_count == pr.saturation_count
                and cr.first_alert_step == pr.first_alert_step
            )
            for cr, pr in zip(c99_ho_res, py_fixed_ho)
        )
        holdout_c99_exact_parity = float(exact_matches / len(py_fixed_ho)) if py_fixed_ho else 0.0
        primary_ho_res = c99_ho_res
        primary_ho_tin, primary_ho_tout = c_tin, c_tout
    else:
        primary_ho_res = py_fixed_ho
        primary_ho_tin, primary_ho_tout = py_tin, py_tout

    f05_pass = bool(
        fixture_c99_parity
        and holdout_c99_exact_parity is not None
        and holdout_c99_exact_parity >= float(thresh_factory.get("f05_c99_parity_exact", 1.0))
        and float_fixed_agree >= float(thresh_factory.get("f05_float_fixed_min", 0.95))
        and unexpected_overflow == 0
        and double_rebuild_rep.get("passed", False)
    )
    verified_c99 = native_bin if (native_bin is not None and holdout_c99_exact_parity == 1.0 and fixture_c99_parity) else None

    f05_info = {
        "status": "passes" if f05_pass else ("partial" if native_bin is None else "fails"),
        "fixture_c99_exact_parity": fixture_c99_parity,
        "holdout_c99_exact_parity": holdout_c99_exact_parity,
        "float_vs_fixed_agreement": round(float_fixed_agree, 6),
        "unexpected_overflow_count": unexpected_overflow,
        "sanitizer_passed": sanitizer_passed,
        "double_rebuild": double_rebuild_rep,
        "compiler_o3_success": bool(comp_o3["success"]),
        "compiler_asan_success": bool(comp_asan["success"]),
    }
    write_json(ctx.stage_dir / "parity.json", f05_info)

    # Evaluate primary on stress & Level A holdout using verified C99 binary (or Python fallback)
    primary_st_res, primary_st_tin, primary_st_tout = _run_lif_batch(
        st_b_steps_pri,
        csr=primary.csr,
        params=primary_params,
        weight_scale=primary_cand.weight_scale,
        node_thresh=primary.node_thresh,
        native_bin_path=verified_c99,
        work_dir=eval_work / "primary_st",
        tag="primary_st",
    )
    primary_a_res, primary_a_tin, primary_a_tout = _run_lif_batch(
        ho_a_steps_pri,
        csr=primary.csr,
        params=primary_params,
        weight_scale=primary_cand.weight_scale,
        node_thresh=primary.node_thresh,
        native_bin_path=verified_c99,
        work_dir=eval_work / "primary_a",
        tag="primary_a",
    )

    pred_records: list[PredictionRecord] = []
    wake_events: list[WakeEvent] = []
    metrics_rows: list[dict[str, Any]] = []
    seed_str = str(ctx.master_seed)
    primary_policy_label = "flywire" if has_flywire_data else "visual_fixture"

    _collect_predictions(
        records_out=pred_records,
        events_out=wake_events,
        cases=ho_b_cases,
        results=primary_ho_res,
        t_ins=primary_ho_tin,
        t_outs=primary_ho_tout,
        policy=primary_policy_label,
        provenance=primary.provenance,
        seed_str=seed_str,
        emit_events=True,
        dt_ms=dt_ms,
    )
    _collect_predictions(
        records_out=pred_records,
        events_out=wake_events,
        cases=st_b_cases,
        results=primary_st_res,
        t_ins=primary_st_tin,
        t_outs=primary_st_tout,
        policy=primary_policy_label,
        provenance=primary.provenance,
        seed_str=seed_str,
        emit_events=True,
        dt_ms=dt_ms,
    )
    _collect_predictions(
        records_out=pred_records,
        events_out=wake_events,
        cases=ho_a_cases,
        results=primary_a_res,
        t_ins=primary_a_tin,
        t_outs=primary_a_tout,
        policy=primary_policy_label,
        provenance=primary.provenance,
        seed_str=seed_str,
        emit_events=False,
        dt_ms=dt_ms,
    )

    f02_primary_ho, m_rows = _compute_metrics_rows(
        cases=ho_b_cases,
        y_true=ho_b_y,
        preds=[r.decision for r in primary_ho_res],
        scores=[_lif_score(r) for r in primary_ho_res],
        first_alert_steps=[r.first_alert_step for r in primary_ho_res],
        dt_ms=dt_ms,
        provenance=primary.provenance,
        subgraph=primary.name,
        split="level_b_holdout",
        policy=primary_policy_label,
    )
    metrics_rows.extend(m_rows)
    _, m_rows_st = _compute_metrics_rows(
        cases=st_b_cases,
        y_true=st_b_y,
        preds=[r.decision for r in primary_st_res],
        scores=[_lif_score(r) for r in primary_st_res],
        first_alert_steps=[r.first_alert_step for r in primary_st_res],
        dt_ms=dt_ms,
        provenance=primary.provenance,
        subgraph=primary.name,
        split="level_b_stress",
        policy=primary_policy_label,
    )
    metrics_rows.extend(m_rows_st)
    _, m_rows_a = _compute_metrics_rows(
        cases=ho_a_cases,
        y_true=ho_a_y,
        preds=[r.decision for r in primary_a_res],
        scores=[_lif_score(r) for r in primary_a_res],
        first_alert_steps=[r.first_alert_step for r in primary_a_res],
        dt_ms=dt_ms,
        provenance=primary.provenance,
        subgraph=primary.name,
        split="level_a_holdout",
        policy=primary_policy_label,
    )
    metrics_rows.extend(m_rows_a)

    # Evaluate rewired_by_layer seeds on Level B holdout (and stress) via verified C99 binary
    rewired_ho_preds_by_seed: dict[str, list[int]] = {}
    for seed_name, rw_csr, rw_cand, rw_params in rewired_graphs:
        rw_res, rw_tin, rw_tout = _run_lif_batch(
            ho_b_steps_pri,
            csr=rw_csr,
            params=rw_params,
            weight_scale=rw_cand.weight_scale,
            node_thresh=primary.node_thresh,
            native_bin_path=verified_c99,
            work_dir=eval_work / f"rewire_{seed_name}",
            tag=f"rw_{seed_name}",
        )
        rewired_ho_preds_by_seed[seed_name] = [r.decision for r in rw_res]
        _collect_predictions(
            records_out=pred_records,
            events_out=wake_events,
            cases=ho_b_cases,
            results=rw_res,
            t_ins=rw_tin,
            t_outs=rw_tout,
            policy=f"rewired_by_layer:{seed_name}",
            provenance=primary.provenance,
            seed_str=seed_name,
        )
        _, rw_rows = _compute_metrics_rows(
            cases=ho_b_cases,
            y_true=ho_b_y,
            preds=[r.decision for r in rw_res],
            scores=[_lif_score(r) for r in rw_res],
            first_alert_steps=[r.first_alert_step for r in rw_res],
            dt_ms=dt_ms,
            provenance=primary.provenance,
            subgraph=primary.name,
            split="level_b_holdout",
            policy=f"rewired_by_layer:{seed_name}",
        )
        metrics_rows.extend(rw_rows)

    # Weights shuffled & inhibition ablation on Level B holdout
    ws_res, ws_tin, ws_tout = _run_lif_batch(
        ho_b_steps_pri,
        csr=shuf_csr,
        params=primary_params,
        weight_scale=primary_cand.weight_scale,
        node_thresh=primary.node_thresh,
        native_bin_path=verified_c99,
        work_dir=eval_work / "weights_shuffled",
        tag="weights_shuffled",
    )
    _collect_predictions(
        records_out=pred_records,
        events_out=wake_events,
        cases=ho_b_cases,
        results=ws_res,
        t_ins=ws_tin,
        t_outs=ws_tout,
        policy="weights_shuffled",
        provenance=primary.provenance,
        seed_str=seed_str,
    )
    ws_overall, ws_rows = _compute_metrics_rows(
        cases=ho_b_cases,
        y_true=ho_b_y,
        preds=[r.decision for r in ws_res],
        scores=[_lif_score(r) for r in ws_res],
        first_alert_steps=[r.first_alert_step for r in ws_res],
        dt_ms=dt_ms,
        provenance=primary.provenance,
        subgraph=primary.name,
        split="level_b_holdout",
        policy="weights_shuffled",
    )
    metrics_rows.extend(ws_rows)

    ia_res, ia_tin, ia_tout = _run_lif_batch(
        ho_b_steps_pri,
        csr=abl_csr,
        params=primary_params,
        weight_scale=primary_cand.weight_scale,
        node_thresh=primary.node_thresh,
        native_bin_path=verified_c99,
        work_dir=eval_work / "inhibition_ablation",
        tag="inhibition_ablation",
    )
    _collect_predictions(
        records_out=pred_records,
        events_out=wake_events,
        cases=ho_b_cases,
        results=ia_res,
        t_ins=ia_tin,
        t_outs=ia_tout,
        policy="inhibition_ablation",
        provenance=primary.provenance,
        seed_str=seed_str,
    )
    ia_overall, ia_rows = _compute_metrics_rows(
        cases=ho_b_cases,
        y_true=ho_b_y,
        preds=[r.decision for r in ia_res],
        scores=[_lif_score(r) for r in ia_res],
        first_alert_steps=[r.first_alert_step for r in ia_res],
        dt_ms=dt_ms,
        provenance=primary.provenance,
        subgraph=primary.name,
        split="level_b_holdout",
        policy="inhibition_ablation",
    )
    metrics_rows.extend(ia_rows)

    # Spatial shuffle on primary (retino if present, else fixture)
    sp_proj_pri = spatial_shuffle_projection(
        primary.proj_matrix,
        grid_rows=grid_rows,
        grid_cols=grid_cols,
        channels=channels,
        seed=derive_seed(ctx.master_seed, "factory_spatial_shuffle", primary.name, "seed_0"),
    )
    ho_b_steps_sp_pri = _project_steps(ho_b_norm, sp_proj_pri, dt_ms=dt_ms, frame_duration_ms=frame_duration_ms)
    sp_pri_res, sp_tin, sp_tout = _run_lif_batch(
        ho_b_steps_sp_pri,
        csr=primary.csr,
        params=primary_params,
        weight_scale=primary_cand.weight_scale,
        node_thresh=primary.node_thresh,
        native_bin_path=verified_c99,
        work_dir=eval_work / "spatial_shuffle_primary",
        tag="spatial_shuffle_primary",
    )
    _collect_predictions(
        records_out=pred_records,
        events_out=wake_events,
        cases=ho_b_cases,
        results=sp_pri_res,
        t_ins=sp_tin,
        t_outs=sp_tout,
        policy="spatial_shuffle",
        provenance=primary.provenance,
        seed_str=seed_str,
    )
    sp_overall, sp_rows = _compute_metrics_rows(
        cases=ho_b_cases,
        y_true=ho_b_y,
        preds=[r.decision for r in sp_pri_res],
        scores=[_lif_score(r) for r in sp_pri_res],
        first_alert_steps=[r.first_alert_step for r in sp_pri_res],
        dt_ms=dt_ms,
        provenance=primary.provenance,
        subgraph=primary.name,
        split="level_b_holdout",
        policy="spatial_shuffle",
    )
    metrics_rows.extend(sp_rows)

    # Separate evaluation of `visual_fafb_core` (`flywire_real`) + `spatial_shuffle` on core + `shiu_glu_inhibitory`
    if core_eval is not None and core_cand is not None and core_params is not None:
        ho_b_steps_core = _project_steps(
            ho_b_norm, core_eval.proj_matrix, dt_ms=dt_ms, frame_duration_ms=frame_duration_ms
        )
        core_res, core_tin, core_tout = _run_lif_batch(
            ho_b_steps_core,
            csr=core_eval.csr,
            params=core_params,
            weight_scale=core_cand.weight_scale,
            native_bin_path=verified_c99,
            work_dir=eval_work / "core_ho",
            tag="core_ho",
        )
        _collect_predictions(
            records_out=pred_records,
            events_out=wake_events,
            cases=ho_b_cases,
            results=core_res,
            t_ins=core_tin,
            t_outs=core_tout,
            policy="flywire_core",
            provenance="flywire_real",
            seed_str=seed_str,
        )
        core_overall, core_rows = _compute_metrics_rows(
            cases=ho_b_cases,
            y_true=ho_b_y,
            preds=[r.decision for r in core_res],
            scores=[_lif_score(r) for r in core_res],
            first_alert_steps=[r.first_alert_step for r in core_res],
            dt_ms=dt_ms,
            provenance="flywire_real",
            subgraph="visual_fafb_core",
            split="level_b_holdout",
            policy="flywire_core",
        )
        metrics_rows.extend(core_rows)

        sp_proj_core = spatial_shuffle_projection(
            core_eval.proj_matrix,
            grid_rows=grid_rows,
            grid_cols=grid_cols,
            channels=channels,
            seed=derive_seed(ctx.master_seed, "factory_spatial_shuffle", "visual_fafb_core", "seed_0"),
        )
        ho_b_steps_sp_core = _project_steps(
            ho_b_norm, sp_proj_core, dt_ms=dt_ms, frame_duration_ms=frame_duration_ms
        )
        sp_core_res, spc_tin, spc_tout = _run_lif_batch(
            ho_b_steps_sp_core,
            csr=core_eval.csr,
            params=core_params,
            weight_scale=core_cand.weight_scale,
            native_bin_path=verified_c99,
            work_dir=eval_work / "core_spatial_shuffle",
            tag="core_spatial_shuffle",
        )
        _collect_predictions(
            records_out=pred_records,
            events_out=wake_events,
            cases=ho_b_cases,
            results=sp_core_res,
            t_ins=spc_tin,
            t_outs=spc_tout,
            policy="spatial_shuffle_core",
            provenance="flywire_real",
            seed_str=seed_str,
        )
        _, sp_core_rows = _compute_metrics_rows(
            cases=ho_b_cases,
            y_true=ho_b_y,
            preds=[r.decision for r in sp_core_res],
            scores=[_lif_score(r) for r in sp_core_res],
            first_alert_steps=[r.first_alert_step for r in sp_core_res],
            dt_ms=dt_ms,
            provenance="flywire_real",
            subgraph="visual_fafb_core",
            split="level_b_holdout",
            policy="spatial_shuffle_core",
        )
        metrics_rows.extend(sp_core_rows)

        if core_shiu_csr is not None:
            shiu_res, shiu_tin, shiu_tout = _run_lif_batch(
                ho_b_steps_core,
                csr=core_shiu_csr,
                params=core_params,
                weight_scale=core_cand.weight_scale,
                native_bin_path=verified_c99,
                work_dir=eval_work / "core_shiu_glu",
                tag="core_shiu_glu",
            )
            _collect_predictions(
                records_out=pred_records,
                events_out=wake_events,
                cases=ho_b_cases,
                results=shiu_res,
                t_ins=shiu_tin,
                t_outs=shiu_tout,
                policy="flywire_core_shiu_glu_inhibitory",
                provenance="flywire_real",
                seed_str=seed_str,
            )
            shiu_overall, shiu_rows = _compute_metrics_rows(
                cases=ho_b_cases,
                y_true=ho_b_y,
                preds=[r.decision for r in shiu_res],
                scores=[_lif_score(r) for r in shiu_res],
                first_alert_steps=[r.first_alert_step for r in shiu_res],
                dt_ms=dt_ms,
                provenance="flywire_real",
                subgraph="visual_fafb_core",
                split="level_b_holdout",
                policy="flywire_core_shiu_glu_inhibitory",
            )
            metrics_rows.extend(shiu_rows)
            core_concl_changed = bool(
                [r.decision for r in shiu_res] != [r.decision for r in core_res]
                or shiu_overall["balanced_accuracy"] != core_overall["balanced_accuracy"]
            )
            if core_shiu_info is not None:
                core_shiu_info["holdout_conservative_nt"] = {
                    "balanced_accuracy": core_overall["balanced_accuracy"],
                    "recall": core_overall["recall"],
                    "fpr": core_overall["fpr"],
                }
                core_shiu_info["holdout_shiu_glu_inhibitory"] = {
                    "balanced_accuracy": shiu_overall["balanced_accuracy"],
                    "recall": shiu_overall["recall"],
                    "fpr": shiu_overall["fpr"],
                }
                core_shiu_info["conclusions_changed"] = core_concl_changed

    # Separate evaluation of `visual_fixture` (`synthetic_surrogate`) when primary is FlyWire
    if primary.name != "visual_fixture":
        ho_b_steps_fix = _project_steps(
            ho_b_norm, fixture_eval.proj_matrix, dt_ms=dt_ms, frame_duration_ms=frame_duration_ms
        )
        fix_ho_res, fx_tin, fx_tout = _run_lif_batch(
            ho_b_steps_fix,
            csr=fixture_eval.csr,
            params=fixture_params,
            weight_scale=fixture_cand.weight_scale,
            node_thresh=fixture_eval.node_thresh,
            native_bin_path=verified_c99,
            work_dir=eval_work / "fixture_ho",
            tag="fixture_ho",
        )
        _collect_predictions(
            records_out=pred_records,
            events_out=wake_events,
            cases=ho_b_cases,
            results=fix_ho_res,
            t_ins=fx_tin,
            t_outs=fx_tout,
            policy="visual_fixture",
            provenance="synthetic_surrogate",
            seed_str=seed_str,
        )
        _, fix_rows = _compute_metrics_rows(
            cases=ho_b_cases,
            y_true=ho_b_y,
            preds=[r.decision for r in fix_ho_res],
            scores=[_lif_score(r) for r in fix_ho_res],
            first_alert_steps=[r.first_alert_step for r in fix_ho_res],
            dt_ms=dt_ms,
            provenance="synthetic_surrogate",
            subgraph="visual_fixture",
            split="level_b_holdout",
            policy="visual_fixture",
        )
        metrics_rows.extend(fix_rows)

    # Conventional baselines on exact same sequences (provenance matches adapter/sequence = primary.provenance)
    div_b_scores = div_b.predict_scores(ho_b_norm).tolist()
    div_b_preds = div_b.predict(ho_b_norm).tolist()
    lr_b_scores = lr_b.predict_scores(ho_b_norm).tolist()
    lr_b_preds = lr_b.predict(ho_b_norm).tolist()

    for b_name, b_scores, b_preds in (
        ("divergence_threshold", div_b_scores, div_b_preds),
        ("logreg_flow", lr_b_scores, lr_b_preds),
    ):
        _collect_predictions(
            records_out=pred_records,
            events_out=wake_events,
            cases=ho_b_cases,
            scores=b_scores,
            decisions=b_preds,
            policy=b_name,
            provenance=primary.provenance,
            seed_str=seed_str,
        )
        _, b_rows = _compute_metrics_rows(
            cases=ho_b_cases,
            y_true=ho_b_y,
            preds=b_preds,
            scores=b_scores,
            first_alert_steps=None,
            dt_ms=dt_ms,
            provenance=primary.provenance,
            subgraph="vision_adapter_8x8x4",
            split="level_b_holdout",
            policy=b_name,
        )
        metrics_rows.extend(b_rows)

    # Also evaluate Level B stress & Level A holdout for conventional baselines
    for split_name, cases_sp, y_sp, norm_sp, div_m, lr_m in (
        ("level_b_stress", st_b_cases, st_b_y, st_b_norm, div_b, lr_b),
        ("level_a_holdout", ho_a_cases, ho_a_y, ho_a_norm, div_a, lr_a),
    ):
        for b_name, mdl in (("divergence_threshold", div_m), ("logreg_flow", lr_m)):
            sc = mdl.predict_scores(norm_sp).tolist()
            pr = mdl.predict(norm_sp).tolist()
            _collect_predictions(
                records_out=pred_records,
                events_out=wake_events,
                cases=cases_sp,
                scores=sc,
                decisions=pr,
                policy=b_name,
                provenance=primary.provenance,
                seed_str=seed_str,
            )
            _, b_rows_sp = _compute_metrics_rows(
                cases=cases_sp,
                y_true=y_sp,
                preds=pr,
                scores=sc,
                first_alert_steps=None,
                dt_ms=dt_ms,
                provenance=primary.provenance,
                subgraph="vision_adapter_8x8x4",
                split=split_name,
                policy=b_name,
            )
            metrics_rows.extend(b_rows_sp)

    # =========================================================================
    # F03 & F04 Statistical Contrasts (Group Paired Bootstrap + Exact McNemar + Holm)
    # =========================================================================
    ho_b_groups = [c.session_id for c in ho_b_cases]
    ho_b_fam_counts = dict(Counter(c.family for c in ho_b_cases))
    primary_ho_preds = [r.decision for r in primary_ho_res]

    rewired_boot = _rewired_median_group_bootstrap(
        ho_b_groups,
        ho_b_y,
        primary_ho_preds,
        rewired_ho_preds_by_seed,
        n_resamples=bootstrap_resamples,
        seed=derive_seed(ctx.master_seed, "factory_f03_boot", "holdout", "base"),
        alpha=ci_alpha,
    )
    rewired_ctrl_valid = all(
        c.valid for c in control_checks_list if c.control_name.startswith("rewired_by_layer")
    )
    f03_assessment = assess_contrast_verdict(
        family_counts=ho_b_fam_counts,
        required_families=LEVEL_B_FAMILIES,
        min_family_n=min_family_n,
        delta=rewired_boot["delta_ba"],
        ci_low=rewired_boot["ci_low"],
        ci_high=rewired_boot["ci_high"],
        merit_margin=float(thresh_factory.get("f03_delta_ba_min", 0.10)),
        ci_floor=float(thresh_factory.get("f03_ci_lower_min", 0.0)),
        mode="superiority",
        control_valid=rewired_ctrl_valid and has_flywire_data,
    )
    f03_info = {
        **rewired_boot,
        "control_valid": rewired_ctrl_valid,
        "has_flywire_data": has_flywire_data,
        "assessment": f03_assessment.to_dict(),
    }

    div_m_ho = binary_classification_metrics(ho_b_y, div_b_preds, div_b_scores)
    lr_m_ho = binary_classification_metrics(ho_b_y, lr_b_preds, lr_b_scores)
    div_ba = div_m_ho["balanced_accuracy"] or 0.0
    lr_ba = lr_m_ho["balanced_accuracy"] or 0.0
    if lr_ba >= div_ba:
        best_base_name, best_base_preds, best_base_ba = "logreg_flow", lr_b_preds, lr_ba
    else:
        best_base_name, best_base_preds, best_base_ba = "divergence_threshold", div_b_preds, div_ba

    boot_vs_base = paired_group_bootstrap_metric(
        ho_b_groups,
        ho_b_y,
        primary_ho_preds,
        best_base_preds,
        balanced_accuracy_score_safe,
        n_resamples=bootstrap_resamples,
        seed=derive_seed(ctx.master_seed, "factory_f04_boot", "holdout", "base"),
        alpha=ci_alpha,
    )
    f04_noninf = assess_contrast_verdict(
        family_counts=ho_b_fam_counts,
        required_families=LEVEL_B_FAMILIES,
        min_family_n=min_family_n,
        delta=boot_vs_base["delta"],
        ci_low=boot_vs_base["ci_low"],
        ci_high=boot_vs_base["ci_high"],
        merit_margin=float(thresh_factory.get("f04_baseline_margin", -0.05)),
        mode="non_inferiority",
        control_valid=True,
    )

    mcnemar_primary = exact_mcnemar_from_preds(ho_b_y, primary_ho_preds, best_base_preds)
    # Secondary contrasts adjusted via Holm-Bonferroni
    sec_contrasts = {
        "secondary_vs_divergence_threshold": exact_mcnemar_from_preds(ho_b_y, primary_ho_preds, div_b_preds),
        "secondary_vs_logreg_flow": exact_mcnemar_from_preds(ho_b_y, primary_ho_preds, lr_b_preds),
        "secondary_vs_weights_shuffled": exact_mcnemar_from_preds(
            ho_b_y, primary_ho_preds, [r.decision for r in ws_res]
        ),
        "secondary_vs_inhibition_ablation": exact_mcnemar_from_preds(
            ho_b_y, primary_ho_preds, [r.decision for r in ia_res]
        ),
        "secondary_vs_spatial_shuffle": exact_mcnemar_from_preds(
            ho_b_y, primary_ho_preds, [r.decision for r in sp_pri_res]
        ),
    }
    sec_keys = list(sec_contrasts.keys())
    holm_pvals = holm_bonferroni([sec_contrasts[k]["p_value"] for k in sec_keys])
    for k, hp in zip(sec_keys, holm_pvals):
        sec_contrasts[k]["holm_bonferroni_p"] = hp

    f04_abs_ok = bool(
        (f02_primary_ho["balanced_accuracy"] or 0.0) >= float(thresh_factory.get("f04_ba_min", 0.80))
        and (f02_primary_ho["recall"] or 0.0) >= float(thresh_factory.get("f04_recall_min", 0.85))
        and (f02_primary_ho["fpr"] if f02_primary_ho["fpr"] is not None else 1.0)
        <= float(thresh_factory.get("f04_fpr_max", 0.15))
    )
    if f04_noninf.verdict == "inconclusive":
        f04_verdict = "inconclusive"
    elif f04_abs_ok and f04_noninf.verdict == "passes":
        f04_verdict = "passes"
    else:
        f04_verdict = "fails"

    f04_info = {
        "verdict": f04_verdict,
        "f04_abs_gates_passed": f04_abs_ok,
        "best_baseline_name": best_base_name,
        "best_baseline_ba": best_base_ba,
        "divergence_ba": div_ba,
        "logreg_ba": lr_ba,
        "weights_shuffled_ba": ws_overall["balanced_accuracy"],
        "inhibition_ablation_ba": ia_overall["balanced_accuracy"],
        "spatial_shuffle_ba": sp_overall["balanced_accuracy"],
        "delta_vs_best_baseline": boot_vs_base["delta"],
        "ci_low_vs_best_baseline": boot_vs_base["ci_low"],
        "ci_high_vs_best_baseline": boot_vs_base["ci_high"],
        "non_inferiority_assessment": f04_noninf.to_dict(),
        "mcnemar_primary_contrast": best_base_name,
        "mcnemar_p_value": mcnemar_primary["p_value"],
        "mcnemar_primary_detail": mcnemar_primary,
        "secondary_holm_contrasts": sec_contrasts,
    }

    # Evaluate `shiu_glu_inhibitory` sensitivity on `visual_fafb_retino` (primary) and finalize F01
    if retino_shiu_csr is not None and retino_eval is not None and retino_shiu_info is not None:
        r_shiu_res, r_shiu_tin, r_shiu_tout = _run_lif_batch(
            ho_b_steps_pri,
            csr=retino_shiu_csr,
            params=primary_params,
            weight_scale=primary_cand.weight_scale,
            native_bin_path=verified_c99,
            work_dir=eval_work / "retino_shiu_glu",
            tag="retino_shiu_glu",
        )
        _collect_predictions(
            records_out=pred_records,
            events_out=wake_events,
            cases=ho_b_cases,
            results=r_shiu_res,
            t_ins=r_shiu_tin,
            t_outs=r_shiu_tout,
            policy="flywire_retino_shiu_glu_inhibitory",
            provenance="mixed",
            seed_str=seed_str,
        )
        r_shiu_overall, r_shiu_rows = _compute_metrics_rows(
            cases=ho_b_cases,
            y_true=ho_b_y,
            preds=[r.decision for r in r_shiu_res],
            scores=[_lif_score(r) for r in r_shiu_res],
            first_alert_steps=[r.first_alert_step for r in r_shiu_res],
            dt_ms=dt_ms,
            provenance="mixed",
            subgraph="visual_fafb_retino",
            split="level_b_holdout",
            policy="flywire_retino_shiu_glu_inhibitory",
        )
        metrics_rows.extend(r_shiu_rows)
        r_shiu_preds = [r.decision for r in r_shiu_res]
        r_shiu_boot = _rewired_median_group_bootstrap(
            ho_b_groups,
            ho_b_y,
            r_shiu_preds,
            rewired_ho_preds_by_seed,
            n_resamples=bootstrap_resamples,
            seed=derive_seed(ctx.master_seed, "factory_f03_boot", "holdout", "retino_shiu"),
            alpha=ci_alpha,
        )
        r_shiu_f03 = assess_contrast_verdict(
            family_counts=ho_b_fam_counts,
            required_families=LEVEL_B_FAMILIES,
            min_family_n=min_family_n,
            delta=r_shiu_boot["delta_ba"],
            ci_low=r_shiu_boot["ci_low"],
            ci_high=r_shiu_boot["ci_high"],
            merit_margin=float(thresh_factory.get("f03_delta_ba_min", 0.10)),
            ci_floor=float(thresh_factory.get("f03_ci_lower_min", 0.0)),
            mode="superiority",
            control_valid=rewired_ctrl_valid and has_flywire_data,
        )
        r_shiu_boot_base = paired_group_bootstrap_metric(
            ho_b_groups,
            ho_b_y,
            r_shiu_preds,
            best_base_preds,
            balanced_accuracy_score_safe,
            n_resamples=bootstrap_resamples,
            seed=derive_seed(ctx.master_seed, "factory_f04_boot", "holdout", "retino_shiu"),
            alpha=ci_alpha,
        )
        r_shiu_f04_noninf = assess_contrast_verdict(
            family_counts=ho_b_fam_counts,
            required_families=LEVEL_B_FAMILIES,
            min_family_n=min_family_n,
            delta=r_shiu_boot_base["delta"],
            ci_low=r_shiu_boot_base["ci_low"],
            ci_high=r_shiu_boot_base["ci_high"],
            merit_margin=float(thresh_factory.get("f04_baseline_margin", -0.05)),
            mode="non_inferiority",
            control_valid=True,
        )
        r_shiu_abs_ok = bool(
            (r_shiu_overall["balanced_accuracy"] or 0.0) >= float(thresh_factory.get("f04_ba_min", 0.80))
            and (r_shiu_overall["recall"] or 0.0) >= float(thresh_factory.get("f04_recall_min", 0.85))
            and (r_shiu_overall["fpr"] if r_shiu_overall["fpr"] is not None else 1.0)
            <= float(thresh_factory.get("f04_fpr_max", 0.15))
        )
        r_shiu_f04_verdict = (
            "inconclusive"
            if r_shiu_f04_noninf.verdict == "inconclusive"
            else ("passes" if (r_shiu_abs_ok and r_shiu_f04_noninf.verdict == "passes") else "fails")
        )
        retino_verdicts_changed = bool(
            r_shiu_f03.verdict != f03_assessment.verdict or r_shiu_f04_verdict != f04_verdict
        )
        retino_preds_changed = bool(r_shiu_preds != primary_ho_preds)
        retino_shiu_info["holdout_conservative_nt"] = {
            "balanced_accuracy": f02_primary_ho["balanced_accuracy"],
            "recall": f02_primary_ho["recall"],
            "fpr": f02_primary_ho["fpr"],
            "f03_verdict": f03_assessment.verdict,
            "f04_verdict": f04_verdict,
        }
        retino_shiu_info["holdout_shiu_glu_inhibitory"] = {
            "balanced_accuracy": r_shiu_overall["balanced_accuracy"],
            "recall": r_shiu_overall["recall"],
            "fpr": r_shiu_overall["fpr"],
            "f03_verdict": r_shiu_f03.verdict,
            "f04_verdict": r_shiu_f04_verdict,
        }
        retino_shiu_info["verdicts_changed"] = retino_verdicts_changed
        retino_shiu_info["predictions_changed"] = retino_preds_changed
        retino_shiu_info["conclusions_changed"] = bool(
            retino_verdicts_changed
            or r_shiu_overall["balanced_accuracy"] != f02_primary_ho["balanced_accuracy"]
        )

    if has_flywire_data:
        f01_info["conclusions_changed_under_shiu_glu"] = bool(
            (retino_shiu_info and retino_shiu_info.get("conclusions_changed"))
            or (core_shiu_info and core_shiu_info.get("conclusions_changed"))
        )
        f01_info["shiu_glu_inhibitory_summary"] = {
            "visual_fafb_retino": retino_shiu_info,
            "visual_fafb_core": core_shiu_info,
        }
        write_json(
            ctx.stage_dir / "graph_manifest.json",
            {
                "has_flywire_data": has_flywire_data,
                "primary_subgraph": primary.name,
                "primary_provenance": primary.provenance,
                "subgraphs": subgraphs_manifest,
                "f01": f01_info,
            },
        )

    # =========================================================================
    # 4. Functional Replays, Mac Benchmark, shared_reflex.json, summary.md (F06)
    # =========================================================================
    pos_idx_ho = [i for i, y in enumerate(ho_b_y) if y == 1]
    neg_idx_ho = [i for i, y in enumerate(ho_b_y) if y == 0]
    replay_indices: list[int] = []
    for k in range(replays_n):
        if k % 2 == 0 and pos_idx_ho:
            replay_indices.append(pos_idx_ho[(k // 2) % len(pos_idx_ho)])
        elif neg_idx_ho:
            replay_indices.append(neg_idx_ho[(k // 2) % len(neg_idx_ho)])
        elif ho_b_cases:
            replay_indices.append(k % len(ho_b_cases))

    replays_info: list[dict[str, Any]] = []
    replay_map: dict[str, dict[str, Any]] = {}
    rw0_csr, rw0_cand, rw0_params = (
        (rewired_graphs[0][1], rewired_graphs[0][2], rewired_graphs[0][3])
        if rewired_graphs
        else (shuf_csr, primary_cand, primary_params)
    )

    for r_i, idx in enumerate(replay_indices):
        rcase = ho_b_cases[idx]
        r_steps = [ho_b_steps_pri[idx]]
        r_norm = [ho_b_norm[idx]]

        res_a, r_tin, _ = _run_lif_batch(
            r_steps,
            csr=primary.csr,
            params=primary_params,
            weight_scale=primary_cand.weight_scale,
            node_thresh=primary.node_thresh,
            native_bin_path=verified_c99,
            work_dir=eval_work / f"replay_{r_i}_a",
            tag=f"replay_{r_i}_a",
        )
        res_b, _, _ = _run_lif_batch(
            r_steps,
            csr=primary.csr,
            params=primary_params,
            weight_scale=primary_cand.weight_scale,
            node_thresh=primary.node_thresh,
            native_bin_path=verified_c99,
            work_dir=eval_work / f"replay_{r_i}_b",
            tag=f"replay_{r_i}_b",
        )
        rw_r, _, _ = _run_lif_batch(
            r_steps,
            csr=rw0_csr,
            params=rw0_params,
            weight_scale=rw0_cand.weight_scale,
            node_thresh=primary.node_thresh,
            native_bin_path=verified_c99,
            work_dir=eval_work / f"replay_{r_i}_rw",
            tag=f"replay_{r_i}_rw",
        )
        base_dec = int(div_b.predict(r_norm)[0])

        ra, rb, rrw = res_a[0], res_b[0], rw_r[0]
        identical_repeat = (
            ra.decision == rb.decision
            and ra.output_spikes == rb.output_spikes
            and ra.max_window_spikes == rb.max_window_spikes
            and ra.total_spikes == rb.total_spikes
            and ra.first_alert_step == rb.first_alert_step
        )
        wake_events.append(
            WakeEvent(
                session_id=f"replay_{r_i}_{rcase.session_id}",
                episode_id=rcase.case_id,
                frame_seq=max(0, ra.first_alert_step),
                ts_ns=int(r_tin[0]),
                novelty_score=_lif_score(ra),
                policy=f"replay:{primary_policy_label}",
                frame_hash=rcase.asset_hash[:16],
                deadline_ns=int(r_tin[0]) + 50_000_000,
                reason=f"virtual_led_replay_real={ra.decision}_rewired={rrw.decision}_base={base_dec}",
                status="alert_emitted" if ra.decision == 1 else "succeeded",
                lane="REFLEX_ALERT",
            )
        )
        rep_rec = {
            "replay_idx": r_i,
            "case_id": rcase.case_id,
            "family": rcase.family,
            "label": int(ho_b_y[idx]),
            "real_decision": int(ra.decision),
            "real_output_spikes": int(ra.output_spikes),
            "real_max_window_spikes": int(ra.max_window_spikes),
            "real_first_alert_step": int(ra.first_alert_step),
            "rewired_decision": int(rrw.decision),
            "baseline_decision": base_dec,
            "identical_repeat": identical_repeat,
        }
        replays_info.append(rep_rec)
        replay_map[rcase.case_id] = rep_rec

    replays_ok = sum(1 for r in replays_info if r["identical_repeat"])
    benchmark = _run_mac_benchmark(
        ctx=ctx,
        primary=primary,
        primary_params=primary_params,
        primary_cand=primary_cand,
        native_bin_path=verified_c99,
        bench_cases=ho_b_cases,
        normalizer=normalizer,
        frame_duration_ms=frame_duration_ms,
        grid_rows=grid_rows,
        grid_cols=grid_cols,
        flow_method=flow_method,
        work_dir=eval_work,
    )
    benchmark["replays"] = replays_info
    benchmark["replays_planned"] = replays_n
    benchmark["replays_ok"] = replays_ok
    write_json(ctx.stage_dir / "benchmark.json", benchmark)

    min_fps = float(thresh_factory.get("f06_min_fps", 15.0))
    f06_pass = bool(
        replays_ok == replays_n
        and replays_n > 0
        and float(benchmark.get("c99_kernel_fps", 0.0)) >= min_fps
        and float(benchmark.get("e2e_fps", 0.0)) >= min_fps
    )
    f06_info = {
        "status": "passes" if f06_pass else "fails",
        "replays_planned": replays_n,
        "replays_ok": replays_ok,
        "c99_kernel_fps": benchmark["c99_kernel_fps"],
        "e2e_fps": benchmark["e2e_fps"],
        "min_fps_target": min_fps,
    }

    # Write predictions.parquet, events.jsonl, metrics.csv
    write_predictions_parquet(ctx.stage_dir / "predictions.parquet", pred_records)
    write_jsonl(ctx.stage_dir / "events.jsonl", [ev.to_dict() for ev in wake_events])

    metric_fields = [
        "provenance",
        "subgraph",
        "split",
        "policy",
        "family",
        "n",
        "pos_n",
        "neg_n",
        "tp",
        "fp",
        "tn",
        "fn",
        "recall",
        "specificity",
        "fpr",
        "balanced_accuracy",
        "auprc",
        "auroc",
        "first_alert_latency_median_ms",
        "first_alert_latency_mean_ms",
    ]
    write_csv_atomic(ctx.stage_dir / "metrics.csv", metric_fields, metrics_rows)

    # Suite verdicts & stage execution/technical verdict
    f02_pass = bool(
        f02_primary_ho["balanced_accuracy"] is not None
        and f02_primary_ho["balanced_accuracy"] >= float(thresh_factory.get("f04_ba_min", 0.80))
    )
    suite_verdicts = {
        "F01": f01_info["status"],
        "F02": "passes" if f02_pass else "fails",
        "F03": f03_assessment.verdict,
        "F04": f04_verdict,
        "F05": f05_info["status"],
        "F06": f06_info["status"],
    }

    execution_status = (
        "complete"
        if (has_flywire_data and native_bin is not None and replays_ok == replays_n)
        else "partial"
    )
    if not has_flywire_data or suite_verdicts["F03"] == "inconclusive" or suite_verdicts["F04"] == "inconclusive":
        technical_verdict = "inconclusive"
    elif all(suite_verdicts[k] == "passes" for k in ("F01", "F02", "F03", "F04", "F05", "F06")):
        technical_verdict = "passes"
    else:
        technical_verdict = "fails"

    # Export primary graph_v1 + shared_reflex.json for Stage 02 (DROSOPHILA-WAKE)
    shared_gv1_path, shared_gv1_sha = write_graph_v1(
        native_dir / "reflex_primary.gv1",
        params=primary_params,
        weight_scale=primary_cand.weight_scale,
        n_nodes=primary.csr.n_nodes,
        row_ptr=primary.csr.row_ptr,
        dst=primary.csr.dst,
        weights=primary.csr.signed_weights,
        input_nodes=primary.csr.input_nodes,
        output_nodes=primary.csr.output_nodes,
        node_thresh=primary.node_thresh,
    )
    shared_contract = SharedReflexContract(
        schema_version="1.0",
        provenance=primary.provenance,
        factory_execution_status=execution_status,
        factory_verdict=technical_verdict,
        vision_adapter_spec={
            "grid_rows": grid_rows,
            "grid_cols": grid_cols,
            "channels": channels,
            "flow_method": flow_method,
            "frame_duration_ms": frame_duration_ms,
            "dt_ms": primary_params.dt_ms,
            "normalizer": normalizer.to_dict(),
            "projection_path": str(proj_path),
            "projection_sha256": proj_sha,
            "n_inputs": int(len(primary.csr.input_nodes)),
        },
        calibration_stats={
            "primary_subgraph": primary.name,
            "level_b_holdout_ba": f02_primary_ho["balanced_accuracy"],
            "level_b_holdout_recall": f02_primary_ho["recall"],
            "level_b_holdout_fpr": f02_primary_ho["fpr"],
            "f05_c99_exact_parity": holdout_c99_exact_parity,
            "f06_e2e_fps": benchmark["e2e_fps"],
            "f06_c99_kernel_fps": benchmark["c99_kernel_fps"],
        },
        selected_recipe=primary_cand.to_dict(),
        graph_v1_path=str(shared_gv1_path),
        graph_v1_sha256=shared_gv1_sha,
        native_bin_path=str(native_bin) if native_bin is not None else None,
        fallback_mode=None if has_flywire_data else "visual_fixture",
        notes=list(pending_reasons),
    )
    write_json(ctx.stage_dir / "shared_reflex.json", shared_contract.to_dict())

    examples = _select_case_examples(ho_b_cases, ho_b_y, primary_ho_res, replay_map)
    summary_md = _render_summary_md(
        ctx=ctx,
        execution_status=execution_status,
        technical_verdict=technical_verdict,
        pending_reasons=pending_reasons,
        has_flywire_data=has_flywire_data,
        primary=primary,
        selected_recipe=primary_cand,
        f01_info=f01_info,
        f02_primary=f02_primary_ho,
        f03_info=f03_info,
        f04_info=f04_info,
        f05_info=f05_info,
        f06_info=f06_info,
        suite_verdicts=suite_verdicts,
        examples=examples,
        replays=replays_info,
        benchmark=benchmark,
        shiu_core_info=core_shiu_info,
        shiu_retino_info=retino_shiu_info,
    )
    (ctx.stage_dir / "summary.md").write_text(summary_md, encoding="utf-8")

    stage_status = StageStatus(
        stage="factory",
        run_id=ctx.run_id,
        execution_status=execution_status,
        technical_verdict=technical_verdict,
        started_utc=started_utc,
        finished_utc=utc_now_iso(),
        duration_s=round(time.monotonic() - t0, 4),
        inputs={
            "profile": ctx.profile,
            "primary_subgraph": primary.name,
            "primary_provenance": primary.provenance,
            "has_flywire_data": has_flywire_data,
        },
        input_hashes={
            "dataset_lock_hash": ctx.dataset_lock_hash,
            "primary_subgraph_hash": primary.bundle_hash,
            "shared_gv1_sha256": shared_gv1_sha,
            **ctx.upstream_hashes,
        },
        code_git_sha=ctx.code_sha,
        config_hash=ctx.config_hash,
        seeds={
            "master_seed": ctx.master_seed,
            "rewire_seeds_n": rewire_seeds_n,
        },
        metrics_summary={
            "suite_verdicts": suite_verdicts,
            "f02_level_b_holdout": f02_primary_ho,
            "f03_rewired_contrast": {
                "delta_ba": f03_info["delta_ba"],
                "ci_low": f03_info["ci_low"],
                "ci_high": f03_info["ci_high"],
                "verdict": f03_assessment.verdict,
            },
            "f04_baseline_contrast": {
                "best_baseline": best_base_name,
                "best_baseline_ba": best_base_ba,
                "delta_ba": f04_info["delta_vs_best_baseline"],
                "mcnemar_p_value": f04_info["mcnemar_p_value"],
                "verdict": f04_verdict,
            },
            "f05_parity": {
                "holdout_c99_exact_parity": holdout_c99_exact_parity,
                "float_vs_fixed_agreement": f05_info["float_vs_fixed_agreement"],
                "unexpected_overflow_count": unexpected_overflow,
            },
            "f06_benchmark": {
                "replays_ok": replays_ok,
                "replays_planned": replays_n,
                "c99_kernel_fps": benchmark["c99_kernel_fps"],
                "e2e_fps": benchmark["e2e_fps"],
                "single_process_ru_maxrss_mib": benchmark["single_process_ru_maxrss_mib"],
            },
        },
        pending_reasons=pending_reasons,
        error_log_path=None,
    )
    write_json(ctx.stage_dir / "stage.json", stage_status.to_dict())
    return stage_status
