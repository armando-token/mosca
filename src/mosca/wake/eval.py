"""DROSOPHILA-WAKE stage evaluator (`run_stage`), leak-free session generator, W01-W06 benchmarks, and reports."""

from __future__ import annotations

import hashlib
import json
import math
import struct
import tempfile
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

# Ensure mosca.data.extract is imported before mosca.graphs.* to avoid circular import
import mosca.data.extract  # noqa: F401
from mosca.artifacts import (
    CorruptArtifactError,
    FrozenManifest,
    SharedReflexContract,
    StageStatus,
    WakeEvent,
    read_json,
    write_csv_atomic,
    write_json,
    write_jsonl,
)
from mosca.data.extract import extract_cx_subgraph, extract_mb_subgraph
from mosca.factory.export import (
    GRAPH_V1_HEADER_SIZE,
    run_native_kernel,
    validate_graph_v1,
    write_inputs_v1,
)
from mosca.factory.lif import (
    LIFParams,
    LIFQuantizedParams,
    expand_frame_inputs_to_steps,
    simulate_lif_fixed,
)
from mosca.graphs.controls import validate_control_graph
from mosca.graphs.csr import CSRGraph
from mosca.graphs.schema import GraphBundle, build_mb_fixture_graph
from mosca.metrics import (
    assess_contrast_verdict,
    evaluate_rewired_contrast,
    latency_percentiles,
    paired_group_bootstrap_values,
)
from mosca.runner import StageContext
from mosca.runtime import get_rss_mib, sha256_file, utc_now_iso
from mosca.seeds import audit_split_cases, derive_seed, format_seed_fields, rng_from_seed
from mosca.vision.feature import (
    FlowQuantileNormalizer,
    apply_spatial_projection,
    build_spatial_input_projection,
    extract_flow_from_frames,
)
from mosca.vision.fixtures import build_visual_fixture_arrays, make_fixture_clip
from mosca.wake.backends import LocalVLMBackend, VirtualStubBackend, WallclockStubBackend
from mosca.wake.compass import run_compass_benchmark
from mosca.wake.encoders import WakeVisualEncoder, compute_frame_hash
from mosca.wake.novelty import (
    AlwaysOnPolicy,
    CosineMemoryPolicy,
    MBNoveltyPolicy,
    PeriodicPolicy,
    ablate_mb_apl,
    build_mb_csr,
    build_random_sparse_mb_csr,
    rewire_mb_by_degree,
)
from mosca.wake.scheduler import WakeScheduler

WAKE_FAMILIES: tuple[str, ...] = (
    "first_seen",
    "repeat",
    "similar_new",
    "same_changed_view",
    "background_change",
    "two_new_close",
    "occluded",
    "lighting_only",
)


# ---------------------------------------------------------------------------
# Reflex Dependency Loader (01_factory/shared_reflex.json -> visual_fixture fallback)
# ---------------------------------------------------------------------------


@dataclass
class ReflexRunner:
    """Self-contained reflex detector for W03 fast-lane latency & alert verification."""

    provenance: str
    fallback_used: bool
    fallback_reason: str | None
    graph: Any
    params: LIFParams | LIFQuantizedParams
    weight_scale: float
    normalizer: FlowQuantileNormalizer
    proj_matrix: np.ndarray
    dependency_record: dict[str, Any]
    grid_rows: int = 8
    grid_cols: int = 8
    flow_method: str = "farneback"
    dt_ms: float = 0.5
    frame_duration_ms: float = 10.0
    weights_already_quantized: bool = False
    thresh_already_quantized: bool = False

    def encode_window(self, frames: Sequence[np.ndarray]) -> np.ndarray:
        """Run shared optical-flow adapter + frozen normalizer + spatial projection."""
        flow = extract_flow_from_frames(
            frames,
            grid_rows=self.grid_rows,
            grid_cols=self.grid_cols,
            method=self.flow_method,
        )
        normed = self.normalizer.transform(flow)
        inp_frames = apply_spatial_projection(normed, self.proj_matrix)
        return expand_frame_inputs_to_steps(
            inp_frames,
            dt_ms=self.dt_ms,
            frame_duration_ms=self.frame_duration_ms,
        )

    def run_kernel(self, steps: np.ndarray) -> tuple[int, int]:
        """Run exact fixed-point LIF kernel on encoded steps -> `(decision, spikes)`."""
        res = simulate_lif_fixed(
            steps,
            params=self.params,
            weight_scale=self.weight_scale,
            graph=self.graph,
            weights_already_quantized=self.weights_already_quantized,
            thresh_already_quantized=self.thresh_already_quantized,
        )
        return int(res.decision), int(res.output_spikes)

    def evaluate_window(self, frames: Sequence[np.ndarray]) -> tuple[int, int]:
        """Run shared flow adapter + fixed-point LIF on a short frame window -> `(decision, spikes)`."""
        steps = self.encode_window(frames)
        return self.run_kernel(steps)


def decode_graph_v1(gv1_path: Path) -> tuple[LIFQuantizedParams, dict[str, Any]]:
    """Validate and decode a `graph_v1` binary file into `LIFQuantizedParams` and graph arrays."""
    raw = gv1_path.read_bytes()
    hdr = validate_graph_v1(raw)
    qparams = LIFQuantizedParams(
        q_shift=int(hdr.q_shift),
        dt_q=int(hdr.dt_q),
        tau_m_q=int(hdr.tau_m_q),
        tau_exc_q=int(hdr.tau_exc_q),
        tau_inh_q=int(hdr.tau_inh_q),
        alpha_m_q=int(hdr.alpha_m_q),
        alpha_exc_q=int(hdr.alpha_exc_q),
        alpha_inh_q=int(hdr.alpha_inh_q),
        v_rest_q=int(hdr.v_rest_q),
        v_thresh_q=int(hdr.v_thresh_q),
        v_reset_q=int(hdr.v_reset_q),
        input_scale_q=int(hdr.input_scale_q),
        refractory_steps=int(hdr.refractory_steps),
        delay_steps=int(hdr.delay_steps),
        readout_window_steps=int(hdr.readout_window_steps),
        k_readout=int(hdr.k_readout),
    )

    off = GRAPH_V1_HEADER_SIZE
    rp_end = off + (hdr.n_nodes + 1) * 4
    row_ptr = np.frombuffer(raw[off:rp_end], dtype="<u4").astype(np.uint32, copy=True)
    off = rp_end

    dst_end = off + hdr.n_edges * 4
    dst = np.frombuffer(raw[off:dst_end], dtype="<u4").astype(np.uint32, copy=True)
    off = dst_end

    w_end = off + hdr.n_edges * 4
    weights_q = np.frombuffer(raw[off:w_end], dtype="<i4").astype(np.int32, copy=True)
    off = w_end

    inp_end = off + hdr.n_inputs * 4
    input_nodes = np.frombuffer(raw[off:inp_end], dtype="<u4").astype(np.uint32, copy=True)
    off = inp_end

    out_end = off + hdr.n_outputs * 4
    output_nodes = np.frombuffer(raw[off:out_end], dtype="<u4").astype(np.uint32, copy=True)
    off = out_end

    nt_end = off + hdr.n_nodes * 4
    node_thresh_q = np.frombuffer(raw[off:nt_end], dtype="<i4").astype(np.int32, copy=True)

    graph_dict = {
        "n_nodes": int(hdr.n_nodes),
        "n_edges": int(hdr.n_edges),
        "row_ptr": row_ptr,
        "dst": dst,
        "weights_q": weights_q,
        "input_nodes": input_nodes,
        "output_nodes": output_nodes,
        "node_thresh_q": node_thresh_q,
    }
    return qparams, graph_dict


def _make_fallback_reflex(
    ctx: StageContext,
    *,
    present: bool,
    loaded: bool,
    diagnostic: str,
    fallback_reason: str,
    shared_path: Path,
    extra: dict[str, Any] | None = None,
) -> ReflexRunner:
    vg = build_visual_fixture_arrays()
    proj = build_spatial_input_projection(len(vg.input_nodes))
    loom_clip = make_fixture_clip("looming", t_steps=10, master_seed=ctx.master_seed)
    rec_clip = make_fixture_clip("receding", t_steps=10, master_seed=ctx.master_seed)
    fb_norm = FlowQuantileNormalizer(quantile=0.95).fit(
        [extract_flow_from_frames(loom_clip), extract_flow_from_frames(rec_clip)]
    )
    default_params = LIFParams(dt_ms=0.5, input_scale=1.5, readout_window_steps=10, k_readout=1, q_shift=10)
    rec: dict[str, Any] = {
        "shared_reflex_path": str(shared_path),
        "present": present,
        "loaded": loaded,
        "fallback_used": True,
        "fallback_mode": "visual_fixture",
        "provenance": "synthetic_surrogate",
        "graph_v1_loaded": False,
        "projection_loaded": False,
        "c99_verified": False,
        "diagnostic": diagnostic,
    }
    if extra:
        rec.update(extra)
    return ReflexRunner(
        provenance="synthetic_surrogate",
        fallback_used=True,
        fallback_reason=fallback_reason,
        graph=vg,
        params=default_params,
        weight_scale=1.5,
        normalizer=fb_norm,
        proj_matrix=proj,
        dependency_record=rec,
    )


def load_reflex_dependency(ctx: StageContext) -> ReflexRunner:
    """Load `01_factory/shared_reflex.json`, `graph_v1`, projection, and normalizer, or fall back cleanly."""
    shared_path = ctx.run_dir / "01_factory" / "shared_reflex.json"
    if not shared_path.is_file():
        return _make_fallback_reflex(
            ctx,
            present=False,
            loaded=False,
            diagnostic="missing_01_factory_shared_reflex_json",
            fallback_reason="missing_shared_reflex_json",
            shared_path=shared_path,
        )

    try:
        raw = read_json(shared_path)
        contract = SharedReflexContract.from_dict(raw)
        adapter_spec = dict(contract.vision_adapter_spec or {})
        cal_stats = dict(contract.calibration_stats or {})
        recipe = dict(contract.selected_recipe or {})

        # Resolve normalizer from vision_adapter_spec (canonical Factory location) or calibration_stats
        norm_dict = adapter_spec.get("normalizer")
        if not isinstance(norm_dict, dict):
            norm_dict = cal_stats.get("normalizer")
        if not isinstance(norm_dict, dict):
            return _make_fallback_reflex(
                ctx,
                present=True,
                loaded=False,
                diagnostic="shared_reflex_missing_normalizer_in_vision_adapter_spec",
                fallback_reason="missing_normalizer",
                shared_path=shared_path,
                extra={"shared_reflex_sha256": sha256_file(shared_path)},
            )
        norm = FlowQuantileNormalizer.from_dict(norm_dict)

        # Resolve graph_v1 binary path and SHA-256
        gv1_raw = contract.graph_v1_path
        if not gv1_raw or not Path(gv1_raw).is_file():
            return _make_fallback_reflex(
                ctx,
                present=True,
                loaded=False,
                diagnostic=f"missing_graph_v1_path:{gv1_raw}",
                fallback_reason="missing_graph_v1",
                shared_path=shared_path,
                extra={"shared_reflex_sha256": sha256_file(shared_path)},
            )
        gv1_path = Path(gv1_raw)
        gv1_sha = sha256_file(gv1_path)
        if contract.graph_v1_sha256 and gv1_sha != contract.graph_v1_sha256:
            return _make_fallback_reflex(
                ctx,
                present=True,
                loaded=False,
                diagnostic="graph_v1_sha256_mismatch",
                fallback_reason="corrupt_graph_v1_sha",
                shared_path=shared_path,
                extra={"shared_reflex_sha256": sha256_file(shared_path)},
            )

        qparams, graph_dict = decode_graph_v1(gv1_path)

        # Resolve spatial projection matrix
        proj_raw = adapter_spec.get("projection_path")
        if not proj_raw or not Path(proj_raw).is_file():
            return _make_fallback_reflex(
                ctx,
                present=True,
                loaded=False,
                diagnostic=f"missing_projection_path:{proj_raw}",
                fallback_reason="missing_projection_matrix",
                shared_path=shared_path,
                extra={"shared_reflex_sha256": sha256_file(shared_path)},
            )
        proj_path = Path(proj_raw)
        proj_sha = sha256_file(proj_path)
        exp_proj_sha = adapter_spec.get("projection_sha256")
        if exp_proj_sha and proj_sha != exp_proj_sha:
            return _make_fallback_reflex(
                ctx,
                present=True,
                loaded=False,
                diagnostic="projection_sha256_mismatch",
                fallback_reason="corrupt_projection_sha",
                shared_path=shared_path,
                extra={"shared_reflex_sha256": sha256_file(shared_path)},
            )
        proj_matrix = np.load(proj_path)
        grid_rows = int(adapter_spec.get("grid_rows", 8))
        grid_cols = int(adapter_spec.get("grid_cols", 8))
        channels = int(adapter_spec.get("channels", 4))
        expected_shape = (grid_rows * grid_cols * channels, int(len(graph_dict["input_nodes"])))
        if proj_matrix.shape != expected_shape:
            raise CorruptArtifactError(
                f"Projection shape {proj_matrix.shape} != expected {expected_shape}"
            )

        dt_ms = float(adapter_spec.get("dt_ms", float(qparams.dt_q) / float(1 << qparams.q_shift)))
        frame_duration_ms = float(adapter_spec.get("frame_duration_ms", 10.0))
        flow_method = str(adapter_spec.get("flow_method", "farneback"))

        # Verify native C99 binary parity against graph_v1 if provided
        native_bin_raw = contract.native_bin_path
        c99_verified = False
        c99_diag = "native_bin_absent"
        if native_bin_raw and Path(native_bin_raw).is_file():
            try:
                test_clip = make_fixture_clip("looming", t_steps=4, master_seed=ctx.master_seed)
                test_flow = extract_flow_from_frames(test_clip, grid_rows=grid_rows, grid_cols=grid_cols, method=flow_method)
                test_steps = expand_frame_inputs_to_steps(
                    apply_spatial_projection(norm.transform(test_flow), proj_matrix),
                    dt_ms=dt_ms,
                    frame_duration_ms=frame_duration_ms,
                )
                py_res = simulate_lif_fixed(
                    test_steps,
                    params=qparams,
                    graph=graph_dict,
                    weights_already_quantized=True,
                    thresh_already_quantized=True,
                )
                with tempfile.TemporaryDirectory() as tmp_d:
                    iv1 = write_inputs_v1(Path(tmp_d) / "verify.iv1", test_steps[None, ...], q_shift=qparams.q_shift)
                    c_out = run_native_kernel(native_bin_raw, gv1_path, iv1)
                    c_clip = c_out["clips"][0]
                    c99_verified = bool(
                        int(c_clip["decision"]) == int(py_res.decision)
                        and int(c_clip["output_spikes"]) == int(py_res.output_spikes)
                    )
                    c99_diag = "verified_exact_parity" if c99_verified else "parity_mismatch"
            except Exception as exc:
                c99_verified = False
                c99_diag = f"native_verify_error:{type(exc).__name__}:{exc}"

        fb_mode = contract.fallback_mode
        fallback_used = bool(fb_mode) or (contract.provenance == "synthetic_surrogate")
        eff_prov = "synthetic_surrogate" if fallback_used else contract.provenance

        rec = {
            "shared_reflex_path": str(shared_path),
            "shared_reflex_sha256": sha256_file(shared_path),
            "present": True,
            "loaded": True,
            "fallback_used": fallback_used,
            "fallback_mode": fb_mode or "none",
            "provenance": eff_prov,
            "factory_execution_status": contract.factory_execution_status,
            "factory_verdict": contract.factory_verdict,
            "primary_subgraph": cal_stats.get("primary_subgraph"),
            "graph_v1_path": str(gv1_path),
            "graph_v1_sha256": gv1_sha,
            "graph_v1_loaded": True,
            "graph_v1_n_nodes": int(graph_dict["n_nodes"]),
            "graph_v1_n_edges": int(graph_dict["n_edges"]),
            "projection_path": str(proj_path),
            "projection_sha256": proj_sha,
            "projection_loaded": True,
            "normalizer_source": "vision_adapter_spec" if "normalizer" in adapter_spec else "calibration_stats",
            "native_bin_path": native_bin_raw,
            "c99_verified": c99_verified,
            "c99_verify_diag": c99_diag,
            "selected_recipe": recipe,
            "diagnostic": "loaded_shared_reflex_graph_v1" if not fallback_used else f"contract_fallback:{fb_mode or 'synthetic'}",
        }
        return ReflexRunner(
            provenance=eff_prov,
            fallback_used=fallback_used,
            fallback_reason=fb_mode,
            graph=graph_dict,
            params=qparams,
            weight_scale=1.0,
            normalizer=norm,
            proj_matrix=proj_matrix,
            dependency_record=rec,
            grid_rows=grid_rows,
            grid_cols=grid_cols,
            flow_method=flow_method,
            dt_ms=dt_ms,
            frame_duration_ms=frame_duration_ms,
            weights_already_quantized=True,
            thresh_already_quantized=True,
        )
    except (CorruptArtifactError, Exception) as exc:
        return _make_fallback_reflex(
            ctx,
            present=True,
            loaded=False,
            diagnostic=f"corrupt_or_incompatible_shared_reflex:{type(exc).__name__}:{exc}",
            fallback_reason="corrupt_shared_reflex_json",
            shared_path=shared_path,
        )


# ---------------------------------------------------------------------------
# Leak-Free Session Generator & Oracle Evaluator
# ---------------------------------------------------------------------------


@dataclass
class OracleEpisode:
    truth_episode_id: str
    session_id: str
    family: str
    is_novel: bool
    onset_ns: int
    offset_ns: int
    start_seq: int
    end_seq: int


@dataclass
class SessionSpec:
    session_id: str
    split: str
    template_id: str
    seed: int
    duration_s: float
    fps: int
    primary_family: str
    metadata: dict[str, Any]
    asset_hash: str


def _render_object_sprite(
    yy: np.ndarray,
    xx: np.ndarray,
    *,
    cx: float,
    cy: float,
    radius: float,
    sides: int,
    rot_rad: float,
    freq: float,
    phase: float,
    contrast: float = 75.0,
) -> tuple[np.ndarray, np.ndarray]:
    dx = xx - cx
    dy = yy - cy
    dist = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx) - rot_rad
    if sides >= 3:
        sector = 2.0 * math.pi / float(sides)
        local_ang = np.mod(ang, sector) - 0.5 * sector
        eff_r = radius * math.cos(0.5 * sector) / np.maximum(np.cos(local_ang), 0.25)
    else:
        eff_r = np.full_like(dist, radius)
    mask = np.clip(0.5 + (eff_r - dist) / 1.5, 0.0, 1.0).astype(np.float32)
    # Asymmetric texture so orientation/rotation & shape differences are visually distinct
    tex = 115.0 + contrast * np.sin(dx * freq * math.cos(rot_rad) + dy * freq * math.sin(rot_rad) + phase) * np.cos(
        dist * 0.25
    )
    return mask, tex.astype(np.float32)


def _render_bg(H: int, W: int, rng: np.random.Generator, split_slot: int) -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    f1 = float(rng.uniform(0.10, 0.22)) + 0.015 * split_slot
    f2 = float(rng.uniform(0.10, 0.22))
    p1 = float(rng.uniform(0.0, 2.0 * math.pi))
    p2 = float(rng.uniform(0.0, 2.0 * math.pi))
    bg = 185.0 + 10.0 * np.sin(xx * f1 + p1) * np.cos(yy * f2 + p2)
    return bg.astype(np.float32)


def _generate_object_params(rng: np.random.Generator, *, split_slot: int, obj_idx: int) -> dict[str, Any]:
    # Place objects in distinct quadrants/zones and distinct geometric/spectral shapes
    zones = [(26.0, 28.0), (68.0, 28.0), (28.0, 68.0), (68.0, 68.0), (48.0, 48.0), (30.0, 48.0), (66.0, 48.0)]
    zx, zy = zones[(obj_idx + split_slot) % len(zones)]
    return {
        "cx": zx + float(rng.uniform(-4.0, 4.0)),
        "cy": zy + float(rng.uniform(-4.0, 4.0)),
        "radius": float(rng.uniform(14.0, 21.0)),
        "sides": int(rng.choice([0, 3, 4, 5, 6])),
        "rot_rad": float(rng.uniform(0.0, 2.0 * math.pi)),
        "freq": float(rng.uniform(0.22, 0.52)),
        "phase": float(rng.uniform(0.0, 2.0 * math.pi)),
        "contrast": float(rng.uniform(60.0, 90.0)),
    }


def build_wake_session_manifests(
    *,
    master_seed: int,
    cal_sessions: int,
    holdout_sessions: int,
    stress_sessions: int,
    duration_s: float,
    fps: int = 5,
) -> list[SessionSpec]:
    """Build leak-free `cal / holdout / stress` session manifests with split-disjoint templates."""
    specs: list[SessionSpec] = []
    splits = [
        ("calibration", cal_sessions, 0),
        ("holdout", holdout_sessions, 1),
        ("stress", stress_sessions, 2),
    ]
    for split_name, n_sess, split_slot in splits:
        for idx in range(n_sess):
            primary_fam = WAKE_FAMILIES[idx % len(WAKE_FAMILIES)]
            tpl_slot = idx // len(WAKE_FAMILIES)
            template_id = f"wake_{split_name}_{primary_fam}_tpl{tpl_slot}"
            session_id = f"wake_{split_name}_s{idx:03d}"
            seed = derive_seed(master_seed, "wake_sessions", split_name, session_id, primary_fam)
            sf = format_seed_fields(seed)
            meta = {
                "split_slot": split_slot,
                "duration_s": float(duration_s),
                "fps": int(fps),
                "primary_family": primary_fam,
                "seed_hex": sf["seed_hex"],
                "session_slot": idx,
            }
            ah_payload = {
                "session_id": session_id,
                "split": split_name,
                "template_id": template_id,
                "seed": sf["seed_str"],
                "meta": meta,
            }
            ah = hashlib.sha256(json.dumps(ah_payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]
            specs.append(
                SessionSpec(
                    session_id=session_id,
                    split=split_name,
                    template_id=template_id,
                    seed=seed,
                    duration_s=float(duration_s),
                    fps=int(fps),
                    primary_family=primary_fam,
                    metadata=meta,
                    asset_hash=ah,
                )
            )
    return specs


def stream_wake_session(
    spec: SessionSpec,
    *,
    height: int = 96,
    width: int = 96,
) -> tuple[list[tuple[int, int, np.ndarray, str]], list[OracleEpisode]]:
    """Generate deterministic frames `(seq, ts_ns, frame, frame_hash)` and separate oracle episodes.

    Includes 2 familiarization background frames at `ts_ns = -2.0s, -1.8s` (before `t=0`) so all
    policies settle on the initial empty background identically without wasting `t>=0` cooldown.
    Note: `OracleEpisode` (including `truth_episode_id` and `is_novel`) is NEVER exposed to
    any encoder, novelty policy, or scheduler.
    """
    rng = rng_from_seed(spec.seed)
    split_slot = int(spec.metadata.get("split_slot", 0))
    fps = int(spec.fps)
    n_frames = max(30, int(round(spec.duration_s * fps)))
    dt_ns = int(round(1e9 / float(fps)))

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    bg_base = _render_bg(height, width, rng, split_slot)

    # Plan episode schedule so consecutive novel episodes are >= 1.8s apart (> cooldown_s=1.5s),
    # while distractors appear in-between to test false-wake suppression and cooldown interference.
    if n_frames <= 60:
        # Smoke (10s @ 5Hz = 50 frames): 5 events of 3 frames each, spaced cleanly
        base_seq = ["first_seen", "repeat", "similar_new", "lighting_only", "occluded"]
        if spec.primary_family == "two_new_close":
            base_seq = ["two_new_close", "repeat", "lighting_only", "first_seen"]
        elif spec.primary_family in {"same_changed_view", "background_change"}:
            base_seq[1] = spec.primary_family
        event_families = base_seq
        ev_len = 3
        gap_len = 6  # 3+6 = 9 frames = 1.8s between event onsets
    else:
        # Standard / Extended (30s @ 5Hz = 150 frames): 11 events -> >= 5 novel episodes per session -> >=180 in 36 holdout sessions
        event_families = [
            "first_seen",
            "repeat",
            "similar_new",
            "lighting_only",
            "first_seen",
            "same_changed_view",
            "two_new_close",
            "background_change",
            "occluded",
            "repeat",
            "similar_new",
        ]
        shift = int(spec.metadata.get("session_slot", 0)) % len(event_families)
        event_families = event_families[shift:] + event_families[:shift]
        if spec.primary_family not in event_families:
            event_families[0] = spec.primary_family
        # Ensure first event establishes a reference object when a distractor shifts to slot 0
        if event_families[0] in {"repeat", "same_changed_view", "lighting_only", "background_change"}:
            event_families.insert(0, "first_seen")
            event_families.pop()
        ev_len = 4
        gap_len = 7  # 4+7 = 11 frames = 2.2s between event onsets

    raw_frames = [bg_base.copy() for _ in range(n_frames)]
    episodes: list[OracleEpisode] = []

    seen_objects: list[dict[str, Any]] = []
    obj_counter = 0
    cursor = 1  # Start right after pre-roll

    def _draw_obj(
        f_idx0: int,
        f_idx1: int,
        obj: dict[str, Any],
        *,
        occ: bool = False,
        gain: float = 1.0,
        offset: float = 0.0,
        bg_override: np.ndarray | None = None,
    ) -> None:
        m, tex = _render_object_sprite(
            yy,
            xx,
            cx=obj["cx"],
            cy=obj["cy"],
            radius=obj["radius"],
            sides=obj["sides"],
            rot_rad=obj["rot_rad"],
            freq=obj["freq"],
            phase=obj["phase"],
            contrast=obj["contrast"],
        )
        for t in range(max(0, f_idx0), min(n_frames, f_idx1)):
            canvas = bg_override.copy() if bg_override is not None else bg_base.copy()
            canvas = (1.0 - m) * canvas + m * tex
            if occ:
                ox0 = int(max(0, min(width - 14, obj["cx"] - 6)))
                canvas[:, ox0 : ox0 + 12] = 140.0
            canvas = canvas * gain + offset
            raw_frames[t] = canvas

    ep_counter = 0
    for fam in event_families:
        if cursor + ev_len > n_frames:
            break

        if fam == "two_new_close":
            # Two distinct novel objects separated by ~1.6s (> cooldown_s=1.5s) with background gap
            sub_gap = max(5, int(round(1.6 * fps)) - ev_len)
            if cursor + 2 * ev_len + sub_gap > n_frames:
                sub_gap = max(2, (n_frames - cursor - 2 * ev_len))
            for sub_i in range(2):
                s0 = cursor + sub_i * (ev_len + sub_gap)
                s1 = min(n_frames, s0 + ev_len)
                if s0 >= n_frames:
                    break
                obj = _generate_object_params(rng, split_slot=split_slot, obj_idx=obj_counter)
                obj_counter += 1
                seen_objects.append(obj)
                _draw_obj(s0, s1, obj)
                ep_counter += 1
                episodes.append(
                    OracleEpisode(
                        truth_episode_id=f"{spec.session_id}:truth_ep{ep_counter:03d}",
                        session_id=spec.session_id,
                        family="two_new_close",
                        is_novel=True,
                        onset_ns=s0 * dt_ns,
                        offset_ns=(s1 - 1) * dt_ns,
                        start_seq=s0,
                        end_seq=s1 - 1,
                    )
                )
            cursor = cursor + 2 * ev_len + sub_gap + gap_len
            continue

        s0 = cursor
        s1 = min(n_frames, cursor + ev_len)

        if fam in {"first_seen", "occluded"}:
            obj = _generate_object_params(rng, split_slot=split_slot, obj_idx=obj_counter)
            obj_counter += 1
            seen_objects.append(obj)
            _draw_obj(s0, s1, obj, occ=(fam == "occluded"))
            is_novel = True
        elif fam == "similar_new":
            if seen_objects:
                ref = seen_objects[0]
                obj = {
                    "cx": ref["cx"] + float(rng.uniform(10.0, 16.0)) * (1.0 if ref["cx"] < 50 else -1.0),
                    "cy": ref["cy"] + float(rng.uniform(-8.0, 8.0)),
                    "radius": ref["radius"] * float(rng.uniform(0.9, 1.15)),
                    "sides": 3 if ref["sides"] != 3 else 6,
                    "rot_rad": ref["rot_rad"] + 1.2,
                    "freq": 0.48 if ref["freq"] < 0.35 else 0.20,
                    "phase": ref["phase"] + 1.8,
                    "contrast": ref["contrast"],
                }
            else:
                obj = _generate_object_params(rng, split_slot=split_slot, obj_idx=obj_counter)
            obj_counter += 1
            seen_objects.append(obj)
            _draw_obj(s0, s1, obj)
            is_novel = True
        elif fam == "repeat":
            if not seen_objects:
                obj = _generate_object_params(rng, split_slot=split_slot, obj_idx=obj_counter)
                obj_counter += 1
                seen_objects.append(obj)
                is_novel = True
            else:
                obj = seen_objects[0]
                is_novel = False
            _draw_obj(s0, s1, obj)
        elif fam == "same_changed_view":
            if not seen_objects:
                obj = _generate_object_params(rng, split_slot=split_slot, obj_idx=obj_counter)
                obj_counter += 1
                seen_objects.append(obj)
                is_novel = True
            else:
                ref = seen_objects[0]
                obj = {
                    **ref,
                    "cx": ref["cx"] + float(rng.uniform(-1.5, 1.5)),
                    "cy": ref["cy"] + float(rng.uniform(-1.5, 1.5)),
                    "rot_rad": ref["rot_rad"] + float(rng.uniform(-0.15, 0.15)),
                }
                is_novel = False
            _draw_obj(s0, s1, obj)
        elif fam == "lighting_only":
            gain = float(rng.choice([0.65, 1.20]))
            offset = float(rng.uniform(-12.0, 12.0))
            if seen_objects:
                _draw_obj(s0, s1, seen_objects[0], gain=gain, offset=offset)
            else:
                for t in range(s0, s1):
                    raw_frames[t] = bg_base * gain + offset
            is_novel = False
        else:
            bg_alt = bg_base + 5.0 * np.sin(xx * 0.14 + 0.7)
            if seen_objects:
                _draw_obj(s0, s1, seen_objects[0], bg_override=bg_alt)
            else:
                for t in range(s0, s1):
                    raw_frames[t] = bg_alt.copy()
            is_novel = False

        ep_counter += 1
        episodes.append(
            OracleEpisode(
                truth_episode_id=f"{spec.session_id}:truth_ep{ep_counter:03d}",
                session_id=spec.session_id,
                family=fam,
                is_novel=is_novel,
                onset_ns=s0 * dt_ns,
                offset_ns=(s1 - 1) * dt_ns,
                start_seq=s0,
                end_seq=s1 - 1,
            )
        )
        # Shorter gap after non-novel distractors (0.8s) and full gap after novel (>=1.8s)
        cursor = s1 + (gap_len if is_novel else max(3, gap_len // 2))

    # Build 2 pre-roll background frames at ts_ns = -2.0s, -1.8s so background habituates before t=0
    frames: list[tuple[int, int, np.ndarray, str]] = []
    for pre_i, pre_ts_ns in enumerate((-2_000_000_000, -1_800_000_000)):
        noisy_pre = bg_base + rng.normal(0.0, 1.0, size=(height, width)).astype(np.float32)
        pre_u8 = np.clip(noisy_pre, 0, 255).astype(np.uint8)
        frames.append((-2 + pre_i, pre_ts_ns, pre_u8, compute_frame_hash(pre_u8)))

    for seq in range(n_frames):
        noisy = raw_frames[seq] + rng.normal(0.0, 1.2, size=(height, width)).astype(np.float32)
        frame_u8 = np.clip(noisy, 0, 255).astype(np.uint8)
        fh = compute_frame_hash(frame_u8)
        frames.append((seq, seq * dt_ns, frame_u8, fh))

    return frames, episodes


# ---------------------------------------------------------------------------
# Policy Execution & Oracle Scoring (keeps truth_episode_id strictly in evaluator)
# ---------------------------------------------------------------------------


@dataclass
class SessionEvalResult:
    session_id: str
    split: str
    duration_s: float
    novel_total: int
    novel_covered: int
    novel_vlm_in_time: int
    non_novel_total: int
    false_wakes: int
    requests_issued: int
    calls_started: int
    calls_succeeded: int
    calls_timeout: int
    calls_dropped: int
    calls_deduped: int
    by_family_total: dict[str, int]
    by_family_covered: dict[str, int]
    by_family_fp: dict[str, int]
    sample_tp: dict[str, Any] | None = None
    sample_fp: dict[str, Any] | None = None
    sample_fn: dict[str, Any] | None = None


def evaluate_policy_on_sessions(
    policy_factory: Any,
    encoded_sessions: Sequence[tuple[SessionSpec, list[tuple[int, int, np.ndarray, str]], list[OracleEpisode]]],
    *,
    theta_high: float,
    theta_low: float,
    scheduler_cfg: dict[str, Any],
    backend_seed: int,
    record_events: bool = False,
) -> tuple[list[SessionEvalResult], list[WakeEvent]]:
    """Run `policy` + `WakeScheduler` + `VirtualStubBackend` on pre-encoded PN streams."""
    results: list[SessionEvalResult] = []
    all_events: list[WakeEvent] = []

    for s_idx, (spec, encoded_frames, episodes) in enumerate(encoded_sessions):
        policy = policy_factory()
        policy.reset_session()
        is_periodic = policy.name == "periodic"
        is_always_on = policy.name == "always_on"
        scheduler = WakeScheduler(
            queue_capacity=int(scheduler_cfg.get("queue_capacity", 3)),
            queue_capacity_bounds=tuple(scheduler_cfg.get("queue_capacity_bounds", [1, 4])),
            ttl_s=float(scheduler_cfg.get("ttl_s", 2.0)),
            cooldown_s=0.0 if is_always_on else float(scheduler_cfg.get("cooldown_s", 1.5)),
            theta_high=float(theta_high),
            theta_low=float(theta_low),
            coalesce_duplicates=not (is_periodic or is_always_on),
            disable_hysteresis=(is_periodic or is_always_on),
        )
        backend = VirtualStubBackend(seed=backend_seed + s_idx)

        in_flight: list[tuple[WakeEvent, int, bool]] = []  # (req_ev, finish_ts_ns, ok)
        req_events: list[WakeEvent] = []
        succeeded_req_seqs: set[int] = set()

        for seq, ts_ns, pn_vec, fhash in encoded_frames:
            if seq < 0:
                # Familiarization pre-roll on initial background (identical across all policies, zero scheduler billing)
                policy.step(pn_vec)
                policy.confirm_novel_exposure()
                continue

            # Complete any virtual-clock VLM responses ready by ts_ns
            still_running: list[tuple[WakeEvent, int, bool]] = []
            for req_ev, fin_ns, ok in in_flight:
                if ts_ns >= fin_ns:
                    accepted, _ = scheduler.complete_vlm_request(req_ev, now_ns=fin_ns, ok=ok)
                    if accepted:
                        succeeded_req_seqs.add(req_ev.frame_seq)
                else:
                    still_running.append((req_ev, fin_ns, ok))
            in_flight = still_running

            scheduler.poll_timeouts(ts_ns)

            # Start queued work if worker is free
            if not in_flight:
                popped = scheduler.pop_next_vlm_request(ts_ns)
                if popped is not None:
                    started_ev, _ = popped
                    resp = backend.process_request(started_ev)
                    in_flight.append((started_ev, resp.finish_ts_ns, resp.ok))

            score, _diag = policy.step(pn_vec)
            ev = scheduler.submit_novelty(
                session_id=spec.session_id,
                frame_seq=seq,
                ts_ns=ts_ns,
                novelty_score=score,
                policy=policy.name,
                frame_hash=fhash,
            )
            if ev is not None and ev.status == "requested":
                policy.confirm_novel_exposure()
                req_events.append(ev)
                if not in_flight:
                    popped = scheduler.pop_next_vlm_request(ts_ns)
                    if popped is not None:
                        started_ev, _ = popped
                        resp = backend.process_request(started_ev)
                        in_flight.append((started_ev, resp.finish_ts_ns, resp.ok))

        # Drain remaining in-flight responses up to session end + ttl
        end_ns = int(round(spec.duration_s * 1e9)) + int(round(float(scheduler_cfg.get("ttl_s", 2.0)) * 1e9))
        for req_ev, fin_ns, ok in in_flight:
            accepted, _ = scheduler.complete_vlm_request(req_ev, now_ns=min(end_ns, fin_ns), ok=ok)
            if accepted:
                succeeded_req_seqs.add(req_ev.frame_seq)
        scheduler.close_session(spec.session_id, now_ns=end_ns)

        # Score against evaluator oracle (NEVER touched by policy/scheduler)
        ttl_ns = int(round(float(scheduler_cfg.get("ttl_s", 2.0)) * 1e9))
        novel_eps = [ep for ep in episodes if ep.is_novel]
        non_novel_eps = [ep for ep in episodes if not ep.is_novel]

        by_fam_tot: dict[str, int] = Counter()
        by_fam_cov: dict[str, int] = Counter()
        by_fam_fp: dict[str, int] = Counter()

        novel_covered = 0
        novel_vlm_ok = 0
        matched_req_indices: set[int] = set()
        sample_tp = None
        sample_fn = None

        for ep in novel_eps:
            by_fam_tot[ep.family] += 1
            hit_ev = None
            for r_i, ev in enumerate(req_events):
                if r_i in matched_req_indices:
                    continue
                if ep.onset_ns <= ev.ts_ns <= ep.offset_ns + min(ttl_ns, 600_000_000):
                    hit_ev = ev
                    matched_req_indices.add(r_i)
                    break
            if hit_ev is not None:
                novel_covered += 1
                by_fam_cov[ep.family] += 1
                if hit_ev.frame_seq in succeeded_req_seqs:
                    novel_vlm_ok += 1
                if sample_tp is None:
                    sample_tp = {
                        "case_id": ep.truth_episode_id,
                        "session_id": spec.session_id,
                        "family": ep.family,
                        "frame_seq": hit_ev.frame_seq,
                        "novelty_score": round(float(hit_ev.novelty_score or 0.0), 4),
                    }
            else:
                if sample_fn is None:
                    sample_fn = {
                        "case_id": ep.truth_episode_id,
                        "session_id": spec.session_id,
                        "family": ep.family,
                        "start_seq": ep.start_seq,
                        "end_seq": ep.end_seq,
                    }

        # Count non-novel episodes & false wakes (requests outside matched novel windows, ignoring t<=2 pre-roll)
        for ep in non_novel_eps:
            by_fam_tot[ep.family] += 1

        false_wakes = 0
        sample_fp = None
        for r_i, ev in enumerate(req_events):
            if r_i in matched_req_indices:
                continue
            if ev.frame_seq <= 2:
                # Initial background settle frame does not count as an episode FP
                continue
            false_wakes += 1
            fam_label = "background"
            for ep in non_novel_eps:
                if ep.onset_ns <= ev.ts_ns <= ep.offset_ns + 400_000_000:
                    fam_label = ep.family
                    break
            by_fam_fp[fam_label] += 1
            if sample_fp is None:
                sample_fp = {
                    "case_id": f"{spec.session_id}:fp_seq{ev.frame_seq}",
                    "session_id": spec.session_id,
                    "family": fam_label,
                    "frame_seq": ev.frame_seq,
                    "novelty_score": round(float(ev.novelty_score or 0.0), 4),
                }

        counts = scheduler.snapshot_counts()
        results.append(
            SessionEvalResult(
                session_id=spec.session_id,
                split=spec.split,
                duration_s=spec.duration_s,
                novel_total=len(novel_eps),
                novel_covered=novel_covered,
                novel_vlm_in_time=novel_vlm_ok,
                non_novel_total=len(non_novel_eps),
                false_wakes=false_wakes,
                requests_issued=counts["requested"],
                calls_started=counts["started"],
                calls_succeeded=counts["succeeded"],
                calls_timeout=counts["timeout"],
                calls_dropped=counts["dropped"],
                calls_deduped=counts["deduped"],
                by_family_total=dict(by_fam_tot),
                by_family_covered=dict(by_fam_cov),
                by_family_fp=dict(by_fam_fp),
                sample_tp=sample_tp,
                sample_fp=sample_fp,
                sample_fn=sample_fn,
            )
        )
        if record_events:
            all_events.extend(scheduler.drain_events())

    return results, all_events


def _summarize_session_results(rows: Sequence[SessionEvalResult]) -> dict[str, Any]:
    novel_tot = sum(r.novel_total for r in rows)
    novel_cov = sum(r.novel_covered for r in rows)
    novel_vlm = sum(r.novel_vlm_in_time for r in rows)
    false_wakes = sum(r.false_wakes for r in rows)
    total_reqs = sum(r.requests_issued for r in rows)
    total_started = sum(r.calls_started for r in rows)
    total_ok = sum(r.calls_succeeded for r in rows)
    total_dur_min = sum(r.duration_s for r in rows) / 60.0

    cov = float(novel_cov / novel_tot) if novel_tot > 0 else 0.0
    vlm_cov = float(novel_vlm / novel_tot) if novel_tot > 0 else 0.0
    fw_per_sess = float(false_wakes / len(rows)) if rows else 0.0
    fw_per_min = float(false_wakes / total_dur_min) if total_dur_min > 0 else 0.0

    return {
        "n_sessions": len(rows),
        "novel_total": novel_tot,
        "novel_covered": novel_cov,
        "useful_coverage": round(cov, 6),
        "vlm_in_time_coverage": round(vlm_cov, 6),
        "false_wakes": false_wakes,
        "false_wakes_per_session": round(fw_per_sess, 4),
        "false_wakes_per_min": round(fw_per_min, 4),
        "requests_issued": total_reqs,
        "calls_started": total_started,
        "calls_succeeded": total_ok,
        "calls_timeout": sum(r.calls_timeout for r in rows),
        "calls_dropped": sum(r.calls_dropped for r in rows),
        "calls_deduped": sum(r.calls_deduped for r in rows),
    }


def _calibrate_policy_on_cal(
    policy_name: str,
    policy_factory: Any,
    cal_encoded: Sequence[tuple[SessionSpec, list[tuple[int, int, np.ndarray, str]], list[OracleEpisode]]],
    *,
    scheduler_cfg: dict[str, Any],
    backend_seed: int,
    candidate_thresholds: Sequence[tuple[float, float]],
    target_cov: float = 0.85,
) -> dict[str, Any]:
    """Matched calibration grid search strictly on `calibration` split."""
    trials: list[dict[str, Any]] = []
    for th_hi, th_lo in candidate_thresholds:
        rows, _ = evaluate_policy_on_sessions(
            policy_factory,
            cal_encoded,
            theta_high=th_hi,
            theta_low=th_lo,
            scheduler_cfg=scheduler_cfg,
            backend_seed=backend_seed,
        )
        summ = _summarize_session_results(rows)
        trials.append(
            {
                "theta_high": float(th_hi),
                "theta_low": float(th_lo),
                **summ,
            }
        )

    meeting = [t for t in trials if t["useful_coverage"] >= target_cov]
    if meeting:
        best = min(meeting, key=lambda t: (t["requests_issued"], t["false_wakes"], -t["useful_coverage"]))
    else:
        best = max(trials, key=lambda t: (t["useful_coverage"], -t["requests_issued"], -t["false_wakes"]))
    return {"policy": policy_name, "selected": best, "trials": trials}


# ---------------------------------------------------------------------------
# W03 Dual-Mode Benchmark (reflex_alone vs reflex_under_load)
# ---------------------------------------------------------------------------


def run_w03_reflex_under_load(
    reflex: ReflexRunner,
    *,
    rounds: int = 3,
    warmup_ops: int = 20,
    n_ops: int = 30,
    hz: int = 20,
    p95_ratio_max: float = 1.20,
    max_lost_alerts: int = 0,
    master_seed: int = 20261203,
    samples_out_path: Path | None = None,
) -> dict[str, Any]:
    """Measure identical-frame REFLEX_ALERT latency interleaved across balanced rounds (alone vs under load)."""
    eff_rounds = max(3, int(rounds))
    eff_warmup = max(20, int(warmup_ops))
    eff_ops = int(n_ops)

    loom_clip = make_fixture_clip("looming", t_steps=max(8, eff_ops // 3), master_seed=master_seed)
    rec_clip = make_fixture_clip("receding", t_steps=max(8, eff_ops // 3), master_seed=master_seed)
    dt_ns = int(round(1e9 / float(hz)))

    warmup_pairs: list[tuple[int, int, list[np.ndarray], str]] = []
    for i in range(eff_warmup):
        src = loom_clip if (i % 2 == 0) else rec_clip
        win = [src[(i + k) % len(src)] for k in range(4)]
        warmup_pairs.append((i, i * dt_ns, win, compute_frame_hash(win[-1])))

    eval_pairs: list[tuple[int, int, list[np.ndarray], str]] = []
    for i in range(eff_ops):
        src = loom_clip if (i % 2 == 0) else rec_clip
        win = [src[((eff_warmup + i) + k) % len(src)] for k in range(4)]
        eval_pairs.append((i, i * dt_ns, win, compute_frame_hash(win[-1])))

    def _run_block(mode: str, round_idx: int, pairs: Sequence[tuple[int, int, list[np.ndarray], str]], *, record: bool) -> tuple[list[dict[str, Any]], int, list[int], dict[str, int] | None]:
        stop_evt = threading.Event()
        worker: WallclockStubBackend | None = None
        load_thread: threading.Thread | None = None
        load_stats = {"requests": 0, "ok": 0, "timeouts": 0}
        under_load = mode == "reflex_under_load"

        if under_load:
            worker = WallclockStubBackend(work_ms=30.0, cpu_iters=8000, request_timeout_s=0.35, kill_grace_s=0.15)
            worker.start()

            def _hammer_vlm() -> None:
                idx = 0
                while not stop_evt.is_set():
                    idx += 1
                    res = worker.execute_request(f"w03_r{round_idx}_load_{idx}", work_ms=30.0, timeout_s=0.35)
                    load_stats["requests"] += 1
                    if res["ok"]:
                        load_stats["ok"] += 1
                    if res["timed_out"]:
                        load_stats["timeouts"] += 1

            load_thread = threading.Thread(target=_hammer_vlm, daemon=True)
            load_thread.start()
            time.sleep(0.05)

        block_samples: list[dict[str, Any]] = []
        block_alerts = 0
        block_decs: list[int] = []
        sched = WakeScheduler(queue_capacity=3, ttl_s=2.0, cooldown_s=1.5)

        try:
            for op_idx, (seq, ts_ns, win, fh) in enumerate(pairs):
                t0 = time.perf_counter_ns()
                steps = reflex.encode_window(win)
                t1 = time.perf_counter_ns()
                dec, spk = reflex.run_kernel(steps)
                t2 = time.perf_counter_ns()
                if dec == 1:
                    sched.emit_reflex_alert(
                        session_id=f"w03_{mode}_r{round_idx}",
                        frame_seq=seq,
                        ts_ns=ts_ns,
                        frame_hash=fh,
                        score=1.0,
                        policy="shared_reflex",
                    )
                t3 = time.perf_counter_ns()
                if record:
                    encode_ns = int(t1 - t0)
                    kernel_ns = int(t2 - t1)
                    scheduler_ns = int(t3 - t2)
                    e2e_ns = int(t3 - t0)
                    block_samples.append(
                        {
                            "mode": mode,
                            "round": round_idx,
                            "op_idx": op_idx,
                            "frame_seq": seq,
                            "ts_ns": ts_ns,
                            "decision": dec,
                            "output_spikes": spk,
                            "encode_ns": encode_ns,
                            "kernel_ns": kernel_ns,
                            "scheduler_ns": scheduler_ns,
                            "e2e_ns": e2e_ns,
                        }
                    )
                    block_alerts += dec
                    block_decs.append(dec)
        finally:
            if under_load:
                stop_evt.set()
                if load_thread is not None:
                    load_thread.join(timeout=2.0)
                if worker is not None:
                    worker.close()

        return block_samples, block_alerts, block_decs, (load_stats if under_load else None)

    # Explicit warm-up (>=20 ops) on both modes before timed rounds
    _run_block("reflex_alone", -1, warmup_pairs, record=False)
    _run_block("reflex_under_load", -1, warmup_pairs, record=False)

    all_samples: list[dict[str, Any]] = []
    mode_samples: dict[str, list[dict[str, Any]]] = {"reflex_alone": [], "reflex_under_load": []}
    alerts_by_mode: dict[str, list[int]] = {"reflex_alone": [], "reflex_under_load": []}
    decs_by_mode: dict[str, list[list[int]]] = {"reflex_alone": [], "reflex_under_load": []}
    load_stats_rounds: list[dict[str, int]] = []
    round_order_log: list[list[str]] = []

    # Balanced interleaved AB / BA rounds
    for r in range(eff_rounds):
        order = ["reflex_alone", "reflex_under_load"] if (r % 2 == 0) else ["reflex_under_load", "reflex_alone"]
        round_order_log.append(order)
        for mode in order:
            b_samples, b_alerts, b_decs, b_load = _run_block(mode, r, eval_pairs, record=True)
            all_samples.extend(b_samples)
            mode_samples[mode].extend(b_samples)
            alerts_by_mode[mode].append(b_alerts)
            decs_by_mode[mode].append(b_decs)
            if b_load is not None:
                load_stats_rounds.append(b_load)

    if samples_out_path is not None:
        write_jsonl(samples_out_path, all_samples)

    def _summarize_mode(mode: str) -> dict[str, Any]:
        samps = mode_samples[mode]
        enc_pct = latency_percentiles([s["encode_ns"] for s in samps])
        ker_pct = latency_percentiles([s["kernel_ns"] for s in samps])
        sch_pct = latency_percentiles([s["scheduler_ns"] for s in samps])
        e2e_pct = latency_percentiles([s["e2e_ns"] for s in samps])
        out: dict[str, Any] = {
            "rounds": eff_rounds,
            "warmup_ops": eff_warmup,
            "measured_ops_per_round": eff_ops,
            "total_measured_ops": len(samps),
            "alerts_per_round": alerts_by_mode[mode],
            "total_alerts": sum(alerts_by_mode[mode]),
            "latency": e2e_pct,
            "stage_latency": {
                "encode": enc_pct,
                "kernel": ker_pct,
                "scheduler": sch_pct,
                "e2e": e2e_pct,
            },
        }
        if mode == "reflex_under_load":
            out["vlm_load_stats"] = {
                "requests": sum(x["requests"] for x in load_stats_rounds),
                "ok": sum(x["ok"] for x in load_stats_rounds),
                "timeouts": sum(x["timeouts"] for x in load_stats_rounds),
            }
        return out

    alone_sum = _summarize_mode("reflex_alone")
    under_sum = _summarize_mode("reflex_under_load")

    lost_alerts = max(0, alone_sum["total_alerts"] - under_sum["total_alerts"])
    p95_alone = alone_sum["latency"]["p95_ms"] or 1e-6
    p95_under = under_sum["latency"]["p95_ms"] or 0.0
    p95_ratio = float(p95_under / max(p95_alone, 1e-6))
    passed = bool(lost_alerts <= max_lost_alerts and p95_ratio <= p95_ratio_max)

    identical_decisions = (
        len(decs_by_mode["reflex_alone"]) == len(decs_by_mode["reflex_under_load"])
        and decs_by_mode["reflex_alone"] == decs_by_mode["reflex_under_load"]
    )

    return {
        "interleaved_round_orders": round_order_log,
        "reflex_alone": alone_sum,
        "reflex_under_load": under_sum,
        "identical_decisions": identical_decisions,
        "lost_alerts": lost_alerts,
        "p95_alone_ms": alone_sum["latency"]["p95_ms"],
        "p95_under_load_ms": under_sum["latency"]["p95_ms"],
        "p95_ratio": round(p95_ratio, 4),
        "samples_path": str(samples_out_path) if samples_out_path is not None else None,
        "total_raw_samples": len(all_samples),
        "thresholds": {"max_lost_alerts": max_lost_alerts, "p95_ratio_max": p95_ratio_max},
        "passed": passed,
    }


# ---------------------------------------------------------------------------
# W04 Scheduler & Backend Fault-Injection Suite
# ---------------------------------------------------------------------------


def run_w04_fault_injection(master_seed: int = 20261203) -> dict[str, Any]:
    """Deterministic W04 verification of slow worker, crash, timeout, late response, dedup, queue saturation, teardown."""
    sched = WakeScheduler(queue_capacity=3, ttl_s=2.0, cooldown_s=1.5, theta_high=0.65, theta_low=0.35)
    # 1. Hysteresis + duplicate frame coalescing + cooldown + queue capacity=3
    ev1 = sched.submit_novelty(
        session_id="f1", frame_seq=0, ts_ns=0, novelty_score=0.9, policy="mb", frame_hash="h_a"
    )
    assert ev1 is not None and ev1.status == "requested"

    # Reset hysteresis via low score
    assert sched.submit_novelty(session_id="f1", frame_seq=1, ts_ns=200_000_000, novelty_score=0.1, policy="mb", frame_hash="bg") is None
    # Duplicate hash within session -> deduped (never billed)
    ev_dup = sched.submit_novelty(
        session_id="f1", frame_seq=2, ts_ns=400_000_000, novelty_score=0.9, policy="mb", frame_hash="h_a"
    )
    assert ev_dup is not None and ev_dup.status == "deduped"

    # New hash inside cooldown -> dropped
    assert sched.submit_novelty(session_id="f1", frame_seq=3, ts_ns=500_000_000, novelty_score=0.1, policy="mb", frame_hash="bg") is None
    ev_cd = sched.submit_novelty(
        session_id="f1", frame_seq=4, ts_ns=800_000_000, novelty_score=0.9, policy="mb", frame_hash="h_b"
    )
    assert ev_cd is not None and ev_cd.status == "dropped" and ev_cd.reason == "cooldown_active"

    # Fill remaining 2 queue slots across independent sessions (capacity = 3 total)
    ev2 = sched.submit_novelty(session_id="f2", frame_seq=0, ts_ns=900_000_000, novelty_score=0.9, policy="mb", frame_hash="h_2")
    ev3 = sched.submit_novelty(session_id="f3", frame_seq=0, ts_ns=1_000_000_000, novelty_score=0.9, policy="mb", frame_hash="h_3")
    ev4 = sched.submit_novelty(session_id="f4", frame_seq=0, ts_ns=1_100_000_000, novelty_score=0.9, policy="mb", frame_hash="h_4")
    assert ev2 is not None and ev2.status == "requested"
    assert ev3 is not None and ev3.status == "requested"
    assert ev4 is not None and ev4.status == "dropped" and ev4.reason == "queue_full"

    # 2. Pop one, test late expired response rejection + crash + TTL poll
    pop1 = sched.pop_next_vlm_request(1_200_000_000)
    assert pop1 is not None
    st1, _ = pop1
    accepted_late, ev_late = sched.complete_vlm_request(st1, now_ns=st1.deadline_ns + 100_000, ok=True)
    assert accepted_late is False and ev_late.status == "timeout"

    pop2 = sched.pop_next_vlm_request(1_300_000_000)
    assert pop2 is not None
    st2, _ = pop2
    accepted_crash, ev_crash = sched.complete_vlm_request(st2, now_ns=1_400_000_000, ok=False, error_reason="worker_crash")
    assert accepted_crash is False and ev_crash.status == "dropped"

    # 3. Clean session teardown leaves 0 active sessions and 0 queued items
    for sid in ("f1", "f2", "f3", "f4"):
        sched.close_session(sid, now_ns=5_000_000_000)

    # 4. Wallclock subprocess SIGTERM->SIGKILL timeout check
    with WallclockStubBackend(work_ms=10.0, request_timeout_s=0.15, kill_grace_s=0.1) as wb:
        res_ok = wb.execute_request("w04_ok", work_ms=5.0, timeout_s=1.0)
        res_to = wb.execute_request("w04_slow", work_ms=800.0, timeout_s=0.12)
        res_rec = wb.execute_request("w04_recover", work_ms=5.0, timeout_s=1.0)

    # 5. Virtual stream fault injection (drop/dup/reorder)
    dummy_stream = [(i, i * 100_000_000, np.full((16, 16), i, dtype=np.uint8)) for i in range(6)]
    faulted = VirtualStubBackend.inject_stream_faults(
        dummy_stream, seed=master_seed, drop_indices=[1], duplicate_indices=[2], swap_pairs=[(2, 3)]
    )

    counts = sched.snapshot_counts()
    passed = bool(
        counts["active_sessions"] == 0
        and counts["queue_depth"] == 0
        and res_ok["ok"] is True
        and res_to["timed_out"] is True
        and res_rec["ok"] is True
        and len(faulted) == 6
    )
    return {
        "passed": passed,
        "scheduler_counts": counts,
        "wallclock_timeout_and_recovery": {
            "normal_ok": res_ok["ok"],
            "slow_timed_out": res_to["timed_out"],
            "post_timeout_recovery_ok": res_rec["ok"],
        },
        "stream_fault_len": len(faulted),
    }


# ---------------------------------------------------------------------------
# Main Stage Entry Point: run_stage(ctx)
# ---------------------------------------------------------------------------


def _subgraph_cache_inputs(ctx: StageContext) -> tuple[Path, Path, str | None, str | None, str]:
    n_path = ctx.repo_root / "data" / "derived" / "neurons.parquet"
    e_path = ctx.repo_root / "data" / "derived" / "edges.parquet"
    n_sha = sha256_file(n_path) if n_path.is_file() else None
    e_sha = sha256_file(e_path) if e_path.is_file() else None
    extract_file = getattr(mosca.data.extract, "__file__", None)
    extract_sha = sha256_file(extract_file) if extract_file and Path(extract_file).is_file() else "unknown"
    return n_path, e_path, n_sha, e_sha, extract_sha


def _load_valid_subgraph_cache(
    cache_dir: Path,
    *,
    has_derived_tables: bool,
    n_sha: str | None,
    e_sha: str | None,
    extract_sha: str,
) -> GraphBundle | None:
    meta_path = cache_dir / "cache_meta.json"
    if not (
        (cache_dir / "manifest.json").is_file()
        and (cache_dir / "provenance.json").is_file()
        and meta_path.is_file()
    ):
        return None
    try:
        meta = read_json(meta_path)
        if (
            meta.get("neurons_sha256") != n_sha
            or meta.get("edges_sha256") != e_sha
            or meta.get("extract_sha256") != extract_sha
        ):
            return None
        bundle = GraphBundle.load(cache_dir)
        if bundle.nodes.num_rows <= 0 or bundle.edges.num_rows <= 0:
            return None
        if has_derived_tables and "raw_paths_to_output" not in bundle.provenance:
            return None
        return bundle
    except Exception:
        return None


def _write_subgraph_cache_meta(
    cache_dir: Path,
    *,
    n_sha: str | None,
    e_sha: str | None,
    extract_sha: str,
) -> None:
    if (cache_dir / "manifest.json").is_file() and (cache_dir / "provenance.json").is_file():
        write_json(
            cache_dir / "cache_meta.json",
            {
                "neurons_sha256": n_sha,
                "edges_sha256": e_sha,
                "extract_sha256": extract_sha,
                "cached_utc": utc_now_iso(),
            },
        )


def _load_or_extract_mb(ctx: StageContext) -> tuple[GraphBundle, dict[str, Any]]:
    cache_dir = ctx.repo_root / "data" / "derived" / "subgraphs" / "mb_wake"
    n_path, e_path, n_sha, e_sha, extract_sha = _subgraph_cache_inputs(ctx)
    has_derived = n_path.is_file() and e_path.is_file()
    cached = _load_valid_subgraph_cache(
        cache_dir,
        has_derived_tables=has_derived,
        n_sha=n_sha,
        e_sha=e_sha,
        extract_sha=extract_sha,
    )
    if cached is not None:
        return cached, {"source": "cached_derived_subgraph", "path": str(cache_dir)}

    bundle = extract_mb_subgraph(
        cache_namespace="mb_wake",
        repo_root=ctx.repo_root,
        seed=ctx.master_seed,
        allow_fixture_fallback=True,
    )
    _write_subgraph_cache_meta(
        cache_dir,
        n_sha=n_sha,
        e_sha=e_sha,
        extract_sha=extract_sha,
    )
    return bundle, {"source": "extracted_fresh", "path": str(cache_dir)}


def _load_or_extract_cx(ctx: StageContext) -> GraphBundle:
    cache_dir = ctx.repo_root / "data" / "derived" / "subgraphs" / "flywire_cx"
    n_path, e_path, n_sha, e_sha, extract_sha = _subgraph_cache_inputs(ctx)
    has_derived = n_path.is_file() and e_path.is_file()
    cached = _load_valid_subgraph_cache(
        cache_dir,
        has_derived_tables=has_derived,
        n_sha=n_sha,
        e_sha=e_sha,
        extract_sha=extract_sha,
    )
    if cached is not None:
        return cached

    bundle = extract_cx_subgraph(
        repo_root=ctx.repo_root,
        out_dir=cache_dir,
        allow_fixture_fallback=True,
        seed=ctx.master_seed,
    )
    _write_subgraph_cache_meta(
        cache_dir,
        n_sha=n_sha,
        e_sha=e_sha,
        extract_sha=extract_sha,
    )
    return bundle


def run_stage(ctx: StageContext) -> StageStatus:
    """Execute complete DROSOPHILA-WAKE stage (`02_wake/`) and return `StageStatus`."""
    started_utc = utc_now_iso()
    t_stage0 = time.perf_counter_ns()
    stage_dir = ctx.stage_dir
    stage_dir.mkdir(parents=True, exist_ok=True)

    wake_cfg = ctx.configs["wake"]
    thresh_cfg = ctx.configs["thresholds"]["wake"]
    bench_cfg = ctx.configs["base"]["benchmark"]
    stats_cfg = ctx.configs["thresholds"]["stats"]
    prof = ctx.profile_config

    # 1. Dependency reflex contract (`01_factory/shared_reflex.json` or fallback)
    reflex = load_reflex_dependency(ctx)
    write_json(stage_dir / "dependency_reflex.json", reflex.dependency_record)

    # 2. Extract / load independent MB subgraph (`mb_wake`) + CX subgraph
    mb_bundle, mb_load_meta = _load_or_extract_mb(ctx)
    mbon_pats = tuple(wake_cfg["subgraph"].get("mbon_target_patterns", ["MBON-a'3", "MBON09", "MBON17"]))
    mb_csr, mb_audit = build_mb_csr(mb_bundle, mbon_target_patterns=mbon_pats)

    n_rewire_seeds = int(prof.get("wake_rewire_seeds", 1))
    rewire_models: list[tuple[str, CSRGraph, dict[str, Any]]] = []
    rewire_checks_list: list[dict[str, Any]] = []
    for i in range(n_rewire_seeds):
        r_seed = derive_seed(ctx.master_seed, "wake_rewire", "control", f"seed_{i}", "mb_wake")
        r_csr, r_chk = rewire_mb_by_degree(mb_csr, seed=r_seed, control_name=f"rewired_seed_{i}")
        rewire_models.append((f"seed_{i}", r_csr, r_chk.to_dict()))
        rewire_checks_list.append(r_chk.to_dict())

    rand_csr = build_random_sparse_mb_csr(
        mb_csr, seed=derive_seed(ctx.master_seed, "wake_random_sparse", "control", "base", "mb_wake")
    )
    no_apl_csr, no_apl_chk = ablate_mb_apl(mb_csr)

    cx_bundle = _load_or_extract_cx(ctx)
    graph_manifest = {
        "mb_wake": {
            **mb_audit,
            "load_meta": mb_load_meta,
            "csr_nodes": mb_csr.n_nodes,
            "csr_edges": mb_csr.n_edges,
            "rewired_by_degree_checks": rewire_checks_list,
            "no_apl_checks": no_apl_chk.to_dict(),
        },
        "cx_compass": {
            "name": cx_bundle.name,
            "provenance": cx_bundle.provenance.get("provenance"),
            "n_nodes": cx_bundle.nodes.num_rows,
            "n_edges": cx_bundle.edges.num_rows,
            "metadata": cx_bundle.metadata,
        },
    }
    write_json(stage_dir / "graph_manifest.json", graph_manifest)

    # 3. Generate leak-free cal / holdout / stress session manifests and audit splits
    cal_n = int(prof.get("wake_sessions_cal", 3))
    ho_n = int(prof.get("wake_sessions_holdout", 6))
    st_n = int(prof.get("wake_sessions_stress", 3))
    dur_s = float(prof.get("wake_session_duration_s", 10.0))
    fps = 5

    session_specs = build_wake_session_manifests(
        master_seed=ctx.master_seed,
        cal_sessions=cal_n,
        holdout_sessions=ho_n,
        stress_sessions=st_n,
        duration_s=dur_s,
        fps=fps,
    )
    manifest_rows = [
        {
            "case_id": s.session_id,
            "session_id": s.session_id,
            "split": s.split,
            "family": s.primary_family,
            "template_id": s.template_id,
            "seed": str(s.seed),
            "asset_hash": s.asset_hash,
            "metadata": s.metadata,
        }
        for s in session_specs
    ]
    write_jsonl(stage_dir / "session_manifest.jsonl", manifest_rows)
    split_audit = audit_split_cases(manifest_rows)
    if not split_audit.passed:
        raise RuntimeError(f"WAKE session split audit failed: {split_audit.reasons}")

    # Pre-render 128-D visual features per session ONCE (streaming one session at a time -> low RSS)
    enc_cfg = wake_cfg["encoder"]
    all_proj_seeds = [int(x) for x in enc_cfg.get("projection_seeds", [101, 202, 303])]
    n_proj_seeds = min(len(all_proj_seeds), max(1, int(prof.get("wake_proj_seeds", 1))))
    proj_seeds = all_proj_seeds[:n_proj_seeds]

    n_pn = int(mb_audit["role_counts"].get("pn", 16))
    primary_proj_seed = proj_seeds[0]
    primary_encoder = WakeVisualEncoder(
        n_pn=n_pn,
        projection_seed=primary_proj_seed,
        grid_rows=int(enc_cfg.get("grid_rows", 4)),
        grid_cols=int(enc_cfg.get("grid_cols", 4)),
        hist_bins=int(enc_cfg.get("hist_bins", 4)),
        edge_bins=int(enc_cfg.get("edge_bins", 8)),
        feature_dim=int(enc_cfg.get("feature_dim", 128)),
    )

    session_feat_streams: list[tuple[SessionSpec, list[tuple[int, int, np.ndarray, str]], list[OracleEpisode]]] = []
    for spec in session_specs:
        raw_frames, episodes = stream_wake_session(spec)
        feat_frames = [
            (seq, ts_ns, primary_encoder.encode_feature_128(frame), fhash)
            for seq, ts_ns, frame, fhash in raw_frames
        ]
        session_feat_streams.append((spec, feat_frames, episodes))

    def _project_streams(
        encoder: WakeVisualEncoder, split_filter: str | None = None
    ) -> list[tuple[SessionSpec, list[tuple[int, int, np.ndarray, str]], list[OracleEpisode]]]:
        out = []
        for spec, f_list, eps in session_feat_streams:
            if split_filter is not None and spec.split != split_filter:
                continue
            pn_list = [
                (seq, ts_ns, encoder.project_feature_to_pn(f128), fhash)
                for seq, ts_ns, f128, fhash in f_list
            ]
            out.append((spec, pn_list, eps))
        return out

    cal_pn = _project_streams(primary_encoder, "calibration")
    ho_pn = _project_streams(primary_encoder, "holdout")
    st_pn = _project_streams(primary_encoder, "stress")

    nov_cfg = wake_cfg["novelty"]
    sched_cfg = wake_cfg["scheduler"]
    active_frac = float(nov_cfg.get("active_fraction", 0.08))
    gamma = float(nov_cfg.get("gamma", 0.50))
    rho = float(nov_cfg.get("rho", 0.01))
    h_min = float(nov_cfg.get("h_min", 0.10))
    fifo_size = int(nov_cfg.get("cosine_fifo_size", 32))
    prov_mb = str(mb_audit["provenance"])

    # 4. Calibrate thresholds strictly on `cal` ONLY and freeze (`frozen.json`) before touching holdout/stress
    mb_cal_grid = [(0.33, 0.22), (0.38, 0.24), (0.43, 0.26), (0.48, 0.28), (0.55, 0.32), (0.65, 0.35)]
    cos_cal_grid = [(0.05, 0.02), (0.10, 0.05), (0.15, 0.08), (0.20, 0.10), (0.28, 0.14), (0.38, 0.20)]

    cal_seed = derive_seed(ctx.master_seed, "wake_backend", "calibration", "base", "stub_virtual")
    cal_mb = _calibrate_policy_on_cal(
        "mb_flywire",
        lambda: MBNoveltyPolicy(
            mb_csr, name="mb_flywire", provenance=prov_mb, active_fraction=active_frac, gamma=gamma, rho=rho, h_min=h_min
        ),
        cal_pn,
        scheduler_cfg=sched_cfg,
        backend_seed=cal_seed,
        candidate_thresholds=mb_cal_grid,
    )
    cal_cos = _calibrate_policy_on_cal(
        "cosine_memory",
        lambda: CosineMemoryPolicy(fifo_size=fifo_size, name="cosine_memory"),
        cal_pn,
        scheduler_cfg=sched_cfg,
        backend_seed=cal_seed,
        candidate_thresholds=cos_cal_grid,
    )
    cal_rand = _calibrate_policy_on_cal(
        "random_sparse",
        lambda: MBNoveltyPolicy(
            rand_csr, name="random_sparse", provenance="synthetic_surrogate", active_fraction=active_frac, gamma=gamma, rho=rho, h_min=h_min
        ),
        cal_pn,
        scheduler_cfg=sched_cfg,
        backend_seed=cal_seed,
        candidate_thresholds=mb_cal_grid,
    )
    cal_rew0 = _calibrate_policy_on_cal(
        "rewired_by_degree",
        lambda: MBNoveltyPolicy(
            rewire_models[0][1], name="rewired_by_degree", provenance="synthetic_surrogate", active_fraction=active_frac, gamma=gamma, rho=rho, h_min=h_min
        ),
        cal_pn,
        scheduler_cfg=sched_cfg,
        backend_seed=cal_seed,
        candidate_thresholds=mb_cal_grid,
    )

    # Periodic cadence calibration matching comparable call range
    per_candidates = [4, 6, 8, 10, 12, 16]
    per_trials: list[dict[str, Any]] = []
    for p_frames in per_candidates:
        rows_p, _ = evaluate_policy_on_sessions(
            lambda pf=p_frames: PeriodicPolicy(period_frames=pf, name="periodic"),
            cal_pn,
            theta_high=0.5,
            theta_low=0.1,
            scheduler_cfg=sched_cfg,
            backend_seed=cal_seed,
        )
        per_trials.append({"period_frames": p_frames, **_summarize_session_results(rows_p)})
    per_meeting = [t for t in per_trials if t["useful_coverage"] >= 0.85]
    best_per = (
        min(per_meeting, key=lambda t: (t["requests_issued"], -t["useful_coverage"]))
        if per_meeting
        else max(per_trials, key=lambda t: (t["useful_coverage"], -t["requests_issued"]))
    )

    frozen_thresholds = {
        "mb_flywire": {
            "theta_high": cal_mb["selected"]["theta_high"],
            "theta_low": cal_mb["selected"]["theta_low"],
        },
        "cosine_memory": {
            "theta_high": cal_cos["selected"]["theta_high"],
            "theta_low": cal_cos["selected"]["theta_low"],
        },
        "random_sparse": {
            "theta_high": cal_rand["selected"]["theta_high"],
            "theta_low": cal_rand["selected"]["theta_low"],
        },
        "rewired_by_degree": {
            "theta_high": cal_rew0["selected"]["theta_high"],
            "theta_low": cal_rew0["selected"]["theta_low"],
        },
        "periodic": {"period_frames": best_per["period_frames"], "theta_high": 0.5, "theta_low": 0.1},
        "no_habituation": {
            "theta_high": cal_mb["selected"]["theta_high"],
            "theta_low": cal_mb["selected"]["theta_low"],
        },
        "no_apl": {
            "theta_high": cal_mb["selected"]["theta_high"],
            "theta_low": cal_mb["selected"]["theta_low"],
        },
        "always_on": {"theta_high": 0.5, "theta_low": 0.1},
    }

    frozen_manifest = FrozenManifest(
        schema_version="wake_frozen_v1",
        stage="wake",
        revision=1,
        created_utc=utc_now_iso(),
        master_seed=ctx.master_seed,
        config_hash=ctx.config_hash,
        dataset_lock_hash=ctx.dataset_lock_hash,
        subgraph_hash=str(mb_audit["bundle_hash"]),
        input_adapter_spec=primary_encoder.spec_dict(),
        output_rules={
            "queue_capacity": sched_cfg.get("queue_capacity", 3),
            "ttl_s": sched_cfg.get("ttl_s", 2.0),
            "cooldown_s": sched_cfg.get("cooldown_s", 1.5),
            "hysteresis_frozen_on_cal": True,
        },
        search_bounds={
            "mb_threshold_grid": mb_cal_grid,
            "cosine_threshold_grid": cos_cal_grid,
            "periodic_cadences": per_candidates,
        },
        controls=[
            "cosine_memory",
            "periodic",
            "random_sparse",
            "rewired_by_degree",
            "no_habituation",
            "no_apl",
            "always_on",
        ],
        selected_candidate={
            "policy": "mb_flywire",
            "active_fraction": active_frac,
            "gamma": gamma,
            "rho": rho,
            "h_min": h_min,
            **frozen_thresholds["mb_flywire"],
        },
        thresholds=frozen_thresholds,
        calibration_summary={
            "split_audit": split_audit.to_dict(),
            "mb_flywire": cal_mb["selected"],
            "cosine_memory": cal_cos["selected"],
            "random_sparse": cal_rand["selected"],
            "rewired_by_degree": cal_rew0["selected"],
            "periodic": best_per,
        },
    )
    write_json(stage_dir / "frozen.json", frozen_manifest.to_dict())

    # 5. Evaluate all policies on FROZEN holdout & stress
    ho_seed = derive_seed(ctx.master_seed, "wake_backend", "holdout", "base", "stub_virtual")
    st_seed = derive_seed(ctx.master_seed, "wake_backend", "stress", "base", "stub_virtual")

    policy_specs: list[tuple[str, Any, float, float]] = [
        (
            "mb_flywire",
            lambda: MBNoveltyPolicy(
                mb_csr, name="mb_flywire", provenance=prov_mb, active_fraction=active_frac, gamma=gamma, rho=rho, h_min=h_min
            ),
            frozen_thresholds["mb_flywire"]["theta_high"],
            frozen_thresholds["mb_flywire"]["theta_low"],
        ),
        (
            "cosine_memory",
            lambda: CosineMemoryPolicy(fifo_size=fifo_size, name="cosine_memory"),
            frozen_thresholds["cosine_memory"]["theta_high"],
            frozen_thresholds["cosine_memory"]["theta_low"],
        ),
        (
            "periodic",
            lambda: PeriodicPolicy(period_frames=int(frozen_thresholds["periodic"]["period_frames"]), name="periodic"),
            0.5,
            0.1,
        ),
        (
            "random_sparse",
            lambda: MBNoveltyPolicy(
                rand_csr, name="random_sparse", provenance="synthetic_surrogate", active_fraction=active_frac, gamma=gamma, rho=rho, h_min=h_min
            ),
            frozen_thresholds["random_sparse"]["theta_high"],
            frozen_thresholds["random_sparse"]["theta_low"],
        ),
        (
            "no_habituation",
            lambda: MBNoveltyPolicy(
                mb_csr, name="no_habituation", provenance=prov_mb, active_fraction=active_frac, gamma=0.0, rho=0.0, h_min=h_min, use_habituation=False
            ),
            frozen_thresholds["no_habituation"]["theta_high"],
            frozen_thresholds["no_habituation"]["theta_low"],
        ),
        (
            "no_apl",
            lambda: MBNoveltyPolicy(
                no_apl_csr, name="no_apl", provenance=prov_mb, active_fraction=active_frac, gamma=gamma, rho=rho, h_min=h_min, use_apl=False
            ),
            frozen_thresholds["no_apl"]["theta_high"],
            frozen_thresholds["no_apl"]["theta_low"],
        ),
        (
            "always_on",
            lambda: AlwaysOnPolicy(name="always_on"),
            0.5,
            0.1,
        ),
    ]

    holdout_results: dict[str, list[SessionEvalResult]] = {}
    stress_results: dict[str, list[SessionEvalResult]] = {}
    recorded_events: list[WakeEvent] = []

    for pname, pfac, th_hi, th_lo in policy_specs:
        ho_rows, ho_evs = evaluate_policy_on_sessions(
            pfac, ho_pn, theta_high=th_hi, theta_low=th_lo, scheduler_cfg=sched_cfg, backend_seed=ho_seed, record_events=(pname in {"mb_flywire", "cosine_memory"})
        )
        holdout_results[pname] = ho_rows
        recorded_events.extend(ho_evs)

        st_rows, _ = evaluate_policy_on_sessions(
            pfac, st_pn, theta_high=th_hi, theta_low=th_lo, scheduler_cfg=sched_cfg, backend_seed=st_seed, record_events=False
        )
        stress_results[pname] = st_rows

    # Rewired-by-degree across all rewiring seeds
    rewired_ho_by_seed: dict[str, list[SessionEvalResult]] = {}
    for rname, r_csr, _chk in rewire_models:
        r_rows, _ = evaluate_policy_on_sessions(
            lambda rc=r_csr, rn=rname: MBNoveltyPolicy(
                rc, name=f"rewired_{rn}", provenance="synthetic_surrogate", active_fraction=active_frac, gamma=gamma, rho=rho, h_min=h_min
            ),
            ho_pn,
            theta_high=frozen_thresholds["rewired_by_degree"]["theta_high"],
            theta_low=frozen_thresholds["rewired_by_degree"]["theta_low"],
            scheduler_cfg=sched_cfg,
            backend_seed=ho_seed,
        )
        rewired_ho_by_seed[rname] = r_rows

    # Projection seed sensitivity (for W02/encoder check across >=2 projection seeds in standard)
    proj_seed_summaries: dict[str, Any] = {}
    for pseed in proj_seeds:
        enc_s = WakeVisualEncoder(
            n_pn=n_pn,
            projection_seed=pseed,
            grid_rows=int(enc_cfg.get("grid_rows", 4)),
            grid_cols=int(enc_cfg.get("grid_cols", 4)),
            hist_bins=int(enc_cfg.get("hist_bins", 4)),
            edge_bins=int(enc_cfg.get("edge_bins", 8)),
            feature_dim=int(enc_cfg.get("feature_dim", 128)),
        )
        ho_pn_s = _project_streams(enc_s, "holdout")
        mb_s_rows, _ = evaluate_policy_on_sessions(
            lambda: MBNoveltyPolicy(
                mb_csr, name="mb_flywire", provenance=prov_mb, active_fraction=active_frac, gamma=gamma, rho=rho, h_min=h_min
            ),
            ho_pn_s,
            theta_high=frozen_thresholds["mb_flywire"]["theta_high"],
            theta_low=frozen_thresholds["mb_flywire"]["theta_low"],
            scheduler_cfg=sched_cfg,
            backend_seed=ho_seed,
        )
        cos_s_rows, _ = evaluate_policy_on_sessions(
            lambda: CosineMemoryPolicy(fifo_size=fifo_size, name="cosine_memory"),
            ho_pn_s,
            theta_high=frozen_thresholds["cosine_memory"]["theta_high"],
            theta_low=frozen_thresholds["cosine_memory"]["theta_low"],
            scheduler_cfg=sched_cfg,
            backend_seed=ho_seed,
        )
        proj_seed_summaries[str(pseed)] = {
            "mb_flywire": _summarize_session_results(mb_s_rows),
            "cosine_memory": _summarize_session_results(cos_s_rows),
        }

    # Bootstrap & statistical comparisons (W01 & W02)
    n_resamples = int(prof.get("bootstrap_resamples", 200))
    min_fam_n = int(prof.get("min_family_n", 3))
    alpha = float(stats_cfg.get("ci_alpha", 0.05))
    boot_seed = derive_seed(ctx.master_seed, "wake_stats", "holdout", "bootstrap", "w01_w02")

    mb_ho = holdout_results["mb_flywire"]
    cos_ho = holdout_results["cosine_memory"]
    group_ids = [r.session_id for r in mb_ho]

    mb_cov_vals = [float(r.novel_covered / max(1, r.novel_total)) for r in mb_ho]
    cos_cov_vals = [float(r.novel_covered / max(1, r.novel_total)) for r in cos_ho]
    cov_boot = paired_group_bootstrap_values(
        group_ids, mb_cov_vals, cos_cov_vals, n_resamples=n_resamples, seed=boot_seed, alpha=alpha
    )

    mb_call_vals = [float(r.requests_issued) for r in mb_ho]
    cos_call_vals = [float(r.requests_issued) for r in cos_ho]
    calls_boot = paired_group_bootstrap_values(
        group_ids, mb_call_vals, cos_call_vals, n_resamples=n_resamples, seed=boot_seed + 1, alpha=alpha
    )

    mb_ho_sum = _summarize_session_results(mb_ho)
    cos_ho_sum = _summarize_session_results(cos_ho)
    cos_reqs = cos_ho_sum["requests_issued"]
    call_reduction = float(1.0 - mb_ho_sum["requests_issued"] / cos_reqs) if cos_reqs > 0 else None

    # W02 rewiring contrast
    rewired_cov_by_seed = {
        s: [float(r.novel_covered / max(1, r.novel_total)) for r in rows]
        for s, rows in rewired_ho_by_seed.items()
    }
    rewired_cov_contrast = evaluate_rewired_contrast(
        group_ids, mb_cov_vals, rewired_cov_by_seed, n_resamples=n_resamples, seed=boot_seed + 2, alpha=alpha
    )
    rewired_call_by_seed = {
        s: [float(r.requests_issued) for r in rows]
        for s, rows in rewired_ho_by_seed.items()
    }
    rewired_call_contrast = evaluate_rewired_contrast(
        group_ids, mb_call_vals, rewired_call_by_seed, n_resamples=n_resamples, seed=boot_seed + 3, alpha=alpha
    )

    # Check family counts across holdout
    fam_counts_ho: dict[str, int] = Counter()
    for r in mb_ho:
        for fam, cnt in r.by_family_total.items():
            fam_counts_ho[fam] += cnt

    w01_cov_ok = mb_ho_sum["useful_coverage"] >= float(thresh_cfg.get("w01_coverage_min", 0.85))
    w01_red_ok = (call_reduction is not None) and (call_reduction >= float(thresh_cfg.get("w01_call_reduction_min", 0.20)))
    w01_loss_ok = (cov_boot["delta"] is not None) and (cov_boot["delta"] >= -float(thresh_cfg.get("w01_coverage_loss_max", 0.05)))
    w01_assess = assess_contrast_verdict(
        family_counts=dict(fam_counts_ho),
        required_families=WAKE_FAMILIES,
        min_family_n=min_fam_n,
        delta=cov_boot["delta"],
        ci_low=cov_boot["ci_low"],
        ci_high=cov_boot["ci_high"],
        merit_margin=-float(thresh_cfg.get("w01_coverage_loss_max", 0.05)),
        mode="non_inferiority",
        control_valid=True,
    )

    # 6. W03 Reflex under load (`stub_wallclock`)
    n_w03_ops = int(bench_cfg.get("min_ops_smoke", 30)) if ctx.profile == "smoke" else int(bench_cfg.get("min_ops_standard", 200))
    w03_res = run_w03_reflex_under_load(
        reflex,
        rounds=int(bench_cfg.get("rounds", 3)),
        warmup_ops=int(bench_cfg.get("warmup_ops", 20)),
        n_ops=n_w03_ops,
        hz=int(wake_cfg["backends"].get("wallclock_hz", 20)),
        p95_ratio_max=float(thresh_cfg.get("w03_p95_ratio_max", 1.20)),
        max_lost_alerts=int(thresh_cfg.get("w03_max_lost_alerts", 0)),
        master_seed=ctx.master_seed,
        samples_out_path=stage_dir / "w03_samples.jsonl",
    )

    # 7. W04 Fault injection
    w04_res = run_w04_fault_injection(master_seed=ctx.master_seed)

    # 8. W05 Local VLM (guarded; untested by default)
    local_vlm = LocalVLMBackend(
        enable_local_vlm=ctx.enable_local_vlm,
        model_repo=str(ctx.configs["base"]["data_sources"].get("smolvlm_repo", "mlx-community/SmolVLM2-500M-Video-Instruct-mlx")),
        model_commit=str(ctx.configs["base"]["data_sources"].get("smolvlm_commit", "fa57db46815177fbdfd65cc85a2b3416a8332268")),
        min_free_ram_mb=float(wake_cfg["backends"].get("local_vlm_min_free_ram_mb", 3500)),
        min_free_disk_gb=float(wake_cfg["backends"].get("local_vlm_min_free_disk_gb", 10.0)),
        max_tokens=int(wake_cfg["backends"].get("local_vlm_max_tokens", 64)),
        image_size=int(wake_cfg["backends"].get("local_vlm_image_size", 224)),
        smoke_images=int(wake_cfg["backends"].get("local_vlm_smoke_images", 3)),
    )
    w05_res = local_vlm.run_smoke_and_check(work_dir=stage_dir / "vlm_smoke")

    # 9. W06 Central Complex Orientation Benchmark
    cx_cfg = wake_cfg["cx_compass"]
    w06_res = run_compass_benchmark(
        cx_bundle=cx_bundle,
        n_trajectories=int(prof.get("wake_cx_trajectories", 6)),
        master_seed=ctx.master_seed,
        dt_s=float(cx_cfg.get("dt_s", 0.02)),
        duration_s=float(cx_cfg.get("traj_duration_s", 30.0)),
        n_wedges=int(cx_cfg.get("n_wedges", 8)),
        relocalize_thresh_deg=float(cx_cfg.get("relocalize_thresh_deg", 10.0)),
        mae_threshold_deg=float(thresh_cfg.get("w06_circular_mae_max_deg", 10.0)),
        reloc_threshold_s=float(thresh_cfg.get("w06_relocalization_max_s", 2.0)),
    )
    write_json(stage_dir / "compass_metrics.json", w06_res)

    # 10. Functional determinism replays (`wake_replays`)
    n_replays = int(prof.get("wake_replays", 2))
    replay_sigs: list[dict[str, Any]] = []
    for rep_i in range(n_replays):
        rep_rows, _ = evaluate_policy_on_sessions(
            lambda: MBNoveltyPolicy(
                mb_csr, name="mb_flywire", provenance=prov_mb, active_fraction=active_frac, gamma=gamma, rho=rho, h_min=h_min
            ),
            ho_pn,
            theta_high=frozen_thresholds["mb_flywire"]["theta_high"],
            theta_low=frozen_thresholds["mb_flywire"]["theta_low"],
            scheduler_cfg=sched_cfg,
            backend_seed=ho_seed,
        )
        rep_summ = _summarize_session_results(rep_rows)
        sig = hashlib.sha256(json.dumps(rep_summ, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        replay_sigs.append({"replay_idx": rep_i, "signature": sig, "summary": rep_summ})
    replays_identical = len({r["signature"] for r in replay_sigs}) == 1

    # 11. Persist events.jsonl, wake_metrics.csv, backend_latency.json
    write_jsonl(stage_dir / "events.jsonl", [e.to_dict() for e in recorded_events[:5000]])

    csv_fields = [
        "split",
        "policy",
        "provenance",
        "n_sessions",
        "novel_total",
        "novel_covered",
        "useful_coverage",
        "vlm_in_time_coverage",
        "false_wakes",
        "false_wakes_per_session",
        "false_wakes_per_min",
        "requests_issued",
        "calls_started",
        "calls_succeeded",
        "calls_timeout",
        "calls_dropped",
        "calls_deduped",
    ]
    csv_rows: list[dict[str, Any]] = []
    for split_lbl, res_map in (("holdout", holdout_results), ("stress", stress_results)):
        for pname, rows in res_map.items():
            prov_lbl = prov_mb if pname in {"mb_flywire", "no_habituation", "no_apl"} else "synthetic_surrogate"
            csv_rows.append({"split": split_lbl, "policy": pname, "provenance": prov_lbl, **_summarize_session_results(rows)})

    # Add median/mean summary row for rewired_by_degree on holdout
    if rewired_ho_by_seed:
        rew_summs = [_summarize_session_results(rows) for rows in rewired_ho_by_seed.values()]
        csv_rows.append(
            {
                "split": "holdout",
                "policy": "rewired_by_degree_median",
                "provenance": "synthetic_surrogate",
                "n_sessions": rew_summs[0]["n_sessions"],
                "novel_total": rew_summs[0]["novel_total"],
                "novel_covered": int(round(float(np.median([s["novel_covered"] for s in rew_summs])))),
                "useful_coverage": round(float(np.median([s["useful_coverage"] for s in rew_summs])), 6),
                "vlm_in_time_coverage": round(float(np.median([s["vlm_in_time_coverage"] for s in rew_summs])), 6),
                "false_wakes": int(round(float(np.median([s["false_wakes"] for s in rew_summs])))),
                "false_wakes_per_session": round(float(np.median([s["false_wakes_per_session"] for s in rew_summs])), 4),
                "false_wakes_per_min": round(float(np.median([s["false_wakes_per_min"] for s in rew_summs])), 4),
                "requests_issued": int(round(float(np.median([s["requests_issued"] for s in rew_summs])))),
                "calls_started": int(round(float(np.median([s["calls_started"] for s in rew_summs])))),
                "calls_succeeded": int(round(float(np.median([s["calls_succeeded"] for s in rew_summs])))),
                "calls_timeout": int(round(float(np.median([s["calls_timeout"] for s in rew_summs])))),
                "calls_dropped": int(round(float(np.median([s["calls_dropped"] for s in rew_summs])))),
                "calls_deduped": int(round(float(np.median([s["calls_deduped"] for s in rew_summs])))),
            }
        )
    write_csv_atomic(stage_dir / "wake_metrics.csv", csv_fields, csv_rows)

    backend_latency_payload = {
        "w03_reflex_under_load": w03_res,
        "w04_fault_injection": w04_res,
        "w05_local_vlm": w05_res,
        "projection_seed_sensitivity": proj_seed_summaries,
        "replays": {"n_replays": n_replays, "identical": replays_identical, "runs": replay_sigs},
        "rss_mib": round(get_rss_mib(), 2),
        "power_watts": "unmeasured",
    }
    write_json(stage_dir / "backend_latency.json", backend_latency_payload)

    # Persist projection_seed_sensitivity into graph_manifest.json as well
    graph_manifest["projection_seed_sensitivity"] = proj_seed_summaries
    write_json(stage_dir / "graph_manifest.json", graph_manifest)

    # Extract >=1 TP, FP, FN case examples from holdout mb_flywire
    tp_ex = next((r.sample_tp for r in mb_ho if r.sample_tp is not None), None)
    fp_ex = next((r.sample_fp for r in mb_ho if r.sample_fp is not None), None)
    fn_ex = next((r.sample_fn for r in mb_ho if r.sample_fn is not None), None)
    fp_denom = sum(r.non_novel_total for r in mb_ho)
    fn_denom = sum(r.novel_total for r in mb_ho)

    tp_str = json.dumps(tp_ex) if tp_ex is not None else f"0 observed (denominator={fn_denom})"
    fp_str = json.dumps(fp_ex) if fp_ex is not None else f"0 observed (denominator={fp_denom})"
    fn_str = json.dumps(fn_ex) if fn_ex is not None else f"0 observed (denominator={fn_denom})"

    # Determine overall stage execution_status & technical_verdict
    pending_reasons: list[str] = []
    if w05_res["status"] == "untested":
        pending_reasons.append("w05_local_vlm_untested_default_stub")
    elif w05_res["status"] == "blocked":
        pending_reasons.append(f"w05_local_vlm_blocked:{w05_res.get('reason')}")
    if reflex.fallback_used:
        pending_reasons.append(f"reflex_fallback:{reflex.fallback_reason}")
    if not w06_res["connectomic_claims_valid"]:
        pending_reasons.append("w06_cx_approximate_wedge_mapping")

    w01_passed = bool(w01_cov_ok and w01_red_ok and w01_loss_ok and w01_assess.verdict == "passes")
    if w01_assess.verdict == "inconclusive":
        overall_verdict = "inconclusive"
    elif w01_passed and w03_res["passed"] and w04_res["passed"]:
        overall_verdict = "passes"
    else:
        overall_verdict = "fails"

    exec_status = "partial" if (w05_res["status"] == "blocked" or reflex.fallback_used) else "complete"

    # 12. Write 02_wake/summary.md answering all 7 §7.3 questions + case examples
    rew_med_cov = rewired_cov_contrast.get("rewired_median_point")
    rew_delta = rewired_cov_contrast.get("delta")
    call_red_pct = f"{call_reduction * 100.0:.2f}%" if call_reduction is not None else "NA"

    proj_lines = "\n".join(
        f"   - `seed={pseed}`: `mb_cov={vals['mb_flywire']['useful_coverage']:.4f}` (`reqs={vals['mb_flywire']['requests_issued']}`), "
        f"`cos_cov={vals['cosine_memory']['useful_coverage']:.4f}` (`reqs={vals['cosine_memory']['requests_issued']}`)"
        for pseed, vals in sorted(proj_seed_summaries.items())
    )

    summary_md = f"""# 02_wake Summary (`DROSOPHILA-WAKE`)

- **Run ID:** `{ctx.run_id}` · **Profile:** `{ctx.profile}` · **Execution:** `{exec_status}` · **Verdict:** `{overall_verdict}`
- **MB Subgraph:** `{mb_audit['subgraph_name']}` (`{mb_audit['provenance']}`, hemisphere=`{mb_audit['primary_side']}`, nodes=`{mb_csr.n_nodes}`, edges=`{mb_csr.n_edges}`)
- **Reflex Dependency:** `{reflex.dependency_record.get('diagnostic')}` (`provenance={reflex.provenance}`, `fallback_used={reflex.fallback_used}`, `c99_verified={reflex.dependency_record.get('c99_verified')}`)

## §7.3 Required Report Answers

1. **What was implemented:**
   - Leak-free visual-to-PN encoder (`4x4` grayscale histogram, `2x2x8` Sobel orientation, `4x4` coarse mean/std -> `D=128` -> deterministic orthogonal projection to `{n_pn}` PNs; `projection_seeds={proj_seeds}`).
   - Mushroom Body novelty & habituation gate (`MBNoveltyPolicy`: `PN -> KC` expansion, `8%` APL sparse inhibition, per-session synaptic familiarity `h_j in [{h_min}, 1.0]`, `gamma={gamma}`, `rho={rho}` onto MBONs `{mb_audit['mbon_target_matched_types'][:5]}`).
   - Dual-lane `WakeScheduler` (`capacity={sched_cfg.get('queue_capacity', 3)}`, `ttl_s={sched_cfg.get('ttl_s', 2.0)}`, `cooldown_s={sched_cfg.get('cooldown_s', 1.5)}`, hysteresis `[{frozen_thresholds['mb_flywire']['theta_low']}, {frozen_thresholds['mb_flywire']['theta_high']}]`, frame-hash dedup, expired late-response rejection, and isolated `REFLEX_ALERT` fast lane).
   - Backends (`stub_virtual`, real-subprocess `stub_wallclock` with `SIGTERM->SIGKILL`, guarded `local_vlm` = `{w05_res['status']}`) and CX orientation benchmark (`W06`, `flywire_cx` vs `constructed_ring`).
2. **What was run:**
   - Sessions: `cal={cal_n}`, `holdout={ho_n}` (`{mb_ho_sum['novel_total']}` novel episodes across all 8 families), `stress={st_n}`. Split audit passed: `{split_audit.passed}`.
   - Controls: `cosine_memory` (FIFO `size={fifo_size}`), `periodic`, `random_sparse`, `rewired_by_degree` (`{n_rewire_seeds}` seeds), `no_habituation`, `no_apl`, `always_on`.
   - `W03` interleaved dual-mode (`{w03_res['reflex_alone']['rounds']}` balanced rounds, `{w03_res['reflex_alone']['measured_ops_per_round']}` ops/round after `{w03_res['reflex_alone']['warmup_ops']}` warm-up ops), `W04` fault injection, `W06` CX (`{w06_res['n_trajectories']}` trajectories), `{n_replays}` determinism replays (`identical={replays_identical}`).
3. **What happened (Key Metrics):**
   - `W01` (`mb_flywire` holdout): `useful_coverage={mb_ho_sum['useful_coverage']:.4f}`, `false_wakes_per_session={mb_ho_sum['false_wakes_per_session']:.3f}`, `requests={mb_ho_sum['requests_issued']}`.
   - `W01` vs `cosine_memory`: `cosine_coverage={cos_ho_sum['useful_coverage']:.4f}`, `cosine_requests={cos_reqs}`, `call_reduction={call_red_pct}`, `coverage_delta={cov_boot['delta']}` (95% CI `[{cov_boot['ci_low']}, {cov_boot['ci_high']}]`).
   - `W02` vs `rewired_by_degree`: `rewired_median_cov={rew_med_cov}`, `delta_cov={rew_delta}` (CI `[{rewired_cov_contrast.get('ci_low')}, {rewired_cov_contrast.get('ci_high')}]`), `delta_calls={rewired_call_contrast.get('delta')}`.
   - `W03` Reflex under load: `lost_alerts={w03_res['lost_alerts']}`, `p95_alone_ms={w03_res['p95_alone_ms']}`, `p95_under_load_ms={w03_res['p95_under_load_ms']}`, `p95_ratio={w03_res['p95_ratio']}`, `passed={w03_res['passed']}`.
   - `W04` Fault injection: `passed={w04_res['passed']}` (`counts={w04_res['scheduler_counts']}`).
   - `W05` Local VLM: `{w05_res['status']}` (`{w05_res.get('reason', 'ok')}`).
   - `W06` CX Compass: `constructed_ring MAE={w06_res['policies']['ring_attractor_constructed']['circular_mae_deg']}°`, `reloc={w06_res['policies']['ring_attractor_constructed']['relocalization_time_s']}s`, `connectomic_claims_valid={w06_res['connectomic_claims_valid']}`.
   - Projection Seed Sensitivity:
{proj_lines}
4. **Difference vs each baseline:** See `wake_metrics.csv` for holdout & stress comparisons across all 8 policies.
5. **Main failure modes:** `{pending_reasons if pending_reasons else ['none']}`.
6. **Real FlyWire edges usage:** MB subgraph `provenance={mb_audit['provenance']}` (`kc_cholinergic_edges_resolved={mb_audit['kc_cholinergic_edges_resolved']}`, `apl_inh_edges_resolved={mb_audit['apl_inh_edges_resolved']}`); CX wedge mapping is `{w06_res['wedge_mapping_note']}`.
7. **Evidence artifacts:** `graph_manifest.json`, `dependency_reflex.json`, `session_manifest.jsonl`, `frozen.json`, `events.jsonl`, `wake_metrics.csv`, `backend_latency.json`, `w03_samples.jsonl`, `compass_metrics.json`.

## Case Examples (Holdout `mb_flywire`)
- **Success (TP):** `{tp_str}`
- **False Positive (FP):** `{fp_str}`
- **False Negative (FN):** `{fn_str}`
"""
    (stage_dir / "summary.md").write_text(summary_md, encoding="utf-8")

    duration_s = round((time.perf_counter_ns() - t_stage0) / 1e9, 4)
    return StageStatus(
        stage="wake",
        run_id=ctx.run_id,
        execution_status=exec_status,
        technical_verdict=overall_verdict,
        started_utc=started_utc,
        finished_utc=utc_now_iso(),
        duration_s=duration_s,
        inputs={
            "profile": ctx.profile,
            "mb_provenance": mb_audit["provenance"],
            "reflex_fallback_used": reflex.fallback_used,
            "reflex_provenance": reflex.provenance,
            "enable_local_vlm": ctx.enable_local_vlm,
        },
        input_hashes={"dataset_lock_hash": ctx.dataset_lock_hash, **ctx.upstream_hashes},
        code_git_sha=ctx.code_sha,
        config_hash=ctx.config_hash,
        seeds={"master_seed": ctx.master_seed, "projection_seeds": proj_seeds},
        metrics_summary={
            "w01_useful_coverage": mb_ho_sum["useful_coverage"],
            "w01_cosine_coverage": cos_ho_sum["useful_coverage"],
            "w01_call_reduction_vs_cosine": call_reduction,
            "w01_passed": w01_passed,
            "w02_rewired_delta_cov": rewired_cov_contrast.get("delta"),
            "w03_lost_alerts": w03_res["lost_alerts"],
            "w03_p95_ratio": w03_res["p95_ratio"],
            "w03_passed": w03_res["passed"],
            "w04_passed": w04_res["passed"],
            "w05_status": w05_res["status"],
            "w06_mae_deg": w06_res["policies"]["ring_attractor_constructed"]["circular_mae_deg"],
            "w06_reloc_s": w06_res["policies"]["ring_attractor_constructed"]["relocalization_time_s"],
            "projection_seed_sensitivity": proj_seed_summaries,
            "replays_identical": replays_identical,
        },
        pending_reasons=pending_reasons,
        error_log_path=None,
    )
