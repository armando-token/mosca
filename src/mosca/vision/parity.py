"""Adapter sanity, invariance, scalar-shortcut, and leakage checks."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from mosca.seeds import rng_from_seed
from mosca.vision.feature import (
    CHANNEL_NAMES,
    FlowQuantileNormalizer,
    apply_spatial_projection,
    build_spatial_input_projection,
    compute_radial_divergence_series,
    extract_flow_from_frames,
    permute_spatial_cells,
    pool_flow_field,
    spatial_shuffle_projection,
)
from mosca.vision.render import generate_analytical_flow


def _textured_test_pattern(height: int = 96, width: int = 96, seed: int = 42) -> np.ndarray:
    rng = rng_from_seed(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    base = (
        128.0
        + 45.0 * np.sin(xx * 0.22) * np.cos(yy * 0.20)
        + 25.0 * np.sin((xx + yy) * 0.35)
        + rng.normal(0.0, 4.0, size=(height, width)).astype(np.float32)
    )
    return np.clip(base, 0, 255).astype(np.uint8)


def check_known_shift_direction() -> dict[str, Any]:
    """Verify (+x, -x, +y, -y) shifts activate their matching cardinal channels."""
    base = _textured_test_pattern(96, 96, seed=101)
    shifts = [
        (0, "+x", (0, 2)),
        (1, "-x", (0, -2)),
        (2, "+y", (2, 0)),
        (3, "-y", (-2, 0)),
    ]
    details: dict[str, Any] = {}
    all_ok = True
    for ch_idx, ch_name, (sy, sx) in shifts:
        f0 = base
        f1 = np.roll(base, shift=(sy, sx), axis=(0, 1))
        feat = extract_flow_from_frames([f0, f1])  # (2, 8, 8, 4)
        # Inspect central 4x4 interior to avoid wrap-around border effects
        interior_means = feat[1, 2:6, 2:6, :].mean(axis=(0, 1))
        dom_ch = int(np.argmax(interior_means))
        opp_ch = ch_idx ^ 1
        ok = bool(dom_ch == ch_idx and interior_means[ch_idx] > 2.0 * interior_means[opp_ch] + 1e-4)
        all_ok = all_ok and ok
        details[ch_name] = {
            "passed": ok,
            "dominant_channel": CHANNEL_NAMES[dom_ch],
            "channel_means": [round(float(x), 5) for x in interior_means],
        }
    return {"passed": all_ok, "directions": details}


def check_identical_frames_zero_flow() -> dict[str, Any]:
    """Verify identical frames produce exact zero flow across all cells and channels."""
    base = _textured_test_pattern(96, 96, seed=202)
    feat = extract_flow_from_frames([base, base.copy(), base.copy()])
    max_abs = float(np.max(np.abs(feat)))
    return {"passed": max_abs == 0.0, "max_abs_flow": max_abs}


def check_exposure_invariance() -> dict[str, Any]:
    """Verify brightness/exposure scaling preserves directional flow profile."""
    base = _textured_test_pattern(96, 96, seed=303).astype(np.float32)
    frames_ref = [
        np.clip(np.roll(base, shift=(0, 2 * t), axis=(0, 1)), 0, 255).astype(np.uint8)
        for t in range(6)
    ]
    frames_dark = [np.clip(0.55 * f.astype(np.float32) + 8.0, 0, 255).astype(np.uint8) for f in frames_ref]
    frames_bright = [np.clip(1.35 * f.astype(np.float32) + 15.0, 0, 255).astype(np.uint8) for f in frames_ref]

    feat_ref = extract_flow_from_frames(frames_ref).reshape(-1)
    feat_dark = extract_flow_from_frames(frames_dark).reshape(-1)
    feat_bright = extract_flow_from_frames(frames_bright).reshape(-1)

    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na < 1e-9 or nb < 1e-9:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    cos_dark = _cos(feat_ref, feat_dark)
    cos_bright = _cos(feat_ref, feat_bright)
    passed = bool(cos_dark >= 0.90 and cos_bright >= 0.90)
    return {"passed": passed, "cosine_dark": cos_dark, "cosine_bright": cos_bright}


def check_dropped_repeated_frames() -> dict[str, Any]:
    """Verify repeated/dropped frame yields zero flow at repeat step and recovers afterwards."""
    base = _textured_test_pattern(96, 96, seed=404)
    f0 = base
    f1 = np.roll(base, shift=(0, 2), axis=(0, 1))
    f2 = f1.copy()  # repeated frame
    f3 = np.roll(f1, shift=(0, 2), axis=(0, 1))
    feat = extract_flow_from_frames([f0, f1, f2, f3])
    repeat_max = float(np.max(np.abs(feat[2])))
    recover_pos_x = float(np.mean(feat[3, 2:6, 2:6, 0]))
    passed = bool(np.all(np.isfinite(feat)) and repeat_max == 0.0 and recover_pos_x > 0.1)
    return {"passed": passed, "repeat_max": repeat_max, "recover_pos_x": recover_pos_x}


def check_nan_inf_sanitization() -> dict[str, Any]:
    """Verify NaN/Inf values in analytical flow and frames are sanitized without leakage."""
    flow = np.ones((4, 32, 32, 2), dtype=np.float32)
    flow[1, 4:8, 4:8, 0] = np.nan
    flow[2, 10:12, 10:12, 1] = np.inf
    flow[3, 0:4, 0:4, 0] = -np.inf
    pooled = pool_flow_field(flow)
    normer = FlowQuantileNormalizer().fit([pooled])
    normed = normer.transform(pooled)

    bad_frame = _textured_test_pattern(96, 96, seed=505).astype(np.float32)
    bad_frame[10:15, 10:15] = np.nan
    bad_frame[20:24, 20:24] = np.inf
    frame_feat = extract_flow_from_frames([bad_frame, np.roll(bad_frame, shift=(0, 2), axis=(0, 1))])

    passed = bool(
        np.all(np.isfinite(pooled))
        and np.all(np.isfinite(normed))
        and np.all(np.isfinite(frame_feat))
        and np.all(pooled >= 0.0)
        and np.all(frame_feat >= 0.0)
    )
    return {"passed": passed}


def check_scalar_shortcut(n_per_class: int = 12, master_seed: int = 20261203) -> dict[str, Any]:
    """Verify scalar flow magnitude (`sum`/`max`) cannot solve speed-matched looming vs translation."""
    y_true: list[int] = []
    sum_scores: list[float] = []
    max_scores: list[float] = []
    div_scores: list[float] = []

    for i in range(n_per_class):
        for fam, label in (("speed_matched_looming", 1), ("speed_matched_translation", 0)):
            seed = master_seed + i * 17 + label
            flow = generate_analytical_flow({"family": fam, "seed": seed, "t_steps": 16, "height": 32, "width": 32})
            mag = np.linalg.norm(flow, axis=-1)
            sum_scores.append(float(np.sum(mag)))
            max_scores.append(float(np.max(mag)))
            pooled = pool_flow_field(flow)
            div_scores.append(float(np.mean(compute_radial_divergence_series(pooled))))
            y_true.append(label)

    auroc_sum = float(roc_auc_score(y_true, sum_scores))
    auroc_max = float(roc_auc_score(y_true, max_scores))
    auroc_div = float(roc_auc_score(y_true, div_scores))
    passed = bool(auroc_sum <= 0.65 and auroc_max <= 0.65 and auroc_div >= 0.95)
    return {
        "passed": passed,
        "auroc_scalar_sum": auroc_sum,
        "auroc_scalar_max": auroc_max,
        "auroc_radial_divergence": auroc_div,
    }


def check_spatial_shuffle_sensitivity() -> dict[str, Any]:
    """Verify spatial_shuffle changes both projection outputs and radial divergence selectivity."""
    flow = generate_analytical_flow({"family": "looming", "seed": 777, "t_steps": 12, "height": 32, "width": 32})
    pooled = pool_flow_field(flow)
    shuffled = permute_spatial_cells(pooled, seed=99)

    div_orig = float(np.mean(compute_radial_divergence_series(pooled)))
    div_shuf = float(np.mean(compute_radial_divergence_series(shuffled)))

    proj_core = build_spatial_input_projection(128, seed=11)
    proj_core_shuf = spatial_shuffle_projection(proj_core, seed=99)
    out_orig = apply_spatial_projection(pooled, proj_core)
    out_shuf = apply_spatial_projection(pooled, proj_core_shuf)
    core_diff = float(np.max(np.abs(out_orig - out_shuf)))

    coords = np.stack(
        [np.zeros(256), np.repeat(np.arange(8), 32), np.tile(np.repeat(np.arange(8), 4), 8)],
        axis=1,
    ).astype(np.float32)
    proj_retino = build_spatial_input_projection(256, node_coords=coords, seed=11)
    proj_retino_shuf = spatial_shuffle_projection(proj_retino, seed=99)
    retino_diff = float(np.max(np.abs(apply_spatial_projection(pooled, proj_retino) - apply_spatial_projection(pooled, proj_retino_shuf))))

    passed = bool(div_orig > div_shuf + 1e-2 and core_diff > 1e-3 and retino_diff > 1e-3)
    return {
        "passed": passed,
        "div_orig": div_orig,
        "div_shuffled": div_shuf,
        "core_proj_max_diff": core_diff,
        "retino_proj_max_diff": retino_diff,
    }


def check_blind_label_adaptation() -> dict[str, Any]:
    """Verify FlowQuantileNormalizer adaptation is strictly label-blind."""
    feats = [
        pool_flow_field(generate_analytical_flow({"family": "looming", "seed": 10 + i, "t_steps": 10}))
        for i in range(4)
    ]
    norm_a = FlowQuantileNormalizer().fit(feats)
    norm_b = FlowQuantileNormalizer().fit(list(reversed(feats)))
    max_diff = float(np.max(np.abs(np.asarray(norm_a.scales) - np.asarray(norm_b.scales))))
    passed = bool(norm_a.fitted and max_diff < 1e-6)
    return {"passed": passed, "scale_diff_on_reordered_cal": max_diff}


def run_vision_sanity_suite() -> dict[str, Any]:
    """Run full vision adapter sanity & leakage suite."""
    checks = {
        "known_shift_direction": check_known_shift_direction(),
        "identical_frames_zero_flow": check_identical_frames_zero_flow(),
        "exposure_invariance": check_exposure_invariance(),
        "dropped_repeated_frames": check_dropped_repeated_frames(),
        "nan_inf_sanitization": check_nan_inf_sanitization(),
        "scalar_shortcut": check_scalar_shortcut(),
        "spatial_shuffle_sensitivity": check_spatial_shuffle_sensitivity(),
        "blind_label_adaptation": check_blind_label_adaptation(),
    }
    passed = all(bool(c.get("passed", False)) for c in checks.values())
    return {"passed": passed, "checks": checks}
