"""Unit tests for WAKE leak-free visual-to-PN encoder."""

from __future__ import annotations

import numpy as np
import pytest

from mosca.wake.encoders import (
    WakeVisualEncoder,
    build_pn_projection_matrix,
    compute_frame_hash,
    encode_frame_features,
)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _make_asymmetric_scene(H: int = 96, W: int = 96) -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    bg = 180.0 + 10.0 * np.sin(xx * 0.15) * np.cos(yy * 0.15)
    # Asymmetric corner triangle/wedge object
    in_obj = (xx >= 16) & (xx <= 48) & (yy >= 14) & (yy <= 50) & ((xx - 16) <= (yy - 14))
    tex = 70.0 + 50.0 * np.sin(xx * 0.45 + yy * 0.25)
    img = np.where(in_obj, tex, bg)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_encoder_dimension_determinism_and_no_color_label_leakage() -> None:
    gray = _make_asymmetric_scene()
    f1 = encode_frame_features(gray)
    f2 = encode_frame_features(gray.copy())
    assert f1.shape == (128,)
    assert f1.dtype == np.float32
    assert np.all(np.isfinite(f1))
    assert np.allclose(f1, f2)
    assert abs(float(np.linalg.norm(f1)) - 1.0) < 1e-5

    # RGB frames with identical luminance but different label-encoding color hues must match
    rgb_red_tint = np.zeros((96, 96, 3), dtype=np.float32)
    rgb_red_tint[..., 0] = gray * 0.99
    rgb_red_tint[..., 1] = gray * 0.99
    rgb_red_tint[..., 2] = gray * 0.99
    # Different color channels yielding identical luminance: 0.299*R + 0.587*G + 0.114*B == gray
    rgb_alt = np.zeros((96, 96, 3), dtype=np.float32)
    # Use small balanced perturbation orthogonal to luminance weights [0.299, 0.587, 0.114]
    # delta = [+0.114, 0, -0.299] -> 0.299*0.114 - 0.114*0.299 == 0
    rgb_alt[..., 0] = np.clip(gray + 11.4, 0, 255)
    rgb_alt[..., 1] = gray
    rgb_alt[..., 2] = np.clip(gray - 29.9, 0, 255)
    f_rgb1 = encode_frame_features(rgb_red_tint.astype(np.uint8))
    f_rgb2 = encode_frame_features(rgb_alt.astype(np.uint8))
    assert _cosine(f_rgb1, f_rgb2) > 0.99


def test_encoder_brightness_invariance_and_rotation_clutter_sensitivity() -> None:
    base = _make_asymmetric_scene()
    bright_noclip = np.clip(base.astype(np.float32) * 1.18 + 10.0, 0, 255).astype(np.uint8)
    bright_clip = np.clip(base.astype(np.float32) * 1.35 + 18.0, 0, 255).astype(np.uint8)
    dark = np.clip(base.astype(np.float32) * 0.55 + 5.0, 0, 255).astype(np.uint8)

    f_base = encode_frame_features(base)
    f_bright_nc = encode_frame_features(bright_noclip)
    f_bright_c = encode_frame_features(bright_clip)
    f_dark = encode_frame_features(dark)

    # Global affine brightness scaling must preserve feature direction strongly
    assert _cosine(f_base, f_bright_nc) >= 0.98
    assert _cosine(f_base, f_bright_c) >= 0.95
    assert _cosine(f_base, f_dark) >= 0.97

    # 90-degree rotation must produce a distinctly different feature vector
    rot90 = np.rot90(base, k=1)
    f_rot = encode_frame_features(rot90)
    assert _cosine(f_base, f_rot) < 0.85

    # Adding localized clutter in another quadrant must measurably change the feature vector
    clutter = base.copy()
    clutter[60:88, 60:88] = 35
    f_clutter = encode_frame_features(clutter)
    assert _cosine(f_base, f_clutter) < 0.92


def test_projection_seed_stability_and_policy_input_identity() -> None:
    scene = _make_asymmetric_scene()
    p101_a = build_pn_projection_matrix(128, 64, seed=101)
    p101_b = build_pn_projection_matrix(128, 64, seed=101)
    p202 = build_pn_projection_matrix(128, 64, seed=202)
    assert p101_a.shape == (128, 64)
    assert np.array_equal(p101_a, p101_b)
    assert not np.allclose(p101_a, p202)

    enc = WakeVisualEncoder(n_pn=344, projection_seed=101)
    pn_a = enc.encode_pn(scene)
    pn_b = enc.encode_pn(scene)
    assert pn_a.shape == (344,)
    assert np.all(pn_a >= 0.0)
    assert np.array_equal(pn_a, pn_b)
    assert compute_frame_hash(scene) == compute_frame_hash(scene.copy())

    # NaN/Inf sanitization
    bad = scene.astype(np.float32)
    bad[0:5, 0:5] = np.nan
    bad[10:12, 10:12] = np.inf
    pn_bad = enc.encode_pn(bad)
    assert np.all(np.isfinite(pn_bad))
