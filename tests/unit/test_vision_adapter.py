"""Unit tests for shared vision generators, 8x8x4 adapter, baselines, and sanity/leakage checks."""

from __future__ import annotations

import numpy as np
import pytest

from mosca.seeds import audit_split_cases
from mosca.vision.feature import (
    DivergenceThresholdBaseline,
    FlowQuantileNormalizer,
    LogRegFlowBaseline,
    apply_spatial_projection,
    build_spatial_input_projection,
    extract_flow_from_frames,
    permute_spatial_cells,
    pool_flow_field,
)
from mosca.vision.fixtures import (
    build_visual_fixture_arrays,
    make_fixture_clip,
    make_fixture_flow_field,
)
from mosca.vision.parity import run_vision_sanity_suite
from mosca.vision.render import (
    LEVEL_A_FAMILIES,
    LEVEL_B_FAMILIES,
    build_level_a_manifest,
    build_level_b_manifest,
    generate_analytical_flow,
    iter_clip_frames,
    render_clip_frames,
)


def test_vision_sanity_suite_all_pass() -> None:
    report = run_vision_sanity_suite()
    assert report["passed"] is True, f"Sanity suite failed: {report}"
    for name, check in report["checks"].items():
        assert check["passed"] is True, f"Check {name} failed: {check}"


def test_level_a_all_families_deterministic_and_finite() -> None:
    for fam in LEVEL_A_FAMILIES:
        f1 = make_fixture_flow_field(fam, t_steps=12, height=32, width=32)
        f2 = make_fixture_flow_field(fam, t_steps=12, height=32, width=32)
        assert f1.shape == (12, 32, 32, 2)
        assert f1.dtype == np.float32
        assert np.all(np.isfinite(f1))
        assert np.array_equal(f1, f2)
        pooled = pool_flow_field(f1)
        assert pooled.shape == (12, 8, 8, 4)
        assert np.all(pooled >= 0.0)


def test_level_b_streaming_and_determinism() -> None:
    for fam in LEVEL_B_FAMILIES:
        spec = {"family": fam, "seed": "123456789", "t_steps": 12, "height": 96, "width": 96}
        streamed = list(iter_clip_frames(spec))
        assert len(streamed) == 12
        for frame in streamed:
            assert frame.shape == (96, 96)
            assert frame.dtype == np.uint8
        full = render_clip_frames(spec)
        assert np.array_equal(np.stack(streamed, axis=0), full)
        # Re-streaming yields identical bytes
        full2 = make_fixture_clip(fam, t_steps=12, height=96, width=96)
        full3 = make_fixture_clip(fam, t_steps=12, height=96, width=96)
        assert np.array_equal(full2, full3)


def test_stimulus_mutation_changes_adapter_and_fixture_output() -> None:
    """SPEC §7.0: Mutating the visual stimulus must measurably change adapter & model outputs."""
    clip_loom = make_fixture_clip("looming", t_steps=16)
    clip_recede = make_fixture_clip("receding", t_steps=16)
    clip_mutated = clip_loom.copy()
    clip_mutated[4:, 20:76, 20:76] = 128  # Blank central looming disc

    feat_loom = extract_flow_from_frames(clip_loom)
    feat_recede = extract_flow_from_frames(clip_recede)
    feat_mutated = extract_flow_from_frames(clip_mutated)

    assert not np.allclose(feat_loom, feat_recede)
    assert not np.allclose(feat_loom, feat_mutated)

    vg = build_visual_fixture_arrays()
    proj = build_spatial_input_projection(len(vg.input_nodes))
    normer = FlowQuantileNormalizer().fit([feat_loom, feat_recede])
    p_loom = apply_spatial_projection(normer.transform(feat_loom), proj)
    p_mut = apply_spatial_projection(normer.transform(feat_mutated), proj)
    assert float(np.max(np.abs(p_loom - p_mut))) > 0.1


def test_manifests_zero_cross_split_leakage() -> None:
    cases_a, labels_a = build_level_a_manifest(dev_n=12, cal_n=20, holdout_n=20, stress_n=10)
    assert len(cases_a) == len(labels_a) == 62
    audit_a = audit_split_cases([c.to_dict() for c in cases_a])
    assert audit_a.passed is True, f"Level A leak: {audit_a.reasons}"

    cases_b, labels_b = build_level_b_manifest(cal_n=16, holdout_n=24, stress_n=16, t_steps=16)
    assert len(cases_b) == len(labels_b) == 56
    audit_b = audit_split_cases([c.to_dict() for c in cases_b])
    assert audit_b.passed is True, f"Level B leak: {audit_b.reasons}"

    # Standard sizing yields >= 6 distinct template groups per family per split
    std_a, _ = build_level_a_manifest(dev_n=60, cal_n=60, holdout_n=60, t_steps=10)
    std_audit = audit_split_cases([c.to_dict() for c in std_a])
    assert std_audit.passed is True
    for fam_stats in std_audit.balance_by_split_family["holdout"].values():
        assert fam_stats["templates"] >= 6


def test_baselines_and_spatial_projection_non_global() -> None:
    cases_a, labels_a = build_level_a_manifest(dev_n=0, cal_n=20, holdout_n=20, t_steps=16)
    lmap = {lb.case_id: int(lb.label_class) for lb in labels_a}
    cal_x = [pool_flow_field(generate_analytical_flow(c)) for c in cases_a if c.split == "calibration"]
    cal_y = [lmap[c.case_id] for c in cases_a if c.split == "calibration"]
    ho_x = [pool_flow_field(generate_analytical_flow(c)) for c in cases_a if c.split == "holdout"]
    ho_y = [lmap[c.case_id] for c in cases_a if c.split == "holdout"]

    div = DivergenceThresholdBaseline().fit(cal_x, cal_y)
    lr = LogRegFlowBaseline(seed=7).fit(cal_x, cal_y)
    assert np.mean(div.predict(ho_x) == np.asarray(ho_y)) >= 0.85
    assert np.mean(lr.predict(ho_x) == np.asarray(ho_y)) >= 0.85

    # Non-global projection check: every input neuron connects to localized cells, not all 64 cells uniformly
    proj_core = build_spatial_input_projection(128, seed=42)
    assert proj_core.shape == (256, 128)
    assert np.all(np.sum(proj_core > 0, axis=0) <= 4)

    # Spatial shuffle changes features and degrades divergence
    shuf_ho = [permute_spatial_cells(x, seed=123) for x in ho_x]
    assert np.mean(div.predict(shuf_ho) == np.asarray(ho_y)) < np.mean(div.predict(ho_x) == np.asarray(ho_y))


def test_normalizer_serialization_roundtrip() -> None:
    feat = pool_flow_field(make_fixture_flow_field("looming", t_steps=10))
    norm = FlowQuantileNormalizer(quantile=0.95).fit([feat])
    d = norm.to_dict()
    norm2 = FlowQuantileNormalizer.from_dict(d)
    assert np.allclose(norm.transform(feat), norm2.transform(feat))
