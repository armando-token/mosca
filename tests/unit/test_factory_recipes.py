"""Unit tests for 12-recipe calibration grid, rejection reasons, Q9 fallback, and C99 backend."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mosca.artifacts import read_jsonl
from mosca.factory.export import compile_native_kernel
from mosca.factory.lif import LIFParams, expand_frame_inputs_to_steps
from mosca.factory.recipes import (
    REJECTION_REASONS,
    compute_base_weight_scale,
    evaluate_recipe_grid,
)
from mosca.vision.feature import (
    FlowQuantileNormalizer,
    apply_spatial_projection,
    build_spatial_input_projection,
    pool_flow_field,
)
from mosca.vision.fixtures import build_visual_fixture_arrays
from mosca.vision.render import build_level_a_manifest, generate_analytical_flow


def test_12_recipe_grid_and_jsonl_logging(tmp_path: Path) -> None:
    vg = build_visual_fixture_arrays()
    proj = build_spatial_input_projection(len(vg.input_nodes))
    cases, labels = build_level_a_manifest(dev_n=0, cal_n=20, holdout_n=0, t_steps=16)
    lmap = {lb.case_id: int(lb.label_class) for lb in labels}
    feats = [pool_flow_field(generate_analytical_flow(c)) for c in cases]
    ys = [lmap[c.case_id] for c in cases]

    norm = FlowQuantileNormalizer().fit(feats)
    steps = [
        expand_frame_inputs_to_steps(apply_spatial_projection(norm.transform(f), proj), dt_ms=0.5, frame_duration_ms=10.0)
        for f in feats
    ]

    recipes_path = tmp_path / "recipes.jsonl"
    res = evaluate_recipe_grid(
        steps,
        ys,
        base_params=LIFParams(input_scale=1.0, readout_window_steps=10),
        graph=vg,
        recipes_jsonl_path=recipes_path,
    )
    assert len(res.candidates) == 12
    assert res.selected is not None
    assert res.selected.accepted is True
    assert res.selected.balanced_accuracy is not None and res.selected.balanced_accuracy >= 0.80

    rows = read_jsonl(recipes_path)
    assert len(rows) == 12
    for row in rows:
        for reason in row["rejection_reasons"]:
            assert reason in REJECTION_REASONS


def test_recipe_rejection_reasons_coverage_silence_ram_domain() -> None:
    vg = build_visual_fixture_arrays()
    # Empty calibration -> coverage rejection
    res_empty = evaluate_recipe_grid([], [], graph=vg)
    assert res_empty.selected is None
    assert all("coverage" in c.rejection_reasons for c in res_empty.candidates)

    # Zero inputs -> silence_or_saturation + threshold rejection
    zero_clips = [np.zeros((20, len(vg.input_nodes)), dtype=np.float32) for _ in range(4)]
    res_silent = evaluate_recipe_grid(zero_clips, [1, 0, 1, 0], graph=vg)
    assert res_silent.selected is None
    assert all("silence_or_saturation" in c.rejection_reasons for c in res_silent.candidates)

    # Tight RAM cap -> ram rejection
    res_ram = evaluate_recipe_grid(zero_clips, [1, 0, 1, 0], graph=vg, max_ram_bytes=128)
    assert res_ram.selected is None
    assert all("ram" in c.rejection_reasons for c in res_ram.candidates)

    # Invalid domain parameter (negative multiplier) -> domain rejection
    res_dom = evaluate_recipe_grid(
        zero_clips,
        [1, 0, 1, 0],
        graph=vg,
        k_readout_values=(0, 1),
        weight_scale_multipliers=(-1.0,),
    )
    assert res_dom.selected is None
    assert all("domain" in c.rejection_reasons for c in res_dom.candidates)


def test_base_weight_scale_and_c99_recipe_parity(tmp_path: Path) -> None:
    assert compute_base_weight_scale(np.asarray([0.5, 1.0, -0.5])) == 1.0
    assert compute_base_weight_scale(np.asarray([100.0, -100.0])) < 0.01

    vg = build_visual_fixture_arrays()
    proj = build_spatial_input_projection(len(vg.input_nodes))
    cases, labels = build_level_a_manifest(dev_n=0, cal_n=10, holdout_n=0, t_steps=14)
    lmap = {lb.case_id: int(lb.label_class) for lb in labels}
    feats = [pool_flow_field(generate_analytical_flow(c)) for c in cases]
    ys = [lmap[c.case_id] for c in cases]
    norm = FlowQuantileNormalizer().fit(feats)
    steps = [
        expand_frame_inputs_to_steps(apply_spatial_projection(norm.transform(f), proj), dt_ms=0.5, frame_duration_ms=10.0)
        for f in feats
    ]

    bin_path = tmp_path / "mosca_lif"
    comp = compile_native_kernel(bin_path)
    assert comp["success"] is True

    res_py = evaluate_recipe_grid(steps, ys, graph=vg)
    res_c = evaluate_recipe_grid(
        steps,
        ys,
        graph=vg,
        native_bin_path=bin_path,
        work_dir=tmp_path / "c99_work",
    )
    assert res_py.selected is not None and res_c.selected is not None
    assert res_py.selected.recipe_id == res_c.selected.recipe_id
    for ca, cb in zip(res_py.candidates, res_c.candidates):
        assert ca.balanced_accuracy == cb.balanced_accuracy
        assert ca.max_window_spikes_observed == cb.max_window_spikes_observed
        assert ca.total_saturation_count == cb.total_saturation_count


def test_q10_to_q9_fallback_on_saturation() -> None:
    """When Q10 hits CLAMP32 saturation and Q9 reduces saturation, recipe falls back to Q9."""
    # Two presynaptic neurons converging on output neuron: 2 * 700k * 1024 > CLAMP32_MAX at Q10,
    # while 2 * 700k * 512 < CLAMP32_MAX at Q9!
    graph = {
        "n_nodes": 3,
        "row_ptr": np.asarray([0, 1, 2, 2], dtype=np.uint32),
        "dst": np.asarray([2, 2], dtype=np.uint32),
        "weights": np.asarray([1.0, 1.0], dtype=np.float64),
        "input_nodes": np.asarray([0, 1], dtype=np.uint32),
        "output_nodes": np.asarray([2], dtype=np.uint32),
    }
    pos = np.full((6, 2), 10.0, dtype=np.float32)
    neg = np.zeros((6, 2), dtype=np.float32)
    res = evaluate_recipe_grid(
        [pos, neg, pos, neg],
        [1, 0, 1, 0],
        base_params=LIFParams(dt_ms=0.5, delay_steps=1, readout_window_steps=6, q_shift=10, input_scale=1.0),
        base_weight_scale=700_000.0,
        k_readout_values=(1,),
        weight_scale_multipliers=(1.0,),
        graph=graph,
    )
    assert len(res.candidates) == 1
    cand = res.candidates[0]
    assert cand.used_q9_fallback is True
    assert cand.q_shift == 9
    assert cand.total_saturation_count == 0
    assert cand.accepted is True
