"""Unit tests for Python float64 and Q10/Q9 fixed-point LIF simulators."""

from __future__ import annotations

import numpy as np
import pytest

from mosca.factory.lif import (
    CLAMP32_MAX,
    CLAMP32_MIN,
    LIFParams,
    expand_frame_inputs_to_steps,
    q_mul_trunc_scalar,
    quantize_lif_params,
    simulate_lif_fixed,
    simulate_lif_float,
)
from mosca.vision.feature import (
    FlowQuantileNormalizer,
    apply_spatial_projection,
    build_spatial_input_projection,
    pool_flow_field,
)
from mosca.vision.fixtures import build_visual_fixture_arrays, make_fixture_flow_field


def _make_chain_graph(weights: list[float], n_nodes: int) -> dict[str, object]:
    """Helper building a directed chain 0 -> 1 -> ... -> n_nodes-1."""
    row_ptr = np.arange(n_nodes + 1, dtype=np.uint32)
    row_ptr[-1] = n_nodes - 1
    dst = np.arange(1, n_nodes, dtype=np.uint32)
    return {
        "n_nodes": n_nodes,
        "row_ptr": row_ptr,
        "dst": dst,
        "weights": np.asarray(weights, dtype=np.float64),
        "input_nodes": np.asarray([0], dtype=np.uint32),
        "output_nodes": np.asarray([n_nodes - 1], dtype=np.uint32),
    }


def test_q_mul_trunc_signed_symmetry() -> None:
    assert q_mul_trunc_scalar(1024, 512, 10) == 512
    assert q_mul_trunc_scalar(-1024, 512, 10) == -512
    # Negative odd values truncate toward zero (never floor toward -inf)
    assert q_mul_trunc_scalar(-1, 500, 10) == 0
    assert q_mul_trunc_scalar(-3, 512, 10) == -1


def test_single_neuron_fires_and_respects_refractory() -> None:
    params = LIFParams(
        dt_ms=0.5,
        tau_m_ms=5.0,
        v_thresh=0.5,
        v_reset=0.0,
        input_scale=2.0,
        refractory_ms=2.0,  # 4 steps
        readout_window_steps=20,
        k_readout=1,
    )
    graph = {
        "n_nodes": 1,
        "row_ptr": np.asarray([0, 0], dtype=np.uint32),
        "dst": np.asarray([], dtype=np.uint32),
        "weights": np.asarray([], dtype=np.float64),
        "input_nodes": np.asarray([0], dtype=np.uint32),
        "output_nodes": np.asarray([0], dtype=np.uint32),
    }
    inputs = np.full((30, 1), 1.5, dtype=np.float32)
    res_f = simulate_lif_float(inputs, params=params, graph=graph, record_trace=True)
    res_q = simulate_lif_fixed(inputs, params=params, graph=graph, record_trace=True)

    assert res_f.decision == 1
    assert res_q.decision == 1
    assert res_f.output_spikes == res_q.output_spikes >= 3
    assert res_q.saturation_count == 0
    # Verify minimum inter-spike interval >= refractory_steps + 1 = 5
    spike_steps = np.flatnonzero(res_q.output_spike_trace > 0)
    assert np.all(np.diff(spike_steps) >= 5)


def test_two_edge_delay_propagation() -> None:
    """Verify spike from node 0 arrives at node 1 after exact `delay_steps`."""
    graph = _make_chain_graph([4.0], n_nodes=2)
    inputs = np.zeros((25, 1), dtype=np.float32)
    inputs[0, 0] = 25.0  # Immediate spike at step 0 on node 0

    alerts: dict[int, int] = {}
    for d in (0, 1, 2, 5):
        p = LIFParams(
            dt_ms=0.5,
            tau_m_ms=5.0,
            v_thresh=0.2,
            input_scale=1.0,
            delay_steps=d,
            readout_window_steps=10,
            k_readout=1,
        )
        res = simulate_lif_fixed(inputs, params=p, graph=graph)
        assert res.decision == 1
        alerts[d] = res.first_alert_step

    # Causal step-synchronous propagation: delay_steps=0 delivers at t+1, d>=1 delivers at t+d
    assert alerts[0] == 1
    assert alerts[1] == 1
    assert alerts[2] - alerts[1] == 1
    assert alerts[5] - alerts[2] == 3


def test_ei_competition_suppresses_output() -> None:
    """Inhibitory edge onto output node suppresses firing compared to excitatory-only."""
    # Node 0 -> Node 2 (+), Node 1 -> Node 2 (-)
    row_ptr = np.asarray([0, 1, 2, 2], dtype=np.uint32)
    dst = np.asarray([2, 2], dtype=np.uint32)
    weights_ei = np.asarray([3.0, -4.5], dtype=np.float64)
    weights_exc = np.asarray([3.0, 0.0], dtype=np.float64)
    inp_nodes = np.asarray([0, 1], dtype=np.uint32)
    out_nodes = np.asarray([2], dtype=np.uint32)

    p = LIFParams(dt_ms=0.5, tau_m_ms=10.0, v_thresh=0.5, input_scale=3.0, k_readout=1)
    inputs = np.full((30, 2), 2.0, dtype=np.float32)

    res_exc = simulate_lif_fixed(
        inputs,
        params=p,
        n_nodes=3,
        row_ptr=row_ptr,
        dst=dst,
        weights=weights_exc,
        input_nodes=inp_nodes,
        output_nodes=out_nodes,
    )
    res_ei = simulate_lif_fixed(
        inputs,
        params=p,
        n_nodes=3,
        row_ptr=row_ptr,
        dst=dst,
        weights=weights_ei,
        input_nodes=inp_nodes,
        output_nodes=out_nodes,
    )
    assert res_exc.output_spikes > 0
    assert res_ei.output_spikes == 0
    assert res_ei.decision == 0


def test_saturation_counter_and_mute_network() -> None:
    """Verify clamp32 triggers saturation_count on summed spikes and mute network emits 0 spikes."""
    # Two presynaptic nodes (0, 1) converging onto node 2 with large weights
    row_ptr = np.asarray([0, 1, 2, 2], dtype=np.uint32)
    dst = np.asarray([2, 2], dtype=np.uint32)
    weights = np.asarray([700_000.0, 700_000.0], dtype=np.float64)
    p = LIFParams(q_shift=10, input_scale=1.0, delay_steps=1, k_readout=1)
    huge_inputs = np.full((8, 2), 10.0, dtype=np.float32)
    res_sat = simulate_lif_fixed(
        huge_inputs,
        params=p,
        weight_scale=1.0,
        n_nodes=3,
        row_ptr=row_ptr,
        dst=dst,
        weights=weights,
        input_nodes=np.asarray([0, 1], dtype=np.uint32),
        output_nodes=np.asarray([2], dtype=np.uint32),
    )
    assert res_sat.saturation_count > 0

    chain = _make_chain_graph([1.0], n_nodes=2)
    zero_inputs = np.zeros((20, 1), dtype=np.float32)
    res_mute = simulate_lif_fixed(zero_inputs, params=p, graph=chain)
    assert res_mute.total_spikes == 0
    assert res_mute.output_spikes == 0
    assert res_mute.decision == 0
    assert res_mute.first_alert_step == -1
    assert res_mute.saturation_count == 0


@pytest.mark.parametrize("dt_ms", [0.1, 0.5, 1.0])
def test_float_vs_fixed_agreement_across_dts(dt_ms: float) -> None:
    """Verify >=95% decision agreement between float64 and Q10/Q9 fixed-point across dt."""
    vg = build_visual_fixture_arrays()
    proj = build_spatial_input_projection(len(vg.input_nodes))
    fams = ["looming", "eccentric_looming", "receding_contraction", "translation", "rotation", "static_noise"]
    feats = [pool_flow_field(make_fixture_flow_field(fam, t_steps=16)) for fam in fams]
    norm = FlowQuantileNormalizer().fit(feats)

    steps_list = [
        expand_frame_inputs_to_steps(apply_spatial_projection(norm.transform(f), proj), dt_ms=dt_ms, frame_duration_ms=10.0)
        for f in feats
    ]
    win_steps = max(2, int(round(5.0 / dt_ms)))
    for q_shift in (10, 9):
        p = LIFParams(
            dt_ms=dt_ms,
            input_scale=1.5,
            readout_window_steps=win_steps,
            k_readout=1,
            q_shift=q_shift,
        )
        agree = 0
        for x in steps_list:
            rf = simulate_lif_float(x, params=p, weight_scale=2.0, graph=vg)
            rq = simulate_lif_fixed(x, params=p, weight_scale=2.0, graph=vg)
            assert rq.saturation_count == 0
            if rf.decision == rq.decision:
                agree += 1
        assert agree / len(steps_list) >= 0.95
