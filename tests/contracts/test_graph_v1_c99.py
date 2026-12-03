"""Contract tests for `graph_v1` C99 binary parity, corruption rejection, and double rebuild."""

from __future__ import annotations

import struct
import subprocess
import zlib
from pathlib import Path

import numpy as np
import pytest

from mosca.factory.export import (
    GRAPH_V1_HEADER_SIZE,
    compile_native_kernel,
    encode_graph_v1,
    run_native_kernel,
    verify_double_rebuild_equivalence,
    write_graph_v1,
    write_inputs_v1,
)
from mosca.factory.lif import LIFParams, expand_frame_inputs_to_steps, simulate_lif_fixed
from mosca.vision.feature import (
    FlowQuantileNormalizer,
    apply_spatial_projection,
    build_spatial_input_projection,
    pool_flow_field,
)
from mosca.vision.fixtures import build_visual_fixture_arrays, make_fixture_flow_field


@pytest.mark.parametrize("dt_ms", [0.1, 0.5, 1.0])
@pytest.mark.parametrize("q_shift", [10, 9])
def test_python_fixed_c99_100pct_exact_parity(tmp_path: Path, dt_ms: float, q_shift: int) -> None:
    """100% exact parity on decision, output_spikes, max_window_spikes, total_spikes, saturation, first_alert_step."""
    bin_path = tmp_path / f"mosca_lif_{dt_ms}_{q_shift}"
    comp = compile_native_kernel(bin_path, sanitizer=True)
    assert comp["success"] is True

    vg = build_visual_fixture_arrays()
    proj = build_spatial_input_projection(len(vg.input_nodes))
    fams = [
        "looming",
        "speed_matched_looming",
        "eccentric_looming",
        "occluded_looming",
        "receding_contraction",
        "translation",
        "rotation",
        "static_noise",
        "speed_matched_translation",
    ]
    feats = [pool_flow_field(make_fixture_flow_field(fam, t_steps=14)) for fam in fams]
    norm = FlowQuantileNormalizer().fit(feats)
    clips_steps = [
        expand_frame_inputs_to_steps(apply_spatial_projection(norm.transform(f), proj), dt_ms=dt_ms, frame_duration_ms=6.0)
        for f in feats
    ]

    win_steps = max(2, int(round(5.0 / dt_ms)))
    params = LIFParams(
        dt_ms=dt_ms,
        input_scale=1.0,
        readout_window_steps=win_steps,
        k_readout=1,
        q_shift=q_shift,
        delay_steps=2,
    )

    g_path, _ = write_graph_v1(tmp_path / "graph.gv1", params=params, weight_scale=0.5, graph=vg)
    i_path = write_inputs_v1(tmp_path / "inputs.iv1", np.stack(clips_steps, axis=0), q_shift=q_shift)

    c_out = run_native_kernel(bin_path, g_path, i_path, bench_reps=2)
    assert c_out["n_clips"] == len(clips_steps)
    assert len(c_out["clip_ns"]) == len(clips_steps)
    assert len(c_out["op_ns"]) == 2 * len(clips_steps)

    for idx, x in enumerate(clips_steps):
        py_res = simulate_lif_fixed(x, params=params, weight_scale=0.5, graph=vg)
        c_clip = c_out["clips"][idx]
        assert c_clip["decision"] == py_res.decision
        assert c_clip["output_spikes"] == py_res.output_spikes
        assert c_clip["max_window_spikes"] == py_res.max_window_spikes
        assert c_clip["total_spikes"] == py_res.total_spikes
        assert c_clip["saturation_count"] == py_res.saturation_count
        assert c_clip["first_alert_step"] == py_res.first_alert_step


def test_c99_parity_edge_cases_delay0_and_saturation(tmp_path: Path) -> None:
    """Verify exact parity for delay_steps=0 and clamp32 saturation counting."""
    bin_path = tmp_path / "mosca_lif_edge_asan"
    comp = compile_native_kernel(bin_path, sanitizer=True)
    assert comp["success"] is True

    graph = {
        "n_nodes": 3,
        "row_ptr": np.asarray([0, 1, 2, 2], dtype=np.uint32),
        "dst": np.asarray([2, 2], dtype=np.uint32),
        "weights": np.asarray([700_000.0, 700_000.0], dtype=np.float64),
        "input_nodes": np.asarray([0, 1], dtype=np.uint32),
        "output_nodes": np.asarray([2], dtype=np.uint32),
    }
    params = LIFParams(dt_ms=0.5, delay_steps=0, k_readout=1, q_shift=10, input_scale=1.0)
    inputs = np.full((1, 12, 2), 10.0, dtype=np.float32)

    g_path, _ = write_graph_v1(tmp_path / "sat.gv1", params=params, graph=graph)
    i_path = write_inputs_v1(tmp_path / "sat.iv1", inputs, q_shift=10)

    py_res = simulate_lif_fixed(inputs[0], params=params, graph=graph)
    c_out = run_native_kernel(bin_path, g_path, i_path)
    c_clip = c_out["clips"][0]
    assert py_res.saturation_count > 0
    assert (
        c_clip["decision"],
        c_clip["output_spikes"],
        c_clip["max_window_spikes"],
        c_clip["total_spikes"],
        c_clip["saturation_count"],
        c_clip["first_alert_step"],
    ) == (
        py_res.decision,
        py_res.output_spikes,
        py_res.max_window_spikes,
        py_res.total_spikes,
        py_res.saturation_count,
        py_res.first_alert_step,
    )


def _rewrite_with_crc(buf: bytearray) -> bytes:
    crc = zlib.crc32(buf[:-4]) & 0xFFFFFFFF
    struct.pack_into("<I", buf, len(buf) - 4, crc)
    return bytes(buf)


def test_c99_rejects_corrupt_truncated_endian_crc_and_csr(tmp_path: Path) -> None:
    """C99 loader MUST reject every invalid graph_v1 / inputs_v1 variant with non-zero exit."""
    bin_path = tmp_path / "mosca_lif_asan"
    comp = compile_native_kernel(bin_path, sanitizer=True)
    assert comp["success"] is True

    vg = build_visual_fixture_arrays()
    valid_bytes = encode_graph_v1(graph=vg)
    inputs_path = write_inputs_v1(tmp_path / "valid.iv1", np.zeros((1, 5, len(vg.input_nodes)), dtype=np.float32))

    cases: list[tuple[str, bytes]] = []

    # Truncated
    cases.append(("truncated", valid_bytes[:-5]))

    # Bad magic
    b_magic = bytearray(valid_bytes)
    b_magic[:8] = b"NOPE1234"
    cases.append(("bad_magic", bytes(b_magic)))

    # Bad version
    b_ver = bytearray(valid_bytes)
    struct.pack_into("<I", b_ver, 8, 2)
    cases.append(("bad_version", _rewrite_with_crc(b_ver)))

    # Wrong endianness
    b_end = bytearray(valid_bytes)
    struct.pack_into("<I", b_end, 12, 0x04030201)
    cases.append(("bad_endian", _rewrite_with_crc(b_end)))

    # Corrupted CRC32
    b_crc = bytearray(valid_bytes)
    b_crc[-1] ^= 0xFF
    cases.append(("bad_crc", bytes(b_crc)))

    # Non-monotonic row_ptr with valid CRC32
    b_csr = bytearray(valid_bytes)
    struct.pack_into("<I", b_csr, GRAPH_V1_HEADER_SIZE + 4, 999999)
    cases.append(("non_monotonic_row_ptr", _rewrite_with_crc(b_csr)))

    # Out-of-bounds dst index with valid CRC32
    b_dst = bytearray(valid_bytes)
    dst_off = GRAPH_V1_HEADER_SIZE + (vg.n_nodes + 1) * 4
    struct.pack_into("<I", b_dst, dst_off, vg.n_nodes + 10)
    cases.append(("oob_dst", _rewrite_with_crc(b_dst)))

    for label, blob in cases:
        bad_g = tmp_path / f"{label}.gv1"
        bad_g.write_bytes(blob)
        proc = subprocess.run(
            [str(bin_path), str(bad_g), str(inputs_path)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert proc.returncode != 0, f"C99 failed to reject {label}"

    # Mismatched n_inputs in inputs_v1
    good_g = tmp_path / "good.gv1"
    good_g.write_bytes(valid_bytes)
    bad_inputs = write_inputs_v1(tmp_path / "bad_inp.iv1", np.zeros((1, 5, 3), dtype=np.float32))
    proc_inp = subprocess.run(
        [str(bin_path), str(good_g), str(bad_inputs)],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc_inp.returncode != 0


def test_double_rebuild_c99_equivalence(tmp_path: Path) -> None:
    vg = build_visual_fixture_arrays()
    proj = build_spatial_input_projection(len(vg.input_nodes))
    feats = [
        pool_flow_field(make_fixture_flow_field("looming", t_steps=12)),
        pool_flow_field(make_fixture_flow_field("receding_contraction", t_steps=12)),
    ]
    norm = FlowQuantileNormalizer().fit(feats)
    inputs = np.stack(
        [expand_frame_inputs_to_steps(apply_spatial_projection(norm.transform(f), proj), dt_ms=0.5, frame_duration_ms=5.0) for f in feats],
        axis=0,
    )
    params = LIFParams(dt_ms=0.5, readout_window_steps=10, k_readout=1, q_shift=10)
    rep = verify_double_rebuild_equivalence(
        tmp_path / "double_rebuild",
        graph_kwargs={"params": params, "weight_scale": 0.5, "graph": vg},
        inputs=inputs,
        q_shift=10,
    )
    assert rep["passed"] is True, f"Double rebuild mismatch: {rep}"
    assert rep["graph_sha_match"] is True
    assert rep["crc32_match"] is True
    assert rep["outputs_match"] is True
