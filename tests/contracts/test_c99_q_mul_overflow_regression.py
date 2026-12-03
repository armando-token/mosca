"""Regression test for signed int64 overflow (UBSan) in C99 `q_mul_trunc` during multi-input accumulation."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np

from mosca.factory.export import compile_native_kernel, write_graph_v1, write_inputs_v1
from mosca.factory.lif import LIFQuantizedParams, simulate_lif_fixed


def test_c99_q_mul_trunc_no_ubsan_overflow_on_multi_input_accumulation(tmp_path: Path) -> None:
    bin_path = tmp_path / "mosca_lif_ubsan"
    comp = compile_native_kernel(bin_path, sanitizer=True)
    assert comp["success"] is True

    # 10 inputs targeting node 0 with INT32_MIN and input_scale_q = 2^30:
    # node_input_q[0] = -10 * 2^31; multiplying by 2^30 overflows signed int64_t in naive `a * b`.
    graph = {
        "n_nodes": 1,
        "row_ptr": np.asarray([0, 0], dtype=np.uint32),
        "dst": np.asarray([], dtype=np.uint32),
        "weights": np.asarray([], dtype=np.int32),
        "input_nodes": np.asarray([0] * 10, dtype=np.uint32),
        "output_nodes": np.asarray([0], dtype=np.uint32),
        "node_thresh": np.asarray([0], dtype=np.int32),
    }
    qp = LIFQuantizedParams(
        q_shift=10,
        dt_q=512,
        tau_m_q=20480,
        tau_exc_q=5120,
        tau_inh_q=10240,
        alpha_m_q=999,
        alpha_exc_q=927,
        alpha_inh_q=974,
        v_rest_q=0,
        v_thresh_q=1024,
        v_reset_q=0,
        input_scale_q=(1 << 30),
        refractory_steps=0,
        delay_steps=0,
        readout_window_steps=5,
        k_readout=1,
    )
    inputs_q = np.full((3, 10), -(1 << 31), dtype=np.int32)

    g_path, _ = write_graph_v1(
        tmp_path / "ovf.gv1",
        params=qp,
        graph=graph,
        weights_already_quantized=True,
        thresh_already_quantized=True,
    )
    i_path = write_inputs_v1(tmp_path / "ovf.iv1", inputs_q[None, ...], q_shift=10, already_quantized=True)

    env = dict(os.environ)
    env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
    proc = subprocess.run(
        [str(bin_path), str(g_path), str(i_path)],
        capture_output=True,
        text=True,
        env=env,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"UBSan/ASan failure (rc={proc.returncode}):\n{proc.stderr}"

    c_out = json.loads(proc.stdout)
    py_res = simulate_lif_fixed(
        inputs_q,
        params=qp,
        graph=graph,
        inputs_already_quantized=True,
        weights_already_quantized=True,
        thresh_already_quantized=True,
    )
    c_clip = c_out["clips"][0]
    assert c_clip["decision"] == py_res.decision
    assert c_clip["saturation_count"] == py_res.saturation_count
