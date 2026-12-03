"""Vectorized NumPy/SciPy float64 reference LIF and exact Q10/Q9 fixed-point LIF simulator."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse

CLAMP32_MIN: int = -(1 << 30)
CLAMP32_MAX: int = (1 << 30) - 1


@dataclass(frozen=True)
class LIFParams:
    """Floating-point LIF model parameters matching configs/factory.toml."""

    dt_ms: float = 0.5
    tau_m_ms: float = 20.0
    tau_exc_ms: float = 5.0
    tau_inh_ms: float = 10.0
    v_rest: float = 0.0
    v_thresh: float = 1.0
    v_reset: float = 0.0
    input_scale: float = 1.0
    refractory_ms: float = 2.0
    delay_steps: int = 2
    readout_window_steps: int = 10
    k_readout: int = 3
    q_shift: int = 10
    clamp_limit_shift: int = 30

    def validate(self) -> None:
        if not (math.isfinite(self.dt_ms) and self.dt_ms > 0.0):
            raise ValueError(f"dt_ms must be finite > 0, got {self.dt_ms}")
        for name in ("tau_m_ms", "tau_exc_ms", "tau_inh_ms"):
            val = getattr(self, name)
            if not (math.isfinite(val) and val > 0.0):
                raise ValueError(f"{name} must be finite > 0, got {val}")
        for name in ("v_rest", "v_thresh", "v_reset", "input_scale", "refractory_ms"):
            val = getattr(self, name)
            if not math.isfinite(val):
                raise ValueError(f"{name} must be finite, got {val}")
        if self.refractory_ms < 0.0:
            raise ValueError(f"refractory_ms must be >= 0, got {self.refractory_ms}")
        if not (0 <= self.delay_steps <= 32):
            raise ValueError(f"delay_steps must be in [0, 32], got {self.delay_steps}")
        if self.readout_window_steps < 0:
            raise ValueError(f"readout_window_steps must be >= 0, got {self.readout_window_steps}")
        if self.k_readout < 0:
            raise ValueError(f"k_readout must be >= 0, got {self.k_readout}")
        if not (1 <= self.q_shift <= 20):
            raise ValueError(f"q_shift must be in [1, 20], got {self.q_shift}")
        if self.clamp_limit_shift != 30:
            raise ValueError(f"clamp_limit_shift must be 30 per SPEC §4.2, got {self.clamp_limit_shift}")


@dataclass(frozen=True)
class LIFQuantizedParams:
    """Exact integer parameters corresponding to the 96-byte `graph_v1` header."""

    q_shift: int
    dt_q: int
    tau_m_q: int
    tau_exc_q: int
    tau_inh_q: int
    alpha_m_q: int
    alpha_exc_q: int
    alpha_inh_q: int
    v_rest_q: int
    v_thresh_q: int
    v_reset_q: int
    input_scale_q: int
    refractory_steps: int
    delay_steps: int
    readout_window_steps: int
    k_readout: int


@dataclass
class LIFResult:
    """Simulation output summary for one clip."""

    decision: int
    output_spikes: int
    max_window_spikes: int
    total_spikes: int
    saturation_count: int
    first_alert_step: int
    n_steps: int
    output_spike_trace: np.ndarray | None = None


def q_mul_trunc_scalar(a: int, b: int, q_shift: int) -> int:
    """Portable truncation toward zero matching C99 `(x >= 0) ? (x >> q) : -((-x) >> q)`."""
    x = int(a) * int(b)
    if x >= 0:
        return x >> q_shift
    return -((-x) >> q_shift)


def q_mul_trunc_array(a: np.ndarray | int, b: np.ndarray | int, q_shift: int) -> np.ndarray:
    """Vectorized int64 fixed-point multiply with truncation toward zero."""
    x = np.asarray(a, dtype=np.int64) * np.asarray(b, dtype=np.int64)
    return np.where(x >= 0, x >> q_shift, -((-x) >> q_shift))


def clamp32_scalar(val: int) -> tuple[int, int]:
    """Clamp integer to `[-(1<<30), (1<<30)-1]`, returning `(clamped, saturated_flag)`."""
    if val < CLAMP32_MIN:
        return CLAMP32_MIN, 1
    if val > CLAMP32_MAX:
        return CLAMP32_MAX, 1
    return int(val), 0


def _clamp32_array(arr: np.ndarray) -> tuple[np.ndarray, int]:
    """Clamp int64 array to `[CLAMP32_MIN, CLAMP32_MAX]` as int32 and count clamp hits."""
    hits = int(np.sum((arr < CLAMP32_MIN) | (arr > CLAMP32_MAX)))
    clamped = np.clip(arr, CLAMP32_MIN, CLAMP32_MAX).astype(np.int32)
    return clamped, hits


def quantize_lif_params(params: LIFParams) -> LIFQuantizedParams:
    """Quantize LIFParams into exact `graph_v1` Q{q_shift} integer constants."""
    params.validate()
    q_shift = int(params.q_shift)
    scale = 1 << q_shift
    alpha_m = math.exp(-params.dt_ms / params.tau_m_ms)
    alpha_exc = math.exp(-params.dt_ms / params.tau_exc_ms)
    alpha_inh = math.exp(-params.dt_ms / params.tau_inh_ms)
    return LIFQuantizedParams(
        q_shift=q_shift,
        dt_q=int(round(params.dt_ms * scale)),
        tau_m_q=int(round(params.tau_m_ms * scale)),
        tau_exc_q=int(round(params.tau_exc_ms * scale)),
        tau_inh_q=int(round(params.tau_inh_ms * scale)),
        alpha_m_q=int(round(alpha_m * scale)),
        alpha_exc_q=int(round(alpha_exc * scale)),
        alpha_inh_q=int(round(alpha_inh * scale)),
        v_rest_q=int(round(params.v_rest * scale)),
        v_thresh_q=int(round(params.v_thresh * scale)),
        v_reset_q=int(round(params.v_reset * scale)),
        input_scale_q=int(round(params.input_scale * scale)),
        refractory_steps=int(round(params.refractory_ms / params.dt_ms)),
        delay_steps=int(params.delay_steps),
        readout_window_steps=int(params.readout_window_steps),
        k_readout=int(params.k_readout),
    )


def expand_frame_inputs_to_steps(
    frame_inputs: np.ndarray,
    *,
    dt_ms: float = 0.5,
    frame_duration_ms: float = 10.0,
) -> np.ndarray:
    """Repeat per-frame `(T, n_inputs)` sensory drives to simulation steps `(T * substeps, n_inputs)`."""
    arr = np.nan_to_num(np.asarray(frame_inputs, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D frame_inputs (T, n_inputs), got {arr.shape}")
    substeps = max(1, int(round(float(frame_duration_ms) / float(dt_ms))))
    return np.repeat(arr, repeats=substeps, axis=0)


def _unpack_graph_arrays(
    *,
    n_nodes: int | None = None,
    row_ptr: np.ndarray | None = None,
    dst: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    input_nodes: np.ndarray | None = None,
    output_nodes: np.ndarray | None = None,
    node_thresh: np.ndarray | None = None,
    graph: Any = None,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    if graph is not None:
        if isinstance(graph, dict):
            n_nodes = int(graph["n_nodes"]) if n_nodes is None else n_nodes
            row_ptr = graph["row_ptr"] if row_ptr is None else row_ptr
            dst = graph["dst"] if dst is None else dst
            weights = graph.get("weights", graph.get("weights_q")) if weights is None else weights
            input_nodes = graph["input_nodes"] if input_nodes is None else input_nodes
            output_nodes = graph["output_nodes"] if output_nodes is None else output_nodes
            node_thresh = graph.get("node_thresh", graph.get("node_thresh_q")) if node_thresh is None else node_thresh
        else:
            n_nodes = int(getattr(graph, "n_nodes")) if n_nodes is None else n_nodes
            row_ptr = getattr(graph, "row_ptr") if row_ptr is None else row_ptr
            dst = getattr(graph, "dst") if dst is None else dst
            if weights is None:
                weights = getattr(graph, "weights", getattr(graph, "weights_q", None))
            input_nodes = getattr(graph, "input_nodes") if input_nodes is None else input_nodes
            output_nodes = getattr(graph, "output_nodes") if output_nodes is None else output_nodes
            if node_thresh is None:
                node_thresh = getattr(graph, "node_thresh", getattr(graph, "node_thresh_q", None))

    if row_ptr is None or dst is None or weights is None or input_nodes is None or output_nodes is None:
        raise ValueError("Missing required CSR graph arrays (row_ptr, dst, weights, input_nodes, output_nodes)")

    rp = np.asarray(row_ptr, dtype=np.int64)
    ds = np.asarray(dst, dtype=np.int64)
    w = np.asarray(weights)
    inp = np.asarray(input_nodes, dtype=np.int64)
    out = np.asarray(output_nodes, dtype=np.int64)
    if n_nodes is None:
        n_nodes = int(rp.size - 1)
    if rp.size != n_nodes + 1:
        raise ValueError(f"row_ptr length {rp.size} != n_nodes + 1 ({n_nodes + 1})")
    if int(rp[0]) != 0 or int(rp[-1]) != ds.size or np.any(np.diff(rp) < 0):
        raise ValueError("Invalid CSR row_ptr monotonicity or bounds")
    if ds.size != w.size:
        raise ValueError(f"dst length {ds.size} != weights length {w.size}")
    if ds.size > 0 and (int(np.min(ds)) < 0 or int(np.max(ds)) >= n_nodes):
        raise ValueError("dst indices out of [0, n_nodes) range")
    if inp.size > 0 and (int(np.min(inp)) < 0 or int(np.max(inp)) >= n_nodes):
        raise ValueError("input_nodes out of [0, n_nodes) range")
    if out.size > 0 and (int(np.min(out)) < 0 or int(np.max(out)) >= n_nodes):
        raise ValueError("output_nodes out of [0, n_nodes) range")
    nt = np.asarray(node_thresh) if node_thresh is not None else None
    if nt is not None and nt.size != n_nodes:
        raise ValueError(f"node_thresh length {nt.size} != n_nodes ({n_nodes})")
    return int(n_nodes), rp, ds, w, inp, out, nt


def simulate_lif_fixed(
    inputs: np.ndarray,
    *,
    params: LIFParams | LIFQuantizedParams | None = None,
    weight_scale: float = 1.0,
    n_nodes: int | None = None,
    row_ptr: np.ndarray | None = None,
    dst: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    input_nodes: np.ndarray | None = None,
    output_nodes: np.ndarray | None = None,
    node_thresh: np.ndarray | None = None,
    graph: Any = None,
    inputs_already_quantized: bool = False,
    weights_already_quantized: bool = False,
    thresh_already_quantized: bool = False,
    record_trace: bool = False,
) -> LIFResult:
    """Exact Q10/Q9 integer fixed-point LIF simulation matching C99 `lif_kernel.c` 100%."""
    n_n, rp, ds, w_raw, inp_idx, out_idx, nt_raw = _unpack_graph_arrays(
        n_nodes=n_nodes,
        row_ptr=row_ptr,
        dst=dst,
        weights=weights,
        input_nodes=input_nodes,
        output_nodes=output_nodes,
        node_thresh=node_thresh,
        graph=graph,
    )

    if params is None:
        qparams = quantize_lif_params(LIFParams())
    elif isinstance(params, LIFParams):
        qparams = quantize_lif_params(params)
    else:
        qparams = params

    q_shift = qparams.q_shift
    q_scale = float(1 << q_shift)

    if inputs_already_quantized:
        inputs_q = np.asarray(inputs, dtype=np.int32)
    else:
        inp_f = np.nan_to_num(np.asarray(inputs, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        inputs_q = np.clip(np.rint(inp_f * q_scale), CLAMP32_MIN, CLAMP32_MAX).astype(np.int32)

    if inputs_q.ndim != 2 or inputs_q.shape[1] != inp_idx.size:
        raise ValueError(f"Expected inputs shape (n_steps, {inp_idx.size}), got {inputs_q.shape}")

    if weights_already_quantized:
        weights_q = np.asarray(w_raw, dtype=np.int32)
    else:
        w_f = np.nan_to_num(np.asarray(w_raw, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        weights_q = np.clip(np.rint(w_f * float(weight_scale) * q_scale), CLAMP32_MIN, CLAMP32_MAX).astype(np.int32)

    if nt_raw is None:
        node_thresh_q = np.full((n_n,), qparams.v_thresh_q, dtype=np.int32)
    elif thresh_already_quantized:
        node_thresh_q = np.asarray(nt_raw, dtype=np.int32)
    else:
        nt_f = np.nan_to_num(np.asarray(nt_raw, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        node_thresh_q = np.clip(np.rint(nt_f * q_scale), CLAMP32_MIN, CLAMP32_MAX).astype(np.int32)

    # Pre-split outgoing CSR into nonnegative exc and inh int64 sparse matrices (zero float arithmetic)
    w_exc_data = np.maximum(weights_q.astype(np.int64), 0)
    w_inh_data = np.maximum(-weights_q.astype(np.int64), 0)
    csr_exc = sparse.csr_matrix((w_exc_data, ds.astype(np.int32), rp.astype(np.int32)), shape=(n_n, n_n))
    csr_inh = sparse.csr_matrix((w_inh_data, ds.astype(np.int32), rp.astype(np.int32)), shape=(n_n, n_n))

    n_steps = int(inputs_q.shape[0])
    ring_len = int(qparams.delay_steps) + 1
    ring_exc = np.zeros((ring_len, n_n), dtype=np.int64)
    ring_inh = np.zeros((ring_len, n_n), dtype=np.int64)

    v = np.full((n_n,), qparams.v_rest_q, dtype=np.int32)
    g_exc = np.zeros((n_n,), dtype=np.int32)
    g_inh = np.zeros((n_n,), dtype=np.int32)
    refrac_rem = np.zeros((n_n,), dtype=np.uint32)

    one_minus_alpha_m = (1 << q_shift) - qparams.alpha_m_q
    win = int(qparams.readout_window_steps)
    out_hist = np.zeros((win,), dtype=np.int64) if win > 0 else None
    win_sum = 0
    max_win_spikes = 0
    total_spikes = 0
    output_spikes = 0
    saturation_count = 0
    first_alert_step = -1
    decision = 0
    trace = np.zeros((n_steps,), dtype=np.int32) if record_trace else None

    for t in range(n_steps):
        cur_slot = t % ring_len
        tgt_slot = (t + qparams.delay_steps) % ring_len

        delayed_exc = ring_exc[cur_slot].copy()
        delayed_inh = ring_inh[cur_slot].copy()
        ring_exc[cur_slot].fill(0)
        ring_inh[cur_slot].fill(0)

        # Steps 1 & 2: Conductance decay + delayed spike arrival + clamp32
        g_exc_next = q_mul_trunc_array(g_exc, qparams.alpha_exc_q, q_shift) + delayed_exc
        g_exc, hits_e = _clamp32_array(g_exc_next)
        saturation_count += hits_e

        g_inh_next = q_mul_trunc_array(g_inh, qparams.alpha_inh_q, q_shift) + delayed_inh
        g_inh, hits_i = _clamp32_array(g_inh_next)
        saturation_count += hits_i

        # Step 3: Synaptic & sensory input current (clamp accumulated multi-input drive identically to C99)
        node_inp_q = np.zeros((n_n,), dtype=np.int64)
        if inp_idx.size > 0:
            np.add.at(node_inp_q, inp_idx, inputs_q[t].astype(np.int64))
        node_inp_clamped, hits_inp = _clamp32_array(node_inp_q)
        saturation_count += hits_inp
        i_syn = (
            g_exc.astype(np.int64)
            - g_inh.astype(np.int64)
            + q_mul_trunc_array(node_inp_clamped, qparams.input_scale_q, q_shift)
        )

        # Step 4: Refractory vs membrane leak/integrate + clamp32
        in_refrac = refrac_rem > 0
        refrac_rem = np.where(in_refrac, refrac_rem - 1, refrac_rem)

        dv_drive = np.int64(qparams.v_rest_q) + i_syn - v.astype(np.int64)
        v_integrated = v.astype(np.int64) + q_mul_trunc_array(dv_drive, one_minus_alpha_m, q_shift)

        # Count clamp32 hits ONLY on non-refractory neurons (matching C99 if/else)
        non_ref = ~in_refrac
        if np.any(non_ref):
            v_non_ref, hits_v = _clamp32_array(v_integrated[non_ref])
            saturation_count += hits_v
            v = np.where(in_refrac, np.int32(qparams.v_reset_q), v)
            v[non_ref] = v_non_ref
        else:
            v.fill(np.int32(qparams.v_reset_q))

        # Step 5: Threshold crossing & spike emission
        spiked = v >= node_thresh_q
        if np.any(spiked):
            spk_count = int(np.sum(spiked))
            total_spikes += spk_count
            v[spiked] = np.int32(qparams.v_reset_q)
            refrac_rem[spiked] = np.uint32(qparams.refractory_steps)

            spk_vec = spiked.astype(np.int64)
            ring_exc[tgt_slot] += spk_vec @ csr_exc
            ring_inh[tgt_slot] += spk_vec @ csr_inh

            step_out = int(np.sum(spiked[out_idx])) if out_idx.size > 0 else 0
        else:
            step_out = 0

        output_spikes += step_out
        if trace is not None:
            trace[t] = step_out

        if out_hist is not None:
            h_idx = t % win
            win_sum -= int(out_hist[h_idx])
            out_hist[h_idx] = step_out
            win_sum += step_out
        else:
            win_sum += step_out

        if win_sum > max_win_spikes:
            max_win_spikes = win_sum
        if win_sum >= qparams.k_readout and first_alert_step < 0:
            first_alert_step = t
            decision = 1

    return LIFResult(
        decision=decision,
        output_spikes=output_spikes,
        max_window_spikes=max_win_spikes,
        total_spikes=total_spikes,
        saturation_count=saturation_count,
        first_alert_step=first_alert_step,
        n_steps=n_steps,
        output_spike_trace=trace,
    )


def simulate_lif_float(
    inputs: np.ndarray,
    *,
    params: LIFParams | None = None,
    weight_scale: float = 1.0,
    n_nodes: int | None = None,
    row_ptr: np.ndarray | None = None,
    dst: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    input_nodes: np.ndarray | None = None,
    output_nodes: np.ndarray | None = None,
    node_thresh: np.ndarray | None = None,
    graph: Any = None,
    record_trace: bool = False,
) -> LIFResult:
    """Vectorized NumPy/SciPy float64 reference LIF simulator."""
    p = params or LIFParams()
    p.validate()
    n_n, rp, ds, w_raw, inp_idx, out_idx, nt_raw = _unpack_graph_arrays(
        n_nodes=n_nodes,
        row_ptr=row_ptr,
        dst=dst,
        weights=weights,
        input_nodes=input_nodes,
        output_nodes=output_nodes,
        node_thresh=node_thresh,
        graph=graph,
    )

    inp_f = np.nan_to_num(np.asarray(inputs, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if inp_f.ndim != 2 or inp_f.shape[1] != inp_idx.size:
        raise ValueError(f"Expected inputs shape (n_steps, {inp_idx.size}), got {inp_f.shape}")

    w_f = np.nan_to_num(np.asarray(w_raw, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0) * float(weight_scale)
    if nt_raw is None:
        thresh_f = np.full((n_n,), p.v_thresh, dtype=np.float64)
    else:
        thresh_f = np.nan_to_num(np.asarray(nt_raw, dtype=np.float64), nan=p.v_thresh, posinf=p.v_thresh, neginf=p.v_thresh)

    csr_exc = sparse.csr_matrix((np.maximum(w_f, 0.0), ds.astype(np.int32), rp.astype(np.int32)), shape=(n_n, n_n))
    csr_inh = sparse.csr_matrix((np.maximum(-w_f, 0.0), ds.astype(np.int32), rp.astype(np.int32)), shape=(n_n, n_n))

    alpha_m = math.exp(-p.dt_ms / p.tau_m_ms)
    alpha_exc = math.exp(-p.dt_ms / p.tau_exc_ms)
    alpha_inh = math.exp(-p.dt_ms / p.tau_inh_ms)
    one_minus_alpha_m = 1.0 - alpha_m
    refrac_steps = int(round(p.refractory_ms / p.dt_ms))

    n_steps = int(inp_f.shape[0])
    ring_len = int(p.delay_steps) + 1
    ring_exc = np.zeros((ring_len, n_n), dtype=np.float64)
    ring_inh = np.zeros((ring_len, n_n), dtype=np.float64)

    v = np.full((n_n,), p.v_rest, dtype=np.float64)
    g_exc = np.zeros((n_n,), dtype=np.float64)
    g_inh = np.zeros((n_n,), dtype=np.float64)
    refrac_rem = np.zeros((n_n,), dtype=np.int64)

    win = int(p.readout_window_steps)
    out_hist = np.zeros((win,), dtype=np.int64) if win > 0 else None
    win_sum = 0
    max_win_spikes = 0
    total_spikes = 0
    output_spikes = 0
    first_alert_step = -1
    decision = 0
    trace = np.zeros((n_steps,), dtype=np.int32) if record_trace else None

    for t in range(n_steps):
        cur_slot = t % ring_len
        tgt_slot = (t + p.delay_steps) % ring_len

        delayed_exc = ring_exc[cur_slot].copy()
        delayed_inh = ring_inh[cur_slot].copy()
        ring_exc[cur_slot].fill(0.0)
        ring_inh[cur_slot].fill(0.0)

        g_exc = g_exc * alpha_exc + delayed_exc
        g_inh = g_inh * alpha_inh + delayed_inh

        node_inp = np.zeros((n_n,), dtype=np.float64)
        if inp_idx.size > 0:
            np.add.at(node_inp, inp_idx, inp_f[t])
        i_syn = g_exc - g_inh + node_inp * p.input_scale

        in_refrac = refrac_rem > 0
        refrac_rem = np.where(in_refrac, refrac_rem - 1, refrac_rem)
        v_integrated = v + (p.v_rest + i_syn - v) * one_minus_alpha_m
        v = np.where(in_refrac, p.v_reset, v_integrated)

        spiked = v >= thresh_f
        if np.any(spiked):
            total_spikes += int(np.sum(spiked))
            v[spiked] = p.v_reset
            refrac_rem[spiked] = refrac_steps

            spk_vec = spiked.astype(np.float64)
            ring_exc[tgt_slot] += spk_vec @ csr_exc
            ring_inh[tgt_slot] += spk_vec @ csr_inh

            step_out = int(np.sum(spiked[out_idx])) if out_idx.size > 0 else 0
        else:
            step_out = 0

        output_spikes += step_out
        if trace is not None:
            trace[t] = step_out

        if out_hist is not None:
            h_idx = t % win
            win_sum -= int(out_hist[h_idx])
            out_hist[h_idx] = step_out
            win_sum += step_out
        else:
            win_sum += step_out

        if win_sum > max_win_spikes:
            max_win_spikes = win_sum
        if win_sum >= p.k_readout and first_alert_step < 0:
            first_alert_step = t
            decision = 1

    return LIFResult(
        decision=decision,
        output_spikes=output_spikes,
        max_window_spikes=max_win_spikes,
        total_spikes=total_spikes,
        saturation_count=0,
        first_alert_step=first_alert_step,
        n_steps=n_steps,
        output_spike_trace=trace,
    )
