"""12-recipe deterministic grid search on calibration only with explicit rejection logging."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from mosca.artifacts import write_jsonl
from mosca.factory.export import run_native_kernel, write_graph_v1, write_inputs_v1
from mosca.factory.lif import (
    LIFParams,
    LIFResult,
    _unpack_graph_arrays,
    simulate_lif_fixed,
    simulate_lif_float,
)
from mosca.metrics import binary_classification_metrics

REJECTION_REASONS: tuple[str, ...] = (
    "coverage",
    "silence_or_saturation",
    "threshold",
    "ram",
    "parity",
    "domain",
)


@dataclass
class RecipeCandidate:
    recipe_id: str
    k_readout: int
    scale_multiplier: float
    weight_scale: float
    q_shift: int
    accepted: bool
    rejection_reasons: list[str] = field(default_factory=list)
    balanced_accuracy: float | None = None
    recall: float | None = None
    fpr: float | None = None
    auprc: float | None = None
    auroc: float | None = None
    mean_total_spikes: float = 0.0
    mean_output_spikes: float = 0.0
    max_window_spikes_observed: int = 0
    total_saturation_count: int = 0
    float_fixed_agreement: float | None = None
    used_q9_fallback: bool = False
    backend: str = "python_fixed"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RecipeSearchResult:
    selected: RecipeCandidate | None
    candidates: list[RecipeCandidate]
    base_scale: float
    fallback_selected: RecipeCandidate | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_scale": float(self.base_scale),
            "selected": self.selected.to_dict() if self.selected is not None else None,
            "fallback_selected": self.fallback_selected.to_dict() if self.fallback_selected is not None else None,
            "candidates": [c.to_dict() for c in self.candidates],
        }


def compute_base_weight_scale(weights: np.ndarray) -> float:
    """Unsupervised (label-blind) base weight scaling from graph edge magnitudes."""
    w = np.abs(np.asarray(weights, dtype=np.float64))
    nz = w[w > 0.0]
    if nz.size == 0:
        return 1.0
    med = float(np.median(nz))
    if not math.isfinite(med) or med <= 0.0:
        return 1.0
    # Normalized fixture weights (~0.3-0.8) stay at 1.0; large raw FlyWire synapse counts scale down.
    if med <= 2.0:
        return 1.0
    return float(0.5 / med)


def _estimate_workspace_bytes(n_nodes: int, delay_steps: int, n_steps: int, n_inputs: int) -> int:
    ring_len = delay_steps + 1
    ws_bytes = n_nodes * (4 * 4 + 1 + 8 * 3 + 8 * 2 * ring_len)
    inp_bytes = n_steps * n_inputs * 4
    return int(ws_bytes + inp_bytes)


def _evaluate_clips_fixed(
    clips_steps: Sequence[np.ndarray],
    *,
    params: LIFParams,
    weight_scale: float,
    graph_kwargs: dict[str, Any],
    native_bin_path: Path | str | None = None,
    work_dir: Path | str | None = None,
    recipe_id: str = "recipe",
) -> tuple[list[LIFResult], str]:
    if native_bin_path is not None and work_dir is not None and len(clips_steps) > 0:
        wdir = Path(work_dir)
        wdir.mkdir(parents=True, exist_ok=True)
        g_path = wdir / f"{recipe_id}_q{params.q_shift}.gv1"
        i_path = wdir / f"{recipe_id}_q{params.q_shift}.iv1"
        write_graph_v1(g_path, params=params, weight_scale=weight_scale, **graph_kwargs)
        batch_arr = np.stack([np.asarray(c, dtype=np.float32) for c in clips_steps], axis=0)
        write_inputs_v1(i_path, batch_arr, q_shift=params.q_shift)
        raw = run_native_kernel(native_bin_path, g_path, i_path)
        n_steps = int(raw["n_steps"])
        results = [
            LIFResult(
                decision=int(c["decision"]),
                output_spikes=int(c["output_spikes"]),
                max_window_spikes=int(c["max_window_spikes"]),
                total_spikes=int(c["total_spikes"]),
                saturation_count=int(c["saturation_count"]),
                first_alert_step=int(c["first_alert_step"]),
                n_steps=n_steps,
            )
            for c in raw["clips"]
        ]
        return results, "c99"

    results = [
        simulate_lif_fixed(c, params=params, weight_scale=weight_scale, **graph_kwargs)
        for c in clips_steps
    ]
    return results, "python_fixed"


def evaluate_recipe_grid(
    clips_steps: Sequence[np.ndarray],
    y_true: Sequence[int | bool],
    *,
    base_params: LIFParams | None = None,
    base_weight_scale: float | None = None,
    k_readout_values: Sequence[int] = (1, 3, 5, 10),
    weight_scale_multipliers: Sequence[float] = (0.5, 1.0, 2.0),
    n_nodes: int | None = None,
    row_ptr: np.ndarray | None = None,
    dst: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    input_nodes: np.ndarray | None = None,
    output_nodes: np.ndarray | None = None,
    node_thresh: np.ndarray | None = None,
    graph: Any = None,
    recipes_jsonl_path: Path | str | None = None,
    native_bin_path: Path | str | None = None,
    work_dir: Path | str | None = None,
    check_float_parity: bool = False,
    min_ba: float = 0.55,
    max_ram_bytes: int = 1024 * 1024 * 1024,
) -> RecipeSearchResult:
    """Evaluate the 12-recipe `(k_readout x weight_scale)` grid strictly on calibration data."""
    p0 = base_params or LIFParams()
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
    graph_kwargs: dict[str, Any] = {
        "n_nodes": n_n,
        "row_ptr": rp,
        "dst": ds,
        "weights": w_raw,
        "input_nodes": inp_idx,
        "output_nodes": out_idx,
        "node_thresh": nt_raw,
    }

    b_scale = float(base_weight_scale) if base_weight_scale is not None else compute_base_weight_scale(w_raw)
    yt = [int(y) for y in y_true]
    if len(clips_steps) != len(yt):
        raise ValueError(f"clips_steps length {len(clips_steps)} != y_true length {len(yt)}")

    candidates: list[RecipeCandidate] = []

    for k_val in k_readout_values:
        for mult in weight_scale_multipliers:
            k_int = int(k_val)
            m_flt = float(mult)
            w_scale = b_scale * m_flt
            recipe_id = f"k{k_int}_s{m_flt:.2f}"
            reasons: list[str] = []

            # Domain validation
            try:
                p_cand = LIFParams(
                    dt_ms=p0.dt_ms,
                    tau_m_ms=p0.tau_m_ms,
                    tau_exc_ms=p0.tau_exc_ms,
                    tau_inh_ms=p0.tau_inh_ms,
                    v_rest=p0.v_rest,
                    v_thresh=p0.v_thresh,
                    v_reset=p0.v_reset,
                    input_scale=p0.input_scale,
                    refractory_ms=p0.refractory_ms,
                    delay_steps=p0.delay_steps,
                    readout_window_steps=p0.readout_window_steps,
                    k_readout=k_int,
                    q_shift=p0.q_shift,
                    clamp_limit_shift=p0.clamp_limit_shift,
                )
                p_cand.validate()
                if k_int < 1 or not math.isfinite(w_scale) or w_scale <= 0.0:
                    reasons.append("domain")
            except ValueError:
                reasons.append("domain")
                candidates.append(
                    RecipeCandidate(
                        recipe_id=recipe_id,
                        k_readout=k_int,
                        scale_multiplier=m_flt,
                        weight_scale=w_scale,
                        q_shift=p0.q_shift,
                        accepted=False,
                        rejection_reasons=reasons,
                    )
                )
                continue

            if len(clips_steps) == 0:
                reasons.append("coverage")
                candidates.append(
                    RecipeCandidate(
                        recipe_id=recipe_id,
                        k_readout=k_int,
                        scale_multiplier=m_flt,
                        weight_scale=w_scale,
                        q_shift=p_cand.q_shift,
                        accepted=False,
                        rejection_reasons=reasons,
                    )
                )
                continue

            n_steps_sample = int(np.asarray(clips_steps[0]).shape[0])
            est_ram = _estimate_workspace_bytes(n_n, p_cand.delay_steps, n_steps_sample, int(inp_idx.size))
            if est_ram > max_ram_bytes:
                reasons.append("ram")
                candidates.append(
                    RecipeCandidate(
                        recipe_id=recipe_id,
                        k_readout=k_int,
                        scale_multiplier=m_flt,
                        weight_scale=w_scale,
                        q_shift=p_cand.q_shift,
                        accepted=False,
                        rejection_reasons=reasons,
                    )
                )
                continue

            # Run Q10 first; fallback to Q9 if saturation occurs
            used_q9 = False
            res_list, backend = _evaluate_clips_fixed(
                clips_steps,
                params=p_cand,
                weight_scale=w_scale,
                graph_kwargs=graph_kwargs,
                native_bin_path=native_bin_path,
                work_dir=work_dir,
                recipe_id=recipe_id,
            )
            sat_sum = int(sum(r.saturation_count for r in res_list))
            if sat_sum > 0 and p_cand.q_shift > 9:
                p_q9 = LIFParams(
                    dt_ms=p_cand.dt_ms,
                    tau_m_ms=p_cand.tau_m_ms,
                    tau_exc_ms=p_cand.tau_exc_ms,
                    tau_inh_ms=p_cand.tau_inh_ms,
                    v_rest=p_cand.v_rest,
                    v_thresh=p_cand.v_thresh,
                    v_reset=p_cand.v_reset,
                    input_scale=p_cand.input_scale,
                    refractory_ms=p_cand.refractory_ms,
                    delay_steps=p_cand.delay_steps,
                    readout_window_steps=p_cand.readout_window_steps,
                    k_readout=p_cand.k_readout,
                    q_shift=9,
                    clamp_limit_shift=p_cand.clamp_limit_shift,
                )
                res_q9, backend = _evaluate_clips_fixed(
                    clips_steps,
                    params=p_q9,
                    weight_scale=w_scale,
                    graph_kwargs=graph_kwargs,
                    native_bin_path=native_bin_path,
                    work_dir=work_dir,
                    recipe_id=recipe_id,
                )
                sat_q9 = int(sum(r.saturation_count for r in res_q9))
                if sat_q9 < sat_sum:
                    res_list = res_q9
                    p_cand = p_q9
                    sat_sum = sat_q9
                    used_q9 = True

            y_pred = [r.decision for r in res_list]
            y_score = [float(r.max_window_spikes) + 0.01 * float(r.output_spikes) for r in res_list]
            metrics = binary_classification_metrics(yt, y_pred, y_score)

            mean_total = float(np.mean([r.total_spikes for r in res_list]))
            mean_out = float(np.mean([r.output_spikes for r in res_list]))
            max_win = int(max(r.max_window_spikes for r in res_list))

            if metrics["balanced_accuracy"] is None:
                reasons.append("coverage")

            # Silence or saturation checks
            if sat_sum > 0 or mean_total <= 0.0 or max_win == 0:
                reasons.append("silence_or_saturation")
            elif metrics["recall"] == 1.0 and metrics["fpr"] == 1.0:
                reasons.append("silence_or_saturation")

            # Threshold reachability & minimum discrimination
            if max_win < k_int or (metrics["balanced_accuracy"] is not None and metrics["balanced_accuracy"] < min_ba):
                reasons.append("threshold")

            float_agree: float | None = None
            if check_float_parity:
                float_res = [
                    simulate_lif_float(c, params=p_cand, weight_scale=w_scale, **graph_kwargs)
                    for c in clips_steps
                ]
                matches = sum(int(rf.decision == rq.decision) for rf, rq in zip(float_res, res_list))
                float_agree = float(matches / len(res_list))
                if float_agree < 0.95:
                    reasons.append("parity")

            accepted = len(reasons) == 0
            candidates.append(
                RecipeCandidate(
                    recipe_id=recipe_id,
                    k_readout=k_int,
                    scale_multiplier=m_flt,
                    weight_scale=w_scale,
                    q_shift=p_cand.q_shift,
                    accepted=accepted,
                    rejection_reasons=reasons,
                    balanced_accuracy=metrics["balanced_accuracy"],
                    recall=metrics["recall"],
                    fpr=metrics["fpr"],
                    auprc=metrics["auprc"],
                    auroc=metrics["auroc"],
                    mean_total_spikes=mean_total,
                    mean_output_spikes=mean_out,
                    max_window_spikes_observed=max_win,
                    total_saturation_count=sat_sum,
                    float_fixed_agreement=float_agree,
                    used_q9_fallback=used_q9,
                    backend=backend,
                )
            )

    if recipes_jsonl_path is not None:
        write_jsonl(recipes_jsonl_path, [c.to_dict() for c in candidates])

    def _sort_key(c: RecipeCandidate) -> tuple[float, float, float, int]:
        ba = c.balanced_accuracy if c.balanced_accuracy is not None else -1.0
        return (
            -float(ba),
            float(c.mean_total_spikes),
            abs(float(c.scale_multiplier) - 1.0),
            int(c.k_readout),
        )

    accepted_cands = [c for c in candidates if c.accepted]
    selected = min(accepted_cands, key=_sort_key) if accepted_cands else None
    fallback = min(candidates, key=_sort_key) if candidates else None
    return RecipeSearchResult(
        selected=selected,
        candidates=candidates,
        base_scale=b_scale,
        fallback_selected=fallback,
    )
