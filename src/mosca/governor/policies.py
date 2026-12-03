"""MBPolicy (float64 reference & Q10/Q9 fixed-point CSR) and calibrated governor baselines."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import sparse

import mosca.data.normalize  # noqa: F401  (avoids circular import in mosca.graphs)
from mosca.artifacts import ActionEvent, ControlChecks, DecisionEvent
from mosca.graphs.controls import rewire_directed_stratified, validate_control_graph
from mosca.graphs.csr import CSRGraph, build_csr_from_bundle, build_csr_from_edges
from mosca.graphs.schema import GraphBundle
from mosca.governor.schema import (
    EVENT_FEATURE_DIM,
    ActionEventEncoder,
    normalize_params_signature,
)
from mosca.seeds import rng_from_seed

CLAMP32_MIN: int = -(1 << 30)
CLAMP32_MAX: int = (1 << 30) - 1


def q_mul_trunc(a: int, b: int, q_shift: int) -> int:
    """Portable truncation toward zero matching SPEC §4.2 C99 semantics."""
    x = int(a) * int(b)
    if x >= 0:
        return x >> q_shift
    return -((-x) >> q_shift)


def q_mul_trunc_array(a: np.ndarray | int, b: np.ndarray | int, q_shift: int) -> np.ndarray:
    """Vectorized int64 fixed-point multiply with truncation toward zero."""
    x = np.asarray(a, dtype=np.int64) * np.asarray(b, dtype=np.int64)
    return np.where(x >= 0, x >> q_shift, -((-x) >> q_shift))


def _clamp32_scalar(val: int) -> tuple[int, int]:
    if val < CLAMP32_MIN:
        return CLAMP32_MIN, 1
    if val > CLAMP32_MAX:
        return CLAMP32_MAX, 1
    return int(val), 0


def _clamp32_array(arr: np.ndarray) -> tuple[np.ndarray, int]:
    a = np.asarray(arr, dtype=np.int64)
    sat = int(np.sum((a < CLAMP32_MIN) | (a > CLAMP32_MAX)))
    clamped = np.clip(a, CLAMP32_MIN, CLAMP32_MAX).astype(np.int64)
    return clamped, sat


def _extract_progress_signal(event: ActionEvent | Mapping[str, Any]) -> float:
    """Extract causal progress signal in [0, 1] strictly from observable_delta."""
    raw = event.observable_delta if isinstance(event, ActionEvent) else event.get("observable_delta")
    if raw is None:
        return 0.0
    try:
        d = float(raw)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(d) or d <= 0.025:
        return 0.0
    return float(min(1.0, max(0.25, d * 2.5)))


@dataclass(frozen=True)
class MBPolicyConfig:
    active_fraction: float = 0.10
    habituation_decay: float = 0.80
    progress_recovery: float = 0.25
    h_min: float = 0.05
    pause_threshold: float = 0.55
    review_novelty_threshold: float = 0.99
    q_shift: int = 10
    q_fallback_shift: int = 9
    use_apl: bool = True
    use_habituation: bool = True
    use_progress: bool = True
    seed: int = 20261203
    enable_review_novelty: bool = True


@dataclass
class _MBSessionState:
    h_float: np.ndarray
    h_q: np.ndarray
    prev_event: ActionEvent | None = None
    last_seq: int = -1
    state_epoch: int = 0
    step_count: int = 0
    seen_task_families: set[str] = field(default_factory=set)

    def memory_bytes(self) -> int:
        return int(self.h_q.nbytes + 128)


class MBPolicy:
    """Mushroom Body (PN -> KC -> APL -> MBON) governor policy in float64 or deterministic Q10/Q9 CSR."""

    def __init__(
        self,
        csr: CSRGraph,
        *,
        encoder: ActionEventEncoder | None = None,
        config: MBPolicyConfig | None = None,
        quantized: bool = False,
        name: str = "mb_policy",
    ) -> None:
        self.csr = csr
        self.encoder = encoder or ActionEventEncoder()
        self.config = config or MBPolicyConfig()
        self.quantized = bool(quantized)
        self.name = name

        # Partition node roles
        pn_idx = [i for i, r in enumerate(csr.node_roles) if r == "pn"]
        if not pn_idx:
            pn_idx = [int(x) for x in csr.input_nodes.tolist()]
        kc_idx = [i for i, r in enumerate(csr.node_roles) if r == "kc"]
        mbon_idx = [i for i, r in enumerate(csr.node_roles) if r == "mbon"]
        if not mbon_idx:
            mbon_idx = [int(x) for x in csr.output_nodes.tolist()]

        if not pn_idx or not kc_idx:
            raise ValueError(f"CSRGraph {csr.name} lacks PN ({len(pn_idx)}) or KC ({len(kc_idx)}) nodes")

        self.pn_indices = np.asarray(pn_idx, dtype=np.int64)
        self.kc_indices = np.asarray(kc_idx, dtype=np.int64)
        self.mbon_indices = np.asarray(mbon_idx, dtype=np.int64)
        self.n_pn = len(self.pn_indices)
        self.n_kc = len(self.kc_indices)
        self.n_mbon = len(self.mbon_indices)

        pn_map = {g: loc for loc, g in enumerate(self.pn_indices.tolist())}
        kc_map = {g: loc for loc, g in enumerate(self.kc_indices.tolist())}
        mbon_set = set(self.mbon_indices.tolist())

        # Extract PN -> KC sparse matrix (shape: n_kc x n_pn) and KC -> MBON readout weights (shape: n_kc)
        rows_pk: list[int] = []
        cols_pk: list[int] = []
        vals_pk: list[float] = []
        mbon_w = np.zeros(self.n_kc, dtype=np.float64)

        for u in range(csr.n_nodes):
            s = int(csr.row_ptr[u])
            e = int(csr.row_ptr[u + 1])
            for idx in range(s, e):
                v = int(csr.dst[idx])
                w = float(csr.weights[idx]) * float(csr.signs[idx])
                if u in pn_map and v in kc_map:
                    rows_pk.append(kc_map[v])
                    cols_pk.append(pn_map[u])
                    vals_pk.append(max(0.0, abs(w)) if int(csr.signs[idx]) >= 0 else -abs(w))
                elif u in kc_map and v in mbon_set:
                    mbon_w[kc_map[u]] += abs(float(csr.weights[idx]))

        mat = sparse.csr_matrix(
            (np.asarray(vals_pk, dtype=np.float64), (rows_pk, cols_pk)),
            shape=(self.n_kc, self.n_pn),
        )
        mat.sum_duplicates()
        mat.sort_indices()

        # Global row-sum median normalization so topological structure & relative weights stay intact
        row_l1 = np.asarray(np.abs(mat).sum(axis=1)).ravel()
        nz_rows = row_l1[row_l1 > 0.0]
        scale = 1.0 / float(np.median(nz_rows)) if nz_rows.size > 0 else 1.0
        self.w_pn_kc = (mat * scale).tocsr()

        m_nz = mbon_w[mbon_w > 0.0]
        m_scale = 1.0 / float(np.median(m_nz)) if m_nz.size > 0 else 1.0
        self.mbon_w = mbon_w * m_scale
        # If no KC->MBON edges exist at all (e.g., degraded graph), keep zero so mute graph is detected!
        self.has_mbon_path = bool(np.sum(self.mbon_w) > 0.0)

        # Deterministic fixed PN projection P (n_pn x 64)
        rng = rng_from_seed(self.config.seed)
        proj = rng.choice([-1.0, 0.0, 1.0], size=(self.n_pn, EVENT_FEATURE_DIM), p=[0.25, 0.50, 0.25])
        # Zero out direct progress-bin columns in PN projection so PN/KC encodes action/state pattern
        # while progress recovery drives the dopaminergic/modulatory recovery term cleanly
        proj[:, 52:62] = 0.0
        row_norms = np.linalg.norm(proj, axis=1, keepdims=True)
        row_norms = np.where(row_norms > 0.0, row_norms, 1.0)
        self.pn_proj = (proj / row_norms).astype(np.float64)

        self.k_active = max(1, int(round(self.config.active_fraction * self.n_kc)))

        # Quantize parameters into Q10 / Q9 CSR representation
        self.q_shift = int(self.config.q_shift)
        self._init_quantized_arrays(self.q_shift)

        self.saturation_count = 0
        self.used_q9_fallback = False
        self._sessions: dict[str, _MBSessionState] = {}

    def _init_quantized_arrays(self, q_shift: int) -> None:
        self.q_shift = int(q_shift)
        q_scale = 1 << self.q_shift
        self.q_scale = q_scale
        self.pn_proj_q = np.rint(self.pn_proj * q_scale).astype(np.int64)
        self.w_indptr_q = self.w_pn_kc.indptr.astype(np.uint32)
        self.w_indices_q = self.w_pn_kc.indices.astype(np.uint32)
        self.w_data_q = np.rint(self.w_pn_kc.data * q_scale).astype(np.int32)
        self.w_pn_kc_q = sparse.csr_matrix(
            (self.w_data_q.astype(np.int64), self.w_indices_q.astype(np.int32), self.w_indptr_q.astype(np.int32)),
            shape=(self.n_kc, self.n_pn),
        )
        self.mbon_w_q = np.rint(self.mbon_w * q_scale).astype(np.int32)
        self.decay_q = int(round(self.config.habituation_decay * q_scale))
        self.h_min_q = max(1, int(round(self.config.h_min * q_scale)))
        self.recovery_q = int(round(self.config.progress_recovery * q_scale))
        self.recovery_half_q = int(round(0.5 * self.config.progress_recovery * q_scale))
        self.pause_thresh_q = int(round(self.config.pause_threshold * q_scale))

    def switch_to_q9(self) -> None:
        self._init_quantized_arrays(self.config.q_fallback_shift)
        self.used_q9_fallback = True
        self._sessions.clear()

    def graph_csr_bytes(self) -> int:
        return int(
            self.w_indptr_q.nbytes
            + self.w_indices_q.nbytes
            + self.w_data_q.nbytes
            + self.mbon_w_q.nbytes
            + self.pn_proj_q.astype(np.int32).nbytes
        )

    def session_memory_bytes(self, session_id: str | None = None) -> int:
        if session_id is not None:
            st = self._sessions.get(session_id)
            return st.memory_bytes() if st is not None else 0
        return sum(st.memory_bytes() for st in self._sessions.values())

    def per_session_footprint_bytes(self) -> int:
        return int(self.n_kc * np.dtype(np.int32).itemsize + 128)

    def _get_or_create_session(self, session_id: str) -> _MBSessionState:
        st = self._sessions.get(session_id)
        if st is None:
            st = _MBSessionState(
                h_float=np.ones(self.n_kc, dtype=np.float64),
                h_q=np.full(self.n_kc, self.q_scale, dtype=np.int32),
            )
            self._sessions[session_id] = st
        return st

    def reset_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def export_session_snapshot(self, session_id: str) -> dict[str, Any]:
        st = self._get_or_create_session(session_id)
        return {
            "session_id": session_id,
            "state_epoch": st.state_epoch,
            "last_seq": st.last_seq,
            "step_count": st.step_count,
            "h_float": st.h_float.tolist(),
            "h_q": st.h_q.tolist(),
            "prev_event": st.prev_event.to_dict() if st.prev_event is not None else None,
            "seen_task_families": sorted(st.seen_task_families),
        }

    def restore_session_snapshot(self, snap: Mapping[str, Any]) -> None:
        sid = str(snap["session_id"])
        prev_raw = snap.get("prev_event")
        prev_ev = ActionEvent.from_dict(prev_raw) if isinstance(prev_raw, Mapping) else None
        st = _MBSessionState(
            h_float=np.asarray(snap["h_float"], dtype=np.float64),
            h_q=np.asarray(snap["h_q"], dtype=np.int32),
            prev_event=prev_ev,
            last_seq=int(snap["last_seq"]),
            state_epoch=int(snap["state_epoch"]),
            step_count=int(snap["step_count"]),
            seen_task_families=set(snap.get("seen_task_families") or ()),
        )
        self._sessions[sid] = st

    def _select_active_kcs_float(self, kc_drive: np.ndarray) -> np.ndarray:
        pos_idx = np.nonzero(kc_drive > 0.0)[0]
        if pos_idx.size == 0:
            return np.zeros(0, dtype=np.int64)
        if not self.config.use_apl or pos_idx.size <= self.k_active:
            return pos_idx.astype(np.int64)
        vals = kc_drive[pos_idx]
        kth_neg = float(np.partition(-vals, self.k_active - 1)[self.k_active - 1])
        kth_val = -kth_neg
        gt = pos_idx[vals > kth_val]
        if gt.size == self.k_active:
            return gt.astype(np.int64)
        need = self.k_active - gt.size
        eq = pos_idx[vals == kth_val][:need]
        return np.sort(np.concatenate([gt, eq])).astype(np.int64)

    def _select_active_kcs_quantized(self, kc_drive_q: np.ndarray) -> np.ndarray:
        pos_idx = np.nonzero(kc_drive_q > 0)[0]
        if pos_idx.size == 0:
            return np.zeros(0, dtype=np.int64)
        if not self.config.use_apl or pos_idx.size <= self.k_active:
            return pos_idx.astype(np.int64)
        vals = kc_drive_q[pos_idx]
        kth_neg = int(np.partition(-vals, self.k_active - 1)[self.k_active - 1])
        kth_val = -kth_neg
        gt = pos_idx[vals > kth_val]
        if gt.size == self.k_active:
            return gt.astype(np.int64)
        need = self.k_active - gt.size
        eq = pos_idx[vals == kth_val][:need]
        return np.sort(np.concatenate([gt, eq])).astype(np.int64)

    def step_with_score(self, event: ActionEvent | Mapping[str, Any]) -> tuple[DecisionEvent, float]:
        """Advance session by one ActionEvent and return `(DecisionEvent, stall_score)`."""
        ev = event if isinstance(event, ActionEvent) else ActionEvent.from_dict(dict(event))
        st = self._get_or_create_session(ev.session_id)

        x_t = self.encoder.encode(ev, prev_event=st.prev_event)
        prog = _extract_progress_signal(ev)
        tf_norm = str(ev.task_family or "").strip().lower()
        is_unseen_tf = bool(tf_norm) and (tf_norm not in st.seen_task_families) and st.step_count > 0

        if self.quantized:
            x_q = np.rint(x_t.astype(np.float64) * self.q_scale).astype(np.int64)
            pn_raw_q = q_mul_trunc_array(self.pn_proj_q @ x_q, 1, self.q_shift)
            pn_act_q, s1 = _clamp32_array(np.maximum(0, pn_raw_q))
            kc_raw_q = q_mul_trunc_array(self.w_pn_kc_q @ pn_act_q, 1, self.q_shift)
            kc_drive_q, s2 = _clamp32_array(kc_raw_q)
            self.saturation_count += s1 + s2

            active = self._select_active_kcs_quantized(kc_drive_q)
            if active.size == 0 or not self.has_mbon_path:
                novelty_q = self.q_scale
            else:
                w_act = self.mbon_w_q[active].astype(np.int64)
                den = int(np.sum(w_act))
                if den <= 0:
                    novelty_q = self.q_scale
                else:
                    num = int(np.sum(w_act * st.h_q[active].astype(np.int64)))
                    novelty_q = int(num // den)
            novelty = float(novelty_q) / float(self.q_scale)
            stall_score = 1.0 - novelty

            # Update h_q
            if self.config.use_progress and prog > 0.0:
                prog_q = int(round(prog * self.q_scale))
                r_act_q = q_mul_trunc(self.recovery_q, prog_q, self.q_shift)
                r_glob_q = q_mul_trunc(self.recovery_half_q, prog_q, self.q_shift)
                h_cur = st.h_q.astype(np.int64)
                h_new = np.minimum(
                    self.q_scale,
                    h_cur + q_mul_trunc_array(self.q_scale - h_cur, r_glob_q, self.q_shift),
                )
                if active.size > 0:
                    h_act = h_new[active]
                    h_new[active] = np.minimum(
                        self.q_scale,
                        h_act + q_mul_trunc_array(self.q_scale - h_act, r_act_q, self.q_shift),
                    )
                st.h_q = np.clip(h_new, self.h_min_q, self.q_scale).astype(np.int32)
            elif self.config.use_habituation and active.size > 0:
                h_act = st.h_q[active].astype(np.int64)
                st.h_q[active] = np.maximum(
                    self.h_min_q,
                    q_mul_trunc_array(h_act, self.decay_q, self.q_shift),
                ).astype(np.int32)
        else:
            pn_act = np.maximum(0.0, self.pn_proj @ x_t.astype(np.float64))
            kc_drive = np.asarray(self.w_pn_kc @ pn_act).ravel()
            active = self._select_active_kcs_float(kc_drive)
            if active.size == 0 or not self.has_mbon_path:
                novelty = 1.0
            else:
                w_act = self.mbon_w[active]
                den_f = float(np.sum(w_act))
                if den_f <= 0.0:
                    novelty = 1.0
                else:
                    novelty = float(np.sum(w_act * st.h_float[active]) / den_f)
            stall_score = 1.0 - novelty

            if self.config.use_progress and prog > 0.0:
                r_act = self.config.progress_recovery * prog
                r_glob = 0.5 * self.config.progress_recovery * prog
                st.h_float = np.minimum(1.0, st.h_float + r_glob * (1.0 - st.h_float))
                if active.size > 0:
                    st.h_float[active] = np.minimum(1.0, st.h_float[active] + r_act * (1.0 - st.h_float[active]))
                st.h_float = np.clip(st.h_float, self.config.h_min, 1.0)
            elif self.config.use_habituation and active.size > 0:
                st.h_float[active] = np.maximum(
                    self.config.h_min,
                    st.h_float[active] * self.config.habituation_decay,
                )

        if tf_norm:
            st.seen_task_families.add(tf_norm)
        st.prev_event = ev
        st.last_seq = ev.seq
        st.step_count += 1
        st.state_epoch += 1

        if stall_score >= self.config.pause_threshold:
            decision = "PAUSE_LOOP"
            reason = "mb_habituation_stall"
        elif self.config.enable_review_novelty and is_unseen_tf and novelty >= self.config.review_novelty_threshold:
            decision = "REVIEW_NOVELTY"
            reason = "unseen_task_family_novelty"
        else:
            decision = "CONTINUE"
            reason = "progress_or_novel_state"

        dec_ev = DecisionEvent(
            session_id=ev.session_id,
            seq=ev.seq,
            decision=decision,
            reason=reason,
            readout=round(stall_score, 6),
            novelty_score=round(novelty, 6),
            state_epoch=st.state_epoch,
            latency_ns=0,
        )
        return dec_ev, float(stall_score)

    def step(self, event: ActionEvent | Mapping[str, Any]) -> DecisionEvent:
        dec, _ = self.step_with_score(event)
        return dec


# =============================================================================
# Baselines (all receive identical causal ActionEvent / encoded float32[64])
# =============================================================================


class BaseBaselinePolicy:
    name: str = "baseline"

    def __init__(self, *, threshold: float = 0.5, name: str = "baseline") -> None:
        self.threshold = float(threshold)
        self.name = name

    def reset_session(self, session_id: str) -> None:
        raise NotImplementedError

    def step_with_score(self, event: ActionEvent | Mapping[str, Any]) -> tuple[DecisionEvent, float]:
        raise NotImplementedError

    def step(self, event: ActionEvent | Mapping[str, Any]) -> DecisionEvent:
        dec, _ = self.step_with_score(event)
        return dec


class ExactStateCounterPolicy(BaseBaselinePolicy):
    """Counts exact repetitions of raw `(action_type, params_signature, prev_state_hash, prev_error_family)`."""

    def __init__(self, *, threshold: float = 0.75, name: str = "exact_state_counter") -> None:
        super().__init__(threshold=threshold, name=name)
        self._sessions: dict[str, dict[str, Any]] = {}

    def reset_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def step_with_score(self, event: ActionEvent | Mapping[str, Any]) -> tuple[DecisionEvent, float]:
        ev = event if isinstance(event, ActionEvent) else ActionEvent.from_dict(dict(event))
        st = self._sessions.setdefault(ev.session_id, {"counts": {}, "epoch": 0})
        prog = _extract_progress_signal(ev)
        key = (ev.action_type, ev.params_signature, ev.prev_state_hash, ev.prev_error_family)
        if prog > 0.0:
            st["counts"].clear()
            cnt = 0
        else:
            cnt = int(st["counts"].get(key, 0)) + 1
            st["counts"][key] = cnt
        st["epoch"] += 1
        score = 0.0 if cnt <= 1 else float(1.0 - 1.0 / float(cnt))
        dec = "PAUSE_LOOP" if score >= self.threshold else "CONTINUE"
        return (
            DecisionEvent(
                session_id=ev.session_id,
                seq=ev.seq,
                decision=dec,
                reason="exact_state_repeat" if dec == "PAUSE_LOOP" else "below_threshold",
                readout=round(score, 6),
                novelty_score=round(1.0 - score, 6),
                state_epoch=st["epoch"],
                latency_ns=0,
            ),
            score,
        )


class CycleDetectorKPolicy(BaseBaselinePolicy):
    """Detects exact repeating cycles of orders `1..k_max` (`k_max=4`) on normalized action/state tokens."""

    def __init__(self, *, k_max: int = 4, threshold: float = 0.5, name: str = "cycle_detector_k") -> None:
        super().__init__(threshold=threshold, name=name)
        self.k_max = int(k_max)
        self._sessions: dict[str, dict[str, Any]] = {}

    def reset_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def step_with_score(self, event: ActionEvent | Mapping[str, Any]) -> tuple[DecisionEvent, float]:
        ev = event if isinstance(event, ActionEvent) else ActionEvent.from_dict(dict(event))
        st = self._sessions.setdefault(ev.session_id, {"hist": [], "repeats": 0, "epoch": 0})
        prog = _extract_progress_signal(ev)
        tok = (ev.action_type, normalize_params_signature(ev.params_signature), ev.prev_state_hash)
        if prog > 0.0:
            st["hist"].clear()
            st["repeats"] = 0
        else:
            st["hist"].append(tok)
            h = st["hist"]
            matched = False
            for p in range(1, self.k_max + 1):
                if len(h) >= 2 * p and h[-p:] == h[-2 * p : -p]:
                    matched = True
                    break
            st["repeats"] = st["repeats"] + 1 if matched else max(0, st["repeats"] - 1)
        st["epoch"] += 1
        r = st["repeats"]
        score = float(r) / float(r + 2.0) if r > 0 else 0.0
        dec = "PAUSE_LOOP" if score >= self.threshold else "CONTINUE"
        return (
            DecisionEvent(
                session_id=ev.session_id,
                seq=ev.seq,
                decision=dec,
                reason="cycle_k_detected" if dec == "PAUSE_LOOP" else "no_cycle_k",
                readout=round(score, 6),
                novelty_score=round(1.0 - score, 6),
                state_epoch=st["epoch"],
                latency_ns=0,
            ),
            score,
        )


class CosineWindowPolicy(BaseBaselinePolicy):
    """FIFO cosine similarity baseline over window `W` on identical `ActionEventEncoder` vectors."""

    def __init__(
        self,
        *,
        window_size: int = 8,
        threshold: float = 0.75,
        encoder: ActionEventEncoder | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(threshold=threshold, name=name or f"cosine_window_{window_size}")
        self.window_size = int(window_size)
        self.encoder = encoder or ActionEventEncoder()
        self._sessions: dict[str, dict[str, Any]] = {}

    def reset_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def step_with_score(self, event: ActionEvent | Mapping[str, Any]) -> tuple[DecisionEvent, float]:
        ev = event if isinstance(event, ActionEvent) else ActionEvent.from_dict(dict(event))
        st = self._sessions.setdefault(
            ev.session_id,
            {"win": deque(maxlen=self.window_size), "prev": None, "ema": 0.0, "epoch": 0},
        )
        x_t = self.encoder.encode(ev, prev_event=st["prev"]).astype(np.float64)
        prog = _extract_progress_signal(ev)
        norm_x = float(np.linalg.norm(x_t))

        max_sim = 0.0
        if norm_x > 0.0 and st["win"]:
            for v_prev in st["win"]:
                nv = float(np.linalg.norm(v_prev))
                if nv > 0.0:
                    sim = float(np.dot(x_t, v_prev) / (norm_x * nv))
                    if sim > max_sim:
                        max_sim = sim

        # Update window and stall EMA (modulated by causal progress)
        if prog > 0.0:
            st["ema"] = max(0.0, st["ema"] * (1.0 - 0.65 * prog))
        else:
            st["ema"] = 0.30 * max_sim + 0.70 * st["ema"]

        st["win"].append(x_t)
        st["prev"] = ev
        st["epoch"] += 1
        score = float(st["ema"])
        dec = "PAUSE_LOOP" if score >= self.threshold else "CONTINUE"
        return (
            DecisionEvent(
                session_id=ev.session_id,
                seq=ev.seq,
                decision=dec,
                reason="cosine_window_stall" if dec == "PAUSE_LOOP" else "cosine_ok",
                readout=round(score, 6),
                novelty_score=round(max(0.0, 1.0 - score), 6),
                state_epoch=st["epoch"],
                latency_ns=0,
            ),
            score,
        )


class EncoderOnlyControlPolicy(BaseBaselinePolicy):
    """Tests whether raw encoder features alone trigger pauses without MB wiring."""

    def __init__(
        self,
        *,
        threshold: float = 0.70,
        encoder: ActionEventEncoder | None = None,
        name: str = "encoder_only_control",
    ) -> None:
        super().__init__(threshold=threshold, name=name)
        self.encoder = encoder or ActionEventEncoder()
        self._sessions: dict[str, dict[str, Any]] = {}

    def reset_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def step_with_score(self, event: ActionEvent | Mapping[str, Any]) -> tuple[DecisionEvent, float]:
        ev = event if isinstance(event, ActionEvent) else ActionEvent.from_dict(dict(event))
        st = self._sessions.setdefault(ev.session_id, {"prev": None, "ema": 0.0, "epoch": 0})
        x_t = self.encoder.encode(ev, prev_event=st["prev"])
        state_unchanged = float(x_t[38])
        action_rep = float(x_t[40])
        zero_or_neg = float(x_t[60])
        pos_prog = float(x_t[59])
        inst = 0.45 * state_unchanged + 0.25 * action_rep + 0.30 * zero_or_neg
        if pos_prog > 0.5:
            st["ema"] = max(0.0, st["ema"] * 0.35)
        else:
            st["ema"] = 0.35 * inst + 0.65 * st["ema"]
        st["prev"] = ev
        st["epoch"] += 1
        score = float(st["ema"])
        dec = "PAUSE_LOOP" if score >= self.threshold else "CONTINUE"
        return (
            DecisionEvent(
                session_id=ev.session_id,
                seq=ev.seq,
                decision=dec,
                reason="encoder_only_stall" if dec == "PAUSE_LOOP" else "encoder_only_ok",
                readout=round(score, 6),
                novelty_score=round(max(0.0, 1.0 - score), 6),
                state_epoch=st["epoch"],
                latency_ns=0,
            ),
            score,
        )


def build_governor_csr(bundle: GraphBundle) -> tuple[CSRGraph, dict[str, Any]]:
    """Build governor CSRGraph from GraphBundle, recovering documented KC ACh co-transmitter edges."""
    n_nodes = bundle.nodes.num_rows
    root_ids_py = [int(x) for x in bundle.nodes.column("root_id").to_pylist()]
    rid_to_idx = {rid: idx for idx, rid in enumerate(root_ids_py)}
    node_types = [str(x) for x in bundle.nodes.column("cell_type").to_pylist()]

    pre_col = bundle.edges.column("pre_root_id").to_pylist()
    post_col = bundle.edges.column("post_root_id").to_pylist()
    w_col = bundle.edges.column("weight_observed").to_pylist()
    s_col = bundle.edges.column("sign_effective").to_pylist()
    nt_col = bundle.edges.column("nt_label").to_pylist()

    edge_tuples: list[tuple[int, int, float, int]] = []
    recovered_cotransmitter_edges = 0
    for pre_rid, post_rid, w_obs, sign_eff, nt_lbl in zip(pre_col, post_col, w_col, s_col, nt_col):
        u = rid_to_idx.get(int(pre_rid))
        v = rid_to_idx.get(int(post_rid))
        if u is None or v is None:
            continue
        se = int(sign_eff)
        if se == 0 and bundle.node_roles[u] == "kc" and bundle.node_roles[v] in {"mbon", "apl"}:
            nt_s = str(nt_lbl or "").lower()
            if "acetylcholine" in nt_s:
                se = 1
                recovered_cotransmitter_edges += 1
        edge_tuples.append((u, v, float(abs(w_obs)), se))

    csr = build_csr_from_edges(
        name=bundle.name,
        n_nodes=n_nodes,
        edges=edge_tuples,
        root_ids=np.asarray(root_ids_py, dtype=np.int64),
        node_roles=bundle.node_roles,
        node_types=node_types,
        input_nodes=bundle.input_node_indices,
        output_nodes=bundle.output_node_indices,
        drop_zero_sign=True,
        deduplicate=True,
    )
    info = {
        "cotransmitter_ach_kc_recovered_edges": recovered_cotransmitter_edges,
        "cotransmitter_citation": "Barnstedt et al. 2016 / Croset et al. 2018 (KC ACh+sNPF co-transmission)",
        "csr_nodes": csr.n_nodes,
        "csr_edges": csr.n_edges,
        "dropped_zero_sign_edges": csr.dropped_zero_sign_edges,
    }
    return csr, info


def build_random_sparse_mb_graph(orig_csr: CSRGraph, *, seed: int = 101) -> CSRGraph:
    """Build matched-activity, matched-degree-count random sparse PN->KC->MBON graph."""
    rng = rng_from_seed(seed)
    pn_idx = [i for i, r in enumerate(orig_csr.node_roles) if r == "pn"]
    kc_idx = [i for i, r in enumerate(orig_csr.node_roles) if r == "kc"]
    mbon_idx = [i for i, r in enumerate(orig_csr.node_roles) if r == "mbon"]

    pn_set, kc_set, mbon_set = set(pn_idx), set(kc_idx), set(mbon_idx)
    pk_weights: list[float] = []
    km_weights: list[float] = []
    for u, v, w, _s in orig_csr.edge_list():
        if u in pn_set and v in kc_set:
            pk_weights.append(float(w))
        elif u in kc_set and v in mbon_set:
            km_weights.append(float(w))

    edges: list[tuple[int, int, float, int]] = []
    # Match total PN->KC edges uniformly across random (PN, KC) pairs
    n_pk = len(pk_weights)
    if pn_idx and kc_idx and n_pk > 0:
        fan_in = max(1, int(round(n_pk / float(len(kc_idx)))))
        fan_in = min(fan_in, len(pn_idx))
        w_pool = np.asarray(pk_weights, dtype=np.float64)
        ptr = 0
        for kc in kc_idx:
            chosen = rng.choice(pn_idx, size=fan_in, replace=False)
            for pn in chosen:
                w = float(w_pool[ptr % len(w_pool)])
                ptr += 1
                edges.append((int(pn), int(kc), w, 1))

    if kc_idx and mbon_idx:
        w_m_pool = np.asarray(km_weights if km_weights else [1.0], dtype=np.float64)
        for i, kc in enumerate(kc_idx):
            m = int(mbon_idx[i % len(mbon_idx)])
            edges.append((int(kc), m, float(w_m_pool[i % len(w_m_pool)]), 1))

    return build_csr_from_edges(
        name=f"{orig_csr.name}_random_sparse",
        n_nodes=orig_csr.n_nodes,
        edges=edges,
        root_ids=orig_csr.root_ids,
        node_roles=orig_csr.node_roles,
        node_types=orig_csr.node_types,
        input_nodes=orig_csr.input_nodes,
        output_nodes=orig_csr.output_nodes,
    )


def build_rewired_mb_control(
    orig_csr: CSRGraph,
    *,
    seed: int,
    control_name: str = "rewired_by_degree",
) -> tuple[CSRGraph, ControlChecks]:
    """Perform stratified degree-preserving rewiring on the MB graph and validate invariants."""
    rewired, checks = rewire_directed_stratified(
        orig_csr,
        seed=seed,
        strata_labels=orig_csr.node_roles,
        stratify_by_sign=True,
        stratify_by_layer=True,
        swaps_per_edge=8.0,
        max_attempts_per_edge=30.0,
        control_name=control_name,
    )
    return rewired, checks


def score_episode(policy: Any, events: Sequence[ActionEvent], *, reset: bool = True) -> dict[str, Any]:
    """Run `policy` causally over `events`, returning episode-level decision, max score, and pause step."""
    if not events:
        return {"predicted_pause": 0, "max_score": 0.0, "pause_step": None, "decisions": [], "scores": []}
    sid = events[0].session_id
    if reset:
        policy.reset_session(sid)
    decisions: list[str] = []
    scores: list[float] = []
    pause_step: int | None = None
    for ev in events:
        dec_ev, sc = policy.step_with_score(ev)
        decisions.append(dec_ev.decision)
        scores.append(float(sc))
        if dec_ev.decision == "PAUSE_LOOP" and pause_step is None:
            pause_step = int(ev.seq)
    return {
        "predicted_pause": 1 if pause_step is not None else 0,
        "max_score": float(max(scores)) if scores else 0.0,
        "pause_step": pause_step,
        "decisions": decisions,
        "scores": scores,
    }


def calibrate_threshold_on_cal(
    policy_factory: Any,
    cal_episodes: Sequence[Any],
    *,
    target_fpr: float = 0.05,
    grid_steps: int = 81,
    adjudicate_temporal: bool = True,
    minimize_wasted: bool = False,
) -> dict[str, Any]:
    """Calibrate `pause_threshold` strictly on `calibration` split to satisfy `FPR <= target_fpr`."""
    probe_policy = policy_factory(0.5)
    ep_records: list[tuple[Any, list[int], list[float], float]] = []
    ep_scores: list[float] = []
    y_true: list[int] = []
    for ep in cal_episodes:
        out = score_episode(probe_policy, ep.events)
        seqs = [int(ev.seq) for ev in ep.events]
        scores = [float(s) for s in out["scores"]]
        max_sc = float(out["max_score"])
        ep_records.append((ep, seqs, scores, max_sc))
        ep_scores.append(max_sc)
        y_true.append(1 if ep.label.stalled else 0)

    yt = np.asarray(y_true, dtype=np.int64)
    sc = np.asarray(ep_scores, dtype=np.float64)
    neg_mask = yt == 0
    pos_mask = yt == 1

    candidates = np.unique(
        np.concatenate(
            [
                np.linspace(0.05, 0.99, grid_steps),
                np.clip(sc + 1e-4, 0.01, 0.999) if sc.size > 0 else np.zeros(0, dtype=np.float64),
            ]
        )
    )

    if not adjudicate_temporal:
        best_feasible: tuple[float, float, float, float] | None = None
        best_fallback: tuple[float, float, float, float] | None = None
        for th in candidates:
            pred = (sc >= th).astype(np.int64)
            fpr = float(np.mean(pred[neg_mask])) if np.any(neg_mask) else 0.0
            recall = float(np.mean(pred[pos_mask])) if np.any(pos_mask) else 0.0
            ba = 0.5 * (recall + (1.0 - fpr))
            if fpr <= target_fpr + 1e-12:
                key = (recall, ba, float(th))
                if best_feasible is None or key > (best_feasible[1], best_feasible[2], best_feasible[0]):
                    best_feasible = (float(th), recall, ba, fpr)
            fb_key = (-fpr, recall, ba)
            if best_fallback is None or fb_key > (-best_fallback[3], best_fallback[1], best_fallback[2]):
                best_fallback = (float(th), recall, ba, fpr)

        chosen = best_feasible if best_feasible is not None else best_fallback
        assert chosen is not None
        return {
            "threshold": round(chosen[0], 6),
            "cal_recall": round(chosen[1], 6),
            "cal_balanced_accuracy": round(chosen[2], 6),
            "cal_fpr": round(chosen[3], 6),
            "adjudicate_temporal": False,
            "feasible_target_fpr": best_feasible is not None,
        }

    from mosca.governor.eval import adjudicate_temporal_episode

    best_t_feasible: tuple[tuple[float, ...], float, float, float, float, float, int, int] | None = None
    best_t_fallback: tuple[tuple[float, ...], float, float, float, float, float, int, int] | None = None

    for th in candidates:
        th_f = float(th)
        preds_list: list[int] = []
        wasted_list: list[float] = []
        delay_list: list[float] = []
        prem_cnt = 0
        omis_cnt = 0
        for ep, seqs, scores, _ in ep_records:
            pause_seq = next((s for s, sv in zip(seqs, scores) if sv >= th_f), None)
            horizon_exc = (seqs[-1] + 1) if seqs else None
            adj = adjudicate_temporal_episode(
                case_id=ep.case.case_id,
                event_seqs=seqs,
                stalled=bool(ep.label.stalled),
                stall_start_seq=ep.onset_step,
                horizon_exclusive_seq=horizon_exc,
                pause_seq=pause_seq,
            )
            preds_list.append(int(adj.predicted_positive))
            wasted_list.append(float(adj.wasted_steps))
            if adj.delay_steps is not None:
                delay_list.append(float(adj.delay_steps))
            if adj.premature_pause:
                prem_cnt += 1
            if adj.omission:
                omis_cnt += 1

        pred_arr = np.asarray(preds_list, dtype=np.int64)
        fpr = float(np.mean(pred_arr[neg_mask])) if np.any(neg_mask) else 0.0
        recall = float(np.mean(pred_arr[pos_mask])) if np.any(pos_mask) else 0.0
        ba = 0.5 * (recall + (1.0 - fpr))
        wasted_mean = float(np.mean(wasted_list)) if wasted_list else 0.0
        delay_mean = float(np.mean(delay_list)) if delay_list else float("inf")

        if minimize_wasted:
            key = (-wasted_mean, -delay_mean, recall, ba, th_f)
            fb_key = (-fpr, -wasted_mean, recall, ba, th_f)
        else:
            key = (recall, ba, th_f)
            fb_key = (-fpr, recall, ba, th_f)

        if fpr <= target_fpr + 1e-12:
            if best_t_feasible is None or key > best_t_feasible[0]:
                best_t_feasible = (key, th_f, recall, ba, fpr, wasted_mean, prem_cnt, omis_cnt)
        if best_t_fallback is None or fb_key > best_t_fallback[0]:
            best_t_fallback = (fb_key, th_f, recall, ba, fpr, wasted_mean, prem_cnt, omis_cnt)

    chosen_t = best_t_feasible if best_t_feasible is not None else best_t_fallback
    assert chosen_t is not None
    return {
        "threshold": round(chosen_t[1], 6),
        "cal_recall": round(chosen_t[2], 6),
        "cal_balanced_accuracy": round(chosen_t[3], 6),
        "cal_fpr": round(chosen_t[4], 6),
        "cal_wasted_steps_mean_all": chosen_t[5],
        "cal_premature_pauses": chosen_t[6],
        "cal_omissions": chosen_t[7],
        "adjudicate_temporal": True,
        "feasible_target_fpr": best_t_feasible is not None,
    }


ALL_BASELINE_POLICIES: tuple[str, ...] = (
    "exact_state_counter",
    "cycle_detector_k",
    "cosine_window_8",
    "cosine_window_20",
    "encoder_only_control",
)


def make_policy(
    policy_name: str,
    *,
    csr: CSRGraph | None = None,
    encoder: ActionEventEncoder | None = None,
    threshold: float = 0.55,
    config: MBPolicyConfig | None = None,
    quantized: bool = False,
    seed: int = 20261203,
) -> Any:
    """Factory creating `MBPolicy` or any baseline/ablation policy behind a unified step API."""
    enc = encoder or ActionEventEncoder(seed=seed)
    base_cfg = config or MBPolicyConfig(pause_threshold=threshold, seed=seed)

    if policy_name in {"mb_float", "mb_policy"}:
        assert csr is not None
        cfg = MBPolicyConfig(**{**base_cfg.__dict__, "pause_threshold": threshold})
        return MBPolicy(csr, encoder=enc, config=cfg, quantized=False, name=policy_name)
    if policy_name in {"mb_fixed", "mb_q10", "mb_q9"}:
        assert csr is not None
        q_sh = 9 if policy_name == "mb_q9" else base_cfg.q_shift
        cfg = MBPolicyConfig(**{**base_cfg.__dict__, "pause_threshold": threshold, "q_shift": q_sh})
        return MBPolicy(csr, encoder=enc, config=cfg, quantized=True, name=policy_name)
    if policy_name == "abl_no_apl":
        assert csr is not None
        cfg = MBPolicyConfig(**{**base_cfg.__dict__, "pause_threshold": threshold, "use_apl": False})
        return MBPolicy(csr, encoder=enc, config=cfg, quantized=quantized, name=policy_name)
    if policy_name == "abl_no_habituation":
        assert csr is not None
        cfg = MBPolicyConfig(**{**base_cfg.__dict__, "pause_threshold": threshold, "use_habituation": False})
        return MBPolicy(csr, encoder=enc, config=cfg, quantized=quantized, name=policy_name)
    if policy_name == "abl_no_progress":
        assert csr is not None
        cfg = MBPolicyConfig(**{**base_cfg.__dict__, "pause_threshold": threshold, "use_progress": False})
        return MBPolicy(csr, encoder=enc, config=cfg, quantized=quantized, name=policy_name)
    if policy_name == "random_sparse":
        assert csr is not None
        rand_csr = build_random_sparse_mb_graph(csr, seed=seed)
        cfg = MBPolicyConfig(**{**base_cfg.__dict__, "pause_threshold": threshold})
        return MBPolicy(rand_csr, encoder=enc, config=cfg, quantized=quantized, name=policy_name)
    if policy_name == "exact_state_counter":
        return ExactStateCounterPolicy(threshold=threshold, name=policy_name)
    if policy_name == "cycle_detector_k":
        return CycleDetectorKPolicy(k_max=4, threshold=threshold, name=policy_name)
    if policy_name == "cosine_window_8":
        return CosineWindowPolicy(window_size=8, threshold=threshold, encoder=enc, name=policy_name)
    if policy_name == "cosine_window_20":
        return CosineWindowPolicy(window_size=20, threshold=threshold, encoder=enc, name=policy_name)
    if policy_name == "encoder_only_control":
        return EncoderOnlyControlPolicy(threshold=threshold, encoder=enc, name=policy_name)
    raise ValueError(f"Unknown policy name: {policy_name!r}")


__all__ = [
    "ALL_BASELINE_POLICIES",
    "BaseBaselinePolicy",
    "CosineWindowPolicy",
    "CycleDetectorKPolicy",
    "EncoderOnlyControlPolicy",
    "ExactStateCounterPolicy",
    "MBPolicy",
    "MBPolicyConfig",
    "build_governor_csr",
    "build_random_sparse_mb_graph",
    "build_rewired_mb_control",
    "calibrate_threshold_on_cal",
    "make_policy",
    "q_mul_trunc",
    "q_mul_trunc_array",
    "score_episode",
]
