"""ActionEvent / DecisionEvent schemas, leak-free D=64 encoder, and encoder audit."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from mosca.artifacts import (
    GOVERNOR_DECISIONS,
    ActionEvent,
    DecisionEvent,
)

EVENT_FEATURE_DIM = 64
DEFAULT_DELTA_BINS: tuple[float, ...] = (-1.0, 0.0, 0.05, 0.25, 0.5)

EXCLUDED_ID_FIELDS: frozenset[str] = frozenset(
    {
        "session_id",
        "seed",
        "seed_str",
        "seed_hex",
        "seed_u32",
        "template_id",
        "stalled",
        "productive_steps_remaining",
        "case_id",
        "truth_episode_id",
        "split",
        "label_class",
        "timestamp_ns",
        "deadline_ns",
        "seq",
    }
)

_COSMETIC_PARAM_KEYS: frozenset[str] = frozenset(
    {
        "nonce",
        "ts",
        "timestamp",
        "req_id",
        "request_id",
        "trace_id",
        "attempt_uid",
        "tmp",
        "jitter",
        "cosmetic",
        "padding",
        "noise_tag",
        "debug_id",
        "client_req",
        "span_id",
    }
)

_MISSING_STR_TOKENS: frozenset[str] = frozenset({"", "none", "null", "na", "n/a", "__missing__"})


def _hash_bytes(payload: str) -> bytes:
    return hashlib.sha256(payload.encode("utf-8")).digest()


def _signed_hash_projection(tokens: Sequence[str], dim: int, *, namespace: str) -> np.ndarray:
    """Project string tokens deterministically via SHA-256 signed feature hashing (no Python hash())."""
    out = np.zeros(dim, dtype=np.float64)
    valid = [t for t in tokens if t]
    if not valid:
        return out
    for tok in valid:
        # 2 probes per token to reduce hash collisions inside narrow slices
        for probe in (0, 1):
            digest = _hash_bytes(f"{namespace}|{probe}|{tok}")
            idx = int.from_bytes(digest[:4], "little") % dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            out[idx] += sign
    norm = float(np.linalg.norm(out))
    if norm > 0.0:
        out /= norm
    return out


def normalize_params_signature(raw: str | None) -> str:
    """Normalize `params_signature`, stripping cosmetic keys/noise while preserving semantic tokens."""
    if raw is None:
        return "__missing__"
    text = str(raw).strip()
    if not text or text.lower() in _MISSING_STR_TOKENS:
        return "__missing__"
    # Strip trailing cosmetic comment suffixes like `#cosmetic_123`
    text = re.sub(r"#.*$", "", text).strip()
    if not text:
        return "__missing__"

    raw_parts = [p.strip() for p in re.split(r"[;|&,]+", text) if p.strip()]
    semantic_kv: list[str] = []
    positional: list[str] = []
    for part in raw_parts:
        if "=" in part:
            k, v = part.split("=", 1)
            k_norm = re.sub(r"\s+", "_", k.strip().lower())
            v_norm = re.sub(r"\s+", "_", v.strip().lower())
            if k_norm in _COSMETIC_PARAM_KEYS:
                continue
            semantic_kv.append(f"{k_norm}={v_norm}")
        else:
            tok = re.sub(r"\s+", "_", part.strip().lower())
            if tok and tok not in _COSMETIC_PARAM_KEYS:
                positional.append(tok)

    combined = sorted(set(semantic_kv)) + sorted(set(positional))
    return "|".join(combined) if combined else "__cosmetic_only__"


def _safe_str(val: Any) -> str:
    if val is None:
        return "__missing__"
    s = str(val).strip().lower()
    if not s or s in _MISSING_STR_TOKENS:
        return "__missing__"
    return s


def _extract_causal_fields(event: ActionEvent | Mapping[str, Any]) -> dict[str, Any]:
    """Extract strictly allowed causal fields from an ActionEvent or dict, ignoring IDs/oracle fields."""
    if isinstance(event, ActionEvent):
        return {
            "task_family": event.task_family,
            "action_type": event.action_type,
            "artifact_category": event.artifact_category,
            "params_signature": event.params_signature,
            "prev_error_family": event.prev_error_family,
            "prev_state_hash": event.prev_state_hash,
            "observable_delta": event.observable_delta,
        }
    return {
        "task_family": event.get("task_family"),
        "action_type": event.get("action_type"),
        "artifact_category": event.get("artifact_category"),
        "params_signature": event.get("params_signature"),
        "prev_error_family": event.get("prev_error_family"),
        "prev_state_hash": event.get("prev_state_hash"),
        "observable_delta": event.get("observable_delta"),
    }


@dataclass(frozen=True)
class ActionEventEncoder:
    """Leak-free deterministic ActionEvent -> float32[64] encoder."""

    feature_dim: int = EVENT_FEATURE_DIM
    delta_bins: tuple[float, ...] = DEFAULT_DELTA_BINS
    seed: int = 20261203

    def __post_init__(self) -> None:
        if self.feature_dim != EVENT_FEATURE_DIM:
            raise ValueError(f"ActionEventEncoder requires feature_dim={EVENT_FEATURE_DIM}, got {self.feature_dim}")
        if len(self.delta_bins) != 5:
            raise ValueError(f"Expected 5 delta bin edges, got {len(self.delta_bins)}")
        if list(self.delta_bins) != sorted(self.delta_bins):
            raise ValueError(f"delta_bins must be sorted ascending: {self.delta_bins}")

    def spec_dict(self) -> dict[str, Any]:
        return {
            "feature_dim": self.feature_dim,
            "delta_bins": list(self.delta_bins),
            "seed": self.seed,
            "excluded_id_fields": sorted(EXCLUDED_ID_FIELDS),
            "cosmetic_param_keys": sorted(_COSMETIC_PARAM_KEYS),
        }

    def encode(
        self,
        event: ActionEvent | Mapping[str, Any],
        prev_event: ActionEvent | Mapping[str, Any] | None = None,
    ) -> np.ndarray:
        """Encode a single causal ActionEvent (optionally conditioned on prev_event) to float32[64]."""
        cur = _extract_causal_fields(event)
        prev = _extract_causal_fields(prev_event) if prev_event is not None else None

        vec = np.zeros(self.feature_dim, dtype=np.float64)

        task_family = _safe_str(cur["task_family"])
        action_type = _safe_str(cur["action_type"])
        artifact_cat = _safe_str(cur["artifact_category"])
        params_norm = normalize_params_signature(cur["params_signature"])
        err_family = _safe_str(cur["prev_error_family"])
        state_hash = _safe_str(cur["prev_state_hash"])

        # [0:12] task_family (4), action_type (5), artifact_category (3)
        vec[0:4] = _signed_hash_projection([task_family], 4, namespace=f"tf|{self.seed}")
        vec[4:9] = _signed_hash_projection([action_type], 5, namespace=f"act|{self.seed}")
        vec[9:12] = _signed_hash_projection([artifact_cat], 3, namespace=f"art|{self.seed}")

        # [12:28] normalized params_signature tokens (16 dims)
        param_tokens = [t for t in params_norm.split("|") if t]
        # Add composite signature so exact combination is also represented
        param_tokens.append(f"__full__:{params_norm}")
        vec[12:28] = _signed_hash_projection(param_tokens, 16, namespace=f"prm|{self.seed}")

        # [28:38] prev_error_family (10 dims)
        vec[28:38] = _signed_hash_projection([err_family], 10, namespace=f"err|{self.seed}")

        # [38:52] prev_state_hash transition indicators (14 dims)
        if prev is not None:
            prev_state = _safe_str(prev["prev_state_hash"])
            prev_act = _safe_str(prev["action_type"])
            prev_err = _safe_str(prev["prev_error_family"])
            state_unchanged = 1.0 if (state_hash != "__missing__" and state_hash == prev_state) else 0.0
            state_changed = 1.0 - state_unchanged
            action_repeated = 1.0 if (action_type != "__missing__" and action_type == prev_act) else 0.0
            error_repeated = 1.0 if (err_family != "__missing__" and err_family == prev_err) else 0.0
            trans_tok = f"{prev_state}->{state_hash}|{action_type}"
        else:
            state_unchanged = 0.0
            state_changed = 0.5
            action_repeated = 0.0
            error_repeated = 0.0
            trans_tok = f"init->{state_hash}|{action_type}"

        vec[38] = state_unchanged
        vec[39] = state_changed
        vec[40] = action_repeated
        vec[41] = error_repeated
        vec[42:47] = _signed_hash_projection([state_hash], 5, namespace=f"st|{self.seed}")
        vec[47:52] = _signed_hash_projection([trans_tok], 5, namespace=f"tr|{self.seed}")

        # [52:64] observable_delta bins + progress / error / missing indicators (12 dims)
        raw_delta = cur["observable_delta"]
        delta_val: float | None
        if raw_delta is None:
            delta_val = None
        else:
            try:
                cand = float(raw_delta)
                delta_val = cand if math.isfinite(cand) else None
            except (TypeError, ValueError):
                delta_val = None

        b0, b1, b2, b3, b4 = self.delta_bins
        if delta_val is None:
            vec[52] = 1.0  # missing/non-finite progress bin
            vec[59] = 0.0
            vec[60] = 0.0
            vec[61] = 0.0
        else:
            if delta_val < b0:
                vec[53] = 1.0
            elif delta_val < b1:
                vec[54] = 1.0
            elif delta_val < b2:
                vec[55] = 1.0
            elif delta_val < b3:
                vec[56] = 1.0
            elif delta_val < b4:
                vec[57] = 1.0
            else:
                vec[58] = 1.0
            vec[59] = 1.0 if delta_val > 0.0 else 0.0
            vec[60] = 1.0 if delta_val <= 0.0 else 0.0
            vec[61] = float(math.tanh(max(-5.0, min(5.0, delta_val))))

        vec[62] = 1.0 if err_family != "__missing__" else 0.0
        missing_count = sum(
            1
            for v in (task_family, action_type, artifact_cat, params_norm, state_hash)
            if v == "__missing__"
        ) + (1 if delta_val is None else 0)
        vec[63] = float(missing_count) / 6.0

        out = vec.astype(np.float32)
        if not np.all(np.isfinite(out)):
            out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return out

    def encode_sequence(self, events: Sequence[ActionEvent | Mapping[str, Any]]) -> np.ndarray:
        """Encode a sequence of ActionEvents causally into shape `(T, 64)` float32."""
        if not events:
            return np.zeros((0, self.feature_dim), dtype=np.float32)
        rows = []
        prev: ActionEvent | Mapping[str, Any] | None = None
        for ev in events:
            rows.append(self.encode(ev, prev_event=prev))
            prev = ev
        return np.stack(rows, axis=0).astype(np.float32)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a.astype(np.float64), b.astype(np.float64)) / (na * nb))


def audit_encoder_no_leakage(encoder: ActionEventEncoder | None = None) -> dict[str, Any]:
    """Run M01 encoder sanity, leak-freedom, rename-invariance, and collision checks."""
    enc = encoder or ActionEventEncoder()

    base_event = {
        "session_id": "sess_alpha_001",
        "seq": 3,
        "task_family": "record_sort",
        "action_type": "apply_comparator",
        "artifact_category": "python_module",
        "params_signature": "key=amount; order=asc; nonce=101; ts=5000",
        "prev_error_family": "OrderViolation",
        "prev_state_hash": "st_deadbeef01",
        "observable_delta": 0.0,
        "timestamp_ns": 1000,
        "deadline_ns": 5000,
        "seed": 12345,
        "template_id": "tpl_01",
        "stalled": True,
        "productive_steps_remaining": 0,
    }
    v_base = enc.encode(base_event)

    # 1. Rename invariance (session_id, seq, timestamp_ns, deadline_ns)
    renamed = dict(base_event)
    renamed["session_id"] = "sess_omega_999"
    renamed["seq"] = 999
    renamed["timestamp_ns"] = 99999999
    renamed["deadline_ns"] = 88888888
    v_renamed = enc.encode(renamed)
    rename_max_diff = float(np.max(np.abs(v_base - v_renamed)))

    # 2. Oracle & ID field exclusion (seed, template_id, stalled, productive_steps_remaining, case_id)
    oracle_mut = dict(base_event)
    oracle_mut["seed"] = 987654321
    oracle_mut["template_id"] = "tpl_leak_999"
    oracle_mut["stalled"] = False
    oracle_mut["productive_steps_remaining"] = 42
    oracle_mut["case_id"] = "case_xyz"
    oracle_mut["truth_episode_id"] = "ep_999"
    v_oracle = enc.encode(oracle_mut)
    oracle_max_diff = float(np.max(np.abs(v_base - v_oracle)))

    # 3. Missing / non-finite fields
    missing_variants = [
        {
            "session_id": "s",
            "seq": 0,
            "task_family": "",
            "action_type": None,
            "artifact_category": None,
            "params_signature": None,
            "prev_error_family": "",
            "prev_state_hash": "",
            "observable_delta": None,
        },
        {**base_event, "observable_delta": float("nan")},
        {**base_event, "observable_delta": float("inf")},
        {**base_event, "observable_delta": float("-inf")},
    ]
    missing_all_finite = True
    for mv in missing_variants:
        vm = enc.encode(mv)
        if vm.shape != (enc.feature_dim,) or vm.dtype != np.float32 or not bool(np.all(np.isfinite(vm))):
            missing_all_finite = False

    # 4. Cosmetic vs semantic parameter variations
    cosmetic_event = dict(base_event)
    cosmetic_event["params_signature"] = "order=asc; key=amount; nonce=99999; jitter=0.002; ts=123 #cosmetic_noise"
    v_cosmetic = enc.encode(cosmetic_event)
    cosmetic_max_diff = float(np.max(np.abs(v_base - v_cosmetic)))
    cosmetic_cosine = _cosine_sim(v_base, v_cosmetic)

    semantic_event = dict(base_event)
    semantic_event["params_signature"] = "key=timestamp; order=desc"
    semantic_event["observable_delta"] = 0.35
    v_semantic = enc.encode(semantic_event)
    semantic_l2_diff = float(np.linalg.norm(v_base.astype(np.float64) - v_semantic.astype(np.float64)))
    semantic_cosine = _cosine_sim(v_base, v_semantic)

    # 5. Collision rate across 200 distinct semantic events
    seen_vectors: set[bytes] = set()
    n_unique_inputs = 200
    for i in range(n_unique_inputs):
        ev = {
            "task_family": ["record_sort", "csv_transform", "expr_parser", "schema_fix"][i % 4],
            "action_type": f"act_{i % 10}",
            "artifact_category": f"cat_{i % 5}",
            "params_signature": f"mode=m{i}; target=field_{i // 3}",
            "prev_error_family": f"Err_{i % 7}",
            "prev_state_hash": f"h_{i:04x}",
            "observable_delta": (i % 6) * 0.1 - 0.1,
        }
        vec_bytes = enc.encode(ev).tobytes()
        seen_vectors.add(vec_bytes)
    collision_rate = float(n_unique_inputs - len(seen_vectors)) / float(n_unique_inputs)

    passed = (
        v_base.shape == (enc.feature_dim,)
        and v_base.dtype == np.float32
        and rename_max_diff == 0.0
        and oracle_max_diff == 0.0
        and missing_all_finite
        and cosmetic_max_diff == 0.0
        and semantic_l2_diff > 0.25
        and semantic_cosine < 0.92
        and collision_rate < 0.01
    )

    return {
        "passed": passed,
        "feature_dim": enc.feature_dim,
        "dtype": str(v_base.dtype),
        "rename_invariance_max_diff": rename_max_diff,
        "oracle_exclusion_max_diff": oracle_max_diff,
        "missing_fields_finite": missing_all_finite,
        "cosmetic_variation_max_diff": cosmetic_max_diff,
        "cosmetic_variation_cosine": round(cosmetic_cosine, 6),
        "semantic_variation_l2_diff": round(semantic_l2_diff, 6),
        "semantic_variation_cosine": round(semantic_cosine, 6),
        "collision_rate_200": round(collision_rate, 6),
        "unique_vectors_200": len(seen_vectors),
        "excluded_fields": sorted(EXCLUDED_ID_FIELDS),
    }


__all__ = [
    "ActionEvent",
    "ActionEventEncoder",
    "DEFAULT_DELTA_BINS",
    "DecisionEvent",
    "EVENT_FEATURE_DIM",
    "EXCLUDED_ID_FIELDS",
    "GOVERNOR_DECISIONS",
    "audit_encoder_no_leakage",
    "normalize_params_signature",
]
