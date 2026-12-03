"""Shared 8x8 local optical flow adapter, calibration normalizer, spatial projections, and baselines."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from mosca.runtime import set_cv2_threads
from mosca.seeds import rng_from_seed

CHANNEL_NAMES: tuple[str, ...] = ("+x", "-x", "+y", "-y")


def _bin_edges(length: int, n_bins: int) -> np.ndarray:
    return np.linspace(0, length, n_bins + 1, dtype=np.int64)


def pool_flow_field(
    flow: np.ndarray,
    *,
    grid_rows: int = 8,
    grid_cols: int = 8,
    max_flow_clip: float = 32.0,
) -> np.ndarray:
    """Pool `(T, H, W, 2)` or `(H, W, 2)` flow into `(T, grid_rows, grid_cols, 4)` nonnegative channels."""
    arr = np.asarray(flow, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[-1] == 2:
        arr = arr[None, ...]
    if arr.ndim != 4 or arr.shape[-1] != 2:
        raise ValueError(f"Expected flow shape (T, H, W, 2), got {arr.shape}")

    T, H, W, _ = arr.shape
    if T == 0:
        return np.zeros((0, grid_rows, grid_cols, 4), dtype=np.float32)

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if max_flow_clip > 0:
        arr = np.clip(arr, -max_flow_clip, max_flow_clip)

    vx = arr[..., 0]
    vy = arr[..., 1]
    pos_x = np.maximum(vx, 0.0)
    neg_x = np.maximum(-vx, 0.0)
    pos_y = np.maximum(vy, 0.0)
    neg_y = np.maximum(-vy, 0.0)

    r_edges = _bin_edges(H, grid_rows)
    c_edges = _bin_edges(W, grid_cols)
    out = np.zeros((T, grid_rows, grid_cols, 4), dtype=np.float32)

    for r in range(grid_rows):
        r0, r1 = int(r_edges[r]), int(r_edges[r + 1])
        if r1 <= r0:
            continue
        for c in range(grid_cols):
            c0, c1 = int(c_edges[c]), int(c_edges[c + 1])
            if c1 <= c0:
                continue
            out[:, r, c, 0] = np.mean(pos_x[:, r0:r1, c0:c1], axis=(1, 2))
            out[:, r, c, 1] = np.mean(neg_x[:, r0:r1, c0:c1], axis=(1, 2))
            out[:, r, c, 2] = np.mean(pos_y[:, r0:r1, c0:c1], axis=(1, 2))
            out[:, r, c, 3] = np.mean(neg_y[:, r0:r1, c0:c1], axis=(1, 2))

    return out


def _normalize_frame_for_flow(frame: np.ndarray) -> np.ndarray:
    """Normalize frame contrast per-frame for exposure & flicker invariance while preserving flat frames."""
    arr = np.nan_to_num(np.asarray(frame, dtype=np.float32), nan=0.0, posinf=255.0, neginf=0.0)
    if arr.ndim == 3:
        arr = arr[..., 0]
    std = float(np.std(arr))
    if std < 1e-3:
        return np.full(arr.shape, 128.0, dtype=np.float32)
    mean = float(np.mean(arr))
    normed = 128.0 + 40.0 * (arr - mean) / std
    return np.clip(normed, 0.0, 255.0).astype(np.float32)


def extract_flow_from_frames(
    frames: Iterable[np.ndarray] | np.ndarray,
    *,
    grid_rows: int = 8,
    grid_cols: int = 8,
    method: str = "farneback",
) -> np.ndarray:
    """Stream frames and compute `(T, grid_rows, grid_cols, 4)` nonnegative cardinal flow features.

    Holds at most 2 consecutive frames in memory at once.
    """
    if method != "farneback":
        raise ValueError(f"Unsupported flow method: {method!r}")

    set_cv2_threads(1)
    import cv2  # noqa: PLC0415

    step_features: list[np.ndarray] = []
    prev_raw: np.ndarray | None = None
    prev_norm: np.ndarray | None = None

    for raw in frames:
        curr_raw = np.asarray(raw)
        if curr_raw.ndim == 3 and curr_raw.shape[-1] in (1, 3, 4):
            if curr_raw.shape[-1] == 1:
                curr_raw = curr_raw[..., 0]
            else:
                curr_raw = np.mean(curr_raw[..., :3], axis=-1)
        curr_norm = _normalize_frame_for_flow(curr_raw)

        if prev_raw is None:
            step_features.append(np.zeros((1, grid_rows, grid_cols, 4), dtype=np.float32))
            prev_raw = curr_raw
            prev_norm = curr_norm
            continue

        assert prev_norm is not None
        if np.array_equal(prev_raw, curr_raw) or np.allclose(prev_norm, curr_norm, atol=1e-4, rtol=0.0):
            step_features.append(np.zeros((1, grid_rows, grid_cols, 4), dtype=np.float32))
        else:
            flow = cv2.calcOpticalFlowFarneback(
                prev_norm,
                curr_norm,
                None,
                pyr_scale=0.5,
                levels=3,
                winsize=9,
                iterations=3,
                poly_n=5,
                poly_sigma=1.1,
                flags=0,
            )
            pooled = pool_flow_field(flow, grid_rows=grid_rows, grid_cols=grid_cols)
            step_features.append(pooled)

        prev_raw = curr_raw
        prev_norm = curr_norm

    if not step_features:
        return np.zeros((0, grid_rows, grid_cols, 4), dtype=np.float32)
    return np.concatenate(step_features, axis=0).astype(np.float32)


@dataclass
class FlowQuantileNormalizer:
    """Per-channel quantile normalizer learned strictly on calibration features (label-blind)."""

    quantile: float = 0.95
    eps: float = 1e-6
    clip_max: float = 4.0
    channels: int = 4
    scales: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0, 1.0])
    fitted: bool = False

    def fit(self, features: Sequence[np.ndarray] | np.ndarray) -> "FlowQuantileNormalizer":
        """Fit per-channel quantile scales purely from calibration feature tensors (no labels)."""
        if isinstance(features, np.ndarray):
            arr = np.asarray(features, dtype=np.float32)
            if arr.ndim == 4:
                arr = arr[None, ...]
            flat = arr.reshape(-1, self.channels)
        else:
            chunks = [
                np.nan_to_num(np.asarray(f, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0).reshape(
                    -1, self.channels
                )
                for f in features
                if np.asarray(f).size > 0
            ]
            if not chunks:
                raise ValueError("Cannot fit FlowQuantileNormalizer on empty calibration set")
            flat = np.concatenate(chunks, axis=0)

        flat = np.nan_to_num(flat, nan=0.0, posinf=0.0, neginf=0.0)
        scales: list[float] = []
        for ch in range(self.channels):
            q_val = float(np.quantile(flat[:, ch], self.quantile))
            if not math.isfinite(q_val) or q_val < self.eps:
                q_val = 1.0
            scales.append(max(q_val, self.eps))
        self.scales = scales
        self.fitted = True
        return self

    def transform(self, features: np.ndarray) -> np.ndarray:
        arr = np.nan_to_num(np.asarray(features, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        scale_arr = np.asarray(self.scales, dtype=np.float32).reshape((1,) * (arr.ndim - 1) + (self.channels,))
        normed = np.maximum(arr, 0.0) / np.maximum(scale_arr, self.eps)
        if self.clip_max > 0:
            normed = np.clip(normed, 0.0, self.clip_max)
        return normed.astype(np.float32)

    def fit_transform(self, features: np.ndarray) -> np.ndarray:
        self.fit(features)
        return self.transform(features)

    def to_dict(self) -> dict[str, Any]:
        return {
            "quantile": float(self.quantile),
            "eps": float(self.eps),
            "clip_max": float(self.clip_max),
            "channels": int(self.channels),
            "scales": [float(s) for s in self.scales],
            "fitted": bool(self.fitted),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FlowQuantileNormalizer":
        return cls(
            quantile=float(d["quantile"]),
            eps=float(d["eps"]),
            clip_max=float(d["clip_max"]),
            channels=int(d["channels"]),
            scales=[float(s) for s in d["scales"]],
            fitted=bool(d["fitted"]),
        )


def _direction_channel_from_cell_type(cell_type: str | None) -> int | None:
    if not cell_type:
        return None
    ct = str(cell_type).strip()
    if ct.endswith("a") or ct.endswith("_+x"):
        return 0
    if ct.endswith("b") or ct.endswith("_-x"):
        return 1
    if ct.endswith("d") or ct.endswith("_+y"):
        return 2
    if ct.endswith("c") or ct.endswith("_-y"):
        return 3
    return None


def build_spatial_input_projection(
    n_inputs: int,
    *,
    grid_rows: int = 8,
    grid_cols: int = 8,
    channels: int = 4,
    node_coords: np.ndarray | None = None,
    node_types: Sequence[str] | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Build non-global projection `(grid_rows * grid_cols * channels, n_inputs)` float32.

    Each `(r, c, ch)` cell projects strictly onto localized sensory neurons (never global broadcast).
    """
    n_cells = grid_rows * grid_cols
    n_src = n_cells * channels
    if n_inputs <= 0:
        raise ValueError(f"n_inputs must be >= 1, got {n_inputs}")

    # Exact 1-to-1 fixture mapping when sensory layer matches 8x8x4
    if n_inputs == n_src and node_coords is None and node_types is None:
        return np.eye(n_src, dtype=np.float32)

    proj = np.zeros((n_src, n_inputs), dtype=np.float32)

    if node_coords is not None:
        coords = np.asarray(node_coords, dtype=np.float32)
        if coords.ndim != 2 or coords.shape[0] != n_inputs or coords.shape[1] < 2:
            raise ValueError(f"node_coords must have shape ({n_inputs}, >=2), got {coords.shape}")
        # Use last 2 spatial axes (e.g. pos_y, pos_z if 3D, or x, y if 2D)
        u = coords[:, -2]
        v = coords[:, -1]
        finite_mask = np.isfinite(u) & np.isfinite(v)
        if np.any(finite_mask):
            u_min, u_max = float(np.min(u[finite_mask])), float(np.max(u[finite_mask]))
            v_min, v_max = float(np.min(v[finite_mask])), float(np.max(v[finite_mask]))
            u_span = max(u_max - u_min, 1e-6)
            v_span = max(v_max - v_min, 1e-6)
            neuron_rc = np.zeros((n_inputs, 2), dtype=np.int64)
            for idx in range(n_inputs):
                if finite_mask[idx]:
                    r_bin = min(grid_rows - 1, max(0, int(((v[idx] - v_min) / v_span) * grid_rows)))
                    c_bin = min(grid_cols - 1, max(0, int(((u[idx] - u_min) / u_span) * grid_cols)))
                else:
                    r_bin = (idx // grid_cols) % grid_rows
                    c_bin = idx % grid_cols
                neuron_rc[idx] = (r_bin, c_bin)

            neuron_dirs = [
                _direction_channel_from_cell_type(node_types[i]) if node_types is not None else None
                for i in range(n_inputs)
            ]
            # Assign each neuron to its local (r, c) cell and matching direction channel (or deterministic ch)
            for idx in range(n_inputs):
                r_bin, c_bin = int(neuron_rc[idx, 0]), int(neuron_rc[idx, 1])
                ch = neuron_dirs[idx] if neuron_dirs[idx] is not None else (idx % channels)
                src_idx = (r_bin * grid_cols + c_bin) * channels + ch
                proj[src_idx, idx] = 1.0
            # Normalize per input neuron
            col_sums = proj.sum(axis=0, keepdims=True)
            nonzero = col_sums > 0
            proj[:, nonzero[0]] /= col_sums[:, nonzero[0]]
            return proj

    # Non-retinotopic core partition: deterministic localized receptive fields per neuron
    rng = rng_from_seed(seed)
    order = np.arange(n_inputs, dtype=np.int64)
    if n_inputs > n_src:
        # Shuffle assignment deterministically so neuron index order doesn't bias quadrants
        rng.shuffle(order)

    for rank, inp_idx in enumerate(order):
        cell_idx = rank % n_cells
        ch = (rank // n_cells) % channels
        src_idx = cell_idx * channels + ch
        proj[src_idx, inp_idx] = 1.0

    # If n_inputs < n_src, attach remaining spatial cells to their nearest assigned neuron in same channel
    if n_inputs < n_src:
        for cell_idx in range(n_cells):
            for ch in range(channels):
                src_idx = cell_idx * channels + ch
                if np.sum(proj[src_idx]) == 0.0:
                    # Pick deterministic local partner in same channel
                    target_rank = (cell_idx * channels + ch) % n_inputs
                    proj[src_idx, order[target_rank]] = 1.0
        col_sums = proj.sum(axis=0, keepdims=True)
        nonzero = col_sums > 0
        proj[:, nonzero[0]] /= col_sums[:, nonzero[0]]

    return proj


def apply_spatial_projection(features: np.ndarray, proj_matrix: np.ndarray) -> np.ndarray:
    """Project `(..., grid_rows, grid_cols, 4)` features to `(..., n_inputs)` float32."""
    arr = np.nan_to_num(np.asarray(features, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    proj = np.asarray(proj_matrix, dtype=np.float32)
    flat = arr.reshape(*arr.shape[:-3], -1)
    if flat.shape[-1] != proj.shape[0]:
        raise ValueError(f"Feature width {flat.shape[-1]} != projection rows {proj.shape[0]}")
    return (flat @ proj).astype(np.float32)


def permute_spatial_cells(
    features: np.ndarray,
    *,
    seed: int = 0,
) -> np.ndarray:
    """Permute the `(grid_rows, grid_cols)` spatial cells (preserving 4 channels per cell) for spatial_shuffle."""
    arr = np.asarray(features, dtype=np.float32)
    if arr.ndim < 3:
        raise ValueError(f"Expected >=3D tensor (..., R, C, 4), got {arr.shape}")
    R, C, Ch = arr.shape[-3], arr.shape[-2], arr.shape[-1]
    n_cells = R * C
    perm = rng_from_seed(seed).permutation(n_cells)
    # Ensure permutation is non-trivial when n_cells > 1
    if n_cells > 1 and np.array_equal(perm, np.arange(n_cells)):
        perm = np.roll(perm, 1)
    flat = arr.reshape(*arr.shape[:-3], n_cells, Ch)
    shuffled = flat[..., perm, :]
    return shuffled.reshape(arr.shape).astype(np.float32)


def spatial_shuffle_projection(
    proj_matrix: np.ndarray,
    *,
    grid_rows: int = 8,
    grid_cols: int = 8,
    channels: int = 4,
    seed: int = 0,
) -> np.ndarray:
    """Permute the spatial cell rows of a `(grid_rows*grid_cols*channels, n_inputs)` projection matrix."""
    proj = np.asarray(proj_matrix, dtype=np.float32)
    n_cells = grid_rows * grid_cols
    expected_rows = n_cells * channels
    if proj.shape[0] != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, got {proj.shape[0]}")
    perm = rng_from_seed(seed).permutation(n_cells)
    if n_cells > 1 and np.array_equal(perm, np.arange(n_cells)):
        perm = np.roll(perm, 1)
    reshaped = proj.reshape(n_cells, channels, proj.shape[1])
    shuffled = reshaped[perm, :, :].reshape(expected_rows, proj.shape[1])
    return shuffled.astype(np.float32)


# ---------------------------------------------------------------------------
# Conventional Baselines
# ---------------------------------------------------------------------------


def _radial_unit_grid(grid_rows: int = 8, grid_cols: int = 8) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:grid_rows, 0:grid_cols].astype(np.float32)
    dx = xx - (grid_cols - 1) * 0.5
    dy = yy - (grid_rows - 1) * 0.5
    dist = np.sqrt(dx * dx + dy * dy)
    safe = np.maximum(dist, 1e-4)
    rx = np.where(dist > 1e-3, dx / safe, 0.0).astype(np.float32)
    ry = np.where(dist > 1e-3, dy / safe, 0.0).astype(np.float32)
    return rx, ry


def compute_radial_divergence_series(features: np.ndarray) -> np.ndarray:
    """Compute per-frame positive radial divergence `(T,)` from `(T, R, C, 4)` features."""
    arr = np.nan_to_num(np.asarray(features, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim != 4 or arr.shape[-1] != 4:
        raise ValueError(f"Expected shape (T, R, C, 4), got {arr.shape}")
    if arr.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)
    rx, ry = _radial_unit_grid(arr.shape[1], arr.shape[2])
    fx = arr[..., 0] - arr[..., 1]
    fy = arr[..., 2] - arr[..., 3]
    div_t = np.sum(fx * rx[None, :, :] + fy * ry[None, :, :], axis=(1, 2))
    return np.maximum(0.0, div_t).astype(np.float32)


def _calibrate_ba_threshold(scores: np.ndarray, y_true: np.ndarray) -> float:
    uniq = np.unique(scores)
    if uniq.size == 0:
        return 0.0
    if uniq.size == 1:
        return float(uniq[0])
    mids = 0.5 * (uniq[:-1] + uniq[1:])
    candidates = np.concatenate([[uniq[0] - 1e-6], mids, [uniq[-1] + 1e-6]])
    yt = np.asarray(y_true, dtype=np.int64)
    pos_n = max(1, int(np.sum(yt == 1)))
    neg_n = max(1, int(np.sum(yt == 0)))
    best_th = float(candidates[0])
    best_ba = -1.0
    for th in candidates:
        pred = (scores >= th).astype(np.int64)
        tp = int(np.sum((yt == 1) & (pred == 1)))
        tn = int(np.sum((yt == 0) & (pred == 0)))
        ba = 0.5 * (tp / pos_n + tn / neg_n)
        if ba > best_ba:
            best_ba = ba
            best_th = float(th)
    return best_th


@dataclass
class DivergenceThresholdBaseline:
    """Positive radial divergence summed over temporal window + calibrated threshold."""

    threshold: float = 0.0
    fitted: bool = False

    def score_clip(self, features: np.ndarray) -> float:
        series = compute_radial_divergence_series(features)
        if series.size == 0:
            return 0.0
        return float(np.mean(series))

    def predict_scores(self, clips_features: Sequence[np.ndarray]) -> np.ndarray:
        return np.asarray([self.score_clip(f) for f in clips_features], dtype=np.float64)

    def fit(self, clips_features: Sequence[np.ndarray], y_true: Sequence[int | bool]) -> "DivergenceThresholdBaseline":
        scores = self.predict_scores(clips_features)
        yt = np.asarray(y_true, dtype=np.int64)
        if scores.size != yt.size or scores.size == 0:
            raise ValueError("clips_features and y_true must be non-empty and equal length")
        self.threshold = _calibrate_ba_threshold(scores, yt)
        self.fitted = True
        return self

    def predict(self, clips_features: Sequence[np.ndarray]) -> np.ndarray:
        scores = self.predict_scores(clips_features)
        return (scores >= self.threshold).astype(np.int64)


def extract_flow_summary_features(features: np.ndarray) -> np.ndarray:
    """Predeclared pooled radial/cardinal summary vector (12 floats) from `(T, R, C, 4)`."""
    arr = np.nan_to_num(np.asarray(features, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim != 4 or arr.shape[-1] != 4:
        raise ValueError(f"Expected shape (T, R, C, 4), got {arr.shape}")
    if arr.shape[0] == 0:
        return np.zeros((12,), dtype=np.float64)

    T, R, C, _ = arr.shape
    rx, ry = _radial_unit_grid(R, C)
    tx, ty = -ry, rx
    fx = arr[..., 0] - arr[..., 1]
    fy = arr[..., 2] - arr[..., 3]
    radial = fx * rx[None, :, :] + fy * ry[None, :, :]
    tangential = fx * tx[None, :, :] + fy * ty[None, :, :]

    rad_sum_t = np.sum(radial, axis=(1, 2))
    pos_rad_t = np.sum(np.maximum(radial, 0.0), axis=(1, 2))
    neg_rad_t = np.sum(np.maximum(-radial, 0.0), axis=(1, 2))
    abs_tan_t = np.sum(np.abs(tangential), axis=(1, 2))
    net_tan_t = np.abs(np.sum(tangential, axis=(1, 2)))

    ch_means = np.mean(arr, axis=(0, 1, 2))
    half_t = max(1, T // 2)
    rad_slope = float(np.mean(rad_sum_t[half_t:]) - np.mean(rad_sum_t[:half_t])) if T > 1 else 0.0

    # Quadrant outward agreement fraction
    q_rad = [
        float(np.mean(radial[:, : R // 2, : C // 2])),
        float(np.mean(radial[:, : R // 2, C // 2 :])),
        float(np.mean(radial[:, R // 2 :, : C // 2])),
        float(np.mean(radial[:, R // 2 :, C // 2 :])),
    ]
    min_q_rad = float(min(q_rad))

    return np.asarray(
        [
            float(np.mean(rad_sum_t)),
            float(np.max(rad_sum_t)),
            float(np.mean(pos_rad_t)),
            float(np.mean(neg_rad_t)),
            float(np.mean(abs_tan_t)),
            float(np.mean(net_tan_t)),
            rad_slope,
            min_q_rad,
            float(ch_means[0]),
            float(ch_means[1]),
            float(ch_means[2]),
            float(ch_means[3]),
        ],
        dtype=np.float64,
    )


class LogRegFlowBaseline:
    """Logistic regression baseline over predeclared pooled radial/cardinal flow summary features."""

    def __init__(self, *, seed: int = 0, C: float = 1.0) -> None:
        self.seed = int(seed)
        self.C = float(C)
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(C=self.C, max_iter=1000, random_state=self.seed)
        self.threshold: float = 0.5
        self.fitted: bool = False

    def _featurize(self, clips_features: Sequence[np.ndarray]) -> np.ndarray:
        return np.vstack([extract_flow_summary_features(f) for f in clips_features])

    def fit(self, clips_features: Sequence[np.ndarray], y_true: Sequence[int | bool]) -> "LogRegFlowBaseline":
        X = self._featurize(clips_features)
        yt = np.asarray(y_true, dtype=np.int64)
        if len(np.unique(yt)) < 2:
            raise ValueError("LogRegFlowBaseline.fit requires both positive and negative examples")
        Xs = self.scaler.fit_transform(X)
        self.clf.fit(Xs, yt)
        probs = self.clf.predict_proba(Xs)[:, 1]
        self.threshold = _calibrate_ba_threshold(probs, yt)
        self.fitted = True
        return self

    def predict_scores(self, clips_features: Sequence[np.ndarray]) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("LogRegFlowBaseline must be fitted before calling predict_scores")
        X = self._featurize(clips_features)
        Xs = self.scaler.transform(X)
        return self.clf.predict_proba(Xs)[:, 1].astype(np.float64)

    def predict(self, clips_features: Sequence[np.ndarray]) -> np.ndarray:
        scores = self.predict_scores(clips_features)
        return (scores >= self.threshold).astype(np.int64)
