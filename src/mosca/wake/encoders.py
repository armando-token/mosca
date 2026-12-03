"""Leak-free visual-to-PN encoder (4x4 histogram + Sobel orientation + coarse stats -> D=128 -> PN)."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from mosca.seeds import rng_from_seed


def compute_frame_hash(frame: np.ndarray) -> str:
    """Compute a deterministic content hash for a raw image frame (no labels/IDs)."""
    arr = np.ascontiguousarray(np.asarray(frame))
    h = hashlib.sha256()
    h.update(str(arr.shape).encode("utf-8"))
    h.update(str(arr.dtype).encode("utf-8"))
    h.update(arr.tobytes())
    return h.hexdigest()[:24]


def _to_grayscale_float32(frame: np.ndarray) -> np.ndarray:
    arr = np.asarray(frame, dtype=np.float32)
    if arr.ndim == 3:
        if arr.shape[-1] == 1:
            arr = arr[..., 0]
        elif arr.shape[-1] >= 3:
            # Luminance weighting across RGB channels (never uses color as a label channel)
            arr = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        else:
            arr = np.mean(arr, axis=-1)
    elif arr.ndim != 2:
        raise ValueError(f"Expected 2D or 3D image frame, got shape {arr.shape}")
    return np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0).astype(np.float32)


def _normalize_contrast(gray: np.ndarray) -> np.ndarray:
    """Affine brightness/exposure normalization mapping [-2*sigma, +2*sigma] into [0, 1]."""
    std = float(np.std(gray))
    if not math.isfinite(std) or std < 1e-3:
        return np.full(gray.shape, 0.5, dtype=np.float32)
    mean = float(np.mean(gray))
    norm = 0.5 + (gray - mean) / (4.0 * std)
    return np.clip(norm, 0.0, 1.0).astype(np.float32)


def _sobel_gradients(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy 3x3 Sobel gradients (deterministic, single-thread, zero OpenCV thread state)."""
    padded = np.pad(img, ((1, 1), (1, 1)), mode="edge")
    gx = (
        -1.0 * padded[:-2, :-2]
        + 1.0 * padded[:-2, 2:]
        - 2.0 * padded[1:-1, :-2]
        + 2.0 * padded[1:-1, 2:]
        - 1.0 * padded[2:, :-2]
        + 1.0 * padded[2:, 2:]
    )
    gy = (
        -1.0 * padded[:-2, :-2]
        - 2.0 * padded[:-2, 1:-1]
        - 1.0 * padded[:-2, 2:]
        + 1.0 * padded[2:, :-2]
        + 2.0 * padded[2:, 1:-1]
        + 1.0 * padded[2:, 2:]
    )
    return gx.astype(np.float32), gy.astype(np.float32)


def encode_frame_features(
    frame: np.ndarray,
    *,
    grid_rows: int = 4,
    grid_cols: int = 4,
    hist_bins: int = 4,
    edge_bins: int = 8,
    feature_dim: int = 128,
) -> np.ndarray:
    """Encode a single image frame into a leak-free L2-normalized `D=128` float32 feature vector.

    Composition (default 4x4 grid, hist_bins=4, edge_bins=8 -> D=128):
      - `4x4` spatial grayscale intensity histogram (`4` bins/cell = 64 dims)
      - `2x2` quadrant Sobel gradient orientation histogram (`8` bins/quadrant = 32 dims)
      - `4x4` coarse local mean & std stats (`2` values/cell = 32 dims)
    Total = 64 + 32 + 32 = 128 dimensions, strictly pixel-derived (zero IDs/labels/VLM embeddings).
    """
    gray = _to_grayscale_float32(frame)
    norm = _normalize_contrast(gray)
    H, W = norm.shape

    r_edges = np.linspace(0, H, grid_rows + 1, dtype=np.int64)
    c_edges = np.linspace(0, W, grid_cols + 1, dtype=np.int64)

    # 1. 4x4 spatial intensity histogram (4 bins) + coarse mean/std stats (2 per cell)
    hist_feats = np.zeros((grid_rows, grid_cols, hist_bins), dtype=np.float32)
    stat_feats = np.zeros((grid_rows, grid_cols, 2), dtype=np.float32)
    bin_edges = np.linspace(0.0, 1.0, hist_bins + 1, dtype=np.float32)

    for r in range(grid_rows):
        r0, r1 = int(r_edges[r]), int(r_edges[r + 1])
        if r1 <= r0:
            continue
        for c in range(grid_cols):
            c0, c1 = int(c_edges[c]), int(c_edges[c + 1])
            if c1 <= c0:
                continue
            patch = norm[r0:r1, c0:c1]
            counts, _ = np.histogram(patch, bins=bin_edges)
            total = float(patch.size)
            hist_feats[r, c] = counts.astype(np.float32) / max(1.0, total)
            stat_feats[r, c, 0] = float(np.mean(patch))
            stat_feats[r, c, 1] = float(np.std(patch))

    # Remove global spatial DC bias so uniform background does not dominate spatial similarity
    hist_centered = hist_feats - np.mean(hist_feats, axis=(0, 1), keepdims=True)
    stat_centered = stat_feats - np.mean(stat_feats, axis=(0, 1), keepdims=True)

    # 2. 2x2 quadrant Sobel edge orientation histogram (8 signed orientation bins over [-pi, pi))
    gx, gy = _sobel_gradients(norm)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = np.arctan2(gy, gx)  # [-pi, pi]
    # Map [-pi, pi] -> [0, edge_bins)
    ang_bins = np.floor(((ang + math.pi) / (2.0 * math.pi)) * edge_bins).astype(np.int64) % edge_bins

    q_rows = max(1, grid_rows // 2)
    q_cols = max(1, grid_cols // 2)
    qr_edges = np.linspace(0, H, q_rows + 1, dtype=np.int64)
    qc_edges = np.linspace(0, W, q_cols + 1, dtype=np.int64)
    edge_feats = np.zeros((q_rows, q_cols, edge_bins), dtype=np.float32)

    for qr in range(q_rows):
        r0, r1 = int(qr_edges[qr]), int(qr_edges[qr + 1])
        if r1 <= r0:
            continue
        for qc in range(q_cols):
            c0, c1 = int(qc_edges[qc]), int(qc_edges[qc + 1])
            if c1 <= c0:
                continue
            b_sub = ang_bins[r0:r1, c0:c1].ravel()
            m_sub = mag[r0:r1, c0:c1].ravel()
            edge_feats[qr, qc] = np.bincount(b_sub, weights=m_sub, minlength=edge_bins).astype(np.float32)

    # Normalize each block to balanced energy so edges, spatial histograms, and local stats contribute comparably
    hist_flat = hist_centered.reshape(-1)
    h_norm = float(np.linalg.norm(hist_flat))
    if h_norm > 1e-4:
        hist_flat = hist_flat / (h_norm + 0.05)

    edge_flat = edge_feats.reshape(-1)
    e_norm = float(np.linalg.norm(edge_flat))
    if e_norm > 1e-4:
        edge_flat = edge_flat / (e_norm + 0.05)

    stat_flat = stat_centered.reshape(-1)
    s_norm = float(np.linalg.norm(stat_flat))
    if s_norm > 1e-4:
        stat_flat = stat_flat / (s_norm + 0.05)

    vec = np.concatenate([hist_flat, edge_flat, stat_flat]).astype(np.float32)

    if vec.size < feature_dim:
        vec = np.pad(vec, (0, feature_dim - vec.size), mode="constant")
    elif vec.size > feature_dim:
        vec = vec[:feature_dim]

    v_norm = float(np.linalg.norm(vec))
    if v_norm > 1e-8:
        vec = vec / v_norm
    return vec.astype(np.float32)


def build_pn_projection_matrix(
    feature_dim: int,
    n_pn: int,
    seed: int,
    *,
    mode: str = "orthogonal",
) -> np.ndarray:
    """Build deterministic `(feature_dim, n_pn)` projection matrix from `seed`."""
    if feature_dim <= 0 or n_pn <= 0:
        raise ValueError(f"Invalid projection dimensions: ({feature_dim}, {n_pn})")
    rng = rng_from_seed(int(seed))

    if mode == "orthogonal":
        if n_pn >= feature_dim:
            mat = rng.normal(0.0, 1.0, size=(n_pn, feature_dim))
            q, _ = np.linalg.qr(mat, mode="reduced")
            proj = q.T.astype(np.float32)
        else:
            mat = rng.normal(0.0, 1.0, size=(feature_dim, n_pn))
            q, _ = np.linalg.qr(mat, mode="reduced")
            proj = (q * math.sqrt(float(feature_dim) / float(n_pn))).astype(np.float32)
        return proj

    if mode == "sparse_gaussian":
        mat = rng.normal(0.0, 1.0, size=(feature_dim, n_pn))
        mask = rng.random(size=(feature_dim, n_pn)) < (1.0 / 3.0)
        mat = np.where(mask, mat, 0.0)
        col_norms = np.linalg.norm(mat, axis=0, keepdims=True)
        safe = np.where(col_norms > 1e-6, col_norms, 1.0)
        return (mat / safe * math.sqrt(float(feature_dim) / float(max(1, n_pn)))).astype(np.float32)

    raise ValueError(f"Unsupported projection mode: {mode!r}")


@dataclass
class WakeVisualEncoder:
    """Deterministic leak-free visual-to-PN encoder shared identically across all compared policies."""

    n_pn: int
    projection_seed: int = 101
    grid_rows: int = 4
    grid_cols: int = 4
    hist_bins: int = 4
    edge_bins: int = 8
    feature_dim: int = 128
    projection_mode: str = "orthogonal"
    nonnegative_pn: bool = True

    def __post_init__(self) -> None:
        self.proj_matrix = build_pn_projection_matrix(
            self.feature_dim,
            self.n_pn,
            self.projection_seed,
            mode=self.projection_mode,
        )

    def encode_feature_128(self, frame: np.ndarray) -> np.ndarray:
        return encode_frame_features(
            frame,
            grid_rows=self.grid_rows,
            grid_cols=self.grid_cols,
            hist_bins=self.hist_bins,
            edge_bins=self.edge_bins,
            feature_dim=self.feature_dim,
        )

    def encode_pn(self, frame: np.ndarray) -> np.ndarray:
        feat = self.encode_feature_128(frame)
        return self.project_feature_to_pn(feat)

    def project_feature_to_pn(self, feat_128: np.ndarray) -> np.ndarray:
        z = np.asarray(feat_128, dtype=np.float32) @ self.proj_matrix
        if self.nonnegative_pn:
            pn = np.maximum(0.0, z)
            if float(np.linalg.norm(pn)) <= 1e-8:
                pn = np.abs(z)
        else:
            pn = z
        norm = float(np.linalg.norm(pn))
        if norm > 1e-8:
            pn = pn / norm
        return pn.astype(np.float32)

    def spec_dict(self) -> dict[str, Any]:
        return {
            "grid_rows": self.grid_rows,
            "grid_cols": self.grid_cols,
            "hist_bins": self.hist_bins,
            "edge_bins": self.edge_bins,
            "feature_dim": self.feature_dim,
            "n_pn": self.n_pn,
            "projection_seed": self.projection_seed,
            "projection_mode": self.projection_mode,
            "nonnegative_pn": self.nonnegative_pn,
            "leak_free_constraints": [
                "grayscale_only_no_label_colors",
                "no_object_id_features",
                "no_vlm_embeddings",
            ],
        }
