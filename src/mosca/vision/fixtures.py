"""Deterministic synthetic visual fixtures and the `visual_fixture` looming circuit."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse

from mosca.seeds import derive_seed
from mosca.vision.render import generate_analytical_flow, render_clip_frames


@dataclass
class VisualFixtureGraph:
    """Array/CSR representation of the synthetic `visual_fixture` looming circuit.

    Compatible directly with `mosca.factory.{lif,recipes,export}` without requiring `mosca.graphs`.
    """

    name: str
    provenance: str
    n_nodes: int
    n_edges: int
    row_ptr: np.ndarray
    dst: np.ndarray
    weights: np.ndarray
    input_nodes: np.ndarray
    output_nodes: np.ndarray
    node_thresh: np.ndarray
    node_types: list[str]
    node_layers: list[str]
    node_coords: np.ndarray
    metadata: dict[str, Any]

    def to_csr_matrix(self) -> sparse.csr_matrix:
        return sparse.csr_matrix(
            (self.weights.astype(np.float64), self.dst.astype(np.int32), self.row_ptr.astype(np.int32)),
            shape=(self.n_nodes, self.n_nodes),
        )


def make_fixture_flow_field(
    family: str = "looming",
    *,
    t_steps: int = 20,
    height: int = 32,
    width: int = 32,
    master_seed: int = 20261203,
    variant: str = "fixture",
) -> np.ndarray:
    """Generate a deterministic Level A analytical flow field `(T, H, W, 2)` float32."""
    seed = derive_seed(master_seed, "vision_fixture_flow", "dev", family, variant)
    spec = {
        "case_id": f"fixture_flow_{family}",
        "family": family,
        "seed": str(seed),
        "t_steps": int(t_steps),
        "height": int(height),
        "width": int(width),
    }
    return generate_analytical_flow(spec)


def make_fixture_clip(
    family: str = "looming",
    *,
    t_steps: int = 20,
    height: int = 96,
    width: int = 96,
    master_seed: int = 20261203,
    variant: str = "fixture",
) -> np.ndarray:
    """Generate a deterministic Level B rendered grayscale clip `(T, H, W)` uint8."""
    seed = derive_seed(master_seed, "vision_fixture_clip", "dev", family, variant)
    spec = {
        "case_id": f"fixture_clip_{family}",
        "family": family,
        "seed": str(seed),
        "t_steps": int(t_steps),
        "height": int(height),
        "width": int(width),
    }
    return render_clip_frames(spec)


def build_visual_fixture_arrays(
    *,
    grid_rows: int = 8,
    grid_cols: int = 8,
    channels: int = 4,
) -> VisualFixtureGraph:
    """Build deterministic `visual_fixture` circuit:
    radial ON/OFF local detectors (T4/T5) -> LPLC2 radial sum + LC4 velocity
    -> LPi opponent inhibition -> DNp01 readout.
    """
    n_inputs = grid_rows * grid_cols * channels  # 256
    n_lplc2 = 4
    n_lc4 = 4
    n_lpi_in = 4
    n_lpi_tan = 4
    n_outputs = 1  # DNp01

    off_lplc2 = n_inputs
    off_lc4 = off_lplc2 + n_lplc2
    off_lpi_in = off_lc4 + n_lc4
    off_lpi_tan = off_lpi_in + n_lpi_in
    off_dnp01 = off_lpi_tan + n_lpi_tan
    n_nodes = off_dnp01 + n_outputs

    node_types: list[str] = []
    node_layers: list[str] = []
    node_coords = np.zeros((n_nodes, 3), dtype=np.float32)
    node_thresh = np.ones((n_nodes,), dtype=np.float64)

    ch_dirs = (
        (1.0, 0.0),   # +x
        (-1.0, 0.0),  # -x
        (0.0, 1.0),   # +y
        (0.0, -1.0),  # -y
    )
    ch_suffix = ("a", "b", "d", "c")

    for r in range(grid_rows):
        for c in range(grid_cols):
            for ch in range(channels):
                idx = (r * grid_cols + c) * channels + ch
                node_types.append(f"T4{ch_suffix[ch]}")
                node_layers.append("sensory")
                node_coords[idx] = (0.0, float(c), float(r))
                node_thresh[idx] = 0.08

    q_centers = ((1.5, 1.5), (5.5, 1.5), (1.5, 5.5), (5.5, 5.5))
    for q in range(n_lplc2):
        node_types.append("LPLC2")
        node_layers.append("feature")
        node_coords[off_lplc2 + q] = (1.0, q_centers[q][0], q_centers[q][1])
        node_thresh[off_lplc2 + q] = 0.55

    for q in range(n_lc4):
        node_types.append("LC4")
        node_layers.append("feature")
        node_coords[off_lc4 + q] = (1.0, q_centers[q][0], q_centers[q][1])
        node_thresh[off_lc4 + q] = 0.50

    for q in range(n_lpi_in):
        node_types.append("LPi")
        node_layers.append("inhibitory")
        node_coords[off_lpi_in + q] = (1.5, q_centers[q][0], q_centers[q][1])
        node_thresh[off_lpi_in + q] = 0.25

    for q in range(n_lpi_tan):
        node_types.append("LPi")
        node_layers.append("inhibitory")
        node_coords[off_lpi_tan + q] = (1.5, q_centers[q][0], q_centers[q][1])
        node_thresh[off_lpi_tan + q] = 0.28

    node_types.append("DNp01")
    node_layers.append("output")
    node_coords[off_dnp01] = (2.0, 3.5, 3.5)
    node_thresh[off_dnp01] = 1.60

    # Build directed edges (pre, post, weight)
    edges: dict[tuple[int, int], float] = {}

    def add_edge(pre: int, post: int, w: float) -> None:
        if pre == post or abs(w) < 1e-8:
            return
        edges[(pre, post)] = edges.get((pre, post), 0.0) + float(w)

    cx = (grid_cols - 1) * 0.5
    cy = (grid_rows - 1) * 0.5
    half_r = grid_rows // 2
    half_c = grid_cols // 2

    for r in range(grid_rows):
        for c in range(grid_cols):
            dx = float(c) - cx
            dy = float(r) - cy
            dist = math.sqrt(dx * dx + dy * dy)
            if dist < 1e-6:
                continue
            rx = dx / dist
            ry = dy / dist
            q = (2 if r >= half_r else 0) + (1 if c >= half_c else 0)
            opp_q = 3 - q

            for ch in range(channels):
                src = (r * grid_cols + c) * channels + ch
                ux, uy = ch_dirs[ch]
                dot = rx * ux + ry * uy
                cross = abs(rx * uy - ry * ux)

                # Radial outward -> quadrant LPLC2 and LC4
                if dot > 0.20:
                    add_edge(src, off_lplc2 + q, 1.45 * dot)
                    add_edge(src, off_lc4 + q, 1.15 * dot)

                # Radial inward -> local and opposite-quadrant LPi_in (suppresses translation/receding/noise)
                if dot < -0.20:
                    inward = -dot
                    add_edge(src, off_lpi_in + q, 1.15 * inward)
                    add_edge(src, off_lpi_in + opp_q, 0.85 * inward)

                # Tangential -> LPi_tan (suppresses rotation/noise)
                if cross > 0.50:
                    add_edge(src, off_lpi_tan + q, 0.70 * cross)

    # Feature -> feature & readout wiring
    for q in range(4):
        lplc2_idx = off_lplc2 + q
        lc4_idx = off_lc4 + q
        lpi_in_idx = off_lpi_in + q
        lpi_tan_idx = off_lpi_tan + q

        # LPLC2 reinforces LC4 and drives DNp01
        add_edge(lplc2_idx, lc4_idx, 0.35)
        add_edge(lplc2_idx, off_dnp01, 1.35)
        add_edge(lc4_idx, off_dnp01, 0.45)

        # LPi opponent inhibition onto LPLC2 (local + neighbor) and DNp01
        add_edge(lpi_in_idx, lplc2_idx, -1.10)
        add_edge(lpi_in_idx, off_lplc2 + ((q + 1) % 4), -0.45)
        add_edge(lpi_in_idx, off_dnp01, -0.45)

        add_edge(lpi_tan_idx, lplc2_idx, -0.35)
        add_edge(lpi_tan_idx, off_dnp01, -0.25)

    # Convert to sorted CSR
    sorted_items = sorted(edges.items(), key=lambda kv: (kv[0][0], kv[0][1]))
    row_counts = np.zeros((n_nodes,), dtype=np.int64)
    dst_list: list[int] = []
    w_list: list[float] = []
    for (pre, post), w in sorted_items:
        row_counts[pre] += 1
        dst_list.append(pre if False else post)
        w_list.append(w)

    row_ptr = np.zeros((n_nodes + 1,), dtype=np.uint32)
    row_ptr[1:] = np.cumsum(row_counts, dtype=np.uint32)
    dst = np.asarray(dst_list, dtype=np.uint32)
    weights = np.asarray(w_list, dtype=np.float64)

    input_nodes = np.arange(n_inputs, dtype=np.uint32)
    output_nodes = np.asarray([off_dnp01], dtype=np.uint32)

    return VisualFixtureGraph(
        name="visual_fixture",
        provenance="synthetic_surrogate",
        n_nodes=n_nodes,
        n_edges=len(w_list),
        row_ptr=row_ptr,
        dst=dst,
        weights=weights,
        input_nodes=input_nodes,
        output_nodes=output_nodes,
        node_thresh=node_thresh,
        node_types=node_types,
        node_layers=node_layers,
        node_coords=node_coords,
        metadata={
            "grid_rows": grid_rows,
            "grid_cols": grid_cols,
            "channels": channels,
            "n_lplc2": n_lplc2,
            "n_lc4": n_lc4,
            "n_lpi": n_lpi_in + n_lpi_tan,
            "n_dnp01": n_outputs,
        },
    )
