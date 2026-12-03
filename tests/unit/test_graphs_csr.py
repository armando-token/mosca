"""Unit tests for CSR export, dense node indexing, reachability, and degeneracy checks."""

from __future__ import annotations

import numpy as np

from mosca.graphs.csr import (
    build_csr_from_bundle,
    build_csr_from_edges,
    count_paths_to_output,
    detect_silent_or_saturated,
    reachable_input_nodes,
)
from mosca.graphs.schema import build_cx_fixture_graph, build_mb_fixture_graph, build_visual_fixture_graph


def test_csr_dense_indexing_and_scipy_conversion() -> None:
    bundle = build_visual_fixture_graph(seed=20261203)
    csr = build_csr_from_bundle(bundle)

    assert csr.n_nodes == bundle.nodes.num_rows
    assert csr.n_edges == bundle.edges.num_rows
    assert csr.row_ptr[0] == 0
    assert int(csr.row_ptr[-1]) == csr.n_edges
    assert np.all(np.diff(csr.row_ptr.astype(np.int64)) >= 0)
    assert np.all(csr.dst < csr.n_nodes)

    mat = csr.to_scipy_csr(signed=True)
    assert mat.shape == (csr.n_nodes, csr.n_nodes)
    assert mat.nnz == csr.n_edges

    # Verify reachability from all 64 sensory inputs to DNp01 output
    reach = reachable_input_nodes(csr)
    assert len(reach) == 64
    assert count_paths_to_output(csr) == 64

    silent, reason = detect_silent_or_saturated(csr)
    assert silent is False
    assert reason is None


def test_csr_drops_zero_sign_and_detects_silent_graph() -> None:
    # Edge 0->1 has sign=0 (unknown), edge 1->2 has sign=+1 -> 0->2 unreachable once sign=0 dropped
    csr = build_csr_from_edges(
        name="silent_test",
        n_nodes=3,
        edges=[(0, 1, 10.0, 0), (1, 2, 10.0, 1)],
        input_nodes=[0],
        output_nodes=[2],
        drop_zero_sign=True,
    )
    assert csr.dropped_zero_sign_edges == 1
    assert count_paths_to_output(csr) == 0
    silent, reason = detect_silent_or_saturated(csr)
    assert silent is True
    assert reason == "no_paths_to_output"


def test_mb_and_cx_fixture_csr_reachability() -> None:
    mb = build_mb_fixture_graph(seed=101, cache_namespace="mb_wake")
    mb_csr = build_csr_from_bundle(mb)
    assert count_paths_to_output(mb_csr) == len(mb.input_node_indices) * len(mb.output_node_indices)
    assert detect_silent_or_saturated(mb_csr)[0] is False

    cx = build_cx_fixture_graph(seed=101)
    cx_csr = build_csr_from_bundle(cx)
    assert count_paths_to_output(cx_csr) > 0
    assert detect_silent_or_saturated(cx_csr)[0] is False
