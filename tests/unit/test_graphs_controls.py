"""Unit tests for stratified directed double-edge-swap rewiring, shuffling, and ablation."""

from __future__ import annotations

from mosca.graphs.controls import (
    ablate_edges,
    rewire_directed_stratified,
    shuffle_weights_within_strata,
)
from mosca.graphs.csr import build_csr_from_bundle, build_csr_from_edges
from mosca.graphs.schema import build_mb_fixture_graph, build_visual_fixture_graph


def test_stratified_directed_rewire_invariants() -> None:
    bundle = build_visual_fixture_graph(seed=20261203)
    orig_csr = build_csr_from_bundle(bundle)

    rewired_a, checks_a = rewire_directed_stratified(orig_csr, seed=42)
    rewired_b, checks_b = rewire_directed_stratified(orig_csr, seed=42)

    # Deterministic across identical seeds
    assert rewired_a.dst.tolist() == rewired_b.dst.tolist()
    assert rewired_a.weights.tolist() == rewired_b.weights.tolist()
    assert checks_a.to_dict() == checks_b.to_dict()

    # Mandatory structural invariants
    assert checks_a.duplicates == 0
    assert checks_a.self_loops == 0
    assert checks_a.in_degree_l1_diff == 0
    assert checks_a.out_degree_l1_diff == 0
    assert checks_a.weight_multiset_preserved is True
    assert checks_a.edge_jaccard < 1.0
    assert checks_a.swap_acceptance_pct > 0.0
    assert checks_a.paths_to_output > 0
    assert checks_a.silent_or_saturated_flag is False
    assert checks_a.valid is True


def test_immutable_stratum_detection() -> None:
    # Single-hub star stratum (feature -> output) cannot swap targets without creating duplicates
    # while sensory -> feature can swap freely.
    edges = [
        (0, 2, 10.0, 1),
        (1, 3, 12.0, 1),
        (2, 4, 20.0, 1),
        (3, 4, 25.0, 1),
    ]
    csr = build_csr_from_edges(
        name="star_stratum",
        n_nodes=5,
        edges=edges,
        node_roles=["sensory", "sensory", "feature", "feature", "output"],
        input_nodes=[0, 1],
        output_nodes=[4],
    )
    rewired, checks = rewire_directed_stratified(csr, seed=7)
    assert checks.duplicates == 0
    assert checks.self_loops == 0
    assert checks.in_degree_l1_diff == 0
    assert checks.out_degree_l1_diff == 0
    assert "sign=1|feature->output" in checks.immutable_strata
    assert checks.edge_jaccard < 1.0
    assert checks.valid is True


def test_weight_shuffle_and_ablation_controls() -> None:
    mb = build_mb_fixture_graph(seed=20261203, cache_namespace="mb_wake")
    csr = build_csr_from_bundle(mb)

    shuf_csr, shuf_checks = shuffle_weights_within_strata(csr, seed=99)
    assert shuf_checks.edge_jaccard == 1.0
    assert shuf_checks.in_degree_l1_diff == 0
    assert shuf_checks.out_degree_l1_diff == 0
    assert shuf_checks.weight_multiset_preserved is True
    assert shuf_checks.valid is True
    assert shuf_csr.weights.tolist() != csr.weights.tolist()

    # Ablate APL inhibitory connections
    abl_csr, abl_checks = ablate_edges(
        csr,
        ablate_src_roles={"apl"},
        control_name="no_apl",
    )
    assert abl_checks.duplicates == 0
    assert abl_checks.self_loops == 0
    assert abl_csr.n_edges < csr.n_edges
    assert int((abl_csr.signs == -1).sum()) == 0
    assert abl_checks.valid is True
