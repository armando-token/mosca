"""Unit tests for WAKE MB novelty, habituation/recovery, APL ablation, and controls."""

from __future__ import annotations

import numpy as np

import mosca.data.extract  # noqa: F401
from mosca.graphs.schema import build_mb_fixture_graph
from mosca.wake.encoders import WakeVisualEncoder
from mosca.wake.novelty import (
    CosineMemoryPolicy,
    MBNoveltyPolicy,
    PeriodicPolicy,
    ablate_mb_apl,
    build_mb_csr,
    build_random_sparse_mb_csr,
    rewire_mb_by_degree,
)


def _make_stimulus_pn(enc: WakeVisualEncoder, cx: int, cy: int, val: int = 40) -> np.ndarray:
    img = np.full((96, 96), 185, dtype=np.uint8)
    yy, xx = np.mgrid[0:96, 0:96]
    mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= 18**2
    img[mask] = val
    return enc.encode_pn(img)


def test_mb_habituation_decay_and_slow_recovery() -> None:
    mb_bundle = build_mb_fixture_graph(seed=20261203, cache_namespace="mb_wake")
    mb_csr, audit = build_mb_csr(mb_bundle)
    assert audit["provenance"] == "synthetic_surrogate"
    assert audit["pathway_counts"]["pn->kc"] > 0
    assert audit["pathway_counts"]["kc->mbon"] > 0

    enc = WakeVisualEncoder(n_pn=int(audit["role_counts"]["pn"]), projection_seed=101)
    pn_a = _make_stimulus_pn(enc, 28, 28, val=35)
    pn_b = _make_stimulus_pn(enc, 68, 68, val=35)

    policy = MBNoveltyPolicy(mb_csr, active_fraction=0.08, gamma=0.50, rho=0.05, h_min=0.10)
    policy.reset_session()

    # First exposure is maximally novel
    score_1, diag_1 = policy.step(pn_a)
    assert score_1 > 0.90
    assert 0.04 <= diag_1["active_fraction"] <= 0.15

    # Confirm novel exposure -> gamma=0.50 decay on active KCs
    policy.confirm_novel_exposure()
    score_repeat, _ = policy.step(pn_a)
    assert abs(score_repeat - 0.50) < 0.08

    # Second confirmation drives familiarity further toward h_min
    policy.confirm_novel_exposure()
    score_repeat2, _ = policy.step(pn_a)
    assert score_repeat2 < 0.30

    # Novel distinct stimulus B still elicits high novelty!
    score_b, _ = policy.step(pn_b)
    assert score_b > 0.70

    # Repeated steps on B allow inactive KCs for A to slowly recover toward 1.0
    for _ in range(25):
        policy.step(pn_b)
    score_a_recovered, _ = policy.step(pn_a)
    assert score_a_recovered > score_repeat2


def test_apl_vs_no_apl_and_no_habituation_ablations() -> None:
    mb_bundle = build_mb_fixture_graph(seed=20261203, cache_namespace="mb_wake")
    mb_csr, audit = build_mb_csr(mb_bundle)
    enc = WakeVisualEncoder(n_pn=int(audit["role_counts"]["pn"]), projection_seed=101)
    pn_a = _make_stimulus_pn(enc, 28, 28, val=35)
    pn_b = _make_stimulus_pn(enc, 68, 68, val=35)

    no_apl_csr, no_apl_chk = ablate_mb_apl(mb_csr)
    assert no_apl_chk.valid is True
    assert int((no_apl_csr.signs == -1).sum()) == 0

    pol_apl = MBNoveltyPolicy(mb_csr, active_fraction=0.08, use_apl=True)
    pol_no_apl = MBNoveltyPolicy(no_apl_csr, active_fraction=0.08, use_apl=False)
    pol_no_hab = MBNoveltyPolicy(mb_csr, active_fraction=0.08, gamma=0.0, rho=0.0, use_habituation=False)

    _, diag_apl = pol_apl.step(pn_a)
    _, diag_no_apl = pol_no_apl.step(pn_a)
    # Without APL inhibition, far more KCs activate than the ~8% APL sparse target
    assert diag_no_apl["active_fraction"] > diag_apl["active_fraction"] * 2.0

    # No habituation keeps returning high novelty on repeats
    s1, _ = pol_no_hab.step(pn_a)
    pol_no_hab.confirm_novel_exposure()
    s2, _ = pol_no_hab.step(pn_a)
    assert s1 > 0.90 and s2 > 0.90

    # Cosine memory FIFO=32 and Periodic controls receive identical PN vector
    cos_pol = CosineMemoryPolicy(fifo_size=32)
    c1, _ = cos_pol.step(pn_a)
    assert c1 == 1.0
    cos_pol.confirm_novel_exposure()
    c_rep, _ = cos_pol.step(pn_a)
    c_new, _ = cos_pol.step(pn_b)
    assert c_rep < 0.01
    assert c_new > c_rep

    per_pol = PeriodicPolicy(period_frames=3)
    assert [per_pol.step(pn_a)[0] for _ in range(6)] == [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]


def test_rewired_by_degree_and_random_sparse_controls() -> None:
    mb_bundle = build_mb_fixture_graph(seed=20261203, cache_namespace="mb_wake")
    mb_csr, audit = build_mb_csr(mb_bundle)

    rew_csr, checks = rewire_mb_by_degree(mb_csr, seed=42)
    assert checks.valid is True
    assert checks.duplicates == 0
    assert checks.self_loops == 0
    assert checks.in_degree_l1_diff == 0
    assert checks.out_degree_l1_diff == 0
    assert checks.edge_jaccard < 1.0

    rand_csr = build_random_sparse_mb_csr(mb_csr, seed=42)
    assert rand_csr.n_nodes == mb_csr.n_nodes
    assert rand_csr.n_edges > 0

    enc = WakeVisualEncoder(n_pn=int(audit["role_counts"]["pn"]), projection_seed=101)
    pn_a = _make_stimulus_pn(enc, 28, 28)
    s_rew, _ = MBNoveltyPolicy(rew_csr).step(pn_a)
    s_rnd, _ = MBNoveltyPolicy(rand_csr).step(pn_a)
    assert 0.0 <= s_rew <= 1.0
    assert 0.0 <= s_rnd <= 1.0
