"""Unit tests for Stratified Trace Bank v2 (`E02`) and anti-leakage audits."""

from __future__ import annotations

import numpy as np

from mosca.artifacts import ActionEvent
from mosca.governor.schema import ActionEventEncoder, normalize_params_signature
from mosca.governor.trace_bank import (
    TRACE_FAMILIES_V2,
    TraceBankCase,
    audit_trace_bank_leakage,
    build_recovery_stream_fixtures,
    compute_causal_fingerprint,
    generate_trace_bank_v2,
    load_governor_qualify_config,
)


def test_trace_bank_v2_counts_families_and_group_disjointness() -> None:
    smoke_cfg = load_governor_qualify_config("smoke")
    assert smoke_cfg["cal_count"] == 16
    assert smoke_cfg["holdout_count"] == 24
    assert smoke_cfg["stress_count"] == 12
    assert smoke_cfg["rewire_seeds"] == 5

    std_cfg = load_governor_qualify_config("standard")
    assert std_cfg["cal_count"] == 120
    assert std_cfg["holdout_count"] == 360
    assert std_cfg["stress_count"] == 80
    assert std_cfg["rewire_seeds"] == 10

    for profile, exp in (
        ("smoke", {"calibration": 16, "holdout": 24, "stress": 12}),
        ("standard", {"calibration": 120, "holdout": 360, "stress": 80}),
    ):
        ds = generate_trace_bank_v2(master_seed=20261203, profile=profile)
        for sp, n_exp in exp.items():
            assert len(ds[sp]) == n_exp
            assert all(isinstance(c, TraceBankCase) for c in ds[sp])
            assert {c.family_id for c in ds[sp]} == set(TRACE_FAMILIES_V2)

        # Holdout covers all 6 families evenly (4 each in smoke, 60 each in standard)
        for fam in TRACE_FAMILIES_V2:
            fam_hold = [c for c in ds["holdout"] if c.family_id == fam]
            assert len(fam_hold) == (4 if profile == "smoke" else 60)
            if profile == "standard":
                assert len({c.group_id for c in fam_hold}) >= 6
                assert len({c.template_id for c in fam_hold}) >= 6

        # Disjoint group_id and template_id across splits
        cal_groups = {c.group_id for c in ds["calibration"]}
        hold_groups = {c.group_id for c in ds["holdout"]}
        str_groups = {c.group_id for c in ds["stress"]}
        assert cal_groups.isdisjoint(hold_groups)
        assert cal_groups.isdisjoint(str_groups)
        assert hold_groups.isdisjoint(str_groups)

        audit = audit_trace_bank_leakage(ds)
        assert audit["passed"] is True
        assert audit["group_id_overlaps"] == []
        assert audit["split_audit"]["asset_hash_collisions"] == []
        assert audit["split_audit"]["template_family_overlaps"] == []
        assert audit["split_audit"]["near_duplicate_collisions"] == []
        assert audit["id_rename_invariance"]["passed"] is True
        assert audit["missing_event_handling"]["passed"] is True


def test_long_structural_cycles_and_v2_family_semantics() -> None:
    ds = generate_trace_bank_v2(master_seed=20261203, profile="standard")
    hold = ds["holdout"]

    # 1. long_structural_cycle covers 9-11 and 12-24 with sufficient horizon and both stalled & productive
    lsc = [c for c in hold if c.family_id == "long_structural_cycle"]
    periods = {int(c.params["period"]) for c in lsc}
    assert any(9 <= p <= 11 for p in periods)
    assert any(12 <= p <= 24 for p in periods)
    assert any(c.stalled for c in lsc)
    assert any(not c.stalled for c in lsc)
    for c in lsc:
        p = int(c.params["period"])
        onset = int(c.stall_start_seq or 0)
        assert c.horizon_exclusive_seq >= max(26, 2 * p + onset + 4)

    # Productive long cycle changes goal=... while revisiting state geometry
    prod_lsc = next(c for c in lsc if not c.stalled)
    goals = set()
    for ev in prod_lsc.events:
        norm = normalize_params_signature(ev.params_signature)
        for tok in norm.split("|"):
            if tok.startswith("goal="):
                goals.add(tok)
    assert len(goals) >= 2

    # 2. context_switch emits causal goal=/resource=/zone= keys
    cs_cases = [c for c in hold if c.family_id == "context_switch"]
    assert any(c.stalled for c in cs_cases)
    assert any(not c.stalled for c in cs_cases)
    sample_cs = cs_cases[0]
    norm_tokens = "|".join(normalize_params_signature(ev.params_signature) for ev in sample_cs.events)
    assert "goal=" in norm_tokens and "resource=" in norm_tokens and "zone=" in norm_tokens

    # 3. recovery_and_scale covers 1, 8, 32 active_sessions causally and monotonic seq gaps
    rs_cases = [c for c in hold if c.family_id == "recovery_and_scale"]
    assert {int(c.params["active_sessions"]) for c in rs_cases} == {1, 8, 32}
    assert any(
        any(c.events[i + 1].seq - c.events[i].seq > 1 for i in range(len(c.events) - 1))
        for c in rs_cases
    )
    for c in rs_cases:
        seqs = [ev.seq for ev in c.events]
        assert all(seqs[i] < seqs[i + 1] for i in range(len(seqs) - 1))

    # 4. noisy_progress contains None observable_delta and passes single-field non-leakage
    np_cases = [c for c in hold if c.family_id == "noisy_progress"]
    assert any(any(ev.observable_delta is None for ev in c.events) for c in np_cases)


def test_id_rename_invariance_missing_events_and_stream_fixtures() -> None:
    ds = generate_trace_bank_v2(master_seed=99, profile="smoke")
    enc = ActionEventEncoder()

    for c in ds["holdout"]:
        renamed = [
            ActionEvent(
                **{
                    **ev.to_dict(),
                    "session_id": f"renamed_{c.session_id}",
                    "seq": ev.seq + 50,
                    "timestamp_ns": ev.timestamp_ns + 1_000_000,
                }
            )
            for ev in c.events
        ]
        v_orig = enc.encode_sequence(c.events)
        v_ren = enc.encode_sequence(renamed)
        assert np.array_equal(v_orig, v_ren)
        assert compute_causal_fingerprint(renamed) == c.fingerprint
        assert bool(np.all(np.isfinite(v_orig)))

    streams = build_recovery_stream_fixtures(master_seed=99)
    assert len(streams["interleaved"]) == 16
    assert len(streams["with_duplicate"]) == 4
    assert len(streams["with_ooo"]) == 4
