"""Unit tests for mosca.seeds."""

from __future__ import annotations

from pathlib import Path

from mosca.artifacts import read_jsonl
from mosca.seeds import (
    audit_split_cases,
    derive_seed,
    format_seed_fields,
    make_rng,
)


def test_derive_seed_deterministic_and_distinct() -> None:
    s1 = derive_seed(20261203, "factory", "holdout", "sess_0", "base")
    s2 = derive_seed(20261203, "factory", "holdout", "sess_0", "base")
    s3 = derive_seed(20261203, "factory", "calibration", "sess_0", "base")
    s4 = derive_seed(20261203, "wake", "holdout", "sess_0", "base")
    assert s1 == s2
    assert isinstance(s1, int) and 0 <= s1 < (1 << 64)
    assert len({s1, s3, s4}) == 3


def test_make_rng_reproducible_and_64bit_format() -> None:
    r1 = make_rng(42, "gov", "cal", "s1").integers(0, 100000, size=8).tolist()
    r2 = make_rng(42, "gov", "cal", "s1").integers(0, 100000, size=8).tolist()
    assert r1 == r2

    big_seed = (1 << 62) + 1234567890123
    fields = format_seed_fields(big_seed)
    assert fields["seed_str"] == str(big_seed)
    assert int(fields["seed_hex"], 16) == big_seed
    assert fields["seed_u32"] == (big_seed & 0xFFFFFFFF)


def test_audit_split_cases_fixture_clean() -> None:
    fixtures_dir = Path(__file__).resolve().parents[1] / "fixtures"
    cases = read_jsonl(fixtures_dir / "sample_cases.jsonl")
    report = audit_split_cases(cases)
    assert report.passed is True
    assert report.total_cases == 4
    assert report.asset_hash_collisions == []
    assert report.template_family_overlaps == []
    assert report.near_duplicate_collisions == []
    assert report.balance_by_split_family["holdout"]["looming"]["cases"] == 1
    assert report.balance_by_split_family["holdout"]["translation"]["cases"] == 1


def test_audit_split_cases_detects_cross_split_leakage() -> None:
    cases = [
        {
            "case_id": "c1",
            "session_id": "s1",
            "split": "calibration",
            "family": "looming",
            "template_id": "tpl_shared",
            "seed": "1",
            "asset_hash": "ah_same",
            "metadata": {"speed": 1.5001},
        },
        {
            "case_id": "c2",
            "session_id": "s2",
            "split": "holdout",
            "family": "looming",
            "template_id": "tpl_shared",
            "seed": "2",
            "asset_hash": "ah_same",
            "metadata": {"speed": 1.5002},
        },
    ]
    report = audit_split_cases(cases)
    assert report.passed is False
    assert len(report.asset_hash_collisions) == 1
    assert len(report.template_family_overlaps) == 1
    assert len(report.near_duplicate_collisions) == 1
