"""Deterministic seed derivation and leak-free split audit helpers."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np


def derive_seed(
    master_seed: int,
    suite: str,
    split: str,
    session: str,
    variant: str = "base",
) -> int:
    """Derive a deterministic 64-bit unsigned seed via SHA-256 (never Python hash())."""
    payload = f"{master_seed}|{suite}|{split}|{session}|{variant}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little", signed=False)


def derive_seed_sequence(
    master_seed: int,
    suite: str,
    split: str,
    session: str,
    variant: str = "base",
) -> np.random.SeedSequence:
    """Derive a NumPy SeedSequence from full 256-bit SHA-256 digest."""
    payload = f"{master_seed}|{suite}|{split}|{session}|{variant}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    entropy = int.from_bytes(digest, "little", signed=False)
    return np.random.SeedSequence(entropy)


def make_rng(
    master_seed: int,
    suite: str,
    split: str,
    session: str,
    variant: str = "base",
) -> np.random.Generator:
    """Create a deterministic numpy.random.Generator backed by PCG64."""
    seed = derive_seed(master_seed, suite, split, session, variant)
    return np.random.Generator(np.random.PCG64(seed))


def rng_from_seed(seed: int) -> np.random.Generator:
    """Create a PCG64 Generator directly from an integer seed."""
    return np.random.Generator(np.random.PCG64(int(seed)))


def format_seed_fields(seed: int) -> dict[str, Any]:
    """Format a 64-bit seed safely for JSON/JSONL without float53 truncation."""
    s = int(seed)
    return {
        "seed_str": str(s),
        "seed_hex": f"{s:016x}",
        "seed_u32": s & 0xFFFFFFFF,
    }


def _quantize_value(val: Any, decimals: int = 3) -> Any:
    if isinstance(val, bool) or val is None or isinstance(val, (int, str)):
        return val
    if isinstance(val, float):
        return round(val, decimals)
    if isinstance(val, dict):
        return {str(k): _quantize_value(v, decimals) for k, v in sorted(val.items())}
    if isinstance(val, (list, tuple)):
        return [_quantize_value(v, decimals) for v in val]
    return str(val)


def compute_near_dup_signature(case: dict[str, Any]) -> str:
    """Compute a quantized scene/trace signature from case metadata (never reads labels)."""
    meta = case.get("metadata") or {}
    if isinstance(meta, dict) and "near_dup_signature" in meta:
        sig_payload = meta["near_dup_signature"]
    else:
        # Exclude split/seed/case_id/session_id identifiers; keep structural scene/trace parameters.
        filtered = {
            k: v
            for k, v in (meta.items() if isinstance(meta, dict) else [])
            if k not in {"case_id", "session_id", "split", "seed", "seed_hex", "seed_str", "seed_u32"}
        }
        sig_payload = {
            "family": case.get("family"),
            "template_id": case.get("template_id"),
            "params": _quantize_value(filtered),
        }
    canonical = json.dumps(sig_payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


@dataclass
class SplitAuditReport:
    """Result of cross-split deduplication and balance audit (cases-only, label-blind)."""

    passed: bool
    total_cases: int
    splits_present: list[str]
    asset_hash_collisions: list[dict[str, Any]] = field(default_factory=list)
    template_family_overlaps: list[dict[str, Any]] = field(default_factory=list)
    near_duplicate_collisions: list[dict[str, Any]] = field(default_factory=list)
    balance_by_split_family: dict[str, dict[str, dict[str, int]]] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "total_cases": self.total_cases,
            "splits_present": self.splits_present,
            "asset_hash_collisions": self.asset_hash_collisions,
            "template_family_overlaps": self.template_family_overlaps,
            "near_duplicate_collisions": self.near_duplicate_collisions,
            "balance_by_split_family": self.balance_by_split_family,
            "reasons": self.reasons,
        }


def audit_split_cases(cases: Iterable[dict[str, Any]]) -> SplitAuditReport:
    """Audit cross-split leakage, dedup, and coverage strictly from case manifests.

    Never reads or accepts labels (preserving holdout/stress label blindness).
    """
    case_list = list(cases)
    asset_to_splits: dict[str, set[str]] = defaultdict(set)
    asset_to_cases: dict[str, list[str]] = defaultdict(list)

    tf_to_splits: dict[tuple[str, str], set[str]] = defaultdict(set)
    nd_to_splits: dict[str, set[str]] = defaultdict(set)
    nd_to_cases: dict[str, list[str]] = defaultdict(list)

    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    groups_sessions: dict[tuple[str, str], set[str]] = defaultdict(set)
    groups_templates: dict[tuple[str, str], set[str]] = defaultdict(set)
    splits_seen: set[str] = set()

    for idx, case in enumerate(case_list):
        split = str(case.get("split", ""))
        family = str(case.get("family", ""))
        case_id = str(case.get("case_id", f"idx_{idx}"))
        session_id = str(case.get("session_id", ""))
        template_id = str(case.get("template_id", ""))
        asset_hash = str(case.get("asset_hash", ""))

        splits_seen.add(split)
        counts[split][family] += 1
        if session_id:
            groups_sessions[(split, family)].add(session_id)
        if template_id:
            groups_templates[(split, family)].add(template_id)

        if asset_hash:
            asset_to_splits[asset_hash].add(split)
            asset_to_cases[asset_hash].append(case_id)

        if template_id:
            tf_to_splits[(template_id, family)].add(split)

        nd_sig = compute_near_dup_signature(case)
        nd_to_splits[nd_sig].add(split)
        nd_to_cases[nd_sig].append(case_id)

    asset_collisions = [
        {
            "asset_hash": ah,
            "splits": sorted(sp),
            "case_ids": asset_to_cases[ah][:10],
        }
        for ah, sp in sorted(asset_to_splits.items())
        if len(sp) > 1
    ]

    tf_overlaps = [
        {
            "template_id": tf[0],
            "family": tf[1],
            "splits": sorted(sp),
        }
        for tf, sp in sorted(tf_to_splits.items())
        if len(sp) > 1
    ]

    nd_collisions = [
        {
            "near_dup_signature": sig,
            "splits": sorted(sp),
            "case_ids": nd_to_cases[sig][:10],
        }
        for sig, sp in sorted(nd_to_splits.items())
        if len(sp) > 1
    ]

    balance: dict[str, dict[str, dict[str, int]]] = {}
    for sp in sorted(counts):
        balance[sp] = {}
        for fam in sorted(counts[sp]):
            balance[sp][fam] = {
                "cases": counts[sp][fam],
                "sessions": len(groups_sessions[(sp, fam)]),
                "templates": len(groups_templates[(sp, fam)]),
            }

    reasons: list[str] = []
    if asset_collisions:
        reasons.append(f"asset_hash_collisions:{len(asset_collisions)}")
    if tf_overlaps:
        reasons.append(f"template_family_overlaps:{len(tf_overlaps)}")
    if nd_collisions:
        reasons.append(f"near_duplicate_collisions:{len(nd_collisions)}")

    return SplitAuditReport(
        passed=(len(reasons) == 0),
        total_cases=len(case_list),
        splits_present=sorted(splits_seen),
        asset_hash_collisions=asset_collisions,
        template_family_overlaps=tf_overlaps,
        near_duplicate_collisions=nd_collisions,
        balance_by_split_family=balance,
        reasons=reasons,
    )
