"""Stratified directed double-edge-swap rewiring, weight shuffling, ablation, and ControlChecks."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Iterable, Sequence

import numpy as np

from mosca.artifacts import ControlChecks
from mosca.graphs.csr import (
    CSRGraph,
    build_csr_from_edges,
    count_paths_to_output,
    detect_silent_or_saturated,
)
from mosca.seeds import rng_from_seed


def _stratum_key(
    u: int,
    v: int,
    sign: int,
    layers: Sequence[str],
    *,
    stratify_by_sign: bool,
    stratify_by_layer: bool,
) -> tuple[int, str, str]:
    return (
        int(sign) if stratify_by_sign else 0,
        str(layers[u]) if stratify_by_layer else "*",
        str(layers[v]) if stratify_by_layer else "*",
    )


def _format_stratum(key: tuple[int, str, str]) -> str:
    return f"sign={key[0]}|{key[1]}->{key[2]}"


def _edge_pair_set(csr: CSRGraph) -> set[tuple[int, int]]:
    pairs: set[tuple[int, int]] = set()
    for u in range(csr.n_nodes):
        s = int(csr.row_ptr[u])
        e = int(csr.row_ptr[u + 1])
        for idx in range(s, e):
            pairs.add((u, int(csr.dst[idx])))
    return pairs


def _count_duplicates_and_self_loops(csr: CSRGraph) -> tuple[int, int]:
    duplicates = 0
    self_loops = 0
    for u in range(csr.n_nodes):
        s = int(csr.row_ptr[u])
        e = int(csr.row_ptr[u + 1])
        seen_dst: set[int] = set()
        for idx in range(s, e):
            v = int(csr.dst[idx])
            if v == u:
                self_loops += 1
            if v in seen_dst:
                duplicates += 1
            seen_dst.add(v)
    return duplicates, self_loops


def _in_out_degrees(csr: CSRGraph) -> tuple[np.ndarray, np.ndarray]:
    out_deg = np.diff(csr.row_ptr.astype(np.int64))
    in_deg = np.zeros(csr.n_nodes, dtype=np.int64)
    if csr.n_edges > 0:
        np.add.at(in_deg, csr.dst.astype(np.int64), 1)
    return in_deg, out_deg


def _weight_multiset(csr: CSRGraph) -> Counter[tuple[int, float]]:
    return Counter(
        (int(s), round(float(w), 5))
        for w, s in zip(csr.weights.tolist(), csr.signs.tolist())
    )


def validate_control_graph(
    orig_csr: CSRGraph,
    ctrl_csr: CSRGraph,
    *,
    control_name: str,
    control_kind: str = "rewire",
    swap_acceptance_pct: float = 0.0,
    immutable_strata: list[str] | None = None,
) -> ControlChecks:
    """Validate structural invariants of a rewired, shuffled, or ablated control graph."""
    duplicates, self_loops = _count_duplicates_and_self_loops(ctrl_csr)
    orig_in, orig_out = _in_out_degrees(orig_csr)
    ctrl_in, ctrl_out = _in_out_degrees(ctrl_csr)
    in_l1 = int(np.sum(np.abs(ctrl_in - orig_in)))
    out_l1 = int(np.sum(np.abs(ctrl_out - orig_out)))

    weight_preserved = _weight_multiset(orig_csr) == _weight_multiset(ctrl_csr)

    orig_edges = _edge_pair_set(orig_csr)
    ctrl_edges = _edge_pair_set(ctrl_csr)
    union_n = len(orig_edges | ctrl_edges)
    jaccard = float(len(orig_edges & ctrl_edges)) / float(union_n) if union_n > 0 else 1.0

    paths = count_paths_to_output(ctrl_csr)
    silent_or_sat, _reason = detect_silent_or_saturated(ctrl_csr)
    imm_list = list(immutable_strata or [])

    if control_kind == "rewire":
        valid = (
            duplicates == 0
            and self_loops == 0
            and in_l1 == 0
            and out_l1 == 0
            and weight_preserved
            and jaccard < 1.0
            and swap_acceptance_pct > 0.0
            and not silent_or_sat
            and (paths > 0 or len(ctrl_csr.input_nodes) == 0 or len(ctrl_csr.output_nodes) == 0)
        )
    elif control_kind == "weight_shuffle":
        valid = (
            duplicates == 0
            and self_loops == 0
            and in_l1 == 0
            and out_l1 == 0
            and weight_preserved
            and not silent_or_sat
            and (paths > 0 or len(ctrl_csr.input_nodes) == 0 or len(ctrl_csr.output_nodes) == 0)
        )
    elif control_kind == "ablation":
        valid = (
            duplicates == 0
            and self_loops == 0
            and ctrl_csr.n_edges <= orig_csr.n_edges
        )
    else:
        raise ValueError(f"Unsupported control_kind: {control_kind!r}")

    return ControlChecks(
        control_name=control_name,
        duplicates=duplicates,
        self_loops=self_loops,
        in_degree_l1_diff=in_l1,
        out_degree_l1_diff=out_l1,
        weight_multiset_preserved=weight_preserved,
        edge_jaccard=round(jaccard, 6),
        swap_acceptance_pct=round(float(swap_acceptance_pct), 4),
        paths_to_output=paths,
        silent_or_saturated_flag=silent_or_sat,
        immutable_strata=imm_list,
        valid=valid,
    )


def rewire_directed_stratified(
    csr: CSRGraph,
    seed: int,
    *,
    strata_labels: Sequence[str] | None = None,
    stratify_by_sign: bool = True,
    stratify_by_layer: bool = True,
    swaps_per_edge: float = 10.0,
    max_attempts_per_edge: float = 40.0,
    control_name: str = "rewired_by_layer",
) -> tuple[CSRGraph, ControlChecks]:
    """Perform stratified directed double-edge-swap rewiring preserving in/out degrees, signs, and strata."""
    rng = rng_from_seed(seed)
    layers = list(strata_labels) if strata_labels is not None else list(csr.node_roles)
    if len(layers) != csr.n_nodes:
        raise ValueError("strata_labels length must equal csr.n_nodes")

    edges = csr.edge_list()  # list of (u, v, w, s)
    global_edge_set: set[tuple[int, int]] = {(u, v) for u, v, _, _ in edges}

    stratum_indices: dict[tuple[int, str, str], list[int]] = defaultdict(list)
    for idx, (u, v, _w, s) in enumerate(edges):
        key = _stratum_key(
            u,
            v,
            s,
            layers,
            stratify_by_sign=stratify_by_sign,
            stratify_by_layer=stratify_by_layer,
        )
        stratum_indices[key].append(idx)

    total_attempts = 0
    total_accepted = 0
    immutable_strata: list[str] = []

    for key in sorted(stratum_indices):
        idx_list = stratum_indices[key]
        m = len(idx_list)
        if m < 2:
            immutable_strata.append(_format_stratum(key))
            continue

        # Check quickly if at least two distinct sources and two distinct targets exist
        distinct_u = len({edges[i][0] for i in idx_list})
        distinct_v = len({edges[i][1] for i in idx_list})
        if distinct_u < 2 or distinct_v < 2:
            immutable_strata.append(_format_stratum(key))
            continue

        target_swaps = 1 if m == 2 else max(1, int(round(m * swaps_per_edge)))
        max_attempts = max(10, int(round(m * max_attempts_per_edge)))
        accepted_here = 0
        attempts_here = 0

        while accepted_here < target_swaps and attempts_here < max_attempts:
            attempts_here += 1
            total_attempts += 1
            a_pos = int(rng.integers(0, m))
            b_pos = int(rng.integers(0, m - 1))
            if b_pos >= a_pos:
                b_pos += 1
            i1 = idx_list[a_pos]
            i2 = idx_list[b_pos]
            u1, v1, w1, s1 = edges[i1]
            u2, v2, w2, s2 = edges[i2]

            if u1 == u2 or v1 == v2:
                continue
            if u1 == v2 or u2 == v1:
                continue
            if (u1, v2) in global_edge_set or (u2, v1) in global_edge_set:
                continue

            # Accept directed double-edge swap: (u1->v1, u2->v2) -> (u1->v2, u2->v1)
            global_edge_set.remove((u1, v1))
            global_edge_set.remove((u2, v2))
            global_edge_set.add((u1, v2))
            global_edge_set.add((u2, v1))
            edges[i1] = (u1, v2, w1, s1)
            edges[i2] = (u2, v1, w2, s2)
            accepted_here += 1
            total_accepted += 1

        if accepted_here == 0:
            immutable_strata.append(_format_stratum(key))

    rewired_csr = build_csr_from_edges(
        name=f"{csr.name}_{control_name}",
        n_nodes=csr.n_nodes,
        edges=edges,
        root_ids=csr.root_ids,
        node_roles=csr.node_roles,
        node_types=csr.node_types,
        input_nodes=csr.input_nodes,
        output_nodes=csr.output_nodes,
        drop_zero_sign=False,
        deduplicate=True,
    )

    acc_pct = (100.0 * total_accepted / total_attempts) if total_attempts > 0 else 0.0
    checks = validate_control_graph(
        csr,
        rewired_csr,
        control_name=control_name,
        control_kind="rewire",
        swap_acceptance_pct=acc_pct,
        immutable_strata=immutable_strata,
    )
    return rewired_csr, checks


def shuffle_weights_within_strata(
    csr: CSRGraph,
    seed: int,
    *,
    strata_labels: Sequence[str] | None = None,
    stratify_by_sign: bool = True,
    stratify_by_layer: bool = True,
    control_name: str = "weights_shuffled",
) -> tuple[CSRGraph, ControlChecks]:
    """Shuffle edge weights within `(sign, src_layer, dst_layer)` strata keeping topology fixed."""
    rng = rng_from_seed(seed)
    layers = list(strata_labels) if strata_labels is not None else list(csr.node_roles)
    edges = csr.edge_list()

    stratum_indices: dict[tuple[int, str, str], list[int]] = defaultdict(list)
    for idx, (u, v, _w, s) in enumerate(edges):
        key = _stratum_key(
            u,
            v,
            s,
            layers,
            stratify_by_sign=stratify_by_sign,
            stratify_by_layer=stratify_by_layer,
        )
        stratum_indices[key].append(idx)

    immutable_strata: list[str] = []
    for key in sorted(stratum_indices):
        idx_list = stratum_indices[key]
        if len(idx_list) < 2:
            immutable_strata.append(_format_stratum(key))
            continue
        weights_in = [edges[i][2] for i in idx_list]
        perm = rng.permutation(len(idx_list))
        for k_pos, orig_idx in enumerate(idx_list):
            u, v, _w, s = edges[orig_idx]
            edges[orig_idx] = (u, v, weights_in[int(perm[k_pos])], s)

    shuffled_csr = build_csr_from_edges(
        name=f"{csr.name}_{control_name}",
        n_nodes=csr.n_nodes,
        edges=edges,
        root_ids=csr.root_ids,
        node_roles=csr.node_roles,
        node_types=csr.node_types,
        input_nodes=csr.input_nodes,
        output_nodes=csr.output_nodes,
        drop_zero_sign=False,
        deduplicate=True,
    )

    checks = validate_control_graph(
        csr,
        shuffled_csr,
        control_name=control_name,
        control_kind="weight_shuffle",
        swap_acceptance_pct=100.0,
        immutable_strata=immutable_strata,
    )
    return shuffled_csr, checks


def ablate_edges(
    csr: CSRGraph,
    *,
    ablate_signs: Iterable[int] | None = None,
    ablate_src_roles: Iterable[str] | None = None,
    ablate_dst_roles: Iterable[str] | None = None,
    ablate_src_types: Iterable[str] | None = None,
    ablate_dst_types: Iterable[str] | None = None,
    control_name: str = "ablation",
) -> tuple[CSRGraph, ControlChecks]:
    """Remove edges matching specified sign/role/type criteria (e.g. inhibition or APL ablation)."""
    sign_set = set(int(x) for x in ablate_signs) if ablate_signs is not None else set()
    src_role_set = set(ablate_src_roles) if ablate_src_roles is not None else set()
    dst_role_set = set(ablate_dst_roles) if ablate_dst_roles is not None else set()
    src_type_set = set(ablate_src_types) if ablate_src_types is not None else set()
    dst_type_set = set(ablate_dst_types) if ablate_dst_types is not None else set()

    kept: list[tuple[int, int, float, int]] = []
    for u, v, w, s in csr.edge_list():
        drop = False
        if sign_set and s in sign_set:
            drop = True
        if src_role_set and csr.node_roles[u] in src_role_set:
            drop = True
        if dst_role_set and csr.node_roles[v] in dst_role_set:
            drop = True
        if src_type_set and any(csr.node_types[u].startswith(p) for p in src_type_set):
            drop = True
        if dst_type_set and any(csr.node_types[v].startswith(p) for p in dst_type_set):
            drop = True
        if not drop:
            kept.append((u, v, w, s))

    ablated_csr = build_csr_from_edges(
        name=f"{csr.name}_{control_name}",
        n_nodes=csr.n_nodes,
        edges=kept,
        root_ids=csr.root_ids,
        node_roles=csr.node_roles,
        node_types=csr.node_types,
        input_nodes=csr.input_nodes,
        output_nodes=csr.output_nodes,
        drop_zero_sign=False,
        deduplicate=True,
    )

    checks = validate_control_graph(
        csr,
        ablated_csr,
        control_name=control_name,
        control_kind="ablation",
        swap_acceptance_pct=0.0,
        immutable_strata=[],
    )
    return ablated_csr, checks
