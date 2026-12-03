"""Deterministic, memory-bounded subgraph extraction from canonical FlyWire Parquet tables."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from mosca.data.normalize import EDGES_ARROW_SCHEMA, NEURONS_ARROW_SCHEMA
from mosca.graphs.schema import (
    GraphBundle,
    SubgraphSpec,
    build_cx_fixture_graph,
    build_mb_fixture_graph,
    build_visual_fixture_graph,
)
from mosca.runtime import find_repo_root, load_configs


def _load_side_neurons(
    neurons_path: Path,
    *,
    side_filter: str | None = None,
) -> list[dict[str, Any]]:
    """Read `neurons.parquet` projecting all canonical fields, optionally filtered by side."""
    tbl = pq.read_table(neurons_path)
    cols = tbl.to_pydict()
    n = tbl.num_rows
    rows: list[dict[str, Any]] = []
    for i in range(n):
        side = str(cols["side"][i])
        if side_filter is not None and side != side_filter:
            continue
        rows.append({k: cols[k][i] for k in NEURONS_ARROW_SCHEMA.names})
    return rows


def _stream_edges_for_node_set(
    edges_path: Path,
    *,
    allowed_pre: set[int] | None = None,
    allowed_post: set[int] | None = None,
    both_in: set[int] | None = None,
    batch_size: int = 32768,
) -> list[dict[str, Any]]:
    """Stream `edges.parquet` in batches keeping only edges matching node-set predicates."""
    pf = pq.ParquetFile(edges_path)
    both_arr = np.fromiter(both_in, dtype=np.int64) if both_in is not None else None
    pre_arr = np.fromiter(allowed_pre, dtype=np.int64) if allowed_pre is not None else None
    post_arr = np.fromiter(allowed_post, dtype=np.int64) if allowed_post is not None else None

    kept: list[dict[str, Any]] = []
    for batch in pf.iter_batches(batch_size=batch_size):
        pre_np = batch.column("pre_root_id").to_numpy(zero_copy_only=False).astype(np.int64)
        post_np = batch.column("post_root_id").to_numpy(zero_copy_only=False).astype(np.int64)
        mask = np.ones(len(pre_np), dtype=bool)
        if both_arr is not None:
            mask &= np.isin(pre_np, both_arr) & np.isin(post_np, both_arr)
        if pre_arr is not None:
            mask &= np.isin(pre_np, pre_arr)
        if post_arr is not None:
            mask &= np.isin(post_np, post_arr)
        if not np.any(mask):
            continue

        indices = np.nonzero(mask)[0]
        b_dict = batch.to_pydict()
        for idx in indices:
            i = int(idx)
            kept.append({k: b_dict[k][i] for k in EDGES_ARROW_SCHEMA.names})
    return kept


def _build_bundle_from_selection(
    *,
    name: str,
    selected_neurons: list[dict[str, Any]],
    selected_edges: list[dict[str, Any]],
    role_by_rid: dict[int, str],
    input_rids: set[int],
    output_rids: set[int],
    provenance_tag: str,
    synthetic_parts: list[str],
    neuropil_dedup_policy: str = "single_aggregate_shiu_all",
    syn_count_source: str = "shiu_abs_weight",
    extra_provenance: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> GraphBundle:
    sorted_neurons = sorted(selected_neurons, key=lambda r: int(r["root_id"]))
    n_nodes = len(sorted_neurons)
    rid_to_idx: dict[int, int] = {int(r["root_id"]): idx for idx, r in enumerate(sorted_neurons)}

    n_cols: dict[str, list[Any]] = {k: [] for k in NEURONS_ARROW_SCHEMA.names}
    node_roles: list[str] = []
    side_counts: Counter[str] = Counter()
    family_counts: Counter[str] = Counter()
    unknown_rows = 0

    for idx, r in enumerate(sorted_neurons):
        rid = int(r["root_id"])
        for k in NEURONS_ARROW_SCHEMA.names:
            if k == "node_idx":
                n_cols[k].append(idx)
            else:
                n_cols[k].append(r.get(k))
        node_roles.append(role_by_rid.get(rid, "intrinsic"))
        side_counts[str(r.get("side") or "unknown")] += 1
        family_counts[str(r.get("cell_class") or "unknown")] += 1
        if str(r.get("cell_type") or "unknown") == "unknown":
            unknown_rows += 1

    valid_edges: list[dict[str, Any]] = []
    self_loops = 0
    unknown_sign_edges = 0
    syn_sum_abs = 0.0
    syn_sum_cnt = 0
    pair_checks: dict[str, dict[str, Any]] = {
        "LPLC2->DNp01": {"present": False, "forward_weight": 0.0, "reverse_weight": 0.0, "passed": None},
        "LC4->DNp01": {"present": False, "forward_weight": 0.0, "reverse_weight": 0.0, "passed": None},
        "ALPN->KC": {"present": False, "forward_weight": 0.0, "reverse_weight": 0.0, "passed": None},
        "KC->MBON": {"present": False, "forward_weight": 0.0, "reverse_weight": 0.0, "passed": None},
    }

    ct_by_rid = {int(r["root_id"]): str(r.get("cell_type") or "unknown") for r in sorted_neurons}
    cc_by_rid = {int(r["root_id"]): str(r.get("cell_class") or "unknown") for r in sorted_neurons}

    def _match(ct: str, cc: str, pat: str) -> bool:
        if pat == "ALPN":
            return cc == "ALPN" or ct.startswith(("PN", "lPN", "adPN", "vPN", "M_"))
        if pat == "KC":
            return cc == "KC" or ct.startswith("KC")
        if pat == "MBON":
            return cc == "MBON" or ct.startswith("MBON")
        return ct == pat or ct.startswith(pat)

    rev_adj_signed: dict[int, list[int]] = defaultdict(list)
    rev_adj_raw: dict[int, list[int]] = defaultdict(list)
    for e in sorted(selected_edges, key=lambda x: (int(x["pre_root_id"]), int(x["post_root_id"]))):
        u_rid = int(e["pre_root_id"])
        v_rid = int(e["post_root_id"])
        if u_rid not in rid_to_idx or v_rid not in rid_to_idx:
            continue
        if u_rid == v_rid:
            self_loops += 1
        valid_edges.append(e)
        rev_adj_raw[rid_to_idx[v_rid]].append(rid_to_idx[u_rid])
        if int(e["sign_effective"]) != 0:
            rev_adj_signed[rid_to_idx[v_rid]].append(rid_to_idx[u_rid])
        w_abs = float(abs(e["weight_observed"]))
        syn_sum_abs += w_abs
        if e.get("syn_count") is not None:
            syn_sum_cnt += int(e["syn_count"])
        if int(e["sign_effective"]) == 0:
            unknown_sign_edges += 1

        u_ct, u_cc = ct_by_rid[u_rid], cc_by_rid[u_rid]
        v_ct, v_cc = ct_by_rid[v_rid], cc_by_rid[v_rid]
        for a, b in (("LPLC2", "DNp01"), ("LC4", "DNp01"), ("ALPN", "KC"), ("KC", "MBON")):
            key = f"{a}->{b}"
            if _match(u_ct, u_cc, a) and _match(v_ct, v_cc, b):
                pair_checks[key]["present"] = True
                pair_checks[key]["forward_weight"] += w_abs
            elif _match(u_ct, u_cc, b) and _match(v_ct, v_cc, a):
                pair_checks[key]["present"] = True
                pair_checks[key]["reverse_weight"] += w_abs

    for st in pair_checks.values():
        if st["present"]:
            st["forward_weight"] = round(st["forward_weight"], 4)
            st["reverse_weight"] = round(st["reverse_weight"], 4)
            st["passed"] = st["forward_weight"] > st["reverse_weight"]

    e_cols: dict[str, list[Any]] = {k: [] for k in EDGES_ARROW_SCHEMA.names}
    for e in valid_edges:
        for k in EDGES_ARROW_SCHEMA.names:
            e_cols[k].append(e.get(k))

    input_indices = sorted(rid_to_idx[r] for r in input_rids if r in rid_to_idx)
    output_indices = sorted(rid_to_idx[r] for r in output_rids if r in rid_to_idx)
    in_set = set(input_indices)

    def _bfs_reach_count(adj_map: dict[int, list[int]]) -> int:
        total = 0
        for out_idx in output_indices:
            seen = {out_idx}
            stack = [out_idx]
            while stack:
                cur = stack.pop()
                for prev in adj_map.get(cur, ()):
                    if prev not in seen:
                        seen.add(prev)
                        stack.append(prev)
            total += len(seen & in_set)
        return total

    paths = _bfs_reach_count(rev_adj_signed)
    raw_paths = _bfs_reach_count(rev_adj_raw)

    prov: dict[str, Any] = {
        "subgraph_name": name,
        "provenance": provenance_tag,
        "synthetic_parts": list(synthetic_parts),
        "total_nodes": n_nodes,
        "total_edges": len(valid_edges),
        "duplicate_root_ids": 0,
        "self_loops": self_loops,
        "pre_join_rows": n_nodes,
        "post_join_rows": n_nodes,
        "unknown_rows": unknown_rows,
        "join_coverage_rate": round((n_nodes - unknown_rows) / n_nodes, 6) if n_nodes > 0 else 0.0,
        "side_counts": dict(side_counts),
        "family_counts": dict(family_counts),
        "neuropil_dedup_policy": neuropil_dedup_policy,
        "syn_count_source": syn_count_source,
        "syn_sum_before_agg": {"abs_weight": round(syn_sum_abs, 4), "syn_count": syn_sum_cnt},
        "syn_sum_after_agg": {"abs_weight": round(syn_sum_abs, 4), "syn_count": syn_sum_cnt},
        "unknown_sign_edges": unknown_sign_edges,
        "overrides_applied": {},
        "published_pair_direction_checks": pair_checks,
        "paths_to_output": paths,
        "raw_paths_to_output": raw_paths,
        "artifact_hashes": {},
    }
    if extra_provenance:
        prov.update(extra_provenance)

    return GraphBundle(
        name=name,
        nodes=pa.table(n_cols, schema=NEURONS_ARROW_SCHEMA),
        edges=pa.table(e_cols, schema=EDGES_ARROW_SCHEMA),
        input_node_indices=input_indices,
        output_node_indices=output_indices,
        node_roles=node_roles,
        provenance=prov,
        metadata=dict(metadata or {}),
    )


def _is_inhibitory_neuron(row: dict[str, Any]) -> bool:
    ct = str(row.get("cell_type") or "")
    nt = str(row.get("known_nt") or row.get("top_nt") or "").lower()
    return ct.startswith("LPi") or nt in {"gaba", "glycine"}


def _matches_any_prefix(val: str, prefixes: tuple[str, ...]) -> bool:
    return any(val == p or val.startswith(p) for p in prefixes)


def extract_visual_fafb_core(
    *,
    repo_root: Path | None = None,
    neurons_path: Path | None = None,
    edges_path: Path | None = None,
    primary_side: str | None = None,
    max_nodes: int | None = None,
    max_partners_per_target: int | None = None,
    min_syn_weight: int | None = None,
    sensitivity_min_syn_weight: int | None = None,
    preserve_inhibitory: bool | None = None,
    out_dir: Path | None = None,
    allow_fixture_fallback: bool = True,
    seed: int = 20261203,
) -> GraphBundle:
    """Extract unilateral `visual_fafb_core` subgraph (LPLC2, LC4, DNp01 + bounded 1-hop partners)."""
    root = (repo_root or find_repo_root()).resolve()
    f_cfg = load_configs(root / "configs")["factory"]["subgraph"]
    spec = SubgraphSpec(
        name="visual_fafb_core",
        primary_side=str(primary_side or f_cfg.get("primary_side", "right")),
        max_nodes=int(max_nodes or f_cfg.get("core_max_nodes", 800)),
        max_partners_per_target=int(max_partners_per_target or f_cfg.get("core_max_partners_per_target", 128)),
        min_syn_weight=int(min_syn_weight if min_syn_weight is not None else f_cfg.get("core_min_syn_weight", 5)),
        sensitivity_min_syn_weight=int(
            sensitivity_min_syn_weight
            if sensitivity_min_syn_weight is not None
            else f_cfg.get("core_sensitivity_min_syn_weight", 2)
        ),
        preserve_inhibitory=bool(
            f_cfg.get("preserve_inhibitory_interneurons", True)
            if preserve_inhibitory is None
            else preserve_inhibitory
        ),
    )

    n_path = neurons_path or (root / "data" / "derived" / "neurons.parquet")
    e_path = edges_path or (root / "data" / "derived" / "edges.parquet")
    if not n_path.is_file() or not e_path.is_file():
        if not allow_fixture_fallback:
            raise FileNotFoundError(f"Missing canonical Parquet tables at {n_path} / {e_path}")
        bundle = build_visual_fixture_graph(seed=seed)
        if out_dir is not None:
            bundle.save(out_dir)
        return bundle

    side_rows = _load_side_neurons(n_path, side_filter=spec.primary_side)
    side_by_rid = {int(r["root_id"]): r for r in side_rows}

    dnp01_rids = {
        int(r["root_id"])
        for r in side_rows
        if _matches_any_prefix(str(r.get("cell_type") or ""), ("DNp01", "Giant Fiber"))
        or _matches_any_prefix(str(r.get("hemibrain_type") or ""), ("DNp01",))
    }
    feature_rids = {
        int(r["root_id"])
        for r in side_rows
        if _matches_any_prefix(str(r.get("cell_type") or ""), ("LPLC2", "LC4"))
        or _matches_any_prefix(str(r.get("hemibrain_type") or ""), ("LPLC2", "LC4"))
    }
    target_rids = dnp01_rids | feature_rids

    if not dnp01_rids or not feature_rids:
        if not allow_fixture_fallback:
            raise ValueError(
                f"visual_fafb_core missing targets on side={spec.primary_side!r}: "
                f"DNp01={len(dnp01_rids)}, features={len(feature_rids)}"
            )
        bundle = build_visual_fixture_graph(seed=seed)
        if out_dir is not None:
            bundle.save(out_dir)
        return bundle

    # Stream unilateral edges whose postsynaptic target is in {DNp01, LPLC2, LC4}
    incoming = _stream_edges_for_node_set(
        e_path,
        allowed_pre=set(side_by_rid.keys()),
        allowed_post=target_rids,
    )

    by_target: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for e in incoming:
        if int(e["pre_root_id"]) == int(e["post_root_id"]):
            continue
        by_target[int(e["post_root_id"])].append(e)

    def _select_for_threshold(min_w: int) -> tuple[set[int], list[dict[str, Any]]]:
        chosen_rids: set[int] = set(target_rids)
        chosen_edges: list[dict[str, Any]] = []
        for tgt in sorted(target_rids):
            cands = by_target.get(tgt, [])
            inh_cands: list[dict[str, Any]] = []
            exc_cands: list[dict[str, Any]] = []
            for e in cands:
                pre_rid = int(e["pre_root_id"])
                w_abs = float(abs(e["weight_observed"]))
                is_inh = int(e["sign_effective"]) < 0 or _is_inhibitory_neuron(side_by_rid[pre_rid])
                if pre_rid in target_rids:
                    chosen_edges.append(e)
                    continue
                if spec.preserve_inhibitory and is_inh and w_abs >= 1.0:
                    inh_cands.append(e)
                elif w_abs >= float(min_w):
                    exc_cands.append(e)

            inh_cands.sort(key=lambda x: (-float(abs(x["weight_observed"])), int(x["pre_root_id"])))
            exc_cands.sort(key=lambda x: (-float(abs(x["weight_observed"])), int(x["pre_root_id"])))
            selected_tgt = inh_cands[: spec.max_partners_per_target]
            rem = max(0, spec.max_partners_per_target - len(selected_tgt))
            selected_tgt.extend(exc_cands[:rem])
            for e in selected_tgt:
                chosen_rids.add(int(e["pre_root_id"]))
                chosen_edges.append(e)
        return chosen_rids, chosen_edges

    sens_rids, sens_edges = _select_for_threshold(spec.sensitivity_min_syn_weight)
    core_rids, core_edges = _select_for_threshold(spec.min_syn_weight)

    # Also include internal edges among selected core_rids (so feature<->feature & interneuron links stay intact)
    all_internal = _stream_edges_for_node_set(e_path, both_in=core_rids)
    # Enforce hard cap <= max_nodes preserving targets, inhibitory interneurons, and highest-weight sensory nodes
    if len(core_rids) > spec.max_nodes:
        score_by_rid: dict[int, float] = defaultdict(float)
        for e in all_internal:
            score_by_rid[int(e["pre_root_id"])] += float(abs(e["weight_observed"]))
        fixed = set(target_rids) | {
            r for r in core_rids if spec.preserve_inhibitory and _is_inhibitory_neuron(side_by_rid[r])
        }
        if len(fixed) > spec.max_nodes:
            fixed_sorted = sorted(
                fixed,
                key=lambda r: (0 if r in dnp01_rids else (1 if r in feature_rids else 2), -score_by_rid[r], r),
            )
            core_rids = set(fixed_sorted[: spec.max_nodes])
        else:
            others = sorted(core_rids - fixed, key=lambda r: (-score_by_rid[r], r))
            core_rids = fixed | set(others[: spec.max_nodes - len(fixed)])
        all_internal = [
            e for e in all_internal if int(e["pre_root_id"]) in core_rids and int(e["post_root_id"]) in core_rids
        ]

    # Prune nodes with no directed path to DNp01
    rev_adj: dict[int, list[int]] = defaultdict(list)
    for e in all_internal:
        if int(e["sign_effective"]) != 0:
            rev_adj[int(e["post_root_id"])].append(int(e["pre_root_id"]))
    reachable: set[int] = set(dnp01_rids)
    stack = list(dnp01_rids)
    while stack:
        cur = stack.pop()
        for prev in rev_adj.get(cur, ()):
            if prev not in reachable:
                reachable.add(prev)
                stack.append(prev)

    core_rids = core_rids & reachable
    final_edges = [
        e for e in all_internal if int(e["pre_root_id"]) in core_rids and int(e["post_root_id"]) in core_rids
    ]

    role_by_rid: dict[int, str] = {}
    input_rids: set[int] = set()
    for rid in core_rids:
        if rid in dnp01_rids:
            role_by_rid[rid] = "output"
        elif rid in feature_rids:
            role_by_rid[rid] = "feature"
        elif _is_inhibitory_neuron(side_by_rid[rid]):
            role_by_rid[rid] = "interneuron"
        else:
            role_by_rid[rid] = "sensory"
            input_rids.add(rid)
    if not input_rids:
        input_rids = set(feature_rids & core_rids)

    sens_inh_edges = sum(1 for e in sens_edges if int(e["sign_effective"]) < 0)
    core_inh_edges = sum(1 for e in final_edges if int(e["sign_effective"]) < 0)

    bundle = _build_bundle_from_selection(
        name="visual_fafb_core",
        selected_neurons=[side_by_rid[r] for r in core_rids],
        selected_edges=final_edges,
        role_by_rid=role_by_rid,
        input_rids=input_rids,
        output_rids=dnp01_rids & core_rids,
        provenance_tag="flywire_real",
        synthetic_parts=[],
        extra_provenance={
            "primary_side": spec.primary_side,
            "extraction_sensitivity": {
                "min_syn_weight_primary": spec.min_syn_weight,
                "min_syn_weight_sensitivity": spec.sensitivity_min_syn_weight,
                "core_nodes": len(core_rids),
                "core_edges": len(final_edges),
                "core_inhibitory_edges": core_inh_edges,
                "sensitivity_2_nodes": len(sens_rids),
                "sensitivity_2_edges": len(sens_edges),
                "sensitivity_2_inhibitory_edges": sens_inh_edges,
            },
        },
        metadata={"primary_side": spec.primary_side, "min_syn_weight": spec.min_syn_weight},
    )
    if out_dir is not None:
        bundle.save(out_dir)
    return bundle


def extract_visual_fafb_retino(
    *,
    repo_root: Path | None = None,
    neurons_path: Path | None = None,
    edges_path: Path | None = None,
    primary_side: str | None = None,
    max_nodes: int | None = None,
    max_neurons_per_bin: int | None = None,
    min_syn_weight: int | None = None,
    grid_rows: int = 8,
    grid_cols: int = 8,
    out_dir: Path | None = None,
    allow_fixture_fallback: bool = True,
    seed: int = 20261203,
) -> GraphBundle:
    """Extract unilateral `visual_fafb_retino` subgraph with `T4/T5/LPi` binned onto 8x8 grid."""
    root = (repo_root or find_repo_root()).resolve()
    f_cfg = load_configs(root / "configs")["factory"]["subgraph"]
    eff_side = str(primary_side or f_cfg.get("primary_side", "right"))
    eff_max_nodes = int(max_nodes or f_cfg.get("retino_max_nodes", 1500))
    eff_per_bin = int(max_neurons_per_bin or f_cfg.get("retino_max_neurons_per_bin", 6))
    eff_min_w = int(min_syn_weight if min_syn_weight is not None else f_cfg.get("retino_min_syn_weight", 5))
    retino_prefixes = tuple(
        str(x)
        for x in f_cfg.get(
            "retino_cell_prefixes",
            ["T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d", "LPi"],
        )
    )

    n_path = neurons_path or (root / "data" / "derived" / "neurons.parquet")
    e_path = edges_path or (root / "data" / "derived" / "edges.parquet")
    if not n_path.is_file() or not e_path.is_file():
        if not allow_fixture_fallback:
            raise FileNotFoundError(f"Missing canonical Parquet tables at {n_path} / {e_path}")
        bundle = build_visual_fixture_graph(seed=seed)
        if out_dir is not None:
            bundle.save(out_dir)
        return bundle

    core_bundle = extract_visual_fafb_core(
        repo_root=root,
        neurons_path=n_path,
        edges_path=e_path,
        primary_side=eff_side,
        min_syn_weight=eff_min_w,
        allow_fixture_fallback=False,
        seed=seed,
    )
    core_rids = {int(x) for x in core_bundle.nodes.column("root_id").to_pylist()}

    side_rows = _load_side_neurons(n_path, side_filter=eff_side)
    side_by_rid = {int(r["root_id"]): r for r in side_rows}

    def _has_valid_pos(r: dict[str, Any]) -> bool:
        return all(
            r.get(ax) is not None and np.isfinite(float(r[ax]))
            for ax in ("pos_x", "pos_y", "pos_z")
        )

    retino_candidates = {
        int(r["root_id"]): r
        for r in side_rows
        if _matches_any_prefix(str(r.get("cell_type") or ""), retino_prefixes) and _has_valid_pos(r)
    }

    if not retino_candidates:
        # Still wrap core as mixed if no valid pos T4/T5/LPi found
        if out_dir is not None:
            core_bundle.save(out_dir)
        return core_bundle

    # Find directed edges from retino_candidates -> core_rids
    retino_to_core = _stream_edges_for_node_set(
        e_path,
        allowed_pre=set(retino_candidates.keys()),
        allowed_post=core_rids,
    )
    downstream_w: dict[int, float] = defaultdict(float)
    for e in retino_to_core:
        w_abs = float(abs(e["weight_observed"]))
        pre_rid = int(e["pre_root_id"])
        is_inh = int(e["sign_effective"]) < 0 or _is_inhibitory_neuron(retino_candidates[pre_rid])
        if is_inh or w_abs >= float(eff_min_w):
            downstream_w[pre_rid] += w_abs

    connected_retino = [retino_candidates[rid] for rid in sorted(downstream_w.keys())]
    if not connected_retino:
        if out_dir is not None:
            core_bundle.save(out_dir)
        return core_bundle

    ys = np.array([float(r["pos_y"]) for r in connected_retino], dtype=np.float64)
    zs = np.array([float(r["pos_z"]) for r in connected_retino], dtype=np.float64)
    y_min, y_max = float(ys.min()), float(ys.max())
    z_min, z_max = float(zs.min()), float(zs.max())
    y_span = max(y_max - y_min, 1e-6)
    z_span = max(z_max - z_min, 1e-6)

    binned: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    bin_of_rid: dict[int, tuple[int, int]] = {}
    for r in connected_retino:
        rid = int(r["root_id"])
        row_bin = min(grid_rows - 1, max(0, int(((float(r["pos_y"]) - y_min) / y_span) * grid_rows)))
        col_bin = min(grid_cols - 1, max(0, int(((float(r["pos_z"]) - z_min) / z_span) * grid_cols)))
        binned[(row_bin, col_bin)].append(r)

    selected_retino_rids: set[int] = set()
    budget = max(0, eff_max_nodes - len(core_rids))
    # Sort within each bin by (-downstream_weight, root_id) and round-robin across bins to respect max_nodes
    sorted_bins = {
        b: sorted(lst, key=lambda r: (-downstream_w[int(r["root_id"])], int(r["root_id"])))[:eff_per_bin]
        for b, lst in binned.items()
    }
    for slot in range(eff_per_bin):
        for b in sorted(sorted_bins.keys()):
            if len(selected_retino_rids) >= budget:
                break
            lst = sorted_bins[b]
            if slot < len(lst):
                rid = int(lst[slot]["root_id"])
                if rid not in core_rids:
                    selected_retino_rids.add(rid)
                    bin_of_rid[rid] = b

    all_rids = core_rids | selected_retino_rids
    all_edges = _stream_edges_for_node_set(e_path, both_in=all_rids)
    all_edges = [
        e
        for e in all_edges
        if (
            int(e["sign_effective"]) < 0
            or _is_inhibitory_neuron(side_by_rid[int(e["pre_root_id"])])
            or float(abs(e["weight_observed"])) >= float(eff_min_w)
        )
    ]

    core_role_map = {
        int(rid): role
        for rid, role in zip(core_bundle.nodes.column("root_id").to_pylist(), core_bundle.node_roles)
    }
    role_by_rid: dict[int, str] = {}
    output_rids: set[int] = set()
    input_rids: set[int] = set(selected_retino_rids)
    for rid in all_rids:
        if rid in core_role_map:
            role_by_rid[rid] = core_role_map[rid]
            if core_role_map[rid] == "output":
                output_rids.add(rid)
        elif _is_inhibitory_neuron(side_by_rid[rid]):
            role_by_rid[rid] = "interneuron"
            input_rids.discard(rid)
        else:
            role_by_rid[rid] = "sensory"
            input_rids.add(rid)

    if not input_rids:
        input_rids = {
            int(core_bundle.nodes.column("root_id")[i].as_py())
            for i in core_bundle.input_node_indices
        }

    bundle = _build_bundle_from_selection(
        name="visual_fafb_retino",
        selected_neurons=[side_by_rid[r] for r in all_rids],
        selected_edges=all_edges,
        role_by_rid=role_by_rid,
        input_rids=input_rids,
        output_rids=output_rids,
        provenance_tag="mixed",
        synthetic_parts=["retinotopic_grid_projection"],
        extra_provenance={
            "primary_side": eff_side,
            "grid_shape": [grid_rows, grid_cols],
            "retino_neurons_added": len(selected_retino_rids),
        },
        metadata={
            "primary_side": eff_side,
            "grid_rows": grid_rows,
            "grid_cols": grid_cols,
            "retino_bins_by_root_id": {str(k): list(v) for k, v in bin_of_rid.items()},
        },
    )
    if out_dir is not None:
        bundle.save(out_dir)
    return bundle


def extract_mb_subgraph(
    *,
    cache_namespace: str = "mb_wake",
    repo_root: Path | None = None,
    neurons_path: Path | None = None,
    edges_path: Path | None = None,
    primary_side: str | None = None,
    max_nodes: int = 2000,
    min_syn_weight: int = 3,
    out_dir: Path | None = None,
    allow_fixture_fallback: bool = True,
    seed: int = 20261203,
) -> GraphBundle:
    """Extract independent unilateral Mushroom Body (`PN -> KC`, `APL`, `KC -> MBON`) subgraph."""
    root = (repo_root or find_repo_root()).resolve()
    configs = load_configs(root / "configs")
    cfg_key = "governor" if "gov" in cache_namespace else "wake"
    mb_cfg = configs[cfg_key]["subgraph"]
    eff_side = str(primary_side or mb_cfg.get("primary_side", "right"))

    n_path = neurons_path or (root / "data" / "derived" / "neurons.parquet")
    e_path = edges_path or (root / "data" / "derived" / "edges.parquet")
    eff_out = out_dir or (root / "data" / "derived" / "subgraphs" / cache_namespace)

    if not n_path.is_file() or not e_path.is_file():
        if not allow_fixture_fallback:
            raise FileNotFoundError(f"Missing canonical Parquet tables at {n_path} / {e_path}")
        bundle = build_mb_fixture_graph(seed=seed, cache_namespace=cache_namespace)
        bundle.save(eff_out)
        return bundle

    side_rows = _load_side_neurons(n_path, side_filter=eff_side)
    side_by_rid = {int(r["root_id"]): r for r in side_rows}

    pn_rids: set[int] = set()
    kc_rids: set[int] = set()
    apl_rids: set[int] = set()
    mbon_rids: set[int] = set()

    for r in side_rows:
        rid = int(r["root_id"])
        ct = str(r.get("cell_type") or "")
        cc = str(r.get("cell_class") or "")
        if cc == "ALPN" or ct.startswith(("PN", "lPN", "adPN", "vPN", "M_")):
            pn_rids.add(rid)
        elif cc == "KC" or ct.startswith("KC"):
            kc_rids.add(rid)
        elif ct == "APL" or cc == "APL":
            apl_rids.add(rid)
        elif cc == "MBON" or ct.startswith("MBON"):
            mbon_rids.add(rid)

    if not pn_rids or not kc_rids or not mbon_rids:
        if not allow_fixture_fallback:
            raise ValueError(
                f"MB extraction missing families on side={eff_side!r}: "
                f"PN={len(pn_rids)}, KC={len(kc_rids)}, APL={len(apl_rids)}, MBON={len(mbon_rids)}"
            )
        bundle = build_mb_fixture_graph(seed=seed, cache_namespace=cache_namespace)
        bundle.save(eff_out)
        return bundle

    mb_all = pn_rids | kc_rids | apl_rids | mbon_rids
    raw_edges = _stream_edges_for_node_set(e_path, both_in=mb_all)
    filtered_edges = [
        e
        for e in raw_edges
        if (
            int(e["pre_root_id"]) != int(e["post_root_id"])
            and (
                int(e["pre_root_id"]) in apl_rids
                or int(e["post_root_id"]) in apl_rids
                or float(abs(e["weight_observed"])) >= float(min_syn_weight)
            )
        )
    ]

    # Deterministically cap to max_nodes preserving APL, MBON (prioritizing MBON-a'3), PNs, and highest-degree KCs
    if len(mb_all) > max_nodes:
        deg_w: dict[int, float] = defaultdict(float)
        for e in filtered_edges:
            w = float(abs(e["weight_observed"]))
            deg_w[int(e["pre_root_id"])] += w
            deg_w[int(e["post_root_id"])] += w

        mbon_sorted = sorted(
            mbon_rids,
            key=lambda r: (
                0 if "a'3" in str(side_by_rid[r].get("cell_type") or "") else 1,
                -deg_w[r],
                r,
            ),
        )
        kept_rids: set[int] = set(apl_rids) | set(mbon_sorted[: min(len(mbon_sorted), 64)])
        rem = max(0, max_nodes - len(kept_rids))
        pn_sorted = sorted(pn_rids, key=lambda r: (-deg_w[r], r))[: min(len(pn_rids), max(32, rem // 4))]
        kept_rids.update(pn_sorted)
        rem_kc = max(0, max_nodes - len(kept_rids))
        kc_sorted = sorted(kc_rids, key=lambda r: (-deg_w[r], r))[:rem_kc]
        kept_rids.update(kc_sorted)

        filtered_edges = [
            e
            for e in filtered_edges
            if int(e["pre_root_id"]) in kept_rids and int(e["post_root_id"]) in kept_rids
        ]
        pn_rids &= kept_rids
        kc_rids &= kept_rids
        apl_rids &= kept_rids
        mbon_rids &= kept_rids
        mb_all = kept_rids

    role_by_rid: dict[int, str] = {}
    for rid in mb_all:
        if rid in pn_rids:
            role_by_rid[rid] = "pn"
        elif rid in kc_rids:
            role_by_rid[rid] = "kc"
        elif rid in apl_rids:
            role_by_rid[rid] = "apl"
        else:
            role_by_rid[rid] = "mbon"

    bundle = _build_bundle_from_selection(
        name=cache_namespace,
        selected_neurons=[side_by_rid[r] for r in mb_all],
        selected_edges=filtered_edges,
        role_by_rid=role_by_rid,
        input_rids=pn_rids,
        output_rids=mbon_rids,
        provenance_tag="flywire_real",
        synthetic_parts=[],
        extra_provenance={
            "cache_namespace": cache_namespace,
            "primary_side": eff_side,
        },
        metadata={"cache_namespace": cache_namespace, "primary_side": eff_side},
    )
    bundle.save(eff_out)
    return bundle


def extract_cx_subgraph(
    *,
    repo_root: Path | None = None,
    neurons_path: Path | None = None,
    edges_path: Path | None = None,
    max_nodes: int = 500,
    min_syn_weight: int = 3,
    out_dir: Path | None = None,
    allow_fixture_fallback: bool = True,
    seed: int = 20261203,
) -> GraphBundle:
    """Extract Central Complex (`EPG`, `PEN_a`, `PEN_b`, `Delta7`) subgraph or `constructed_ring`."""
    root = (repo_root or find_repo_root()).resolve()
    n_path = neurons_path or (root / "data" / "derived" / "neurons.parquet")
    e_path = edges_path or (root / "data" / "derived" / "edges.parquet")

    if not n_path.is_file() or not e_path.is_file():
        if not allow_fixture_fallback:
            raise FileNotFoundError(f"Missing canonical Parquet tables at {n_path} / {e_path}")
        bundle = build_cx_fixture_graph(seed=seed)
        if out_dir is not None:
            bundle.save(out_dir)
        return bundle

    all_rows = _load_side_neurons(n_path, side_filter=None)
    by_rid = {int(r["root_id"]): r for r in all_rows}

    epg_rids: set[int] = set()
    pen_rids: set[int] = set()
    d7_rids: set[int] = set()

    for r in all_rows:
        rid = int(r["root_id"])
        ct = str(r.get("cell_type") or "")
        sub = str(r.get("cell_sub_class") or "")
        if ct.startswith("EPG") or sub.startswith("EPG"):
            epg_rids.add(rid)
        elif ct.startswith(("PEN_a", "PEN_b", "PEN")) or sub.startswith(("PEN_a", "PEN_b")):
            pen_rids.add(rid)
        elif ct.startswith(("Delta7", "D7")) or sub.startswith("Delta7"):
            d7_rids.add(rid)

    cx_rids = epg_rids | pen_rids | d7_rids
    if not epg_rids or not (pen_rids or d7_rids):
        if not allow_fixture_fallback:
            raise ValueError("CX subgraph missing EPG/PEN/Delta7 neurons")
        bundle = build_cx_fixture_graph(seed=seed)
        if out_dir is not None:
            bundle.save(out_dir)
        return bundle

    raw_edges = _stream_edges_for_node_set(e_path, both_in=cx_rids)
    filtered_edges = [
        e
        for e in raw_edges
        if int(e["pre_root_id"]) != int(e["post_root_id"])
        and (
            int(e["pre_root_id"]) in d7_rids
            or float(abs(e["weight_observed"])) >= float(min_syn_weight)
        )
    ]

    if not filtered_edges:
        if not allow_fixture_fallback:
            raise ValueError("CX subgraph has 0 edges")
        bundle = build_cx_fixture_graph(seed=seed)
        if out_dir is not None:
            bundle.save(out_dir)
        return bundle

    if len(cx_rids) > max_nodes:
        deg_w: dict[int, float] = defaultdict(float)
        for e in filtered_edges:
            w = float(abs(e["weight_observed"]))
            deg_w[int(e["pre_root_id"])] += w
            deg_w[int(e["post_root_id"])] += w
        kept_sorted = sorted(cx_rids, key=lambda r: (-deg_w[r], r))[:max_nodes]
        cx_rids = set(kept_sorted)
        epg_rids &= cx_rids
        pen_rids &= cx_rids
        d7_rids &= cx_rids
        filtered_edges = [
            e
            for e in filtered_edges
            if int(e["pre_root_id"]) in cx_rids and int(e["post_root_id"]) in cx_rids
        ]

    role_by_rid: dict[int, str] = {}
    for rid in cx_rids:
        if rid in epg_rids:
            role_by_rid[rid] = "epg"
        elif rid in pen_rids:
            role_by_rid[rid] = "pen"
        else:
            role_by_rid[rid] = "delta7"

    # Check if explicit wedge labels (e.g. _0.._7) exist; if not, wedge-to-angle mapping is approximate
    explicit_wedge = any(
        any(str(by_rid[r].get("cell_type") or "").endswith(f"_{w}") for w in range(8))
        for r in epg_rids
    )
    prov_tag = "flywire_real" if explicit_wedge else "mixed"
    synth_parts = [] if explicit_wedge else ["approximate_wedge_mapping"]

    bundle = _build_bundle_from_selection(
        name="flywire_cx",
        selected_neurons=[by_rid[r] for r in cx_rids],
        selected_edges=filtered_edges,
        role_by_rid=role_by_rid,
        input_rids=epg_rids,
        output_rids=epg_rids,
        provenance_tag=prov_tag,
        synthetic_parts=synth_parts,
        extra_provenance={"subgraph_label": "flywire_cx", "explicit_wedge_mapping": explicit_wedge},
        metadata={"subgraph_label": "flywire_cx", "explicit_wedge_mapping": explicit_wedge},
    )
    if out_dir is not None:
        bundle.save(out_dir)
    return bundle
