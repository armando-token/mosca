"""Graph bundle dataclasses, provenance.json validator, and synthetic fixture builders."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from mosca.artifacts import (
    PROVENANCE_TAGS,
    CorruptArtifactError,
    read_json,
    read_parquet,
    write_json,
    write_parquet,
)
from mosca.runtime import sha256_file
from mosca.seeds import rng_from_seed

REQUIRED_PROVENANCE_FIELDS: tuple[str, ...] = (
    "subgraph_name",
    "provenance",
    "synthetic_parts",
    "total_nodes",
    "total_edges",
    "duplicate_root_ids",
    "self_loops",
    "pre_join_rows",
    "post_join_rows",
    "unknown_rows",
    "join_coverage_rate",
    "side_counts",
    "family_counts",
    "neuropil_dedup_policy",
    "syn_count_source",
    "syn_sum_before_agg",
    "syn_sum_after_agg",
    "unknown_sign_edges",
    "overrides_applied",
    "published_pair_direction_checks",
    "paths_to_output",
    "artifact_hashes",
)


def validate_provenance(prov: dict[str, Any]) -> None:
    """Validate that a subgraph `provenance.json` dict satisfies all SPEC §4.2 contracts."""
    missing = [k for k in REQUIRED_PROVENANCE_FIELDS if k not in prov]
    if missing:
        raise CorruptArtifactError(f"provenance.json missing required fields: {missing}")

    tag = prov["provenance"]
    if tag not in PROVENANCE_TAGS:
        raise CorruptArtifactError(f"Invalid provenance tag {tag!r}; expected one of {sorted(PROVENANCE_TAGS)}")

    synth_parts = prov["synthetic_parts"]
    if not isinstance(synth_parts, list):
        raise CorruptArtifactError("provenance.json 'synthetic_parts' must be a list")
    if tag in {"mixed", "synthetic_surrogate"} and len(synth_parts) == 0:
        raise CorruptArtifactError(
            f"provenance={tag!r} requires non-empty 'synthetic_parts' explaining artificial components"
        )

    if int(prov["duplicate_root_ids"]) != 0:
        raise CorruptArtifactError(
            f"provenance.json reports duplicate_root_ids={prov['duplicate_root_ids']} (must be 0)"
        )

    if int(prov["total_nodes"]) <= 0:
        raise CorruptArtifactError("provenance.json total_nodes must be > 0")


@dataclass(frozen=True)
class SubgraphSpec:
    """Declarative subgraph extraction configuration."""

    name: str
    primary_side: str = "right"
    max_nodes: int = 800
    max_partners_per_target: int = 128
    min_syn_weight: int = 5
    sensitivity_min_syn_weight: int = 2
    preserve_inhibitory: bool = True
    grid_rows: int = 8
    grid_cols: int = 8
    max_neurons_per_bin: int = 6
    cache_namespace: str = "default"


@dataclass
class GraphBundle:
    """Self-contained extracted or synthetic connectome subgraph."""

    name: str
    nodes: pa.Table
    edges: pa.Table
    input_node_indices: list[int]
    output_node_indices: list[int]
    node_roles: list[str]
    provenance: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_provenance(self.provenance)
        n = self.nodes.num_rows
        if len(self.node_roles) != n:
            raise CorruptArtifactError(
                f"node_roles length {len(self.node_roles)} != nodes.num_rows {n}"
            )
        idxs = self.nodes.column("node_idx").to_pylist()
        if idxs != list(range(n)):
            raise CorruptArtifactError("GraphBundle nodes.node_idx must be dense 0..N-1")
        for idx in self.input_node_indices:
            if idx < 0 or idx >= n:
                raise CorruptArtifactError(f"input_node_idx out of range: {idx}")
        for idx in self.output_node_indices:
            if idx < 0 or idx >= n:
                raise CorruptArtifactError(f"output_node_idx out of range: {idx}")

    def bundle_hash(self) -> str:
        """Deterministic SHA-256 fingerprint over nodes, edges, roles, and IO indices."""
        h = hashlib.sha256()
        h.update(self.name.encode("utf-8"))
        for rid in self.nodes.column("root_id").to_pylist():
            h.update(int(rid).to_bytes(8, "little", signed=True))
        for pre, post, w, s in zip(
            self.edges.column("pre_root_id").to_pylist(),
            self.edges.column("post_root_id").to_pylist(),
            self.edges.column("weight_observed").to_pylist(),
            self.edges.column("sign_effective").to_pylist(),
        ):
            h.update(int(pre).to_bytes(8, "little", signed=True))
            h.update(int(post).to_bytes(8, "little", signed=True))
            h.update(f"{float(w):.6f}:{int(s)}".encode("utf-8"))
        h.update(repr(self.input_node_indices).encode("utf-8"))
        h.update(repr(self.output_node_indices).encode("utf-8"))
        return h.hexdigest()

    def save(self, out_dir: Path | str) -> dict[str, str]:
        """Atomically persist `nodes.parquet`, `edges.parquet`, `provenance.json`, and `manifest.json`."""
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        n_path = write_parquet(d / "nodes.parquet", self.nodes)
        e_path = write_parquet(d / "edges.parquet", self.edges)
        hashes = {
            "nodes.parquet": sha256_file(n_path),
            "edges.parquet": sha256_file(e_path),
            "bundle_hash": self.bundle_hash(),
        }
        prov = dict(self.provenance)
        prov["artifact_hashes"] = {**dict(prov.get("artifact_hashes") or {}), **hashes}
        validate_provenance(prov)
        self.provenance = prov
        p_path = write_json(d / "provenance.json", prov)
        m_path = write_json(
            d / "manifest.json",
            {
                "name": self.name,
                "provenance": prov["provenance"],
                "n_nodes": self.nodes.num_rows,
                "n_edges": self.edges.num_rows,
                "input_node_indices": self.input_node_indices,
                "output_node_indices": self.output_node_indices,
                "node_roles": self.node_roles,
                "metadata": self.metadata,
                "artifact_hashes": hashes,
            },
        )
        return {
            "nodes.parquet": str(n_path),
            "edges.parquet": str(e_path),
            "provenance.json": str(p_path),
            "manifest.json": str(m_path),
        }

    @classmethod
    def load(cls, in_dir: Path | str) -> "GraphBundle":
        d = Path(in_dir)
        nodes = read_parquet(d / "nodes.parquet")
        edges = read_parquet(d / "edges.parquet")
        prov = read_json(d / "provenance.json")
        manifest = read_json(d / "manifest.json")
        return cls(
            name=str(manifest["name"]),
            nodes=nodes,
            edges=edges,
            input_node_indices=[int(x) for x in manifest["input_node_indices"]],
            output_node_indices=[int(x) for x in manifest["output_node_indices"]],
            node_roles=[str(x) for x in manifest["node_roles"]],
            provenance=prov,
            metadata=dict(manifest.get("metadata") or {}),
        )


def _make_nodes_table(rows: list[dict[str, Any]]) -> pa.Table:
    from mosca.data.normalize import NEURONS_ARROW_SCHEMA  # noqa: PLC0415

    cols: dict[str, list[Any]] = {name: [] for name in NEURONS_ARROW_SCHEMA.names}
    for idx, r in enumerate(rows):
        cols["root_id"].append(int(r["root_id"]))
        cols["node_idx"].append(idx)
        cols["cell_type"].append(str(r["cell_type"]))
        cols["raw_cell_type"].append(str(r.get("raw_cell_type", r["cell_type"])))
        cols["hemibrain_type"].append(str(r.get("hemibrain_type", r["cell_type"])))
        cols["super_class"].append(str(r.get("super_class", "optic")))
        cols["cell_class"].append(str(r.get("cell_class", r["cell_type"])))
        cols["cell_sub_class"].append(str(r.get("cell_sub_class", r["cell_type"])))
        cols["flow"].append(str(r.get("flow", "intrinsic")))
        cols["side"].append(str(r.get("side", "right")))
        cols["top_nt"].append(str(r.get("top_nt", "acetylcholine")))
        cols["top_nt_conf"].append(r.get("top_nt_conf", 0.95))
        cols["known_nt"].append(r.get("known_nt"))
        cols["pos_x"].append(r.get("pos_x"))
        cols["pos_y"].append(r.get("pos_y"))
        cols["pos_z"].append(r.get("pos_z"))
        cols["soma_x"].append(r.get("soma_x"))
        cols["soma_y"].append(r.get("soma_y"))
        cols["soma_z"].append(r.get("soma_z"))
        cols["completed"].append(bool(r.get("completed", True)))
        cols["provenance_tag"].append(str(r.get("provenance_tag", "synthetic_surrogate")))
    return pa.table(cols, schema=NEURONS_ARROW_SCHEMA)


def _make_edges_table(edges: list[dict[str, Any]]) -> pa.Table:
    from mosca.data.normalize import EDGES_ARROW_SCHEMA  # noqa: PLC0415

    cols: dict[str, list[Any]] = {name: [] for name in EDGES_ARROW_SCHEMA.names}
    for e in edges:
        w = float(e["weight_observed"])
        cols["pre_root_id"].append(int(e["pre_root_id"]))
        cols["post_root_id"].append(int(e["post_root_id"]))
        cols["syn_count"].append(int(round(abs(w))))
        cols["weight_observed"].append(w)
        cols["neuropil"].append(str(e.get("neuropil", "ALL")))
        cols["nt_label"].append(str(e.get("nt_label", "acetylcholine")))
        cols["nt_conf"].append(e.get("nt_conf", 0.95))
        cols["sign_effective"].append(int(e["sign_effective"]))
        cols["sign_source"].append(str(e.get("sign_source", "fixture")))
    return pa.table(cols, schema=EDGES_ARROW_SCHEMA)


def _count_reachable_pairs(n_nodes: int, edge_pairs: list[tuple[int, int]], inputs: list[int], outputs: list[int]) -> int:
    rev_adj: list[list[int]] = [[] for _ in range(n_nodes)]
    for u, v in edge_pairs:
        rev_adj[v].append(u)
    in_set = set(inputs)
    total = 0
    for out_idx in outputs:
        seen = {out_idx}
        stack = [out_idx]
        while stack:
            cur = stack.pop()
            for prev in rev_adj[cur]:
                if prev not in seen:
                    seen.add(prev)
                    stack.append(prev)
        total += len(seen & in_set)
    return total


def build_visual_fixture_graph(seed: int = 20261203) -> GraphBundle:
    """Build deterministic `visual_fixture` radial looming-opponent circuit (`synthetic_surrogate`)."""
    rng = rng_from_seed(seed)
    base_rid = 720575940600000000

    node_rows: list[dict[str, Any]] = []
    roles: list[str] = []

    # 0..63: 8x8 local ON/OFF sensory motion detectors (T4a/T5a)
    for r in range(8):
        for c in range(8):
            idx = len(node_rows)
            ct = "T4a" if (r + c) % 2 == 0 else "T5a"
            node_rows.append(
                {
                    "root_id": base_rid + idx,
                    "cell_type": ct,
                    "super_class": "optic",
                    "cell_class": "T4_T5",
                    "flow": "afferent",
                    "side": "right",
                    "top_nt": "acetylcholine",
                    "known_nt": "acetylcholine",
                    "pos_x": 100.0,
                    "pos_y": float(r * 100 + 50),
                    "pos_z": float(c * 100 + 50),
                }
            )
            roles.append("sensory")

    # 64..71: 8 LPi inhibitory opponent interneurons (one per octant/band)
    lpi_start = len(node_rows)
    for k in range(8):
        idx = len(node_rows)
        node_rows.append(
            {
                "root_id": base_rid + idx,
                "cell_type": "LPi",
                "super_class": "optic",
                "cell_class": "LPi",
                "flow": "intrinsic",
                "side": "right",
                "top_nt": "gaba",
                "known_nt": "gaba",
                "pos_x": 200.0,
                "pos_y": float(k * 100 + 50),
                "pos_z": 400.0,
            }
        )
        roles.append("interneuron")

    # 72..79: 8 LPLC2 radial expansion detectors
    lplc2_start = len(node_rows)
    for k in range(8):
        idx = len(node_rows)
        node_rows.append(
            {
                "root_id": base_rid + idx,
                "cell_type": "LPLC2",
                "super_class": "optic",
                "cell_class": "LC",
                "flow": "intrinsic",
                "side": "right",
                "top_nt": "acetylcholine",
                "known_nt": "acetylcholine",
                "pos_x": 300.0,
                "pos_y": float(k * 100 + 50),
                "pos_z": 400.0,
            }
        )
        roles.append("feature")

    # 80..83: 4 LC4 velocity/angular expansion detectors
    lc4_start = len(node_rows)
    for k in range(4):
        idx = len(node_rows)
        node_rows.append(
            {
                "root_id": base_rid + idx,
                "cell_type": "LC4",
                "super_class": "optic",
                "cell_class": "LC",
                "flow": "intrinsic",
                "side": "right",
                "top_nt": "acetylcholine",
                "known_nt": "acetylcholine",
                "pos_x": 320.0,
                "pos_y": float(k * 200 + 100),
                "pos_z": 400.0,
            }
        )
        roles.append("feature")

    # 84: DNp01 Giant Fiber output readout
    dnp01_idx = len(node_rows)
    node_rows.append(
        {
            "root_id": base_rid + dnp01_idx,
            "cell_type": "DNp01",
            "super_class": "descending",
            "cell_class": "DN",
            "flow": "efferent",
            "side": "right",
            "top_nt": "acetylcholine",
            "known_nt": "acetylcholine",
            "pos_x": 450.0,
            "pos_y": 400.0,
            "pos_z": 400.0,
        }
    )
    roles.append("output")

    edges: list[dict[str, Any]] = []
    edge_pairs: list[tuple[int, int]] = []

    def _add_edge(u: int, v: int, w: float, sign: int, nt: str) -> None:
        edge_pairs.append((u, v))
        edges.append(
            {
                "pre_root_id": node_rows[u]["root_id"],
                "post_root_id": node_rows[v]["root_id"],
                "weight_observed": float(w * sign),
                "nt_label": nt,
                "sign_effective": sign,
                "sign_source": "fixture",
            }
        )

    # Wire sensory (8x8) -> LPLC2 (radial octant pooling), LC4 (quadrant), and LPi (opponent pooling)
    for r in range(8):
        for c in range(8):
            s_idx = r * 8 + c
            dy = r - 3.5
            dz = c - 3.5
            ang = float(np.arctan2(dy, dz))
            octant = int(((ang + np.pi) / (2.0 * np.pi)) * 8.0) % 8
            quadrant = (0 if r < 4 else 2) + (0 if c < 4 else 1)

            w_lplc2 = float(rng.integers(12, 20))
            _add_edge(s_idx, lplc2_start + octant, w_lplc2, 1, "acetylcholine")
            _add_edge(s_idx, lplc2_start + ((octant + 1) % 8), float(rng.integers(6, 10)), 1, "acetylcholine")
            _add_edge(s_idx, lc4_start + quadrant, float(rng.integers(10, 16)), 1, "acetylcholine")
            # Opposite sensory sector excites LPi opponent interneuron
            opp_octant = (octant + 4) % 8
            _add_edge(s_idx, lpi_start + opp_octant, float(rng.integers(9, 14)), 1, "acetylcholine")

    # LPi -> LPLC2 & LC4 inhibition
    for k in range(8):
        _add_edge(lpi_start + k, lplc2_start + k, float(rng.integers(12, 18)), -1, "gaba")
        _add_edge(lpi_start + k, lplc2_start + ((k + 1) % 8), float(rng.integers(6, 10)), -1, "gaba")
        _add_edge(lpi_start + k, lc4_start + (k % 4), float(rng.integers(8, 12)), -1, "gaba")

    # LPLC2 & LC4 -> DNp01
    for k in range(8):
        _add_edge(lplc2_start + k, dnp01_idx, float(rng.integers(24, 34)), 1, "acetylcholine")
    for k in range(4):
        _add_edge(lc4_start + k, dnp01_idx, float(rng.integers(20, 28)), 1, "acetylcholine")

    nodes_tbl = _make_nodes_table(node_rows)
    edges_tbl = _make_edges_table(edges)
    input_indices = list(range(64))
    output_indices = [dnp01_idx]
    paths = _count_reachable_pairs(len(node_rows), edge_pairs, input_indices, output_indices)
    syn_sum = float(sum(abs(e["weight_observed"]) for e in edges))
    syn_cnt_sum = int(sum(int(round(abs(e["weight_observed"]))) for e in edges))

    prov = {
        "subgraph_name": "visual_fixture",
        "provenance": "synthetic_surrogate",
        "synthetic_parts": ["synthetic_looming_circuit"],
        "total_nodes": len(node_rows),
        "total_edges": len(edges),
        "duplicate_root_ids": 0,
        "self_loops": 0,
        "pre_join_rows": len(node_rows),
        "post_join_rows": len(node_rows),
        "unknown_rows": 0,
        "join_coverage_rate": 1.0,
        "side_counts": {"right": len(node_rows)},
        "family_counts": {"T4_T5": 64, "LPi": 8, "LC": 12, "DN": 1},
        "neuropil_dedup_policy": "synthetic_single_all",
        "syn_count_source": "fixture_synthetic",
        "syn_sum_before_agg": {"abs_weight": syn_sum, "syn_count": syn_cnt_sum},
        "syn_sum_after_agg": {"abs_weight": syn_sum, "syn_count": syn_cnt_sum},
        "unknown_sign_edges": 0,
        "overrides_applied": {},
        "published_pair_direction_checks": {
            "LPLC2->DNp01": {"present": True, "forward_weight": 220.0, "reverse_weight": 0.0, "passed": True},
            "LC4->DNp01": {"present": True, "forward_weight": 96.0, "reverse_weight": 0.0, "passed": True},
        },
        "paths_to_output": paths,
        "artifact_hashes": {},
    }

    return GraphBundle(
        name="visual_fixture",
        nodes=nodes_tbl,
        edges=edges_tbl,
        input_node_indices=input_indices,
        output_node_indices=output_indices,
        node_roles=roles,
        provenance=prov,
        metadata={"seed": seed, "grid_rows": 8, "grid_cols": 8},
    )


def build_mb_fixture_graph(
    seed: int = 20261203,
    *,
    cache_namespace: str = "mb_wake",
    n_pn: int = 16,
    n_kc: int = 120,
    n_mbon: int = 2,
) -> GraphBundle:
    """Build deterministic Mushroom Body `PN -> KC / APL -> MBON` fixture (`synthetic_surrogate`)."""
    rng = rng_from_seed(seed)
    base_rid = 720575940700000000 if cache_namespace == "mb_wake" else 720575940750000000

    node_rows: list[dict[str, Any]] = []
    roles: list[str] = []

    for i in range(n_pn):
        idx = len(node_rows)
        node_rows.append(
            {
                "root_id": base_rid + idx,
                "cell_type": f"PN_{i}",
                "super_class": "central",
                "cell_class": "ALPN",
                "flow": "afferent",
                "side": "right",
                "top_nt": "acetylcholine",
                "known_nt": "acetylcholine",
            }
        )
        roles.append("pn")

    kc_start = len(node_rows)
    for i in range(n_kc):
        idx = len(node_rows)
        node_rows.append(
            {
                "root_id": base_rid + idx,
                "cell_type": f"KCab_{i}",
                "super_class": "central",
                "cell_class": "KC",
                "cell_sub_class": "KCab",
                "flow": "intrinsic",
                "side": "right",
                "top_nt": "acetylcholine",
                "known_nt": "acetylcholine",
            }
        )
        roles.append("kc")

    apl_idx = len(node_rows)
    node_rows.append(
        {
            "root_id": base_rid + apl_idx,
            "cell_type": "APL",
            "super_class": "central",
            "cell_class": "APL",
            "flow": "intrinsic",
            "side": "right",
            "top_nt": "gaba",
            "known_nt": "gaba",
        }
    )
    roles.append("apl")

    mbon_start = len(node_rows)
    mbon_names = ["MBON-a'3", "MBON09"] + [f"MBON_{k}" for k in range(max(0, n_mbon - 2))]
    for i in range(n_mbon):
        idx = len(node_rows)
        node_rows.append(
            {
                "root_id": base_rid + idx,
                "cell_type": mbon_names[i],
                "super_class": "central",
                "cell_class": "MBON",
                "flow": "efferent",
                "side": "right",
                "top_nt": "acetylcholine",
                "known_nt": "acetylcholine",
            }
        )
        roles.append("mbon")

    edges: list[dict[str, Any]] = []
    edge_pairs: list[tuple[int, int]] = []

    def _add_edge(u: int, v: int, w: float, sign: int, nt: str) -> None:
        edge_pairs.append((u, v))
        edges.append(
            {
                "pre_root_id": node_rows[u]["root_id"],
                "post_root_id": node_rows[v]["root_id"],
                "weight_observed": float(w * sign),
                "nt_label": nt,
                "sign_effective": sign,
                "sign_source": "fixture",
            }
        )

    # Sparse PN -> KC (each KC receives 6 distinct PNs)
    k_fanin = min(6, n_pn)
    for kc_offset in range(n_kc):
        kc_idx = kc_start + kc_offset
        pns = rng.choice(n_pn, size=k_fanin, replace=False)
        for pn_idx in pns:
            _add_edge(int(pn_idx), kc_idx, float(rng.integers(8, 16)), 1, "acetylcholine")
        _add_edge(kc_idx, apl_idx, float(rng.integers(3, 6)), 1, "acetylcholine")
        _add_edge(apl_idx, kc_idx, float(rng.integers(10, 15)), -1, "gaba")
        for m_off in range(n_mbon):
            _add_edge(kc_idx, mbon_start + m_off, float(rng.integers(5, 11)), 1, "acetylcholine")

    nodes_tbl = _make_nodes_table(node_rows)
    edges_tbl = _make_edges_table(edges)
    input_indices = list(range(n_pn))
    output_indices = list(range(mbon_start, mbon_start + n_mbon))
    paths = _count_reachable_pairs(len(node_rows), edge_pairs, input_indices, output_indices)
    syn_sum = float(sum(abs(e["weight_observed"]) for e in edges))
    syn_cnt_sum = int(sum(int(round(abs(e["weight_observed"]))) for e in edges))

    prov = {
        "subgraph_name": f"{cache_namespace}_fixture",
        "provenance": "synthetic_surrogate",
        "synthetic_parts": ["synthetic_mb_circuit"],
        "total_nodes": len(node_rows),
        "total_edges": len(edges),
        "duplicate_root_ids": 0,
        "self_loops": 0,
        "pre_join_rows": len(node_rows),
        "post_join_rows": len(node_rows),
        "unknown_rows": 0,
        "join_coverage_rate": 1.0,
        "side_counts": {"right": len(node_rows)},
        "family_counts": {"ALPN": n_pn, "KC": n_kc, "APL": 1, "MBON": n_mbon},
        "neuropil_dedup_policy": "synthetic_single_all",
        "syn_count_source": "fixture_synthetic",
        "syn_sum_before_agg": {"abs_weight": syn_sum, "syn_count": syn_cnt_sum},
        "syn_sum_after_agg": {"abs_weight": syn_sum, "syn_count": syn_cnt_sum},
        "unknown_sign_edges": 0,
        "overrides_applied": {},
        "published_pair_direction_checks": {
            "ALPN->KC": {"present": True, "forward_weight": 100.0, "reverse_weight": 0.0, "passed": True},
            "KC->MBON": {"present": True, "forward_weight": 100.0, "reverse_weight": 0.0, "passed": True},
        },
        "paths_to_output": paths,
        "artifact_hashes": {},
    }

    return GraphBundle(
        name=f"{cache_namespace}_fixture",
        nodes=nodes_tbl,
        edges=edges_tbl,
        input_node_indices=input_indices,
        output_node_indices=output_indices,
        node_roles=roles,
        provenance=prov,
        metadata={"seed": seed, "cache_namespace": cache_namespace},
    )


def build_cx_fixture_graph(seed: int = 20261203, *, n_wedges: int = 8) -> GraphBundle:
    """Build deterministic 8-wedge CX ring attractor fixture (`constructed_ring`)."""
    base_rid = 720575940800000000
    node_rows: list[dict[str, Any]] = []
    roles: list[str] = []

    for fam, role, nt in (
        ("EPG", "epg", "acetylcholine"),
        ("PEN_a", "pen", "acetylcholine"),
        ("PEN_b", "pen", "acetylcholine"),
        ("Delta7", "delta7", "gaba"),
    ):
        for w in range(n_wedges):
            idx = len(node_rows)
            node_rows.append(
                {
                    "root_id": base_rid + idx,
                    "cell_type": f"{fam}_{w}",
                    "super_class": "central",
                    "cell_class": "CX",
                    "cell_sub_class": fam,
                    "flow": "intrinsic",
                    "side": "center",
                    "top_nt": nt,
                    "known_nt": nt,
                }
            )
            roles.append(role)

    edges: list[dict[str, Any]] = []
    edge_pairs: list[tuple[int, int]] = []

    def _add_edge(u: int, v: int, w: float, sign: int, nt: str) -> None:
        edge_pairs.append((u, v))
        edges.append(
            {
                "pre_root_id": node_rows[u]["root_id"],
                "post_root_id": node_rows[v]["root_id"],
                "weight_observed": float(w * sign),
                "nt_label": nt,
                "sign_effective": sign,
                "sign_source": "fixture",
            }
        )

    epg_off = 0
    pen_a_off = n_wedges
    pen_b_off = 2 * n_wedges
    d7_off = 3 * n_wedges

    for w in range(n_wedges):
        # Self + nearest-neighbor EPG -> PEN_a/PEN_b -> shifted EPG
        _add_edge(epg_off + w, pen_a_off + w, 12.0, 1, "acetylcholine")
        _add_edge(epg_off + w, pen_b_off + w, 12.0, 1, "acetylcholine")
        _add_edge(pen_a_off + w, epg_off + ((w + 1) % n_wedges), 14.0, 1, "acetylcholine")
        _add_edge(pen_b_off + w, epg_off + ((w - 1) % n_wedges), 14.0, 1, "acetylcholine")
        # EPG -> Delta7 global/opposite inhibition
        _add_edge(epg_off + w, d7_off + w, 10.0, 1, "acetylcholine")
        for dw in range(n_wedges):
            if dw != w:
                _add_edge(d7_off + w, epg_off + dw, 6.0, -1, "gaba")

    nodes_tbl = _make_nodes_table(node_rows)
    edges_tbl = _make_edges_table(edges)
    input_indices = list(range(n_wedges))
    output_indices = list(range(n_wedges))
    paths = _count_reachable_pairs(len(node_rows), edge_pairs, input_indices, output_indices)
    syn_sum = float(sum(abs(e["weight_observed"]) for e in edges))
    syn_cnt_sum = int(sum(int(round(abs(e["weight_observed"]))) for e in edges))

    prov = {
        "subgraph_name": "constructed_ring",
        "provenance": "synthetic_surrogate",
        "synthetic_parts": ["constructed_ring"],
        "total_nodes": len(node_rows),
        "total_edges": len(edges),
        "duplicate_root_ids": 0,
        "self_loops": 0,
        "pre_join_rows": len(node_rows),
        "post_join_rows": len(node_rows),
        "unknown_rows": 0,
        "join_coverage_rate": 1.0,
        "side_counts": {"center": len(node_rows)},
        "family_counts": {"CX": len(node_rows)},
        "neuropil_dedup_policy": "synthetic_single_all",
        "syn_count_source": "fixture_synthetic",
        "syn_sum_before_agg": {"abs_weight": syn_sum, "syn_count": syn_cnt_sum},
        "syn_sum_after_agg": {"abs_weight": syn_sum, "syn_count": syn_cnt_sum},
        "unknown_sign_edges": 0,
        "overrides_applied": {},
        "published_pair_direction_checks": {},
        "paths_to_output": paths,
        "artifact_hashes": {},
    }

    return GraphBundle(
        name="constructed_ring",
        nodes=nodes_tbl,
        edges=edges_tbl,
        input_node_indices=input_indices,
        output_node_indices=output_indices,
        node_roles=roles,
        provenance=prov,
        metadata={"seed": seed, "n_wedges": n_wedges, "subgraph_label": "constructed_ring"},
    )
