"""Dense node index assignment, CSR graph construction, reachability, and degeneracy diagnostics."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy import sparse

from mosca.graphs.schema import GraphBundle


@dataclass
class CSRGraph:
    """Compressed Sparse Row directed signed graph with dense 0..N-1 node indices."""

    name: str
    n_nodes: int
    n_edges: int
    row_ptr: np.ndarray  # uint32[n_nodes + 1]
    dst: np.ndarray  # uint32[n_edges]
    weights: np.ndarray  # float32[n_edges], nonnegative magnitudes
    signs: np.ndarray  # int8[n_edges], -1 / 0 / +1
    root_ids: np.ndarray  # int64[n_nodes]
    node_roles: list[str]
    node_types: list[str]
    input_nodes: np.ndarray  # uint32
    output_nodes: np.ndarray  # uint32
    dropped_zero_sign_edges: int = 0

    @property
    def signed_weights(self) -> np.ndarray:
        return (self.weights * self.signs.astype(np.float32)).astype(np.float32)

    def to_scipy_csr(self, *, signed: bool = True) -> sparse.csr_matrix:
        data = self.signed_weights if signed else self.weights
        return sparse.csr_matrix(
            (data.astype(np.float64), self.dst.astype(np.int32), self.row_ptr.astype(np.int32)),
            shape=(self.n_nodes, self.n_nodes),
        )

    def edge_list(self) -> list[tuple[int, int, float, int]]:
        out: list[tuple[int, int, float, int]] = []
        for u in range(self.n_nodes):
            s = int(self.row_ptr[u])
            e = int(self.row_ptr[u + 1])
            for idx in range(s, e):
                out.append((u, int(self.dst[idx]), float(self.weights[idx]), int(self.signs[idx])))
        return out


def build_csr_from_edges(
    *,
    name: str,
    n_nodes: int,
    edges: Iterable[tuple[int, int, float, int]],
    root_ids: np.ndarray | None = None,
    node_roles: list[str] | None = None,
    node_types: list[str] | None = None,
    input_nodes: Iterable[int] = (),
    output_nodes: Iterable[int] = (),
    drop_zero_sign: bool = True,
    deduplicate: bool = True,
) -> CSRGraph:
    """Construct a canonical CSRGraph from `(src_idx, dst_idx, abs_weight, sign)` tuples."""
    if n_nodes <= 0:
        raise ValueError("n_nodes must be > 0")

    rids = (
        np.asarray(root_ids, dtype=np.int64)
        if root_ids is not None
        else np.arange(n_nodes, dtype=np.int64)
    )
    roles = list(node_roles) if node_roles is not None else ["node"] * n_nodes
    types = list(node_types) if node_types is not None else list(roles)

    dropped_zero = 0
    adj: list[dict[int, tuple[float, int]]] = [dict() for _ in range(n_nodes)]
    raw_lists: list[list[tuple[int, float, int]]] = [[] for _ in range(n_nodes)]

    for u, v, w, s in edges:
        ui, vi, si = int(u), int(v), int(s)
        if ui < 0 or ui >= n_nodes or vi < 0 or vi >= n_nodes:
            raise ValueError(f"Edge endpoint out of bounds: ({ui}, {vi}) for n_nodes={n_nodes}")
        if drop_zero_sign and si == 0:
            dropped_zero += 1
            continue
        mag = float(abs(w))
        if deduplicate:
            if vi in adj[ui]:
                prev_w, prev_s = adj[ui][vi]
                # Combine signed weights if same direction; preserve dominant sign
                comb = prev_w * prev_s + mag * si
                new_s = 1 if comb > 0 else (-1 if comb < 0 else 0)
                if drop_zero_sign and new_s == 0:
                    del adj[ui][vi]
                else:
                    adj[ui][vi] = (abs(comb), new_s)
            else:
                adj[ui][vi] = (mag, si)
        else:
            raw_lists[ui].append((vi, mag, si))

    row_ptr = np.zeros(n_nodes + 1, dtype=np.uint32)
    dst_list: list[int] = []
    w_list: list[float] = []
    s_list: list[int] = []

    for u in range(n_nodes):
        if deduplicate:
            items = sorted((v, val[0], val[1]) for v, val in adj[u].items())
        else:
            items = sorted(raw_lists[u], key=lambda t: t[0])
        for v, mag, si in items:
            dst_list.append(v)
            w_list.append(mag)
            s_list.append(si)
        row_ptr[u + 1] = len(dst_list)

    return CSRGraph(
        name=name,
        n_nodes=n_nodes,
        n_edges=len(dst_list),
        row_ptr=row_ptr,
        dst=np.asarray(dst_list, dtype=np.uint32),
        weights=np.asarray(w_list, dtype=np.float32),
        signs=np.asarray(s_list, dtype=np.int8),
        root_ids=rids,
        node_roles=roles,
        node_types=types,
        input_nodes=np.asarray(list(input_nodes), dtype=np.uint32),
        output_nodes=np.asarray(list(output_nodes), dtype=np.uint32),
        dropped_zero_sign_edges=dropped_zero,
    )


def build_csr_from_bundle(
    bundle: GraphBundle,
    *,
    drop_zero_sign: bool = True,
    deduplicate: bool = True,
) -> CSRGraph:
    """Assign dense `0..N-1` indices at export time and build CSRGraph from a `GraphBundle`."""
    n_nodes = bundle.nodes.num_rows
    root_ids_py = [int(x) for x in bundle.nodes.column("root_id").to_pylist()]
    if len(set(root_ids_py)) != n_nodes:
        raise ValueError("Duplicate root_id found in GraphBundle nodes")
    rid_to_idx = {rid: idx for idx, rid in enumerate(root_ids_py)}
    node_types = [str(x) for x in bundle.nodes.column("cell_type").to_pylist()]

    pre_col = bundle.edges.column("pre_root_id").to_pylist()
    post_col = bundle.edges.column("post_root_id").to_pylist()
    w_col = bundle.edges.column("weight_observed").to_pylist()
    s_col = bundle.edges.column("sign_effective").to_pylist()

    edge_tuples: list[tuple[int, int, float, int]] = []
    for pre_rid, post_rid, w_obs, sign_eff in zip(pre_col, post_col, w_col, s_col):
        u = rid_to_idx.get(int(pre_rid))
        v = rid_to_idx.get(int(post_rid))
        if u is None or v is None:
            continue
        edge_tuples.append((u, v, float(abs(w_obs)), int(sign_eff)))

    return build_csr_from_edges(
        name=bundle.name,
        n_nodes=n_nodes,
        edges=edge_tuples,
        root_ids=np.asarray(root_ids_py, dtype=np.int64),
        node_roles=bundle.node_roles,
        node_types=node_types,
        input_nodes=bundle.input_node_indices,
        output_nodes=bundle.output_node_indices,
        drop_zero_sign=drop_zero_sign,
        deduplicate=deduplicate,
    )


def reachable_input_nodes(
    csr: CSRGraph,
    *,
    input_nodes: Iterable[int] | None = None,
    output_nodes: Iterable[int] | None = None,
) -> set[int]:
    """Return subset of `input_nodes` that have at least one directed path to any `output_nodes`."""
    in_set = set(int(x) for x in (csr.input_nodes if input_nodes is None else input_nodes))
    outs = [int(x) for x in (csr.output_nodes if output_nodes is None else output_nodes)]
    if not in_set or not outs:
        return set()

    rev_adj: dict[int, list[int]] = defaultdict(list)
    for u in range(csr.n_nodes):
        s = int(csr.row_ptr[u])
        e = int(csr.row_ptr[u + 1])
        for idx in range(s, e):
            rev_adj[int(csr.dst[idx])].append(u)

    visited: set[int] = set(outs)
    stack = list(outs)
    while stack:
        cur = stack.pop()
        for prev in rev_adj.get(cur, ()):
            if prev not in visited:
                visited.add(prev)
                stack.append(prev)
    return visited & in_set


def count_paths_to_output(
    csr: CSRGraph,
    *,
    input_nodes: Iterable[int] | None = None,
    output_nodes: Iterable[int] | None = None,
) -> int:
    """Count reachable `(input_node, output_node)` directed-path pairs via reverse BFS."""
    in_set = set(int(x) for x in (csr.input_nodes if input_nodes is None else input_nodes))
    outs = [int(x) for x in (csr.output_nodes if output_nodes is None else output_nodes)]
    if not in_set or not outs:
        return 0

    rev_adj: dict[int, list[int]] = defaultdict(list)
    for u in range(csr.n_nodes):
        s = int(csr.row_ptr[u])
        e = int(csr.row_ptr[u + 1])
        for idx in range(s, e):
            rev_adj[int(csr.dst[idx])].append(u)

    pair_count = 0
    for out_idx in outs:
        visited = {out_idx}
        stack = [out_idx]
        while stack:
            cur = stack.pop()
            for prev in rev_adj.get(cur, ()):
                if prev not in visited:
                    visited.add(prev)
                    stack.append(prev)
        pair_count += len(visited & in_set)
    return pair_count


def detect_silent_or_saturated(csr: CSRGraph) -> tuple[bool, str | None]:
    """Detect structurally mute or non-finite/saturated graphs."""
    if csr.n_edges == 0:
        return True, "zero_edges"
    if not np.all(np.isfinite(csr.weights)):
        return True, "non_finite_weights"
    if float(np.sum(np.abs(csr.weights))) <= 0.0:
        return True, "zero_total_weight"
    paths = count_paths_to_output(csr)
    if len(csr.input_nodes) > 0 and len(csr.output_nodes) > 0 and paths == 0:
        return True, "no_paths_to_output"

    # Check whether output nodes receive any positive excitatory drive
    if len(csr.output_nodes) > 0:
        out_set = set(int(x) for x in csr.output_nodes)
        exc_to_out = 0.0
        for idx in range(csr.n_edges):
            if int(csr.dst[idx]) in out_set and int(csr.signs[idx]) > 0:
                exc_to_out += float(csr.weights[idx])
        if exc_to_out <= 0.0:
            return True, "zero_excitatory_drive_to_output"

    return False, None
